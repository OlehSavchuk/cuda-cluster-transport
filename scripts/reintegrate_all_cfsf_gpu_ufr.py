#!/usr/bin/env python3
"""
Re-integrate all saved fine-grid (100^3 x fine-time) 4D Cornelius .cfsf surfaces on the CUDA GPU
using the un-binned fine-grid Deterministic Signed Cooper-Frye engine with active 5D EoS freeze-out
potential U_s(rho_e, delta_e, p*, T_e) and exact per-element (dB_e, dQ_e, dE_e) conservation:
  - 108 FOPI surfaces (18 5D EoS x 3 energies [1000, 1200, 1500] AMeV x 2 Glauber strata)
  - 146 HADES 1.23 AGeV surfaces (18 5D EoS x 4 centralities x 2 strata + 2 ksym5d_best_c20_30 strata)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import CENT_TAGS
from run_and_plot_hades_5d_deterministic_cf_mcmc import DET_CACHE_JSON, GRID_CACHE_DIR, _eos_args_for_stem
from run_fopi_1000_1200_1500_5d_design import FOPI_5D_DIR, FOPI_ENERGY_SCHED, build_18_eos_specs
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, GRID_N, KSYM_DIR, N_FR

# Timestamp cutoff after the exact un-binned GPU + U(rho,p*) kernel went live (2026-12-18 19:28:20 EST)
MTIME_CUTOFF = 1797640100.0
MAX_WORKERS = 3


def eos_args_from_dm(dm: dict) -> list[str]:
    if "preset_only" in dm:
        return ["--eos", dm["preset_only"]]
    return [
        "--eos", "chieft",
        "--k0-mev", f"{dm['K0_mev']:.2f}",
        "--q0-mev", f"{dm['Q0_mev']:.2f}",
        "--cmd-mev", f"{dm['C_md_mev']:.3f}",
        "--esym-mev", f"{dm['Esym_mev']:.3f}",
        "--lsym-mev", f"{dm['L_mev']:.2f}",
        "--ksym-mev", f"{dm['Ksym_mev']:.2f}",
        "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}",
    ]


def _extract_stats(jg: dict) -> dict:
    return {
        "B_surf": jg["B_surf"], "B_cf": jg["B_cf"],
        "Q_surf": jg["Q_surf"], "Q_cf": jg["Q_cf"],
        "E_surf": jg["E_surf_gev"], "E_cf": jg["E_cf_gev"],
        "dE_pct": 100.0 * (jg["E_cf_gev"] - jg["E_surf_gev"]) / max(abs(jg["E_surf_gev"]), 1e-9),
    }


def run_gpu_cf(in_cfsf: Path, out_json: Path, eos_args: list[str]) -> tuple[float, dict, bool]:
    if out_json.exists() and out_json.stat().st_mtime >= MTIME_CUTOFF:
        try:
            with open(out_json) as fp:
                jg = json.load(fp)
            if "species" in jg and "E_cf_gev" in jg and abs(jg["B_cf"] - jg["B_surf"]) < 0.1:
                return 0.0, _extract_stats(jg), True
        except Exception:
            pass

    t0 = time.time()
    tmp_json = out_json.with_suffix(".tmp.json")
    cmd = [
        str(BIN_FP32), "--mode", "qmd",
        "--in-surface", str(in_cfsf),
        "--cf-mode", "integrate", "--fo-oversample", "1",
        *eos_args,
        "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
        "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}",
        "--min-T-fr", "3.0", "--forbid-alpha-cond", "on",
        "--out-cf-grid", str(tmp_json),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    tmp_json.replace(out_json)
    dt = time.time() - t0
    with open(out_json) as fp:
        jg = json.load(fp)
    return dt, _extract_stats(jg), False


def main():
    GRID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_18_eos_specs()

    # 1. FOPI 1.0, 1.2, 1.5 AGeV (108 surfaces)
    fopi_jobs = []
    for dtag, dm in specs:
        ea = eos_args_from_dm(dm)
        for elab, _, _ in FOPI_ENERGY_SCHED:
            for k in (0, 1):
                stem = f"{dtag}_e{elab:04d}_c2_s{k}"
                fopi_jobs.append((stem, FOPI_5D_DIR / f"{stem}.cfsf", FOPI_5D_DIR / f"{stem}.integrate_ov1.json", ea))

    print(f"=== Fast Fused GPU Un-Binned + U(rho,p*) Re-Integration: {len(fopi_jobs)} FOPI Surfaces ({MAX_WORKERS} workers) ===", flush=True)
    t0 = time.time()
    de_fopi = []
    n_run_fopi = 0
    t_run_fopi = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_gpu_cf, sfp, jfp, ea): stem for (stem, sfp, jfp, ea) in fopi_jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            stem = futs[fut]
            dt, st, cached = fut.result()
            de_fopi.append(abs(st["dE_pct"]))
            if not cached:
                n_run_fopi += 1
            if not cached and (n_run_fopi <= 4 or n_run_fopi % 12 == 0 or i == len(fopi_jobs)):
                el = time.time() - t_run_fopi
                rem = max(0, len(fopi_jobs) - i)
                rate = el / max(1, n_run_fopi)
                print(f"  [FOPI {i:3d}/{len(fopi_jobs)}] {stem:42s} ({dt:4.1f}s) | "
                      f"B={st['B_cf']:.2f}/{st['B_surf']:.2f} Q={st['Q_cf']:.2f}/{st['Q_surf']:.2f} "
                      f"E={st['E_cf']:.2f}/{st['E_surf']:.2f} ({st['dE_pct']:+.3f}%) | wall {el:5.1f}s | ETA {rate*rem:4.1f}s", flush=True)
            elif cached and i == 30:
                print(f"  [FOPI] Reused {i - n_run_fopi} already-completed exact GPU surfaces!", flush=True)

    # 2. HADES 1.23 AGeV (144 design + 2 ksym5d_best surfaces)
    hades_stems = [f"{dtag}_{ck}_s{k}" for dtag, _ in specs for ck, _, _ in CENT_TAGS for k in (0, 1)]
    for k in (0, 1):
        if (KSYM_DIR / f"ksym5d_best_c20_30_s{k}.cfsf").exists():
            hades_stems.append(f"ksym5d_best_c20_30_s{k}")

    print(f"\n=== Fast Fused GPU Un-Binned + U(rho,p*) Re-Integration: {len(hades_stems)} HADES Surfaces ({MAX_WORKERS} workers) ===", flush=True)
    t1 = time.time()
    de_hades = []
    n_run_hades = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_gpu_cf, KSYM_DIR / f"{st_m}.cfsf", GRID_CACHE_DIR / f"{st_m}.integrate_ov1.json",
                          _eos_args_for_stem(st_m)): st_m for st_m in hades_stems}
        for i, fut in enumerate(as_completed(futs), 1):
            stem = futs[fut]
            dt, st, cached = fut.result()
            de_hades.append(abs(st["dE_pct"]))
            if not cached:
                n_run_hades += 1
            if not cached and (n_run_hades <= 4 or n_run_hades % 18 == 0 or i == len(hades_stems)):
                el = time.time() - t1
                rem = max(0, len(hades_stems) - i)
                rate = el / max(1, n_run_hades)
                print(f"  [HADES {i:3d}/{len(hades_stems)}] {stem:42s} ({dt:4.1f}s) | "
                      f"B={st['B_cf']:.2f}/{st['B_surf']:.2f} Q={st['Q_cf']:.2f}/{st['Q_surf']:.2f} "
                      f"E={st['E_cf']:.2f}/{st['E_surf']:.2f} ({st['dE_pct']:+.3f}%) | wall {el:5.1f}s | ETA {rate*rem:4.1f}s", flush=True)

    # Clear downstream observable & HADES-only MCMC caches so fresh results are rebuilt
    for stale in (
        FOPI_5D_DIR / "fopi_3energies_det_cf_cache.json",
        DET_CACHE_JSON,
        KSYM_DIR / "mcmc5d_det_cf_pdt_post.npy",
        KSYM_DIR / "mcmc5d_det_cf_dt_post.npy",
        KSYM_DIR / "cooper_frye_4modes_conservation.json",
    ):
        if stale.exists():
            stale.unlink()

    print(f"\n=== ALL {len(fopi_jobs) + len(hades_stems)} SURFACES RE-INTEGRATED ON GPU in {time.time()-t0:.1f}s! "
          f"Mean |dE/E|: FOPI={sum(de_fopi)/len(de_fopi):.4f}%, HADES={sum(de_hades)/len(de_hades):.4f}% ===", flush=True)


if __name__ == "__main__":
    main()
