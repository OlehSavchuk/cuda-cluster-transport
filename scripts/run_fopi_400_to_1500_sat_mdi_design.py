#!/usr/bin/env python3
"""
Checkpointed 18-Point Space-Filling 5D EoS + Saturating Lambda(u) MDI (kappa=0.18, beta=0.18)
GPU QMD + 4D Deterministic Signed Cooper-Frye Runner Across All 6 FOPI Au+Au Energies:
  E_lab = 400, 600, 800, 1000, 1200, 1500 AMeV (0.4 - 1.5 AGeV), Semi-Central 0.25 < b_0 < 0.45.

Physics configuration:
  - Single-grid sum HCGF (--hcgf-split off), L = 0.7225 fm^2 (sigma_r = 0.85 fm), 12-pt 6D Wigner HCGF
  - 100^3 spatial grid (dx = 0.50 fm, box = 50.0 fm), full spectator exit (t_max = 61.2 - 91.2 fm/c)
  - Fixed in-medium cross sections (--xs-screen-nu 1.40, no gmat_p0 triple-suppression), no Fermi shear filter
  - Variational Saturating Lambda(u) MDI (--md-sat-kappa 0.18 --md-lam-beta 0.18) on exact 4-term Extended Skyrme
  - Deterministic Signed Cooper-Frye (--cf-mode integrate) with active freeze-out potential U(rho, p*) & anisotropy ON
"""
from __future__ import annotations

import argparse, json, math, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import mstar_ratio_from_cmd
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, GRID_N, KSYM_DIR, N_FR, SUBSTEPS, WIGNER_SAMPLES

FOPI_04_15_DIR = ROOT / "output" / "fopi_0400_to_1500_5d_sat_mdi"
B_MAX_AUAU = 1.15 * 2.0 * (197.0 ** (1.0 / 3.0))   # 13.3854 fm (FOPI Nucl. Phys. A 876 (2012) 1)
B_LO_FOPI = 0.25 * B_MAX_AUAU                      # 3.3464 fm
B_HI_FOPI = 0.45 * B_MAX_AUAU                      # 6.0234 fm
B_RMS_FOPI = math.sqrt(0.5 * (B_LO_FOPI ** 2 + B_HI_FOPI ** 2))  # 4.8724 fm (exact Glauber <b^2>^{1/2})

SAT_KAPPA = 0.18
SAT_BETA_LAM = 0.18

# (elab_amev, steps, dt_fm, freezeout_every) — CFL-matched v_proj * dt_fo ~ dx = 0.50 fm & full spectator exit
FOPI_6E_SCHED = [
    (400,  456, 0.20, 6),   # 0.4 AGeV: t_max = 91.2 fm/c, dt_fo = 1.20 fm/c
    (600,  405, 0.20, 5),   # 0.6 AGeV: t_max = 81.0 fm/c, dt_fo = 1.00 fm/c
    (800,  370, 0.20, 5),   # 0.8 AGeV: t_max = 74.0 fm/c, dt_fo = 1.00 fm/c
    (1000, 344, 0.20, 4),   # 1.0 AGeV: t_max = 68.8 fm/c, dt_fo = 0.80 fm/c
    (1200, 328, 0.20, 4),   # 1.2 AGeV: t_max = 65.6 fm/c, dt_fo = 0.80 fm/c
    (1500, 306, 0.20, 4),   # 1.5 AGeV: t_max = 61.2 fm/c, dt_fo = 0.80 fm/c
]


def build_18_sat_eos_specs() -> list[tuple[str, dict]]:
    ms_102 = mstar_ratio_from_cmd(-0.102)
    specs: list[tuple[str, dict]] = [
        ("chieft", {"K0_mev": 240.0, "Q0_mev": -394.7, "mstar_ratio": ms_102, "C_md_mev": -102.0,
                    "Esym_mev": 31.70, "L_mev": 59.80, "Ksym_mev": -51.3, "C_md_iso_mev": 8.00}),
        ("sm",     {"K0_mev": 215.0, "Q0_mev": -436.3, "mstar_ratio": ms_102, "C_md_mev": -102.0,
                    "Esym_mev": 34.08, "L_mev": 92.99, "Ksym_mev": -17.7, "C_md_iso_mev": 0.00}),
        ("hm",     {"K0_mev": 380.0, "Q0_mev": +254.3, "mstar_ratio": ms_102, "C_md_mev": -102.0,
                    "Esym_mev": 34.08, "L_mev": 92.99, "Ksym_mev": -17.7, "C_md_iso_mev": 0.00}),
    ]
    meta = json.load(open(KSYM_DIR / "ksym5d_design_metadata.json", "r", encoding="utf-8"))
    for dtag, dm in sorted(meta.items()):
        specs.append((dtag, dm))
    return specs


def run_one_fopi_job(dtag: str, dm: dict, elab: int, steps: int, dt_fm: float,
                     fo_every: int, nev: int, seed: int) -> tuple[str, float, bool, str]:
    FOPI_04_15_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{dtag}_e{elab:04d}_c2"
    grid_fp = FOPI_04_15_DIR / f"{stem}.integrate_ov1.json"
    if grid_fp.exists() and grid_fp.stat().st_size > 256:
        try:
            jg = json.load(open(grid_fp, "r", encoding="utf-8"))
            if "species" in jg and "E_cf_gev" in jg:
                return stem, 0.0, True, f"B={jg['B_cf']:.1f} E={jg['E_cf_gev']:.2f}/{jg['E_surf_gev']:.2f}"
        except Exception:
            pass

    tmp_fp = FOPI_04_15_DIR / f"{stem}.tmp.json"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{B_RMS_FOPI:.4f}",
        "--nevents", str(nev), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(SUBSTEPS),
        "--eos", "chieft",
        "--k0-mev", f"{dm['K0_mev']:.2f}", "--q0-mev", f"{dm['Q0_mev']:.2f}",
        "--cmd-mev", f"{dm['C_md_mev']:.3f}", "--lam-md-gev", "0.560",
        "--md-sat-kappa", f"{SAT_KAPPA:.3f}", "--md-lam-beta", f"{SAT_BETA_LAM:.3f}",
        "--esym-mev", f"{dm['Esym_mev']:.3f}", "--lsym-mev", f"{dm['L_mev']:.2f}",
        "--ksym-mev", f"{dm['Ksym_mev']:.2f}", "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", "1.40",
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", str(fo_every), "--seed", str(seed),
        "--out-cf-grid", str(tmp_fp),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    tmp_fp.replace(grid_fp)
    (FOPI_04_15_DIR / f"{stem}.log").write_text(res.stdout, encoding="utf-8")
    dt_s = time.time() - t0
    jg = json.load(open(grid_fp, "r", encoding="utf-8"))
    de_pct = 100.0 * (jg["E_cf_gev"] - jg["E_surf_gev"]) / max(abs(jg["E_surf_gev"]), 1e-9)
    info = f"B={jg['B_cf']:.1f} E={jg['E_cf_gev']:.1f}/{jg['E_surf_gev']:.1f} ({de_pct:+.3f}%)"
    return stem, dt_s, False, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--energies", type=str, default="all", help="Comma-separated AMeV list or 'all'")
    ap.add_argument("--nev", type=int, default=112, help="QMD events per energy (4 x 28 SMs = 1,344 Wigner clouds)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent GPU+Cornelius workers")
    args = ap.parse_args()

    allowed_e = None if args.energies == "all" else {int(x.strip()) for x in args.energies.split(",") if x.strip()}
    specs = build_18_sat_eos_specs()
    FOPI_04_15_DIR.mkdir(parents=True, exist_ok=True)
    json.dump({k: v for k, v in specs}, open(FOPI_04_15_DIR / "design_18_sat_mdi_specs.json", "w"), indent=2)

    jobs = []
    for elab, steps, dt_fm, fo_every in FOPI_6E_SCHED:
        if allowed_e is not None and elab not in allowed_e:
            continue
        for e_idx, (dtag, dm) in enumerate(specs):
            seed = 20510000 + e_idx * 2000 + elab
            jobs.append((dtag, dm, elab, steps, dt_fm, fo_every, args.nev, seed))

    print(f"=== Running {len(jobs)} FOPI 0.4-1.5 AGeV Saturating-MDI 100^3 Wigner + Det-CF Batches "
          f"(nev={args.nev}, workers={args.workers}) ===", flush=True)
    t0_all = time.time()
    n_ran = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_fopi_job, *jb): idx for idx, jb in enumerate(jobs, 1)}
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            stem, dt_s, cached, info = fut.result()
            if cached:
                print(f"[{done_n:3d}/{len(jobs)}] {stem:40s} -> CACHED ({info})", flush=True)
            else:
                n_ran += 1
                wall_m = (time.time() - t0_all) / 60.0
                rate_s = (time.time() - t0_all) / max(1, n_ran)
                rem = len(jobs) - done_n
                eta_m = (rate_s * rem) / 60.0
                print(f"[{done_n:3d}/{len(jobs)}] {stem:40s} ({dt_s:5.1f}s) | {info} | wall {wall_m:5.1f}m | ETA {eta_m:5.1f}m",
                      flush=True)
    print(f"=== STAGE COMPLETE: {len(jobs)} FOPI jobs finished in {(time.time()-t0_all)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
