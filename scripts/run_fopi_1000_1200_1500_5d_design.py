#!/usr/bin/env python3
"""
Run 18 Space-Filling 5D Pure-EOS GPU QMD + 4D Deterministic Signed Cooper-Frye Trajectories
Across FOPI Au+Au at 1.0, 1.2, and 1.5 AGeV (Semi-Central 0.25 < b_0 < 0.45):
  - Same 18 5D design points (chieft, sm, hm + ks00..ks14) as the HADES 1.23 AGeV study
  - 100^3 spatial grid (dx = 0.50 fm, box = 50.0 fm), 12-pt persistent 6D-Wigner HCGF
  - Pratt-Torrieri viscous shear anisotropy ON, full spectator box exit (t_max = 61-69 fm/c)
  - 2 equal-b^2 Glauber strata x 84 QMD events (168 events/energy = 504 events/EoS, 2,016 Wigner clouds/energy)
  - Saves binary .cfsf freeze-out surfaces AND streaming Deterministic Signed CF (--cf-mode integrate) grids
"""
from __future__ import annotations

import json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, FO_EVERY, GRID_N, KSYM_DIR, N_FR, SUBSTEPS, WIGNER_SAMPLES

FOPI_5D_DIR = ROOT / "output" / "fopi_1000_1200_1500_5d_ksym"
B_MAX_AUAU = 1.15 * 2.0 * (197.0 ** (1.0 / 3.0))  # 13.3854 fm (FOPI Nucl. Phys. A 876 (2012) 1)
B_LO_FOPI = 0.25 * B_MAX_AUAU                     # 3.3464 fm
B_HI_FOPI = 0.45 * B_MAX_AUAU                     # 6.0234 fm
N_SUB_B = 2
NEV_PER_SUB = 84                                  # 3 x 28 SMs on RTX 3060 -> 168 events/energy (504 events/EoS)

# Spectator box-exit schedules (dt = 0.20 fm/c) for [-25, +25]^3 fm^3 box
FOPI_ENERGY_SCHED = [
    (1000, 344, 0.20),  # 1.0 AGeV: t_max = 68.8 fm/c
    (1200, 328, 0.20),  # 1.2 AGeV: t_max = 65.6 fm/c
    (1500, 306, 0.20),  # 1.5 AGeV: t_max = 61.2 fm/c
]


def build_18_eos_specs() -> list[tuple[str, dict]]:
    specs = [
        ("chieft", {"preset_only": "chieft"}),
        ("sm",     {"preset_only": "sm"}),
        ("hm",     {"preset_only": "hm"}),
    ]
    meta = json.load(open(KSYM_DIR / "ksym5d_design_metadata.json", "r", encoding="utf-8"))
    for dtag, dm in sorted(meta.items()):
        specs.append((dtag, dm))
    return specs


def run_fopi_stratum(dtag: str, dm: dict, elab: int, steps: int, dt_fm: float,
                     k: int, b_k: float, nev: int, seed: int) -> tuple[Path, Path, float, bool]:
    FOPI_5D_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{dtag}_e{elab:04d}_c2_s{k}"
    surf_fp = FOPI_5D_DIR / f"{stem}.cfsf"
    grid_fp = FOPI_5D_DIR / f"{stem}.integrate_ov1.json"
    if surf_fp.exists() and surf_fp.stat().st_size >= 96 and grid_fp.exists() and grid_fp.stat().st_size > 128:
        return surf_fp, grid_fp, 0.0, True

    eos_args = ["--eos", dm["preset_only"]] if "preset_only" in dm else [
        "--eos", "chieft", "--k0-mev", f"{dm['K0_mev']:.2f}", "--q0-mev", f"{dm['Q0_mev']:.2f}",
        "--cmd-mev", f"{dm['C_md_mev']:.3f}", "--esym-mev", f"{dm['Esym_mev']:.3f}",
        "--lsym-mev", f"{dm['L_mev']:.2f}", "--ksym-mev", f"{dm['Ksym_mev']:.2f}",
        "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}",
    ]
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b_k:.4f}",
        "--nevents", str(nev), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(SUBSTEPS),
        *eos_args,
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", str(FO_EVERY), "--seed", str(seed),
        "--out-surface", str(surf_fp), "--out-cf-grid", str(grid_fp),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    (FOPI_5D_DIR / f"{stem}.log").write_text(res.stdout)
    return surf_fp, grid_fp, time.time() - t0, False


def main():
    specs = build_18_eos_specs()
    jobs = []
    for e_idx, (dtag, dm) in enumerate(specs):
        for elab, steps, dt_fm in FOPI_ENERGY_SCHED:
            for k in range(N_SUB_B):
                b_k = math.sqrt(B_LO_FOPI ** 2 + ((k + 0.5) / N_SUB_B) * (B_HI_FOPI ** 2 - B_LO_FOPI ** 2))
                seed = 20390000 + e_idx * 2000 + elab + k * 79
                jobs.append((dtag, dm, elab, steps, dt_fm, k, b_k, NEV_PER_SUB, seed))

    print(f"=== Running {len(jobs)} FOPI (1.0, 1.2, 1.5 AGeV) 100^3 Wigner + Deterministic Signed CF GPU Batches ===", flush=True)
    t0_all = time.time()
    ran_n, run_sec = 0, 0.0
    for idx, jb in enumerate(jobs, 1):
        stem = f"{jb[0]}_e{jb[2]:04d}_c2_s{jb[5]}"
        _, _, dt_s, cached = run_fopi_stratum(*jb)
        if cached:
            print(f"[{idx:3d}/{len(jobs)}] {stem:42s} -> CACHED", flush=True)
        else:
            ran_n += 1; run_sec += dt_s
            rem = len(jobs) - idx
            eta_m = ((run_sec / ran_n) * rem) / 60.0
            print(f"[{idx:3d}/{len(jobs)}] {stem:42s} (E={jb[2]} AMeV, b={jb[6]:.3f} fm, nev={jb[7]}) "
                  f"in {dt_s:5.1f}s | wall {(time.time()-t0_all)/60.0:5.1f}m | ETA {eta_m:5.1f}m", flush=True)
    print(f"=== ALL {len(jobs)} FOPI 1.0/1.2/1.5 AGeV 5D GPU BATCHES COMPLETE in {(time.time()-t0_all)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
