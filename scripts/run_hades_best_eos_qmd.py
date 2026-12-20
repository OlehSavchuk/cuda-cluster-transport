#!/usr/bin/env python3
"""
Run High-Statistics GPU QMD + 4D Cooper-Frye Verification Simulations at the Thermal-Window
(u_t0 < 1.0, |y_0| < 0.5) Bayesian Best-Fit Equations of State Across All 4 HADES Centralities:
  1. best_ext : 5D Extended-Skyrme Best EOS (K_0, Q_0, m*_0/m_N, L, alpha_aniso) [with N3LO chiEFT L prior]
  2. best_min : 3D Minimal-Skyrme Best EOS  (K_0, L, alpha_aniso)                [with N3LO chiEFT L prior]
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import cmd_from_mstar_ratio, solve_symmetry_at_cmd
from hades_thermal_ut0_utils import THERM_DIR

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
ELAB_AMEV, STEPS, DT_FM, SUBSTEPS, N_FR = 1230.0, 220, 0.20, 2, 0.020

# 2 equal-b^2 Glauber strata per centrality class (extra high statistics on 20-30% for triple-differential & v2'')
CENTRALITIES = [
    ("c00_10", "0-10%",  0.00, 4.70, 2, 160, 25),
    ("c10_20", "10-20%", 4.70, 6.60, 2, 160, 25),
    ("c20_30", "20-30%", 6.60, 8.10, 2, 260, 35),
    ("c30_40", "30-40%", 8.10, 9.30, 2, 160, 25),
]


def main():
    with open(THERM_DIR / "thermal_bayesian_summary.json", "r", encoding="utf-8") as f:
        tsum = json.load(f)

    st5 = tsum["ext5_chieft"]["stats"]
    k0_5 = float(st5["K0_mev"]["median"])
    q0_5 = float(st5["Q0_mev"]["median"])
    ms_5 = float(st5["mstar_ratio"]["median"])
    L_5  = float(st5["L_mev"]["median"])
    al_5 = float(st5["alpha_aniso"]["median"])
    cmd5_gev = cmd_from_mstar_ratio(ms_5)
    esym5, ciso5, gam5 = solve_symmetry_at_cmd(L_5, cmd5_gev)

    st3 = tsum["min3_chieft"]["stats"]
    k0_3 = float(st3["K0_mev"]["median"])
    L_3  = float(st3["L_mev"]["median"])
    al_3 = float(st3["alpha_aniso"]["median"])
    esym3, ciso3, gam3 = solve_symmetry_at_cmd(L_3, -0.102)

    eos_runs = [
        ("best_ext", True,  k0_5, q0_5, cmd5_gev * 1e3, esym5, ciso5, gam5, al_5),
        ("best_min", False, k0_3, 0.0,  -102.0,         esym3, ciso3, gam3, al_3),
    ]
    run_meta = {
        "best_ext": {"K0_mev": k0_5, "Q0_mev": q0_5, "mstar_ratio": ms_5, "L_mev": L_5,
                     "alpha_aniso": al_5, "C_md_mev": cmd5_gev * 1e3, "Esym_mev": esym5,
                     "C_md_iso_mev": ciso5, "gamma_sym": gam5},
        "best_min": {"K0_mev": k0_3, "L_mev": L_3, "alpha_aniso": al_3,
                     "C_md_mev": -102.0, "Esym_mev": esym3, "C_md_iso_mev": ciso3, "gamma_sym": gam3},
    }
    with open(THERM_DIR / "best_eos_qmd_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    jobs = []
    for e_idx, e_spec in enumerate(eos_runs):
        etag = e_spec[0]
        for c_tag, c_lbl, b_lo, b_hi, n_sub, nev, m_ov in CENTRALITIES:
            for k in range(n_sub):
                b_k = math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo))
                seed = 20267700 + e_idx * 1000 + int(round(b_lo * 100)) + k * 41
                jobs.append((e_spec, c_tag, c_lbl, k, b_k, nev, m_ov, seed))

    print(f"=== Running {len(jobs)} Paired GPU QMD+4D-CF Batches for Bayesian Best EOS ===", flush=True)
    t0_all = time.time()
    for idx, (e_spec, c_tag, c_lbl, k, b_k, nev, m_ov, seed) in enumerate(jobs, 1):
        etag, is_ext, k0, q0, cmd_mev, esym, ciso, gam, _ = e_spec
        stem = f"{etag}_{c_tag}_s{k}"
        ctrp_on = THERM_DIR / f"{stem}.aniso_on.ctrp"
        ctrp_off = THERM_DIR / f"{stem}.aniso_off.ctrp"
        if ctrp_on.exists() and ctrp_off.exists() and ctrp_on.stat().st_size > 1024 and ctrp_off.stat().st_size > 1024:
            print(f"[{idx:2d}/{len(jobs)}] {stem:20s} -> CACHED", flush=True)
            continue
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_k:.4f}",
            "--nevents", str(nev), "--box", "68.0", "--grid", "56",
            "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            "--eos", "chieft", "--k0-mev", f"{k0:.2f}", "--cmd-mev", f"{cmd_mev:.3f}",
            "--esym-mev", f"{esym:.3f}", "--md-iso-mev", f"{ciso:.3f}", "--sym-gamma", f"{gam:.5f}",
            "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", str(m_ov), "--anisotropy", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", "2", "--seed", str(seed),
            "--out-particles", str(ctrp_on), "--out-particles-iso", str(ctrp_off),
        ]
        if is_ext:
            cmd.extend(["--q0-mev", f"{q0:.2f}"])
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        (THERM_DIR / f"{stem}.log").write_text(res.stdout)
        print(f"[{idx:2d}/{len(jobs)}] {stem:20s} (b={b_k:.3f} fm, nev={nev}x{m_ov}) "
              f"in {time.time()-t0:5.1f}s (wall {time.time()-t0_all:6.1f}s)", flush=True)
    print(f"=== ALL {len(jobs)} BAYESIAN BEST-EOS GPU BATCHES COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
