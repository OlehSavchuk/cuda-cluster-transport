#!/usr/bin/env python3
"""
Run 6 additional space-filling GPU QMD + 4D Cooper-Frye EOS design points across (K_0, L)
for all 4 HADES centrality classes (0-10%, 10-20%, 20-30%, 30-40%), each outputting paired
Pratt-Torrieri Anisotropy ON (alpha_aniso=1) and Isotropic OFF (alpha_aniso=0) CTRP tables.
Combined with the 3 high-statistics anchor EOS runs (SM, chiEFT, HM), this forms an 18-point
3D microscopic GPU design across (K_0 in [185, 380] MeV, L in [48, 106] MeV, alpha_aniso in [0, 1]).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import solve_symmetry_at_cmd

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
DESIGN_DIR = ROOT / "output" / "hades_auau1230_bayes_design"

C_MD, LAM = -0.102, 0.560
ELAB_AMEV, STEPS, DT_FM, SUBSTEPS, N_FR = 1230.0, 220, 0.20, 2, 0.020

# HADES Glauber Table 4 <b_Glauber> [fm] for each centrality class
CENT_B = [
    ("c00_10", "0-10%",  3.130, 140, 25),
    ("c10_20", "10-20%", 5.700, 140, 25),
    ("c20_30", "20-30%", 7.370, 190, 30),
    ("c30_40", "30-40%", 8.710, 140, 25),
]

# 6 new space-filling (tag, K0_mev, L_mev) points supplementing sm(215,93), chieft(240,59.8), hm(380,93)
NEW_EOS_POINTS = [
    ("d03_k185_l58",  185.0,  58.0),
    ("d04_k195_l106", 195.0, 106.0),
    ("d05_k240_l93",  240.0,  93.0),
    ("d06_k275_l48",  275.0,  48.0),
    ("d07_k295_l76",  295.0,  76.0),
    ("d08_k345_l56",  345.0,  56.0),
]


def solve_symmetry_cli_params(L_mev: float):
    """Map target symmetry slope L [MeV] smoothly along the chiEFT(59.8)->SM(93.0) nuclear-structure line."""
    return solve_symmetry_at_cmd(L_mev, C_MD, LAM)


def main():
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    jobs = []
    for d_idx, (dtag, k0, L_t) in enumerate(NEW_EOS_POINTS):
        esym_mev, c_iso_mev, gam_sym = solve_symmetry_cli_params(L_t)
        meta[dtag] = {"K0_mev": k0, "L_mev": L_t, "Esym_mev": round(esym_mev, 3),
                      "C_md_iso_mev": round(c_iso_mev, 3), "gamma_sym": round(gam_sym, 5)}
        for c_tag, c_lbl, b_fm, nev, m_ov in CENT_B:
            seed = 20269000 + d_idx * 500 + int(round(b_fm * 100))
            jobs.append((dtag, k0, L_t, esym_mev, c_iso_mev, gam_sym, c_tag, c_lbl, b_fm, nev, m_ov, seed))

    json.dump(meta, open(DESIGN_DIR / "design_metadata.json", "w"), indent=2)
    print(f"=== HADES Bayesian EOS Design: {len(jobs)} Paired GPU QMD+4D-CF Batches ===", flush=True)
    t0_all = time.time()
    for idx, (dtag, k0, L_t, esym, c_iso, gam, c_tag, c_lbl, b_fm, nev, m_ov, seed) in enumerate(jobs, 1):
        stem = f"{dtag}_{c_tag}"
        ctrp_on = DESIGN_DIR / f"{stem}.aniso_on.ctrp"
        ctrp_off = DESIGN_DIR / f"{stem}.aniso_off.ctrp"
        if ctrp_on.exists() and ctrp_off.exists() and ctrp_on.stat().st_size > 1024 and ctrp_off.stat().st_size > 1024:
            print(f"[{idx:2d}/{len(jobs)}] {stem:20s} -> CACHED", flush=True)
            continue
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_fm:.4f}",
            "--nevents", str(nev), "--box", "68.0", "--grid", "56",
            "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            "--eos", "chieft", "--k0-mev", f"{k0:.2f}", "--esym-mev", f"{esym:.3f}",
            "--md-iso-mev", f"{c_iso:.3f}", "--sym-gamma", f"{gam:.5f}",
            "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", str(m_ov), "--anisotropy", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", "2", "--seed", str(seed),
            "--out-particles", str(ctrp_on), "--out-particles-iso", str(ctrp_off),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        (DESIGN_DIR / f"{stem}.log").write_text(res.stdout)
        print(f"[{idx:2d}/{len(jobs)}] {stem:20s} (K0={k0:.0f}, L={L_t:.0f}, {c_lbl:6s}) "
              f"in {time.time()-t0:5.1f}s (wall {time.time()-t0_all:6.1f}s)", flush=True)
    print(f"=== ALL {len(jobs)} BAYESIAN DESIGN BATCHES COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
