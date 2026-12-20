#!/usr/bin/env python3
"""
8D Nuclear EoS + Full Saturating Lorentzian MDI Bayesian Inference for the Best-Case
Danielewicz (Low rho) <-> UrQMD (High rho) Cross-Section Interpolation (u_c = 1.05):
  - Reads the 168 400-event simulations from output/fopi_0400_to_1500_8d_mdi_uc105_400ev/
  - Runs Full, Clusters-Only (No-Protons), Flat-Likelihood, and Prior 8D Goodman-Weare MCMC
  - Saves 5 strictly pure-FOPI figures under fopi_8d_uc105_mdi_*.png (preserving dan_only figures)
  - Prints exact comparison of u_c = 1.05 vs. Danielewicz-only 8D posteriors and Birge s^2.
"""
from __future__ import annotations

import json, os, shutil, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_and_plot_fopi_8d_mdi_bayesian as b8
from fopi_8d_mdi_surrogate import FOPI_8D_DIR as DAN_8D_DIR, PARAM_NAMES_8D, Fast8DEosSurrogate
from plot_extracted_8d_eos_esym_and_mdi import plot_extracted_suite
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR

UC105_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_uc105_400ev"

FIG_RENAME_MAP = [
    ("fopi_8d_mdi_corner_full.png",               "fopi_8d_uc105_mdi_corner_full.png"),
    ("fopi_8d_mdi_optical_potential_and_eos.png", "fopi_8d_uc105_mdi_optical_potential_and_eos.png"),
    ("fopi_8d_mdi_excitation_functions.png",      "fopi_8d_uc105_mdi_excitation_functions.png"),
    ("fopi_8d_mdi_6energy_v1_profiles.png",       "fopi_8d_uc105_mdi_6energy_v1_profiles.png"),
    ("fopi_8d_mdi_6energy_v2_profiles.png",       "fopi_8d_uc105_mdi_6energy_v2_profiles.png"),
]


def main():
    # Back up the dan_only figures first so neither set overwrites the other
    backups = {}
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        for old_n, _ in FIG_RENAME_MAP:
            fp = d / old_n
            if fp.exists():
                backups[fp] = fp.read_bytes()

    b8.FOPI_8D_DIR = UC105_DIR
    b8.main()

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        for old_n, new_n in FIG_RENAME_MAP:
            src = d / old_n
            if src.exists():
                shutil.copy2(src, d / new_n)
                print(f"Exported {d / new_n}")
    for fp, raw in backups.items():
        fp.write_bytes(raw)

    plot_extracted_suite(UC105_DIR, "fopi_8d_uc105_extracted_eos_esym_and_mdi_meanfield.png",
                         "FOPI 0.4–1.5 $A$GeV, $u_c=1.05$ Danielewicz–UrQMD XS")

    # Compare u_c = 1.05 vs dan_only 8D posteriors & derived P(2n0), E_sym(2n0)
    surr = Fast8DEosSurrogate()
    ch_uc = np.load(UC105_DIR / "mcmc8d_fopi_04_15_full.npy")
    ch_dt = np.load(UC105_DIR / "mcmc8d_fopi_04_15_no_protons.npy")
    sum_uc = json.load(open(UC105_DIR / "fopi_8d_mdi_summary.json"))
    sum_dan = json.load(open(DAN_8D_DIR / "fopi_8d_mdi_summary.json"))

    print("\n=== Side-by-Side 8D Posterior Median Comparison: u_c = 1.05 vs. Danielewicz-Only ===")
    for nm in PARAM_NAMES_8D:
        su = sum_uc["fopi_8d_full"][nm]
        sd = sum_dan["fopi_8d_full"][nm]
        print(f"  {nm:12s} | u_c=1.05: {su['median']:8.3f} (+{su['err_hi']:.3f}/-{su['err_lo']:.3f}) "
              f"| dan_only: {sd['median']:8.3f} (+{sd['err_hi']:.3f}/-{sd['err_lo']:.3f})")

    rng = np.random.default_rng(19)
    sf = ch_uc[rng.choice(len(ch_uc), 1500, replace=False)]
    sdt = ch_dt[rng.choice(len(ch_dt), 1500, replace=False)]
    _, pf, _ = surr.eval_snm_batch(sf)
    _, pdt, _ = surr.eval_snm_batch(sdt)
    esf, _ = surr.eval_esym_batch(sf)
    iu2 = int(np.argmin(np.abs(surr.u_grid - 2.0)))
    iu25 = int(np.argmin(np.abs(surr.u_grid - 2.5)))
    is2 = int(np.argmin(np.abs(surr.u_sym - 2.0)))
    print(f"  P_SNM(2.0 n0) [u_c=1.05]: Full = {np.median(pf[:, iu2]):.2f} (+{np.percentile(pf[:, iu2],84)-np.median(pf[:, iu2]):.2f}/-{np.median(pf[:, iu2])-np.percentile(pf[:, iu2],16):.2f}) | No-Protons = {np.median(pdt[:, iu2]):.2f} MeV/fm^3")
    print(f"  P_SNM(2.5 n0) [u_c=1.05]: Full = {np.median(pf[:, iu25]):.2f} | No-Protons = {np.median(pdt[:, iu25]):.2f} MeV/fm^3")
    print(f"  E_sym(2.0 n0) [u_c=1.05]: Full = {np.median(esf[:, is2]):.1f} MeV")


if __name__ == "__main__":
    main()
