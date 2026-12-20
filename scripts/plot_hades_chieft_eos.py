#!/usr/bin/env python3
"""
Plot N3LO Chiral EFT (chiEFT) vs SM and HM Nuclear Matter Equations of State
(SNM E/A, Symmetry Energy E_sym, Pure Neutron Matter E_PNM vs Drischler et al. N3LO bands)
and HADES Au+Au 1.23 AGeV Isospin-Sensitive Ratios (pi-/pi+ and t/3He vs Centrality).
"""
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_chieft")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hades_eos_utils import HBARC, LAM_DEFAULT as LAM, MN, RHO0, ekin_fermi, pair_fmd, save_fig as save_fig_dirs

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "output" / "hades_auau1230_centrality"
ASSETS_DIR = ROOT / "assets"

C_MD = -0.102


def eval_eos_curves(K0_mev, spot_gev, gam_sym, c_iso_gev, u_grid):
    def snm_kmp(u):
        pF = HBARC * (1.5 * math.pi**2 * RHO0 * u) ** (1.0 / 3.0)
        return ekin_fermi(pF) + 0.5 * C_MD * u * pair_fmd(pF, pF)

    h = 1e-4
    e0, ep, em = snm_kmp(1.0), snm_kmp(1.0 + h), snm_kmp(1.0 - h)
    de, d2e = (ep - em) / (2 * h), (ep - 2 * e0 + em) / (h * h)
    denom = e0 - (-0.0160) - de
    sig = (K0_mev * 1e-3 / 9.0 - d2e) / denom
    bsk = ((sig + 1) / (sig - 1)) * denom
    ask = -2.0 * (de + (sig / (sig + 1)) * bsk)

    esnm, esym = [], []
    for u in u_grid:
        e_s = (snm_kmp(u) + 0.5 * ask * u + (bsk / (sig + 1)) * (u**sig)) * 1e3
        esnm.append(e_s)

        def asym_k(dlt):
            fn, fp = 0.5 * (1 + dlt), 0.5 * (1 - dlt)
            pFn = HBARC * (3 * math.pi**2 * RHO0 * u * fn) ** (1 / 3)
            pFp = HBARC * (3 * math.pi**2 * RHO0 * u * fp) ** (1 / 3)
            e = fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp)
            e += 0.5 * u * ((C_MD + c_iso_gev) * (fn * fn * pair_fmd(pFn, pFn) + fp * fp * pair_fmd(pFp, pFp))
                            + 2 * (C_MD - c_iso_gev) * fn * fp * pair_fmd(pFn, pFp))
            return e

        e_sym = ((asym_k(0.02) - asym_k(0.0)) / 0.0004 + spot_gev * (u**gam_sym)) * 1e3
        esym.append(e_sym)
    esnm, esym = np.array(esnm), np.array(esym)
    return esnm, esym, esnm + esym


def main():
    summary = json.load(open(OUT_DIR / "hades_analysis_summary.json"))["models"]
    u = np.linspace(0.10, 2.80, 65)
    snm_sm, sym_sm, pnm_sm = eval_eos_curves(215.0, 0.0185, 1.0, 0.0, u)
    snm_hm, sym_hm, pnm_hm = eval_eos_curves(380.0, 0.0185, 1.0, 0.0, u)
    snm_ch, sym_ch, pnm_ch = eval_eos_curves(240.0, 0.01326, 0.3821, 0.0080, u)

    # Drischler et al. (PRL 122, 042501; PRC 102, 054315; PRL 125, 202702) N3LO 1-sigma bands up to 2.0 rho_0
    u_eft = np.linspace(0.25, 2.00, 40)
    snm_eft_c = -16.0 + 0.5 * (238.0 / 9.0) * (u_eft - 1.0) ** 2 + 3.2 * (u_eft - 1.0) ** 3
    snm_eft_e = 0.7 + 4.8 * (np.maximum(0.0, u_eft - 0.8) ** 2.1)
    sym_eft_c = 31.7 + (59.8 / 3.0) * (u_eft - 1.0) + (-65.0 / 18.0) * (u_eft - 1.0) ** 2
    sym_eft_e = 0.8 + 1.1 * np.abs(u_eft - 0.7) + 4.5 * (np.maximum(0.0, u_eft - 1.0) ** 2.0)
    pnm_eft_c = snm_eft_c + sym_eft_c
    pnm_eft_e = np.hypot(snm_eft_e, sym_eft_e)

    plt.rcParams.update({"font.size": 9.4, "axes.titlesize": 10.4, "axes.labelsize": 9.6,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.23)
    fig.suptitle(r"N$^3$LO Chiral EFT ($\chi$EFT) vs. SM & HM Equations of State and HADES $1.23\;A$GeV Isospin Observables",
                 fontsize=12.0, fontweight="bold", y=0.965)

    # (a) SNM & PNM E/A(rho/rho_0)
    ax = axes[0]
    ax.fill_between(u_eft, snm_eft_c - snm_eft_e, snm_eft_c + snm_eft_e, color="#16a34a", alpha=0.22, label=r"N$^3$LO $\chi$EFT Band (Drischler+)")
    ax.fill_between(u_eft, pnm_eft_c - pnm_eft_e, pnm_eft_c + pnm_eft_e, color="#16a34a", alpha=0.22)
    for arr, col, ls, lbl in [(snm_ch, "#059669", "-", r"$\chi$EFT ($K_0=240, L=59.8$)"),
                              (snm_sm, "#dc2626", "-.", r"SM ($K_0=215, L=93.0$)"),
                              (snm_hm, "#2563eb", "--", r"HM ($K_0=380, L=93.0$)")]:
        ax.plot(u, arr, color=col, ls=ls, lw=2.1, label=lbl)
    for arr, col, ls in [(pnm_ch, "#059669", "-"), (pnm_sm, "#dc2626", "-."), (pnm_hm, "#2563eb", "--")]:
        ax.plot(u, arr, color=col, ls=ls, lw=1.9)
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax.axvline(1.0, color="#94a3b8", lw=0.8, ls=":")
    ax.text(1.45, 52, "Pure Neutron Matter\n(PNM)", fontsize=8.6, fontweight="bold", color="#1e293b")
    ax.text(1.55, -13, "Symmetric Matter\n(SNM)", fontsize=8.6, fontweight="bold", color="#1e293b")
    ax.set_xlim(0.15, 2.65); ax.set_ylim(-20, 82)
    ax.set_xlabel(r"Reduced Baryon Density $\rho / \rho_0$"); ax.set_ylabel("Energy per Nucleon $E/A$ [MeV]")
    ax.set_title(r"(a) Cold SNM & PNM Equations of State")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True); ax.grid(alpha=0.26)

    # (b) Symmetry Energy E_sym(rho/rho_0)
    ax = axes[1]
    ax.fill_between(u_eft, sym_eft_c - sym_eft_e, sym_eft_c + sym_eft_e, color="#16a34a", alpha=0.22,
                    label=r"N$^3$LO $\chi$EFT: $E_{\rm sym}=31.7\pm 1.1, L=59.8\pm 4.1$ MeV")
    ax.plot(u, sym_ch, color="#059669", ls="-",  lw=2.2, label=r"$\chi$EFT ($E_{\rm sym}=31.7, L=59.8$ MeV, $m_n^*>m_p^*$)")
    ax.plot(u, sym_sm, color="#dc2626", ls="--", lw=1.9, label=r"SM / HM ($E_{\rm sym}=34.1, L=93.0$ MeV)")
    ax.axvline(1.0, color="#94a3b8", lw=0.8, ls=":")
    ax.set_xlim(0.15, 2.65); ax.set_ylim(8, 86)
    ax.set_xlabel(r"Reduced Baryon Density $\rho / \rho_0$"); ax.set_ylabel(r"Symmetry Energy $E_{\rm sym}(\rho)$ [MeV]")
    ax.set_title(r"(b) Density Dependence of Symmetry Energy")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True); ax.grid(alpha=0.26)

    # (c) Isospin Ratios pi-/pi+ and t/3He vs Centrality at 1.23 AGeV
    ax = axes[2]
    cks = ["c00_10", "c10_20", "c20_30", "c30_40"]
    cx = [5, 15, 25, 35]
    for mkey, col, ls, lbl in [("chieft_aniso_on", "#059669", "-", r"$\chi$EFT ($L=59.8$)"),
                               ("sm_aniso_on", "#dc2626", "-.", r"SM ($L=93.0$)"),
                               ("hm_aniso_on", "#2563eb", "--", r"HM ($L=93.0$)")]:
        if mkey not in summary:
            continue
        pim_pip = [summary[mkey]["centrality"][c]["yields"]["pi-"] / max(1e-6, summary[mkey]["centrality"][c]["yields"]["pi+"]) for c in cks]
        t_he3   = [summary[mkey]["centrality"][c]["yields"]["t"] / max(1e-6, summary[mkey]["centrality"][c]["yields"]["3He"]) for c in cks]
        ax.plot(cx, pim_pip, color=col, ls=ls, marker="o", ms=5.5, lw=2.0, label=rf"$\pi^-/\pi^+$: {lbl}")
        ax.plot(cx, t_he3,   color=col, ls=ls, marker="^", ms=5.5, lw=1.8, mfc="white", mew=1.4, label=rf"$t/{{}}^3\mathrm{{He}}$: {lbl}")
    ax.set_xticks(cx); ax.set_xticklabels(["0-10%", "10-20%", "20-30%", "30-40%"])
    ax.set_xlim(0, 40); ax.set_ylim(1.2, 2.75)
    ax.set_xlabel("HADES Centrality Class"); ax.set_ylabel("Isospin Yield Ratio")
    ax.set_title(r"(c) Isospin Ratios $\pi^-/\pi^+$ & $t/{}^3\mathrm{He}$ vs. Centrality")
    ax.legend(loc="lower right", fontsize=7.6, ncol=2, frameon=True); ax.grid(alpha=0.26)

    save_fig_dirs(fig, "hades_chieft_eos_and_isospin.png", [ASSETS_DIR], dpi=220)
    print("Saved hades_chieft_eos_and_isospin.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
