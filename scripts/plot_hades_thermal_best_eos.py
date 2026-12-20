#!/usr/bin/env python3
"""
Plot Figure 1: HADES Au+Au (1.23 AGeV) Centrality Dependence (0-10%..30-40%) of
dv1/dy_0|_{y_0=0}, v_2|_{y_0=0}, and v_2'' = d^2 v_2 / dy_0^2|_{y_0=0} Strictly in
Thermal Mass-Scaled Windows (u_t0 < 1.0, |y_0| < 0.5) for Bayesian Best EOS vs. Data.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_th1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import FIG8_SLICES, SPECIES_INFO, THERM_DIR, U_PROJ, fit_hep_slice_y0
from run_hades_ext_skyrme_mcmc import UniversalKrigingGP5D

ASSETS_DIR = ROOT / "assets"
CKS = ["c00_10", "c10_20", "c20_30", "c30_40"]
CX = np.array([5.0, 15.0, 25.0, 35.0])
CLBLS = ["0-10%", "10-20%", "20-30%", "30-40%"]


def build_posterior_bands_5d():
    """Evaluate 68% GP posterior predictive bands across centralities for (fig10_th, ut0_matched)."""
    with open(THERM_DIR / "thermal_design_cache.json", "r", encoding="utf-8") as f:
        rows = json.load(f)
    ch5 = np.load(THERM_DIR / "mcmc5_thermal_chieft.npy")
    rng = np.random.default_rng(202699)
    sub = ch5[rng.choice(len(ch5), size=min(450, len(ch5)), replace=False)]
    X5 = np.array([r["theta5"] for r in rows])

    bands = {}
    for sec in ("fig10_th", "ut0_matched"):
        bands[sec] = {}
        for sp in ("p", "d", "t"):
            bands[sec][sp] = {}
            wtags = ["pooled"] if sec == "ut0_matched" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for wtag in wtags:
                bands[sec][sp][wtag] = {}
                for obs in ("dv1_dy0", "v2", "d2v2_dy02"):
                    lo_l, hi_l = [], []
                    for ck in CKS:
                        y = np.array([
                            (r["cent"][ck][sec][sp][obs][0] if sec == "ut0_matched" else r["cent"][ck][sec][sp][wtag][obs][0])
                            if (r["cent"][ck][sec][sp][obs][0] if sec == "ut0_matched" else r["cent"][ck][sec][sp][wtag][obs][0]) is not None
                            else np.nan
                            for r in rows
                        ], dtype=float)
                        e = np.array([
                            (r["cent"][ck][sec][sp][obs][1] if sec == "ut0_matched" else r["cent"][ck][sec][sp][wtag][obs][1])
                            if (r["cent"][ck][sec][sp][obs][1] if sec == "ut0_matched" else r["cent"][ck][sec][sp][wtag][obs][1]) is not None
                            else np.nan
                            for r in rows
                        ], dtype=float)
                        gp = UniversalKrigingGP5D(X5, y, e)
                        mu, _ = gp.predict(sub)
                        lo_l.append(float(np.percentile(mu, 16)))
                        hi_l.append(float(np.percentile(mu, 84)))
                    bands[sec][sp][wtag][obs] = (lo_l, hi_l)
    return bands


def main():
    with open(THERM_DIR / "thermal_best_eos_analysis.json", "r", encoding="utf-8") as f:
        ab = json.load(f)
    bmeta = ab["metadata"]["best_ext"]
    mmeta = ab["metadata"]["best_min"]
    mods = ab["models"]
    bands = build_posterior_bands_5d()

    # Load official HADES Fig. 10 thermal (u_t0 < 1.0) experimental curves
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    exp_f10 = {"dv1_dy0": {}, "v2": {}}
    for fn, obs in [("figure_10_v1_centrality.yaml", "dv1_dy0"), ("figure_10_v2_centrality.yaml", "v2")]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue
            wtag = "pt_06_09" if is_low else "pt_15_18"
            exp_f10[obs].setdefault(sp, {})[wtag] = ent["points"]

    # Official HADES 20-30% pooled thermal-peak (u_t0 in [0.35, 0.82], |y_0| < 0.5) points from Fig. 8
    exp_match_20_30 = {}
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        mass = SPECIES_INFO[sp][2]
        acc = {"dv1_dy0": [], "v2": [], "d2v2_dy02": []}
        for qstr, plo, phi in FIG8_SLICES[sp]:
            ut0_c = (0.5 * (plo + phi) / mass) / U_PROJ
            if qstr in h1 and qstr in h2 and 0.35 <= ut0_c <= 0.82:
                s1, e1, v20, ev20, d2, ed2 = fit_hep_slice_y0(h1[qstr], h2[qstr], 0.50)
                acc["dv1_dy0"].append((s1, e1))
                acc["v2"].append((v20, ev20))
                acc["d2v2_dy02"].append((d2, ed2))
        exp_match_20_30[sp] = {}
        for k, pairs in acc.items():
            ws = [1.0 / max(e * e, 1e-6) for _, e in pairs]
            exp_match_20_30[sp][k] = (sum(w * v for w, (v, _) in zip(ws, pairs)) / sum(ws), math.sqrt(1.0 / sum(ws)))

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.2, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 11.8), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.835, bottom=0.060, wspace=0.20, hspace=0.21)
    fig.suptitle(
        rf"Bayesian Best EOS vs. HADES Au+Au ($1.23\;A$GeV) in Thermal Mass-Scaled Windows ($u_{{t0}} < 1.0,\;|y_0| < 0.5$)"
        "\n"
        rf"Best 5D Ext-Skyrme: $K_0={bmeta['K0_mev']:.0f}$ MeV, $Q_0={bmeta['Q0_mev']:.0f}$ MeV, "
        rf"$m^*_0/m_N={bmeta['mstar_ratio']:.3f}$, $L={bmeta['L_mev']:.1f}$ MeV, $\alpha_{{\rm aniso}}={bmeta['alpha_aniso']:.2f}$ "
        rf"| Best 3D Min-Skyrme: $K_0={mmeta['K0_mev']:.0f}$ MeV",
        fontsize=11.4, fontweight="bold", y=0.972,
    )

    sp_cols = [
        ("p", r"Protons ($p,\;A=1$)", "#0f766e", r"$0.6<p_T<0.9$ ($u_{t0}\approx 0.90$)"),
        ("d", r"Deuterons ($d,\;A=2$)", "#1d4ed8", r"$0.6<p_T<0.9$ ($u_{t0}\approx 0.49$)"),
        ("t", r"Tritons ($t,\;A=3$)", "#dc2626", r"$0.6<p_T<0.9$ ($u_{t0}\approx 0.33$) & $1.5<p_T<1.8$ ($u_{t0}\approx 0.73$)"),
    ]
    row_specs = [
        ("dv1_dy0",   r"Slope $dv_1 / dy_0|_{y_0=0}$ ($|y_0|<0.5$)",        "fig10_th"),
        ("v2",        r"Midrapidity $v_2|_{y_0=0}$ ($|y_0|<0.18$)",         "fig10_th"),
        ("d2v2_dy02", r"Curvature $v_2'' = d^2 v_2 / dy_0^2|_{y_0=0}$ ($|y_0|<0.5$)", "ut0_matched"),
    ]
    mod_lines = [
        ("best_ext",     "#059669", "-",  2.4, "Best 5D Ext-Skyrme QMD"),
        ("best_min",     "#2563eb", "--", 1.9, "Best 3D Min-Skyrme QMD"),
        ("best_ext_iso", "#059669", ":",  1.8, "Best 5D Ext-Skyrme (Aniso OFF)"),
        ("hm",           "#b91c1c", "-.", 1.65, r"Stiff HM ($K_0=380$ MeV)"),
    ]

    for r_idx, (obs, ylabel, sec) in enumerate(row_specs):
        for c_idx, (sp, sp_title, sp_col, win_note) in enumerate(sp_cols):
            ax = axes[r_idx, c_idx]
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["pooled"] if sec == "ut0_matched" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])

            for w_i, wtag in enumerate(wtags):
                lo_b, hi_b = bands[sec][sp][wtag][obs]
                band_col = "#10b981" if w_i == 0 else "#f59e0b"
                ax.fill_between(CX, lo_b, hi_b, color=band_col, alpha=0.20, zorder=1)
                for mkey, mcol, mls, mlw, _ in mod_lines:
                    col_use = ("#d97706" if mkey == "best_ext" else mcol) if w_i == 1 else mcol
                    ys = [
                        (mods[mkey]["centrality"][ck][sec][sp][obs][0] if sec == "ut0_matched"
                         else mods[mkey]["centrality"][ck][sec][sp][wtag][obs][0])
                        for ck in CKS
                    ]
                    ax.plot(CX, ys, color=col_use, ls=mls, lw=mlw, alpha=(0.95 if w_i == 0 else 0.85), zorder=3)

                if sec == "fig10_th" and sp in exp_f10[obs] and wtag in exp_f10[obs][sp]:
                    pts = np.array(exp_f10[obs][sp][wtag])
                    mk = "o" if w_i == 0 else "^"
                    ec = "#111827" if w_i == 0 else "#b45309"
                    lbl_e = "HADES Fig.10 ($u_{t0}<1$)" if w_i == 0 else "HADES $t$ $1.5-1.8$ ($u_{t0}=0.73$)"
                    ax.errorbar(pts[:, 0], pts[:, 1], yerr=np.maximum(pts[:, 2], 0.004), fmt=mk, ms=6.2,
                                color=ec, mfc=("white" if w_i == 1 else ec), mew=1.5, capsize=2.8, zorder=5, label=lbl_e)

            # Overlay 20-30% HADES Fig. 8 mass-scaled thermal-peak (u_t0 in [0.35, 0.80]) star
            ev_m, ee_m = exp_match_20_30[sp][obs]
            if sec == "ut0_matched":
                ax.errorbar([25.0], [ev_m], yerr=[max(ee_m, 0.02)], fmt="*", ms=11.5, color="#111827",
                            mfc="#fbbf24", mew=1.2, capsize=3.2, zorder=6)

            if r_idx == 0:
                ax.set_title(f"{sp_title}\n{win_note}", fontweight="bold", fontsize=9.6)
            if r_idx == 2:
                ax.set_title(r"Thermal Peak $0.35 \leq u_{t0} < 0.80$ ($p_T/A \approx 0.27$–$0.61$ GeV/$c$)",
                             fontsize=8.6, color="#334155")
                ax.set_xlabel("HADES Centrality Class")
            if c_idx == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(CX)
            ax.set_xticklabels(CLBLS)
            ax.set_xlim(0.0, 40.0)
            ax.grid(alpha=0.25)

    handles = [
        Line2D([0], [0], color="#111827", marker="o", ls="none", ms=6.2, label=r"HADES Data ($0.6<p_T<0.9$ GeV/$c$, $u_{t0}<1$)"),
        Line2D([0], [0], color="#b45309", marker="^", mfc="white", mew=1.5, ls="none", ms=6.2, label=r"HADES Triton ($1.5<p_T<1.8$ GeV/$c$, $u_{t0}=0.73$)"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="none", ms=11.0, label=r"HADES Fig. 8 Thermal Peak ($0.35\leq u_{t0}<0.80$, $|y_0|<0.5$)"),
        Patch(facecolor="#10b981", alpha=0.25, label="Bayesian 5D Ext-Skyrme 68% Credible Band"),
        Line2D([0], [0], color="#059669", ls="-",  lw=2.4, label="Bayesian Best 5D Ext-Skyrme (QMD+4D-CF)"),
        Line2D([0], [0], color="#2563eb", ls="--", lw=1.9, label="Bayesian Best 3D Min-Skyrme (QMD+4D-CF)"),
        Line2D([0], [0], color="#059669", ls=":",  lw=1.8, label="Best Ext-Skyrme (Anisotropy OFF)"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.65, label=r"Stiff HM ($K_0=380$ MeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.3, frameon=True)
    save_fig(
        fig,
        "hades_thermal_best_centrality_dv1_v2_d2v2.png",
        [ASSETS_DIR, Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")],
        dpi=220,
    )
    plt.close(fig)
    print("Saved hades_thermal_best_centrality_dv1_v2_d2v2.png")


if __name__ == "__main__":
    main()
