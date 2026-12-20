#!/usr/bin/env python3
"""
Plot Figures 2 & 3 in Mass-Scaled Thermal Coordinates (u_t0 < 1.0, |y_0| < 0.5) at 20-30% Centrality:
  - Figure 2 (hades_thermal_best_ut0_and_cluster_scaling.png):
      Top row   : dv1/dy_0(u_t0), v_2(u_t0), and v_2'' = d^2 v_2 / dy_0^2(u_t0) for u_t0 in [0, 1.0].
      Bottom row: Cluster p_T/A (NCN) scaling (1/A) dv1/dy_0, v_2 / A, and v_1 / A vs. u_t0 in [0, 1.0].
  - Figure 3 (hades_thermal_best_y0_profiles.png):
      Rapidity profiles v_1(y_0) and v_2(y_0) over y_0 in [-0.50, +0.50] at matched thermal velocities
      u_t0 ~ 0.50 (p_T/A ~ 0.38 GeV/c) and u_t0 ~ 0.77 (p_T/A ~ 0.58 GeV/c) for p, d, t vs. HADES Fig. 8.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_th2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, Y_PROJ, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import FIG8_SLICES, SPECIES_INFO, THERM_DIR, U_PROJ, fit_hep_slice_y0

ASSETS_DIR = ROOT / "assets"
SP_STYLE = [
    ("p", "Protons ($p, A=1$)",   1, "#0f766e", "o"),
    ("d", "Deuterons ($d, A=2$)", 2, "#1d4ed8", "s"),
    ("t", "Tritons ($t, A=3$)",   3, "#dc2626", "^"),
]


def plot_ut0_and_cluster_scaling(ab: dict):
    mods = ab["models"]
    bmeta = ab["metadata"]["best_ext"]
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.1, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.1), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.842, bottom=0.082, wspace=0.22, hspace=0.23)
    fig.suptitle(
        rf"Thermal-Window ($u_{{t0}} < 1.0,\;|y_0| < 0.5$) Observables & Cluster $p_T/A$ Scaling at 20–30% Centrality"
        "\n"
        rf"Bayesian Best 5D Ext-Skyrme ($K_0={bmeta['K0_mev']:.0f}$ MeV, $Q_0={bmeta['Q0_mev']:.0f}$ MeV, "
        rf"$m^*_0/m_N={bmeta['mstar_ratio']:.3f}$, $L={bmeta['L_mev']:.1f}$ MeV) vs. HADES Data (EPJA 2023 Figs. 8 & 9)",
        fontsize=11.3, fontweight="bold", y=0.970,
    )

    sp_fn_map = {"p": "protons", "d": "deuterons", "t": "tritons"}
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        # Experimental Fig. 8 fits over |y_0| < 0.5 for u_t0 < 1.0 (require >=3 y_0 bins for slope, >=4 for curvature)
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn_map[sp]}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn_map[sp]}.yaml")}
        ux_8, s1_8, e1_8, ux_d2, d2_8, ed2_8 = [], [], [], [], [], []
        for qstr, plo, phi in FIG8_SLICES[sp]:
            if qstr in h1 and qstr in h2:
                n_y1 = sum(1 for p in h1[qstr] if abs(p[0] / Y_PROJ) < 0.50)
                n_y2 = sum(1 for p in h2[qstr] if abs(p[0] / Y_PROJ) < 0.50)
                s1, e1, _, _, d2, ed2 = fit_hep_slice_y0(h1[qstr], h2[qstr], 0.50)
                u_val = (0.5 * (plo + phi) / mass) / U_PROJ
                if n_y1 >= 2:
                    ux_8.append(u_val); s1_8.append(s1); e1_8.append(e1)
                if n_y2 >= 4:
                    ux_d2.append(u_val); d2_8.append(d2); ed2_8.append(ed2)
        ux_8 = np.array(ux_8); s1_8 = np.array(s1_8); e1_8 = np.array(e1_8)
        ux_d2 = np.array(ux_d2); d2_8 = np.array(d2_8); ed2_8 = np.array(ed2_8)

        # Experimental Fig. 9 fine-pT curves strictly cut at u_t0 <= 1.0
        f9_v2 = [e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_9_v2_pt_{sp_fn_map[sp]}.yaml")
                 if e["qualifiers"].get("$y_{cm}$") == "-0.05 - 0.05"][0]
        p2_arr = np.array(f9_v2)
        u2_arr = (p2_arr[:, 0] / mass) / U_PROJ
        m_u2 = u2_arr <= 1.0
        f9_v1 = [e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_9_v1_pt_{sp_fn_map[sp]}.yaml")
                 if e["qualifiers"].get("$y_{cm}$") == "0.15 - 0.25"][0]
        p1_arr = np.array(f9_v1)
        u1_arr = (p1_arr[:, 0] / mass) / U_PROJ
        m_u1 = u1_arr <= 1.0

        axes[0, 0].errorbar(ux_8, s1_8, yerr=e1_8, fmt=mk, ms=6.0, color=col, capsize=2.5, zorder=5)
        axes[1, 0].errorbar(ux_8, s1_8 / A, yerr=e1_8 / A, fmt=mk, ms=6.0, color=col, capsize=2.5, zorder=5)
        axes[0, 1].errorbar(u2_arr[m_u2], p2_arr[m_u2, 1], yerr=np.maximum(p2_arr[m_u2, 2], 0.003),
                            fmt=mk, ms=4.6, color=col, alpha=0.90, capsize=2.0, zorder=5)
        axes[1, 1].errorbar(u2_arr[m_u2], p2_arr[m_u2, 1] / A, yerr=np.maximum(p2_arr[m_u2, 2], 0.003) / A,
                            fmt=mk, ms=4.6, color=col, alpha=0.90, capsize=2.0, zorder=5)
        axes[0, 2].errorbar(ux_d2, d2_8, yerr=ed2_8, fmt=mk, ms=6.0, color=col, capsize=2.5, zorder=5)
        axes[1, 2].errorbar(u1_arr[m_u1], p1_arr[m_u1, 1] / A, yerr=np.maximum(p1_arr[m_u1, 2], 0.003) / A,
                            fmt=mk, ms=4.6, color=col, alpha=0.90, capsize=2.0, zorder=5)

        for mkey, ls, lw, al in [("best_ext", "-", 2.3, 1.0), ("best_min", "--", 1.75, 0.85), ("best_ext_iso", ":", 1.7, 0.85)]:
            rows = mods[mkey]["ut0_20_30"][sp]
            um = np.array([r["ut0"] for r in rows])
            dv1 = np.array([r["dv1_dy0"][0] if r["dv1_dy0"][0] is not None else np.nan for r in rows])
            v2f = np.array([r["v2_fig9"][0] if r["v2_fig9"][0] is not None else np.nan for r in rows])
            d2v = np.array([r["d2v2_dy02"][0] if r["d2v2_dy02"][0] is not None else np.nan for r in rows])
            v1f = np.array([r["v1_fig9_y027"][0] if r["v1_fig9_y027"][0] is not None else np.nan for r in rows])

            axes[0, 0].plot(um, dv1, color=col, ls=ls, lw=lw, alpha=al)
            axes[1, 0].plot(um, dv1 / A, color=col, ls=ls, lw=lw, alpha=al)
            axes[0, 1].plot(um, v2f, color=col, ls=ls, lw=lw, alpha=al)
            axes[1, 1].plot(um, v2f / A, color=col, ls=ls, lw=lw, alpha=al)
            if mkey != "best_ext_iso":
                axes[0, 2].plot(um, d2v, color=col, ls=ls, lw=lw, alpha=al)
            axes[1, 2].plot(um, v1f / A, color=col, ls=ls, lw=lw, alpha=al)

    titles = [
        (r"(a) Directed Slope $dv_1/dy_0|_{y_0=0}$ ($|y_0|<0.5$)", r"$dv_1 / dy_0|_{y_0=0}$"),
        (r"(b) Midrapidity Squeeze-Out $v_2$ ($|y_0|<0.07$)",       r"$v_2(u_{t0})$"),
        (r"(c) Rapidity Curvature $v_2'' = d^2 v_2/dy_0^2$ ($|y_0|<0.5$)", r"$d^2 v_2 / dy_0^2|_{y_0=0}$"),
        (r"(d) Cluster-Scaled Slope $(1/A)\,dv_1/dy_0$",            r"$(1/A)\,dv_1 / dy_0|_{y_0=0}$"),
        (r"(e) Cluster-Scaled Squeeze-Out $v_2 / A$ ($|y_0|<0.07$)", r"$v_2(u_{t0})\;/\;A$"),
        (r"(f) Cluster-Scaled $v_1 / A$ ($0.20<|y_0|<0.34$)",        r"$v_1(u_{t0})\;/\;A$"),
    ]
    for idx, (ttl, ylbl) in enumerate(titles):
        ax = axes[idx // 3, idx % 3]
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylabel(ylbl)
        if idx // 3 == 1:
            ax.set_xlabel(r"Scaled Transverse Velocity $u_{t0} = (p_T/m_A)/\sinh(y_{\rm proj})$")
        ax.set_xlim(0.05, 1.02)
        ax.grid(alpha=0.25)
    axes[0, 2].set_ylim(-0.15, 2.25)

    handles = [Line2D([0], [0], color=c, marker=m, ls="none", ms=6.2, label=f"HADES {l}") for _, l, _, c, m in SP_STYLE] + [
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.3, label="Bayesian Best 5D Ext-Skyrme"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.75, label="Bayesian Best 3D Min-Skyrme"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.7, label="Best Ext-Skyrme (Aniso OFF)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.916), ncol=6, fontsize=8.4, frameon=True)
    save_fig(
        fig,
        "hades_thermal_best_ut0_and_cluster_scaling.png",
        [ASSETS_DIR, Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")],
        dpi=220,
    )
    plt.close(fig)
    print("Saved hades_thermal_best_ut0_and_cluster_scaling.png")


def plot_y0_profiles_matched_ut0(ab: dict):
    mods = ab["models"]
    bmeta = ab["metadata"]["best_ext"]
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.1, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.7), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.825, bottom=0.082, wspace=0.20, hspace=0.20)
    fig.suptitle(
        rf"Rapidity Profiles $v_1(y_0)$ and $v_2(y_0)$ over $|y_0| \leq 0.5$ at Matched Mass-Scaled Thermal Velocities (20–30%)"
        "\n"
        rf"Comparing $p, d, t$ at Equal Per-Nucleon Thermal Velocity $u_{{t0}} \approx 0.50$ ($p_T/A \approx 0.38$ GeV/$c$) "
        rf"and $u_{{t0}} \approx 0.77$ ($p_T/A \approx 0.58$ GeV/$c$)",
        fontsize=11.2, fontweight="bold", y=0.970,
    )

    sp_fn_map = {"p": "protons", "d": "deuterons", "t": "tritons"}
    slice_cfg = [
        ("ut0_050", "#0284c7", "o", r"$u_{t0}\approx 0.50$"),
        ("ut0_077", "#dc2626", "s", r"$u_{t0}\approx 0.77$"),
    ]
    for c_idx, (sp, sp_lbl, _, _, _) in enumerate(SP_STYLE):
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn_map[sp]}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn_map[sp]}.yaml")}
        for stag, col, mk, slbl in slice_cfg:
            qstr = mods["best_ext"]["y0_20_30"][sp][stag]["hep_qualifier"]
            for r_idx, (hdict, vkey) in enumerate([(h1, "v1"), (h2, "v2")]):
                ax = axes[r_idx, c_idx]
                pts = np.array(hdict[qstr])
                y0_exp = pts[:, 0] / Y_PROJ
                m = np.abs(y0_exp) <= 0.52
                ax.errorbar(y0_exp[m], pts[m, 1], yerr=np.maximum(pts[m, 2], 0.003), fmt=mk, ms=5.8,
                            color=col, capsize=2.5, zorder=5, label=f"HADES {slbl} ({qstr} GeV/$c$)")
                for mkey, ls, lw in [("best_ext", "-", 2.3), ("best_ext_iso", ":", 1.7), ("hm", "-.", 1.55)]:
                    bins = mods[mkey]["y0_20_30"][sp][stag]["bins"]
                    yx = [b["y0"] for b in bins if b[vkey][0] is not None]
                    vy = [b[vkey][0] for b in bins if b[vkey][0] is not None]
                    ax.plot(yx, vy, color=col, ls=ls, lw=lw, alpha=(1.0 if mkey == "best_ext" else 0.78))

        axes[0, c_idx].set_title(sp_lbl, fontweight="bold")
        axes[0, c_idx].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[0, c_idx].axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[1, c_idx].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[0, c_idx].legend(loc="upper left", fontsize=7.7, frameon=True)
        axes[1, c_idx].set_xlabel(r"Scaled CM Rapidity $y_0 = y_{\rm cm} / y_{\rm proj}$")
        axes[0, c_idx].set_xlim(-0.54, 0.54)
        axes[0, c_idx].grid(alpha=0.25); axes[1, c_idx].grid(alpha=0.25)
    axes[0, 0].set_ylabel(r"Directed Flow $v_1(y_0)$")
    axes[1, 0].set_ylabel(r"Elliptic Flow $v_2(y_0)$")

    handles = [
        Line2D([0], [0], color="#0284c7", marker="o", ls="none", ms=5.8, label=r"HADES Data ($u_{t0}\approx 0.50$: $p\,0.38, d\,0.78, t\,1.18$ GeV/$c$)"),
        Line2D([0], [0], color="#dc2626", marker="s", ls="none", ms=5.8, label=r"HADES Data ($u_{t0}\approx 0.77$: $p\,0.58, d\,1.18, t\,1.78$ GeV/$c$)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.3, label=rf"Bayesian Best 5D Ext-Skyrme ($K_0={bmeta['K0_mev']:.0f}, Q_0={bmeta['Q0_mev']:.0f}$ MeV)"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.7, label="Best Ext-Skyrme (Aniso OFF)"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.55, label=r"Stiff HM ($K_0=380$ MeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.916), ncol=3, fontsize=8.3, frameon=True)
    save_fig(
        fig,
        "hades_thermal_best_y0_profiles.png",
        [ASSETS_DIR, Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")],
        dpi=220,
    )
    plt.close(fig)
    print("Saved hades_thermal_best_y0_profiles.png")


def main():
    with open(THERM_DIR / "thermal_best_eos_analysis.json", "r", encoding="utf-8") as f:
        ab = json.load(f)
    plot_ut0_and_cluster_scaling(ab)
    plot_y0_profiles_matched_ut0(ab)


if __name__ == "__main__":
    main()
