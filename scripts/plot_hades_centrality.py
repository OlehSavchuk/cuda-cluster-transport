#!/usr/bin/env python3
"""
Generate Figures 1 & 2 of the HADES Au+Au 1.23 AGeV Centrality Study:
  1. hades_centrality_v1_v2_v3_v4.png : 2x3 panel centrality dependence (0-10%, 10-20%, 20-30%, 30-40%)
                                        of dv1/dy'|_{y'=0}, v2, dv3/dy'|_{y'=0}, v4, and v2/<eps2>
                                        for p, d, t across SM/HM x Anisotropy ON/OFF vs HADES EPJA 2023.
  2. hades_centrality_profiles_4bins.png : 3x4 grid of v1(y_cm), v2(y_cm), and v2(p_T) across all 4
                                           centrality bins (with HADES PRL 2020 data on 20-30%).
"""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analyze_hades_flow import HEP_EPJA, HEP_PRL, OUT_DIR, parse_hep_yaml
from hades_eos_utils import save_fig as save_fig_dirs

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"

CENT_KEYS = ["c00_10", "c10_20", "c20_30", "c30_40"]
CENT_X = [5.0, 15.0, 25.0, 35.0]
CENT_LBLS = ["0-10%", "10-20%", "20-30%", "30-40%"]
SP_STYLE = [("p", "Protons", "$p$", "#1e293b", "o"),
            ("d", "Deuterons", "$d$", "#1d4ed8", "s"),
            ("t", "Tritons", "$t$", "#dc2626", "^")]
MOD_STYLE = [
    ("chieft_aniso_on",  r"$\chi$EFT ($K_0=240, L=59.8$) Aniso ON",  "-",              2.3, 1.00),
    ("chieft_aniso_off", r"$\chi$EFT ($K_0=240, L=59.8$) Aniso OFF", ":",              1.8, 0.88),
    ("sm_aniso_on",      r"SM ($K_0=215, L=93.0$) Aniso ON",         (0, (5.0, 2.0)),  1.75, 0.86),
    ("hm_aniso_on",      r"HM ($K_0=380, L=93.0$) Aniso ON",         "-.",             1.65, 0.82),
]


def save_fig(fig, name: str):
    save_fig_dirs(fig, name, [ASSETS_DIR], dpi=220)
    print(f"Saved {name}")
    plt.close(fig)


def plot_fig1_centrality_harmonics(summary: dict):
    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.8, "axes.labelsize": 9.3,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    mods = summary["models"]
    exp_d2v2 = summary.get("exp_d2v2_20_30", {})
    h_v1 = parse_hep_yaml(HEP_EPJA / "figure_10_v1_centrality.yaml")
    h_v2 = parse_hep_yaml(HEP_EPJA / "figure_10_v2_centrality.yaml")
    h_v4 = parse_hep_yaml(HEP_EPJA / "figure_10_v4_centrality.yaml")
    h_e2 = parse_hep_yaml(HEP_EPJA / "figure_15_v2eps2_centrality.yaml")

    fig, axes = plt.subplots(2, 4, figsize=(18.4, 8.8), sharex=True)
    fig.subplots_adjust(left=0.048, right=0.988, top=0.86, bottom=0.08, wspace=0.22, hspace=0.24)
    fig.suptitle(r"HADES Au+Au $\sqrt{s_{NN}}=2.42$ GeV ($1.23\;A$GeV): Centrality Dependence of $dv_1/dy'$, $v_2$, $d^2v_2/d(y')^2$, $v_2/\langle\varepsilon_2\rangle$ & $v_4$ (3 EOS $\times$ Shear Anisotropy)",
                 fontsize=12.0, fontweight="bold", y=0.975)

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.5, ms=5.8, lw=0, label=f"HADES {sl}")
               for _, _, sl, c, mk in SP_STYLE]
    handles += [Line2D([0], [0], color="#334155", ls=ls, lw=lw, label=ml) for _, ml, ls, lw, _ in MOD_STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=7, bbox_to_anchor=(0.51, 0.932), fontsize=8.3, frameon=True)

    panels = [
        (axes[0, 0], h_v1, "0.6", "pt_low",  "dv1_dyp",   r"(a) Slope $dv_1/dy'|_{y'=0}$ ($0.6<p_T<0.9$)"),
        (axes[0, 1], h_v1, "1.5", "pt_high", "dv1_dyp",   r"(b) Slope $dv_1/dy'|_{y'=0}$ ($1.5<p_T<1.8$)"),
        (axes[0, 2], None, "0.6", "pt_low",  "d2v2_dyp2", r"(c) Curvature $d^2v_2/d(y')^2$ ($0.6<p_T<0.9$)"),
        (axes[0, 3], h_e2, "1.5", "pt_high", "v2_eps2",   r"(d) Scaled $v_2/\langle\varepsilon_2\rangle$ ($1.5<p_T<1.8$)"),
        (axes[1, 0], h_v2, "0.6", "pt_low",  "v2",        r"(e) Midrapidity $v_2$ ($0.6<p_T<0.9$)"),
        (axes[1, 1], h_v2, "1.5", "pt_high", "v2",        r"(f) Midrapidity $v_2$ ($1.5<p_T<1.8$)"),
        (axes[1, 2], None, "1.5", "pt_high", "d2v2_dyp2", r"(g) Curvature $d^2v_2/d(y')^2$ ($1.5<p_T<1.8$)"),
        (axes[1, 3], h_v4, "1.5", "pt_high", "v4",        r"(h) Quadrangular $v_4$ ($1.5<p_T<1.8$)"),
    ]

    for ax, h_tab, pt_tok, ptag, obs_k, title in panels:
        ax.set_title(title, fontweight="bold")
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
        for sp_k, sp_hep, _, col, mk in SP_STYLE:
            if h_tab is not None:
                for entry in h_tab:
                    q = entry["qualifiers"]
                    if q.get("Particle") == sp_hep and pt_tok in next((v for k, v in q.items() if "Pt" in k or "p_" in k), ""):
                        pts = np.array(entry["points"])
                        ax.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                    mew=1.5, ms=5.8, elinewidth=1.3, capsize=2.5, zorder=7)
            elif obs_k == "d2v2_dyp2" and sp_k in exp_d2v2 and ptag in exp_d2v2[sp_k]:
                ev, ee = exp_d2v2[sp_k][ptag]
                if ev is not None:
                    ax.errorbar([25.0], [ev], yerr=[ee or 0.0], fmt=mk, color=col, mfc="white",
                                mew=1.7, ms=6.8, elinewidth=1.4, capsize=2.8, zorder=8)

            err_cap = 0.45 if obs_k == "d2v2_dyp2" else (0.32 if obs_k == "dv1_dyp" else (0.38 if obs_k == "v2_eps2" else 0.11))
            for mkey, _, ls, lw, al in MOD_STYLE:
                xs_m, ys_m, es_m = [], [], []
                for cx, ck in zip(CENT_X, CENT_KEYS):
                    val, err = mods[mkey]["centrality"][ck]["fig10"][sp_k][ptag][obs_k]
                    if val is not None and (err is None or err <= err_cap):
                        xs_m.append(cx); ys_m.append(val); es_m.append(err or 0.0)
                if len(xs_m) >= 2:
                    ax.plot(xs_m, ys_m, ls=ls, lw=lw, color=col, alpha=al)
                    if mkey == "chieft_aniso_on":
                        ya, ea = np.array(ys_m), np.array(es_m)
                        ax.fill_between(xs_m, ya - ea, ya + ea, color=col, alpha=0.10)
        ax.set_xticks(CENT_X); ax.set_xticklabels(CENT_LBLS)
        ax.set_xlim(0, 40); ax.grid(alpha=0.26)
        if ax in axes[1]:
            ax.set_xlabel("HADES Centrality Class")
    axes[0, 2].set_ylim(-0.05, 0.78)
    axes[0, 3].set_ylim(-1.60, 0.15)
    axes[1, 1].set_ylim(-0.48, 0.06)
    axes[1, 2].set_ylim(-0.05, 1.38)
    axes[1, 3].set_ylim(-0.05, 0.16)

    save_fig(fig, "hades_centrality_v1_v2_v3_v4.png")


def plot_fig2_profiles_across_4centralities(summary: dict):
    mods = summary["models"]
    prl_v1y = parse_hep_yaml(HEP_PRL / "figure_2_v1_y.yaml")
    prl_v2y = parse_hep_yaml(HEP_PRL / "figure_3_v2_y.yaml")
    prl_v2p = parse_hep_yaml(HEP_PRL / "figure_3_v2_pt.yaml")

    fig, axes = plt.subplots(3, 4, figsize=(16.6, 10.2), sharey="row")
    fig.subplots_adjust(left=0.055, right=0.988, top=0.875, bottom=0.065, wspace=0.09, hspace=0.25)
    fig.suptitle(r"HADES Au+Au ($1.23\;A$GeV): Differential $v_1(y_{\rm cm})$, $v_2(y_{\rm cm})$, and $v_2(p_T)$ Across Centrality (0-10% to 30-40%)",
                 fontsize=12.0, fontweight="bold", y=0.975)

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.5, ms=5.5, lw=0, label=f"{sl} (HADES 20-30%)")
               for _, _, sl, c, mk in SP_STYLE]
    handles += [Line2D([0], [0], color="#334155", ls=ls, lw=lw, label=ml) for _, ml, ls, lw, _ in MOD_STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=7, bbox_to_anchor=(0.51, 0.936), fontsize=8.3, frameon=True)

    for ic, (ck, clbl) in enumerate(zip(CENT_KEYS, CENT_LBLS)):
        axes[0, ic].set_title(f"Centrality {clbl}", fontweight="bold", fontsize=10.8)
        for r in range(3):
            axes[r, ic].axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
            axes[r, ic].grid(alpha=0.25)

        for sp_k, _, _, col, mk in SP_STYLE:
            for mkey, _, ls, lw, al in MOD_STYLE:
                vy = np.array(mods[mkey]["profiles"][ck][sp_k]["vn_y_pt10_15"])
                vp = np.array(mods[mkey]["profiles"][ck][sp_k]["v24_pt_midy"])
                if len(vy) >= 2:
                    axes[0, ic].plot(vy[:, 0], vy[:, 1], ls=ls, lw=lw, color=col, alpha=al)
                    axes[1, ic].plot(vy[:, 0], vy[:, 3], ls=ls, lw=lw, color=col, alpha=al)
                if len(vp) >= 2:
                    axes[2, ic].plot(vp[:, 0], vp[:, 1], ls=ls, lw=lw, color=col, alpha=al)

            if ck == "c20_30":
                for ent in prl_v1y:
                    if ent["qualifiers"].get("Particle") == sp_k:
                        pts = np.array(ent["points"])
                        axes[0, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.4, ms=5.0, zorder=8)
                for ent in prl_v2y:
                    if ent["qualifiers"].get("Particle") == sp_k:
                        pts = np.array(ent["points"])
                        axes[1, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.4, ms=5.0, zorder=8)
                for ent in prl_v2p:
                    if ent["qualifiers"].get("Particle") == sp_k:
                        pts = np.array(ent["points"])
                        axes[2, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.4, ms=5.0, zorder=8)

        axes[0, ic].set_xlim(-0.75, 0.75); axes[0, ic].set_ylim(-0.68, 0.68); axes[0, ic].set_xlabel(r"$y_{\rm cm}$ ($1.0<p_T<1.5$ GeV/c)")
        axes[1, ic].set_xlim(-0.75, 0.75); axes[1, ic].set_ylim(-0.26, 0.24); axes[1, ic].set_xlabel(r"$y_{\rm cm}$ ($1.0<p_T<1.5$ GeV/c)")
        axes[2, ic].set_xlim(0.20, 1.95); axes[2, ic].set_ylim(-0.34, 0.04); axes[2, ic].set_xlabel(r"$p_T$ [GeV/c] ($|y_{\rm cm}|<0.15$)")

    axes[0, 0].set_ylabel(r"Directed Flow $v_1(y_{\rm cm})$")
    axes[1, 0].set_ylabel(r"Elliptic Flow $v_2(y_{\rm cm})$")
    axes[2, 0].set_ylabel(r"Midrapidity $v_2(p_T)$")
    save_fig(fig, "hades_centrality_profiles_4bins.png")


if __name__ == "__main__":
    s = json.load(open(OUT_DIR / "hades_analysis_summary.json"))
    plot_fig1_centrality_harmonics(s)
    plot_fig2_profiles_across_4centralities(s)
