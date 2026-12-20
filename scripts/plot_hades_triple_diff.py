#!/usr/bin/env python3
"""
Generate Figures 3 & 4 of the HADES Au+Au 1.23 AGeV Study (20-30% Triple-Differential Flow):
  3. hades_20_30_triple_diff_ycm.png : 2x3 grid of v1(y_cm; p_T) and v2(y_cm; p_T) across narrow
                                       p_T slices for Protons, Deuterons, Tritons vs HADES EPJA 2023 Fig. 8.
  4. hades_20_30_triple_diff_pt.png  : 3x3 grid of v1(p_T; y_cm), v2(p_T; y_cm), and Anisotropy ON vs OFF
                                       difference at 20-30% centrality vs HADES EPJA 2023 Fig. 9.
"""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades3d")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analyze_hades_flow import HEP_EPJA, HEP_PRL, OUT_DIR, parse_hep_yaml
from hades_eos_utils import save_fig as save_fig_dirs

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"

SPECIES_COLS = [("p", "protons", "Protons ($p$)"),
                ("d", "deuterons", "Deuterons ($d$)"),
                ("t", "tritons", "Tritons ($t$)")]


def save_fig(fig, name: str):
    save_fig_dirs(fig, name, [ASSETS_DIR], dpi=220)
    print(f"Saved {name}")
    plt.close(fig)


def plot_fig3_triple_diff_vs_ycm(summary: dict):
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    mods = summary["models"]
    pt_slices = [
        ("0.35 - 0.4", "$0.35-0.40$ GeV/c", "#64748b", "o"),
        ("0.55 - 0.6", "$0.55-0.60$ GeV/c", "#2563eb", "s"),
        ("0.75 - 0.8", "$0.75-0.80$ GeV/c", "#059669", "^"),
        ("1.15 - 1.2", "$1.15-1.20$ GeV/c", "#d97706", "D"),
        ("1.55 - 1.6", "$1.55-1.60$ GeV/c", "#dc2626", "v"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.8), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.058, right=0.988, top=0.855, bottom=0.075, wspace=0.08, hspace=0.18)
    fig.suptitle(r"HADES Au+Au ($1.23\;A$GeV, 20-30% Centrality): Triple-Differential Flow $v_1(y_{\rm cm};\,p_T)$ & $v_2(y_{\rm cm};\,p_T)$ (EPJ A 59, 80 Fig. 8)",
                 fontsize=11.8, fontweight="bold", y=0.975)

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.4, ms=5.4, lw=1.9, label=lbl)
               for _, lbl, c, mk in pt_slices]
    handles += [
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.2, label=r"$\chi$EFT ($K_0=240, L=59.8$) PT-Aniso ON"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.7, label=r"$\chi$EFT ($K_0=240, L=59.8$) Aniso OFF"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label=r"SM ($K_0=215$) PT-Aniso ON"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.6, label=r"HM ($K_0=380$) PT-Aniso ON"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.51, 0.935), fontsize=8.0, frameon=True)

    for ic, (sp_k, sp_fn, sp_title) in enumerate(SPECIES_COLS):
        axes[0, ic].set_title(sp_title, fontweight="bold")
        h_v1 = parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")
        h_v2 = parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")
        for r in (0, 1):
            axes[r, ic].axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
            axes[r, ic].grid(alpha=0.25)

        for ptok, _, col, mk in pt_slices:
            for ent in h_v1:
                if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == ptok and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])
                    axes[0, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                         mew=1.35, ms=5.0, elinewidth=1.1, capsize=2.0, zorder=7)
            for ent in h_v2:
                if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == ptok and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])
                    axes[1, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                         mew=1.35, ms=5.0, elinewidth=1.1, capsize=2.0, zorder=7)

            for mkey, ls, lw, al in [("chieft_aniso_on", "-", 2.1, 0.98),
                                     ("chieft_aniso_off", ":", 1.6, 0.78),
                                     ("sm_aniso_on", "--", 1.65, 0.85),
                                     ("hm_aniso_on", "-.", 1.55, 0.78)]:
                rows = np.array(mods[mkey]["triple_20_30"][sp_k]["by_pt_vs_y"].get(ptok, []))
                if len(rows) >= 3:
                    axes[0, ic].plot(rows[:, 0], rows[:, 1], ls=ls, lw=lw, color=col, alpha=al)
                    axes[1, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw, color=col, alpha=al)

        axes[0, ic].set_xlim(-0.74, 0.74); axes[0, ic].set_ylim(-0.76, 0.76)
        axes[1, ic].set_xlim(-0.74, 0.74); axes[1, ic].set_ylim(-0.34, 0.34)
        axes[1, ic].set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$")

    axes[0, 0].set_ylabel(r"Triple-Differential $v_1(y_{\rm cm};\,p_T)$")
    axes[1, 0].set_ylabel(r"Triple-Differential $v_2(y_{\rm cm};\,p_T)$")
    save_fig(fig, "hades_20_30_triple_diff_ycm.png")


def plot_fig4_triple_diff_vs_pt(summary: dict):
    mods = summary["models"]
    y_slices_v1 = [
        ("0.15<|y|<0.25", "0.15 - 0.25", "$0.15 < |y_{\\rm cm}| < 0.25$", "#2563eb", "o"),
        ("0.35<|y|<0.45", "0.35 - 0.45", "$0.35 < |y_{\\rm cm}| < 0.45$", "#059669", "s"),
        ("0.55<|y|<0.65", "0.55 - 0.65", "$0.55 < |y_{\\rm cm}| < 0.65$", "#dc2626", "^"),
    ]
    y_slices_v2 = [
        ("|y|<0.05",      "-0.05 - 0.05", "$|y_{\\rm cm}| < 0.05$",        "#1e293b", "o"),
        ("0.15<|y|<0.25", "0.15 - 0.25",  "$0.15 < |y_{\\rm cm}| < 0.25$", "#2563eb", "s"),
        ("0.35<|y|<0.45", "0.35 - 0.45",  "$0.35 < |y_{\\rm cm}| < 0.45$", "#059669", "^"),
        ("0.55<|y|<0.65", "0.55 - 0.65",  "$0.55 < |y_{\\rm cm}| < 0.65$", "#dc2626", "D"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16.0, 11.2), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.06, right=0.988, top=0.875, bottom=0.06, wspace=0.08, hspace=0.22)
    fig.suptitle(r"HADES Au+Au ($1.23\;A$GeV, 20-30% Centrality): Triple-Differential $v_1(p_T;\,y_{\rm cm})$, $v_2(p_T;\,y_{\rm cm})$ & Shear-Anisotropy Isolation",
                 fontsize=11.8, fontweight="bold", y=0.976)

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.4, ms=5.3, lw=1.9, label=lbl)
               for _, _, lbl, c, mk in y_slices_v2]
    handles += [
        Line2D([0], [0], color="#334155", ls="-",  lw=2.2, label=r"$\chi$EFT ($K_0=240, L=59.8$) PT-Aniso ON"),
        Line2D([0], [0], color="#334155", ls=":",  lw=1.7, label=r"$\chi$EFT Aniso OFF"),
        Line2D([0], [0], color="#334155", ls="--", lw=1.7, label="SM ($K_0=215$) PT-Aniso ON"),
        Line2D([0], [0], color="#334155", ls="-.", lw=1.6, label="HM ($K_0=380$) PT-Aniso ON"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.51, 0.938), fontsize=8.0, frameon=True)

    for ic, (sp_k, sp_fn, sp_title) in enumerate(SPECIES_COLS):
        axes[0, ic].set_title(sp_title, fontweight="bold")
        h_v1 = parse_hep_yaml(HEP_EPJA / f"figure_9_v1_pt_{sp_fn}.yaml")
        h_v2 = parse_hep_yaml(HEP_EPJA / f"figure_9_v2_pt_{sp_fn}.yaml")
        for r in (0, 1, 2):
            axes[r, ic].axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
            axes[r, ic].grid(alpha=0.25)

        # Row 0: v1(pT) in forward rapidity windows (y_cm > 0)
        for mkey_y, hkey_y, _, col, mk in y_slices_v1:
            for ent in h_v1:
                if ent["qualifiers"].get("$y_{cm}$") == hkey_y and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])[::2]
                    axes[0, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.35, ms=4.8, zorder=7)
            for mkey, ls, lw, al in [("chieft_aniso_on", "-", 2.1, 0.98), ("chieft_aniso_off", ":", 1.6, 0.76), ("sm_aniso_on", "--", 1.65, 0.85), ("hm_aniso_on", "-.", 1.55, 0.78)]:
                rows = np.array(mods[mkey]["triple_20_30"][sp_k]["by_y_vs_pt"].get(mkey_y, []))
                if len(rows) >= 2:
                    axes[0, ic].plot(rows[:, 0], rows[:, 1], ls=ls, lw=lw, color=col, alpha=al)

        # Row 1: v2(pT) across rapidity windows from |y|<0.05 out to 0.55<|y|<0.65
        for mkey_y, hkey_y, _, col, mk in y_slices_v2:
            for ent in h_v2:
                if ent["qualifiers"].get("$y_{cm}$") == hkey_y and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])[::2]
                    axes[1, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.35, ms=4.8, zorder=7)
            for mkey, ls, lw, al in [("chieft_aniso_on", "-", 2.1, 0.98), ("sm_aniso_on", "--", 1.65, 0.85), ("hm_aniso_on", "-.", 1.55, 0.78)]:
                rows = np.array(mods[mkey]["triple_20_30"][sp_k]["by_y_vs_pt"].get(mkey_y, []))
                if len(rows) >= 2:
                    axes[1, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw, color=col, alpha=al)

        # Row 2: Clean Midrapidity (|y|<0.05) Isolation of chiEFT vs SM vs HM & Anisotropy ON vs OFF
        for ent in h_v2:
            if ent["qualifiers"].get("$y_{cm}$") == "-0.05 - 0.05" and len(ent["points"]) > 0:
                pts = np.array(ent["points"])[::2]
                axes[2, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt="o", color="#111827", mfc="white",
                                     mew=1.5, ms=5.4, zorder=8, label="HADES $|y_{\\rm cm}|<0.05$")
        iso_specs = [
            ("chieft_aniso_on",  "#059669", "-",  2.3, r"$\chi$EFT ($K_0=240, L=59.8$) Aniso ON"),
            ("chieft_aniso_off", "#059669", ":",  1.9, r"$\chi$EFT ($K_0=240, L=59.8$) Aniso OFF"),
            ("sm_aniso_on",      "#dc2626", "--", 1.9, r"SM ($K_0=215, L=93.0$) Aniso ON"),
            ("sm_aniso_off",     "#dc2626", (0, (1.2, 2.2)), 1.6, r"SM ($K_0=215$) Aniso OFF"),
            ("hm_aniso_on",      "#2563eb", "-.", 1.8, r"HM ($K_0=380, L=93.0$) Aniso ON"),
        ]
        for mkey, col, ls, lw, lbl in iso_specs:
            rows = np.array(mods[mkey]["triple_20_30"][sp_k]["by_y_vs_pt"].get("|y|<0.05", []))
            if len(rows) >= 2:
                axes[2, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw, color=col, label=lbl)
        if ic == 0:
            axes[2, ic].legend(loc="lower left", fontsize=7.8, frameon=True)

        axes[0, ic].set_xlim(0.20, 1.98); axes[0, ic].set_ylim(-0.04, 0.74)
        axes[1, ic].set_xlim(0.20, 1.98); axes[1, ic].set_ylim(-0.34, 0.22)
        axes[2, ic].set_xlim(0.20, 1.98); axes[2, ic].set_ylim(-0.34, 0.04)
        axes[2, ic].set_xlabel(r"Transverse Momentum $p_T$ [GeV/c]")

    axes[0, 0].set_ylabel(r"Triple-Diff. $v_1(p_T;\,|y_{\rm cm}|)\cdot\mathrm{sgn}(y)$")
    axes[1, 0].set_ylabel(r"Triple-Diff. $v_2(p_T;\,|y_{\rm cm}|)$")
    axes[2, 0].set_ylabel(r"Midrapidity $v_2(p_T)$: Aniso ON vs OFF")
    save_fig(fig, "hades_20_30_triple_diff_pt.png")


if __name__ == "__main__":
    s = json.load(open(OUT_DIR / "hades_analysis_summary.json"))
    plot_fig3_triple_diff_vs_ycm(s)
    plot_fig4_triple_diff_vs_pt(s)
