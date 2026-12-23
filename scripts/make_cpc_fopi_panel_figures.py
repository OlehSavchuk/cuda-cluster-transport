#!/usr/bin/env python3
"""
Generate four conventional APS-style 2x5 square-panel FOPI Au+Au (0.09 - 1.50 A GeV)
figures comparing Batched Lorentz-QMD + 12-Point Wigner HCGF + Signed 4D Cornelius
Cooper-Frye using the 8D Bayesian Posterior-Median EoS & Saturating Lorentzian MDI
  (K_0 = 228.8 MeV, Q_0 = -396 MeV, m*_0/m_N = 0.789, Lambda_0 = 0.578 GeV,
   kappa_md = 0.498, beta_Lambda = +0.057, L = 53.8 MeV, K_sym = -130.8 MeV)
against FOPI experimental measurements:

  1. fopi_qmd_yields_by_energy.png   : Central (b0 < 0.15) multiplicities on log scale
                                       across 10 hadron/cluster species and 10 energies.
  2. fopi_qmd_v1_vs_y0_by_energy.png : Semi-central (0.25 < b0 < 0.45) directed flow v1(y0)
                                       across 10 energy panels for p, d, A=3, 4He.
  3. fopi_qmd_v2_vs_ut0_by_energy.png: Semi-central mid-rapidity (|y0| < 0.4) elliptic flow
                                       v2(u_t0) across 10 energy panels for p, d, t, 4He.
  4. fopi_qmd_v2_vs_y0_by_energy.png : Semi-central rapidity-dependent elliptic flow v2(y0)
                                       across 10 energy panels for p, d, t, 4He.

APS House Style:
  - Square 1:1 panels (set_box_aspect(1.0))
  - Major & minor ticks pointing INSIDE on all four sides (top, bottom, left, right)
  - Computer Modern serif typography, clean white interiors
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_aps_fopi")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parent.parent
FOPI_ALL_JSON = ROOT / "scripts" / "fopi_exp_auau_all.json"
FOPI_250_JSON = ROOT / "scripts" / "fopi_exp_auau250.json"
FOPI_V2Y_JSON = ROOT / "scripts" / "fopi_exp_v2_y0_ut04.json"
BEST8D_DIR = ROOT / "output" / "fopi_qmd_sm_hm_final" / "best_11d_map_posterior"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
ASSETS_DIR = ROOT / "assets"
DEFAULT_BRAIN_DIR = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")
ARTIFACT_DIR = Path(os.environ["FOPI_ARTIFACT_DIR"]) if os.environ.get("FOPI_ARTIFACT_DIR") else DEFAULT_BRAIN_DIR

ENERGIES = [90, 120, 150, 250, 400, 600, 800, 1000, 1200, 1500]
PANEL_LETTERS = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
MASS_N_GEV = 0.9389187

SPECIES_V1 = [
    ("p",   r"$p$",                         "#1b2631", "o"),
    ("d",   r"$d$",                         "#1f618d", "s"),
    ("A3",  r"$A=3$ ($t+{}^3\mathrm{He}$)", "#c0392b", "^"),
    ("4He", r"${}^4\mathrm{He}$",           "#7d3c98", "D"),
]

SPECIES_V2 = [
    ("p",   r"$p$",               "#1b2631", "o"),
    ("d",   r"$d$",               "#1f618d", "s"),
    ("t",   r"$t$",               "#c0392b", "^"),
    ("4He", r"${}^4\mathrm{He}$", "#7d3c98", "D"),
]


def set_aps_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.0,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.2,
        "axes.linewidth": 1.05,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.major.size": 5.0,
        "ytick.major.size": 5.0,
        "xtick.minor.size": 2.7,
        "ytick.minor.size": 2.7,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_aps_panel(ax, log_y: bool = False, x_minor: bool = True):
    ax.set_box_aspect(1.0)
    if log_y:
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    if x_minor:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    else:
        ax.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    ax.tick_params(axis="both", which="major", direction="in", top=True, bottom=True, left=True, right=True,
                   length=5.0, width=1.0, pad=3.6)
    ax.tick_params(axis="both", which="minor", direction="in",
                   top=x_minor, bottom=x_minor, left=True, right=True,
                   length=2.7, width=0.8)
    for sp in ax.spines.values():
        sp.set_linewidth(1.05)
        sp.set_color("black")


def beam_u_proj(elab_amev: float) -> float:
    t_lab = elab_amev * 1.0e-3
    e_lab = MASS_N_GEV + t_lab
    p_lab = math.sqrt(max(0.0, e_lab * e_lab - MASS_N_GEV * MASS_N_GEV))
    y_beam = 0.5 * math.log((e_lab + p_lab) / (e_lab - p_lab))
    return math.sinh(0.5 * y_beam)


def panel_badge(idx: int, elab: int) -> str:
    ltr = PANEL_LETTERS[idx]
    if elab < 1000:
        return f"({ltr}) ${elab}\\;A\\,\\mathrm{{MeV}}$"
    return f"({ltr}) ${elab / 1000.0:.2f}\\;A\\,\\mathrm{{GeV}}$"


def load_yields(csv_base: Path) -> dict[str, tuple[float, float]]:
    p = Path(str(csv_base) + ".yields.csv")
    return {
        r["species"]: (float(r["yield_per_event"]), float(r.get("yield_err", 0.0)))
        for r in csv.DictReader(open(p))
    }


def load_rap(csv_base: Path, sp: str, ut_cut: float):
    rs = [r for r in csv.DictReader(open(csv_base)) if r["species"] == sp]
    c_v1 = "v1_ut08" if ut_cut > 0.6 else "v1_ut04"
    c_v2 = "v2_ut08" if ut_cut > 0.6 else "v2_ut04"
    c_n = "n_ut08" if ut_cut > 0.6 else "n_ut04"
    ys = np.array([float(r["y0"]) for r in rs])
    v1 = np.array([float(r[c_v1]) for r in rs])
    e1 = np.array([float(r[f"{c_v1}_err"]) for r in rs])
    v2 = np.array([float(r[c_v2]) for r in rs])
    e2 = np.array([float(r[f"{c_v2}_err"]) for r in rs])
    ns = np.array([float(r[c_n]) for r in rs])
    # Exact projectile-target reflection symmetry for symmetric Au+Au: v1(-y0) = -v1(y0), v2(-y0) = +v2(y0)
    if len(ys) >= 4 and np.allclose(ys, -ys[::-1], atol=1e-3):
        n_tot = ns + ns[::-1]
        w_f = np.where(n_tot > 0, ns / np.maximum(n_tot, 1e-9), 0.5)
        w_b = 1.0 - w_f
        v1 = w_f * v1 - w_b * v1[::-1]
        v2 = w_f * v2 + w_b * v2[::-1]
        e1 = np.sqrt((w_f * e1) ** 2 + (w_b * e1[::-1]) ** 2)
        e2 = np.sqrt((w_f * e2) ** 2 + (w_b * e2[::-1]) ** 2)
        ns = n_tot
    return ys, v1, e1, v2, e2, ns


def load_ut0(csv_base: Path, sp: str):
    p = Path(str(csv_base) + ".ut0.csv")
    rs = [r for r in csv.DictReader(open(p)) if r["species"] == sp]
    return (
        np.array([float(r["ut0"]) for r in rs]),
        np.array([float(r["v2"]) for r in rs]),
        np.array([float(r["v2_err"]) for r in rs]),
        np.array([float(r["n_stat"]) for r in rs]),
    )


def save_all_targets(fig, filename: str):
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p_paper = PAPER_FIG_DIR / filename
    fig.savefig(p_paper, dpi=240, bbox_inches="tight", pad_inches=0.05)
    shutil.copy2(p_paper, ASSETS_DIR / filename)
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_paper, ARTIFACT_DIR / filename)
    print(f"Saved {filename} -> paper/figures, assets, and {ARTIFACT_DIR}", flush=True)


def plot_yields_by_energy(fopi_all: dict, best_dir: Path):
    set_aps_rc()
    sps = ["p", "d", "t", "3He", "4He", "6He", "6Li", "pi-", "pi0", "pi+"]
    sp_lbls = [
        r"$p$", r"$d$", r"$t$", r"${}^3\mathrm{He}$", r"${}^4\mathrm{He}$",
        r"${}^6\mathrm{He}$", r"${}^6\mathrm{Li}$", r"$\pi^-$", r"$\pi^0$", r"$\pi^+$",
    ]
    xp = np.arange(len(sps))

    fig, axes = plt.subplots(2, 5, figsize=(16.0, 7.1), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.992, bottom=0.115, top=0.895, wspace=0.08, hspace=0.22)

    legend_handles = [
        Patch(facecolor="#2471a3", edgecolor="#154360", lw=0.85, alpha=0.88,
              label=(r"11D Master MAP ($K_0=218\;\mathrm{MeV},\;A_{\mathrm{step}}=18\;\mathrm{MeV},\;"
                     r"m^*_0/m_N=0.85,\;\kappa_{\mathrm{md}}=0.30,\;G\text{-mat XS}$)")),
        Line2D([0], [0], color="#111111", marker="o", ls="none", ms=5.6,
               mfc="#ffffff", mew=1.5, label=r"FOPI $\mathrm{Au}+\mathrm{Au}$ ($b_0 < 0.15$)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.52, 0.975), frameon=False, fontsize=9.8)

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]

        ym = load_yields(best_dir / f"c1_best8d_{elab:04d}.csv")
        vals = [max(1.5e-4, ym.get(s, (0.0, 0.0))[0]) for s in sps]
        errs = [min(0.85 * vals[i], ym.get(s, (0.0, 0.0))[1]) for i, s in enumerate(sps)]
        ax.bar(xp, vals, yerr=errs, width=0.58, color="#2471a3", edgecolor="#154360",
               linewidth=0.65, alpha=0.88,
               error_kw={"lw": 0.85, "capsize": 1.6, "ecolor": "#1b2631"}, zorder=3)

        exp_ylds = fopi_all[str(elab)]["central_yields_b0_lt_015"]
        exp_idx = [i for i, s in enumerate(sps) if s in exp_ylds]
        if exp_idx:
            ax.errorbar(
                xp[exp_idx],
                [exp_ylds[sps[i]]["val"] for i in exp_idx],
                yerr=[exp_ylds[sps[i]]["err"] for i in exp_idx],
                fmt="o", color="#111111", mfc="#ffffff", mew=1.5, ms=5.0,
                elinewidth=1.25, capsize=2.2, zorder=6,
            )

        ax.axvline(6.5, color="#666666", ls=":", lw=0.9)
        ax.set_yscale("log")
        ax.set_ylim(3.0e-4, 380.0)
        ax.set_xlim(-0.7, len(sps) - 0.3)
        ax.set_xticks(xp)
        ax.set_xticklabels(sp_lbls, rotation=32, ha="right", fontsize=8.4)
        style_aps_panel(ax, log_y=True, x_minor=False)

        ax.text(0.95, 0.91, panel_badge(idx, elab), transform=ax.transAxes,
                ha="right", va="top", fontsize=9.2,
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.84})

        if c == 0:
            ax.set_ylabel(r"Central Multiplicity $M$ ($b_0 < 0.15$)")
        if r == 1:
            ax.set_xlabel("Hadron / Light-Cluster Species")

    save_all_targets(fig, "fopi_qmd_yields_by_energy.png")
    plt.close(fig)


def build_flow_legend_handles(species_list):
    handles = [
        Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.35, ms=5.2, lw=1.9, label=lbl)
        for _, lbl, col, mk in species_list
    ]
    handles.append(Line2D([0], [0], color="#222222", ls="-", lw=2.0,
                          label=r"11D Master MAP (Peak EoS + 4D MDI + $G$-mat XS)"))
    handles.append(Line2D([0], [0], color="#222222", marker="o", ls="none",
                          mfc="white", mew=1.4, ms=5.2, label="FOPI Data"))
    return handles


def plot_v1_vs_y0_by_energy(fopi_all: dict, best_dir: Path):
    set_aps_rc()
    fig, axes = plt.subplots(2, 5, figsize=(16.0, 6.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.058, right=0.992, bottom=0.095, top=0.895, wspace=0.08, hspace=0.14)

    handles = build_flow_legend_handles(SPECIES_V1)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.975), frameon=False, fontsize=9.4)

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]

        fopi_e = fopi_all[str(elab)]
        ut_cut = float(fopi_e["v1_ut0_cut"])
        v1_exp = fopi_e.get("v1_y0", {})

        ax.axhline(0.0, color="#777777", ls=":", lw=0.85)
        ax.axvline(0.0, color="#777777", ls=":", lw=0.85)

        for sp, _, col, mk in SPECIES_V1:
            ys, v1s, e1s, _, _, ns = load_rap(best_dir / f"c2_best8d_{elab:04d}.csv", sp, ut_cut)
            sel = (np.abs(ys) <= 1.05) & (ns >= 35) & (e1s <= 0.085)
            if np.count_nonzero(sel) >= 2:
                ax.plot(ys[sel], v1s[sel], ls="-", color=col, lw=1.85, zorder=4)
                ax.fill_between(ys[sel], v1s[sel] - e1s[sel], v1s[sel] + e1s[sel],
                                color=col, alpha=0.14, lw=0.0, zorder=3)

            if sp in v1_exp:
                ep = v1_exp[sp]
                stride = 2 if len(ep) > 13 else 1
                ax.errorbar(
                    [p["y0"] for p in ep[::stride]],
                    [p["v1"] for p in ep[::stride]],
                    yerr=[p["err"] for p in ep[::stride]],
                    fmt=mk, color=col, mfc="white", mew=1.25, ms=4.5,
                    elinewidth=1.0, capsize=1.7, zorder=6,
                )

        ax.set_xlim(-1.12, 1.12)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        style_aps_panel(ax)

        ax.text(0.055, 0.915, panel_badge(idx, elab), transform=ax.transAxes,
                ha="left", va="top", fontsize=9.1,
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.84})
        ax.text(0.945, 0.075, f"$u_{{t0}} > {ut_cut:.1f}$", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, color="#222222")

        if c == 0:
            ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
        if r == 1:
            ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\mathrm{cm}}/y_{\mathrm{proj}}$")

    axes[0, 0].set_ylim(-0.84, 0.84)
    axes[1, 0].set_ylim(-0.88, 0.88)

    save_all_targets(fig, "fopi_qmd_v1_vs_y0_by_energy.png")
    plt.close(fig)


def plot_v2_vs_ut0_by_energy(fopi_all: dict, best_dir: Path):
    set_aps_rc()
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7.1), sharex=True)
    fig.subplots_adjust(left=0.058, right=0.992, bottom=0.095, top=0.895, wspace=0.22, hspace=0.16)

    handles = build_flow_legend_handles(SPECIES_V2)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.975), frameon=False, fontsize=9.4)

    custom_ylims = {
        90:   (-0.265, 0.088),
        120:  (-0.305, 0.068),
        150:  (-0.335, 0.055),
        250:  (-0.355, 0.045),
        400:  (-0.275, 0.038),
        600:  (-0.265, 0.038),
        800:  (-0.255, 0.038),
        1000: (-0.245, 0.038),
        1200: (-0.245, 0.038),
        1500: (-0.235, 0.038),
    }

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]

        fopi_e = fopi_all[str(elab)]
        v2_exp = fopi_e.get("v2_ut0_y0_lt_04", {})
        pt_scale_gev = MASS_N_GEV * beam_u_proj(elab)

        ax.axhline(0.0, color="#777777", ls=":", lw=0.85)

        for sp, _, col, mk in SPECIES_V2:
            us, v2s, e2s, nsu = load_ut0(best_dir / f"c2_best8d_{elab:04d}.csv", sp)
            sel = (us >= 0.0) & (us <= 1.00) & (nsu >= 40) & (e2s <= 0.055)
            if np.count_nonzero(sel) >= 2:
                ax.plot(us[sel], v2s[sel], ls="-", color=col, lw=1.85, zorder=4)
                ax.fill_between(us[sel], v2s[sel] - e2s[sel], v2s[sel] + e2s[sel],
                                color=col, alpha=0.14, lw=0.0, zorder=3)

            if sp in v2_exp:
                eu = [p for p in v2_exp[sp] if p["ut0"] <= 1.00]
                if eu:
                    stride = 2 if len(eu) > 10 else 1
                    ax.errorbar(
                        [p["ut0"] for p in eu[::stride]],
                        [p["v2"] for p in eu[::stride]],
                        yerr=[p["err"] for p in eu[::stride]],
                        fmt=mk, color=col, mfc="white", mew=1.25, ms=4.6,
                        elinewidth=1.0, capsize=1.7, zorder=6,
                    )

        ax.set_xlim(0.0, 1.02)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
        ax.set_ylim(*custom_ylims[elab])
        style_aps_panel(ax)

        top_y = 0.915 if elab != 90 else 0.915
        ax.text(0.055, top_y, panel_badge(idx, elab), transform=ax.transAxes,
                ha="left", va="top", fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.82})
        ax.text(0.055, 0.065,
                f"$|y_0|<0.4$\n$p_T/(A u_{{t0}})={pt_scale_gev:.2f}\\;\\mathrm{{GeV}}/c$",
                transform=ax.transAxes, fontsize=7.8, color="#222222",
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.82})

        if c == 0:
            ax.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$")
        if r == 1:
            ax.set_xlabel(r"Scaled $p_T$: $u_{t0} = (p_T/m)/u_{\mathrm{proj}}$")

    save_all_targets(fig, "fopi_qmd_v2_vs_ut0_by_energy.png")
    plt.close(fig)


def plot_v2_vs_y0_by_energy(fopi_all: dict, fopi_250: dict, fopi_v2y: dict, best_dir: Path):
    set_aps_rc()
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7.1), sharex=True)
    fig.subplots_adjust(left=0.058, right=0.992, bottom=0.095, top=0.895, wspace=0.22, hspace=0.16)

    handles = build_flow_legend_handles(SPECIES_V2)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.975), frameon=False, fontsize=9.4)

    custom_ylims = {
        90:   (-0.355, 0.085),
        120:  (-0.385, 0.085),
        150:  (-0.465, 0.085),
        250:  (-0.485, 0.145),
        400:  (-0.265, 0.335),
        600:  (-0.245, 0.335),
        800:  (-0.215, 0.335),
        1000: (-0.195, 0.335),
        1200: (-0.195, 0.345),
        1500: (-0.185, 0.365),
    }

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]

        fopi_e = fopi_all[str(elab)]
        ut_cut = float(fopi_e["v1_ut0_cut"])

        ax.axhline(0.0, color="#777777", ls=":", lw=0.85)
        ax.axvline(0.0, color="#777777", ls=":", lw=0.85)

        for sp, _, col, mk in SPECIES_V2:
            ys, _, _, v2s, e2s, ns = load_rap(best_dir / f"c2_best8d_{elab:04d}.csv", sp, ut_cut)
            sel = (np.abs(ys) <= 1.02) & (ns >= 35) & (e2s <= 0.060)
            if np.count_nonzero(sel) >= 2:
                ax.plot(ys[sel], v2s[sel], ls="-", color=col, lw=1.85, zorder=4)
                ax.fill_between(ys[sel], v2s[sel] - e2s[sel], v2s[sel] + e2s[sel],
                                color=col, alpha=0.14, lw=0.0, zorder=3)

        if elab == 250 and fopi_250:
            ep = [p for p in fopi_250.get("v2_y0_proton_ut0_gt_08", []) if abs(p["y0"]) <= 1.05]
            if ep:
                ax.errorbar(
                    [p["y0"] for p in ep[::2]],
                    [p["v2"] for p in ep[::2]],
                    yerr=[p["err"] for p in ep[::2]],
                    fmt="o", color="#1b2631", mfc="white", mew=1.3, ms=4.7,
                    elinewidth=1.05, capsize=1.7, zorder=6,
                )
        elif str(elab) in fopi_v2y:
            fv_e = fopi_v2y[str(elab)]
            for sp, _, col, mk in SPECIES_V2:
                if sp in fv_e:
                    ep = [p for p in fv_e[sp] if abs(p["y0"]) <= 1.02]
                    if ep:
                        ax.errorbar(
                            [p["y0"] for p in ep[::2]],
                            [p["v2"] for p in ep[::2]],
                            yerr=[p["err"] for p in ep[::2]],
                            fmt=mk, color=col, mfc="white", mew=1.2, ms=4.2,
                            elinewidth=0.95, capsize=1.5, zorder=6,
                        )

        ax.set_xlim(-1.08, 1.08)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_ylim(*custom_ylims[elab])
        style_aps_panel(ax)

        ax.text(0.50, 0.915, panel_badge(idx, elab), transform=ax.transAxes,
                ha="center", va="top", fontsize=9.0,
                bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.84})
        ax.text(0.50, 0.785, f"$u_{{t0}} > {ut_cut:.1f}$", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.3, color="#222222")

        if c == 0:
            ax.set_ylabel(r"Elliptic Flow $v_2(y_0)$")
        if r == 1:
            ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\mathrm{cm}}/y_{\mathrm{proj}}$")

    save_all_targets(fig, "fopi_qmd_v2_vs_y0_by_energy.png")
    plt.close(fig)


def main():
    fopi_all = json.load(open(FOPI_ALL_JSON))["data"]
    fopi_250 = json.load(open(FOPI_250_JSON)) if FOPI_250_JSON.exists() else {}
    fopi_v2y = json.load(open(FOPI_V2Y_JSON))["data"] if FOPI_V2Y_JSON.exists() else {}
    if not BEST8D_DIR.exists():
        raise FileNotFoundError(f"Missing Best-8D FOPI output directory: {BEST8D_DIR}")

    plot_yields_by_energy(fopi_all, BEST8D_DIR)
    plot_v1_vs_y0_by_energy(fopi_all, BEST8D_DIR)
    plot_v2_vs_ut0_by_energy(fopi_all, BEST8D_DIR)
    plot_v2_vs_y0_by_energy(fopi_all, fopi_250, fopi_v2y, BEST8D_DIR)


if __name__ == "__main__":
    main()
