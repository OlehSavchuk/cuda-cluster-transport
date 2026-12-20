#!/usr/bin/env python3
"""
Generate four publication-grade 2x5 multi-panel FOPI Au+Au (0.09 - 1.50 A GeV)
figures comparing Batched Antisymmetrized Lorentz-QMD + 24-Field HCGF + 4D
Cornelius Cooper-Frye (SM K0=215 MeV vs. HM K0=380 MeV) against FOPI data:

  1. fopi_qmd_yields_by_energy.png   : Central (b0 < 0.15) multiplicities on log scale
                                       with particle species on x-axis and 10 energy panels.
  2. fopi_qmd_v1_vs_y0_by_energy.png : Semi-central (0.25 < b0 < 0.45) directed flow v1(y0)
                                       across 10 energy panels with p, d, A=3, 4He per panel.
  3. fopi_qmd_v2_vs_ut0_by_energy.png: Semi-central mid-rapidity (|y0| < 0.4) elliptic flow
                                       v2 vs. scaled transverse momentum u_t0 = (p_T/m)/u_proj
                                       across 10 energy panels with p, d, t, 4He per panel.
  4. fopi_qmd_v2_vs_y0_by_energy.png : Semi-central elliptic flow v2(y0) across 10 energy
                                       panels with p, d, t, 4He per panel.
"""

import csv
import json
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
FOPI_ALL_JSON = ROOT / "scripts" / "fopi_exp_auau_all.json"
FOPI_250_JSON = ROOT / "scripts" / "fopi_exp_auau250.json"
OUT_ROOT = ROOT / "output" / "fopi_qmd_sm_hm_final"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
ASSETS_DIR = ROOT / "assets"
ARTIFACT_DIR = Path(os.environ.get("FOPI_ARTIFACT_DIR", "")) if os.environ.get("FOPI_ARTIFACT_DIR") else (ROOT / "output" / "artifacts_ignore")

ENERGIES = [90, 120, 150, 250, 400, 600, 800, 1000, 1200, 1500]
PANEL_LETTERS = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]

MASS_N_GEV = 0.9389187  # isospin-averaged nucleon mass [GeV]

MODEL_SPECS = [
    ("sm", "SM ($K_0 = 215$ MeV, MD)", "#c0392b", "-",  2.0),
    ("hm", "HM ($K_0 = 380$ MeV, MD)", "#1f618d", "--", 1.7),
]

SPECIES_V1 = [
    ("p",   "$p$",                        "#1f2d3d", "o"),
    ("d",   "$d$",                        "#1f77b4", "s"),
    ("A3",  "$A=3$ ($t+{}^3\\mathrm{He}$)", "#d62728", "^"),
    ("4He", "$^4\\mathrm{He}$",           "#8e44ad", "D"),
]

SPECIES_V2 = [
    ("p",   "$p$",              "#1f2d3d", "o"),
    ("d",   "$d$",              "#1f77b4", "s"),
    ("t",   "$t$",              "#d62728", "^"),
    ("4He", "$^4\\mathrm{He}$", "#8e44ad", "D"),
]


def beam_u_proj(elab_amev: float) -> float:
    """Projectile CM 4-velocity u_proj = sinh(y_cm_beam) for symmetric A+A."""
    t_lab = elab_amev * 1.0e-3
    e_lab = MASS_N_GEV + t_lab
    p_lab = math.sqrt(max(0.0, e_lab * e_lab - MASS_N_GEV * MASS_N_GEV))
    y_beam = 0.5 * math.log((e_lab + p_lab) / (e_lab - p_lab))
    return math.sinh(0.5 * y_beam)


def energy_title(idx: int, elab: int) -> str:
    ltr = PANEL_LETTERS[idx]
    if elab < 1000:
        return f"({ltr}) ${elab}\\;A$ MeV"
    return f"({ltr}) ${elab / 1000.0:.2f}\\;A$ GeV"


def load_yields(csv_base: Path) -> dict:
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
    return (
        np.array([float(r["y0"]) for r in rs]),
        np.array([float(r[c_v1]) for r in rs]),
        np.array([float(r[f"{c_v1}_err"]) for r in rs]),
        np.array([float(r[c_v2]) for r in rs]),
        np.array([float(r[f"{c_v2}_err"]) for r in rs]),
        np.array([float(r[c_n]) for r in rs]),
    )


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
    fig.savefig(p_paper, dpi=220, bbox_inches="tight", pad_inches=0.06)
    shutil.copy2(p_paper, ASSETS_DIR / filename)
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_paper, ARTIFACT_DIR / filename)
    print(f"Saved {filename} -> paper/figures, assets, and artifacts", flush=True)


def set_pub_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.8,
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_yields_by_energy(fopi_all: dict, data_dirs: dict):
    set_pub_rc()
    sps = ["p", "d", "t", "3He", "4He", "6He", "6Li", "pi-", "pi0", "pi+"]
    sp_lbls = [
        "$p$", "$d$", "$t$", "$^3\\mathrm{He}$", "$^4\\mathrm{He}$",
        "$^6\\mathrm{He}$", "$^6\\mathrm{Li}$", "$\\pi^-$", "$\\pi^0$", "$\\pi^+$"
    ]
    xp = np.arange(len(sps))
    wb = 0.36

    fig, axes = plt.subplots(2, 5, figsize=(17.2, 7.1), sharey=True)
    fig.subplots_adjust(left=0.052, right=0.992, bottom=0.105, top=0.855, wspace=0.07, hspace=0.25)

    fig.suptitle(
        "FOPI Central Au+Au ($b_0 < 0.15$, $0.09 - 1.50\\;A$ GeV): Hadron & Light-Cluster Multiplicities Across Species",
        fontsize=11.4, fontweight="bold", y=0.975
    )

    legend_handles = [
        Patch(facecolor="#c0392b", edgecolor="#922b21", lw=0.7, alpha=0.88,
              label="QMD + 4D Cooper-Frye: SM ($K_0 = 215$ MeV, MD)"),
        Patch(facecolor="#1f618d", edgecolor="#154360", lw=0.7, alpha=0.88,
              label="QMD + 4D Cooper-Frye: HM ($K_0 = 380$ MeV, MD)"),
        Line2D([0], [0], color="#111111", marker="o", ls="none", ms=5.6,
               mfc="#ffffff", mew=1.55, label="FOPI Experiment ($b_0 < 0.15$)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.52, 0.932), frameon=True, edgecolor="#cccccc")

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        ax.set_title(energy_title(idx, elab), fontweight="bold", pad=5)

        for m_idx, (tag, _, col, _, _) in enumerate(MODEL_SPECS):
            ym = load_yields(data_dirs[tag] / f"c1_{tag}_{elab:04d}.csv")
            off = (m_idx - 0.5) * wb
            vals = [max(1.0e-4, ym.get(s, (0.0, 0.0))[0]) for s in sps]
            errs = [ym.get(s, (0.0, 0.0))[1] for s in sps]
            edge = "#922b21" if tag == "sm" else "#154360"
            ax.bar(xp + off, vals, yerr=errs, width=wb, color=col, edgecolor=edge,
                   linewidth=0.5, alpha=0.88, error_kw={"lw": 0.8, "capsize": 1.5, "ecolor": "#333333"})

        exp_ylds = fopi_all[str(elab)]["central_yields_b0_lt_015"]
        exp_idx = [i for i, s in enumerate(sps) if s in exp_ylds]
        if exp_idx:
            ax.errorbar(
                xp[exp_idx],
                [exp_ylds[sps[i]]["val"] for i in exp_idx],
                yerr=[exp_ylds[sps[i]]["err"] for i in exp_idx],
                fmt="o", color="#111111", mfc="#ffffff", mew=1.55, ms=5.2,
                elinewidth=1.35, capsize=2.4, zorder=8
            )

        ax.axvline(6.5, color="#7f8c8d", ls="--", lw=0.85, alpha=0.75)
        ax.set_yscale("log")
        ax.set_ylim(4.0e-4, 280.0)
        ax.set_xlim(-0.65, len(sps) - 0.35)
        ax.set_xticks(xp)
        ax.set_xticklabels(sp_lbls, rotation=32, ha="right", fontsize=8.0)
        ax.grid(axis="y", which="major", alpha=0.30, lw=0.7)
        ax.grid(axis="y", which="minor", alpha=0.13, lw=0.5)

        if c == 0:
            ax.set_ylabel("Central Multiplicity $M$ ($b_0 < 0.15$)")
        if r == 1:
            ax.set_xlabel("Particle Species")

    save_all_targets(fig, "fopi_qmd_yields_by_energy.png")
    plt.close(fig)


def build_flow_legend_handles(species_list, include_fopi=True):
    handles = [
        Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.35, ms=5.2, lw=2.0, label=lbl)
        for _, lbl, col, mk in species_list
    ]
    handles.append(Line2D([0], [0], color="#333333", ls="-",  lw=2.1, label="SM ($K_0 = 215$ MeV, MD)"))
    handles.append(Line2D([0], [0], color="#333333", ls="--", lw=1.75, label="HM ($K_0 = 380$ MeV, MD)"))
    if include_fopi:
        handles.append(Line2D([0], [0], color="#333333", marker="o", ls="none",
                              mfc="white", mew=1.4, ms=5.2, label="FOPI Exp."))
    return handles


def plot_v1_vs_y0_by_energy(fopi_all: dict, data_dirs: dict):
    set_pub_rc()
    fig, axes = plt.subplots(2, 5, figsize=(17.2, 7.0), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.052, right=0.992, bottom=0.095, top=0.855, wspace=0.075, hspace=0.18)

    fig.suptitle(
        "FOPI Semi-Central Au+Au ($0.25 < b_0 < 0.45$, $0.09 - 1.50\\;A$ GeV): Directed Flow $v_1(y_0)$ Across Species",
        fontsize=11.4, fontweight="bold", y=0.975
    )

    handles = build_flow_legend_handles(SPECIES_V1, include_fopi=True)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.932), frameon=True, edgecolor="#cccccc")

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        ax.set_title(energy_title(idx, elab), fontweight="bold", pad=5)

        fopi_e = fopi_all[str(elab)]
        ut_cut = float(fopi_e["v1_ut0_cut"])
        v1_exp = fopi_e.get("v1_y0", {})

        for sp, _, col, mk in SPECIES_V1:
            for tag, _, _, ls, lw in MODEL_SPECS:
                ys, v1s, e1s, _, _, ns = load_rap(data_dirs[tag] / f"c2_{tag}_{elab:04d}.csv", sp, ut_cut)
                sel = (np.abs(ys) <= 1.08) & (ns >= 15)
                if np.count_nonzero(sel) >= 2:
                    ax.plot(ys[sel], v1s[sel], ls=ls, color=col, lw=lw,
                            alpha=(1.0 if tag == "sm" else 0.88))
                    if tag == "sm":
                        ax.fill_between(ys[sel], v1s[sel] - e1s[sel], v1s[sel] + e1s[sel],
                                        color=col, alpha=0.11)

            if sp in v1_exp:
                ep = v1_exp[sp]
                stride = 2 if len(ep) > 13 else 1
                ax.errorbar(
                    [p["y0"] for p in ep[::stride]],
                    [p["v1"] for p in ep[::stride]],
                    yerr=[p["err"] for p in ep[::stride]],
                    fmt=mk, color=col, mfc="white", mew=1.3, ms=4.5,
                    elinewidth=1.0, capsize=1.8, zorder=6
                )

        ax.axhline(0.0, color="#888888", ls=":", lw=0.85)
        ax.axvline(0.0, color="#888888", ls=":", lw=0.85)
        ax.set_xlim(-1.12, 1.12)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.grid(alpha=0.25, lw=0.65)
        ax.text(0.04, 0.88, f"$u_{{t0}} > {ut_cut:.1f}$", transform=ax.transAxes,
                fontsize=8.0, color="#333333",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78})

        if c == 0:
            ax.set_ylabel("Directed Flow $v_1(y_0)$")
        if r == 1:
            ax.set_xlabel("Normalized Rapidity $y_0 = y / y_{\\mathrm{proj}}$")

    axes[0, 0].set_ylim(-0.82, 0.82)
    axes[1, 0].set_ylim(-0.86, 0.86)

    save_all_targets(fig, "fopi_qmd_v1_vs_y0_by_energy.png")
    plt.close(fig)


def plot_v2_vs_ut0_by_energy(fopi_all: dict, data_dirs: dict):
    set_pub_rc()
    fig, axes = plt.subplots(2, 5, figsize=(17.2, 7.1), sharex=True)
    fig.subplots_adjust(left=0.056, right=0.992, bottom=0.095, top=0.855, wspace=0.19, hspace=0.19)

    fig.suptitle(
        "FOPI Semi-Central Au+Au ($0.25 < b_0 < 0.45$, $|y_0| < 0.4$): Elliptic Flow $v_2(u_{t0})$ vs. Scaled Transverse Momentum",
        fontsize=11.3, fontweight="bold", y=0.975
    )

    handles = build_flow_legend_handles(SPECIES_V2, include_fopi=True)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.932), frameon=True, edgecolor="#cccccc")

    custom_ylims = {
        90:   (-0.085, 0.082),
        120:  (-0.235, 0.055),
        150:  (-0.295, 0.045),
        250:  (-0.315, 0.035),
        400:  (-0.315, 0.035),
        600:  (-0.315, 0.035),
        800:  (-0.315, 0.035),
        1000: (-0.315, 0.035),
        1200: (-0.315, 0.035),
        1500: (-0.295, 0.035),
    }

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        ax.set_title(energy_title(idx, elab), fontweight="bold", pad=5)

        fopi_e = fopi_all[str(elab)]
        v2_exp = fopi_e.get("v2_ut0_y0_lt_04", {})
        pt_scale_gev = MASS_N_GEV * beam_u_proj(elab)

        for sp, _, col, mk in SPECIES_V2:
            for tag, _, _, ls, lw in MODEL_SPECS:
                us, v2s, e2s, nsu = load_ut0(data_dirs[tag] / f"c2_{tag}_{elab:04d}.csv", sp)
                max_err = 0.030 if sp == "4He" else 0.042
                min_cnt = 90 if sp == "4He" else 45
                sel = (us >= 0.0) & (us < 1.0) & (nsu >= min_cnt) & (e2s <= max_err)
                if np.count_nonzero(sel) >= 2:
                    ax.plot(us[sel], v2s[sel], ls=ls, color=col, lw=lw,
                            alpha=(1.0 if tag == "sm" else 0.88))
                    if tag == "sm":
                        ax.fill_between(us[sel], v2s[sel] - e2s[sel], v2s[sel] + e2s[sel],
                                        color=col, alpha=0.10)

            if sp in v2_exp:
                eu = [p for p in v2_exp[sp] if p["ut0"] < 1.0]
                if eu:
                    stride = 2 if len(eu) > 10 else 1
                    ax.errorbar(
                        [p["ut0"] for p in eu[::stride]],
                        [p["v2"] for p in eu[::stride]],
                        yerr=[p["err"] for p in eu[::stride]],
                        fmt=mk, color=col, mfc="white", mew=1.3, ms=4.6,
                        elinewidth=1.0, capsize=1.8, zorder=6
                    )

        ax.axhline(0.0, color="#888888", ls=":", lw=0.9)
        ax.set_xlim(0.0, 1.02)
        ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
        ax.set_ylim(*custom_ylims[elab])
        ax.grid(alpha=0.25, lw=0.65)
        badge_y = 0.06 if elab != 90 else 0.06
        ax.text(0.04, badge_y,
                f"$|y_0|<0.4$\n$p_T/(A u_{{t0}})={pt_scale_gev:.2f}$ GeV/$c$",
                transform=ax.transAxes, fontsize=7.3, color="#333333",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.80})

        if c == 0:
            ax.set_ylabel("Elliptic Flow $v_2(u_{t0})$")
        if r == 1:
            ax.set_xlabel("Scaled $p_T$: $u_{t0} = (p_T/m)/u_{\\mathrm{proj}}$")

    save_all_targets(fig, "fopi_qmd_v2_vs_ut0_by_energy.png")
    plt.close(fig)


def plot_v2_vs_y0_by_energy(fopi_all: dict, fopi_250: dict, data_dirs: dict):
    set_pub_rc()
    fig, axes = plt.subplots(2, 5, figsize=(17.2, 7.1), sharex=True)
    fig.subplots_adjust(left=0.056, right=0.992, bottom=0.095, top=0.855, wspace=0.19, hspace=0.19)

    fig.suptitle(
        "FOPI Semi-Central Au+Au ($0.25 < b_0 < 0.45$, $0.09 - 1.50\\;A$ GeV): Rapidity-Dependent Elliptic Flow $v_2(y_0)$ Across Species",
        fontsize=11.3, fontweight="bold", y=0.975
    )

    handles = build_flow_legend_handles(SPECIES_V2, include_fopi=True)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.52, 0.932), frameon=True, edgecolor="#cccccc")

    custom_ylims = {
        90:   (-0.115, 0.075),
        120:  (-0.240, 0.075),
        150:  (-0.320, 0.085),
        250:  (-0.455, 0.160),
        400:  (-0.275, 0.340),
        600:  (-0.255, 0.325),
        800:  (-0.215, 0.325),
        1000: (-0.185, 0.325),
        1200: (-0.195, 0.335),
        1500: (-0.175, 0.355),
    }

    for idx, elab in enumerate(ENERGIES):
        r, c = divmod(idx, 5)
        ax = axes[r, c]
        ax.set_title(energy_title(idx, elab), fontweight="bold", pad=5)

        fopi_e = fopi_all[str(elab)]
        ut_cut = float(fopi_e["v1_ut0_cut"])

        for sp, _, col, mk in SPECIES_V2:
            for tag, _, _, ls, lw in MODEL_SPECS:
                ys, _, _, v2s, e2s, ns = load_rap(data_dirs[tag] / f"c2_{tag}_{elab:04d}.csv", sp, ut_cut)
                sel = (np.abs(ys) <= 1.02) & (ns >= 25) & (e2s <= 0.045)
                if np.count_nonzero(sel) >= 2:
                    ax.plot(ys[sel], v2s[sel], ls=ls, color=col, lw=lw,
                            alpha=(1.0 if tag == "sm" else 0.88))
                    if tag == "sm":
                        ax.fill_between(ys[sel], v2s[sel] - e2s[sel], v2s[sel] + e2s[sel],
                                        color=col, alpha=0.10)

        if elab == 250 and fopi_250:
            ep = [p for p in fopi_250.get("v2_y0_proton_ut0_gt_08", []) if abs(p["y0"]) <= 1.05]
            if ep:
                ax.errorbar(
                    [p["y0"] for p in ep[::2]],
                    [p["v2"] for p in ep[::2]],
                    yerr=[p["err"] for p in ep[::2]],
                    fmt="o", color="#1f2d3d", mfc="white", mew=1.35, ms=4.7,
                    elinewidth=1.05, capsize=1.8, zorder=6
                )

        ax.axhline(0.0, color="#888888", ls=":", lw=0.85)
        ax.axvline(0.0, color="#888888", ls=":", lw=0.85)
        ax.set_xlim(-1.08, 1.08)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_ylim(*custom_ylims[elab])
        ax.grid(alpha=0.25, lw=0.65)
        bx = 0.04 if elab == 90 else 0.36
        ax.text(bx, 0.88, f"$u_{{t0}} > {ut_cut:.1f}$", transform=ax.transAxes,
                fontsize=7.9, color="#333333",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.80})

        if c == 0:
            ax.set_ylabel("Elliptic Flow $v_2(y_0)$")
        if r == 1:
            ax.set_xlabel("Normalized Rapidity $y_0 = y / y_{\\mathrm{proj}}$")

    save_all_targets(fig, "fopi_qmd_v2_vs_y0_by_energy.png")
    plt.close(fig)


def main():
    fopi_all = json.load(open(FOPI_ALL_JSON))["data"]
    fopi_250 = json.load(open(FOPI_250_JSON)) if FOPI_250_JSON.exists() else {}
    data_dirs = {
        "sm": OUT_ROOT / "sm_nev1200_m20",
        "hm": OUT_ROOT / "hm_nev1200_m20",
    }
    for tag, d in data_dirs.items():
        if not d.exists():
            raise FileNotFoundError(f"Missing FOPI QMD output directory for {tag}: {d}")

    plot_yields_by_energy(fopi_all, data_dirs)
    plot_v1_vs_y0_by_energy(fopi_all, data_dirs)
    plot_v2_vs_ut0_by_energy(fopi_all, data_dirs)
    plot_v2_vs_y0_by_energy(fopi_all, fopi_250, data_dirs)


if __name__ == "__main__":
    main()
