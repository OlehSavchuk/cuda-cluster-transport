#!/usr/bin/env python3
"""
Generate Publication Figures for HADES Au+Au (1.23 AGeV) GP-MCMC Bayesian Inference:
  1. hades_bayesian_corner_posterior.png    : 3x3 Corner Posterior (K_0, L, alpha_aniso) + Observable
                                              Decomposition (dv1/dy', v2, d2v2/dy2) + GP LOO-CV inset.
  2. hades_bayesian_posterior_predictive.png: 2x3 Centrality Posterior Predictive 68% & 95% Credible Bands
                                              for dv1/dy', v2, and d^2v2/d(y')^2 across 0-10%..30-40%.
"""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_bayes")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import gaussian_kde

from analyze_hades_flow import HEP_EPJA, OUT_DIR, parse_hep_yaml
from hades_eos_utils import save_fig as save_fig_dirs

ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = ROOT / "output" / "hades_auau1230_bayes_design"
ASSETS_DIR = ROOT / "assets"

CENT_KEYS = ["c00_10", "c10_20", "c20_30", "c30_40"]
CENT_X = [5.0, 15.0, 25.0, 35.0]
CENT_LBLS = ["0-10%", "10-20%", "20-30%", "30-40%"]
SP_STYLE = [("p", "Protons", "$p$", "#1e293b", "o"),
            ("d", "Deuterons", "$d$", "#1d4ed8", "s"),
            ("t", "Tritons", "$t$", "#dc2626", "^")]


def save_fig(fig, name: str):
    save_fig_dirs(fig, name, [ASSETS_DIR], dpi=220)
    print(f"Saved {name}")
    plt.close(fig)


def plot_corner_and_diagnostics(bsum: dict):
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.0, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    ch_joint = np.load(DESIGN_DIR / "mcmc_joint.npy")
    ch_eft   = np.load(DESIGN_DIR / "mcmc_joint_chieft.npy")
    ch_v1    = np.load(DESIGN_DIR / "mcmc_dv1_only.npy")
    ch_v2    = np.load(DESIGN_DIR / "mcmc_v2_only.npy")
    ch_d2    = np.load(DESIGN_DIR / "mcmc_d2v2_only.npy")
    des = np.array(bsum["design_thetas"])

    fig = plt.figure(figsize=(14.8, 10.8))
    gs = fig.add_gridspec(3, 3, left=0.068, right=0.98, top=0.88, bottom=0.075, wspace=0.16, hspace=0.18)
    fig.suptitle(r"Bayesian EOS & Shear-Anisotropy Inference on HADES Centrality Flow ($dv_1/dy'$, $v_2$, $d^2v_2/d(y')^2$)",
                 fontsize=12.4, fontweight="bold", y=0.968)

    p_meta = [
        (0, "K0_mev",      r"$K_0$ [MeV]",                 (175.0, 385.0), (220.0, 260.0)),
        (1, "L_mev",       r"Symmetry Slope $L$ [MeV]",    (40.0, 112.0),  (55.7, 63.9)),
        (2, "alpha_aniso", r"PT Shear $\alpha_{\rm aniso}$", (0.0, 1.0),     None),
    ]

    for i, ki, lbl_i, lim_i, eft_band_i in p_meta:
        # 1D Marginal Diagonal
        ax = fig.add_subplot(gs[i, i])
        xg = np.linspace(lim_i[0], lim_i[1], 220)
        if eft_band_i is not None:
            ax.axvspan(eft_band_i[0], eft_band_i[1], color="#bbf7d0", alpha=0.55, zorder=1)
        curves = [
            (ch_v1[:, i],    "#d97706", "-.", 1.5, r"$dv_1/dy'$ only"),
            (ch_v2[:, i],    "#dc2626", "--", 1.6, r"$v_2$ only"),
            (ch_d2[:, i],    "#2563eb", ":",  1.8, r"$d^2v_2/d(y')^2$ only"),
            (ch_eft[:, i],   "#15803d", "--", 1.9, r"Joint + $\chi$EFT $L$-prior"),
            (ch_joint[:, i], "#0f172a", "-",  2.4, r"Joint ($dv_1/dy'+v_2+d^2v_2/d(y')^2$)"),
        ]
        ymax = 0.0
        for arr, col, ls, lw, clbl in curves:
            kde = gaussian_kde(arr, bw_method=0.22)
            yg = kde(xg)
            yg = yg / max(1e-12, np.trapezoid(yg, xg))
            ymax = max(ymax, float(np.max(yg)))
            ax.plot(xg, yg, color=col, ls=ls, lw=lw, label=clbl, zorder=5)
            if col == "#0f172a":
                ax.fill_between(xg, 0.0, yg, color="#0ea5e9", alpha=0.22, zorder=3)
        st = bsum["posteriors"]["joint"][ki]
        ax.axvline(st["median"], color="#0f172a", lw=1.6, zorder=6)
        ax.axvline(st["median"] - st["err_lo"], color="#0f172a", lw=1.0, ls=":", zorder=6)
        ax.axvline(st["median"] + st["err_hi"], color="#0f172a", lw=1.0, ls=":", zorder=6)
        fmt = ".2f" if i == 2 else ".1f"
        ax.set_title(rf"{lbl_i} $= {st['median']:{fmt}}^{{+{st['err_hi']:{fmt}}}}_{{-{st['err_lo']:{fmt}}}}$",
                     fontweight="bold", fontsize=9.8)
        ax.set_xlim(lim_i); ax.set_ylim(0, ymax * 1.16); ax.set_yticks([])
        ax.grid(alpha=0.24)
        if i == 2:
            ax.set_xlabel(lbl_i)

        # Lower-triangle 2D credible contours
        for j in range(i):
            _, kj, lbl_j, lim_j, _ = p_meta[j]
            ax2 = fig.add_subplot(gs[i, j])
            sub = ch_joint[::3]
            gx = np.linspace(lim_j[0], lim_j[1], 75)
            gy = np.linspace(lim_i[0], lim_i[1], 75)
            XX, YY = np.meshgrid(gx, gy)
            kde2 = gaussian_kde(np.vstack([sub[:, j], sub[:, i]]), bw_method=0.25)
            ZZ = kde2(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
            zf = np.sort(ZZ.ravel())[::-1]
            cdf = np.cumsum(zf) / np.sum(zf)
            lv68 = float(zf[np.searchsorted(cdf, 0.68)])
            lv95 = float(zf[np.searchsorted(cdf, 0.95)])
            ax2.contourf(XX, YY, ZZ, levels=[lv95, lv68, float(ZZ.max()) * 1.05],
                         colors=["#bae6fd", "#0284c7"], alpha=0.65)
            ax2.contour(XX, YY, ZZ, levels=[lv95, lv68], colors=["#0369a1", "#0f172a"], linewidths=[1.1, 1.7])
            if j == 0 and i == 1:
                sub_e = ch_eft[::3]
                ZZ_e = gaussian_kde(np.vstack([sub_e[:, j], sub_e[:, i]]), bw_method=0.25)(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                zfe = np.sort(ZZ_e.ravel())[::-1]
                cdfe = np.cumsum(zfe) / np.sum(zfe)
                ax2.contourf(XX, YY, ZZ_e, levels=[float(zfe[np.searchsorted(cdfe, 0.95)]), float(zfe[np.searchsorted(cdfe, 0.68)]), float(ZZ_e.max()) * 1.05],
                             colors=["#bbf7d0", "#16a34a"], alpha=0.48)
                ax2.contour(XX, YY, ZZ_e, levels=[float(zfe[np.searchsorted(cdfe, 0.95)]), float(zfe[np.searchsorted(cdfe, 0.68)])],
                            colors=["#15803d", "#14532d"], linestyles="--", linewidths=[1.1, 1.7])
            ax2.scatter(des[:, j], des[:, i], marker="D", s=26, facecolor="white", edgecolor="#334155", lw=1.1, zorder=7, label="GPU Design")
            if j == 0 and i == 1:
                ax2.scatter([240.0], [59.8], marker="*", s=165, color="#16a34a", edgecolor="#052e16", lw=0.9, zorder=9, label=r"N$^3$LO $\chi$EFT")
            ax2.set_xlim(lim_j); ax2.set_ylim(lim_i); ax2.grid(alpha=0.25)
            if i == 2:
                ax2.set_xlabel(lbl_j)
            if j == 0:
                ax2.set_ylabel(lbl_i)

    # Top-Right Summary & Legend Box (gs[0, 1]) + GP LOO-CV Parity Plot (gs[0, 2])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], color="#0f172a", lw=2.4, label=r"Joint Posterior ($dv_1/dy' + v_2 + d^2v_2/d(y')^2$)"),
        Line2D([0], [0], color="#15803d", lw=1.9, ls="--", label=r"Joint + N$^3$LO $\chi$EFT $L$-Prior"),
        Line2D([0], [0], color="#d97706", lw=1.6, ls="-.", label=r"Directed Slope $dv_1/dy'$ vs. Centrality Only"),
        Line2D([0], [0], color="#dc2626", lw=1.6, ls="--", label=r"Midrapidity $v_2$ vs. Centrality Only"),
        Line2D([0], [0], color="#2563eb", lw=1.8, ls=":",  label=r"Curvature $d^2v_2/d(y')^2$ Only"),
        Patch(facecolor="#bbf7d0", alpha=0.65, label=r"N$^3$LO $\chi$EFT Band ($K_0=240\pm 20, L=59.8\pm 4.1$)"),
        Line2D([0], [0], marker="D", color="w", mfc="white", mec="#334155", ms=5.5, label=f"GPU QMD+4D-CF Design ({bsum['n_design']} runs)"),
    ]
    ax_leg.legend(handles=handles, loc="upper left", fontsize=8.4, frameon=True)
    ln_bf = bsum["ln_bf_aniso_on_vs_off"]
    txt = (f"HADES Constraints: $N_{{\\rm obs}} = {bsum['n_targets']}$ pts\n"
           f"GP LOO-CV $R^2 = {bsum['loo_r2']:.4f}$ ($z_{{\\rm RMS}} = {bsum['loo_z_rms']:.2f}$)\n"
           f"Shear Anisotropy Bayes Factor:\n"
           f"  $\\ln \\mathcal{{B}}_{{\\rm ON/OFF}} = {ln_bf:+.2f}$")
    ax_leg.text(0.03, 0.04, txt, transform=ax_leg.transAxes, fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    ax_loo = fig.add_subplot(gs[0, 2])
    ly, lm, ls = np.array(bsum["loo_scatter"][0]), np.array(bsum["loo_scatter"][1]), np.array(bsum["loo_scatter"][2])
    ax_loo.errorbar(ly, lm, yerr=ls, fmt="o", ms=3.2, color="#0284c7", alpha=0.55, elinewidth=0.7)
    lo_v, hi_v = min(float(ly.min()), float(lm.min())) - 0.08, max(float(ly.max()), float(lm.max())) + 0.08
    ax_loo.plot([lo_v, hi_v], [lo_v, hi_v], "k--", lw=1.2)
    ax_loo.set_xlim(lo_v, hi_v); ax_loo.set_ylim(lo_v, hi_v)
    ax_loo.set_title(f"GP Leave-One-Out Validation ($R^2={bsum['loo_r2']:.3f}$)", fontweight="bold", fontsize=9.6)
    ax_loo.set_xlabel("Exact GPU QMD+4D-CF Observable"); ax_loo.set_ylabel("GP LOO Prediction")
    ax_loo.grid(alpha=0.25)

    save_fig(fig, "hades_bayesian_corner_posterior.png")


def plot_posterior_predictive_centrality(bsum: dict, s3: dict):
    bands = bsum["pred_bands"]
    exp_d2v2 = s3.get("exp_d2v2_20_30", {})
    h_v1 = parse_hep_yaml(HEP_EPJA / "figure_10_v1_centrality.yaml")
    h_v2 = parse_hep_yaml(HEP_EPJA / "figure_10_v2_centrality.yaml")

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.8), sharex=True)
    fig.subplots_adjust(left=0.056, right=0.986, top=0.86, bottom=0.08, wspace=0.21, hspace=0.24)
    fig.suptitle(r"Bayesian Posterior Predictive Bands (68% & 95% CI) vs. HADES Centrality Data ($dv_1/dy'$, $v_2$, $d^2v_2/d(y')^2$)",
                 fontsize=12.0, fontweight="bold", y=0.975)

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.5, ms=5.8, lw=1.9, label=f"{sl} (HADES & Posterior Median)")
               for _, _, sl, c, mk in SP_STYLE]
    handles += [Patch(facecolor="#64748b", alpha=0.34, label="68% Bayesian Credible Band"),
                Patch(facecolor="#94a3b8", alpha=0.16, label="95% Bayesian Credible Band")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.51, 0.932), fontsize=8.6, frameon=True)

    grid = [
        (axes[0, 0], h_v1, "0.6", "pt_low",  "dv1_dyp",   r"(a) $dv_1/dy'|_{y'=0}$ ($0.6<p_T<0.9$ GeV/c)"),
        (axes[0, 1], h_v2, "0.6", "pt_low",  "v2",        r"(b) Midrapidity $v_2$ ($0.6<p_T<0.9$ GeV/c)"),
        (axes[0, 2], None, "0.6", "pt_low",  "d2v2_dyp2", r"(c) Curvature $d^2v_2/d(y')^2$ ($0.6<p_T<0.9$ GeV/c)"),
        (axes[1, 0], h_v1, "1.5", "pt_high", "dv1_dyp",   r"(d) $dv_1/dy'|_{y'=0}$ ($1.5<p_T<1.8$ GeV/c)"),
        (axes[1, 1], h_v2, "1.5", "pt_high", "v2",        r"(e) Midrapidity $v_2$ ($1.5<p_T<1.8$ GeV/c)"),
        (axes[1, 2], None, "1.5", "pt_high", "d2v2_dyp2", r"(f) Curvature $d^2v_2/d(y')^2$ ($1.5<p_T<1.8$ GeV/c)"),
    ]

    for ax, h_tab, pt_tok, ptag, obs_k, title in grid:
        ax.set_title(title, fontweight="bold")
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
        for sp_k, sp_hep, _, col, mk in SP_STYLE:
            if h_tab is not None:
                for entry in h_tab:
                    q = entry["qualifiers"]
                    if q.get("Particle") == sp_hep and pt_tok in next((v for k, v in q.items() if "Pt" in k or "p_" in k), ""):
                        pts = np.array(entry["points"])
                        ax.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                    mew=1.5, ms=5.8, elinewidth=1.3, capsize=2.5, zorder=8)
            elif obs_k == "d2v2_dyp2" and sp_k in exp_d2v2 and ptag in exp_d2v2[sp_k]:
                ev, ee = exp_d2v2[sp_k][ptag]
                if ev is not None:
                    ax.errorbar([25.0], [ev], yerr=[ee or 0.0], fmt=mk, color=col, mfc="white",
                                mew=1.7, ms=6.8, elinewidth=1.4, capsize=2.8, zorder=9)

            xs, q025, q16, q50, q84, q975 = [], [], [], [], [], []
            for cx, ck in zip(CENT_X, CENT_KEYS):
                if sp_k == "p" and ptag == "pt_high":
                    continue
                k = f"{obs_k}|{ptag}|{sp_k}|{ck}"
                if k in bands:
                    b = bands[k]
                    xs.append(cx); q025.append(b[0]); q16.append(b[1]); q50.append(b[2]); q84.append(b[3]); q975.append(b[4])
            if len(xs) >= 2:
                ax.fill_between(xs, q025, q975, color=col, alpha=0.11, zorder=2)
                ax.fill_between(xs, q16, q84, color=col, alpha=0.25, zorder=3)
                ax.plot(xs, q50, color=col, lw=2.1, zorder=5)
        ax.set_xticks(CENT_X); ax.set_xticklabels(CENT_LBLS)
        ax.set_xlim(0, 40); ax.grid(alpha=0.26)
        if ax in axes[1]:
            ax.set_xlabel("HADES Centrality Class")

    save_fig(fig, "hades_bayesian_posterior_predictive.png")


if __name__ == "__main__":
    bs = json.load(open(DESIGN_DIR / "bayesian_summary.json"))
    s3 = json.load(open(OUT_DIR / "hades_analysis_summary.json"))
    plot_corner_and_diagnostics(bs)
    plot_posterior_predictive_centrality(bs, s3)
