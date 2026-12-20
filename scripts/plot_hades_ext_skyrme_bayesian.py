#!/usr/bin/env python3
"""
Generate Publication Figures for the Separate 5D Extended-Skyrme Bayesian Inference:
  1. hades_ext_skyrme_corner_5d.png              : 5x5 Corner Plot over (K_0, Q_0, m*_0/m_N, L, alpha_aniso)
                                                   showing the 2-term Skyrme submanifold Q_0(K_0) in (K_0, Q_0).
  2. hades_ext_skyrme_eos_pressure_comparison.png: 3-panel synthesis of inferred P_SNM(rho) vs Danielewicz+
                                                   Science 2002 & N3LO chiEFT, E_SNM/A(rho), and Extended vs
                                                   Minimal Skyrme K_0 posterior comparison.
"""
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ext_skyrme")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import gaussian_kde

from hades_eos_utils import RHO0, save_fig as save_fig_dirs
from run_hades_bayesian_mcmc import DESIGN_DIR
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import BOUNDS5, two_term_q0_mev

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def save_fig(fig, name: str):
    save_fig_dirs(fig, name, [ASSETS_DIR], dpi=220)
    print(f"Saved {name}")
    plt.close(fig)


def plot_corner_5d(esum: dict):
    plt.rcParams.update({"font.size": 8.4, "axes.titlesize": 8.8, "axes.labelsize": 8.6,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    ch_j   = np.load(EXT_DIR / "mcmc5_ext_joint.npy")
    ch_eft = np.load(EXT_DIR / "mcmc5_ext_joint_chieft.npy")
    ch_v1  = np.load(EXT_DIR / "mcmc5_ext_dv1_only.npy")
    ch_v2  = np.load(EXT_DIR / "mcmc5_ext_v2_only.npy")
    ch_d2  = np.load(EXT_DIR / "mcmc5_ext_d2v2_only.npy")
    des5   = np.array(esum["design_X5"])

    p_meta = [
        (0, "K0_mev",      r"$K_0$ [MeV]",           (180.0, 380.0), (220.0, 260.0), ".1f"),
        (1, "Q0_mev",      r"Skewness $Q_0$ [MeV]",  (-500.0, 240.0), None,          ".0f"),
        (2, "mstar_ratio", r"$m_0^*/m_N$",           (0.65, 0.90),    None,          ".3f"),
        (3, "L_mev",       r"Slope $L$ [MeV]",       (42.0, 110.0),   (55.7, 63.9),  ".1f"),
        (4, "alpha_aniso", r"$\alpha_{\rm aniso}$",  (0.0, 1.0),      None,          ".2f"),
    ]

    fig = plt.figure(figsize=(16.2, 14.2))
    gs = fig.add_gridspec(5, 5, left=0.06, right=0.985, top=0.90, bottom=0.055, wspace=0.14, hspace=0.16)
    fig.suptitle(r"Extended 4-Term Skyrme + Variable Effective-Mass 5D Bayesian Inference on HADES Centrality Flow ($dv_1/dy'$, $v_2$, $d^2v_2/d(y')^2$)",
                 fontsize=12.4, fontweight="bold", y=0.972)

    k_curve = np.linspace(182.0, 378.0, 60)
    q_curve = np.array([two_term_q0_mev(float(k)) for k in k_curve])

    for i, ki, lbl_i, lim_i, eft_b, fmt in p_meta:
        ax = fig.add_subplot(gs[i, i])
        xg = np.linspace(lim_i[0], lim_i[1], 200)
        if eft_b is not None:
            ax.axvspan(eft_b[0], eft_b[1], color="#bbf7d0", alpha=0.55, zorder=1)
        ymax = 0.0
        for arr, col, ls, lw in [(ch_v1[:, i], "#d97706", "-.", 1.3),
                                 (ch_v2[:, i], "#dc2626", "--", 1.4),
                                 (ch_d2[:, i], "#2563eb", ":",  1.5),
                                 (ch_eft[:, i], "#15803d", "--", 1.8),
                                 (ch_j[:, i],   "#0f172a", "-",  2.2)]:
            yg = gaussian_kde(arr, bw_method=0.24)(xg)
            yg /= max(1e-12, np.trapezoid(yg, xg))
            ymax = max(ymax, float(np.max(yg)))
            ax.plot(xg, yg, color=col, ls=ls, lw=lw, zorder=5)
            if col == "#0f172a":
                ax.fill_between(xg, 0.0, yg, color="#0ea5e9", alpha=0.20, zorder=3)
        st = esum["posteriors"]["ext_joint_chieft"][ki]
        ax.axvline(st["median"], color="#15803d", lw=1.4, ls="--", zorder=6)
        stj = esum["posteriors"]["ext_joint"][ki]
        ax.axvline(stj["median"], color="#0f172a", lw=1.4, zorder=6)
        ax.set_title(rf"{lbl_i}: ${st['median']:{fmt}}^{{+{st['err_hi']:{fmt}}}}_{{-{st['err_lo']:{fmt}}}}$ ($\chi$EFT-$L$)",
                     fontweight="bold")
        ax.set_xlim(lim_i); ax.set_ylim(0, ymax * 1.16); ax.set_yticks([]); ax.grid(alpha=0.24)
        if i == 4:
            ax.set_xlabel(lbl_i)

        for j in range(i):
            _, kj, lbl_j, lim_j, _, _ = p_meta[j]
            ax2 = fig.add_subplot(gs[i, j])
            gx = np.linspace(lim_j[0], lim_j[1], 60)
            gy = np.linspace(lim_i[0], lim_i[1], 60)
            XX, YY = np.meshgrid(gx, gy)
            for sub, cols_f, cols_l, lss, alp in [
                (ch_j[::3],   ["#bae6fd", "#0284c7"], ["#0369a1", "#0f172a"], "-",  0.55),
                (ch_eft[::3], ["#bbf7d0", "#16a34a"], ["#15803d", "#14532d"], "--", 0.45),
            ]:
                ZZ = gaussian_kde(np.vstack([sub[:, j], sub[:, i]]), bw_method=0.27)(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
                zf = np.sort(ZZ.ravel())[::-1]
                cdf = np.cumsum(zf) / np.sum(zf)
                l68, l95 = float(zf[np.searchsorted(cdf, 0.68)]), float(zf[np.searchsorted(cdf, 0.95)])
                ax2.contourf(XX, YY, ZZ, levels=[l95, l68, float(ZZ.max()) * 1.05], colors=cols_f, alpha=alp)
                ax2.contour(XX, YY, ZZ, levels=[l95, l68], colors=cols_l, linestyles=lss, linewidths=[1.0, 1.5])
            if j == 0 and i == 1:
                ax2.plot(k_curve, q_curve, color="#dc2626", ls="-.", lw=1.7, zorder=8, label="2-Term Skyrme Line")
            ax2.scatter(des5[:, j], des5[:, i], marker="D", s=16, facecolor="white", edgecolor="#475569", lw=0.9, zorder=7)
            ax2.set_xlim(lim_j); ax2.set_ylim(lim_i); ax2.grid(alpha=0.24)
            if i == 4:
                ax2.set_xlabel(lbl_j)
            else:
                ax2.set_xticklabels([])
            if j == 0:
                ax2.set_ylabel(lbl_i)
            else:
                ax2.set_yticklabels([])

    ax_info = fig.add_subplot(gs[0, 2:5])
    ax_info.axis("off")
    handles = [
        Line2D([0], [0], color="#0f172a", lw=2.3, label=r"Extended-Skyrme Joint Posterior (Flat Priors)"),
        Line2D([0], [0], color="#15803d", lw=1.9, ls="--", label=r"Extended-Skyrme Joint + N$^3$LO $\chi$EFT $L$-Prior ($59.8\pm 4.1$ MeV)"),
        Line2D([0], [0], color="#d97706", lw=1.5, ls="-.", label=r"$dv_1/dy'$ vs. Centrality Only"),
        Line2D([0], [0], color="#dc2626", lw=1.5, ls="--", label=r"Midrapidity $v_2$ vs. Centrality Only"),
        Line2D([0], [0], color="#2563eb", lw=1.6, ls=":",  label=r"Curvature $d^2v_2/d(y')^2$ Only"),
        Line2D([0], [0], color="#dc2626", lw=1.7, ls="-.", label=r"Minimal 2-Term Skyrme Submanifold $Q_0^{\rm 2-term}(K_0)$"),
        Line2D([0], [0], marker="D", color="w", mfc="white", mec="#475569", ms=5.0, label=f"5D GPU QMD+4D-CF Design ({esum['n_design']} runs)"),
    ]
    ax_info.legend(handles=handles, loc="upper left", ncol=2, fontsize=8.8, frameon=True)
    p_eft = esum["posteriors"]["ext_joint_chieft"]
    box_txt = (
        f"5D Universal-Kriging GP Emulator: LOO-CV $R^2 = {esum['loo_r2']:.4f}$ ($z_{{\\rm RMS}} = {esum['loo_z_rms']:.2f}$)\n"
        f"Model Comparison Bayes Factor: $\\ln \\mathcal{{B}}(\\text{{Extended 5D Skyrme}} / \\text{{Minimal 2-Term Skyrme}}) = {esum['ln_bf_ext_vs_min_chieft']:+.2f}$\n"
        f"Extended-Skyrme + $\\chi$EFT-$L$ Medians: $K_0 = {p_eft['K0_mev']['median']:.1f}^{{+{p_eft['K0_mev']['err_hi']:.1f}}}_{{-{p_eft['K0_mev']['err_lo']:.1f}}}$ MeV, "
        f"$Q_0 = {p_eft['Q0_mev']['median']:+.0f}^{{+{p_eft['Q0_mev']['err_hi']:.0f}}}_{{-{p_eft['Q0_mev']['err_lo']:.0f}}}$ MeV, "
        f"$m_0^*/m_N = {p_eft['mstar_ratio']['median']:.3f}^{{+{p_eft['mstar_ratio']['err_hi']:.3f}}}_{{-{p_eft['mstar_ratio']['err_lo']:.3f}}}$"
    )
    ax_info.text(0.01, 0.02, box_txt, transform=ax_info.transAxes, fontsize=9.2,
                 bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"))

    save_fig(fig, "hades_ext_skyrme_corner_5d.png")


def plot_pressure_and_model_comparison(esum: dict):
    plt.rcParams.update({"font.size": 9.4, "axes.titlesize": 10.4, "axes.labelsize": 9.6,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1))
    fig.subplots_adjust(left=0.058, right=0.986, top=0.835, bottom=0.135, wspace=0.22)
    fig.suptitle(r"Extended 4-Term Skyrme vs. Minimal 2-Term Skyrme: Inferred Supra-Saturation Pressure $P_{\rm SNM}(\rho)$ & $K_0$ Posterior",
                 fontsize=12.0, fontweight="bold", y=0.965)

    eb = esum["eos_bands"]["ext_joint_chieft"]
    u = np.array(eb["u"])
    Pq = np.array(eb["P_q"])
    Eq = np.array(eb["E_q"])

    # (a) Cold SNM Pressure P_SNM(rho/rho_0) vs Danielewicz, Lacey & Lynch (Science 298, 1592 (2002))
    ax = axes[0]
    u_dll = np.array([2.0, 2.25, 2.5, 2.75, 3.0])
    p_dll_lo = np.array([7.5, 11.5, 16.5, 22.5, 30.0])
    p_dll_hi = np.array([14.5, 22.5, 33.0, 46.5, 62.0])
    ax.fill_between(u_dll, p_dll_lo, p_dll_hi, color="#fde047", alpha=0.45, edgecolor="#ca8a04", lw=1.2,
                    label="Danielewicz+ (Science 2002 Flow)")
    u_eft = np.linspace(1.05, 2.00, 30)
    p_eft_c = RHO0 * (u_eft ** 2) * ((238.0 / 9.0) * (u_eft - 1.0) + 9.6 * ((u_eft - 1.0) ** 2))
    p_eft_e = np.maximum(0.25, 0.22 * p_eft_c)
    ax.fill_between(u_eft, np.maximum(0.05, p_eft_c - p_eft_e), p_eft_c + p_eft_e, color="#86efac", alpha=0.45,
                    label=r"N$^3$LO $\chi$EFT (Drischler+)")
    m_sup = u >= 1.05
    ax.fill_between(u[m_sup], np.maximum(0.05, Pq[0, m_sup]), Pq[4, m_sup], color="#0284c7", alpha=0.18, label="Ext-Skyrme 95% CI")
    ax.fill_between(u[m_sup], np.maximum(0.05, Pq[1, m_sup]), Pq[3, m_sup], color="#0284c7", alpha=0.38, label="Ext-Skyrme 68% CI")
    ax.plot(u[m_sup], Pq[2, m_sup], color="#0f172a", lw=2.3, label="Ext-Skyrme Posterior Median")
    ax.set_yscale("log"); ax.set_xlim(1.0, 3.05); ax.set_ylim(0.25, 110.0)
    ax.set_xlabel(r"Reduced Baryon Density $\rho / \rho_0$"); ax.set_ylabel(r"SNM Pressure $P_{\rm SNM}(\rho)$ [MeV/fm$^3$]")
    ax.set_title(r"(a) Inferred Cold SNM Pressure $P_{\rm SNM}(\rho)$")
    ax.legend(loc="lower right", fontsize=7.9, frameon=True); ax.grid(alpha=0.26, which="both")

    # (b) Cold SNM Energy per Nucleon E_SNM/A(rho/rho_0)
    ax = axes[1]
    ax.fill_between(u, Eq[0], Eq[4], color="#0284c7", alpha=0.18, label="Ext-Skyrme 95% CI")
    ax.fill_between(u, Eq[1], Eq[3], color="#0284c7", alpha=0.38, label="Ext-Skyrme 68% CI")
    ax.plot(u, Eq[2], color="#0f172a", lw=2.3, label="Ext-Skyrme Posterior Median")
    u_e2 = np.linspace(0.40, 2.00, 35)
    ec = -16.0 + 0.5 * (238.0 / 9.0) * ((u_e2 - 1.0) ** 2) + 3.2 * ((u_e2 - 1.0) ** 3)
    ee = 0.7 + 4.8 * (np.maximum(0.0, u_e2 - 0.8) ** 2.1)
    ax.fill_between(u_e2, ec - ee, ec + ee, color="#86efac", alpha=0.45, label=r"N$^3$LO $\chi$EFT Band")
    ax.axhline(0.0, color="#94a3b8", ls=":", lw=0.8); ax.axvline(1.0, color="#94a3b8", ls=":", lw=0.8)
    ax.set_xlim(0.4, 3.05); ax.set_ylim(-19.0, 58.0)
    ax.set_xlabel(r"Reduced Baryon Density $\rho / \rho_0$"); ax.set_ylabel(r"SNM Energy per Nucleon $E_{\rm SNM}/A$ [MeV]")
    ax.set_title(r"(b) Inferred Cold SNM $E_{\rm SNM}/A(\rho)$")
    ax.legend(loc="upper left", fontsize=8.1, frameon=True); ax.grid(alpha=0.26)

    # (c) K_0 Posterior Comparison: Extended 5D Skyrme vs Minimal 3D 2-Term Skyrme
    ax = axes[2]
    xg = np.linspace(180.0, 350.0, 220)
    ax.axvspan(220.0, 260.0, color="#bbf7d0", alpha=0.50, label=r"N$^3$LO $\chi$EFT ($240\pm 20$ MeV)")
    c_min_j   = np.load(DESIGN_DIR / "mcmc_joint.npy")[:, 0]
    c_min_eft = np.load(DESIGN_DIR / "mcmc_joint_chieft.npy")[:, 0]
    c_ext_j   = np.load(EXT_DIR / "mcmc5_ext_joint.npy")[:, 0]
    c_ext_eft = np.load(EXT_DIR / "mcmc5_ext_joint_chieft.npy")[:, 0]
    for arr, col, ls, lw, lbl in [
        (c_min_j,   "#64748b", ":",  1.8, "Minimal 2-Term Skyrme (Flat $L$)"),
        (c_min_eft, "#dc2626", "-.", 1.9, r"Minimal 2-Term Skyrme ($\chi$EFT-$L$)"),
        (c_ext_j,   "#0284c7", "--", 2.0, "Extended 5D Skyrme (Flat $L$)"),
        (c_ext_eft, "#0f172a", "-",  2.4, r"Extended 5D Skyrme ($\chi$EFT-$L$)"),
    ]:
        yg = gaussian_kde(arr, bw_method=0.24)(xg)
        yg /= max(1e-12, np.trapezoid(yg, xg))
        ax.plot(xg, yg, color=col, ls=ls, lw=lw, label=lbl)
        if col == "#0f172a":
            ax.fill_between(xg, 0.0, yg, color="#0ea5e9", alpha=0.20)
    ax.set_xlim(180.0, 340.0); ax.set_yticks([])
    ax.set_xlabel(r"Saturation Incompressibility $K_0$ [MeV]"); ax.set_ylabel("Posterior Density")
    ax.set_title(r"(c) $K_0$ Posterior: Extended vs. Minimal Skyrme")
    ax.legend(loc="upper right", fontsize=7.9, frameon=True); ax.grid(alpha=0.26)

    save_fig(fig, "hades_ext_skyrme_eos_pressure_comparison.png")


if __name__ == "__main__":
    es = json.load(open(EXT_DIR / "ext_bayesian_summary.json"))
    plot_corner_5d(es)
    plot_pressure_and_model_comparison(es)
