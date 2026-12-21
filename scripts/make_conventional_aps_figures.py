#!/usr/bin/env python3
"""
Generate Conventional APS (Phys. Rev. C / Phys. Rev. Lett.) Publication Figures:
  - Square panels (set_box_aspect(1.0)) on every subplot
  - Major and minor ticks pointing INSIDE on all four sides (top, bottom, left, right)
  - Computer Modern serif typography, clean white interiors (no grid clutter, no suptitle walls)
  - Strictly separate FOPI and HADES figures

Outputs (saved to both assets/ and ARTIFACT_DIR):
  1. aps_fig1_fopi_excitation.png       (1x2 square: dv1/dy0 & <v2> vs E_lab)
  2. aps_fig2_fopi_v2_profiles.png      (2x3 square: FOPI v2(u_{t0}) across 0.4-1.5 AGeV)
  3. aps_fig3_8d_corner.png             (8x8 square: 8D Bayesian posterior corner plot)
  4. aps_fig4_eos_and_mdi.png           (2x2 square: P_SNM, E_sym, U(n_B,p), m*(n_B)/m_N)
  5. aps_fig5_speed_of_sound.png        (1x2 square: c_s^2/c^2 & P(n_B) in SNM and PNM)
  6. aps_fig6_neutron_star_mr.png       (1x2 square: TOV M-R & Lambda(M) vs NICER/GW170817)
  7. aps_fig7_fopi_xs_benchmark.png     (1x3 square: Pure FOPI 0.4, 1.0, 1.5 AGeV XS benchmark)
  8. aps_fig8_hades_xs_benchmark.png    (1x2 square: Pure HADES 1.23 AGeV 20-30% XS benchmark)
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_aps_figs")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import (
    BOUNDS_8D_EOS, FOPI_8D_DIR as DAN_DIR, Fast8DEosSurrogate, UniversalKriging8DEos,
)
from hades_eos_utils import RHO0, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from plot_extracted_8d_eos_esym_and_mdi import eval_mstar_curve
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, SP_STYLE
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010
from plot_neutron_star_mr_tov import R_SCHW_SUN_KM, build_beta_eq_eos_batch, solve_mr_sequence
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, eval_optical_potential_mev
from run_and_plot_danielewicz_urqmd_xs_interp import OUT_XS_DIR, load_grid_avg
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_JSON, FOPI_MASS, fopi_kinematics


def set_aps_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.5,
        "axes.labelsize": 11.2,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 8.6,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.major.size": 5.6,
        "ytick.major.size": 5.6,
        "xtick.minor.size": 3.0,
        "ytick.minor.size": 3.0,
        "xtick.major.width": 1.05,
        "ytick.major.width": 1.05,
        "xtick.minor.width": 0.85,
        "ytick.minor.width": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_aps_ax(ax, square: bool = True, panel_tag: str = "", tag_xy=(0.055, 0.905)):
    ax.minorticks_on()
    ax.tick_params(axis="both", which="major", direction="in", top=True, bottom=True, left=True, right=True,
                   length=5.6, width=1.05, pad=4.0)
    ax.tick_params(axis="both", which="minor", direction="in", top=True, bottom=True, left=True, right=True,
                   length=3.0, width=0.85)
    for sp in ax.spines.values():
        sp.set_linewidth(1.1)
        sp.set_color("black")
    if square:
        ax.set_box_aspect(1.0)
    if panel_tag:
        ax.text(tag_xy[0], tag_xy[1], panel_tag, transform=ax.transAxes,
                fontsize=10.8, va="top", ha="left")


def render_default_mr_fig6(surr: Fast8DEosSurrogate, sp_spl: dict, ch_full: np.ndarray, ch_np: np.ndarray,
                           sub_f: np.ndarray, sub_np: np.ndarray):
    """Render canonical single-panel 1:1 square Neutron-Star M-R diagram (aps_fig6_neutron_star_mr.png)."""
    from scipy.ndimage import gaussian_filter1d

    N_tov = min(260, len(sub_f))
    N_tov_c = min(220, len(sub_np))
    th_all = np.vstack([np.median(ch_full, axis=0, keepdims=True),
                        np.median(ch_np, axis=0, keepdims=True),
                        sub_f[:N_tov],
                        sub_np[:N_tov_c]])
    _, _, n_list, e_list, p_list = build_beta_eq_eos_batch(surr, th_all, sp_spl)
    pc_grid = np.geomspace(0.42, 1150.0, 56)

    def trace_stable_mr(idx: int):
        Ma, Ra, _, _ = solve_mr_sequence(n_list[idx], e_list[idx], p_list[idx], pc_grid, with_tidal=False)
        if len(Ma) < 6:
            return None, None
        im = int(np.argmax(Ma)) + 1
        return Ra[:im], Ma[:im]

    R_med, M_med = trace_stable_mr(0)
    R_cmed, M_cmed = trace_stable_mr(1)

    # Compute clean, single-connected per-mass horizontal credible bands R(M) (no 2D KDE island splitting)
    M_band = np.linspace(0.20, 2.55, 240)

    def build_mr_bands(start_idx: int, count: int):
        R_mat = np.full((count, len(M_band)), np.nan)
        n_ok = 0
        for k, i in enumerate(range(start_idx, start_idx + count)):
            Rv, Mv = trace_stable_mr(i)
            if Rv is None or Mv[-1] < 1.25:
                continue
            n_ok += 1
            ok = (M_band >= Mv[0]) & (M_band <= Mv[-1])
            if np.any(ok):
                R_mat[k, ok] = np.interp(M_band[ok], Mv, Rv)

        def qband(lo_p, hi_p, min_surv_frac):
            min_cnt = max(10, int(round(min_surv_frac * max(1, n_ok))))
            cnt = np.sum(np.isfinite(R_mat), axis=0)
            mask = cnt >= min_cnt
            if np.sum(mask) < 5:
                return np.array([]), np.array([]), np.array([])
            mu = M_band[mask]
            r_lo = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], lo_p, axis=0), sigma=1.8, mode="nearest")
            r_hi = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], hi_p, axis=0), sigma=1.8, mode="nearest")
            return mu, r_lo, r_hi

        return qband(2.5, 97.5, 0.04), qband(16.0, 84.0, 0.16)

    (M95, R95_lo, R95_hi), (M68, R68_lo, R68_hi) = build_mr_bands(2, N_tov)
    _, (M68_c, R68_c_lo, R68_c_hi) = build_mr_bands(2 + N_tov, N_tov_c)

    fig6, ax = plt.subplots(1, 1, figsize=(5.0, 5.0))
    fig6.subplots_adjust(left=0.140, right=0.965, top=0.965, bottom=0.135)

    # 1. GR Causality excluded wedge (R < 2.9 G M / c^2)
    m_gr = np.linspace(0.0, 2.70, 80)
    r_caus = 2.90 * R_SCHW_SUN_KM * m_gr
    ax.fill_betweenx(m_gr, 8.5, r_caus, color="0.87", zorder=1)
    ax.plot(r_caus, m_gr, color="0.52", lw=0.95, zorder=2)
    ax.text(9.16, 2.43, "Causality", fontsize=8.8, color="0.30", rotation=37, va="center", ha="left", zorder=3)

    # 2. PSR J0740+6620 radio-timing Shapiro-delay mass band (2.08 +/- 0.07 M_sun)
    ax.axhspan(2.08 - 0.07, 2.08 + 0.07, color="#fde68a", alpha=0.45, zorder=1)
    ax.axhline(2.08, color="#d97706", lw=0.75, ls=":", alpha=0.75, zorder=2)

    # 3. Standard multi-messenger 68% CI M-R contours
    obs_contours = [
        (11.90, 1.400, 2 * 0.85, 2 * 0.160, "#0284c7", "GW170817"),
        (12.71, 1.340, 2 * 1.15, 2 * 0.150, "#0d9488", "PSR J0030+0451"),
        (11.36, 1.418, 2 * 0.79, 2 * 0.044, "#7c3aed", "PSR J0437$-$4715"),
        (12.49, 2.072, 2 * 1.08, 2 * 0.067, "#ea580c", "PSR J0740+6620"),
    ]
    obs_handles = []
    for rc, mc, wr, hm, col, lb in obs_contours:
        ax.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor=col, alpha=0.16, edgecolor="none", zorder=2))
        ax.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor="none", edgecolor=col, lw=1.25, ls="-", zorder=4))
        obs_handles.append(Patch(facecolor=col, edgecolor=col, alpha=0.28, lw=1.1, label=lb))

    # 4. Clean per-mass credible bands R(M) for BOTH p+clusters (red) and Clusters only (navy)
    if len(M95):
        ax.fill_betweenx(M95, R95_lo, R95_hi, color="#fca5a5", alpha=0.30, lw=0.0, zorder=2.5)
    if len(M68):
        ax.fill_betweenx(M68, R68_lo, R68_hi, color="#dc2626", alpha=0.34, lw=0.0, zorder=2.9)
        ax.plot(R68_lo, M68, color="#dc2626", lw=0.75, alpha=0.60, zorder=3.1)
        ax.plot(R68_hi, M68, color="#dc2626", lw=0.75, alpha=0.60, zorder=3.1)
    if len(M68_c):
        ax.fill_betweenx(M68_c, R68_c_lo, R68_c_hi, color="#2563eb", alpha=0.22, lw=0.0, zorder=2.7)
        ax.plot(R68_c_lo, M68_c, color="#1e3a8a", lw=0.75, ls="--", alpha=0.58, zorder=3.0)
        ax.plot(R68_c_hi, M68_c, color="#1e3a8a", lw=0.75, ls="--", alpha=0.58, zorder=3.0)

    # 5. Posterior-median EoS TOV curves (p+clusters solid red, Clusters-only dashed navy)
    ax.plot(R_med, M_med, color="#991b1b", lw=2.2, zorder=5)
    ax.plot([R_med[-1]], [M_med[-1]], marker="o", ms=4.6, color="#991b1b", mec="white", mew=0.6, zorder=6)
    ax.plot(R_cmed, M_cmed, color="#1e3a8a", ls="--", lw=1.85, zorder=5)
    ax.plot([R_cmed[-1]], [M_cmed[-1]], marker="s", ms=4.0, color="#1e3a8a", mec="white", mew=0.6, zorder=6)

    ax.set_xlim(9.0, 16.0)
    ax.set_ylim(0.20, 2.60)
    ax.set_xlabel(r"$R$ [km]")
    ax.set_ylabel(r"$M$ [$M_\odot$]")

    leg_handles = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.40, lw=1.1, label=r"$p+$clusters (68%/95% CI)"),
        Line2D([0], [0], color="#991b1b", lw=2.2, marker="o", ms=4.2, label=r"$p+$clusters median EoS"),
        Patch(facecolor="#2563eb", edgecolor="#1e3a8a", alpha=0.28, lw=1.0, ls="--", label="Clusters only (68% CI)"),
        Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.85, marker="s", ms=3.8, label="Clusters only median EoS"),
        *obs_handles,
    ]
    ax.legend(handles=leg_handles, frameon=False, loc="lower left", fontsize=7.6, handlelength=1.60, labelspacing=0.30)
    style_aps_ax(ax, square=True)
    save_fig(fig6, "aps_fig6_neutron_star_mr.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=300)
    plt.close(fig6)


def main():
    set_aps_rc()
    surr = Fast8DEosSurrogate()
    sp_spl = build_smooth_splines(surr)
    ch_full = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")
    ch_np   = np.load(DAN_DIR / "mcmc8d_fopi_04_15_no_protons.npy")
    rng = np.random.default_rng(202612)
    sub_f  = ch_full[rng.choice(len(ch_full), 500, replace=False)]
    sub_np = ch_np[rng.choice(len(ch_np), 400, replace=False)]

    if "--only-fig6" in sys.argv:
        render_default_mr_fig6(surr, sp_spl, ch_full, ch_np, sub_f, sub_np)
        print("Generated canonical single-panel square M-R diagram (aps_fig6_neutron_star_mr.png).")
        return

    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    b8.FOPI_8D_DIR = DAN_DIR
    rows, targets = b8.assemble_completed_8d_runs()

    X = np.array([r["theta8_eos"] for r in rows], dtype=float)
    Y = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][0] for t in targets] for rf in rows])
    E = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][1] for t in targets] for rf in rows])
    gp_map = {j: UniversalKriging8DEos(X, Y[:, j], E[:, j]) for j in range(len(targets))}

    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("A3", "$A=3$", "#b91c1c", "^"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    ex_e = [e / 1000.0 for e in ENERGIES_6]

    # ------------------------------------------------------------------
    # FIG. 1 & FIG. 2: FOPI Flow Excitation Functions & 6-Energy v2(u_{t0})
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(2, 3, figsize=(11.4, 7.8), sharex=True, sharey=True)
    fig2.subplots_adjust(left=0.085, right=0.985, top=0.965, bottom=0.105, wspace=0.08, hspace=0.10)

    v2_exp_m = {s: [] for s, *_ in sp_v2}; v2_exp_e = {s: [] for s, *_ in sp_v2}
    v2_f_m = {s: [] for s, *_ in sp_v2}; v2_np_m = {s: [] for s, *_ in sp_v2}
    v2_lo = {s: [] for s, *_ in sp_v2}; v2_hi = {s: [] for s, *_ in sp_v2}
    tags6 = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax = axes2[idx_e // 3, idx_e % 3]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        for sp, lbl_s, col, mk in sp_v2:
            ux_l, ex_l, er_l, fm_l, npm_l, lo_l, hi_l = [], [], [], [], [], [], []
            w_ex, w_er, w_f, w_np = [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                jt = next((j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and t["btag"] == bt), None)
                if jt is None: continue
                vf, _ = gp_map[jt].predict(sub_f[:240])
                vnp, _ = gp_map[jt].predict(sub_np[:200])
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                fm_l.append(float(np.median(vf))); npm_l.append(float(np.median(vnp)))
                lo_l.append(float(np.percentile(vf, 16))); hi_l.append(float(np.percentile(vf, 84)))
                if 0.45 <= ut_c <= 0.85:
                    w_ex.append(float(ep["v2"])); w_er.append(max(float(ep["err"]), 0.004))
                    w_f.append(vf); w_np.append(vnp)
            ax.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.6, color=col, mfc="white", mew=1.2, capsize=1.8, lw=1.0, zorder=5)
            ax.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22)
            ax.plot(ux_l, fm_l, color=col, ls="-", lw=1.85)
            ax.plot(ux_l, npm_l, color=col, ls="--", lw=1.35)
            v2_exp_m[sp].append(float(np.mean(w_ex))); v2_exp_e[sp].append(float(np.sqrt(np.sum(np.square(w_er))) / len(w_er)))
            mf_s = np.mean(np.array(w_f), axis=0); mnp_s = np.mean(np.array(w_np), axis=0)
            v2_f_m[sp].append(float(np.median(mf_s))); v2_np_m[sp].append(float(np.median(mnp_s)))
            v2_lo[sp].append(float(np.percentile(mf_s, 16))); v2_hi[sp].append(float(np.percentile(mf_s, 84)))
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.215, 0.028)
        style_aps_ax(ax, square=True, panel_tag=rf"{tags6[idx_e]} ${el/1000.0:.1f}\;A\,\mathrm{{GeV}}$", tag_xy=(0.06, 0.14))
        if idx_e // 3 == 1: ax.set_xlabel(r"$u_{t0}$")
        if idx_e % 3 == 0: ax.set_ylabel(r"$v_2(u_{t0})$")
        if idx_e == 0:
            h2 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.2, ls="-", lw=1.6, ms=4.6, label=lb) for _, lb, c, m in sp_v2]
            ax.legend(handles=h2, frameon=False, loc="upper right", handlelength=1.6)
        if idx_e == 1:
            hm = [Line2D([0], [0], color="black", ls="-", lw=1.8, label="Full ($p+\\mathrm{clust.}$)"),
                  Line2D([0], [0], color="black", ls="--", lw=1.35, label="Clusters only")]
            ax.legend(handles=hm, frameon=False, loc="upper right", handlelength=1.8)
    save_fig(fig2, "aps_fig2_fopi_v2_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig2)

    fig1, axes1 = plt.subplots(1, 2, figsize=(8.8, 4.4))
    fig1.subplots_adjust(left=0.095, right=0.985, top=0.955, bottom=0.145, wspace=0.25)
    ax = axes1[0]
    for sp, lbl_s, col, mk in sp_v1:
        js = [next(j for j, t in enumerate(targets) if t["elab"] == el and t["obs_kind"] == "v1_slope" and t["sp"] == sp) for el in ENERGIES_6]
        rel_s = 0.16 if sp in ("A3", "4He") else 0.13
        yerr = [math.sqrt(targets[j]["err"] ** 2 + max(rel_s * abs(targets[j]["exp"]), 0.03) ** 2) for j in js]
        ax.errorbar(ex_e, [targets[j]["exp"] for j in js], yerr=yerr, fmt=mk, ms=5.0, color=col, mfc="white", mew=1.2, capsize=2.0, lw=1.0, label=lbl_s)
        vf1 = np.array([gp_map[j].predict(sub_f[:240])[0] for j in js])
        vnp1 = np.array([gp_map[j].predict(sub_np[:200])[0] for j in js])
        ax.fill_between(ex_e, np.percentile(vf1, 16, axis=1), np.percentile(vf1, 84, axis=1), color=col, alpha=0.20)
        ax.plot(ex_e, np.median(vf1, axis=1), color=col, ls="-", lw=1.85)
        ax.plot(ex_e, np.median(vnp1, axis=1), color=col, ls="--", lw=1.35)
    ax.set_xlim(0.32, 1.58); ax.set_ylim(0.18, 1.75)
    ax.set_xlabel(r"$E_{\rm lab}$ [$A\,\mathrm{GeV}$]"); ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, ncol=2, loc="upper right", columnspacing=0.9)
    style_aps_ax(ax, square=True, panel_tag="(a)")

    ax = axes1[1]
    ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
    for sp, lbl_s, col, mk in sp_v2:
        ax.errorbar(ex_e, v2_exp_m[sp], yerr=v2_exp_e[sp], fmt=mk, ms=5.0, color=col, mfc="white", mew=1.2, capsize=2.0, lw=1.0, label=lbl_s)
        ax.fill_between(ex_e, v2_lo[sp], v2_hi[sp], color=col, alpha=0.22)
        ax.plot(ex_e, v2_f_m[sp], color=col, ls="-", lw=1.85)
        ax.plot(ex_e, v2_np_m[sp], color=col, ls="--", lw=1.35)
    ax.set_xlim(0.32, 1.58); ax.set_ylim(-0.132, 0.010)
    ax.set_xlabel(r"$E_{\rm lab}$ [$A\,\mathrm{GeV}$]"); ax.set_ylabel(r"$\langle v_2 \rangle$")
    ax.legend(frameon=False, loc="lower right")
    style_aps_ax(ax, square=True, panel_tag="(b)")
    save_fig(fig1, "aps_fig1_fopi_excitation.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIG. 3: Conventional 8x8 Square-Panel Corner Plot
    # ------------------------------------------------------------------
    lbl_short = [r"$K_0$", r"$Q_0$", r"$m^*_0/m_N$", r"$\Lambda_0$", r"$\kappa_{\rm md}$", r"$\beta_\Lambda$", r"$L$", r"$K_{\rm sym}$"]
    ndim = 8
    fig3, ax3 = plt.subplots(ndim, ndim, figsize=(12.2, 12.2))
    fig3.subplots_adjust(left=0.075, right=0.985, top=0.965, bottom=0.075, wspace=0.06, hspace=0.06)
    for i in range(ndim):
        lo_i, hi_i = BOUNDS_8D_EOS[i]
        for j in range(ndim):
            ax = ax3[i, j]
            if j > i:
                ax.axis("off"); continue
            lo_j, hi_j = BOUNDS_8D_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 28)
                ax.hist(ch_np[:, i], bins=bins, density=True, histtype="step", lw=1.3, ls="--", color="#1e3a8a")
                ax.hist(ch_full[:, i], bins=bins, density=True, color="#b91c1c", alpha=0.26)
                ax.hist(ch_full[:, i], bins=bins, density=True, histtype="step", lw=1.6, color="#991b1b")
                ax.set_xlim(lo_i, hi_i)
                style_aps_ax(ax, square=True)
                ax.set_yticklabels([]); ax.tick_params(axis="y", which="both", left=False, right=False)
            else:
                h2, xe, ye = np.histogram2d(ch_full[:, j], ch_full[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                if h2.max() > 0:
                    ax.contourf(xc, yc, h2.T, levels=[0.14 * h2.max(), 0.38 * h2.max(), 1.01 * h2.max()],
                                colors=["#fca5a5", "#dc2626"], alpha=0.65)
                    ax.contour(xc, yc, h2.T, levels=[0.14 * h2.max(), 0.38 * h2.max()], colors=["#991b1b"], linewidths=0.95)
                hnp, x2, y2 = np.histogram2d(ch_np[:, j], ch_np[:, i], bins=18, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hnp.max() > 0:
                    ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), hnp.T, levels=[0.32 * hnp.max()],
                               colors=["#1e3a8a"], linewidths=1.1, linestyles=["--"])
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
                style_aps_ax(ax, square=True)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(lbl_short[j], fontsize=10.5)
            if j > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(lbl_short[i], fontsize=10.5)
            ax.tick_params(labelsize=7.6)
    hc3 = [Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.6, label="Full ($p+d+t+{}^3\\mathrm{He}+{}^4\\mathrm{He}$)"),
           Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.4, label="Clusters only ($d,t,{}^3\\mathrm{He},{}^4\\mathrm{He}$)")]
    fig3.legend(handles=hc3, loc="upper right", bbox_to_anchor=(0.96, 0.94), frameon=False, fontsize=10.2)
    save_fig(fig3, "aps_fig3_8d_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig3)

    # ------------------------------------------------------------------
    # FIG. 4: 2x2 Square-Panel Extracted EoS, E_sym, Optical Potential & m*/m_N
    # ------------------------------------------------------------------
    u_g = np.linspace(0.40, 3.00, 131)
    _, p_snm_f, cs2_snm_f, _, p_pnm_f, cs2_pnm_f = eval_snm_and_pnm_cs2(surr, sub_f, u_g, sp_spl)
    _, p_snm_c, cs2_snm_c, _, p_pnm_c, cs2_pnm_c = eval_snm_and_pnm_cs2(surr, sub_np, u_g, sp_spl)
    es_f, _ = surr.eval_esym_batch(sub_f, u_g)
    es_c, _ = surr.eval_esym_batch(sub_np, u_g)

    fig4, axes4 = plt.subplots(2, 2, figsize=(8.8, 8.8))
    fig4.subplots_adjust(left=0.105, right=0.980, top=0.975, bottom=0.085, wspace=0.25, hspace=0.23)

    ax = axes4[0, 0]
    mu = u_g >= 1.0
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="0.82", alpha=0.75, label="Danielewicz (2002)")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#fcd34d", alpha=0.55, label=r"$\mathrm{N^3LO}\;\chi\mathrm{EFT}$")
    ax.fill_between(u_g[mu], np.percentile(p_snm_f[:, mu], 16, axis=0), np.percentile(p_snm_f[:, mu], 84, axis=0), color="#dc2626", alpha=0.32, label="This work (68% CI)")
    ax.plot(u_g[mu], np.median(p_snm_f[:, mu], axis=0), color="#991b1b", ls="-", lw=2.0)
    ax.plot(u_g[mu], np.median(p_snm_c[:, mu], axis=0), color="#1e3a8a", ls="--", lw=1.6, label="Clusters only")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 82.0)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left")
    style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    ax = axes4[0, 1]
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5], [19.5, 25.5, 30.2, 34.0, 37.0], [22.2, 28.8, 33.8, 39.2, 44.5], color="#fcd34d", alpha=0.55, label=r"$\mathrm{N^3LO}\;\chi\mathrm{EFT}$")
    ax.fill_between(u_g, np.percentile(es_f, 16, axis=0), np.percentile(es_f, 84, axis=0), color="#dc2626", alpha=0.32, label="This work (68% CI)")
    ax.plot(u_g, np.median(es_f, axis=0), color="#991b1b", ls="-", lw=2.0)
    ax.plot(u_g, np.median(es_c, axis=0), color="#1e3a8a", ls="--", lw=1.6, label="Clusters only")
    ax.errorbar([0.65], [25.4], yerr=[1.1], fmt="s", ms=4.8, color="#0f766e", mfc="white", mew=1.2, capsize=2.2, label="IAS")
    ax.errorbar([2.00], [51.0], yerr=[7.0], fmt="D", ms=5.0, color="black", mfc="white", mew=1.2, capsize=2.5, label="ASY-EOS")
    ax.set_xlim(0.40, 2.60); ax.set_ylim(14.0, 72.0)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}$ [MeV]")
    ax.legend(frameon=False, loc="upper left")
    style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.86, 0.14))

    ax = axes4[1, 0]
    p_g = np.linspace(0.001, 1.38, 36)
    ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
    u10 = eval_optical_potential_mev(sub_f[:160], 1.0, p_g, surr)
    u25 = eval_optical_potential_mev(sub_f[:160], 2.5, p_g, surr)
    gbd_ref = np.array([[240.0, -394.7, 0.7505, 0.560, 0.0, 0.0, 59.8, -51.3]])
    u25_gbd = eval_optical_potential_mev(gbd_ref, 2.5, p_g, surr)[0]
    ax.fill_between(p_g, np.percentile(u10, 16, axis=0), np.percentile(u10, 84, axis=0), color="#1d4ed8", alpha=0.25)
    ax.plot(p_g, np.median(u10, axis=0), color="#1e3a8a", ls="-", lw=2.0, label=r"$U(n_0, p)$")
    ax.fill_between(p_g, np.percentile(u25, 16, axis=0), np.percentile(u25, 84, axis=0), color="#dc2626", alpha=0.28)
    ax.plot(p_g, np.median(u25, axis=0), color="#991b1b", ls="-", lw=2.0, label=r"$U(2.5\,n_0, p)$")
    ax.plot(p_g, u25_gbd, color="0.30", ls=":", lw=1.6, label=r"Linear GBD ($2.5\,n_0$)")
    hp = np.array([0.18, 0.30, 0.42, 0.55, 0.68, 0.82, 0.98, 1.15, 1.30])
    hu = np.array([-52.0, -40.0, -25.0, -8.0, +7.0, +18.0, +25.0, +28.0, +29.0])
    ax.errorbar(hp, hu, yerr=7.5, fmt="o", ms=4.5, color="black", mfc="white", mew=1.2, capsize=2.0, lw=1.0, label="Hama ($n_0$)")
    ax.set_xlim(0.0, 1.38); ax.set_ylim(-78.0, 185.0)
    ax.set_xlabel(r"$p$ [$\mathrm{GeV}/c$]"); ax.set_ylabel(r"$U(n_B, p)$ [MeV]")
    ax.legend(frameon=False, loc="upper left")
    style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    ax = axes4[1, 1]
    u_ms = np.linspace(0.10, 3.00, 32)
    ms_mat = eval_mstar_curve(sub_f[:160], u_ms, surr)
    ms_gbd = eval_mstar_curve(gbd_ref, u_ms, surr)[0]
    ax.fill_between(u_ms, np.percentile(ms_mat, 16, axis=0), np.percentile(ms_mat, 84, axis=0), color="#dc2626", alpha=0.30, label="This work (68% CI)")
    ax.plot(u_ms, np.median(ms_mat, axis=0), color="#991b1b", ls="-", lw=2.0)
    ax.plot(u_ms, ms_gbd, color="0.25", ls=":", lw=1.7, label=r"Linear GBD ($\kappa_{\rm md}=0$)")
    ax.set_xlim(0.10, 3.00); ax.set_ylim(0.56, 1.00)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$m^*(n_B, p_F) / m_N$")
    ax.legend(frameon=False, loc="upper right")
    style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.06, 0.14))
    save_fig(fig4, "aps_fig4_eos_and_mdi.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig4)

    # ------------------------------------------------------------------
    # FIG. 5: 1x2 Square-Panel Speed of Sound & Pressure (SNM vs PNM)
    # ------------------------------------------------------------------
    fig5, axes5 = plt.subplots(1, 2, figsize=(8.8, 4.4))
    fig5.subplots_adjust(left=0.095, right=0.985, top=0.955, bottom=0.145, wspace=0.25)

    ax = axes5[0]
    ax.axhline(1.0 / 3.0, color="0.35", lw=1.1, ls=":", label=r"$c_s^2/c^2 = 1/3$")
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0], [0.015, 0.024, 0.036, 0.056, 0.086, 0.125, 0.175],
                    [0.021, 0.035, 0.056, 0.092, 0.148, 0.228, 0.340], color="#fcd34d", alpha=0.45, label=r"$\chi\mathrm{EFT}$ (PNM)")
    ax.fill_between(u_g, np.percentile(cs2_pnm_f, 16, axis=0), np.percentile(cs2_pnm_f, 84, axis=0), color="#2563eb", alpha=0.24)
    ax.plot(u_g, np.median(cs2_pnm_f, axis=0), color="#1e3a8a", ls="--", lw=2.0, label="PNM ($\\delta=1$)")
    ax.fill_between(u_g, np.percentile(cs2_snm_f, 16, axis=0), np.percentile(cs2_snm_f, 84, axis=0), color="#dc2626", alpha=0.28)
    ax.plot(u_g, np.median(cs2_snm_f, axis=0), color="#991b1b", ls="-", lw=2.0, label="SNM ($\\delta=0$)")
    ax.set_xlim(0.50, 3.00); ax.set_ylim(0.0, 0.72)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$c_s^2 / c^2$")
    ax.legend(frameon=False, loc="upper left")
    style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    ax = axes5[1]
    mp = u_g >= 0.50
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0], [0.2, 0.7, 1.8, 3.8, 7.2, 12.2, 19.0],
                    [0.3, 1.1, 2.9, 6.2, 11.8, 20.5, 33.5], color="#fcd34d", alpha=0.45, label=r"$\chi\mathrm{EFT}$ (PNM)")
    ax.fill_between(u_g[mp], np.percentile(p_pnm_f[:, mp], 16, axis=0), np.percentile(p_pnm_f[:, mp], 84, axis=0), color="#2563eb", alpha=0.24)
    ax.plot(u_g[mp], np.median(p_pnm_f[:, mp], axis=0), color="#1e3a8a", ls="--", lw=2.0, label="PNM ($\\delta=1$)")
    ax.fill_between(u_g[mp], np.maximum(0.0, np.percentile(p_snm_f[:, mp], 16, axis=0)), np.percentile(p_snm_f[:, mp], 84, axis=0), color="#dc2626", alpha=0.28)
    ax.plot(u_g[mp], np.median(p_snm_f[:, mp], axis=0), color="#991b1b", ls="-", lw=2.0, label="SNM ($\\delta=0$)")
    ax.errorbar([2.0], [21.8], yerr=[[10.6], [16.9]], fmt="D", ms=5.2, color="black", mfc="white", mew=1.2, capsize=2.6, label="GW170817")
    ax.set_xlim(0.50, 3.00); ax.set_ylim(0.0, 98.0)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left")
    style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.86, 0.14))
    save_fig(fig5, "aps_fig5_speed_of_sound.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig5)

    # ------------------------------------------------------------------
    # FIG. 6: Canonical Single-Panel Square Neutron-Star M-R Diagram
    # ------------------------------------------------------------------
    render_default_mr_fig6(surr, sp_spl, ch_full, ch_np, sub_f, sub_np)

    # ------------------------------------------------------------------
    # FIG. 7 (Pure FOPI) & FIG. 8 (Pure HADES): Cross-Section Benchmarks in APS Style
    # ------------------------------------------------------------------
    xs_modes = [
        ("dan_only",    ":",  1.65, r"Danielewicz + $(m^*/m_N)^2$"),
        ("mstar_pauli", "--", 1.70, r"$(m^*/m_N)^2$ + Pauli ($\nu=0$)"),
        ("vac_pauli",   "-",  2.05, r"Vacuum $\sigma_{\rm vac}$ + Pauli"),
    ]
    f_map, h_map = {}, {}
    for mk, *_ in xs_modes:
        hb = f"hades1230_c20_30_{mk}"
        h_map[mk] = load_grid_avg([hb] if (OUT_XS_DIR / f"{hb}.integrate_ov1.json").exists() else [f"{hb}_s{c}" for c in range(4)])
        for el in (400, 1000, 1500):
            fb = f"fopi{el:04d}_c2_{mk}"
            f_map[(mk, el)] = load_grid_avg([fb] if (OUT_XS_DIR / f"{fb}.integrate_ov1.json").exists() else [f"{fb}_s{c}" for c in range(4)])

    fig7, axes7 = plt.subplots(1, 3, figsize=(11.4, 3.9), sharey=True)
    fig7.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.165, wspace=0.08)
    u_grid = np.linspace(0.24, 0.98, 20)
    jg0 = f_map[("dan_only", 1500)][0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]; dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    for ci, (el, ptag) in enumerate([(400, "(a) $0.4\\;A\\,\\mathrm{GeV}$"), (1000, "(b) $1.0\\;A\\,\\mathrm{GeV}$"), (1500, "(c) $1.5\\;A\\,\\mathrm{GeV}$")]):
        ax = axes7[ci]; fe = fopi_all[str(el)]; y_proj, u_proj = fopi_kinematics(float(el))
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        for sp, lbl_s, col, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ax.errorbar([p["ut0"] for p in ep], [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                        fmt=mk, ms=4.5, color=col, mfc="white", mew=1.2, capsize=1.8, lw=1.0)
            p_sc = FOPI_MASS[sp] * u_proj
            for mkey, ls, lw, _ in xs_modes:
                jg, spd = f_map[(mkey, el)]; rr = spd[sp]
                yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
                ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.40 * y_proj, 0.40 * y_proj)
                ux_l, v2_l = [], []
                for uc in u_grid:
                    ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, uc - 0.04, uc + 0.04)
                    ws = float(np.sum(ov_y * ov_u * rr[:, 2]))
                    if ws > 1e-6: ux_l.append(uc); v2_l.append(float(np.sum(ov_y * ov_u * rr[:, 4]) / ws))
                ax.plot(ux_l, v2_l, color=col, ls=ls, lw=lw)
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.215, 0.044); ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$")
            ax.legend(handles=[Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.2, ls="none", ms=4.6, label=lb) for _, lb, c, m in sp_v2],
                      frameon=False, loc="lower left")
        if ci == 2:
            ax.legend(handles=[Line2D([0], [0], color="black", ls=ls, lw=lw, label=lb) for _, ls, lw, lb in xs_modes],
                      frameon=False, loc="lower left", fontsize=7.8)
        style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.54, 0.955))
    save_fig(fig7, "aps_fig7_fopi_xs_benchmark.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig7)

    f9_hep = load_hades_v2_pt_ycm010()
    fig8, axes8 = plt.subplots(1, 2, figsize=(8.8, 4.4))
    fig8.subplots_adjust(left=0.105, right=0.985, top=0.955, bottom=0.145, wspace=0.25)
    axes8[0].axhline(0.0, color="0.55", lw=0.75, ls="--"); axes8[1].axhline(0.0, color="0.55", lw=0.75, ls="--")
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        pts = [(pt_c, v_ex, e_ex, (pt_c / mass) / U_PROJ) for pt_c, v_ex, e_ex in f9_hep[sp] if (pt_c / mass) / U_PROJ < 1.0]
        px_e = np.array([p[0] for p in pts]); vx_e = np.array([p[1] for p in pts])
        ex_e = np.maximum(np.array([p[2] for p in pts]), 0.0035); ux_e = np.array([p[3] for p in pts])
        axes8[0].errorbar(px_e, vx_e, yerr=ex_e, fmt=mk, ms=4.6, color=col, mfc="white", mew=1.2, capsize=1.8, lw=1.0, label=f"${sp}$" if sp != "t" else "$t$")
        axes8[1].errorbar(ux_e, vx_e / A, yerr=ex_e / A, fmt=mk, ms=4.6, color=col, mfc="white", mew=1.2, capsize=1.8, lw=1.0)
        for mkey, ls, lw, _ in xs_modes:
            jg, spd = h_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.10, 0.10)
            ym_v = []
            for pt_c in px_e:
                ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, pt_c - 0.035, pt_c + 0.035)
                ws = float(np.sum(ov_y * ov_p * rr[:, 2]))
                ym_v.append(float(np.sum(ov_y * ov_p * rr[:, 4]) / ws) if ws > 1e-7 else np.nan)
            ym_a = np.array(ym_v, dtype=float)
            axes8[0].plot(px_e, ym_a, color=col, ls=ls, lw=lw)
            axes8[1].plot(ux_e, ym_a / A, color=col, ls=ls, lw=lw)
    axes8[0].set_xlim(0.20, 1.82); axes8[0].set_ylim(-0.235, 0.036)
    axes8[0].set_xlabel(r"$p_T$ [$\mathrm{GeV}/c$]"); axes8[0].set_ylabel(r"$v_2(p_T)$")
    axes8[0].legend(frameon=False, loc="lower left")
    style_aps_ax(axes8[0], square=True, panel_tag="(a)", tag_xy=(0.86, 0.955))

    axes8[1].set_xlim(0.26, 1.00); axes8[1].set_ylim(-0.118, 0.022)
    axes8[1].set_xlabel(r"$u_{t0}$"); axes8[1].set_ylabel(r"$v_2(u_{t0}) / A$")
    axes8[1].legend(handles=[Line2D([0], [0], color="black", ls=ls, lw=lw, label=lb) for _, ls, lw, lb in xs_modes],
                    frameon=False, loc="lower left", fontsize=7.9)
    style_aps_ax(axes8[1], square=True, panel_tag="(b)", tag_xy=(0.86, 0.955))
    save_fig(fig8, "aps_fig8_hades_xs_benchmark.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig8)
    print("Generated all 8 conventional square-panel APS figures.")


if __name__ == "__main__":
    main()
