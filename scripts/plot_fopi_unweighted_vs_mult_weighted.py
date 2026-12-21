#!/usr/bin/env python3
"""
FOPI Au+Au (0.4 - 1.5 A GeV) 8D Bayesian Re-Analysis WITHOUT Multiplicity Weighting:
Compares:
  1. Pure Unweighted chi^2 (omega_j = 1 for every measured FOPI data point: 24 v1 slopes + 163 v2(u_{t0}) bins)
  2. Group-Balanced Unweighted (no multiplicity weighting across species or u_{t0}, keeping 6:10 v1:v2 group weight per energy)
  3. Original Baryon-Multiplicity-Weighted posterior (omega_j proportional to A_s * yield)

Generates three APS square-panel figures (saved to both assets/ and ARTIFACT_DIR):
  1. fopi_unweighted_8d_corner.png
  2. fopi_unweighted_eos_and_flow.png
  3. fopi_unweighted_v2_profiles.png
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fopi_unweighted")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import (
    BOUNDS_8D_EOS, FOPI_8D_DIR as DAN_DIR, PARAM_LABELS_8D, PARAM_NAMES_8D,
    PRIOR_8D_MU, PRIOR_8D_SD, Fast8DEosSurrogate, UniversalKriging8DEos,
)
from hades_eos_utils import mstar_ratio_from_cmd, save_fig
from hades_yield_weight_utils import BatchedGPSet
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_extracted_8d_eos_esym_and_mdi import eval_mstar_curve
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import (
    ENERGIES_6, eval_optical_potential_mev, run_mcmc_8d, stat_dict_8d,
)
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_JSON

SM_DIR = ROOT / "output" / "fopi_qmd_sm_hm_final" / "sm_nev1200_m20"


def load_csv_v2_at_ut0(csv_base: Path, sp: str, ut_targets: list[float]) -> np.ndarray:
    ut_csv = Path(str(csv_base) + ".ut0.csv")
    rs = [r for r in csv.DictReader(open(ut_csv)) if r["species"] == sp and float(r["n_stat"]) >= 25]
    us = np.array([float(r["ut0"]) for r in rs])
    v2 = np.array([float(r["v2"]) for r in rs])
    return np.interp(np.asarray(ut_targets, dtype=float), us, v2)


def main():
    set_aps_rc()
    surr = Fast8DEosSurrogate()
    sp_spl = build_smooth_splines(surr)
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]

    b8.FOPI_8D_DIR = DAN_DIR
    rows_f, targets = b8.assemble_completed_8d_runs()
    ch_mult = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")

    X8 = np.array([r["theta8_eos"] for r in rows_f], dtype=float)
    Y = np.full((len(rows_f), len(targets)), np.nan)
    E = np.full((len(rows_f), len(targets)), np.nan)
    for i, rf in enumerate(rows_f):
        for j, t in enumerate(targets):
            ef = rf["fopi"][t["ek"]]
            mv, me = (ef["v1_slope"][t["sp"]] if t["obs_kind"] == "v1_slope"
                      else ef["v2_ut0"][t["sp"]].get(t["btag"], [None, None]))
            if mv is not None and me is not None:
                Y[i, j], E[i, j] = mv, me

    min_tr = min(16, max(10, len(rows_f) - 2))
    gps = [(j, UniversalKriging8DEos(X8, Y[:, j], E[:, j]))
           for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y[:, j])) >= min_tr]
    gp_map = dict(gps)

    ey = np.array([t["exp"] for t in targets], dtype=float)
    ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets], dtype=float)
    om_mult = np.array([t["omega"] for t in targets], dtype=float)

    # 1. Pure unweighted chi^2: omega_j = 1.0 for every single FOPI data point
    om_unw = np.ones(len(targets), dtype=float)

    # 2. Group-balanced unweighted: zero multiplicity weighting across species or u_{t0},
    #    keeping the 6 : 10 per-energy v1_slope : v2_ut0 group total weight
    om_grp = np.ones(len(targets), dtype=float)
    for el in ENERGIES_6:
        ek = str(el)
        idx_v1 = [j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v1_slope"]
        idx_v2 = [j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0"]
        if idx_v1:
            om_grp[idx_v1] = 6.0 / len(idx_v1)
        if idx_v2:
            om_grp[idx_v2] = 10.0 / len(idx_v2)

    def make_chain(om_vec: np.ndarray, seed: int, use_pr: bool = True, idx_keep=None):
        om_use = om_vec.copy()
        if idx_keep is not None:
            mask = np.zeros(len(targets), dtype=bool)
            mask[idx_keep] = True
            om_use[~mask] = 0.0
            gps_sub = [(j, gp_map[j]) for j in idx_keep if j in gp_map]
        else:
            gps_sub = gps
        s2_b = max(1.0, float(np.min(np.nansum(om_use[None, :] * ((Y - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om_use))))
        bset = BatchedGPSet(gps_sub, BOUNDS_8D_EOS, ey, s2_b * ev0, om_use)

        def lp_fn(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb):
                return out
            tb = th[inb]
            _, _, s1 = surr.eval_snm_batch(tb)
            _, s2 = surr.eval_esym_batch(tb)
            st = s1 & s2
            ok = np.where(inb)[0][st]
            if len(ok) == 0:
                return out
            ts = tb[st]
            ll = bset.log_like(ts)
            if use_pr:
                ll -= 0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
            out[ok] = ll
            return out

        ch = run_mcmc_8d(lp_fn, n_walkers=128, n_steps=3000, burn=1000, seed=seed)
        return ch, s2_b

    print("Running MCMC chains without multiplicity weighting...")
    ch_unw, s2_unw = make_chain(om_unw, seed=610101, use_pr=True)
    ch_grp, s2_grp = make_chain(om_grp, seed=610202, use_pr=True)
    ch_unw_flat, _ = make_chain(om_unw, seed=610303, use_pr=False)
    s2_mult = max(1.0, float(np.min(np.nansum(om_mult[None, :] * ((Y - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om_mult))))

    np.save(DAN_DIR / "mcmc8d_fopi_04_15_unweighted.npy", ch_unw)
    np.save(DAN_DIR / "mcmc8d_fopi_04_15_group_unweighted.npy", ch_grp)

    st_unw = stat_dict_8d(ch_unw)
    st_grp = stat_dict_8d(ch_grp)
    st_flt = stat_dict_8d(ch_unw_flat)
    st_mul = stat_dict_8d(ch_mult)

    rng = np.random.default_rng(20261220)
    sub_unw = ch_unw[rng.choice(len(ch_unw), 360, replace=False)]
    sub_grp = ch_grp[rng.choice(len(ch_grp), 360, replace=False)]
    sub_mul = ch_mult[rng.choice(len(ch_mult), 360, replace=False)]

    u_g = np.linspace(0.40, 3.00, 131)
    i2 = int(np.argmin(np.abs(u_g - 2.0)))
    _, p_unw, _, _, _, _ = eval_snm_and_pnm_cs2(surr, sub_unw, u_g, sp_spl)
    _, p_grp, _, _, _, _ = eval_snm_and_pnm_cs2(surr, sub_grp, u_g, sp_spl)
    _, p_mul, _, _, _, _ = eval_snm_and_pnm_cs2(surr, sub_mul, u_g, sp_spl)

    print(f"\nBirge s^2: Mult-Weighted = {s2_mult:.3f} | Group-Unweighted = {s2_grp:.3f} | Pure Unweighted (omega=1) = {s2_unw:.3f}")
    print("=" * 108)
    print(f"{'Parameter':12s} | {'Pure Unweighted (w=1)':24s} | {'Group-Unweighted':24s} | {'Mult-Weighted (Old)':24s} | {'Unw Flat Prior':15s}")
    print("-" * 108)
    for nm in PARAM_NAMES_8D:
        su, sg, sm, sf = st_unw[nm], st_grp[nm], st_mul[nm], st_flt[nm]
        print(f"{nm:12s} | {su['median']:8.3f} (+{su['err_hi']:.3f}/-{su['err_lo']:.3f}) | "
              f"{sg['median']:8.3f} (+{sg['err_hi']:.3f}/-{sg['err_lo']:.3f}) | "
              f"{sm['median']:8.3f} (+{sm['err_hi']:.3f}/-{sm['err_lo']:.3f}) | {sf['median']:8.3f}")
    print("-" * 108)
    for tag_p, pm in [("Pure Unweighted (w=1)", p_unw), ("Group-Unweighted", p_grp), ("Mult-Weighted (Old)", p_mul)]:
        q16, q50, q84 = np.percentile(pm[:, i2], [16, 50, 84])
        print(f"P_SNM(2 n0) [{tag_p:22s}] = {q50:6.2f} (+{q84-q50:.2f} / -{q50-q16:.2f}) MeV/fm^3")

    # Save summary JSON
    out_sum = {
        "birge_s2": {"pure_unweighted": s2_unw, "group_unweighted": s2_grp, "mult_weighted": s2_mult},
        "pure_unweighted": st_unw,
        "group_unweighted": st_grp,
        "mult_weighted": st_mul,
        "pure_unweighted_flat": st_flt,
        "P_2n0_mev_fm3": {
            "pure_unweighted": [float(x) for x in np.percentile(p_unw[:, i2], [16, 50, 84])],
            "group_unweighted": [float(x) for x in np.percentile(p_grp[:, i2], [16, 50, 84])],
            "mult_weighted": [float(x) for x in np.percentile(p_mul[:, i2], [16, 50, 84])],
        }
    }
    json.dump(out_sum, open(DAN_DIR / "fopi_8d_unweighted_comparison.json", "w"), indent=2)

    # ------------------------------------------------------------------
    # FIGURE 1: 8x8 APS Square-Panel Corner Plot
    # ------------------------------------------------------------------
    ndim = 8
    short_tex = [r"$K_0$", r"$Q_0$", r"$m^*_0/m_N$", r"$\Lambda_0$",
                 r"$\kappa_{\mathrm{md}}$", r"$\beta_\Lambda$", r"$L$", r"$K_{\mathrm{sym}}$"]
    axis_tex = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0/m_N$", r"$\Lambda_0$ [GeV]",
                r"$\kappa_{\mathrm{md}}$", r"$\beta_\Lambda$", r"$L$ [MeV]", r"$K_{\mathrm{sym}}$ [MeV]"]
    fmts = [".1f", ".0f", ".3f", ".2f", ".2f", ".2f", ".1f", ".0f"]

    figc, axc = plt.subplots(ndim, ndim, figsize=(14.4, 14.4))
    figc.subplots_adjust(left=0.062, right=0.985, top=0.925, bottom=0.060, wspace=0.07, hspace=0.07)

    for i in range(ndim):
        lo_i, hi_i = BOUNDS_8D_EOS[i]
        for j in range(ndim):
            ax = axc[i, j]
            if j > i:
                ax.axis("off")
                continue
            lo_j, hi_j = BOUNDS_8D_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 30)
                ax.hist(ch_mult[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls="--", color="#991b1b")
                ax.hist(ch_grp[:, i],  bins=bins, density=True, histtype="step", lw=1.6, ls="-.", color="#7c3aed")
                ax.hist(ch_unw[:, i],  bins=bins, density=True, color="#2563eb", alpha=0.26)
                ax.hist(ch_unw[:, i],  bins=bins, density=True, histtype="step", lw=2.0, color="#1e40af")
                s = st_unw[PARAM_NAMES_8D[i]]
                f = fmts[i]
                ax.set_title(rf"{short_tex[i]}$={s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=8.3, pad=3.5)
                ax.set_xlim(lo_i, hi_i)
                style_aps_ax(ax, square=True)
                ax.set_yticks([])
                ax.tick_params(axis="y", which="both", left=False, right=False)
            else:
                h_u, xe, ye = np.histogram2d(ch_unw[:, j], ch_unw[:, i], bins=22,
                                             range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc = 0.5 * (xe[:-1] + xe[1:])
                yc = 0.5 * (ye[:-1] + ye[1:])
                if h_u.max() > 0:
                    ax.contourf(xc, yc, h_u.T, levels=[0.14 * h_u.max(), 0.42 * h_u.max(), h_u.max() * 1.01],
                                colors=["#bfdbfe", "#3b82f6"], alpha=0.78)
                    ax.contour(xc, yc, h_u.T, levels=[0.14 * h_u.max(), 0.42 * h_u.max()],
                               colors=["#1e40af"], linewidths=1.05)
                h_m, x2, y2 = np.histogram2d(ch_mult[:, j], ch_mult[:, i], bins=20,
                                             range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if h_m.max() > 0:
                    ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), h_m.T,
                               levels=[0.24 * h_m.max()], colors=["#991b1b"], linewidths=1.35, linestyles=["--"])
                ax.set_xlim(lo_j, hi_j)
                ax.set_ylim(lo_i, hi_i)
                style_aps_ax(ax, square=True)

            ax.tick_params(labelsize=7.5)
            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(axis_tex[j], fontsize=8.8)
            if j > 0:
                if i != j:
                    ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(axis_tex[i], fontsize=8.8)

    hc = [
        Patch(facecolor="#3b82f6", edgecolor="#1e40af", alpha=0.75,
              label=r"Unweighted FOPI ($\omega_j = 1$, every data point weighted strictly by $1/\sigma_j^2$)"),
        Line2D([0], [0], color="#7c3aed", ls="-.", lw=1.7,
               label=r"Group-Balanced Unweighted (equal species & $u_{t0}$ weights, $6:10$ $v_1:v_2$ balance)"),
        Line2D([0], [0], color="#991b1b", ls="--", lw=1.7,
               label=r"Multiplicity-Weighted ($\omega_j \propto A_s N_j$)"),
    ]
    figc.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=2, frameon=False, fontsize=9.6)
    save_fig(figc, "fopi_unweighted_8d_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=240)
    plt.close(figc)

    # ------------------------------------------------------------------
    # FIGURE 2: 2x3 Square-Panel FOPI v_2(u_{t0}) Profiles
    # ------------------------------------------------------------------
    sp_v2 = [("p", r"$p$", "#1b2631", "o"), ("d", r"$d$", "#1d4ed8", "s"), ("t", r"$t$", "#b91c1c", "^")]
    sp_v1 = [("p", r"$p$", "#1b2631", "o"), ("d", r"$d$", "#1d4ed8", "s"),
             ("A3", r"$A=3$", "#b91c1c", "^"), ("4He", r"$^4\mathrm{He}$", "#6d28d9", "D")]
    ex_e = [e / 1000.0 for e in ENERGIES_6]

    fig2, axes2 = plt.subplots(2, 3, figsize=(11.6, 8.0), sharex=True, sharey=True)
    fig2.subplots_adjust(left=0.082, right=0.985, top=0.918, bottom=0.100, wspace=0.08, hspace=0.10)

    top_h2 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.25, ls="none", ms=5.0, label=f"FOPI {lb}")
              for _, lb, c, m in sp_v2] + [
        Line2D([0], [0], color="#111111", ls="-",  lw=2.0, label=r"Unweighted ($\omega_j = 1$)"),
        Line2D([0], [0], color="#111111", ls="--", lw=1.65, label=r"Multiplicity-Weighted ($\omega_j \propto A_s N_j$)"),
        Line2D([0], [0], color="#111111", ls=":",  lw=1.55, label=r"Group-Unweighted"),
    ]
    fig2.legend(handles=top_h2, loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.992),
                frameon=False, fontsize=9.1, columnspacing=1.3)

    v2_exp_m = {s: [] for s, *_ in sp_v2}
    v2_exp_e = {s: [] for s, *_ in sp_v2}
    v2_unw_m = {s: [] for s, *_ in sp_v2}
    v2_unw_lo = {s: [] for s, *_ in sp_v2}
    v2_unw_hi = {s: [] for s, *_ in sp_v2}
    v2_mul_m = {s: [] for s, *_ in sp_v2}
    v2_grp_m = {s: [] for s, *_ in sp_v2}
    tags6 = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el)
        fe = fopi_all[ek]
        ax = axes2[idx_e // 3, idx_e % 3]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")

        for sp, lbl_s, col, mk in sp_v2:
            ux_l, ex_l, er_l = [], [], []
            u_med, u_lo, u_hi, m_med, g_med = [], [], [], [], []
            w_ex, w_er, wf_u, wf_m, wf_g = [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00:
                    continue
                bt = f"u{b_i:02d}"
                jt = next((j for j, t in enumerate(targets)
                           if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and t["btag"] == bt), None)
                if jt is None:
                    continue
                vu, _ = gp_map[jt].predict(sub_unw[:240])
                vm, _ = gp_map[jt].predict(sub_mul[:240])
                vg, _ = gp_map[jt].predict(sub_grp[:240])
                ux_l.append(ut_c)
                ex_l.append(float(ep["v2"]))
                er_l.append(max(float(ep["err"]), 0.004))
                u_med.append(float(np.median(vu)))
                u_lo.append(float(np.percentile(vu, 16)))
                u_hi.append(float(np.percentile(vu, 84)))
                m_med.append(float(np.median(vm)))
                g_med.append(float(np.median(vg)))
                if 0.45 <= ut_c <= 0.85:
                    w_ex.append(float(ep["v2"]))
                    w_er.append(max(float(ep["err"]), 0.004))
                    wf_u.append(vu); wf_m.append(vm); wf_g.append(vg)

            ax.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.7, color=col, mfc="white",
                        mew=1.25, capsize=1.8, lw=1.0, zorder=6)
            ax.fill_between(ux_l, u_lo, u_hi, color=col, alpha=0.18, lw=0.0, zorder=2)
            ax.plot(ux_l, u_med, color=col, ls="-",  lw=2.0, zorder=5)
            ax.plot(ux_l, m_med, color=col, ls="--", lw=1.55, alpha=0.90, zorder=4)
            ax.plot(ux_l, g_med, color=col, ls=":",  lw=1.50, alpha=0.88, zorder=3)

            v2_exp_m[sp].append(float(np.mean(w_ex)))
            v2_exp_e[sp].append(float(np.sqrt(np.sum(np.square(w_er))) / len(w_er)))
            au = np.mean(np.array(wf_u), axis=0)
            am = np.mean(np.array(wf_m), axis=0)
            ag = np.mean(np.array(wf_g), axis=0)
            v2_unw_m[sp].append(float(np.median(au)))
            v2_unw_lo[sp].append(float(np.percentile(au, 16)))
            v2_unw_hi[sp].append(float(np.percentile(au, 84)))
            v2_mul_m[sp].append(float(np.median(am)))
            v2_grp_m[sp].append(float(np.median(ag)))

        ax.set_xlim(0.22, 1.00)
        ax.set_ylim(-0.225, 0.028)
        style_aps_ax(ax, square=True, panel_tag=rf"{tags6[idx_e]} ${el/1000.0:.1f}\;A\,\mathrm{{GeV}}$", tag_xy=(0.06, 0.13))
        if idx_e // 3 == 1:
            ax.set_xlabel(r"$u_{t0} = (p_T/m)/u_{\mathrm{proj}}$")
        if idx_e % 3 == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0| < 0.4$)")

    save_fig(fig2, "fopi_unweighted_v2_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # FIGURE 3: 2x2 Square-Panel EoS + Effective Mass + FOPI Excitation
    # ------------------------------------------------------------------
    med_unw = np.median(ch_unw, axis=0, keepdims=True)
    med_grp = np.median(ch_grp, axis=0, keepdims=True)
    med_mul = np.median(ch_mult, axis=0, keepdims=True)
    _, p_med_u, _, _, _, _ = eval_snm_and_pnm_cs2(surr, med_unw, u_g, sp_spl)
    _, p_med_g, _, _, _, _ = eval_snm_and_pnm_cs2(surr, med_grp, u_g, sp_spl)
    _, p_med_m, _, _, _, _ = eval_snm_and_pnm_cs2(surr, med_mul, u_g, sp_spl)

    fig3, axes3 = plt.subplots(2, 2, figsize=(9.4, 9.2))
    fig3.subplots_adjust(left=0.105, right=0.980, top=0.975, bottom=0.080, wspace=0.25, hspace=0.22)

    # (a) Symmetric nuclear matter pressure P_SNM(n_B/n_0)
    ax = axes3[0, 0]
    mu = u_g >= 1.0
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0],
                    color="0.84", alpha=0.80, label="Danielewicz (2002)")
    ax.fill_between(u_g[mu], np.percentile(p_unw[:, mu], 16, axis=0), np.percentile(p_unw[:, mu], 84, axis=0),
                    color="#3b82f6", alpha=0.26)
    ax.fill_between(u_g[mu], np.percentile(p_mul[:, mu], 16, axis=0), np.percentile(p_mul[:, mu], 84, axis=0),
                    color="#dc2626", alpha=0.18)
    ax.plot(u_g[mu], p_med_u[0, mu], color="#1e40af", ls="-", lw=2.15,
            label=rf"Unweighted ($K_0={st_unw['K0_mev']['median']:.0f}\;\mathrm{{MeV}}$)")
    ax.plot(u_g[mu], p_med_g[0, mu], color="#7c3aed", ls="-.", lw=1.85,
            label=rf"Group-Unw. ($K_0={st_grp['K0_mev']['median']:.0f}\;\mathrm{{MeV}}$)")
    ax.plot(u_g[mu], p_med_m[0, mu], color="#991b1b", ls="--", lw=1.95,
            label=rf"Mult.-Weighted ($K_0={st_mul['K0_mev']['median']:.0f}\;\mathrm{{MeV}}$)")
    ax.set_xlim(1.0, 3.0)
    ax.set_ylim(0.0, 62.0)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$P_{\mathrm{SNM}}$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left", fontsize=7.9)
    style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.13))

    # (b) Effective mass m*(n_B, p_F)/m_N & symmetry energy E_sym(n_B) inset
    ax = axes3[0, 1]
    u_ms = np.linspace(0.10, 3.00, 40)
    ms_u_mat = eval_mstar_curve(sub_unw[:160], u_ms, surr)
    ms_u_med = eval_mstar_curve(med_unw, u_ms, surr)[0]
    ms_g_med = eval_mstar_curve(med_grp, u_ms, surr)[0]
    ms_m_med = eval_mstar_curve(med_mul, u_ms, surr)[0]
    ax.fill_between(u_ms, np.percentile(ms_u_mat, 16, axis=0), np.percentile(ms_u_mat, 84, axis=0),
                    color="#3b82f6", alpha=0.25)
    ax.plot(u_ms, ms_u_med, color="#1e40af", ls="-",  lw=2.15,
            label=rf"Unweighted ($\kappa_{{\mathrm{{md}}}}={st_unw['kappa_md']['median']:.2f}$)")
    ax.plot(u_ms, ms_g_med, color="#7c3aed", ls="-.", lw=1.85,
            label=rf"Group-Unw. ($\kappa_{{\mathrm{{md}}}}={st_grp['kappa_md']['median']:.2f}$)")
    ax.plot(u_ms, ms_m_med, color="#991b1b", ls="--", lw=1.95,
            label=rf"Mult.-Weighted ($\kappa_{{\mathrm{{md}}}}={st_mul['kappa_md']['median']:.2f}$)")
    ax.set_xlim(0.10, 3.00)
    ax.set_ylim(0.71, 1.04)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$m^*(n_B, p_F) / m_N$")
    ax.legend(frameon=False, loc="lower left", fontsize=7.7)
    style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.06, 0.90))

    ins = ax.inset_axes([0.48, 0.54, 0.47, 0.39])
    u_es = np.linspace(0.40, 2.60, 45)
    es_u, _ = surr.eval_esym_batch(sub_unw, u_es)
    es_m, _ = surr.eval_esym_batch(sub_mul, u_es)
    ins.fill_between(u_es, np.percentile(es_u, 16, axis=0), np.percentile(es_u, 84, axis=0), color="#3b82f6", alpha=0.25)
    ins.plot(u_es, np.median(es_u, axis=0), color="#1e40af", ls="-",  lw=1.7)
    ins.plot(u_es, np.median(es_m, axis=0), color="#991b1b", ls="--", lw=1.5)
    ins.set_xlim(0.40, 2.60)
    ins.set_ylim(14.0, 72.0)
    ins.set_title(r"$E_{\mathrm{sym}}(n_B)$ [MeV]", fontsize=7.6, pad=2.0)
    ins.set_xlabel(r"$n_B/n_0$", fontsize=7.3, labelpad=1.2)
    style_aps_ax(ins, square=False)
    ins.tick_params(labelsize=6.8)

    # (c) FOPI Directed-Flow Slope dv_1/dy_0|_{y_0=0} vs E_lab
    ax = axes3[1, 0]
    for sp, lbl_s, col, mk in sp_v1:
        js = [next(j for j, t in enumerate(targets)
                   if t["elab"] == el and t["obs_kind"] == "v1_slope" and t["sp"] == sp) for el in ENERGIES_6]
        yerr = [math.sqrt(targets[j]["err"] ** 2 + targets[j]["sys"] ** 2) for j in js]
        ax.errorbar(ex_e, [targets[j]["exp"] for j in js], yerr=yerr, fmt=mk, ms=4.8,
                    color=col, mfc="white", mew=1.25, capsize=1.9, lw=1.0, label=lbl_s, zorder=6)
        vu1 = np.array([gp_map[j].predict(sub_unw[:240])[0] for j in js])
        vm1 = np.array([gp_map[j].predict(sub_mul[:240])[0] for j in js])
        vg1 = np.array([gp_map[j].predict(sub_grp[:240])[0] for j in js])
        ax.fill_between(ex_e, np.percentile(vu1, 16, axis=1), np.percentile(vu1, 84, axis=1),
                        color=col, alpha=0.17, lw=0.0)
        ax.plot(ex_e, np.median(vu1, axis=1), color=col, ls="-",  lw=2.0)
        ax.plot(ex_e, np.median(vm1, axis=1), color=col, ls="--", lw=1.55, alpha=0.90)
        ax.plot(ex_e, np.median(vg1, axis=1), color=col, ls=":",  lw=1.45, alpha=0.88)

    ax.set_xlim(0.32, 1.58)
    ax.set_ylim(0.18, 1.85)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]")
    ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    hc3 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.2, ls="none", ms=4.7, label=lb) for _, lb, c, m in sp_v1]
    hc3 += [
        Line2D([0], [0], color="#111111", ls="-",  lw=1.9, label="Unw."),
        Line2D([0], [0], color="#111111", ls="--", lw=1.5, label="Mult."),
    ]
    ax.legend(handles=hc3, frameon=False, ncol=2, loc="upper right", fontsize=7.8, columnspacing=0.9)
    style_aps_ax(ax, square=True, panel_tag="(c)")

    # (d) FOPI Midrapidity Elliptic Squeeze-Out <v_2> vs E_lab
    ax = axes3[1, 1]
    ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
    for sp, lbl_s, col, mk in sp_v2:
        ax.errorbar(ex_e, v2_exp_m[sp], yerr=v2_exp_e[sp], fmt=mk, ms=4.8,
                    color=col, mfc="white", mew=1.25, capsize=1.9, lw=1.0, label=lbl_s, zorder=6)
        ax.fill_between(ex_e, v2_unw_lo[sp], v2_unw_hi[sp], color=col, alpha=0.18, lw=0.0)
        ax.plot(ex_e, v2_unw_m[sp], color=col, ls="-",  lw=2.0)
        ax.plot(ex_e, v2_mul_m[sp], color=col, ls="--", lw=1.55, alpha=0.90)
        ax.plot(ex_e, v2_grp_m[sp], color=col, ls=":",  lw=1.45, alpha=0.88)

    ax.set_xlim(0.32, 1.58)
    ax.set_ylim(-0.145, 0.012)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]")
    ax.set_ylabel(r"$\langle v_2 \rangle$ ($|y_0|<0.4,\;0.45\leq u_{t0}\leq 0.85$)")
    hd3 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.2, ls="none", ms=4.7, label=lb) for _, lb, c, m in sp_v2]
    hd3 += [
        Line2D([0], [0], color="#111111", ls="-",  lw=1.9, label="Unw."),
        Line2D([0], [0], color="#111111", ls="--", lw=1.5, label="Mult."),
        Line2D([0], [0], color="#111111", ls=":",  lw=1.45, label="Grp.-Unw."),
    ]
    ax.legend(handles=hd3, frameon=False, ncol=2, loc="lower right", fontsize=7.8, columnspacing=0.9)
    style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.06, 0.13))

    save_fig(fig3, "fopi_unweighted_eos_and_flow.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig3)


if __name__ == "__main__":
    main()
