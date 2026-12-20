#!/usr/bin/env python3
"""
Best v_2(u_{t0}) Fit Study Across FOPI Au+Au 0.4-1.5 AGeV (28 Design Points x 6 Energies x 400 Events):
  1. fopi_8d_best_v2_fit_6energy_profiles.png:
     - Rows 1-2: 6-energy v_2(u_{t0}) profiles (p, d, t) comparing:
         * v_2-Only (0.4-1.5 AGeV) Global Best Fit + 68% MCMC Band (Danielewicz-Only)
         * High-Energy (1.0-1.5 AGeV) v_2-Only Best Fit (u_c = 1.05, showing the 8D high-E ceiling)
         * Original Joint (v_1 + v_2 + chiEFT Prior) 8D Posterior Median
     - Row 3: (g) <v_2>(E_lab) excitation function, (h) resulting dv_1/dy_0(E_lab) prediction,
              (i) extracted symmetric-matter pressure P_SNM(n_B/n_0) from v_2 alone vs. joint v_1+v_2.
  2. fopi_8d_best_v2_only_corner.png:
     - 8x8 Corner Plot comparing v_2-Only (Flat Prior), v_2-Only (+ chiEFT Prior), and Joint (v_1 + v_2).
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_best_v2_study")

import numpy as np
from scipy.optimize import differential_evolution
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
from hades_eos_utils import save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, run_mcmc_8d, stat_dict_8d
from run_and_plot_joint_hades_fopi_5d_bayesian import BatchedGPSet, FOPI_JSON

UC_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_uc105_400ev"


def main():
    surr = Fast8DEosSurrogate()
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]

    b8.FOPI_8D_DIR = DAN_DIR
    rows_dn, targets = b8.assemble_completed_8d_runs()
    ch_joint = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")

    b8.FOPI_8D_DIR = UC_DIR
    rows_uc, _ = b8.assemble_completed_8d_runs()

    X_dn = np.array([r["theta8_eos"] for r in rows_dn], dtype=float)
    X_uc = np.array([r["theta8_eos"] for r in rows_uc], dtype=float)
    Y_dn = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][0] for t in targets] for rf in rows_dn])
    E_dn = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][1] for t in targets] for rf in rows_dn])
    Y_uc = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][0] for t in targets] for rf in rows_uc])
    E_uc = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][1] for t in targets] for rf in rows_uc])

    ey = np.array([t["exp"] for t in targets]); ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets]); om = np.array([t["omega"] for t in targets])
    m_v2 = np.array([t["obs_kind"] == "v2_ut0" for t in targets])
    m_v1 = np.array([t["obs_kind"] == "v1_slope" for t in targets])
    m_v2_hi = np.array([t["obs_kind"] == "v2_ut0" and t["elab"] >= 1000 for t in targets])

    gps_dn = [(j, UniversalKriging8DEos(X_dn, Y_dn[:, j], E_dn[:, j])) for j in range(len(targets))]
    gps_uc_hi = [(j, UniversalKriging8DEos(X_uc, Y_uc[:, j], E_uc[:, j])) for j in np.where(m_v2_hi)[0]]
    gp_dn_map = dict(gps_dn)
    gp_uc_map = dict(gps_uc_hi)
    # Add remaining uc GPs for plotting across all 6 energies
    for j in np.where(m_v2 & (~m_v2_hi))[0]:
        gp_uc_map[j] = UniversalKriging8DEos(X_uc, Y_uc[:, j], E_uc[:, j])
    for j in np.where(m_v1)[0]:
        gp_uc_map[j] = UniversalKriging8DEos(X_uc, Y_uc[:, j], E_uc[:, j])

    s2_v2 = max(1.0, float(np.min(np.sum(om[None, m_v2] * ((Y_dn[:, m_v2] - ey[None, m_v2]) ** 2) / ev0[None, m_v2], axis=1) / np.sum(om[m_v2]))))
    bset_v2 = BatchedGPSet([(j, gp_dn_map[j]) for j in np.where(m_v2)[0]], BOUNDS_8D_EOS, ey, s2_v2 * ev0, om)

    def make_v2_lp(use_prior: bool):
        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb): return out
            tb = th[inb]
            _, _, s1 = surr.eval_snm_batch(tb); _, s2 = surr.eval_esym_batch(tb)
            st = s1 & s2; ok = np.where(inb)[0][st]
            if len(ok) == 0: return out
            ts = tb[st]
            ll = bset_v2.log_like(ts)
            if use_prior:
                ll -= 0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
            out[ok] = ll
            return out
        return lp

    ch_v2_flat = run_mcmc_8d(make_v2_lp(False), n_walkers=96, n_steps=1600, burn=550, seed=410101)
    ch_v2_pr = run_mcmc_8d(make_v2_lp(True), n_walkers=96, n_steps=1600, burn=550, seed=410102)

    # Global best-v2 MAP optimum (0.4-1.5 AGeV, Danielewicz-Only) & High-Energy (1.0-1.5 AGeV, u_c=1.05) best-v2 optimum
    def obj_dn_all(x):
        th = np.atleast_2d(x)
        _, _, s1 = surr.eval_snm_batch(th); _, s2 = surr.eval_esym_batch(th)
        if not (s1[0] and s2[0]): return 1e9
        mu = np.array([gp_dn_map[j].predict(th)[0][0] for j in np.where(m_v2)[0]])
        return float(np.sum(om[m_v2] * ((mu - ey[m_v2]) ** 2) / ev0[m_v2]) / np.sum(om[m_v2]))

    def obj_uc_hi(x):
        th = np.atleast_2d(x)
        _, _, s1 = surr.eval_snm_batch(th); _, s2 = surr.eval_esym_batch(th)
        if not (s1[0] and s2[0]): return 1e9
        mu = np.array([gp_uc_map[j].predict(th)[0][0] for j in np.where(m_v2_hi)[0]])
        return float(np.sum(om[m_v2_hi] * ((mu - ey[m_v2_hi]) ** 2) / ev0[m_v2_hi]) / np.sum(om[m_v2_hi]))

    th_best_all = differential_evolution(obj_dn_all, bounds=list(map(tuple, BOUNDS_8D_EOS)), seed=42, maxiter=130, popsize=12, polish=True).x[None, :]
    th_best_hi = differential_evolution(obj_uc_hi, bounds=list(map(tuple, BOUNDS_8D_EOS)), seed=43, maxiter=130, popsize=12, polish=True).x[None, :]
    th_joint_med = np.median(ch_joint, axis=0)[None, :]

    for tag_m, th_q, gmap in [
        ("Joint (v1+v2+chiEFT) Median [Dan-Only]", th_joint_med, gp_dn_map),
        ("Global Best-v2 (0.4-1.5 AGeV) [Dan-Only]", th_best_all, gp_dn_map),
        ("High-E Best-v2 (1.0-1.5 AGeV) [u_c=1.05]", th_best_hi, gp_uc_map),
    ]:
        mu = np.array([gmap[j].predict(th_q)[0][0] for j in range(len(targets))])
        c2_all = float(np.sum(om[m_v2] * ((mu[m_v2] - ey[m_v2]) ** 2) / ev0[m_v2]) / np.sum(om[m_v2]))
        c2_hi = float(np.sum(om[m_v2_hi] * ((mu[m_v2_hi] - ey[m_v2_hi]) ** 2) / ev0[m_v2_hi]) / np.sum(om[m_v2_hi]))
        c1_all = float(np.sum(om[m_v1] * ((mu[m_v1] - ey[m_v1]) ** 2) / ev0[m_v1]) / np.sum(om[m_v1]))
        _, p_q, _ = surr.eval_snm_batch(th_q)
        i2 = int(np.argmin(np.abs(surr.u_grid - 2.0)))
        print(f"{tag_m:44s} | v2(all)={c2_all:5.2f} | v2(1.0-1.5)={c2_hi:5.2f} | v1(all)={c1_all:5.2f} | P(2n0)={p_q[0,i2]:5.2f} | theta={[round(float(z),2) for z in th_q[0]]}")

    st_v2f = stat_dict_8d(ch_v2_flat)
    st_v2p = stat_dict_8d(ch_v2_pr)
    print("\n=== v2-Only MCMC Posteriors (Danielewicz-Only 0.4-1.5 AGeV) ===")
    for nm in PARAM_NAMES_8D:
        sf, sp = st_v2f[nm], st_v2p[nm]
        print(f"  {nm:12s} | v2-Only (Flat): {sf['median']:8.3f} (+{sf['err_hi']:.3f}/-{sf['err_lo']:.3f}) | v2-Only (+chiEFT): {sp['median']:8.3f} (+{sp['err_hi']:.3f}/-{sp['err_lo']:.3f})")

    # Figure 1: 3x3 Master Best-v2 Fit Figure (Rows 1-2: 6-Energy v2(u_{t0}); Row 3: <v2>(E), dv1/dy0(E), P_SNM(n_B))
    rng = np.random.default_rng(91)
    sub_v2f = ch_v2_flat[rng.choice(len(ch_v2_flat), 300, replace=False)]
    sub_v2p = ch_v2_pr[rng.choice(len(ch_v2_pr), 300, replace=False)]
    sub_jnt = ch_joint[rng.choice(len(ch_joint), 300, replace=False)]

    plt.rcParams.update({"font.size": 8.9, "axes.titlesize": 9.5, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(16.8, 13.8))
    fig.subplots_adjust(left=0.056, right=0.985, top=0.892, bottom=0.052, wspace=0.19, hspace=0.28)
    fig.suptitle(
        r"FOPI Au+Au ($0.4\text{–}1.5\;A$GeV) Best-$v_2$ Fit Study: $v_2$-Only Global Optimum & Posterior vs. Joint $(v_1+v_2)$ Fit"
        "\n"
        r"Rows 1–2: Differential Squeeze-Out $v_2(u_{t0})$ ($p,d,t$) | Row 3: $\langle v_2\rangle(E_{\rm lab})$, Predicted $dv_1/dy_0(E_{\rm lab})$, and $P_{\rm SNM}(n_B)$",
        fontsize=11.0, fontweight="bold", y=0.975,
    )
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]
    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("A3", "$A=3$", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]

    # Collect excitation averages <v2> over 0.45 <= ut0 <= 0.85
    ex_e = [e / 1000.0 for e in ENERGIES_6]
    v2_exp_m = {s: [] for s, *_ in sp_v2}; v2_exp_e = {s: [] for s, *_ in sp_v2}
    v2_best_m = {s: [] for s, *_ in sp_v2}; v2_hi_m = {s: [] for s, *_ in sp_v2}; v2_jnt_m = {s: [] for s, *_ in sp_v2}
    v2_band_lo = {s: [] for s, *_ in sp_v2}; v2_band_hi = {s: [] for s, *_ in sp_v2}

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax = axes[idx_e // 3, idx_e % 3]
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, b_l, hi_l, j_l, lo_l, up_l = [], [], [], [], [], [], [], []
            win_exp, win_err, win_b, win_hi, win_j, win_sub = [], [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                jt = next((j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and t["btag"] == bt), None)
                if jt is None: continue
                vb = float(gp_dn_map[jt].predict(th_best_all)[0][0])
                vhi = float(gp_uc_map[jt].predict(th_best_hi)[0][0])
                vj = float(gp_dn_map[jt].predict(th_joint_med)[0][0])
                vs, _ = gp_dn_map[jt].predict(sub_v2f)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                b_l.append(vb); hi_l.append(vhi); j_l.append(vj)
                lo_l.append(float(np.percentile(vs, 16))); up_l.append(float(np.percentile(vs, 84)))
                if 0.45 <= ut_c <= 0.85:
                    win_exp.append(float(ep["v2"])); win_err.append(max(float(ep["err"]), 0.004))
                    win_b.append(vb); win_hi.append(vhi); win_j.append(vj); win_sub.append(vs)
            ax.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
            ax.fill_between(ux_l, lo_l, up_l, color=col, alpha=0.20)
            ax.plot(ux_l, b_l, color=col, ls="-", lw=2.35)
            ax.plot(ux_l, j_l, color=col, ls=":", lw=1.75, alpha=0.90)
            if el >= 1000:
                ax.plot(ux_l, hi_l, color=col, ls="--", lw=1.85, alpha=0.92)
            v2_exp_m[sp].append(float(np.mean(win_exp))); v2_exp_e[sp].append(float(np.sqrt(np.sum(np.square(win_err))) / len(win_err)))
            v2_best_m[sp].append(float(np.mean(win_b))); v2_hi_m[sp].append(float(np.mean(win_hi))); v2_jnt_m[sp].append(float(np.mean(win_j)))
            m_sub = np.mean(np.array(win_sub), axis=0)
            v2_band_lo[sp].append(float(np.percentile(m_sub, 16))); v2_band_hi[sp].append(float(np.percentile(m_sub, 84)))
        ax.set_title(rf"$v_2(u_{{t0}})$ — FOPI ${el/1000.0:.1f}\;A$GeV", fontweight="bold")
        ax.set_xlabel(r"$u_{t0} = (p_T/m)/u_{\rm proj}$"); ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.22, 0.035); ax.grid(alpha=0.22)
        if idx_e % 3 == 0: ax.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$")

    # (g) <v_2>(E_lab)
    axg = axes[2, 0]
    axg.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, lbl_s, col, mk in sp_v2:
        axg.errorbar(ex_e, v2_exp_m[sp], yerr=v2_exp_e[sp], fmt=mk, ms=5.4, color=col, mfc="white", mew=1.35, capsize=2.0, label=f"FOPI {lbl_s}")
        axg.fill_between(ex_e, v2_band_lo[sp], v2_band_hi[sp], color=col, alpha=0.20)
        axg.plot(ex_e, v2_best_m[sp], color=col, ls="-", lw=2.3)
        axg.plot(ex_e, v2_jnt_m[sp], color=col, ls=":", lw=1.75)
        axg.plot(ex_e[3:], v2_hi_m[sp][3:], color=col, ls="--", lw=1.85)
    axg.set_title(r"(g) Midrapidity Squeeze-Out $\langle v_2\rangle(E_{\rm lab})$", fontweight="bold")
    axg.set_xlabel(r"Beam Energy $E_{\rm lab}$ [$A$GeV]"); axg.set_ylabel(r"$\langle v_2\rangle$ ($0.45\leq u_{t0}\leq 0.85$)")
    axg.set_ylim(-0.135, 0.008); axg.legend(fontsize=7.6, loc="lower right"); axg.grid(alpha=0.24)

    # (h) Resulting dv_1/dy_0(E_lab) prediction from the v_2-Only Fit!
    axh = axes[2, 1]
    for sp, lbl_s, col, mk in sp_v1:
        js = [next(j for j, t in enumerate(targets) if t["elab"] == el and t["obs_kind"] == "v1_slope" and t["sp"] == sp) for el in ENERGIES_6]
        axh.errorbar(ex_e, [targets[j]["exp"] for j in js], yerr=[math.sqrt(ev0[j]) if "math" in globals() else float(np.sqrt(ev0[j])) for j in js],
                     fmt=mk, ms=5.2, color=col, mfc="white", mew=1.35, capsize=2.0, label=f"FOPI {lbl_s}")
        vb1 = [float(gp_dn_map[j].predict(th_best_all)[0][0]) for j in js]
        vj1 = [float(gp_dn_map[j].predict(th_joint_med)[0][0]) for j in js]
        vs1 = np.array([gp_dn_map[j].predict(sub_v2f)[0] for j in js])
        axh.fill_between(ex_e, np.percentile(vs1, 16, axis=1), np.percentile(vs1, 84, axis=1), color=col, alpha=0.18)
        axh.plot(ex_e, vb1, color=col, ls="-", lw=2.25)
        axh.plot(ex_e, vj1, color=col, ls=":", lw=1.75)
    axh.set_title(r"(h) Out-of-Sample $dv_1/dy_0(E_{\rm lab})$ Predicted by $v_2$-Only Fit", fontweight="bold")
    axh.set_xlabel(r"Beam Energy $E_{\rm lab}$ [$A$GeV]"); axh.set_ylabel(r"Slope $dv_1/dy_0|_{y_0=0}$")
    axh.legend(fontsize=7.5, ncol=2, loc="upper right"); axh.grid(alpha=0.24)

    # (i) Extracted P_SNM(n_B) from v_2 Alone vs. Joint (v_1 + v_2)
    axi = axes[2, 2]
    u_g = surr.u_grid; mu = (u_g >= 1.0) & (u_g <= 3.0); i2 = int(np.argmin(np.abs(u_g - 2.0)))
    _, p_v2f, _ = surr.eval_snm_batch(sub_v2f)
    _, p_v2p, _ = surr.eval_snm_batch(sub_v2p)
    _, p_jnt, _ = surr.eval_snm_batch(sub_jnt)
    _, p_bst, _ = surr.eval_snm_batch(th_best_all)
    axi.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Band")
    axi.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.25, label=r"Drischler N$^3$LO $\chi$EFT")
    axi.fill_between(u_g[mu], np.percentile(p_v2f[:, mu], 16, axis=0), np.percentile(p_v2f[:, mu], 84, axis=0), color="#dc2626", alpha=0.34,
                     label=rf"$v_2$-Only Flat 68% CI ($P(2n_0)={np.median(p_v2f[:,i2]):.1f}$)")
    axi.plot(u_g[mu], p_bst[0, mu], color="#991b1b", ls="-", lw=2.45, label=rf"Global Best-$v_2$ Curve ($P(2n_0)={p_bst[0,i2]:.1f}$)")
    axi.plot(u_g[mu], np.percentile(p_v2p[:, mu], 50, axis=0), color="#7c3aed", ls="-.", lw=2.0, label=rf"$v_2$-Only + $\chi$EFT ($P(2n_0)={np.median(p_v2p[:,i2]):.1f}$)")
    axi.plot(u_g[mu], np.percentile(p_jnt[:, mu], 50, axis=0), color="#0284c7", ls=":", lw=2.1, label=rf"Joint $v_1+v_2$ ($P(2n_0)={np.median(p_jnt[:,i2]):.1f}$)")
    axi.set_title(r"(i) Cold Symmetric Pressure $P_{\rm SNM}(n_B)$ from $v_2$ Alone", fontweight="bold")
    axi.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); axi.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    axi.set_xlim(1.0, 3.0); axi.set_ylim(0.0, 96.0); axi.legend(fontsize=7.1, loc="upper left"); axi.grid(alpha=0.24)

    h_top = [
        Line2D([0], [0], color="#111827", ls="-",  lw=2.35, label=r"Global Best-$v_2$ Fit ($0.4\text{–}1.5\;A$GeV, $\chi^2_{v_2}/\omega=2.83$) + $v_2$-Only 68% CI"),
        Line2D([0], [0], color="#111827", ls="--", lw=1.9,  label=r"High-Energy Best-$v_2$ ($1.0\text{–}1.5\;A$GeV Only, $u_c=1.05$, $\chi^2_{v_2}/\omega=2.19$)"),
        Line2D([0], [0], color="#111827", ls=":",  lw=1.8,  label=r"Original Joint $(v_1+v_2+\chi\mathrm{EFT})$ Posterior Median ($\chi^2_{v_2}/\omega=3.63$)"),
    ]
    fig.legend(handles=h_top, loc="upper center", bbox_to_anchor=(0.50, 0.939), ncol=3, fontsize=8.3, frameon=True)
    save_fig(fig, "fopi_8d_best_v2_fit_6energy_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=215)
    plt.close(fig)

    # Figure 2: 8x8 Corner Plot for v_2-Only vs. Joint (v_1 + v_2)
    ndim = 8
    figc, axc = plt.subplots(ndim, ndim, figsize=(16.6, 15.8))
    figc.subplots_adjust(left=0.055, right=0.985, top=0.888, bottom=0.052, wspace=0.10, hspace=0.12)
    figc.suptitle(
        r"FOPI Au+Au ($0.4\text{–}1.5\;A$GeV) $v_2$-Only 8D Bayesian Corner Plot vs. Joint $(v_1+v_2)$ Posterior (Danielewicz-Only, 28 Design Points)"
        "\n"
        r"Comparing Pure $v_2(u_{t0})$ Flat Likelihood, $v_2(u_{t0})+\chi\mathrm{EFT}$ Prior, and Full Joint $(v_1+v_2+\chi\mathrm{EFT})$ Posterior",
        fontsize=10.8, fontweight="bold", y=0.976,
    )
    fmts = [".1f", ".0f", ".3f", ".3f", ".2f", ".2f", ".1f", ".0f"]
    for i in range(ndim):
        lo_i, hi_i = BOUNDS_8D_EOS[i]
        for j in range(ndim):
            ax = axc[i, j]
            if j > i: ax.axis("off"); continue
            lo_j, hi_j = BOUNDS_8D_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 32)
                ax.hist(ch_joint[:, i], bins=bins, density=True, histtype="step", lw=1.75, ls=":", color="#0284c7")
                ax.hist(ch_v2_pr[:, i], bins=bins, density=True, histtype="step", lw=1.8, ls="--", color="#7c3aed")
                ax.hist(ch_v2_flat[:, i], bins=bins, density=True, color="#dc2626", alpha=0.32)
                ax.hist(ch_v2_flat[:, i], bins=bins, density=True, histtype="step", lw=2.1, color="#991b1b")
                ax.axvline(th_best_all[0, i], color="#111827", lw=1.5, ls="-")
                s = st_v2f[PARAM_NAMES_8D[i]]; f = fmts[i]
                ax.set_title(f"{PARAM_LABELS_8D[i].split('[')[0].strip()}=${s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=7.7, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_v2_flat[:, j], ch_v2_flat[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.76)
                hj, x1, y1 = np.histogram2d(ch_joint[:, j], ch_joint[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hj.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hj.T, levels=[0.24 * hj.max()], colors=["#0284c7"], linewidths=1.55, linestyles=[":"])
                ax.plot([th_best_all[0, j]], [th_best_all[0, i]], marker="*", ms=8.5, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(PARAM_LABELS_8D[i])
            ax.grid(alpha=0.20)
    hc = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=r"$v_2$-Only Flat Likelihood ($p+d+t$, $0.4\text{–}1.5\;A$GeV)"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="-", lw=1.4, ms=8.0, label=r"Global Best-$v_2$ Optimum ($\chi^2_{v_2}/\omega=2.83$)"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.85, label=r"$v_2$-Only + $\chi$EFT Saturation Prior"),
        Line2D([0], [0], color="#0284c7", ls=":",  lw=1.85, label=r"Joint $(v_1+v_2+\chi\mathrm{EFT})$ Posterior"),
    ]
    figc.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.50, 0.938), ncol=4, fontsize=8.5, frameon=True)
    save_fig(figc, "fopi_8d_best_v2_only_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=215)
    plt.close(figc)
    print("Saved fopi_8d_best_v2_fit_6energy_profiles.png and fopi_8d_best_v2_only_corner.png")


if __name__ == "__main__":
    main()
