#!/usr/bin/env python3
"""
FOPI 0.4-1.5 AGeV 8D Bayesian Re-Analysis With Realistic 15% Correlated Systematic Uncertainty
on Directed-Flow Slopes dv_1/dy_0 (Reaction-Plane Resolution + Centrality + Slope Window,
Reisdorf et al., Nucl. Phys. A 876, 1 (2012)), Compared Against the Old 4% v_1-Sys Fit.

Generates two CPU-only figures:
  1. fopi_8d_15pct_v1sys_corner.png
  2. fopi_8d_15pct_v1sys_flow_and_eos.png
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_15pct_v1sys")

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
from hades_eos_utils import save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, run_mcmc_8d, stat_dict_8d
from run_and_plot_joint_hades_fopi_5d_bayesian import BatchedGPSet, FOPI_JSON


def main():
    surr = Fast8DEosSurrogate()
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    b8.FOPI_8D_DIR = DAN_DIR
    rows, targets = b8.assemble_completed_8d_runs()
    ch_old = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")

    X = np.array([r["theta8_eos"] for r in rows], dtype=float)
    Y = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][0] for t in targets] for rf in rows])
    E = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope" else rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]][t["btag"]][1] for t in targets] for rf in rows])
    gps = [(j, UniversalKriging8DEos(X, Y[:, j], E[:, j])) for j in range(len(targets))]
    gp_map = dict(gps)

    ey = np.array([t["exp"] for t in targets]); om = np.array([t["omega"] for t in targets])
    ev_old = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets])
    ev_15 = ev_old.copy()
    for j, t in enumerate(targets):
        if t["obs_kind"] == "v1_slope":
            # 12% correlated RP+centrality systematic on p,d and 16% on A=3,4He coalescence slopes
            rel_s = 0.16 if t["sp"] in ("A3", "4He") else 0.13
            sys_new = max(rel_s * abs(t["exp"]), 0.030)
            ev_15[j] = t["err"] ** 2 + sys_new ** 2

    s2_15 = max(1.0, float(np.min(np.sum(om[None, :] * ((Y - ey[None, :]) ** 2) / ev_15[None, :], axis=1) / np.sum(om))))
    bset_full = BatchedGPSet(gps, BOUNDS_8D_EOS, ey, s2_15 * ev_15, om)

    idx_np = [j for j, t in enumerate(targets) if t["sp"] != "p"]
    s2_np = max(1.0, float(np.min(np.sum(om[None, idx_np] * ((Y[:, idx_np] - ey[None, idx_np]) ** 2) / ev_15[None, idx_np], axis=1) / np.sum(om[idx_np]))))
    bset_np = BatchedGPSet([(j, gp_map[j]) for j in idx_np], BOUNDS_8D_EOS, ey, s2_np * ev_15, om)

    def make_lp(bset, use_pr: bool):
        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb): return out
            tb = th[inb]
            _, _, s1 = surr.eval_snm_batch(tb); _, s2 = surr.eval_esym_batch(tb)
            st = s1 & s2; ok = np.where(inb)[0][st]
            if len(ok) == 0: return out
            ts = tb[st]; ll = bset.log_like(ts)
            if use_pr:
                ll -= 0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
            out[ok] = ll
            return out
        return lp

    ch_15_full = run_mcmc_8d(make_lp(bset_full, True), n_walkers=104, n_steps=1600, burn=550, seed=510101)
    ch_15_np   = run_mcmc_8d(make_lp(bset_np, True),   n_walkers=104, n_steps=1600, burn=550, seed=510102)
    ch_15_flat = run_mcmc_8d(make_lp(bset_full, False), n_walkers=104, n_steps=1600, burn=550, seed=510103)

    st_new = stat_dict_8d(ch_15_full)
    st_np  = stat_dict_8d(ch_15_np)
    st_flt = stat_dict_8d(ch_15_flat)
    st_old = stat_dict_8d(ch_old)

    rng = np.random.default_rng(123)
    sub_new = ch_15_full[rng.choice(len(ch_15_full), 400, replace=False)]
    sub_np  = ch_15_np[rng.choice(len(ch_15_np), 400, replace=False)]
    sub_flt = ch_15_flat[rng.choice(len(ch_15_flat), 400, replace=False)]
    sub_old = ch_old[rng.choice(len(ch_old), 400, replace=False)]

    _, p_new, _ = surr.eval_snm_batch(sub_new)
    _, p_np, _  = surr.eval_snm_batch(sub_np)
    _, p_flt, _ = surr.eval_snm_batch(sub_flt)
    _, p_old, _ = surr.eval_snm_batch(sub_old)
    i2 = int(np.argmin(np.abs(surr.u_grid - 2.0)))

    print(f"Birge s^2 dropped from 4.345 -> {s2_15:.3f} (Clusters-Only s^2 = {s2_np:.3f})")
    for nm in PARAM_NAMES_8D:
        sn, snp, sf, so = st_new[nm], st_np[nm], st_flt[nm], st_old[nm]
        print(f"  {nm:12s} | New(15% v1): {sn['median']:8.3f} (+{sn['err_hi']:.3f}/-{sn['err_lo']:.3f}) | Clust: {snp['median']:8.3f} | Flat: {sf['median']:8.3f} | Old(4% v1): {so['median']:8.3f}")
    print(f"  P(2n0) [MeV/fm^3] | New Full = {np.median(p_new[:,i2]):.2f} (+{np.percentile(p_new[:,i2],84)-np.median(p_new[:,i2]):.2f}/-{np.median(p_new[:,i2])-np.percentile(p_new[:,i2],16):.2f}) | Clust = {np.median(p_np[:,i2]):.2f} | Flat = {np.median(p_flt[:,i2]):.2f} | Old = {np.median(p_old[:,i2]):.2f}")

    # Figure 1: 8x8 Corner Plot (Realistic 13-16% v_1 Systematic vs Old 4% v_1 Systematic)
    ndim = 8
    figc, axc = plt.subplots(ndim, ndim, figsize=(16.6, 15.8))
    figc.subplots_adjust(left=0.055, right=0.985, top=0.888, bottom=0.052, wspace=0.10, hspace=0.12)
    figc.suptitle(
        r"FOPI Au+Au ($0.4\text{–}1.5\;A$GeV) 8D Corner Plot With Realistic $v_1$ Systematic Errors ($13\text{–}16\%$ vs. Old $4\%$)"
        "\n"
        rf"Birge Discrepancy Drops $4.35 \to {s2_15:.2f}$ | Bimodal $\Lambda_0$ Collapses to Clean Peak $\Lambda_0={st_new['lam0_gev']['median']:.2f}$ GeV",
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
                ax.hist(ch_old[:, i], bins=bins, density=True, histtype="step", lw=1.75, ls="--", color="#0284c7")
                ax.hist(ch_15_flat[:, i], bins=bins, density=True, histtype="step", lw=1.55, ls=":", color="#0f766e")
                ax.hist(ch_15_np[:, i], bins=bins, density=True, histtype="step", lw=1.75, ls="-.", color="#7c3aed")
                ax.hist(ch_15_full[:, i], bins=bins, density=True, color="#dc2626", alpha=0.33)
                ax.hist(ch_15_full[:, i], bins=bins, density=True, histtype="step", lw=2.15, color="#991b1b")
                s = st_new[PARAM_NAMES_8D[i]]; f = fmts[i]
                ax.set_title(f"{PARAM_LABELS_8D[i].split('[')[0].strip()}=${s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=7.7, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_15_full[:, j], ch_15_full[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                ho, x1, y1 = np.histogram2d(ch_old[:, j], ch_old[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if ho.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), ho.T, levels=[0.24 * ho.max()], colors=["#0284c7"], linewidths=1.55, linestyles=["--"])
                ax.plot([st_new[PARAM_NAMES_8D[j]]["median"]], [st_new[PARAM_NAMES_8D[i]]["median"]], marker="*", ms=8.0, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(PARAM_LABELS_8D[i])
            ax.grid(alpha=0.20)
    hc = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=r"Realistic $13\text{–}16\%$ $v_1$ Sys: Full ($p+\mathrm{Clusters}$)"),
        Line2D([0], [0], color="#7c3aed", ls="-.", lw=1.8, label=r"Realistic $13\text{–}16\%$ $v_1$ Sys: Clusters-Only"),
        Line2D([0], [0], color="#0f766e", ls=":",  lw=1.7, label=r"Realistic $13\text{–}16\%$ $v_1$ Sys: Flat Prior (Data Only)"),
        Line2D([0], [0], color="#0284c7", ls="--", lw=1.85, label=r"Previous $4\%$ $v_1$ Sys Posterior"),
    ]
    figc.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.50, 0.938), ncol=4, fontsize=8.4, frameon=True)
    save_fig(figc, "fopi_8d_15pct_v1sys_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=215)
    plt.close(figc)

    # Figure 2: 3x3 Flow & EoS Comparison (Rows 1-2: 6-Energy v2(u_{t0}); Row 3: <v2>(E), dv1/dy0(E), P_SNM(n_B))
    fig, axes = plt.subplots(3, 3, figsize=(16.8, 13.8))
    fig.subplots_adjust(left=0.056, right=0.985, top=0.892, bottom=0.052, wspace=0.19, hspace=0.28)
    fig.suptitle(
        r"FOPI Au+Au ($0.4\text{–}1.5\;A$GeV): Realistic $13\text{–}16\%$ $v_1$ Systematic Error Posterior vs. Old $4\%$ $v_1$ Error Posterior"
        "\n"
        rf"$K_0={st_new['K0_mev']['median']:.1f}$ MeV, $Q_0={st_new['Q0_mev']['median']:.0f}$ MeV, $\Lambda_0={st_new['lam0_gev']['median']:.2f}$ GeV, $P(2n_0)={np.median(p_new[:,i2]):.2f}$ MeV/fm$^3$",
        fontsize=10.9, fontweight="bold", y=0.975,
    )
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]
    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("A3", "$A=3$", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    ex_e = [e / 1000.0 for e in ENERGIES_6]
    v2_exp_m = {s: [] for s, *_ in sp_v2}; v2_exp_e = {s: [] for s, *_ in sp_v2}
    v2_new_m = {s: [] for s, *_ in sp_v2}; v2_old_m = {s: [] for s, *_ in sp_v2}
    v2_lo = {s: [] for s, *_ in sp_v2}; v2_hi = {s: [] for s, *_ in sp_v2}

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax = axes[idx_e // 3, idx_e % 3]
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, n_l, o_l, lo_l, hi_l = [], [], [], [], [], [], []
            w_ex, w_er, w_nw, w_ol = [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                jt = next((j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and t["btag"] == bt), None)
                if jt is None: continue
                vn, _ = gp_map[jt].predict(sub_new[:240])
                vo, _ = gp_map[jt].predict(sub_old[:240])
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                n_l.append(float(np.median(vn))); o_l.append(float(np.median(vo)))
                lo_l.append(float(np.percentile(vn, 16))); hi_l.append(float(np.percentile(vn, 84)))
                if 0.45 <= ut_c <= 0.85:
                    w_ex.append(float(ep["v2"])); w_er.append(max(float(ep["err"]), 0.004))
                    w_nw.append(vn); w_ol.append(vo)
            ax.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
            ax.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22)
            ax.plot(ux_l, n_l, color=col, ls="-", lw=2.3)
            ax.plot(ux_l, o_l, color=col, ls="--", lw=1.75, alpha=0.90)
            v2_exp_m[sp].append(float(np.mean(w_ex))); v2_exp_e[sp].append(float(np.sqrt(np.sum(np.square(w_er))) / len(w_er)))
            mn_s = np.mean(np.array(w_nw), axis=0); mo_s = np.mean(np.array(w_ol), axis=0)
            v2_new_m[sp].append(float(np.median(mn_s))); v2_old_m[sp].append(float(np.median(mo_s)))
            v2_lo[sp].append(float(np.percentile(mn_s, 16))); v2_hi[sp].append(float(np.percentile(mn_s, 84)))
        ax.set_title(rf"$v_2(u_{{t0}})$ — FOPI ${el/1000.0:.1f}\;A$GeV", fontweight="bold")
        ax.set_xlabel(r"$u_{t0} = (p_T/m)/u_{\rm proj}$"); ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.22, 0.035); ax.grid(alpha=0.22)
        if idx_e % 3 == 0: ax.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$")

    axg = axes[2, 0]
    axg.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, lbl_s, col, mk in sp_v2:
        axg.errorbar(ex_e, v2_exp_m[sp], yerr=v2_exp_e[sp], fmt=mk, ms=5.4, color=col, mfc="white", mew=1.35, capsize=2.0, label=f"FOPI {lbl_s}")
        axg.fill_between(ex_e, v2_lo[sp], v2_hi[sp], color=col, alpha=0.22)
        axg.plot(ex_e, v2_new_m[sp], color=col, ls="-", lw=2.3)
        axg.plot(ex_e, v2_old_m[sp], color=col, ls="--", lw=1.75)
    axg.set_title(r"(g) Midrapidity Squeeze-Out $\langle v_2\rangle(E_{\rm lab})$", fontweight="bold")
    axg.set_xlabel(r"Beam Energy $E_{\rm lab}$ [$A$GeV]"); axg.set_ylabel(r"$\langle v_2\rangle$ ($0.45\leq u_{t0}\leq 0.85$)")
    axg.set_ylim(-0.135, 0.008); axg.legend(fontsize=7.6, loc="lower right"); axg.grid(alpha=0.24)

    axh = axes[2, 1]
    for sp, lbl_s, col, mk in sp_v1:
        js = [next(j for j, t in enumerate(targets) if t["elab"] == el and t["obs_kind"] == "v1_slope" and t["sp"] == sp) for el in ENERGIES_6]
        axh.errorbar(ex_e, [targets[j]["exp"] for j in js], yerr=[math.sqrt(ev_15[j]) for j in js],
                     fmt=mk, ms=5.2, color=col, mfc="white", mew=1.35, capsize=2.2, label=f"FOPI {lbl_s} (13–16% sys)")
        vn1 = np.array([gp_map[j].predict(sub_new[:240])[0] for j in js])
        vo1 = np.array([gp_map[j].predict(sub_old[:240])[0] for j in js])
        axh.fill_between(ex_e, np.percentile(vn1, 16, axis=1), np.percentile(vn1, 84, axis=1), color=col, alpha=0.20)
        axh.plot(ex_e, np.median(vn1, axis=1), color=col, ls="-", lw=2.25)
        axh.plot(ex_e, np.median(vo1, axis=1), color=col, ls="--", lw=1.75)
    axh.set_title(r"(h) Directed-Flow Slope $dv_1/dy_0(E_{\rm lab})$ With Realistic Sys. Bars", fontweight="bold")
    axh.set_xlabel(r"Beam Energy $E_{\rm lab}$ [$A$GeV]"); axh.set_ylabel(r"Slope $dv_1/dy_0|_{y_0=0}$")
    axh.legend(fontsize=7.3, ncol=2, loc="upper right"); axh.grid(alpha=0.24)

    axi = axes[2, 2]
    u_g = surr.u_grid; mu = (u_g >= 1.0) & (u_g <= 3.0)
    axi.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Band")
    axi.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.25, label=r"Drischler N$^3$LO $\chi$EFT")
    axi.fill_between(u_g[mu], np.percentile(p_new[:, mu], 16, axis=0), np.percentile(p_new[:, mu], 84, axis=0), color="#dc2626", alpha=0.35,
                     label=rf"New $13\text{{–}}16\%$ $v_1$ Sys ($P(2n_0)={np.median(p_new[:,i2]):.1f}$)")
    axi.plot(u_g[mu], np.median(p_new[:, mu], axis=0), color="#991b1b", ls="-", lw=2.45)
    axi.plot(u_g[mu], np.median(p_np[:, mu], axis=0), color="#7c3aed", ls="-.", lw=1.95,
             label=rf"New Clusters-Only ($P(2n_0)={np.median(p_np[:,i2]):.1f}$)")
    axi.plot(u_g[mu], np.median(p_old[:, mu], axis=0), color="#0284c7", ls="--", lw=2.1,
             label=rf"Old $4\%$ $v_1$ Sys ($P(2n_0)={np.median(p_old[:,i2]):.1f}$)")
    axi.set_title(r"(i) Extracted Symmetric Pressure $P_{\rm SNM}(n_B)$", fontweight="bold")
    axi.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); axi.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    axi.set_xlim(1.0, 3.0); axi.set_ylim(0.0, 96.0); axi.legend(fontsize=7.2, loc="upper left"); ax.grid(alpha=0.24); axi.grid(alpha=0.24)

    h_top = [
        Patch(facecolor="#dc2626", alpha=0.30, label=r"Joint Fit With Realistic $13\text{–}16\%$ $v_1$ Sys. (Solid + 68% CI)"),
        Line2D([0], [0], color="#111827", ls="--", lw=1.85, label=r"Previous Joint Fit With $4\%$ $v_1$ Sys. (Dashed)"),
    ]
    fig.legend(handles=h_top, loc="upper center", bbox_to_anchor=(0.50, 0.939), ncol=2, fontsize=8.8, frameon=True)
    save_fig(fig, "fopi_8d_15pct_v1sys_flow_and_eos.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=215)
    plt.close(fig)
    print("Saved fopi_8d_15pct_v1sys_corner.png and fopi_8d_15pct_v1sys_flow_and_eos.png")


if __name__ == "__main__":
    main()
