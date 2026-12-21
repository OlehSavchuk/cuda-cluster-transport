#!/usr/bin/env python3
"""
Unweighted (omega_j = 1) CLUSTERS-ONLY (d, t, A=3, 4He — excluding free protons p) 8D FOPI Bayesian Analysis
on the exact event-by-event <v> (v_bar) + eth_base - 0.5*v_mf_c 168-run dataset
(output/fopi_0400_to_1500_8d_mdi_potfix/).
"""
import json, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_clustonly"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/home/olehs/.gemini/antigravity/scratch/cuda-cluster-transport")
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import (
    BOUNDS_8D_EOS, PARAM_LABELS_8D, PARAM_NAMES_8D,
    PRIOR_8D_MU, PRIOR_8D_SD, Fast8DEosSurrogate, UniversalKriging8DEos,
)
from hades_eos_utils import save_fig
from hades_yield_weight_utils import BatchedGPSet
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_extracted_8d_eos_esym_and_mdi import eval_mstar_curve
from plot_hades_5d_ksym_study import ARTIFACT_DIR
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, run_mcmc_8d

POTFIX_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_potfix"

def main():
    set_aps_rc()
    surr = Fast8DEosSurrogate()
    sp_spl = build_smooth_splines(surr)

    b8.FOPI_8D_DIR = POTFIX_DIR
    rows_f, targets = b8.assemble_completed_8d_runs()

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
    idx_cl = [j for j, t in enumerate(targets) if t["sp"] != "p"]
    idx_cl_v2 = [j for j, t in enumerate(targets) if t["sp"] != "p" and t["obs_kind"] == "v2_ut0"]

    def run_subset(idx_keep, seed, use_prior=True):
        om = np.zeros(len(targets), dtype=float)
        om[idx_keep] = 1.0
        gps_sub = [(j, gp_map[j]) for j in idx_keep if j in gp_map]
        s2_b = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om))))
        bset = BatchedGPSet(gps_sub, BOUNDS_8D_EOS, ey, s2_b * ev0, om)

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
            if use_prior:
                ll -= 0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
            out[ok] = ll
            return out

        ch = run_mcmc_8d(lp_fn, n_walkers=96, n_steps=2000, burn=600, seed=seed)
        return ch, s2_b

    print(f"Running Clusters-Only ({len(idx_cl)} pts: d,t,A3,4He) & Clusters-v2-Only ({len(idx_cl_v2)} pts) 8D MCMC...", flush=True)
    ch_cl, s2_cl = run_subset(idx_cl, 20261241, use_prior=True)
    ch_cl_v2, s2_clv2 = run_subset(idx_cl_v2, 20261242, use_prior=True)
    ch_full = np.load(POTFIX_DIR / "mcmc8d_full_unweighted_v2cmp.npy")

    np.save(POTFIX_DIR / "mcmc8d_clusters_only_unweighted.npy", ch_cl)
    np.save(POTFIX_DIR / "mcmc8d_clusters_v2_only_unweighted.npy", ch_cl_v2)

    def get_stats(ch):
        return {k: tuple(float(x) for x in np.percentile(ch[:, i], [50, 16, 84])) for i, k in enumerate(PARAM_NAMES_8D)}

    st_cl = get_stats(ch_cl); st_clv2 = get_stats(ch_cl_v2); st_fl = get_stats(ch_full)
    print(f"\nBirge s^2: Clusters-Only (v1+v2) = {s2_cl:.3f} | Clusters-Only (v2) = {s2_clv2:.3f}")
    print("=" * 94)
    print(f"{'Parameter':12s} | {'Clusters-Only (v1+v2)':24s} | {'Clusters-Only (v2)':24s} | {'Full (p+clusters)':24s}")
    print("-" * 94)
    for k in PARAM_NAMES_8D:
        def fmt(st):
            m, lo, hi = st[k]
            return f"{m:8.3f} (+{hi-m:.3f}/-{m-lo:.3f})"
        print(f"{k:12s} | {fmt(st_cl):24s} | {fmt(st_clv2):24s} | {fmt(st_fl):24s}")

    u_chk = np.array([1.5, 2.0, 2.5, 3.0])
    rng = np.random.default_rng(88)
    print("-" * 94)
    for lbl, ch in [("Clusters (v1+v2)", ch_cl), ("Clusters (v2)   ", ch_cl_v2), ("Full (p+clust)  ", ch_full)]:
        idx = rng.choice(len(ch), size=min(400, len(ch)), replace=False)
        ps = eval_snm_and_pnm_cs2(surr, ch[idx], u_chk, sp_spl)[1]
        parts = [f"{u0:.1f}n0: {np.median(ps[:,k]):5.1f}(+{np.percentile(ps[:,k],84)-np.median(ps[:,k]):.1f}/-{np.median(ps[:,k])-np.percentile(ps[:,k],16):.1f})" for k, u0 in enumerate(u_chk)]
        print(f"P_SNM [{lbl}] | " + " | ".join(parts))

    # Corner Plot
    nd = 8
    fig, axes = plt.subplots(nd, nd, figsize=(13.2, 13.2))
    fig.subplots_adjust(wspace=0.06, hspace=0.06)
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            lo_x, hi_x = BOUNDS_8D_EOS[j]
            if i == j:
                bins = np.linspace(lo_x, hi_x, 26)
                ax.hist(ch_cl[:, i], bins=bins, density=True, histtype="stepfilled", color="#2ca02c", alpha=0.28)
                ax.hist(ch_cl[:, i], bins=bins, density=True, histtype="step", color="#1b7837", lw=1.6)
                ax.hist(ch_full[:, i], bins=bins, density=True, histtype="step", color="#1f77b4", lw=1.3, ls="--")
                ax.hist(ch_cl_v2[:, i], bins=bins, density=True, histtype="step", color="#d62728", lw=1.2, ls=":")
                ax.set_xlim(lo_x, hi_x); ax.set_yticks([])
                m, lo, hi = st_cl[PARAM_NAMES_8D[i]]
                ax.set_title(rf"${m:.2f}^{{+{hi-m:.2f}}}_{{-{m-lo:.2f}}}$" if abs(m) < 10 else rf"${m:.0f}^{{+{hi-m:.0f}}}_{{-{m-lo:.0f}}}$", fontsize=8.5, pad=3)
            else:
                lo_y, hi_y = BOUNDS_8D_EOS[i]
                for ch, col, ls, fill in [(ch_cl, "#1b7837", "-", True), (ch_full, "#1f77b4", "--", False)]:
                    H, xe, ye = np.histogram2d(ch[:, j], ch[:, i], bins=24, range=[[lo_x, hi_x], [lo_y, hi_y]])
                    xc = 0.5 * (xe[:-1] + xe[1:]); yc = 0.5 * (ye[:-1] + ye[1:])
                    hs = np.sort(H.ravel())[::-1]; cs = np.cumsum(hs) / max(np.sum(hs), 1e-12)
                    l68 = hs[min(len(hs) - 1, np.searchsorted(cs, 0.68))]
                    l95 = hs[min(len(hs) - 1, np.searchsorted(cs, 0.95))]
                    if l95 < l68:
                        if fill:
                            ax.contourf(xc, yc, H.T, levels=[l95, l68, H.max() + 1], colors=["#a6dba0", "#5aae61"], alpha=0.55)
                        ax.contour(xc, yc, H.T, levels=[l95, l68], colors=[col, col], linestyles=[ls, ls], linewidths=[0.9, 1.3])
                ax.set_xlim(lo_x, hi_x); ax.set_ylim(lo_y, hi_y)
            style_aps_ax(ax, square=True)
            if i < nd - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j], fontsize=9)
            if j > 0 or i == 0: ax.set_yticklabels([])
            else: ax.set_ylabel(PARAM_LABELS_8D[i], fontsize=9)
    handles = [
        Patch(facecolor="#5aae61", edgecolor="#1b7837", alpha=0.65, label=r"Clusters-Only Unweighted ($d, t, A=3, {}^4\mathrm{He}$, no $p$)"),
        Line2D([0], [0], color="#1f77b4", ls="--", lw=1.6, label=r"Full Unweighted ($p +$ clusters)"),
        Line2D([0], [0], color="#d62728", ls=":", lw=1.6, label=r"Clusters $v_2$-Only ($d, t$ only)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.96), ncol=2, frameon=False, fontsize=10)
    save_fig(fig, "fopi_8d_clusters_only_potfix_corner.png", [ARTIFACT_DIR])
    plt.close(fig)

    # EoS + 6-Energy Cluster v2 Profiles
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.8))
    u_grid = np.linspace(1.0, 3.0, 60)
    u_ms = np.linspace(0.15, 3.0, 60)

    ax = axes[0, 0]
    dan_u = np.array([2.0, 2.25, 2.5, 2.75, 3.0])
    dan_lo = np.array([9.0, 14.5, 21.5, 29.5, 38.5])
    dan_hi = np.array([18.5, 27.5, 39.0, 52.0, 67.0])
    ax.fill_between(dan_u, dan_lo, dan_hi, color="0.75", alpha=0.45, label="Danielewicz (2002)")
    for lbl, ch, col, ls in [(r"Clusters-Only ($v_1+v_2$)", ch_cl, "#1b7837", "-"),
                             (r"Clusters $v_2$-Only", ch_cl_v2, "#d62728", "-."),
                             (r"Full ($p+$clusters)", ch_full, "#1f77b4", "--")]:
        idx = rng.choice(len(ch), size=min(250, len(ch)), replace=False)
        ps = eval_snm_and_pnm_cs2(surr, ch[idx], u_grid, sp_spl)[1]
        lo, md, hi = np.percentile(ps, [16, 50, 84], axis=0)
        ax.plot(u_grid, md, ls, color=col, lw=2.0, label=lbl)
        if col == "#1b7837":
            ax.fill_between(u_grid, lo, hi, color=col, alpha=0.22)
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0, 65)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\mathrm{SNM}}\;[\mathrm{MeV\,fm}^{-3}]$")
    ax.set_title(r"(a) Cold SNM Pressure")
    ax.legend(fontsize=7.6, loc="upper left", frameon=False)
    style_aps_ax(ax, square=True)

    ax = axes[1, 0]
    for lbl, ch, col, ls in [(r"Clusters-Only", ch_cl, "#1b7837", "-"),
                             (r"Full ($p+$clusters)", ch_full, "#1f77b4", "--")]:
        idx = rng.choice(len(ch), size=min(250, len(ch)), replace=False)
        ms = eval_mstar_curve(ch[idx], u_ms, surr)
        lo, md, hi = np.percentile(ms, [16, 50, 84], axis=0)
        ax.plot(u_ms, md, ls, color=col, lw=2.0, label=lbl)
        if col == "#1b7837":
            ax.fill_between(u_ms, lo, hi, color=col, alpha=0.22)
    ax.set_xlim(0.15, 3.0); ax.set_ylim(0.70, 1.02)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$m^*(n_B, p_F) / m_N$")
    ax.set_title(r"(e) Landau Effective Mass")
    ax.legend(fontsize=8.2, loc="upper right", frameon=False)
    style_aps_ax(ax, square=True)

    th_cl_s = ch_cl[rng.choice(len(ch_cl), size=160, replace=False)]
    th_fl_s = ch_full[rng.choice(len(ch_full), size=160, replace=False)]
    sp_cols = {"d": "#1f77b4", "t": "#d62728"}
    sp_mks = {"d": "s", "t": "^"}
    panel_pos = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]
    panel_lbls = ["(b)", "(c)", "(d)", "(f)", "(g)", "(h)"]

    for k_e, elab in enumerate(ENERGIES_6):
        ax = axes[panel_pos[k_e]]
        ek = str(elab)
        for sp in ("d", "t"):
            sub = [(j, t) for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and j in gp_map]
            if not sub: continue
            sub.sort(key=lambda x: x[1]["ut0"])
            us = np.array([t["ut0"] for _, t in sub])
            ex = np.array([t["exp"] for _, t in sub])
            er = np.array([t["err"] for _, t in sub])
            p_cl = np.column_stack([gp_map[j].predict(th_cl_s)[0] for j, _ in sub])
            p_fl = np.column_stack([gp_map[j].predict(th_fl_s)[0] for j, _ in sub])
            lo2, md2, hi2 = np.percentile(p_cl, [16, 50, 84], axis=0)
            md_f = np.median(p_fl, axis=0)
            ax.errorbar(us, ex, yerr=er, fmt=sp_mks[sp], mfc="none", color=sp_cols[sp], ms=4.2, elinewidth=0.8, capsize=1.5, label=f"${sp}$" if k_e == 0 else None)
            ax.plot(us, md2, "-", color=sp_cols[sp], lw=1.9)
            ax.fill_between(us, lo2, hi2, color=sp_cols[sp], alpha=0.16)
            ax.plot(us, md_f, "--", color=sp_cols[sp], lw=1.1, alpha=0.7)
        ax.axhline(0, color="0.5", lw=0.7, ls=":")
        ax.set_xlim(0.25, 1.02); ax.set_ylim(-0.22, 0.03)
        ax.set_xlabel(r"$u_{t0}$"); ax.set_ylabel(r"$v_2(u_{t0})$" if panel_pos[k_e][1] == 1 else "")
        ax.set_title(rf"{panel_lbls[k_e]} {elab/1000:.1f} $A\,\mathrm{{GeV}}$")
        if k_e == 0:
            ax.plot([], [], "k-", lw=1.9, label="Clusters-Only")
            ax.plot([], [], "k--", lw=1.1, label="Full ($p+$clust)")
            ax.legend(fontsize=7.5, ncol=2, loc="lower left", frameon=False)
        style_aps_ax(ax, square=True)

    fig.tight_layout()
    save_fig(fig, "fopi_8d_clusters_only_potfix_eos_and_v2.png", [ARTIFACT_DIR])
    plt.close(fig)
    print("Saved Clusters-Only corner and EoS+v2 figures successfully!", flush=True)

if __name__ == "__main__":
    main()
