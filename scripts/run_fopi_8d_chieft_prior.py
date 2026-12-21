#!/usr/bin/env python3
"""
Add explicit N3LO chiEFT low-density (n_B <= 1.5 n_0) PNM + SNM priors (Drischler et al., PRL 125, 202702 (2020))
to the unweighted FOPI 8D Bayesian analysis (Clusters-Only with reduced v1 15% sys. & Full p+Clusters),
and compare directly against Pure Flat Prior (FOPI data only).
"""
import os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_chieft"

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
    Fast8DEosSurrogate, UniversalKriging8DEos,
)
from hades_eos_utils import save_fig
from hades_yield_weight_utils import BatchedGPSet
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_hades_5d_ksym_study import ARTIFACT_DIR
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import run_mcmc_8d

POTFIX_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_potfix"

# Explicit N3LO chiEFT low-density PNM + SNM constraints (Drischler et al. PRL 2020, Huth et al. Nature 2022)
U_EFT = np.array([1.0, 1.3, 1.5], dtype=float)
P_PNM_EFT_MU = np.array([2.50, 5.10, 7.40], dtype=float)   # MeV / fm^3
P_PNM_EFT_SD = np.array([0.35, 1.00, 1.80], dtype=float)
E_PNM_EFT_MU = np.array([15.7, 21.1, 25.4], dtype=float)   # MeV / A (E/A - m_N)
E_PNM_EFT_SD = np.array([1.1,  2.0,  3.0],  dtype=float)

# Saturation N3LO chiEFT prior: K_0 = 230 +- 20, L = 59.8 +- 4.1, m*_0/m_N = 0.80 +- 0.05
# (Q_0, Lambda_0, kappa_md, beta_Lambda, K_sym left flat/controlled by P_PNM(1.0..1.5 n_0))
EFT_PAR_MU = np.array([230.0, 0.800, 59.8], dtype=float)   # indices [0, 2, 6]
EFT_PAR_SD = np.array([20.0,  0.050,  4.1], dtype=float)
EFT_PAR_IDX = [0, 2, 6]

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

    gps = [(j, UniversalKriging8DEos(X8, Y[:, j], E[:, j]))
           for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y[:, j])) >= 16]
    gp_map = dict(gps)
    ey = np.array([t["exp"] for t in targets], dtype=float)
    ev_redv1 = np.array([
        (t["err"] ** 2 + (0.15 * abs(t["exp"])) ** 2) if t["obs_kind"] == "v1_slope"
        else (t["err"] ** 2 + t["sys"] ** 2)
        for t in targets
    ], dtype=float)

    def run_chain(idx_keep, use_chieft, seed, tag):
        om = np.zeros(len(targets), dtype=float)
        om[idx_keep] = 1.0
        gps_sub = [(j, gp_map[j]) for j in idx_keep if j in gp_map]
        s2_b = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y - ey[None, :]) ** 2) / ev_redv1[None, :], axis=1) / np.sum(om))))
        bset = BatchedGPSet(gps_sub, BOUNDS_8D_EOS, ey, s2_b * ev_redv1, om)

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
            if use_chieft:
                # Saturation N3LO chiEFT prior on (K_0, m*_0/m_N, L)
                ll -= 0.5 * np.sum(((ts[:, EFT_PAR_IDX] - EFT_PAR_MU[None, :]) / EFT_PAR_SD[None, :]) ** 2, axis=1)
                # Explicit low-density PNM energy & pressure band at 1.0, 1.3, 1.5 n_0
                _, _, _, e_pnm, p_pnm, _ = eval_snm_and_pnm_cs2(surr, ts, U_EFT, sp_spl)
                # Note: e_pnm is in MeV (binding+kin), check scale below
                ll -= 0.5 * np.sum(((p_pnm - P_PNM_EFT_MU[None, :]) / P_PNM_EFT_SD[None, :]) ** 2, axis=1)
                ll -= 0.5 * np.sum(((e_pnm - E_PNM_EFT_MU[None, :]) / E_PNM_EFT_SD[None, :]) ** 2, axis=1)
            out[ok] = ll
            return out

        ch = run_mcmc_8d(lp_fn, n_walkers=96, n_steps=2000, burn=600, seed=seed)
        np.save(POTFIX_DIR / f"mcmc8d_{tag}.npy", ch)
        return ch, s2_b

    # Quick sanity check of e_pnm units (MeV vs GeV)
    e_s0, p_s0, _, e_p0, p_p0, _ = eval_snm_and_pnm_cs2(surr, np.array([[220.0, -350.0, 0.81, 0.50, 0.12, 0.05, 59.8, -100.0]]), U_EFT, sp_spl)
    print(f"Sanity check at U_EFT={U_EFT}: E_PNM={np.round(e_p0[0], 2)}, P_PNM={np.round(p_p0[0], 2)}", flush=True)

    idx_cl = [j for j, t in enumerate(targets) if t["sp"] != "p"]
    idx_all = list(range(len(targets)))

    print("Running N3LO chiEFT-prior vs Flat-prior 8D MCMC (Clusters-Only & Full, reduced v1)...", flush=True)
    ch_cl_eft, s2_cl = run_chain(idx_cl, True,  20261261, "clusters_redv1_chieft")
    ch_cl_flt, _     = run_chain(idx_cl, False, 20261262, "clusters_redv1_flat")
    ch_fl_eft, s2_fl = run_chain(idx_all, True, 20261263, "full_redv1_chieft")

    def stats(ch):
        return {k: tuple(float(x) for x in np.percentile(ch[:, i], [50, 16, 84])) for i, k in enumerate(PARAM_NAMES_8D)}

    st_ce = stats(ch_cl_eft); st_cf = stats(ch_cl_flt); st_fe = stats(ch_fl_eft)
    print("=" * 98)
    print(f"{'Parameter':12s} | {'Clusters + chiEFT':24s} | {'Clusters (Flat Prior)':24s} | {'Full (p+cl) + chiEFT':24s}")
    print("-" * 98)
    for k in PARAM_NAMES_8D:
        def fmt(st):
            m, lo, hi = st[k]
            return f"{m:8.3f} (+{hi-m:.3f}/-{m-lo:.3f})"
        print(f"{k:12s} | {fmt(st_ce):24s} | {fmt(st_cf):24s} | {fmt(st_fe):24s}")

    u_chk = np.array([1.5, 2.0, 2.5, 3.0])
    rng = np.random.default_rng(99)
    print("-" * 98)
    for lbl, ch in [("Clusters+chiEFT", ch_cl_eft), ("Clusters (Flat)", ch_cl_flt), ("Full + chiEFT  ", ch_fl_eft)]:
        idx = rng.choice(len(ch), size=400, replace=False)
        _, ps, _, _, pp, _ = eval_snm_and_pnm_cs2(surr, ch[idx], u_chk, sp_spl)
        p_snm_s = ", ".join(f"{np.median(ps[:,k]):.1f}(+{np.percentile(ps[:,k],84)-np.median(ps[:,k]):.1f}/-{np.median(ps[:,k])-np.percentile(ps[:,k],16):.1f})" for k in range(4))
        p_pnm_2 = f"{np.median(pp[:,1]):.1f}(+{np.percentile(pp[:,1],84)-np.median(pp[:,1]):.1f}/-{np.median(pp[:,1])-np.percentile(pp[:,1],16):.1f})"
        print(f"[{lbl}] P_SNM(1.5..3n0): {p_snm_s} | P_PNM(2n0): {p_pnm_2}")

    # Corner Plot: Clusters+chiEFT vs Clusters Flat vs Full+chiEFT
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
                ax.hist(ch_cl_eft[:, i], bins=bins, density=True, histtype="stepfilled", color="#1b7837", alpha=0.28)
                ax.hist(ch_cl_eft[:, i], bins=bins, density=True, histtype="step", color="#1b7837", lw=1.6)
                ax.hist(ch_fl_eft[:, i], bins=bins, density=True, histtype="step", color="#1f77b4", lw=1.3, ls="--")
                ax.hist(ch_cl_flt[:, i], bins=bins, density=True, histtype="step", color="#d62728", lw=1.2, ls=":")
                ax.set_xlim(lo_x, hi_x); ax.set_yticks([])
                m, lo, hi = st_ce[PARAM_NAMES_8D[i]]
                ax.set_title(rf"${m:.2f}^{{+{hi-m:.2f}}}_{{-{m-lo:.2f}}}$" if abs(m) < 10 else rf"${m:.0f}^{{+{hi-m:.0f}}}_{{-{m-lo:.0f}}}$", fontsize=8.5, pad=3)
            else:
                lo_y, hi_y = BOUNDS_8D_EOS[i]
                for ch, col, ls, fill in [(ch_cl_eft, "#1b7837", "-", True), (ch_fl_eft, "#1f77b4", "--", False)]:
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
        Patch(facecolor="#5aae61", edgecolor="#1b7837", alpha=0.65, label=r"Clusters-Only (red. $v_1$) + $\mathrm{N^3LO}\;\chi\mathrm{EFT}$ ($n_B \leq 1.5\,n_0$)"),
        Line2D([0], [0], color="#1f77b4", ls="--", lw=1.6, label=r"Full ($p+$Clusters, red. $v_1$) + $\mathrm{N^3LO}\;\chi\mathrm{EFT}$"),
        Line2D([0], [0], color="#d62728", ls=":", lw=1.6, label=r"Clusters-Only (red. $v_1$, Flat Prior — FOPI only)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.96), ncol=2, frameon=False, fontsize=9.8)
    save_fig(fig, "fopi_8d_chieft_prior_corner.png", [ARTIFACT_DIR])
    plt.close(fig)

    # 1x3 EoS Figure: P_SNM(nB), P_PNM(nB) with chiEFT + GW170817, E_sym(nB)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3))
    u_g = np.linspace(0.5, 3.0, 80)

    # (a) P_SNM
    ax = axes[0]
    dan_u = np.array([2.0, 2.25, 2.5, 2.75, 3.0])
    ax.fill_between(dan_u, [9.0, 14.5, 21.5, 29.5, 38.5], [18.5, 27.5, 39.0, 52.0, 67.0], color="0.75", alpha=0.45, label="Danielewicz (2002)")
    for lbl, ch, col, ls in [(r"Clusters + $\chi\mathrm{EFT}$", ch_cl_eft, "#1b7837", "-"),
                             (r"Full + $\chi\mathrm{EFT}$", ch_fl_eft, "#1f77b4", "--"),
                             (r"Clusters (Flat)", ch_cl_flt, "#d62728", ":")]:
        idx = rng.choice(len(ch), size=300, replace=False)
        ps = eval_snm_and_pnm_cs2(surr, ch[idx], u_g, sp_spl)[1]
        lo, md, hi = np.percentile(ps, [16, 50, 84], axis=0)
        ax.plot(u_g, md, ls, color=col, lw=2.0, label=lbl)
        if col == "#1b7837": ax.fill_between(u_g, lo, hi, color=col, alpha=0.22)
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0, 75)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\mathrm{SNM}}\;[\mathrm{MeV\,fm}^{-3}]$")
    ax.set_title(r"(a) Symmetric Nuclear Matter")
    ax.legend(fontsize=8.0, loc="upper left", frameon=False); style_aps_ax(ax, square=True)

    # (b) P_PNM with N3LO chiEFT points + GW170817
    ax = axes[1]
    ax.errorbar(U_EFT, P_PNM_EFT_MU, yerr=P_PNM_EFT_SD, fmt="D", color="k", ms=5.0, capsize=2.5, zorder=5, label=r"$\mathrm{N^3LO}\;\chi\mathrm{EFT}$ prior")
    ax.errorbar([2.0], [21.8], yerr=[[10.6], [16.9]], fmt="s", color="#9467bd", ms=5.5, capsize=3, zorder=5, label="GW170817")
    for lbl, ch, col, ls in [(r"Clusters + $\chi\mathrm{EFT}$", ch_cl_eft, "#1b7837", "-"),
                             (r"Full + $\chi\mathrm{EFT}$", ch_fl_eft, "#1f77b4", "--"),
                             (r"Clusters (Flat)", ch_cl_flt, "#d62728", ":")]:
        idx = rng.choice(len(ch), size=300, replace=False)
        pp = eval_snm_and_pnm_cs2(surr, ch[idx], u_g, sp_spl)[4]
        lo, md, hi = np.percentile(pp, [16, 50, 84], axis=0)
        ax.plot(u_g, md, ls, color=col, lw=2.0, label=lbl)
        if col == "#1b7837": ax.fill_between(u_g, lo, hi, color=col, alpha=0.22)
    ax.set_xlim(0.8, 3.0); ax.set_ylim(0, 95)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\mathrm{PNM}}\;[\mathrm{MeV\,fm}^{-3}]$")
    ax.set_title(r"(b) Pure Neutron Matter")
    ax.legend(fontsize=7.8, loc="upper left", frameon=False); style_aps_ax(ax, square=True)

    # (c) E_sym(nB)
    ax = axes[2]
    for lbl, ch, col, ls in [(r"Clusters + $\chi\mathrm{EFT}$", ch_cl_eft, "#1b7837", "-"),
                             (r"Full + $\chi\mathrm{EFT}$", ch_fl_eft, "#1f77b4", "--"),
                             (r"Clusters (Flat)", ch_cl_flt, "#d62728", ":")]:
        idx = rng.choice(len(ch), size=300, replace=False)
        es, _, _, ep, _, _ = eval_snm_and_pnm_cs2(surr, ch[idx], u_g, sp_spl)
        esym = ep - es
        lo, md, hi = np.percentile(esym, [16, 50, 84], axis=0)
        ax.plot(u_g, md, ls, color=col, lw=2.0, label=lbl)
        if col == "#1b7837": ax.fill_between(u_g, lo, hi, color=col, alpha=0.22)
    ax.errorbar([1.0], [31.7], yerr=[1.1], fmt="D", color="k", ms=5.0, capsize=2.5, zorder=5, label=r"$\chi\mathrm{EFT}\;E_{\mathrm{sym},0}$")
    ax.set_xlim(0.5, 2.5); ax.set_ylim(15, 65)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$E_{\mathrm{sym}}(n_B)\;[\mathrm{MeV}]$")
    ax.set_title(r"(c) Nuclear Symmetry Energy")
    ax.legend(fontsize=8.0, loc="upper left", frameon=False); style_aps_ax(ax, square=True)

    fig.tight_layout()
    save_fig(fig, "fopi_8d_chieft_prior_eos.png", [ARTIFACT_DIR])
    plt.close(fig)
    print("Saved chiEFT-prior corner and EoS figures successfully!", flush=True)

if __name__ == "__main__":
    main()
