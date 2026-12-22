#!/usr/bin/env python3
"""
6D Soft -> Peak -> Conformal (c_s^2 = 1/3) Bayesian inference conditioned on
constant nu_xs = 1.40 with heavier weight on v2 relative to v1 (w_v1 = 0.25,
i.e. 4x higher chi2 weight on v2 vs v1), plus a pure v2-only check.
Reuses all 63 cached GPU runs from output/fopi_7d_cs2peak_xs_bayesian/runs/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7
Fast8DEosSurrogate = b7.Fast8DEosSurrogate

OUT_DIR = b7.OUT_DIR
RUNS_DIR = b7.RUNS_DIR
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR

NU_CONST = 1.40
W_V1 = 0.25  # 4x more chi2 weight on v2 than v1 (equivalent to 2x sigma on v1)

BOUNDS_6D = b7.BOUNDS_7D[:6]
NAMES_6D = b7.NAMES_7D[:6]
LABELS_6D = b7.LABELS_7D[:6]


def run_mcmc_6d_nu140(
    surr: Fast8DEosSurrogate,
    gps: list[b7.GP7D],
    y_exp: np.ndarray,
    e_exp: np.ndarray,
    weights: np.ndarray,
    mask_obs: np.ndarray,
    s2_birge: float,
    seed: int = 42,
    n_walkers: int = 36,
    n_steps: int = 900,
    burn: int = 300,
):
    u_chk = np.linspace(0.50, 3.05, 105)
    idx_125 = np.argmin(np.abs(u_chk - 1.25))
    idx_150 = np.argmin(np.abs(u_chk - 1.50))

    active_idx = np.where(mask_obs & (weights > 0.0))[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_birge
    w_a = weights[active_idx]

    def log_post(th6: np.ndarray) -> float:
        if np.any(th6 < BOUNDS_6D[:, 0]) or np.any(th6 > BOUNDS_6D[:, 1]):
            return -np.inf
        th7 = np.append(th6, NU_CONST)
        _, p_snm, _, ok = b7.eval_snm_7d(surr, th7, u_chk)
        if not ok:
            return -np.inf
        lp = -0.5 * ((p_snm[idx_125] - 0.8) / 0.65) ** 2 - 0.5 * ((p_snm[idx_150] - 2.6) / 1.35) ** 2
        lp += -0.5 * ((th6[2] - 0.80) / 0.06) ** 2
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th7)
            tot_v = e2_e[k] + float(var[0]) * s2_birge
            chi2 += w_a[k] * (((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v))
        return lp - 0.5 * chi2

    rng = np.random.default_rng(seed)
    walkers = []
    for _ in range(6000):
        c = BOUNDS_6D[:, 0] + rng.random(6) * (BOUNDS_6D[:, 1] - BOUNDS_6D[:, 0])
        if np.isfinite(log_post(c)):
            walkers.append(c)
            if len(walkers) == n_walkers:
                break
    W = np.array(walkers, dtype=float)
    lp_w = np.array([log_post(w) for w in W], dtype=float)
    a_st = 2.0
    samples = []
    acc = 0
    tot = 0
    for step in range(n_steps):
        for i in range(n_walkers):
            j = rng.integers(0, n_walkers - 1)
            if j >= i:
                j += 1
            z = ((a_st - 1.0) * rng.random() + 1.0) ** 2 / a_st
            prop = W[j] + z * (W[i] - W[j])
            lp_p = log_post(prop)
            tot += 1
            if np.isfinite(lp_p) and math.log(rng.random()) < 5.0 * math.log(z) + lp_p - lp_w[i]:
                W[i] = prop
                lp_w[i] = lp_p
                acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            samples.append(W.copy())
    ch = np.vstack(samples)
    print(f"MCMC (nu=1.40, v2-heavy) done: {len(ch)} draws, acc={acc/tot:.2f}", flush=True)
    return ch


def summarize(name: str, ch: np.ndarray):
    print(f"\n=== 6D Posterior: {name} ===")
    for d, nm in enumerate(NAMES_6D):
        l, m, h = np.percentile(ch[:, d], [16, 50, 84])
        print(f"  {nm:8s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")
    p_pos = 100.0 * float(np.mean(ch[:, 3] > 5.0))
    print(f"  P(A_step > 5 MeV) = {p_pos:.1f}%")


def main():
    surr = Fast8DEosSurrogate()
    design = b7.build_or_load_design(surr, n_pts=21)
    fopi_all = json.load(open(b7.FOPI_JSON, "r", encoding="utf-8"))["data"]

    exp_map = {}
    for elab in b7.ENERGIES:
        fe = fopi_all[str(elab)]
        for sp in ("p", "d", "A3", "4He"):
            pts = [pt for pt in fe["v1_y0"][sp] if abs(float(pt["y0"])) <= 0.46]
            ya = np.array([float(pt["y0"]) for pt in pts])
            va = np.array([float(pt["v1"]) for pt in pts])
            ea = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.005)
            X = np.column_stack([ya, ya**3])
            W = np.diag(1.0 / (ea**2))
            cov = np.linalg.inv(X.T @ W @ X)
            coef = cov @ (X.T @ W @ va)
            val = float(coef[0])
            err = math.hypot(float(np.sqrt(cov[0, 0])), 0.15 * abs(val))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta7"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in b7.ENERGIES:
            obs_i.update(b7.extract_observables(RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json", elab, fopi_all[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_v2 = np.array([k[0] == "v2" for k in keys], dtype=bool)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)

    w_v2heavy = np.where(is_v2, 1.0, W_V1)
    w_v2only = np.where(is_v2, 1.0, 0.0)

    gps = [b7.GP7D(X_des, Y_des[:, j], nug=0.005 if keys[j][0] == "v2" else 0.025) for j in range(len(keys))]

    def birge_w(mask, w):
        m = mask & (w > 0.0)
        num = np.sum(w[m][None, :] * (((Y_des[:, m] - y_exp[m]) / e_exp[m]) ** 2), axis=1)
        return max(1.0, float(np.min(num) / np.sum(w[m])))

    s2_c = birge_w(is_cluster, w_v2heavy)
    s2_f = birge_w(is_all, w_v2heavy)
    s2_v2 = birge_w(is_cluster, w_v2only)
    print(f"Birge s^2 (v2-heavy, w_v1={W_V1}): Clusters-Only={s2_c:.2f}, Full={s2_f:.2f}, Clusters v2-Only={s2_v2:.2f}", flush=True)

    ch_c = run_mcmc_6d_nu140(surr, gps, y_exp, e_exp, w_v2heavy, is_cluster, s2_c, seed=501)
    ch_f = run_mcmc_6d_nu140(surr, gps, y_exp, e_exp, w_v2heavy, is_all, s2_f, seed=602)
    ch_v2 = run_mcmc_6d_nu140(surr, gps, y_exp, e_exp, w_v2only, is_cluster, s2_v2, seed=703, n_steps=750, burn=250)

    np.save(OUT_DIR / "mcmc6d_nu140_v2heavy_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc6d_nu140_v2heavy_full.npy", ch_f)
    np.save(OUT_DIR / "mcmc6d_nu140_v2only_clusters.npy", ch_v2)

    summarize("Clusters-Only (nu=1.40, w_v1=0.25)", ch_c)
    summarize("Full p+Clusters (nu=1.40, w_v1=0.25)", ch_f)
    summarize("Clusters-Only v2-Only (nu=1.40, w_v1=0)", ch_v2)

    # 1. 6D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(6, 6, figsize=(9.8, 9.8))
    fig_c.subplots_adjust(left=0.085, right=0.985, top=0.965, bottom=0.080, wspace=0.075, hspace=0.075)
    for i in range(6):
        for j in range(6):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(BOUNDS_6D[i, 0], BOUNDS_6D[i, 1], 24)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.6, ls="--")
                ax.hist(ch_v2[:, i], bins=bins, density=True, histtype="step", color="#b45309", lw=1.3, ls=":")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.8)
                ax.set_yticks([])
                ax.set_xlim(BOUNDS_6D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$" if i >= 2 else f"${m:.0f}^{{+{h-m:.0f}}}_{{-{m-l:.0f}}}$", fontsize=7.6, pad=2.5)
            else:
                ax.scatter(ch_f[::7, j], ch_f[::7, i], s=1.8, color="#1e3a8a", alpha=0.14, rasterized=True)
                ax.scatter(ch_c[::5, j], ch_c[::5, i], s=2.2, color="#15803d", alpha=0.20, rasterized=True)
                ax.set_xlim(BOUNDS_6D[j])
                ax.set_ylim(BOUNDS_6D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 5:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(LABELS_6D[j], fontsize=8.5)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LABELS_6D[i], fontsize=8.5)
    fig_c.legend(
        handles=[
            Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only ($\nu_{\mathrm{xs}}=1.40,\;w_{v_1}=0.25$)"),
            Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters ($\nu_{\mathrm{xs}}=1.40,\;w_{v_1}=0.25$)"),
            Line2D([0], [0], color="#b45309", ls=":", lw=1.6, label=r"Clusters-Only $v_2$-Only ($w_{v_1}=0$)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.96),
        frameon=False,
        fontsize=9.2,
    )
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_6d_cs2peak_nu140_v2heavy_corner.png", dpi=240)
    plt.close(fig_c)

    # 2. EoS + c_s^2 + dv1/dy0 + 3-energy v2(u_t0)
    u_g = np.linspace(0.50, 3.10, 261)
    rng = np.random.default_rng(77)

    def eval_band(ch, n_sub=250):
        sub = ch[rng.choice(len(ch), min(n_sub, len(ch)), replace=False)]
        pm_l, cm_l = [], []
        for th6 in sub:
            _, pm, cm, _ = b7.eval_snm_7d(surr, np.append(th6, NU_CONST), u_g)
            pm_l.append(pm)
            cm_l.append(cm)
        return np.asarray(pm_l), np.asarray(cm_l)

    p_c_m, cs_c_m = eval_band(ch_c)
    p_f_m, cs_f_m = eval_band(ch_f)
    p_v2_m, cs_v2_m = eval_band(ch_v2)

    fig_e, axes_e = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig_e.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.090, wspace=0.25, hspace=0.25)

    # (a) P_SNM
    ax = axes_e[0, 0]
    u_dan = np.array([2.0, 2.5, 3.0, 3.5, 4.0])
    ax.fill_between(u_dan, [10, 22, 42, 72, 110], [21, 46, 88, 145, 215], color="#d1d5db", alpha=0.55, label="Danielewicz (2002)")
    ax.fill_between(u_g, np.percentile(p_c_m, 16, axis=0), np.percentile(p_c_m, 84, axis=0), color="#16a34a", alpha=0.28)
    ax.plot(u_g, np.median(p_c_m, axis=0), color="#15803d", lw=2.1, label=r"Clusters ($w_{v_1}=0.25$)")
    ax.fill_between(u_g, np.percentile(p_f_m, 16, axis=0), np.percentile(p_f_m, 84, axis=0), color="#2563eb", alpha=0.18)
    ax.plot(u_g, np.median(p_f_m, axis=0), color="#1e3a8a", ls="--", lw=1.8, label=r"Full ($w_{v_1}=0.25$)")
    ax.plot(u_g, np.median(p_v2_m, axis=0), color="#b45309", ls=":", lw=1.7, label=r"Clusters $v_2$-Only")
    ax.set_xlim(0.5, 3.1)
    ax.set_ylim(0, 120)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$P_{\mathrm{SNM}}$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    # (b) c_s^2 / c^2
    ax = axes_e[0, 1]
    ax.axhline(1.0 / 3.0, color="0.45", ls=":", lw=1.0, label=r"$c_s^2/c^2 = 1/3$")
    ax.fill_between(u_g, np.percentile(cs_c_m, 16, axis=0), np.percentile(cs_c_m, 84, axis=0), color="#16a34a", alpha=0.28)
    ax.plot(u_g, np.median(cs_c_m, axis=0), color="#15803d", lw=2.1, label=r"Clusters ($w_{v_1}=0.25$)")
    ax.fill_between(u_g, np.percentile(cs_f_m, 16, axis=0), np.percentile(cs_f_m, 84, axis=0), color="#2563eb", alpha=0.18)
    ax.plot(u_g, np.median(cs_f_m, axis=0), color="#1e3a8a", ls="--", lw=1.8, label=r"Full ($w_{v_1}=0.25$)")
    ax.plot(u_g, np.median(cs_v2_m, axis=0), color="#b45309", ls=":", lw=1.7, label=r"Clusters $v_2$-Only")
    ax.set_xlim(0.5, 3.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$c_s^2 / c^2$ (SNM)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.86, 0.14))

    # (c) dv1/dy0 excitation function
    ax = axes_e[0, 2]
    ex_gev = np.array([e / 1000.0 for e in b7.ENERGIES])
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sub_pp = np.hstack([ch_c[rng.choice(len(ch_c), 80, replace=False)], np.full((80, 1), NU_CONST)])
    sub_ppf = np.hstack([ch_f[rng.choice(len(ch_f), 80, replace=False)], np.full((80, 1), NU_CONST)])
    for sp, lbl_s, scol, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]:
        y_e, e_e, lo_c, med_c, hi_c, med_f = [], [], [], [], [], []
        for elab in b7.ENERGIES:
            j = key_to_idx[("v1", elab, sp, 0.0)]
            y_e.append(y_exp[j])
            e_e.append(e_exp[j])
            mc, _ = gps[j].predict(sub_pp)
            mf, _ = gps[j].predict(sub_ppf)
            lo_c.append(np.percentile(mc, 16))
            med_c.append(np.median(mc))
            hi_c.append(np.percentile(mc, 84))
            med_f.append(np.median(mf))
        ax.errorbar(ex_gev, y_e, yerr=e_e, fmt=mk, ms=4.5, color=scol, mfc="white", mew=1.2, capsize=2.0, label=lbl_s)
        ax.fill_between(ex_gev, lo_c, hi_c, color=scol, alpha=0.18)
        ax.plot(ex_gev, med_c, color=scol, lw=1.8)
        ax.plot(ex_gev, med_f, color=scol, ls="--", lw=1.4)
    ax.set_xlim(0.30, 1.60)
    ax.set_ylim(0.25, 1.45)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]")
    ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    # (d)-(f) 3-energy v2(u_t0) posterior predictive
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, (elab, ptag) in enumerate([
        (400, "(d) $0.4\\;A\\,\\mathrm{GeV}$"),
        (1000, "(e) $1.0\\;A\\,\\mathrm{GeV}$"),
        (1500, "(f) $1.5\\;A\\,\\mathrm{GeV}$"),
    ]):
        ax = axes_e[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(
                ux,
                [p["v2"] for p in ep],
                yerr=[max(float(p["err"]), 0.004) for p in ep],
                fmt=mk,
                ms=4.2,
                color=scol,
                mfc="white",
                mew=1.1,
                capsize=1.6,
                lw=0.9,
            )
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None:
                    continue
                mc, _ = gps[j].predict(sub_pp)
                mf, _ = gps[j].predict(sub_ppf)
                ux_v.append(u0)
                lo_c.append(np.percentile(mc, 16))
                med_c.append(np.median(mc))
                hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.4)
        ax.set_xlim(0.22, 1.00)
        ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
            ax.legend(
                handles=[Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ls="-", lw=1.5, ms=4.4, label=lb) for _, lb, col, mk in sp_v2],
                frameon=False,
                loc="lower left",
                fontsize=7.8,
            )
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_e.savefig(d / "fopi_6d_cs2peak_nu140_v2heavy_eos_and_flow.png", dpi=260)
    plt.close(fig_e)
    print("Saved fopi_6d_cs2peak_nu140_v2heavy_corner.png and fopi_6d_cs2peak_nu140_v2heavy_eos_and_flow.png", flush=True)


if __name__ == "__main__":
    main()
