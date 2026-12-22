#!/usr/bin/env python3
"""
4D In-Medium Cross-Section Bayesian Inference (at the 6D MAP EoS) INCLUDING
FOPI Fig. 23 v2(y0) (u_t0 > 0.4, p, d, 4He) alongside v2(u_t0) and dv1/dy0
at 0.4, 1.0, 1.5 A GeV.

Reuses all 48 cached GPU runs from output/fopi_4d_xs_map_bayesian/runs/.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_4dxs_v2y0")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7
import run_fopi_4d_xs_bayesian as xs4
import run_fopi_4d_xs_map_bayesian as xsm
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_MASS, fopi_kinematics
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d

OUT_DIR = xsm.OUT_DIR
RUNS_DIR = xsm.RUNS_DIR
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR
ENERGIES = b7.ENERGIES
FOPI_V2Y_JSON = ROOT / "scripts" / "fopi_exp_v2_y0_ut04.json"

W_V1 = 0.25
BOUNDS_4D = xs4.BOUNDS_4D
NAMES_4D = xs4.NAMES_4D
LABELS_4D = xs4.LABELS_4D


def extract_v2_y0_obs(grid_json: Path, elab: int, fopi_v2y_e: dict) -> dict:
    """Extract model v2(y0) (u_t0 > 0.4) matched to FOPI Fig. 23 y0 points (|y0| <= 0.85)."""
    jg = json.load(open(grid_json, "r", encoding="utf-8"))
    dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
    dp = (jg["pmax"] - jg["pmin"]) / jg["npt"]
    y_proj, u_proj = fopi_kinematics(float(elab))
    out = {}
    for sp in ("p", "d", "4He"):
        rows = jg["species"].get(sp, [])
        if not rows:
            continue
        rr = np.asarray(rows, dtype=float)
        yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy
        pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
        p_sc = FOPI_MASS[sp] * u_proj
        ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, 0.40, 10.0)
        for q in fopi_v2y_e[sp]:
            y0 = float(q["y0"])
            if abs(y0) > 0.85:
                continue
            # Half-width 0.05 in y0 matching FOPI Fig. 23 spacing (~0.10)
            ovy = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, (y0 - 0.05) * y_proj, (y0 + 0.05) * y_proj)
            ws = float(np.sum(ovy * ov_u * rr[:, 2]))
            if ws > 1e-6:
                out[("v2y", elab, sp, round(y0, 3))] = float(np.sum(ovy * ov_u * rr[:, 4]) / ws)
    return out


def main():
    design = json.load(open(OUT_DIR / "design_4d_xs_map.json", "r", encoding="utf-8"))
    fopi_all = json.load(open(b7.FOPI_JSON, "r", encoding="utf-8"))["data"]
    fopi_v2y = json.load(open(FOPI_V2Y_JSON, "r", encoding="utf-8"))["data"]

    exp_map = {}
    for elab in ENERGIES:
        fe = fopi_all[str(elab)]
        # 1. dv1/dy0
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
        # 2. v2(u_t0) (|y0|<0.4)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))
        # 3. FOPI Fig. 23 v2(y0) (u_t0 > 0.4, |y0| <= 0.85, every 2nd bin so 9-10 independent bins per species)
        fv = fopi_v2y[str(elab)]
        for sp in ("p", "d", "4He"):
            pts_y = [q for q in fv[sp] if abs(float(q["y0"])) <= 0.85]
            for q in pts_y[::2]:
                y0 = round(float(q["y0"]), 3)
                # Conservative 0.008 floor so v2(y0) and v2(u_t0) have balanced precision
                exp_map[("v2y", elab, sp, y0)] = (float(q["v2"]), max(float(q["err"]), 0.008))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta4"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            gj = RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json"
            obs_i.update(b7.extract_observables(gj, elab, fopi_all[str(elab)]))
            obs_i.update(extract_v2_y0_obs(gj, elab, fopi_v2y[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_v1 = np.array([k[0] == "v1" for k in keys], dtype=bool)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)
    elab_arr = np.array([k[1] for k in keys], dtype=int)

    n_v1 = int(np.sum(is_v1))
    n_v2u = int(np.sum([k[0] == "v2" for k in keys]))
    n_v2y = int(np.sum([k[0] == "v2y" for k in keys]))
    print(f"Total observables: {len(keys)} (v1={n_v1}, v2_ut0={n_v2u}, v2_y0={n_v2y})", flush=True)

    w_v2heavy = np.where(is_v1, W_V1, 1.0)
    w_v2only = np.where(is_v1, 0.0, 1.0)

    gps = [xs4.GP4D(X_des, Y_des[:, j], nug=0.025 if keys[j][0] == "v1" else 0.006) for j in range(len(keys))]

    def birge_per_energy(mask, w):
        s2_obs = np.ones(len(keys), dtype=float)
        parts = []
        for elab in ENERGIES:
            m = mask & (w > 0.0) & (elab_arr == elab)
            num = np.sum(w[m][None, :] * (((Y_des[:, m] - y_exp[m]) / e_exp[m]) ** 2), axis=1)
            s2_e = max(1.0, float(np.min(num) / np.sum(w[m])))
            s2_obs[elab_arr == elab] = s2_e
            parts.append(f"{elab}:{s2_e:.2f}")
        return s2_obs, ", ".join(parts)

    s2_c, txt_c = birge_per_energy(is_cluster, w_v2heavy)
    s2_f, txt_f = birge_per_energy(is_all, w_v2heavy)
    s2_v2, txt_v2 = birge_per_energy(is_cluster, w_v2only)
    print(f"Per-energy Birge s^2 (+v2(y0)) | Clusters: [{txt_c}] | Full: [{txt_f}] | v2-Only: [{txt_v2}]", flush=True)

    ch_c = xsm.run_mcmc_4d_eqE(gps, y_exp, e_exp, w_v2heavy, s2_c, is_cluster, seed=2001)
    ch_f = xsm.run_mcmc_4d_eqE(gps, y_exp, e_exp, w_v2heavy, s2_f, is_all, seed=2102)
    ch_v2 = xsm.run_mcmc_4d_eqE(gps, y_exp, e_exp, w_v2only, s2_v2, is_cluster, seed=2203)

    np.save(OUT_DIR / "mcmc4d_xs_v2y0_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc4d_xs_v2y0_full.npy", ch_f)
    np.save(OUT_DIR / "mcmc4d_xs_v2y0_v2only.npy", ch_v2)

    xs4.summarize("Clusters-Only (+v2(y0), w_v1=0.25)", ch_c)
    xs4.summarize("Full p+Clusters (+v2(y0), w_v1=0.25)", ch_f)
    xs4.summarize("Clusters-Only v2-Only (+v2(y0), w_v1=0)", ch_v2)

    # 1. 4D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(4, 4, figsize=(8.0, 8.0))
    fig_c.subplots_adjust(left=0.105, right=0.985, top=0.960, bottom=0.095, wspace=0.08, hspace=0.08)
    for i in range(4):
        for j in range(4):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(BOUNDS_4D[i, 0], BOUNDS_4D[i, 1], 24)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.6, ls="--")
                ax.hist(ch_v2[:, i], bins=bins, density=True, histtype="step", color="#b45309", lw=1.3, ls=":")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.8)
                ax.set_yticks([])
                ax.set_xlim(BOUNDS_4D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$", fontsize=8.4, pad=3.0)
            else:
                ax.scatter(ch_f[::6, j], ch_f[::6, i], s=2.2, color="#1e3a8a", alpha=0.15, rasterized=True)
                ax.scatter(ch_c[::5, j], ch_c[::5, i], s=2.6, color="#15803d", alpha=0.22, rasterized=True)
                ax.set_xlim(BOUNDS_4D[j])
                ax.set_ylim(BOUNDS_4D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(LABELS_4D[j], fontsize=9.0)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LABELS_4D[i], fontsize=9.0)
    fig_c.legend(
        handles=[
            Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only ($v_2(u_{t0})+v_2(y_0)+v_1$)"),
            Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters ($v_2(u_{t0})+v_2(y_0)+v_1$)"),
            Line2D([0], [0], color="#b45309", ls=":", lw=1.6, label=r"Clusters-Only $v_2$-Only ($w_{v_1}=0$)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.95),
        frameon=False,
        fontsize=8.6,
    )
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_4d_xs_v2y0_corner.png", dpi=240)
    plt.close(fig_c)

    # 2. sigma_med/sigma_vac + dv1/dy0 + v2(u_t0)
    rng = np.random.default_rng(77)
    sub_c = ch_c[rng.choice(len(ch_c), 250, replace=False)]
    sub_f = ch_f[rng.choice(len(ch_f), 250, replace=False)]

    fig_e, axes_e = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig_e.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.090, wspace=0.25, hspace=0.25)

    ax = axes_e[0, 0]
    u_g = np.linspace(0.05, 3.0, 120)
    for pcm_val, col, lbl in [
        (0.42, "#0f766e", r"$p_{\mathrm{cm}}=0.42$ GeV/$c$ (0.4 $A$GeV)"),
        (0.68, "#1d4ed8", r"$p_{\mathrm{cm}}=0.68$ GeV/$c$ (1.0 $A$GeV)"),
        (0.84, "#b91c1c", r"$p_{\mathrm{cm}}=0.84$ GeV/$c$ (1.5 $A$GeV)"),
    ]:
        rm = np.array([xs4.eval_sigma_ratio(th, u_g, np.full_like(u_g, pcm_val)) for th in sub_c])
        ax.fill_between(u_g, np.percentile(rm, 16, axis=0), np.percentile(rm, 84, axis=0), color=col, alpha=0.20)
        ax.plot(u_g, np.median(rm, axis=0), color=col, lw=1.9, label=lbl)
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.0, 3.0); ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.88, 0.90))

    ax = axes_e[0, 1]
    p_g = np.linspace(0.20, 1.15, 120)
    for u_val, col, lbl in [(1.0, "#15803d", r"$n_B = 1.0\,n_0$ (Clusters)"), (2.0, "#1e3a8a", r"$n_B = 2.0\,n_0$ (Clusters)")]:
        rm_c = np.array([xs4.eval_sigma_ratio(th, np.full_like(p_g, u_val), p_g) for th in sub_c])
        rm_f = np.array([xs4.eval_sigma_ratio(th, np.full_like(p_g, u_val), p_g) for th in sub_f])
        ax.fill_between(p_g, np.percentile(rm_c, 16, axis=0), np.percentile(rm_c, 84, axis=0), color=col, alpha=0.22)
        ax.plot(p_g, np.median(rm_c, axis=0), color=col, lw=2.0, label=lbl)
        ax.plot(p_g, np.median(rm_f, axis=0), color=col, lw=1.5, ls="--")
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.20, 1.15); ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$p_{\mathrm{cm}}$ [GeV/$c$]"); ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.12, 0.90))

    ax = axes_e[0, 2]
    ex_gev = np.array([e / 1000.0 for e in ENERGIES])
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sub_pp = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    sub_ppf = ch_f[rng.choice(len(ch_f), 80, replace=False)]
    for sp, lbl_s, scol, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]:
        y_e, e_e, lo_c, med_c, hi_c, med_f = [], [], [], [], [], []
        for elab in ENERGIES:
            j = key_to_idx[("v1", elab, sp, 0.0)]
            y_e.append(y_exp[j]); e_e.append(e_exp[j])
            mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
            lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
            med_f.append(np.median(mf))
        ax.errorbar(ex_gev, y_e, yerr=e_e, fmt=mk, ms=4.5, color=scol, mfc="white", mew=1.2, capsize=2.0, label=lbl_s)
        ax.fill_between(ex_gev, lo_c, hi_c, color=scol, alpha=0.18)
        ax.plot(ex_gev, med_c, color=scol, lw=1.8)
        ax.plot(ex_gev, med_f, color=scol, ls="--", lw=1.4)
    ax.set_xlim(0.30, 1.60); ax.set_ylim(0.25, 1.45)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]"); ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, (elab, ptag) in enumerate([(400, "(d) $0.4\\;A\\,\\mathrm{GeV}$"), (1000, "(e) $1.0\\;A\\,\\mathrm{GeV}$"), (1500, "(f) $1.5\\;A\\,\\mathrm{GeV}$")]):
        ax = axes_e[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(ux, [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                        fmt=mk, ms=4.2, color=scol, mfc="white", mew=1.1, capsize=1.6, lw=0.9)
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None: continue
                mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
                ux_v.append(u0)
                lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.4)
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
            ax.legend(handles=[Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ls="-", lw=1.5, ms=4.4, label=lb) for _, lb, col, mk in sp_v2],
                      frameon=False, loc="lower left", fontsize=7.8)
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_e.savefig(d / "fopi_4d_xs_v2y0_med_ratio_and_flow.png", dpi=260)
    plt.close(fig_e)

    # 3. v2(y0) posterior predictive vs FOPI Fig. 23
    fig_y, axes_y = plt.subplots(1, 3, figsize=(11.6, 4.15), sharex=True, sharey=True)
    fig_y.subplots_adjust(left=0.075, right=0.985, top=0.845, bottom=0.145, wspace=0.16)
    sp_y = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]
    for ci, elab in enumerate(ENERGIES):
        ax = axes_y[ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        ax.axvline(0.0, color="0.70", lw=0.65, ls=":")
        for sp, lbl_s, scol, mk in sp_y:
            ep = [q for q in fopi_v2y[str(elab)][sp] if abs(q["y0"]) <= 1.02]
            ax.errorbar([q["y0"] for q in ep], [q["v2"] for q in ep], yerr=[q["err"] for q in ep],
                        fmt=mk, ms=4.2, color=scol, mfc="white", mew=1.15, capsize=1.5, lw=0.9, zorder=5)
            # Fit points
            fit_ks = sorted([k for k in keys if k[0] == "v2y" and k[1] == elab and k[2] == sp], key=lambda x: x[3])
            yx, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for k in fit_ks:
                j = key_to_idx[k]
                mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
                yx.append(k[3]); lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if yx:
                ax.fill_between(yx, lo_c, hi_c, color=scol, alpha=0.18, zorder=3)
                ax.plot(yx, med_c, color=scol, lw=2.0, zorder=4)
                ax.plot(yx, med_f, color=scol, lw=1.4, ls="--", zorder=4)
        ax.set_xlim(-1.02, 1.02); ax.set_ylim(-0.18, 0.34)
        ax.set_xlabel(r"$y_0 = y_{\mathrm{cm}} / y_{\mathrm{proj}}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(y_0)$ ($u_{t0} > 0.4$)")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({chr(97+ci)}) {elab/1000:.1f} $A$GeV", tag_xy=(0.50, 0.93))

    handles = [Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.15, ms=4.5, lw=2.0, label=lbl) for _, lbl, col, mk in sp_y]
    handles += [Line2D([0], [0], color="0.2", lw=2.0, ls="-", label="Clusters-Only (68% CI)"),
                Line2D([0], [0], color="0.2", lw=1.4, ls="--", label="Full $p+$Clusters"),
                Line2D([0], [0], color="0.2", marker="o", mfc="white", mew=1.15, ms=4.5, ls="none", label="FOPI (NPA 876, Fig. 23)")]
    fig_y.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.99), frameon=False, fontsize=8.4)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_y.savefig(d / "fopi_4d_xs_v2y0_rapidity.png", dpi=260)
    plt.close(fig_y)
    print("Saved fopi_4d_xs_v2y0_corner.png, fopi_4d_xs_v2y0_med_ratio_and_flow.png, fopi_4d_xs_v2y0_rapidity.png", flush=True)


if __name__ == "__main__":
    main()
