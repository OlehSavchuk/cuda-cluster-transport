#!/usr/bin/env python3
"""
Live Batch-1+ Preview (Zero GPU Usage) While Batch 2 Runs in the Background:
  1. fopi_8d_uc105_batch1_flow_comparison.png:
     Direct 400-event 6-energy (0.4, 0.6, 0.8, 1.0, 1.2, 1.5 AGeV) FOPI flow comparison
     (v_1(y_0) & v_2(u_{t0})) showing exact simulated u_c = 1.05 vs. Danielewicz-only curves
     + Preliminary Batch-1 Co-Kriged 8D Posterior band.
  2. fopi_8d_uc105_batch1_prelim_corner.png:
     Preliminary 8D Corner Plot from all completed 6-energy u_c = 1.05 points (co-kriged delta-GP
     over the 28-point 400-event base design) vs. the Completed 28-Point Danielewicz-Only Posterior.
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_uc105_batch1_preview")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import (
    BOUNDS_8D_EOS, FOPI_8D_DIR, PARAM_LABELS_8D, PARAM_NAMES_8D,
    PRIOR_8D_MU, PRIOR_8D_SD, Fast8DEosSurrogate, UniversalKriging8DEos, build_or_load_28_8d_specs,
)
from hades_eos_utils import save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, extract_8d_fopi_energy, run_mcmc_8d, stat_dict_8d
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_A, FOPI_JSON, FOPI_MASS, fit_fopi_exp_v1_slope

UC105_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_uc105_400ev"


class CoKrigingDeltaGP8D:
    """Multi-fidelity / Co-Kriging 8D GP: mu_uc(x) = mu_dan_28pt(x) + delta_gp_kpt(x)."""
    def __init__(self, gp_base: UniversalKriging8DEos, X_sub: np.ndarray, dy_sub: np.ndarray, err_sub: np.ndarray):
        self.gp_base = gp_base
        self.X = (X_sub - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
        self.dy = dy_sub
        self.m0 = float(np.mean(dy_sub))
        self.sf2 = max(float(np.var(dy_sub)), 1.0e-5)
        self.ls = np.full(BOUNDS_8D_EOS.shape[0], 0.85)
        self.nug = np.maximum(err_sub, 1.5e-3) ** 2 + 0.08 * self.sf2
        K = UniversalKriging8DEos._kern(self.X, self.X, self.sf2, self.ls) + np.diag(self.nug)
        self.K_inv = np.linalg.inv(K)
        self.alpha = self.K_inv @ (self.dy - self.m0)

    def predict(self, X_raw_q: np.ndarray):
        mu_b, v_b = self.gp_base.predict(X_raw_q)
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
        Ks = UniversalKriging8DEos._kern(Xq, self.X, self.sf2, self.ls)
        mu_d = self.m0 + Ks @ self.alpha
        v_d = np.maximum(0.0, self.sf2 - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks))
        return mu_b + mu_d, v_b + v_d


def main():
    surr = Fast8DEosSurrogate()
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    rows_dan = json.load(open(FOPI_8D_DIR / "fopi_8d_mdi_extracted_cache.json", "r", encoding="utf-8"))
    dan_by_name = {r["name"]: r for r in rows_dan}
    ch_dan_full = np.load(FOPI_8D_DIR / "mcmc8d_fopi_04_15_full.npy")
    specs = build_or_load_28_8d_specs(surr)

    b8.FOPI_8D_DIR = UC105_DIR
    rows_uc = []
    idx_in_28 = []
    for i, (tag, dm) in enumerate(specs):
        if all((UC105_DIR / f"{tag}_e{el:04d}_c2.integrate_ov1.json").exists() for el in ENERGIES_6):
            edict = {str(el): extract_8d_fopi_energy(tag, el, fopi_all[str(el)]) for el in ENERGIES_6}
            rows_uc.append({"name": tag, "theta8_eos": [float(x) for x in dm["theta8"]], "fopi": edict})
            idx_in_28.append(i)
    n_done = len(rows_uc)
    print(f"Loaded {n_done}/28 completed 6-energy 400-event u_c=1.05 design points.")

    # Build 187 FOPI targets
    ref_r = rows_dan[0]
    targets = []
    for el in ENERGIES_6:
        ek = str(el); fe = fopi_all[ek]; ref_e = ref_r["fopi"][ek]
        bv1_tot = max(sum(ref_e["baryon_v1"].values()), 1e-9)
        for sp in ("p", "d", "A3", "4He"):
            s_exp, e_exp = fit_fopi_exp_v1_slope(fe["v1_y0"][sp])
            om = 6.0 * (ref_e["baryon_v1"][sp] / bv1_tot)
            targets.append({"ek": ek, "elab": el, "obs_kind": "v1_slope", "sp": sp, "btag": "slope",
                            "exp": s_exp, "err": e_exp, "sys": max(0.04 * abs(s_exp), 0.012), "omega": float(np.clip(om, 0.15, 4.0))})
        bv2_tot = max(sum(sum(d.values()) for d in ref_e["baryon_v2"].values()), 1e-9)
        for sp in ("p", "d", "t"):
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                btag = f"u{b_i:02d}"; b_sh = ref_e["baryon_v2"][sp].get(btag, 0.0)
                if b_sh <= 1e-6: continue
                v_exp, e_exp = float(ep["v2"]), float(ep["err"])
                om = 10.0 * (b_sh / bv2_tot)
                targets.append({"ek": ek, "elab": el, "obs_kind": "v2_ut0", "sp": sp, "btag": btag,
                                "ut0": ut_c, "exp": v_exp, "err": max(e_exp, 0.004), "sys": max(0.05 * abs(v_exp), 0.0035),
                                "omega": float(np.clip(om, 0.06, 2.5))})

    X28 = np.array([r["theta8_eos"] for r in rows_dan], dtype=float)
    X_uc = np.array([r["theta8_eos"] for r in rows_uc], dtype=float)
    Y_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_dan])
    E_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan, np.nan])[1] or np.nan) for t in targets] for rf in rows_dan])
    Y_uc = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                      else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_uc])

    cokrig_list = []
    for j in range(len(targets)):
        gp_b = UniversalKriging8DEos(X28, Y_dan[:, j], E_dan[:, j])
        dy_sub = Y_uc[:, j] - Y_dan[idx_in_28, j]
        if np.all(np.isfinite(dy_sub)):
            cokrig_list.append((j, CoKrigingDeltaGP8D(gp_b, X_uc, dy_sub, E_dan[idx_in_28, j])))

    ey = np.array([t["exp"] for t in targets]); ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets]); om = np.array([t["omega"] for t in targets])
    s2_b = 4.35

    def lp_prelim(th: np.ndarray) -> np.ndarray:
        inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb): return out
        tb = th[inb]
        _, _, s1 = surr.eval_snm_batch(tb); _, s2 = surr.eval_esym_batch(tb)
        st = s1 & s2; ok = np.where(inb)[0][st]
        if len(ok) == 0: return out
        ts = tb[st]
        ll = -0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
        for j, cgp in cokrig_list:
            mu, vg = cgp.predict(ts)
            var = vg + s2_b * ev0[j]
            ll -= 0.5 * om[j] * (((mu - ey[j]) ** 2) / var + np.log(var))
        out[ok] = ll
        return out

    ch_uc_pre = run_mcmc_8d(lp_prelim, n_walkers=96, n_steps=1600, burn=550, seed=209501)
    st_pre = stat_dict_8d(ch_uc_pre)
    print("=== Preliminary Batch-1 Co-Kriged u_c = 1.05 8D Posterior ===")
    for nm in PARAM_NAMES_8D:
        s = st_pre[nm]
        print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    # Figure 1: 6-Energy Direct Flow Comparison (v1 top 6 panels + v2 bottom 6 panels -> 4x3 grid!)
    fig, axes = plt.subplots(4, 3, figsize=(16.0, 16.4))
    fig.subplots_adjust(left=0.060, right=0.985, top=0.900, bottom=0.045, wspace=0.17, hspace=0.28)
    fig.suptitle(
        rf"FOPI Au+Au ($0.4\text{{–}}1.5\;A$GeV, $0.25<b_0<0.45$) Batch-1 Live Flow Comparison ($u_c=1.05$ vs. Danielewicz-Only, 400 Events/Energy)"
        "\n"
        r"Rows 1–2: Directed Flow $v_1(y_0)$ ($p,d,A=3,^4\mathrm{He}$) | Rows 3–4: Midrapidity Squeeze-Out $v_2(u_{t0})$ ($p,d,t,\;|y_0|<0.40$)",
        fontsize=11.0, fontweight="bold", y=0.976,
    )
    rng = np.random.default_rng(77)
    sub_pre = ch_uc_pre[rng.choice(len(ch_uc_pre), 250, replace=False)]
    r_uc_anc = rows_uc[0]           # anc0_chieft_gbd with u_c = 1.05 (400 events)
    r_dn_anc = dan_by_name[r_uc_anc["name"]]

    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("A3", "$A=3$", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax1 = axes[idx_e // 3, idx_e % 3]
        ax1.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.70, zorder=0)
        ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax1.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v1:
            ep = fe["v1_y0"][sp][::2]
            ax1.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.008) for p in ep],
                         fmt=mk, ms=4.6, color=col, mfc="white", mew=1.3, capsize=1.6, zorder=6)
            c_uc = np.array(r_uc_anc["fopi"][ek]["v1_curve"][sp]); c_dn = np.array(r_dn_anc["fopi"][ek]["v1_curve"][sp])
            ax1.plot(c_dn[:, 0], c_dn[:, 1], color=col, ls=":", lw=1.65, alpha=0.85)
            ax1.plot(c_uc[:, 0], c_uc[:, 1], color=col, ls="--", lw=1.85, alpha=0.92)
            yg = c_uc[:, 0]
            md_c, lo_c, hi_c = [], [], []
            for ky in range(len(yg)):
                gp_b = UniversalKriging8DEos(X28, np.array([r["fopi"][ek]["v1_curve"][sp][ky][1] for r in rows_dan]), np.full(28, 0.004))
                dy_s = np.array([r["fopi"][ek]["v1_curve"][sp][ky][1] for r in rows_uc]) - np.array([rows_dan[k]["fopi"][ek]["v1_curve"][sp][ky][1] for k in idx_in_28])
                mj, _ = CoKrigingDeltaGP8D(gp_b, X_uc, dy_s, np.full(n_done, 0.004)).predict(sub_pre)
                lo_c.append(float(np.percentile(mj, 16))); md_c.append(float(np.percentile(mj, 50))); hi_c.append(float(np.percentile(mj, 84)))
            ax1.fill_between(yg, lo_c, hi_c, color=col, alpha=0.20)
            ax1.plot(yg, md_c, color=col, ls="-", lw=2.25)
        ax1.set_title(rf"$v_1(y_0)$ — FOPI ${el/1000.0:.1f}\;A$GeV", fontweight="bold")
        ax1.set_xlabel(r"$y_0 = y_{\rm cm}/y_{\rm proj}$"); ax1.set_xlim(-1.06, 1.06); ax1.set_ylim(-0.82, 0.82); ax1.grid(alpha=0.22)
        if idx_e % 3 == 0: ax1.set_ylabel(r"Directed Flow $v_1(y_0)$")

        ax2 = axes[2 + idx_e // 3, idx_e % 3]
        ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, dn_l, uc_l, lo_l, md_l, hi_l = [], [], [], [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                v_uc = r_uc_anc["fopi"][ek]["v2_ut0"][sp].get(bt, [None])[0]
                v_dn = r_dn_anc["fopi"][ek]["v2_ut0"][sp].get(bt, [None])[0]
                if v_uc is None or v_dn is None: continue
                yv28 = np.array([r["fopi"][ek]["v2_ut0"][sp].get(bt, [np.nan])[0] or np.nan for r in rows_dan])
                ev28 = np.array([r["fopi"][ek]["v2_ut0"][sp].get(bt, [np.nan, 0.004])[1] or 0.004 for r in rows_dan])
                yv_u = np.array([r["fopi"][ek]["v2_ut0"][sp].get(bt, [np.nan])[0] or np.nan for r in rows_uc])
                if not (np.all(np.isfinite(yv28)) and np.all(np.isfinite(yv_u))): continue
                mj, _ = CoKrigingDeltaGP8D(UniversalKriging8DEos(X28, yv28, ev28), X_uc, yv_u - yv28[idx_in_28], ev28[idx_in_28]).predict(sub_pre)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                dn_l.append(v_dn); uc_l.append(v_uc)
                lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            ax2.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.7, zorder=6)
            ax2.plot(ux_l, dn_l, color=col, ls=":", lw=1.65, alpha=0.85)
            ax2.plot(ux_l, uc_l, color=col, ls="--", lw=1.85, alpha=0.92)
            ax2.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22)
            ax2.plot(ux_l, md_l, color=col, ls="-", lw=2.3)
        ax2.set_title(rf"$v_2(u_{{t0}})$ — FOPI ${el/1000.0:.1f}\;A$GeV", fontweight="bold")
        ax2.set_xlabel(r"$u_{t0} = (p_T/m)/u_{\rm proj}$"); ax2.set_xlim(0.22, 1.00); ax2.set_ylim(-0.22, 0.035); ax2.grid(alpha=0.22)
        if idx_e % 3 == 0: ax2.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$")

    h_leg = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.3, ls="none", ms=5.5, label="FOPI $p$"),
        Line2D([0], [0], color="#1d4ed8", marker="s", mfc="white", mew=1.3, ls="none", ms=5.5, label="FOPI $d$"),
        Line2D([0], [0], color="#dc2626", marker="^", mfc="white", mew=1.3, ls="none", ms=5.5, label="FOPI $t$ / $A=3$"),
        Line2D([0], [0], color="#7c3aed", marker="D", mfc="white", mew=1.3, ls="none", ms=5.3, label="FOPI $^4$He ($v_1$)"),
        Patch(facecolor="#dc2626", alpha=0.26, label=rf"Prelim. $u_c=1.05$ 8D Posterior ({n_done}/28 pts, solid + 68% CI)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.9, label=r"Direct 400-ev $\chi$EFT Anchor ($u_c=1.05$)"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.7, label=r"Direct 400-ev $\chi$EFT Anchor (Danielewicz-Only)"),
    ]
    fig.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, 0.944), ncol=4, fontsize=8.4, frameon=True)
    save_fig(fig, "fopi_8d_uc105_batch1_flow_comparison.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=210)
    plt.close(fig)

    # Figure 2: Preliminary 8x8 Corner Plot (u_c = 1.05 Batch-1 Co-Kriged vs Completed 28-pt Danielewicz-Only)
    ndim = 8
    figc, axc = plt.subplots(ndim, ndim, figsize=(16.5, 15.8))
    figc.subplots_adjust(left=0.055, right=0.985, top=0.888, bottom=0.052, wspace=0.10, hspace=0.12)
    figc.suptitle(
        rf"Preliminary Batch-1+ ({n_done}/28 Design Points, 400 Events/Energy) 8D Corner Plot: $u_c=1.05$ vs. Danielewicz-Only"
        "\n"
        r"Co-Kriged $\Delta$-GP Posterior Over FOPI $0.4\text{–}1.5\;A$GeV (187 Thermal Flow Targets)",
        fontsize=11.0, fontweight="bold", y=0.976,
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
                ax.hist(ch_dan_full[:, i], bins=bins, density=True, histtype="step", lw=1.8, ls="--", color="#0284c7")
                ax.hist(ch_uc_pre[:, i], bins=bins, density=True, color="#dc2626", alpha=0.34)
                ax.hist(ch_uc_pre[:, i], bins=bins, density=True, histtype="step", lw=2.1, color="#991b1b")
                s = st_pre[PARAM_NAMES_8D[i]]; f = fmts[i]
                ax.set_title(f"{PARAM_LABELS_8D[i].split('[')[0].strip()}=${s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=7.7, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_uc_pre[:, j], ch_uc_pre[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                hd, x1, y1 = np.histogram2d(ch_dan_full[:, j], ch_dan_full[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hd.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hd.T, levels=[0.24 * hd.max()], colors=["#0284c7"], linewidths=1.6, linestyles=["--"])
                ax.plot([st_pre[PARAM_NAMES_8D[j]]["median"]], [st_pre[PARAM_NAMES_8D[i]]["median"]], marker="*", ms=8.0, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(PARAM_LABELS_8D[i])
            ax.grid(alpha=0.20)
    hc = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=rf"Prelim. $u_c=1.05$ Danielewicz$\leftrightarrow$UrQMD ({n_done}/28 pts)"),
        Line2D([0], [0], color="#0284c7", ls="--", lw=1.9, label="Completed 28-Point Danielewicz-Only 8D Posterior"),
    ]
    figc.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.50, 0.938), ncol=2, fontsize=9.0, frameon=True)
    save_fig(figc, "fopi_8d_uc105_batch1_prelim_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=210)
    plt.close(figc)
    print("Saved live Batch-1 flow comparison and preliminary corner plot.")


if __name__ == "__main__":
    main()
