#!/usr/bin/env python3
"""
Remake 8D Corner Plot (Full + Clusters-Only + Prior vs. Completed 28-pt Danielewicz-Only)
and 6-Panel Extracted EoS / Symmetry Energy / MDI Mean-Field Figure Using All Currently
Completed 6-Energy 400-Event u_c = 1.05 Design Points (Batches 1-3: 21+/28 Points, Zero GPU Usage).
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_uc105_interim")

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
    BOUNDS_8D_EOS, EPS2_LAM, FOPI_8D_DIR, PARAM_LABELS_8D, PARAM_NAMES_8D,
    PRIOR_8D_MU, PRIOR_8D_SD, Fast8DEosSurrogate, UniversalKriging8DEos, build_or_load_28_8d_specs,
)
from hades_eos_utils import save_fig
from plot_extracted_8d_eos_esym_and_mdi import eval_mstar_curve
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from plot_uc105_batch1_live_preview import UC105_DIR
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import (
    ENERGIES_6, eval_optical_potential_mev, extract_8d_fopi_energy, run_mcmc_8d, stat_dict_8d,
)
from run_and_plot_joint_hades_fopi_5d_bayesian import BatchedGPSet, FOPI_JSON, fit_fopi_exp_v1_slope


def main():
    surr = Fast8DEosSurrogate()
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    rows_dan = json.load(open(FOPI_8D_DIR / "fopi_8d_mdi_extracted_cache.json", "r", encoding="utf-8"))
    ch_dan = np.load(FOPI_8D_DIR / "mcmc8d_fopi_04_15_full.npy")
    specs = build_or_load_28_8d_specs(surr)

    b8.FOPI_8D_DIR = UC105_DIR
    rows_uc, idx_in_28 = [], []
    for i, (tag, dm) in enumerate(specs):
        if all((UC105_DIR / f"{tag}_e{el:04d}_c2.integrate_ov1.json").exists() for el in ENERGIES_6):
            edict = {str(el): extract_8d_fopi_energy(tag, el, fopi_all[str(el)]) for el in ENERGIES_6}
            rows_uc.append({"name": tag, "theta8_eos": [float(x) for x in dm["theta8"]], "fopi": edict})
            idx_in_28.append(i)
    n_done = len(rows_uc)
    print(f"Loaded {n_done}/28 completed 6-energy 400-event u_c=1.05 design points ({6*n_done}/168 runs).")

    ref_r = rows_dan[0]
    targets = []
    for el in ENERGIES_6:
        ek = str(el); fe = fopi_all[ek]; ref_e = ref_r["fopi"][ek]
        bv1_tot = max(sum(ref_e["baryon_v1"].values()), 1e-9)
        for sp in ("p", "d", "A3", "4He"):
            s_exp, e_exp = fit_fopi_exp_v1_slope(fe["v1_y0"][sp])
            om = 6.0 * (ref_e["baryon_v1"][sp] / bv1_tot)
            targets.append({"ek": ek, "obs_kind": "v1_slope", "sp": sp, "btag": "slope",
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
                targets.append({"ek": ek, "obs_kind": "v2_ut0", "sp": sp, "btag": btag,
                                "exp": v_exp, "err": max(e_exp, 0.004), "sys": max(0.05 * abs(v_exp), 0.0035),
                                "omega": float(np.clip(om, 0.06, 2.5))})

    X28 = np.array([r["theta8_eos"] for r in rows_dan], dtype=float)
    X_uc = np.array([r["theta8_eos"] for r in rows_uc], dtype=float)
    Y_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_dan])
    E_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan, np.nan])[1] or np.nan) for t in targets] for rf in rows_dan])
    Y_uc = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                      else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_uc])

    ey = np.array([t["exp"] for t in targets]); ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets]); om = np.array([t["omega"] for t in targets])
    s2_birge_uc = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y_uc - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om))))
    s2_birge_dn = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y_dan - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om))))
    print(f"Empirical Birge s^2: u_c=1.05 ({n_done}/28 pts) = {s2_birge_uc:.3f} vs. Danielewicz-Only (28/28) = {s2_birge_dn:.3f}")

    # Fit the 187 ARD GPs ONCE and evaluate both Full and Clusters-Only via vectorized BatchedGPSet
    gps_all = [(j, UniversalKriging8DEos(X_uc, Y_uc[:, j], E_dan[idx_in_28, j]))
               for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y_uc[:, j])) >= 14]
    bset_full = BatchedGPSet(gps_all, BOUNDS_8D_EOS, ey, s2_birge_uc * ev0, om)

    idx_np = [j for j, t in enumerate(targets) if t["sp"] != "p"]
    om_np, ey_np, ev_np = om[idx_np], ey[idx_np], ev0[idx_np]
    s2_np = max(1.0, float(np.min(np.nansum(om_np[None, :] * ((Y_uc[:, idx_np] - ey_np[None, :]) ** 2) / ev_np[None, :], axis=1) / np.sum(om_np))))
    gps_np = [(j, gp) for j, gp in gps_all if targets[j]["sp"] != "p"]
    bset_np = BatchedGPSet(gps_np, BOUNDS_8D_EOS, ey, s2_np * ev0, om)

    def make_bset_lp(bset):
        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb): return out
            tb = th[inb]
            _, _, s1 = surr.eval_snm_batch(tb); _, s2 = surr.eval_esym_batch(tb)
            st = s1 & s2; ok = np.where(inb)[0][st]
            if len(ok) == 0: return out
            ts = tb[st]
            out[ok] = -0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1) + bset.log_like(ts)
            return out
        return lp

    # Fast exact rejection sampling of thermodynamically-stable prior in < 0.05s
    rng_p = np.random.default_rng(310001)
    pr_raw = BOUNDS_8D_EOS[:, 0] + rng_p.uniform(size=(180000, 8)) * (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    lp_pr = -0.5 * np.sum(((pr_raw - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
    keep_g = np.log(rng_p.uniform(size=len(pr_raw))) < (lp_pr - np.max(lp_pr))
    cand_p = pr_raw[keep_g]
    _, _, sp1 = surr.eval_snm_batch(cand_p); _, sp2 = surr.eval_esym_batch(cand_p)
    ch_pr = cand_p[sp1 & sp2]

    ch_f = run_mcmc_8d(make_bset_lp(bset_full), n_walkers=96, n_steps=1400, burn=450, seed=310102)
    ch_dt = run_mcmc_8d(make_bset_lp(bset_np), n_walkers=96, n_steps=1400, burn=450, seed=310202)
    st_f = stat_dict_8d(ch_f)
    st_dt = stat_dict_8d(ch_dt)
    st_dan = stat_dict_8d(ch_dan)
    print("\n=== Parameter Comparison (%d/28 Completed Points) ===" % n_done)
    for nm in PARAM_NAMES_8D:
        s1, s2, sd = st_f[nm], st_dt[nm], st_dan[nm]
        print(f"  {nm:12s} | u_c=1.05 Full: {s1['median']:8.3f} (+{s1['err_hi']:.3f}/-{s1['err_lo']:.3f})"
              f" | Clusters-Only: {s2['median']:8.3f} (+{s2['err_hi']:.3f}/-{s2['err_lo']:.3f})"
              f" | Dan-28pt: {sd['median']:8.3f}")

    # Figure 1: Full 8x8 Corner Plot (Direct 21-pt u_c=1.05 Full + Clusters-Only + Dan-Only 28-pt + Prior)
    ndim = 8
    figc, axc = plt.subplots(ndim, ndim, figsize=(16.8, 16.0))
    figc.subplots_adjust(left=0.055, right=0.985, top=0.888, bottom=0.052, wspace=0.10, hspace=0.12)
    figc.suptitle(
        rf"FOPI Au+Au ($0.4\text{{–}}1.5\;A$GeV) Interim 8D Bayesian Corner Plot ({n_done}/28 Design Points = {6*n_done}/168 400-Event Runs)"
        "\n"
        r"Standalone $u_c=1.05$ Danielewicz$\leftrightarrow$UrQMD Posterior (Full & Clusters-Only) vs. Completed 28-Point Danielewicz-Only",
        fontsize=10.9, fontweight="bold", y=0.977,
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
                ax.hist(ch_pr[:, i], bins=bins, density=True, histtype="step", lw=1.35, ls=":", color="#64748b")
                ax.hist(ch_dan[:, i], bins=bins, density=True, histtype="step", lw=1.8, ls="--", color="#0284c7")
                ax.hist(ch_dt[:, i], bins=bins, density=True, histtype="step", lw=1.75, ls="-.", color="#7c3aed")
                ax.hist(ch_f[:, i], bins=bins, density=True, color="#dc2626", alpha=0.33)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", lw=2.15, color="#991b1b")
                s = st_f[PARAM_NAMES_8D[i]]; f = fmts[i]
                ax.set_title(f"{PARAM_LABELS_8D[i].split('[')[0].strip()}=${s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=7.7, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_f[:, j], ch_f[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                hd, x1, y1 = np.histogram2d(ch_dan[:, j], ch_dan[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hd.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hd.T, levels=[0.24 * hd.max()], colors=["#0284c7"], linewidths=1.55, linestyles=["--"])
                hdt, x2, y2 = np.histogram2d(ch_dt[:, j], ch_dt[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hdt.max() > 0:
                    ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), hdt.T, levels=[0.26 * hdt.max()], colors=["#7c3aed"], linewidths=1.4, linestyles=["-."])
                ax.plot([st_f[PARAM_NAMES_8D[j]]["median"]], [st_f[PARAM_NAMES_8D[i]]["median"]], marker="*", ms=8.0, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(PARAM_LABELS_8D[i])
            ax.grid(alpha=0.20)
    hc = [
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=rf"$u_c=1.05$ Full ($p+d+t+^3\mathrm{{He}}+^4\mathrm{{He}}$, {n_done}/28 pts)"),
        Line2D([0], [0], color="#7c3aed", ls="-.", lw=1.8, label=rf"$u_c=1.05$ Clusters-Only (No Protons, {n_done}/28 pts)"),
        Line2D([0], [0], color="#0284c7", ls="--", lw=1.9, label="Danielewicz-Only Full (28/28 pts)"),
        Line2D([0], [0], color="#64748b", ls=":",  lw=1.5, label=r"Thermodynamically Stable $\chi$EFT Prior"),
    ]
    figc.legend(handles=hc, loc="upper center", bbox_to_anchor=(0.50, 0.938), ncol=4, fontsize=8.6, frameon=True)
    save_fig(figc, "fopi_8d_uc105_21of28_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=215)
    plt.close(figc)

    # Figure 2: 6-Panel Extracted EoS, Symmetry Energy, and MDI Mean-Field
    rng = np.random.default_rng(202612)
    sub_f = ch_f[rng.choice(len(ch_f), 600, replace=False)]
    sub_dt = ch_dt[rng.choice(len(ch_dt), 600, replace=False)]
    sub_dn = ch_dan[rng.choice(len(ch_dan), 600, replace=False)]
    e_f, p_f, _ = surr.eval_snm_batch(sub_f)
    e_dt, p_dt, _ = surr.eval_snm_batch(sub_dt)
    e_dn, p_dn, _ = surr.eval_snm_batch(sub_dn)
    u_g = surr.u_grid
    i15, i2, i25, i3 = [int(np.argmin(np.abs(u_g - v))) for v in (1.5, 2.0, 2.5, 3.0)]

    print(f"\n=== EoS Summary ({n_done}/28 Direct GP) ===")
    print(f"  P(1.5n0) = {np.median(p_f[:,i15]):.2f}, P(2.0n0) = {np.median(p_f[:,i2]):.2f} (+{np.percentile(p_f[:,i2],84)-np.median(p_f[:,i2]):.2f}/-{np.median(p_f[:,i2])-np.percentile(p_f[:,i2],16):.2f}), "
          f"P(2.5n0) = {np.median(p_f[:,i25]):.2f} (+{np.percentile(p_f[:,i25],84)-np.median(p_f[:,i25]):.2f}/-{np.median(p_f[:,i25])-np.percentile(p_f[:,i25],16):.2f}), "
          f"P(3.0n0) = {np.median(p_f[:,i3]):.2f} MeV/fm^3")
    print(f"  Clusters-Only: K0 = {np.median(sub_dt[:,0]):.1f}, P(2.0n0) = {np.median(p_dt[:,i2]):.2f}, P(2.5n0) = {np.median(p_dt[:,i25]):.2f} MeV/fm^3")

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.6, "axes.labelsize": 9.2,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.6))
    fig.subplots_adjust(left=0.052, right=0.955, top=0.885, bottom=0.068, wspace=0.22, hspace=0.27)
    fig.suptitle(
        rf"Interim $u_c=1.05$ ({n_done}/28 Design Points = {6*n_done}/168 Runs) Extracted 8D EoS, Symmetry Energy & MDI Mean-Field"
        "\n"
        rf"$K_0={np.median(sub_f[:,0]):.1f}^{{+{np.percentile(sub_f[:,0],84)-np.median(sub_f[:,0]):.1f}}}_{{-{np.median(sub_f[:,0])-np.percentile(sub_f[:,0],16):.1f}}}$ MeV, "
        rf"$Q_0={np.median(sub_f[:,1]):.0f}$ MeV, $P(2n_0)={np.median(p_f[:,i2]):.2f}$ MeV/fm$^3$ (vs. {np.median(p_dn[:,i2]):.2f} Dan.-Only), "
        rf"$m^*_0/m_N={np.median(sub_f[:,2]):.3f}$, $\Lambda_0={np.median(sub_f[:,3]):.3f}$ GeV, "
        rf"$\kappa_{{\rm md}}={np.median(sub_f[:,4]):.2f}$, $L={np.median(sub_f[:,6]):.1f}$ MeV",
        fontsize=10.7, fontweight="bold", y=0.974,
    )

    ax = axes[0, 0]
    e_sm, _, _ = surr.eval_snm_batch(np.array([[215.0, -436.3, 0.7505, 0.560, 0.0, 0.0, 93.0, -18.0]]))
    e_hm, _, _ = surr.eval_snm_batch(np.array([[380.0, +254.3, 0.7505, 0.560, 0.0, 0.0, 93.0, -18.0]]))
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax.fill_between(u_g, np.percentile(e_f, 2.5, axis=0), np.percentile(e_f, 97.5, axis=0), color="#fca5a5", alpha=0.26, label=r"$u_c=1.05$ Full 95% CI")
    ax.fill_between(u_g, np.percentile(e_f, 16, axis=0), np.percentile(e_f, 84, axis=0), color="#dc2626", alpha=0.38, label=r"$u_c=1.05$ Full 68% CI")
    ax.plot(u_g, np.percentile(e_f, 50, axis=0), color="#991b1b", ls="-", lw=2.45, label=rf"$u_c=1.05$ Full Median ({n_done}/28)")
    ax.plot(u_g, np.percentile(e_dn, 50, axis=0), color="#0284c7", ls="--", lw=2.15, label="Danielewicz-Only Median (28/28)")
    ax.plot(u_g, np.percentile(e_dt, 50, axis=0), color="#7c3aed", ls="-.", lw=1.95, label=r"$u_c=1.05$ Clusters-Only Median")
    ax.plot(u_g, e_sm[0], color="#0f766e", ls=":", lw=1.55, alpha=0.85, label="Soft SM ($K_0=215$ MeV)")
    ax.plot(u_g, e_hm[0], color="#475569", ls=":", lw=1.65, alpha=0.85, label="Stiff HM ($K_0=380$ MeV)")
    ax.plot([1.0], [-16.0], marker="o", ms=5.8, color="#111827", zorder=6)
    ax.set_title(r"(a) Symmetric Matter Binding Energy $E_{\rm SNM}/A(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm SNM}/A - m_N$ [MeV]")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(-20.0, 95.0); ax.legend(fontsize=7.3, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Constraint")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.25, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 2.5, axis=0), np.percentile(p_f[:, mu], 97.5, axis=0), color="#fca5a5", alpha=0.25, label=r"$u_c=1.05$ Full 95% CI")
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 16, axis=0), np.percentile(p_f[:, mu], 84, axis=0), color="#dc2626", alpha=0.38,
                    label=rf"$u_c=1.05$ Full 68% CI ($P(2n_0)={np.median(p_f[:,i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_f[:, mu], 50, axis=0), color="#991b1b", ls="-", lw=2.45)
    ax.plot(u_g[mu], np.percentile(p_dn[:, mu], 50, axis=0), color="#0284c7", ls="--", lw=2.2,
            label=rf"Danielewicz-Only ($P(2n_0)={np.median(p_dn[:,i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="-.", lw=1.95,
            label=rf"$u_c=1.05$ Clusters-Only ($P(2n_0)={np.median(p_dt[:,i2]):.1f}$)")
    ax.set_title(r"(b) Symmetric Matter Pressure $P_{\rm SNM}(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 102.0); ax.legend(fontsize=7.3, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[0, 2]
    u_fine = np.linspace(0.40, 3.00, 48)
    es_f, _ = surr.eval_esym_batch(sub_f, u_fine)
    es_dt, _ = surr.eval_esym_batch(sub_dt, u_fine)
    es_dn, _ = surr.eval_esym_batch(sub_dn, u_fine)
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5], [19.5, 25.5, 30.2, 34.0, 37.0], [22.2, 28.8, 33.8, 39.2, 44.5],
                    color="#f59e0b", alpha=0.25, label=r"N$^3$LO $\chi$EFT $E_{\rm sym}$ Band")
    ax.fill_between(u_fine, np.percentile(es_f, 2.5, axis=0), np.percentile(es_f, 97.5, axis=0), color="#fca5a5", alpha=0.24, label=r"$u_c=1.05$ Full 95% CI")
    ax.fill_between(u_fine, np.percentile(es_f, 16, axis=0), np.percentile(es_f, 84, axis=0), color="#dc2626", alpha=0.36,
                    label=rf"$u_c=1.05$ Full 68% CI ($L={np.median(sub_f[:,6]):.1f}$ MeV)")
    ax.plot(u_fine, np.percentile(es_f, 50, axis=0), color="#991b1b", ls="-", lw=2.45)
    ax.plot(u_fine, np.percentile(es_dn, 50, axis=0), color="#0284c7", ls="--", lw=2.15,
            label=rf"Danielewicz-Only ($L={np.median(sub_dn[:,6]):.1f}$ MeV)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="-.", lw=1.95,
            label=rf"$u_c=1.05$ Clusters-Only ($L={np.median(sub_dt[:,6]):.1f}$ MeV)")
    ax.errorbar([0.65], [25.4], yerr=[1.1], fmt="s", ms=5.8, color="#0f766e", capsize=3.0, label=r"IAS Nuclear Masses ($0.65\,n_0$)")
    ax.errorbar([2.00], [51.0], yerr=[7.0], fmt="D", ms=6.2, color="#1e293b", capsize=3.5, label=r"ASY-EOS Flow ($2.0\,n_0$)")
    ax.set_title(r"(c) Extracted Symmetry Energy $E_{\rm sym}(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(12.0, 95.0); ax.legend(fontsize=7.3, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    p_g = np.linspace(0.001, 1.40, 36)
    sub_u = sub_f[:180]; sub_dnu = sub_dn[:180]
    for uv, col_u, lbl_u in [(1.0, "#0284c7", r"$n_B = 1.0\,n_0$"), (2.0, "#ea580c", r"$n_B = 2.0\,n_0$"), (2.5, "#dc2626", r"$n_B = 2.5\,n_0$")]:
        utot = eval_optical_potential_mev(sub_u, uv, p_g, surr)
        du_md = utot - utot[:, 0:1]
        ax.fill_between(p_g, np.percentile(du_md, 16, axis=0), np.percentile(du_md, 84, axis=0), color=col_u, alpha=0.22)
        ax.plot(p_g, np.percentile(du_md, 50, axis=0), color=col_u, ls="-", lw=2.3, label=f"$u_c=1.05$ $\\Delta U_{{\\rm md}}$ ({lbl_u})")
    utot_dn25 = eval_optical_potential_mev(sub_dnu, 2.5, p_g, surr)
    du_dn25 = utot_dn25 - utot_dn25[:, 0:1]
    ax.plot(p_g, np.percentile(du_dn25, 50, axis=0), color="#7c3aed", ls="--", lw=2.05, label=r"Danielewicz-Only $\Delta U_{\rm md}$ ($2.5\,n_0$)")
    gbd_ref = np.array([[240.0, -394.7, 0.7505, 0.560, 0.0, 0.0, 59.8, -51.3]])
    u_gbd25 = eval_optical_potential_mev(gbd_ref, 2.5, p_g, surr)[0]
    ax.plot(p_g, u_gbd25 - u_gbd25[0], color="#334155", ls=":", lw=2.0, label=r"Linear GBD ($\kappa_{\rm md}=0$) at $2.5\,n_0$")
    ax.set_title(r"(d) Momentum-Dependent Part $\Delta U_{\rm md}(n_B, p) = U(p) - U(0)$", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"$\Delta U_{\rm md}(n_B, p)$ [MeV]")
    ax.set_xlim(0.0, 1.40); ax.set_ylim(0.0, 165.0); ax.legend(fontsize=7.3, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for uv, col_u in [(0.5, "#0d9488"), (1.0, "#0284c7"), (1.5, "#7c3aed"), (2.0, "#ea580c"), (2.5, "#dc2626")]:
        utot = eval_optical_potential_mev(sub_u, uv, p_g, surr)
        ax.fill_between(p_g, np.percentile(utot, 16, axis=0), np.percentile(utot, 84, axis=0), color=col_u, alpha=0.18)
        ax.plot(p_g, np.percentile(utot, 50, axis=0), color=col_u, ls="-", lw=2.15, label=rf"$U_{{\rm tot}}({uv:.1f}\,n_0,\;p)$")
    ax.plot(p_g, np.percentile(utot_dn25, 50, axis=0), color="#111827", ls="--", lw=1.7, label=r"Dan.-Only $U_{\rm tot}(2.5\,n_0)$")
    hama_p = np.array([0.18, 0.30, 0.42, 0.55, 0.68, 0.82, 0.98, 1.15, 1.30])
    hama_u = np.array([-52.0, -40.0, -25.0, -8.0, +7.0, +18.0, +25.0, +28.0, +29.0])
    ax.errorbar(hama_p, hama_u, yerr=7.5, fmt="o", ms=5.0, color="#111827", mfc="white", mew=1.35, capsize=2.0,
                label=r"Hama Dirac $p+A$ ($1.0\,n_0$)")
    ax.set_title(r"(e) Total Single-Particle Mean-Field $U_{\rm tot}(n_B, p)$", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"$U_{\rm tot}(n_B, p)$ [MeV]")
    ax.set_xlim(0.0, 1.40); ax.set_ylim(-82.0, 145.0); ax.legend(fontsize=7.2, ncol=2, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[1, 2]
    u_ms = np.linspace(0.10, 3.00, 32)
    ms_mat = eval_mstar_curve(sub_u, u_ms, surr)
    ms_dn = eval_mstar_curve(sub_dnu, u_ms, surr)
    ms_gbd = eval_mstar_curve(gbd_ref, u_ms, surr)[0]
    ax.fill_between(u_ms, np.percentile(ms_mat, 16, axis=0), np.percentile(ms_mat, 84, axis=0), color="#dc2626", alpha=0.28)
    l1, = ax.plot(u_ms, np.percentile(ms_mat, 50, axis=0), color="#991b1b", ls="-", lw=2.4, label=r"$u_c=1.05$ $m^*(n_B, p_F)/m_N$ (68% CI)")
    ld, = ax.plot(u_ms, np.percentile(ms_dn, 50, axis=0), color="#7c3aed", ls="-.", lw=1.95, label=r"Dan.-Only $m^*(n_B, p_F)/m_N$")
    l2, = ax.plot(u_ms, ms_gbd, color="#334155", ls=":", lw=1.95, label=r"Linear GBD $m^*/m_N$ ($\kappa_{\rm md}=0$)")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"Effective Mass Ratio $m^*(n_B, p_F) / m_N$", color="#991b1b")
    ax.set_xlim(0.10, 3.00); ax.set_ylim(0.52, 1.02); ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    chi_m = np.maximum(0.25, 1.0 + sub_u[:, 5:6] * ((u_ms[None, :] ** 2 + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
    lam_m = sub_u[:, 3:4] * chi_m
    ax_r.fill_between(u_ms, np.percentile(lam_m, 16, axis=0), np.percentile(lam_m, 84, axis=0), color="#0284c7", alpha=0.18)
    l3, = ax_r.plot(u_ms, np.percentile(lam_m, 50, axis=0), color="#0284c7", ls="--", lw=2.2, label=r"$u_c=1.05$ Range $\Lambda(n_B)$ [GeV/$c$]")
    ax_r.set_ylabel(r"Lorentzian Momentum Scale $\Lambda(n_B)$ [GeV/$c$]", color="#0284c7")
    ax_r.set_ylim(0.35, 0.95)
    ax.set_title(r"(f) Saturating Effective Mass $m^*(n_B)/m_N$ & Scale $\Lambda(n_B)$", fontweight="bold")
    ax.legend(handles=[l1, ld, l2, l3], fontsize=7.1, loc="lower left")

    save_fig(fig, "fopi_8d_uc105_21of28_eos_esym_and_mdi.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_8d_uc105_21of28_corner.png and fopi_8d_uc105_21of28_eos_esym_and_mdi.png")


if __name__ == "__main__":
    main()
