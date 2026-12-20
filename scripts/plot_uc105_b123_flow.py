#!/usr/bin/env python3
"""
Fast Standalone 6-Energy FOPI Flow Comparison Using All Completed Batch 1 + Batch 2 + Batch 3
(+ Completed Batch 4) Design Points (22+/28 Points, Single-Threaded OpenBLAS + BatchedGPSet).
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_uc105_b123_flow")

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
    BOUNDS_8D_EOS, FOPI_8D_DIR, PRIOR_8D_MU, PRIOR_8D_SD,
    Fast8DEosSurrogate, UniversalKriging8DEos, build_or_load_28_8d_specs,
)
from hades_eos_utils import save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from plot_uc105_batch1_live_preview import UC105_DIR
import run_and_plot_fopi_8d_mdi_bayesian as b8
from run_and_plot_fopi_8d_mdi_bayesian import ENERGIES_6, extract_8d_fopi_energy, run_mcmc_8d
from run_and_plot_joint_hades_fopi_5d_bayesian import BatchedGPSet, FOPI_JSON, fit_fopi_exp_v1_slope


def main():
    surr = Fast8DEosSurrogate()
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    rows_dan = json.load(open(FOPI_8D_DIR / "fopi_8d_mdi_extracted_cache.json", "r", encoding="utf-8"))
    dan_by_name = {r["name"]: r for r in rows_dan}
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
    print(f"Loaded {n_done}/28 completed 6-energy points ({6*n_done}/168 runs).")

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
    E_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][1] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan, np.nan])[1] or np.nan) for t in targets] for rf in rows_dan])
    Y_uc = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                      else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_uc])
    Y_dan = np.array([[rf["fopi"][t["ek"]]["v1_slope"][t["sp"]][0] if t["obs_kind"] == "v1_slope"
                       else (rf["fopi"][t["ek"]]["v2_ut0"][t["sp"]].get(t["btag"], [np.nan])[0] or np.nan) for t in targets] for rf in rows_dan])

    ey = np.array([t["exp"] for t in targets]); ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets]); om = np.array([t["omega"] for t in targets])
    s2_uc = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y_uc - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om))))

    gps_all = [(j, UniversalKriging8DEos(X_uc, Y_uc[:, j], E_dan[idx_in_28, j]))
               for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y_uc[:, j])) >= 14]
    gp_map_uc = {j: gp for j, gp in gps_all}
    bset_full = BatchedGPSet(gps_all, BOUNDS_8D_EOS, ey, s2_uc * ev0, om)

    def lp(th: np.ndarray) -> np.ndarray:
        inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb): return out
        tb = th[inb]
        _, _, s1 = surr.eval_snm_batch(tb); _, s2 = surr.eval_esym_batch(tb)
        st = s1 & s2; ok = np.where(inb)[0][st]
        if len(ok) == 0: return out
        ts = tb[st]
        out[ok] = -0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1) + bset_full.log_like(ts)
        return out

    ch_uc = run_mcmc_8d(lp, n_walkers=96, n_steps=1300, burn=420, seed=310102)
    rng = np.random.default_rng(77)
    sub_uc = ch_uc[rng.choice(len(ch_uc), 260, replace=False)]
    sub_dn = ch_dan[rng.choice(len(ch_dan), 260, replace=False)]

    fig, axes = plt.subplots(4, 3, figsize=(16.0, 16.4))
    fig.subplots_adjust(left=0.060, right=0.985, top=0.900, bottom=0.045, wspace=0.17, hspace=0.28)
    fig.suptitle(
        rf"FOPI Au+Au ($0.4\text{{–}}1.5\;A$GeV) Standalone {n_done}/28-Point (Batches 1+2+3+) Posterior Flow Comparison"
        "\n"
        r"Solid + Band: $u_c=1.05$ 8D Posterior | Dashed: Completed 28-pt Danielewicz-Only 8D Posterior",
        fontsize=11.0, fontweight="bold", y=0.976,
    )
    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("A3", "$A=3$", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]

    # Fast ordinary ridge-free RBF/Matern interpolator for curve points to avoid 500 extra L-BFGS fits
    ls_fix = np.full(8, math.exp(0.40) if "math" in globals() else float(np.exp(0.40)))
    X_uc_n = (X_uc - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    X_dn_n = (X28 - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    sub_uc_n = (sub_uc - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    sub_dn_n = (sub_dn - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    K_uc_inv = np.linalg.inv(UniversalKriging8DEos._kern(X_uc_n, X_uc_n, 1.0, ls_fix) + 0.015 * np.eye(n_done))
    K_dn_inv = np.linalg.inv(UniversalKriging8DEos._kern(X_dn_n, X_dn_n, 1.0, ls_fix) + 0.015 * np.eye(len(X28)))
    W_uc = UniversalKriging8DEos._kern(sub_uc_n, X_uc_n, 1.0, ls_fix) @ K_uc_inv
    W_dn = UniversalKriging8DEos._kern(sub_dn_n, X_dn_n, 1.0, ls_fix) @ K_dn_inv

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax1 = axes[idx_e // 3, idx_e % 3]
        ax1.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.70, zorder=0)
        ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax1.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v1:
            ep = fe["v1_y0"][sp][::2]
            ax1.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.008) for p in ep],
                         fmt=mk, ms=4.6, color=col, mfc="white", mew=1.3, capsize=1.6, zorder=6)
            yg = np.array(rows_uc[0]["fopi"][ek]["v1_curve"][sp])[:, 0]
            Y_c_uc = np.array([[r["fopi"][ek]["v1_curve"][sp][ky][1] for ky in range(len(yg))] for r in rows_uc])
            Y_c_dn = np.array([[r["fopi"][ek]["v1_curve"][sp][ky][1] for ky in range(len(yg))] for r in rows_dan])
            m0_u = np.mean(Y_c_uc, axis=0, keepdims=True); P_uc = m0_u + W_uc @ (Y_c_uc - m0_u)
            m0_d = np.mean(Y_c_dn, axis=0, keepdims=True); P_dn = m0_d + W_dn @ (Y_c_dn - m0_d)
            ax1.plot(yg, np.percentile(P_dn, 50, axis=0), color=col, ls="--", lw=1.75, alpha=0.88)
            ax1.fill_between(yg, np.percentile(P_uc, 16, axis=0), np.percentile(P_uc, 84, axis=0), color=col, alpha=0.22)
            ax1.plot(yg, np.percentile(P_uc, 50, axis=0), color=col, ls="-", lw=2.25)
        ax1.set_title(rf"$v_1(y_0)$ — FOPI ${el/1000.0:.1f}\;A$GeV", fontweight="bold")
        ax1.set_xlabel(r"$y_0 = y_{\rm cm}/y_{\rm proj}$"); ax1.set_xlim(-1.06, 1.06); ax1.set_ylim(-0.82, 0.82); ax1.grid(alpha=0.22)
        if idx_e % 3 == 0: ax1.set_ylabel(r"Directed Flow $v_1(y_0)$")

        ax2 = axes[2 + idx_e // 3, idx_e % 3]
        ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, dn_l, lo_l, md_l, hi_l = [], [], [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                # locate target index
                jt = next((j for j, t in enumerate(targets) if t["ek"] == ek and t["obs_kind"] == "v2_ut0" and t["sp"] == sp and t["btag"] == bt), None)
                if jt is None or jt not in gp_map_uc: continue
                mj_u, _ = gp_map_uc[jt].predict(sub_uc)
                yv_d = Y_dan[:, jt]
                m0d = float(np.mean(yv_d)); mj_d = m0d + W_dn @ (yv_d - m0d)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                dn_l.append(float(np.percentile(mj_d, 50)))
                lo_l.append(float(np.percentile(mj_u, 16))); md_l.append(float(np.percentile(mj_u, 50))); hi_l.append(float(np.percentile(mj_u, 84)))
            ax2.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.7, zorder=6)
            ax2.plot(ux_l, dn_l, color=col, ls="--", lw=1.75, alpha=0.88)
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
        Patch(facecolor="#dc2626", alpha=0.28, label=rf"$u_c=1.05$ 8D Posterior (Batches 1+2+3+, {n_done}/28 pts, solid + 68% CI)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.85, label="Completed 28-pt Danielewicz-Only 8D Posterior Median"),
    ]
    fig.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, 0.944), ncol=3, fontsize=8.5, frameon=True)
    save_fig(fig, "fopi_8d_uc105_b123_flow_comparison.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=210)
    plt.close(fig)
    print("Saved fopi_8d_uc105_b123_flow_comparison.png")


if __name__ == "__main__":
    main()
