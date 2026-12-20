#!/usr/bin/env python3
"""
Separate HADES Au+Au 1.23 AGeV Observable Figures from the Joint Multi-Energy
(HADES 1.23 AGeV + FOPI 1.0, 1.2, 1.5 AGeV) 5D Pure-EOS Bayesian Posterior
(Deterministic Signed Cooper-Frye `--cf-mode integrate`, leaving FOPI figures untouched):
  1. joint_hades_fopi_5d_hades_centrality.png : 3x3 HADES centrality flow (0-10%..30-40%)
  2. joint_hades_fopi_5d_hades_20_30_flow.png : 2x2 HADES 20-30% differential flow
                                                v2(p_T), v2(u_{t0})/A, v1(y_0), and v2(y_cm; p_T)
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_joint_hades_sep")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import load_fig9_midrap_v2_hep
from joint_hades_20_30_helper import _load_c20_30_grid, build_hades_20_30_multienergy_bridge
from plot_hades_5d_deterministic_cf_flow import compute_bands, get_or_sample_det_chains
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, CKS, CLBLS, CX, SP_STYLE
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010, score_posteriors_by_species
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d, build_18_deterministic_runs
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS
from run_fopi_1000_1200_1500_5d_design import FOPI_5D_DIR
from run_hades_5d_ksym_500ev_design import KSYM_DIR
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import UniversalKriging5DEos, assemble_18_wigner100_5d_runs

m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS


def plot_hades_centrality_from_joint(rows_det: list, ab: dict, ref: dict,
                                     sub_j_pdt: np.ndarray, sub_j_dt: np.ndarray,
                                     sub_h_pdt: np.ndarray, st_j: dict):
    b_jp = compute_bands(rows_det, sub_j_pdt)
    b_jd = compute_bands(rows_det, sub_j_dt)
    b_hp = compute_bands(rows_det, sub_h_pdt)

    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    exp_f10 = {"dv1_dy0": {}, "v2": {}}
    for fn, obs in [("figure_10_v1_centrality.yaml", "dv1_dy0"), ("figure_10_v2_centrality.yaml", "v2")]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue
            exp_f10[obs].setdefault(sp, {})["pt_06_09" if is_low else "pt_15_18"] = ent["points"]

    plt.rcParams.update({"font.size": 9.1, "axes.titlesize": 9.8, "axes.labelsize": 9.4,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 11.9), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.825, bottom=0.058, wspace=0.19, hspace=0.22)
    fig.suptitle(
        r"HADES Au+Au $1.23\;A$GeV Centrality Flow from JOINT HADES + FOPI ($1.0\text{–}1.5\;A$GeV) 5D Bayesian Posterior"
        "\n"
        rf"Joint Full Posterior: $K_0={st_j['K0_mev']['median']:.1f}$ MeV, $Q_0={st_j['Q0_mev']['median']:.0f}$ MeV, "
        rf"$m^*_0/m_N={st_j['mstar_ratio']['median']:.3f}$, $L={st_j['L_mev']['median']:.1f}$ MeV, "
        rf"$K_{{\rm sym}}={st_j['Ksym_mev']['median']:.0f}$ MeV (Deterministic Signed CF)",
        fontsize=11.0, fontweight="bold", y=0.973,
    )

    b_sh = {s: ab["models"]["ksym5d_best"]["baryon_profiles_20_30"][s]["baryon_th_tot"] for s in ("p", "d", "t")}
    sp_cols = [
        ("p", "Protons ($p, A=1$)",   r"$0.6<p_T<0.9$ GeV/$c$ ($u_{t0}=0.90$)"),
        ("d", "Deuterons ($d, A=2$)", r"$0.6<p_T<0.9$ GeV/$c$ ($u_{t0}=0.49$)"),
        ("t", "Tritons ($t, A=3$)",   r"$0.6<p_T<0.9$ ($u_{t0}=0.33$) & $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
    ]
    rows_cfg = [
        ("dv1_dy0",   r"Slope $dv_1 / dy_0|_{y_0=0}$ ($|y_0|<0.5$)",                "fig10_th"),
        ("v2",        r"Midrapidity $v_2|_{y_0=0}$ ($|y_{\rm cm}|<0.10$)",             "fig10_th"),
        ("d2v2_dy02", r"Thermal Curvature $\langle d^2 v_2/dy_0^2\rangle_{A\,dN}$", "th_int"),
    ]
    max_b_f10 = max(ref["fig10_baryon"]["c00_10"][s]["pt_06_09"] for s in ("p", "d", "t"))

    for r_i, (obs, ylbl, sec) in enumerate(rows_cfg):
        for c_i, (sp, sttl, wnote) in enumerate(sp_cols):
            ax = axes[r_i, c_i]
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for w_i, wt in enumerate(wtags):
                lo_p, md_p, hi_p = b_jp[sec][sp][wt][obs]
                lo_d, md_d, hi_d = b_jd[sec][sp][wt][obs]
                _, md_h, _ = b_hp[sec][sp][wt][obs]
                c_pdt = "#dc2626" if w_i == 0 else "#ea580c"
                c_dt = "#7c3aed" if w_i == 0 else "#0284c7"
                c_ho = "#059669" if w_i == 0 else "#0f766e"
                ax.fill_between(CX, lo_d, hi_d, color=c_dt, alpha=0.17, zorder=1)
                ax.plot(CX, md_d, color=c_dt, ls="--", lw=1.85, alpha=0.92, zorder=3)
                ax.fill_between(CX, lo_p, hi_p, color=c_pdt, alpha=0.28, zorder=2)
                ax.plot(CX, md_p, color=c_pdt, ls="-", lw=2.45, zorder=4)
                ax.plot(CX, md_h, color=c_ho, ls="-.", lw=1.80, alpha=0.92, zorder=3)

                if sec == "fig10_th" and sp in exp_f10[obs] and wt in exp_f10[obs][sp]:
                    pts = np.array(exp_f10[obs][sp][wt])
                    mk, ec = ("o", "#111827") if w_i == 0 else ("^", "#9a3412")
                    for k_c, ck in enumerate(CKS):
                        msz = 4.2 + 5.8 * np.sqrt(ref["fig10_baryon"][ck][sp][wt] / max(max_b_f10, 1e-9))
                        ax.errorbar([pts[k_c, 0]], [pts[k_c, 1]], yerr=[max(pts[k_c, 2], 0.004)], fmt=mk, ms=msz,
                                    color=ec, mfc=("white" if w_i == 1 else ec), mew=1.4, capsize=2.6, zorder=6)
            if sec == "th_int":
                ev, ee = ab["exp_th_20_30"][sp][obs]
                msz_st = 9.0 + 5.5 * np.sqrt(b_sh[sp] / max(b_sh["p"], 1e-9))
                ax.errorbar([25.0], [ev], yerr=[max(ee, 0.02)], fmt="*", ms=msz_st, color="#111827",
                            mfc="#fbbf24", mew=1.2, capsize=3.0, zorder=7)
            if r_i == 0:
                ax.set_title(f"{sttl}\n{wnote}", fontweight="bold", color="#0f172a", fontsize=9.4)
            if r_i == 2:
                ax.set_title(r"Thermal Integral $0.20 \leq u_{t0} < 1.0,\;|y_0| < 0.50$", fontsize=8.5, color="#334155")
                ax.set_xlabel("HADES Centrality Class")
            if c_i == 0:
                ax.set_ylabel(ylbl)
            ax.set_xticks(CX); ax.set_xticklabels(CLBLS); ax.set_xlim(0.0, 40.0); ax.grid(alpha=0.25)

    handles = [
        Line2D([0], [0], color="#111827", marker="o", ls="none", ms=6.8, label=r"HADES Data $0.6<p_T<0.9$ (size $\propto A\cdot dN$)"),
        Line2D([0], [0], color="#9a3412", marker="^", mfc="white", mew=1.4, ls="none", ms=6.5, label=r"HADES Triton $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="none", ms=11.0, label=r"HADES Thermal $\langle v_2''\rangle_{A\,dN}$ (20–30%)"),
        Patch(facecolor="#dc2626", alpha=0.30, label=r"Joint HADES+FOPI Full ($p$+clusters) 68% CI + Median"),
        Patch(facecolor="#7c3aed", alpha=0.20, label=r"Joint HADES+FOPI No-Protons ($d+t+^3$He+$^4$He) 68% CI + Median"),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.85, label=r"HADES-Only ($1.23\;A$GeV) Posterior Median"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.916), ncol=3, fontsize=8.1, frameon=True)
    save_fig(fig, "joint_hades_fopi_5d_hades_centrality.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved joint_hades_fopi_5d_hades_centrality.png")


def plot_hades_20_30_from_joint(rows_det: list, ref: dict, h2030: dict,
                                sub_j_pdt: np.ndarray, sub_j_dt: np.ndarray, st_j: dict):
    X5 = np.array([r["theta5_eos"] for r in rows_det])
    f9_hep = load_hades_v2_pt_ycm010()

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.1))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.072, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"HADES Au+Au $1.23\;A$GeV (20–30% Centrality) Flow from JOINT HADES + FOPI ($1.0\text{–}1.5\;A$GeV) 5D Bayesian Posterior"
        "\n"
        rf"Joint Full ($K_0={st_j['K0_mev']['median']:.1f}$ MeV, $Q_0={st_j['Q0_mev']['median']:.0f}$ MeV, "
        rf"$m^*_0/m_N={st_j['mstar_ratio']['median']:.3f}$, $L={st_j['L_mev']['median']:.1f}$ MeV, $K_{{\rm sym}}={st_j['Ksym_mev']['median']:.0f}$ MeV)",
        fontsize=10.8, fontweight="bold", y=0.972,
    )

    # (a) 20-30% midrapidity v2(p_T) & (b) cluster-scaled v2(u_{t0})/A
    max_b9 = max(max(ref["fig9_v2_pt_baryon"][s]) for s in ("p", "d", "t"))
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        px_l, ux_l, p_lo, p_md, p_hi, d_md = [], [], [], [], [], []
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut_c = (pt_c / mass) / U_PROJ
            if ut_c >= 1.00:
                continue
            btag = f"b{b_i:02d}"
            vals = [r["cent"]["c20_30"]["fig9_v2_pt"][sp].get(btag, [None, None]) for r in rows_det]
            y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
            e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
            if np.count_nonzero(np.isfinite(y)) < 12:
                continue
            msz = 2.8 + 6.5 * np.sqrt(max(ref["fig9_v2_pt_baryon"][sp][b_i], 0.0) / max(max_b9, 1e-9))
            axes[0, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, mfc=col, mew=1.3, capsize=1.8, zorder=6)
            axes[0, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, mfc=col, mew=1.3, capsize=1.8, zorder=6)
            gp = UniversalKriging5DEos(X5, y, e)
            mp, _ = gp.predict(sub_j_pdt); md, _ = gp.predict(sub_j_dt)
            px_l.append(pt_c); ux_l.append(ut_c)
            p_lo.append(float(np.percentile(mp, 16))); p_md.append(float(np.percentile(mp, 50))); p_hi.append(float(np.percentile(mp, 84)))
            d_md.append(float(np.percentile(md, 50)))
        px_a, ux_a = np.array(px_l), np.array(ux_l)
        lo_a, md_a, hi_a, dm_a = np.array(p_lo), np.array(p_md), np.array(p_hi), np.array(d_md)
        axes[0, 0].fill_between(px_a, lo_a, hi_a, color=col, alpha=0.23)
        axes[0, 0].plot(px_a, md_a, color=col, ls="-", lw=2.35)
        axes[0, 0].plot(px_a, dm_a, color=col, ls="--", lw=1.75, alpha=0.88)
        axes[0, 1].fill_between(ux_a, lo_a / A, hi_a / A, color=col, alpha=0.23)
        axes[0, 1].plot(ux_a, md_a / A, color=col, ls="-", lw=2.35)
        axes[0, 1].plot(ux_a, dm_a / A, color=col, ls="--", lw=1.75, alpha=0.88)

    for j, ttl, xl, yl in [
        (0, r"(a) HADES 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", r"Transverse Momentum $p_T$ [GeV/$c$]", r"$v_2(p_T)$"),
        (1, r"(b) HADES 20–30% Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($|y_{\rm cm}|<0.10$)", r"Scaled Transverse Velocity $u_{t0}$", r"$v_2(u_{t0})\;/\;A$"),
    ]:
        axes[0, j].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[0, j].set_title(ttl, fontweight="bold"); axes[0, j].set_xlabel(xl); axes[0, j].set_ylabel(yl); axes[0, j].grid(alpha=0.25)

    # (c) HADES 20-30% Thermal Directed Flow v1(y_0) (0.40 <= u_{t0} < 1.15)
    ax = axes[1, 0]
    ax.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.75, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, _, _, col, mk in SP_STYLE:
        ep = h2030["exp_v1_y0"][sp]
        ax.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(p["err"], 0.006) for p in ep],
                    fmt=mk, ms=5.4, color=col, mfc="white", mew=1.4, capsize=2.0, zorder=6)
        yg = np.array([pt[0] for pt in h2030["sim_v1_y0"][rows_det[0]["name"]][sp]], dtype=float)
        lo_c, md_c, hi_c, dt_c = [], [], [], []
        for k_y in range(len(yg)):
            yv = np.array([h2030["sim_v1_y0"][r["name"]][sp][k_y][1] for r in rows_det], dtype=float)
            gp = UniversalKriging5DEos(X5, yv, np.full(len(rows_det), 0.006))
            mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
            lo_c.append(float(np.percentile(mj, 16))); md_c.append(float(np.percentile(mj, 50)))
            hi_c.append(float(np.percentile(mj, 84))); dt_c.append(float(np.percentile(mdt, 50)))
        ax.fill_between(yg, lo_c, hi_c, color=col, alpha=0.22)
        ax.plot(yg, md_c, color=col, ls="-", lw=2.35)
        ax.plot(yg, dt_c, color=col, ls="--", lw=1.7, alpha=0.88)
    ax.set_title(r"(c) HADES 20–30% Thermal Directed Flow $v_1(y_0)$ ($0.40 \leq u_{t0} < 1.15$)", fontweight="bold")
    ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\rm cm} / y_{\rm proj}$"); ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
    ax.set_xlim(-0.88, 0.88); ax.set_ylim(-0.68, 0.68); ax.grid(alpha=0.25)

    # (d) HADES 20-30% Thermal Rapidity Elliptic Flow v2(y_cm) at u_{t0} ~ 0.65-0.75 per species
    ax = axes[1, 1]
    ax.axvspan(-0.37, 0.37, color="#fefce8", alpha=0.75, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    grids = {r["name"]: _load_c20_30_grid(r["name"]) for r in rows_det}
    jg0 = grids[rows_det[0]["name"]][0]
    dy, dp = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"], (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    y_edges = np.linspace(-0.65, 0.65, 14)
    for sp, fn, ptok, plo, phi, col, mk, slbl in [
        ("p", "protons",   "0.55 - 0.6", 0.52, 0.63, "#0f766e", "o", "$p$ ($0.55-0.60$ GeV/$c$, $u_{t0}=0.75$)"),
        ("d", "deuterons", "0.95 - 1.0", 0.92, 1.03, "#1d4ed8", "s", "$d$ ($0.95-1.00$ GeV/$c$, $u_{t0}=0.64$)"),
        ("t", "tritons",   "1.55 - 1.6", 1.52, 1.63, "#dc2626", "^", "$t$ ($1.55-1.60$ GeV/$c$, $u_{t0}=0.69$)"),
    ]:
        e_map = {e["qualifiers"].get("$p_{t}$ [GeV/c]"): np.array(e["points"])
                 for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{fn}.yaml")}
        ep = e_map[ptok]
        ax.errorbar(ep[:, 0], ep[:, 1], yerr=np.maximum(ep[:, 2], 0.003), fmt=mk, ms=5.3,
                    color=col, mfc="white", mew=1.35, capsize=1.9, zorder=6, label=f"HADES {slbl}")
        ym_l, lo_l, md_l, hi_l, dt_l = [], [], [], [], []
        for b in range(len(y_edges) - 1):
            e0, e1 = y_edges[b], y_edges[b + 1]
            ym_l.append(0.5 * (e0 + e1))
            y_r = []
            for r in rows_det:
                rr = grids[r["name"]][1][sp]
                yc, pc = jg0["ymin"] + (rr[:, 0] + 0.5) * dy, jg0["pmin"] + (rr[:, 1] + 0.5) * dp
                ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, plo, phi)
                ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1) + box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                ws = float(np.sum(ov_p * ov_y * rr[:, 2]))
                y_r.append(float(np.sum(ov_p * ov_y * rr[:, 4]) / ws) if ws > 1e-6 else np.nan)
            gp = UniversalKriging5DEos(X5, np.array(y_r, dtype=float), np.full(len(rows_det), 0.005))
            mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50)))
            hi_l.append(float(np.percentile(mj, 84))); dt_l.append(float(np.percentile(mdt, 50)))
        ax.fill_between(ym_l, lo_l, hi_l, color=col, alpha=0.22)
        ax.plot(ym_l, md_l, color=col, ls="-", lw=2.35)
        ax.plot(ym_l, dt_l, color=col, ls="--", lw=1.7, alpha=0.88)
    ax.set_title(r"(d) HADES 20–30% Rapidity Elliptic Flow $v_2(y_{\rm cm})$ ($u_{t0}\approx 0.65\text{–}0.75$)", fontweight="bold")
    ax.set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$"); ax.set_ylabel(r"Elliptic Flow $v_2(y_{\rm cm})$")
    ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.24, 0.06); ax.legend(fontsize=7.6, loc="upper center"); ax.grid(alpha=0.25)

    h_leg = [
        Line2D([0], [0], color="#0f766e", marker="o", ls="none", ms=6.2, label="Protons ($p, A=1$)"),
        Line2D([0], [0], color="#1d4ed8", marker="s", ls="none", ms=6.2, label="Deuterons ($d, A=2$)"),
        Line2D([0], [0], color="#dc2626", marker="^", ls="none", ms=6.2, label="Tritons ($t, A=3$)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.35, label="Joint HADES+FOPI Full ($p$+clusters) + 68% CI"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.75, label="Joint HADES+FOPI No-Protons Median"),
    ]
    axes[0, 0].legend(handles=h_leg, fontsize=7.5, loc="lower left")
    save_fig(fig, "joint_hades_fopi_5d_hades_20_30_flow.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved joint_hades_fopi_5d_hades_20_30_flow.png")


def main():
    ref, _, all_targets = assemble_18_wigner100_5d_runs()
    rows_det = build_18_deterministic_runs(load_fig9_midrap_v2_hep())
    ab = json.load(open(KSYM_DIR / "ksym5d_best_analysis.json", "r", encoding="utf-8"))
    jsum = json.load(open(FOPI_5D_DIR / "joint_hades_fopi_5d_summary.json", "r", encoding="utf-8"))
    h2030 = build_hades_20_30_multienergy_bridge(rows_det)

    ch_j_pdt = np.load(FOPI_5D_DIR / "mcmc5d_joint_hades_fopi_pdt.npy")
    ch_j_dt = np.load(FOPI_5D_DIR / "mcmc5d_joint_hades_fopi_dt.npy")
    ch_h_pdt, _ = get_or_sample_det_chains(rows_det, all_targets)

    rng = np.random.default_rng(204901)
    sub_j_pdt = ch_j_pdt[rng.choice(len(ch_j_pdt), min(600, len(ch_j_pdt)), replace=False)]
    sub_j_dt = ch_j_dt[rng.choice(len(ch_j_dt), min(600, len(ch_j_dt)), replace=False)]
    sub_h_pdt = ch_h_pdt[rng.choice(len(ch_h_pdt), min(600, len(ch_h_pdt)), replace=False)]

    sc = score_posteriors_by_species(rows_det, all_targets, sub_j_dt, sub_j_pdt)
    json.dump(sc, open(FOPI_5D_DIR / "joint_posterior_on_hades_scorecard.json", "w"), indent=2)
    print("=== Joint HADES+FOPI Posterior Evaluated on HADES 1.23 AGeV Scorecard ===")
    for k, v in sc.items():
        print(f"  {k:18s} ({v['n_targets']:2d} targets): JointFull={v['full_pdt_posterior_wchi2']:.3f} | JointNoProtons={v['no_protons_posterior_wchi2']:.3f}")

    plot_hades_centrality_from_joint(rows_det, ab, ref, sub_j_pdt, sub_j_dt, sub_h_pdt, jsum["joint_hades_fopi_full"])
    plot_hades_20_30_from_joint(rows_det, ref, h2030, sub_j_pdt, sub_j_dt, jsum["joint_hades_fopi_full"])


if __name__ == "__main__":
    main()
