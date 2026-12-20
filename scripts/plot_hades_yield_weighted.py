#!/usr/bin/env python3
"""
Plot Nucleon-Number-Weighted (A_s * dN_{s,c}) Thermal-Window (u_{t0} < 1.0, |y_0| < 0.50)
HADES Au+Au (1.23 AGeV) Bayesian EOS Results:
  1. hades_baryon_weighted_centrality_dv1_v2_d2v2.png:
       3x3 Centrality dependence (0-10%..30-40%) of dv_1/dy_0, v_2, and v_2'' = d^2 v_2 / dy_0^2
       in thermal windows (u_{t0} < 1.0, |y_0| < 0.50), with marker area proportional to A_s * Delta N_{s,c}.
  2. hades_baryon_weighted_v2pt_and_posteriors.png:
       Top row   : (a) 20-30% Midrapidity v_2(p_T) (u_{t0} < 1.0, marker size ~ A_s * dN_s/dp_T),
                   (b) Cluster-scaled v_2(u_{t0})/A collapse, (c) Per-event nucleon kernel A_s * dN_s/du_{t0}.
       Bottom row: (d) K_0 posterior comparison, (e) (K_0, m*_0/m_N) trade-off, (f) Cold SNM pressure P_SNM(rho).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_bw")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, THERM_DIR, U_PROJ
from hades_yield_weight_utils import YW_DIR, load_fig9_midrap_v2_hep
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import UniversalKrigingGP5D, build_fast_eos_surrogate, eval_ext_eos_batch

ASSETS_DIR = ROOT / "assets"
ARTIFACT_DIR = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")
CKS = ["c00_10", "c10_20", "c20_30", "c30_40"]
CX = np.array([5.0, 15.0, 25.0, 35.0])
CLBLS = ["0-10%", "10-20%", "20-30%", "30-40%"]
SP_STYLE = [
    ("p", "Protons ($p, A=1$)",   1, "#0f766e", "o"),
    ("d", "Deuterons ($d, A=2$)", 2, "#1d4ed8", "s"),
    ("t", "Tritons ($t, A=3$)",   3, "#dc2626", "^"),
]


def build_centrality_bands_5d():
    with open(YW_DIR / "baryon_thermal_design_cache.json", "r", encoding="utf-8") as f:
        rows = json.load(f)
    ch5 = np.load(YW_DIR / "mcmc5_baryon_th_chieft.npy")
    sub = ch5[np.random.default_rng(202699).choice(len(ch5), size=min(450, len(ch5)), replace=False)]
    X5 = np.array([r["theta5"] for r in rows])
    bands = {"fig10_th": {}, "th_int": {}}
    for sec in ("fig10_th", "th_int"):
        for sp in ("p", "d", "t"):
            bands[sec][sp] = {}
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for wt in wtags:
                bands[sec][sp][wt] = {}
                for obs in ("dv1_dy0", "v2", "d2v2_dy02"):
                    lo_l, hi_l = [], []
                    for ck in CKS:
                        vals = [r["cent"][ck][sec][sp][obs] if sec == "th_int" else r["cent"][ck][sec][sp][wt][obs] for r in rows]
                        y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                        e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                        gp = UniversalKrigingGP5D(X5, y, e)
                        mu, _ = gp.predict(sub)
                        lo_l.append(float(np.percentile(mu, 16))); hi_l.append(float(np.percentile(mu, 84)))
                    bands[sec][sp][wt][obs] = (lo_l, hi_l)
    return bands


def plot_centrality_3x3(ab: dict, ref: dict):
    mods = ab["models"]
    bm = ab["baryon_meta"]["baryon_best_ext"]
    mm = ab["baryon_meta"]["baryon_best_min"]
    bands = build_centrality_bands_5d()
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    exp_f10 = {"dv1_dy0": {}, "v2": {}}
    for fn, obs in [("figure_10_v1_centrality.yaml", "dv1_dy0"), ("figure_10_v2_centrality.yaml", "v2")]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue
            exp_f10[obs].setdefault(sp, {})["pt_06_09" if is_low else "pt_15_18"] = ent["points"]

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.1, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(15.4, 11.8), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.835, bottom=0.060, wspace=0.20, hspace=0.21)
    fig.suptitle(
        rf"Nucleon-Number-Weighted ($A_s\cdot dN_s$) Bayesian Best EOS vs. HADES Centrality Flow ($u_{{t0}} < 1.0,\;|y_0| < 0.5$)"
        "\n"
        rf"Best 5D Ext-Skyrme: $K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, "
        rf"$m^*_0/m_N={bm['mstar_ratio']:.3f}$, $L={bm['L_mev']:.1f}$ MeV | Best 3D Min-Skyrme: $K_0={mm['K0_mev']:.0f}$ MeV",
        fontsize=11.3, fontweight="bold", y=0.972,
    )

    b_shares = {s: mods["baryon_best_ext"]["baryon_profiles_20_30"][s]["baryon_th_tot"] for s in ("p", "d", "t")}
    b_sum = max(sum(b_shares.values()), 1e-9)
    sp_cols = [
        ("p", rf"Protons ($p, A=1$ | {100*b_shares['p']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.90$)"),
        ("d", rf"Deuterons ($d, A=2$ | {100*b_shares['d']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.49$)"),
        ("t", rf"Tritons ($t, A=3$ | {100*b_shares['t']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.33$) & $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
    ]
    rows_cfg = [
        ("dv1_dy0",   r"Slope $dv_1 / dy_0|_{y_0=0}$ ($|y_0|<0.5$)",        "fig10_th"),
        ("v2",        r"Midrapidity $v_2|_{y_0=0}$ ($|y_0|<0.18$)",         "fig10_th"),
        ("d2v2_dy02", r"Thermal Curvature $\langle d^2 v_2/dy_0^2\rangle_{A\,dN}$", "th_int"),
    ]
    mlines = [
        ("baryon_best_ext",     "#059669", "-",  2.4),
        ("baryon_best_min",     "#2563eb", "--", 1.9),
        ("baryon_best_ext_iso", "#059669", ":",  1.8),
        ("hm",                  "#b91c1c", "-.", 1.65),
    ]
    max_b_f10 = max(ref["fig10_baryon"]["c00_10"][s]["pt_06_09"] for s in ("p", "d", "t"))

    for r_i, (obs, ylbl, sec) in enumerate(rows_cfg):
        for c_i, (sp, sttl, wnote) in enumerate(sp_cols):
            ax = axes[r_i, c_i]
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for w_i, wt in enumerate(wtags):
                lo_b, hi_b = bands[sec][sp][wt][obs]
                ax.fill_between(CX, lo_b, hi_b, color=("#10b981" if w_i == 0 else "#f59e0b"), alpha=0.20, zorder=1)
                for mkey, mcol, mls, mlw in mlines:
                    col_u = ("#d97706" if mkey == "baryon_best_ext" else mcol) if w_i == 1 else mcol
                    ys = [(mods[mkey]["centrality"][ck][sec][sp][obs][0] if sec == "th_int"
                           else mods[mkey]["centrality"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                    ax.plot(CX, ys, color=col_u, ls=mls, lw=mlw, alpha=(0.95 if w_i == 0 else 0.85), zorder=3)
                if sec == "fig10_th" and sp in exp_f10[obs] and wt in exp_f10[obs][sp]:
                    pts = np.array(exp_f10[obs][sp][wt])
                    mk, ec = ("o", "#111827") if w_i == 0 else ("^", "#b45309")
                    for k_c, ck in enumerate(CKS):
                        bn = ref["fig10_baryon"][ck][sp][wt]
                        msz = 4.2 + 5.8 * np.sqrt(bn / max(max_b_f10, 1e-9))
                        ax.errorbar([pts[k_c, 0]], [pts[k_c, 1]], yerr=[max(pts[k_c, 2], 0.004)], fmt=mk, ms=msz,
                                    color=ec, mfc=("white" if w_i == 1 else ec), mew=1.4, capsize=2.6, zorder=5)
            if sec == "th_int":
                ev, ee = ab["exp_th_20_30"][sp][obs]
                msz_st = 9.0 + 5.5 * np.sqrt(b_shares[sp] / max(b_shares["p"], 1e-9))
                ax.errorbar([25.0], [ev], yerr=[max(ee, 0.02)], fmt="*", ms=msz_st, color="#111827",
                            mfc="#fbbf24", mew=1.2, capsize=3.0, zorder=6)
            if r_i == 0:
                ax.set_title(f"{sttl}\n{wnote}", fontweight="bold", fontsize=9.5)
            if r_i == 2:
                ax.set_title(r"Thermal Integral $0.20 \leq u_{t0} < 1.0,\;|y_0| < 0.50$", fontsize=8.6, color="#334155")
                ax.set_xlabel("HADES Centrality Class")
            if c_i == 0:
                ax.set_ylabel(ylbl)
            ax.set_xticks(CX); ax.set_xticklabels(CLBLS); ax.set_xlim(0.0, 40.0); ax.grid(alpha=0.25)

    handles = [
        Line2D([0], [0], color="#111827", marker="o", ls="none", ms=6.8, label=r"HADES Data $0.6<p_T<0.9$ (size $\propto A\cdot dN$)"),
        Line2D([0], [0], color="#b45309", marker="^", mfc="white", mew=1.4, ls="none", ms=6.5, label=r"HADES Triton $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="none", ms=11.5, label=r"HADES Nucleon-Weighted Thermal $\langle v_2''\rangle_{A\,dN}$"),
        Patch(facecolor="#10b981", alpha=0.25, label="Nucleon-Weighted 5D Ext-Skyrme 68% Band"),
        Line2D([0], [0], color="#059669", ls="-",  lw=2.4, label=rf"Best 5D Ext-Skyrme ($K_0={bm['K0_mev']:.0f}$ MeV)"),
        Line2D([0], [0], color="#2563eb", ls="--", lw=1.9, label=rf"Best 3D Min-Skyrme ($K_0={mm['K0_mev']:.0f}$ MeV)"),
        Line2D([0], [0], color="#059669", ls=":",  lw=1.8, label="Best 5D Ext-Skyrme (Anisotropy OFF)"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.65, label=r"Stiff HM ($K_0=380$ MeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.2, frameon=True)
    save_fig(fig, "hades_baryon_weighted_centrality_dv1_v2_d2v2.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_baryon_weighted_centrality_dv1_v2_d2v2.png")


def plot_v2pt_and_posteriors(ab: dict, ref: dict):
    mods = ab["models"]
    bm = ab["baryon_meta"]["baryon_best_ext"]
    mm = ab["baryon_meta"]["baryon_best_min"]
    f9_hep = load_fig9_midrap_v2_hep()

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.3))
    fig.subplots_adjust(left=0.062, right=0.985, top=0.865, bottom=0.078, wspace=0.22, hspace=0.28)
    fig.suptitle(
        rf"20–30% Midrapidity $v_2(p_T)$ ($u_{{t0}} < 1.0$) & Nucleon-Weighted ($A_s\cdot dN_s$) Skyrme EOS Posteriors"
        "\n"
        rf"Marker Size $\propto$ Midrapidity Nucleon Number $A_s\cdot dN_s/dp_T|_{{|y_{{\rm cm}}|<0.05}}$ | "
        rf"5D Ext-Skyrme: $K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, $m^*_0/m_N={bm['mstar_ratio']:.3f}$, $L={bm['L_mev']:.1f}$ MeV",
        fontsize=11.2, fontweight="bold", y=0.968,
    )

    # (a) v_2(p_T) & (b) Cluster-scaled v_2(u_{t0}) / A at midrapidity (|y_cm| < 0.05, u_{t0} < 1.0)
    max_b9 = max(max(ref["fig9_v2_pt_baryon"][s]) for s in ("p", "d", "t"))
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut_c = (pt_c / mass) / U_PROJ
            if ut_c >= 1.00:
                continue
            bn = ref["fig9_v2_pt_baryon"][sp][b_i]
            msz = 2.8 + 6.8 * np.sqrt(max(bn, 0.0) / max(max_b9, 1e-9))
            axes[0, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
            axes[0, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
        for mkey, ls, lw, al in [("baryon_best_ext", "-", 2.35, 1.0), ("baryon_best_min", "--", 1.8, 0.85), ("hm", "-.", 1.55, 0.78)]:
            rpts = [r for r in mods[mkey]["v2_pt_20_30"][sp] if r["v2"][0] is not None]
            px = np.array([r["pt"] for r in rpts])
            ux = np.array([r["ut0"] for r in rpts])
            vy = np.array([r["v2"][0] for r in rpts])
            ve = np.array([max(r["v2"][1] or 0.01, 0.004) for r in rpts])
            # 3-bin inverse-variance local smoothing (0.10-0.15 GeV/c effective width) to suppress 0.05 GeV/c MC bin noise
            vy_s = np.copy(vy); ve_s = np.copy(ve)
            for i in range(len(vy)):
                sl = slice(max(0, i - 1), min(len(vy), i + 2))
                w_iv = 1.0 / (ve[sl] ** 2)
                vy_s[i] = float(np.sum(w_iv * vy[sl]) / np.sum(w_iv))
                ve_s[i] = float(np.sqrt(1.0 / np.sum(w_iv)))
            axes[0, 0].plot(px, vy_s, color=col, ls=ls, lw=lw, alpha=al)
            axes[0, 1].plot(ux, vy_s / A, color=col, ls=ls, lw=lw, alpha=al)
            if mkey == "baryon_best_ext":
                axes[0, 0].fill_between(px, vy_s - ve_s, vy_s + ve_s, color=col, alpha=0.14)
                axes[0, 1].fill_between(ux, (vy_s - ve_s) / A, (vy_s + ve_s) / A, color=col, alpha=0.14)

    axes[0, 0].axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); axes[0, 1].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    axes[0, 0].set_title(r"(a) Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.05,\;u_{t0}<1$)", fontweight="bold")
    axes[0, 0].set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]"); axes[0, 0].set_ylabel(r"$v_2(p_T)$"); axes[0, 0].grid(alpha=0.25)
    axes[0, 1].set_title(r"(b) Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($u_{t0}<1$)", fontweight="bold")
    axes[0, 1].set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); axes[0, 1].set_ylabel(r"$v_2(u_{t0})\;/\;A$"); axes[0, 1].grid(alpha=0.25)
    h_top = [Line2D([0], [0], color=c, marker=m, ls="none", ms=6.2, label=l) for _, l, _, c, m in SP_STYLE] + [
        Line2D([0], [0], color="#1e293b", ls="-", lw=2.2, label="Best 5D Ext"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label="Best 3D Min"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.5, label="Stiff HM"),
    ]
    axes[0, 0].legend(handles=h_top, fontsize=7.2, loc="lower left", ncol=2)

    # (c) Per-event thermal nucleon-number distribution A_s * dN_s / du_{t0}
    ax = axes[0, 2]
    for sp, lbl, _, col, _ in SP_STYLE:
        bp = mods["baryon_best_ext"]["baryon_profiles_20_30"][sp]
        ax.plot(bp["ut0_centers"], bp["adn_dut0_per_ev"], color=col, lw=2.3, label=f"{lbl}: {bp['baryon_th_tot']:.1f} nuc/ev")
        ax.fill_between(bp["ut0_centers"], 0.0, bp["adn_dut0_per_ev"], color=col, alpha=0.14)
    ax.axvline(1.0, color="#111827", ls="--", lw=1.2, label=r"Thermal bound $u_{t0}=1.0$")
    ax.set_title(r"(c) Nucleon Weight Kernel $A_s\cdot dN_s/du_{t0}$ (20–30%)", fontweight="bold")
    ax.set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); ax.set_ylabel(r"Nucleons / Event / $\Delta u_{t0}$")
    ax.set_xlim(0.0, 1.45); ax.legend(fontsize=7.6, loc="upper right"); ax.grid(alpha=0.25)

    # (d) Marginalized K_0 Posteriors
    ax = axes[1, 0]
    ch_bw5 = np.load(YW_DIR / "mcmc5_baryon_th_chieft.npy")
    ch_bw3 = np.load(YW_DIR / "mcmc3_baryon_th_chieft.npy")
    ch_box = np.load(THERM_DIR / "mcmc5_thermal_chieft.npy")
    bins_k = np.linspace(180, 350, 36)
    if (EXT_DIR / "mcmc_ext_5d_chieft.npy").exists():
        ax.hist(np.load(EXT_DIR / "mcmc_ext_5d_chieft.npy")[:, 0], bins=bins_k, density=True,
                histtype="step", lw=1.8, ls=":", color="#dc2626", label="Unweighted Full-$p_T$ 5D (274 MeV)")
    ax.hist(ch_bw3[:, 0], bins=bins_k, density=True, histtype="step", lw=1.8, ls="--", color="#2563eb",
            label=f"Nucleon-Wt 3D Min ({np.median(ch_bw3[:,0]):.0f} MeV)")
    ax.hist(ch_box[:, 0], bins=bins_k, density=True, histtype="step", lw=1.8, ls="-.", color="#0284c7",
            label="Unweighted Box 5D (227 MeV)")
    ax.hist(ch_bw5[:, 0], bins=bins_k, density=True, color="#10b981", alpha=0.35,
            label=f"Nucleon-Wt 5D Ext ({np.median(ch_bw5[:,0]):.0f} MeV)")
    ax.hist(ch_bw5[:, 0], bins=bins_k, density=True, histtype="step", lw=2.3, color="#059669")
    ax.axvspan(210, 250, color="#fde68a", alpha=0.25, zorder=0, label="GMR (230±20 MeV)")
    ax.set_title(r"(d) Nuclear Incompressibility $K_0$ Posterior", fontweight="bold")
    ax.set_xlabel(r"$K_0$ [MeV]"); ax.set_ylabel("Posterior Density"); ax.legend(fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    # (e) 2D (K_0, m*_0/m_N) Posterior
    ax = axes[1, 1]
    h2, xe, ye = np.histogram2d(ch_bw5[:, 0], ch_bw5[:, 2], bins=[26, 24], range=[[180, 290], [0.65, 0.88]], density=True)
    ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=6, cmap="Greens", alpha=0.82)
    ax.axhline(0.700, color="#2563eb", ls="--", lw=1.4, label=r"3D Min Fixed $m^*_0/m_N=0.70$")
    ax.plot([bm["K0_mev"]], [bm["mstar_ratio"]], marker="*", ms=12.5, color="#fbbf24", mec="#111827",
            label=rf"Verified Best 5D QMD ($K_0={bm['K0_mev']:.0f}, m^*/m_N={bm['mstar_ratio']:.3f}$)")
    ax.set_title(r"(e) 5D $(K_0,\;m^*_0/m_N)$ Posterior Contour", fontweight="bold")
    ax.set_xlabel(r"$K_0$ [MeV]"); ax.set_ylabel(r"Effective Mass $m^*_0 / m_N$"); ax.legend(fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    # (f) Cold SNM Pressure P_SNM(rho/rho_0)
    ax = axes[1, 2]
    ms_g, u_g, E_tab, D_tab = build_fast_eos_surrogate()
    rng = np.random.default_rng(202619)
    _, p_bw, _ = eval_ext_eos_batch(*ch_bw5[rng.choice(len(ch_bw5), 1500, replace=False), :3].T, ms_g, u_g, E_tab, D_tab)
    m_u = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8],
                    color="#f59e0b", alpha=0.28, label=r"N$^3$LO $\chi$EFT Band")
    ax.fill_between(u_g[m_u], np.percentile(p_bw[:, m_u], 16, axis=0), np.percentile(p_bw[:, m_u], 84, axis=0),
                    color="#059669", alpha=0.35, label="Nucleon-Wt 5D 68% CI")
    ax.plot(u_g[m_u], np.percentile(p_bw[:, m_u], 50, axis=0), color="#059669", lw=2.3, label="Nucleon-Wt 5D Median")
    ax.set_title(r"(f) Inferred Cold SNM Pressure $P_{\rm SNM}(\rho/\rho_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $\rho_B / \rho_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    save_fig(fig, "hades_baryon_weighted_v2pt_and_posteriors.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_baryon_weighted_v2pt_and_posteriors.png")


def main():
    with open(YW_DIR / "baryon_thermal_analysis.json", "r", encoding="utf-8") as f:
        ab = json.load(f)
    with open(YW_DIR / "reference_baryon_yield_map.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    plot_centrality_3x3(ab, ref)
    plot_v2pt_and_posteriors(ab, ref)


if __name__ == "__main__":
    main()
