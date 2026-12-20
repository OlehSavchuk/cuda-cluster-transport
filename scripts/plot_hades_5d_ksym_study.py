#!/usr/bin/env python3
"""
Plot 500-Event/Centrality 5D Pure-EOS (K_0, Q_0, m*_0/m_N, L, K_sym) chiEFT + HADES Bayesian Study:
  1. hades_5d_ksym_corner_chieft.png    : 5x5 Corner Posterior (N3LO chiEFT Prior vs. HADES Flat vs. Joint Posterior)
  2. hades_5d_ksym_eos_and_esym_bands.png: P_SNM(n_B), E_sym(n_B), 20-30% v_2(p_T), and cluster-scaled v_2(u_{t0})/A
  3. hades_5d_ksym_centrality_500ev.png : 3x3 Nucleon-Weighted Thermal Centrality Flow (dv1/dy0, v2, <v2''>_{A dN})
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_ks5d")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import HEP_EPJA, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import YW_DIR, load_fig9_midrap_v2_hep
from run_hades_5d_ksym_500ev_design import KSYM_DIR
from run_hades_5d_ksym_mcmc import (
    BOUNDS_5D_EOS, UniversalKriging5DEos, build_fast_esym_surrogate, eval_esym_batch,
)
from run_hades_ext_skyrme_mcmc import build_fast_eos_surrogate, eval_ext_eos_batch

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


def plot_corner_5d(ksum: dict):
    ch_pr = np.load(KSYM_DIR / "mcmc5d_ksym_prior_only.npy")
    ch_fl = np.load(KSYM_DIR / "mcmc5d_ksym_flat_like.npy")
    ch_po = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    labels = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0 / m_N$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]"]
    pkeys = ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "Ksym_mev"]
    st = ksum["chieft_plus_hades_post"]["stats"]

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.2, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(5, 5, figsize=(13.8, 13.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.065, wspace=0.12, hspace=0.14)
    fig.suptitle(
        "5D Pure-EOS Nucleon-Weighted Bayesian Inference (Anisotropy ON, 500 QMD Events/Centrality)\n"
        r"Comparing N$^3$LO $\chi$EFT Saturation Prior vs. HADES Data Likelihood vs. Joint $\chi$EFT + HADES Posterior",
        fontsize=11.5, fontweight="bold", y=0.972,
    )

    for i in range(5):
        lo_i, hi_i = BOUNDS_5D_EOS[i]
        for j in range(5):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            lo_j, hi_j = BOUNDS_5D_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 34)
                ax.hist(ch_pr[:, i], bins=bins, density=True, histtype="step", lw=1.7, ls="--", color="#d97706")
                ax.hist(ch_fl[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls=":", color="#2563eb")
                ax.hist(ch_po[:, i], bins=bins, density=True, color="#10b981", alpha=0.36)
                ax.hist(ch_po[:, i], bins=bins, density=True, histtype="step", lw=2.2, color="#059669")
                s = st[pkeys[i]]
                fmt = ".3f" if i == 2 else ".1f"
                ax.set_title(f"{labels[i].split('[')[0].strip()} = ${s['median']:{fmt}}^{{+{s['err_hi']:{fmt}}}}_{{-{s['err_lo']:{fmt}}}}$",
                             fontsize=8.8, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_po[:, j], ch_po[:, i], bins=24, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                ax.contourf(xc, yc, h2.T, levels=5, cmap="Greens", alpha=0.82)
                ax.plot([st[pkeys[j]]["median"]], [st[pkeys[i]]["median"]], marker="*", ms=9.5, color="#fbbf24", mec="#111827")
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < 4:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j])
            if j > 0 or i == 0:
                if i > 0:
                    ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(labels[i])
            ax.grid(alpha=0.22)

    handles = [
        Line2D([0], [0], color="#d97706", ls="--", lw=1.8, label=r"N$^3$LO $\chi$EFT Prior + Stability"),
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.8, label="HADES Thermal Data Likelihood (Flat Prior)"),
        Patch(facecolor="#10b981", edgecolor="#059669", alpha=0.45, label=r"Joint N$^3$LO $\chi$EFT + HADES 5D Posterior"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="none", ms=10.0, label="5D Posterior Median"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.932), ncol=4, fontsize=8.8, frameon=True)
    save_fig(fig, "hades_5d_ksym_corner_chieft.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_corner_chieft.png")


def plot_eos_esym_and_v2pt(ab: dict, ref: dict):
    bm = ab["best_meta"]
    mods = ab["models"]
    f9_hep = load_fig9_midrap_v2_hep()
    ch_pr = np.load(KSYM_DIR / "mcmc5d_ksym_prior_only.npy")
    ch_po = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    rng = np.random.default_rng(202715)
    sub_pr = ch_pr[rng.choice(len(ch_pr), min(1500, len(ch_pr)), replace=False)]
    sub_po = ch_po[rng.choice(len(ch_po), min(1500, len(ch_po)), replace=False)]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.875, bottom=0.075, wspace=0.20, hspace=0.26)
    fig.suptitle(
        rf"Inferred Dense-Matter $P_{{\rm SNM}}(n_B)$, Symmetry Energy $E_{{\rm sym}}(n_B)$ & 20–30% Midrapidity $v_2(p_T)$ (500 Events/Cent)"
        "\n"
        rf"5D Best EOS: $K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, "
        rf"$m^*_0/m_N={bm['mstar_ratio']:.3f}$, $L={bm['L_mev']:.1f}$ MeV, $K_{{\rm sym}}={bm['Ksym_mev']:.0f}$ MeV",
        fontsize=11.1, fontweight="bold", y=0.968,
    )

    # (a) P_SNM(n_B / n_0)
    ax = axes[0, 0]
    ms_g, u_g, E_tab, D_tab = build_fast_eos_surrogate()
    _, p_pr, _ = eval_ext_eos_batch(sub_pr[:, 0], sub_pr[:, 1], sub_pr[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_po, _ = eval_ext_eos_batch(sub_po[:, 0], sub_po[:, 1], sub_po[:, 2], ms_g, u_g, E_tab, D_tab)
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8],
                    color="#f59e0b", alpha=0.26, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.plot(u_g[mu], np.percentile(p_pr[:, mu], 16, axis=0), color="#d97706", ls="--", lw=1.3)
    ax.plot(u_g[mu], np.percentile(p_pr[:, mu], 84, axis=0), color="#d97706", ls="--", lw=1.3, label="5D Prior 68% Band")
    ax.fill_between(u_g[mu], np.percentile(p_po[:, mu], 16, axis=0), np.percentile(p_po[:, mu], 84, axis=0),
                    color="#059669", alpha=0.36, label=r"Joint $\chi$EFT + HADES 68% CI")
    ax.plot(u_g[mu], np.percentile(p_po[:, mu], 50, axis=0), color="#059669", lw=2.4)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=8.0, loc="upper left"); ax.grid(alpha=0.25)

    # (b) Symmetry Energy E_sym(n_B / n_0)
    ax = axes[0, 1]
    ms_s, _, ek_s, dk_s = build_fast_esym_surrogate()
    u_fine = np.linspace(0.40, 3.00, 35)
    # Evaluate fine u grid using dk_s
    def esym_curves(sub):
        e0 = np.interp(sub[:, 2], ms_s, dk_s[:, 0]); Lk = np.interp(sub[:, 2], ms_s, dk_s[:, 1]); Kk = np.interp(sub[:, 2], ms_s, dk_s[:, 2])
        s0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (sub[:, 3] - 59.80)
        r0 = np.maximum(0.5, s0 - e0); r1 = (sub[:, 3] - Lk) / 3.0; r2 = (sub[:, 4] - Kk) / 9.0
        s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
        # Smooth power-law approx for ek(u) across fine grid via interp from 6-pt u_s=[0.5..3.0]
        u_s6 = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        idx = np.clip(np.searchsorted(ms_s, sub[:, 2]) - 1, 0, len(ms_s) - 2)
        w = ((sub[:, 2] - ms_s[idx]) / (ms_s[idx + 1] - ms_s[idx]))[:, None]
        ek6 = (1.0 - w) * ek_s[idx] + w * ek_s[idx + 1]
        ek_f = np.array([np.interp(u_fine, u_s6, row, left=row[0] * 0.85) for row in ek6])
        uf = u_fine[None, :]
        return ek_f + s1[:, None] * uf + s32[:, None] * (uf ** 1.5) + s2[:, None] * (uf ** 2)

    es_pr = esym_curves(sub_pr); es_po = esym_curves(sub_po)
    ax.fill_between(u_fine, np.percentile(es_pr, 16, axis=0), np.percentile(es_pr, 84, axis=0),
                    color="#f59e0b", alpha=0.20, label=r"N$^3$LO $\chi$EFT Prior 68% Band")
    ax.fill_between(u_fine, np.percentile(es_po, 2.5, axis=0), np.percentile(es_po, 97.5, axis=0),
                    color="#10b981", alpha=0.16, label=r"Joint $\chi$EFT + HADES 95% CI")
    ax.fill_between(u_fine, np.percentile(es_po, 16, axis=0), np.percentile(es_po, 84, axis=0),
                    color="#059669", alpha=0.38, label=r"Joint $\chi$EFT + HADES 68% CI")
    ax.plot(u_fine, np.percentile(es_po, 50, axis=0), color="#059669", lw=2.4)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=8.0, loc="upper left"); ax.grid(alpha=0.25)

    # (c) 20-30% Midrapidity v_2(p_T) & (d) Cluster-scaled v_2(u_{t0})/A
    max_b9 = max(max(ref["fig9_v2_pt_baryon"][s]) for s in ("p", "d", "t"))
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut_c = (pt_c / mass) / U_PROJ
            if ut_c >= 1.00:
                continue
            msz = 2.8 + 6.8 * np.sqrt(max(ref["fig9_v2_pt_baryon"][sp][b_i], 0.0) / max(max_b9, 1e-9))
            axes[1, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
            axes[1, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
        for mkey, ls, lw, al in [("ksym5d_best", "-", 2.4, 1.0), ("chieft", "--", 1.8, 0.85), ("hm", "-.", 1.55, 0.78)]:
            rpts = [r for r in mods[mkey]["v2_pt_20_30"][sp] if r["v2"][0] is not None]
            px = np.array([r["pt"] for r in rpts]); ux = np.array([r["ut0"] for r in rpts])
            vy = np.array([r["v2"][0] for r in rpts]); ve = np.array([max(r["v2"][1] or 0.01, 0.003) for r in rpts])
            vy_s = np.copy(vy); ve_s = np.copy(ve)
            for i in range(len(vy)):
                sl = slice(max(0, i - 1), min(len(vy), i + 2))
                w_iv = 1.0 / (ve[sl] ** 2)
                vy_s[i] = float(np.sum(w_iv * vy[sl]) / np.sum(w_iv)); ve_s[i] = float(np.sqrt(1.0 / np.sum(w_iv)))
            axes[1, 0].plot(px, vy_s, color=col, ls=ls, lw=lw, alpha=al)
            axes[1, 1].plot(ux, vy_s / A, color=col, ls=ls, lw=lw, alpha=al)
            if mkey == "ksym5d_best":
                axes[1, 0].fill_between(px, vy_s - ve_s, vy_s + ve_s, color=col, alpha=0.14)
                axes[1, 1].fill_between(ux, (vy_s - ve_s) / A, (vy_s + ve_s) / A, color=col, alpha=0.14)

    axes[1, 0].axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); axes[1, 1].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    axes[1, 0].set_title(r"(c) 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", fontweight="bold")
    axes[1, 0].set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]"); axes[1, 0].set_ylabel(r"$v_2(p_T)$"); axes[1, 0].grid(alpha=0.25)
    axes[1, 1].set_title(r"(d) Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($u_{t0}<1$, 500 Ev/Cent)", fontweight="bold")
    axes[1, 1].set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); axes[1, 1].set_ylabel(r"$v_2(u_{t0})\;/\;A$"); axes[1, 1].grid(alpha=0.25)
    h_bot = [Line2D([0], [0], color=c, marker=m, ls="none", ms=6.2, label=l) for _, l, _, c, m in SP_STYLE] + [
        Line2D([0], [0], color="#1e293b", ls="-", lw=2.3, label="5D Best QMD (500 ev)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label=r"Baseline $\chi$EFT"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.5, label="Stiff HM"),
    ]
    axes[1, 0].legend(handles=h_bot, fontsize=7.6, loc="lower left", ncol=2)

    save_fig(fig, "hades_5d_ksym_eos_and_esym_bands.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_eos_and_esym_bands.png")


def plot_centrality_500ev(ab: dict, ref: dict):
    bm = ab["best_meta"]
    mods = ab["models"]
    with open(KSYM_DIR / "ksym5d_wigner100_cache.json", "r", encoding="utf-8") as f:
        rows = json.load(f)
    ch5 = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    sub = ch5[np.random.default_rng(202721).choice(len(ch5), min(450, len(ch5)), replace=False)]
    X5 = np.array([r["theta5_eos"] for r in rows])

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
                        gp = UniversalKriging5DEos(X5, y, e)
                        mu, _ = gp.predict(sub)
                        lo_l.append(float(np.percentile(mu, 16))); hi_l.append(float(np.percentile(mu, 84)))
                    bands[sec][sp][wt][obs] = (lo_l, hi_l)

    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    exp_f10 = {"dv1_dy0": {}, "v2": {}}
    for fn, obs in [("figure_10_v1_centrality.yaml", "dv1_dy0"), ("figure_10_v2_centrality.yaml", "v2")]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue
            exp_f10[obs].setdefault(sp, {})["pt_06_09" if is_low else "pt_15_18"] = ent["points"]

    fig, axes = plt.subplots(3, 3, figsize=(15.4, 11.8), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.835, bottom=0.060, wspace=0.20, hspace=0.21)
    fig.suptitle(
        rf"500-Event/Centrality 5D ($\chi$EFT + HADES) Best EOS vs. Centrality Flow ($u_{{t0}} < 1.0,\;|y_0| < 0.5,\;$Anisotropy ON)"
        "\n"
        rf"$K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, $m^*_0/m_N={bm['mstar_ratio']:.3f}$, "
        rf"$L={bm['L_mev']:.1f}$ MeV, $K_{{\rm sym}}={bm['Ksym_mev']:.0f}$ MeV",
        fontsize=11.3, fontweight="bold", y=0.972,
    )

    b_sh = {s: mods["ksym5d_best"]["baryon_profiles_20_30"][s]["baryon_th_tot"] for s in ("p", "d", "t")}
    b_sum = max(sum(b_sh.values()), 1e-9)
    sp_cols = [
        ("p", rf"Protons ($p, A=1$ | {100*b_sh['p']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.90$)"),
        ("d", rf"Deuterons ($d, A=2$ | {100*b_sh['d']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.49$)"),
        ("t", rf"Tritons ($t, A=3$ | {100*b_sh['t']/b_sum:.0f}% nucleons)", r"$0.6<p_T<0.9$ ($u_{t0}=0.33$) & $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
    ]
    rows_cfg = [
        ("dv1_dy0",   r"Slope $dv_1 / dy_0|_{y_0=0}$ ($|y_0|<0.5$)",        "fig10_th"),
        ("v2",        r"Midrapidity $v_2|_{y_0=0}$ ($|y_{\rm cm}|<0.10$)",     "fig10_th"),
        ("d2v2_dy02", r"Thermal Curvature $\langle d^2 v_2/dy_0^2\rangle_{A\,dN}$", "th_int"),
    ]
    mlines = [("ksym5d_best", "#059669", "-", 2.45), ("chieft", "#2563eb", "--", 1.85), ("hm", "#b91c1c", "-.", 1.65)]
    max_b_f10 = max(ref["fig10_baryon"]["c00_10"][s]["pt_06_09"] for s in ("p", "d", "t"))

    for r_i, (obs, ylbl, sec) in enumerate(rows_cfg):
        for c_i, (sp, sttl, wnote) in enumerate(sp_cols):
            ax = axes[r_i, c_i]
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for w_i, wt in enumerate(wtags):
                lo_b, hi_b = bands[sec][sp][wt][obs]
                ax.fill_between(CX, lo_b, hi_b, color=("#10b981" if w_i == 0 else "#f59e0b"), alpha=0.22, zorder=1)
                for mkey, mcol, mls, mlw in mlines:
                    col_u = ("#d97706" if mkey == "ksym5d_best" else mcol) if w_i == 1 else mcol
                    ys = [(mods[mkey]["centrality"][ck][sec][sp][obs][0] if sec == "th_int"
                           else mods[mkey]["centrality"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                    ax.plot(CX, ys, color=col_u, ls=mls, lw=mlw, alpha=(0.96 if w_i == 0 else 0.85), zorder=3)
                if sec == "fig10_th" and sp in exp_f10[obs] and wt in exp_f10[obs][sp]:
                    pts = np.array(exp_f10[obs][sp][wt])
                    mk, ec = ("o", "#111827") if w_i == 0 else ("^", "#b45309")
                    for k_c, ck in enumerate(CKS):
                        msz = 4.2 + 5.8 * np.sqrt(ref["fig10_baryon"][ck][sp][wt] / max(max_b_f10, 1e-9))
                        ax.errorbar([pts[k_c, 0]], [pts[k_c, 1]], yerr=[max(pts[k_c, 2], 0.004)], fmt=mk, ms=msz,
                                    color=ec, mfc=("white" if w_i == 1 else ec), mew=1.4, capsize=2.6, zorder=5)
            if sec == "th_int":
                ev, ee = ab["exp_th_20_30"][sp][obs]
                msz_st = 9.0 + 5.5 * np.sqrt(b_sh[sp] / max(b_sh["p"], 1e-9))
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
        Patch(facecolor="#10b981", alpha=0.25, label=r"Joint $\chi$EFT + HADES 5D 68% Band"),
        Line2D([0], [0], color="#059669", ls="-",  lw=2.45, label=rf"5D Best QMD (500 ev/cent, $K_0={bm['K0_mev']:.0f}, K_{{\rm sym}}={bm['Ksym_mev']:.0f}$)"),
        Line2D([0], [0], color="#2563eb", ls="--", lw=1.85, label=r"Baseline 2-Term $\chi$EFT ($K_0=240$ MeV)"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.65, label=r"Stiff HM ($K_0=380$ MeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.2, frameon=True)
    save_fig(fig, "hades_5d_ksym_centrality_500ev.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_centrality_500ev.png")


def plot_freezeout_hypersurface_100cubed(ab: dict):
    bm = ab["best_meta"]
    surf_fp = KSYM_DIR / "ksym5d_best_c20_30_s0.cfsf"
    if not surf_fp.exists():
        return
    hdr = ctio.read_cfsf_header(str(surf_fp))
    sf = ctio.load_freezeout_surface(str(surf_fp), backend="numpy", memmap=False)
    t_fm = sf["t_fm"].astype(float)
    x_fm = sf["x_fm"].astype(float)
    y_fm = sf["y_fm"].astype(float)
    z_fm = sf["z_fm"].astype(float)
    T_mev = sf["T_mev"].astype(float)
    dB = np.maximum(sf["dB_hydro"].astype(float), 0.0)
    is_wall = sf["is_box_wall"]
    is_cap = sf["is_cap"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.875, bottom=0.075, wspace=0.22, hspace=0.26)
    fig.suptitle(
        r"4D Wigner $(\mathbf{r},\mathbf{p})$ Cooper–Frye Freeze-Out Hypersurface ($100^3,\;\Delta x = 0.50$ fm, $t_{\max}=65.6$ fm/$c$)"
        "\n"
        rf"20–30% Au+Au at $1.23\;A$GeV (5D Best EOS: $K_0={bm['K0_mev']:.0f}$ MeV, $L={bm['L_mev']:.1f}$ MeV, $K_{{\rm sym}}={bm['Ksym_mev']:.0f}$ MeV | "
        rf"{hdr['n_elements']:,} Elements)",
        fontsize=11.0, fontweight="bold", y=0.968,
    )

    # (a) Spacetime (z, t) baryon-flux density & temperature map
    ax = axes[0, 0]
    m_int = (~is_wall) & (~is_cap) & (dB > 1e-6)
    hb_zt, ze, te = np.histogram2d(z_fm[m_int], t_fm[m_int], bins=[60, 52], range=[[-25, 25], [15, 68]], weights=dB[m_int])
    ht_zt, _, _ = np.histogram2d(z_fm[m_int], t_fm[m_int], bins=[60, 52], range=[[-25, 25], [15, 68]], weights=dB[m_int] * T_mev[m_int])
    t_map = np.where(hb_zt > 1e-4, ht_zt / np.maximum(hb_zt, 1e-9), np.nan)
    im0 = ax.pcolormesh(0.5 * (ze[:-1] + ze[1:]), 0.5 * (te[:-1] + te[1:]), t_map.T, cmap="inferno", vmin=3.0, vmax=22.0, shading="auto")
    if np.any(is_wall & (dB > 1e-5)):
        ax.scatter(z_fm[is_wall & (dB > 1e-5)], t_fm[is_wall & (dB > 1e-5)], s=8, c="#38bdf8", alpha=0.5, label=r"Spectator Box-Wall Exit ($z=\pm 25$ fm)")
        ax.legend(fontsize=7.8, loc="upper center")
    fig.colorbar(im0, ax=ax, label=r"Flux-Weighted $\langle T_{\rm fr}\rangle$ [MeV]")
    ax.set_title(r"(a) Longitudinal Spacetime Freeze-Out $\Sigma_{\rm fr}(z, t)$", fontweight="bold")
    ax.set_xlabel(r"Longitudinal Coordinate $z$ [fm]"); ax.set_ylabel(r"Time $t$ [fm/$c$]"); ax.grid(alpha=0.22)

    # (b) Reaction-plane (z, x) baryon-flux projection
    ax = axes[0, 1]
    hb_zx, zxe, xxe = np.histogram2d(z_fm[dB > 1e-6], x_fm[dB > 1e-6], bins=[60, 50], range=[[-25, 25], [-18, 18]], weights=dB[dB > 1e-6])
    im1 = ax.pcolormesh(0.5 * (zxe[:-1] + zxe[1:]), 0.5 * (xxe[:-1] + xxe[1:]), np.log10(np.maximum(hb_zx.T, 1e-4)),
                        cmap="viridis", vmin=-3.2, vmax=0.8, shading="auto")
    fig.colorbar(im1, ax=ax, label=r"$\log_{10}(d^2 B_{\rm surf} / dz\,dx)$")
    ax.set_title(r"(b) Reaction-Plane Baryon Outflow Density $(z, x)$", fontweight="bold")
    ax.set_xlabel(r"Beam Axis $z$ [fm]"); ax.set_ylabel(r"Impact-Parameter Axis $x$ [fm]"); ax.grid(alpha=0.22)

    # (c) Freeze-out baryon emission rate dB/dt across all 4 centralities (on exact 0.80 fm/c Cornelius slab grid!)
    ax = axes[1, 0]
    tbins = np.arange(15.2, 66.41, 0.80)
    tc = 0.5 * (tbins[:-1] + tbins[1:])
    for ck, clbl, col in [("c00_10", "0–10%", "#dc2626"), ("c10_20", "10–20%", "#d97706"),
                          ("c20_30", "20–30%", "#059669"), ("c30_40", "30–40%", "#2563eb")]:
        fp_c = KSYM_DIR / f"ksym5d_best_{ck}_s0.cfsf"
        if not fp_c.exists():
            continue
        sc = ctio.load_freezeout_surface(str(fp_c), backend="numpy", memmap=False)
        dbc = sc["dB_hydro"].astype(float)
        rate_tot, _ = np.histogram(sc["t_fm"].astype(float), bins=tbins, weights=dbc)
        m_int_c = (~sc["is_box_wall"]) & (~sc["is_cap"])
        rate_int, _ = np.histogram(sc["t_fm"][m_int_c].astype(float), bins=tbins, weights=dbc[m_int_c])
        ax.plot(tc, rate_tot / 0.80, lw=2.2, color=col,
                label=f"{clbl} total (cap: {np.maximum(dbc[sc['is_cap']], 0.0).sum():.1f} B)")
        ax.plot(tc, rate_int / 0.80, lw=1.25, ls=":", color=col, alpha=0.80)
    ax.axvline(36.0, color="#64748b", ls="--", lw=1.2, label="Legacy Cutoff (36 fm/$c$; dotted = interior)")
    ax.set_title(r"(c) Baryon Freeze-Out Rate $dB_{\rm surf}/dt$ & Spectator Box Exit", fontweight="bold")
    ax.set_xlabel(r"Time $t$ [fm/$c$]"); ax.set_ylabel(r"$dB_{\rm surf} / dt$ [Baryons / (fm/$c$)]")
    ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.25)

    # (d) Transverse radius r_T vs temperature T_fr distribution
    ax = axes[1, 1]
    rT = np.sqrt(x_fm * x_fm + y_fm * y_fm)
    m_mid = m_int & (np.abs(z_fm) < 8.0)
    hrt, rte, tme = np.histogram2d(rT[m_mid], T_mev[m_mid], bins=[40, 38], range=[[0, 18], [3, 24]], weights=dB[m_mid])
    im3 = ax.pcolormesh(0.5 * (rte[:-1] + rte[1:]), 0.5 * (tme[:-1] + tme[1:]), np.log10(np.maximum(hrt.T, 1e-4)),
                        cmap="magma", vmin=-3.2, vmax=0.7, shading="auto")
    fig.colorbar(im3, ax=ax, label=r"$\log_{10}(d^2 B_{\rm mid} / dr_T\,dT_{\rm fr})$")
    ax.set_title(r"(d) Midrapidity ($|z|<8$ fm) Freeze-Out $(r_T, T_{\rm fr})$ Phase Space", fontweight="bold")
    ax.set_xlabel(r"Transverse Radius $r_T = \sqrt{x^2+y^2}$ [fm]"); ax.set_ylabel(r"Freeze-Out Temperature $T_{\rm fr}$ [MeV]")
    ax.grid(alpha=0.22)

    save_fig(fig, "hades_5d_ksym_freezeout_hypersurface_100cubed.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_freezeout_hypersurface_100cubed.png")


def main():
    with open(KSYM_DIR / "ksym5d_bayesian_summary.json", "r", encoding="utf-8") as f:
        ksum = json.load(f)
    with open(KSYM_DIR / "ksym5d_best_analysis.json", "r", encoding="utf-8") as f:
        ab = json.load(f)
    with open(YW_DIR / "reference_baryon_yield_map.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    plot_corner_5d(ksum)
    plot_eos_esym_and_v2pt(ab, ref)
    plot_centrality_500ev(ab, ref)
    plot_freezeout_hypersurface_100cubed(ab)


if __name__ == "__main__":
    main()
