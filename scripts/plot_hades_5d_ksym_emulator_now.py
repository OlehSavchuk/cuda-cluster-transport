#!/usr/bin/env python3
"""
Immediate CPU Plotter for 5D (K_0, Q_0, m*_0/m_N, L, K_sym) Corner Posteriors
and 5D GP Emulator Posterior Predictive Observables vs. HADES Au+Au 1.23 AGeV Data
(usable immediately after MCMC before direct-QMD best-fit verification finishes).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_ks5d_emu")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, cmd_from_mstar_ratio, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import FIG8_SLICES, SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import YW_DIR, fit_hep_slice_yw, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import (
    ARTIFACT_DIR, ASSETS_DIR, CKS, CLBLS, CX, SP_STYLE, plot_corner_5d,
)
from run_hades_5d_ksym_500ev_design import KSYM_DIR
from run_hades_5d_ksym_mcmc import UniversalKriging5DEos, build_fast_esym_surrogate
from run_hades_ext_skyrme_mcmc import build_fast_eos_surrogate, eval_ext_eos_batch


def build_exp_th_20_30(ref: dict) -> dict:
    exp_th = {}
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        acc = {"dv1_dy0": [], "v2": [], "d2v2_dy02": []}
        for qstr, _, _ in FIG8_SLICES[sp]:
            if qstr in h1 and qstr in h2:
                s1, es1, v20, ev20, d2, ed2 = fit_hep_slice_yw(h1[qstr], h2[qstr], ref["fig8_y0_prof"][sp][qstr])
                by = max(float(ref["fig8_baryon"][sp][qstr]), 0.0)
                if s1 is not None: acc["dv1_dy0"].append((by, s1, es1))
                if v20 is not None: acc["v2"].append((by, v20, ev20))
                if d2 is not None: acc["d2v2_dy02"].append((by, d2, ed2))
        exp_th[sp] = {
            k: [float(np.sum((np.array([b for b, _, _ in tr]) / sum(b for b, _, _ in tr)) * np.array([v for _, v, _ in tr]))),
                float(math.sqrt(np.sum(((np.array([b for b, _, _ in tr]) / sum(b for b, _, _ in tr)) * np.array([e for _, _, e in tr])) ** 2)))]
            for k, tr in acc.items()
        }
    return exp_th


def plot_emulator_eos_and_v2pt(ksum: dict, rows: list, ref: dict):
    st = ksum["chieft_plus_hades_post"]["stats"]
    bm = {k: float(st[k]["median"]) for k in ("K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "Ksym_mev")}
    f9_hep = load_fig9_midrap_v2_hep()
    ch_pr = np.load(KSYM_DIR / "mcmc5d_ksym_prior_only.npy")
    ch_po = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    rng = np.random.default_rng(202715)
    sub_pr = ch_pr[rng.choice(len(ch_pr), min(1500, len(ch_pr)), replace=False)]
    sub_po = ch_po[rng.choice(len(ch_po), min(800, len(ch_po)), replace=False)]
    X5 = np.array([r["theta5_eos"] for r in rows])
    by_name = {r["name"]: r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.875, bottom=0.075, wspace=0.20, hspace=0.26)
    fig.suptitle(
        r"5D GP Emulator Posterior Predictive: $P_{\rm SNM}(n_B)$, $E_{\rm sym}(n_B)$ & 20–30% Midrapidity $v_2(p_T)$ ($100^3$ Wigner, 500 Ev/Cent)"
        "\n"
        rf"Posterior Median: $K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, "
        rf"$m^*_0/m_N={bm['mstar_ratio']:.3f}$, $L={bm['L_mev']:.1f}$ MeV, $K_{{\rm sym}}={bm['Ksym_mev']:.1f}$ MeV",
        fontsize=11.0, fontweight="bold", y=0.968,
    )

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

    ax = axes[0, 1]
    ms_s, _, ek_s, dk_s = build_fast_esym_surrogate()
    u_fine = np.linspace(0.40, 3.00, 35)
    u_s6 = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    def esym_curves(sub):
        e0 = np.interp(sub[:, 2], ms_s, dk_s[:, 0]); Lk = np.interp(sub[:, 2], ms_s, dk_s[:, 1]); Kk = np.interp(sub[:, 2], ms_s, dk_s[:, 2])
        s0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (sub[:, 3] - 59.80)
        r0 = np.maximum(0.5, s0 - e0); r1 = (sub[:, 3] - Lk) / 3.0; r2 = (sub[:, 4] - Kk) / 9.0
        s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
        idx = np.clip(np.searchsorted(ms_s, sub[:, 2]) - 1, 0, len(ms_s) - 2)
        w = ((sub[:, 2] - ms_s[idx]) / (ms_s[idx + 1] - ms_s[idx]))[:, None]
        ek6 = (1.0 - w) * ek_s[idx] + w * ek_s[idx + 1]
        ek_f = np.array([np.interp(u_fine, u_s6, r_ek, left=r_ek[0] * 0.85) for r_ek in ek6])
        uf = u_fine[None, :]
        return ek_f + s1[:, None] * uf + s32[:, None] * (uf ** 1.5) + s2[:, None] * (uf ** 2)

    es_pr, es_po = esym_curves(sub_pr), esym_curves(sub_po)
    ax.fill_between(u_fine, np.percentile(es_pr, 16, axis=0), np.percentile(es_pr, 84, axis=0), color="#f59e0b", alpha=0.20, label=r"N$^3$LO $\chi$EFT Prior 68% Band")
    ax.fill_between(u_fine, np.percentile(es_po, 2.5, axis=0), np.percentile(es_po, 97.5, axis=0), color="#10b981", alpha=0.16, label=r"Joint $\chi$EFT + HADES 95% CI")
    ax.fill_between(u_fine, np.percentile(es_po, 16, axis=0), np.percentile(es_po, 84, axis=0), color="#059669", alpha=0.38, label=r"Joint $\chi$EFT + HADES 68% CI")
    ax.plot(u_fine, np.percentile(es_po, 50, axis=0), color="#059669", lw=2.4)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=8.0, loc="upper left"); ax.grid(alpha=0.25)

    max_b9 = max(max(ref["fig9_v2_pt_baryon"][s]) for s in ("p", "d", "t"))
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        px_l, ux_l, med_l, lo_l, hi_l = [], [], [], [], []
        ch_l, hm_l = [], []
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut_c = (pt_c / mass) / U_PROJ
            if ut_c >= 1.00:
                continue
            msz = 2.8 + 6.8 * np.sqrt(max(ref["fig9_v2_pt_baryon"][sp][b_i], 0.0) / max(max_b9, 1e-9))
            axes[1, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
            axes[1, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, alpha=0.88, capsize=1.8, zorder=5)
            btag = f"b{b_i:02d}"
            yv = np.array([r["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][0] if r["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][0] is not None else np.nan for r in rows], dtype=float)
            ev = np.array([r["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][1] if r["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][1] is not None else np.nan for r in rows], dtype=float)
            if np.count_nonzero(np.isfinite(yv)) < 12:
                continue
            gp = UniversalKriging5DEos(X5, yv, ev)
            mu_po, _ = gp.predict(sub_po)
            px_l.append(pt_c); ux_l.append(ut_c)
            lo_l.append(float(np.percentile(mu_po, 16))); med_l.append(float(np.percentile(mu_po, 50))); hi_l.append(float(np.percentile(mu_po, 84)))
            ch_l.append(by_name["chieft"]["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][0])
            hm_l.append(by_name["hm"]["cent"]["c20_30"]["fig9_v2_pt"][sp][btag][0])

        px_a, ux_a = np.array(px_l), np.array(ux_l)
        med_a, lo_a, hi_a = np.array(med_l), np.array(lo_l), np.array(hi_l)
        axes[1, 0].plot(px_a, med_a, color=col, ls="-", lw=2.4)
        axes[1, 0].fill_between(px_a, lo_a, hi_a, color=col, alpha=0.22)
        axes[1, 1].plot(ux_a, med_a / A, color=col, ls="-", lw=2.4)
        axes[1, 1].fill_between(ux_a, lo_a / A, hi_a / A, color=col, alpha=0.22)
        for arr_m, ls, lw in [(ch_l, "--", 1.7), (hm_l, "-.", 1.5)]:
            am = np.array([v if v is not None else np.nan for v in arr_m], dtype=float)
            axes[1, 0].plot(px_a, am, color=col, ls=ls, lw=lw, alpha=0.80)
            axes[1, 1].plot(ux_a, am / A, color=col, ls=ls, lw=lw, alpha=0.80)

    for ax_b in (axes[1, 0], axes[1, 1]):
        ax_b.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax_b.grid(alpha=0.25)
    axes[1, 0].set_title(r"(c) 20–30% Midrapidity $v_2(p_T)$ (5D GP Emulator + 68% CI)", fontweight="bold")
    axes[1, 0].set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]"); axes[1, 0].set_ylabel(r"$v_2(p_T)$")
    axes[1, 1].set_title(r"(d) Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($u_{t0}<1$, 5D GP Emulator)", fontweight="bold")
    axes[1, 1].set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); axes[1, 1].set_ylabel(r"$v_2(u_{t0})\;/\;A$")
    h_bot = [Line2D([0], [0], color=c, marker=m, ls="none", ms=6.2, label=l) for _, l, _, c, m in SP_STYLE] + [
        Line2D([0], [0], color="#1e293b", ls="-", lw=2.3, label="5D GP Emulator Median (68% band)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label=r"$100^3$ Wigner $\chi$EFT (500 ev)"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.5, label=r"$100^3$ Wigner Stiff HM (500 ev)"),
    ]
    axes[1, 0].legend(handles=h_bot, fontsize=7.5, loc="lower left", ncol=2)
    save_fig(fig, "hades_5d_ksym_eos_and_esym_bands.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_eos_and_esym_bands.png (Emulator)")


def plot_emulator_centrality(ksum: dict, rows: list, ref: dict):
    st = ksum["chieft_plus_hades_post"]["stats"]
    bm = {k: float(st[k]["median"]) for k in ("K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "Ksym_mev")}
    ch5 = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    sub = ch5[np.random.default_rng(202721).choice(len(ch5), min(600, len(ch5)), replace=False)]
    X5 = np.array([r["theta5_eos"] for r in rows])
    by_name = {r["name"]: r for r in rows}
    exp_th_20_30 = build_exp_th_20_30(ref)

    bands = {"fig10_th": {}, "th_int": {}}
    for sec in ("fig10_th", "th_int"):
        for sp in ("p", "d", "t"):
            bands[sec][sp] = {}
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for wt in wtags:
                bands[sec][sp][wt] = {}
                for obs in ("dv1_dy0", "v2", "d2v2_dy02"):
                    lo_l, med_l, hi_l = [], [], []
                    for ck in CKS:
                        vals = [r["cent"][ck][sec][sp][obs] if sec == "th_int" else r["cent"][ck][sec][sp][wt][obs] for r in rows]
                        y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                        e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                        gp = UniversalKriging5DEos(X5, y, e)
                        mu, _ = gp.predict(sub)
                        lo_l.append(float(np.percentile(mu, 16)))
                        med_l.append(float(np.percentile(mu, 50)))
                        hi_l.append(float(np.percentile(mu, 84)))
                    bands[sec][sp][wt][obs] = (lo_l, med_l, hi_l)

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
        r"5D GP Emulator Posterior Predictive vs. HADES Centrality Flow ($100^3$ Wigner, 500 Ev/Cent, $u_{t0} < 1.0,\;|y_0| < 0.5$)"
        "\n"
        rf"Posterior Median: $K_0={bm['K0_mev']:.0f}$ MeV, $Q_0={bm['Q0_mev']:.0f}$ MeV, $m^*_0/m_N={bm['mstar_ratio']:.3f}$, "
        rf"$L={bm['L_mev']:.1f}$ MeV, $K_{{\rm sym}}={bm['Ksym_mev']:.1f}$ MeV",
        fontsize=11.1, fontweight="bold", y=0.972,
    )

    sp_cols = [
        ("p", r"Protons ($p, A=1$)",   r"$0.6<p_T<0.9$ ($u_{t0}=0.90$)"),
        ("d", r"Deuterons ($d, A=2$)", r"$0.6<p_T<0.9$ ($u_{t0}=0.49$)"),
        ("t", r"Tritons ($t, A=3$)",   r"$0.6<p_T<0.9$ ($u_{t0}=0.33$) & $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
    ]
    rows_cfg = [
        ("dv1_dy0",   r"Slope $dv_1 / dy_0|_{y_0=0}$ ($|y_0|<0.5$)",        "fig10_th"),
        ("v2",        r"Midrapidity $v_2|_{y_0=0}$ ($|y_0|<0.18$)",         "fig10_th"),
        ("d2v2_dy02", r"Thermal Curvature $\langle d^2 v_2/dy_0^2\rangle_{A\,dN}$", "th_int"),
    ]
    max_b_f10 = max(ref["fig10_baryon"]["c00_10"][s]["pt_06_09"] for s in ("p", "d", "t"))

    for r_i, (obs, ylbl, sec) in enumerate(rows_cfg):
        for c_i, (sp, sttl, wnote) in enumerate(sp_cols):
            ax = axes[r_i, c_i]
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for w_i, wt in enumerate(wtags):
                lo_b, med_b, hi_b = bands[sec][sp][wt][obs]
                ax.fill_between(CX, lo_b, hi_b, color=("#10b981" if w_i == 0 else "#f59e0b"), alpha=0.28, zorder=1)
                ax.plot(CX, med_b, color=("#059669" if w_i == 0 else "#d97706"), ls="-", lw=2.5, zorder=4)
                for mkey, mcol, mls, mlw in [("chieft", "#2563eb", "--", 1.85), ("hm", "#b91c1c", "-.", 1.65)]:
                    ys = [(by_name[mkey]["cent"][ck][sec][sp][obs][0] if sec == "th_int"
                           else by_name[mkey]["cent"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                    ax.plot(CX, ys, color=mcol, ls=mls, lw=mlw, alpha=0.85, zorder=3)
                if sec == "fig10_th" and sp in exp_f10[obs] and wt in exp_f10[obs][sp]:
                    pts = np.array(exp_f10[obs][sp][wt])
                    mk, ec = ("o", "#111827") if w_i == 0 else ("^", "#b45309")
                    for k_c, ck in enumerate(CKS):
                        msz = 4.2 + 5.8 * np.sqrt(ref["fig10_baryon"][ck][sp][wt] / max(max_b_f10, 1e-9))
                        ax.errorbar([pts[k_c, 0]], [pts[k_c, 1]], yerr=[max(pts[k_c, 2], 0.004)], fmt=mk, ms=msz,
                                    color=ec, mfc=("white" if w_i == 1 else ec), mew=1.4, capsize=2.6, zorder=5)
            if sec == "th_int":
                ev, ee = exp_th_20_30[sp][obs]
                ax.errorbar([25.0], [ev], yerr=[max(ee, 0.02)], fmt="*", ms=12.0, color="#111827",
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
        Patch(facecolor="#10b981", alpha=0.28, label=r"5D GP Emulator 68% Posterior Band"),
        Line2D([0], [0], color="#059669", ls="-",  lw=2.5,  label=rf"5D GP Emulator Median ($K_0={bm['K0_mev']:.0f}, K_{{\rm sym}}={bm['Ksym_mev']:.0f}$)"),
        Line2D([0], [0], color="#2563eb", ls="--", lw=1.85, label=r"$100^3$ Wigner $\chi$EFT ($K_0=240$ MeV)"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.65, label=r"$100^3$ Wigner Stiff HM ($K_0=380$ MeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.1, frameon=True)
    save_fig(fig, "hades_5d_ksym_centrality_500ev.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_centrality_500ev.png (Emulator)")


def main():
    with open(KSYM_DIR / "ksym5d_bayesian_summary.json", "r", encoding="utf-8") as f:
        ksum = json.load(f)
    with open(KSYM_DIR / "ksym5d_wigner100_cache.json", "r", encoding="utf-8") as f:
        rows = json.load(f)
    with open(YW_DIR / "reference_baryon_yield_map.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    plot_corner_5d(ksum)
    plot_emulator_eos_and_v2pt(ksum, rows, ref)
    plot_emulator_centrality(ksum, rows, ref)


if __name__ == "__main__":
    main()
