#!/usr/bin/env python3
"""
Plot Flow Observables & Dense-Matter EoS Bands for the Recent Deterministic Signed
Cooper-Frye (--cf-mode integrate) 5D Pure-EOS Bayesian Posteriors (Full p+d+t & No-Protons d+t):
  1. hades_5d_det_cf_centrality_flow.png     : 3x3 centrality flow (dv1/dy0, v2, <d^2v2/dy0^2>)
  2. hades_5d_det_cf_v2pt_and_eos.png        : 2x2 EoS bands + 20-30% midrapidity v2(p_T) & v2(u_{t0})/A
  3. hades_5d_det_cf_20_30_rapidity_flow.png : 2x3 deterministic-CF 20-30% v1(y_cm; p_T) & v2(y_cm; p_T)
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_det_cf_flow")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import BatchedGPSet, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, CKS, CLBLS, CX, SP_STYLE
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010, score_posteriors_by_species
from plot_hades_5d_triple_diff import PT_SLICES, PT_THERM, SPECIES, Y_THERM
from run_and_plot_hades_5d_deterministic_cf_mcmc import (
    box_overlap_1d, build_18_deterministic_runs, extract_det_cent, run_single_cfsf_grid,
)
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS, build_wide_surrogates, run_mcmc_bounds, stat_dict
from run_hades_5d_ksym_500ev_design import KSYM_DIR
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import (
    CHIEFT_PRIOR_MU, CHIEFT_PRIOR_SD, UniversalKriging5DEos, assemble_18_wigner100_5d_runs, eval_esym_batch,
)
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch

m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS


def get_or_sample_det_chains(rows: list, all_targets: list):
    pdt_fp = KSYM_DIR / "mcmc5d_det_cf_pdt_post.npy"
    dt_fp = KSYM_DIR / "mcmc5d_det_cf_dt_post.npy"
    if pdt_fp.exists() and dt_fp.exists():
        return np.load(pdt_fp), np.load(dt_fp)
    X5 = np.array([r["theta5_eos"] for r in rows])
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()

    def sample_post(t_sub: list, seed: int) -> np.ndarray:
        Y = np.full((len(rows), len(t_sub)), np.nan)
        E = np.full((len(rows), len(t_sub)), np.nan)
        for i, r in enumerate(rows):
            for j, t in enumerate(t_sub):
                cn = r["cent"][t["ck"]][t["section"]][t["sp"]]
                mv, me = cn[t["wtag"]] if t["obs"] == "pair" else (
                    cn[t["obs"]] if t["section"] == "th_int" else cn[t["wtag"]][t["obs"]]
                )
                if mv is not None and me is not None:
                    Y[i, j], E[i, j] = mv, me
        bset = BatchedGPSet(
            [(j, UniversalKriging5DEos(X5, Y[:, j], E[:, j]))
             for j in range(len(t_sub)) if np.count_nonzero(np.isfinite(Y[:, j])) >= 12],
            BOUNDS_DT_EOS, np.array([t["exp"] for t in t_sub]),
            np.array([t["err"] ** 2 + t["sys"] ** 2 for t in t_sub]),
            np.array([t["omega"] for t in t_sub]),
        )

        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_DT_EOS[:, 0]) & (th <= BOUNDS_DT_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb):
                return out
            tb = th[inb]
            _, _, s1 = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
            _, s2 = eval_esym_batch(tb[:, 2], tb[:, 3], tb[:, 4], ms_g, u_s, ek_s, dk_s)
            st = s1 & s2; ok = np.where(inb)[0][st]
            if len(ok) == 0:
                return out
            ts = tb[st]
            ll = -0.5 * np.sum(((ts - CHIEFT_PRIOR_MU[None, :]) / CHIEFT_PRIOR_SD[None, :]) ** 2, axis=1)
            out[ok] = ll + bset.log_like(ts)
            return out

        ch, _, _ = run_mcmc_bounds(lp, BOUNDS_DT_EOS, n_steps=2400, burn=850, seed=seed)
        return ch

    ch_pdt = sample_post(all_targets, 203102)
    ch_dt = sample_post([t for t in all_targets if t["sp"] != "p"], 203202)
    np.save(pdt_fp, ch_pdt); np.save(dt_fp, ch_dt)
    return ch_pdt, ch_dt


def load_det_best_centrality(f9_hep: dict) -> dict:
    cache_fp = KSYM_DIR / "ksym5d_best_det_cf_cent.json"
    if cache_fp.exists():
        return json.load(open(cache_fp))
    out = {ck: extract_det_cent([f"ksym5d_best_{ck}_s0", f"ksym5d_best_{ck}_s1"], ck, f9_hep)
           for ck, _, _ in CENT_TAGS}
    json.dump(out, open(cache_fp, "w"))
    return out


def compute_bands(rows: list, sub: np.ndarray) -> dict:
    X5 = np.array([r["theta5_eos"] for r in rows])
    b = {"fig10_th": {}, "th_int": {}}
    for sec in ("fig10_th", "th_int"):
        for sp in ("p", "d", "t"):
            b[sec][sp] = {}
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for wt in wtags:
                b[sec][sp][wt] = {}
                for obs in ("dv1_dy0", "v2", "d2v2_dy02"):
                    lo_l, md_l, hi_l = [], [], []
                    for ck in CKS:
                        vals = [r["cent"][ck][sec][sp][obs] if sec == "th_int"
                                else r["cent"][ck][sec][sp][wt][obs] for r in rows]
                        y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                        e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                        mu, _ = UniversalKriging5DEos(X5, y, e).predict(sub)
                        lo_l.append(float(np.percentile(mu, 16)))
                        md_l.append(float(np.percentile(mu, 50)))
                        hi_l.append(float(np.percentile(mu, 84)))
                    b[sec][sp][wt][obs] = (lo_l, md_l, hi_l)
    return b


def plot_det_centrality_flow(rows_det: list, rows_mc: list, det_best: dict, ab: dict, ref: dict,
                             sub_pdt: np.ndarray, sub_dt: np.ndarray, sub_mc: np.ndarray, st_pdt: dict):
    b_pdt = compute_bands(rows_det, sub_pdt)
    b_dt = compute_bands(rows_det, sub_dt)
    b_mc = compute_bands(rows_mc, sub_mc)
    ks11 = next(r for r in rows_det if r["name"].startswith("ks11_"))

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
        "Flow Observables vs. Centrality from DETERMINISTIC Signed Cooper–Frye 5D Bayesian Posterior (`--cf-mode integrate`)\n"
        rf"Full ($p+d+t$) Posterior: $K_0={st_pdt['K0_mev']['median']:.1f}$ MeV, $Q_0={st_pdt['Q0_mev']['median']:.0f}$ MeV, "
        rf"$m^*_0/m_N={st_pdt['mstar_ratio']['median']:.3f}$, $L={st_pdt['L_mev']['median']:.1f}$ MeV, "
        rf"$K_{{\rm sym}}={st_pdt['Ksym_mev']['median']:.0f}$ MeV (Zero Particlization Noise, 500 Ev/Cent)",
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
                lo_p, md_p, hi_p = b_pdt[sec][sp][wt][obs]
                lo_d, md_d, hi_d = b_dt[sec][sp][wt][obs]
                _, md_m, _ = b_mc[sec][sp][wt][obs]
                c_pdt = "#dc2626" if w_i == 0 else "#ea580c"
                c_dt = "#7c3aed" if w_i == 0 else "#0284c7"
                c_mc = "#059669" if w_i == 0 else "#0f766e"
                ax.fill_between(CX, lo_d, hi_d, color=c_dt, alpha=0.16, zorder=1)
                ax.plot(CX, md_d, color=c_dt, ls="--", lw=1.85, alpha=0.92, zorder=3)
                ax.fill_between(CX, lo_p, hi_p, color=c_pdt, alpha=0.27, zorder=2)
                ax.plot(CX, md_p, color=c_pdt, ls="-", lw=2.45, zorder=4)
                ax.plot(CX, md_m, color=c_mc, ls="-.", lw=1.75, alpha=0.90, zorder=3)
                ys_best = [(det_best[ck][sec][sp][obs][0] if sec == "th_int"
                            else det_best[ck][sec][sp][wt][obs][0]) for ck in CKS]
                ys_ks11 = [(ks11["cent"][ck][sec][sp][obs][0] if sec == "th_int"
                            else ks11["cent"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                ax.plot(CX, ys_best, color="#991b1b", ls=":", lw=1.75, alpha=0.92, zorder=4)
                ax.plot(CX, ys_ks11, color="#5b21b6", ls=(0, (3, 1.5, 1, 1.5)), lw=1.55, alpha=0.85, zorder=3)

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
        Patch(facecolor="#dc2626", alpha=0.30, label=r"Deterministic Signed CF ($p+d+t$) GP 68% CI + Median"),
        Patch(facecolor="#7c3aed", alpha=0.20, label=r"Deterministic Signed CF ($d+t$ No-Protons) 68% CI + Median"),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.8, label=r"$18\times$ MC Signed Sampling ($p+d+t$) GP Median"),
        Line2D([0], [0], color="#991b1b", ls=":", lw=1.8, label=r"Direct Deterministic CF 5D Best ($m^*=0.744$)"),
        Line2D([0], [0], color="#5b21b6", ls=(0, (3, 1.5, 1, 1.5)), lw=1.6, label=r"Direct Deterministic CF Low-$m^*$ ks11 ($m^*=0.662$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.918), ncol=4, fontsize=7.9, frameon=True)
    save_fig(fig, "hades_5d_det_cf_centrality_flow.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_det_cf_centrality_flow.png")


def plot_det_eos_and_v2pt(rows_det: list, ref: dict, sub_pdt: np.ndarray, sub_dt: np.ndarray):
    X5 = np.array([r["theta5_eos"] for r in rows_det])
    f9_hep = load_hades_v2_pt_ycm010()
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()
    _, p_pdt, _ = eval_ext_eos_batch(sub_pdt[:, 0], sub_pdt[:, 1], sub_pdt[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_dt, _ = eval_ext_eos_batch(sub_dt[:, 0], sub_dt[:, 1], sub_dt[:, 2], ms_g, u_g, E_tab, D_tab)
    i2 = int(np.argmin(np.abs(u_g - 2.0)))
    p2_pdt, p2_dt = float(np.percentile(p_pdt[:, i2], 50)), float(np.percentile(p_dt[:, i2], 50))
    ms_pdt, ms_dt = float(np.median(sub_pdt[:, 2])), float(np.median(sub_dt[:, 2]))
    L_pdt, Ks_pdt = float(np.median(sub_pdt[:, 3])), float(np.median(sub_pdt[:, 4]))
    L_dt, Ks_dt = float(np.median(sub_dt[:, 3])), float(np.median(sub_dt[:, 4]))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.075, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"DETERMINISTIC Signed Cooper–Frye (`--cf-mode integrate`): 20–30% Midrapidity $v_2(p_T)$, Cluster Scaling & Dense-Matter EoS"
        "\n"
        rf"Full ($p+d+t$, $m^*_0/m_N={ms_pdt:.3f}$, $P(2n_0)={p2_pdt:.1f}$ MeV/fm$^3$) vs. No-Protons ($d+t$, $m^*_0/m_N={ms_dt:.3f}$, $P(2n_0)={p2_dt:.1f}$ MeV/fm$^3$)",
        fontsize=10.8, fontweight="bold", y=0.970,
    )

    ax = axes[0, 0]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.26, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.22, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_dt[:, mu], 16, axis=0), np.percentile(p_dt[:, mu], 84, axis=0), color="#7c3aed", alpha=0.20, label=rf"Det. CF No-Protons ($d+t$, $P(2n_0)={p2_dt:.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_g[mu], np.percentile(p_pdt[:, mu], 16, axis=0), np.percentile(p_pdt[:, mu], 84, axis=0), color="#dc2626", alpha=0.30, label=rf"Det. CF Full ($p+d+t$, $P(2n_0)={p2_pdt:.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_pdt[:, mu], 50, axis=0), color="#dc2626", ls="-", lw=2.4)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    u_fine = np.linspace(0.45, 3.00, 35)
    def es_eval(sub):
        e0 = np.interp(sub[:, 2], ms_g, dk_s[:, 0]); Lk = np.interp(sub[:, 2], ms_g, dk_s[:, 1]); Kk = np.interp(sub[:, 2], ms_g, dk_s[:, 2])
        s0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (sub[:, 3] - 59.80)
        r0 = np.maximum(0.5, s0 - e0); r1 = (sub[:, 3] - Lk) / 3.0; r2 = (sub[:, 4] - Kk) / 9.0
        s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
        idx = np.clip(np.searchsorted(ms_g, sub[:, 2]) - 1, 0, len(ms_g) - 2)
        w = ((sub[:, 2] - ms_g[idx]) / (ms_g[idx + 1] - ms_g[idx]))[:, None]
        ek6 = (1.0 - w) * ek_s[idx] + w * ek_s[idx + 1]
        ek_f = np.array([np.interp(u_fine, u_s, row, left=row[0] * 0.85) for row in ek6])
        uf = u_fine[None, :]
        return ek_f + s1[:, None] * uf + s32[:, None] * (uf ** 1.5) + s2[:, None] * (uf ** 2)

    es_pdt, es_dt = es_eval(sub_pdt), es_eval(sub_dt)
    ax.fill_between(u_fine, np.percentile(es_dt, 16, axis=0), np.percentile(es_dt, 84, axis=0), color="#7c3aed", alpha=0.20, label=rf"Det. CF No-Protons ($L={L_dt:.1f}, K_{{\rm sym}}={Ks_dt:.0f}$)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_fine, np.percentile(es_pdt, 16, axis=0), np.percentile(es_pdt, 84, axis=0), color="#dc2626", alpha=0.30, label=rf"Det. CF Full ($p+d+t$, $L={L_pdt:.1f}, K_{{\rm sym}}={Ks_pdt:.0f}$)")
    ax.plot(u_fine, np.percentile(es_pdt, 50, axis=0), color="#dc2626", ls="-", lw=2.4)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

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
            axes[1, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, mfc=col, mew=1.3, capsize=1.8, zorder=6)
            axes[1, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, mfc=col, mew=1.3, capsize=1.8, zorder=6)
            gp = UniversalKriging5DEos(X5, y, e)
            mp, _ = gp.predict(sub_pdt); md, _ = gp.predict(sub_dt)
            px_l.append(pt_c); ux_l.append(ut_c)
            p_lo.append(float(np.percentile(mp, 16))); p_md.append(float(np.percentile(mp, 50))); p_hi.append(float(np.percentile(mp, 84)))
            d_md.append(float(np.percentile(md, 50)))
        px_a, ux_a = np.array(px_l), np.array(ux_l)
        lo_a, md_a, hi_a, dm_a = np.array(p_lo), np.array(p_md), np.array(p_hi), np.array(d_md)
        axes[1, 0].fill_between(px_a, lo_a, hi_a, color=col, alpha=0.23)
        axes[1, 0].plot(px_a, md_a, color=col, ls="-", lw=2.35)
        axes[1, 0].plot(px_a, dm_a, color=col, ls="--", lw=1.75, alpha=0.88)
        axes[1, 1].fill_between(ux_a, lo_a / A, hi_a / A, color=col, alpha=0.23)
        axes[1, 1].plot(ux_a, md_a / A, color=col, ls="-", lw=2.35)
        axes[1, 1].plot(ux_a, dm_a / A, color=col, ls="--", lw=1.75, alpha=0.88)

    for j, ttl, xl, yl in [
        (0, r"(c) 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", r"Transverse Momentum $p_T$ [GeV/$c$]", r"$v_2(p_T)$"),
        (1, r"(d) Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($|y_{\rm cm}|<0.10$, Det. Signed CF)", r"Scaled Transverse Velocity $u_{t0}$", r"$v_2(u_{t0})\;/\;A$"),
    ]:
        axes[1, j].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[1, j].set_title(ttl, fontweight="bold"); axes[1, j].set_xlabel(xl); axes[1, j].set_ylabel(yl); axes[1, j].grid(alpha=0.25)
    h_bot = [
        Line2D([0], [0], color="#0f766e", marker="o", ls="none", ms=6.2, label="Protons ($p, A=1$)"),
        Line2D([0], [0], color="#1d4ed8", marker="s", ls="none", ms=6.2, label="Deuterons ($d, A=2$)"),
        Line2D([0], [0], color="#dc2626", marker="^", ls="none", ms=6.2, label="Tritons ($t, A=3$)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.35, label=r"Det. Signed CF Full ($p+d+t$) + 68% CI"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.75, label=r"Det. Signed CF No-Protons ($d+t$) Median"),
    ]
    axes[1, 0].legend(handles=h_bot, fontsize=7.6, loc="lower left")
    save_fig(fig, "hades_5d_det_cf_v2pt_and_eos.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_det_cf_v2pt_and_eos.png")


def load_det_20_30_ycm_profiles(tag: str) -> dict:
    jgs = [json.load(open(run_single_cfsf_grid(f"{tag}_c20_30_s{k}", "integrate", 1))) for k in (0, 1)]
    jg0 = jgs[0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]
    dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    y_edges = np.linspace(-0.75, 0.75, 16)  # 15 symmetric bins of 0.10 width matching HADES Fig. 8 centers
    out = {}
    for sk, _, _, _, _ in SPECIES:
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sk]:
                k = (int(iy), int(ip))
                prev = acc.get(k)
                if prev is None:
                    acc[k] = [w / 2.0, wc1 / 2.0, wc2 / 2.0]
                else:
                    prev[0] += w / 2.0; prev[1] += wc1 / 2.0; prev[2] += wc2 / 2.0
        rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc.items()], dtype=np.float64)
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy
        pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
        p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        w, wc1, wc2 = rows[:, 2], rows[:, 3], rows[:, 4]
        by_pt = {}
        for plo, phi, ptok, *_ in PT_SLICES:
            ov_p = box_overlap_1d(p_lo, p_hi, plo, phi)
            pts_l = []
            for b in range(len(y_edges) - 1):
                e0, e1 = y_edges[b], y_edges[b + 1]
                ym = 0.5 * (e0 + e1)
                ov_pos = box_overlap_1d(y_lo, y_hi, e0, e1)
                ov_mir = box_overlap_1d(-y_hi, -y_lo, e0, e1)
                ws = float(np.sum(ov_p * (ov_pos + ov_mir) * w))
                if ws <= 1e-6:
                    continue
                v1_f = 0.0 if abs(ym) < 1e-9 else float(np.sum(ov_p * (ov_pos - ov_mir) * wc1) / ws)
                v2_f = float(np.sum(ov_p * (ov_pos + ov_mir) * wc2) / ws)
                pts_l.append((ym, v1_f, v2_f))
            by_pt[ptok] = np.array(pts_l)
        out[sk] = by_pt
    return out


def plot_det_20_30_rapidity_flow():
    det_mods = [
        ("ksym5d_best", r"Det. Signed CF 5D Best ($K_0=252, m^*=0.744, L=55$)", "-", 2.35, 0.98),
        ("ks11_k246_qm416_m66_l80_ksm54", r"Det. Signed CF Low-$m^*$ ks11 ($K_0=246, m^*=0.662, L=80$)", "--", 1.85, 0.88),
        ("chieft", r"Det. Signed CF $\chi$EFT Anchor ($K_0=240, m^*=0.70, L=60$)", ":", 1.65, 0.80),
    ]
    sim = {t: load_det_20_30_ycm_profiles(t) for t, *_ in det_mods}
    exp = {}
    for sk, _, _, fn, _ in SPECIES:
        exp[sk] = {
            "v1": {e["qualifiers"].get("$p_{t}$ [GeV/c]"): np.array(e["points"])
                   for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{fn}.yaml")},
            "v2": {e["qualifiers"].get("$p_{t}$ [GeV/c]"): np.array(e["points"])
                   for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{fn}.yaml")},
        }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.800, bottom=0.072, wspace=0.18, hspace=0.17)
    fig.suptitle(
        r"DETERMINISTIC Signed Cooper–Frye (`--cf-mode integrate`) Triple-Differential Rapidity Flow $v_1(y_{\rm cm})$ & $v_2(y_{\rm cm})$"
        "\n"
        r"HADES Au+Au $1.23\;A$GeV (20–30% Centrality, EPJ A 59, 80 Fig. 8) — Smooth Zero-Noise Deterministic Curves (500 Ev)",
        fontsize=11.0, fontweight="bold", y=0.972,
    )
    for col, (sk, _, _, _, slbl) in enumerate(SPECIES):
        for row, (ok, ylbl, ylim) in enumerate([("v1", r"Directed Flow $v_1(y_{\rm cm})$", (-0.48, 0.48)),
                                                ("v2", r"Elliptic Flow $v_2(y_{\rm cm})$", (-0.23, 0.07))]):
            ax = axes[row, col]
            ax.axvspan(-Y_THERM, Y_THERM, color="#fefce8", alpha=0.75, zorder=0)
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
            for plo, phi, ptok, _, clr, mk in PT_SLICES:
                if 0.5 * (plo + phi) > PT_THERM[sk] * 1.45:
                    continue
                if ptok in exp[sk][ok]:
                    ep = exp[sk][ok][ptok]
                    ax.errorbar(ep[:, 0], ep[:, 1], yerr=np.maximum(ep[:, 2], 0.002), fmt=mk, ms=4.8,
                                color=clr, mfc="white", mew=1.25, elinewidth=1.0, capsize=1.8, zorder=5)
                for mtag, _, ls, lw, alp in det_mods:
                    arr = sim[mtag][sk][ptok]
                    if len(arr):
                        ax.plot(arr[:, 0], arr[:, 1 if ok == "v1" else 2], color=clr, ls=ls, lw=lw, alpha=alp, zorder=4)
            if row == 0:
                ax.set_title(f"{slbl} ($u_{{t0}}<1 \\Rightarrow p_T<{PT_THERM[sk]:.2f}$ GeV/$c$)", fontweight="bold")
            else:
                ax.set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$")
            if col == 0:
                ax.set_ylabel(ylbl)
            ax.set_xlim(-0.78, 0.78); ax.set_ylim(*ylim); ax.grid(alpha=0.22)

    h1 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.25, lw=1.8, ms=5.0, label=l) for *_, l, c, m in PT_SLICES]
    h2 = [Line2D([0], [0], color="#1e293b", ls=ls, lw=lw, label=ml) for _, ml, ls, lw, _ in det_mods]
    h2.append(Patch(facecolor="#fef08a", edgecolor="#eab308", alpha=0.55, label=r"Thermal Core $|y_0| < 0.50$ ($|y_{\rm cm}| < 0.37$)"))
    fig.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=5, fontsize=8.3, frameon=True)
    fig.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.50, 0.880), ncol=4, fontsize=8.1, frameon=True)
    save_fig(fig, "hades_5d_det_cf_20_30_rapidity_flow.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_det_cf_20_30_rapidity_flow.png")


def main():
    ref, rows_mc, all_targets = assemble_18_wigner100_5d_runs()
    f9_hep = load_fig9_midrap_v2_hep()
    rows_det = build_18_deterministic_runs(f9_hep)
    det_best = load_det_best_centrality(f9_hep)
    ab = json.load(open(KSYM_DIR / "ksym5d_best_analysis.json", "r", encoding="utf-8"))

    ch_pdt, ch_dt = get_or_sample_det_chains(rows_det, all_targets)
    ch_mc = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    st_pdt = stat_dict(ch_pdt)

    rng = np.random.default_rng(203401)
    sub_pdt = ch_pdt[rng.choice(len(ch_pdt), min(600, len(ch_pdt)), replace=False)]
    sub_dt = ch_dt[rng.choice(len(ch_dt), min(600, len(ch_dt)), replace=False)]
    sub_mc = ch_mc[rng.choice(len(ch_mc), min(600, len(ch_mc)), replace=False)]

    sc = score_posteriors_by_species(rows_det, all_targets, sub_dt, sub_pdt)
    json.dump(sc, open(KSYM_DIR / "det_cf_observable_scorecard.json", "w"), indent=2)
    print("=== Deterministic Signed CF Reduced chi2 Scorecard ===")
    for k, v in sc.items():
        print(f"  {k:18s} ({v['n_targets']:2d} targets, sum_w={v['sum_omega']:5.2f}): "
              f"Full(p+d+t)={v['full_pdt_posterior_wchi2']:.3f}  |  No-Protons(d+t)={v['no_protons_posterior_wchi2']:.3f}")

    plot_det_centrality_flow(rows_det, rows_mc, det_best, ab, ref, sub_pdt, sub_dt, sub_mc, st_pdt)
    plot_det_eos_and_v2pt(rows_det, ref, sub_pdt, sub_dt)
    plot_det_20_30_rapidity_flow()


if __name__ == "__main__":
    main()
