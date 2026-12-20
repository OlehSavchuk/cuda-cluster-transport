#!/usr/bin/env python3
"""
Compare 5D Pure-EOS Bayesian Posterior Predictive Observables & Equation-of-State Bands
WHEN PROTONS ARE EXCLUDED (Conditioned on Composite Clusters d + t Only) vs. Full (p + d + t):
  1. hades_5d_noprotons_centrality_observables.png : 3x3 grid of dv1/dy0, v2, <d^2v2/dy0^2> vs centrality
                                                     highlighting Out-of-Sample Proton predictions vs Fitted d & t.
  2. hades_5d_noprotons_eos_and_v2pt.png           : 2x2 grid of P_SNM(n_B), E_sym(n_B), 20-30% v2(p_T),
                                                     and cluster-scaled v2(u_{t0})/A (No-Protons vs Full p+d+t).
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_noprotons_obs")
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
from hades_yield_weight_utils import YW_DIR, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, CKS, CLBLS, CX, SP_STYLE
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS, build_wide_surrogates
from run_hades_5d_ksym_500ev_design import KSYM_DIR
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import UniversalKriging5DEos, assemble_18_wigner100_5d_runs
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch

m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS


def fit_gp_wide(X5: np.ndarray, y: np.ndarray, e: np.ndarray) -> UniversalKriging5DEos:
    return UniversalKriging5DEos(X5, y, e)


def score_posteriors_by_species(rows: list, all_targets: list, sub_dt: np.ndarray, sub_pdt: np.ndarray) -> dict:
    X5 = np.array([r["theta5_eos"] for r in rows])
    med_dt = np.median(sub_dt, axis=0)[None, :]
    med_pdt = np.median(sub_pdt, axis=0)[None, :]
    buckets = {k: {"dt_chi2": 0.0, "pdt_chi2": 0.0, "w_sum": 0.0, "n": 0}
               for k in ("p_out_of_sample", "d_fitted", "t_fitted", "dt_combined", "pdt_all")}
    for t in all_targets:
        vals = []
        for r in rows:
            cn = r["cent"][t["ck"]][t["section"]][t["sp"]]
            mv, me = cn[t["wtag"]] if t["obs"] == "pair" else (
                cn[t["obs"]] if t["section"] == "th_int" else cn[t["wtag"]][t["obs"]]
            )
            vals.append((mv, me))
        y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
        e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
        if np.count_nonzero(np.isfinite(y)) < 12:
            continue
        gp = fit_gp_wide(X5, y, e)
        mu_dt, vr_dt = gp.predict(med_dt)
        mu_pdt, vr_pdt = gp.predict(med_pdt)
        ev = t["err"] ** 2 + t["sys"] ** 2
        c_dt = float(((mu_dt[0] - t["exp"]) ** 2) / max(ev + vr_dt[0], 1e-8))
        c_pdt = float(((mu_pdt[0] - t["exp"]) ** 2) / max(ev + vr_pdt[0], 1e-8))
        w = float(t["omega"])
        keys = ["pdt_all"]
        if t["sp"] == "p":
            keys.append("p_out_of_sample")
        elif t["sp"] == "d":
            keys.extend(["d_fitted", "dt_combined"])
        else:
            keys.extend(["t_fitted", "dt_combined"])
        for bk in keys:
            buckets[bk]["dt_chi2"] += w * c_dt
            buckets[bk]["pdt_chi2"] += w * c_pdt
            buckets[bk]["w_sum"] += w
            buckets[bk]["n"] += 1
    out = {}
    for bk, d in buckets.items():
        ws = max(d["w_sum"], 1e-9)
        out[bk] = {
            "n_targets": d["n"],
            "sum_omega": round(d["w_sum"], 2),
            "no_protons_posterior_wchi2": round(d["dt_chi2"] / ws, 3),
            "full_pdt_posterior_wchi2": round(d["pdt_chi2"] / ws, 3),
        }
    return out


def plot_centrality_noprotons(rows: list, ab: dict, ref: dict, sub_dt: np.ndarray, sub_pdt: np.ndarray, nsum: dict):
    X5 = np.array([r["theta5_eos"] for r in rows])
    ks11 = next(r for r in rows if r["name"].startswith("ks11_"))
    mods = ab["models"]

    bands = {}
    for post_key, sub in [("dt", sub_dt), ("pdt", sub_pdt)]:
        bands[post_key] = {"fig10_th": {}, "th_int": {}}
        for sec in ("fig10_th", "th_int"):
            for sp in ("p", "d", "t"):
                bands[post_key][sec][sp] = {}
                wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
                for wt in wtags:
                    bands[post_key][sec][sp][wt] = {}
                    for obs in ("dv1_dy0", "v2", "d2v2_dy02"):
                        lo_l, md_l, hi_l = [], [], []
                        for ck in CKS:
                            vals = [r["cent"][ck][sec][sp][obs] if sec == "th_int" else r["cent"][ck][sec][sp][wt][obs] for r in rows]
                            y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                            e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                            mu, _ = fit_gp_wide(X5, y, e).predict(sub)
                            lo_l.append(float(np.percentile(mu, 16)))
                            md_l.append(float(np.percentile(mu, 50)))
                            hi_l.append(float(np.percentile(mu, 84)))
                        bands[post_key][sec][sp][wt][obs] = (lo_l, md_l, hi_l)

    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    exp_f10 = {"dv1_dy0": {}, "v2": {}}
    for fn, obs in [("figure_10_v1_centrality.yaml", "dv1_dy0"), ("figure_10_v2_centrality.yaml", "v2")]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue
            exp_f10[obs].setdefault(sp, {})["pt_06_09" if is_low else "pt_15_18"] = ent["points"]

    st_dt = nsum["chieft_plus_hades_no_protons"]["stats"]
    plt.rcParams.update({"font.size": 9.1, "axes.titlesize": 9.8, "axes.labelsize": 9.4,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 11.9), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.830, bottom=0.058, wspace=0.19, hspace=0.22)
    fig.suptitle(
        "Observable Behavior When Protons Are EXCLUDED ($d + t$ Clusters-Only 5D Fit vs. Full $p + d + t$ Fit)\n"
        rf"No-Protons Posterior: $K_0={st_dt['K0_mev']['median']:.0f}$ MeV, $Q_0={st_dt['Q0_mev']['median']:.0f}$ MeV, "
        rf"$m^*_0/m_N={st_dt['mstar_ratio']['median']:.3f}$, $L={st_dt['L_mev']['median']:.1f}$ MeV, "
        rf"$K_{{\rm sym}}={st_dt['Ksym_mev']['median']:.0f}$ MeV (500 Ev/Cent)",
        fontsize=11.1, fontweight="bold", y=0.973,
    )

    b_sh = {s: mods["ksym5d_best"]["baryon_profiles_20_30"][s]["baryon_th_tot"] for s in ("p", "d", "t")}
    sp_cols = [
        ("p", "Protons ($p, A=1$) — EXCLUDED (Out-of-Sample)", r"$0.6<p_T<0.9$ GeV/$c$ ($u_{t0}=0.90$)"),
        ("d", "Deuterons ($d, A=2$) — FITTED IN $d+t$",        r"$0.6<p_T<0.9$ GeV/$c$ ($u_{t0}=0.49$)"),
        ("t", "Tritons ($t, A=3$) — FITTED IN $d+t$",          r"$0.6<p_T<0.9$ ($u_{t0}=0.33$) & $1.5<p_T<1.8$ ($u_{t0}=0.73$)"),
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
            if sp == "p":
                ax.set_facecolor("#fffbeb")
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            wtags = ["th_int"] if sec == "th_int" else (["pt_06_09", "pt_15_18"] if sp == "t" else ["pt_06_09"])
            for w_i, wt in enumerate(wtags):
                lo_pdt, md_pdt, hi_pdt = bands["pdt"][sec][sp][wt][obs]
                lo_dt, md_dt, hi_dt = bands["dt"][sec][sp][wt][obs]
                c_pdt = "#059669" if w_i == 0 else "#0284c7"
                c_dt = "#7c3aed" if w_i == 0 else "#ea580c"
                ax.fill_between(CX, lo_pdt, hi_pdt, color=c_pdt, alpha=0.17, zorder=1)
                ax.plot(CX, md_pdt, color=c_pdt, ls="-.", lw=1.8, alpha=0.90, zorder=2)
                ax.fill_between(CX, lo_dt, hi_dt, color=c_dt, alpha=0.27, zorder=2)
                ax.plot(CX, md_dt, color=c_dt, ls="-", lw=2.45, zorder=4)
                ys_ks11 = [(ks11["cent"][ck][sec][sp][obs][0] if sec == "th_int"
                            else ks11["cent"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                ys_best = [(mods["ksym5d_best"]["centrality"][ck][sec][sp][obs][0] if sec == "th_int"
                            else mods["ksym5d_best"]["centrality"][ck][sec][sp][wt][obs][0]) for ck in CKS]
                ax.plot(CX, ys_ks11, color=c_dt, ls="--", lw=1.65, alpha=0.88, zorder=3)
                ax.plot(CX, ys_best, color=c_pdt, ls=":", lw=1.75, alpha=0.90, zorder=3)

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
                ax.set_title(f"{sttl}\n{wnote}", fontweight="bold",
                             color=("#92400e" if sp == "p" else "#0f172a"), fontsize=9.3)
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
        Patch(facecolor="#7c3aed", alpha=0.30, label=r"No-Protons ($d+t$) GP 68% CI + Median (solid)"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.7, label=r"Direct QMD Low-$m^*$ ks11 ($m^*=0.662$, 500 ev)"),
        Patch(facecolor="#059669", alpha=0.20, label=r"With-Protons ($p+d+t$) GP 68% CI + Median (dash-dot)"),
        Line2D([0], [0], color="#059669", ls=":", lw=1.8, label=r"Direct QMD 5D Best ($m^*=0.744$, 500 ev)"),
        Patch(facecolor="#fef3c7", edgecolor="#f59e0b", label="Amber Column = Out-of-Sample Free-Proton Prediction"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.920), ncol=4, fontsize=8.0, frameon=True)
    save_fig(fig, "hades_5d_noprotons_centrality_observables.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_noprotons_centrality_observables.png")


def load_hades_v2_pt_ycm010() -> dict:
    """Reconstruct exact HADES |y_cm| < 0.10 v_2(p_T) data from EPJA 2023 Fig. 8 (|y|<0.05 & 0.05<|y|<0.15)
    and Fig. 9 (|y|<0.05 & 0.15<|y|<0.25, exact through O(y_cm^3): (15/16) v2_{<0.05} + (1/16) v2_{0.15..0.25})."""
    f9_005 = load_fig9_midrap_v2_hep()
    out = {}
    for sp, fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        e9 = {e["qualifiers"].get("$y_{cm}$"): {round(p[0], 4): (p[1], p[2]) for p in e["points"]}
              for e in parse_hep_yaml(HEP_EPJA / f"figure_9_v2_pt_{fn}.yaml")}
        e8_010 = {}
        for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{fn}.yaml"):
            ptok = e["qualifiers"].get("$p_{t}$ [GeV/c]", "")
            if "-" not in ptok:
                continue
            pmid = round(0.5 * sum(float(x) for x in ptok.split("-")), 4)
            pts = {round(p[0], 2): (p[1], p[2]) for p in e["points"]}
            if 0.0 in pts and (-0.1 in pts or 0.1 in pts):
                sides = [pts[y] for y in (-0.1, 0.1) if y in pts]
                v_s = sum(s[0] for s in sides) / len(sides)
                e_s = (sum(s[1] ** 2 for s in sides) ** 0.5) / len(sides)
                e8_010[pmid] = (0.75 * pts[0.0][0] + 0.25 * v_s, ((0.75 * pts[0.0][1]) ** 2 + (0.25 * e_s) ** 2) ** 0.5)
        rows_sp = []
        for pt_c, v0, e0 in f9_005[sp]:
            pk = round(pt_c, 4)
            if pk in e8_010:
                v10, er10 = e8_010[pk]
            else:
                sides9 = [e9.get(yk, {}).get(pk) for yk in ("-0.25 - -0.15", "0.15 - 0.25")]
                sides9 = [s for s in sides9 if s is not None]
                if sides9:
                    v_s = sum(s[0] for s in sides9) / len(sides9)
                    e_s = (sum(s[1] ** 2 for s in sides9) ** 0.5) / len(sides9)
                    v10 = (15.0 / 16.0) * v0 + (1.0 / 16.0) * v_s
                    er10 = (((15.0 / 16.0) * e0) ** 2 + ((1.0 / 16.0) * e_s) ** 2) ** 0.5
                else:
                    v10, er10 = v0, e0
            rows_sp.append([pt_c, float(v10), float(er10)])
        out[sp] = rows_sp
    return out


def plot_eos_and_v2pt_noprotons(rows: list, ref: dict, sub_dt: np.ndarray, sub_pdt: np.ndarray):
    X5 = np.array([r["theta5_eos"] for r in rows])
    f9_hep = load_hades_v2_pt_ycm010()
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()

    _, p_dt, _ = eval_ext_eos_batch(sub_dt[:, 0], sub_dt[:, 1], sub_dt[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_pdt, _ = eval_ext_eos_batch(sub_pdt[:, 0], sub_pdt[:, 1], sub_pdt[:, 2], ms_g, u_g, E_tab, D_tab)
    i2 = int(np.argmin(np.abs(u_g - 2.0)))
    p2_pdt = float(np.percentile(p_pdt[:, i2], 50)); p2_dt = float(np.percentile(p_dt[:, i2], 50))
    ms_pdt = float(np.median(sub_pdt[:, 2])); ms_dt = float(np.median(sub_dt[:, 2]))
    L_pdt, Ks_pdt = float(np.median(sub_pdt[:, 3])), float(np.median(sub_pdt[:, 4]))
    L_dt, Ks_dt = float(np.median(sub_dt[:, 3])), float(np.median(sub_dt[:, 4]))

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.075, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"Dense-Matter EoS & 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10$) When Protons Are Excluded ($d+t$ Only vs. Full $p+d+t$)"
        "\n"
        rf"Showing Convergence of $P_{{\rm SNM}}(2n_0)$ & $E_{{\rm sym}}(n_B)$ and Reduced $m^*_0/m_N$ Gap (${ms_pdt:.3f} \to {ms_dt:.3f}$, $\sim 1\sigma$)",
        fontsize=10.9, fontweight="bold", y=0.970,
    )

    # (a) P_SNM(n_B / n_0)
    ax = axes[0, 0]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.26, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8],
                    color="#f59e0b", alpha=0.22, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_pdt[:, mu], 16, axis=0), np.percentile(p_pdt[:, mu], 84, axis=0),
                    color="#059669", alpha=0.22, label=rf"Full ($p+d+t$) 68% CI ($P(2n_0)={p2_pdt:.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_pdt[:, mu], 50, axis=0), color="#059669", ls="-.", lw=2.0)
    ax.fill_between(u_g[mu], np.percentile(p_dt[:, mu], 16, axis=0), np.percentile(p_dt[:, mu], 84, axis=0),
                    color="#7c3aed", alpha=0.30, label=rf"No-Protons ($d+t$) 68% CI ($P(2n_0)={p2_dt:.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="-", lw=2.4)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.9, loc="upper left"); ax.grid(alpha=0.25)

    # (b) E_sym(n_B / n_0)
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

    es_dt, es_pdt = es_eval(sub_dt), es_eval(sub_pdt)
    ax.fill_between(u_fine, np.percentile(es_pdt, 16, axis=0), np.percentile(es_pdt, 84, axis=0),
                    color="#059669", alpha=0.22, label=rf"Full ($p+d+t$) 68% CI ($L={L_pdt:.1f}, K_{{\rm sym}}={Ks_pdt:.0f}$)")
    ax.plot(u_fine, np.percentile(es_pdt, 50, axis=0), color="#059669", ls="-.", lw=2.0)
    ax.fill_between(u_fine, np.percentile(es_dt, 16, axis=0), np.percentile(es_dt, 84, axis=0),
                    color="#7c3aed", alpha=0.30, label=rf"No-Protons ($d+t$) 68% CI ($L={L_dt:.1f}, K_{{\rm sym}}={Ks_dt:.0f}$)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="-", lw=2.4)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=7.9, loc="upper left"); ax.grid(alpha=0.25)

    # (c) 20-30% Midrapidity v2(p_T) & (d) Cluster-scaled v2(u_{t0})/A from GP Posteriors
    max_b9 = max(max(ref["fig9_v2_pt_baryon"][s]) for s in ("p", "d", "t"))
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        px_l, ux_l, dt_lo, dt_md, dt_hi, pdt_md, wt_l = [], [], [], [], [], [], []
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut_c = (pt_c / mass) / U_PROJ
            if ut_c >= 1.00:
                continue
            btag = f"b{b_i:02d}"
            vals = [r["cent"]["c20_30"]["fig9_v2_pt"][sp].get(btag, [None, None]) for r in rows]
            y = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
            e = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
            if np.count_nonzero(np.isfinite(y)) < 12:
                continue
            msz = 2.8 + 6.5 * np.sqrt(max(ref["fig9_v2_pt_baryon"][sp][b_i], 0.0) / max(max_b9, 1e-9))
            mfc = "white" if sp == "p" else col
            axes[1, 0].errorbar([pt_c], [val], yerr=[max(err, 0.003)], fmt=mk, ms=msz, color=col, mfc=mfc, mew=1.4, capsize=1.8, zorder=6)
            axes[1, 1].errorbar([ut_c], [val / A], yerr=[max(err, 0.003) / A], fmt=mk, ms=msz, color=col, mfc=mfc, mew=1.4, capsize=1.8, zorder=6)
            gp = fit_gp_wide(X5, y, e)
            m_dt, v_dt = gp.predict(sub_dt); m_pdt, _ = gp.predict(sub_pdt)
            px_l.append(pt_c); ux_l.append(ut_c)
            wt_l.append(1.0 / max(float(np.nanmedian(e)) ** 2 + float(np.median(v_dt)), 1e-5))
            dt_lo.append(float(np.percentile(m_dt, 16))); dt_md.append(float(np.percentile(m_dt, 50))); dt_hi.append(float(np.percentile(m_dt, 84)))
            pdt_md.append(float(np.percentile(m_pdt, 50)))
        px_a, ux_a, wt_a = np.array(px_l), np.array(ux_l), np.array(wt_l)
        def sm3(arr):
            out_s = np.copy(arr)
            for i in range(len(arr)):
                sl = slice(max(0, i - 1), min(len(arr), i + 2))
                out_s[i] = float(np.sum(wt_a[sl] * arr[sl]) / np.sum(wt_a[sl]))
            return out_s
        dt_lo_a, dt_md_a, dt_hi_a, pdt_md_a = sm3(np.array(dt_lo)), sm3(np.array(dt_md)), sm3(np.array(dt_hi)), sm3(np.array(pdt_md))
        axes[1, 0].fill_between(px_a, dt_lo_a, dt_hi_a, color=col, alpha=0.22)
        axes[1, 0].plot(px_a, dt_md_a, color=col, ls="-", lw=2.35)
        axes[1, 0].plot(px_a, pdt_md_a, color=col, ls="-.", lw=1.75, alpha=0.85)
        axes[1, 1].fill_between(ux_a, dt_lo_a / A, dt_hi_a / A, color=col, alpha=0.22)
        axes[1, 1].plot(ux_a, dt_md_a / A, color=col, ls="-", lw=2.35)
        axes[1, 1].plot(ux_a, pdt_md_a / A, color=col, ls="-.", lw=1.75, alpha=0.85)

    for j, ttl, xl, yl in [
        (0, r"(c) 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", r"Transverse Momentum $p_T$ [GeV/$c$]", r"$v_2(p_T)$"),
        (1, r"(d) Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($|y_{\rm cm}|<0.10,\;p$ Out-of-Sample vs. $d,t$)", r"Scaled Transverse Velocity $u_{t0}$", r"$v_2(u_{t0})\;/\;A$"),
    ]:
        axes[1, j].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[1, j].set_title(ttl, fontweight="bold"); axes[1, j].set_xlabel(xl); axes[1, j].set_ylabel(yl); axes[1, j].grid(alpha=0.25)
    h_bot = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.4, ls="none", ms=6.2, label="Protons ($p$, Out-of-Sample)"),
        Line2D([0], [0], color="#1d4ed8", marker="s", ls="none", ms=6.2, label="Deuterons ($d$, Fitted)"),
        Line2D([0], [0], color="#dc2626", marker="^", ls="none", ms=6.2, label="Tritons ($t$, Fitted)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.35, label=r"No-Protons ($d+t$) Posterior + 68% CI"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.75, label=r"Full ($p+d+t$) Posterior Median"),
    ]
    axes[1, 0].legend(handles=h_bot, fontsize=7.6, loc="lower left")
    save_fig(fig, "hades_5d_noprotons_eos_and_v2pt.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_noprotons_eos_and_v2pt.png")


def main():
    ref, rows, all_targets = assemble_18_wigner100_5d_runs()
    ab = json.load(open(KSYM_DIR / "ksym5d_best_analysis.json", "r", encoding="utf-8"))
    nsum = json.load(open(KSYM_DIR / "ksym5d_noprotons_summary.json", "r", encoding="utf-8"))
    ch_dt = np.load(KSYM_DIR / "mcmc5d_ksym_noprotons_post.npy")
    ch_pdt = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    rng = np.random.default_rng(202899)
    sub_dt = ch_dt[rng.choice(len(ch_dt), min(600, len(ch_dt)), replace=False)]
    sub_pdt = ch_pdt[rng.choice(len(ch_pdt), min(600, len(ch_pdt)), replace=False)]

    sc = score_posteriors_by_species(rows, all_targets, sub_dt, sub_pdt)
    json.dump(sc, open(KSYM_DIR / "noprotons_observable_scorecard.json", "w"), indent=2)
    print("Nucleon-Weighted Reduced chi2 Scorecard (No-Protons Posterior vs Full p+d+t Posterior):")
    for k, v in sc.items():
        print(f"  {k:18s} ({v['n_targets']:2d} targets, sum_w={v['sum_omega']:5.2f}): "
              f"No-Protons(d+t)={v['no_protons_posterior_wchi2']:.3f}  |  Full(p+d+t)={v['full_pdt_posterior_wchi2']:.3f}")
    plot_centrality_noprotons(rows, ab, ref, sub_dt, sub_pdt, nsum)
    plot_eos_and_v2pt_noprotons(rows, ref, sub_dt, sub_pdt)


if __name__ == "__main__":
    main()
