#!/usr/bin/env python3
"""
Run SpiRIT Sn+Sn (E_lab/A = 270 MeV; 132Sn+124Sn and 108Sn+112Sn) for both:
  1. Unified Best Extracted Model (0.4-1.5 A GeV Peak EoS + 4D MDI + G-mat XS)
  2. Low-E Best Extracted Model (90-400 A MeV: K0=167, m*=0.880, Lam0=0.505, nu=0.785, p0_g=0.637)
and generate publication-grade APS figures comparing both directly against:
  - Kaneko et al. (PLB 822, 2021): Central (b0 < 0.15) dN/dy0 and cluster double ratios DR_{d/p}, DR_{t/p}
  - Kurata-Nishimura et al. (PLB 871, 2025): Mid-central (0.15 <= b0 <= 0.35) v1(y0) & v2(y0) for p, d, t, 3He, 4He
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spirit_unified")

from scipy.ndimage import gaussian_filter1d
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7
from fopi_8d_mdi_surrogate import Fast8DEosSurrogate
from spirit_sn_sn_utils import build_asymmetric_snsn_ctrp

BIN_FP32 = b7.BIN_FP32
EXP_JSON = ROOT / "scripts" / "spirit_exp_clusters_flow_270.json"
INIT_DIR = ROOT / "output" / "spirit_5d_clusters_flow"
OUT_DIR = ROOT / "output" / "spirit_unified_and_lowE"
GRIDS_DIR = OUT_DIR / "cf_grids"
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR

B_MAX_132_124 = 1.15 * (132.0 ** (1.0 / 3.0) + 124.0 ** (1.0 / 3.0))
B_MAX_108_112 = 1.15 * (108.0 ** (1.0 / 3.0) + 112.0 ** (1.0 / 3.0))

MN_GEV = 0.9389187
E_LAB = MN_GEV + 0.270
P_LAB = math.sqrt(E_LAB * E_LAB - MN_GEV * MN_GEV)
Y_NN_CM = 0.5 * 0.5 * math.log((E_LAB + P_LAB) / (E_LAB - P_LAB))


def build_models(surr: Fast8DEosSurrogate) -> dict[str, list[str]]:
    cmd_lowE = float(surr.cmd_batch_gev(np.array([0.880]), np.array([0.505]))[0]) * 1e3
    return {
        "unified_best": [
            "--eos", "chieft",
            "--k0-mev", "224.96", "--q0-mev", "-415.05",
            "--eos-step-mev", "12.00", "--eos-step-ut", "2.7413",
            "--eos-step-wt", "0.1064", "--eos-conformal-uc", "3.0073",
            "--cmd-mev", "-115.054", "--lam-md-gev", "0.6500",
            "--md-sat-kappa", "0.5580", "--md-lam-beta", "-0.1210",
            "--esym-mev", "31.198", "--lsym-mev", "52.80",
            "--ksym-mev", "-187.00", "--md-iso-mev", "9.687",
            "--in-medium-ec", "on", "--in-medium-xs", "on",
            "--xs-screen-nu", "2.15", "--xs-screen-nu-hi", "3.08",
            "--xs-screen-p0-gev", "0.74", "--gmat-p0-gev", "0.65",
        ],
        "lowE_best": [
            "--eos", "chieft",
            "--k0-mev", "166.72", "--q0-mev", "-350.00",
            "--cmd-mev", f"{cmd_lowE:.3f}", "--lam-md-gev", "0.5050",
            "--md-sat-kappa", "0.3000", "--md-lam-beta", "0.0000",
            "--esym-mev", "31.198", "--lsym-mev", "52.80",
            "--ksym-mev", "-187.00", "--md-iso-mev", "9.687",
            "--in-medium-ec", "on", "--in-medium-xs", "on",
            "--xs-screen-nu", "0.785", "--gmat-p0-gev", "0.637",
        ],
    }


def run_one_job(model_name: str, cli_flags: list[str], sys_tag: str, cent_tag: str, init_fp: Path, nev: int):
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    out_js = GRIDS_DIR / f"{model_name}_{sys_tag}_{cent_tag}.json"
    if out_js.exists() and out_js.stat().st_size > 2048:
        return model_name, sys_tag, cent_tag, 0.0, True

    tmp_js = GRIDS_DIR / f"{model_name}_{sys_tag}_{cent_tag}.tmp.json"
    seed_map = {
        ("Sn132_Sn124", "c1"): "99101",
        ("Sn108_Sn112", "c1"): "99102",
        ("Sn132_Sn124", "c2"): "99201",
        ("Sn108_Sn112", "c2"): "99202",
    }
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate-outward",
        "--cf-grid-halo", "on", "--hcgf-split", "off",
        "--init-particles", str(init_fp), "--nevents", str(nev),
        "--elab-amev", "270.0", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--box", "68.0", "--grid", "56",
        "--steps", "260", "--dt", "0.30", "--substeps", "2",
    ] + cli_flags + [
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", "0.02000", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4",
        "--seed", seed_map[(sys_tag, cent_tag)],
        "--out-cf-grid", str(tmp_js),
    ]
    t0 = time.time()
    cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt_s = time.time() - t0
    tmp_js.replace(out_js)
    (GRIDS_DIR / f"{model_name}_{sys_tag}_{cent_tag}.log").write_text(cp.stdout, encoding="utf-8")
    return model_name, sys_tag, cent_tag, dt_s, False


def load_cf_y0_moments(model_name: str, st: str, ct: str):
    ap, at = (132, 124) if st == "Sn132_Sn124" else (108, 112)
    jg = json.load(open(GRIDS_DIR / f"{model_name}_{st}_{ct}.json"))
    y_aa = 0.5 * math.log((ap * E_LAB + at * MN_GEV + ap * P_LAB) / (ap * E_LAB + at * MN_GEV - ap * P_LAB))
    dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
    y0 = (jg["ymin"] + (np.arange(jg["ny"]) + 0.5) * dy + y_aa) / Y_NN_CM - 1.0
    dy0 = dy / Y_NN_CM
    out = {}
    for sp in ["p", "n", "d", "t", "3He", "4He"]:
        arr = np.array(jg["species"][sp], dtype=np.float64)
        iy = arr[:, 0].astype(int)
        w = np.bincount(iy, weights=arr[:, 2], minlength=jg["ny"])
        c1 = np.bincount(iy, weights=arr[:, 3], minlength=jg["ny"])
        c2 = np.bincount(iy, weights=arr[:, 4], minlength=jg["ny"])
        v1 = np.where(w > 1e-6, c1 / np.maximum(w, 1e-12), np.nan)
        v2 = np.where(w > 1e-6, c2 / np.maximum(w, 1e-12), np.nan)
        out[sp] = {"dndy0": w / dy0, "w": w, "v1": v1, "v2": v2}
    return y0, out


def main():
    surr = Fast8DEosSurrogate()
    models = build_models(surr)
    nev_c1, nev_c2 = 60, 120
    INIT_DIR.mkdir(parents=True, exist_ok=True)
    inits = {
        ("Sn132_Sn124", "c1"): (INIT_DIR / f"init_Sn132_Sn124_c1_nev{nev_c1}.ctrp", 132, 124, 0.0, 0.15 * B_MAX_132_124, nev_c1, 71001),
        ("Sn108_Sn112", "c1"): (INIT_DIR / f"init_Sn108_Sn112_c1_nev{nev_c1}.ctrp", 108, 112, 0.0, 0.15 * B_MAX_108_112, nev_c1, 71002),
        ("Sn132_Sn124", "c2"): (INIT_DIR / f"init_Sn132_Sn124_c2_nev{nev_c2}.ctrp", 132, 124, 0.15 * B_MAX_132_124, 0.35 * B_MAX_132_124, nev_c2, 72001),
        ("Sn108_Sn112", "c2"): (INIT_DIR / f"init_Sn108_Sn112_c2_nev{nev_c2}.ctrp", 108, 112, 0.15 * B_MAX_108_112, 0.35 * B_MAX_108_112, nev_c2, 72002),
    }
    for (st, ct), (fp, ap_n, at_n, blo, bhi, nev, sd) in inits.items():
        if not fp.exists():
            build_asymmetric_snsn_ctrp(fp, ap_n, 50, at_n, 50, nev, b_max_fm=bhi, b_min_fm=blo, elab_amev=270.0, seed=sd)

    jobs = []
    for mname, cli in models.items():
        for (st, ct), (fp, _, _, _, _, nev, _) in inits.items():
            jobs.append((mname, cli, st, ct, fp, nev))

    print(f"=== Launching {len(jobs)} SpiRIT 270 A MeV GPU Jobs (2 models x 2 systems x 2 centralities, workers=2) ===", flush=True)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *jb) for jb in jobs]
        for fut in as_completed(futs):
            mn, st, ct, dt_s, cached = fut.result()
            done += 1
            jg = json.load(open(GRIDS_DIR / f"{mn}_{st}_{ct}.json"))
            print(f"[{done}/{len(jobs)}] {mn:12s} {st} {ct} ({'cached' if cached else f'{dt_s:5.1f}s'}) | "
                  f"B_cf+halo={jg['B_cf']+jg['B_halo']:.1f} <T>={jg['mean_T_fr_mev']:.2f} MeV | wall {(time.time()-t0)/60:.1f}m", flush=True)

    exp = json.load(open(EXP_JSON, "r", encoding="utf-8"))
    k1 = exp["kaneko_plb2021_136681"]
    k2 = exp["kurata_plb2025_139970"]

    fig_mod.set_aps_rc()

    # 1. Flow Figure: 2x2 (top: v1(y0), bottom: v2(y0); left: 132Sn+124Sn, right: 108Sn+112Sn)
    sp_flow = [
        ("p",   r"$p$",            "#1b2631", "o"),
        ("d",   r"$d$",            "#1d4ed8", "s"),
        ("t",   r"$t$",            "#b91c1c", "^"),
        ("3He", r"$^3\mathrm{He}$","#0f766e", "v"),
        ("4He", r"$^4\mathrm{He}$","#6d28d9", "D"),
    ]
    fig_f, axes_f = plt.subplots(2, 2, figsize=(9.4, 8.6), sharex=True)
    fig_f.subplots_adjust(left=0.095, right=0.980, top=0.885, bottom=0.080, wspace=0.18, hspace=0.14)

    for ci, (st, st_lbl) in enumerate([("Sn132_Sn124", r"$^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$"),
                                        ("Sn108_Sn112", r"$^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$")]):
        y0_u, m_u = load_cf_y0_moments("unified_best", st, "c2")
        y0_l, m_l = load_cf_y0_moments("lowE_best", st, "c2")

        # Top: v1(y0)
        ax = axes_f[0, ci]
        ax.axhline(0.0, color="0.55", ls=":", lw=0.8)
        ax.axvline(0.0, color="0.55", ls=":", lw=0.8)
        for sp, _, col, mk in sp_flow:
            ep = k2["fig4_v1_y0"][st][sp]
            ax.errorbar([q["y0"] for q in ep], [q["v1"] for q in ep], yerr=[q["err"] for q in ep],
                        fmt=mk, ms=4.3, color=col, mfc="white", mew=1.15, capsize=1.6, lw=0.9, zorder=5)
            sel_u = (np.abs(y0_u) <= 0.85) & np.isfinite(m_u[sp]["v1"])
            sel_l = (np.abs(y0_l) <= 0.85) & np.isfinite(m_l[sp]["v1"])
            ax.plot(y0_u[sel_u], m_u[sp]["v1"][sel_u], color=col, ls="-", lw=1.9, zorder=4)
            ax.plot(y0_l[sel_l], m_l[sp]["v1"][sel_l], color=col, ls="--", lw=1.6, alpha=0.85, zorder=3.5)
        ax.set_xlim(-0.92, 0.92)
        ax.set_ylim(-0.62, 0.62)
        if ci == 0:
            ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({'a' if ci==0 else 'b'}) {st_lbl}", tag_xy=(0.06, 0.92))

        # Bottom: v2(y0)
        ax = axes_f[1, ci]
        ax.axhline(0.0, color="0.55", ls=":", lw=0.8)
        ax.axvline(0.0, color="0.55", ls=":", lw=0.8)
        for sp, _, col, mk in sp_flow:
            ep = k2["fig6_v2_y0"][st][sp]
            ax.errorbar([q["y0"] for q in ep], [q["v2"] for q in ep], yerr=[q["err"] for q in ep],
                        fmt=mk, ms=4.3, color=col, mfc="white", mew=1.15, capsize=1.6, lw=0.9, zorder=5)
            sel_u = (np.abs(y0_u) <= 0.72) & np.isfinite(m_u[sp]["v2"])
            sel_l = (np.abs(y0_l) <= 0.72) & np.isfinite(m_l[sp]["v2"])
            ax.plot(y0_u[sel_u], gaussian_filter1d(m_u[sp]["v2"][sel_u], sigma=0.9, mode="nearest"), color=col, ls="-", lw=1.9, zorder=4)
            ax.plot(y0_l[sel_l], gaussian_filter1d(m_l[sp]["v2"][sel_l], sigma=0.9, mode="nearest"), color=col, ls="--", lw=1.6, alpha=0.88, zorder=3.5)
        ax.set_xlim(-0.92, 0.92)
        ax.set_ylim(-0.14, 0.10)
        ax.set_xlabel(r"Normalized Rapidity $y_0$")
        if ci == 0:
            ax.set_ylabel(r"Elliptic Flow $v_2(y_0)$")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({'c' if ci==0 else 'd'}) {st_lbl}", tag_xy=(0.50, 0.92))

    handles = [Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.15, ms=4.8, lw=1.9, label=lbl) for _, lbl, col, mk in sp_flow]
    handles += [
        Line2D([0], [0], color="0.2", ls="-", lw=2.0, label=r"Unified Best ($0.4$–$1.5\;A\,\mathrm{GeV}$)"),
        Line2D([0], [0], color="0.2", ls="--", lw=1.7, label=r"Low-$E$ Best ($90$–$400\;A\,\mathrm{MeV}$)"),
        Line2D([0], [0], color="0.2", marker="o", mfc="white", mew=1.2, ms=4.8, ls="none", label=r"S$\pi$RIT ($270\;A\,\mathrm{MeV}$, PLB 871)"),
    ]
    fig_f.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 0.985), frameon=False, fontsize=8.3)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_f.savefig(d / "spirit_unified_vs_lowE_flow.png", dpi=260)
    plt.close(fig_f)

    # 2. Central dN/dy0 and Cluster Double Ratios (1x3)
    fig_y, axes_y = plt.subplots(1, 3, figsize=(11.6, 4.15))
    fig_y.subplots_adjust(left=0.072, right=0.985, top=0.835, bottom=0.145, wspace=0.22)
    sp_y = [("p", r"$p$", "#1b2631", "o"), ("d", r"$d$", "#1d4ed8", "s"), ("t", r"$t$", "#b91c1c", "^")]

    y0_132_u, m_132_u = load_cf_y0_moments("unified_best", "Sn132_Sn124", "c1")
    y0_108_u, m_108_u = load_cf_y0_moments("unified_best", "Sn108_Sn112", "c1")
    y0_132_l, m_132_l = load_cf_y0_moments("lowE_best", "Sn132_Sn124", "c1")
    y0_108_l, m_108_l = load_cf_y0_moments("lowE_best", "Sn108_Sn112", "c1")

    for ci, (st, st_lbl, y0_u, mu, y0_l, ml) in enumerate([
        ("Sn132_Sn124", r"$^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$", y0_132_u, m_132_u, y0_132_l, m_132_l),
        ("Sn108_Sn112", r"$^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$", y0_108_u, m_108_u, y0_108_l, m_108_l),
    ]):
        ax = axes_y[ci]
        for sp, lbl, col, mk in sp_y:
            ep = k1["fig2_dN_dy0"][st][sp]
            ax.errorbar([q["y0"] for q in ep], [q["dN_dy0"] for q in ep], yerr=[q["err"] for q in ep],
                        fmt=mk, ms=4.3, color=col, mfc="white", mew=1.15, capsize=1.6, lw=0.9, zorder=5)
            sel_u = (y0_u >= -0.55) & (y0_u <= 0.75)
            sel_l = (y0_l >= -0.55) & (y0_l <= 0.75)
            ax.plot(y0_u[sel_u], mu[sp]["dndy0"][sel_u], color=col, ls="-", lw=2.0, zorder=4)
            ax.plot(y0_l[sel_l], ml[sp]["dndy0"][sel_l], color=col, ls="--", lw=1.6, alpha=0.85, zorder=3.5)
        ax.set_xlim(-0.55, 0.75)
        ax.set_ylim(0.0, 22.0)
        ax.set_xlabel(r"Normalized Rapidity $y_0$")
        if ci == 0:
            ax.set_ylabel(r"$dN/dy_0$ ($b_0 < 0.15$)")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({'a' if ci==0 else 'b'}) {st_lbl}", tag_xy=(0.06, 0.92))

    # (c) Cluster Double Ratios DR_{d/p} and DR_{t/p}
    ax = axes_y[2]
    ax.axhline(1.0, color="0.55", ls=":", lw=0.8)
    for dr_key, sp_num, col, mk, lbl in [
        ("DR_d_over_p", "d", "#1d4ed8", "s", r"$\mathrm{DR}_{d/p}$"),
        ("DR_t_over_p", "t", "#b91c1c", "^", r"$\mathrm{DR}_{t/p}$"),
    ]:
        ep = k1["fig3_double_ratios"][dr_key]
        ax.errorbar([q["y0"] for q in ep], [q["dr"] for q in ep], yerr=[q["err"] for q in ep],
                    fmt=mk, ms=4.3, color=col, mfc="white", mew=1.15, capsize=1.6, lw=0.9, zorder=5, label=lbl)
        y_q = np.linspace(-0.48, 0.68, 25)
        for mu132, y132, mu108, y108, ls in [
            (m_132_u, y0_132_u, m_108_u, y0_108_u, "-"),
            (m_132_l, y0_132_l, m_108_l, y0_108_l, "--"),
        ]:
            r132 = np.interp(y_q, y132, mu132[sp_num]["dndy0"]) / np.maximum(np.interp(y_q, y132, mu132["p"]["dndy0"]), 1e-6)
            r108 = np.interp(y_q, y108, mu108[sp_num]["dndy0"]) / np.maximum(np.interp(y_q, y108, mu108["p"]["dndy0"]), 1e-6)
            ax.plot(y_q, r132 / np.maximum(r108, 1e-6), color=col, ls=ls, lw=1.9)
    ax.set_xlim(-0.55, 0.75)
    ax.set_ylim(0.95, 2.25)
    ax.set_xlabel(r"Normalized Rapidity $y_0$")
    ax.set_ylabel(r"Double Ratio $\mathrm{DR}_{c/p}(y_0)$")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c) Sn+Sn Double Ratios", tag_xy=(0.06, 0.12))

    hy = [Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.15, ms=4.8, lw=1.9, label=lbl) for _, lbl, col, mk in sp_y]
    hy += [
        Line2D([0], [0], color="0.2", ls="-", lw=2.0, label=r"Unified Best ($0.4$–$1.5\;A\,\mathrm{GeV}$)"),
        Line2D([0], [0], color="0.2", ls="--", lw=1.7, label=r"Low-$E$ Best ($90$–$400\;A\,\mathrm{MeV}$)"),
        Line2D([0], [0], color="0.2", marker="o", mfc="white", mew=1.2, ms=4.8, ls="none", label=r"S$\pi$RIT ($270\;A\,\mathrm{MeV}$, PLB 822)"),
    ]
    fig_y.legend(handles=hy, loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.99), frameon=False, fontsize=8.4)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_y.savefig(d / "spirit_unified_vs_lowE_yields_and_dr.png", dpi=260)
    plt.close(fig_y)
    print("Saved spirit_unified_vs_lowE_flow.png and spirit_unified_vs_lowE_yields_and_dr.png", flush=True)


if __name__ == "__main__":
    main()
