#!/usr/bin/env python3
"""
Benchmark & Plot Parameter-Free Cross-Section Prescriptions (Zero Phenomenological Density Screening):
  1. dan_only   (CACHED): Danielewicz geometric ceiling (nu = 1.40) + (m*/m_N)^2 Jacobian + Pauli blocking
  2. mstar_pauli (NEW):   Hamiltonian (m*/m_N)^2 Jacobian + Pauli blocking ONLY (nu = 0, zero density screening)
  3. vac_pauli   (NEW):   Pure Vacuum Cross Sections + Pauli blocking ONLY (--in-medium-xs off, nu = 0)

Generates two STRICTLY SEPARATE figures:
  1. hades_20_30_vacuum_vs_mstar_pauli_xs.png (HADES Au+Au 1.23 AGeV, 20-30% centrality)
  2. fopi_04_10_15_vacuum_vs_mstar_pauli_xs.png (Pure FOPI Au+Au 0.4, 1.0, 1.5 AGeV, 0.25 < b_0 < 0.45)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_vac_pauli_xs")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from hades_eos_utils import HEP_EPJA, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, SP_STYLE
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010
from run_and_plot_danielewicz_urqmd_xs_interp import EOS_8D_MED_ARGS, OUT_XS_DIR, load_grid_avg
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_JSON, FOPI_MASS, fopi_kinematics
from run_fopi_400_to_1500_sat_mdi_design import B_RMS_FOPI
from run_hades_5d_ksym_500ev_design import BIN_FP32

XS_MODES = [
    ("dan_only",    ["--in-medium-xs", "on",  "--xs-screen-nu", "1.40", "--xs-urqmd-hi", "off"], ":",  1.85,
     r"Danielewicz $\nu\rho^{-2/3}$ + $(m^*/m_N)^2$ + Pauli"),
    ("mstar_pauli", ["--in-medium-xs", "on",  "--xs-screen-nu", "0.00", "--xs-urqmd-hi", "off"], "-.", 2.10,
     r"$(m^*/m_N)^2$ Jacobian + Pauli Only ($\nu=0$, No $\rho$ Screen)"),
    ("vac_pauli",   ["--in-medium-xs", "off", "--xs-screen-nu", "0.00", "--xs-urqmd-hi", "off"], "-",  2.45,
     r"Pure Vacuum $\sigma_{\rm vac}$ + Pauli Blocking Only"),
]


def run_job(stem: str, elab: float, b_fm: float, steps: int, fo_ev: int, nev: int, seed: int, xs_args: list[str]):
    OUT_XS_DIR.mkdir(parents=True, exist_ok=True)
    jfp = OUT_XS_DIR / f"{stem}.integrate_ov1.json"
    lfp = OUT_XS_DIR / f"{stem}.log"
    if jfp.exists() and jfp.stat().st_size > 256 and lfp.exists():
        return stem, 0.0, True
    tmp = OUT_XS_DIR / f"{stem}.tmp.json"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off", "--A-nuc", "197", "--Z-nuc", "79",
        "--qmd-L", "0.7225", "--wigner-sigma", "0.85", "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{elab:.1f}", "--impact-b", f"{b_fm:.4f}",
        "--nevents", str(nev), "--box", "50.0", "--grid", "100",
        "--steps", str(steps), "--dt", "0.20", "--substeps", "2",
        *EOS_8D_MED_ARGS, "--in-medium-ec", "on", *xs_args,
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", "0.02000", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", str(fo_ev), "--seed", str(seed),
        "--out-cf-grid", str(tmp),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Job {stem} failed (rc={res.returncode}):\nSTDERR:\n{res.stderr[-1200:]}\nSTDOUT:\n{res.stdout[-800:]}")
    tmp.replace(jfp)
    lfp.write_text(res.stdout, encoding="utf-8")
    return stem, time.time() - t0, False


def plot_hades_bench(h_map: dict):
    f9_hep = load_hades_v2_pt_ycm010()
    jg0 = h_map["dan_only"][0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]; dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.838, bottom=0.068, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"HADES Au+Au $1.23\;A$GeV (20–30% Centrality): Pure Vacuum $\sigma_{\rm vac}$ + Pauli vs. $(m^*/m_N)^2$ + Pauli vs. Danielewicz $\nu\rho^{-2/3}$"
        "\n"
        r"Fixed 8D Posterior Median EoS ($K_0=229$ MeV, $m^*_0/m_N=0.789$, $\Lambda_0=0.578$ GeV, $\kappa_{\rm md}=0.50$) | 168 Events, $100^3$ Wigner CF",
        fontsize=10.6, fontweight="bold", y=0.972,
    )

    # (a) Effective cross section vs p_cm at rho = 2.0 rho_0
    ax = axes[0, 0]
    pcm_g = np.linspace(0.18, 0.95, 120)
    # Approximate isospin-averaged vacuum NN elastic cross section [mb]
    svac = 24.0 + 38.0 / (1.0 + (pcm_g / 0.28) ** 2.6)
    # Momentum-dependent effective mass ratio m*(2 rho_0, p_cm)/m_N -> rises toward 1 with p_cm
    mstar_u2 = 0.79 + (1.0 - 0.79) * ((pcm_g ** 2) / (pcm_g ** 2 + 0.58 ** 2))
    j_u2 = mstar_u2 ** 2
    sig0_u2 = 10.0 * 1.40 * ((2.0 * 0.160) ** (-2.0 / 3.0))
    ax.plot(pcm_g, svac, color="#dc2626", ls="-", lw=2.45, label=r"Pure Vacuum $\sigma_{\rm vac}(p_{\rm cm})$ (+ Pauli)")
    ax.plot(pcm_g, j_u2 * svac, color="#7c3aed", ls="-.", lw=2.15, label=r"$(m^*/m_N)^2\,\sigma_{\rm vac}$ at $2\rho_0$ ($\nu=0$ + Pauli)")
    ax.plot(pcm_g, j_u2 * sig0_u2 * np.tanh(svac / sig0_u2), color="#0284c7", ls=":", lw=1.95,
            label=r"Danielewicz $\nu\rho^{-2/3}$ + $(m^*/m_N)^2$ at $2\rho_0$")
    for el_m, pv_m, lb_m in [(0.4, 0.433, "0.4 $A$GeV"), (1.0, 0.685, "1.0 $A$GeV"), (1.23, 0.760, "HADES 1.23"), (1.5, 0.839, "1.5 $A$GeV")]:
        ax.axvline(pv_m, color="#94a3b8", lw=0.9, ls="--")
        ax.text(pv_m + 0.008, 56.0 - 7.5 * [0.4, 1.0, 1.23, 1.5].index(el_m), lb_m, fontsize=7.6, color="#334155")
    ax.set_title(r"(a) Pre-Pauli $NN$ Elastic Cross Section at $\rho = 2\,\rho_0$ vs. $p_{\rm cm}$", fontweight="bold")
    ax.set_xlabel(r"Pair CM Momentum $p_{\rm cm}$ [GeV/$c$]"); ax.set_ylabel(r"Cross Section $\sigma_{NN}$ [mb]")
    ax.set_xlim(0.18, 0.95); ax.set_ylim(0.0, 64.0); ax.legend(fontsize=7.6, loc="lower left"); ax.grid(alpha=0.25)

    chi2_summary = {mkey: [] for mkey, *_ in XS_MODES}
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        pts = [(pt_c, v_ex, e_ex, (pt_c / mass) / U_PROJ) for pt_c, v_ex, e_ex in f9_hep[sp] if (pt_c / mass) / U_PROJ < 1.0]
        px_e = np.array([p[0] for p in pts]); vx_e = np.array([p[1] for p in pts])
        ex_e = np.maximum(np.array([p[2] for p in pts]), 0.0035); ux_e = np.array([p[3] for p in pts])
        axes[0, 1].errorbar(px_e, vx_e, yerr=ex_e, fmt=mk, ms=4.9, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
        axes[1, 0].errorbar(ux_e, vx_e / A, yerr=ex_e / A, fmt=mk, ms=4.9, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
        for mkey, _, ls, lw, _ in XS_MODES:
            jg, spd = h_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.10, 0.10)
            ym_v = []
            for pt_c in px_e:
                ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, pt_c - 0.035, pt_c + 0.035)
                ws = float(np.sum(ov_y * ov_p * rr[:, 2]))
                ym_v.append(float(np.sum(ov_y * ov_p * rr[:, 4]) / ws) if ws > 1e-7 else np.nan)
            ym_a = np.array(ym_v, dtype=float)
            c2_sp = float(np.nanmean(((ym_a - vx_e) / ex_e) ** 2))
            chi2_summary[mkey].append((sp, c2_sp, float(ym_a[0])))
            axes[0, 1].plot(px_e, ym_a, color=col, ls=ls, lw=lw)
            axes[1, 0].plot(ux_e, ym_a / A, color=col, ls=ls, lw=lw)

    print("=== HADES 20-30% v2(p_T) chi2/N Summary ===")
    for mkey, *_, mlbl in XS_MODES:
        parts = ", ".join(f"{sp}:{c2:.2f} (low-pT v2={v0:+.4f})" for sp, c2, v0 in chi2_summary[mkey])
        tot = float(np.mean([c2 for _, c2, _ in chi2_summary[mkey]]))
        print(f"  {mkey:12s} | mean chi2/N = {tot:6.2f} | {parts}")

    axes[0, 1].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    axes[0, 1].set_title(r"(b) HADES 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", fontweight="bold")
    axes[0, 1].set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]"); axes[0, 1].set_ylabel(r"$v_2(p_T)$"); axes[0, 1].grid(alpha=0.25)
    axes[1, 0].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    axes[1, 0].set_title(r"(c) HADES 20–30% Cluster-Scaled $v_2(u_{t0})/A$ ($|y_{\rm cm}|<0.10$)", fontweight="bold")
    axes[1, 0].set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); axes[1, 0].set_ylabel(r"$v_2(u_{t0})/A$"); axes[1, 0].grid(alpha=0.25)

    ax = axes[1, 1]
    ax.axvspan(-0.37, 0.37, color="#fefce8", alpha=0.72, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.9, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    y_edges = np.linspace(-0.65, 0.65, 14)
    for sp, fn, ptok, plo, phi, col, mk in [
        ("p", "protons",   "0.55 - 0.6", 0.52, 0.63, "#0f766e", "o"),
        ("d", "deuterons", "0.95 - 1.0", 0.92, 1.03, "#1d4ed8", "s"),
        ("t", "tritons",   "1.55 - 1.6", 1.52, 1.63, "#dc2626", "^"),
    ]:
        e_map = {e["qualifiers"].get("$p_{t}$ [GeV/c]"): np.array(e["points"])
                 for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{fn}.yaml")}
        ep = e_map[ptok]
        ax.errorbar(ep[:, 0], ep[:, 1], yerr=np.maximum(ep[:, 2], 0.0035), fmt=mk, ms=5.0,
                    color=col, mfc="white", mew=1.35, capsize=1.8, zorder=6)
        for mkey, _, ls, lw, _ in XS_MODES:
            jg, spd = h_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, plo, phi)
            ym_l, v2_l = [], []
            for b in range(len(y_edges) - 1):
                e0, e1 = y_edges[b], y_edges[b + 1]
                ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1) + box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                ws = float(np.sum(ov_p * ov_y * rr[:, 2]))
                ym_l.append(0.5 * (e0 + e1)); v2_l.append(float(np.sum(ov_p * ov_y * rr[:, 4]) / ws) if ws > 1e-6 else np.nan)
            ax.plot(ym_l, v2_l, color=col, ls=ls, lw=lw)
    ax.set_title(r"(d) HADES 20–30% Rapidity Elliptic Flow $v_2(y_{\rm cm})$ ($u_{t0}\approx 0.65\text{–}0.75$)", fontweight="bold")
    ax.set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$"); ax.set_ylabel(r"$v_2(y_{\rm cm})$")
    ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.26, 0.12); ax.grid(alpha=0.25)

    h_top = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Protons ($p$)"),
        Line2D([0], [0], color="#1d4ed8", marker="s", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Deuterons ($d$)"),
        Line2D([0], [0], color="#dc2626", marker="^", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Tritons ($t$)"),
    ] + [Line2D([0], [0], color="#1e293b", ls=ls, lw=lw, label=lbl) for _, _, ls, lw, lbl in XS_MODES]
    fig.legend(handles=h_top, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=3, fontsize=8.3, frameon=True)
    save_fig(fig, "hades_20_30_vacuum_vs_mstar_pauli_xs.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_20_30_vacuum_vs_mstar_pauli_xs.png")


def plot_fopi_bench(f_map: dict):
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    jg0 = f_map[("dan_only", 1500)][0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]; dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig.subplots_adjust(left=0.064, right=0.985, top=0.805, bottom=0.072, wspace=0.18, hspace=0.25)
    fig.suptitle(
        r"Pure FOPI Au+Au ($0.4,\;1.0,\;\mathrm{and}\;1.5\;A$GeV, $0.25<b_0<0.45$): Pure Vacuum $\sigma_{\rm vac}$ + Pauli vs. $(m^*/m_N)^2$ + Pauli vs. Danielewicz"
        "\n"
        r"Strictly Pure FOPI Benchmark at Fixed 8D Posterior Median EoS ($K_0=229$ MeV, $m^*_0/m_N=0.789$, $\Lambda_0=0.578$ GeV, $\kappa_{\rm md}=0.50$)",
        fontsize=10.6, fontweight="bold", y=0.972,
    )
    y0_edges = np.linspace(-1.05, 1.05, 22); u_grid = np.linspace(0.24, 0.98, 20)
    print("=== FOPI v2(u_{t0}) chi2/N Summary ===")
    for col_i, el in enumerate((400, 1000, 1500)):
        fe = fopi_all[str(el)]; y_proj, u_proj = fopi_kinematics(float(el))
        ax1, ax2 = axes[0, col_i], axes[1, col_i]
        ax1.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
        ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax1.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, col, mk in [("p", "#0f766e", "o"), ("d", "#1d4ed8", "s"), ("A3", "#dc2626", "^"), ("4He", "#7c3aed", "D")]:
            ep = fe["v1_y0"][sp][::2]
            ax1.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.008) for p in ep],
                         fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.7, zorder=6)
            p_sc = FOPI_MASS[sp] * u_proj
            for mkey, _, ls, lw, _ in XS_MODES:
                jg, spd = f_map[(mkey, el)]; rr = spd[sp]
                yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
                ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, 0.40, 1.15)
                ym_l, v1_l = [], []
                for b in range(len(y0_edges) - 1):
                    e0, e1 = y0_edges[b] * y_proj, y0_edges[b + 1] * y_proj
                    ov_pos = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1)
                    ov_mir = box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                    ws = float(np.sum(ov_u * (ov_pos + ov_mir) * rr[:, 2]))
                    if ws > 1e-6:
                        ym_l.append(0.5 * (y0_edges[b] + y0_edges[b + 1]))
                        v1_l.append(float(np.sum(ov_u * (ov_pos - ov_mir) * rr[:, 3]) / ws))
                ax1.plot(ym_l, v1_l, color=col, ls=ls, lw=lw)
        ax1.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV ($0.25<b_0<0.45$)", fontweight="bold")
        ax1.set_xlabel(r"$y_0 = y_{\rm cm}/y_{\rm proj}$"); ax1.set_xlim(-1.06, 1.06); ax1.set_ylim(-0.82, 0.82); ax1.grid(alpha=0.22)
        if col_i == 0: ax1.set_ylabel(r"Directed Flow $v_1(y_0)$")

        ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        c2_mode = {mkey: [] for mkey, *_ in XS_MODES}
        for sp, col, mk in [("p", "#0f766e", "o"), ("d", "#1d4ed8", "s"), ("t", "#dc2626", "^")]:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ax2.errorbar([p["ut0"] for p in ep], [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                         fmt=mk, ms=5.0, color=col, mfc="white", mew=1.35, capsize=1.8, zorder=6)
            p_sc = FOPI_MASS[sp] * u_proj
            for mkey, _, ls, lw, _ in XS_MODES:
                jg, spd = f_map[(mkey, el)]; rr = spd[sp]
                yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
                ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.40 * y_proj, 0.40 * y_proj)
                ux_l, v2_l = [], []
                for uc in u_grid:
                    ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, uc - 0.04, uc + 0.04)
                    ws = float(np.sum(ov_y * ov_u * rr[:, 2]))
                    if ws > 1e-6:
                        ux_l.append(uc); v2_l.append(float(np.sum(ov_y * ov_u * rr[:, 4]) / ws))
                ax2.plot(ux_l, v2_l, color=col, ls=ls, lw=lw)
                for p in ep:
                    vm = float(np.interp(float(p["ut0"]), ux_l, v2_l))
                    se = math.sqrt(max(float(p["err"]), 0.004) ** 2 + max(0.05 * abs(float(p["v2"])), 0.0035) ** 2)
                    c2_mode[mkey].append(((vm - float(p["v2"])) / se) ** 2)
        print(f"  E={el:4d} AMeV | " + " | ".join(f"{mk}={np.mean(c2_mode[mk]):5.2f}" for mk, *_ in XS_MODES))
        ax2.set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); ax2.set_xlim(0.22, 1.00); ax2.set_ylim(-0.22, 0.035); ax2.grid(alpha=0.22)
        if col_i == 0: ax2.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$ ($|y_0|<0.4$)")

    h_sp = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $p$"),
        Line2D([0], [0], color="#1d4ed8", marker="s", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $d$"),
        Line2D([0], [0], color="#dc2626", marker="^", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $t$ / $A=3$"),
        Line2D([0], [0], color="#7c3aed", marker="D", mfc="white", mew=1.35, ls="none", ms=5.5, label="FOPI $^4$He ($v_1$)"),
    ]
    h_md = [Line2D([0], [0], color="#1e293b", ls=ls, lw=lw, label=lbl) for _, _, ls, lw, lbl in XS_MODES]
    fig.legend(handles=h_sp, loc="upper center", bbox_to_anchor=(0.50, 0.924), ncol=4, fontsize=8.5, frameon=True)
    fig.legend(handles=h_md, loc="upper center", bbox_to_anchor=(0.50, 0.878), ncol=3, fontsize=8.2, frameon=True)
    save_fig(fig, "fopi_04_10_15_vacuum_vs_mstar_pauli_xs.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_04_10_15_vacuum_vs_mstar_pauli_xs.png")


def main():
    b_hades_rms = math.sqrt(0.5 * (6.60 ** 2 + 8.10 ** 2))  # 7.3882 fm (20-30%)
    # Chunk new runs into 4 x 42 = 168 events (< 200 MiB VRAM per run so < 600 MiB free VRAM never OOMs)
    n_chunks, nev_chunk = 4, 42
    jobs = []
    h_stems, f_stems = {}, {}
    for m_i, (mkey, xs_args, _, _, _) in enumerate(XS_MODES):
        h_base = f"hades1230_c20_30_{mkey}"
        if (OUT_XS_DIR / f"{h_base}.integrate_ov1.json").exists():
            h_stems[mkey] = [h_base]
        else:
            h_stems[mkey] = [f"{h_base}_s{c}" for c in range(n_chunks)]
            for c in range(n_chunks):
                jobs.append((f"{h_base}_s{c}", 1230.0, b_hades_rms, 328, 4, nev_chunk, 2091000 + m_i * 100 + c * 17, xs_args))
        for el, stp, fev in [(1500, 306, 4), (1000, 344, 4), (400, 456, 6)]:
            f_base = f"fopi{el:04d}_c2_{mkey}"
            if (OUT_XS_DIR / f"{f_base}.integrate_ov1.json").exists():
                f_stems[(mkey, el)] = [f_base]
            else:
                f_stems[(mkey, el)] = [f"{f_base}_s{c}" for c in range(n_chunks)]
                for c in range(n_chunks):
                    jobs.append((f"{f_base}_s{c}", float(el), B_RMS_FOPI, stp, fev, nev_chunk, 2092000 + m_i * 500 + el + c * 19, xs_args))

    print(f"=== Running {len(jobs)} Sub-Chunked (4x42=168 ev, low-VRAM) Cross-Section Benchmarks ===", flush=True)
    t0 = time.time()
    for i, jb in enumerate(jobs, 1):
        stem, dt_s, cached = run_job(*jb)
        print(f"[{i:2d}/{len(jobs)}] {stem:34s} {'CACHED' if cached else f'{dt_s:5.1f}s'} (wall {(time.time()-t0)/60.0:4.1f}m)", flush=True)

    h_map = {mkey: load_grid_avg(h_stems[mkey]) for mkey, *_ in XS_MODES}
    f_map = {(mkey, el): load_grid_avg(f_stems[(mkey, el)]) for mkey, *_ in XS_MODES for el in (400, 1000, 1500)}
    plot_hades_bench(h_map)
    plot_fopi_bench(f_map)


if __name__ == "__main__":
    main()
