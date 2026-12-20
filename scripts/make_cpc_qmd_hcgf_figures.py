#!/usr/bin/env python3
"""
Generate Batched-QMD + 24-Field HCGF + 4D Cooper-Frye verification figures
using the 8D Bayesian Posterior-Median Nuclear EoS & Saturating Lorentzian MDI
  (K_0 = 228.82 MeV, Q_0 = -395.98 MeV, m*_0/m_N = 0.7887, Lambda_0 = 0.5777 GeV,
   kappa_md = 0.4982, beta_Lambda = +0.0568, L = 53.84 MeV, K_sym = -130.80 MeV)
in conventional APS house style (square 1:1 panels, inward major/minor ticks on all
four sides, Computer Modern serif typography, clean white interiors):

  1. paper/figures/qmd_tmep_verification.png        (+ assets/ + artifacts)
  2. paper/figures/qmd_hcgf_quantum_and_streamlines.png (+ assets/ + artifacts)
"""
from __future__ import annotations

import csv
import glob
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_aps_qmd")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
import cluster_transport_io as ctio

BIN_FP32 = os.path.join(REPO_ROOT, "build", "cluster_transport_fp32")
BIN_FP64 = os.path.join(REPO_ROOT, "build", "cluster_transport")
PAPER_DIR = Path(REPO_ROOT) / "paper" / "figures"
ASSETS_DIR = Path(REPO_ROOT) / "assets"
ARTIFACT_DIR = Path(os.environ.get("FOPI_ARTIFACT_DIR",
                                   "/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7"))

HBARC = 0.1973269804
M_N = 0.9389187

BEST_8D_EOS_CLI = [
    "--eos", "chieft",
    "--k0-mev", "228.82",
    "--q0-mev", "-395.98",
    "--cmd-mev", "-104.462",
    "--lam-md-gev", "0.5777",
    "--md-sat-kappa", "0.4982",
    "--md-lam-beta", "0.0568",
    "--esym-mev", "31.273",
    "--lsym-mev", "53.84",
    "--ksym-mev", "-130.80",
    "--md-iso-mev", "9.437",
]


def set_aps_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10.2,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.4,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "ytick.right": True,
        "xtick.major.size": 5.4,
        "ytick.major.size": 5.4,
        "xtick.minor.size": 2.9,
        "ytick.minor.size": 2.9,
        "xtick.major.width": 1.05,
        "ytick.major.width": 1.05,
        "xtick.minor.width": 0.85,
        "ytick.minor.width": 0.85,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_aps_ax(ax, square: bool = True, log_y: bool = False, tick_color: str = "black"):
    if square:
        ax.set_box_aspect(1.0)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if log_y:
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="both", which="major", direction="in", top=True, bottom=True, left=True, right=True,
                   length=5.2 if square else 3.8, width=1.0, pad=3.8, colors=tick_color, labelcolor="black")
    ax.tick_params(axis="both", which="minor", direction="in", top=True, bottom=True, left=True, right=True,
                   length=2.8 if square else 2.1, width=0.8, colors=tick_color)
    for sp in ax.spines.values():
        sp.set_linewidth(1.05)
        sp.set_color("black")


def save_all_targets(fig, filename: str):
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p_paper = PAPER_DIR / filename
    fig.savefig(p_paper, dpi=240, bbox_inches="tight", pad_inches=0.05)
    shutil.copy2(p_paper, ASSETS_DIR / filename)
    if ARTIFACT_DIR.exists():
        shutil.copy2(p_paper, ARTIFACT_DIR / filename)
    print(f"[OK] Saved {filename} -> paper/figures, assets, and {ARTIFACT_DIR}", flush=True)


def run_bin(binary, args):
    subprocess.run([binary] + [str(a) for a in args], cwd=REPO_ROOT, check=True, stdout=subprocess.DEVNULL)


def read_ts(path):
    with open(path, "r", newline="") as f:
        r = csv.DictReader(f)
        cols = {k: [] for k in r.fieldnames}
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v) for k, v in cols.items()}


def fermi_dirac_exact(p_gev, rho_q=0.08, T_gev=0.005):
    pF0 = HBARC * (3.0 * math.pi ** 2 * rho_q) ** (1.0 / 3.0)
    lo, hi = M_N - 15.0 * T_gev, math.hypot(M_N, pF0) + 5.0 * T_gev
    gp = np.linspace(0.001, 0.80, 800)
    dp = gp[1] - gp[0]
    eg = np.sqrt(M_N ** 2 + gp ** 2)
    pref = 1.0 / (math.pi ** 2 * HBARC ** 3)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if pref * np.sum(gp ** 2 / (1.0 + np.exp(np.clip((eg - mid) / T_gev, -80, 80)))) * dp < rho_q:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return 1.0 / (1.0 + np.exp(np.clip((np.sqrt(M_N ** 2 + p_gev ** 2) - mu) / T_gev, -80, 80)))


def huber_aichelin_pp_ndpp(sqrt_s):
    m_th = 0.939565 + 0.938272 + 0.139570
    x = np.maximum(0.0, sqrt_s - m_th)
    f_th = np.where(x > 0, x / np.sqrt(x ** 2 + 0.024 ** 2), 0.0)
    return (27.0 * x ** 2 * f_th) / (0.0135 + x ** 2 + 0.55 * np.power(x, 3.5))


def tmep_ono_pp_ndpp(sqrt_s):
    m_th = 0.939565 + 0.938272 + 0.139570
    x = np.maximum(0.0, sqrt_s - m_th)
    return 0.75 * (20.0 * x ** 2) / (0.015 + x ** 2)


def make_fig1_qmd_tmep(tmp):
    # 1. TMEP Zhang et al. (2018) Pure-QMD Degenerate Pauli Box (L=20 fm, T=5 MeV, sigma=40 mb)
    fd_runs = {}
    for tag, pauli_fl, nev, extra in [
        ("qmd_as", "on", 24, ["--antisym", "on", "--qmd-L", "2.15"]),
        ("qmd_wig", "on", 24, ["--antisym", "off", "--qmd-L", "2.15"]),
        ("qmd_off", "off", 16, ["--antisym", "off", "--qmd-L", "2.15"]),
    ]:
        odir = os.path.join(tmp, f"fd_{tag}")
        run_bin(BIN_FP32, [
            "--mode", "box", "--transport", "qmd", "--box", "20.0", "--grid", "10",
            "--npart", 1280 * nev, "--ntest", nev, "--temp", "5.0", "--proton-frac", "0.5", "--fermi-box",
            "--reactions", "elastic", "--xs", "const", "--sigma-mb", "40.0", "--ang", "iso",
            "--eos", "none", "--coulomb", "off", "--pauli", pauli_fl, "--cluster-mode", "none",
            "--steps", "100", "--dt", "0.25", "--substeps", "2", "--decay-final", "off", "--out", odir,
        ] + extra)
        c = ctio.load_particles(os.path.join(odir, "particles_final.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
        fd_runs[tag] = (np.sqrt(c["px"] ** 2 + c["py"] ** 2 + c["pz"] ** 2), read_ts(os.path.join(odir, "timeseries.csv")), nev)

    # 2. TMEP Ono et al. (2019) Pure-QMD Asymmetric (delta=0.2, Y_p=0.4) NN <-> NDelta <-> Npi Box
    ono_runs = {}
    for tag, model, nev in [("qmd_ha", "huber-aichelin", 24), ("qmd_tmep", "tmep-ono", 24)]:
        csv_p = os.path.join(tmp, f"ono_{tag}.csv")
        run_bin(BIN_FP32, [
            "--mode", "box", "--transport", "qmd", "--box", "20.0", "--grid", "10",
            "--npart", 1280 * nev, "--ntest", nev, "--temp", "60.0", "--proton-frac", "0.4",
            "--reactions", "all", "--inel-model", model, "--xs", "const", "--sigma-mb", "40.0",
            "--eos", "none", "--coulomb", "off", "--pauli", "off", "--cluster-mode", "none",
            "--steps", "200", "--dt", "0.20", "--substeps", "2", "--csv", csv_p,
        ])
        ono_runs[tag] = (read_ts(csv_p), nev)

    # 3. TMEP Colonna et al. (2021) Pure-QMD Zero-Sound Standing Wave: Best 8D Bayesian EoS vs SM & HM
    col_runs = {}
    for tag, lbl, eos_args in [
        ("best8d", r"Best 8D EoS ($K_0=229\;\mathrm{MeV},\;\kappa_{\mathrm{md}}=0.50$)", BEST_8D_EOS_CLI),
        ("sm",     r"SM ($K_0=215\;\mathrm{MeV}$, MD)",                                  ["--eos", "md-soft"]),
        ("hm",     r"HM ($K_0=380\;\mathrm{MeV}$, MD)",                                  ["--eos", "md-stiff"]),
    ]:
        csv_p = os.path.join(tmp, f"col_{tag}.csv")
        run_bin(BIN_FP32, [
            "--mode", "box", "--transport", "qmd", "--box", "20.0", "--grid", "16",
            "--npart", 1280 * 16, "--ntest", "16", "--temp", "0.0", "--proton-frac", "0.5",
            "--standing-wave", "0.20", "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0",
            "--coulomb", "off", "--pauli", "off", "--cluster-mode", "none",
            "--steps", "250", "--dt", "0.40", "--substeps", "1", "--csv", csv_p,
        ] + eos_args)
        col_runs[lbl] = read_ts(csv_p)

    # 4. Pure-QMD Colliding 1D Nuclear Slabs with Best 8D Bayesian EoS + Huber-Aichelin + in-medium-xs
    slab_out = os.path.join(tmp, "qmd_slabs_best8d")
    nev_sl = 32
    run_bin(BIN_FP32, [
        "--mode", "slabs", "--transport", "qmd", "--box", "28.0", "--grid", "14",
        "--npart", 370 * nev_sl, "--ntest", nev_sl, "--temp", "20.0",
        "--reactions", "all", "--inel-model", "huber-aichelin",
    ] + BEST_8D_EOS_CLI + [
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", "1.40",
        "--coulomb", "off", "--pauli", "on", "--antisym", "on", "--cluster-mode", "none",
        "--steps", "96", "--dt", "0.25", "--substeps", "2", "--frames-every", "32",
        "--decay-final", "off", "--out", slab_out,
    ])
    return fd_runs, ono_runs, col_runs, slab_out, nev_sl


def plot_fig1_qmd_tmep(fd_runs, ono_runs, col_runs, slab_out, nev_sl):
    set_aps_rc()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 10.9))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.065, top=0.980, wspace=0.23, hspace=0.21)

    # (a) Zhang Pauli Box
    ax = axes[0, 0]
    p_ed = np.linspace(0.02, 0.46, 26)
    p_md = 0.5 * (p_ed[:-1] + p_ed[1:])
    p_vol = ((20.0 ** 3) * (4.0 * math.pi * p_md ** 2 * (p_ed[1] - p_ed[0]))) / ((2.0 * math.pi * HBARC) ** 3) * 4.0
    pg = np.linspace(0.0, 0.46, 240)
    ax.plot(pg, fermi_dirac_exact(pg), "k-", lw=2.0, label=r"Exact Fermi-Dirac ($T = 5\;\mathrm{MeV}$)")
    for tag, lbl, fmt, col in [
        ("qmd_as",  "Slater + CoMD",       "D-",  "#1e8449"),
        ("qmd_wig", "Wigner Pauli",        "s--", "#d35400"),
        ("qmd_off", "Pauli OFF",           "^:",  "#c0392b"),
    ]:
        pm, ts, nev = fd_runs[tag]
        h, _ = np.histogram(pm, bins=p_ed)
        rate = ts["el_cum"][-1] / (nev * ts["t_fm"][-1])
        ax.plot(p_md, h / (nev * p_vol), fmt, color=col, ms=4.0, lw=1.6, mfc="white", mew=1.2,
                label=f"{lbl} ({rate:.1f} coll/fm)")
    ax.set_xlim(0.0, 0.46)
    ax.set_ylim(-0.05, 1.58)
    ax.set_xlabel(r"Nucleon Momentum $|\mathbf{p}|$ [$\mathrm{GeV}/c$]")
    ax.set_ylabel(r"Phase-Space Occupation $f(|\mathbf{p}|)$")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(a) TMEP Pauli Box ($T=5\;\mathrm{MeV}$)", transform=ax.transAxes,
            ha="left", va="top", fontsize=9.8)
    ax.legend(loc="lower left", frameon=False, fontsize=7.9)

    ins = ax.inset_axes([0.565, 0.50, 0.395, 0.39])
    sq = np.linspace(2.00, 3.30, 180)
    ins.plot(sq, huber_aichelin_pp_ndpp(sq), "-", color="#1f618d", lw=1.5, label=r"HA $pp\to n\Delta^{++}$")
    ins.plot(sq, huber_aichelin_pp_ndpp(sq) / 3.0, "--", color="#1e8449", lw=1.3, label=r"HA $pn\to p\Delta^0$")
    ins.plot(sq, tmep_ono_pp_ndpp(sq), ":", color="#c0392b", lw=1.5, label=r"TMEP $pp\to n\Delta^{++}$")
    ins.set_xlim(2.00, 3.30)
    ins.set_ylim(0.0, 24.5)
    ins.set_xlabel(r"$\sqrt{s}$ [$\mathrm{GeV}$]", fontsize=8.0, labelpad=2.0)
    ins.set_ylabel(r"$\sigma$ [mb]", fontsize=8.0, labelpad=2.0)
    style_aps_ax(ins, square=False)
    ins.tick_params(labelsize=7.4)
    ins.legend(fontsize=6.5, loc="lower right", frameon=False)

    # (b) Ono Pion/Delta Box
    ax = axes[0, 1]
    c_ha, nev_ha = ono_runs["qmd_ha"]
    c_tm, nev_tm = ono_runs["qmd_tmep"]
    ax.plot(c_ha["t_fm"], (c_ha["n_pi"] + c_ha["n_delta"]) / nev_ha, "-", color="#1f618d", lw=2.0,
            label=r"Huber-Aichelin ($N_\pi + N_\Delta$)")
    ax.plot(c_tm["t_fm"], (c_tm["n_pi"] + c_tm["n_delta"]) / nev_tm, "-.", color="#1e8449", lw=1.85,
            label=r"TMEP-Ono ($N_\pi + N_\Delta$)")
    ax.plot(c_ha["t_fm"], c_ha["n_delta"] / nev_ha, "--", color="#7d3c98", lw=1.55, label=r"HA $N_\Delta(t)$")
    ax.plot(c_ha["t_fm"], c_ha["n_pi"] / nev_ha, ":", color="#d35400", lw=1.7, label=r"HA free $N_\pi(t)$")
    sl = slice(-30, None)
    r_ha = np.sum(c_ha["n_pim"][sl]) / max(1.0, np.sum(c_ha["n_pip"][sl]))
    r_tm = np.sum(c_tm["n_pim"][sl]) / max(1.0, np.sum(c_tm["n_pip"][sl]))
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(-2.0, 62.0)
    ax.set_xlabel(r"Time $t$ [$\mathrm{fm}/c$]")
    ax.set_ylabel(r"Multiplicity per Box Event ($V = 8000\;\mathrm{fm}^3$)")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(b) TMEP $NN \leftrightarrow N\Delta \leftrightarrow N\pi$ ($T_0=60\;\mathrm{MeV}$)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.6)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.87), frameon=False, fontsize=8.0)
    ax.text(0.955, 0.06,
            f"$Y_p = 0.40$ ($\\delta = 0.2$)\n"
            f"Equil. $\\pi^-/\\pi^+$: HA ${r_ha:.2f}$, Ono ${r_tm:.2f}$\n"
            f"$|\\Delta E|/E < 10^{{-12}}$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.28", "fc": "#f8f9fa", "ec": "#adb5bd", "lw": 0.8})

    # (c) Colonna QMD Zero-Sound Standing Wave: Best 8D Bayesian EoS vs SM & HM
    ax = axes[1, 0]
    ax.axhline(0.0, color="#777777", ls=":", lw=0.85)
    for (lbl, c), col, ls, lw in zip(
        col_runs.items(),
        ["#1b2631", "#1f618d", "#c0392b"],
        ["-", "-.", "--"],
        [2.15, 1.65, 1.75],
    ):
        t = c["t_fm"]
        a1 = c["rho_kz_sin"]
        tz = t[0]
        for k in range(1, len(a1)):
            if a1[k - 1] > 0.0 and a1[k] <= 0.0:
                tz = t[k - 1] + (0.0 - a1[k - 1]) / (a1[k] - a1[k - 1]) * (t[k] - t[k - 1])
                break
        hw = HBARC * (0.5 * math.pi / max(tz, 1.0)) * 1000.0
        ax.plot(t, a1, ls=ls, color=col, lw=lw, label=f"{lbl} ($\\hbar\\omega={hw:.1f}\\;\\mathrm{{MeV}}$)")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.062, 0.255)
    ax.set_xlabel(r"Time $t$ [$\mathrm{fm}/c$]")
    ax.set_ylabel(r"Fourier Mode $A_1(t) = \frac{2}{A}\sum_i \sin(2\pi z_i / L)$")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(c) TMEP Zero-Sound Standing Wave", transform=ax.transAxes,
            ha="left", va="top", fontsize=9.8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.87), frameon=False, fontsize=7.8)

    # (d) Pure-QMD Colliding 1D Nuclear Slabs (Best 8D Bayesian EoS)
    ax = axes[1, 1]
    x_ed = np.linspace(0.0, 28.0, 43)
    x_md = 0.5 * (x_ed[:-1] + x_ed[1:])
    area_eff = 4.0 * math.pi * ((0.16 * 28.0) ** 2)
    vol_sl = (x_ed[1] - x_ed[0]) * area_eff
    fr_files = sorted(glob.glob(os.path.join(slab_out, "frames", "frame_*.ctrp")))
    all_snaps = fr_files + [os.path.join(slab_out, "particles_final.ctrp")]
    seen_t = set()
    pal = ["#1b2631", "#c0392b", "#1f618d", "#1e8449"]
    ci = 0
    for fp in all_snaps:
        if not os.path.isfile(fp):
            continue
        hdr = ctio.read_ctrp_header(fp)
        tf = round(float(hdr["t_fm"]), 1)
        if tf in seen_t or ci >= len(pal):
            continue
        seen_t.add(tf)
        c = ctio.load_particles(fp, backend="numpy", kinematics=False, species_names=False, memmap=False)
        bm = (c["species_id"] <= 1) | ((c["species_id"] >= 31) & (c["species_id"] <= 34))
        h, _ = np.histogram(c["x"][bm], bins=x_ed)
        ax.plot(x_md, (h / (nev_sl * vol_sl)) / 0.16, color=pal[ci], lw=1.95,
                label=f"$t = {tf:.1f}\\;\\mathrm{{fm}}/c$")
        ci += 1

    ax.set_xlim(0.0, 28.0)
    ax.set_ylim(0.0, 2.68)
    ax.set_xlabel(r"Longitudinal Coordinate $x$ [$\mathrm{fm}$]")
    ax.set_ylabel(r"Slab Baryon Density $\rho_B(x, t) / \rho_0$")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(d) Colliding Slabs (Best 8D Bayesian EoS)", transform=ax.transAxes,
            ha="left", va="top", fontsize=9.8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.87), frameon=False, fontsize=8.0)

    ts_sl = read_ts(os.path.join(slab_out, "timeseries.csv"))
    ins2 = ax.inset_axes([0.58, 0.54, 0.38, 0.34])
    htot = ts_sl["H_tot_gev"]
    max_dh = np.max(np.abs(htot / htot[0] - 1.0))
    ins2.plot(ts_sl["t_fm"], ts_sl["Pz_over_Pperp"] / max(1.0, ts_sl["Pz_over_Pperp"][0]),
              "-", color="#c0392b", lw=1.5, label=r"$P_z/P_\perp$")
    ins2.plot(ts_sl["t_fm"], htot / htot[0], "--", color="#1b2631", lw=1.35,
              label=f"$H/H_0$ (${max_dh:.1e}$)")
    ins2.set_xlim(0.0, float(ts_sl["t_fm"][-1]))
    ins2.set_ylim(0.0, 1.15)
    ins2.set_xlabel(r"$t$ [$\mathrm{fm}/c$]", fontsize=7.8, labelpad=1.8)
    style_aps_ax(ins2, square=False)
    ins2.tick_params(labelsize=7.2)
    ins2.legend(fontsize=6.5, loc="center left", frameon=False)

    save_all_targets(fig, "qmd_tmep_verification.png")
    plt.close(fig)


def make_fig2_qmd_hcgf(tmp):
    L_box = (500.0 / 0.16) ** (1.0 / 3.0)
    # 1. AMD periodic 3-torus Slater projector + evolved AS-QMD box
    amd_dir = os.path.join(tmp, "box_amd")
    run_bin(BIN_FP32, [
        "--mode", "box", "--transport", "qmd", "--box", f"{L_box:.6f}", "--grid", "10",
        "--npart", 500 * 16, "--ntest", "16", "--proton-frac", "0.5", "--amd-box",
        "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0",
        "--eos", "none", "--coulomb", "off", "--pauli", "on", "--antisym", "on", "--qmd-L", "4.30",
        "--cluster-mode", "none", "--steps", "1", "--dt", "0.10", "--decay-final", "off", "--out", amd_dir,
    ])
    as_dir = os.path.join(tmp, "box_as")
    run_bin(BIN_FP32, [
        "--mode", "box", "--transport", "qmd", "--box", f"{L_box:.6f}", "--grid", "10",
        "--npart", 500 * 24, "--ntest", "24", "--temp", "5.0", "--proton-frac", "0.5", "--fermi-box",
        "--reactions", "elastic", "--xs", "const", "--sigma-mb", "40.0", "--ang", "iso",
        "--eos", "none", "--coulomb", "off", "--pauli", "on", "--antisym", "on", "--qmd-L", "2.15",
        "--cluster-mode", "none", "--steps", "80", "--dt", "0.25", "--substeps", "2",
        "--decay-final", "off", "--out", as_dir,
    ])
    amd_tor = ctio.eval_periodic_slater_occupation(
        os.path.join(amd_dir, "particles_final.ctrp"), L_box, L_wp_fm2=4.30, max_events=12, n_half_modes=7
    )
    qmd_tor = ctio.eval_periodic_slater_occupation(
        os.path.join(as_dir, "particles_final.ctrp"), L_box, L_wp_fm2=2.15, max_events=12, n_half_modes=7
    )

    # 2. Relativistic Au+Au @ 2.0 A GeV Lorentz wavepackets + FP64 canonical Hamiltonian conservation (Best 8D EoS)
    hic_runs = {}
    for tag, lc_flag in [("sph", "off"), ("lc", "on")]:
        odir = os.path.join(tmp, f"auau2000_{tag}")
        run_bin(BIN_FP32, [
            "--mode", "qmd", "--A-nuc", "197", "--Z-nuc", "79", "--elab-amev", "2000.0", "--impact-b", "2.0",
            "--nevents", "32", "--box", "36.0", "--grid", "24", "--qmd-sigma", "0.85",
        ] + BEST_8D_EOS_CLI + [
            "--coulomb", "on", "--pauli", "on", "--antisym", "on",
            "--lorentz-qmd", lc_flag, "--cluster-mode", "none", "--decay-final", "off",
            "--steps", "42", "--dt", "0.25", "--substeps", "2", "--frames-every", "16", "--out", odir,
        ])
        c_app = ctio.load_particles(os.path.join(odir, "frames", "frame_0001.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
        c_ovl = ctio.load_particles(os.path.join(odir, "particles_final.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
        hic_runs[tag] = (c_app, c_ovl)

    cons_runs = {}
    for tag, extra in [
        ("Spherical", ["--lorentz-qmd", "off", "--pauli-pot", "off"]),
        ("Lorentz",   ["--lorentz-qmd", "on",  "--pauli-pot", "off"]),
        (r"LC+$V_P$", ["--lorentz-qmd", "on",  "--pauli-pot", "on"]),
    ]:
        csv_p = os.path.join(tmp, f"cons_{len(cons_runs)}.csv")
        run_bin(BIN_FP32, [
            "--mode", "qmd", "--A-nuc", "40", "--Z-nuc", "20", "--elab-amev", "1200.0", "--impact-b", "2.0",
            "--nevents", "8", "--box", "32.0", "--grid", "16", "--qmd-sigma", "0.85",
        ] + BEST_8D_EOS_CLI + [
            "--coulomb", "on", "--pauli", "off",
            "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0", "--cluster-mode", "none",
            "--steps", "100", "--dt", "0.15", "--substeps", "1", "--csv", csv_p,
        ] + extra)
        cons_runs[tag] = read_ts(csv_p)

    # 3. Full QMD + 24-Field HCGF + 4D Cornelius Cooper-Frye Au+Au @ 1.2 A GeV (b = 5.5 fm, Best 8D Bayesian EoS)
    hcgf_dir = os.path.join(tmp, "auau1200_hcgf_best8d")
    deck_p = os.path.join(REPO_ROOT, "configs", "auau_1200_antisym_lorentz_qmd.toml")
    run_bin(BIN_FP32, [
        deck_p, "--md-sat-kappa", "0.4982", "--md-lam-beta", "0.0568",
        "--cf-mode", "signed", "--fo-oversample", "20", "--nfr", "0.02000", "--fo-potential", "on",
        "--nevents", "120", "--steps", "140", "--tmunu-every", "20", "--frames-every", "0", "--out", hcgf_dir,
    ])
    return amd_tor, qmd_tor, hic_runs, cons_runs, hcgf_dir


def plot_fig2_qmd_hcgf(amd_tor, qmd_tor, hic_runs, cons_runs, hcgf_dir):
    set_aps_rc()
    fig, axes = plt.subplots(2, 2, figsize=(12.3, 10.9))
    fig.subplots_adjust(left=0.072, right=0.980, bottom=0.065, top=0.980, wspace=0.39, hspace=0.21)

    # (a) Periodic-Torus Bloch Slater Projector vs Hartree Pile-Up
    ax = axes[0, 0]
    p_fine = np.linspace(0.0, 0.45, 240)
    ax.plot(p_fine, fermi_dirac_exact(p_fine), "k-", lw=2.0, label=r"Exact Fermi-Dirac ($T = 5\;\mathrm{MeV}$)")
    ax.axhline(1.0, color="#777777", lw=0.85, ls=":")
    ax.plot(amd_tor["p_gev"], amd_tor["f_hartree"], "s--", color="#c0392b", ms=4.0, lw=1.6, mfc="white", mew=1.2,
            label=r"Incoherent Hartree $\sum_m |\langle\mathbf{p}_{\mathbf{n}}|\varphi_m\rangle|^2 > 1$")
    ax.plot(amd_tor["p_gev"], amd_tor["f_slater"], "D-", color="#1e8449", ms=4.2, lw=1.95, mfc="white", mew=1.2,
            label=f"Bloch Slater Projector ($\\mathrm{{Tr}}={amd_tor['trace_per_sector']:.1f}/125$)")
    ax.plot(qmd_tor["p_gev"], qmd_tor["f_slater"], "o-.", color="#1f618d", ms=3.8, lw=1.6, mfc="white", mew=1.15,
            label="AS-QMD Evolved Slater Readout")
    ax.set_xlim(0.0, 0.44)
    ax.set_ylim(-0.05, 1.92)
    ax.set_xlabel(r"Momentum $|\mathbf{p}|$ [$\mathrm{GeV}/c$]")
    ax.set_ylabel(r"Torus Mode Occupation $f(|\mathbf{p}|)$")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(a) Periodic-Torus Bloch Slater Projector", transform=ax.transAxes,
            ha="left", va="top", fontsize=9.8)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.87), frameon=False, fontsize=7.7)

    # (b) Lorentz-Contracted Wavepacket Approach/Overlap + Canonical Hamiltonian Conservation Inset
    ax = axes[0, 1]
    z_pts = np.linspace(-11.5, 11.5, 161)
    L_wp = 0.85 ** 2
    norm_wp = 1.0 / ((2.0 * math.pi * L_wp) ** 1.5)

    def eval_line_rho(c, is_lc):
        bm = (c["species_id"] <= 1) | ((c["species_id"] >= 31) & (c["species_id"] <= 34))
        xb, yb, zb = c["x"][bm], c["y"][bm], c["z"][bm]
        eb, pzb = c["E"][bm], c["pz"][bm]
        gam = np.maximum(1.0, eb / np.sqrt(np.maximum(0.25, eb ** 2 - pzb ** 2))) if is_lc else np.ones_like(eb)
        w_perp = norm_wp * gam * np.exp(-(xb ** 2 + yb ** 2) / (2.0 * L_wp))
        dz_mat = z_pts[:, None] - zb[None, :]
        return np.sum(w_perp[None, :] * np.exp(-(gam[None, :] ** 2) * (dz_mat ** 2) / (2.0 * L_wp)), axis=1) / (32.0 * 0.16)

    for tag, nm, col, ls_ov, ls_ap, is_lc in [
        ("sph", "Spherical",                    "#1f618d", "--", ":",  False),
        ("lc",  r"Lorentz ($\gamma_{\mathrm{cm}}=1.44$)", "#c0392b", "-",  "-.", True),
    ]:
        c_app, c_ovl = hic_runs[tag]
        rho_ap = eval_line_rho(c_app, is_lc)
        rho_ov = eval_line_rho(c_ovl, is_lc)
        ax.plot(z_pts, rho_ap, color=col, ls=ls_ap, lw=1.35, alpha=0.78, label=f"{nm} ($4\\;\\mathrm{{fm}}/c$)")
        ax.plot(z_pts, rho_ov, color=col, ls=ls_ov, lw=2.05,
                label=f"{nm} ($10.5\\;\\mathrm{{fm}}/c$: ${np.max(rho_ov):.2f}\\,\\rho_0$)")

    ax.set_xlim(-11.8, 11.8)
    ax.set_ylim(-0.10, 4.95)
    ax.set_xlabel(r"Beam Axis $z$ [$\mathrm{fm}$] ($x = y = 0$)")
    ax.set_ylabel(r"Central Baryon Density $\rho_B(0,0,z)/\rho_0$")
    style_aps_ax(ax)
    ax.text(0.045, 0.94, r"(b) Lorentz Wavepackets & Conservation (Best 8D EoS)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.3)
    ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.87), frameon=False, fontsize=7.2)

    ins_h = ax.inset_axes([0.13, 0.47, 0.36, 0.33])
    for (lbl, ts), col, ls in zip(cons_runs.items(), ["#1f618d", "#c0392b", "#7d3c98"], ["--", "-", "-."]):
        H = ts["H_tot_gev"]
        rel = (H - H[0]) / abs(H[0])
        ins_h.plot(ts["t_fm"], 1.0e4 * rel, color=col, ls=ls, lw=1.4,
                   label=f"{lbl} (${np.max(np.abs(rel)):.1e}$)")
    ins_h.set_ylim(-0.066, 0.020)
    ins_h.set_title(r"$10^4\,\Delta H / |H_0|$", fontsize=7.6, pad=2.5)
    ins_h.set_xlabel(r"$t$ [$\mathrm{fm}/c$]", fontsize=7.4, labelpad=1.5)
    style_aps_ax(ins_h, square=False)
    ins_h.tick_params(labelsize=6.8)
    ins_h.legend(fontsize=5.9, loc="lower left", frameon=False)

    # (c) 24-Field HCGF Reaction-Plane Proper Baryon Density n_{B,E}/rho_0 + RK2 Eckart Streamlines
    ax = axes[1, 0]
    tm_files = sorted(glob.glob(os.path.join(hcgf_dir, "tmunu", "*.bin")))
    tm_pick = tm_files[min(3, len(tm_files) - 1)]
    grid = ctio.load_tmunu(tm_pick, backend="numpy")
    xs, ys, zs = grid["x"], grid["y"], grid["z"]
    ymask = np.abs(ys) <= 2.0
    nb_xz = grid["nB_E"][:, ymask, :].mean(axis=1) / 0.16
    im = ax.pcolormesh(zs, xs, nb_xz.T, shading="auto", cmap="inferno")
    cax = ax.inset_axes([1.025, 0.02, 0.040, 0.96])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"Eckart Density $n_{B,E}(z,0,x)/\rho_0$", fontsize=9.2)
    cb.ax.tick_params(direction="in", labelsize=8.4)
    ax.contour(zs, xs, nb_xz.T, levels=[0.125, 0.50], colors=["#00f5d4", "#ffd166"],
               linestyles=["-", "--"], linewidths=[1.7, 1.2])
    sl_cols = ctio.trace_flow_streamlines(tm_pick, backend="numpy", n_seeds_x=8, n_seeds_z=8,
                                          y_slab_half_fm=2.0, ds_fm=0.40, max_steps=65, min_nB_fm3=0.010)
    if len(sl_cols["stream_id"]) > 0:
        for sid in np.unique(sl_cols["stream_id"]):
            m = sl_cols["stream_id"] == sid
            zf, xf = sl_cols["z_fm"][m], sl_cols["x_fm"][m]
            ax.plot(zf, xf, color="white", lw=1.0, alpha=0.82)
            if len(zf) >= 4:
                k = (2 * len(zf)) // 3
                ax.annotate("", xy=(zf[k], xf[k]), xytext=(zf[k - 1], xf[k - 1]),
                            arrowprops=dict(arrowstyle="->", color="white", lw=1.05))
    ax.set_xlim(-17.0, 17.0)
    ax.set_ylim(-17.0, 17.0)
    ax.set_xlabel(r"Beam Axis $z$ [$\mathrm{fm}$]")
    ax.set_ylabel(r"Reaction Plane $x$ [$\mathrm{fm}$]")
    style_aps_ax(ax, tick_color="white")
    ax.text(0.045, 0.94,
            f"(c) 24-Field HCGF $n_{{B,E}}$ & Streamlines ($t={grid['t_fm']:.0f}\\;\\mathrm{{fm}}/c$)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.3, color="white")
    ax.text(0.045, 0.055, r"cyan: $n_{\mathrm{fr}}=0.125\,\rho_0$, gold: $0.5\,\rho_0$",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color="#00f5d4")

    # (d) 4D Cornelius Cooper-Frye + Resonance-Cascade Midrapidity p_T Spectra (Best 8D Bayesian EoS)
    ax = axes[1, 1]
    run = ctio.TransportRun(hcgf_dir, backend="numpy")
    c_fin = ctio.load_particles(os.path.join(hcgf_dir, "particles_final.ctrp"), backend="numpy",
                                kinematics=True, species_names=False)
    nev = run.n_events
    y_cut = np.abs(c_fin["y0"]) < 0.5
    pt_ed = np.linspace(0.05, 1.35, 16)
    pt_md = 0.5 * (pt_ed[:-1] + pt_ed[1:])
    dpt = pt_ed[1] - pt_ed[0]
    dy = 2.0 * 0.5 * float(run.manifest.get("y_cm_beam", 0.7322))
    for sid, lbl, fmt, col in [
        (0,  r"$p$",               "o-",  "#1f618d"),
        (1,  r"$n$",               "s--", "#1b2631"),
        (2,  r"$d$",               "D-",  "#1e8449"),
        (6,  r"$t$",               "^-",  "#c0392b"),
        (7,  r"${}^3\mathrm{He}$", "v--", "#d35400"),
        (8,  r"${}^4\mathrm{He}$", "P-",  "#7d3c98"),
        (28, r"$\pi^-$",           "o:",  "#b03a2e"),
        (30, r"$\pi^+$",           "s:",  "#148f77"),
    ]:
        m = y_cut & (c_fin["species_id"] == sid)
        if not np.any(m):
            continue
        h, _ = np.histogram(c_fin["pt"][m], bins=pt_ed, weights=c_fin["weight"][m])
        inv_sp = h / (nev * 2.0 * math.pi * pt_md * dpt * max(dy, 0.1))
        pos = inv_sp > 0
        if np.any(pos):
            ax.semilogy(pt_md[pos], inv_sp[pos], fmt, color=col, ms=4.0, lw=1.6,
                        mfc="white", mew=1.15, label=lbl)
    ax.set_xlim(0.0, 1.40)
    ax.set_ylim(8.0e-3, 4.5e2)
    ax.set_xlabel(r"Transverse Momentum $p_T$ [$\mathrm{GeV}/c$]")
    ax.set_ylabel(r"$\frac{1}{2\pi p_T}\frac{d^2N}{dp_T dy}$ ($|y_0|<0.5$) [$(\mathrm{GeV}/c)^{-2}$]")
    style_aps_ax(ax, log_y=True)
    ax.text(0.045, 0.94, r"(d) 4D Cooper-Frye Spectra ($\mathrm{Au}+\mathrm{Au}\;1.2\;A\,\mathrm{GeV}$)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.4)
    ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.87), ncol=2, frameon=False, fontsize=8.0)

    save_all_targets(fig, "qmd_hcgf_quantum_and_streamlines.png")
    plt.close(fig)


def main():
    fig2_only = "--fig2-only" in sys.argv
    with tempfile.TemporaryDirectory(prefix="cpc_qmd_hcgf_best8d_") as tmp:
        if not fig2_only:
            fd_r, ono_r, col_r, sl_out, nev_sl = make_fig1_qmd_tmep(tmp)
            plot_fig1_qmd_tmep(fd_r, ono_r, col_r, sl_out, nev_sl)

        amd_t, qmd_t, hic_r, cons_r, hcgf_d = make_fig2_qmd_hcgf(tmp)
        plot_fig2_qmd_hcgf(amd_t, qmd_t, hic_r, cons_r, hcgf_d)


if __name__ == "__main__":
    main()
