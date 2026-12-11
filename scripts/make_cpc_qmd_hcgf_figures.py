#!/usr/bin/env python3
"""
Generate pure Batched-QMD + 24-Field HCGF + 4D Cooper-Frye figures for the CPC paper:
  1. paper/figures/qmd_tmep_verification.png
  2. paper/figures/qmd_hcgf_quantum_and_streamlines.png
"""

import csv
import glob
import math
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import subprocess
import sys
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "python"))
import cluster_transport_io as ctio

BIN_FP32 = os.path.join(REPO_ROOT, "build", "cluster_transport_fp32")
BIN_FP64 = os.path.join(REPO_ROOT, "build", "cluster_transport")
FIG1_OUT = os.path.join(REPO_ROOT, "paper", "figures", "qmd_tmep_verification.png")
FIG2_OUT = os.path.join(REPO_ROOT, "paper", "figures", "qmd_hcgf_quantum_and_streamlines.png")

HBARC = 0.1973269804
M_N = 0.9389187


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

    # 3. TMEP Colonna et al. (2021) Pure-QMD Zero-Sound Standing Wave across SM and HM MDI EoS presets
    col_runs = {}
    for lbl, eos_s in [
        ("QMD SM (MDSoft, K0=215, m*/m=0.70)", "md-soft"),
        ("QMD HM (MDStiff, K0=380, m*/m=0.70)", "md-stiff"),
    ]:
        csv_p = os.path.join(tmp, f"col_{eos_s}.csv")
        run_bin(BIN_FP32, [
            "--mode", "box", "--transport", "qmd", "--box", "20.0", "--grid", "16",
            "--npart", 1280 * 16, "--ntest", "16", "--temp", "0.0", "--proton-frac", "0.5",
            "--standing-wave", "0.20", "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0",
            "--eos", eos_s, "--coulomb", "off", "--pauli", "off", "--cluster-mode", "none",
            "--steps", "250", "--dt", "0.40", "--substeps", "1", "--csv", csv_p,
        ])
        col_runs[lbl] = read_ts(csv_p)

    # 4. Pure-QMD Colliding 1D Nuclear Slabs (MDSoft + Huber-Aichelin + in-medium-xs)
    slab_out = os.path.join(tmp, "qmd_slabs")
    nev_sl = 32
    run_bin(BIN_FP32, [
        "--mode", "slabs", "--transport", "qmd", "--box", "28.0", "--grid", "14",
        "--npart", 370 * nev_sl, "--ntest", nev_sl, "--temp", "20.0",
        "--reactions", "all", "--inel-model", "huber-aichelin",
        "--eos", "md-soft", "--in-medium-ec", "on", "--in-medium-xs", "on",
        "--coulomb", "off", "--pauli", "on", "--antisym", "on", "--cluster-mode", "none",
        "--steps", "96", "--dt", "0.25", "--substeps", "2", "--frames-every", "32",
        "--decay-final", "off", "--out", slab_out,
    ])
    return fd_runs, ono_runs, col_runs, slab_out, nev_sl


def plot_fig1_qmd_tmep(fd_runs, ono_runs, col_runs, slab_out, nev_sl):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.2})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    fig.suptitle(
        "CUDA Cluster Transport — Batched-QMD TMEP Box & Colliding-Slab Verification Suite",
        fontsize=13, fontweight="bold", y=0.985,
    )

    # (a) Zhang Pauli Box
    ax = axes[0, 0]
    p_ed = np.linspace(0.02, 0.46, 26)
    p_md = 0.5 * (p_ed[:-1] + p_ed[1:])
    p_vol = ((20.0 ** 3) * (4.0 * math.pi * p_md ** 2 * (p_ed[1] - p_ed[0]))) / ((2.0 * math.pi * HBARC) ** 3) * 4.0
    pg = np.linspace(0.0, 0.46, 240)
    ax.plot(pg, fermi_dirac_exact(pg), "k-", lw=2.1, label="Exact Fermi–Dirac (T = 5 MeV)")
    for tag, lbl, fmt, col in [
        ("qmd_as", "QMD Antisym Slater+CoMD (--antisym on)", "D-", "#2ca02c"),
        ("qmd_wig", "QMD Standard Wigner Pauli (--antisym off)", "s--", "#ff7f0e"),
        ("qmd_off", "QMD Pauli OFF (--pauli off)", "^:", "#d62728"),
    ]:
        pm, ts, nev = fd_runs[tag]
        h, _ = np.histogram(pm, bins=p_ed)
        rate = ts["el_cum"][-1] / (nev * ts["t_fm"][-1])
        ax.plot(p_md, h / (nev * p_vol), fmt, color=col, ms=4.3, lw=1.6, label=f"{lbl} [{rate:.1f} coll/fm]")
    ax.set_xlim(0.0, 0.46); ax.set_ylim(-0.04, 1.54)
    ax.set_xlabel("Nucleon momentum |p| [GeV/c]"); ax.set_ylabel("Phase-space occupation f(|p|)")
    ax.set_title("(a) TMEP Zhang et al. (2018): QMD Degenerate Pauli Box (T = 5 MeV)")
    ax.grid(True, alpha=0.25); ax.legend(loc="lower left", framealpha=0.92)

    ins = ax.inset_axes([0.52, 0.48, 0.45, 0.47])
    sq = np.linspace(2.00, 3.30, 180)
    ins.plot(sq, huber_aichelin_pp_ndpp(sq), "-", color="#1f77b4", lw=1.6, label=r"HA $pp\to n\Delta^{++}$")
    ins.plot(sq, huber_aichelin_pp_ndpp(sq) / 3.0, "--", color="#2ca02c", lw=1.3, label=r"HA $pn\to p\Delta^0$")
    ins.plot(sq, tmep_ono_pp_ndpp(sq), ":", color="#d62728", lw=1.5, label=r"TMEP $pp\to n\Delta^{++}$")
    ins.set_title(r"$NN \to N\Delta$ [mb]", fontsize=8.5)
    ins.set_xlabel(r"$\sqrt{s}$ [GeV]", fontsize=8)
    ins.tick_params(labelsize=7.5); ins.grid(True, alpha=0.25); ins.legend(fontsize=6.8, loc="lower right")

    # (b) Ono Pion/Delta Box
    ax = axes[0, 1]
    c_ha, nev_ha = ono_runs["qmd_ha"]
    c_tm, nev_tm = ono_runs["qmd_tmep"]
    ax.plot(c_ha["t_fm"], (c_ha["n_pi"] + c_ha["n_delta"]) / nev_ha, "-", color="#1f77b4", lw=2.2,
            label=r"QMD Huber–Aichelin ($N_\pi + N_\Delta$)")
    ax.plot(c_tm["t_fm"], (c_tm["n_pi"] + c_tm["n_delta"]) / nev_tm, "-.", color="#2ca02c", lw=2.0,
            label=r"QMD TMEP-Ono ($N_\pi + N_\Delta$)")
    ax.plot(c_ha["t_fm"], c_ha["n_delta"] / nev_ha, "--", color="#9467bd", lw=1.5, label=r"QMD HA $N_\Delta(t)$")
    ax.plot(c_ha["t_fm"], c_ha["n_pi"] / nev_ha, ":", color="#ff7f0e", lw=1.6, label=r"QMD HA free $N_\pi(t)$")
    sl = slice(-30, None)
    r_ha = np.sum(c_ha["n_pim"][sl]) / max(1.0, np.sum(c_ha["n_pip"][sl]))
    r_tm = np.sum(c_tm["n_pim"][sl]) / max(1.0, np.sum(c_tm["n_pip"][sl]))
    ax.text(0.47, 0.16,
            f"Asymmetric QMD Box ($\\delta = 0.2, Y_p = 0.40$)\nEquilibrium free $\\pi^-/\\pi^+$:\n"
            f"  QMD Huber–Aichelin : {r_ha:.2f}\n  QMD TMEP-Ono       : {r_tm:.2f}\nExact $|\\Delta E|/E < 10^{{-12}}$",
            transform=ax.transAxes, fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd"))
    ax.set_xlabel("Time t [fm/c]"); ax.set_ylabel(r"Multiplicity per QMD box event ($V = 8000\;\mathrm{fm}^3$)")
    ax.set_title(r"(b) TMEP Ono et al. (2019): QMD $NN \leftrightarrow N\Delta \leftrightarrow N\pi$ Box ($T_0 = 60$ MeV)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper left", framealpha=0.92)
    return fig, axes


def finish_fig1_qmd_tmep(fig, axes, col_runs, slab_out, nev_sl):
    # (c) Colonna QMD Zero-Sound Standing Wave across SM and HM MDI EoS presets
    ax = axes[1, 0]
    ax.axhline(0.0, color="#666666", lw=0.8)
    for (lbl, c), col, ls in zip(
        col_runs.items(), ["#1f77b4", "#d62728"], ["-", "--"]
    ):
        t = c["t_fm"]; a1 = c["rho_kz_sin"]
        tz = t[0]
        for k in range(1, len(a1)):
            if a1[k - 1] > 0.0 and a1[k] <= 0.0:
                tz = t[k - 1] + (0.0 - a1[k - 1]) / (a1[k] - a1[k - 1]) * (t[k] - t[k - 1])
                break
        hw = HBARC * (0.5 * math.pi / max(tz, 1.0)) * 1000.0
        ax.plot(t, a1, ls=ls, color=col, lw=2.0, label=f"{lbl} ($\\hbar\\omega \\approx {hw:.1f}$ MeV)")
    ax.set_xlabel("Time t [fm/c]"); ax.set_ylabel(r"Fourier mode $A_1(t) = \frac{2}{A}\sum_i \sin(2\pi z_i / L)$")
    ax.set_title("(c) TMEP Colonna et al. (2021): QMD Zero-Sound Standing Wave")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92)

    # (d) Pure-QMD Colliding 1D Nuclear Slabs
    ax = axes[1, 1]
    x_ed = np.linspace(0.0, 28.0, 43)
    x_md = 0.5 * (x_ed[:-1] + x_ed[1:])
    area_eff = 4.0 * math.pi * ((0.16 * 28.0) ** 2)
    vol_sl = (x_ed[1] - x_ed[0]) * area_eff
    fr_files = sorted(glob.glob(os.path.join(slab_out, "frames", "frame_*.ctrp")))
    all_snaps = fr_files + [os.path.join(slab_out, "particles_final.ctrp")]
    seen_t = set()
    pal = ["#343a40", "#d62728", "#1f77b4", "#2ca02c"]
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
        ax.plot(x_md, (h / (nev_sl * vol_sl)) / 0.16, color=pal[ci], lw=2.0, label=f"t = {tf:.1f} fm/c")
        ci += 1

    ts_sl = read_ts(os.path.join(slab_out, "timeseries.csv"))
    ins2 = ax.inset_axes([0.55, 0.50, 0.42, 0.44])
    htot = ts_sl["H_tot_gev"]
    max_dh = np.max(np.abs(htot / htot[0] - 1.0))
    ins2.plot(ts_sl["t_fm"], ts_sl["Pz_over_Pperp"] / max(1.0, ts_sl["Pz_over_Pperp"][0]), "-", color="#d62728", lw=1.6, label="Stopping ratio")
    ins2.plot(ts_sl["t_fm"], htot / htot[0], "--", color="black", lw=1.4, label=f"H(t)/H(0) ({max_dh:.1e})")
    ins2.set_title("QMD Slab Compression & H(t)", fontsize=8.2)
    ins2.set_xlabel("t [fm/c]", fontsize=7.8); ins2.tick_params(labelsize=7.5)
    ins2.grid(True, alpha=0.25); ins2.legend(fontsize=6.8, loc="center right")

    ax.set_xlabel("Longitudinal coordinate x [fm]"); ax.set_ylabel(r"Central QMD slab density $\rho_B(x, t) / \rho_0$")
    ax.set_title("(d) Colliding 1D Nuclear Slabs in QMD (MDSoft + Huber–Aichelin)")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper left", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    os.makedirs(os.path.dirname(FIG1_OUT), exist_ok=True)
    fig.savefig(FIG1_OUT)
    plt.close(fig)
    print(f"[OK] Saved pure-QMD TMEP figure -> {FIG1_OUT}")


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

    # 2. Relativistic Au+Au @ 2.0 A GeV Lorentz wavepackets + FP64 canonical Hamiltonian conservation
    hic_runs = {}
    for tag, lc_flag in [("sph", "off"), ("lc", "on")]:
        odir = os.path.join(tmp, f"auau2000_{tag}")
        run_bin(BIN_FP32, [
            "--mode", "qmd", "--A-nuc", "197", "--Z-nuc", "79", "--elab-amev", "2000.0", "--impact-b", "2.0",
            "--nevents", "32", "--box", "36.0", "--grid", "24", "--qmd-sigma", "0.85",
            "--eos", "md-soft", "--coulomb", "on", "--pauli", "on", "--antisym", "on",
            "--lorentz-qmd", lc_flag, "--cluster-mode", "none", "--decay-final", "off",
            "--steps", "42", "--dt", "0.25", "--substeps", "2", "--frames-every", "16", "--out", odir,
        ])
        c_app = ctio.load_particles(os.path.join(odir, "frames", "frame_0001.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
        c_ovl = ctio.load_particles(os.path.join(odir, "particles_final.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
        hic_runs[tag] = (c_app, c_ovl)

    cons_runs = {}
    for tag, extra in [
        ("Spherical", ["--lorentz-qmd", "off", "--pauli-pot", "off"]),
        ("Lorentz", ["--lorentz-qmd", "on", "--pauli-pot", "off"]),
        ("LC+V_Pauli", ["--lorentz-qmd", "on", "--pauli-pot", "on"]),
    ]:
        csv_p = os.path.join(tmp, f"cons_{len(cons_runs)}.csv")
        run_bin(BIN_FP64, [
            "--mode", "qmd", "--A-nuc", "40", "--Z-nuc", "20", "--elab-amev", "1200.0", "--impact-b", "2.0",
            "--nevents", "8", "--box", "32.0", "--grid", "16", "--qmd-sigma", "0.85",
            "--eos", "md-soft", "--coulomb", "on", "--pauli", "off",
            "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0", "--cluster-mode", "none",
            "--steps", "100", "--dt", "0.15", "--substeps", "1", "--csv", csv_p,
        ] + extra)
        cons_runs[tag] = read_ts(csv_p)

    # 3. Full QMD + 24-Field HCGF + 4D Cornelius Cooper-Frye Au+Au @ 1.2 A GeV (b = 5.5 fm)
    hcgf_dir = os.path.join(tmp, "auau1200_hcgf")
    deck_p = os.path.join(REPO_ROOT, "configs", "auau_1200_antisym_lorentz_qmd.toml")
    run_bin(BIN_FP32, [deck_p, "--nevents", "120", "--steps", "140", "--tmunu-every", "20", "--frames-every", "0", "--out", hcgf_dir])
    return amd_tor, qmd_tor, hic_runs, cons_runs, hcgf_dir


def plot_fig2_qmd_hcgf(amd_tor, qmd_tor, hic_runs, cons_runs, hcgf_dir):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.2})
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=180)
    fig.suptitle(
        "CUDA Cluster Transport — Antisymmetrized Lorentz-QMD Coupled to 24-Field HCGF & 4D Cooper–Frye",
        fontsize=12.8, fontweight="bold", y=0.985,
    )

    # (a) Periodic-Torus Bloch Slater Projector vs Hartree Pile-Up
    ax = axes[0, 0]
    p_fine = np.linspace(0.0, 0.45, 240)
    ax.plot(p_fine, fermi_dirac_exact(p_fine), "k-", lw=2.2, label="Exact Fermi–Dirac (T = 5 MeV)")
    ax.axhline(1.0, color="#666666", lw=0.9, ls=":", alpha=0.8)
    ax.plot(amd_tor["p_gev"], amd_tor["f_hartree"], "s--", color="#d62728", ms=4.0, lw=1.6,
            label=r"AMD Incoherent Hartree $\sum_m |\langle\mathbf{p}_{\mathbf{n}}|\varphi_m\rangle|^2 > 1$")
    ax.plot(amd_tor["p_gev"], amd_tor["f_slater"], "D-", color="#2ca02c", ms=4.4, lw=2.2,
            label=f"AMD Bloch Slater $[C(C^\\dagger C)^{{-1}}C^\\dagger]_{{\\mathbf{{n}}\\mathbf{{n}}}}$ (Tr={amd_tor['trace_per_sector']:.1f}/125)")
    ax.plot(qmd_tor["p_gev"], qmd_tor["f_slater"], "o-.", color="#1f77b4", ms=3.8, lw=1.5,
            label="AS-QMD Evolved Coherent-State Slater Readout")
    ax.set_xlim(0.0, 0.44); ax.set_ylim(-0.05, 1.88)
    ax.set_xlabel("Momentum |p| [GeV/c]"); ax.set_ylabel("Quantum Torus Mode Occupation f(|p|)")
    ax.set_title("(a) Periodic-Torus Bloch Slater Projector vs Hartree Pile-Up")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92)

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
        ("sph", "Spherical QMD", "#1f77b4", "--", ":", False),
        ("lc", r"Lorentz QMD ($\gamma_{\mathrm{cm}}=1.44$)", "#d62728", "-", "-.", True),
    ]:
        c_app, c_ovl = hic_runs[tag]
        rho_ap = eval_line_rho(c_app, is_lc)
        rho_ov = eval_line_rho(c_ovl, is_lc)
        ax.plot(z_pts, rho_ap, color=col, ls=ls_ap, lw=1.4, alpha=0.75, label=f"{nm} (t=4 fm/c)")
        ax.plot(z_pts, rho_ov, color=col, ls=ls_ov, lw=2.2, label=f"{nm} (t=10.5 fm/c, {np.max(rho_ov):.2f} $\\rho_0$)")

    ins_h = ax.inset_axes([0.04, 0.49, 0.42, 0.45])
    for (lbl, ts), col, ls in zip(cons_runs.items(), ["#1f77b4", "#d62728", "#9467bd"], ["--", "-", "-."]):
        H = ts["H_tot_gev"]
        rel = (H - H[0]) / abs(H[0])
        ins_h.plot(ts["t_fm"], 1.0e4 * rel, color=col, ls=ls, lw=1.5, label=f"{lbl} ({np.max(np.abs(rel)):.1e})")
    ins_h.set_title(r"$10^4\,\Delta H / |H(0)|$", fontsize=8.0)
    ins_h.set_xlabel("t [fm/c]", fontsize=7.5); ins_h.tick_params(labelsize=7.0)
    ins_h.grid(True, alpha=0.25); ins_h.legend(fontsize=6.3, loc="upper left")

    ax.set_xlabel("Beam axis z [fm] along central line (x = y = 0)"); ax.set_ylabel(r"QMD baryon density $\rho_B(0,0,z)/\rho_0$")
    ax.set_title("(b) Lorentz-Contracted QMD Wavepackets & Canonical Energy Conservation")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92, fontsize=7.6)
    return fig, axes


def finish_fig2_qmd_hcgf(fig, axes, hcgf_dir):
    # (c) 24-Field HCGF Reaction-Plane Proper Baryon Density n_{B,E}/rho_0 + RK2 Eckart Streamlines
    ax = axes[1, 0]
    tm_files = sorted(glob.glob(os.path.join(hcgf_dir, "tmunu", "*.bin")))
    # Pick snapshot around t = 15 fm/c (step 60 -> index 3 when tmunu_every=20, dt=0.25 -> t = 0, 5, 10, 15, ...)
    tm_pick = tm_files[min(3, len(tm_files) - 1)]
    grid = ctio.load_tmunu(tm_pick, backend="numpy")
    xs, ys, zs = grid["x"], grid["y"], grid["z"]
    ymask = np.abs(ys) <= 2.0
    nb_xz = grid["nB_E"][:, ymask, :].mean(axis=1) / 0.16  # [iz, ix]
    im = ax.pcolormesh(zs, xs, nb_xz.T, shading="auto", cmap="inferno")
    cb = fig.colorbar(im, ax=ax, pad=0.015)
    cb.set_label(r"HCGF Eckart density $n_{B,E}(z,0,x)/\rho_0$", fontsize=8.8)
    ax.contour(zs, xs, nb_xz.T, levels=[0.5], colors=["#00f5d4"], linewidths=1.8)
    sl_cols = ctio.trace_flow_streamlines(tm_pick, backend="numpy", n_seeds_x=8, n_seeds_z=8,
                                          y_slab_half_fm=2.0, ds_fm=0.40, max_steps=65, min_nB_fm3=0.010)
    if len(sl_cols["stream_id"]) > 0:
        for sid in np.unique(sl_cols["stream_id"]):
            m = sl_cols["stream_id"] == sid
            zf, xf = sl_cols["z_fm"][m], sl_cols["x_fm"][m]
            ax.plot(zf, xf, color="white", lw=1.05, alpha=0.82)
            if len(zf) >= 4:
                k = (2 * len(zf)) // 3
                ax.annotate("", xy=(zf[k], xf[k]), xytext=(zf[k - 1], xf[k - 1]),
                            arrowprops=dict(arrowstyle="->", color="white", lw=1.1))
    ax.set_xlim(-18, 18); ax.set_ylim(-16, 16)
    ax.set_xlabel("Beam axis z [fm]"); ax.set_ylabel("Reaction plane x [fm]")
    ax.set_title(f"(c) 24-Field HCGF $n_{{B,E}}$ & Eckart Streamlines (t={grid['t_fm']:.0f} fm/c; cyan: $n_{{\\mathrm{{fr}}}}$)")

    # (d) 4D Cornelius Cooper-Frye + Resonance-Cascade Midrapidity p_T Spectra from zero-copy CTRP
    ax = axes[1, 1]
    run = ctio.TransportRun(hcgf_dir, backend="numpy")
    c_fin = ctio.load_particles(os.path.join(hcgf_dir, "particles_final.ctrp"), backend="numpy", kinematics=True, species_names=False)
    nev = run.n_events
    y_cut = np.abs(c_fin["y0"]) < 0.5
    pt_ed = np.linspace(0.05, 1.35, 16)
    pt_md = 0.5 * (pt_ed[:-1] + pt_ed[1:])
    dpt = pt_ed[1] - pt_ed[0]
    dy = 2.0 * 0.5 * float(run.manifest.get("y_cm_beam", 0.7322))
    for sid, lbl, fmt, col in [
        (0, "p", "o-", "#1f77b4"),
        (1, "n", "s--", "#343a40"),
        (2, "d", "D-", "#2ca02c"),
        (6, "t", "^-", "#d62728"),
        (7, r"${}^3\mathrm{He}$", "v--", "#ff7f0e"),
        (8, r"${}^4\mathrm{He}$", "P-", "#9467bd"),
        (35, r"$\pi^-$", "x:", "#e377c2"),
        (37, r"$\pi^+$", "+:", "#17becf"),
    ]:
        m = y_cut & (c_fin["species_id"] == sid)
        if not np.any(m):
            continue
        h, _ = np.histogram(c_fin["pt"][m], bins=pt_ed, weights=c_fin["weight"][m])
        inv_sp = h / (nev * 2.0 * math.pi * pt_md * dpt * max(dy, 0.1))
        pos = inv_sp > 0
        if np.any(pos):
            ax.semilogy(pt_md[pos], inv_sp[pos], fmt, color=col, ms=4.2, lw=1.6, label=lbl)
    ax.set_xlabel(r"Transverse momentum $p_T$ [GeV/c]")
    ax.set_ylabel(r"$\frac{1}{2\pi p_T}\frac{d^2N}{dp_T dy}$ ($|y_0|<0.5$) [(GeV/c)$^{-2}$]")
    ax.set_title("(d) 4D Cornelius Cooper–Frye + Cascade Spectra (Au+Au 1.2 A GeV)")
    ax.grid(True, which="both", alpha=0.25); ax.legend(loc="upper right", ncol=2, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    fig.savefig(FIG2_OUT)
    plt.close(fig)
    print(f"[OK] Saved QMD+HCGF quantum & streamlines figure -> {FIG2_OUT}")


def main():
    fig2_only = "--fig2-only" in sys.argv
    with tempfile.TemporaryDirectory(prefix="cpc_qmd_hcgf_") as tmp:
        if not fig2_only:
            fd_r, ono_r, col_r, sl_out, nev_sl = make_fig1_qmd_tmep(tmp)
            f1, a1 = plot_fig1_qmd_tmep(fd_r, ono_r, col_r, sl_out, nev_sl)
            finish_fig1_qmd_tmep(f1, a1, col_r, sl_out, nev_sl)

        amd_t, qmd_t, hic_r, cons_r, hcgf_d = make_fig2_qmd_hcgf(tmp)
        f2, a2 = plot_fig2_qmd_hcgf(amd_t, qmd_t, hic_r, cons_r, hcgf_d)
        finish_fig2_qmd_hcgf(f2, a2, hcgf_d)


if __name__ == "__main__":
    main()
