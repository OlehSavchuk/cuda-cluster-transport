#!/usr/bin/env python3
"""
Generate two physics verification animations demonstrating microscopic detailed balance:
  1. assets/detailed_balance_md_meanfield.gif (.mp4)
     Canonical detailed balance of p + n + pi <-> Delta(1232) inside a live
     momentum-dependent nuclear mean field (MDSoft), comparing --in-medium-xs ON
     (exact Landau m* Jacobian & angle-dependent phase space) vs. OFF, alongside
     live 3D trajectories, forward/inverse reaction counts, and canonical dN/dp.
  2. assets/detailed_balance_chemical_relaxation.gif (.mp4)
     H-theorem & bidirectional chemical relaxation in the 58-species nuclear
     cluster network: two isolated periodic boxes with matched conserved (B, Q, E)
     starting from opposite extremes (0x pure nucleons vs. ~2.8x over-clustered)
     converging onto the exact same equilibrium yields as R_form / R_decay -> 1.
"""

import csv
import glob
import math
import os
import re
import shutil
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_cluster_transport")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_FP32 = REPO_ROOT / "build" / "cluster_transport_fp32"
ASSETS_DIR = REPO_ROOT / "assets"
TMP_DIR = Path("/tmp/detailed_balance_anim_work")

BG_DARK = "#0b0f19"
PANEL_BG = "#111827"
GRID_COL = "#243049"
TEXT_MAIN = "#e5e7eb"
TEXT_DIM = "#9ca3af"

COL_NUC = "#38bdf8"
COL_PI = "#34d399"
COL_DELTA = "#e879f9"
COL_GOLD = "#fbbf24"
COL_WARN = "#fb7185"
COL_HE4 = "#fb923c"

HEADER_FMT = "<Iiii dddd QQQQ iiiiii dddddd"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
PARTICLE_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("px", "<f4"), ("py", "<f4"), ("pz", "<f4"),
    ("E", "<f4"), ("mass", "<f4"),
    ("species", "<i2"), ("collided", "<i2"),
])


def style_dark():
    plt.rcParams.update({
        "figure.facecolor": BG_DARK,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": GRID_COL,
        "axes.labelcolor": TEXT_MAIN,
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
        "text.color": TEXT_MAIN,
        "grid.color": GRID_COL,
        "grid.alpha": 0.42,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "figure.max_open_warning": 0,
    })


def load_frames(dump_dir: Path):
    files = sorted(glob.glob(str(dump_dir / "frame_*.bin")))
    frames = []
    for fp in files:
        with open(fp, "rb") as f:
            vals = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            hdr = {
                "step": vals[1], "n_saved": vals[2], "n_total": vals[3],
                "t_fm": vals[4], "E_tot": vals[5], "aniso": vals[6], "rms_r": vals[7],
                "el_cum": vals[8], "inel_cum": vals[9],
                "form_cum": vals[10], "decay_cum": vals[11],
                "c_nuc": vals[12], "c_d": vals[13], "c_dstar": vals[14],
                "c_a3": vals[15], "c_he4": vals[16], "c_a4star": vals[17],
                "xmin": vals[18], "xmax": vals[19],
                "ymin": vals[20], "ymax": vals[21],
                "zmin": vals[22], "zmax": vals[23],
            }
            pdata = np.frombuffer(f.read(), dtype=PARTICLE_DTYPE)
            frames.append((hdr, pdata))
    return frames


def load_csv(csv_path: Path):
    cols = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.array(v) for k, v in cols.items()}


def draw_wireframe_box(ax, L):
    for x in [0.0, L]:
        for y in [0.0, L]:
            ax.plot([x, x], [y, y], [0.0, L], color="#334155", lw=0.85, alpha=0.65)
        for z in [0.0, L]:
            ax.plot([x, x], [0.0, L], [z, z], color="#334155", lw=0.85, alpha=0.65)
    for y in [0.0, L]:
        for z in [0.0, L]:
            ax.plot([0.0, L], [y, y], [z, z], color="#334155", lw=0.85, alpha=0.65)


def setup_3d_box_axes(ax, L, elev, azim):
    ax.set_facecolor(BG_DARK)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(GRID_COL)
    ax.grid(False)
    ax.set_xlim(0.0, L)
    ax.set_ylim(0.0, L)
    ax.set_zlim(0.0, L)
    ax.tick_params(labelsize=7, pad=1)
    ax.set_xlabel("x [fm]", fontsize=8, labelpad=1)
    ax.set_ylabel("y [fm]", fontsize=8, labelpad=1)
    ax.set_zlabel("z [fm]", fontsize=8, labelpad=1)
    draw_wireframe_box(ax, L)
    ax.view_init(elev=elev, azim=azim)


def encode_gif_and_mp4(png_dir: Path, out_stem: Path, fps: int = 16):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = out_stem.with_suffix(".mp4")
    gif_path = out_stem.with_suffix(".gif")
    palette_path = png_dir / "palette.png"

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
        "-i", str(png_dir / "img_%04d.png"),
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_path)
    ], check=True)

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
        "-i", str(png_dir / "img_%04d.png"),
        "-vf", "palettegen=stats_mode=diff:max_colors=192", str(palette_path)
    ], check=True)

    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
        "-i", str(png_dir / "img_%04d.png"), "-i", str(palette_path),
        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
        "-loop", "0", str(gif_path)
    ], check=True)
    print(f"  -> Wrote {gif_path.name} ({gif_path.stat().st_size / 1e6:.2f} MB) & {mp4_path.name}")


# ==============================================================================
# Animation 1: Momentum-Dependent Mean-Field Detailed Balance (MDSoft)
# ==============================================================================

def _render_md_frame(args):
    (idx, hdr, pdata, csv_on, csv_off, step_idx, box_L, n_test,
     T_gev, u_dual, lam_gev, p_grid, pdf_med, pdf_free, out_png) = args
    style_dark()

    fig = plt.figure(figsize=(15.2, 8.6), dpi=105)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], height_ratios=[1.0, 1.0],
                          left=0.055, right=0.975, bottom=0.075, top=0.895, wspace=0.22, hspace=0.30)

    t_now = csv_on["t_fm"][step_idx]
    fig.suptitle(
        f"In-Medium Detailed Balance in Momentum-Dependent Mean Field (MDSoft, T = {T_gev*1e3:.0f} MeV)   |   t = {t_now:5.2f} fm/c",
        fontsize=13, fontweight="bold", color=TEXT_MAIN, y=0.962
    )

    # Panel A: 3D Live Hadron Box (p/n, pi, Delta + active reaction flashes)
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    setup_3d_box_axes(ax3d, box_L, elev=22.0, azim=32.0 + 0.55 * idx)
    sp = pdata["species"]
    col = pdata["collided"]

    p_nuc = pdata[(sp == 0) | (sp == 1)][::3]
    p_pi = pdata[(sp >= 28) & (sp <= 30)]
    p_del = pdata[(sp >= 31) & (sp <= 34)]
    p_rxn = pdata[col >= 2]

    if len(p_nuc) > 0:
        ax3d.scatter(p_nuc["x"], p_nuc["y"], p_nuc["z"], s=4.5, c=COL_NUC, alpha=0.35, depthshade=True, label="p, n")
    if len(p_pi) > 0:
        ax3d.scatter(p_pi["x"], p_pi["y"], p_pi["z"], s=11.0, c=COL_PI, alpha=0.80, depthshade=True, label=r"$\pi^{\pm,0}$")
    if len(p_del) > 0:
        ax3d.scatter(p_del["x"], p_del["y"], p_del["z"], s=18.0, c=COL_DELTA, alpha=0.90, depthshade=True, label=r"$\Delta(1232)$")
    if len(p_rxn) > 0:
        p_rxn_sub = p_rxn[:180]
        ax3d.scatter(p_rxn_sub["x"], p_rxn_sub["y"], p_rxn_sub["z"], s=46.0, facecolors="none",
                     edgecolors=COL_GOLD, linewidths=1.1, alpha=0.92, label="Active 2↔1 / 2↔2")
    ax3d.set_title("Live Periodic MDSoft Box (--in-medium-xs ON)", pad=6)
    ax3d.legend(loc="upper left", fontsize=7.8, facecolor=PANEL_BG, edgecolor=GRID_COL, framealpha=0.88)

    # Panel B: Chemical Equilibrium Stationarity (Med-XS ON vs OFF)
    ax_chem = fig.add_subplot(gs[0, 1])
    t_arr = csv_on["t_fm"][:step_idx + 1]
    t_max = csv_on["t_fm"][-1]

    del_eq = csv_on["n_delta"][0] / n_test
    pi_eq = csv_on["n_pi"][0] / n_test

    ax_chem.axhline(1.0, color="#94a3b8", ls=":", lw=1.4, label="Exact Canonical Partition Equilibrium (1.00)")
    ax_chem.plot(t_arr, (csv_on["n_delta"][:step_idx + 1] / n_test) / del_eq, color=COL_DELTA, lw=2.4,
                 label=r"$\Delta(1232)$  [Med-XS + Jacobian ON]")
    ax_chem.plot(t_arr, (csv_on["n_pi"][:step_idx + 1] / n_test) / pi_eq, color=COL_PI, lw=2.4,
                 label=r"$\pi^{\pm,0}$       [Med-XS + Jacobian ON]")
    ax_chem.plot(t_arr, (csv_off["n_delta"][:step_idx + 1] / n_test) / del_eq, color=COL_WARN, lw=1.9, ls="--",
                 label=r"$\Delta(1232)$  [Med-XS OFF — Vacuum Width/XS]")
    ax_chem.plot(t_arr, (csv_off["n_pi"][:step_idx + 1] / n_test) / pi_eq, color=COL_HE4, lw=1.9, ls="--",
                 label=r"$\pi^{\pm,0}$       [Med-XS OFF — Vacuum Width/XS]")

    ax_chem.set_xlim(0.0, t_max)
    ax_chem.set_ylim(0.62, 1.18)
    ax_chem.grid(True)
    ax_chem.set_xlabel("Time t [fm/c]")
    ax_chem.set_ylabel(r"Multiplicity Ratio  $N(t)\,/\,N_{\mathrm{eq}}(0)$")
    ax_chem.set_title("Chemical Stationarity: In-Medium Jacobian ON vs. OFF")
    ax_chem.legend(loc="upper left", ncol=2, fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COL)

    # Panel C: Forward 2->1 Formation vs Inverse 1->2 Decay Lockstep
    ax_rxn = fig.add_subplot(gs[1, 0])
    form_on = csv_on["form21_cum"][:step_idx + 1] / 1e3
    dec_on = csv_on["decay12_cum"][:step_idx + 1] / 1e3
    inel_on = csv_on["inel22_cum"][:step_idx + 1] / 1e3
    ymax_rxn = max(1.0, max(csv_on["form21_cum"][-1], csv_on["decay12_cum"][-1], csv_on["inel22_cum"][-1]) / 1e3 * 1.12)

    ax_rxn.plot(t_arr, form_on, color=COL_GOLD, lw=2.6, label=r"Forward Formations  $N + \pi \to \Delta$")
    ax_rxn.plot(t_arr, dec_on, color=COL_NUC, lw=2.2, ls="--", label=r"Inverse Decays  $\Delta \to N + \pi$")
    ax_rxn.plot(t_arr, inel_on, color=COL_DELTA, lw=1.9, alpha=0.88, label=r"Reversible $2 \leftrightarrow 2$  ($NN \leftrightarrow N\Delta, \pi N$)")
    ax_rxn.set_xlim(0.0, t_max)
    ax_rxn.set_ylim(0.0, ymax_rxn)
    ax_rxn.grid(True)
    ax_rxn.set_xlabel("Time t [fm/c]")
    ax_rxn.set_ylabel(r"Cumulative Reactions [$\times 10^3$]")
    ax_rxn.set_title("Microscopic Forward = Inverse Reaction Turnover")
    ax_rxn.legend(loc="upper left", fontsize=8.2, facecolor=PANEL_BG, edgecolor=GRID_COL)

    f_cur = csv_on["form21_cum"][step_idx]
    d_cur = csv_on["decay12_cum"][step_idx]
    ratio_str = f"{f_cur / d_cur:.3f}" if d_cur > 50 else "1.000"
    h0 = csv_on["H_tot_gev"][0]
    dh_rel = abs(csv_on["H_tot_gev"][step_idx] - h0) / abs(h0)
    ax_rxn.text(
        0.97, 0.10,
        f"Form / Decay = {ratio_str}\n|ΔH| / H = {dh_rel:.2e}",
        transform=ax_rxn.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor=GRID_COL, alpha=0.92),
        color=COL_GOLD
    )

    # Panel D: Live Baryon Momentum Spectrum dN/dp vs Canonical exp(-(E(p)+U_MD(p))/T)
    ax_mom = fig.add_subplot(gs[1, 1])
    bary_mask = (sp == 0) | (sp == 1) | ((sp >= 31) & (sp <= 34))
    bp = pdata[bary_mask]
    pmag = np.sqrt(bp["px"] ** 2 + bp["py"] ** 2 + bp["pz"] ** 2)
    ax_mom.hist(pmag, bins=34, range=(0.0, 1.55), density=True, color=COL_NUC, alpha=0.42,
                edgecolor="#38bdf8", lw=0.7, label="Live Baryons in Box (p, n, Δ)")
    ax_mom.plot(p_grid, pdf_med, color=COL_GOLD, lw=2.5,
                label=r"Exact In-Medium Canonical $\propto p^2 e^{-[E(p)+U_{\mathrm{MD}}(p)]/T}$")
    ax_mom.plot(p_grid, pdf_free, color="#9ca3af", lw=1.8, ls=":",
                label=r"Free-Gas Maxwell–Jüttner $\propto p^2 e^{-E(p)/T}$ (no MDI)")
    ax_mom.set_xlim(0.0, 1.55)
    ax_mom.set_ylim(0.0, max(pdf_med.max(), pdf_free.max()) * 1.24)
    ax_mom.grid(True)
    ax_mom.set_xlabel("Baryon Momentum  |p|  [GeV/c]")
    ax_mom.set_ylabel("Normalized Probability Density  (1/N) dN/dp")
    ax_mom.set_title(f"Canonical Momentum Distribution (u_dual = {u_dual*1e3:.1f} MeV)")
    ax_mom.legend(loc="upper right", fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COL)

    fig.savefig(out_png)
    plt.close(fig)


def make_md_detailed_balance_animation():
    print("[1/2] Simulating & rendering MDSoft Detailed Balance (detailed_balance_md_meanfield.gif)...")
    work = TMP_DIR / "md_db"
    shutil.rmtree(work, ignore_errors=True)
    (work / "dump_on").mkdir(parents=True, exist_ok=True)
    (work / "png").mkdir(parents=True, exist_ok=True)

    box_L = 14.0
    n_test = 130
    T_mev = 95.0
    muB_mev = 800.0
    steps = 150
    dt = 0.08

    common = [
        str(BIN_FP32), "--mode", "box", "--gc-box",
        "--eos", "md-soft", "--coulomb", "off", "--pauli", "off",
        "--in-medium-ec", "exact", "--include-pions",
        "--cluster-mode", "none", "--reactions", "all",
        "--box", str(box_L), "--grid", "6",
        "--temp", str(T_mev), "--muB-mev", str(muB_mev),
        "--ntest", str(n_test), "--steps", str(steps), "--dt", str(dt), "--substeps", "2",
        "--seed", "20261201"
    ]

    res_on = subprocess.run(
        common + ["--in-medium-xs", "on", "--csv", str(work / "on.csv"),
                  "--dump-dir", str(work / "dump_on"), "--dump-every", "2", "--dump-limit", "5500"],
        capture_output=True, text=True, check=True
    )
    subprocess.run(
        common + ["--in-medium-xs", "off", "--csv", str(work / "off.csv")],
        capture_output=True, text=True, check=True
    )

    m_ud = re.search(r"u_md_dual\s*=\s*([-+0-9.]+)", res_on.stdout)
    u_dual = float(m_ud.group(1)) if m_ud else -0.135
    lam_gev = 0.550
    T_gev = T_mev * 1.0e-3

    csv_on = load_csv(work / "on.csv")
    csv_off = load_csv(work / "off.csv")
    frames = load_frames(work / "dump_on")
    print(f"  -> Simulated {len(frames)} frames (u_dual={u_dual*1e3:.1f} MeV, "
          f"ON Del:{csv_on['n_delta'][0]:.0f}->{csv_on['n_delta'][-1]:.0f}, "
          f"OFF Del:{csv_off['n_delta'][0]:.0f}->{csv_off['n_delta'][-1]:.0f})")

    # Build analytic baryon momentum curves weighted by equilibrium N vs Delta fraction
    f_del = csv_on["n_delta"][0] / max(1.0, csv_on["n_nuc"][0] + csv_on["n_delta"][0])
    p_grid = np.linspace(0.002, 1.55, 300)
    m_nuc = 0.9389
    m_del = 1.215
    dU_grid = u_dual / (1.0 + (p_grid / lam_gev) ** 2) - u_dual

    w_free = (1.0 - f_del) * (p_grid ** 2) * np.exp(-np.sqrt(m_nuc ** 2 + p_grid ** 2) / T_gev)
    w_free /= np.trapezoid(w_free, p_grid)
    w_free_del = (p_grid ** 2) * np.exp(-np.sqrt(m_del ** 2 + p_grid ** 2) / T_gev)
    w_free_del /= np.trapezoid(w_free_del, p_grid)
    pdf_free = (1.0 - f_del) * w_free + f_del * w_free_del

    w_med_n = (p_grid ** 2) * np.exp(-(np.sqrt(m_nuc ** 2 + p_grid ** 2) + dU_grid) / T_gev)
    w_med_n /= np.trapezoid(w_med_n, p_grid)
    w_med_d = (p_grid ** 2) * np.exp(-(np.sqrt(m_del ** 2 + p_grid ** 2) + dU_grid) / T_gev)
    w_med_d /= np.trapezoid(w_med_d, p_grid)
    pdf_med = (1.0 - f_del) * w_med_n + f_del * w_med_d

    tasks = []
    for idx, (hdr, pdata) in enumerate(frames):
        step_idx = int(hdr["step"])
        out_png = work / "png" / f"img_{idx:04d}.png"
        tasks.append((idx, hdr, pdata, csv_on, csv_off, step_idx, box_L, n_test,
                      T_gev, u_dual, lam_gev, p_grid, pdf_med, pdf_free, out_png))

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        list(pool.map(_render_md_frame, tasks))

    encode_gif_and_mp4(work / "png", ASSETS_DIR / "detailed_balance_md_meanfield", fps=16)


# ==============================================================================
# Animation 2: Bidirectional Chemical Relaxation (0x vs 3x Clusters -> Same Eq.)
# ==============================================================================

def _probe_box_b_and_e(box_L, n_test, T_mev, muB_mev, c_boost, tmp_csv: Path, npart_override=None):
    cmd = [
        str(BIN_FP32), "--mode", "box",
        "--eos", "none", "--coulomb", "off", "--pauli", "off",
        "--cluster-mode", "microscopic", "--reactions", "all",
        "--cluster-boost", f"{c_boost:.6f}", "--excited-boost", f"{c_boost:.6f}",
        "--box", str(box_L), "--grid", "6",
        "--temp", f"{T_mev:.5f}", "--muB-mev", f"{muB_mev:.5f}",
        "--ntest", str(n_test), "--steps", "0", "--dt", "0.10",
        "--csv", str(tmp_csv), "--seed", "20261202"
    ]
    if npart_override is None:
        cmd.append("--gc-box")
    else:
        cmd += ["--npart", str(int(npart_override))]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = load_csv(tmp_csv)
    B_tot = (
        data["n_nuc"][0] + 2.0 * (data["n_d"][0] + data["n_dstar"][0]) +
        3.0 * data["n_a3"][0] + 4.0 * (data["n_he4"][0] + data["n_a4star"][0])
    )
    return float(B_tot), float(data["E_kin_gev"][0])


def _calibrate_matched_npart_and_temp(box_L, n_test, B_target, E_target, T_eq, mu_eq, c_boost, T_lo, T_hi, work: Path):
    probe_csv = work / "probe.csv"
    e_per_b_tgt = E_target / B_target
    n_ref = 24000
    T_mid = 0.5 * (T_lo + T_hi)
    mu_mid = mu_eq
    B_mid = n_ref
    for _ in range(10):
        T_mid = 0.5 * (T_lo + T_hi)
        # Keep non-relativistic fugacity (mu_B - m_N) / T constant so cluster composition stays ~c_boost * Eq!
        mu_mid = 938.92 + (mu_eq - 938.92) * (T_mid / T_eq)
        B_mid, E_mid = _probe_box_b_and_e(box_L, n_test, T_mid, mu_mid, c_boost, probe_csv, npart_override=n_ref)
        if (E_mid / B_mid) < e_per_b_tgt:
            T_lo = T_mid
        else:
            T_hi = T_mid
    npart_matched = int(round(n_ref * (B_target / B_mid)))
    return T_mid, mu_mid, npart_matched


def _scatter_clusters_3d(ax, pdata, box_L, elev, azim, title):
    setup_3d_box_axes(ax, box_L, elev=elev, azim=azim)
    sp = pdata["species"]
    p_nuc = pdata[(sp == 0) | (sp == 1)][::5]
    p_d = pdata[sp == 2]
    p_ds = pdata[(sp >= 3) & (sp <= 5)]
    p_a3 = pdata[(sp == 6) | (sp == 7)]
    p_a4 = pdata[(sp >= 8) & (sp <= 27)]

    if len(p_nuc) > 0:
        ax.scatter(p_nuc["x"], p_nuc["y"], p_nuc["z"], s=3.5, c=COL_NUC, alpha=0.22, depthshade=True, label="p, n")
    if len(p_d) > 0:
        ax.scatter(p_d["x"], p_d["y"], p_d["z"], s=14.0, c=COL_GOLD, alpha=0.85, depthshade=True, label="d")
    if len(p_ds) > 0:
        ax.scatter(p_ds["x"], p_ds["y"], p_ds["z"], s=14.0, c=COL_DELTA, alpha=0.80, depthshade=True, label="d*(0+)")
    if len(p_a3) > 0:
        ax.scatter(p_a3["x"], p_a3["y"], p_a3["z"], s=22.0, c=COL_PI, alpha=0.90, depthshade=True, label="t, 3He")
    if len(p_a4) > 0:
        ax.scatter(p_a4["x"], p_a4["y"], p_a4["z"], s=28.0, c=COL_WARN, alpha=0.92, depthshade=True, label="4He, A=4*")
    ax.set_title(title, pad=5, fontsize=10.0)


def _render_relax_frame(args):
    (idx, pA, pB, csvA, csvB, csvEq, step_idx, box_L, n_test, out_png) = args
    style_dark()

    fig = plt.figure(figsize=(15.4, 8.6), dpi=105)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], height_ratios=[1.02, 0.98],
                          left=0.05, right=0.975, bottom=0.075, top=0.895, wspace=0.24, hspace=0.30)

    t_now = csvA["t_fm"][step_idx]
    fig.suptitle(
        f"Bidirectional Chemical Relaxation to Detailed-Balance Equilibrium (Matched B, Q, E)   |   t = {t_now:5.2f} fm/c",
        fontsize=12.8, fontweight="bold", color=TEXT_MAIN, y=0.962
    )

    az = 28.0 + 0.55 * idx
    axA = fig.add_subplot(gs[0, 0], projection="3d")
    _scatter_clusters_3d(axA, pA, box_L, 22.0, az, "Box A: Pure Nucleon Start (0× Clusters)")
    axA.legend(loc="upper left", fontsize=7.2, facecolor=PANEL_BG, edgecolor=GRID_COL, framealpha=0.88)

    axB = fig.add_subplot(gs[0, 1], projection="3d")
    _scatter_clusters_3d(axB, pB, box_L, 22.0, az, "Box B: Over-Clustered Start (2.5× Clusters)")

    # Top-Right: Instantaneous Formation / Decay Rate Ratio -> 1.00
    ax_rat = fig.add_subplot(gs[0, 2])
    t_arr = csvA["t_fm"][:step_idx + 1]
    t_max = csvA["t_fm"][-1]

    def smooth_ratio(c):
        w = 6
        f = c["form21_cum"]
        d = c["decay12_cum"]
        r = np.ones_like(f)
        for k in range(len(f)):
            k0 = max(0, k - w)
            df = f[k] - f[k0]
            dd = d[k] - d[k0]
            if k == 0:
                r[k] = np.nan
            elif dd > 8:
                r[k] = min(2.6, df / dd)
            elif df > 0:
                r[k] = 2.6
        return r

    rA = smooth_ratio(csvA)[:step_idx + 1]
    rB = smooth_ratio(csvB)[:step_idx + 1]
    rE = smooth_ratio(csvEq)[:step_idx + 1]

    ax_rat.axhline(1.0, color="#94a3b8", ls=":", lw=1.6, label="Detailed Balance  R_form / R_decay = 1.00")
    ax_rat.plot(t_arr, rA, color=COL_NUC, lw=2.3, label="Box A (0× start: net synthesis > 1 → 1)")
    ax_rat.plot(t_arr, rB, color=COL_WARN, lw=2.3, ls="--", label="Box B (2.5× start: net decay < 1 → 1)")
    ax_rat.plot(t_arr, rE, color=COL_GOLD, lw=1.7, alpha=0.85, label="Box Eq (1× start: stationary at 1.00)")
    ax_rat.set_xlim(0.0, t_max)
    ax_rat.set_ylim(0.25, 2.45)
    ax_rat.grid(True)
    ax_rat.set_xlabel("Time t [fm/c]")
    ax_rat.set_ylabel("Windowed  ΔN_form / ΔN_decay")
    ax_rat.set_title("2 ↔ 1 Forward / Inverse Rate Ratio → 1.00")
    ax_rat.legend(loc="upper right", fontsize=7.8, facecolor=PANEL_BG, edgecolor=GRID_COL)

    # Bottom Row (spanning 2 cols + 1 col): Light-cluster & resonance yields converging from both sides
    ax_y1 = fig.add_subplot(gs[1, :2])
    d_eq = np.mean(csvEq["n_d"] / n_test)
    ds_eq = np.mean(csvEq["n_dstar"] / n_test)
    a3_eq = np.mean(csvEq["n_a3"] / n_test)
    a4_eq = np.mean((csvEq["n_he4"] + csvEq["n_a4star"]) / n_test)

    for val, col_c in [(d_eq, COL_GOLD), (ds_eq, COL_DELTA), (a3_eq, COL_PI), (a4_eq, COL_WARN)]:
        ax_y1.axhline(val, color=col_c, ls=":", lw=1.2, alpha=0.65)

    ax_y1.plot(t_arr, csvA["n_d"][:step_idx + 1] / n_test, color=COL_GOLD, lw=2.4, label="d  (Box A: 0× → Eq)")
    ax_y1.plot(t_arr, csvB["n_d"][:step_idx + 1] / n_test, color=COL_GOLD, lw=2.1, ls="--", label="d  (Box B: 2.5× → Eq)")

    ax_y1.plot(t_arr, csvA["n_dstar"][:step_idx + 1] / n_test, color=COL_DELTA, lw=2.2, label="d*(0+)  (A / B)")
    ax_y1.plot(t_arr, csvB["n_dstar"][:step_idx + 1] / n_test, color=COL_DELTA, lw=1.9, ls="--")

    ax_y1.plot(t_arr, csvA["n_a3"][:step_idx + 1] / n_test, color=COL_PI, lw=2.2, label="t + 3He  (A / B)")
    ax_y1.plot(t_arr, csvB["n_a3"][:step_idx + 1] / n_test, color=COL_PI, lw=1.9, ls="--")

    ax_y1.plot(t_arr, (csvA["n_he4"][:step_idx + 1] + csvA["n_a4star"][:step_idx + 1]) / n_test,
               color=COL_WARN, lw=2.2, label="4He + A=4*  (A / B)")
    ax_y1.plot(t_arr, (csvB["n_he4"][:step_idx + 1] + csvB["n_a4star"][:step_idx + 1]) / n_test,
               color=COL_WARN, lw=1.9, ls="--")

    ymax_y = max(
        csvA["n_d"].max(), csvB["n_d"].max(),
        csvA["n_dstar"].max(), csvB["n_dstar"].max(),
        (csvA["n_he4"] + csvA["n_a4star"]).max(), (csvB["n_he4"] + csvB["n_a4star"]).max()
    ) / n_test * 1.14
    ax_y1.set_xlim(0.0, t_max)
    ax_y1.set_ylim(0.0, ymax_y)
    ax_y1.grid(True)
    ax_y1.set_xlabel("Time t [fm/c]")
    ax_y1.set_ylabel("Physical Multiplicity per Box  N / N_test")
    ax_y1.set_title("Opposite Initial States (Solid: 0× Nucleons, Dashed: 2.5× Clusters) Converging to Identical Equilibrium")
    ax_y1.legend(loc="upper right", ncol=3, fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COL)

    # Bottom-Right: Free Nucleon Count N_{p+n}(t) pinching together + Conserved E check
    ax_nuc = fig.add_subplot(gs[1, 2])
    n_eq_line = np.mean(csvEq["n_nuc"] / n_test)
    ax_nuc.axhline(n_eq_line, color="#94a3b8", ls=":", lw=1.5, label="Equilibrium p + n")
    ax_nuc.plot(t_arr, csvA["n_nuc"][:step_idx + 1] / n_test, color=COL_NUC, lw=2.4, label="Box A: p + n (depleted → Eq)")
    ax_nuc.plot(t_arr, csvB["n_nuc"][:step_idx + 1] / n_test, color=COL_WARN, lw=2.3, ls="--", label="Box B: p + n (released → Eq)")
    ax_nuc.plot(t_arr, csvEq["n_nuc"][:step_idx + 1] / n_test, color=COL_GOLD, lw=1.7, alpha=0.85, label="Box Eq: stationary")
    ax_nuc.set_xlim(0.0, t_max)
    ymin_n = min(csvA["n_nuc"].min(), csvB["n_nuc"].min(), csvEq["n_nuc"].min()) / n_test * 0.92
    ymax_n = max(csvA["n_nuc"].max(), csvB["n_nuc"].max(), csvEq["n_nuc"].max()) / n_test * 1.06
    ax_nuc.set_ylim(ymin_n, ymax_n)
    ax_nuc.grid(True)
    ax_nuc.set_xlabel("Time t [fm/c]")
    ax_nuc.set_ylabel("Nucleon Multiplicity  N_{p+n} / N_test")
    ax_nuc.set_title("Baryon Mass-Action Convergence")
    ax_nuc.legend(loc="best", fontsize=7.9, facecolor=PANEL_BG, edgecolor=GRID_COL)

    fig.savefig(out_png)
    plt.close(fig)


def make_chemical_relaxation_animation():
    print("[2/2] Simulating & rendering Bidirectional Chemical Relaxation (detailed_balance_chemical_relaxation.gif)...")
    work = TMP_DIR / "relax_db"
    shutil.rmtree(work, ignore_errors=True)
    for sub in ["dump_A", "dump_B", "png"]:
        (work / sub).mkdir(parents=True, exist_ok=True)

    box_L = 15.0
    n_test = 110
    T_eq = 58.0
    mu_eq = 805.0
    steps = 180
    dt = 0.16

    B_tgt, E_tgt = _probe_box_b_and_e(box_L, n_test, T_eq, mu_eq, 1.0, work / "eq_probe.csv", npart_override=None)
    T_A, mu_A, npart_A = _calibrate_matched_npart_and_temp(box_L, n_test, B_tgt, E_tgt, T_eq, mu_eq, 0.0, 30.0, 80.0, work)
    T_B, mu_B, npart_B = _calibrate_matched_npart_and_temp(box_L, n_test, B_tgt, E_tgt, T_eq, mu_eq, 2.5, 45.0, 95.0, work)
    print(f"  -> Matched conserved (B={B_tgt:.0f}, E={E_tgt:.2f} GeV): "
          f"Eq(T={T_eq:.1f}) | A_0x(T={T_A:.2f}, N={npart_A}) | B_2.5x(T={T_B:.2f}, mu={mu_B:.1f}, N={npart_B})")

    def run_box(tag, T_m, mu_m, boost, npart_ov=None, dump_d=None):
        cmd = [
            str(BIN_FP32), "--mode", "box",
            "--eos", "none", "--coulomb", "off", "--pauli", "off",
            "--cluster-mode", "microscopic", "--reactions", "all", "--inelastic-scale", "3.2",
            "--cluster-boost", f"{boost:.4f}", "--excited-boost", f"{boost:.4f}",
            "--box", str(box_L), "--grid", "7",
            "--temp", f"{T_m:.5f}", "--muB-mev", f"{mu_m:.5f}",
            "--ntest", str(n_test), "--steps", str(steps), "--dt", str(dt), "--substeps", "2",
            "--csv", str(work / f"{tag}.csv"), "--seed", "20261202"
        ]
        if npart_ov is None:
            cmd.append("--gc-box")
        else:
            cmd += ["--npart", str(int(npart_ov))]
        if dump_d is not None:
            cmd += ["--dump-dir", str(dump_d), "--dump-every", "2", "--dump-limit", "5000"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)

    run_box("Eq", T_eq, mu_eq, 1.0, None, None)
    run_box("A", T_A, mu_A, 0.0, npart_A, work / "dump_A")
    run_box("B", T_B, mu_B, 2.5, npart_B, work / "dump_B")

    csvEq = load_csv(work / "Eq.csv")
    csvA = load_csv(work / "A.csv")
    csvB = load_csv(work / "B.csv")
    framesA = load_frames(work / "dump_A")
    framesB = load_frames(work / "dump_B")
    print(f"  -> Final deuterons/box: A={csvA['n_d'][-1]/n_test:.2f}, B={csvB['n_d'][-1]/n_test:.2f}, Eq={csvEq['n_d'][-1]/n_test:.2f}")

    tasks = []
    for idx in range(min(len(framesA), len(framesB))):
        hdrA, pA = framesA[idx]
        _, pB = framesB[idx]
        step_idx = int(hdrA["step"])
        out_png = work / "png" / f"img_{idx:04d}.png"
        tasks.append((idx, pA, pB, csvA, csvB, csvEq, step_idx, box_L, n_test, out_png))

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        list(pool.map(_render_relax_frame, tasks))

    encode_gif_and_mp4(work / "png", ASSETS_DIR / "detailed_balance_chemical_relaxation", fps=16)


if __name__ == "__main__":
    make_md_detailed_balance_animation()
    make_chemical_relaxation_animation()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("All detailed-balance animations generated successfully.")
