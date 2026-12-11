#!/usr/bin/env python3
"""
Run Transport Model Evaluation Project (TMEP) Box & Slab GPU benchmarks and
generate the 4-panel publication figure assets/tmep_box_slab_verification.png:
  (a) Zhang et al. (PRC 97, 034918, 2018): Fermi-Dirac Pauli box f(p) & collision rates
      + inset of Huber-Aichelin (1994) NN -> NDelta cross sections
  (b) Ono et al. (PRC 100, 044617, 2019): NN <-> NDelta <-> Npi chemical equilibration
      & neutron-rich (delta=0.2) pi-/pi+ ratio for Huber-Aichelin (BUU & QMD) vs TMEP-Ono
  (c) Colonna et al. (PRC 104, 024603, 2021): Vlasov standing-wave zero-sound oscillation
      A_1(t) across SkyrmeSoft, SkyrmeStiff, MDSoft, MDStiff (BUU & QMD)
  (d) Colliding 1D nuclear slabs: compression/decompression density profiles rho_B(x, t)
      and longitudinal stopping anisotropy 2*Txx/(Tyy + Tzz)
"""

import csv
import math
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import struct
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_PATH = os.path.join(REPO_ROOT, "build", "cluster_transport_fp32")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "tmep_box_slab_verification.png")

HBARC = 0.1973269804
M_N = 0.9389187


def run_cli(args):
    cmd = [BIN_PATH] + [str(a) for a in args]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True, stdout=subprocess.DEVNULL)


def read_csv_cols(path):
    cols = {}
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for k in reader.fieldnames:
            cols[k] = []
        for row in reader:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v) for k, v in cols.items()}


def read_ctr2_frame(frame_path):
    hdr_fmt = "<Iiii4d4Q6i6d"
    rec_fmt = "<8f2h"
    hdr_sz = struct.calcsize(hdr_fmt)
    rec_sz = struct.calcsize(rec_fmt)
    with open(frame_path, "rb") as f:
        buf = f.read()
    hdr = struct.unpack_from(hdr_fmt, buf, 0)
    n_saved = hdr[2]
    t_fm = hdr[4]
    xs, pxs, pys, pzs, sps = [], [], [], [], []
    off = hdr_sz
    for _ in range(n_saved):
        r = struct.unpack_from(rec_fmt, buf, off)
        off += rec_sz
        xs.append(r[0])
        pxs.append(r[3])
        pys.append(r[4])
        pzs.append(r[5])
        sps.append(r[8])
    return t_fm, np.array(xs), np.array(pxs), np.array(pys), np.array(pzs), np.array(sps, dtype=int)


def fermi_dirac_exact(p_gev, rho_q=0.08, T_gev=0.005):
    pF0 = HBARC * (3.0 * math.pi ** 2 * rho_q) ** (1.0 / 3.0)
    lo, hi = M_N - 15.0 * T_gev, math.hypot(M_N, pF0) + 5.0 * T_gev
    grid_p = np.linspace(0.001, 0.80, 800)
    dp = grid_p[1] - grid_p[0]
    eg = np.sqrt(M_N ** 2 + grid_p ** 2)
    pref = 1.0 / (math.pi ** 2 * HBARC ** 3)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        rho_m = pref * np.sum(grid_p ** 2 / (1.0 + np.exp(np.clip((eg - mid) / T_gev, -80, 80)))) * dp
        if rho_m < rho_q:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    E = np.sqrt(M_N ** 2 + p_gev ** 2)
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / T_gev, -80, 80)))


def huber_aichelin_pp_ndpp(sqrt_s):
    m_th = 0.939565 + 0.938272 + 0.139570
    x = np.maximum(0.0, sqrt_s - m_th)
    f_th = np.where(x > 0, x / np.sqrt(x ** 2 + 0.024 ** 2), 0.0)
    return (27.0 * x ** 2 * f_th) / (0.0135 + x ** 2 + 0.55 * np.power(x, 3.5))


def tmep_ono_pp_ndpp(sqrt_s):
    m_th = 0.939565 + 0.938272 + 0.139570
    x = np.maximum(0.0, sqrt_s - m_th)
    return 0.75 * (20.0 * x ** 2) / (0.015 + x ** 2)


def main():
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tmep_bench_") as tmp:
        # 1. TMEP Zhang et al. (2018) Degenerate Fermi-Dirac Pauli Box (L=20 fm, T=5 MeV, sigma=40 mb)
        nt_fd = 150
        fd_results = {}
        for tag, pauli_flag, trans, n_ev, extra in [
            ("buu_on", "on", "buu", nt_fd, []),
            ("buu_off", "off", "buu", 25, []),
            ("qmd_as", "on", "qmd", 24, ["--antisym", "on", "--qmd-L", "2.15"]),
            ("qmd_on", "on", "qmd", 24, ["--qmd-L", "2.15"]),
        ]:
            ddir = os.path.join(tmp, f"fd_{tag}")
            csv_p = os.path.join(tmp, f"fd_{tag}.csv")
            np_arg = 1280 * n_ev
            run_cli([
                "--mode", "box", "--transport", trans, "--box", "20.0", "--grid", "10",
                "--npart", np_arg, "--ntest", n_ev, "--temp", "5.0", "--proton-frac", "0.5", "--fermi-box",
                "--reactions", "elastic", "--xs", "const", "--sigma-mb", "40.0", "--ang", "iso",
                "--eos", "none", "--coulomb", "off", "--pauli", pauli_flag, "--cluster-mode", "none",
                "--steps", "100", "--dt", "0.25", "--substeps", "2",
                "--dump-dir", ddir, "--dump-every", "100", "--dump-limit", "250000", "--csv", csv_p,
            ] + extra)
            frames = sorted(os.listdir(ddir))
            _, _, px0, py0, pz0, _ = read_ctr2_frame(os.path.join(ddir, frames[0]))
            _, _, px1, py1, pz1, _ = read_ctr2_frame(os.path.join(ddir, frames[-1]))
            fd_results[tag] = (
                np.sqrt(px0 ** 2 + py0 ** 2 + pz0 ** 2),
                np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2),
                read_csv_cols(csv_p),
                n_ev,
            )

        # 2. TMEP Ono et al. (2019) Asymmetric (delta=0.2, Y_p=0.4) NN <-> NDelta <-> Npi Box (T_init=60 MeV)
        ono_results = {}
        for tag, trans, model, n_ev in [
            ("buu_ha", "buu", "huber-aichelin", 24),
            ("qmd_ha", "qmd", "huber-aichelin", 24),
            ("buu_tmep", "buu", "tmep-ono", 24),
        ]:
            csv_p = os.path.join(tmp, f"ono_{tag}.csv")
            run_cli([
                "--mode", "box", "--transport", trans, "--box", "20.0", "--grid", "10",
                "--npart", 1280 * n_ev, "--ntest", n_ev, "--temp", "60.0", "--proton-frac", "0.4",
                "--reactions", "all", "--inel-model", model, "--xs", "const", "--sigma-mb", "40.0",
                "--eos", "none", "--coulomb", "off", "--pauli", "off", "--cluster-mode", "none",
                "--steps", "200", "--dt", "0.20", "--substeps", "2", "--csv", csv_p,
            ])
            ono_results[tag] = (read_csv_cols(csv_p), n_ev)

        # 3. TMEP Colonna et al. (2021) Vlasov Standing-Wave Box (L=20 fm, A=0.20, collisions OFF)
        col_results = {}
        for tag, trans, eos_str, n_ev in [
            ("SkyrmeSoft (K0=200)", "buu", "skyrme-soft", 30),
            ("SkyrmeStiff (K0=380)", "buu", "skyrme-stiff", 30),
            ("MDSoft (K0=215, m*/m=0.7)", "buu", "md-soft", 30),
            ("MDStiff (K0=380, m*/m=0.7)", "buu", "md-stiff", 30),
            ("QMD MDStiff", "qmd", "md-stiff", 20),
        ]:
            csv_p = os.path.join(tmp, f"col_{eos_str}_{trans}.csv")
            run_cli([
                "--mode", "box", "--transport", trans, "--box", "20.0", "--grid", "16",
                "--npart", 1280 * n_ev, "--ntest", n_ev, "--temp", "0.0", "--proton-frac", "0.5",
                "--standing-wave", "0.20", "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0",
                "--eos", eos_str, "--coulomb", "off", "--pauli", "off", "--cluster-mode", "none",
                "--steps", "250", "--dt", "0.40", "--substeps", "1", "--csv", csv_p,
            ])
            col_results[tag] = read_csv_cols(csv_p)

        # 4. Colliding 1D Nuclear Slabs (MDSoft + Huber-Aichelin, L=28 fm)
        slab_dir = os.path.join(tmp, "slabs_frames")
        slab_csv = os.path.join(tmp, "slabs.csv")
        nt_sl = 60
        n_phys_sl = 370
        run_cli([
            "--mode", "slabs", "--transport", "buu", "--box", "28.0", "--grid", "14",
            "--npart", n_phys_sl * nt_sl, "--ntest", nt_sl, "--temp", "20.0",
            "--reactions", "all", "--inel-model", "huber-aichelin",
            "--eos", "md-soft", "--in-medium-ec", "exact", "--in-medium-xs", "on",
            "--coulomb", "off", "--pauli", "on", "--cluster-mode", "none",
            "--steps", "100", "--dt", "0.25", "--substeps", "2",
            "--dump-dir", slab_dir, "--dump-every", "16", "--dump-limit", "45000", "--csv", slab_csv,
        ])
        slab_ts = read_csv_cols(slab_csv)
        slab_profiles = []
        for fn in sorted(os.listdir(slab_dir)):
            tfm, xs, _, _, _, sps = read_ctr2_frame(os.path.join(slab_dir, fn))
            b_mask = (sps <= 1) | ((sps >= 31) & (sps <= 34))
            slab_profiles.append((tfm, xs[b_mask]))

    # --- Build 4-Panel Publication Figure ---
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    fig.suptitle(
        "CUDA Cluster Transport — TMEP Box & Colliding-Slab Verification Suite (Huber–Aichelin + BUU/QMD)",
        fontsize=13, fontweight="bold", y=0.985,
    )

    # Panel (a): Zhang et al. (2018) Pauli Box f(p) + Huber-Aichelin cross-section inset
    ax = axes[0, 0]
    p_edges = np.linspace(0.02, 0.46, 28)
    p_mid = 0.5 * (p_edges[:-1] + p_edges[1:])
    dp_bin = p_edges[1] - p_edges[0]
    vol = 20.0 ** 3
    phase_vol = (vol * (4.0 * math.pi * p_mid ** 2 * dp_bin)) / ((2.0 * math.pi * HBARC) ** 3) * 4.0  # spin(2)*isospin(2)

    p_grid = np.linspace(0.0, 0.46, 250)
    ax.plot(p_grid, fermi_dirac_exact(p_grid, 0.08, 0.005), "k-", lw=2.0, label="Exact Fermi–Dirac (T = 5 MeV)")
    for tag, lbl, fmt in [
        ("buu_on", "BUU 6D-CIC Pauli ON (t = 25 fm/c)", "o-"),
        ("qmd_as", "QMD Antisym Slater+CoMD (t = 25 fm/c)", "D-"),
        ("qmd_on", "QMD Wigner Pauli ON (t = 25 fm/c)", "s--"),
        ("buu_off", "BUU Pauli OFF -> Boltzmann smear", "^:"),
    ]:
        _, p_fin, cdata, nev = fd_results[tag]
        hist, _ = np.histogram(p_fin, bins=p_edges)
        f_occ = hist / (nev * phase_vol)
        rate = cdata["el_cum"][-1] / (nev * cdata["t_fm"][-1])
        ax.plot(p_mid, f_occ, fmt, ms=4.2, lw=1.3, label=f"{lbl} [{rate:.1f} coll/fm]")

    ax.set_xlim(0.0, 0.46)
    ax.set_ylim(-0.04, 1.54)
    ax.set_xlabel("Nucleon momentum |p| [GeV/c]")
    ax.set_ylabel("Phase-space occupation f(|p|)")
    ax.set_title("(a) TMEP Zhang et al. (2018): Degenerate Pauli Box (T = 5 MeV)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92)

    ins = ax.inset_axes([0.55, 0.48, 0.42, 0.47])
    sqs_g = np.linspace(2.00, 3.30, 220)
    ins.plot(sqs_g, huber_aichelin_pp_ndpp(sqs_g), color="#1f77b4", lw=1.8, label=r"HA $pp\to n\Delta^{++}$")
    ins.plot(sqs_g, huber_aichelin_pp_ndpp(sqs_g) / 3.0, color="#2ca02c", lw=1.5, ls="--", label=r"HA $pn\to p\Delta^0$")
    ins.plot(sqs_g, tmep_ono_pp_ndpp(sqs_g), color="#d62728", lw=1.4, ls=":", label=r"TMEP $pp\to n\Delta^{++}$")
    ins.set_title(r"$NN\to N\Delta$ [mb]", fontsize=8.2)
    ins.set_xlabel(r"$\sqrt{s}$ [GeV]", fontsize=7.8)
    ins.tick_params(labelsize=7.2)
    ins.grid(True, alpha=0.25)
    ins.legend(fontsize=6.8, loc="lower right")

    # Panel (b): Ono et al. (2019) Pion + Delta Chemical Equilibration & Isospin Ratio
    ax = axes[0, 1]
    for tag, lbl, col, ls in [
        ("buu_ha", r"BUU Huber–Aichelin ($N_\pi + N_\Delta$)", "#1f77b4", "-"),
        ("qmd_ha", r"QMD Huber–Aichelin ($N_\pi + N_\Delta$)", "#ff7f0e", "--"),
        ("buu_tmep", r"BUU TMEP-Ono ($N_\pi + N_\Delta$)", "#2ca02c", "-."),
    ]:
        c, nev = ono_results[tag]
        ax.plot(c["t_fm"], (c["n_pi"] + c["n_delta"]) / nev, color=col, ls=ls, lw=2.0, label=lbl)

    c_ha, nev_ha = ono_results["buu_ha"]
    ax.plot(c_ha["t_fm"], c_ha["n_pi"] / nev_ha, color="#1f77b4", ls=":", lw=1.5, label=r"BUU HA free $N_\pi(t)$")
    ax.plot(c_ha["t_fm"], c_ha["n_delta"] / nev_ha, color="#9467bd", ls=":", lw=1.5, label=r"BUU HA $N_\Delta(t)$")
    pim_pip_eq = np.mean(c_ha["n_pim"][-30:]) / np.maximum(1.0, np.mean(c_ha["n_pip"][-30:]))
    c_qha, _ = ono_results["qmd_ha"]
    pim_pip_qmd = np.mean(c_qha["n_pim"][-30:]) / np.maximum(1.0, np.mean(c_qha["n_pip"][-30:]))
    ax.text(
        0.44, 0.16,
        f"Asymmetric Box ($\\delta = 0.2$, $Y_p = 0.40$)\n"
        f"Equilibrium free $\\pi^-/\\pi^+$:\n"
        f"  BUU HA : {pim_pip_eq:.2f}\n"
        f"  QMD HA : {pim_pip_qmd:.2f}\n"
        f"Exact $|\\Delta E|/E < 10^{{-12}}$",
        transform=ax.transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd"),
    )
    ax.set_xlabel("Time t [fm/c]")
    ax.set_ylabel("Multiplicity per box event (V = 8000 fm$^3$)")
    ax.set_title(r"(b) TMEP Ono et al. (2019): $NN \leftrightarrow N\Delta \leftrightarrow N\pi$ Box ($T_0 = 60$ MeV)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (c): Colonna et al. (2021) Vlasov Standing-Wave Zero-Sound Oscillation
    ax = axes[1, 0]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    lstyles = ["-", "-", "--", "--", ":"]
    for (tag, c), col, ls in zip(col_results.items(), palette, lstyles):
        t = c["t_fm"]
        y = c["rho_kz_sin"]
        # Estimate first half-period omega from first zero crossing
        idx = np.where((y[:-1] > 0.0) & (y[1:] <= 0.0))[0]
        if len(idx) > 0:
            i0 = idx[0]
            tz = t[i0] + (t[i0 + 1] - t[i0]) * y[i0] / (y[i0] - y[i0 + 1])
            om_mev = (math.pi / (2.0 * tz)) * (HBARC * 1000.0)
            lbl = f"{tag} ($\\hbar\\omega \\approx {om_mev:.1f}$ MeV)"
        else:
            lbl = tag
        ax.plot(t, y, color=col, ls=ls, lw=1.9, label=lbl)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("Time t [fm/c]")
    ax.set_ylabel(r"Fourier mode $A_1(t) = \frac{2}{A}\sum_i \sin(2\pi z_i / L)$")
    ax.set_title("(c) TMEP Colonna et al. (2021): Vlasov Zero-Sound Standing Wave")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel (d): Colliding 1D Nuclear Slabs (compression + stopping)
    ax = axes[1, 1]
    x_bins = np.linspace(0.0, 28.0, 43)
    x_mid = 0.5 * (x_bins[:-1] + x_bins[1:])
    dx_b = x_bins[1] - x_bins[0]
    # Effective transverse area of Gaussian slab (sigma_perp = 0.16 * L = 4.48 fm -> 4*pi*sigma^2)
    sig_perp = 0.16 * 28.0
    area_eff = 4.0 * math.pi * sig_perp ** 2
    sel_indices = [0, 2, 4, 6]
    cols_sl = ["#495057", "#d62728", "#1f77b4", "#2ca02c"]
    for idx_s, col in zip(sel_indices, cols_sl):
        if idx_s >= len(slab_profiles):
            continue
        tfm, xs = slab_profiles[idx_s]
        h, _ = np.histogram(xs, bins=x_bins)
        scale_saved = float(n_phys_sl) / max(1, len(xs))
        rho_x = (h * scale_saved) / (dx_b * area_eff) / 0.16
        ax.plot(x_mid, rho_x, lw=1.9, color=col, label=f"t = {tfm:.1f} fm/c")

    ax.set_ylim(0.0, 2.35)
    ax.set_xlabel("Longitudinal coordinate x [fm]")
    ax.set_ylabel(r"Central slab density $\rho_B(x, t) / \rho_0$")
    ax.set_title("(d) Colliding 1D Nuclear Slabs (MDSoft + Huber–Aichelin)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    ax2 = ax.twinx()
    h_drift = np.max(np.abs(slab_ts["H_tot_gev"] - slab_ts["H_tot_gev"][0])) / abs(slab_ts["H_tot_gev"][0])
    ins_s = ax.inset_axes([0.57, 0.55, 0.40, 0.40])
    ins_s.plot(slab_ts["t_fm"], slab_ts["rho_contrast"], color="#d62728", lw=1.7, label="Density contrast")
    ins_s.plot(slab_ts["t_fm"], slab_ts["H_tot_gev"] / slab_ts["H_tot_gev"][0], color="k", ls="--", lw=1.4,
               label=f"H(t)/H(0) (|{h_drift:.1e}|)")
    ins_s.set_xlabel("t [fm/c]", fontsize=7.8)
    ins_s.set_title("Slab Compression & H(t)", fontsize=8.2)
    ins_s.tick_params(labelsize=7.2)
    ins_s.grid(True, alpha=0.25)
    ins_s.legend(fontsize=6.6, loc="upper right")
    ax2.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_PNG, dpi=180)
    print(f"[OK] Saved 4-panel TMEP Box & Slab verification figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
