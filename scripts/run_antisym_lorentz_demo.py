#!/usr/bin/env python3
"""
Benchmark & visualize:
  (a) pBUU-grade 6D-CIC BUU vs Antisymmetrized (Slater+CoMD) QMD vs Standard QMD in T=5 MeV Fermi box
  (b) Quantum Slater-determinant one-body occupation Tr[B^-1 |phi><phi|(p)] vs incoherent Hartree wavepackets
  (c) Relativistic Au+Au @ 1.2 A GeV compression & directed flow: Spherical vs Lorentz-contracted wavepackets
  (d) Canonical Hamiltonian conservation [H(t)-H(0)]/|H(0)| for Lorentz-contracted QMD + V_Pauli
"""

import csv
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
OUT_PNG = os.path.join(REPO_ROOT, "assets", "antisym_lorentz_verification.png")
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


def eval_slater_and_hartree_py(cols, L_box, L_wp=2.15, max_ev=8):
    p_grid = np.linspace(0.015, 0.46, 26)
    n_ang = 14
    idx = np.arange(n_ang)
    z_a = 1.0 - 2.0 * (idx + 0.5) / n_ang
    r_a = np.sqrt(np.maximum(0.0, 1.0 - z_a ** 2))
    phi_a = 2.399963229728653 * idx
    dirs = np.stack([r_a * np.cos(phi_a), r_a * np.sin(phi_a), z_a], axis=1)

    c_norm2 = (2.0 * L_wp / (math.pi * HBARC ** 2)) ** 1.5
    h3_V = ((2.0 * math.pi * HBARC) ** 3) / (L_box ** 3)
    f_as = np.zeros_like(p_grid)
    f_ht = np.zeros_like(p_grid)
    n_sec = 0

    ev_ids = cols["event_id"]
    sps = cols["species_id"]
    for e in range(max_ev):
        for sp_id in (0, 1):
            m = (ev_ids == e) & (sps == sp_id)
            idx_m = np.where(m)[0]
            if len(idx_m) == 0:
                continue
            for s_mod in (0, 1):
                sel = idx_m[s_mod::2]
                if len(sel) == 0:
                    continue
                n_sec += 1
                r = np.stack([cols["x"][sel], cols["y"][sel], cols["z"][sel]], axis=1).astype(np.float64)
                p = np.stack([cols["px"][sel], cols["py"][sel], cols["pz"][sel]], axis=1).astype(np.float64)
                dr = r[:, None, :] - r[None, :, :]
                dp = p[:, None, :] - p[None, :, :]
                ps = p[:, None, :] + p[None, :, :]
                amp = np.exp(-np.sum(dr ** 2, axis=-1) / (8.0 * L_wp) - (0.5 * L_wp / HBARC ** 2) * np.sum(dp ** 2, axis=-1))
                ph = (0.5 / HBARC) * np.sum(ps * dr, axis=-1)
                B = amp * (np.cos(ph) + 1j * np.sin(ph)) + 2.0e-4 * np.eye(len(sel))
                L_chol = np.linalg.cholesky(B)

                for ip, pmag in enumerate(p_grid):
                    p_vec = pmag * dirs  # (A, 3)
                    dp_q = p_vec[:, None, :] - p[None, :, :]  # (A, N, 3)
                    w2 = c_norm2 * np.exp(-(2.0 * L_wp / HBARC ** 2) * np.sum(dp_q ** 2, axis=-1))
                    f_ht[ip] += h3_V * np.mean(np.sum(w2, axis=1))
                    ph_q = (1.0 / HBARC) * (p_vec @ r.T)  # (A, N)
                    C_mat = (np.sqrt(w2) * (np.cos(ph_q) + 1j * np.sin(ph_q))).T  # (N, A)
                    Y = np.linalg.solve(L_chol, C_mat)
                    f_as[ip] += h3_V * np.mean(np.sum(np.abs(Y) ** 2, axis=0))

    return p_grid, f_as / max(1, n_sec), f_ht / max(1, n_sec)


def main():
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="as_lc_") as tmp:
        # 1. T=5 MeV Fermi box (L=14.62 fm, N=500 nucleons/event -> rho0 = 0.16 fm^-3)
        L_box = (500.0 / 0.16) ** (1.0 / 3.0)
        box_runs = {}
        for tag, trans, nev, extra in [
            ("pbuu", "buu", 200, ["--pauli", "on"]),
            ("qmd_as", "qmd", 32, ["--pauli", "on", "--antisym", "on", "--qmd-L", "2.15"]),
            ("qmd_std", "qmd", 32, ["--pauli", "on", "--antisym", "off", "--qmd-L", "2.15"]),
            ("boltz", "buu", 30, ["--pauli", "off"]),
        ]:
            odir = os.path.join(tmp, f"box_{tag}")
            run_bin(BIN_FP32, [
                "--mode", "box", "--transport", trans, "--box", f"{L_box:.6f}", "--grid", "10",
                "--npart", 500 * nev, "--ntest", nev, "--temp", "5.0", "--proton-frac", "0.5", "--fermi-box",
                "--reactions", "elastic", "--xs", "const", "--sigma-mb", "40.0", "--ang", "iso",
                "--eos", "none", "--coulomb", "off", "--cluster-mode", "none",
                "--steps", "80", "--dt", "0.25", "--substeps", "2",
                "--decay-final", "off", "--out", odir,
            ] + extra)
            cols = ctio.load_particles(os.path.join(odir, "particles_final.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
            pmag = np.sqrt(cols["px"] ** 2 + cols["py"] ** 2 + cols["pz"] ** 2)
            box_runs[tag] = (pmag, cols, read_ts(os.path.join(odir, "timeseries.csv")), nev)

        # 1b. Ono-Horiuchi / Feldmeier AMD deconvolved periodic box (--amd-box) evaluated on exact periodic 3-torus
        amd_dir = os.path.join(tmp, "box_amd")
        run_bin(BIN_FP32, [
            "--mode", "box", "--transport", "qmd", "--box", f"{L_box:.6f}", "--grid", "10",
            "--npart", 500 * 16, "--ntest", "16", "--proton-frac", "0.5", "--amd-box",
            "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0",
            "--eos", "none", "--coulomb", "off", "--pauli", "on", "--antisym", "on", "--qmd-L", "4.30",
            "--cluster-mode", "none", "--steps", "1", "--dt", "0.10", "--decay-final", "off", "--out", amd_dir,
        ])
        amd_tor = ctio.eval_periodic_slater_occupation(
            os.path.join(amd_dir, "particles_final.ctrp"), L_box, L_wp_fm2=4.30, max_events=12, n_half_modes=7
        )
        qmd_tor = ctio.eval_periodic_slater_occupation(
            box_runs["qmd_as"][1], L_box, L_wp_fm2=2.15, max_events=12, n_half_modes=7
        )

        # 2. Relativistic Au+Au @ 2.0 A GeV (b=2.0 fm, gamma_cm=1.44): approach (t=4 fm/c) & overlap (t=10.5 fm/c)
        hic_runs = {}
        for tag, lc_flag in [("sph", "off"), ("lc", "on")]:
            odir = os.path.join(tmp, f"auau_{tag}")
            run_bin(BIN_FP32, [
                "--mode", "qmd", "--A-nuc", "197", "--Z-nuc", "79", "--elab-amev", "2000.0", "--impact-b", "2.0",
                "--nevents", "32", "--box", "36.0", "--grid", "24", "--qmd-L", "1.08",
                "--eos", "md-soft", "--coulomb", "on", "--pauli", "on", "--antisym", "on",
                "--lorentz-qmd", lc_flag, "--cluster-mode", "none", "--decay-final", "off",
                "--steps", "42", "--dt", "0.25", "--substeps", "2", "--frames-every", "16", "--out", odir,
            ])
            c_app = ctio.load_particles(os.path.join(odir, "frames", "frame_0001.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
            c_ovl = ctio.load_particles(os.path.join(odir, "particles_final.ctrp"), backend="numpy", kinematics=False, species_names=False, memmap=False)
            hic_runs[tag] = (c_app, c_ovl)

        # 3. Exact canonical Hamiltonian conservation (FP64, 40Ca+40Ca @ 1.2 A GeV, pure mean-field + V_Pauli)
        cons_runs = {}
        for tag, extra in [
            ("Spherical MDSoft", ["--lorentz-qmd", "off", "--pauli-pot", "off"]),
            ("Lorentz-Contracted MDSoft", ["--lorentz-qmd", "on", "--pauli-pot", "off"]),
            ("Lorentz-Contracted + V_Pauli + Coulomb", ["--lorentz-qmd", "on", "--pauli-pot", "on"]),
        ]:
            csv_p = os.path.join(tmp, f"cons_{len(cons_runs)}.csv")
            run_bin(BIN_FP64, [
                "--mode", "qmd", "--A-nuc", "40", "--Z-nuc", "20", "--elab-amev", "1200.0", "--impact-b", "2.0",
                "--nevents", "8", "--box", "32.0", "--grid", "16", "--qmd-L", "1.08",
                "--eos", "md-soft", "--coulomb", "on", "--pauli", "off",
                "--reactions", "elastic", "--xs", "const", "--sigma-mb", "0.0", "--cluster-mode", "none",
                "--steps", "100", "--dt", "0.15", "--substeps", "1", "--csv", csv_p,
            ] + extra)
            cons_runs[tag] = read_ts(csv_p)

    # --- Render 4-Panel Figure ---
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.3})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    fig.suptitle(
        "CUDA Cluster Transport — Antisymmetrized Fermionic QMD (Slater + CoMD), pBUU-Grade Pauli Grid & Lorentz Wavepackets",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # Panel (a): T=5 MeV Fermi-Dirac box centroid occupation
    ax = axes[0, 0]
    p_edges = np.linspace(0.02, 0.44, 24)
    p_mid = 0.5 * (p_edges[:-1] + p_edges[1:])
    dp_b = p_edges[1] - p_edges[0]
    p_vol = ((L_box ** 3) * (4.0 * math.pi * p_mid ** 2 * dp_b)) / ((2.0 * math.pi * HBARC) ** 3) * 4.0
    p_fine = np.linspace(0.0, 0.45, 240)
    ax.plot(p_fine, fermi_dirac_exact(p_fine), "k-", lw=2.2, label="Exact Fermi–Dirac (T = 5 MeV)")
    for tag, lbl, fmt, col in [
        ("pbuu", "BUU 6D-Trilinear CIC (N_test=200)", "o-", "#1f77b4"),
        ("qmd_as", "QMD Antisym Slater+CoMD (--antisym on)", "D-", "#2ca02c"),
        ("qmd_std", "QMD Standard Wigner (--antisym off)", "s--", "#ff7f0e"),
        ("boltz", "Unblocked Boltzmann (--pauli off)", "^:", "#d62728"),
    ]:
        pm, _, ts, nev = box_runs[tag]
        hist, _ = np.histogram(pm, bins=p_edges)
        rate = ts["el_cum"][-1] / (nev * ts["t_fm"][-1])
        ax.plot(p_mid, hist / (nev * p_vol), fmt, color=col, ms=4.2, lw=1.6, label=f"{lbl} [{rate:.1f}/fm]")
    ax.set_xlim(0.0, 0.44); ax.set_ylim(-0.04, 1.48)
    ax.set_xlabel("Nucleon momentum |p| [GeV/c]"); ax.set_ylabel("Occupation f(|p|) at t = 20 fm/c")
    ax.set_title("(a) Degenerate Fermi Box: pBUU-Grade BUU vs Antisymmetrized QMD")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92)

    # Panel (b): Periodic-Torus Bloch Slater-Determinant Projector P = C (C^H C)^-1 C^H vs Pauli-violating Hartree
    ax = axes[0, 1]
    ax.plot(p_fine, fermi_dirac_exact(p_fine), "k-", lw=2.2, label="Exact Fermi–Dirac (T = 5 MeV)")
    ax.axhline(1.0, color="#666666", lw=0.9, ls=":", alpha=0.8)
    ax.plot(amd_tor["p_gev"], amd_tor["f_hartree"], "s--", color="#d62728", ms=4.0, lw=1.6,
            label=r"AMD Incoherent Hartree $\sum_m |\langle\mathbf{p}_{\mathbf{n}}|\varphi_m\rangle|^2 > 1$")
    ax.plot(amd_tor["p_gev"], amd_tor["f_slater"], "D-", color="#2ca02c", ms=4.4, lw=2.2,
            label=f"AMD Bloch Slater $[C(C^\\dagger C)^{{-1}}C^\\dagger]_{{\\mathbf{{n}}\\mathbf{{n}}}}$ (Tr={amd_tor['trace_per_sector']:.1f}/125)")
    ax.plot(qmd_tor["p_gev"], qmd_tor["f_slater"], "o-.", color="#1f77b4", ms=3.8, lw=1.5,
            label="QMD Evolved Coherent-State Slater Readout")
    ax.set_xlim(0.0, 0.44); ax.set_ylim(-0.05, 1.88)
    ax.set_xlabel("Momentum |p| [GeV/c]"); ax.set_ylabel("Quantum Torus Mode Occupation f(|p|)")
    ax.set_title("(b) Periodic-Torus Bloch Slater Projector vs Hartree Pile-Up")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92)

    # Panel (c): Au+Au @ 2.0 A GeV (gamma_cm = 1.44): Approaching pancakes (t=4 fm/c) & central overlap (t=10.5 fm/c)
    ax = axes[1, 0]
    z_pts = np.linspace(-11.5, 11.5, 161)
    L_wp = 1.08
    norm_wp = 1.0 / ((2.0 * math.pi * L_wp) ** 1.5)
    def eval_line_rho(c, is_lc, x_off=0.0):
        bm = (c["species_id"] <= 1) | ((c["species_id"] >= 31) & (c["species_id"] <= 34))
        xb, yb, zb = c["x"][bm] - x_off, c["y"][bm], c["z"][bm]
        eb, pzb = c["E"][bm], c["pz"][bm]
        gam = np.maximum(1.0, eb / np.sqrt(np.maximum(0.25, eb ** 2 - pzb ** 2))) if is_lc else np.ones_like(eb)
        w_perp = norm_wp * gam * np.exp(-(xb ** 2 + yb ** 2) / (2.0 * L_wp))
        dz_mat = z_pts[:, None] - zb[None, :]
        return np.sum(w_perp[None, :] * np.exp(-(gam[None, :] ** 2) * (dz_mat ** 2) / (2.0 * L_wp)), axis=1) / (32.0 * 0.16)

    for tag, nm, col, ls_ov, ls_ap, is_lc in [
        ("sph", "Spherical", "#1f77b4", "--", ":", False),
        ("lc", r"Lorentz-Contracted ($\gamma_{\mathrm{cm}}=1.44$)", "#d62728", "-", "-.", True),
    ]:
        c_app, c_ovl = hic_runs[tag]
        rho_ap = eval_line_rho(c_app, is_lc, x_off=0.0)
        rho_ov = eval_line_rho(c_ovl, is_lc, x_off=0.0)
        ax.plot(z_pts, rho_ap, color=col, ls=ls_ap, lw=1.4, alpha=0.72, label=f"{nm} approach (t=4 fm/c)")
        ax.plot(z_pts, rho_ov, color=col, ls=ls_ov, lw=2.3, label=f"{nm} overlap (t=10.5 fm/c, pk {np.max(rho_ov):.2f} $\\rho_0$)")
    ax.set_xlabel("Beam axis z [fm] along central collision line (x = y = 0)"); ax.set_ylabel(r"Wavepacket density $\rho_B(0,0,z) / \rho_0$")
    ax.set_title(r"(c) Au+Au @ 2.0 A GeV (b = 2 fm): Lorentz Pancake Approach & Compression")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right", framealpha=0.92, fontsize=7.8)

    # Panel (d): Canonical Hamiltonian conservation with dV_LC/dp_i velocity correction
    ax = axes[1, 1]
    for (lbl, ts), col, ls in zip(cons_runs.items(), ["#1f77b4", "#d62728", "#9467bd"], ["--", "-", "-."]):
        H = ts["H_tot_gev"]
        rel_ppm = 1.0e4 * (H - H[0]) / np.abs(H[0])  # in units of 10^-4
        ax.plot(ts["t_fm"], rel_ppm, color=col, ls=ls, lw=2.0, label=f"{lbl} (max $|\\Delta H/H|$={np.max(np.abs(H-H[0]))/abs(H[0]):.1e})")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("Time t [fm/c]"); ax.set_ylabel(r"Relative energy drift $10^4 \times [H(t)-H(0)]/|H(0)|$")
    ax.set_title(r"(d) Relativistic Canonical Hamiltonian Conservation ($\dot{\mathbf{r}}_i = \partial H / \partial \mathbf{p}_i$)")
    ax.grid(True, alpha=0.25); ax.legend(loc="best", framealpha=0.92)

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(OUT_PNG, dpi=180)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
