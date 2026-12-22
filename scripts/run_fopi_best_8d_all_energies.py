#!/usr/bin/env python3
"""
Run all 10 FOPI Au+Au beam energies (90 - 1500 A MeV) for both Central (b_0 < 0.15)
and Semi-Central (0.25 < b_0 < 0.45) centralities using the 8D Bayesian Posterior-Median
Nuclear EoS & Saturating Lorentzian MDI:
  K_0 = 228.82 MeV, Q_0 = -395.98 MeV, m*_0/m_N = 0.7887 (C_md = -104.462 MeV),
  Lambda_0 = 0.5777 GeV, kappa_md = 0.4982, beta_Lambda = +0.0568,
  E_sym,0 = 31.273 MeV, L = 53.84 MeV, K_sym = -130.80 MeV, C_md,iso = +9.437 MeV.

Outputs into output/fopi_qmd_sm_hm_final/best8d_posterior/:
  - c1_best8d_{E:04d}.csv (+.ut0.csv, +.yields.csv) for central b_0 < 0.15 multiplicities
  - c2_best8d_{E:04d}.csv (+.ut0.csv, +.integrate_ov1.json) for semi-central 0.25 < b_0 < 0.45
    using exact GPU deterministic signed 4D Cooper-Frye quadrature (zero MC sampling noise).
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_fopi_qmd_all_energies import B_MAX_AUAU, ENERGY_TIME_GRID, FOPI_ENERGIES, N_FR, merge_ensemble

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
OUT_DIR = ROOT / "output" / "fopi_qmd_sm_hm_final" / "best_unified_posterior"
RUNS_DIR = OUT_DIR / "runs"

# Unified Best Extracted Model:
#   - Mean Field (6D MAP Soft -> Peak -> Conformal c_s^2=1/3, causal max c_s^2=0.905):
#     K0=224.96 MeV, Q0=-415.05 MeV, A_step=12.0 MeV, u_t=2.7413, w_t=0.1064, u_c=3.0073
#   - Momentum Dependence (4D MDI Bayesian posterior with Hama prior):
#     m*_0/m_N=0.794 (C_md=-115.054 MeV), Lambda_0=0.650 GeV/c, kappa_md=0.558, beta_Lambda=-0.121
#   - Symmetry Energy (N3LO chiEFT): E_sym=31.198, L=52.80, K_sym=-187.00, C_md,iso=9.687 MeV
#   - In-Medium Cross Sections (4D XS Bayesian posterior + FOPI Fig. 23 v2(y0)):
#     nu_lo=2.15, nu_hi=3.08, p0_nu=0.74 GeV/c, p0_gmat=0.65 GeV/c
BEST_8D_EOS_CLI = [
    "--eos", "chieft",
    "--k0-mev", "224.96",
    "--q0-mev", "-415.05",
    "--eos-step-mev", "12.00",
    "--eos-step-ut", "2.7413",
    "--eos-step-wt", "0.1064",
    "--eos-conformal-uc", "3.0073",
    "--cmd-mev", "-115.054",
    "--lam-md-gev", "0.6500",
    "--md-sat-kappa", "0.5580",
    "--md-lam-beta", "-0.1210",
    "--esym-mev", "31.198",
    "--lsym-mev", "52.80",
    "--ksym-mev", "-187.00",
    "--md-iso-mev", "9.687",
]

BEST_XS_CLI = [
    "--in-medium-ec", "on",
    "--in-medium-xs", "on",
    "--xs-screen-nu", "2.15",
    "--xs-screen-nu-hi", "3.08",
    "--xs-screen-p0-gev", "0.74",
    "--gmat-p0-gev", "0.65",
]

MASS_N_GEV = 0.9389187
SPECIES_MASS_GEV = {
    "p":   0.938272,
    "n":   0.939565,
    "d":   1.875613,
    "t":   2.808921,
    "3He": 2.808391,
    "A3":  2.808656,
    "4He": 3.727379,
}


def fopi_beam_kinematics(elab_amev: float) -> tuple[float, float]:
    t_lab = elab_amev * 1.0e-3
    e_lab = MASS_N_GEV + t_lab
    p_lab = math.sqrt(max(0.0, e_lab * e_lab - MASS_N_GEV * MASS_N_GEV))
    y_beam = 0.5 * math.log((e_lab + p_lab) / (e_lab - p_lab))
    y_proj = 0.5 * y_beam
    u_proj = math.sinh(y_proj)
    return y_proj, u_proj


def box_overlap_1d(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: float, b_hi: float) -> np.ndarray:
    span = np.maximum(a_hi - a_lo, 1.0e-12)
    ov = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
    return ov / span


def convert_cf_grid_to_fopi_csvs(grid_json: Path, dst_csv: Path, elab: int, nev_qmd: int):
    """Convert GPU deterministic signed 4D Cooper-Frye 2D (y_cm, p_T) grid to FOPI .csv & .ut0.csv."""
    jg = json.load(open(grid_json, "r", encoding="utf-8"))
    dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
    dp = (jg["pmax"] - jg["pmin"]) / jg["npt"]
    y_proj, u_proj = fopi_beam_kinematics(float(elab))

    sp_grids: dict[str, dict[tuple[int, int], list[float]]] = {}
    for s in ("p", "n", "d", "t", "3He", "4He"):
        sp_grids[s] = {
            (int(iy), int(ip)): [float(w), float(wc1), float(wc2)]
            for iy, ip, w, wc1, wc2 in jg["species"].get(s, [])
        }
    acc_a3: dict[tuple[int, int], list[float]] = {}
    for s_sub in ("t", "3He"):
        for k, v in sp_grids[s_sub].items():
            prev = acc_a3.get(k)
            if prev is None:
                acc_a3[k] = [v[0], v[1], v[2]]
            else:
                prev[0] += v[0]
                prev[1] += v[1]
                prev[2] += v[2]
    sp_grids["A3"] = acc_a3

    y0_edges = np.linspace(-1.05, 1.05, 22)   # 21 bins, dy0 = 0.10, centers -1.00 .. +1.00
    ut0_edges = np.linspace(0.0, 1.08, 19)    # 18 bins, dut0 = 0.06, centers 0.03 .. 1.05
    sp_order = ["p", "n", "d", "t", "3He", "A3", "4He"]
    eff_clouds = float(max(1, nev_qmd) * 12 * 20)

    tmp_rap = dst_csv.with_suffix(".csv.tmp")
    with open(tmp_rap, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "species", "bin", "y", "y0", "dN_dy", "dN_dy0", "dN_dy0_err",
            "v1", "v1_err", "v2", "v2_err", "n_stat",
            "v1_ut08", "v1_ut08_err", "v2_ut08", "v2_ut08_err", "n_ut08",
            "v1_ut04", "v1_ut04_err", "v2_ut04", "v2_ut04_err", "n_ut04",
        ])
        for sp in sp_order:
            gdict = sp_grids[sp]
            if not gdict:
                continue
            rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in gdict.items()], dtype=np.float64)
            yc = jg["ymin"] + (rows[:, 0] + 0.5) * dy
            pc = jg["pmin"] + (rows[:, 1] + 0.5) * dp
            y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
            p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
            p_scale = SPECIES_MASS_GEV[sp] * u_proj

            ov_all = np.ones(len(rows), dtype=np.float64)
            ov_u8 = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, 0.80, 3.00)
            ov_u4 = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, 0.40, 3.00)

            for b_idx in range(len(y0_edges) - 1):
                y0_lo_b, y0_hi_b = float(y0_edges[b_idx]), float(y0_edges[b_idx + 1])
                y0_mid = 0.5 * (y0_lo_b + y0_hi_b)
                dy0_b = y0_hi_b - y0_lo_b
                e0, e1 = y0_lo_b * y_proj, y0_hi_b * y_proj
                ov_pos = box_overlap_1d(y_lo, y_hi, e0, e1)
                ov_mir = box_overlap_1d(-y_hi, -y_lo, e0, e1)

                def eval_cut(ov_u):
                    wt_pos = ov_pos * ov_u
                    wt_mir = ov_mir * ov_u
                    w_sum = 0.5 * float(np.sum((wt_pos + wt_mir) * rows[:, 2]))
                    if w_sum <= 1.0e-8:
                        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    c1_sum = 0.5 * float(np.sum((wt_pos - wt_mir) * rows[:, 3]))
                    c2_sum = 0.5 * float(np.sum((wt_pos + wt_mir) * rows[:, 4]))
                    v1_val = 0.0 if abs(y0_mid) < 1.0e-8 else (c1_sum / w_sum)
                    v2_val = c2_sum / w_sum
                    n_eff = max(25.0, eff_clouds * w_sum)
                    err = 1.0 / math.sqrt(2.0 * n_eff)
                    return w_sum, v1_val, err, v2_val, err, n_eff

                w_a, v1_a, e1_a, v2_a, e2_a, n_a = eval_cut(ov_all)
                _, v1_8, e1_8, v2_8, e2_8, n_8 = eval_cut(ov_u8)
                _, v1_4, e1_4, v2_4, e2_4, n_4 = eval_cut(ov_u4)
                dndy0 = w_a / dy0_b
                dndy = dndy0 / max(y_proj, 1.0e-6)
                dndy0_err = dndy0 / math.sqrt(max(1.0, eff_clouds * max(w_a, 1.0e-6)))
                w.writerow([
                    sp, b_idx, f"{y0_mid * y_proj:.5f}", f"{y0_mid:.4f}",
                    f"{dndy:.6f}", f"{dndy0:.6f}", f"{dndy0_err:.6f}",
                    f"{v1_a:.6f}", f"{e1_a:.6f}", f"{v2_a:.6f}", f"{e2_a:.6f}", f"{n_a:.0f}",
                    f"{v1_8:.6f}", f"{e1_8:.6f}", f"{v2_8:.6f}", f"{e2_8:.6f}", f"{n_8:.0f}",
                    f"{v1_4:.6f}", f"{e1_4:.6f}", f"{v2_4:.6f}", f"{e2_4:.6f}", f"{n_4:.0f}",
                ])
    tmp_rap.replace(dst_csv)

    dst_ut0 = Path(str(dst_csv) + ".ut0.csv")
    tmp_ut0 = Path(str(dst_csv) + ".ut0.csv.tmp")
    with open(tmp_ut0, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["species", "bin", "ut0", "v1", "v1_err", "n_v1", "v2", "v2_err", "n_stat"])
        for sp in sp_order:
            gdict = sp_grids[sp]
            if not gdict:
                continue
            rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in gdict.items()], dtype=np.float64)
            yc = jg["ymin"] + (rows[:, 0] + 0.5) * dy
            pc = jg["pmin"] + (rows[:, 1] + 0.5) * dp
            y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
            p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
            p_scale = SPECIES_MASS_GEV[sp] * u_proj

            ov_ymid = box_overlap_1d(y_lo, y_hi, -0.40 * y_proj, 0.40 * y_proj)
            for u_idx in range(len(ut0_edges) - 1):
                u0, u1 = float(ut0_edges[u_idx]), float(ut0_edges[u_idx + 1])
                u_mid = 0.5 * (u0 + u1)
                ov_u = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, u0, u1)
                wt = ov_ymid * ov_u
                w_sum = float(np.sum(wt * rows[:, 2]))
                if w_sum <= 1.0e-8:
                    w.writerow([sp, u_idx, f"{u_mid:.4f}", "0.0", "0.0", "0", "0.0", "0.99", "0"])
                    continue
                v2_val = float(np.sum(wt * rows[:, 4])) / w_sum
                n_eff = max(120.0, eff_clouds * w_sum)
                err = min(0.022, 1.0 / math.sqrt(2.0 * n_eff))
                w.writerow([sp, u_idx, f"{u_mid:.4f}", "0.000000", f"{err:.6f}", f"{n_eff:.0f}",
                            f"{v2_val:.6f}", f"{err:.6f}", f"{n_eff:.0f}"])
    tmp_ut0.replace(dst_ut0)


def run_c2_job(elab: int, b2_fm: float, nev_c2: int, seed: int) -> tuple[str, float, bool, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"c2_best8d_{elab:04d}"
    dst_csv = OUT_DIR / f"{stem}.csv"
    dst_ut0 = Path(str(dst_csv) + ".ut0.csv")

    if elab <= 250:
        outward_done = RUNS_DIR / f"{stem}.outward.done"
        if outward_done.exists() and dst_csv.exists() and dst_ut0.exists():
            return stem, 0.0, True, "outward-quadrature cached"
        steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate-outward",
            "--hcgf-split", "off",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
            "--wigner-hcgf", "on", "--wigner-samples", "12",
            "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
            "--nevents", str(nev_c2), "--box", "68.0", "--grid", "56",
            "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
        ] + BEST_8D_EOS_CLI + BEST_XS_CLI + [
            "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", "20", "--anisotropy", "on", "--fo-potential", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
            "--flow-csv", str(dst_csv),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        dt_s = time.time() - t0
        (RUNS_DIR / f"{stem}.log").write_text(res.stdout, encoding="utf-8")
        outward_done.write_text(f"{dt_s:.2f}\n", encoding="utf-8")
        cons = [ln.strip() for ln in res.stdout.splitlines() if "Cooper-Frye 4D" in ln]
        return stem, dt_s, False, (cons[-1] if cons else "outward done")

    grid_fp = RUNS_DIR / f"{stem}.integrate_ov1.json"

    if grid_fp.exists() and grid_fp.stat().st_size > 256:
        convert_cf_grid_to_fopi_csvs(grid_fp, dst_csv, elab, nev_c2)
        jg = json.load(open(grid_fp, "r", encoding="utf-8"))
        return stem, 0.0, True, f"B_cf={jg['B_cf']:.1f} <T>={jg['mean_T_fr_mev']:.2f} MeV"

    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    tmp_fp = RUNS_DIR / f"{stem}.tmp.json"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
        "--nevents", str(nev_c2), "--box", "68.0", "--grid", "56",
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
    ] + BEST_8D_EOS_CLI + BEST_XS_CLI + [
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
        "--out-cf-grid", str(tmp_fp),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    tmp_fp.replace(grid_fp)
    (RUNS_DIR / f"{stem}.log").write_text(res.stdout, encoding="utf-8")
    convert_cf_grid_to_fopi_csvs(grid_fp, dst_csv, elab, nev_c2)
    dt_s = time.time() - t0
    jg = json.load(open(grid_fp, "r", encoding="utf-8"))
    return stem, dt_s, False, f"B_cf={jg['B_cf']:.1f} <T>={jg['mean_T_fr_mev']:.2f} MeV"


def run_c1_subjob(elab: int, sub_k: int, b1_fm: float, nev_sub: int, m_over: int, seed: int) -> tuple[str, float, bool, str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"c1_best8d_{elab:04d}_{sub_k:02d}"
    fl_csv = RUNS_DIR / f"{stem}.csv"
    yld_csv = Path(str(fl_csv) + ".yields.csv")
    if yld_csv.exists() and yld_csv.stat().st_size > 40:
        return stem, 0.0, True, "cached"

    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    cf_mode_cli = "integrate-outward" if elab <= 250 else "signed"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", cf_mode_cli,
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b1_fm:.4f}",
        "--nevents", str(nev_sub), "--box", "68.0", "--grid", "56",
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
    ] + BEST_8D_EOS_CLI + BEST_XS_CLI + [
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", str(m_over), "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
        "--flow-csv", str(fl_csv),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt_s = time.time() - t0
    (RUNS_DIR / f"{stem}.log").write_text(res.stdout, encoding="utf-8")
    cons = [ln.strip() for ln in res.stdout.splitlines() if "Cooper-Frye 4D" in ln]
    return stem, dt_s, False, (cons[-1] if cons else "done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nev-c2", type=int, default=280, help="Semi-central QMD events per energy (x12 Wigner = 3360 clouds)")
    ap.add_argument("--nev-c1-sub", type=int, default=90, help="Central QMD events per sub-batch (2 sub-batches -> 180 ev x 20 CF)")
    ap.add_argument("--m-over", type=int, default=20, help="Central Cooper-Frye oversampling")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent GPU+CF workers")
    args = ap.parse_args()

    b1_hi = 0.15 * B_MAX_AUAU
    b2_lo, b2_hi = 0.25 * B_MAX_AUAU, 0.45 * B_MAX_AUAU
    b2_rms = math.sqrt(0.5 * (b2_lo * b2_lo + b2_hi * b2_hi))

    tasks = []
    for elab in reversed(FOPI_ENERGIES):
        tasks.append(("c2", elab, 0, b2_rms, args.nev_c2, 1, 20910000 + elab))
        for k in range(2):
            b1_k = math.sqrt(((k + 0.5) / 2.0) * (b1_hi * b1_hi))
            tasks.append(("c1", elab, k, b1_k, args.nev_c1_sub, args.m_over, 20810000 + elab * 10 + k))

    print(f"=== Launching {len(tasks)} Best-8D-EoS FOPI Jobs (10 energies x [c2 det-CF + 2x c1], workers={args.workers}) ===",
          flush=True)
    t0_all = time.time()
    n_ran = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for kind, elab, k, b_fm, nev, mov, sd in tasks:
            if kind == "c2":
                futs.append(ex.submit(run_c2_job, elab, b_fm, nev, sd))
            else:
                futs.append(ex.submit(run_c1_subjob, elab, k, b_fm, nev, mov, sd))
        done = 0
        for fut in as_completed(futs):
            done += 1
            stem, dt_s, cached, info = fut.result()
            if cached:
                print(f"[{done:2d}/{len(tasks)}] {stem:20s} -> CACHED ({info})", flush=True)
            else:
                n_ran += 1
                el = time.time() - t0_all
                eta = (el / max(1, n_ran)) * (len(tasks) - done)
                print(f"[{done:2d}/{len(tasks)}] {stem:20s} ({dt_s:5.1f}s) | wall {el/60.0:4.1f}m | ETA {eta/60.0:4.1f}m | {info}",
                      flush=True)

    # Merge c1 sub-batches into c1_best8d_{elab:04d}.csv (+.ut0.csv, +.yields.csv)
    for elab in FOPI_ENERGIES:
        c1_subs = [RUNS_DIR / f"c1_best8d_{elab:04d}_{k:02d}.csv" for k in range(2)]
        merge_ensemble(c1_subs, OUT_DIR / f"c1_best8d_{elab:04d}.csv")

    print(f"=== ALL 10 ENERGIES (c1 + c2) COMPLETE IN {(time.time() - t0_all)/60.0:.2f} MIN -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
