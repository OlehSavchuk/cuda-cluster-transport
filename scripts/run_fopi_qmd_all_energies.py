#!/usr/bin/env python3
"""
Full FOPI Au+Au Excitation-Function Benchmark (90 - 1500 A MeV, all 10 FOPI energies)
using Batched GPU Ensemble QMD (--mode qmd) + 3+1D Cooper-Frye Hypersurface Particlization
(--fo-surface cooper-frye) at M_events = 5,000, M_over = 10 across 5 EoS models:
  - SM      : MD-Soft Skyrme + Lorentzian MD + Gaussian Coulomb (K_0 = 215 MeV)
  - HM      : MD-Stiff Skyrme + Lorentzian MD + Gaussian Coulomb (K_0 = 380 MeV)
  - Soft    : Skyrme-Soft (no-MD) + Gaussian Coulomb (K_0 = 200 MeV)
  - Hard    : Skyrme-Stiff (no-MD) + Gaussian Coulomb (K_0 = 380 MeV)
  - Cascade : Pure Cascade without nuclear or Coulomb potentials (U = 0)

Generates:
  - 10 per-energy 6-panel QMD + 4D Cooper-Frye vs. FOPI figures: assets/fopi_qmd_auau{E:04d}.png
  - 1 global excitation-function summary figure:                 assets/fopi_qmd_all_energies_summary.png
"""

import argparse
import csv
import json
import math
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
FOPI_ALL_JSON = ROOT / "scripts" / "fopi_exp_auau_all.json"
OUT_ROOT = ROOT / "output" / "fopi_qmd_sm_hm_final"
ASSETS_DIR = ROOT / "assets"

B_MAX_AUAU = 1.15 * 2.0 * (197.0 ** (1.0 / 3.0))
RHO0 = 0.160
N_FR = RHO0 / 8.0
FOPI_ENERGIES = [90, 120, 150, 250, 400, 600, 800, 1000, 1200, 1500]

ENERGY_TIME_GRID = {
    90:   (300, 0.40, 2),
    120:  (290, 0.37, 2),
    150:  (285, 0.34, 2),
    250:  (280, 0.30, 2),
    400:  (250, 0.26, 2),
    600:  (235, 0.24, 2),
    800:  (225, 0.22, 2),
    1000: (220, 0.21, 2),
    1200: (220, 0.20, 2),
    1500: (220, 0.19, 2),
}

LS_HARD_NOMD = (0, (4.2, 1.3, 1.0, 1.3, 1.0, 1.3))


def run_single_job(job):
    tag, elab, b_fm, nevents, m_over, eos_cli, save_cells, seed, runs_dir = job
    runs_dir.mkdir(parents=True, exist_ok=True)
    fl_csv = runs_dir / f"{tag}.csv"
    cells_csv = runs_dir / f"{tag}.cells.csv"
    t_file = runs_dir / f"{tag}.time"
    yld_csv = Path(str(fl_csv) + ".yields.csv")
    if yld_csv.exists() and (not save_cells or cells_csv.exists()):
        dt_prev = float(t_file.read_text().strip()) if t_file.exists() else 0.0
        return tag, elab, dt_prev, "cached", fl_csv

    is_cascade = eos_cli in ("casc", "cascade", "none")
    eos_arg = "none" if is_cascade else eos_cli
    med_ec = "off" if is_cascade else "on"
    coul_cli = "off" if is_cascade else "on"
    lorentz_cli = "off" if is_cascade else "on"

    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    cf_mode_cli = "integrate-outward" if elab <= 250 else "signed"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", cf_mode_cli,
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b_fm:.4f}",
        "--nevents", str(nevents), "--box", "68.0", "--grid", "56",
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
        "--eos", eos_arg, "--in-medium-ec", med_ec, "--in-medium-xs", med_ec,
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "on", "--lorentz-qmd", lorentz_cli, "--coulomb", coul_cli,
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", str(m_over), "--anisotropy", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0", "--forbid-alpha-cond", "on",
        "--freezeout-every", "2",
        "--seed", str(seed), "--flow-csv", str(fl_csv),
    ]
    if save_cells:
        cmd += ["--freezeout-cells-csv", str(cells_csv)]

    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt_s = time.time() - t0
    t_file.write_text(f"{dt_s:.2f}\n")
    cons_lns = [ln.strip() for ln in res.stdout.splitlines() if ("Cooper-Frye 4D" in ln or "CF 5D Conserv." in ln or "Conservation   :" in ln)]
    (runs_dir / f"{tag}.conserv.txt").write_text("\n".join(cons_lns) + "\n")
    return tag, elab, dt_s, (" | ".join(cons_lns[-2:]) if cons_lns else "done"), fl_csv


def pool_mean_err(vals_errs_cnts):
    n_tot = sum(n for _, _, n in vals_errs_cnts)
    if n_tot <= 0.0:
        return 0.0, 0.0, 0.0
    mean = sum(n * v for v, _, n in vals_errs_cnts) / n_tot
    if n_tot <= 1.0:
        return mean, 0.0, n_tot
    sum_sq = sum(n * (n * e * e + v * v) for v, e, n in vals_errs_cnts)
    var_mean = max(0.0, sum_sq / n_tot - mean * mean) / n_tot
    return mean, math.sqrt(var_mean), n_tot


def merge_ensemble(csv_paths, dst_csv: Path):
    rap_tables = [list(csv.DictReader(open(p))) for p in csv_paths]
    ut0_tables = [list(csv.DictReader(open(str(p) + ".ut0.csv"))) for p in csv_paths]
    yld_tables = [list(csv.DictReader(open(str(p) + ".yields.csv"))) for p in csv_paths]
    m_runs = len(csv_paths)

    with open(dst_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["species", "bin", "y", "y0", "dN_dy", "dN_dy0", "dN_dy0_err",
                    "v1", "v1_err", "v2", "v2_err", "n_stat",
                    "v1_ut08", "v1_ut08_err", "v2_ut08", "v2_ut08_err", "n_ut08",
                    "v1_ut04", "v1_ut04_err", "v2_ut04", "v2_ut04_err", "n_ut04"])
        for row_idx in range(len(rap_tables[0])):
            r0 = rap_tables[0][row_idx]
            dndy0s = [float(t[row_idx]["dN_dy0"]) for t in rap_tables]
            dndy_m = sum(float(t[row_idx]["dN_dy"]) for t in rap_tables) / m_runs
            dndy0_m = sum(dndy0s) / m_runs
            dndy0_e = math.sqrt(sum((x - dndy0_m) ** 2 for x in dndy0s) / (m_runs * max(1, m_runs - 1))) if m_runs > 1 else 0.0
            v1_m, v1_e, n_st = pool_mean_err(
                [(float(t[row_idx]["v1"]), float(t[row_idx]["v1_err"]), float(t[row_idx]["n_stat"])) for t in rap_tables])
            v2_m, v2_e, _ = pool_mean_err(
                [(float(t[row_idx]["v2"]), float(t[row_idx]["v2_err"]), float(t[row_idx]["n_stat"])) for t in rap_tables])
            u8_v1_m, u8_v1_e, n_u8 = pool_mean_err(
                [(float(t[row_idx]["v1_ut08"]), float(t[row_idx]["v1_ut08_err"]), float(t[row_idx]["n_ut08"])) for t in rap_tables])
            u8_v2_m, u8_v2_e, _ = pool_mean_err(
                [(float(t[row_idx]["v2_ut08"]), float(t[row_idx]["v2_ut08_err"]), float(t[row_idx]["n_ut08"])) for t in rap_tables])
            u4_v1_m, u4_v1_e, n_u4 = pool_mean_err(
                [(float(t[row_idx]["v1_ut04"]), float(t[row_idx]["v1_ut04_err"]), float(t[row_idx]["n_ut04"])) for t in rap_tables])
            u4_v2_m, u4_v2_e, _ = pool_mean_err(
                [(float(t[row_idx]["v2_ut04"]), float(t[row_idx]["v2_ut04_err"]), float(t[row_idx]["n_ut04"])) for t in rap_tables])
            w.writerow([r0["species"], r0["bin"], r0["y"], r0["y0"],
                        f"{dndy_m:.6f}", f"{dndy0_m:.6f}", f"{dndy0_e:.6f}",
                        f"{v1_m:.6f}", f"{v1_e:.6f}", f"{v2_m:.6f}", f"{v2_e:.6f}", f"{n_st:.0f}",
                        f"{u8_v1_m:.6f}", f"{u8_v1_e:.6f}", f"{u8_v2_m:.6f}", f"{u8_v2_e:.6f}", f"{n_u8:.0f}",
                        f"{u4_v1_m:.6f}", f"{u4_v1_e:.6f}", f"{u4_v2_m:.6f}", f"{u4_v2_e:.6f}", f"{n_u4:.0f}"])

    with open(str(dst_csv) + ".ut0.csv", "w", newline="") as f:
        w = csv.writer(f)
        has_v1 = "v1" in ut0_tables[0][0]
        w.writerow(["species", "bin", "ut0", "v1", "v1_err", "n_v1", "v2", "v2_err", "n_stat"])
        for row_idx in range(len(ut0_tables[0])):
            r0 = ut0_tables[0][row_idx]
            if has_v1:
                m1, e1, nu1 = pool_mean_err(
                    [(float(t[row_idx]["v1"]), float(t[row_idx]["v1_err"]), float(t[row_idx]["n_v1"])) for t in ut0_tables])
            else:
                m1, e1, nu1 = 0.0, 0.0, 0.0
            mv, ev, nu = pool_mean_err(
                [(float(t[row_idx]["v2"]), float(t[row_idx]["v2_err"]), float(t[row_idx]["n_stat"])) for t in ut0_tables])
            w.writerow([r0["species"], r0["bin"], r0["ut0"],
                        f"{m1:.6f}", f"{e1:.6f}", f"{nu1:.0f}",
                        f"{mv:.6f}", f"{ev:.6f}", f"{nu:.0f}"])

    with open(str(dst_csv) + ".yields.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["species", "yield_per_event", "yield_err"])
        for s_idx in range(len(yld_tables[0])):
            sp = yld_tables[0][s_idx]["species"]
            ys = [float(t[s_idx]["yield_per_event"]) for t in yld_tables]
            ym = sum(ys) / m_runs
            ye = math.sqrt(sum((y - ym) ** 2 for y in ys) / (m_runs * max(1, m_runs - 1))) if m_runs > 1 else 0.0
            w.writerow([sp, f"{ym:.6f}", f"{ye:.6f}"])


def load_yields(p: Path):
    return {r["species"]: (float(r["yield_per_event"]), float(r.get("yield_err", 0.0)))
            for r in csv.DictReader(open(str(p) + ".yields.csv"))}


def load_rap(p: Path, sp: str, ut_cut: float):
    rs = [r for r in csv.DictReader(open(p)) if r["species"] == sp]
    col_v1 = "v1_ut08" if ut_cut > 0.6 else "v1_ut04"
    col_e1 = f"{col_v1}_err"
    col_n1 = "n_ut08" if ut_cut > 0.6 else "n_ut04"
    return (np.array([float(r["y0"]) for r in rs]),
            np.array([float(r["dN_dy0"]) for r in rs]),
            np.array([float(r.get("dN_dy0_err", 0.0)) for r in rs]),
            np.array([float(r[col_v1]) for r in rs]),
            np.array([float(r[col_e1]) for r in rs]),
            np.array([float(r[col_n1]) for r in rs]))


def load_rap_v2(p: Path, sp: str, ut_cut: float):
    rs = [r for r in csv.DictReader(open(p)) if r["species"] == sp]
    col_v2 = "v2_ut08" if ut_cut > 0.6 else "v2_ut04"
    col_e2 = f"{col_v2}_err"
    col_n2 = "n_ut08" if ut_cut > 0.6 else "n_ut04"
    return (np.array([float(r["y0"]) for r in rs]),
            np.array([float(r[col_v2]) for r in rs]),
            np.array([float(r[col_e2]) for r in rs]),
            np.array([float(r[col_n2]) for r in rs]))


def load_ut0(p: Path, sp: str):
    rs = [r for r in csv.DictReader(open(str(p) + ".ut0.csv")) if r["species"] == sp]
    return (np.array([float(r["ut0"]) for r in rs]),
            np.array([float(r["v2"]) for r in rs]),
            np.array([float(r["v2_err"]) for r in rs]),
            np.array([float(r["n_stat"]) for r in rs]))


def load_ut0_v1(p: Path, sp: str):
    rs = [r for r in csv.DictReader(open(str(p) + ".ut0.csv")) if r["species"] == sp]
    return (np.array([float(r["ut0"]) for r in rs]),
            np.array([float(r.get("v1", 0.0)) for r in rs]),
            np.array([float(r.get("v1_err", 0.0)) for r in rs]),
            np.array([float(r.get("n_v1", 0.0)) for r in rs]))


def load_T_hist(paths):
    ts, ws = [], []
    for p in paths:
        if not p.exists():
            continue
        for r in csv.DictReader(open(p)):
            ts.append(float(r["T_mev"]))
            if "baryons_converted" in r:
                ws.append(float(r["baryons_converted"]))
            else:
                nb_el = float(r["nB_fm3"]) if int(r["is_cap"]) else N_FR
                ws.append(max(0.0, nb_el * float(r["dSigma0_star"])))
    return np.array(ts), np.array(ws)


def weighted_quantiles(values, weights, qs):
    if len(values) == 0 or np.sum(weights) <= 0:
        return [0.0 for _ in qs]
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cdf = np.cumsum(w) / np.sum(w)
    return [float(np.interp(q, cdf, v)) for q in qs]


def fit_midrapidity_slope(y0, v1, mask):
    ym, vm = y0[mask], v1[mask]
    sel = np.abs(ym) <= 0.45
    if np.count_nonzero(sel) < 3:
        return float("nan")
    c = np.polyfit(ym[sel], vm[sel], 1)
    return float(c[0])


def interp_v2_at_ut0(ut0, v2, mask, target=0.5):
    um, vm = ut0[mask], v2[mask]
    if len(um) < 2 or target < um[0] or target > um[-1]:
        return float("nan")
    return float(np.interp(target, um, vm))


def style_legend_handles(present_keys, include_fopi: bool = False):
    hs = []
    spec = [
        ("sm",      "-",          2.1, "SM ($K_0=215$, MD)"),
        ("hm",      "--",         1.7, "HM ($K_0=380$, MD)"),
        ("sm_nomd", "-.",         1.7, "Soft ($K_0=200$, no-MD)"),
        ("hm_nomd", LS_HARD_NOMD, 1.7, "Hard ($K_0=380$, no-MD)"),
        ("casc",    ":",          1.9, "Cascade ($U=0$)"),
    ]
    for k, ls, lw, lbl in spec:
        if k in present_keys:
            hs.append(Line2D([0], [0], color="#333", linestyle=ls, lw=lw, label=lbl))
    if include_fopi:
        hs.append(Line2D([0], [0], color="#333", marker="o", ls="none", ms=4.8, mfc="none", mew=1.3, label="FOPI Exp."))
    return hs


def plot_energy_comparison(elab: int, pack_by_model: dict, fopi_e: dict,
                           nevents: int, m_over: int, n_c1: int, n_c2: int, out_png: Path):
    model_defs = [
        ("sm",      "SM ($K_0=215$, MD)",      "#c0392b", "-",          2.1),
        ("hm",      "HM ($K_0=380$, MD)",      "#1f618d", "--",         1.7),
        ("sm_nomd", "Soft ($K_0=200$, no-MD)", "#d35400", "-.",         1.75),
        ("hm_nomd", "Hard ($K_0=380$, no-MD)", "#8e44ad", LS_HARD_NOMD, 1.75),
        ("casc",    "Cascade ($U=0$)",         "#16a085", ":",          1.9),
    ]
    models = [(k, lbl, col, ls, lw, pack_by_model[k])
              for k, lbl, col, ls, lw in model_defs if pack_by_model.get(k) is not None]
    present_keys = {m[0] for m in models}
    primary = models[0][5]

    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.1, "axes.labelsize": 9.3,
        "legend.fontsize": 6.8, "figure.facecolor": "white"
    })
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.6), dpi=185)
    ut_cut = float(fopi_e["v1_ut0_cut"])
    e_str = f"{elab}\\;A\\;\\mathrm{{MeV}}" if elab < 1000 else f"{elab / 1000.0:.2f}\\;A\\;\\mathrm{{GeV}}"
    hdr_parts = [m[1] for m in models]
    over_tag = f"QMD + 4D Cooper-Frye (${m_over}\\times$)" if m_over > 1 else "QMD + 4D Cooper-Frye"
    b_tag = ", $b = b_{\\mathrm{eff}}$" if (n_c1 == 1 and n_c2 == 1) else ""
    fig.suptitle(
        f"FOPI Au+Au @ ${e_str}$: {' vs. '.join(hdr_parts)} "
        f"({over_tag}, FP32, $M_{{\\mathrm{{ev}}}}={nevents:,}${b_tag})",
        fontsize=10.3, fontweight="bold", y=0.98
    )

    # (a) Baryon-flux-weighted 4D Cooper-Frye temperature distribution P(T_fr) at n_fr = rho0 / 8
    ax = axes[0, 0]
    t_mean_ret = 0.0
    t_hists = []
    p99 = 35.0
    for key, lbl, col, ls, lw, pk in models:
        tc, wc = load_T_hist(pk["cells"]["c1"])
        t_hists.append((key, lbl, col, ls, tc, wc))
        if len(tc) > 0:
            p99 = max(p99, float(np.percentile(tc, 99.5)))
    t_hi = max(26.0, min(88.0, p99 * 1.16))
    bins = np.linspace(1.0, t_hi, 44)
    for key, lbl, col, ls, tc, wc in t_hists:
        if len(tc) == 0 or np.sum(wc) <= 0:
            continue
        tm = float(np.average(tc, weights=wc))
        if t_mean_ret == 0.0 or key == "sm":
            t_mean_ret = tm
        q16, q84 = weighted_quantiles(tc, wc, [0.16, 0.84])
        if key == "sm":
            ax.hist(tc, bins=bins, weights=wc, density=True, color=col, alpha=0.45,
                    label=f"{lbl}: $\\langle T_{{\\mathrm{{fr}}}}\\rangle={tm:.1f}$ MeV ($[{q16:.1f},{q84:.1f}]$)")
            ax.axvline(tm, color="#922b21", ls="--", lw=1.8)
        else:
            ax.hist(tc, bins=bins, weights=wc, density=True, histtype="step", color=col, lw=1.9, linestyle=ls,
                    label=f"{lbl}: $\\langle T_{{\\mathrm{{fr}}}}\\rangle={tm:.1f}$ MeV ($[{q16:.1f},{q84:.1f}]$)")
            ax.axvline(tm, color=col, linestyle=ls, lw=1.5)
    ax.set_xlabel("Hypersurface Temperature $T_{\\mathrm{fr}}$ [MeV]")
    ax.set_ylabel("Baryon-Flux-Weighted Probability Density")
    ax.set_title("(a) 3+1D Cooper-Frye $P(T_{\\mathrm{fr}})$ at $n_{\\mathrm{fr}} = \\rho_0 / 8$")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.4)

    # (b) Central (b0 < 0.15) log-scale multiplicities across A = 1..6 (+ pions) vs FOPI
    ax = axes[0, 1]
    y_prim = load_yields(primary["c1"])
    show_pions = (elab >= 250) or (y_prim.get("pi-", (0.0, 0.0))[0] > 1.0e-3)
    if show_pions:
        sps = ["p", "d", "t", "3He", "4He", "6He", "6Li", "pi-", "pi0", "pi+"]
        lbls = ["$p$", "$d$", "$t$", "$^3\\mathrm{He}$", "$^4\\mathrm{He}$",
                "$^6\\mathrm{He}$", "$^6\\mathrm{Li}$", "$\\pi^-$", "$\\pi^0$", "$\\pi^+$"]
    else:
        sps = ["p", "d", "t", "3He", "4He", "6He", "6Li"]
        lbls = ["$p$", "$d$", "$t$", "$^3\\mathrm{He}$", "$^4\\mathrm{He}$",
                "$^6\\mathrm{He}$", "$^6\\mathrm{Li}$"]
    xp = np.arange(len(sps))
    n_m = len(models)
    wb = min(0.50, 0.78 / max(1, n_m))
    for m_idx, (key, lbl, col, _, _, pk) in enumerate(models):
        ym = load_yields(pk["c1"])
        off = (m_idx - 0.5 * (n_m - 1)) * wb
        ax.bar(xp + off, [max(1e-4, ym.get(s, (0.0, 0.0))[0]) for s in sps],
               yerr=[ym.get(s, (0.0, 0.0))[1] for s in sps], width=wb,
               color=col, alpha=0.88, capsize=1.8, label=lbl)
    exp_ylds = fopi_e["central_yields_b0_lt_015"]
    exp_idx = [i for i, s in enumerate(sps) if s in exp_ylds]
    if exp_idx:
        ax.errorbar(xp[exp_idx], [exp_ylds[sps[i]]["val"] for i in exp_idx],
                    yerr=[exp_ylds[sps[i]]["err"] for i in exp_idx],
                    fmt="ko", ms=5.6, capsize=2.8, lw=1.5, zorder=8,
                    label="FOPI Exp. ($b_0 < 0.15$)")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-3, 260.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Central Multiplicity / Event (Log Scale)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=6.4)
    ax.set_title("(b) Central Yields ($A = 1 \\dots 6$ & Pions, Log Scale)")

    # (c) Linear-scale central yield comparison on measured FOPI species
    ax = axes[0, 2]
    f_sps = [s for s in ["p", "d", "t", "3He", "4He", "pi-", "pi+"] if s in exp_ylds]
    lbl_map = {"p": "$p$", "d": "$d$", "t": "$t$", "3He": "$^3\\mathrm{He}$",
               "4He": "$^4\\mathrm{He}$", "pi-": "$\\pi^-$", "pi+": "$\\pi^+$"}
    f_lbls = [lbl_map[s] for s in f_sps]
    xpf = np.arange(len(f_sps))
    n_bars = 1 + n_m
    wf = 0.80 / n_bars
    ax.bar(xpf + (0 - 0.5 * (n_bars - 1)) * wf, [exp_ylds[s]["val"] for s in f_sps],
           yerr=[exp_ylds[s]["err"] for s in f_sps], width=wf, color="#2c3e50", capsize=2.2,
           label="FOPI Exp. ($b_0 < 0.15$)")
    for m_idx, (key, lbl, col, _, _, pk) in enumerate(models):
        ym = load_yields(pk["c1"])
        off = ((m_idx + 1) - 0.5 * (n_bars - 1)) * wf
        ax.bar(xpf + off, [ym[s][0] for s in f_sps],
               yerr=[ym[s][1] for s in f_sps], width=wf, color=col, capsize=2.2, label=lbl)
    ax.set_xticks(xpf)
    ax.set_xticklabels(f_lbls)
    ax.set_ylabel("Central Multiplicity / Event (Linear Scale)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("(c) Linear Central Multiplicity vs. FOPI")

    # (d) Semi-central (0.25 < b0 < 0.45) Rapidity Spectra dN/dy0
    ax = axes[1, 0]
    spec_curves = [
        ("p",   "#2c3e50", 0.40, "$p \\times 0.4$"),
        ("d",   "#1f77b4", 1.00, "$d$"),
        ("t",   "#27ae60", 1.00, "$t$"),
        ("4He", "#8e44ad", 1.50, "$^4\\mathrm{He} \\times 1.5$"),
        ("6Li", "#c0392b", 25.0, "$^6\\mathrm{Li} \\times 25$"),
    ]
    if elab >= 400:
        spec_curves += [
            ("pi-", "#e67e22", 1.00, "$\\pi^-$"),
            ("pi+", "#d35400", 1.00, "$\\pi^+$"),
        ]
    sp_handles = []
    for sp, col, mult, lbl in spec_curves:
        sp_handles.append(Line2D([0], [0], color=col, lw=2.1, label=lbl))
        for key, _, _, ls, lw, pk in models:
            ys, ds, es, _, _, _ = load_rap(pk["c2"], sp, ut_cut)
            ax.plot(ys, ds * mult, linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
            if key == models[0][0]:
                ax.fill_between(ys, (ds - es) * mult, (ds + es) * mult, color=col, alpha=0.11)
    ax.set_xlim(-1.38, 1.38)
    ax.set_xlabel("Normalized CM Rapidity $y_0 = y / y_{\\mathrm{proj}}$")
    ax.set_ylabel("$dN / dy_0$ ($0.25 < b_0 < 0.45$)")
    ax.grid(alpha=0.25)
    ax.legend(handles=sp_handles + style_legend_handles(present_keys, False),
              loc="upper right", ncol=2, fontsize=5.8)
    ax.set_title("(d) Semi-Central $dN/dy_0$ Across QMD Models")

    # (e) Directed Flow v1(y0) vs FOPI
    ax = axes[1, 1]
    v1_exp = fopi_e["v1_y0"]
    v1_handles = []
    for sp, col, mk, lbl in [("p",   "#2c3e50", "o", "$p$"),
                             ("d",   "#1f77b4", "s", "$d$"),
                             ("A3",  "#d62728", "^", "$A=3$"),
                             ("4He", "#8e44ad", "D", "$^4\\mathrm{He}$")]:
        v1_handles.append(Line2D([0], [0], color=col, marker=mk, mfc="none", mew=1.3, ms=4.8, lw=2.0, label=lbl))
        for key, _, _, ls, lw, pk in models:
            ys, _, _, v1s, e1s, ns = load_rap(pk["c2"], sp, ut_cut)
            sel = (np.abs(ys) <= 1.08) & (ns >= 15)
            if np.count_nonzero(sel) >= 2:
                ax.plot(ys[sel], v1s[sel], linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
                if key == models[0][0]:
                    ax.fill_between(ys[sel], v1s[sel] - e1s[sel], v1s[sel] + e1s[sel], color=col, alpha=0.11)
        if sp in v1_exp:
            ep = v1_exp[sp]
            stride = 2 if len(ep) > 14 else 1
            ax.errorbar([p["y0"] for p in ep[::stride]], [p["v1"] for p in ep[::stride]],
                        yerr=[p["err"] for p in ep[::stride]], fmt=mk, color=col, ms=4.7,
                        mfc="none", mew=1.3, capsize=2)
    ax.axhline(0, color="#777", ls=":", lw=0.9)
    ax.axvline(0, color="#777", ls=":", lw=0.9)
    vmax = 0.58 if elab <= 150 else (0.76 if elab <= 400 else 0.88)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-vmax, vmax)
    ax.set_xlabel(f"Normalized CM Rapidity $y_0$ ($u_{{t0}} > {ut_cut:.1f}$)")
    ax.set_ylabel("Directed Flow $v_1(y_0)$")
    ax.grid(alpha=0.25)
    ax.legend(handles=v1_handles + style_legend_handles(present_keys, True),
              loc="upper left", ncol=2, fontsize=5.9)
    ax.set_title(f"(e) Directed Flow $v_1(y_0)$ ($u_{{t0}} > {ut_cut:.1f}$) vs. FOPI")

    # (f) Elliptic Squeeze-Out v2(u_t0) (|y0| < 0.4, u_t0 < 1) vs FOPI
    ax = axes[1, 2]
    v2_exp = fopi_e["v2_ut0_y0_lt_04"]
    u_min = 0.0
    u_max = 1.0
    min_plotted_v2 = -0.10
    max_plotted_v2 = 0.04
    v2_handles = []
    for sp, col, mk, lbl in [("p",   "#2c3e50", "o", "$p$"),
                             ("d",   "#1f77b4", "s", "$d$"),
                             ("t",   "#d62728", "^", "$t$"),
                             ("4He", "#8e44ad", "D", "$^4\\mathrm{He}$")]:
        v2_handles.append(Line2D([0], [0], color=col, marker=mk, mfc="none", mew=1.3, ms=4.8, lw=2.0, label=lbl))
        for key, _, _, ls, lw, pk in models:
            us, v2s, e2s, nsu = load_ut0(pk["c2"], sp)
            sel = (us >= u_min) & (us < u_max) & (nsu >= 50) & (e2s <= 0.045)
            if np.count_nonzero(sel) >= 2:
                ax.plot(us[sel], v2s[sel], linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
                if key == models[0][0]:
                    ax.fill_between(us[sel], v2s[sel] - e2s[sel], v2s[sel] + e2s[sel], color=col, alpha=0.11)
                min_plotted_v2 = min(min_plotted_v2, float(np.min(v2s[sel] - e2s[sel])))
                max_plotted_v2 = max(max_plotted_v2, float(np.max(v2s[sel] + e2s[sel])))
        if sp in v2_exp:
            eu = [p for p in v2_exp[sp] if p["ut0"] < 1.0]
            if eu:
                ax.errorbar([p["ut0"] for p in eu], [p["v2"] for p in eu],
                            yerr=[p["err"] for p in eu], fmt=mk, color=col, ms=4.7,
                            mfc="none", mew=1.3, capsize=2)
                min_plotted_v2 = min(min_plotted_v2, min(p["v2"] - p["err"] for p in eu))
                max_plotted_v2 = max(max_plotted_v2, max(p["v2"] + p["err"] for p in eu))
    ax.axhline(0, color="#777", ls=":", lw=0.9)
    ax.set_xlim(0.0, 1.02)
    y2_lo = max(-0.28, min_plotted_v2 - 0.015)
    y2_hi = min(0.12, max_plotted_v2 + 0.015)
    ax.set_ylim(y2_lo, y2_hi)
    ax.set_xlabel("Scaled Transverse 4-Velocity $u_{t0} < 1$ ($|y_0| < 0.4$)")
    ax.set_ylabel("Elliptic Flow / Squeeze-Out $v_2(u_{t0})$")
    ax.grid(alpha=0.25)
    ax.legend(handles=v2_handles + style_legend_handles(present_keys, True),
              loc="lower left", ncol=2, fontsize=5.8)
    ax.set_title("(f) Elliptic Flow $v_2(u_{t0} < 1)$ ($|y_0| < 0.4$) vs. FOPI")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=185)
    plt.close(fig)
    return t_mean_ret


def plot_excitation_summary(energies, maps_by_model: dict, fopi_data, nevents, m_over, out_png: Path):
    model_defs = [
        ("sm",      "SM ($K_0=215$, MD)",      "-",          2.1),
        ("hm",      "HM ($K_0=380$, MD)",      "--",         1.7),
        ("sm_nomd", "Soft ($K_0=200$, no-MD)", "-.",         1.75),
        ("hm_nomd", "Hard ($K_0=380$, no-MD)", LS_HARD_NOMD, 1.75),
        ("casc",    "Cascade ($U=0$)",         ":",          1.9),
    ]
    models = []
    for k, lbl, ls, lw in model_defs:
        mm = maps_by_model.get(k)
        if mm and all(e in mm for e in energies):
            models.append((k, lbl, ls, lw, mm, {e: load_yields(mm[e]["c1"]) for e in energies}))
    present_keys = {m[0] for m in models}

    plt.rcParams.update({
        "font.size": 9.3, "axes.titlesize": 10.2, "axes.labelsize": 9.3,
        "legend.fontsize": 6.7, "figure.facecolor": "white"
    })
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.7), dpi=185)
    hdr = " vs. ".join(m[1] for m in models)
    over_tag = f"QMD + 4D Cooper-Frye (${m_over}\\times$)" if m_over > 1 else "QMD + 4D Cooper-Frye"
    fig.suptitle(
        f"FOPI Au+Au ($0.09 - 1.50\\;A\\;\\mathrm{{GeV}}$): {hdr} "
        f"({over_tag}, FP32, $M_{{\\mathrm{{ev}}}}={nevents:,}$)",
        fontsize=9.8, fontweight="bold", y=0.98
    )
    e_agev = np.array([e / 1000.0 for e in energies])

    # (a) Central baryon & light-cluster yields vs E_lab
    ax = axes[0, 0]
    a_handles = []
    for sp, col, mk, lbl in [("p",   "#2c3e50", "o", "$p$"),
                             ("d",   "#1f77b4", "s", "$d$"),
                             ("t",   "#27ae60", "^", "$t$"),
                             ("3He", "#e67e22", "v", "$^3\\mathrm{He}$"),
                             ("4He", "#8e44ad", "D", "$^4\\mathrm{He}$")]:
        a_handles.append(Line2D([0], [0], color=col, marker=mk, mfc="none", mew=1.35, ms=5.0, lw=2.0, label=lbl))
        for key, _, ls, lw, _, ymap in models:
            ym = np.array([ymap[e][sp][0] for e in energies])
            ye = np.array([ymap[e][sp][1] for e in energies])
            ax.plot(e_agev, ym, linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
            if key == models[0][0]:
                ax.fill_between(e_agev, np.maximum(1e-3, ym - ye), ym + ye, color=col, alpha=0.12)
        ex_x, ex_y, ex_e = [], [], []
        for e in energies:
            cy = fopi_data[str(e)]["central_yields_b0_lt_015"]
            if sp in cy:
                ex_x.append(e / 1000.0)
                ex_y.append(cy[sp]["val"])
                ex_e.append(cy[sp]["err"])
        if ex_x:
            ax.errorbar(ex_x, ex_y, yerr=ex_e, fmt=mk, color=col, ms=5.2,
                        mfc="none", mew=1.35, capsize=2.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_ylim(0.4, 210.0)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Central Multiplicity / Event ($b_0 < 0.15$)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(handles=a_handles + style_legend_handles(present_keys, True),
              loc="lower left", ncol=2, fontsize=5.8)
    ax.set_title("(a) Light-Cluster Excitation Functions ($A = 1 \\dots 4$)")

    # (b) Rare A=6 isotopes & charged pions vs E_lab
    ax = axes[0, 1]
    b_handles = []
    for sp, col, mk, lbl in [("pi-", "#c0392b", "o", "$\\pi^-$"),
                             ("pi+", "#1f618d", "s", "$\\pi^+$"),
                             ("6He", "#16a085", "^", "$^6\\mathrm{He}$"),
                             ("6Li", "#8e44ad", "D", "$^6\\mathrm{Li}$")]:
        b_handles.append(Line2D([0], [0], color=col, marker=mk if sp.startswith("pi") else "None",
                                mfc="none", mew=1.35, ms=5.0, lw=2.0, label=lbl))
        for key, _, ls, lw, _, ymap in models:
            ym = np.array([max(1e-4, ymap[e][sp][0]) for e in energies])
            ye = np.array([ymap[e][sp][1] for e in energies])
            sel = ym > 2.0e-4
            if np.count_nonzero(sel) >= 2:
                ax.plot(e_agev[sel], ym[sel], linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
                if key == models[0][0]:
                    ax.fill_between(e_agev[sel], np.maximum(1e-4, ym[sel] - ye[sel]), ym[sel] + ye[sel], color=col, alpha=0.12)
        ex_x, ex_y, ex_e = [], [], []
        for e in energies:
            cy = fopi_data[str(e)]["central_yields_b0_lt_015"]
            if sp in cy:
                ex_x.append(e / 1000.0)
                ex_y.append(cy[sp]["val"])
                ex_e.append(cy[sp]["err"])
        if ex_x:
            ax.errorbar(ex_x, ex_y, yerr=ex_e, fmt=mk, color=col, ms=5.4,
                        mfc="none", mew=1.35, capsize=2.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_ylim(1.5e-3, 55.0)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Central Multiplicity / Event ($b_0 < 0.15$)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(handles=b_handles + style_legend_handles(present_keys, True),
              loc="upper left", ncol=2, fontsize=5.8)
    ax.set_title("(b) Pion ($\\pi^\\pm$) & Heavy $A=6$ ($^6\\mathrm{He}, ^6\\mathrm{Li}$) Yields")

    # (c) Isobaric t / 3He and Pion pi- / pi+ Yield Ratios vs FOPI
    ax = axes[0, 2]
    for key, mlbl, ls, lw, _, ymap in models:
        r_t3 = [ymap[e]["t"][0] / max(1e-6, ymap[e]["3He"][0]) for e in energies]
        ax.plot(e_agev, r_t3, linestyle=ls, marker="s", color="#27ae60", lw=lw, ms=4.0,
                label=f"$t / {{}}^3\\mathrm{{He}}$ {mlbl}")
    ex_e_t3, ex_r_t3, ex_er_t3 = [], [], []
    for e in energies:
        cy = fopi_data[str(e)]["central_yields_b0_lt_015"]
        if "t" in cy and "3He" in cy:
            v_t, e_t = cy["t"]["val"], cy["t"]["err"]
            v_h, e_h = cy["3He"]["val"], cy["3He"]["err"]
            r = v_t / v_h
            ex_e_t3.append(e / 1000.0)
            ex_r_t3.append(r)
            ex_er_t3.append(r * math.hypot(e_t / v_t, e_h / v_h))
    if ex_e_t3:
        ax.errorbar(ex_e_t3, ex_r_t3, yerr=ex_er_t3, fmt="s", color="#27ae60", ms=5.8,
                    mfc="none", mew=1.4, capsize=2.4, label="$t / {}^3\\mathrm{He}$ FOPI")

    for key, mlbl, ls, lw, _, ymap in models:
        e_pi = [e for e in energies if e >= 400 and ymap[e]["pi+"][0] > 0.05]
        if e_pi:
            ax.plot([e / 1000.0 for e in e_pi],
                    [ymap[e]["pi-"][0] / ymap[e]["pi+"][0] for e in e_pi],
                    linestyle=ls, marker="o", color="#c0392b", lw=lw, ms=4.0,
                    label=f"$\\pi^- / \\pi^+$ {mlbl}")
    ex_e_pi, ex_r_pi, ex_er_pi = [], [], []
    for e in energies:
        cy = fopi_data[str(e)]["central_yields_b0_lt_015"]
        if "pi-" in cy and "pi+" in cy:
            vm, em = cy["pi-"]["val"], cy["pi-"]["err"]
            vp, ep = cy["pi+"]["val"], cy["pi+"]["err"]
            r = vm / vp
            ex_e_pi.append(e / 1000.0)
            ex_r_pi.append(r)
            ex_er_pi.append(r * math.hypot(em / vm, ep / vp))
    if ex_e_pi:
        ax.errorbar(ex_e_pi, ex_r_pi, yerr=ex_er_pi, fmt="o", color="#c0392b", ms=5.8,
                    mfc="none", mew=1.4, capsize=2.4, label="$\\pi^- / \\pi^+$ FOPI")
    ax.axhline(118.0 / 79.0, color="#7f8c8d", ls=":", lw=1.3, label="$N/Z = 1.49$ (Au)")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_ylim(0.8, 3.6)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Central Isobaric Yield Ratio")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", ncol=2, fontsize=5.3)
    ax.set_title("(c) Isobaric Ratios $t / {}^3\\mathrm{He}$ & $\\pi^- / \\pi^+$ vs. FOPI")

    # (d) Freeze-out temperature <T_fr>(E_lab) on the n_fr = rho0 / 8 3+1D Cooper-Frye hypersurface
    ax = axes[1, 0]
    t_cols = {
        "sm":      ("#c0392b", "o", "-"),
        "hm":      ("#1f618d", "s", "--"),
        "sm_nomd": ("#d35400", "v", "-."),
        "hm_nomd": ("#8e44ad", "D", LS_HARD_NOMD),
        "casc":    ("#16a085", "^", ":"),
    }
    for key, mlbl, _, lw, mmap, _ in models:
        col, mk, ls = t_cols[key]
        t_c1, q16_l, q84_l = [], [], []
        for e in energies:
            tc1, wc1 = load_T_hist(mmap[e]["cells"]["c1"])
            t_c1.append(float(np.average(tc1, weights=wc1)) if len(tc1) > 0 and np.sum(wc1) > 0 else 0.0)
            q16, q84 = weighted_quantiles(tc1, wc1, [0.16, 0.84])
            q16_l.append(q16)
            q84_l.append(q84)
        ax.plot(e_agev, t_c1, linestyle=ls, marker=mk, color=col, lw=lw + 0.1, ms=4.8,
                label=f"Central {mlbl} $\\langle T_{{\\mathrm{{fr}}}}\\rangle$")
        if key == "sm":
            ax.fill_between(e_agev, q16_l, q84_l, color=col, alpha=0.14, label="Central SM 16-84% Spread")
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Cooper-Frye Temperature $T_{\\mathrm{fr}}$ [MeV]")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper left", fontsize=5.9)
    ax.set_title("(d) 3+1D Hypersurface $\\langle T_{\\mathrm{fr}}\\rangle(E_{\\mathrm{lab}})$ at $\\rho_0 / 8$")

    # (e) Midrapidity directed-flow slope dv1/dy0|_{y0=0} vs FOPI
    ax = axes[1, 1]
    e_handles = []
    for sp, col, mk, lbl in [("p",   "#2c3e50", "o", "$p$"),
                             ("d",   "#1f77b4", "s", "$d$"),
                             ("A3",  "#d62728", "^", "$A=3$"),
                             ("4He", "#8e44ad", "D", "$^4\\mathrm{He}$")]:
        e_handles.append(Line2D([0], [0], color=col, marker=mk, mfc="none", mew=1.4, ms=5.0, lw=2.0, label=lbl))
        for key, _, ls, lw, mmap, _ in models:
            sl_m = []
            for e in energies:
                ut_cut = float(fopi_data[str(e)]["v1_ut0_cut"])
                ys, _, _, v1s, _, ns = load_rap(mmap[e]["c2"], sp, ut_cut)
                sl_m.append(fit_midrapidity_slope(ys, v1s, ns >= 15))
            ax.plot(e_agev, sl_m, linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
        sl_exp, e_exp = [], []
        for e in energies:
            v1_e = fopi_data[str(e)]["v1_y0"]
            if sp in v1_e:
                ey = np.array([p["y0"] for p in v1_e[sp]])
                ev = np.array([p["v1"] for p in v1_e[sp]])
                s_val = fit_midrapidity_slope(ey, ev, np.ones_like(ey, dtype=bool))
                if not math.isnan(s_val):
                    e_exp.append(e / 1000.0)
                    sl_exp.append(s_val)
        if e_exp:
            ax.plot(e_ex_p := e_exp, sl_exp, mk, color=col, ms=5.6, mfc="none", mew=1.4)
    ax.axhline(0.0, color="#777", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_ylim(-0.06, 1.24)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Midrapidity Slope $dv_1 / dy_0|_{|y_0| \\leq 0.45}$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(handles=e_handles + style_legend_handles(present_keys, True),
              loc="lower right", ncol=3, fontsize=5.7)
    ax.set_title("(e) Directed-Flow Slope $dv_1/dy_0$ vs. FOPI")

    # (f) Midrapidity Elliptic Flow v2(u_t0 = 0.5, |y0| < 0.4) vs FOPI
    ax = axes[1, 2]
    f_handles = []
    for sp, col, mk, lbl in [("p", "#2c3e50", "o", "$p$"),
                             ("d", "#1f77b4", "s", "$d$"),
                             ("t", "#d62728", "^", "$t$")]:
        f_handles.append(Line2D([0], [0], color=col, marker=mk, mfc="none", mew=1.4, ms=5.0, lw=2.0, label=lbl))
        for key, _, ls, lw, mmap, _ in models:
            v2_m = []
            for e in energies:
                us, v2s, _, nsu = load_ut0(mmap[e]["c2"], sp)
                v2_m.append(interp_v2_at_ut0(us, v2s, nsu >= 35, target=0.5))
            ax.plot(e_agev, v2_m, linestyle=ls, color=col, lw=lw, alpha=(1.0 if key == "sm" else 0.88))
        v2_ex, e_ex = [], []
        for e in energies:
            v2_d = fopi_data[str(e)]["v2_ut0_y0_lt_04"]
            if sp in v2_d:
                eu = np.array([p["ut0"] for p in v2_d[sp]])
                ev = np.array([p["v2"] for p in v2_d[sp]])
                val = interp_v2_at_ut0(eu, ev, np.ones_like(eu, dtype=bool), target=0.5)
                if not math.isnan(val):
                    e_ex.append(e / 1000.0)
                    v2_ex.append(val)
        if e_ex:
            ax.plot(e_ex, v2_ex, mk, color=col, ms=5.6, mfc="none", mew=1.4)
    ax.axhline(0.0, color="#777", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 1.65)
    ax.set_xlabel("Beam Energy $E_{\\mathrm{lab}}$ [$A$ GeV]")
    ax.set_ylabel("Elliptic Flow $v_2(u_{t0} = 0.5,\\;|y_0| < 0.4)$")
    ax.grid(alpha=0.25, which="both")
    ax.legend(handles=f_handles + style_legend_handles(present_keys, True),
              loc="lower left", ncol=2, fontsize=5.7)
    ax.set_title("(f) Squeeze-Out $v_2(E_{\\mathrm{lab}})$ vs. FOPI")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=185)
    plt.close(fig)


def plot_species_energy_grids(energies, maps_by_model: dict, fopi_data: dict, fopi_250: dict,
                              nevents: int, m_over: int):
    """
    Generate 4 publication grid figures (rows = FOPI energies, columns = species):
      1. v1 vs y0       -> assets/fopi_qmd_grid_v1_vs_y0.png
      2. v2 vs y0       -> assets/fopi_qmd_grid_v2_vs_y0.png
      3. v1 vs ut0 (<1) -> assets/fopi_qmd_grid_v1_vs_ut0.png
      4. v2 vs ut0 (<1) -> assets/fopi_qmd_grid_v2_vs_ut0.png
    Overlays FOPI experimental points wherever available.
    """
    model_defs = [
        ("sm",      "SM ($K_0=215$, MD)",      "#c0392b", "-",          1.9),
        ("hm",      "HM ($K_0=380$, MD)",      "#1f618d", "--",         1.65),
        ("sm_nomd", "Soft ($K_0=200$, no-MD)", "#d35400", "-.",         1.65),
        ("hm_nomd", "Hard ($K_0=380$, no-MD)", "#8e44ad", LS_HARD_NOMD, 1.65),
        ("casc",    "Cascade ($U=0$)",         "#16a085", ":",          1.8),
    ]
    active_models = [(k, lbl, col, ls, lw) for k, lbl, col, ls, lw in model_defs if maps_by_model.get(k)]
    if not active_models or not energies:
        return

    species_cols = [
        ("p",   "$p$"),
        ("d",   "$d$"),
        ("t",   "$t$"),
        ("3He", "$^3\\mathrm{He}$"),
        ("A3",  "$A=3$ ($t+{}^3\\mathrm{He}$)"),
        ("4He", "$^4\\mathrm{He}$"),
    ]
    n_rows = len(energies)
    n_cols = len(species_cols)

    legend_handles = [
        Line2D([0], [0], color=col, linestyle=ls, lw=lw + 0.3, label=lbl)
        for _, lbl, col, ls, lw in active_models
    ] + [
        Line2D([0], [0], color="#111111", marker="o", ls="none", ms=4.8, mfc="none", mew=1.35, label="FOPI Exp.")
    ]

    grid_specs = [
        ("v1_y0",  ASSETS_DIR / "fopi_qmd_grid_v1_vs_y0.png",
         "Directed Flow $v_1(y_0)$ Across FOPI Energies & Species",
         "Normalized Rapidity $y_0 = y / y_{\\mathrm{proj}}$", "$v_1(y_0)$"),
        ("v2_y0",  ASSETS_DIR / "fopi_qmd_grid_v2_vs_y0.png",
         "Elliptic Flow $v_2(y_0)$ Across FOPI Energies & Species",
         "Normalized Rapidity $y_0 = y / y_{\\mathrm{proj}}$", "$v_2(y_0)$"),
        ("v1_ut0", ASSETS_DIR / "fopi_qmd_grid_v1_vs_ut0.png",
         "Directed Flow $v_1(u_{t0})$ ($u_{t0} < 1,\\;0.4 \\leq |y_0| < 0.8$) Across FOPI Energies & Species",
         "Scaled Transverse 4-Velocity $u_{t0}$ ($u_{t0} < 1$)", "$v_1(u_{t0})$"),
        ("v2_ut0", ASSETS_DIR / "fopi_qmd_grid_v2_vs_ut0.png",
         "Elliptic Squeeze-Out $v_2(u_{t0})$ ($u_{t0} < 1,\\;|y_0| < 0.4$) Across FOPI Energies & Species",
         "Scaled Transverse 4-Velocity $u_{t0}$ ($u_{t0} < 1$)", "$v_2(u_{t0})$"),
    ]

    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.8, "axes.labelsize": 8.6,
        "legend.fontsize": 8.8, "figure.facecolor": "white"
    })

    for mode, out_png, title_main, x_lbl, y_short in grid_specs:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(19.5, 2.05 * n_rows + 1.8),
                                 dpi=175, sharex="col", sharey="row", squeeze=False)
        fig.suptitle(
            f"FOPI Au+Au: {title_main} (Batched QMD + 4D Cooper-Frye ${m_over}\\times$, $M_{{\\mathrm{{ev}}}}={nevents:,}$)",
            fontsize=11.5, fontweight="bold", y=0.992
        )
        fig.legend(handles=legend_handles, loc="upper center", ncol=len(legend_handles),
                   bbox_to_anchor=(0.5, 0.977), frameon=True, fontsize=8.8)

        for r_idx, elab in enumerate(energies):
            fopi_e = fopi_data[str(elab)]
            ut_cut = float(fopi_e["v1_ut0_cut"])
            e_txt = f"{elab} A MeV" if elab < 1000 else f"{elab / 1000.0:.2f} A GeV"
            row_ymin, row_ymax = -0.05, 0.05

            for c_idx, (sp, sp_lbl) in enumerate(species_cols):
                ax = axes[r_idx, c_idx]
                if r_idx == 0:
                    ax.set_title(sp_lbl, fontweight="bold", pad=6)

                for key, _, col, ls, lw in active_models:
                    pk = maps_by_model[key].get(elab)
                    if pk is None:
                        continue
                    c2_p = pk["c2"]
                    if mode == "v1_y0":
                        xs, _, _, ys_v, es_v, ns = load_rap(c2_p, sp, ut_cut)
                        sel = (np.abs(xs) <= 1.08) & (ns >= 15)
                    elif mode == "v2_y0":
                        xs, ys_v, es_v, ns = load_rap_v2(c2_p, sp, ut_cut)
                        sel = (np.abs(xs) <= 1.08) & (ns >= 25) & (es_v <= 0.05)
                    elif mode == "v1_ut0":
                        xs, ys_v, es_v, ns = load_ut0_v1(c2_p, sp)
                        sel = (xs >= 0.0) & (xs < 1.0) & (ns >= 25) & (es_v <= 0.05)
                    else:
                        xs, ys_v, es_v, ns = load_ut0(c2_p, sp)
                        sel = (xs >= 0.0) & (xs < 1.0) & (ns >= 25) & (es_v <= 0.05)

                    if np.count_nonzero(sel) >= 2:
                        ax.plot(xs[sel], ys_v[sel], linestyle=ls, color=col, lw=lw)
                        if key == "sm":
                            ax.fill_between(xs[sel], ys_v[sel] - es_v[sel], ys_v[sel] + es_v[sel],
                                            color=col, alpha=0.12)
                        row_ymin = min(row_ymin, float(np.min(ys_v[sel] - es_v[sel])))
                        row_ymax = max(row_ymax, float(np.max(ys_v[sel] + es_v[sel])))

                # Overlay FOPI experimental data whenever available for (elab, sp, mode)
                if mode == "v1_y0" and sp in fopi_e.get("v1_y0", {}):
                    ep = fopi_e["v1_y0"][sp]
                    stride = 2 if len(ep) > 16 else 1
                    ax.errorbar([p["y0"] for p in ep[::stride]], [p["v1"] for p in ep[::stride]],
                                yerr=[p["err"] for p in ep[::stride]], fmt="o", color="#111111",
                                ms=3.8, mfc="none", mew=1.15, capsize=1.6, zorder=7)
                    row_ymin = min(row_ymin, min(p["v1"] - p["err"] for p in ep))
                    row_ymax = max(row_ymax, max(p["v1"] + p["err"] for p in ep))
                elif mode == "v2_y0" and elab == 250 and sp == "p" and fopi_250:
                    ep = [p for p in fopi_250.get("v2_y0_proton_ut0_gt_08", []) if abs(p["y0"]) <= 1.10]
                    if ep:
                        ax.errorbar([p["y0"] for p in ep[::2]], [p["v2"] for p in ep[::2]],
                                    yerr=[p["err"] for p in ep[::2]], fmt="o", color="#111111",
                                    ms=3.8, mfc="none", mew=1.15, capsize=1.6, zorder=7)
                        row_ymin = min(row_ymin, min(p["v2"] - p["err"] for p in ep))
                        row_ymax = max(row_ymax, max(p["v2"] + p["err"] for p in ep))
                elif mode == "v2_ut0" and sp in fopi_e.get("v2_ut0_y0_lt_04", {}):
                    eu = [p for p in fopi_e["v2_ut0_y0_lt_04"][sp] if p["ut0"] < 1.0]
                    if eu:
                        ax.errorbar([p["ut0"] for p in eu], [p["v2"] for p in eu],
                                    yerr=[p["err"] for p in eu], fmt="o", color="#111111",
                                    ms=3.9, mfc="none", mew=1.15, capsize=1.6, zorder=7)
                        row_ymin = min(row_ymin, min(p["v2"] - p["err"] for p in eu))
                        row_ymax = max(row_ymax, max(p["v2"] + p["err"] for p in eu))

                ax.axhline(0.0, color="#888888", ls=":", lw=0.8)
                if mode in ("v1_y0", "v2_y0"):
                    ax.axvline(0.0, color="#888888", ls=":", lw=0.8)
                    ax.set_xlim(-1.12, 1.12)
                    if r_idx == 0 or c_idx == 0:
                        pass
                    ax.text(0.04, 0.88, f"$u_{{t0}}>{ut_cut:.1f}$", transform=ax.transAxes,
                            fontsize=6.8, color="#555555")
                else:
                    ax.set_xlim(0.0, 1.0)

                ax.grid(alpha=0.23)
                if c_idx == 0:
                    ax.set_ylabel(f"{e_txt}\n{y_short}", fontweight="bold", fontsize=8.3)
                if r_idx == n_rows - 1:
                    ax.set_xlabel(x_lbl, fontsize=8.2)

            if mode == "v1_y0":
                ym = min(0.92, max(0.35, max(abs(row_ymin), abs(row_ymax)) * 1.08))
                axes[r_idx, 0].set_ylim(-ym, ym)
            elif mode == "v1_ut0":
                axes[r_idx, 0].set_ylim(min(-0.04, row_ymin - 0.02), min(0.88, max(0.25, row_ymax * 1.10)))
            elif mode == "v2_ut0":
                axes[r_idx, 0].set_ylim(max(-0.28, row_ymin - 0.015), min(0.10, max(0.03, row_ymax + 0.015)))
            else:
                axes[r_idx, 0].set_ylim(max(-0.26, row_ymin - 0.015), min(0.12, max(0.04, row_ymax + 0.015)))

        fig.tight_layout(rect=[0, 0, 1, 0.960])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=175)
        plt.close(fig)
        print(f"Saved energy x species grid -> {out_png}", flush=True)


def collect_eos_pack(eos_tag: str, energies, nevents: int, m_over: int, n_central: int, n_semicentral: int):
    out_dir = OUT_ROOT / f"{eos_tag}_nev{nevents}_m{m_over}"
    runs_dir = out_dir / "runs"
    pack_map = {}
    for elab in energies:
        c1_paths = [runs_dir / f"c1_{eos_tag}_{elab:04d}_{k:02d}.csv" for k in range(n_central)]
        c2_paths = [runs_dir / f"c2_{eos_tag}_{elab:04d}_{k:02d}.csv" for k in range(n_semicentral)]
        if not all(Path(str(p) + ".yields.csv").exists() for p in c1_paths + c2_paths):
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        c1_merged = out_dir / f"c1_{eos_tag}_{elab:04d}.csv"
        c2_merged = out_dir / f"c2_{eos_tag}_{elab:04d}.csv"
        merge_ensemble(c1_paths, c1_merged)
        merge_ensemble(c2_paths, c2_merged)
        pack_map[elab] = {
            "c1": c1_merged,
            "c2": c2_merged,
            "cells": {
                "c1": [runs_dir / f"c1_{eos_tag}_{elab:04d}_{k:02d}.cells.csv" for k in range(min(1, n_central))],
                "c2": [],
            },
        }
    return pack_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nevents", type=int, default=5000)
    ap.add_argument("--fo-oversample", type=int, default=10)
    ap.add_argument("--n-central", type=int, default=1)
    ap.add_argument("--n-semicentral", type=int, default=1)
    ap.add_argument("--eos", type=str, default="sm-hm",
                    choices=["all", "sm-hm", "sm,hm", "md", "sm", "hm", "soft", "hard", "casc", "cascade",
                             "md-soft", "md-stiff", "skyrme-soft", "skyrme-stiff"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--energies", type=int, nargs="*", default=FOPI_ENERGIES)
    ap.add_argument("--only-c2", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    fopi_all = json.load(open(FOPI_ALL_JSON))["data"]
    fopi_250_path = ROOT / "scripts" / "fopi_exp_auau250.json"
    fopi_250 = json.load(open(fopi_250_path)) if fopi_250_path.exists() else {}
    energies = [e for e in args.energies if str(e) in fopi_all]

    if args.eos == "all":
        eos_runs = [
            ("casc",    "none"),
            ("sm_nomd", "skyrme-soft"),
            ("hm_nomd", "skyrme-stiff"),
            ("sm",      "md-soft"),
            ("hm",      "md-stiff"),
        ]
    elif args.eos in ("casc", "cascade"):
        eos_runs = [("casc", "none")]
    elif args.eos in ("soft", "skyrme-soft"):
        eos_runs = [("sm_nomd", "skyrme-soft")]
    elif args.eos in ("hard", "skyrme-stiff"):
        eos_runs = [("hm_nomd", "skyrme-stiff")]
    elif args.eos in ("sm-hm", "sm,hm", "md"):
        eos_runs = [
            ("sm", "md-soft"),
            ("hm", "md-stiff"),
        ]
    elif args.eos in ("sm", "md-soft"):
        eos_runs = [("sm", "md-soft")]
    else:
        eos_runs = [("hm", "md-stiff")]

    b1_hi = 0.15 * B_MAX_AUAU
    b2_lo, b2_hi = 0.25 * B_MAX_AUAU, 0.45 * B_MAX_AUAU

    if not args.plot_only:
        jobs = []
        for elab in energies:
            for eos_tag, eos_cli in eos_runs:
                out_dir = OUT_ROOT / f"{eos_tag}_nev{args.nevents}_m{args.fo_oversample}"
                runs_dir = out_dir / "runs"
                out_dir.mkdir(parents=True, exist_ok=True)
                if not args.only_c2:
                    for k in range(args.n_central):
                        b1 = math.sqrt(((k + 0.5) / args.n_central) * (b1_hi * b1_hi))
                        seed = 9100000 + elab * 100 + k * 17
                        jobs.append((f"c1_{eos_tag}_{elab:04d}_{k:02d}", elab, b1, args.nevents,
                                     args.fo_oversample, eos_cli, k < 1, seed, runs_dir))
                for k in range(args.n_semicentral):
                    b2 = math.sqrt(b2_lo * b2_lo + ((k + 0.5) / args.n_semicentral) * (b2_hi * b2_hi - b2_lo * b2_lo))
                    seed = 9200000 + elab * 100 + k * 17
                    jobs.append((f"c2_{eos_tag}_{elab:04d}_{k:02d}", elab, b2, args.nevents,
                                 args.fo_oversample, eos_cli, False, seed, runs_dir))

        print(f"Running {len(jobs)} FP32 Batched-QMD + 4D-Cooper-Frye jobs ({len(energies)} energies, "
              f"{args.n_central}+{args.n_semicentral} b_eff/model, M_ev={args.nevents}, M_over={args.fo_oversample}, "
              f"EOS={args.eos}, workers={args.workers})...", flush=True)
        t_start = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_single_job, j) for j in jobs]
            for fut in as_completed(futs):
                tag, elab, dt_s, info, _ = fut.result()
                done += 1
                elapsed = time.time() - t_start
                print(f"  [{done:3d}/{len(jobs)}] {tag:22s} ({dt_s:6.1f}s | wall {elapsed:7.1f}s) | {info}",
                      flush=True)

    all_tags = ["sm", "hm", "sm_nomd", "hm_nomd", "casc"]
    maps_by_model = {
        t: collect_eos_pack(t, energies, args.nevents, args.fo_oversample, args.n_central, args.n_semicentral)
        for t in all_tags
    }

    for elab in energies:
        pack_e = {t: maps_by_model[t].get(elab) for t in all_tags if maps_by_model[t].get(elab) is not None}
        if not pack_e:
            continue
        png_e = ASSETS_DIR / f"fopi_qmd_auau{elab:04d}.png"
        t_mean = plot_energy_comparison(
            elab, pack_e, fopi_all[str(elab)],
            args.nevents, args.fo_oversample, args.n_central, args.n_semicentral, png_e
        )
        tags = list(pack_e.keys())
        ref_p = pack_e.get("sm") or pack_e.get("sm_nomd") or next(iter(pack_e.values()))
        yd = load_yields(ref_p["c1"])
        print(f"Saved [{'+'.join(tags)}] -> {png_e} | <T_fr(SM)>={t_mean:5.2f} MeV | "
              f"p={yd['p'][0]:6.2f} d={yd['d'][0]:5.2f} t={yd['t'][0]:5.2f} "
              f"3He={yd['3He'][0]:5.2f} 4He={yd['4He'][0]:5.2f} "
              f"pi-={yd['pi-'][0]:5.2f} pi+={yd['pi+'][0]:5.2f}", flush=True)

    if len(energies) >= 2 and any(maps_by_model.values()):
        sum_png = ASSETS_DIR / "fopi_qmd_all_energies_summary.png"
        plot_excitation_summary(energies, maps_by_model, fopi_all, args.nevents, args.fo_oversample, sum_png)
        print(f"Saved excitation summary -> {sum_png}", flush=True)

    if any(maps_by_model.values()):
        plot_species_energy_grids(energies, maps_by_model, fopi_all, fopi_250, args.nevents, args.fo_oversample)


if __name__ == "__main__":
    main()
