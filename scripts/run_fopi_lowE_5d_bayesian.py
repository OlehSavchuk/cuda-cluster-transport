#!/usr/bin/env python3
"""
Dedicated Low-Energy FOPI (90, 150, 250, 400 A MeV) 5D Bayesian Inference
of the Low-Density Nuclear EoS, Momentum Dependence, and In-Medium Cross Sections.

5D Parameter Vector:
  theta5 = (K0 [MeV], m*_0/m_N, Lambda_0 [GeV/c], nu_xs, p0_gmat [GeV/c])
with Q0 = -350 MeV, kappa_md = 0.30, beta_Lambda = 0.0, and N3LO chiEFT symmetry
energy (E_sym = 31.2, L = 52.8, K_sym = -187 MeV) fixed for n_B <= 2 n_0.

All 56 GPU runs (14 LHS points x 4 energies [90, 150, 250, 400 A MeV], nev=100)
are cached in output/fopi_lowE_5d_bayesian/runs/.
"""
from __future__ import annotations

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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_lowE_5d")

import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7
import run_fopi_4d_xs_bayesian as xs4
from run_fopi_qmd_all_energies import B_MAX_AUAU, ENERGY_TIME_GRID, N_FR

Fast8DEosSurrogate = b7.Fast8DEosSurrogate
BIN_FP32 = b7.BIN_FP32
OUT_DIR = ROOT / "output" / "fopi_lowE_5d_bayesian"
RUNS_DIR = OUT_DIR / "runs"
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR

ENERGIES = [90, 150, 250, 400]
NEV_C2 = 100
W_V1 = 0.25

FIXED_Q0 = -350.0
FIXED_KAP = 0.30
FIXED_BL = 0.00

BOUNDS_5D = np.array([
    [140.0, 280.0],  # K0 [MeV]
    [0.68,  0.92],   # m*_0 / m_N
    [0.35,  0.85],   # Lambda_0 [GeV/c]
    [0.55,  2.50],   # nu_xs
    [0.00,  0.85],   # p0_gmat [GeV/c]
], dtype=float)
NAMES_5D = ["K0", "mstar0", "Lam0", "nu_xs", "p0_gmat"]
LABELS_5D = [
    r"$K_0$ [MeV]",
    r"$m^*_0/m_N$",
    r"$\Lambda_0$ [GeV/$c$]",
    r"$\nu_{\mathrm{xs}}$",
    r"$p_{0,\mathrm{G}}$ [GeV/$c$]",
]


def build_or_load_design(surr: Fast8DEosSurrogate, n_pts: int = 14) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    des_fp = OUT_DIR / "design_lowE_5d.json"
    if des_fp.exists():
        return json.load(open(des_fp, "r", encoding="utf-8"))

    # 2 physical anchors: Unified Best Model & soft+low-XS low-E candidate
    anchors = [
        [225.0, 0.794, 0.650, 2.15, 0.65],
        [180.0, 0.720, 0.450, 0.85, 0.75],
    ]
    pts = list(anchors)
    rng = np.random.default_rng(20261224)
    cand = BOUNDS_5D[:, 0] + rng.random((1200, 5)) * (BOUNDS_5D[:, 1] - BOUNDS_5D[:, 0])
    span = BOUNDS_5D[:, 1] - BOUNDS_5D[:, 0]
    while len(pts) < n_pts:
        sel = np.asarray(pts, dtype=float)
        dmin = np.min(np.linalg.norm((cand[:, None, :] - sel[None, :, :]) / span, axis=2), axis=1)
        pts.append(cand[int(np.argmax(dmin))].tolist())

    design = []
    for i, th in enumerate(pts):
        cmd_mev = float(surr.cmd_batch_gev(np.array([th[1]]), np.array([th[2]]))[0]) * 1e3
        design.append({
            "id": i,
            "tag": f"l{i:02d}",
            "theta5": [round(float(x), 4) for x in th],
            "cmd_mev": round(cmd_mev, 3),
        })
    json.dump(design, open(des_fp, "w", encoding="utf-8"), indent=2)
    print(f"Created {len(design)}-point 5D low-E LHS design -> {des_fp}", flush=True)
    return design


def run_one_job(pt: dict, elab: int, seed: int) -> tuple[str, int, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = pt["tag"]
    K0, ms, lam0, nu_xs, p0_g = pt["theta5"]
    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    b2_fm = math.sqrt(0.5 * (0.25**2 + 0.45**2)) * B_MAX_AUAU

    eos_xs_cli = [
        "--eos", "chieft",
        "--k0-mev", f"{K0:.3f}", "--q0-mev", f"{FIXED_Q0:.3f}",
        "--cmd-mev", f"{pt['cmd_mev']:.3f}", "--lam-md-gev", f"{lam0:.4f}",
        "--md-sat-kappa", f"{FIXED_KAP:.4f}", "--md-lam-beta", f"{FIXED_BL:.4f}",
        "--esym-mev", f"{b7.FIXED_ESYM:.3f}", "--lsym-mev", f"{b7.FIXED_L:.2f}",
        "--ksym-mev", f"{b7.FIXED_KSYM:.2f}", "--md-iso-mev", f"{b7.FIXED_MISO:.3f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on",
        "--xs-screen-nu", f"{nu_xs:.4f}", "--gmat-p0-gev", f"{p0_g:.4f}",
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
    ]

    if elab <= 250:
        dst_csv = RUNS_DIR / f"{tag}_{elab:04d}.csv"
        dst_ut0 = Path(str(dst_csv) + ".ut0.csv")
        if dst_csv.exists() and dst_ut0.exists() and dst_ut0.stat().st_size > 200:
            return tag, elab, 0.0, True
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate-outward",
            "--hcgf-split", "off",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
            "--wigner-hcgf", "on", "--wigner-samples", "12",
            "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
            "--nevents", str(NEV_C2), "--box", "68.0", "--grid", "56",
            "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
            "--fo-oversample", "20", "--flow-csv", str(dst_csv),
        ] + eos_xs_cli
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt_s = time.time() - t0
        if res.returncode != 0 or not dst_ut0.exists():
            raise RuntimeError(f"Failed {tag} {elab}: rc={res.returncode}\n{res.stderr[-500:]}")
        return tag, elab, dt_s, False
    else:
        grid_json = RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json"
        if grid_json.exists() and grid_json.stat().st_size > 1000:
            return tag, elab, 0.0, True
        tmp_json = RUNS_DIR / f"{tag}_{elab:04d}.tmp.json"
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
            "--hcgf-split", "off",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
            "--wigner-hcgf", "on", "--wigner-samples", "12",
            "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
            "--nevents", str(NEV_C2), "--box", "68.0", "--grid", "56",
            "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
            "--fo-oversample", "1", "--out-cf-grid", str(tmp_json),
        ] + eos_xs_cli
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True)
        dt_s = time.time() - t0
        if res.returncode != 0 or not tmp_json.exists():
            raise RuntimeError(f"Failed {tag} {elab}: rc={res.returncode}\n{res.stderr[-500:]}")
        tmp_json.replace(grid_json)
        return tag, elab, dt_s, False


def extract_lowE_obs(tag: str, elab: int, fe: dict) -> dict:
    if elab == 400:
        return b7.extract_observables(RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json", elab, fe)

    out = {}
    rap_csv = RUNS_DIR / f"{tag}_{elab:04d}.csv"
    ut0_csv = Path(str(rap_csv) + ".ut0.csv")

    # 1. dv1/dy0 from outward-integrated rapidity CSV (ut0 > 0.8)
    by_sp = {}
    with open(rap_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["species"]
            y0 = float(row["y0"])
            n8 = float(row.get("n_ut08", 0.0))
            v1 = float(row.get("v1_ut08", 0.0))
            if abs(y0) <= 0.55 and n8 >= 15.0:
                by_sp.setdefault(sp, []).append((y0, v1))
    for sp in ("p", "d", "A3", "4He"):
        pts = by_sp.get(sp, [])
        if len(pts) >= 4:
            ya = np.array([q[0] for q in pts])
            va = np.array([q[1] for q in pts])
            X = np.column_stack([ya, ya**3])
            coef, *_ = np.linalg.lstsq(X, va, rcond=None)
            out[("v1", elab, sp, 0.0)] = float(coef[0])

    # 2. v2(u_t0) from outward-integrated ut0 CSV interpolated onto FOPI bins
    ut_sp = {}
    with open(ut0_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["species"]
            n_st = float(row.get("n_stat", 0.0))
            if n_st >= 15.0:
                ut_sp.setdefault(sp, []).append((float(row["ut0"]), float(row["v2"])))
    for sp in ("p", "d", "t"):
        pts = sorted(ut_sp.get(sp, []))
        if len(pts) < 3:
            continue
        ux_m = np.array([q[0] for q in pts])
        v2_m = np.array([q[1] for q in pts])
        for pt in fe["v2_ut0_y0_lt_04"][sp]:
            uc = float(pt["ut0"])
            if 0.24 <= uc < 1.00 and ux_m[0] - 0.05 <= uc <= ux_m[-1] + 0.05:
                out[("v2", elab, sp, round(uc, 3))] = float(np.interp(uc, ux_m, v2_m))
    return out


class GP5D:
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, nug: float = 0.008):
        self.X = (X_raw - BOUNDS_5D[:, 0]) / (BOUNDS_5D[:, 1] - BOUNDS_5D[:, 0])
        self.y_mean = float(np.mean(y))
        self.y_std = max(float(np.std(y)), 1e-4)
        self.yn = (y - self.y_mean) / self.y_std
        self.nug = max((nug / self.y_std) ** 2, 1e-3)
        d = self.X.shape[1]

        def kern(A, B, ls, sf2):
            diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
            r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
            s5 = math.sqrt(5.0) * r
            return sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0])
            ls = np.exp(hp[1:1 + d])
            sn2 = math.exp(2.0 * hp[1 + d])
            K = kern(self.X, self.X, ls, sf2) + np.diag(np.full(len(self.X), self.nug + sn2))
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1e9
            return 0.5 * (float(self.yn @ np.linalg.solve(K, self.yn)) + logdet) + 0.08 * float(np.sum((hp[1:1 + d] - 0.35) ** 2))

        p0 = [0.0] + [0.35] * d + [-2.3]
        bnds = [(-3.0, 2.0)] + [(-0.4, 2.2)] * d + [(-6.0, -0.5)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        hp = res.x
        self.sf2 = math.exp(2.0 * hp[0])
        self.ls = np.exp(hp[1:1 + d])
        self.sn2 = math.exp(2.0 * hp[1 + d])
        K = kern(self.X, self.X, self.ls, self.sf2) + np.diag(np.full(len(self.X), self.nug + self.sn2))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.yn))

    def predict(self, X_new: np.ndarray):
        Xn = (np.atleast_2d(X_new) - BOUNDS_5D[:, 0]) / (BOUNDS_5D[:, 1] - BOUNDS_5D[:, 0])
        diff = (Xn[:, None, :] - self.X[None, :, :]) / self.ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        s5 = math.sqrt(5.0) * r
        Ks = self.sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1e-8, self.sf2 - np.sum(v * v, axis=0)) * (self.y_std ** 2)
        return mu, var


def run_mcmc_5d(gps, y_exp, e_exp, weights, s2_per_obs, mask_obs, seed=42, n_walkers=34, n_steps=900, burn=300):
    active_idx = np.where(mask_obs & (weights > 0.0))[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_per_obs[active_idx]
    s2_a = s2_per_obs[active_idx]
    w_a = weights[active_idx]

    def log_post(th: np.ndarray) -> float:
        if np.any(th < BOUNDS_5D[:, 0]) or np.any(th > BOUNDS_5D[:, 1]):
            return -np.inf
        # Gentle Hama optical-potential prior on m*_0/m_N
        lp = -0.5 * ((th[1] - 0.80) / 0.08) ** 2
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th)
            tot_v = e2_e[k] + float(var[0]) * s2_a[k]
            chi2 += w_a[k] * (((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v))
        return lp - 0.5 * chi2

    rng = np.random.default_rng(seed)
    W = BOUNDS_5D[:, 0] + rng.random((n_walkers, 5)) * (BOUNDS_5D[:, 1] - BOUNDS_5D[:, 0])
    lp_w = np.array([log_post(w) for w in W], dtype=float)
    a_st = 2.0
    samples = []
    acc, tot = 0, 0
    for step in range(n_steps):
        for i in range(n_walkers):
            j = rng.integers(0, n_walkers - 1)
            if j >= i:
                j += 1
            z = ((a_st - 1.0) * rng.random() + 1.0) ** 2 / a_st
            prop = W[j] + z * (W[i] - W[j])
            lp_p = log_post(prop)
            tot += 1
            if np.isfinite(lp_p) and math.log(rng.random()) < 4.0 * math.log(z) + lp_p - lp_w[i]:
                W[i] = prop
                lp_w[i] = lp_p
                acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            samples.append(W.copy())
    ch = np.vstack(samples)
    print(f"MCMC 5D Low-E done: {len(ch)} draws, acc={acc/tot:.2f}", flush=True)
    return ch


def summarize(name: str, ch: np.ndarray):
    print(f"\n=== 5D Low-E (90-400 A MeV) Posterior: {name} ===")
    for d, nm in enumerate(NAMES_5D):
        l, m, h = np.percentile(ch[:, d], [16, 50, 84])
        print(f"  {nm:8s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")


def main():
    surr = Fast8DEosSurrogate()
    design = build_or_load_design(surr, n_pts=14)

    jobs = []
    seed = 98001
    for pt in design:
        for elab in ENERGIES:
            jobs.append((pt, elab, seed))
            seed += 23

    t0 = time.time()
    n_done = 0
    print(f"=== Launching {len(jobs)} Low-E GPU Jobs (14 5D pts x 4 energies [90,150,250,400], nev={NEV_C2}, workers=2) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *j) for j in jobs]
        for f in as_completed(futs):
            tag, elab, dt_s, cached = f.result()
            n_done += 1
            if not cached or n_done % 14 == 0:
                wall = (time.time() - t0) / 60.0
                print(f"[{n_done:2d}/{len(jobs)}] {tag}_{elab:04d} ({dt_s:5.1f}s{' cached' if cached else ''}) | wall {wall:.1f}m", flush=True)

    fopi_all = json.load(open(b7.FOPI_JSON, "r", encoding="utf-8"))["data"]
    exp_map = {}
    for elab in ENERGIES:
        fe = fopi_all[str(elab)]
        for sp in ("p", "d", "A3", "4He"):
            pts = [pt for pt in fe["v1_y0"].get(sp, []) if abs(float(pt["y0"])) <= 0.55]
            if len(pts) < 4:
                continue
            ya = np.array([float(pt["y0"]) for pt in pts])
            va = np.array([float(pt["v1"]) for pt in pts])
            ea = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.008)
            X = np.column_stack([ya, ya**3])
            W = np.diag(1.0 / (ea**2))
            cov = np.linalg.inv(X.T @ W @ X)
            coef = cov @ (X.T @ W @ va)
            val = float(coef[0])
            err = math.hypot(float(np.sqrt(cov[0, 0])), max(0.03, 0.15 * abs(val)))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.008))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta5"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            obs_i.update(extract_lowE_obs(pt["tag"], elab, fopi_all[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_v1 = np.array([k[0] == "v1" for k in keys], dtype=bool)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)
    elab_arr = np.array([k[1] for k in keys], dtype=int)

    print(f"Valid Low-E observables: {len(keys)} (v1={int(np.sum(is_v1))}, v2={int(np.sum(~is_v1))})", flush=True)
    gps = [GP5D(X_des, Y_des[:, j], nug=0.03 if keys[j][0] == "v1" else 0.010) for j in range(len(keys))]

    w_v2heavy = np.where(is_v1, W_V1, 1.0)
    w_v2only = np.where(is_v1, 0.0, 1.0)

    def birge_per_energy(mask, w):
        s2_obs = np.ones(len(keys), dtype=float)
        parts = []
        for elab in ENERGIES:
            m = mask & (w > 0.0) & (elab_arr == elab)
            if not np.any(m):
                continue
            num = np.sum(w[m][None, :] * (((Y_des[:, m] - y_exp[m]) / e_exp[m]) ** 2), axis=1)
            s2_e = max(1.0, float(np.min(num) / np.sum(w[m])))
            s2_obs[elab_arr == elab] = s2_e
            parts.append(f"{elab}:{s2_e:.2f}")
        return s2_obs, ", ".join(parts)

    s2_c, txt_c = birge_per_energy(is_cluster, w_v2heavy)
    s2_f, txt_f = birge_per_energy(is_all, w_v2heavy)
    s2_v2, txt_v2 = birge_per_energy(is_cluster, w_v2only)
    print(f"Per-energy Birge s^2 | Clusters: [{txt_c}] | Full: [{txt_f}] | v2-Only: [{txt_v2}]", flush=True)

    ch_c = run_mcmc_5d(gps, y_exp, e_exp, w_v2heavy, s2_c, is_cluster, seed=3001)
    ch_f = run_mcmc_5d(gps, y_exp, e_exp, w_v2heavy, s2_f, is_all, seed=3102)
    ch_v2 = run_mcmc_5d(gps, y_exp, e_exp, w_v2only, s2_v2, is_cluster, seed=3203)

    np.save(OUT_DIR / "mcmc5d_lowE_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc5d_lowE_full.npy", ch_f)
    np.save(OUT_DIR / "mcmc5d_lowE_v2only.npy", ch_v2)

    summarize("Clusters-Only (w_v1=0.25)", ch_c)
    summarize("Full p+Clusters (w_v1=0.25)", ch_f)
    summarize("Clusters-Only v2-Only (w_v1=0)", ch_v2)

    # 1. 5D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(5, 5, figsize=(9.0, 9.0))
    fig_c.subplots_adjust(left=0.095, right=0.985, top=0.960, bottom=0.085, wspace=0.075, hspace=0.075)
    for i in range(5):
        for j in range(5):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(BOUNDS_5D[i, 0], BOUNDS_5D[i, 1], 22)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.6, ls="--")
                ax.hist(ch_v2[:, i], bins=bins, density=True, histtype="step", color="#b45309", lw=1.3, ls=":")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.8)
                ax.set_yticks([])
                ax.set_xlim(BOUNDS_5D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$" if i >= 1 else f"${m:.0f}^{{+{h-m:.0f}}}_{{-{m-l:.0f}}}$", fontsize=7.8, pad=2.5)
            else:
                ax.scatter(ch_f[::7, j], ch_f[::7, i], s=2.0, color="#1e3a8a", alpha=0.14, rasterized=True)
                ax.scatter(ch_c[::5, j], ch_c[::5, i], s=2.3, color="#15803d", alpha=0.20, rasterized=True)
                ax.set_xlim(BOUNDS_5D[j])
                ax.set_ylim(BOUNDS_5D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 4:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(LABELS_5D[j], fontsize=8.6)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LABELS_5D[i], fontsize=8.6)
    fig_c.legend(
        handles=[
            Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only ($90$–$400\;A\,\mathrm{MeV}$)"),
            Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters ($90$–$400\;A\,\mathrm{MeV}$)"),
            Line2D([0], [0], color="#b45309", ls=":", lw=1.6, label=r"Clusters-Only $v_2$-Only ($w_{v_1}=0$)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.96),
        frameon=False,
        fontsize=8.8,
    )
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_lowE_5d_corner.png", dpi=240)
    plt.close(fig_c)

    # 2. 2x4 Flow & Physics Summary (top: dv1/dy0, sigma_med/sigma_vac; bottom: 4-energy v2(u_t0))
    rng = np.random.default_rng(77)
    sub_c = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    sub_f = ch_f[rng.choice(len(ch_f), 80, replace=False)]
    key_to_idx = {k: j for j, k in enumerate(keys)}

    fig_e, axes_e = plt.subplots(2, 4, figsize=(14.0, 7.2))
    fig_e.subplots_adjust(left=0.062, right=0.988, top=0.955, bottom=0.095, wspace=0.26, hspace=0.25)

    # (a) dv1/dy0 excitation 90-400 A MeV
    ax = axes_e[0, 0]
    ex_mev = np.array(ENERGIES, dtype=float)
    for sp, lbl_s, scol, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]:
        xs_e, y_e, e_e, lo_c, med_c, hi_c = [], [], [], [], [], []
        for elab in ENERGIES:
            j = key_to_idx.get(("v1", elab, sp, 0.0))
            if j is None:
                continue
            xs_e.append(elab); y_e.append(y_exp[j]); e_e.append(e_exp[j])
            mc, _ = gps[j].predict(sub_c)
            lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
        if xs_e:
            ax.errorbar(xs_e, y_e, yerr=e_e, fmt=mk, ms=4.3, color=scol, mfc="white", mew=1.15, capsize=1.8, label=lbl_s)
            ax.fill_between(xs_e, lo_c, hi_c, color=scol, alpha=0.18)
            ax.plot(xs_e, med_c, color=scol, lw=1.8)
    ax.axhline(0.0, color="0.55", ls=":", lw=0.8)
    ax.set_xlim(60, 430); ax.set_ylim(-0.15, 1.55)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{MeV}$]"); ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    # (b) In-medium cross-section ratio vs n_B/n_0 at low energies
    ax = axes_e[0, 1]
    u_g = np.linspace(0.05, 2.2, 100)
    for pcm_val, col, lbl in [
        (0.20, "#0f766e", r"$p_{\mathrm{cm}}=0.20$ GeV/$c$ (90 $A$MeV)"),
        (0.30, "#1d4ed8", r"$p_{\mathrm{cm}}=0.30$ GeV/$c$ (250 $A$MeV)"),
        (0.42, "#b91c1c", r"$p_{\mathrm{cm}}=0.42$ GeV/$c$ (400 $A$MeV)"),
    ]:
        rm = np.array([xs4.eval_sigma_ratio([th[3], th[3], 0.75, th[4]], u_g, np.full_like(u_g, pcm_val)) for th in sub_c])
        ax.fill_between(u_g, np.percentile(rm, 16, axis=0), np.percentile(rm, 84, axis=0), color=col, alpha=0.20)
        ax.plot(u_g, np.median(rm, axis=0), color=col, lw=1.9, label=lbl)
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.0, 2.2); ax.set_ylim(0.10, 1.08)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.88, 0.90))

    # (c) K0 vs m*_0/m_N posterior comparison (Low-E vs High-E)
    ax = axes_e[0, 2]
    ax.scatter(ch_f[::6, 0], ch_f[::6, 1], s=4.0, color="#1e3a8a", alpha=0.18, label=r"Full ($90$–$400$)")
    ax.scatter(ch_c[::5, 0], ch_c[::5, 1], s=4.5, color="#15803d", alpha=0.24, label=r"Clusters ($90$–$400$)")
    ax.errorbar([225.0], [0.794], xerr=[16.0], yerr=[0.022], fmt="*", ms=9.5, color="#991b1b", capsize=2.5, label=r"High-$E$ ($0.4$–$1.5$)")
    ax.set_xlim(140, 280); ax.set_ylim(0.68, 0.92)
    ax.set_xlabel(r"$K_0$ [MeV]"); ax.set_ylabel(r"$m^*_0 / m_N$")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.08, 0.14))

    # (d) nu_xs vs p0_gmat posterior comparison
    ax = axes_e[0, 3]
    ax.scatter(ch_f[::6, 3], ch_f[::6, 4], s=4.0, color="#1e3a8a", alpha=0.18, label=r"Full ($90$–$400$)")
    ax.scatter(ch_c[::5, 3], ch_c[::5, 4], s=4.5, color="#15803d", alpha=0.24, label=r"Clusters ($90$–$400$)")
    ax.errorbar([2.15], [0.65], xerr=[0.30], yerr=[0.10], fmt="*", ms=9.5, color="#991b1b", capsize=2.5, label=r"High-$E$ ($0.4$–$1.5$)")
    ax.set_xlim(0.55, 2.50); ax.set_ylim(0.00, 0.85)
    ax.set_xlabel(r"$\nu_{\mathrm{xs}}$"); ax.set_ylabel(r"$p_{0,\mathrm{G}}$ [GeV/$c$]")
    ax.legend(frameon=False, loc="lower left", fontsize=6.9)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.08, 0.90))

    # (e)-(h) 4-energy v2(u_t0) posterior predictive
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, (elab, ptag) in enumerate([
        (90,  "(e) $90\\;A\\,\\mathrm{MeV}$"),
        (150, "(f) $150\\;A\\,\\mathrm{MeV}$"),
        (250, "(g) $250\\;A\\,\\mathrm{MeV}$"),
        (400, "(h) $400\\;A\\,\\mathrm{MeV}$"),
    ]):
        ax = axes_e[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(ux, [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.006) for p in ep],
                        fmt=mk, ms=4.0, color=scol, mfc="white", mew=1.1, capsize=1.5, lw=0.85)
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None:
                    continue
                mc, _ = gps[j].predict(sub_c); mf, _ = gps[j].predict(sub_f)
                ux_v.append(u0)
                lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.35)
        ax.set_xlim(0.22, 1.00)
        ax.set_ylim(-0.28, 0.10)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
            ax.legend(handles=[Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ls="-", lw=1.5, ms=4.2, label=lb) for _, lb, col, mk in sp_v2],
                      frameon=False, loc="lower left", fontsize=7.6)
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_e.savefig(d / "fopi_lowE_5d_flow_and_physics.png", dpi=260)
    plt.close(fig_e)
    print("Saved fopi_lowE_5d_corner.png and fopi_lowE_5d_flow_and_physics.png", flush=True)


if __name__ == "__main__":
    main()
