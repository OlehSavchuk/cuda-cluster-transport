#!/usr/bin/env python3
"""
4D Bayesian Inference of In-Medium NN Cross Sections (Density + Momentum Dependence)
at Fixed Soft -> Peak -> Conformal (c_s^2 = 1/3) EoS (from 6D nu=1.40 v2-weighted fit)
against FOPI Au+Au (0.4, 1.0, 1.5 A GeV) Collective Flow (v2-weighted, w_v1 = 0.25).

4D Parameter Vector:
  theta4 = (nu_lo, nu_hi, p0_nu [GeV/c], p0_gmat [GeV/c])
where:
  - Brueckner G-matrix Fermi-overlap factor (density + momentum dependent):
      f_G(rho, p_cm) = [f_med(rho) + (p_cm / p0_gmat)^6] / [1 + (p_cm / p0_gmat)^6]
      with f_med(rho) = 1 / (1 + 0.55 * min(2.5, rho/rho0)), off when p0_gmat = 0
  - Danielewicz geometric density screening with smooth momentum ramp:
      nu_eff(p_cm) = nu_lo + (nu_hi - nu_lo) * (p_cm / p0_nu)^6 / (1 + (p_cm / p0_nu)^6)
      sigma_0(rho, p_cm) = nu_eff(p_cm) * rho^(-2/3)
      sigma_med = sigma_0 * tanh(sigma_vac * f_G / sigma_0)

All 48 GPU runs (16 LHS points x 3 energies, nev=100, deterministic signed Cooper-Frye)
are cached in output/fopi_4d_xs_bayesian/runs/.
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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_4dxs")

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
from run_fopi_qmd_all_energies import B_MAX_AUAU, ENERGY_TIME_GRID, N_FR

Fast8DEosSurrogate = b7.Fast8DEosSurrogate
BIN_FP32 = b7.BIN_FP32
OUT_DIR = ROOT / "output" / "fopi_4d_xs_bayesian"
RUNS_DIR = OUT_DIR / "runs"
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR
ENERGIES = b7.ENERGIES
NEV_C2 = b7.NEV_C2

# Fixed Soft -> Peak -> Conformal (c_s^2 = 1/3) EoS (6D nu=1.40 v2-weighted Clusters-Only median)
EOS_K0 = 204.81
EOS_Q0 = -374.23
EOS_MSTAR0 = 0.787
EOS_ASTEP = 19.59
EOS_UT = 2.525
EOS_WT = 0.128
EOS_UC = EOS_UT + 2.5 * EOS_WT  # 2.845

W_V1 = 0.25  # 4x higher chi2 weight on v2 relative to v1

BOUNDS_4D = np.array([
    [0.70, 2.50],  # nu_lo
    [0.70, 3.50],  # nu_hi
    [0.45, 1.10],  # p0_nu [GeV/c]
    [0.00, 0.85],  # p0_gmat [GeV/c]
], dtype=float)
NAMES_4D = ["nu_lo", "nu_hi", "p0_nu", "p0_gmat"]
LABELS_4D = [
    r"$\nu_{\mathrm{lo}}$",
    r"$\nu_{\mathrm{hi}}$",
    r"$p_{0,\nu}$ [GeV/$c$]",
    r"$p_{0,\mathrm{G}}$ [GeV/$c$]",
]


def sigma_vac_np_mb(p_cm: np.ndarray) -> np.ndarray:
    """Average pp/np vacuum elastic cross section [mb] as a function of p_cm [GeV/c] (matches CUDA)."""
    mN = 0.9389187
    hc = 0.1973269804
    e_cm = np.sqrt(mN * mN + p_cm * p_cm)
    gamma_rel = 2.0 * (e_cm / mN) ** 2 - 1.0
    gamma_rel = np.maximum(gamma_rel, 1.0 + 1e-6)
    p_lab = mN * np.sqrt(gamma_rel * gamma_rel - 1.0)
    beta_lab = p_lab / (mN * gamma_rel)
    k_fm = (mN * np.sqrt(0.5 * (gamma_rel - 1.0))) / hc

    def smooth01(x):
        xc = np.clip(x, 0.0, 1.0)
        return xc * xc * (3.0 - 2.0 * xc)

    def one(same_iso: bool):
        if same_iso:
            pt = -1.0 / -18.9 + 0.5 * 2.75 * k_fm * k_fm
            s_ere = 10.0 * (2.0 * math.pi) / (k_fm * k_fm + pt * pt)
        else:
            pt_t = -1.0 / 5.424 + 0.5 * 1.759 * k_fm * k_fm
            pt_s = -1.0 / -23.748 + 0.5 * 2.750 * k_fm * k_fm
            s_ere = 10.0 * (3.0 * math.pi / (k_fm * k_fm + pt_t * pt_t) + math.pi / (k_fm * k_fm + pt_s * pt_s))
        b_c = np.maximum(beta_lab, 0.08)
        s_kk = (10.63 / b_c**2 - 29.92 / b_c + 42.9) if same_iso else (34.10 / b_c**2 - 82.20 / b_c + 82.2)
        p_c = np.maximum(p_lab, 0.5)
        s_he = (30.9 / (p_c**0.55) - 20.0 / (p_c**2 + 1.1) + 5.2) if same_iso else (31.5 / (p_c**0.52) + 5.0)
        w_kk = smooth01((k_fm - 0.25) / (0.42 - 0.25))
        w_he = smooth01((p_lab - 0.70) / (1.00 - 0.70))
        s = (1.0 - w_kk) * s_ere + w_kk * s_kk
        s = (1.0 - w_he) * s + w_he * s_he
        return np.clip(s, 1.0, 250.0)

    return 0.5 * (one(True) + one(False))


def eval_sigma_ratio(th4: np.ndarray, u_rho: np.ndarray, p_cm: np.ndarray) -> np.ndarray:
    """Evaluate sigma_med / sigma_vac for given (u_rho = rho/rho0, p_cm [GeV/c])."""
    nu_lo, nu_hi, p0_nu, p0_g = [float(x) for x in th4]
    sig_vac_fm2 = sigma_vac_np_mb(p_cm) * 0.1
    sig_fm2 = sig_vac_fm2.copy()
    rho = np.maximum(u_rho * 0.16, 1e-4)
    if p0_g > 1e-4:
        x6 = (p_cm / p0_g) ** 6
        u_med = np.minimum(2.5, u_rho)
        floor_g = 1.0 / (1.0 + 0.55 * u_med)
        sig_fm2 = sig_fm2 * (floor_g + x6) / (1.0 + x6)
    x6n = (p_cm / p0_nu) ** 6
    nu_eff = nu_lo + (nu_hi - nu_lo) * (x6n / (1.0 + x6n))
    sig0_fm2 = nu_eff * (rho ** (-2.0 / 3.0))
    sig_fm2 = sig0_fm2 * np.tanh(sig_fm2 / sig0_fm2)
    return sig_fm2 / sig_vac_fm2


def build_or_load_design(n_pts: int = 16) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    des_fp = OUT_DIR / "design_4d_xs.json"
    if des_fp.exists():
        return json.load(open(des_fp, "r", encoding="utf-8"))

    # 4 physical anchor points
    anchors = [
        [1.40, 1.40, 0.75, 0.00],  # constant nu=1.40
        [1.40, 2.20, 0.75, 0.00],  # increasing nu(p_cm)
        [1.40, 1.40, 0.75, 0.65],  # nu=1.40 + G-matrix
        [1.80, 1.20, 0.75, 0.00],  # decreasing nu(p_cm)
    ]
    pts = list(anchors)
    rng = np.random.default_rng(20261222)
    cand = BOUNDS_4D[:, 0] + rng.random((1000, 4)) * (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
    span = BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0]
    while len(pts) < n_pts:
        sel = np.asarray(pts, dtype=float)
        dmin = np.min(np.linalg.norm((cand[:, None, :] - sel[None, :, :]) / span, axis=2), axis=1)
        pts.append(cand[int(np.argmax(dmin))].tolist())

    design = [{"id": i, "tag": f"x{i:02d}", "theta4": [round(float(x), 4) for x in th]} for i, th in enumerate(pts)]
    json.dump(design, open(des_fp, "w", encoding="utf-8"), indent=2)
    print(f"Created {len(design)}-point 4D XS LHS design -> {des_fp}", flush=True)
    return design


def run_one_job(pt: dict, elab: int, seed: int, cmd_mev: float) -> tuple[str, int, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = pt["tag"]
    grid_json = RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json"
    if grid_json.exists() and grid_json.stat().st_size > 1000:
        return tag, elab, 0.0, True

    nu_lo, nu_hi, p0_nu, p0_g = pt["theta4"]
    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    b2_fm = math.sqrt(0.5 * (0.25**2 + 0.45**2)) * B_MAX_AUAU
    tmp_json = RUNS_DIR / f"{tag}_{elab:04d}.tmp.json"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
        "--nevents", str(NEV_C2), "--box", "68.0", "--grid", "56",
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
        "--eos", "chieft",
        "--k0-mev", f"{EOS_K0:.3f}", "--q0-mev", f"{EOS_Q0:.3f}",
        "--cmd-mev", f"{cmd_mev:.3f}", "--lam-md-gev", f"{b7.FIXED_LAM0:.4f}",
        "--md-sat-kappa", f"{b7.FIXED_KAP:.4f}", "--md-lam-beta", f"{b7.FIXED_BL:.4f}",
        "--esym-mev", f"{b7.FIXED_ESYM:.3f}", "--lsym-mev", f"{b7.FIXED_L:.2f}",
        "--ksym-mev", f"{b7.FIXED_KSYM:.2f}", "--md-iso-mev", f"{b7.FIXED_MISO:.3f}",
        "--eos-step-mev", f"{EOS_ASTEP:.3f}", "--eos-step-ut", f"{EOS_UT:.4f}", "--eos-step-wt", f"{EOS_WT:.4f}",
        "--eos-conformal-uc", f"{EOS_UC:.4f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on",
        "--xs-screen-nu", f"{nu_lo:.4f}",
        "--xs-screen-nu-hi", f"{nu_hi:.4f}",
        "--xs-screen-p0-gev", f"{p0_nu:.4f}",
        "--gmat-p0-gev", f"{p0_g:.4f}",
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
        "--out-cf-grid", str(tmp_json),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_s = time.time() - t0
    if res.returncode != 0 or not tmp_json.exists():
        raise RuntimeError(f"Failed {tag} {elab}: rc={res.returncode}\n{res.stderr[-500:]}")
    tmp_json.replace(grid_json)
    return tag, elab, dt_s, False


class GP4D:
    """Anisotropic Matern-5/2 GP emulator over 4D normalized unit cube."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, nug: float = 0.005):
        self.X = (X_raw - BOUNDS_4D[:, 0]) / (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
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

        p0 = [0.0] + [0.35] * d + [-2.5]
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
        Xn = (np.atleast_2d(X_new) - BOUNDS_4D[:, 0]) / (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
        diff = (Xn[:, None, :] - self.X[None, :, :]) / self.ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        s5 = math.sqrt(5.0) * r
        Ks = self.sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1e-8, self.sf2 - np.sum(v * v, axis=0)) * (self.y_std ** 2)
        return mu, var


def run_mcmc_4d(
    gps: list[GP4D],
    y_exp: np.ndarray,
    e_exp: np.ndarray,
    weights: np.ndarray,
    mask_obs: np.ndarray,
    s2_birge: float,
    seed: int = 42,
    n_walkers: int = 32,
    n_steps: int = 900,
    burn: int = 300,
):
    active_idx = np.where(mask_obs & (weights > 0.0))[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_birge
    w_a = weights[active_idx]

    def log_post(th: np.ndarray) -> float:
        if np.any(th < BOUNDS_4D[:, 0]) or np.any(th > BOUNDS_4D[:, 1]):
            return -np.inf
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th)
            tot_v = e2_e[k] + float(var[0]) * s2_birge
            chi2 += w_a[k] * (((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v))
        return -0.5 * chi2

    rng = np.random.default_rng(seed)
    W = BOUNDS_4D[:, 0] + rng.random((n_walkers, 4)) * (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
    lp_w = np.array([log_post(w) for w in W], dtype=float)
    a_st = 2.0
    samples = []
    acc = 0
    tot = 0
    for step in range(n_steps):
        for i in range(n_walkers):
            j = rng.integers(0, n_walkers - 1)
            if j >= i:
                j += 1
            z = ((a_st - 1.0) * rng.random() + 1.0) ** 2 / a_st
            prop = W[j] + z * (W[i] - W[j])
            lp_p = log_post(prop)
            tot += 1
            if np.isfinite(lp_p) and math.log(rng.random()) < 3.0 * math.log(z) + lp_p - lp_w[i]:
                W[i] = prop
                lp_w[i] = lp_p
                acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            samples.append(W.copy())
    ch = np.vstack(samples)
    print(f"MCMC 4D XS done: {len(ch)} draws, acc={acc/tot:.2f}", flush=True)
    return ch


def summarize(name: str, ch: np.ndarray):
    print(f"\n=== 4D XS Posterior: {name} ===")
    for d, nm in enumerate(NAMES_4D):
        l, m, h = np.percentile(ch[:, d], [16, 50, 84])
        print(f"  {nm:8s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")
    p_inc = 100.0 * float(np.mean(ch[:, 1] > ch[:, 0]))
    p_gmat = 100.0 * float(np.mean(ch[:, 3] > 0.30))
    print(f"  P(nu_hi > nu_lo)   = {p_inc:.1f}%")
    print(f"  P(p0_gmat > 0.30)  = {p_gmat:.1f}%")


def main():
    surr = Fast8DEosSurrogate()
    cmd_mev = float(surr.cmd_batch_gev(np.array([EOS_MSTAR0]), np.array([b7.FIXED_LAM0]))[0]) * 1e3
    design = build_or_load_design(n_pts=16)

    jobs = []
    seed = 94001
    for pt in design:
        for elab in ENERGIES:
            jobs.append((pt, elab, seed, cmd_mev))
            seed += 17

    t0 = time.time()
    n_done = 0
    print(f"=== Launching {len(jobs)} GPU Jobs (16 4D-XS pts x 3 energies, nev={NEV_C2}, workers=2) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *j) for j in jobs]
        for f in as_completed(futs):
            tag, elab, dt_s, cached = f.result()
            n_done += 1
            if not cached or n_done % 12 == 0:
                wall = (time.time() - t0) / 60.0
                print(f"[{n_done:2d}/{len(jobs)}] {tag}_{elab:04d} ({dt_s:5.1f}s{' cached' if cached else ''}) | wall {wall:.1f}m", flush=True)

    fopi_all = json.load(open(b7.FOPI_JSON, "r", encoding="utf-8"))["data"]
    exp_map = {}
    for elab in ENERGIES:
        fe = fopi_all[str(elab)]
        for sp in ("p", "d", "A3", "4He"):
            pts = [pt for pt in fe["v1_y0"][sp] if abs(float(pt["y0"])) <= 0.46]
            ya = np.array([float(pt["y0"]) for pt in pts])
            va = np.array([float(pt["v1"]) for pt in pts])
            ea = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.005)
            X = np.column_stack([ya, ya**3])
            W = np.diag(1.0 / (ea**2))
            cov = np.linalg.inv(X.T @ W @ X)
            coef = cov @ (X.T @ W @ va)
            val = float(coef[0])
            err = math.hypot(float(np.sqrt(cov[0, 0])), 0.15 * abs(val))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta4"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            obs_i.update(b7.extract_observables(RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json", elab, fopi_all[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_v2 = np.array([k[0] == "v2" for k in keys], dtype=bool)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)

    w_v2heavy = np.where(is_v2, 1.0, W_V1)
    w_v2only = np.where(is_v2, 1.0, 0.0)

    gps = [GP4D(X_des, Y_des[:, j], nug=0.005 if keys[j][0] == "v2" else 0.025) for j in range(len(keys))]

    def birge_w(mask, w):
        m = mask & (w > 0.0)
        num = np.sum(w[m][None, :] * (((Y_des[:, m] - y_exp[m]) / e_exp[m]) ** 2), axis=1)
        return max(1.0, float(np.min(num) / np.sum(w[m])))

    s2_c = birge_w(is_cluster, w_v2heavy)
    s2_f = birge_w(is_all, w_v2heavy)
    s2_v2 = birge_w(is_cluster, w_v2only)
    print(f"Birge s^2 (4D XS, w_v1={W_V1}): Clusters-Only={s2_c:.2f}, Full={s2_f:.2f}, Clusters v2-Only={s2_v2:.2f}", flush=True)

    ch_c = run_mcmc_4d(gps, y_exp, e_exp, w_v2heavy, is_cluster, s2_c, seed=801)
    ch_f = run_mcmc_4d(gps, y_exp, e_exp, w_v2heavy, is_all, s2_f, seed=902)
    ch_v2 = run_mcmc_4d(gps, y_exp, e_exp, w_v2only, is_cluster, s2_v2, seed=953)

    np.save(OUT_DIR / "mcmc4d_xs_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc4d_xs_full.npy", ch_f)
    np.save(OUT_DIR / "mcmc4d_xs_v2only.npy", ch_v2)

    summarize("Clusters-Only (w_v1=0.25)", ch_c)
    summarize("Full p+Clusters (w_v1=0.25)", ch_f)
    summarize("Clusters-Only v2-Only (w_v1=0)", ch_v2)

    # 1. 4D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(4, 4, figsize=(8.0, 8.0))
    fig_c.subplots_adjust(left=0.105, right=0.985, top=0.960, bottom=0.095, wspace=0.08, hspace=0.08)
    for i in range(4):
        for j in range(4):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(BOUNDS_4D[i, 0], BOUNDS_4D[i, 1], 24)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.6, ls="--")
                ax.hist(ch_v2[:, i], bins=bins, density=True, histtype="step", color="#b45309", lw=1.3, ls=":")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.8)
                ax.set_yticks([])
                ax.set_xlim(BOUNDS_4D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$", fontsize=8.4, pad=3.0)
            else:
                ax.scatter(ch_f[::6, j], ch_f[::6, i], s=2.2, color="#1e3a8a", alpha=0.15, rasterized=True)
                ax.scatter(ch_c[::5, j], ch_c[::5, i], s=2.6, color="#15803d", alpha=0.22, rasterized=True)
                ax.set_xlim(BOUNDS_4D[j])
                ax.set_ylim(BOUNDS_4D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 3:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(LABELS_4D[j], fontsize=9.0)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LABELS_4D[i], fontsize=9.0)
    fig_c.legend(
        handles=[
            Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only ($w_{v_1}=0.25$)"),
            Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters ($w_{v_1}=0.25$)"),
            Line2D([0], [0], color="#b45309", ls=":", lw=1.6, label=r"Clusters-Only $v_2$-Only ($w_{v_1}=0$)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.95),
        frameon=False,
        fontsize=9.2,
    )
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_4d_xs_corner.png", dpi=240)
    plt.close(fig_c)

    # 2. Density/Momentum Cross-Section Ratio + Flow Posterior Predictive
    rng = np.random.default_rng(77)
    sub_c = ch_c[rng.choice(len(ch_c), 250, replace=False)]
    sub_f = ch_f[rng.choice(len(ch_f), 250, replace=False)]

    fig_e, axes_e = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig_e.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.090, wspace=0.25, hspace=0.25)

    # (a) Density dependence: sigma_med/sigma_vac vs n_B/n_0 at 3 p_cm values
    ax = axes_e[0, 0]
    u_g = np.linspace(0.05, 3.0, 120)
    for pcm_val, col, lbl in [
        (0.42, "#0f766e", r"$p_{\mathrm{cm}}=0.42$ GeV/$c$ (0.4 $A$GeV)"),
        (0.68, "#1d4ed8", r"$p_{\mathrm{cm}}=0.68$ GeV/$c$ (1.0 $A$GeV)"),
        (0.84, "#b91c1c", r"$p_{\mathrm{cm}}=0.84$ GeV/$c$ (1.5 $A$GeV)"),
    ]:
        rm = np.array([eval_sigma_ratio(th, u_g, np.full_like(u_g, pcm_val)) for th in sub_c])
        ax.fill_between(u_g, np.percentile(rm, 16, axis=0), np.percentile(rm, 84, axis=0), color=col, alpha=0.20)
        ax.plot(u_g, np.median(rm, axis=0), color=col, lw=1.9, label=lbl)
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.88, 0.90))

    # (b) Momentum dependence: sigma_med/sigma_vac vs p_cm at n_B = 1 n_0 and 2 n_0
    ax = axes_e[0, 1]
    p_g = np.linspace(0.20, 1.15, 120)
    for u_val, col, ls_f, lbl in [
        (1.0, "#15803d", "-", r"$n_B = 1.0\,n_0$ (Clusters)"),
        (2.0, "#1e3a8a", "-", r"$n_B = 2.0\,n_0$ (Clusters)"),
    ]:
        rm_c = np.array([eval_sigma_ratio(th, np.full_like(p_g, u_val), p_g) for th in sub_c])
        rm_f = np.array([eval_sigma_ratio(th, np.full_like(p_g, u_val), p_g) for th in sub_f])
        ax.fill_between(p_g, np.percentile(rm_c, 16, axis=0), np.percentile(rm_c, 84, axis=0), color=col, alpha=0.22)
        ax.plot(p_g, np.median(rm_c, axis=0), color=col, lw=2.0, ls=ls_f, label=lbl)
        ax.plot(p_g, np.median(rm_f, axis=0), color=col, lw=1.5, ls="--")
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.20, 1.15)
    ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$p_{\mathrm{cm}}$ [GeV/$c$]")
    ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.12, 0.90))

    # (c) dv1/dy0 excitation function
    ax = axes_e[0, 2]
    ex_gev = np.array([e / 1000.0 for e in ENERGIES])
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sub_pp = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    sub_ppf = ch_f[rng.choice(len(ch_f), 80, replace=False)]
    for sp, lbl_s, scol, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]:
        y_e, e_e, lo_c, med_c, hi_c, med_f = [], [], [], [], [], []
        for elab in ENERGIES:
            j = key_to_idx[("v1", elab, sp, 0.0)]
            y_e.append(y_exp[j])
            e_e.append(e_exp[j])
            mc, _ = gps[j].predict(sub_pp)
            mf, _ = gps[j].predict(sub_ppf)
            lo_c.append(np.percentile(mc, 16))
            med_c.append(np.median(mc))
            hi_c.append(np.percentile(mc, 84))
            med_f.append(np.median(mf))
        ax.errorbar(ex_gev, y_e, yerr=e_e, fmt=mk, ms=4.5, color=scol, mfc="white", mew=1.2, capsize=2.0, label=lbl_s)
        ax.fill_between(ex_gev, lo_c, hi_c, color=scol, alpha=0.18)
        ax.plot(ex_gev, med_c, color=scol, lw=1.8)
        ax.plot(ex_gev, med_f, color=scol, ls="--", lw=1.4)
    ax.set_xlim(0.30, 1.60)
    ax.set_ylim(0.25, 1.45)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]")
    ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    # (d)-(f) 3-energy v2(u_t0) posterior predictive
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, (elab, ptag) in enumerate([
        (400, "(d) $0.4\\;A\\,\\mathrm{GeV}$"),
        (1000, "(e) $1.0\\;A\\,\\mathrm{GeV}$"),
        (1500, "(f) $1.5\\;A\\,\\mathrm{GeV}$"),
    ]):
        ax = axes_e[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(
                ux,
                [p["v2"] for p in ep],
                yerr=[max(float(p["err"]), 0.004) for p in ep],
                fmt=mk,
                ms=4.2,
                color=scol,
                mfc="white",
                mew=1.1,
                capsize=1.6,
                lw=0.9,
            )
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None:
                    continue
                mc, _ = gps[j].predict(sub_pp)
                mf, _ = gps[j].predict(sub_ppf)
                ux_v.append(u0)
                lo_c.append(np.percentile(mc, 16))
                med_c.append(np.median(mc))
                hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.4)
        ax.set_xlim(0.22, 1.00)
        ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
            ax.legend(
                handles=[Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ls="-", lw=1.5, ms=4.4, label=lb) for _, lb, col, mk in sp_v2],
                frameon=False,
                loc="lower left",
                fontsize=7.8,
            )
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_e.savefig(d / "fopi_4d_xs_med_ratio_and_flow.png", dpi=260)
    plt.close(fig_e)
    print("Saved fopi_4d_xs_corner.png and fopi_4d_xs_med_ratio_and_flow.png", flush=True)


if __name__ == "__main__":
    main()
