#!/usr/bin/env python3
"""
11D Master Overnight (~6.5-7h) Joint EoS + Momentum-Dependence (MDI) + In-Medium XS
Bayesian Inference on FOPI Au+Au (0.4, 0.6, 1.0, 1.5 A GeV):
  - All ~225 FOPI observables: dv1/dy0 (w_v1=0.25), v2(u_t0), and Fig. 23 v2(y0)
  - 120 causal 11D maximin LHS design points x 4 energies = 480 GPU jobs (nev=100, workers=2)
  - Soft -> Supraconformal Peak in c_s^2(n_B) with smooth return to c_s^2 -> 1/3 at super-large
    density (n_B ~ 5.5-7 n_0) in neutron-star TOV (no premature 3 n_0 cliff).

11D Parameter Vector:
  0: K0 [MeV]        in [145, 250]
  1: Q0 [MeV]        in [-520, -180]
  2: A_step [MeV]    in [0.0, 34.0]
  3: u_t             in [1.85, 2.75]
  4: w_t             in [0.07, 0.24]
  5: m*_0 / m_N      in [0.72, 0.90]
  6: Lambda_0 [GeV]  in [0.36, 0.88]
  7: kappa_md        in [0.05, 0.85]
  8: beta_Lambda     in [-0.25, +0.25]
  9: nu_lo           in [1.00, 2.50]   (with nu_hi = 3.08, p0_nu = 0.74 GeV/c)
 10: p0_gmat [GeV]   in [0.15, 0.85]

Every GPU job checkpoints atomically into output/fopi_11d_master_bayesian/runs/.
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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_11d_master")

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7
import run_fopi_4d_xs_bayesian as xs4
import run_fopi_4d_xs_map_with_v2y0 as v2y_mod
from fopi_8d_mdi_surrogate import Fast8DEosSurrogate
from hades_eos_utils import RHO0
from plot_neutron_star_mr_tov import (
    CRUST_TABLE, ME_MEV, MMU_MEV, MN_MEV, R_SCHW_SUN_KM, lepton_eps_p_n, solve_mr_sequence,
)
from run_fopi_qmd_all_energies import B_MAX_AUAU, ENERGY_TIME_GRID, N_FR

BIN_FP32 = b7.BIN_FP32
OUT_DIR = ROOT / "output" / "fopi_11d_master_bayesian"
RUNS_DIR = OUT_DIR / "runs"
ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR

ENERGIES = [400, 600, 1000, 1500]
NEV_C2 = 100
MN = 0.9389187
W_V1 = 0.25
NU_HI_FIXED = 3.08
P0_NU_FIXED = 0.74

BOUNDS_11D = np.array([
    [145.0, 250.0],   # 0: K0 [MeV]
    [-520.0, -180.0], # 1: Q0 [MeV]
    [0.0, 34.0],      # 2: A_step [MeV]
    [1.85, 2.75],     # 3: u_t
    [0.07, 0.24],     # 4: w_t
    [0.72, 0.90],     # 5: m*_0 / m_N
    [0.36, 0.88],     # 6: Lambda_0 [GeV/c]
    [0.05, 0.85],     # 7: kappa_md
    [-0.25, 0.25],    # 8: beta_Lambda
    [1.00, 2.50],     # 9: nu_lo
    [0.15, 0.85],     # 10: p0_gmat [GeV/c]
], dtype=float)

NAMES_11D = ["K0", "Q0", "A_step", "u_t", "w_t", "mstar0", "Lam0", "kappa_md", "beta_Lam", "nu_lo", "p0_gmat"]
LABELS_11D = [
    r"$K_0$", r"$Q_0$", r"$A_{\mathrm{step}}$", r"$u_t$", r"$w_t$",
    r"$m^*_0/m_N$", r"$\Lambda_0$", r"$\kappa_{\mathrm{md}}$", r"$\beta_\Lambda$",
    r"$\nu_{\mathrm{lo}}$", r"$p_{0,\mathrm{G}}$",
]


def eval_snm_11d(surr: Fast8DEosSurrogate, th11: np.ndarray, u_g: np.ndarray):
    K0, Q0, A_step, ut, wt, ms, lam0, kap, bl = [float(x) for x in th11[:9]]
    cmd = float(surr.cmd_batch_gev(np.array([ms]), np.array([lam0]))[0])
    u_k = np.linspace(0.45, 3.20, 138)
    ek_k = surr._e_kmp_mat(u_k, np.array([cmd]), np.array([lam0]), np.array([kap]), np.array([bl]))[0]
    ek_spl = CubicSpline(u_k, gaussian_filter1d(ek_k, sigma=0.8, mode="nearest"))

    def e_ex(u):
        if A_step <= 1.0e-4:
            return np.zeros_like(u, dtype=float)
        z = (u - ut) / wt
        z0 = -ut / wt
        sp = np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50.0, 30.0))))
        sp0 = math.log1p(math.exp(max(z0, -50.0)))
        return (A_step * 1e-3) * wt * (sp - sp0)

    h = 2.0e-3
    u5 = np.array([1.0 - 2 * h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2 * h])
    ev = surr._e_kmp_mat(u5, np.array([cmd]), np.array([lam0]), np.array([kap]), np.array([bl]))[0] + e_ex(u5)
    e0 = ev[2]
    d1 = (-ev[4] + 8 * ev[3] - 8 * ev[1] + ev[0]) / (12 * h)
    d2 = (-ev[4] + 16 * ev[3] - 30 * e0 + 16 * ev[1] - ev[0]) / (12 * h * h)
    d3 = (ev[4] - 2 * ev[3] + 2 * ev[1] - ev[0]) / (2 * h**3)
    r0, r1 = -0.0160 - e0, -d1
    r2, r3 = (K0 * 1e-3) / 9.0 - d2, (Q0 * 1e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4

    e_gev = ek_spl(u_g) + e_ex(u_g) + c1 * u_g + c2 * (u_g ** (4.0 / 3.0)) + c3 * (u_g**2) + c4 * (u_g**3)
    eps = RHO0 * u_g * (MN + e_gev) * 1e3
    p_mev = RHO0 * (u_g**2) * np.gradient(e_gev * 1e3, u_g)
    cs2 = np.gradient(p_mev, u_g) / np.maximum(np.gradient(eps, u_g), 1e-6)
    mask_sup = (u_g >= 1.02) & (u_g <= 2.95)
    ok = bool(np.all(cs2[mask_sup] > 0.005) and np.all(cs2[mask_sup] < 0.995) and np.all(p_mev[u_g >= 1.05] > 0.0))
    return e_gev, p_mev, cs2, ok


def build_or_load_design(surr: Fast8DEosSurrogate, n_pts: int = 120) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    des_fp = OUT_DIR / "design_11d_master.json"
    if des_fp.exists():
        return json.load(open(des_fp, "r", encoding="utf-8"))

    u_chk = np.linspace(0.50, 3.05, 110)
    anchors = [
        [225.0, -415.0, 12.0, 2.74, 0.11, 0.794, 0.650, 0.558, -0.121, 2.15, 0.65],  # Unified Best Model
        [185.0, -380.0, 18.0, 2.45, 0.13, 0.810, 0.550, 0.350,  0.000, 1.80, 0.65],  # Soft -> Peak moderate MDI
        [212.0, -270.0,  0.0, 2.35, 0.14, 0.815, 0.445, 0.109,  0.053, 1.40, 0.25],  # Smooth polynomial baseline
        [167.0, -350.0, 22.0, 2.55, 0.12, 0.860, 0.505, 0.300,  0.000, 1.15, 0.65],  # Low-E soft + peak
    ]
    pts = []
    for a in anchors:
        _, _, _, ok = eval_snm_11d(surr, np.asarray(a), u_chk)
        if ok:
            pts.append(a)
    rng = np.random.default_rng(20261228)
    cand = []
    for _ in range(30000):
        th = BOUNDS_11D[:, 0] + rng.random(11) * (BOUNDS_11D[:, 1] - BOUNDS_11D[:, 0])
        _, _, _, ok = eval_snm_11d(surr, th, u_chk)
        if ok:
            cand.append(th)
        if len(cand) >= 2400:
            break
    cand = np.asarray(cand, dtype=float)
    span = BOUNDS_11D[:, 1] - BOUNDS_11D[:, 0]
    while len(pts) < n_pts:
        sel = np.asarray(pts, dtype=float)
        dmin = np.min(np.linalg.norm((cand[:, None, :] - sel[None, :, :]) / span, axis=2), axis=1)
        pts.append(cand[int(np.argmax(dmin))].tolist())

    design = []
    for i, th in enumerate(pts):
        cmd_mev = float(surr.cmd_batch_gev(np.array([th[5]]), np.array([th[6]]))[0]) * 1e3
        design.append({
            "id": i,
            "tag": f"m{i:03d}",
            "theta11": [round(float(x), 4) for x in th],
            "cmd_mev": round(cmd_mev, 3),
        })
    json.dump(design, open(des_fp, "w", encoding="utf-8"), indent=2)
    print(f"Created {len(design)}-point causal 11D master LHS design -> {des_fp}", flush=True)
    return design


def run_one_job(pt: dict, elab: int, seed: int) -> tuple[str, int, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = pt["tag"]
    grid_json = RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json"
    if grid_json.exists() and grid_json.stat().st_size > 1000:
        return tag, elab, 0.0, True

    K0, Q0, A_step, ut, wt, ms, lam0, kap, bl, nu_lo, p0_g = pt["theta11"]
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
        "--k0-mev", f"{K0:.3f}", "--q0-mev", f"{Q0:.3f}",
        "--eos-step-mev", f"{A_step:.3f}", "--eos-step-ut", f"{ut:.4f}", "--eos-step-wt", f"{wt:.4f}",
        "--eos-conformal-uc", "0.0",
        "--cmd-mev", f"{pt['cmd_mev']:.3f}", "--lam-md-gev", f"{lam0:.4f}",
        "--md-sat-kappa", f"{kap:.4f}", "--md-lam-beta", f"{bl:.4f}",
        "--esym-mev", f"{b7.FIXED_ESYM:.3f}", "--lsym-mev", f"{b7.FIXED_L:.2f}",
        "--ksym-mev", f"{b7.FIXED_KSYM:.2f}", "--md-iso-mev", f"{b7.FIXED_MISO:.3f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on",
        "--xs-screen-nu", f"{nu_lo:.4f}",
        "--xs-screen-nu-hi", f"{NU_HI_FIXED:.4f}",
        "--xs-screen-p0-gev", f"{P0_NU_FIXED:.4f}",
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


class GP11D:
    """Fast vectorized Matern-5/2 GP emulator over 11D normalized unit cube."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, nug: float = 0.006):
        self.X = (X_raw - BOUNDS_11D[:, 0]) / (BOUNDS_11D[:, 1] - BOUNDS_11D[:, 0])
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
            return 0.5 * (float(self.yn @ np.linalg.solve(K, self.yn)) + logdet) + 0.08 * float(np.sum((hp[1:1 + d] - 0.5) ** 2))

        p0 = [0.0] + [0.5] * d + [-2.3]
        bnds = [(-3.0, 2.0)] + [(-0.3, 2.4)] * d + [(-6.0, -0.5)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 60})
        hp = res.x
        self.sf2 = math.exp(2.0 * hp[0])
        self.ls = np.exp(hp[1:1 + d])
        self.sn2 = math.exp(2.0 * hp[1 + d])
        K = kern(self.X, self.X, self.ls, self.sf2) + np.diag(np.full(len(self.X), self.nug + self.sn2))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.yn))

    def predict(self, X_new: np.ndarray):
        Xn = (np.atleast_2d(X_new) - BOUNDS_11D[:, 0]) / (BOUNDS_11D[:, 1] - BOUNDS_11D[:, 0])
        diff = (Xn[:, None, :] - self.X[None, :, :]) / self.ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        s5 = math.sqrt(5.0) * r
        Ks = self.sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1e-8, self.sf2 - np.sum(v * v, axis=0)) * (self.y_std ** 2)
        return mu, var


def run_mcmc_11d(surr, gps, y_exp, e_exp, weights, s2_per_obs, mask_obs, seed=42, n_walkers=44, n_steps=850, burn=300):
    u_chk = np.linspace(0.50, 3.05, 100)
    idx_125 = np.argmin(np.abs(u_chk - 1.25))
    idx_150 = np.argmin(np.abs(u_chk - 1.50))

    active_idx = np.where(mask_obs & (weights > 0.0))[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_per_obs[active_idx]
    s2_a = s2_per_obs[active_idx]
    w_a = weights[active_idx]

    def log_post(th: np.ndarray) -> float:
        if np.any(th < BOUNDS_11D[:, 0]) or np.any(th > BOUNDS_11D[:, 1]):
            return -np.inf
        _, p_snm, _, ok = eval_snm_11d(surr, th, u_chk)
        if not ok:
            return -np.inf
        lp = -0.5 * ((p_snm[idx_125] - 0.8) / 0.65) ** 2 - 0.5 * ((p_snm[idx_150] - 2.6) / 1.35) ** 2
        lp += -0.5 * ((th[5] - 0.80) / 0.06) ** 2
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th)
            tot_v = e2_e[k] + float(var[0]) * s2_a[k]
            chi2 += w_a[k] * (((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v))
        return lp - 0.5 * chi2

    rng = np.random.default_rng(seed)
    walkers = []
    for _ in range(12000):
        c = BOUNDS_11D[:, 0] + rng.random(11) * (BOUNDS_11D[:, 1] - BOUNDS_11D[:, 0])
        if np.isfinite(log_post(c)):
            walkers.append(c)
            if len(walkers) == n_walkers:
                break
    W = np.array(walkers, dtype=float)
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
            if np.isfinite(lp_p) and math.log(rng.random()) < 10.0 * math.log(z) + lp_p - lp_w[i]:
                W[i] = prop
                lp_w[i] = lp_p
                acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            samples.append(W.copy())
    ch = np.vstack(samples)
    print(f"MCMC 11D Master done: {len(ch)} draws, acc={acc/tot:.2f}", flush=True)
    return ch


def build_beta_eos_superhigh_conformal_11d(surr: Fast8DEosSurrogate, th11: np.ndarray, du_relax: float = 1.65):
    K0, Q0, A_step, ut, wt, ms, lam0, kap, bl = [float(x) for x in th11[:9]]
    u_core = np.linspace(0.50, 3.00, 101)
    e_snm_gev, _, _, _ = eval_snm_11d(surr, th11, u_core)
    e_snm_mev = e_snm_gev * 1e3

    th8_sym = np.array([[K0, Q0, ms, lam0, kap, bl, b7.FIXED_L, b7.FIXED_KSYM]], dtype=float)
    esym_mev, _ = surr.eval_esym_batch(th8_sym, u_core)
    esym_mev = np.maximum(esym_mev[0], 2.0)

    n_core = RHO0 * u_core
    du = float(u_core[1] - u_core[0])
    lo, hi = np.full(len(u_core), 1e-5), np.full(len(u_core), 0.45)
    for _ in range(28):
        xp = 0.5 * (lo + hi); d = 1.0 - 2.0 * xp
        mu_hat = 4.0 * d * esym_mev + 1.2933
        ne, _, _ = lepton_eps_p_n(mu_hat, ME_MEV)
        nm, _, _ = lepton_eps_p_n(mu_hat, MMU_MEV)
        f_cn = xp * n_core - (ne + nm)
        hi = np.where(f_cn > 0.0, xp, hi)
        lo = np.where(f_cn <= 0.0, xp, lo)
    xp_eq = 0.5 * (lo + hi); d_eq = 1.0 - 2.0 * xp_eq
    mu_eq = 4.0 * d_eq * esym_mev + 1.2933
    _, eps_e, _ = lepton_eps_p_n(mu_eq, ME_MEV)
    _, eps_m, _ = lepton_eps_p_n(mu_eq, MMU_MEV)

    eps_core = n_core * (MN_MEV + e_snm_mev + esym_mev * (d_eq**2)) + eps_e + eps_m
    p_core = (n_core**2) * np.gradient(eps_core / n_core, RHO0 * du, edge_order=2)
    dp_dn = np.gradient(p_core, RHO0 * du)
    cs2_core = np.clip(np.gradient(p_core, edge_order=2) / np.maximum(np.gradient(eps_core, edge_order=2), 1e-6), 0.01, 0.99)

    n_cr, e_cr, p_cr = CRUST_TABLE[:, 0], CRUST_TABLE[:, 1], CRUST_TABLE[:, 2]
    n0_br, e0_br, p0_br = float(n_cr[-1]), float(e_cr[-1]), float(p_cr[-1])
    j0 = 2
    while j0 < len(u_core) - 10 and (p_core[j0] <= 1.25 * p0_br or np.any(dp_dn[j0:] <= 0.05)):
        j0 += 1
    n1_br = float(n_core[j0]); p1_br = max(float(p_core[j0]), 1.35 * p0_br)
    gam = math.log(p1_br / p0_br) / math.log(n1_br / n0_br)
    n_br = np.linspace(n0_br, n1_br, 10)[1:-1]
    p_br = p0_br * ((n_br / n0_br) ** gam)
    eb_br = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n_br / n0_br) ** (gam - 1.0)) - 1.0)
    eb_t1 = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n1_br / n0_br) ** (gam - 1.0)) - 1.0)
    e_br = n_br * eb_br
    de_shift = eb_t1 - float(eps_core[j0] / n1_br)

    n_c_use = n_core[j0:]
    p_c_use = np.maximum.accumulate(np.maximum(p_core[j0:], p1_br))
    e_c_use = eps_core[j0:] + n_c_use * de_shift

    c0 = float(cs2_core[-1])
    s0 = float(np.clip((cs2_core[-1] - cs2_core[-9]) / (u_core[-1] - u_core[-9]), 0.0, 0.85))
    u_hi = np.linspace(3.03, 8.50, 185)
    dn_hi = RHO0 * float(u_hi[1] - u_hi[0])
    e_hi = np.zeros(len(u_hi)); p_hi = np.zeros(len(u_hi)); cs2_hi = np.zeros(len(u_hi))
    ep, pr, npv = float(e_c_use[-1]), float(p_c_use[-1]), float(n_c_use[-1])
    for k, uh in enumerate(u_hi):
        du_h = float(uh - 3.00)
        cs2_h = (1.0 / 3.0) + ((c0 - 1.0 / 3.0) + s0 * du_h) * math.exp(-((du_h / du_relax) ** 2))
        cs2_h = min(0.99, max(0.08, cs2_h))
        cs2_hi[k] = cs2_h
        nh = RHO0 * float(uh)
        h1 = (ep + pr) / npv
        em = ep + 0.5 * dn_hi * h1; pm = pr + 0.5 * dn_hi * cs2_h * h1
        hm = (em + pm) / (0.5 * (npv + nh))
        ep += dn_hi * hm; pr += dn_hi * cs2_h * hm; npv = nh
        e_hi[k] = ep; p_hi[k] = pr

    n_all = np.concatenate([n_cr, n_br, n_c_use, RHO0 * u_hi])
    e_all = np.concatenate([e_cr, e_br, e_c_use, e_hi])
    p_all = np.concatenate([p_cr, p_br, p_c_use, p_hi])
    u_cs = np.concatenate([u_core, u_hi])
    cs2_all = np.concatenate([cs2_core, cs2_hi])
    return n_all, e_all, p_all, u_cs, cs2_all


def main():
    surr = Fast8DEosSurrogate()
    design = build_or_load_design(surr, n_pts=120)

    jobs = []
    seed = 110001
    for pt in design:
        for elab in ENERGIES:
            jobs.append((pt, elab, seed))
            seed += 11

    t0 = time.time()
    n_done = 0
    n_ran = 0
    print(f"=== Launching {len(jobs)} Master 11D GPU Jobs (120 pts x 4 energies [0.4,0.6,1.0,1.5], nev={NEV_C2}, workers=2) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *j) for j in jobs]
        for f in as_completed(futs):
            tag, elab, dt_s, cached = f.result()
            n_done += 1
            if not cached:
                n_ran += 1
            if (not cached and n_done % 8 == 0) or n_done == len(jobs) or (cached and n_done % 40 == 0):
                wall = (time.time() - t0) / 60.0
                eta = (wall / max(1, n_ran)) * (len(jobs) - n_done) if n_ran > 0 else 0.0
                print(f"[{n_done:3d}/{len(jobs)}] {tag}_{elab:04d} ({dt_s:5.1f}s{' cached' if cached else ''}) | wall {wall:5.1f}m | ETA {eta:5.1f}m", flush=True)

    fopi_all = json.load(open(b7.FOPI_JSON, "r", encoding="utf-8"))["data"]
    fopi_v2y = json.load(open(v2y_mod.FOPI_V2Y_JSON, "r", encoding="utf-8"))["data"]

    exp_map = {}
    for elab in ENERGIES:
        fe = fopi_all[str(elab)]
        for sp in ("p", "d", "A3", "4He"):
            pts = [pt for pt in fe["v1_y0"][sp] if abs(float(pt["y0"])) <= 0.46]
            ya = np.array([float(pt["y0"]) for pt in pts]); va = np.array([float(pt["v1"]) for pt in pts])
            ea = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.005)
            X = np.column_stack([ya, ya**3]); W = np.diag(1.0 / (ea**2))
            cov = np.linalg.inv(X.T @ W @ X); coef = cov @ (X.T @ W @ va)
            val = float(coef[0]); err = math.hypot(float(np.sqrt(cov[0, 0])), 0.15 * abs(val))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))
        fv = fopi_v2y[str(elab)]
        for sp in ("p", "d", "4He"):
            pts_y = [q for q in fv[sp] if abs(float(q["y0"])) <= 0.85]
            for q in pts_y[::2]:
                y0 = round(float(q["y0"]), 3)
                exp_map[("v2y", elab, sp, y0)] = (float(q["v2"]), max(float(q["err"]), 0.008))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta11"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            gj = RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json"
            obs_i.update(b7.extract_observables(gj, elab, fopi_all[str(elab)]))
            obs_i.update(v2y_mod.extract_v2_y0_obs(gj, elab, fopi_v2y[str(elab)]))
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

    print(f"Training {len(keys)} 11D GP emulators on 120 design points...", flush=True)
    gps = [GP11D(X_des, Y_des[:, j], nug=0.025 if keys[j][0] == "v1" else 0.006) for j in range(len(keys))]

    w_v2heavy = np.where(is_v1, W_V1, 1.0)
    def birge_per_energy(mask, w):
        s2_obs = np.ones(len(keys), dtype=float)
        parts = []
        for elab in ENERGIES:
            m = mask & (w > 0.0) & (elab_arr == elab)
            num = np.sum(w[m][None, :] * (((Y_des[:, m] - y_exp[m]) / e_exp[m]) ** 2), axis=1)
            s2_e = max(1.0, float(np.min(num) / np.sum(w[m])))
            s2_obs[elab_arr == elab] = s2_e
            parts.append(f"{elab}:{s2_e:.2f}")
        return s2_obs, ", ".join(parts)

    s2_c, txt_c = birge_per_energy(is_cluster, w_v2heavy)
    s2_f, txt_f = birge_per_energy(is_all, w_v2heavy)
    print(f"Per-energy Birge s^2 | Clusters: [{txt_c}] | Full: [{txt_f}]", flush=True)

    ch_c = run_mcmc_11d(surr, gps, y_exp, e_exp, w_v2heavy, s2_c, is_cluster, seed=5001)
    ch_f = run_mcmc_11d(surr, gps, y_exp, e_exp, w_v2heavy, s2_f, is_all, seed=5102)
    np.save(OUT_DIR / "mcmc11d_master_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc11d_master_full.npy", ch_f)

    def summarize(name, ch):
        print(f"\n=== 11D Master Posterior ({len(keys)} obs, 4 energies): {name} ===")
        for d, nm in enumerate(NAMES_11D):
            l, m, h = np.percentile(ch[:, d], [16, 50, 84])
            print(f"  {nm:9s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")
        print(f"  P(A_step > 5 MeV) = {100.0*float(np.mean(ch[:, 2] > 5.0)):.1f}%")

    summarize("Clusters-Only", ch_c)
    summarize("Full p+Clusters", ch_f)

    # 1. 11D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(11, 11, figsize=(15.5, 15.5))
    fig_c.subplots_adjust(left=0.055, right=0.988, top=0.975, bottom=0.055, wspace=0.06, hspace=0.06)
    for i in range(11):
        for j in range(11):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off"); continue
            if i == j:
                bins = np.linspace(BOUNDS_11D[i, 0], BOUNDS_11D[i, 1], 20)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.3, ls="--")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.5)
                ax.set_yticks([]); ax.set_xlim(BOUNDS_11D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$" if i >= 3 else f"${m:.0f}^{{+{h-m:.0f}}}_{{-{m-l:.0f}}}$", fontsize=6.5, pad=2.0)
            else:
                ax.scatter(ch_f[::10, j], ch_f[::10, i], s=1.2, color="#1e3a8a", alpha=0.14, rasterized=True)
                ax.scatter(ch_c[::8, j], ch_c[::8, i], s=1.5, color="#15803d", alpha=0.20, rasterized=True)
                ax.set_xlim(BOUNDS_11D[j]); ax.set_ylim(BOUNDS_11D[i])
            fig_mod.style_aps_ax(ax, square=True)
            ax.tick_params(labelsize=6.0)
            if i < 10: ax.set_xticklabels([])
            else: ax.set_xlabel(LABELS_11D[j], fontsize=7.6)
            if j > 0 or i == 0: ax.set_yticklabels([])
            else: ax.set_ylabel(LABELS_11D[i], fontsize=7.6)
    fig_c.legend(handles=[
        Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only (11D Master, 120 pts, 4 energies)"),
        Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters (11D Master, 120 pts, 4 energies)"),
    ], loc="upper right", bbox_to_anchor=(0.97, 0.965), frameon=False, fontsize=10.5)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_11d_master_corner.png", dpi=220)
    plt.close(fig_c)

    # 2. EoS + c_s^2 -> 1/3 at super-large density + sigma_med/sigma_vac + Neutron-Star M-R
    rng = np.random.default_rng(77)
    u_g = np.linspace(0.50, 3.10, 140)
    sub_c = ch_c[rng.choice(len(ch_c), 120, replace=False)]
    sub_f = ch_f[rng.choice(len(ch_f), 120, replace=False)]
    p_c_m = np.array([eval_snm_11d(surr, th, u_g)[1] for th in sub_c])
    p_f_m = np.array([eval_snm_11d(surr, th, u_g)[1] for th in sub_f])

    pc_grid = np.geomspace(0.42, 1150.0, 46)
    M_b = np.linspace(0.20, 2.55, 235)
    def run_tov_11d(sub, name):
        R_mat = np.full((len(sub), len(M_b)), np.nan)
        cs_list, Mmax, R14, R20, L14, nc_l = [], [], [], [], [], []
        n_ok = 0
        for idx, th in enumerate(sub):
            na, ea, pa, ucs, csa = build_beta_eos_superhigh_conformal_11d(surr, th, du_relax=1.65)
            cs_list.append(csa)
            wt = (idx < 60)
            Ma, Ra, La, nca = solve_mr_sequence(na, ea, pa, pc_grid, with_tidal=wt)
            if len(Ma) < 5: continue
            im = int(np.argmax(Ma)) + 1
            Mv, Rv, Lv, ncv = Ma[:im], Ra[:im], La[:im], nca[:im]
            if Mv[-1] < 0.5: continue
            n_ok += 1
            Mmax.append(float(Mv[-1])); nc_l.append(float(ncv[-1]))
            if Mv[-1] >= 1.40:
                R14.append(float(np.interp(1.40, Mv, Rv)))
                if wt: L14.append(float(np.interp(1.40, Mv, Lv)))
            if Mv[-1] >= 2.00:
                R20.append(float(np.interp(2.00, Mv, Rv)))
            ok = (M_b >= Mv[0]) & (M_b <= Mv[-1])
            if np.any(ok): R_mat[idx, ok] = np.interp(M_b[ok], Mv, Rv)
        def fq(arr):
            if len(arr) < 5: return f"N={len(arr)}"
            l, m, h = np.percentile(arr, [16, 50, 84])
            return f"{m:.2f} (+{h-m:.2f}/-{m-l:.2f})"
        print(f"[TOV 11D {name}] M_TOV={fq(Mmax)} M_sun (n_c={np.median(nc_l):.2f} n0, P>=2.01={100*np.mean(np.asarray(Mmax)>=2.01):.1f}%) | R1.4={fq(R14)} km | R2.0={fq(R20)} km | Lam1.4={fq(L14)}", flush=True)
        return ucs, np.asarray(cs_list), R_mat, n_ok

    u_cs, cs_c, R_c, nok_c = run_tov_11d(sub_c, "Clusters-Only")
    _, cs_f, R_f, nok_f = run_tov_11d(sub_f, "Full p+Clusters")

    fig_p, axes_p = plt.subplots(2, 2, figsize=(9.8, 9.2))
    fig_p.subplots_adjust(left=0.09, right=0.98, top=0.96, bottom=0.08, wspace=0.24, hspace=0.22)

    # (a) P_SNM
    ax = axes_p[0, 0]
    u_dan = np.array([2.0, 2.5, 3.0, 3.5, 4.0])
    ax.fill_between(u_dan, [10, 22, 42, 72, 110], [21, 46, 88, 145, 215], color="#d1d5db", alpha=0.55, label="Danielewicz (2002)")
    ax.fill_between(u_g, np.percentile(p_c_m, 16, axis=0), np.percentile(p_c_m, 84, axis=0), color="#16a34a", alpha=0.28)
    ax.plot(u_g, np.median(p_c_m, axis=0), color="#15803d", lw=2.0, label="Clusters-Only (68% CI)")
    ax.fill_between(u_g, np.percentile(p_f_m, 16, axis=0), np.percentile(p_f_m, 84, axis=0), color="#2563eb", alpha=0.18)
    ax.plot(u_g, np.median(p_f_m, axis=0), color="#1e3a8a", ls="--", lw=1.8, label="Full $p+$Clusters")
    ax.set_xlim(0.5, 3.10); ax.set_ylim(0, 125)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\mathrm{SNM}}$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    # (b) beta-eq c_s^2 -> 1/3 at super-large density
    ax = axes_p[0, 1]
    ax.axhline(1.0 / 3.0, color="0.45", ls=":", lw=1.0, label=r"$c_s^2/c^2 = 1/3$")
    ax.fill_between(u_cs, np.percentile(cs_c, 16, axis=0), np.percentile(cs_c, 84, axis=0), color="#16a34a", alpha=0.25)
    ax.plot(u_cs, np.median(cs_c, axis=0), color="#15803d", lw=2.0, label="Clusters-Only")
    ax.fill_between(u_cs, np.percentile(cs_f, 16, axis=0), np.percentile(cs_f, 84, axis=0), color="#2563eb", alpha=0.18)
    ax.plot(u_cs, np.median(cs_f, axis=0), color="#1e3a8a", ls="--", lw=1.8, label="Full $p+$Clusters")
    ax.set_xlim(0.5, 7.0); ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$c_s^2 / c^2$ ($\beta$-eq. matter)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.08, 0.92))

    # (c) In-medium cross-section ratio vs p_cm
    ax = axes_p[1, 0]
    p_g = np.linspace(0.20, 1.15, 100)
    for u_val, col, lbl in [(1.0, "#15803d", r"$n_B = 1.0\,n_0$"), (2.0, "#1e3a8a", r"$n_B = 2.0\,n_0$")]:
        rm_c = np.array([xs4.eval_sigma_ratio([th[9], NU_HI_FIXED, P0_NU_FIXED, th[10]], np.full_like(p_g, u_val), p_g) for th in sub_c])
        ax.fill_between(p_g, np.percentile(rm_c, 16, axis=0), np.percentile(rm_c, 84, axis=0), color=col, alpha=0.22)
        ax.plot(p_g, np.median(rm_c, axis=0), color=col, lw=2.0, label=lbl)
    ax.axhline(1.0, color="0.5", ls=":", lw=0.9)
    ax.set_xlim(0.20, 1.15); ax.set_ylim(0.15, 1.08)
    ax.set_xlabel(r"$p_{\mathrm{cm}}$ [GeV/$c$]"); ax.set_ylabel(r"$\sigma_{\mathrm{med}} / \sigma_{\mathrm{vac}}$")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.10, 0.90))

    # (d) Neutron-star M-R
    ax = axes_p[1, 1]
    m_gr = np.linspace(0.0, 2.70, 80)
    r_caus = 2.90 * R_SCHW_SUN_KM * m_gr
    ax.fill_betweenx(m_gr, 8.5, r_caus, color="0.87", zorder=1)
    ax.plot(r_caus, m_gr, color="0.52", lw=0.95, zorder=2)
    ax.axhspan(2.08 - 0.07, 2.08 + 0.07, color="#fde68a", alpha=0.45, zorder=1)
    obs_c = [
        (11.90, 1.400, 2 * 0.85, 2 * 0.160, "#0284c7", "GW170817"),
        (12.71, 1.340, 2 * 1.15, 2 * 0.150, "#0d9488", "PSR J0030"),
        (11.36, 1.418, 2 * 0.79, 2 * 0.044, "#7c3aed", "PSR J0437"),
        (12.49, 2.072, 2 * 1.08, 2 * 0.067, "#ea580c", "PSR J0740"),
    ]
    for rc, mc, wr, hm, col, _ in obs_c:
        ax.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor=col, alpha=0.14, edgecolor="none", zorder=2))
        ax.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor="none", edgecolor=col, lw=1.05, zorder=3.5))
    for Rm, nok, col, fc, ls in [(R_c, nok_c, "#15803d", "#16a34a", "-"), (R_f, nok_f, "#1e3a8a", "#2563eb", "--")]:
        cnt = np.sum(np.isfinite(Rm), axis=0)
        mask = cnt >= max(8, int(round(0.25 * max(1, nok))))
        mu = M_b[mask]
        r_lo = gaussian_filter1d(np.nanpercentile(Rm[:, mask], 16.0, axis=0), sigma=1.4, mode="nearest")
        r_med = gaussian_filter1d(np.nanpercentile(Rm[:, mask], 50.0, axis=0), sigma=1.4, mode="nearest")
        r_hi = gaussian_filter1d(np.nanpercentile(Rm[:, mask], 84.0, axis=0), sigma=1.4, mode="nearest")
        ax.fill_betweenx(mu, r_lo, r_hi, color=fc, alpha=0.22, lw=0.0, zorder=2.8)
        ax.plot(r_med, mu, color=col, ls=ls, lw=2.0, zorder=4.5)
    ax.set_xlim(9.0, 15.6); ax.set_ylim(0.20, 2.55)
    ax.set_xlabel(r"$R$ [km]"); ax.set_ylabel(r"$M$ [$M_\odot$]")
    obs_h = [Patch(facecolor=c, edgecolor=c, alpha=0.26, lw=0.9, label=l) for *_, c, l in obs_c]
    ax.legend(handles=obs_h, frameon=False, loc="lower left", fontsize=7.5, ncol=2)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.86, 0.92))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_p.savefig(d / "fopi_11d_master_eos_mdi_xs_mr.png", dpi=260)
    plt.close(fig_p)

    # 3. 4-energy v2(u_t0) and v2(y0)
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sub_pp = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    sub_ppf = ch_f[rng.choice(len(ch_f), 80, replace=False)]

    fig_u, axes_u = plt.subplots(1, 4, figsize=(14.0, 3.8), sharey=True)
    fig_u.subplots_adjust(left=0.06, right=0.988, top=0.86, bottom=0.16, wspace=0.14)
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, elab in enumerate(ENERGIES):
        ax = axes_u[ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(ux, [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                        fmt=mk, ms=4.0, color=scol, mfc="white", mew=1.1, capsize=1.5, lw=0.85)
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None: continue
                mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
                ux_v.append(u0); lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84)); med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.35)
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0: ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({chr(97+ci)}) {elab/1000:.1f} $A$GeV", tag_xy=(0.50, 0.93))
    hu = [Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ms=4.5, lw=1.8, label=lb) for _, lb, col, mk in sp_v2]
    hu += [Line2D([0], [0], color="0.2", ls="-", lw=1.9, label="Clusters-Only (68% CI)"), Line2D([0], [0], color="0.2", ls="--", lw=1.4, label="Full $p+$Clusters")]
    fig_u.legend(handles=hu, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.985), frameon=False, fontsize=8.4)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_u.savefig(d / "fopi_11d_master_v2_ut0_4energies.png", dpi=260)
    plt.close(fig_u)

    fig_y, axes_y = plt.subplots(1, 4, figsize=(14.0, 3.8), sharey=True)
    fig_y.subplots_adjust(left=0.06, right=0.988, top=0.86, bottom=0.16, wspace=0.14)
    sp_y = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]
    for ci, elab in enumerate(ENERGIES):
        ax = axes_y[ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--"); ax.axvline(0.0, color="0.70", lw=0.65, ls=":")
        for sp, lbl_s, scol, mk in sp_y:
            ep = [q for q in fopi_v2y[str(elab)][sp] if abs(q["y0"]) <= 1.02]
            ax.errorbar([q["y0"] for q in ep], [q["v2"] for q in ep], yerr=[q["err"] for q in ep],
                        fmt=mk, ms=4.0, color=scol, mfc="white", mew=1.1, capsize=1.4, lw=0.85, zorder=5)
            fit_ks = sorted([k for k in keys if k[0] == "v2y" and k[1] == elab and k[2] == sp], key=lambda x: x[3])
            yx, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for k in fit_ks:
                j = key_to_idx[k]
                mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
                yx.append(k[3]); lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84)); med_f.append(np.median(mf))
            if yx:
                ax.fill_between(yx, lo_c, hi_c, color=scol, alpha=0.18, zorder=3)
                ax.plot(yx, med_c, color=scol, lw=1.9, zorder=4)
                ax.plot(yx, med_f, color=scol, lw=1.35, ls="--", zorder=4)
        ax.set_xlim(-1.02, 1.02); ax.set_ylim(-0.18, 0.34)
        ax.set_xlabel(r"$y_0$")
        if ci == 0: ax.set_ylabel(r"$v_2(y_0)$ ($u_{t0} > 0.4$)")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=f"({chr(97+ci)}) {elab/1000:.1f} $A$GeV", tag_xy=(0.50, 0.93))
    hy = [Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ms=4.5, lw=1.8, label=lb) for _, lb, col, mk in sp_y]
    hy += [Line2D([0], [0], color="0.2", ls="-", lw=1.9, label="Clusters-Only (68% CI)"), Line2D([0], [0], color="0.2", ls="--", lw=1.4, label="Full $p+$Clusters")]
    fig_y.legend(handles=hy, loc="upper center", ncol=5, bbox_to_anchor=(0.52, 0.985), frameon=False, fontsize=8.4)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_y.savefig(d / "fopi_11d_master_v2_y0_4energies.png", dpi=260)
    plt.close(fig_y)
    print("ALL 11D MASTER FIGURES SAVED!", flush=True)


if __name__ == "__main__":
    main()
