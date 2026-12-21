#!/usr/bin/env python3
"""
Unweighted (omega_j = 1) 4D Isovector Bayesian Inference & APS Square-Panel Figure Suite
for SpiRIT Sn+Sn Charged-Pion Spectral Ratios at E_lab/A = 270 MeV (b < 3.0 fm, theta_CM < 90 deg):
  theta_iso = (E_sym,0 [MeV], L [MeV], K_sym [MeV], Delta m*_np / delta)
anchored to the Unweighted (omega_j = 1) FOPI 8D Isoscalar Posterior Median.

Method:
  - Extracts smooth physical Coulomb-regularized Poisson-MLE pion transverse-momentum spectra
    dM(pi+-)/dp_T strictly within the SpiRIT forward CM hemisphere (theta_CM < 90 deg, p_z^CM > 0)
    from all 36 completed 4D QMD CTRP particle tables.
  - Trains a joint log-ratio Universal Kriging emulator (`MultiOutputUK4D`: linear trend + shared-
    lengthscale ARD Matern-5/2 GP with REML variance profiling and heteroscedastic 1/N_ev nugget)
    so every predicted SR(p_T) and DR(p_T) curve is C^infinity smooth across p_T with zero kinks.
  - Evaluates strictly UNWEIGHTED likelihoods (omega_j = 1.0 on every active target, weighted only
    by 1 / sigma_j^2 with empirical Birge discrepancy calibration):
      1. High-p_T + DR Unweighted Fit (Estee et al. PRL 2021 p_T > 200 MeV/c SR_132+124 & SR_108+112
         + p_T >= 100 MeV/c DR(p_T), 15 targets, omega_j = 1.0) with nuclear-mass E_sym,0 prior
         (32.5 +- 2.0 MeV) and flat prior on (L, K_sym, Delta m*_np / delta)
      2. Pure Flat-Prior Unweighted Fit (100% uniform box prior across all 4 parameters, omega_j = 1.0)
      3. Double-Ratio-Only Unweighted Fit (7-point DR(p_T) + Jhang DR_tot, 8 targets, omega_j = 1.0)

Outputs (APS 1:1 square panels, inward ticks on all 4 sides, Computer Modern serif):
  1. spirit_4d_unweighted_corner.png
  2. spirit_pion_sr_dr_spectra.png
  3. spirit_esym_vs_fopi_unweighted.png
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spirit_4d")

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

from fopi_8d_mdi_surrogate import FOPI_8D_DIR, Fast8DEosSurrogate
from hades_eos_utils import save_fig
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_spirit_4d_lhs_gpu import (
    BOUNDS_4D_ISO,
    EXP_JSON,
    OUT_DIR,
    PARAM_LABELS_4D,
    PARAM_NAMES_4D,
    RUNS_DIR,
    SMOKE_DIR,
    build_or_load_18_spirit_design,
    eval_exact_qmd_esym_curve,
)
from spirit_sn_sn_utils import PI_MINUS_ID, PI_PLUS_ID, read_ctrp_columns

MPI_MEV = 139.570
FINE_EDGES = np.linspace(0.0, 440.0, 45)
FINE_MID = 0.5 * (FINE_EDGES[:-1] + FINE_EDGES[1:])
FINE_DP = np.diff(FINE_EDGES)


def pt_basis(pt_arr: np.ndarray) -> np.ndarray:
    p = np.asarray(pt_arr, dtype=np.float64)
    x1 = (np.sqrt(MPI_MEV * MPI_MEV + p * p) - MPI_MEV) / 100.0
    x2 = np.log((p + 35.0) / 135.0)
    return np.column_stack([np.ones_like(p), x1, x2])


X_FINE = pt_basis(FINE_MID)


def fit_fwd_poisson_mle(specs: list[dict], sys_tag: str) -> list[dict]:
    """
    Coulomb-regularized Poisson MLE for dM(pi+-)/dp_T strictly within the SpiRIT forward CM
    hemisphere (theta_CM < 90 deg, p_z^CM > 0) across all 18 4D QMD runs.
    Pools the Z_tot = 100 low-p_T Coulomb shape parameter a_2 across the 16,800 forward-hemisphere
    events of each system while fitting per-run (a_0, a_1, a_2) and Fisher covariance.
    """
    pts_m, pts_p, nevs, fwd_tot = [], [], [], []
    for s in specs:
        pid = s["id"]
        fp = (SMOKE_DIR / f"{s['smoke_stem']}_{sys_tag}_final.ctrp"
              if s.get("source") == "smoke" else RUNS_DIR / f"{pid}_{sys_tag}_final.ctrp")
        c = read_ctrp_columns(fp)
        nev = float(c["meta"]["n_events"])
        sp = c["species_id"]
        fwd = c["pz"].astype(np.float64) > 0.0
        pt = 1.0e3 * np.hypot(c["px"].astype(np.float64), c["py"].astype(np.float64))
        pm = pt[fwd & (sp == PI_MINUS_ID)]
        pp = pt[fwd & (sp == PI_PLUS_ID)]
        pts_m.append(pm)
        pts_p.append(pp)
        nevs.append(nev)
        fwd_tot.append((float(len(pm)), float(len(pp)), nev))

    tot_nev = sum(nevs)

    def fit_one(pt_arr: np.ndarray, eff_nev: float, a2_mu=None, a2_sd=0.08, a1_mu=None, a1_sd=0.38):
        cnt, _ = np.histogram(pt_arr, bins=FINE_EDGES)
        cnt = cnt.astype(np.float64)
        base = (FINE_MID / 100.0) * FINE_DP * eff_nev

        def nll(a):
            lam = base * np.exp(np.clip(X_FINE @ a, -20.0, 12.0))
            val = float(np.sum(lam - cnt * np.log(np.maximum(lam, 1.0e-30))))
            if a2_mu is not None:
                val += 0.5 * (((a[2] - a2_mu) / a2_sd) ** 2)
            if a1_mu is not None:
                val += 0.5 * (((a[1] - a1_mu) / a1_sd) ** 2)
            return val

        tot_y = max(float(np.sum(cnt)) / eff_nev, 1.0e-4)
        init_a = np.array([math.log(tot_y / 1.5), -2.6 if a1_mu is None else a1_mu, 0.0 if a2_mu is None else a2_mu])
        res = minimize(nll, init_a, method="BFGS")
        a_hat = res.x
        lam_hat = base * np.exp(X_FINE @ a_hat)
        H = X_FINE.T @ (lam_hat[:, None] * X_FINE)
        if a2_mu is not None:
            H[2, 2] += 1.0 / (a2_sd ** 2)
        if a1_mu is not None:
            H[1, 1] += 1.0 / (a1_sd ** 2)
        cov = np.linalg.inv(H + np.eye(3) * 1.0e-5)
        return a_hat, cov

    a_pool_m, _ = fit_one(np.concatenate(pts_m), tot_nev)
    a_pool_p, _ = fit_one(np.concatenate(pts_p), tot_nev)

    fits = []
    for i in range(len(specs)):
        am, cm = fit_one(pts_m[i], nevs[i], a2_mu=a_pool_m[2], a2_sd=0.08, a1_mu=a_pool_m[1], a1_sd=0.38)
        ap, cp = fit_one(pts_p[i], nevs[i], a2_mu=a_pool_p[2], a2_sd=0.08, a1_mu=a_pool_p[1], a1_sd=0.38)
        nm_f, np_f, _ = fwd_tot[i]
        fits.append({
            "da": am - ap,
            "cda": cm + cp,
            "log_sr_tot": math.log((nm_f + 0.5) / (np_f + 0.5)),
            "log_sr_tot_var": 1.0 / (nm_f + 1.0) + 1.0 / (np_f + 1.0),
        })
    return fits


class MultiOutputUK4D:
    """
    Joint Log-Ratio Universal Kriging (Linear Trend + Shared-Lengthscale ARD Matern-5/2 GP)
    over 4D Isovector space BOUNDS_4D_ISO with REML per-output variance profiling and 1/N_ev
    heteroscedastic CRN nugget scaling. Preserves exact C^infinity smoothness across p_T.
    """

    def __init__(self, X_raw: np.ndarray, Y_mat: np.ndarray, W_pts: np.ndarray):
        self.X = (X_raw - BOUNDS_4D_ISO[:, 0]) / (BOUNDS_4D_ISO[:, 1] - BOUNDS_4D_ISO[:, 0])
        self.Y = np.asarray(Y_mat, dtype=np.float64)
        self.N, self.M = self.Y.shape
        self.ndim = self.X.shape[1]
        self.H = np.column_stack([np.ones(self.N), self.X])
        w = np.asarray(W_pts, dtype=np.float64)
        self.rel_nug = np.mean(w) / np.maximum(w, 1.0e-6)

        d = self.ndim

        def nll(hp):
            ls = np.exp(hp[:d])
            lam_nug = math.exp(hp[d])
            C = self._corr(self.X, self.X, ls) + np.diag(lam_nug * self.rel_nug + 1.0e-5)
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                return 1.0e9
            Cinv = np.linalg.inv(C)
            HtCiH = self.H.T @ Cinv @ self.H
            s_h, ld_h = np.linalg.slogdet(HtCiH)
            if s_h <= 0:
                return 1.0e9
            B = np.linalg.solve(HtCiH, self.H.T @ Cinv @ self.Y)
            Res = self.Y - self.H @ B
            val = 0.0
            dof = max(self.N - self.H.shape[1], 1)
            for m in range(self.M):
                q = max(float(Res[:, m] @ Cinv @ Res[:, m]) / dof, 1.0e-6)
                val += 0.5 * (dof * math.log(q) + logdet + ld_h)
            val += 0.35 * float(np.sum((hp[:d] - math.log(0.85)) ** 2)) + 0.25 * ((hp[d] - math.log(0.35)) ** 2)
            return val

        p0 = [math.log(0.85)] * d + [math.log(0.35)]
        bnds = [(math.log(0.32), math.log(3.0))] * d + [(math.log(0.05), math.log(2.5))]
        opt = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        self.ls = np.exp(opt.x[:d])
        self.lam_nug = math.exp(opt.x[d])
        self.C = self._corr(self.X, self.X, self.ls) + np.diag(self.lam_nug * self.rel_nug + 1.0e-5)
        self.Cinv = np.linalg.inv(self.C)
        self.HtCiH = self.H.T @ self.Cinv @ self.H
        self.HtCiH_inv = np.linalg.inv(self.HtCiH)
        self.B = self.HtCiH_inv @ (self.H.T @ self.Cinv @ self.Y)
        Res = self.Y - self.H @ self.B
        dof = max(self.N - self.H.shape[1], 1)
        self.sf2 = np.maximum(np.einsum("nm,nk,km->m", Res, self.Cinv, Res) / dof, 1.0e-4)
        self.A = self.Cinv @ Res
        self.CinvH = self.Cinv @ self.H

    @staticmethod
    def _corr(A: np.ndarray, B: np.ndarray, ls: np.ndarray) -> np.ndarray:
        diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
        r2 = np.sum(diff * diff, axis=-1) + 1.0e-14
        r = np.sqrt(r2)
        s5 = math.sqrt(5.0) * r
        return (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)

    def predict(self, X_raw_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS_4D_ISO[:, 0]) / (BOUNDS_4D_ISO[:, 1] - BOUNDS_4D_ISO[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Cs = self._corr(Xq, self.X, self.ls)
        mu = Hq @ self.B + Cs @ self.A
        c_sk = np.maximum(0.0, 1.0 - np.einsum("qi,ij,qj->q", Cs, self.Cinv, Cs))
        R = Hq - Cs @ self.CinvH
        c_tr = np.maximum(0.0, np.einsum("qa,ab,qb->q", R, self.HtCiH_inv, R))
        var = (c_sk + c_tr)[:, None] * self.sf2[None, :]
        return mu, np.sqrt(np.maximum(var, 1.0e-8))


def run_mcmc_4d(log_prob_fn, n_walkers: int = 96, n_steps: int = 3000, burn: int = 1000, seed: int = 918273) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ndim = 4
    lo, hi = BOUNDS_4D_ISO[:, 0], BOUNDS_4D_ISO[:, 1]
    pos = lo[None, :] + rng.uniform(0.15, 0.85, size=(n_walkers, ndim)) * (hi - lo)[None, :]
    lp = log_prob_fn(pos)
    for _ in range(30):
        bad = lp < -1.0e8
        if not np.any(bad):
            break
        pos[bad] = lo[None, :] + rng.uniform(0.12, 0.88, size=(int(np.sum(bad)), ndim)) * (hi - lo)[None, :]
        lp[bad] = log_prob_fn(pos[bad])

    chain = []
    half = n_walkers // 2
    ia, ib = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_steps):
        for s_set, c_set in [(ia, ib), (ib, ia)]:
            z = ((rng.uniform(size=len(s_set)) + 1.0) ** 2) / 2.0
            comp = pos[rng.choice(c_set, size=len(s_set))]
            prop = comp + z[:, None] * (pos[s_set] - comp)
            lp_p = log_prob_fn(prop)
            acc = np.log(rng.uniform(size=len(s_set))) < ((ndim - 1) * np.log(z) + lp_p - lp[s_set])
            pos[s_set[acc]] = prop[acc]
            lp[s_set[acc]] = lp_p[acc]
        if step >= burn and (step % 2 == 0):
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0)


def stat_dict_4d(arr: np.ndarray) -> dict:
    return {
        nm: {
            "median": float(np.percentile(arr[:, i], 50)),
            "mean": float(np.mean(arr[:, i])),
            "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
            "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
            "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))],
        }
        for i, nm in enumerate(PARAM_NAMES_4D)
    }


def main():
    set_aps_rc()
    exp = json.load(open(EXP_JSON, "r", encoding="utf-8"))
    specs = build_or_load_18_spirit_design()

    X4 = np.array([s["theta4"] for s in specs], dtype=np.float64)
    nevs = np.array([float(s["nev"]) for s in specs], dtype=np.float64)
    n_pts = len(specs)
    hi_fits = fit_fwd_poisson_mle(specs, "Sn132_Sn124")
    lo_fits = fit_fwd_poisson_mle(specs, "Sn108_Sn112")

    sr15_hi = exp["estee_prl2021_fig2_sr_pt"]["Sn132_Sn124"]
    sr15_lo = exp["estee_prl2021_fig2_sr_pt"]["Sn108_Sn112"]
    dr7_exp = exp["estee_prl2021_fig4_dr_pt"]["DR"]

    pt_15 = np.array([float(p["pt_mev"]) for p in sr15_hi])
    pt_7  = np.array([float(p["pt_mev"]) for p in dr7_exp])
    X15 = pt_basis(pt_15)
    X7  = pt_basis(pt_7)

    # Smooth log-ratio simulation matrix Y_log (18 x 38):
    #   0..14 : ln SR_132+124(pt_15)
    #  15..29 : ln SR_108+112(pt_15)
    #  30..36 : ln DR(pt_7)
    #  37     : ln DR_tot (forward hemisphere theta_CM < 90 deg)
    Y_log = np.zeros((n_pts, 38), dtype=np.float64)
    for i in range(n_pts):
        da_h, da_l = hi_fits[i]["da"], lo_fits[i]["da"]
        Y_log[i, 0:15]  = X15 @ da_h
        Y_log[i, 15:30] = X15 @ da_l
        Y_log[i, 30:37] = X7 @ (da_h - da_l)
        Y_log[i, 37]    = hi_fits[i]["log_sr_tot"] - lo_fits[i]["log_sr_tot"]

    gp_joint = MultiOutputUK4D(X4, Y_log, nevs)

    exp_log = np.zeros(38, dtype=np.float64)
    exp_sd_log = np.zeros(38, dtype=np.float64)
    for k, p in enumerate(sr15_hi):
        exp_log[k] = math.log(float(p["sr"]))
        exp_sd_log[k] = math.hypot(float(p["err"]) / float(p["sr"]), 0.08)
    for k, p in enumerate(sr15_lo):
        exp_log[15 + k] = math.log(float(p["sr"]))
        exp_sd_log[15 + k] = math.hypot(float(p["err"]) / float(p["sr"]), 0.08)
    for k, p in enumerate(dr7_exp):
        exp_log[30 + k] = math.log(float(p["dr"]))
        exp_sd_log[30 + k] = math.hypot(float(p["err"]) / float(p["dr"]), 0.05)
    dr_t_exp = exp["jhang_plb2021_table1"]["DR_132_124_over_108_112"]
    exp_log[37] = math.log(float(dr_t_exp["val"]))
    exp_sd_log[37] = math.hypot(float(dr_t_exp["err"]) / float(dr_t_exp["val"]), 0.10)

    # Active target indices (strictly UNWEIGHTED omega_j = 1.0 on every target):
    # - High-p_T + DR: Estee's 5 bins p_T > 200 MeV/c for 132Sn+124Sn + 5 bins p_T > 200 MeV/c for 108Sn+112Sn
    #                  + 5 bins p_T >= 100 MeV/c of DR(p_T) = 15 unweighted targets
    # - DR-Only: All 7 bins of DR(p_T) + Jhang integrated DR_tot = 8 unweighted targets
    idx_main = [k for k in range(10, 15)] + [15 + k for k in range(10, 15)] + [30 + k for k in range(2, 7)]
    idx_dr   = [30 + k for k in range(0, 7)] + [37]

    mu_tr, sd_tr = gp_joint.predict(X4)
    chi2_main_pts = np.sum(((mu_tr[:, idx_main] - exp_log[None, idx_main]) ** 2)
                           / (exp_sd_log[None, idx_main] ** 2 + sd_tr[:, idx_main] ** 2), axis=1) / len(idx_main)
    chi2_dr_pts   = np.sum(((mu_tr[:, idx_dr] - exp_log[None, idx_dr]) ** 2)
                           / (exp_sd_log[None, idx_dr] ** 2 + sd_tr[:, idx_dr] ** 2), axis=1) / len(idx_dr)
    s2_main = max(1.0, float(np.min(chi2_main_pts)))
    s2_dr   = max(1.0, float(np.min(chi2_dr_pts)))
    print(f"Unweighted Birge calibration: s^2(High-pT+DR, {len(idx_main)} pts) = {s2_main:.3f} | "
          f"s^2(DR-Only, {len(idx_dr)} pts) = {s2_dr:.3f}")

    def check_valid_batch(th_mat: np.ndarray) -> np.ndarray:
        c_iso = (th_mat[:, 3] - 0.0772590) / 0.00280460
        e0_kmp = 13.78 + 0.356 * c_iso
        s_pot = th_mat[:, 0] - e0_kmp
        es_20 = th_mat[:, 0] + (th_mat[:, 1] / 3.0) + (th_mat[:, 2] / 18.0)
        es_25 = th_mat[:, 0] + 0.5 * th_mat[:, 1] + 0.125 * th_mat[:, 2]
        return (s_pot >= 0.40) & (es_20 > 8.0) & (es_25 > 6.0)

    def make_lp(idx_sel: list[int], s2_birge: float, esym0_prior: bool):
        ey = exp_log[idx_sel]
        ev = s2_birge * (exp_sd_log[idx_sel] ** 2)

        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_4D_ISO[:, 0]) & (th <= BOUNDS_4D_ISO[:, 1]), axis=1)
            out = np.full(len(th), -1.0e12)
            if not np.any(inb):
                return out
            tb = th[inb]
            st = check_valid_batch(tb)
            ok = np.where(inb)[0][st]
            if len(ok) == 0:
                return out
            ts = tb[st]
            mu, sd = gp_joint.predict(ts)
            mu_s = mu[:, idx_sel]
            var_s = (sd[:, idx_sel] ** 2) + ev[None, :]
            # STRICTLY UNWEIGHTED: omega_j = 1.0 on every target j!
            val = -0.5 * np.sum(((mu_s - ey[None, :]) ** 2) / var_s + np.log(var_s), axis=1)
            if esym0_prior:
                val -= 0.5 * (((ts[:, 0] - 32.5) / 2.0) ** 2)
            out[ok] = val
            return out

        return lp

    print("Running unweighted 4D SpiRIT Bayesian MCMC chains...")
    ch_main = run_mcmc_4d(make_lp(idx_main, s2_main, esym0_prior=True),  seed=802001)
    ch_flat = run_mcmc_4d(make_lp(idx_main, s2_main, esym0_prior=False), seed=802002)
    ch_dr   = run_mcmc_4d(make_lp(idx_dr,   s2_dr,   esym0_prior=True),  seed=802003)

    np.save(OUT_DIR / "mcmc4d_spirit_unweighted_main.npy", ch_main)
    np.save(OUT_DIR / "mcmc4d_spirit_unweighted_flat.npy", ch_flat)
    np.save(OUT_DIR / "mcmc4d_spirit_unweighted_dronly.npy", ch_dr)

    st_main = stat_dict_4d(ch_main)
    st_flat = stat_dict_4d(ch_flat)
    st_dr   = stat_dict_4d(ch_dr)

    print("\n=== UNWEIGHTED (omega_j = 1) SpiRIT 4D BAYESIAN POSTERIORS ===")
    for nm in PARAM_NAMES_4D:
        sm, sf, sd = st_main[nm], st_flat[nm], st_dr[nm]
        print(f"  {nm:18s} | High-pT+DR: {sm['median']:+8.3f} (+{sm['err_hi']:.3f}/-{sm['err_lo']:.3f}) "
              f"| Pure Flat: {sf['median']:+8.3f} (+{sf['err_hi']:.3f}/-{sf['err_lo']:.3f}) "
              f"| DR-Only: {sd['median']:+8.3f} (+{sd['err_hi']:.3f}/-{sd['err_lo']:.3f})")

    rng = np.random.default_rng(20261221)
    sub_m = ch_main[rng.choice(len(ch_main), 360, replace=False)]
    sub_d = ch_dr[rng.choice(len(ch_dr), 360, replace=False)]

    u_fine = np.linspace(0.35, 2.50, 60)
    es_sp_m = np.array([eval_exact_qmd_esym_curve(th, u_fine)[0] for th in sub_m])
    es_sp_d = np.array([eval_exact_qmd_esym_curve(th, u_fine)[0] for th in sub_d])
    i15 = int(np.argmin(np.abs(u_fine - 1.5)))
    i20 = int(np.argmin(np.abs(u_fine - 2.0)))

    surr8 = Fast8DEosSurrogate()
    ch_fopi_unw = np.load(FOPI_8D_DIR / "mcmc8d_fopi_04_15_unweighted.npy")
    sub_fopi = ch_fopi_unw[rng.choice(len(ch_fopi_unw), 360, replace=False)]
    es_fo, _ = surr8.eval_esym_batch(sub_fopi, u_fine)

    print(f"E_sym(1.5 n_0): High-pT+DR = {np.median(es_sp_m[:, i15]):.2f} "
          f"(+{np.percentile(es_sp_m[:, i15], 84) - np.median(es_sp_m[:, i15]):.2f}/"
          f"-{np.median(es_sp_m[:, i15]) - np.percentile(es_sp_m[:, i15], 16):.2f}) MeV | "
          f"DR-Only = {np.median(es_sp_d[:, i15]):.2f} MeV | Unweighted FOPI = {np.median(es_fo[:, i15]):.2f} MeV")
    print(f"E_sym(2.0 n_0): High-pT+DR = {np.median(es_sp_m[:, i20]):.2f} "
          f"(+{np.percentile(es_sp_m[:, i20], 84) - np.median(es_sp_m[:, i20]):.2f}/"
          f"-{np.median(es_sp_m[:, i20]) - np.percentile(es_sp_m[:, i20], 16):.2f}) MeV | "
          f"DR-Only = {np.median(es_sp_d[:, i20]):.2f} "
          f"(+{np.percentile(es_sp_d[:, i20], 84) - np.median(es_sp_d[:, i20]):.2f}/"
          f"-{np.median(es_sp_d[:, i20]) - np.percentile(es_sp_d[:, i20], 16):.2f}) MeV | "
          f"Unweighted FOPI = {np.median(es_fo[:, i20]):.2f} MeV")

    summary = {
        "n_design_points": n_pts,
        "gp_lengthscales_unit": [float(x) for x in gp_joint.ls],
        "gp_nugget_ratio": float(gp_joint.lam_nug),
        "birge_s2": {"high_pt_and_dr": s2_main, "dr_only": s2_dr},
        "isoscalar_anchor": "Unweighted (omega_j = 1) FOPI 8D Posterior Median (K0=212.11 MeV, Q0=-414.30 MeV, m*0/mN=0.8527)",
        "unweighted_high_pt_and_dr": st_main,
        "unweighted_pure_flat": st_flat,
        "unweighted_dr_only": st_dr,
        "Esym_2n0_mev": {
            "high_pt_and_dr": [float(np.percentile(es_sp_m[:, i20], q)) for q in (16, 50, 84)],
            "dr_only": [float(np.percentile(es_sp_d[:, i20], q)) for q in (16, 50, 84)],
            "fopi_unweighted": [float(np.percentile(es_fo[:, i20], q)) for q in (16, 50, 84)],
        },
    }
    (OUT_DIR / "spirit_4d_unweighted_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # FIGURE 1: 4x4 APS Square-Panel Corner Plot (with Estee PRL 2021 Fig. 3 Contour)
    # ------------------------------------------------------------------
    ndim = 4
    short_tex = [r"$E_{\mathrm{sym},0}$", r"$L$", r"$K_{\mathrm{sym}}$", r"$\Delta m^*_{np}/\delta$"]
    fmts = [".2f", ".1f", ".0f", ".3f"]

    fig1, axes1 = plt.subplots(ndim, ndim, figsize=(9.8, 9.8))
    fig1.subplots_adjust(left=0.095, right=0.980, top=0.905, bottom=0.088, wspace=0.08, hspace=0.08)

    estee_c = exp["estee_prl2021_fig3_contours"]
    c1_r = np.asarray(estee_c["1sigma_right"])
    c1_l = np.asarray(estee_c["1sigma_left"])

    for i in range(ndim):
        lo_i, hi_i = BOUNDS_4D_ISO[i]
        for j in range(ndim):
            ax = axes1[i, j]
            if j > i:
                ax.axis("off")
                continue
            lo_j, hi_j = BOUNDS_4D_ISO[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 28)
                ax.hist(ch_flat[:, i], bins=bins, density=True, histtype="step", lw=1.60, ls=":", color="#0f766e")
                ax.hist(ch_dr[:, i],   bins=bins, density=True, histtype="step", lw=1.65, ls="--", color="#7c3aed")
                ax.hist(ch_main[:, i], bins=bins, density=True, color="#2563eb", alpha=0.28)
                ax.hist(ch_main[:, i], bins=bins, density=True, histtype="step", lw=2.05, color="#1e40af")
                s = st_main[PARAM_NAMES_4D[i]]
                f = fmts[i]
                ax.set_title(rf"{short_tex[i]}$={s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=9.4, pad=4.0)
                ax.set_xlim(lo_i, hi_i)
                style_aps_ax(ax, square=True)
                ax.set_yticks([])
                ax.tick_params(axis="y", which="both", left=False, right=False)
            else:
                h_m, xe, ye = np.histogram2d(ch_main[:, j], ch_main[:, i], bins=24,
                                             range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc = 0.5 * (xe[:-1] + xe[1:])
                yc = 0.5 * (ye[:-1] + ye[1:])
                if h_m.max() > 0:
                    ax.contourf(xc, yc, h_m.T, levels=[0.14 * h_m.max(), 0.42 * h_m.max(), h_m.max() * 1.01],
                                colors=["#bfdbfe", "#3b82f6"], alpha=0.78)
                    ax.contour(xc, yc, h_m.T, levels=[0.14 * h_m.max(), 0.42 * h_m.max()],
                               colors=["#1e40af"], linewidths=1.15)
                h_d, x2, y2 = np.histogram2d(ch_dr[:, j], ch_dr[:, i], bins=22,
                                             range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if h_d.max() > 0:
                    ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), h_d.T,
                               levels=[0.24 * h_d.max()], colors=["#7c3aed"], linewidths=1.40, linestyles=["--"])
                if i == 3 and j == 1:
                    ax.plot(c1_r[:, 0], c1_r[:, 1], color="#b91c1c", ls="-.", lw=1.65, zorder=5)
                    ax.plot(c1_l[:, 0], c1_l[:, 1], color="#b91c1c", ls="-.", lw=1.65, zorder=5)
                ax.set_xlim(lo_j, hi_j)
                ax.set_ylim(lo_i, hi_i)
                style_aps_ax(ax, square=True)

            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(PARAM_LABELS_4D[j], fontsize=10.2)
            if j > 0:
                if i != j:
                    ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(PARAM_LABELS_4D[i], fontsize=10.2)

    h_leg1 = [
        Patch(facecolor="#3b82f6", edgecolor="#1e40af", alpha=0.75,
              label=r"Unweighted S$\pi$RIT High-$p_T$ $\mathrm{SR} + \mathrm{DR}(p_T)$ ($\omega_j=1$)"),
        Line2D([0], [0], color="#0f766e", ls=":", lw=1.7,
               label=r"Unweighted Pure Flat Prior ($\omega_j=1$, Data Only)"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.7,
               label=r"Unweighted Double-Ratio Only $\mathrm{DR}(p_T) + \mathrm{DR}_{\mathrm{tot}}$"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.7,
               label=r"Estee et al. (2021) dcQMD $1\sigma$ Contour"),
    ]
    fig1.legend(handles=h_leg1, loc="upper center", bbox_to_anchor=(0.53, 0.990), ncol=2, frameon=False, fontsize=8.8)
    save_fig(fig1, "spirit_4d_unweighted_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIGURE 2: 2x2 APS Square-Panel Pion Spectral Ratios SR(p_T), DR(p_T) & TMEP Comparison
    # ------------------------------------------------------------------
    mu_m, _ = gp_joint.predict(sub_m)
    mu_d, _ = gp_joint.predict(sub_d)

    sr_hi_m = np.exp(mu_m[:, 0:15])    # (Q, 15)
    sr_lo_m = np.exp(mu_m[:, 15:30])   # (Q, 15)
    dr_m    = np.exp(mu_m[:, 30:37])   # (Q, 7)
    sr_hi_d = np.exp(mu_d[:, 0:15])    # (Q, 15)
    sr_lo_d = np.exp(mu_d[:, 15:30])   # (Q, 15)
    dr_d    = np.exp(mu_d[:, 30:37])   # (Q, 7)
    dr_tot_m = np.exp(mu_m[:, 37])
    dr_tot_d = np.exp(mu_d[:, 37])

    fig2, axes2 = plt.subplots(2, 2, figsize=(9.5, 9.3))
    fig2.subplots_adjust(left=0.105, right=0.980, top=0.975, bottom=0.082, wspace=0.25, hspace=0.23)

    # (a) 132Sn + 124Sn SR(p_T)
    ax = axes2[0, 0]
    ax.axvspan(200.0, 410.0, color="#dbeafe", alpha=0.38, zorder=0, label=r"SR Fit Region ($p_T > 200\;\mathrm{MeV}/c$)")
    dc_top = exp["estee_prl2021_fig2_sr_pt"]["dcqmd_reference_curves"]["Sn132_Sn124"]
    c60 = np.asarray(dc_top["L60_dm-0.33"])
    c151 = np.asarray(dc_top["L151_dm+0.33"])
    ax.plot(c60[:, 0], c60[:, 1], color="0.45", ls=":", lw=1.4, label=r"dcQMD ($L=60,\;\Delta m^*=-0.33\delta$)")
    ax.plot(c151[:, 0], c151[:, 1], color="#b45309", ls="-.", lw=1.4, label=r"dcQMD ($L=151,\;\Delta m^*=+0.33\delta$)")
    ax.fill_between(pt_15, np.percentile(sr_hi_m, 16, axis=0), np.percentile(sr_hi_m, 84, axis=0),
                    color="#3b82f6", alpha=0.28, lw=0.0)
    ax.plot(pt_15, np.median(sr_hi_m, axis=0), color="#1e40af", ls="-", lw=2.15, label=r"High-$p_T$+DR Posterior (68% CI)")
    ax.plot(pt_15, np.median(sr_hi_d, axis=0), color="#7c3aed", ls="--", lw=1.70, label="DR-Only Posterior Median")
    ax.errorbar(pt_15, [p["sr"] for p in sr15_hi], yerr=[p["err"] for p in sr15_hi],
                fmt="o", ms=4.6, color="#111111", mfc="white", mew=1.25, capsize=1.8, lw=1.0,
                label=r"S$\pi$RIT ${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$", zorder=6)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 405.0)
    ax.set_ylim(0.65, 32.0)
    ax.set_xlabel(r"$p_T$ [$\mathrm{MeV}/c$]")
    ax.set_ylabel(r"$\mathrm{SR}(\pi^-/\pi^+)_{132+124}$")
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.06, 0.12))

    # (b) 108Sn + 112Sn SR(p_T)
    ax = axes2[0, 1]
    ax.axvspan(200.0, 410.0, color="#dbeafe", alpha=0.38, zorder=0)
    dc_bot = exp["estee_prl2021_fig2_sr_pt"]["dcqmd_reference_curves"]["Sn108_Sn112"]
    cb60 = np.asarray(dc_bot["L60_dm-0.33"])
    cb151 = np.asarray(dc_bot["L151_dm+0.33"])
    ax.plot(cb60[:, 0], cb60[:, 1], color="0.45", ls=":", lw=1.4, label=r"dcQMD ($L=60$)")
    ax.plot(cb151[:, 0], cb151[:, 1], color="#b45309", ls="-.", lw=1.4, label=r"dcQMD ($L=151$)")
    ax.fill_between(pt_15, np.percentile(sr_lo_m, 16, axis=0), np.percentile(sr_lo_m, 84, axis=0),
                    color="#3b82f6", alpha=0.28, lw=0.0)
    ax.plot(pt_15, np.median(sr_lo_m, axis=0), color="#1e40af", ls="-", lw=2.15, label=r"High-$p_T$+DR Posterior")
    ax.plot(pt_15, np.median(sr_lo_d, axis=0), color="#7c3aed", ls="--", lw=1.70, label="DR-Only Posterior")
    ax.errorbar(pt_15, [p["sr"] for p in sr15_lo], yerr=[p["err"] for p in sr15_lo],
                fmt="s", ms=4.6, color="#111111", mfc="white", mew=1.25, capsize=1.8, lw=1.0,
                label=r"S$\pi$RIT ${}^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$", zorder=6)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 405.0)
    ax.set_ylim(0.38, 16.0)
    ax.set_xlabel(r"$p_T$ [$\mathrm{MeV}/c$]")
    ax.set_ylabel(r"$\mathrm{SR}(\pi^-/\pi^+)_{108+112}$")
    ax.legend(frameon=False, loc="upper right", fontsize=7.3)
    style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.06, 0.12))

    # (c) Double Ratio DR(p_T) vs Estee et al. Fig. 4
    ax = axes2[1, 0]
    ax.fill_between(pt_7, np.percentile(dr_d, 16, axis=0), np.percentile(dr_d, 84, axis=0),
                    color="#a855f7", alpha=0.20, lw=0.0, label="DR-Only 68% CI")
    ax.plot(pt_7, np.median(dr_d, axis=0), color="#7c3aed", ls="--", lw=1.95, label="DR-Only Median")
    ax.fill_between(pt_7, np.percentile(dr_m, 16, axis=0), np.percentile(dr_m, 84, axis=0),
                    color="#3b82f6", alpha=0.28, lw=0.0, label=r"High-$p_T$+DR 68% CI")
    ax.plot(pt_7, np.median(dr_m, axis=0), color="#1e40af", ls="-", lw=2.15, label=r"High-$p_T$+DR Median")
    ax.errorbar(pt_7, [p["dr"] for p in dr7_exp], yerr=[p["err"] for p in dr7_exp],
                fmt="o", ms=5.0, color="#111111", mfc="white", mew=1.3, capsize=2.0, lw=1.05,
                label=r"S$\pi$RIT $\mathrm{DR}(p_T)$", zorder=6)
    ax.set_xlim(0.0, 305.0)
    ax.set_ylim(1.45, 4.65)
    ax.set_xlabel(r"$p_T$ [$\mathrm{MeV}/c$]")
    ax.set_ylabel(r"Double Ratio $\mathrm{DR}(\pi^-/\pi^+)$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.3)
    style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.12))

    # (d) Total Pion Double Ratio vs TMEP Codes (Jhang PLB 2021 Table 1)
    ax = axes2[1, 1]
    tmep_codes = [
        ("UrQMD",      1.72, 1.88, "#64748b"),
        ("SMASH",      1.85, 1.89, "#64748b"),
        ("IQMD-BNU",   1.77, 2.01, "#64748b"),
        ("AMD+JAM",    1.90, 2.02, "#64748b"),
        ("pBUU",       1.92, 2.05, "#64748b"),
        ("TuQMD",      2.14, 2.21, "#b45309"),
        (r"$\chi$BUU", 2.13, 2.33, "#0f766e"),
    ]
    y_pos = np.arange(len(tmep_codes) + 2)
    ax.axvspan(2.44 - 0.04, 2.44 + 0.04, color="#fecaca", alpha=0.80, zorder=1)
    ax.axvline(2.44, color="#b91c1c", ls="-", lw=1.4, label=r"S$\pi$RIT $\mathrm{DR}_{\mathrm{tot}} = 2.44 \pm 0.04$")
    for idx_c, (cnm, d_lo, d_hi, col_c) in enumerate(tmep_codes):
        ax.plot([d_lo, d_hi], [idx_c, idx_c], color=col_c, lw=4.5, solid_capstyle="butt", alpha=0.82)
    q16_d, q50_d, q84_d = np.percentile(dr_tot_d, [16, 50, 84])
    q16_t, q50_t, q84_t = np.percentile(dr_tot_m, [16, 50, 84])
    ax.errorbar([q50_d], [len(tmep_codes)], xerr=[[q50_d - q16_d], [q84_d - q50_d]],
                fmt="s", ms=5.4, color="#7c3aed", mfc="#ddd6fe", capsize=2.5, lw=1.6)
    ax.errorbar([q50_t], [len(tmep_codes) + 1], xerr=[[q50_t - q16_t], [q84_t - q50_t]],
                fmt="o", ms=5.5, color="#1e40af", mfc="#93c5fd", capsize=2.5, lw=1.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[0] for c in tmep_codes] + ["Ours (DR Fit)", r"Ours (High-$p_T$)"], fontsize=7.9)
    ax.set_xlim(1.55, 4.15)
    ax.set_ylim(-0.7, len(y_pos) - 0.2)
    ax.set_xlabel(r"Integrated Double Ratio $\mathrm{DR}(\pi^-/\pi^+)$")
    ax.legend(frameon=False, loc="lower right", fontsize=7.3)
    style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.86, 0.89))
    ax.tick_params(axis="y", which="minor", left=False, right=False)

    save_fig(fig2, "spirit_pion_sr_dr_spectra.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # FIGURE 3: 1x2 APS Square-Panel Symmetry Energy E_sym(n_B) & (L, Delta m*_np/delta) vs Unweighted FOPI
    # ------------------------------------------------------------------
    fig3, axes3 = plt.subplots(1, 2, figsize=(9.5, 4.75))
    fig3.subplots_adjust(left=0.095, right=0.980, top=0.945, bottom=0.145, wspace=0.25)

    # (a) Symmetry Energy E_sym(n_B / n_0)
    ax = axes3[0]
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5], [19.5, 25.5, 30.2, 34.0, 37.0], [22.2, 28.8, 33.8, 39.2, 44.5],
                    color="#fcd34d", alpha=0.45, label=r"$\mathrm{N^3LO}\;\chi\mathrm{EFT}$")
    ax.fill_between(u_fine, np.percentile(es_fo, 16, axis=0), np.percentile(es_fo, 84, axis=0),
                    color="#dc2626", alpha=0.22,
                    label=rf"Unweighted FOPI Flow ($L={np.median(ch_fopi_unw[:,6]):.1f}\;\mathrm{{MeV}}$)")
    ax.plot(u_fine, np.median(es_fo, axis=0), color="#991b1b", ls="--", lw=1.95)
    ax.fill_between(u_fine, np.percentile(es_sp_d, 16, axis=0), np.percentile(es_sp_d, 84, axis=0),
                    color="#a855f7", alpha=0.16,
                    label=rf"Unweighted S$\pi$RIT DR-Only ($L={st_dr['L_mev']['median']:.1f}\;\mathrm{{MeV}}$)")
    ax.plot(u_fine, np.median(es_sp_d, axis=0), color="#7c3aed", ls="-.", lw=1.80)
    ax.fill_between(u_fine, np.percentile(es_sp_m, 16, axis=0), np.percentile(es_sp_m, 84, axis=0),
                    color="#3b82f6", alpha=0.28,
                    label=rf"Unweighted S$\pi$RIT High-$p_T$+DR ($L={st_main['L_mev']['median']:.1f}\;\mathrm{{MeV}}$)")
    ax.plot(u_fine, np.median(es_sp_m, axis=0), color="#1e40af", ls="-", lw=2.20)
    ax.errorbar([0.65], [25.4], yerr=[1.1], fmt="s", ms=5.0, color="#0f766e", mfc="white", mew=1.25, capsize=2.2,
                label=r"IAS ($0.65\,n_0$)")
    ax.errorbar([2.00], [51.0], yerr=[7.0], fmt="D", ms=5.2, color="#111111", mfc="white", mew=1.25, capsize=2.4,
                label=r"ASY-EOS ($2.0\,n_0$)")
    ax.set_xlim(0.35, 2.50)
    ax.set_ylim(12.0, 82.0)
    ax.set_xlabel(r"$n_B / n_0$")
    ax.set_ylabel(r"$E_{\mathrm{sym}}(n_B)$ [MeV]")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)
    style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.12))

    # (b) (L, Delta m*_np / delta) Posterior vs Estee PRL 2021 & FOPI L Band
    ax = axes3[1]
    fopi_L_16, fopi_L_50, fopi_L_84 = np.percentile(ch_fopi_unw[:, 6], [16, 50, 84])
    ax.axvspan(fopi_L_16, fopi_L_84, color="#fecaca", alpha=0.38,
               label=rf"Unweighted FOPI $L = {fopi_L_50:.1f}^{{+{fopi_L_84-fopi_L_50:.1f}}}_{{-{fopi_L_50-fopi_L_16:.1f}}}\;\mathrm{{MeV}}$")
    ax.axvline(fopi_L_50, color="#991b1b", ls="--", lw=1.5)
    ax.axhline(0.0, color="0.60", ls=":", lw=0.8)
    h2, xe, ye = np.histogram2d(ch_main[:, 1], ch_main[:, 3], bins=24,
                                range=[[BOUNDS_4D_ISO[1, 0], BOUNDS_4D_ISO[1, 1]],
                                       [BOUNDS_4D_ISO[3, 0], BOUNDS_4D_ISO[3, 1]]], density=True)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    if h2.max() > 0:
        ax.contourf(xc, yc, h2.T, levels=[0.14 * h2.max(), 0.42 * h2.max(), h2.max() * 1.01],
                    colors=["#bfdbfe", "#3b82f6"], alpha=0.78)
        ax.contour(xc, yc, h2.T, levels=[0.14 * h2.max(), 0.42 * h2.max()],
                   colors=["#1e40af"], linewidths=1.25)
    h2_d, xd, yd = np.histogram2d(ch_dr[:, 1], ch_dr[:, 3], bins=22,
                                  range=[[BOUNDS_4D_ISO[1, 0], BOUNDS_4D_ISO[1, 1]],
                                         [BOUNDS_4D_ISO[3, 0], BOUNDS_4D_ISO[3, 1]]], density=True)
    if h2_d.max() > 0:
        ax.contour(0.5 * (xd[:-1] + xd[1:]), 0.5 * (yd[:-1] + yd[1:]), h2_d.T,
                   levels=[0.24 * h2_d.max()], colors=["#7c3aed"], linewidths=1.45, linestyles=["--"])
    ax.plot(c1_r[:, 0], c1_r[:, 1], color="#b45309", ls="-.", lw=1.8, label=r"Estee et al. (2021) dcQMD $1\sigma$")
    ax.plot(c1_l[:, 0], c1_l[:, 1], color="#b45309", ls="-.", lw=1.8)
    ax.errorbar([59.8], [0.16], xerr=[4.1], yerr=[0.07], fmt="^", ms=5.5, color="#0f766e", mfc="white",
                mew=1.3, capsize=2.2, label=r"$\chi\mathrm{EFT}$ / Optical Model", zorder=6)
    ax.set_xlim(32.0, 130.0)
    ax.set_ylim(-0.32, 0.25)
    ax.set_xlabel(r"$L$ [MeV]")
    ax.set_ylabel(r"$\Delta m^*_{np} / \delta = (m^*_n - m^*_p)/(m_N \delta)$")
    h_b = [
        Patch(facecolor="#3b82f6", edgecolor="#1e40af", alpha=0.75, label=r"Unweighted S$\pi$RIT High-$p_T$+DR"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.5, label=r"Unweighted S$\pi$RIT DR-Only ($1\sigma$)"),
    ]
    handles_cur, labels_cur = ax.get_legend_handles_labels()
    ax.legend(handles=h_b + handles_cur, frameon=False, loc="lower right", fontsize=7.0)
    style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.06, 0.90))

    save_fig(fig3, "spirit_esym_vs_fopi_unweighted.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig3)


if __name__ == "__main__":
    main()
