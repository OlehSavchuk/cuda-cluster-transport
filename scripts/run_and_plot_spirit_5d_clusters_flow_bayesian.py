#!/usr/bin/env python3
"""
Unweighted (omega_j = 1) 5D Bayesian Inference & APS Figure Suite for SpiRIT Sn+Sn (270 A MeV)
Protons and Light Clusters (p, d, t, 3He, 4He) + Joint Charged Pions:
  theta_5d = (m*_0 / m_N, E_sym,0 [MeV], L [MeV], K_sym [MeV], Delta m*_np / delta)

Observables:
  1. Central (b_0 < 0.15): dN/dy_0(p, d, t), normalized stopping profiles, and cluster double
     ratios DR_{d/p}(y_0), DR_{t/p}(y_0) [M. Kaneko et al., Phys. Lett. B 822, 136681 (2021)]
  2. Mid-Central (0.15 <= b_0 <= 0.35): v_1(y_0), v_2(y_0), v_11, and v_20 for 1H (p), 2H (d),
     3H (t), 3He, and 4He [M. Kurata-Nishimura et al., Phys. Lett. B 871, 139970 (2025)]
  3. Joint Fit: combines the unweighted 5D Proton+Cluster likelihood with the unweighted 4D
     SpiRIT charged-pion High-p_T SR + DR likelihood [J. Estee et al., PRL 126, 162701 (2021)].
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
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spirit_5d")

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

from fopi_8d_mdi_surrogate import FOPI_8D_DIR
from hades_eos_utils import save_fig
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_spirit_5d_clusters_flow_gpu import (
    BOUNDS_5D_SPIRIT,
    EXP_CLUST_JSON,
    GRIDS_DIR,
    OUT_DIR,
    PARAM_LABELS_5D,
    PARAM_NAMES_5D,
    eval_exact_qmd_5d_esym,
)
from run_and_plot_spirit_4d_bayesian import (
    MultiOutputUK4D,
    fit_fwd_poisson_mle,
    pt_basis,
)
from run_spirit_4d_lhs_gpu import (
    EXP_JSON as EXP_PION_JSON,
    build_or_load_18_spirit_design,
)

MN_GEV = 0.9389187
E_LAB = MN_GEV + 0.270
P_LAB = math.sqrt(E_LAB * E_LAB - MN_GEV * MN_GEV)
Y_NN_CM = 0.25 * math.log((E_LAB + P_LAB) / (E_LAB - P_LAB))
SPECIES_5 = ["p", "d", "t", "3He", "4He"]
SPECIES_TEX = {"p": r"$p$", "d": r"$d$", "t": r"$t$", "3He": r"${}^3\mathrm{He}$", "4He": r"${}^4\mathrm{He}$"}


class MultiOutputUK5D:
    """Joint Universal Kriging (Linear Trend + Shared-Lengthscale ARD Matern-5/2) over 5D BOUNDS_5D_SPIRIT."""

    def __init__(self, X_raw: np.ndarray, Y_mat: np.ndarray):
        self.X = (X_raw - BOUNDS_5D_SPIRIT[:, 0]) / (BOUNDS_5D_SPIRIT[:, 1] - BOUNDS_5D_SPIRIT[:, 0])
        self.Y = np.asarray(Y_mat, dtype=np.float64)
        self.N, self.M = self.Y.shape
        self.ndim = self.X.shape[1]
        self.H = np.column_stack([np.ones(self.N), self.X])
        d = self.ndim

        def nll(hp):
            ls = np.exp(hp[:d])
            lam_nug = math.exp(hp[d])
            C = self._corr(self.X, self.X, ls) + np.eye(self.N) * (lam_nug + 1.0e-5)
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
            dof = max(self.N - self.H.shape[1], 1)
            q_vec = np.maximum(np.einsum("nm,nk,km->m", Res, Cinv, Res) / dof, 1.0e-7)
            val = 0.5 * float(np.sum(dof * np.log(q_vec) + logdet + ld_h))
            val += 0.35 * float(np.sum((hp[:d] - math.log(0.95)) ** 2)) + 0.30 * ((hp[d] - math.log(0.25)) ** 2)
            return val

        p0 = [math.log(0.95)] * d + [math.log(0.25)]
        bnds = [(math.log(0.35), math.log(3.5))] * d + [(math.log(0.04), math.log(2.5))]
        opt = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        self.ls = np.exp(opt.x[:d])
        self.lam_nug = math.exp(opt.x[d])
        self.C = self._corr(self.X, self.X, self.ls) + np.eye(self.N) * (self.lam_nug + 1.0e-5)
        self.Cinv = np.linalg.inv(self.C)
        self.HtCiH = self.H.T @ self.Cinv @ self.H
        self.HtCiH_inv = np.linalg.inv(self.HtCiH)
        self.B = self.HtCiH_inv @ (self.H.T @ self.Cinv @ self.Y)
        Res = self.Y - self.H @ self.B
        dof = max(self.N - self.H.shape[1], 1)
        self.sf2 = np.maximum(np.einsum("nm,nk,km->m", Res, self.Cinv, Res) / dof, 1.0e-6)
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
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS_5D_SPIRIT[:, 0]) / (BOUNDS_5D_SPIRIT[:, 1] - BOUNDS_5D_SPIRIT[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Cs = self._corr(Xq, self.X, self.ls)
        mu = Hq @ self.B + Cs @ self.A
        c_sk = np.maximum(0.0, 1.0 - np.einsum("qi,ij,qj->q", Cs, self.Cinv, Cs))
        R = Hq - Cs @ self.CinvH
        c_tr = np.maximum(0.0, np.einsum("qa,ab,qb->q", R, self.HtCiH_inv, R))
        var = (c_sk + c_tr)[:, None] * self.sf2[None, :]
        return mu, np.sqrt(np.maximum(var, 1.0e-9))


def load_cf_y0_moments(pid: str, st: str, ct: str) -> tuple[np.ndarray, float, dict]:
    ap, at = (132, 124) if st == "Sn132_Sn124" else (108, 112)
    jg = json.load(open(GRIDS_DIR / f"{pid}_{st}_{ct}.json"))
    y_aa = 0.5 * math.log((ap * E_LAB + at * MN_GEV + ap * P_LAB) / (ap * E_LAB + at * MN_GEV - ap * P_LAB))
    dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
    y0 = (jg["ymin"] + (np.arange(jg["ny"]) + 0.5) * dy + y_aa) / Y_NN_CM - 1.0
    dy0 = dy / Y_NN_CM
    out = {}
    for sp in ["p", "n", "d", "t", "3He", "4He"]:
        arr = np.array(jg["species"][sp], dtype=np.float64)
        iy = arr[:, 0].astype(int)
        w = np.bincount(iy, weights=arr[:, 2], minlength=jg["ny"])
        c1 = np.bincount(iy, weights=arr[:, 3], minlength=jg["ny"])
        c2 = np.bincount(iy, weights=arr[:, 4], minlength=jg["ny"])
        out[sp] = (w / dy0, w, c1, c2)
    return y0, dy0, out


def interp_dndy0(y0_src: np.ndarray, dndy0_src: np.ndarray, y0_q: np.ndarray) -> np.ndarray:
    return np.interp(y0_q, y0_src, dndy0_src, left=0.0, right=0.0)


def fit_smooth_v1_v2_curves(y0_src: np.ndarray, w: np.ndarray, c1: np.ndarray, c2: np.ndarray,
                            y0_q1: np.ndarray, y0_q2: np.ndarray):
    """Weighted smooth polynomial projection of v1(y0) (cubic) and v2(y0) (quadratic) plus linear v11 & midrap v20."""
    ok1 = (w > 1.0e-5) & (y0_src >= -0.85) & (y0_src <= 1.20)
    y1, w1, v1 = y0_src[ok1], w[ok1], c1[ok1] / w[ok1]
    X1 = np.column_stack([np.ones_like(y1), y1, y1 ** 2, y1 ** 3])
    b1_c = np.linalg.lstsq(X1 * np.sqrt(w1)[:, None], v1 * np.sqrt(w1), rcond=None)[0]
    v1_q = np.column_stack([np.ones_like(y0_q1), y0_q1, y0_q1 ** 2, y0_q1 ** 3]) @ b1_c

    # Linear midrapidity slope v11 over |y0| <= 0.65 (Kurata-Nishimura Fig. 4 & 5 definition)
    ok_lin = (w > 1.0e-5) & (np.abs(y0_src) <= 0.65)
    yl, wl = y0_src[ok_lin], w[ok_lin]
    Xl = np.column_stack([np.ones_like(yl), yl])
    b_lin = np.linalg.lstsq(Xl * np.sqrt(wl)[:, None], (c1[ok_lin] / wl) * np.sqrt(wl), rcond=None)[0]
    v11_val = float(b_lin[1])

    # Quadratic fit to v2(y0) over |y0| <= 0.85 (Kurata-Nishimura Fig. 6 parabolic fit)
    ok2 = (w > 1.0e-5) & (y0_src >= -0.75) & (y0_src <= 0.85)
    y2, w2, v2 = y0_src[ok2], w[ok2], c2[ok2] / w[ok2]
    X2 = np.column_stack([np.ones_like(y2), y2, y2 ** 2])
    b2_q = np.linalg.lstsq(X2 * np.sqrt(w2)[:, None], v2 * np.sqrt(w2), rcond=None)[0]
    v2_q = np.column_stack([np.ones_like(y0_q2), y0_q2, y0_q2 ** 2]) @ b2_q

    # Midrapidity squeeze-out v20 over |y0| <= 0.30
    ok_mid = (w > 1.0e-5) & (np.abs(y0_src) <= 0.30)
    v20_val = float(np.sum(c2[ok_mid]) / np.sum(w[ok_mid]))
    return v1_q, v2_q, v11_val, v20_val


def run_mcmc_5d(log_prob_fn, n_walkers: int = 72, n_steps: int = 2200, burn: int = 700, seed: int = 991122) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ndim = 5
    lo, hi = BOUNDS_5D_SPIRIT[:, 0], BOUNDS_5D_SPIRIT[:, 1]
    pos = lo[None, :] + rng.uniform(0.15, 0.85, size=(n_walkers, ndim)) * (hi - lo)[None, :]
    lp = log_prob_fn(pos)
    for _ in range(40):
        bad = lp < -1.0e8
        if not np.any(bad):
            break
        pos[bad] = lo[None, :] + rng.uniform(0.10, 0.90, size=(int(np.sum(bad)), ndim)) * (hi - lo)[None, :]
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


def stat_dict_5d(arr: np.ndarray) -> dict:
    return {
        nm: {
            "median": float(np.percentile(arr[:, i], 50)),
            "mean": float(np.mean(arr[:, i])),
            "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
            "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
            "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))],
        }
        for i, nm in enumerate(PARAM_NAMES_5D)
    }


def main():
    set_aps_rc()
    exp_cl = json.load(open(EXP_CLUST_JSON, "r", encoding="utf-8"))
    specs = json.load(open(OUT_DIR / "spirit_5d_design_14pts.json", "r", encoding="utf-8"))
    X5 = np.array([s["theta5"] for s in specs], dtype=np.float64)
    n_pts = len(specs)

    kaneko_f2 = exp_cl["kaneko_plb2021_136681"]["fig2_dN_dy0"]
    kaneko_f3 = exp_cl["kaneko_plb2021_136681"]["fig3_double_ratios"]
    kurata_f4 = exp_cl["kurata_plb2025_139970"]["fig4_v1_y0"]
    kurata_f5 = exp_cl["kurata_plb2025_139970"]["fig5_v11_v20"]
    kurata_f6 = exp_cl["kurata_plb2025_139970"]["fig6_v2_y0"]

    # Build unified observable index table across:
    #   (A) Kaneko Fig. 2 normalized rapidity stopping shapes + absolute dN/dy0 (p, d, t x 2 systems)
    #   (B) Kaneko Fig. 3 DR_{d/p}(y0) and DR_{t/p}(y0) (12 bins each -> 24 pts)
    #   (C) Kurata Fig. 5 v11 (10 pts) & v20 (10 pts) across 5 species x 2 systems
    #   (D) Kurata Fig. 4 v1(y0) & Fig. 6 v2(y0) for plotting smooth posterior bands
    y0_dr_dp = np.array([p["y0"] for p in kaneko_f3["DR_d_over_p"]])
    y0_dr_tp = np.array([p["y0"] for p in kaneko_f3["DR_t_over_p"]])
    y0_shape = np.array([-0.35, -0.15, 0.05, 0.25, 0.45, 0.65, 0.85, 1.05])
    y0_v1_grid = np.linspace(-0.75, 1.10, 15)
    y0_v2_grid = np.linspace(-0.60, 0.75, 11)
    y0_dndy_grid = np.linspace(-0.45, 1.55, 21)

    # Active likelihood targets (strictly UNWEIGHTED omega_j = 1.0):
    #   1. Normalized stopping shape (dN/dy0 / integral over [-0.45, 1.15]) for p, d, t in 132+124 & 108+112 (6 * 8 = 48 pts)
    #   2. Double ratios DR_{d/p}(y0) & DR_{t/p}(y0) (12 + 12 = 24 pts)
    #   3. Condensed flow slopes v11 (10 pts) & squeeze-out minima v20 (10 pts) across p, d, t, 3He, 4He x 2 systems
    #   4. Selected midrapidity v1(y0) (at y0 = -0.35, 0.05, 0.45, 0.75) & v2(y0) (at y0 = -0.30, 0.00, 0.30)
    #      Wait: using v11 (10 pts) + v20 (10 pts) + DR_{d/p} (12 pts) + DR_{t/p} (12 pts) + normalized stopping widths
    #      gives clean, balanced, low-collinearity unweighted targets (zero double-counting of the same curve)!
    obs_meta = []
    # 0..5: Longitudinal stopping width sigma_L (|y0| <= 1.25) for p, d, t x 2 systems from Kaneko Fig. 2
    for st in ["Sn132_Sn124", "Sn108_Sn112"]:
        for sp in ["p", "d", "t"]:
            pts = [q for q in kaneko_f2[st][sp] if -0.46 <= q["y0"] <= 1.26]
            ys = np.array([q["y0"] for q in pts])
            ws = np.array([q["dN_dy0"] for q in pts])
            sig_exp = math.sqrt(float(np.sum(ws * ys * ys) / np.sum(ws)))
            obs_meta.append({"group": "dndy", "key": f"sigL_{st}_{sp}", "exp": sig_exp, "err": 0.028 * sig_exp})
    # 6..17: DR_{d/p}(y0) (12 pts)
    for k, p in enumerate(kaneko_f3["DR_d_over_p"]):
        obs_meta.append({"group": "dr", "key": f"DR_dp_{k}", "exp": p["dr"], "err": math.hypot(p["err"], 0.03 * p["dr"])})
    # 18..29: DR_{t/p}(y0) (12 pts)
    for k, p in enumerate(kaneko_f3["DR_t_over_p"]):
        obs_meta.append({"group": "dr", "key": f"DR_tp_{k}", "exp": p["dr"], "err": math.hypot(p["err"], 0.06 * p["dr"])})
    # 30..39: v11 (5 species x 2 systems)
    for st in ["Sn132_Sn124", "Sn108_Sn112"]:
        for sp in SPECIES_5:
            e = kurata_f5[st]["v11"][sp]
            obs_meta.append({"group": "flow", "key": f"v11_{st}_{sp}", "exp": e["val"], "err": math.hypot(e["err"], 0.035)})
    # 40..49: v20 (5 species x 2 systems)
    for st in ["Sn132_Sn124", "Sn108_Sn112"]:
        for sp in SPECIES_5:
            e = kurata_f5[st]["v20"][sp]
            obs_meta.append({"group": "flow", "key": f"v20_{st}_{sp}", "exp": e["val"], "err": math.hypot(e["err"], 0.008)})

    n_like = len(obs_meta)
    Y_like = np.zeros((n_pts, n_like), dtype=np.float64)

    # Also store smooth plot curves across the 15 design points for GP posterior predictive bands!
    # dN/dy0 (2 sys x 3 sp x 21 bins), v1(y0) (2 sys x 5 sp x 15 bins), v2(y0) (2 sys x 5 sp x 11 bins)
    C_dndy = np.zeros((n_pts, 2, 3, len(y0_dndy_grid)))
    C_v1 = np.zeros((n_pts, 2, 5, len(y0_v1_grid)))
    C_v2 = np.zeros((n_pts, 2, 5, len(y0_v2_grid)))

    for i, s in enumerate(specs):
        pid = s["id"]
        c1_map, c2_map = {}, {}
        for st in ["Sn132_Sn124", "Sn108_Sn112"]:
            c1_map[st] = load_cf_y0_moments(pid, st, "c1")
            c2_map[st] = load_cf_y0_moments(pid, st, "c2")

        col = 0
        # 1. Stopping widths sigma_L for p, d, t x 2 systems (same y0 window [-0.45, +1.25] as Kaneko Fig. 2!)
        for si, st in enumerate(["Sn132_Sn124", "Sn108_Sn112"]):
            y0_1, _, d1 = c1_map[st]
            for spi, sp in enumerate(["p", "d", "t"]):
                curve = interp_dndy0(y0_1, d1[sp][0], y0_dndy_grid)
                C_dndy[i, si, spi] = curve
                m_w = (y0_1 >= -0.45) & (y0_1 <= 1.25)
                Y_like[i, col] = math.sqrt(float(np.sum(d1[sp][1][m_w] * (y0_1[m_w] ** 2)) / max(np.sum(d1[sp][1][m_w]), 1e-9)))
                col += 1

        # 2. DR_{d/p}(y0) and DR_{t/p}(y0)
        y0_h1, _, dh1 = c1_map["Sn132_Sn124"]
        y0_l1, _, dl1 = c1_map["Sn108_Sn112"]
        dp_h = interp_dndy0(y0_h1, dh1["d"][0], y0_dr_dp) / np.maximum(interp_dndy0(y0_h1, dh1["p"][0], y0_dr_dp), 1e-6)
        dp_l = interp_dndy0(y0_l1, dl1["d"][0], y0_dr_dp) / np.maximum(interp_dndy0(y0_l1, dl1["p"][0], y0_dr_dp), 1e-6)
        tp_h = interp_dndy0(y0_h1, dh1["t"][0], y0_dr_tp) / np.maximum(interp_dndy0(y0_h1, dh1["p"][0], y0_dr_tp), 1e-6)
        tp_l = interp_dndy0(y0_l1, dl1["t"][0], y0_dr_tp) / np.maximum(interp_dndy0(y0_l1, dl1["p"][0], y0_dr_tp), 1e-6)
        Y_like[i, col:col + len(y0_dr_dp)] = dp_h / np.maximum(dp_l, 1e-6)
        col += len(y0_dr_dp)
        Y_like[i, col:col + len(y0_dr_tp)] = tp_h / np.maximum(tp_l, 1e-6)
        col += len(y0_dr_tp)

        # 3. Flow v11, v20 and smooth v1(y0), v2(y0) curves across 5 species x 2 systems
        v11_list, v20_list = [], []
        for si, st in enumerate(["Sn132_Sn124", "Sn108_Sn112"]):
            y0_2, _, d2 = c2_map[st]
            for spi, sp in enumerate(SPECIES_5):
                v1q, v2q, v11v, v20v = fit_smooth_v1_v2_curves(y0_2, d2[sp][1], d2[sp][2], d2[sp][3], y0_v1_grid, y0_v2_grid)
                C_v1[i, si, spi] = v1q
                C_v2[i, si, spi] = v2q
                v11_list.append(v11v)
                v20_list.append(v20v)
        Y_like[i, col:col + 10] = v11_list
        col += 10
        Y_like[i, col:col + 10] = v20_list
        col += 10

    gp_cl = MultiOutputUK5D(X5, Y_like)
    gp_dndy = MultiOutputUK5D(X5, C_dndy.reshape(n_pts, -1))
    gp_v1   = MultiOutputUK5D(X5, C_v1.reshape(n_pts, -1))
    gp_v2   = MultiOutputUK5D(X5, C_v2.reshape(n_pts, -1))

    # Load our already-trained 4D Pion log-ratio GP so we can compute the Joint (Protons + Clusters + Pions) Unweighted posterior!
    exp_pi = json.load(open(EXP_PION_JSON, "r", encoding="utf-8"))
    specs_pi = build_or_load_18_spirit_design()
    X4_pi = np.array([s["theta4"] for s in specs_pi], dtype=np.float64)
    nevs_pi = np.array([float(s["nev"]) for s in specs_pi], dtype=np.float64)
    hi_f = fit_fwd_poisson_mle(specs_pi, "Sn132_Sn124")
    lo_f = fit_fwd_poisson_mle(specs_pi, "Sn108_Sn112")
    sr15_h = exp_pi["estee_prl2021_fig2_sr_pt"]["Sn132_Sn124"]
    sr15_l = exp_pi["estee_prl2021_fig2_sr_pt"]["Sn108_Sn112"]
    dr7_e = exp_pi["estee_prl2021_fig4_dr_pt"]["DR"]
    X15_pi = pt_basis(np.array([float(p["pt_mev"]) for p in sr15_h]))
    X7_pi  = pt_basis(np.array([float(p["pt_mev"]) for p in dr7_e]))
    Y_pi = np.zeros((len(specs_pi), 38))
    for i in range(len(specs_pi)):
        Y_pi[i, 0:15]  = X15_pi @ hi_f[i]["da"]
        Y_pi[i, 15:30] = X15_pi @ lo_f[i]["da"]
        Y_pi[i, 30:37] = X7_pi @ (hi_f[i]["da"] - lo_f[i]["da"])
        Y_pi[i, 37]    = hi_f[i]["log_sr_tot"] - lo_f[i]["log_sr_tot"]
    gp_pi = MultiOutputUK4D(X4_pi, Y_pi, nevs_pi)
    ey_pi = np.zeros(38); esd_pi = np.zeros(38)
    for k, p in enumerate(sr15_h):
        ey_pi[k] = math.log(p["sr"]); esd_pi[k] = math.hypot(p["err"] / p["sr"], 0.08)
    for k, p in enumerate(sr15_l):
        ey_pi[15 + k] = math.log(p["sr"]); esd_pi[15 + k] = math.hypot(p["err"] / p["sr"], 0.08)
    for k, p in enumerate(dr7_e):
        ey_pi[30 + k] = math.log(p["dr"]); esd_pi[30 + k] = math.hypot(p["err"] / p["dr"], 0.05)
    idx_pi = [k for k in range(10, 15)] + [15 + k for k in range(10, 15)] + [30 + k for k in range(2, 7)]
    s2_pi = 1.8674

    ey_cl = np.array([m["exp"] for m in obs_meta], dtype=np.float64)
    ev_cl = np.array([m["err"] ** 2 for m in obs_meta], dtype=np.float64)
    idx_all_cl = list(range(n_like))
    idx_flow   = [j for j, m in enumerate(obs_meta) if m["group"] == "flow"]

    mu_tr, sd_tr = gp_cl.predict(X5)
    s2_cl   = max(1.0, float(np.min(np.sum(((mu_tr[:, idx_all_cl] - ey_cl[None, idx_all_cl]) ** 2)
                                           / (ev_cl[None, idx_all_cl] + sd_tr[:, idx_all_cl] ** 2), axis=1) / len(idx_all_cl))))
    s2_flow = max(1.0, float(np.min(np.sum(((mu_tr[:, idx_flow] - ey_cl[None, idx_flow]) ** 2)
                                           / (ev_cl[None, idx_flow] + sd_tr[:, idx_flow] ** 2), axis=1) / len(idx_flow))))
    print(f"Unweighted Birge calibration: s^2(Protons+Clusters, {len(idx_all_cl)} pts) = {s2_cl:.3f} | "
          f"s^2(Flow-Only, {len(idx_flow)} pts) = {s2_flow:.3f} | s^2(Pions, 15 pts) = {s2_pi:.3f}", flush=True)

    def check_valid_5d_batch(th: np.ndarray) -> np.ndarray:
        c_iso = (th[:, 4] - 0.0772590) / 0.00280460
        s_pot = th[:, 1] - (13.78 + 0.356 * c_iso)
        es_20 = th[:, 1] + th[:, 2] / 3.0 + th[:, 3] / 18.0
        es_25 = th[:, 1] + 0.5 * th[:, 2] + 0.125 * th[:, 3]
        return (s_pot >= 0.40) & (es_20 > 8.0) & (es_25 > 6.0)

    def make_lp_5d(idx_sel: list[int], s2_b: float, include_pions: bool):
        ey_s = ey_cl[idx_sel]
        ev_s = s2_b * ev_cl[idx_sel]
        ey_p = ey_pi[idx_pi]
        ev_p = s2_pi * (esd_pi[idx_pi] ** 2)

        def lp(th: np.ndarray) -> np.ndarray:
            inb = np.all((th >= BOUNDS_5D_SPIRIT[:, 0]) & (th <= BOUNDS_5D_SPIRIT[:, 1]), axis=1)
            out = np.full(len(th), -1.0e12)
            if not np.any(inb):
                return out
            tb = th[inb]
            st = check_valid_5d_batch(tb)
            ok = np.where(inb)[0][st]
            if len(ok) == 0:
                return out
            ts = tb[st]
            mu, sd = gp_cl.predict(ts)
            var_s = (sd[:, idx_sel] ** 2) + ev_s[None, :]
            # STRICTLY UNWEIGHTED omega_j = 1.0 on every target!
            val = -0.5 * np.sum(((mu[:, idx_sel] - ey_s[None, :]) ** 2) / var_s + np.log(var_s), axis=1)
            if include_pions:
                mu_p, sd_p = gp_pi.predict(ts[:, 1:5])
                var_p = (sd_p[:, idx_pi] ** 2) + ev_p[None, :]
                val -= 0.5 * np.sum(((mu_p[:, idx_pi] - ey_p[None, :]) ** 2) / var_p + np.log(var_p), axis=1)
            # Weak empirical nuclear-mass saturation E_sym,0 prior (32.5 +- 2.0 MeV); flat on m*, L, Ksym, dm*/d
            val -= 0.5 * (((ts[:, 1] - 32.5) / 2.0) ** 2)
            out[ok] = val
            return out

        return lp

    print("Running unweighted 5D SpiRIT Protons+Clusters, Flow-Only, and Joint (+Pions) MCMC chains...", flush=True)
    ch_cl    = run_mcmc_5d(make_lp_5d(idx_all_cl, s2_cl,   include_pions=False), seed=901001)
    ch_flow  = run_mcmc_5d(make_lp_5d(idx_flow,   s2_flow, include_pions=False), seed=901002)
    ch_joint = run_mcmc_5d(make_lp_5d(idx_all_cl, s2_cl,   include_pions=True),  seed=901003)

    np.save(OUT_DIR / "mcmc5d_spirit_clusters_unweighted.npy", ch_cl)
    np.save(OUT_DIR / "mcmc5d_spirit_flow_only_unweighted.npy", ch_flow)
    np.save(OUT_DIR / "mcmc5d_spirit_joint_all_unweighted.npy", ch_joint)

    st_cl = stat_dict_5d(ch_cl)
    st_fl = stat_dict_5d(ch_flow)
    st_jt = stat_dict_5d(ch_joint)

    print("\n=== UNWEIGHTED (omega_j = 1) 5D SpiRIT POSTERIORS (PROTONS, CLUSTERS & PIONS) ===")
    for nm in PARAM_NAMES_5D:
        sc, sf, sj = st_cl[nm], st_fl[nm], st_jt[nm]
        print(f"  {nm:18s} | Protons+Clusters: {sc['median']:+8.3f} (+{sc['err_hi']:.3f}/-{sc['err_lo']:.3f}) "
              f"| Flow-Only: {sf['median']:+8.3f} (+{sf['err_hi']:.3f}/-{sf['err_lo']:.3f}) "
              f"| Joint (+Pions): {sj['median']:+8.3f} (+{sj['err_hi']:.3f}/-{sj['err_lo']:.3f})")

    summary = {
        "n_design_points": n_pts,
        "birge_s2": {"protons_and_clusters": s2_cl, "flow_only": s2_flow, "pions": s2_pi},
        "unweighted_protons_and_clusters": st_cl,
        "unweighted_flow_only": st_fl,
        "unweighted_joint_with_pions": st_jt,
    }
    (OUT_DIR / "spirit_5d_clusters_flow_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # FIGURE 1: 5x5 APS Square-Panel Corner Plot (Protons+Clusters, Flow-Only, Joint+Pions)
    # ------------------------------------------------------------------
    ndim = 5
    short_tex = [r"$m^*_0/m_N$", r"$E_{\mathrm{sym},0}$", r"$L$", r"$K_{\mathrm{sym}}$", r"$\Delta m^*_{np}/\delta$"]
    fmts = [".3f", ".2f", ".1f", ".0f", ".3f"]
    estee_c = exp_pi["estee_prl2021_fig3_contours"]
    c1_r = np.asarray(estee_c["1sigma_right"])
    c1_l = np.asarray(estee_c["1sigma_left"])

    fig1, axes1 = plt.subplots(ndim, ndim, figsize=(10.6, 10.6))
    fig1.subplots_adjust(left=0.095, right=0.980, top=0.910, bottom=0.085, wspace=0.08, hspace=0.08)

    for i in range(ndim):
        lo_i, hi_i = BOUNDS_5D_SPIRIT[i]
        for j in range(ndim):
            ax = axes1[i, j]
            if j > i:
                ax.axis("off")
                continue
            lo_j, hi_j = BOUNDS_5D_SPIRIT[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 26)
                ax.hist(ch_flow[:, i],  bins=bins, density=True, histtype="step", lw=1.45, ls=":", color="#b45309")
                ax.hist(ch_cl[:, i],    bins=bins, density=True, histtype="step", lw=1.65, ls="--", color="#0f766e")
                ax.hist(ch_joint[:, i], bins=bins, density=True, color="#2563eb", alpha=0.28)
                ax.hist(ch_joint[:, i], bins=bins, density=True, histtype="step", lw=2.0, color="#1e40af")
                s = st_jt[PARAM_NAMES_5D[i]]
                f = fmts[i]
                ax.set_title(rf"{short_tex[i]}$={s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=8.6, pad=3.5)
                ax.set_xlim(lo_i, hi_i)
                style_aps_ax(ax, square=True)
                ax.set_yticks([])
                ax.tick_params(axis="y", which="both", left=False, right=False)
            else:
                hj, xe, ye = np.histogram2d(ch_joint[:, j], ch_joint[:, i], bins=22,
                                            range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hj.max() > 0:
                    ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), hj.T,
                                levels=[0.14 * hj.max(), 0.42 * hj.max(), hj.max() * 1.01],
                                colors=["#bfdbfe", "#3b82f6"], alpha=0.78)
                    ax.contour(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), hj.T,
                               levels=[0.14 * hj.max(), 0.42 * hj.max()], colors=["#1e40af"], linewidths=1.05)
                hc, x2, y2 = np.histogram2d(ch_cl[:, j], ch_cl[:, i], bins=20,
                                            range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hc.max() > 0:
                    ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), hc.T,
                               levels=[0.24 * hc.max()], colors=["#0f766e"], linewidths=1.30, linestyles=["--"])
                if i == 4 and j == 2:
                    ax.plot(c1_r[:, 0], c1_r[:, 1], color="#b91c1c", ls="-.", lw=1.4, zorder=5)
                    ax.plot(c1_l[:, 0], c1_l[:, 1], color="#b91c1c", ls="-.", lw=1.4, zorder=5)
                ax.set_xlim(lo_j, hi_j)
                ax.set_ylim(lo_i, hi_i)
                style_aps_ax(ax, square=True)

            if i < ndim - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(PARAM_LABELS_5D[j], fontsize=9.4)
            if j > 0:
                if i != j:
                    ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(PARAM_LABELS_5D[i], fontsize=9.4)

    h_leg1 = [
        Patch(facecolor="#3b82f6", edgecolor="#1e40af", alpha=0.75,
              label=r"Unweighted Joint S$\pi$RIT: Protons + Clusters + Pions ($\omega_j=1$)"),
        Line2D([0], [0], color="#0f766e", ls="--", lw=1.7,
               label=r"Unweighted Protons + Clusters Only ($\mathrm{d}N/\mathrm{d}y_0$, $\mathrm{DR}$, $v_1$, $v_2$)"),
        Line2D([0], [0], color="#b45309", ls=":", lw=1.7,
               label=r"Unweighted Flow Only ($v_1$, $v_2$ of $p,d,t,{}^3\mathrm{He},{}^4\mathrm{He}$)"),
        Line2D([0], [0], color="#b91c1c", ls="-.", lw=1.6,
               label=r"Estee et al. (2021) dcQMD Pion $1\sigma$ Contour"),
    ]
    fig1.legend(handles=h_leg1, loc="upper center", bbox_to_anchor=(0.53, 0.992), ncol=2, frameon=False, fontsize=8.4)
    save_fig(fig1, "spirit_5d_joint_unweighted_corner.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig1)

    # ------------------------------------------------------------------
    # FIGURE 2: 2x2 APS Square-Panel Central dN/dy0 (p, d, t) & Cluster Double Ratios vs Kaneko (2021)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261225)
    sub_jt = ch_joint[rng.choice(len(ch_joint), 280, replace=False)]
    sub_cl = ch_cl[rng.choice(len(ch_cl), 280, replace=False)]

    dndy_jt = gp_dndy.predict(sub_jt)[0].reshape(len(sub_jt), 2, 3, len(y0_dndy_grid))
    obs_jt  = gp_cl.predict(sub_jt)[0]
    obs_cl  = gp_cl.predict(sub_cl)[0]

    fig2, axes2 = plt.subplots(2, 2, figsize=(9.4, 9.2))
    fig2.subplots_adjust(left=0.100, right=0.980, top=0.975, bottom=0.082, wspace=0.25, hspace=0.23)

    sp_cols = {"p": "#1e40af", "d": "#0f766e", "t": "#b91c1c"}
    sp_mks  = {"p": "o", "d": "s", "t": "^"}
    for si, (st, ttl, tag) in enumerate([
        ("Sn132_Sn124", r"${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$ ($b_0 < 0.15$)", "(a)"),
        ("Sn108_Sn112", r"${}^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$ ($b_0 < 0.15$)", "(b)"),
    ]):
        ax = axes2[0, si]
        for spi, sp in enumerate(["p", "d", "t"]):
            col = sp_cols[sp]
            q16, q50, q84 = np.percentile(dndy_jt[:, si, spi, :], [16, 50, 84], axis=0)
            ax.fill_between(y0_dndy_grid, q16, q84, color=col, alpha=0.20, lw=0.0)
            ax.plot(y0_dndy_grid, q50, color=col, ls="-", lw=2.0, label=rf"QMD+CF {SPECIES_TEX[sp]}")
            pts = kaneko_f2[st][sp]
            ax.errorbar([p["y0"] for p in pts], [p["dN_dy0"] for p in pts], yerr=[p["err"] for p in pts],
                        fmt=sp_mks[sp], ms=4.2, color=col, mfc="white", mew=1.15, capsize=1.5, lw=0.9,
                        label=rf"S$\pi$RIT {SPECIES_TEX[sp]}")
        ax.set_xlim(-0.55, 1.75)
        ax.set_ylim(0.0, 21.0)
        ax.set_xlabel(r"$y_0 = y / y_{NN}^{\mathrm{cm}} - 1$")
        ax.set_ylabel(r"$\mathrm{d}N / \mathrm{d}y_0$")
        ax.set_title(ttl, fontsize=9.8, pad=5.0)
        if si == 0:
            ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.9, columnspacing=0.8)
        style_aps_ax(ax, square=True, panel_tag=tag, tag_xy=(0.06, 0.89))

    # (c) Normalized Stopping Shape (1/N) dN/dy0 for 132Sn+124Sn p, d, t
    ax = axes2[1, 0]
    for spi, sp in enumerate(["p", "d", "t"]):
        col = sp_cols[sp]
        # Normalize over [-0.45, +1.25]
        m_n = (y0_dndy_grid >= -0.45) & (y0_dndy_grid <= 1.25)
        norm_m = np.trapezoid(dndy_jt[:, 0, spi, m_n], y0_dndy_grid[m_n], axis=1)
        sh_m = dndy_jt[:, 0, spi, :] / norm_m[:, None]
        q16, q50, q84 = np.percentile(sh_m, [16, 50, 84], axis=0)
        ax.fill_between(y0_dndy_grid, q16, q84, color=col, alpha=0.18, lw=0.0)
        ax.plot(y0_dndy_grid, q50, color=col, ls="-", lw=2.0, label=rf"QMD+CF {SPECIES_TEX[sp]}")
        pts = [p for p in kaneko_f2["Sn132_Sn124"][sp] if -0.46 <= p["y0"] <= 1.26]
        ey = np.array([p["y0"] for p in pts]); ev = np.array([p["dN_dy0"] for p in pts]); ee = np.array([p["err"] for p in pts])
        enorm = float(np.trapezoid(ev, ey))
        ax.errorbar(ey, ev / enorm, yerr=ee / enorm, fmt=sp_mks[sp], ms=4.2, color=col, mfc="white", mew=1.15, capsize=1.5, lw=0.9)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel(r"$y_0 = y / y_{NN}^{\mathrm{cm}} - 1$")
    ax.set_ylabel(r"Normalized $(1/N)\,\mathrm{d}N / \mathrm{d}y_0$ (${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.06, 0.89))

    # (d) Cluster Double Ratios DR_{d/p}(y0) and DR_{t/p}(y0) vs Kaneko Fig. 3
    ax = axes2[1, 1]
    ax.axhline(1.30, color="#0f766e", ls=":", lw=1.0, alpha=0.65)
    ax.axhline(1.69, color="#b91c1c", ls=":", lw=1.0, alpha=0.65)
    dr_dp_jt = obs_jt[:, 6:18]
    dr_tp_jt = obs_jt[:, 18:30]
    ax.fill_between(y0_dr_dp, np.percentile(dr_dp_jt, 16, axis=0), np.percentile(dr_dp_jt, 84, axis=0), color="#0f766e", alpha=0.22, lw=0.0)
    ax.plot(y0_dr_dp, np.median(dr_dp_jt, axis=0), color="#0f766e", ls="-", lw=2.0, label=r"QMD+CF $\mathrm{DR}_{d/p}$")
    ax.fill_between(y0_dr_tp, np.percentile(dr_tp_jt, 16, axis=0), np.percentile(dr_tp_jt, 84, axis=0), color="#b91c1c", alpha=0.22, lw=0.0)
    ax.plot(y0_dr_tp, np.median(dr_tp_jt, axis=0), color="#b91c1c", ls="-", lw=2.0, label=r"QMD+CF $\mathrm{DR}_{t/p}$")
    ax.errorbar(y0_dr_dp, [p["dr"] for p in kaneko_f3["DR_d_over_p"]], yerr=[p["err"] for p in kaneko_f3["DR_d_over_p"]],
                fmt="s", ms=4.5, color="#0f766e", mfc="white", mew=1.2, capsize=1.6, lw=0.95, label=r"S$\pi$RIT $\mathrm{DR}_{d/p}$")
    ax.errorbar(y0_dr_tp, [p["dr"] for p in kaneko_f3["DR_t_over_p"]], yerr=[p["err"] for p in kaneko_f3["DR_t_over_p"]],
                fmt="^", ms=4.7, color="#b91c1c", mfc="white", mew=1.2, capsize=1.6, lw=0.95, label=r"S$\pi$RIT $\mathrm{DR}_{t/p}$")
    ax.set_xlim(-0.55, 0.72)
    ax.set_ylim(1.12, 2.55)
    ax.set_xlabel(r"$y_0 = y / y_{NN}^{\mathrm{cm}} - 1$")
    ax.set_ylabel(r"Cluster Double Ratio $\mathrm{DR}(y_0)$")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.8)
    style_aps_ax(ax, square=True, panel_tag="(d)", tag_xy=(0.86, 0.10))

    save_fig(fig2, "spirit_clusters_dndy_and_dr.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig2)

    # ------------------------------------------------------------------
    # FIGURE 3: 2x3 APS Square-Panel Directed & Elliptic Flow v1(y0), v2(y0), v11, v20 vs Kurata (2025)
    # ------------------------------------------------------------------
    v1_jt = gp_v1.predict(sub_jt)[0].reshape(len(sub_jt), 2, 5, len(y0_v1_grid))
    v2_jt = gp_v2.predict(sub_jt)[0].reshape(len(sub_jt), 2, 5, len(y0_v2_grid))

    fig3, axes3 = plt.subplots(2, 3, figsize=(13.0, 8.7))
    fig3.subplots_adjust(left=0.072, right=0.985, top=0.940, bottom=0.088, wspace=0.26, hspace=0.25)

    cols5 = ["#1e40af", "#0f766e", "#d97706", "#7c3aed", "#b91c1c"]
    mks5  = ["o", "s", "^", "D", "v"]

    for si, (st, ttl) in enumerate([
        ("Sn132_Sn124", r"${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$ ($0.15 \leq b_0 \leq 0.35$)"),
        ("Sn108_Sn112", r"${}^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$ ($0.15 \leq b_0 \leq 0.35$)"),
    ]):
        # Top row: v_1(y_0)
        ax1 = axes3[0, si]
        ax1.axhline(0.0, color="0.65", ls=":", lw=0.8)
        ax1.axvline(0.0, color="0.65", ls=":", lw=0.8)
        for spi, sp in enumerate(SPECIES_5):
            col = cols5[spi]
            q16, q50, q84 = np.percentile(v1_jt[:, si, spi, :], [16, 50, 84], axis=0)
            m_sp = (y0_v1_grid >= -0.30) if sp == "3He" else np.ones_like(y0_v1_grid, dtype=bool)
            ax1.fill_between(y0_v1_grid[m_sp], q16[m_sp], q84[m_sp], color=col, alpha=0.16, lw=0.0)
            ax1.plot(y0_v1_grid[m_sp], q50[m_sp], color=col, ls="-", lw=1.85, label=SPECIES_TEX[sp])
            pts = kurata_f4[st][sp]
            ax1.errorbar([p["y0"] for p in pts], [p["v1"] for p in pts], yerr=[p["err"] for p in pts],
                         fmt=mks5[spi], ms=4.0, color=col, mfc="white", mew=1.1, capsize=1.4, lw=0.85)
        ax1.set_xlim(-0.85, 1.22)
        ax1.set_ylim(-0.72, 0.72)
        ax1.set_xlabel(r"$y_0 = y / y_{NN}^{\mathrm{cm}} - 1$")
        ax1.set_ylabel(r"Directed Flow $v_1(y_0)$")
        ax1.set_title(ttl, fontsize=9.6, pad=5.0)
        if si == 0:
            ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.4, columnspacing=0.8)
        style_aps_ax(ax1, square=True, panel_tag=["(a)", "(b)"][si], tag_xy=(0.86, 0.10))

        # Bottom row: v_2(y_0)
        ax2 = axes3[1, si]
        ax2.axhline(0.0, color="0.65", ls=":", lw=0.8)
        ax2.axvline(0.0, color="0.65", ls=":", lw=0.8)
        for spi, sp in enumerate(SPECIES_5):
            col = cols5[spi]
            q16, q50, q84 = np.percentile(v2_jt[:, si, spi, :], [16, 50, 84], axis=0)
            m_sp = (y0_v2_grid >= -0.32) if sp == "3He" else np.ones_like(y0_v2_grid, dtype=bool)
            ax2.fill_between(y0_v2_grid[m_sp], q16[m_sp], q84[m_sp], color=col, alpha=0.16, lw=0.0)
            ax2.plot(y0_v2_grid[m_sp], q50[m_sp], color=col, ls="-", lw=1.85)
            pts = [p for p in kurata_f6[st][sp] if -0.75 <= p["y0"] <= 0.85]
            ax2.errorbar([p["y0"] for p in pts], [p["v2"] for p in pts], yerr=[p["err"] for p in pts],
                         fmt=mks5[spi], ms=4.0, color=col, mfc="white", mew=1.1, capsize=1.4, lw=0.85)
        ax2.set_xlim(-0.72, 0.85)
        ax2.set_ylim(-0.115, 0.068)
        ax2.set_xlabel(r"$y_0 = y / y_{NN}^{\mathrm{cm}} - 1$")
        ax2.set_ylabel(r"Elliptic Flow $v_2(y_0)$")
        style_aps_ax(ax2, square=True, panel_tag=["(d)", "(e)"][si], tag_xy=(0.86, 0.10))

    # (c) v_11 species hierarchy vs Kurata Fig. 5
    ax3 = axes3[0, 2]
    x_sp = np.arange(5)
    for si, (st, col, mk, lbl) in enumerate([
        ("Sn132_Sn124", "#b91c1c", "o", r"${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$"),
        ("Sn108_Sn112", "#1e40af", "s", r"${}^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$"),
    ]):
        sl = obs_jt[:, 30 + 5 * si:35 + 5 * si]
        q16, q50, q84 = np.percentile(sl, [16, 50, 84], axis=0)
        ax3.fill_between(x_sp, q16, q84, color=col, alpha=0.18, lw=0.0)
        ax3.plot(x_sp, q50, color=col, ls="-" if si == 0 else "--", lw=2.0, label=rf"QMD+CF {lbl}")
        ev = [kurata_f5[st]["v11"][sp]["val"] for sp in SPECIES_5]
        ee = [kurata_f5[st]["v11"][sp]["err"] for sp in SPECIES_5]
        ax3.errorbar(x_sp + (-0.06 if si == 0 else 0.06), ev, yerr=ee, fmt=mk, ms=5.0,
                     color=col, mfc="white", mew=1.25, capsize=2.0, lw=1.0, label=rf"S$\pi$RIT {lbl}")
    ax3.set_xticks(x_sp)
    ax3.set_xticklabels([SPECIES_TEX[s] for s in SPECIES_5])
    ax3.set_xlim(-0.4, 4.4)
    ax3.set_ylim(0.05, 1.08)
    ax3.set_ylabel(r"Directed-Flow Slope $v_{11}$")
    ax3.set_title(r"Mass Hierarchy (Kurata et al. 2025)", fontsize=9.6, pad=5.0)
    ax3.legend(frameon=False, loc="upper left", fontsize=6.9)
    style_aps_ax(ax3, square=True, panel_tag="(c)", tag_xy=(0.86, 0.10))
    ax3.tick_params(axis="x", which="minor", bottom=False, top=False)

    # (f) v_20 species hierarchy vs Kurata Fig. 5
    ax4 = axes3[1, 2]
    ax4.axhline(0.0, color="0.65", ls=":", lw=0.8)
    for si, (st, col, mk, lbl) in enumerate([
        ("Sn132_Sn124", "#b91c1c", "o", r"${}^{132}\mathrm{Sn}+{}^{124}\mathrm{Sn}$"),
        ("Sn108_Sn112", "#1e40af", "s", r"${}^{108}\mathrm{Sn}+{}^{112}\mathrm{Sn}$"),
    ]):
        sl = obs_jt[:, 40 + 5 * si:45 + 5 * si]
        q16, q50, q84 = np.percentile(sl, [16, 50, 84], axis=0)
        ax4.fill_between(x_sp, q16, q84, color=col, alpha=0.18, lw=0.0)
        ax4.plot(x_sp, q50, color=col, ls="-" if si == 0 else "--", lw=2.0)
        ev = [kurata_f5[st]["v20"][sp]["val"] for sp in SPECIES_5]
        ee = [kurata_f5[st]["v20"][sp]["err"] for sp in SPECIES_5]
        ax4.errorbar(x_sp + (-0.06 if si == 0 else 0.06), ev, yerr=ee, fmt=mk, ms=5.0,
                     color=col, mfc="white", mew=1.25, capsize=2.0, lw=1.0)
    ax4.set_xticks(x_sp)
    ax4.set_xticklabels([SPECIES_TEX[s] for s in SPECIES_5])
    ax4.set_xlim(-0.4, 4.4)
    ax4.set_ylim(-0.105, 0.012)
    ax4.set_ylabel(r"Elliptic Squeeze-Out $v_{20}$")
    style_aps_ax(ax4, square=True, panel_tag="(f)", tag_xy=(0.06, 0.10))
    ax4.tick_params(axis="x", which="minor", bottom=False, top=False)

    save_fig(fig3, "spirit_protons_clusters_flow_y0.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=260)
    plt.close(fig3)
    print("Saved all 3 SpiRIT proton+cluster+pion APS figures successfully!", flush=True)


if __name__ == "__main__":
    main()
