#!/usr/bin/env python3
"""
Exact 8D Nuclear EoS + Full Saturating Lorentzian MDI Parameter Space, Fast Vectorized 2D-Table
EoS/Symmetry Surrogates, and 28-Point Maximin Thermodynamically-Stable 8D Latin-Hypercube Generator:
  theta_8D = (K_0 [MeV], Q_0 [MeV], m*_0/m_N, Lambda_0 [GeV], kappa_md, beta_Lambda, L [MeV], K_sym [MeV])
"""
from __future__ import annotations

import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HBARC, MN, RHO0, cmd_from_mstar_ratio, ekin_fermi, pair_fmd

FOPI_8D_DIR = ROOT / "output" / "fopi_0400_to_1500_8d_mdi_400ev"
DESIGN_8D_JSON = FOPI_8D_DIR / "design_28_8d_mdi_specs.json"
EPS2_LAM = 1.0e-3

PARAM_NAMES_8D = [
    "K0_mev", "Q0_mev", "mstar_ratio", "lam0_gev",
    "kappa_md", "beta_lam", "L_mev", "Ksym_mev",
]
PARAM_LABELS_8D = [
    r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0/m_N$", r"$\Lambda_0$ [GeV]",
    r"$\kappa_{\rm md}$", r"$\beta_\Lambda$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]",
]

# Full 8D MCMC & GP domain
BOUNDS_8D_EOS = np.array([
    [185.0,  365.0],   # 0: K_0 [MeV]
    [-520.0, 240.0],   # 1: Q_0 [MeV]
    [0.58,   0.88],    # 2: m*_0 / m_N
    [0.40,   0.85],    # 3: Lambda_0 [GeV]
    [0.00,   0.55],    # 4: kappa_md
    [-0.05,  0.45],    # 5: beta_Lambda
    [38.0,   96.0],    # 6: L [MeV]
    [-235.0,  55.0],   # 7: K_sym [MeV]
], dtype=float)

# Design LHS sub-box (well-conditioned interior + full MDI coverage)
BOUNDS_8D_LHS = np.array([
    [192.0,  345.0],   # K_0 [MeV]
    [-485.0, 185.0],   # Q_0 [MeV]
    [0.60,   0.86],    # m*_0 / m_N
    [0.42,   0.83],    # Lambda_0 [GeV]
    [0.00,   0.52],    # kappa_md
    [-0.03,  0.42],    # beta_Lambda
    [42.0,   92.0],    # L [MeV]
    [-215.0,  42.0],   # K_sym [MeV]
], dtype=float)

# N3LO Chiral EFT saturation priors on saturation-density parameters (0,1,2,6,7);
# Weak optical-scale prior on Lambda_0 (0.58 +- 0.16 GeV) and flat priors on (kappa_md, beta_Lambda) (sd = 1e6)
PRIOR_8D_MU = np.array([240.0, -350.0, 0.750, 0.580, 0.20, 0.18, 59.8, -110.0], dtype=float)
PRIOR_8D_SD = np.array([20.0,   150.0, 0.065, 0.160, 1.0e6, 1.0e6, 8.2,   70.0], dtype=float)


def esym0_and_ciso_from_L(L_mev: float | np.ndarray):
    esym0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (L_mev - 59.80)
    c_iso = np.clip(8.0 * (92.99 - L_mev) / (92.99 - 59.80), -2.0, 11.0)
    return esym0, c_iso


class Fast8DEosSurrogate:
    """Exact bilinear-table vectorized evaluator of P_SNM(u), E_sym(u), and supra-saturation stability across 8D."""
    def __init__(self):
        self.u_grid = np.linspace(0.40, 3.10, 55)
        self.u_sym = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], dtype=float)
        self.lam_tab = np.linspace(0.28, 1.25, 56)
        self.u_tab = np.linspace(0.38, 3.15, 64)

        self.ekin_tab = np.zeros(len(self.u_tab))
        self.esym_kin_tab = np.zeros(len(self.u_tab))
        self.f_snm = np.zeros((len(self.u_tab), len(self.lam_tab)))
        self.g_sym0 = np.zeros((len(self.u_tab), len(self.lam_tab)))
        self.g_sym1 = np.zeros((len(self.u_tab), len(self.lam_tab)))

        d0 = 0.02
        fn, fp = 0.5 * (1.0 + d0), 0.5 * (1.0 - d0)
        for iu, u in enumerate(self.u_tab):
            pF = HBARC * (1.5 * math.pi ** 2 * RHO0 * u) ** (1.0 / 3.0)
            pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fn) ** (1.0 / 3.0)
            pFp = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fp) ** (1.0 / 3.0)
            ek0 = ekin_fermi(pF)
            self.ekin_tab[iu] = ek0
            self.esym_kin_tab[iu] = ((fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp) - ek0) / (d0 * d0)) * 1.0e3
            for il, lv in enumerate(self.lam_tab):
                f00 = pair_fmd(pF, pF, float(lv))
                fnn = pair_fmd(pFn, pFn, float(lv))
                fpp = pair_fmd(pFp, pFp, float(lv))
                fnp = pair_fmd(pFn, pFp, float(lv))
                self.f_snm[iu, il] = f00
                s_same = fn * fn * fnn + fp * fp * fpp
                s_diff = 2.0 * fn * fp * fnp
                self.g_sym0[iu, il] = (0.5 * u * (s_same + s_diff - f00) / (d0 * d0)) * 1.0e3
                self.g_sym1[iu, il] = (0.5 * u * (s_same - s_diff) / (d0 * d0)) * 1.0e3

        self.lam0_g = np.linspace(0.36, 0.90, 55)
        pF0 = HBARC * (1.5 * math.pi ** 2 * RHO0) ** (1.0 / 3.0)
        EF0 = math.sqrt(MN * MN + pF0 * pF0)
        self.EF0 = EF0
        self.cmd_scale_g = np.array([
            cmd_from_mstar_ratio(0.75, float(l0)) / (1.0 / (0.75 * MN) - 1.0 / EF0)
            for l0 in self.lam0_g
        ])

    def cmd_batch_gev(self, ms: np.ndarray, lam0: np.ndarray) -> np.ndarray:
        sc = np.interp(lam0, self.lam0_g, self.cmd_scale_g)
        return (1.0 / (ms * MN) - 1.0 / self.EF0) * sc

    def _bilerp(self, table: np.ndarray, u_mat: np.ndarray, lam_mat: np.ndarray) -> np.ndarray:
        du = self.u_tab[1] - self.u_tab[0]
        dl = self.lam_tab[1] - self.lam_tab[0]
        fu = np.clip((u_mat - self.u_tab[0]) / du, 0.0, len(self.u_tab) - 1.0001)
        fl = np.clip((lam_mat - self.lam_tab[0]) / dl, 0.0, len(self.lam_tab) - 1.0001)
        iu = fu.astype(np.int32); il = fl.astype(np.int32)
        wu = fu - iu; wl = fl - il
        return ((1.0 - wu) * (1.0 - wl) * table[iu, il] + (1.0 - wu) * wl * table[iu, il + 1]
                + wu * (1.0 - wl) * table[iu + 1, il] + wu * wl * table[iu + 1, il + 1])

    def _e_kmp_mat(self, u_vec: np.ndarray, cmd: np.ndarray, lam0: np.ndarray, kap: np.ndarray, bl: np.ndarray) -> np.ndarray:
        u = u_vec[None, :]
        chi = np.maximum(0.25, 1.0 + bl[:, None] * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
        psi = (1.0 + kap[:, None]) / (1.0 + kap[:, None] * u)
        lam_eff = lam0[:, None] * chi
        f_md = self._bilerp(self.f_snm, np.broadcast_to(u, lam_eff.shape), lam_eff)
        ek = np.interp(u_vec, self.u_tab, self.ekin_tab)[None, :]
        return ek + 0.5 * cmd[:, None] * u * psi * f_md

    def eval_snm_batch(self, th8: np.ndarray):
        K0, Q0, ms, lam0, kap, bl = th8[:, 0], th8[:, 1], th8[:, 2], th8[:, 3], th8[:, 4], th8[:, 5]
        cmd = self.cmd_batch_gev(ms, lam0)
        h = 2.0e-3
        u5 = np.array([1.0 - 2 * h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2 * h])
        e5 = self._e_kmp_mat(u5, cmd, lam0, kap, bl)
        e0 = e5[:, 2]
        d1 = (-e5[:, 4] + 8 * e5[:, 3] - 8 * e5[:, 1] + e5[:, 0]) / (12.0 * h)
        d2 = (-e5[:, 4] + 16 * e5[:, 3] - 30 * e0 + 16 * e5[:, 1] - e5[:, 0]) / (12.0 * h * h)
        d3 = (e5[:, 4] - 2 * e5[:, 3] + 2 * e5[:, 1] - e5[:, 0]) / (2.0 * h ** 3)
        r0, r1 = -0.0160 - e0, -d1
        r2, r3 = (K0 * 1.0e-3) / 9.0 - d2, (Q0 * 1.0e-3) / 27.0 - d3
        c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
        c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
        c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
        c1 = r0 - c2 - c3 - c4

        ek_g = self._e_kmp_mat(self.u_grid, cmd, lam0, kap, bl)
        u = self.u_grid[None, :]
        e_mev = (ek_g + c1[:, None] * u + c2[:, None] * (u ** (4.0 / 3.0)) + c3[:, None] * (u ** 2) + c4[:, None] * (u ** 3)) * 1.0e3
        p_mev = RHO0 * (u ** 2) * np.gradient(e_mev, self.u_grid[1] - self.u_grid[0], axis=1)
        u_sup = (self.u_grid >= 1.05) & (self.u_grid <= 3.00)
        stable = np.all(np.diff(p_mev[:, u_sup], axis=1) > 0.05, axis=1)
        return e_mev, p_mev, stable

    def eval_esym_batch(self, th8: np.ndarray, u_eval: np.ndarray | None = None):
        ms, lam0, kap, bl, L, Ksym = th8[:, 2], th8[:, 3], th8[:, 4], th8[:, 5], th8[:, 6], th8[:, 7]
        cmd = self.cmd_batch_gev(ms, lam0)
        s0_t, c_iso_mev = esym0_and_ciso_from_L(L)
        c_iso = c_iso_mev * 1.0e-3
        u_vec = self.u_sym if u_eval is None else u_eval

        def es_kmp(uv):
            u = uv[None, :]
            chi = np.maximum(0.25, 1.0 + bl[:, None] * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
            psi = (1.0 + kap[:, None]) / (1.0 + kap[:, None] * u)
            le = lam0[:, None] * chi
            ub = np.broadcast_to(u, le.shape)
            g0 = self._bilerp(self.g_sym0, ub, le)
            g1 = self._bilerp(self.g_sym1, ub, le)
            ek = np.interp(uv, self.u_tab, self.esym_kin_tab)[None, :]
            return ek + psi * (cmd[:, None] * g0 + c_iso[:, None] * g1)

        h = 2.0e-3
        s3 = es_kmp(np.array([1.0 - h, 1.0, 1.0 + h]))
        e0 = s3[:, 1]
        Lk = 3.0 * (s3[:, 2] - s3[:, 0]) / (2.0 * h)
        Kk = 9.0 * (s3[:, 2] - 2.0 * e0 + s3[:, 0]) / (h * h)
        r0 = np.maximum(0.5, s0_t - e0); r1 = (L - Lk) / 3.0; r2 = (Ksym - Kk) / 9.0
        s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
        ek_u = es_kmp(u_vec)
        u = u_vec[None, :]
        es = ek_u + s1[:, None] * u + s32[:, None] * (u ** 1.5) + s2[:, None] * (u ** 2)
        stable = np.all((es >= 6.0) & (es <= 145.0), axis=1)
        return es, stable


class UniversalKriging8DEos:
    """Heteroscedastic Ordinary ARD Matern-5/2 GP over 8D (EoS + 4 MDI) space BOUNDS_8D_EOS."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, y_err: np.ndarray):
        from scipy.optimize import minimize
        valid = np.isfinite(y) & np.isfinite(y_err) & (y_err < 0.35)
        if np.count_nonzero(valid) < 16:
            valid = np.isfinite(y) & np.isfinite(y_err)
        self.ndim = BOUNDS_8D_EOS.shape[0]
        self.X = (X_raw[valid] - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
        self.y = y[valid]
        self.nug_mc = np.maximum(y_err[valid], 1.2e-3) ** 2
        self.H = np.column_stack([np.ones(len(self.X)), np.zeros_like(self.X)])
        m0 = float(np.average(self.y, weights=1.0 / np.maximum(self.nug_mc, 1.0e-5)))
        res0 = self.y - m0
        s0 = max(float(np.std(res0)), 2.0e-3)
        d = self.ndim

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0]); ls = np.exp(hp[1:1 + d]); sn2 = math.exp(2.0 * hp[1 + d])
            K = self._kern(self.X, self.X, sf2, ls) + np.diag(self.nug_mc + sn2 + 1.0e-6 * sf2)
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1.0e9
            return 0.5 * (float(res0 @ np.linalg.solve(K, res0)) + logdet) + 0.06 * float(np.sum((hp[1:1 + d] - 0.35) ** 2))

        p0 = [math.log(s0)] + [0.35] * d + [math.log(0.25 * s0)]
        bnds = [(-8.0, 2.5)] + [(-0.45, 1.95)] * d + [(-10.0, 0.0)]
        opt = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        self.sf2 = math.exp(2.0 * opt.x[0]); self.ls = np.exp(opt.x[1:1 + d]); self.sn2 = math.exp(2.0 * opt.x[1 + d])
        self.K = self._kern(self.X, self.X, self.sf2, self.ls) + np.diag(self.nug_mc + self.sn2 + 1.0e-6 * self.sf2)
        self.K_inv = np.linalg.inv(self.K)
        one = np.ones((len(self.X), 1))
        c00 = 1.0 / max(float((one.T @ self.K_inv @ one)[0, 0]), 1.0e-12)
        b0 = c00 * float((one.T @ (self.K_inv @ self.y))[0])
        self.C_beta = np.zeros((1 + d, 1 + d)); self.C_beta[0, 0] = c00
        self.beta = np.zeros(1 + d); self.beta[0] = b0
        self.alpha = self.K_inv @ (self.y - b0)

    @staticmethod
    def _kern(A: np.ndarray, B: np.ndarray, sf2: float, ls: np.ndarray):
        diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1.0e-14)
        s5 = math.sqrt(5.0) * r
        return sf2 * (1.0 + s5 + (5.0 / 3.0) * (r * r)) * np.exp(-s5)

    def predict(self, X_raw_q: np.ndarray):
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS_8D_EOS[:, 0]) / (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Ks = self._kern(Xq, self.X, self.sf2, self.ls)
        mu = Hq @ self.beta + Ks @ self.alpha
        v_sk = np.maximum(0.0, self.sf2 + self.sn2 - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks))
        R = Hq - Ks @ (self.K_inv @ self.H)
        return mu, v_sk + np.maximum(0.0, np.einsum("ia,ab,ib->i", R, self.C_beta, R))


def build_or_load_28_8d_specs(surr: Fast8DEosSurrogate | None = None) -> list[tuple[str, dict]]:
    FOPI_8D_DIR.mkdir(parents=True, exist_ok=True)
    if DESIGN_8D_JSON.exists():
        raw = json.load(open(DESIGN_8D_JSON, "r", encoding="utf-8"))
        return [(row["tag"], row) for row in raw]

    if surr is None:
        surr = Fast8DEosSurrogate()

    anchors_th = [
        ("anc0_chieft_gbd", [240.0, -394.7, 0.7505, 0.560, 0.000, 0.000, 59.80, -51.3]),
        ("anc1_sat_best",   [252.2, -424.3, 0.7190, 0.560, 0.180, 0.180, 65.80,  -3.9]),
        ("anc2_stiff_sat",  [335.0, +110.0, 0.7800, 0.740, 0.320, 0.280, 82.00, -18.0]),
    ]
    anc_mat = np.array([a[1] for a in anchors_th], dtype=float)
    anc_norm = (anc_mat - BOUNDS_8D_LHS[:, 0]) / (BOUNDS_8D_LHS[:, 1] - BOUNDS_8D_LHS[:, 0])

    rng = np.random.default_rng(20261219)
    n_lhs, ndim = 25, 8
    best_X, best_dmin = None, -1.0
    for _ in range(3500):
        U = np.zeros((n_lhs, ndim))
        for d in range(ndim):
            perm = rng.permutation(n_lhs)
            U[:, d] = (perm + rng.uniform(0.15, 0.85, size=n_lhs)) / n_lhs
        X_try = BOUNDS_8D_LHS[:, 0] + U * (BOUNDS_8D_LHS[:, 1] - BOUNDS_8D_LHS[:, 0])
        _, _, st1 = surr.eval_snm_batch(X_try)
        _, st2 = surr.eval_esym_batch(X_try)
        if not np.all(st1 & st2):
            for idx_bad in np.where(~(st1 & st2))[0]:
                for q_try in np.linspace(max(X_try[idx_bad, 1], -360.0), 180.0, 12):
                    X_try[idx_bad, 1] = q_try
                    _, _, ok1 = surr.eval_snm_batch(X_try[idx_bad:idx_bad + 1])
                    _, ok2 = surr.eval_esym_batch(X_try[idx_bad:idx_bad + 1])
                    if ok1[0] and ok2[0]:
                        break
            _, _, st1 = surr.eval_snm_batch(X_try)
            _, st2 = surr.eval_esym_batch(X_try)
            if not np.all(st1 & st2):
                continue
        Un = (X_try - BOUNDS_8D_LHS[:, 0]) / (BOUNDS_8D_LHS[:, 1] - BOUNDS_8D_LHS[:, 0])
        all_u = np.vstack([anc_norm, Un])
        diff = all_u[:, None, :] - all_u[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1)) + np.eye(len(all_u)) * 1e9
        dmin = float(np.min(dist))
        if dmin > best_dmin:
            best_dmin = dmin
            best_X = X_try.copy()

    rows_out = []
    all_pts = list(anchors_th) + [(f"md{i:02d}", best_X[i].tolist()) for i in range(n_lhs)]
    for tag, th in all_pts:
        th_a = np.array([th], dtype=float)
        cmd_mev = float(surr.cmd_batch_gev(th_a[:, 2], th_a[:, 3])[0] * 1.0e3)
        es0, ciso = esym0_and_ciso_from_L(float(th[6]))
        _, p_m, st1 = surr.eval_snm_batch(th_a)
        _, st2 = surr.eval_esym_batch(th_a)
        i2 = int(np.argmin(np.abs(surr.u_grid - 2.0)))
        full_tag = tag if tag.startswith("anc") else (
            f"{tag}_k{int(round(th[0]))}_q{int(round(th[1]))}_m{int(round(100*th[2]))}"
            f"_lam{int(round(100*th[3]))}_kap{int(round(100*th[4]))}"
        )
        rows_out.append({
            "tag": full_tag,
            "theta8": [round(float(x), 5) for x in th],
            "K0_mev": round(float(th[0]), 2),
            "Q0_mev": round(float(th[1]), 2),
            "mstar_ratio": round(float(th[2]), 4),
            "lam0_gev": round(float(th[3]), 4),
            "kappa_md": round(float(th[4]), 4),
            "beta_lam": round(float(th[5]), 4),
            "L_mev": round(float(th[6]), 2),
            "Ksym_mev": round(float(th[7]), 2),
            "C_md_mev": round(cmd_mev, 3),
            "Esym_mev": round(float(es0), 3),
            "C_md_iso_mev": round(float(ciso), 3),
            "P_2n0_mev_fm3": round(float(p_m[0, i2]), 2),
            "stable": bool(st1[0] and st2[0]),
        })
    json.dump(rows_out, open(DESIGN_8D_JSON, "w", encoding="utf-8"), indent=2)
    return [(r["tag"], r) for r in rows_out]
