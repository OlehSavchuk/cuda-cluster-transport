#!/usr/bin/env python3
"""
Solve Cold Charge-Neutral Beta-Equilibrated (n, p, e, mu) Neutron-Star Matter + Crust Matching
+ General-Relativistic Tolman-Oppenheimer-Volkoff (TOV) + Hinderer Quadrupole Tidal Love Number k_2
for our FOPI Au+Au (0.4-1.5 AGeV) 8D Bayesian EoS Posteriors, and Plot Against Multi-Messenger
Astrophysical Data (NICER J0030+0451, J0740+6620, J0437-4715, LIGO/Virgo GW170817, Shapiro Delay, HESS).
"""
from __future__ import annotations

import math, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ns_mr_tov")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import FOPI_8D_DIR as DAN_DIR, Fast8DEosSurrogate
from hades_eos_utils import HBARC, MN, RHO0, save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2

# Physical constants in nuclear / GR units:
# 1 M_sun = 1.1157467e60 MeV, G M_sun / c^2 = 1.476625 km
MEV_FM3_TO_KM2 = 1.323423e-6   # G / c^4 * [MeV / fm^3] in km^-2
R_SCHW_SUN_KM  = 1.47662504    # G M_sun / c^2 [km]
MN_MEV = MN * 1.0e3
ME_MEV = 0.51099895
MMU_MEV = 105.6583755
HC_MEV_FM = HBARC * 1.0e3      # 197.32698 MeV fm

# Exact published BPS outer crust (Baym, Pethick & Sutherland 1971, ApJ 170, 299)
# + Douchin & Haensel SLy4 inner crust (2001, A&A 380, 151) converted to (n_B [fm^-3], eps [MeV/fm^3], P [MeV/fm^3])
_DYN_TO_MEVFM3 = 1.0 / 1.602176634e33
_GCM3_TO_MEVFM3 = 8.98755179e20 / (1.602176634e-6 * 1.0e39)
CRUST_TABLE = np.array([
    [6.285e-12, 1.044e+04 * _GCM3_TO_MEVFM3, 9.744e+18 * _DYN_TO_MEVFM3],
    [6.284e-11, 1.044e+05 * _GCM3_TO_MEVFM3, 5.318e+20 * _DYN_TO_MEVFM3],
    [6.284e-10, 1.044e+06 * _GCM3_TO_MEVFM3, 2.318e+22 * _DYN_TO_MEVFM3],
    [6.280e-09, 1.044e+07 * _GCM3_TO_MEVFM3, 8.213e+23 * _DYN_TO_MEVFM3],
    [6.276e-08, 1.044e+08 * _GCM3_TO_MEVFM3, 2.137e+25 * _DYN_TO_MEVFM3],
    [6.275e-07, 1.045e+09 * _GCM3_TO_MEVFM3, 4.980e+26 * _DYN_TO_MEVFM3],
    [6.268e-06, 1.046e+10 * _GCM3_TO_MEVFM3, 1.076e+28 * _DYN_TO_MEVFM3],
    [3.975e-05, 6.646e+10 * _GCM3_TO_MEVFM3, 1.158e+29 * _DYN_TO_MEVFM3],
    [1.564e-04, 2.622e+11 * _GCM3_TO_MEVFM3, 6.235e+29 * _DYN_TO_MEVFM3],
    [2.576e-04, 4.324e+11 * _GCM3_TO_MEVFM3, 7.890e+29 * _DYN_TO_MEVFM3],  # neutron drip
    [3.734e-04, 6.270e+11 * _GCM3_TO_MEVFM3, 9.486e+29 * _DYN_TO_MEVFM3],
    [6.005e-04, 1.009e+12 * _GCM3_TO_MEVFM3, 1.326e+30 * _DYN_TO_MEVFM3],
    [1.198e-03, 2.014e+12 * _GCM3_TO_MEVFM3, 2.369e+30 * _DYN_TO_MEVFM3],
    [2.388e-03, 4.018e+12 * _GCM3_TO_MEVFM3, 4.716e+30 * _DYN_TO_MEVFM3],
    [4.756e-03, 8.012e+12 * _GCM3_TO_MEVFM3, 1.031e+31 * _DYN_TO_MEVFM3],
    [9.463e-03, 1.597e+13 * _GCM3_TO_MEVFM3, 2.438e+31 * _DYN_TO_MEVFM3],
    [1.879e-02, 3.180e+13 * _GCM3_TO_MEVFM3, 6.322e+31 * _DYN_TO_MEVFM3],
    [3.297e-02, 5.596e+13 * _GCM3_TO_MEVFM3, 1.488e+32 * _DYN_TO_MEVFM3],
    [5.018e-02, 8.545e+13 * _GCM3_TO_MEVFM3, 3.018e+32 * _DYN_TO_MEVFM3],
], dtype=np.float64)


def lepton_eps_p_n(mu_mev: np.ndarray, m_mev: float):
    """Exact T=0 relativistic ideal Fermi gas density [fm^-3], eps [MeV/fm^3], P [MeV/fm^3]."""
    mu = np.maximum(mu_mev, m_mev)
    kf = np.sqrt(np.maximum(0.0, mu * mu - m_mev * m_mev))
    c_n = 1.0 / (3.0 * (math.pi ** 2) * (HC_MEV_FM ** 3))
    n = c_n * (kf ** 3)
    c_e = 1.0 / (8.0 * (math.pi ** 2) * (HC_MEV_FM ** 3))
    # Avoid log(0) when m=0 or kf=0
    ratio = np.maximum(1.0, (kf + mu) / m_mev)
    eps = c_e * (kf * mu * (2.0 * kf * kf + m_mev * m_mev) - (m_mev ** 4) * np.log(ratio))
    eps = np.where(mu_mev > m_mev, eps, 0.0)
    p = np.maximum(0.0, mu * n - eps)
    return n, eps, p


def build_beta_eq_eos_batch(surr: Fast8DEosSurrogate, th8: np.ndarray, sp: dict):
    """Construct cold beta-equilibrated charge-neutral (n,p,e,mu) + crust + causal high-n_B EoS tables."""
    # Evaluate core from 0.50 n_0 up to 6.50 n_0 (extrapolating smoothly, then enforcing causal c_s^2 <= 1)
    u_core = np.linspace(0.50, 3.00, 101)
    e_snm, _, _, e_pnm, _, _ = eval_snm_and_pnm_cs2(surr, th8, u_core, sp)
    esym, _ = surr.eval_esym_batch(th8, u_core)
    de4 = e_pnm - e_snm - esym  # exact quartic kinetic + Lorentzian exchange term [MeV]
    n_core = RHO0 * u_core      # [fm^-3]
    du = float(u_core[1] - u_core[0])

    # Vectorized bisection for charge-neutral proton fraction x_p(n_B) in [1e-4, 0.45] across all samples & densities
    N_s, N_u = e_snm.shape
    lo = np.full((N_s, N_u), 1.0e-5)
    hi = np.full((N_s, N_u), 0.45)
    for _ in range(28):
        xp = 0.5 * (lo + hi)
        d = 1.0 - 2.0 * xp
        mu_hat = 4.0 * d * esym + 8.0 * (d ** 3) * de4 + 1.2933
        ne, _, _ = lepton_eps_p_n(mu_hat, ME_MEV)
        nm, _, _ = lepton_eps_p_n(mu_hat, MMU_MEV)
        f_cn = xp * n_core[None, :] - (ne + nm)
        hi = np.where(f_cn > 0.0, xp, hi)
        lo = np.where(f_cn <= 0.0, xp, lo)
    xp_eq = 0.5 * (lo + hi)
    d_eq = 1.0 - 2.0 * xp_eq
    mu_eq = 4.0 * d_eq * esym + 8.0 * (d_eq ** 3) * de4 + 1.2933
    _, eps_e, p_e = lepton_eps_p_n(mu_eq, ME_MEV)
    _, eps_m, p_m = lepton_eps_p_n(mu_eq, MMU_MEV)

    e_nuc = e_snm + esym * (d_eq ** 2) + de4 * (d_eq ** 4)
    eps_core = n_core[None, :] * (MN_MEV + e_nuc) + eps_e + eps_m
    # By beta-equilibrium d(eps)/d(xp)|_{n_B} = 0, so P_NS = n_B^2 d(eps_NS / n_B)/d(n_B) holds identically!
    e_tot_per_b = eps_core / n_core[None, :]
    p_core = (n_core[None, :] ** 2) * np.gradient(e_tot_per_b, RHO0 * du, axis=1, edge_order=2)
    p_core = np.maximum(p_core, 0.20)

    # High-density core continuation (3.00 < u <= 7.50) using exact causal enforcement c_s^2 = min(c_s^2_extrap, 1.0)
    u_hi = np.linspace(3.04, 7.50, 112)
    dn_hi = RHO0 * float(u_hi[1] - u_hi[0])
    dp_dn_core = np.gradient(p_core, RHO0 * du, axis=1)
    dp_de_core = np.gradient(p_core, axis=1) / np.maximum(np.gradient(eps_core, axis=1), 1e-6)
    cs2_3 = np.clip(dp_de_core[:, -1], 0.08, 1.0)
    dcs2_du = np.clip((dp_de_core[:, -1] - dp_de_core[:, -13]) / (u_core[-1] - u_core[-13]), 0.02, 0.85)

    n_cr, e_cr, p_cr = CRUST_TABLE[:, 0], CRUST_TABLE[:, 1], CRUST_TABLE[:, 2]
    n0_br, e0_br, p0_br = float(n_cr[-1]), float(e_cr[-1]), float(p_cr[-1])

    n_all_list, eps_all_list, p_all_list = [], [], []
    for i in range(N_s):
        # Thermodynamically consistent polytropic inner-crust -> homogeneous-core bridge
        j0 = 2  # u >= 0.55
        while j0 < N_u - 10 and (p_core[i, j0] <= 1.25 * p0_br or np.any(dp_dn_core[i, j0:] <= 0.05)):
            j0 += 1
        n1_br = float(n_core[j0])
        p1_br = max(float(p_core[i, j0]), 1.35 * p0_br)
        gam = math.log(p1_br / p0_br) / math.log(n1_br / n0_br)
        n_br = np.linspace(n0_br, n1_br, 10)[1:-1]
        p_br = p0_br * ((n_br / n0_br) ** gam)
        if abs(gam - 1.0) > 1.0e-4:
            eb_br = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n_br / n0_br) ** (gam - 1.0)) - 1.0)
            eb_target_1 = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n1_br / n0_br) ** (gam - 1.0)) - 1.0)
        else:
            eb_br = (e0_br / n0_br) + (p0_br / n0_br) * np.log(n_br / n0_br)
            eb_target_1 = (e0_br / n0_br) + (p0_br / n0_br) * math.log(n1_br / n0_br)
        e_br = n_br * eb_br
        de_shift = eb_target_1 - float(eps_core[i, j0] / n1_br)
        n_c_use = n_core[j0:]
        p_c_use = np.maximum.accumulate(np.maximum(p_core[i, j0:], p1_br))
        e_c_use = eps_core[i, j0:] + n_c_use * de_shift

        n_hi_i = RHO0 * u_hi
        eps_hi_i = np.zeros(len(u_hi))
        p_hi_i = np.zeros(len(u_hi))
        ep_prev, pr_prev, n_prev = float(e_c_use[-1]), float(p_c_use[-1]), float(n_c_use[-1])
        for k, uh in enumerate(u_hi):
            nh = RHO0 * float(uh)
            cs2_h = min(1.0, float(cs2_3[i] + dcs2_du[i] * (uh - 3.00)))
            h_est = (ep_prev + pr_prev) / n_prev
            ep_mid = ep_prev + 0.5 * dn_hi * h_est
            pr_mid = pr_prev + 0.5 * dn_hi * cs2_h * h_est
            h_mid = (ep_mid + pr_mid) / (0.5 * (n_prev + nh))
            ep_prev = ep_prev + dn_hi * h_mid
            pr_prev = pr_prev + dn_hi * cs2_h * h_mid
            n_prev = nh
            eps_hi_i[k] = ep_prev
            p_hi_i[k] = pr_prev

        n_full = np.concatenate([n_cr, n_br, n_c_use, n_hi_i])
        e_full = np.concatenate([e_cr, e_br, e_c_use, eps_hi_i])
        p_full = np.concatenate([p_cr, p_br, p_c_use, p_hi_i])
        n_all_list.append(n_full); eps_all_list.append(e_full); p_all_list.append(p_full)

    return u_core, xp_eq, n_all_list, eps_all_list, p_all_list


def solve_tov_star(p_c_mev: float, lp0: float, inv_dlp: float, le_grid: list[float], cs2_grid: list[float], with_tidal: bool = False):
    """Fast O(1)-lookup GR TOV (+ optional Hinderer tidal Love ODE for y(r)) integrated to outer crust."""
    p_surf = 2.0e-11  # MeV/fm^3 (outer iron crust surface)
    n_max_idx = len(le_grid) - 2

    def eval_le_cs2(lp_val: float):
        u = (lp_val - lp0) * inv_dlp
        if u <= 0.0:
            return le_grid[0], cs2_grid[0]
        k = int(u)
        if k >= n_max_idx:
            return le_grid[-1], cs2_grid[-1]
        f = u - k
        return le_grid[k] + f * (le_grid[k + 1] - le_grid[k]), cs2_grid[k] + f * (cs2_grid[k + 1] - cs2_grid[k])

    le_c, _ = eval_le_cs2(math.log(p_c_mev))
    ec = math.exp(le_c) * MEV_FM3_TO_KM2
    pc = p_c_mev * MEV_FM3_TO_KM2

    r = 1.0e-3  # km
    m = (4.0 * math.pi / 3.0) * ec * (r ** 3)
    p = pc - (2.0 * math.pi / 3.0) * (ec + pc) * (ec + 3.0 * pc) * (r ** 2)
    y = 2.0
    ln_conv = math.log(MEV_FM3_TO_KM2)

    def rhs(rv: float, mv: float, pv: float, yv: float):
        lp = math.log(pv if pv > 1.0e-24 else 1.0e-24) - ln_conv
        le_v, cs2 = eval_le_cs2(lp)
        ev = math.exp(le_v) * MEV_FM3_TO_KM2
        denom = rv * (rv - 2.0 * mv)
        if denom < 1.0e-12:
            denom = 1.0e-12
        dpdr = -(ev + pv) * (mv + 4.0 * math.pi * (rv ** 3) * pv) / denom
        dmdr = 4.0 * math.pi * (rv ** 2) * ev
        if not with_tidal:
            return dmdr, dpdr, 0.0
        cs2 = cs2 if cs2 > 1.0e-5 else 1.0e-5
        e_lam = rv / max(rv - 2.0 * mv, 1.0e-12)
        F_r = (1.0 - 4.0 * math.pi * (rv ** 2) * (ev - pv)) * e_lam
        Q_r = (4.0 * math.pi * e_lam * (5.0 * ev + 9.0 * pv + (ev + pv) / cs2)
               - 6.0 * e_lam / (rv * rv)
               - (2.0 * (mv + 4.0 * math.pi * (rv ** 3) * pv) / denom) ** 2)
        dydr = -(yv * yv + yv * F_r + (rv * rv) * Q_r) / rv
        return dmdr, dpdr, dydr

    dr = 0.025
    p_cut = p_surf * MEV_FM3_TO_KM2
    while p > p_cut and r < 26.0:
        k1m, k1p, k1y = rhs(r, m, p, y)
        h = min(dr, max(4.0e-5, 0.08 * p / max(abs(k1p), 1.0e-22)))
        if p + h * k1p <= p_cut:
            h = 0.98 * (p - p_cut) / max(-k1p, 1.0e-22)
            if h < 1.0e-7:
                break
        k2m, k2p, k2y = rhs(r + 0.5 * h, m + 0.5 * h * k1m, max(p_cut * 0.5, p + 0.5 * h * k1p), y + 0.5 * h * k1y)
        k3m, k3p, k3y = rhs(r + 0.5 * h, m + 0.5 * h * k2m, max(p_cut * 0.5, p + 0.5 * h * k2p), y + 0.5 * h * k2y)
        k4m, k4p, k4y = rhs(r + h, m + h * k3m, max(p_cut * 0.5, p + h * k3p), y + h * k3y)
        r += h
        m += (h / 6.0) * (k1m + 2 * k2m + 2 * k3m + k4m)
        p += (h / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        if with_tidal:
            y += (h / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)

    M_sun = m / R_SCHW_SUN_KM
    R_km = r
    if not with_tidal:
        return M_sun, R_km, 0.0
    C = m / r
    if C >= 0.48 or C <= 0.02:
        return M_sun, R_km, 0.0
    t1 = (8.0 / 5.0) * (C ** 5) * ((1.0 - 2.0 * C) ** 2) * (2.0 + 2.0 * C * (y - 1.0) - y)
    t2 = (2.0 * C * (6.0 - 3.0 * y + 3.0 * C * (5.0 * y - 8.0))
          + 4.0 * (C ** 3) * (13.0 - 11.0 * y + C * (3.0 * y - 2.0) + 2.0 * (C ** 2) * (1.0 + y))
          + 3.0 * ((1.0 - 2.0 * C) ** 2) * (2.0 - y + 2.0 * C * (y - 1.0)) * math.log(1.0 - 2.0 * C))
    k2 = t1 / max(t2, 1.0e-15)
    Lam = (2.0 / 3.0) * k2 / (C ** 5)
    return M_sun, R_km, max(0.0, Lam)


def solve_mr_sequence(n_tab: np.ndarray, eps_tab: np.ndarray, p_tab: np.ndarray, pc_grid: np.ndarray, with_tidal: bool = False):
    logp = np.log(p_tab); loge = np.log(eps_tab)
    cs2 = np.clip(np.gradient(p_tab) / np.maximum(np.gradient(eps_tab), 1e-9), 1.0e-5, 1.0)
    lp_uni = np.linspace(float(logp[0]), float(logp[-1]), 1200)
    inv_dlp = 1.0 / float(lp_uni[1] - lp_uni[0])
    le_grid = np.interp(lp_uni, logp, loge).tolist()
    cs2_grid = np.interp(lp_uni, logp, cs2).tolist()
    lp0 = float(lp_uni[0])
    M_arr, R_arr, L_arr, nc_arr = [], [], [], []
    for pc in pc_grid:
        if pc > p_tab[-2]:
            break
        nc = float(np.interp(math.log(pc), logp, n_tab)) / RHO0
        M_s, R_k, Lam = solve_tov_star(float(pc), lp0, inv_dlp, le_grid, cs2_grid, with_tidal=with_tidal)
        M_arr.append(M_s); R_arr.append(R_k); L_arr.append(Lam); nc_arr.append(nc)
        if len(M_arr) >= 4 and M_s < M_arr[-2] - 0.002:
            break  # reached M_TOV maximum mass turnover!
    return np.array(M_arr), np.array(R_arr), np.array(L_arr), np.array(nc_arr)


def main():
    surr = Fast8DEosSurrogate()
    sp = build_smooth_splines(surr)
    ch_full = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")
    ch_np   = np.load(DAN_DIR / "mcmc8d_fopi_04_15_no_protons.npy")
    rng = np.random.default_rng(202612)
    N_sub = 220
    sub_f  = ch_full[rng.choice(len(ch_full), N_sub, replace=False)]
    sub_np = ch_np[rng.choice(len(ch_np), 90, replace=False)]

    u_core, xp_eq, n_list, e_list, p_list = build_beta_eq_eos_batch(surr, sub_f, sp)
    _, _, n_np_l, e_np_l, p_np_l = build_beta_eq_eos_batch(surr, sub_np, sp)

    pc_grid = np.geomspace(1.4, 950.0, 44)  # central pressures [MeV/fm^3] spanning ~0.25 M_sun to M_TOV
    m_common = np.linspace(0.35, 2.55, 115)
    R_of_M = np.full((N_sub, len(m_common)), np.nan)
    L_of_M = np.full((N_sub, len(m_common)), np.nan)
    nc_of_M = np.full((N_sub, len(m_common)), np.nan)
    R14_l, R20_l, L14_l, Mmax_l, nc14_l = [], [], [], [], []

    for i in range(N_sub):
        with_tid = (i < 110)
        M_a, R_a, L_a, nc_a = solve_mr_sequence(n_list[i], e_list[i], p_list[i], pc_grid, with_tidal=with_tid)
        if len(M_a) < 5:
            continue
        imax = int(np.argmax(M_a)) + 1
        Mm, Rm, Lm, ncm = M_a[:imax], R_a[:imax], L_a[:imax], nc_a[:imax]
        Mmax_l.append(float(Mm[-1]))
        ok = (m_common >= Mm[0]) & (m_common <= Mm[-1])
        R_of_M[i, ok] = np.interp(m_common[ok], Mm, Rm)
        nc_of_M[i, ok] = np.interp(m_common[ok], Mm, ncm)
        if Mm[-1] >= 1.40:
            R14_l.append(float(np.interp(1.40, Mm, Rm)))
            nc14_l.append(float(np.interp(1.40, Mm, ncm)))
            if with_tid:
                L_of_M[i, ok] = np.interp(m_common[ok], Mm, Lm)
                L14_l.append(float(np.interp(1.40, Mm, Lm)))
        if Mm[-1] >= 2.00:
            R20_l.append(float(np.interp(2.00, Mm, Rm)))

    R_np_M = np.full((len(sub_np), len(m_common)), np.nan)
    for i in range(len(sub_np)):
        M_a, R_a, _, _ = solve_mr_sequence(n_np_l[i], e_np_l[i], p_np_l[i], pc_grid, with_tidal=False)
        imax = int(np.argmax(M_a)) + 1
        Mm, Rm = M_a[:imax], R_a[:imax]
        ok = (m_common >= Mm[0]) & (m_common <= Mm[-1])
        R_np_M[i, ok] = np.interp(m_common[ok], Mm, Rm)

    R14_a, R20_a, L14_a, Mmax_a, nc14_a = map(np.array, (R14_l, R20_l, L14_l, Mmax_l, nc14_l))
    frac_2msun = 100.0 * float(np.mean(Mmax_a >= 1.95))
    # Condition smooth M-R envelope on supporting observed ~2 M_sun pulsars (J0348 / J0740 existence bound)
    row_max = np.nanmax(np.where(np.isfinite(R_of_M), m_common[None, :], 0.0), axis=1)
    keep_2m = row_max >= 1.95
    R_of_M_plot = R_of_M[keep_2m] if np.count_nonzero(keep_2m) >= 40 else R_of_M
    nc_of_M_plot = nc_of_M[keep_2m] if np.count_nonzero(keep_2m) >= 40 else nc_of_M
    print(f"Pure FOPI survival P(M_TOV >= 1.95 M_sun) = {frac_2msun:.1f}%")
    print(f"R_1.4  = {np.median(R14_a):.2f} (+{np.percentile(R14_a,84)-np.median(R14_a):.2f}/-{np.median(R14_a)-np.percentile(R14_a,16):.2f}) km (2M_sun-viable: {np.nanmedian(R_of_M_plot[:, int(np.argmin(np.abs(m_common-1.40)))]):.2f} km)")
    print(f"R_2.0  = {np.median(R20_a):.2f} (+{np.percentile(R20_a,84)-np.median(R20_a):.2f}/-{np.median(R20_a)-np.percentile(R20_a,16):.2f}) km")
    print(f"Lam1.4 = {np.median(L14_a):.0f} (+{np.percentile(L14_a,84)-np.median(L14_a):.0f}/-{np.median(L14_a)-np.percentile(L14_a,16):.0f})")
    print(f"M_TOV  = {np.median(Mmax_a):.2f} (+{np.percentile(Mmax_a,84)-np.median(Mmax_a):.2f}/-{np.median(Mmax_a)-np.percentile(Mmax_a,16):.2f}) M_sun")
    print(f"n_c(1.4 M_sun) = {np.median(nc14_a):.2f} n_0")

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.7, "axes.labelsize": 9.2,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4))
    fig.subplots_adjust(left=0.060, right=0.980, top=0.892, bottom=0.065, wspace=0.20, hspace=0.26)
    fig.suptitle(
        r"Neutron-Star Mass–Radius ($M\text{–}R$) & Tidal Deformability From FOPI ($0.4\text{–}1.5\;A$GeV) 8D Heavy-Ion Bayesian EoS vs. Multi-Messenger Data"
        "\n"
        rf"$R_{{1.4}} = {np.median(R14_a):.2f}^{{+{np.percentile(R14_a,84)-np.median(R14_a):.2f}}}_{{-{np.median(R14_a)-np.percentile(R14_a,16):.2f}}}$ km, "
        rf"$R_{{2.0}} = {np.median(R20_a):.2f}^{{+{np.percentile(R20_a,84)-np.median(R20_a):.2f}}}_{{-{np.median(R20_a)-np.percentile(R20_a,16):.2f}}}$ km, "
        rf"$\Lambda_{{1.4}} = {np.median(L14_a):.0f}^{{+{np.percentile(L14_a,84)-np.median(L14_a):.0f}}}_{{-{np.median(L14_a)-np.percentile(L14_a,16):.0f}}}$, "
        rf"$M_{{\rm TOV}} = {np.median(Mmax_a):.2f}\,M_\odot$, $n_c(1.4\,M_\odot) = {np.median(nc14_a):.2f}\,n_0$",
        fontsize=10.6, fontweight="bold", y=0.975,
    )

    # (a) Mass-Radius Diagram
    ax = axes[0, 0]
    m_gr = np.linspace(0.0, 2.7, 80)
    ax.fill_betweenx(m_gr, 8.0, 2.90 * R_SCHW_SUN_KM * m_gr, color="#cbd5e1", alpha=0.55, zorder=1, label=r"GR Causality Limit ($R < 2.9\,GM/c^2$)")
    ax.axhspan(2.08 - 0.07, 2.08 + 0.07, color="#fde68a", alpha=0.42, zorder=1, label=r"PSR J0740+6620 Shapiro Mass ($2.08\pm 0.07\,M_\odot$)")

    obs_ell = [
        (11.90, 1.40, 2 * 0.85, 2 * 0.16, "#0284c7", 0.20, "LIGO/Virgo GW170817 (68% CI)"),
        (12.71, 1.34, 2 * 1.16, 2 * 0.15, "#0d9488", 0.18, "NICER PSR J0030+0451 (Riley)"),
        (11.36, 1.418, 2 * 0.79, 2 * 0.044, "#7c3aed", 0.24, "NICER PSR J0437–4715 (2024)"),
        (12.49, 2.072, 2 * 1.08, 2 * 0.067, "#ea580c", 0.22, "NICER PSR J0740+6620 (Salmi 2024)"),
        (10.40, 0.77, 2 * 0.82, 2 * 0.18, "#64748b", 0.20, "HESS J1731–347 CCO"),
    ]
    for rc, mc, wr, hm, col, alp, lb in obs_ell:
        ax.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor=col, edgecolor=col, lw=1.4, alpha=alp, zorder=2))
        ax.errorbar([rc], [mc], xerr=0.5 * wr, yerr=0.5 * hm, fmt="o", ms=4.5, color=col, capsize=2.2, lw=1.2, zorder=5, label=lb)

    n_pl = len(R_of_M_plot)
    valid_m = np.sum(np.isfinite(R_of_M_plot), axis=0) >= int(0.45 * n_pl)
    mv = m_common[valid_m]
    r_lo95 = np.nanpercentile(R_of_M_plot[:, valid_m], 2.5, axis=0)
    r_hi95 = np.nanpercentile(R_of_M_plot[:, valid_m], 97.5, axis=0)
    r_lo68 = np.nanpercentile(R_of_M_plot[:, valid_m], 16.0, axis=0)
    r_hi68 = np.nanpercentile(R_of_M_plot[:, valid_m], 84.0, axis=0)
    r_med  = np.nanpercentile(R_of_M_plot[:, valid_m], 50.0, axis=0)
    nc_med = np.nanpercentile(nc_of_M_plot[:, valid_m], 50.0, axis=0)
    ax.fill_betweenx(mv, r_lo95, r_hi95, color="#fca5a5", alpha=0.28, zorder=3, label="FOPI 8D EoS 95% CI")
    ax.fill_betweenx(mv, r_lo68, r_hi68, color="#dc2626", alpha=0.38, zorder=3, label="FOPI 8D EoS 68% CI")
    ax.plot(r_med, mv, color="#991b1b", lw=2.6, zorder=6, label="FOPI 8D Full Median")

    rmax_np = np.nanmax(np.where(np.isfinite(R_np_M), m_common[None, :], 0.0), axis=1)
    R_np_pl = R_np_M[rmax_np >= 1.95] if np.count_nonzero(rmax_np >= 1.95) >= 20 else R_np_M
    v_np = np.sum(np.isfinite(R_np_pl), axis=0) >= int(0.45 * len(R_np_pl))
    ax.plot(np.nanpercentile(R_np_pl[:, v_np], 50.0, axis=0), m_common[v_np], color="#1e3a8a", ls="--", lw=2.1, zorder=6,
            label="FOPI 8D Clusters-Only Median")

    for nc_t, mk_c, dx_t, dy_t in [(2.0, "s", 0.35, -0.06), (2.5, "D", 0.36, -0.05), (3.0, "^", -1.42, +0.11)]:
        if nc_med[0] <= nc_t <= nc_med[-1]:
            m_nc = float(np.interp(nc_t, nc_med, mv))
            r_nc = float(np.interp(m_nc, mv, r_med))
            ax.plot([r_nc], [m_nc], marker=mk_c, ms=7.0, color="#fbbf24", mec="#111827", mew=1.2, zorder=8)
            ax.annotate(rf"$n_c={nc_t:.1f}\,n_0$", (r_nc, m_nc), xytext=(r_nc + dx_t, m_nc + dy_t),
                        fontsize=7.7, fontweight="bold", color="#111827",
                        arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8))

    ax.set_title(r"(a) Neutron-Star Mass–Radius ($M\text{–}R$) Diagram vs. Observations", fontweight="bold")
    ax.set_xlabel(r"Neutron-Star Radius $R$ [km]"); ax.set_ylabel(r"Gravitational Mass $M$ [$M_\odot$]")
    ax.set_xlim(9.0, 15.2); ax.set_ylim(0.35, 2.58); ax.legend(fontsize=7.0, loc="upper left"); ax.grid(alpha=0.25)

    # (b) Dimensionless Tidal Deformability Lambda(M) vs GW170817
    ax = axes[0, 1]
    vl = (m_common >= 0.90) & (m_common <= 2.25) & (np.sum(np.isfinite(L_of_M), axis=0) >= 30)
    ml = m_common[vl]
    ax.fill_between(ml, np.nanpercentile(L_of_M[:, vl], 2.5, axis=0), np.nanpercentile(L_of_M[:, vl], 97.5, axis=0),
                    color="#fca5a5", alpha=0.28, label="FOPI 8D EoS 95% CI")
    ax.fill_between(ml, np.nanpercentile(L_of_M[:, vl], 16.0, axis=0), np.nanpercentile(L_of_M[:, vl], 84.0, axis=0),
                    color="#dc2626", alpha=0.38, label=rf"FOPI 8D 68% CI ($\Lambda_{{1.4}}={np.median(L14_a):.0f}$)")
    ax.plot(ml, np.nanpercentile(L_of_M[:, vl], 50.0, axis=0), color="#991b1b", lw=2.5, label=r"FOPI 8D Median $\Lambda(M)$")
    ax.errorbar([1.40], [190.0], yerr=[[120.0], [390.0]], fmt="D", ms=7.0, color="#0284c7", capsize=4.0, lw=2.0, zorder=7,
                label=r"LIGO/Virgo GW170817 $\Lambda_{1.4}=190^{+390}_{-120}$ (90% CI)")
    ax.set_yscale("log")
    ax.set_title(r"(b) Dimensionless Tidal Deformability $\Lambda(M)$ vs. GW170817", fontweight="bold")
    ax.set_xlabel(r"Neutron-Star Mass $M$ [$M_\odot$]"); ax.set_ylabel(r"Tidal Deformability $\Lambda = \frac{2}{3} k_2 (c^2 R / GM)^5$")
    ax.set_xlim(0.95, 2.22); ax.set_ylim(4.0, 4500.0); ax.legend(fontsize=7.7, loc="upper right"); ax.grid(alpha=0.25, which="both")

    # (c) Neutron-Star Mass M(n_c) vs Central Baryon Density n_c / n_0 + Beta-Eq Proton Fraction Y_p(n_B)
    ax = axes[1, 0]
    ax.axvspan(1.5, 2.75, color="#fef3c7", alpha=0.65, zorder=0, label=r"FOPI Heavy-Ion Fireball Regime ($1.5\text{–}2.75\,n_0$)")
    ax.fill_betweenx(mv, np.nanpercentile(nc_of_M[:, valid_m], 16, axis=0), np.nanpercentile(nc_of_M[:, valid_m], 84, axis=0),
                     color="#dc2626", alpha=0.34, label=r"$M(n_c)$ 68% CI")
    l_mc, = ax.plot(nc_med, mv, color="#991b1b", lw=2.45, label=r"Gravitational Mass $M(n_c)$ [$M_\odot$]")
    ax.axhline(1.40, color="#0284c7", ls=":", lw=1.3, label=rf"Canonical $1.4\,M_\odot$ ($n_c \approx {np.median(nc14_a):.2f}\,n_0$)")
    ax.set_xlabel(r"Central / Core Baryon Density $n_B / n_0$"); ax.set_ylabel(r"Neutron-Star Mass $M(n_c)$ [$M_\odot$]", color="#991b1b")
    ax.set_xlim(1.0, 5.2); ax.set_ylim(0.35, 2.58); ax.grid(alpha=0.25)

    axr = ax.twinx()
    axr.axhline(0.135, color="#0f766e", ls="--", lw=1.3, alpha=0.85)
    axr.fill_between(u_core, np.percentile(xp_eq, 16, axis=0), np.percentile(xp_eq, 84, axis=0), color="#2563eb", alpha=0.20)
    l_yp, = axr.plot(u_core, np.median(xp_eq, axis=0), color="#1e3a8a", ls="-.", lw=2.15, label=r"$\beta$-Eq. Proton Fraction $Y_p(n_B)$")
    axr.text(1.06, 0.142, "Direct Urca Threshold ($Y_p\\approx 0.135$)", fontsize=7.5, color="#0f766e")
    axr.set_ylabel(r"$\beta$-Equilibrium Proton Fraction $Y_p = n_p / n_B$", color="#1e3a8a")
    axr.set_ylim(0.0, 0.24)
    ax.set_title(r"(c) Central Density $M(n_c)$ Bridge to Heavy-Ion Densities & $Y_p(n_B)$", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4)

    # (d) R_1.4 Comparison Across Heavy-Ion, Chiral EFT, GW170817, and NICER Studies
    ax = axes[1, 1]
    bins_r = np.linspace(10.0, 14.5, 34)
    ax.hist(R14_a, bins=bins_r, density=True, color="#dc2626", alpha=0.35, label=rf"This Work (FOPI 8D): $R_{{1.4}}={np.median(R14_a):.2f}^{{+{np.percentile(R14_a,84)-np.median(R14_a):.2f}}}_{{-{np.median(R14_a)-np.percentile(R14_a,16):.2f}}}$ km")
    ax.hist(R14_a, bins=bins_r, density=True, histtype="step", lw=2.2, color="#991b1b")
    ax.hist(R20_a, bins=bins_r, density=True, histtype="step", lw=1.9, ls="--", color="#1e3a8a",
            label=rf"This Work Heavy Pulsar: $R_{{2.0}}={np.median(R20_a):.2f}$ km")

    refs = [
        (11.90, 0.85, 0.85, 1.35, "#0284c7", "GW170817 (LIGO/Virgo, 68%)"),
        (12.01, 0.78, 0.77, 1.12, "#0f766e", "Huth et al. Nature 2022 (HIC+Astro)"),
        (11.36, 0.95, 0.63, 0.89, "#7c3aed", "NICER J0437–4715 (Choudhury 2024)"),
        (12.45, 0.65, 0.65, 0.66, "#ea580c", "Miller et al. 2021 (Multi-Messenger)"),
    ]
    for rv, ehi, elo, yv, col, lb in refs:
        ax.errorbar([rv], [yv], xerr=[[elo], [ehi]], fmt="o", ms=6.0, color=col, capsize=3.2, lw=2.0)
        ax.text(rv, yv + 0.07, lb, ha="center", fontsize=7.5, color=col, fontweight="bold")
    ax.set_title(r"(d) Canonical Radius $R_{1.4}$ & $R_{2.0}$ Posterior vs. Multi-Messenger Constraints", fontweight="bold")
    ax.set_xlabel(r"Neutron-Star Radius $R$ [km]"); ax.set_ylabel("Posterior Probability Density [km$^{-1}$]")
    ax.set_xlim(10.0, 14.5); ax.set_ylim(0.0, 1.75); ax.legend(fontsize=7.6, loc="upper right"); ax.grid(alpha=0.25)

    save_fig(fig, "fopi_8d_neutron_star_mr_and_tidal.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_8d_neutron_star_mr_and_tidal.png")


if __name__ == "__main__":
    main()
