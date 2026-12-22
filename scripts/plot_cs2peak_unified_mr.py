#!/usr/bin/env python3
"""
Propagate the 6D Soft -> Peak -> Conformal (c_s^2 = 1/3) EoS Bayesian posteriors
(Clusters-Only & Full p+Clusters, nu_xs = 1.40, w_v1 = 0.25) AND the Unified Best
Extracted Model (Peak EoS + 4D MDI) to beta-equilibrated neutron-star matter,
solving TOV + tidal deformability with BPS/SLy4 crust.

Outputs 1x2 square-panel APS figure (ticks inside on all 4 sides):
  - fopi_cs2peak_unified_cs2_and_mr.png (saved to assets/ and ARTIFACT_DIR)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cs2peak_mr")

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import Fast8DEosSurrogate
from hades_eos_utils import RHO0, save_fig
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_neutron_star_mr_tov import (
    CRUST_TABLE, ME_MEV, MMU_MEV, MN_MEV, R_SCHW_SUN_KM, lepton_eps_p_n, solve_mr_sequence,
)
import run_fopi_7d_cs2peak_xs_bayesian as b7

ASSETS_DIR = b7.ASSETS_DIR
ARTIFACT_DIR = b7.ARTIFACT_DIR
OUT_DIR = b7.OUT_DIR


def build_beta_eos_cs2peak(
    surr: Fast8DEosSurrogate,
    K0: float, Q0: float, ms: float, A_step: float, ut: float, wt: float,
    lam0: float = b7.FIXED_LAM0, kap: float = b7.FIXED_KAP, bl: float = b7.FIXED_BL,
):
    """Build exact beta-equilibrated EoS + BPS/SLy4 crust for Soft->Peak->Conformal (c_s^2=1/3) EoS."""
    uc = float(ut + 2.5 * wt) if A_step > 1.0 else 3.20
    u_core = np.linspace(0.50, min(uc, 3.25), 100)
    cmd = float(surr.cmd_batch_gev(np.array([ms]), np.array([lam0]))[0])

    u_k = np.linspace(0.45, 3.35, 146)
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

    e_snm_mev = (ek_spl(u_core) + e_ex(u_core) + c1 * u_core + c2 * (u_core ** (4.0 / 3.0)) + c3 * (u_core**2) + c4 * (u_core**3)) * 1e3

    # N3LO chiEFT symmetry energy baseline
    th8_sym = np.array([[K0, Q0, ms, lam0, kap, bl, b7.FIXED_L, b7.FIXED_KSYM]], dtype=float)
    esym_mev, _ = surr.eval_esym_batch(th8_sym, u_core)
    esym_mev = np.maximum(esym_mev[0], 2.0)

    n_core = RHO0 * u_core
    du = float(u_core[1] - u_core[0])

    # Beta equilibrium (n, p, e, mu) up to u_core[-1] = u_c
    lo = np.full(len(u_core), 1e-5)
    hi = np.full(len(u_core), 0.45)
    for _ in range(28):
        xp = 0.5 * (lo + hi)
        d = 1.0 - 2.0 * xp
        mu_hat = 4.0 * d * esym_mev + 1.2933
        ne, _, _ = lepton_eps_p_n(mu_hat, ME_MEV)
        nm, _, _ = lepton_eps_p_n(mu_hat, MMU_MEV)
        f_cn = xp * n_core - (ne + nm)
        hi = np.where(f_cn > 0.0, xp, hi)
        lo = np.where(f_cn <= 0.0, xp, lo)
    xp_eq = 0.5 * (lo + hi)
    d_eq = 1.0 - 2.0 * xp_eq
    mu_eq = 4.0 * d_eq * esym_mev + 1.2933
    _, eps_e, _ = lepton_eps_p_n(mu_eq, ME_MEV)
    _, eps_m, _ = lepton_eps_p_n(mu_eq, MMU_MEV)

    eps_core = n_core * (MN_MEV + e_snm_mev + esym_mev * (d_eq**2)) + eps_e + eps_m
    p_core = (n_core**2) * np.gradient(eps_core / n_core, RHO0 * du, edge_order=2)
    dp_dn = np.gradient(p_core, RHO0 * du)
    cs2_core = np.clip(np.gradient(p_core, edge_order=2) / np.maximum(np.gradient(eps_core, edge_order=2), 1e-6), 0.01, 1.0)

    # Stitch BPS/SLy4 crust cleanly via polytropic bridge
    n_cr, e_cr, p_cr = CRUST_TABLE[:, 0], CRUST_TABLE[:, 1], CRUST_TABLE[:, 2]
    n0_br, e0_br, p0_br = float(n_cr[-1]), float(e_cr[-1]), float(p_cr[-1])
    j0 = 2
    while j0 < len(u_core) - 10 and (p_core[j0] <= 1.25 * p0_br or np.any(dp_dn[j0:] <= 0.05)):
        j0 += 1
    n1_br = float(n_core[j0])
    p1_br = max(float(p_core[j0]), 1.35 * p0_br)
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

    # Exact analytical conformal continuation c_s^2 = 1/3 above u_core[-1] = u_c:
    #   eps(n) = A * n^(4/3) + B,  P(n) = (1/3) * A * n^(4/3) - B
    #   matched continuously in (eps, P) at n_c = n_c_use[-1].
    n_c = float(n_c_use[-1])
    e_c = float(e_c_use[-1])
    p_c = float(p_c_use[-1])
    A_conf = 0.75 * (e_c + p_c) / (n_c ** (4.0 / 3.0))
    B_conf = e_c - 0.75 * (e_c + p_c)

    u_hi = np.linspace(float(u_core[-1]) + 0.03, 8.20, 180)
    n_hi = RHO0 * u_hi
    e_hi = A_conf * (n_hi ** (4.0 / 3.0)) + B_conf
    p_hi = (1.0 / 3.0) * A_conf * (n_hi ** (4.0 / 3.0)) - B_conf

    n_all = np.concatenate([n_cr, n_br, n_c_use, n_hi])
    e_all = np.concatenate([e_cr, e_br, e_c_use, e_hi])
    p_all = np.concatenate([p_cr, p_br, p_c_use, p_hi])

    u_cs_grid = np.linspace(0.50, 6.50, 241)
    cs2_on_grid = np.where(u_cs_grid <= u_core[-1], np.interp(u_cs_grid, u_core, cs2_core), 1.0 / 3.0)
    return n_all, e_all, p_all, u_cs_grid, cs2_on_grid


def solve_ensemble(surr: Fast8DEosSurrogate, ch: np.ndarray, pc_grid: np.ndarray, n_sub: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    sub = ch[rng.choice(len(ch), min(n_sub, len(ch)), replace=False)]
    M_band = np.linspace(0.20, 2.50, 230)
    R_mat = np.full((len(sub), len(M_band)), np.nan)
    cs2_list = []
    R14, R20, L14, Mmax, nc_tov = [], [], [], [], []
    n_ok = 0
    for idx, th6 in enumerate(sub):
        n_a, e_a, p_a, u_cs, cs2_g = build_beta_eos_cs2peak(surr, *th6)
        cs2_list.append(cs2_g)
        wt = (idx < 70)
        Ma, Ra, La, nca = solve_mr_sequence(n_a, e_a, p_a, pc_grid, with_tidal=wt)
        if len(Ma) < 5:
            continue
        im = int(np.argmax(Ma)) + 1
        Mv, Rv, Lv, ncv = Ma[:im], Ra[:im], La[:im], nca[:im]
        if Mv[-1] < 0.50:
            continue
        n_ok += 1
        Mmax.append(float(Mv[-1]))
        nc_tov.append(float(ncv[-1]))
        if Mv[-1] >= 1.40:
            R14.append(float(np.interp(1.40, Mv, Rv)))
            if wt:
                L14.append(float(np.interp(1.40, Mv, Lv)))
        if Mv[-1] >= 2.00:
            R20.append(float(np.interp(2.00, Mv, Rv)))
        ok = (M_band >= Mv[0]) & (M_band <= Mv[-1])
        if np.any(ok):
            R_mat[idx, ok] = np.interp(M_band[ok], Mv, Rv)
    return u_cs, np.asarray(cs2_list), M_band, R_mat, n_ok, Mmax, R14, R20, L14, nc_tov


def main():
    set_aps_rc()
    surr = Fast8DEosSurrogate()
    ch_c = np.load(OUT_DIR / "mcmc6d_nu140_v2heavy_clusters.npy")
    ch_f = np.load(OUT_DIR / "mcmc6d_nu140_v2heavy_full.npy")
    pc_grid = np.geomspace(0.42, 1150.0, 48)

    u_cs, cs_c, M_b, R_c, nok_c, Mmax_c, R14_c, R20_c, L14_c, nc_c = solve_ensemble(surr, ch_c, pc_grid, n_sub=120, seed=101)
    _, cs_f, _, R_f, nok_f, Mmax_f, R14_f, R20_f, L14_f, nc_f = solve_ensemble(surr, ch_f, pc_grid, n_sub=120, seed=202)

    # Unified Best Extracted Model (Peak EoS + 4D MDI)
    n_u, e_u, p_u, _, cs_u = build_beta_eos_cs2peak(
        surr, 224.955, -415.052, 0.794, 12.0, 2.7413, 0.1064,
        lam0=0.650, kap=0.558, bl=-0.121,
    )
    Ma_u, Ra_u, La_u, nc_u = solve_mr_sequence(n_u, e_u, p_u, pc_grid, with_tidal=True)
    im_u = int(np.argmax(Ma_u)) + 1
    Mu, Ru, Lu, ncu = Ma_u[:im_u], Ra_u[:im_u], La_u[:im_u], nc_u[:im_u]
    r14_u = float(np.interp(1.40, Mu, Ru))
    l14_u = float(np.interp(1.40, Mu, Lu))
    r20_u = float(np.interp(2.00, Mu, Ru)) if Mu[-1] >= 2.00 else float("nan")

    def fq(arr):
        if len(arr) < 5:
            return f"N={len(arr)}"
        a = np.asarray(arr)
        l, m, h = np.percentile(a, [16, 50, 84])
        return f"{m:.2f} (+{h-m:.2f}/-{m-l:.2f})"

    print(f"[Clusters-Only 6D Peak->1/3] M_TOV={fq(Mmax_c)} M_sun (n_c={np.median(nc_c):.2f} n0, P>=2.01={100*np.mean(np.asarray(Mmax_c)>=2.01):.1f}%) | R1.4={fq(R14_c)} km | R2.0={fq(R20_c)} km | Lam1.4={fq(L14_c)}")
    print(f"[Full p+Clust  6D Peak->1/3] M_TOV={fq(Mmax_f)} M_sun (n_c={np.median(nc_f):.2f} n0, P>=2.01={100*np.mean(np.asarray(Mmax_f)>=2.01):.1f}%) | R1.4={fq(R14_f)} km | R2.0={fq(R20_f)} km | Lam1.4={fq(L14_f)}")
    print(f"[Unified Best Model + 4DMDI] M_TOV={Mu[-1]:.2f} M_sun (n_c={ncu[-1]:.2f} n0) | R1.4={r14_u:.2f} km | R2.0={r20_u:.2f} km | Lam1.4={l14_u:.0f}")

    # Plot 1x2 APS square-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.9))
    fig.subplots_adjust(left=0.088, right=0.982, top=0.955, bottom=0.140, wspace=0.23)
    ax_c, ax_m = axes[0], axes[1]

    # (a) c_s^2(n_B)
    ax_c.axhline(1.0 / 3.0, color="0.40", lw=1.05, ls=":", zorder=2)
    ax_c.text(5.15, 0.285, r"$c_s^2/c^2 = 1/3$", fontsize=8.4, ha="center", color="0.25")
    ax_c.fill_between(u_cs, np.percentile(cs_c, 16, axis=0), np.percentile(cs_c, 84, axis=0), color="#16a34a", alpha=0.25, zorder=3)
    ax_c.plot(u_cs, np.median(cs_c, axis=0), color="#15803d", lw=2.0, label="Clusters-Only (68% CI)", zorder=4)
    ax_c.fill_between(u_cs, np.percentile(cs_f, 16, axis=0), np.percentile(cs_f, 84, axis=0), color="#2563eb", alpha=0.18, zorder=2.8)
    ax_c.plot(u_cs, np.median(cs_f, axis=0), color="#1e3a8a", ls="--", lw=1.8, label=r"Full $p+$Clusters (68% CI)", zorder=4)
    ax_c.plot(u_cs, cs_u, color="#991b1b", lw=2.3, label="Unified Best Model (+4D MDI)", zorder=5)
    ax_c.set_xlim(0.50, 6.20)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_xlabel(r"$n_B / n_0$")
    ax_c.set_ylabel(r"$c_s^2 / c^2$ ($\beta$-eq. matter)")
    ax_c.legend(frameon=False, loc="upper right", fontsize=7.6)
    style_aps_ax(ax_c, square=True, panel_tag="(a)", tag_xy=(0.06, 0.94))

    # (b) M-R diagram
    m_gr = np.linspace(0.0, 2.70, 80)
    r_caus = 2.90 * R_SCHW_SUN_KM * m_gr
    ax_m.fill_betweenx(m_gr, 8.5, r_caus, color="0.87", zorder=1)
    ax_m.plot(r_caus, m_gr, color="0.52", lw=0.95, zorder=2)
    ax_m.text(9.16, 2.43, "Causality", fontsize=8.5, color="0.30", rotation=37, va="center", ha="left", zorder=3)
    ax_m.axhspan(2.08 - 0.07, 2.08 + 0.07, color="#fde68a", alpha=0.45, zorder=1)
    ax_m.axhline(2.08, color="#d97706", lw=0.75, ls=":", alpha=0.75, zorder=2)

    obs_contours = [
        (11.90, 1.400, 2 * 0.85, 2 * 0.160, "#0284c7", "GW170817"),
        (12.71, 1.340, 2 * 1.15, 2 * 0.150, "#0d9488", "PSR J0030+0451"),
        (11.36, 1.418, 2 * 0.79, 2 * 0.044, "#7c3aed", "PSR J0437$-$4715"),
        (12.49, 2.072, 2 * 1.08, 2 * 0.067, "#ea580c", "PSR J0740+6620"),
    ]
    for rc, mc, wr, hm, col, _ in obs_contours:
        ax_m.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor=col, alpha=0.14, edgecolor="none", zorder=2))
        ax_m.add_patch(Ellipse((rc, mc), width=wr, height=hm, facecolor="none", edgecolor=col, lw=1.15, zorder=3.5))

    def plot_mr_band(R_mat, n_ok, col, fill_c, ls, lw, lbl):
        cnt = np.sum(np.isfinite(R_mat), axis=0)
        mask = cnt >= max(8, int(round(0.25 * max(1, n_ok))))
        mu = M_b[mask]
        r_lo = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], 16.0, axis=0), sigma=1.4, mode="nearest")
        r_med = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], 50.0, axis=0), sigma=1.4, mode="nearest")
        r_hi = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], 84.0, axis=0), sigma=1.4, mode="nearest")
        ax_m.fill_betweenx(mu, r_lo, r_hi, color=fill_c, alpha=0.22, lw=0.0, zorder=2.8)
        ax_m.plot(r_lo, mu, color=fill_c, lw=0.7, alpha=0.55, zorder=3.0)
        ax_m.plot(r_hi, mu, color=fill_c, lw=0.7, alpha=0.55, zorder=3.0)
        ax_m.plot(r_med, mu, color=col, ls=ls, lw=lw, zorder=4.5)
        return Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl)

    h1 = plot_mr_band(R_c, nok_c, "#15803d", "#16a34a", "-", 2.0, "Clusters-Only (68% CI)")
    h2 = plot_mr_band(R_f, nok_f, "#1e3a8a", "#2563eb", "--", 1.8, r"Full $p+$Clusters (68% CI)")
    ax_m.plot(Ru, Mu, color="#991b1b", lw=2.3, zorder=5.5)
    ax_m.plot([Ru[-1]], [Mu[-1]], marker="o", ms=5.0, color="#991b1b", mec="white", mew=0.7, zorder=6)
    h3 = Line2D([0], [0], color="#991b1b", lw=2.3, marker="o", ms=4.4, label="Unified Best Model")
    obs_h = [Patch(facecolor=c, edgecolor=c, alpha=0.26, lw=1.0, label=l) for *_, c, l in obs_contours]

    ax_m.set_xlim(9.0, 15.6)
    ax_m.set_ylim(0.20, 2.55)
    ax_m.set_xlabel(r"$R$ [km]")
    ax_m.set_ylabel(r"$M$ [$M_\odot$]")
    ax_m.legend(handles=[h1, h2, h3, *obs_h], frameon=False, loc="lower left", fontsize=7.2,
                handlelength=1.6, labelspacing=0.28)
    style_aps_ax(ax_m, square=True, panel_tag="(b)", tag_xy=(0.88, 0.94))

    save_fig(fig, "fopi_cs2peak_unified_cs2_and_mr.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
