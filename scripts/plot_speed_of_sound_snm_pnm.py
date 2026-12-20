#!/usr/bin/env python3
"""
Compute and Plot the Exact Relativistic Adiabatic Speed of Sound Squared
  c_s^2(n_B) = dP / depsilon = (dP / dn_B) / mu_B(n_B)
in Both Cold Symmetric Nuclear Matter (SNM, delta = 0) and Pure Neutron Matter (PNM, delta = 1)
from our 28-Point x 6-Energy x 400-Event FOPI 8D Bayesian Posteriors.
"""
from __future__ import annotations

import math, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cs2_snm_pnm")

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import EPS2_LAM, FOPI_8D_DIR as DAN_DIR, Fast8DEosSurrogate, esym0_and_ciso_from_L
from hades_eos_utils import HBARC, MN, RHO0, ekin_fermi, pair_fmd, save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR


def build_smooth_splines(surr: Fast8DEosSurrogate):
    u_t = surr.u_tab
    l_t = surr.lam_tab
    ekin_pnm = np.zeros(len(u_t))
    f_pnm = np.zeros((len(u_t), len(l_t)))
    for iu, u in enumerate(u_t):
        pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * u) ** (1.0 / 3.0)
        ekin_pnm[iu] = ekin_fermi(pFn)
        for il, lv in enumerate(l_t):
            f_pnm[iu, il] = pair_fmd(pFn, pFn, float(lv))
    return {
        "ek_snm": CubicSpline(u_t, surr.ekin_tab),
        "ek_sym": CubicSpline(u_t, surr.esym_kin_tab),
        "ek_pnm": CubicSpline(u_t, ekin_pnm),
        "f_snm":  RectBivariateSpline(u_t, l_t, surr.f_snm, kx=3, ky=3),
        "g_sym0": RectBivariateSpline(u_t, l_t, surr.g_sym0, kx=3, ky=3),
        "g_sym1": RectBivariateSpline(u_t, l_t, surr.g_sym1, kx=3, ky=3),
        "f_pnm":  RectBivariateSpline(u_t, l_t, f_pnm, kx=3, ky=3),
    }


def eval_snm_and_pnm_cs2(surr: Fast8DEosSurrogate, th8: np.ndarray, u_g: np.ndarray, sp: dict):
    """Exact C^3-smooth SNM (delta=0) and PNM (delta=1) E/A-mN [MeV], P [MeV/fm^3], and c_s^2/c^2."""
    K0, Q0, ms, lam0, kap, bl, L, Ksym = [th8[:, k] for k in range(8)]
    cmd = surr.cmd_batch_gev(ms, lam0)
    s0_t, c_iso_mev = esym0_and_ciso_from_L(L)
    c_iso = c_iso_mev * 1.0e-3
    mn_mev = MN * 1.0e3

    def e_kmp_smooth(uv: np.ndarray) -> np.ndarray:
        u = uv[None, :]
        chi = np.maximum(0.25, 1.0 + bl[:, None] * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
        psi = (1.0 + kap[:, None]) / (1.0 + kap[:, None] * u)
        le = lam0[:, None] * chi
        ub = np.broadcast_to(u, le.shape)
        f_md = sp["f_snm"].ev(ub.ravel(), le.ravel()).reshape(le.shape)
        return sp["ek_snm"](uv)[None, :] + 0.5 * cmd[:, None] * u * psi * f_md

    # 1. Calibrate SNM local Skyrme coefficients (c1, c2, c3, c4) in GeV matching exact K0, Q0 at u=1
    h = 2.0e-3
    u5 = np.array([1.0 - 2 * h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2 * h])
    e5 = e_kmp_smooth(u5)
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

    # 2. Calibrate local symmetry polynomial (s1, s32, s2) in MeV matching exact Esym0, L, Ksym at u=1
    def es_kmp(uv: np.ndarray) -> np.ndarray:
        u = uv[None, :]
        chi = np.maximum(0.25, 1.0 + bl[:, None] * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
        psi = (1.0 + kap[:, None]) / (1.0 + kap[:, None] * u)
        le = lam0[:, None] * chi
        ub = np.broadcast_to(u, le.shape)
        g0 = sp["g_sym0"].ev(ub.ravel(), le.ravel()).reshape(le.shape)
        g1 = sp["g_sym1"].ev(ub.ravel(), le.ravel()).reshape(le.shape)
        return sp["ek_sym"](uv)[None, :] + psi * (cmd[:, None] * g0 + c_iso[:, None] * g1)

    s3 = es_kmp(np.array([1.0 - h, 1.0, 1.0 + h]))
    es0 = s3[:, 1]
    Lk = 3.0 * (s3[:, 2] - s3[:, 0]) / (2.0 * h)
    Kk = 9.0 * (s3[:, 2] - 2.0 * es0 + s3[:, 0]) / (h * h)
    rs0 = np.maximum(0.5, s0_t - es0); rs1 = (L - Lk) / 3.0; rs2 = (Ksym - Kk) / 9.0
    s32 = 8.0 * (rs1 - rs0) - 4.0 * rs2; s2 = 2.0 * rs2 - 3.0 * (rs1 - rs0); s1 = rs0 - s32 - s2

    # 3. Evaluate SNM on fine grid u_g
    u = u_g[None, :]
    du = float(u_g[1] - u_g[0])
    ek_snm = e_kmp_smooth(u_g)
    esk_mev = (c1[:, None] * u + c2[:, None] * (u ** (4.0 / 3.0)) + c3[:, None] * (u ** 2) + c4[:, None] * (u ** 3)) * 1.0e3
    e_snm = ek_snm * 1.0e3 + esk_mev
    de_snm_du = np.gradient(e_snm, du, axis=1, edge_order=2)
    p_snm = RHO0 * (u ** 2) * de_snm_du
    dp_snm_dn = np.gradient(p_snm, RHO0 * du, axis=1, edge_order=2)
    mu_snm = mn_mev + e_snm + p_snm / (RHO0 * u)
    cs2_snm = dp_snm_dn / mu_snm

    # 4. Evaluate Exact delta=1 Pure Neutron Matter (PNM) on fine grid u_g
    chi_g = np.maximum(0.25, 1.0 + bl[:, None] * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
    psi_g = (1.0 + kap[:, None]) / (1.0 + kap[:, None] * u)
    le_g = lam0[:, None] * chi_g
    ub_g = np.broadcast_to(u, le_g.shape)
    f_nn = sp["f_pnm"].ev(ub_g.ravel(), le_g.ravel()).reshape(le_g.shape)
    ek_pnm_mev = (sp["ek_pnm"](u_g)[None, :] + 0.5 * (cmd + c_iso)[:, None] * u * psi_g * f_nn) * 1.0e3
    es_loc_mev = s1[:, None] * u + s32[:, None] * (u ** 1.5) + s2[:, None] * (u ** 2)
    e_pnm = ek_pnm_mev + esk_mev + es_loc_mev
    de_pnm_du = np.gradient(e_pnm, du, axis=1, edge_order=2)
    p_pnm = RHO0 * (u ** 2) * de_pnm_du
    dp_pnm_dn = np.gradient(p_pnm, RHO0 * du, axis=1, edge_order=2)
    mu_pnm = mn_mev + e_pnm + p_pnm / (RHO0 * u)
    cs2_pnm = dp_pnm_dn / mu_pnm
    return e_snm, p_snm, cs2_snm, e_pnm, p_pnm, cs2_pnm


def main():
    surr = Fast8DEosSurrogate()
    u_g = np.linspace(0.40, 3.00, 131)
    sp = build_smooth_splines(surr)

    ch_full = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")
    ch_np   = np.load(DAN_DIR / "mcmc8d_fopi_04_15_no_protons.npy")
    rng = np.random.default_rng(202612)
    sub_f  = ch_full[rng.choice(len(ch_full), 800, replace=False)]
    sub_np = ch_np[rng.choice(len(ch_np), 800, replace=False)]

    _, p_snm_f, cs2_snm_f, _, p_pnm_f, cs2_pnm_f = eval_snm_and_pnm_cs2(surr, sub_f, u_g, sp)
    _, p_snm_c, cs2_snm_c, _, p_pnm_c, cs2_pnm_c = eval_snm_and_pnm_cs2(surr, sub_np, u_g, sp)

    ref_th = np.array([
        [215.0, -436.3, 0.7505, 0.560, 0.0, 0.0, 59.8, -80.0],
        [380.0, +254.3, 0.7505, 0.560, 0.0, 0.0, 59.8, -80.0],
    ])
    _, _, cs2_ref_snm, _, _, _ = eval_snm_and_pnm_cs2(surr, ref_th, u_g, sp)

    for uv in (1.0, 1.5, 2.0, 2.5, 3.0):
        idx = int(np.argmin(np.abs(u_g - uv)))
        s_m, s_l, s_h = np.percentile(cs2_snm_f[:, idx], [50, 16, 84])
        n_m, n_l, n_h = np.percentile(cs2_pnm_f[:, idx], [50, 16, 84])
        pn_m, pn_l, pn_h = np.percentile(p_pnm_f[:, idx], [50, 16, 84])
        print(f"n_B = {uv:.1f} n_0 | c_s^2(SNM) = {s_m:.4f} (+{s_h-s_m:.4f}/-{s_m-s_l:.4f}) | "
              f"c_s^2(PNM) = {n_m:.4f} (+{n_h-n_m:.4f}/-{n_m-n_l:.4f}) | P_PNM = {pn_m:.2f} (+{pn_h-pn_m:.2f}/-{pn_m-pn_l:.2f}) MeV/fm^3")

    plt.rcParams.update({"font.size": 9.1, "axes.titlesize": 9.8, "axes.labelsize": 9.3,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8))
    fig.subplots_adjust(left=0.062, right=0.980, top=0.888, bottom=0.068, wspace=0.20, hspace=0.27)
    i1 = int(np.argmin(np.abs(u_g - 1.0))); i2 = int(np.argmin(np.abs(u_g - 2.0))); i25 = int(np.argmin(np.abs(u_g - 2.5)))
    fig.suptitle(
        r"Extracted Speed of Sound Squared $c_s^2(n_B) = dP/d\varepsilon$ in Symmetric Nuclear Matter ($\delta=0$) & Pure Neutron Matter ($\delta=1$)"
        "\n"
        rf"FOPI $0.4\text{{–}}1.5\;A$GeV 8D Bayesian Posterior: $c_{{s,\mathrm{{SNM}}}}^2(n_0)={np.median(cs2_snm_f[:,i1]):.3f}$, "
        rf"$c_{{s,\mathrm{{SNM}}}}^2(2n_0)={np.median(cs2_snm_f[:,i2]):.3f}$, "
        rf"$c_{{s,\mathrm{{PNM}}}}^2(2n_0)={np.median(cs2_pnm_f[:,i2]):.3f}$, "
        rf"$c_{{s,\mathrm{{SNM}}}}^2(2.5n_0)={np.median(cs2_snm_f[:,i25]):.3f}$",
        fontsize=10.8, fontweight="bold", y=0.974,
    )

    # (a) Symmetric Nuclear Matter c_s^2 / c^2
    ax = axes[0, 0]
    ax.axvspan(0.35, 0.66, color="#f1f5f9", alpha=0.85, zorder=0, label=r"Liquid–Gas Spinodal ($dP_{\rm SNM}/dn_B < 0$)")
    ax.axhline(0.0, color="#64748b", lw=0.9, ls=":")
    ax.axhline(1.0 / 3.0, color="#0f766e", lw=1.6, ls="--", label=r"Conformal Limit $c_s^2 / c^2 = 1/3$")
    ax.axhline(1.0, color="#111827", lw=1.3, ls="-.", alpha=0.75, label=r"Causality Bound $c_s^2 / c^2 = 1$")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.024, 0.040, 0.064, 0.098, 0.140], [0.031, 0.056, 0.095, 0.155, 0.235],
                    color="#f59e0b", alpha=0.28, label=r"Drischler N$^3$LO $\chi$EFT (SNM)")
    ax.fill_between(u_g, np.percentile(cs2_snm_f, 2.5, axis=0), np.percentile(cs2_snm_f, 97.5, axis=0), color="#fca5a5", alpha=0.26, label="8D Full 95% CI (SNM)")
    ax.fill_between(u_g, np.percentile(cs2_snm_f, 16, axis=0), np.percentile(cs2_snm_f, 84, axis=0), color="#dc2626", alpha=0.38, label="8D Full 68% CI (SNM)")
    ax.plot(u_g, np.median(cs2_snm_f, axis=0), color="#991b1b", ls="-", lw=2.45, label="8D Full Median (SNM)")
    ax.plot(u_g, np.median(cs2_snm_c, axis=0), color="#7c3aed", ls="--", lw=2.05, label="8D Clusters-Only Median")
    ax.plot(u_g, cs2_ref_snm[0], color="#0284c7", ls=":", lw=1.65, label="Soft SM ($K_0=215$ MeV)")
    ax.plot(u_g, cs2_ref_snm[1], color="#475569", ls=":", lw=1.65, label="Stiff HM ($K_0=380$ MeV)")
    ax.set_title(r"(a) Symmetric Nuclear Matter ($\delta=0$) Speed of Sound $c_{s,{\rm SNM}}^2/c^2$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$c_{s,{\rm SNM}}^2 / c^2 = dP_{\rm SNM}/d\varepsilon_{\rm SNM}$")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(-0.04, 1.05); ax.legend(fontsize=7.4, ncol=2, loc="upper left"); ax.grid(alpha=0.25)

    # (b) Pure Neutron Matter c_s^2 / c^2
    ax = axes[0, 1]
    ax.axhline(1.0 / 3.0, color="#0f766e", lw=1.6, ls="--", label=r"Conformal Limit $c_s^2 / c^2 = 1/3$")
    ax.axhline(1.0, color="#111827", lw=1.3, ls="-.", alpha=0.75, label=r"Causality Bound $c_s^2 / c^2 = 1$")
    # Tews / Drischler N3LO Chiral EFT PNM c_s^2 band (0.5 - 2.0 n_0)
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
                    [0.015, 0.024, 0.036, 0.056, 0.086, 0.125, 0.175],
                    [0.021, 0.035, 0.056, 0.092, 0.148, 0.228, 0.340],
                    color="#f59e0b", alpha=0.28, label=r"Tews / Drischler N$^3$LO $\chi$EFT (PNM)")
    # Astro NICER + GW170817 beta-equilibrium NS core c_s^2 band (Legred et al. PRD 104, 063003)
    ax.fill_between([1.5, 2.0, 2.5, 3.0], [0.11, 0.21, 0.32, 0.38], [0.28, 0.48, 0.68, 0.80],
                    color="#94a3b8", alpha=0.25, label="NICER + GW170817 NS Core Band")
    ax.fill_between(u_g, np.percentile(cs2_pnm_f, 2.5, axis=0), np.percentile(cs2_pnm_f, 97.5, axis=0), color="#93c5fd", alpha=0.28, label="8D Full 95% CI (PNM)")
    ax.fill_between(u_g, np.percentile(cs2_pnm_f, 16, axis=0), np.percentile(cs2_pnm_f, 84, axis=0), color="#2563eb", alpha=0.36, label="8D Full 68% CI (PNM)")
    ax.plot(u_g, np.median(cs2_pnm_f, axis=0), color="#1e3a8a", ls="-", lw=2.45, label="8D Full Median (PNM)")
    ax.plot(u_g, np.median(cs2_pnm_c, axis=0), color="#7c3aed", ls="--", lw=2.05, label="8D Clusters-Only Median (PNM)")
    ax.set_title(r"(b) Pure Neutron Matter ($\delta=1$) Speed of Sound $c_{s,{\rm PNM}}^2/c^2$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$c_{s,{\rm PNM}}^2 / c^2 = dP_{\rm PNM}/d\varepsilon_{\rm PNM}$")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(0.0, 1.05); ax.legend(fontsize=7.4, loc="upper left"); ax.grid(alpha=0.25)

    # (c) Direct SNM vs PNM Overlay (Zoomed 0.5 - 2.6 n_0 where FOPI probes + Conformal Crossing)
    ax = axes[1, 0]
    mz = (u_g >= 0.50) & (u_g <= 2.75)
    ax.axhline(1.0 / 3.0, color="#0f766e", lw=1.5, ls="--", label=r"Conformal Limit $c_s^2 / c^2 = 1/3$")
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax.fill_between(u_g[mz], np.percentile(cs2_snm_f[:, mz], 16, axis=0), np.percentile(cs2_snm_f[:, mz], 84, axis=0), color="#dc2626", alpha=0.28)
    ax.plot(u_g[mz], np.median(cs2_snm_f[:, mz], axis=0), color="#991b1b", ls="-", lw=2.45, label=r"Symmetric Matter $c_{s,{\rm SNM}}^2/c^2$ (68% CI)")
    ax.fill_between(u_g[mz], np.percentile(cs2_pnm_f[:, mz], 16, axis=0), np.percentile(cs2_pnm_f[:, mz], 84, axis=0), color="#2563eb", alpha=0.26)
    ax.plot(u_g[mz], np.median(cs2_pnm_f[:, mz], axis=0), color="#1e3a8a", ls="-.", lw=2.45, label=r"Pure Neutron Matter $c_{s,{\rm PNM}}^2/c^2$ (68% CI)")
    # Plot velocity c_s / c on right twin axis ticks via nonlinear reference or inset text
    u_cross_snm = float(np.interp(1.0 / 3.0, np.median(cs2_snm_f[:, mz], axis=0), u_g[mz]))
    u_cross_pnm = float(np.interp(1.0 / 3.0, np.median(cs2_pnm_f[:, mz], axis=0), u_g[mz]))
    ax.axvline(u_cross_snm, color="#991b1b", lw=1.1, ls=":", label=rf"Conformal Crossing $n_B \approx {u_cross_snm:.2f}\,n_0$ (SNM) / ${u_cross_pnm:.2f}\,n_0$ (PNM)")
    ax.set_title(r"(c) Direct Overlay: $c_{s,{\rm PNM}}^2$ vs. $c_{s,{\rm SNM}}^2$ & Conformal Crossing", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"Speed of Sound Squared $c_s^2 / c^2$")
    ax.set_xlim(0.50, 2.75); ax.set_ylim(-0.02, 0.72); ax.legend(fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    # (d) SNM vs PNM Pressure P(n_B) vs Chiral EFT & GW170817 Tidal Constraint
    ax = axes[1, 1]
    mp = (u_g >= 0.50) & (u_g <= 3.00)
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
                    [0.2, 0.7, 1.8, 3.8, 7.2, 12.2, 19.0],
                    [0.3, 1.1, 2.9, 6.2, 11.8, 20.5, 33.5],
                    color="#f59e0b", alpha=0.26, label=r"Drischler N$^3$LO $\chi$EFT $P_{\rm PNM}$")
    ax.fill_between(u_g[mp], np.percentile(p_pnm_f[:, mp], 16, axis=0), np.percentile(p_pnm_f[:, mp], 84, axis=0), color="#2563eb", alpha=0.30,
                    label=rf"Extracted $P_{{\rm PNM}}$ ($P_{{\rm PNM}}(2n_0)={np.median(p_pnm_f[:,i2]):.1f}$ MeV/fm$^3$)")
    ax.plot(u_g[mp], np.median(p_pnm_f[:, mp], axis=0), color="#1e3a8a", ls="-.", lw=2.4)
    ax.fill_between(u_g[mp], np.maximum(0.0, np.percentile(p_snm_f[:, mp], 16, axis=0)), np.percentile(p_snm_f[:, mp], 84, axis=0), color="#dc2626", alpha=0.32,
                    label=rf"Extracted $P_{{\rm SNM}}$ ($P_{{\rm SNM}}(2n_0)={np.median(p_snm_f[:,i2]):.1f}$ MeV/fm$^3$)")
    ax.plot(u_g[mp], np.median(p_snm_f[:, mp], axis=0), color="#991b1b", ls="-", lw=2.4)
    ax.errorbar([2.0], [21.8], yerr=[[10.6], [16.9]], fmt="D", ms=6.5, color="#111827", capsize=3.8, zorder=7,
                label=r"LIGO/Virgo GW170817 $P_{\rm NS}(2n_0)$ (90% CI)")
    ax.set_title(r"(d) Symmetric vs. Pure Neutron Matter Pressure & GW170817", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"Pressure $P(n_B)$ [MeV / fm$^3$]")
    ax.set_xlim(0.50, 3.00); ax.set_ylim(0.0, 108.0); ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25)

    save_fig(fig, "fopi_8d_speed_of_sound_snm_and_pnm.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_8d_speed_of_sound_snm_and_pnm.png")


if __name__ == "__main__":
    main()
