#!/usr/bin/env python3
"""
Generate strictly separate publication-grade figures for the Audit + Separate vs. Sum HCGF
+ Saturating Density-Dependent Lorentzian Lambda(u) MDI study:
  1. mdi_saturating_lorentzian_eos_and_optical_potential.png (2x2 EoS, U(rho,p), m*(u)/mN, & <T_fr>/conservation)
  2. hades_20_30_separate_vs_sum_and_sat_mdi.png             (2x2 HADES Au+Au 1.23 AGeV 20-30% flow)
  3. fopi_1500_separate_vs_sum_and_sat_mdi.png               (1x2 Pure FOPI Au+Au 1.5 AGeV flow — NO HADES points!)
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_sep_sat_mdi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from hades_eos_utils import HBARC, HEP_EPJA, MN, RHO0, Y_PROJ, parse_hep_yaml, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from joint_hades_20_30_helper import _load_c20_30_grid, fit_cubic_v1_slope
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, SP_STYLE
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_A, FOPI_JSON, FOPI_MASS, fopi_kinematics
from run_fopi_1000_1200_1500_5d_design import FOPI_5D_DIR

OUT_DIR = ROOT / "output" / "audit_separate_vs_sum_sat_mdi"
EPS2_LAM = 1.0e-3


def chi_lam(u: float | np.ndarray, beta_l: float) -> float | np.ndarray:
    return np.maximum(0.25, 1.0 + beta_l * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))


def psi_md(u: float | np.ndarray, kap: float) -> float | np.ndarray:
    return (1.0 + kap) / (1.0 + kap * u)


def cold_kin_md_gev(u: float, cmd_gev: float, lam0_gev: float, kap: float, bl: float) -> float:
    if u <= 1e-12:
        return 0.0
    pF = HBARC * (1.5 * math.pi * math.pi * RHO0 * u) ** (1.0 / 3.0)
    lam = lam0_gev * float(chi_lam(u, bl))
    r = (np.arange(16) + 0.5) / 16.0
    p = pF * r
    E = np.sqrt(MN * MN + p * p)
    w = 3.0 * r * r / 16.0
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    q2 = np.maximum(0.0, p[:, None, None] ** 2 + p[None, :, None] ** 2
                    - 2.0 * p[:, None, None] * p[None, :, None] * mu[None, None, :]
                    - (E[:, None, None] - E[None, :, None]) ** 2)
    fmd = float(np.sum((w[:, None, None] * w[None, :, None] / 16.0) / (1.0 + q2 / (lam * lam))))
    return float(np.sum(w * (E - MN))) + 0.5 * cmd_gev * u * float(psi_md(u, kap)) * fmd


def solve_ext_skyrme(K0_mev: float, Q0_mev: float, cmd_gev: float, lam0_gev: float, kap: float, bl: float):
    h = 2.0e-3
    f = lambda x: cold_kin_md_gev(x, cmd_gev, lam0_gev, kap, bl)
    em2, em1, e0, ep1, ep2 = f(1 - 2 * h), f(1 - h), f(1.0), f(1 + h), f(1 + 2 * h)
    d1 = (-ep2 + 8 * ep1 - 8 * em1 + em2) / (12 * h)
    d2 = (-ep2 + 16 * ep1 - 30 * e0 + 16 * em1 - em2) / (12 * h * h)
    d3 = (ep2 - 2 * ep1 + 2 * em1 - em2) / (2 * h ** 3)
    r0, r1, r2, r3 = -0.016 - e0, -d1, (K0_mev * 1e-3) / 9.0 - d2, (Q0_mev * 1e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4
    return c1, c2, c3, c4


def sp_optical_U_mev(u: float, pp: float, cmd_gev: float, lam0_gev: float, kap: float, bl: float, c_sk) -> float:
    c1, c2, c3, c4 = c_sk
    pF = HBARC * (1.5 * math.pi * math.pi * RHO0 * u) ** (1.0 / 3.0)
    lam = lam0_gev * float(chi_lam(u, bl))
    r = (np.arange(16) + 0.5) / 16.0
    pk = pF * r
    Ek = np.sqrt(MN * MN + pk * pk)
    w = 3.0 * r * r / 16.0
    Ep = math.sqrt(MN * MN + pp * pp)
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    q2 = np.maximum(0.0, pp * pp + pk[:, None] ** 2 - 2.0 * pp * pk[:, None] * mu[None, :] - (Ep - Ek[:, None]) ** 2)
    Ip = float(np.sum((w[:, None] / 16.0) / (1.0 + q2 / (lam * lam))))
    du = 1.0e-3
    def ex_g(ux: float) -> float:
        lx = lam0_gev * float(chi_lam(ux, bl))
        q2k = np.maximum(0.0, pk[:, None, None] ** 2 + pk[None, :, None] ** 2
                         - 2.0 * pk[:, None, None] * pk[None, :, None] * mu[None, None, :]
                         - (Ek[:, None, None] - Ek[None, :, None]) ** 2)
        return float(psi_md(ux, kap)) * float(np.sum((w[:, None, None] * w[None, :, None] / 16.0) / (1.0 + q2k / (lx * lx))))
    rearr = 0.5 * cmd_gev * u * u * (ex_g(u + du) - ex_g(u - du)) / (2.0 * du)
    usk = 2.0 * c1 * u + (7.0 / 3.0) * c2 * (u ** (4.0 / 3.0)) + 3.0 * c3 * u * u + 4.0 * c4 * (u ** 3)
    return 1.0e3 * (usk + cmd_gev * u * float(psi_md(u, kap)) * Ip + rearr)


def load_stratum_pair(prefix: str, suffix: str) -> tuple[dict, dict]:
    jgs = [json.load(open(OUT_DIR / f"{prefix}_s{k}.{suffix}.json")) for k in (0, 1)]
    jg0 = dict(jgs[0])
    for key in ("mean_T_fr_mev", "B_cf", "B_surf", "B_halo", "E_cf_gev", "E_surf_gev"):
        if key in jgs[0]:
            jg0[key] = 0.5 * (float(jgs[0][key]) + float(jgs[1][key]))
    sp_acc = {}
    for sp in ("p", "n", "d", "t", "3He", "4He"):
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sp]:
                ky = (int(iy), int(ip))
                prev = acc.get(ky)
                if prev is None:
                    acc[ky] = [0.5 * w, 0.5 * wc1, 0.5 * wc2]
                else:
                    prev[0] += 0.5 * w; prev[1] += 0.5 * wc1; prev[2] += 0.5 * wc2
        sp_acc[sp] = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc.items()], dtype=np.float64) if acc else np.zeros((0, 5))
    # Also build A=3 = t + 3He for FOPI v1(y0)
    acc3 = {}
    for s3 in ("t", "3He"):
        for row in sp_acc[s3]:
            ky = (int(row[0]), int(row[1]))
            prev = acc3.get(ky)
            if prev is None:
                acc3[ky] = [row[2], row[3], row[4]]
            else:
                prev[0] += row[2]; prev[1] += row[3]; prev[2] += row[4]
    sp_acc["A3"] = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc3.items()], dtype=np.float64) if acc3 else np.zeros((0, 5))
    return jg0, sp_acc


def plot_eos_and_thermodynamics():
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.0, "axes.labelsize": 9.5,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8))
    fig.subplots_adjust(left=0.072, right=0.98, top=0.895, bottom=0.075, wspace=0.21, hspace=0.28)
    fig.suptitle(
        r"Saturating Density-Dependent Lorentzian MDI ($\psi_{\rm md}(u),\;\Lambda(u)$) & Separate Participant/Spectator HCGF"
        "\n"
        r"Fixed Saturation Targets: $K_0 = 252.2$ MeV, $Q_0 = -424.3$ MeV, $E_{\rm sym}(\rho_0)=32.13$ MeV, $L=65.8$ MeV, $K_{\rm sym}=-3.9$ MeV",
        fontsize=11.0, fontweight="bold", y=0.972,
    )

    u_grid = np.linspace(0.05, 3.30, 100)
    cfgs = [
        ("Standard Unsaturated GBD ($C_{\\rm md}=-114.6$ MeV, $\\kappa=0, \\beta_\\Lambda=0$)", -0.1146, 0.56, 0.00, 0.00, "#64748b", "--", 2.0),
        ("Saturating $\\Lambda(u)$ MDI ($C_{\\rm md}=-118$ MeV, $\\kappa=0.18, \\beta_\\Lambda=0.18$)", -0.1180, 0.56, 0.18, 0.18, "#dc2626", "-", 2.5),
        ("Strong Saturating $\\Lambda(u)$ ($C_{\\rm md}=-135$ MeV, $\\kappa=0.30, \\beta_\\Lambda=0.25$)", -0.1350, 0.56, 0.30, 0.25, "#1d4ed8", "-.", 2.1),
    ]

    # (a) Saturating u_eff(u), Lambda(u)/Lambda_0, and Landau m*(u)/m_N
    ax = axes[0, 0]
    for lbl, cmd, lam0, kap, bl, col, ls, lw in cfgs:
        c_sk = solve_ext_skyrme(252.2, -424.3, cmd, lam0, kap, bl)
        ms_v = []
        for u in u_grid:
            pF = HBARC * (1.5 * math.pi * math.pi * RHO0 * float(u)) ** (1.0 / 3.0)
            dp = 1.0e-3
            dUdp = (sp_optical_U_mev(float(u), pF + dp, cmd, lam0, kap, bl, c_sk)
                    - sp_optical_U_mev(float(u), max(0.0, pF - dp), cmd, lam0, kap, bl, c_sk)) * 1e-3 / (2.0 * dp)
            vf = pF / math.sqrt(MN * MN + pF * pF)
            ms_v.append(pF / (MN * (vf + dUdp)))
        ax.plot(u_grid, ms_v, color=col, ls=ls, lw=lw, label=lbl.split(" (")[0] + r": $m^*(u)/m_N$")
    ax.plot(u_grid, u_grid * psi_md(u_grid, 0.18) / 3.3, color="#059669", ls=":", lw=1.9,
            label=r"$u_{\rm eff}(u)/3.3 = \frac{(1+\kappa)u}{3.3(1+\kappa u)}$ ($\kappa=0.18$)")
    ax.plot(u_grid, chi_lam(u_grid, 0.18), color="#d97706", ls="-", lw=1.6, alpha=0.85,
            label=r"$\Lambda(u)/\Lambda_0$ ($\beta_\Lambda=0.18$)")
    ax.axvline(1.0, color="#94a3b8", ls=":", lw=0.9)
    ax.set_title(r"(a) High-Density Scaling of $m^*(u)/m_N$, $u_{\rm eff}(u)$ & $\Lambda(u)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $u = \rho_B / \rho_0$"); ax.set_ylabel("Dimensionless Ratio")
    ax.set_xlim(0.0, 3.3); ax.set_ylim(0.45, 1.22); ax.legend(fontsize=7.6, loc="lower left"); ax.grid(alpha=0.25)

    # (b) Cold SNM Pressure P(u) vs Danielewicz flow constraint
    ax = axes[0, 1]
    u_dan = np.array([2.0, 2.5, 3.0])
    p_dan_lo, p_dan_hi = np.array([10.5, 22.0, 40.0]), np.array([19.5, 41.0, 75.0])
    ax.fill_between(u_dan, p_dan_lo, p_dan_hi, color="#fef08a", alpha=0.65, label="Danielewicz Flow Constraint (Science 2002)")
    for lbl, cmd, lam0, kap, bl, col, ls, lw in cfgs:
        c1, c2, c3, c4 = solve_ext_skyrme(252.2, -424.3, cmd, lam0, kap, bl)
        ea = lambda x: cold_kin_md_gev(x, cmd, lam0, kap, bl) + c1 * x + c2 * (x ** (4.0 / 3.0)) + c3 * x * x + c4 * (x ** 3)
        du = 1.0e-3
        ps = [RHO0 * 1e3 * float(u * u) * (ea(float(u) + du) - ea(float(u) - du)) / (2.0 * du) for u in u_grid]
        ax.plot(u_grid, ps, color=col, ls=ls, lw=lw, label=lbl)
    ax.axhline(0.0, color="#94a3b8", ls=":", lw=0.8); ax.axvline(1.0, color="#94a3b8", ls=":", lw=0.8)
    ax.set_title(r"(b) Cold Symmetric Matter Pressure $P_{\rm SNM}(u)$ [MeV/fm$^3$]", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $u = \rho_B / \rho_0$"); ax.set_ylabel(r"Pressure $P_{\rm SNM}$ [MeV/fm$^3$]")
    ax.set_xlim(0.5, 3.3); ax.set_ylim(-4.0, 92.0); ax.legend(fontsize=7.3, loc="upper left"); ax.grid(alpha=0.25)

    # (c) Single-Particle Optical Potential U(u, p) at u=1.0 and u=2.5
    ax = axes[1, 0]
    p_grid = np.linspace(0.0, 1.35, 65)
    for lbl, cmd, lam0, kap, bl, col, ls, lw in cfgs:
        c_sk = solve_ext_skyrme(252.2, -424.3, cmd, lam0, kap, bl)
        u1 = [sp_optical_U_mev(1.0, float(pp), cmd, lam0, kap, bl, c_sk) for pp in p_grid]
        u25 = [sp_optical_U_mev(2.5, float(pp), cmd, lam0, kap, bl, c_sk) for pp in p_grid]
        ax.plot(p_grid, u25, color=col, ls=ls, lw=lw, label=lbl.split(" (")[0] + r" ($u=2.5$)")
        ax.plot(p_grid, u1, color=col, ls=":", lw=1.5, alpha=0.85)
    ax.axhline(0.0, color="#94a3b8", ls=":", lw=0.9)
    ax.axvspan(0.22, 0.48, color="#e0f2fe", alpha=0.60, label=r"Low-$u_{t0}$ Thermal Window ($p \approx 0.22\text{–}0.48$ GeV/$c$)")
    ax.set_title(r"(c) Optical Potential $U(u, p)$ at $u=2.5$ (solid/dashed) & $u=1.0$ (dotted)", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"Single-Particle Potential $U(u, p)$ [MeV]")
    ax.set_xlim(0.0, 1.35); ax.set_ylim(-76.0, 138.0); ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.25)

    # (d) Sub-Fluid <T_fr> & Exact Conservation Bar Summary from HADES 20-30% sat_L072
    ax = axes[1, 1]
    j_sum, _ = load_stratum_pair("hades1230_c20_30_sat_L072", "summed")
    j_sep, _ = load_stratum_pair("hades1230_c20_30_sat_L072", "sep_tot")
    j_prt, _ = load_stratum_pair("hades1230_c20_30_sat_L072", "sep_part")
    j_spc, _ = load_stratum_pair("hades1230_c20_30_sat_L072", "sep_spec")
    cats = ["Single-Grid\nSum", "Separate\nTotal", "Participants\nOnly (CF)", "Spectators\nOnly (CF)"]
    t_vals = [j_sum["mean_T_fr_mev"], j_sep["mean_T_fr_mev"], j_prt["mean_T_fr_mev"], j_spc["mean_T_fr_mev"]]
    b_vals = [j_sum["B_cf"] + j_sum["B_halo"], j_sep["B_cf"] + j_sep["B_halo"],
              j_prt["B_cf"] + j_prt["B_halo"], j_spc["B_cf"] + j_spc["B_halo"]]
    e_errs = [100.0 * abs(j["E_cf_gev"] - j["E_surf_gev"]) / max(j["E_surf_gev"], 1e-6) for j in (j_sum, j_sep, j_prt, j_spc)]
    xs = np.arange(len(cats))
    bars = ax.bar(xs - 0.17, t_vals, width=0.34, color=["#64748b", "#059669", "#dc2626", "#2563eb"], alpha=0.88, label=r"$\langle T_{\rm fr}\rangle$ [MeV]")
    ax2 = ax.twinx()
    bars2 = ax2.bar(xs + 0.17, b_vals, width=0.34, color="#f59e0b", alpha=0.72, label=r"$B_{\rm CF} + B_{\rm halo}$ [baryons/ev]")
    for k, (tv, bv, ee) in enumerate(zip(t_vals, b_vals, e_errs)):
        ax.text(k - 0.17, tv + 0.7, f"{tv:.1f} MeV", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.text(k + 0.17, bv + 6.0, f"B={bv:.1f}\n|dE|={ee:.2f}%", ha="center", va="bottom", fontsize=7.4, color="#92400e")
    ax.set_xticks(xs); ax.set_xticklabels(cats)
    ax.set_ylabel(r"Freeze-Out Temperature $\langle T_{\rm fr}\rangle$ [MeV]")
    ax2.set_ylabel(r"Total Baryon Number $B_{\rm CF} + B_{\rm halo}$")
    ax.set_ylim(0.0, 43.0); ax2.set_ylim(0.0, 470.0)
    ax.set_title(r"(d) Sub-Fluid Freeze-Out $\langle T_{\rm fr}\rangle$ & $(B, E)$ Conservation (HADES 20–30%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    save_fig(fig, "mdi_saturating_lorentzian_eos_and_optical_potential.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved mdi_saturating_lorentzian_eos_and_optical_potential.png")


def plot_hades_20_30_comparison():
    f9_hep = load_hades_v2_pt_ycm010()
    jg_old, sp_old = _load_c20_30_grid("chieft")
    m_map = {
        "old_base":   (jg_old, sp_old),
        "gbd_sum":    load_stratum_pair("hades1230_c20_30_gbd_L072", "summed"),
        "sat_sum":    load_stratum_pair("hades1230_c20_30_sat_L072", "summed"),
        "sat_sep":    load_stratum_pair("hades1230_c20_30_sat_L072", "sep_tot"),
        "sat_part":   load_stratum_pair("hades1230_c20_30_sat_L072", "sep_part"),
        "sat_L110":   load_stratum_pair("hades1230_c20_30_sat_L110", "sep_tot"),
    }
    dy = (jg_old["ymax"] - jg_old["ymin"]) / jg_old["ny"]
    dp = (jg_old["pmax"] - jg_old["pmin"]) / jg_old["npt"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.835, bottom=0.068, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"HADES Au+Au $1.23\;A$GeV (20–30% Centrality): Separate vs. Sum HCGF & Saturating $\Lambda(u)$ MDI"
        "\n"
        r"Comparison of Old Baseline vs. Fixed XS + Removed Shear Filter + Saturating $\Lambda(u)$ MDI ($\kappa=0.18, \beta_\Lambda=0.18$)",
        fontsize=11.0, fontweight="bold", y=0.972,
    )

    curve_styles = [
        ("old_base", ":",  1.55, 0.72),
        ("sat_sum",  "--", 1.85, 0.88),
        ("sat_sep",  "-",  2.55, 1.00),
        ("sat_part", "-.", 1.95, 0.92),
        ("sat_L110", (0, (3, 1, 1, 1)), 1.45, 0.68),
    ]

    # (a) v2(p_T) & (b) v2(u_{t0}) / A at |y_cm| < 0.10
    for sp, lbl, A, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]
        pts = [(pt_c, v_ex, e_ex, (pt_c / mass) / U_PROJ) for pt_c, v_ex, e_ex in f9_hep[sp] if (pt_c / mass) / U_PROJ < 1.0]
        px_e = np.array([p[0] for p in pts]); vx_e = np.array([p[1] for p in pts])
        ex_e = np.maximum(np.array([p[2] for p in pts]), 0.0035); ux_e = np.array([p[3] for p in pts])
        axes[0, 0].errorbar(px_e, vx_e, yerr=ex_e, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
        axes[0, 1].errorbar(ux_e, vx_e / A, yerr=ex_e / A, fmt=mk, ms=4.8, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
        for mkey, ls, lw, al in curve_styles:
            jg, spd = m_map[mkey]
            rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy
            pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.10, 0.10)
            ym_v = []
            for pt_c in px_e:
                ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, pt_c - 0.035, pt_c + 0.035)
                wt = ov_y * ov_p
                ws = float(np.sum(wt * rr[:, 2]))
                ym_v.append(float(np.sum(wt * rr[:, 4]) / ws) if ws > 1e-7 else np.nan)
            ym_a = np.array(ym_v, dtype=float)
            axes[0, 0].plot(px_e, ym_a, color=col, ls=ls, lw=lw, alpha=al)
            axes[0, 1].plot(ux_e, ym_a / A, color=col, ls=ls, lw=lw, alpha=al)

    for j, ttl, xl, yl in [
        (0, r"(a) HADES 20–30% Midrapidity $v_2(p_T)$ ($|y_{\rm cm}|<0.10,\;u_{t0}<1$)", r"Transverse Momentum $p_T$ [GeV/$c$]", r"$v_2(p_T)$"),
        (1, r"(b) HADES 20–30% Cluster-Scaled $v_2(u_{t0})\;/\;A$ ($|y_{\rm cm}|<0.10$)", r"Scaled Transverse Velocity $u_{t0}$", r"$v_2(u_{t0})\;/\;A$"),
    ]:
        axes[0, j].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        axes[0, j].set_title(ttl, fontweight="bold"); axes[0, j].set_xlabel(xl); axes[0, j].set_ylabel(yl); axes[0, j].grid(alpha=0.25)

    # (c) HADES 20-30% Thermal Directed Flow v1(y_0) (0.40 <= u_{t0} < 1.15)
    ax = axes[1, 0]
    ax.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    fn_map = {"p": "protons", "d": "deuterons", "t": "tritons"}
    y0_edges = np.linspace(-0.92, 0.92, 20)
    for sp, _, _, col, mk in SP_STYLE:
        mass = SPECIES_INFO[sp][2]; p_sc = mass * U_PROJ
        ents = parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{fn_map[sp]}.yaml")
        pts_ay = {}
        for e in ents:
            ptok = e["qualifiers"].get("$p_{t}$ [GeV/c]", "")
            if "-" not in ptok: continue
            plo, phi = [float(x) for x in ptok.split("-")]
            if 0.37 <= (0.5 * (plo + phi)) / p_sc < 1.15:
                for ycm, v1, err in e["points"]:
                    ay = round(abs(float(ycm)), 2)
                    if 0.05 <= ay <= 0.72:
                        pts_ay.setdefault(ay, []).append((float(v1) if float(ycm) > 0 else -float(v1), max(float(err), 0.006)))
        ex_y0, ex_v1, ex_er = [], [], []
        for ay in sorted(pts_ay.keys()):
            lst = pts_ay[ay]; ws = [1.0 / (s[1] ** 2) for s in lst]
            vm, em = sum(w * s[0] for w, s in zip(ws, lst)) / sum(ws), (1.0 / sum(ws)) ** 0.5
            ex_y0.extend([-ay / Y_PROJ, ay / Y_PROJ]); ex_v1.extend([-vm, vm]); ex_er.extend([em, em])
        ord_i = np.argsort(ex_y0)
        ax.errorbar(np.array(ex_y0)[ord_i], np.array(ex_v1)[ord_i], yerr=np.array(ex_er)[ord_i],
                    fmt=mk, ms=5.0, color=col, mfc="white", mew=1.35, capsize=1.8, zorder=6)
        for mkey, ls, lw, al in curve_styles[:4]:
            jg, spd = m_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, 0.40, 1.15)
            ym_l, v1_l = [], []
            for b in range(len(y0_edges) - 1):
                e0, e1 = y0_edges[b] * Y_PROJ, y0_edges[b + 1] * Y_PROJ
                ov_pos = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1)
                ov_mir = box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                ws = float(np.sum(ov_u * (ov_pos + ov_mir) * rr[:, 2]))
                if ws > 1e-6:
                    ym_l.append(0.5 * (y0_edges[b] + y0_edges[b + 1]))
                    v1_l.append(float(np.sum(ov_u * (ov_pos - ov_mir) * rr[:, 3]) / ws))
            ax.plot(ym_l, v1_l, color=col, ls=ls, lw=lw, alpha=al)
    ax.set_title(r"(c) HADES 20–30% Thermal Directed Flow $v_1(y_0)$ ($0.40 \leq u_{t0} < 1.15$)", fontweight="bold")
    ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\rm cm} / y_{\rm proj}$"); ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
    ax.set_xlim(-0.88, 0.88); ax.set_ylim(-0.68, 0.68); ax.grid(alpha=0.25)

    # (d) HADES 20-30% Rapidity Elliptic Flow v2(y_cm) showing elimination of positive turn-up
    ax = axes[1, 1]
    ax.axvspan(-0.37, 0.37, color="#fefce8", alpha=0.72, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.9, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    y_edges = np.linspace(-0.65, 0.65, 14)
    for sp, fn, ptok, plo, phi, col, mk in [
        ("p", "protons",   "0.55 - 0.6", 0.52, 0.63, "#0f766e", "o"),
        ("d", "deuterons", "0.95 - 1.0", 0.92, 1.03, "#1d4ed8", "s"),
        ("t", "tritons",   "1.55 - 1.6", 1.52, 1.63, "#dc2626", "^"),
    ]:
        e_map = {e["qualifiers"].get("$p_{t}$ [GeV/c]"): np.array(e["points"])
                 for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{fn}.yaml")}
        ep = e_map[ptok]
        ax.errorbar(ep[:, 0], ep[:, 1], yerr=np.maximum(ep[:, 2], 0.0035), fmt=mk, ms=5.0,
                    color=col, mfc="white", mew=1.35, capsize=1.8, zorder=6)
        for mkey, ls, lw, al in curve_styles[:4]:
            jg, spd = m_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, plo, phi)
            ym_l, v2_l = [], []
            for b in range(len(y_edges) - 1):
                e0, e1 = y_edges[b], y_edges[b + 1]
                ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1) + box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                ws = float(np.sum(ov_p * ov_y * rr[:, 2]))
                ym_l.append(0.5 * (e0 + e1))
                v2_l.append(float(np.sum(ov_p * ov_y * rr[:, 4]) / ws) if ws > 1e-6 else np.nan)
            ax.plot(ym_l, v2_l, color=col, ls=ls, lw=lw, alpha=al)
    ax.set_title(r"(d) HADES 20–30% Rapidity Elliptic Flow $v_2(y_{\rm cm})$ ($u_{t0}\approx 0.65\text{–}0.75$)", fontweight="bold")
    ax.set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$"); ax.set_ylabel(r"Elliptic Flow $v_2(y_{\rm cm})$")
    ax.set_xlim(-0.66, 0.66); ax.set_ylim(-0.29, 0.11); ax.grid(alpha=0.25)

    h_top = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Protons ($p$)"),
        Line2D([0], [0], color="#1d4ed8", marker="s", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Deuterons ($d$)"),
        Line2D([0], [0], color="#dc2626", marker="^", mfc="white", mew=1.35, ls="none", ms=5.8, label="HADES Tritons ($t$)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.5, label=r"Separate Total (Part+Spec) + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.9, label=r"Participants-Only CF + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.85, label=r"Single-Grid Sum + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.6, label=r"Old Baseline (Sum, $L=0.72$, Old XS, Shear Filter)"),
        Line2D([0], [0], color="#1e293b", ls=(0, (3, 1, 1, 1)), lw=1.5, label=r"Larger Wavepacket ($L=1.10$ fm$^2$, Separate)"),
    ]
    fig.legend(handles=h_top, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=7.9, frameon=True)
    save_fig(fig, "hades_20_30_separate_vs_sum_and_sat_mdi.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_20_30_separate_vs_sum_and_sat_mdi.png")


def load_old_fopi1500_chieft() -> tuple[dict, dict]:
    jgs = [json.load(open(FOPI_5D_DIR / f"chieft_e1500_c2_s{k}.integrate_ov1.json")) for k in (0, 1)]
    jg0 = dict(jgs[0])
    sp_acc = {}
    for sp in ("p", "n", "d", "t", "3He", "4He"):
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sp]:
                ky = (int(iy), int(ip))
                prev = acc.get(ky)
                if prev is None: acc[ky] = [0.5 * w, 0.5 * wc1, 0.5 * wc2]
                else: prev[0] += 0.5 * w; prev[1] += 0.5 * wc1; prev[2] += 0.5 * wc2
        sp_acc[sp] = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc.items()], dtype=np.float64) if acc else np.zeros((0, 5))
    acc3 = {}
    for s3 in ("t", "3He"):
        for row in sp_acc[s3]:
            ky = (int(row[0]), int(row[1]))
            prev = acc3.get(ky)
            if prev is None: acc3[ky] = [row[2], row[3], row[4]]
            else: prev[0] += row[2]; prev[1] += row[3]; prev[2] += row[4]
    sp_acc["A3"] = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc3.items()], dtype=np.float64) if acc3 else np.zeros((0, 5))
    return jg0, sp_acc


def plot_fopi_1500_comparison():
    fe = json.load(open(FOPI_JSON))["data"]["1500"]
    y_proj, u_proj = fopi_kinematics(1500.0)
    jg_old, sp_old = load_old_fopi1500_chieft()
    m_map = {
        "old_base": (jg_old, sp_old),
        "gbd_sep":  load_stratum_pair("fopi1500_c2_gbd_L072", "sep_tot"),
        "sat_sum":  load_stratum_pair("fopi1500_c2_sat_L072", "summed"),
        "sat_sep":  load_stratum_pair("fopi1500_c2_sat_L072", "sep_tot"),
        "sat_part": load_stratum_pair("fopi1500_c2_sat_L072", "sep_part"),
    }
    dy = (jg_old["ymax"] - jg_old["ymin"]) / jg_old["ny"]
    dp = (jg_old["pmax"] - jg_old["pmin"]) / jg_old["npt"]

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.25))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.768, bottom=0.110, wspace=0.19)
    fig.suptitle(
        r"FOPI Au+Au $1.5\;A$GeV ($0.25 < b_0 < 0.45$): Separate vs. Sum HCGF & Saturating $\Lambda(u)$ MDI"
        "\n"
        r"Strictly Pure FOPI Comparison: Old Baseline vs. Fixed XS + Removed Shear Filter + Saturating $\Lambda(u)$ MDI ($\kappa=0.18, \beta_\Lambda=0.18$)",
        fontsize=10.9, fontweight="bold", y=0.968,
    )

    c_styles = [("old_base", ":", 1.6, 0.72), ("sat_sum", "--", 1.85, 0.88), ("sat_sep", "-", 2.55, 1.00), ("sat_part", "-.", 1.95, 0.92)]

    # (a) FOPI 1.5 AGeV v1(y_0) (0.40 <= u_{t0} < 1.15)
    ax = axes[0]
    ax.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
    y0_edges = np.linspace(-1.05, 1.05, 22)
    for sp, col, mk in [("p", "#0f766e", "o"), ("d", "#1d4ed8", "s"), ("A3", "#dc2626", "^"), ("4He", "#7c3aed", "D")]:
        ep = fe["v1_y0"][sp]
        ax.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.006) for p in ep],
                    fmt=mk, ms=4.9, color=col, mfc="white", mew=1.35, capsize=1.7, zorder=6)
        p_sc = FOPI_MASS[sp] * u_proj
        for mkey, ls, lw, al in c_styles:
            jg, spd = m_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, 0.40, 1.15)
            ym_l, v1_l = [], []
            for b in range(len(y0_edges) - 1):
                e0, e1 = y0_edges[b] * y_proj, y0_edges[b + 1] * y_proj
                ov_pos = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, e0, e1)
                ov_mir = box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, e0, e1)
                ws = float(np.sum(ov_u * (ov_pos + ov_mir) * rr[:, 2]))
                if ws > 1e-6:
                    ym_l.append(0.5 * (y0_edges[b] + y0_edges[b + 1]))
                    v1_l.append(float(np.sum(ov_u * (ov_pos - ov_mir) * rr[:, 3]) / ws))
            ax.plot(ym_l, v1_l, color=col, ls=ls, lw=lw, alpha=al)
    ax.set_title(r"(a) FOPI $1.5\;A$GeV Directed Flow $v_1(y_0)$ ($0.40 \leq u_{t0} < 1.15$)", fontweight="bold")
    ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\rm cm} / y_{\rm proj}$"); ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-0.62, 0.62); ax.grid(alpha=0.25)

    # (b) FOPI 1.5 AGeV v2(u_{t0}) (|y_0| < 0.40)
    ax = axes[1]
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    u_grid = np.linspace(0.24, 0.98, 20)
    for sp, col, mk in [("p", "#0f766e", "o"), ("d", "#1d4ed8", "s"), ("t", "#dc2626", "^")]:
        ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.22 <= float(p["ut0"]) <= 1.02]
        ax.errorbar([p["ut0"] for p in ep], [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                    fmt=mk, ms=5.2, color=col, mfc="white", mew=1.35, capsize=1.8, zorder=6)
        p_sc = FOPI_MASS[sp] * u_proj
        for mkey, ls, lw, al in c_styles:
            jg, spd = m_map[mkey]; rr = spd[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy; pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.40 * y_proj, 0.40 * y_proj)
            ux_l, v2_l = [], []
            for uc in u_grid:
                ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, uc - 0.04, uc + 0.04)
                ws = float(np.sum(ov_y * ov_u * rr[:, 2]))
                if ws > 1e-6:
                    ux_l.append(uc); v2_l.append(float(np.sum(ov_y * ov_u * rr[:, 4]) / ws))
            ax.plot(ux_l, v2_l, color=col, ls=ls, lw=lw, alpha=al)
    ax.set_title(r"(b) FOPI $1.5\;A$GeV Midrapidity Squeeze-Out $v_2(u_{t0})$ ($|y_0|<0.40$)", fontweight="bold")
    ax.set_xlabel(r"Scaled Transverse Velocity $u_{t0}$"); ax.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$")
    ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.22, 0.03); ax.grid(alpha=0.25)

    h_leg = [
        Line2D([0], [0], color="#0f766e", marker="o", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $p$"),
        Line2D([0], [0], color="#1d4ed8", marker="s", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $d$"),
        Line2D([0], [0], color="#dc2626", marker="^", mfc="white", mew=1.35, ls="none", ms=5.8, label="FOPI $t$ / $A=3$"),
        Line2D([0], [0], color="#7c3aed", marker="D", mfc="white", mew=1.35, ls="none", ms=5.5, label="FOPI $^4$He ($v_1$)"),
        Line2D([0], [0], color="#1e293b", ls="-",  lw=2.5, label=r"Separate Total + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls="-.", lw=1.9, label=r"Participants-Only CF + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.85, label=r"Single-Grid Sum + Sat. $\Lambda(u)$ MDI"),
        Line2D([0], [0], color="#1e293b", ls=":",  lw=1.6, label=r"Old Baseline (Sum, Old XS, Shear Filter)"),
    ]
    fig.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.50, 0.892), ncol=4, fontsize=8.0, frameon=True)
    save_fig(fig, "fopi_1500_separate_vs_sum_and_sat_mdi.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_1500_separate_vs_sum_and_sat_mdi.png")


if __name__ == "__main__":
    plot_eos_and_thermodynamics()
    plot_hades_20_30_comparison()
    plot_fopi_1500_comparison()
