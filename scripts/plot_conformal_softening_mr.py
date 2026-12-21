#!/usr/bin/env python3
"""
Study High-Density Conformal Softening Above 2.5 n_0:
Use the exact FOPI (0.4-1.5 AGeV) 8D Bayesian beta-equilibrated EoS + BPS/SLy4 crust up to n_B = 2.5 n_0,
and compare three high-density (n_B > 2.5 n_0) speed-of-sound behaviors:
  1. Hadronic causal continuation (baseline: c_s^2 continues stiffening up to <= 1)
  2. Smooth C^1 supraconformal peak + return to conformal limit (c_s^2 -> 1/3 at high n_B, du = 0.85)
  3. Direct conformal clamping / relaxation at 2.5 n_0 (c_s^2 -> 1/3 immediately above 2.5 n_0, du = 0.25)

Outputs 1x2 canonical square-panel APS figure (ticks inside on all 4 sides):
  - aps_conformal_softening_cs2_and_mr.png (saved to assets/ and ARTIFACT_DIR)
"""
from __future__ import annotations

import math, os, sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_conformal_mr")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import FOPI_8D_DIR as DAN_DIR, Fast8DEosSurrogate
from hades_eos_utils import RHO0, save_fig
from make_conventional_aps_figures import set_aps_rc, style_aps_ax
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from plot_neutron_star_mr_tov import (
    CRUST_TABLE, ME_MEV, MMU_MEV, MN_MEV, R_SCHW_SUN_KM, lepton_eps_p_n, solve_mr_sequence,
)
from plot_speed_of_sound_snm_pnm import build_smooth_splines, eval_snm_and_pnm_cs2


def build_matched_eos_at_2p5(surr: Fast8DEosSurrogate, th8: np.ndarray, sp: dict,
                             mode: str = "smooth_c1", du_scale: float = 0.85):
    """Exact FOPI 8D beta-eq EoS + BPS/SLy4 crust for u <= 2.50, matched at u_m = 2.50 to high-n_B c_s^2(u)."""
    u_core = np.linspace(0.50, 2.50, 81)
    e_snm, _, _, e_pnm, _, _ = eval_snm_and_pnm_cs2(surr, th8, u_core, sp)
    esym, _ = surr.eval_esym_batch(th8, u_core)
    de4 = e_pnm - e_snm - esym
    n_core = RHO0 * u_core
    du = float(u_core[1] - u_core[0])
    N_s, N_u = e_snm.shape

    lo = np.full((N_s, N_u), 1.0e-5)
    hi = np.full((N_s, N_u), 0.45)
    for _ in range(28):
        xp = 0.5 * (lo + hi); d = 1.0 - 2.0 * xp
        mu_hat = 4.0 * d * esym + 8.0 * (d ** 3) * de4 + 1.2933
        ne, _, _ = lepton_eps_p_n(mu_hat, ME_MEV)
        nm, _, _ = lepton_eps_p_n(mu_hat, MMU_MEV)
        f_cn = xp * n_core[None, :] - (ne + nm)
        hi = np.where(f_cn > 0.0, xp, hi)
        lo = np.where(f_cn <= 0.0, xp, lo)
    xp_eq = 0.5 * (lo + hi); d_eq = 1.0 - 2.0 * xp_eq
    mu_eq = 4.0 * d_eq * esym + 8.0 * (d_eq ** 3) * de4 + 1.2933
    _, eps_e, _ = lepton_eps_p_n(mu_eq, ME_MEV)
    _, eps_m, _ = lepton_eps_p_n(mu_eq, MMU_MEV)

    e_nuc = e_snm + esym * (d_eq ** 2) + de4 * (d_eq ** 4)
    eps_core = n_core[None, :] * (MN_MEV + e_nuc) + eps_e + eps_m
    p_core = (n_core[None, :] ** 2) * np.gradient(eps_core / n_core[None, :], RHO0 * du, axis=1, edge_order=2)
    dp_dn = np.gradient(p_core, RHO0 * du, axis=1)
    cs2_core = np.clip(np.gradient(p_core, axis=1, edge_order=2) / np.maximum(np.gradient(eps_core, axis=1, edge_order=2), 1e-6), 0.01, 1.0)
    c0_arr = cs2_core[:, -1]
    s0_arr = np.clip((cs2_core[:, -1] - cs2_core[:, -9]) / (u_core[-1] - u_core[-9]), 0.0, 0.95)

    # If mode == "hadronic", evaluate exact surrogate up to 3.0 n_0 first, then causal linear continuation
    if mode == "hadronic":
        u_c3 = np.linspace(0.50, 3.00, 101)
        es3, _, _, ep3, _, _ = eval_snm_and_pnm_cs2(surr, th8, u_c3, sp)
        esy3, _ = surr.eval_esym_batch(th8, u_c3)
        de43 = ep3 - es3 - esy3
        nc3 = RHO0 * u_c3
        lo3 = np.full((N_s, len(u_c3)), 1e-5); hi3 = np.full((N_s, len(u_c3)), 0.45)
        for _ in range(28):
            xp3 = 0.5 * (lo3 + hi3); d3 = 1.0 - 2.0 * xp3
            mh3 = 4.0 * d3 * esy3 + 8.0 * (d3 ** 3) * de43 + 1.2933
            ne3, _, _ = lepton_eps_p_n(mh3, ME_MEV); nm3, _, _ = lepton_eps_p_n(mh3, MMU_MEV)
            f3 = xp3 * nc3[None, :] - (ne3 + nm3)
            hi3 = np.where(f3 > 0.0, xp3, hi3); lo3 = np.where(f3 <= 0.0, xp3, lo3)
        xp3 = 0.5 * (lo3 + hi3); d3 = 1.0 - 2.0 * xp3
        mh3 = 4.0 * d3 * esy3 + 8.0 * (d3 ** 3) * de43 + 1.2933
        _, ee3, _ = lepton_eps_p_n(mh3, ME_MEV); _, em3, _ = lepton_eps_p_n(mh3, MMU_MEV)
        eps_c3 = nc3[None, :] * (MN_MEV + es3 + esy3 * (d3 ** 2) + de43 * (d3 ** 4)) + ee3 + em3
        p_c3 = (nc3[None, :] ** 2) * np.gradient(eps_c3 / nc3[None, :], RHO0 * float(u_c3[1] - u_c3[0]), axis=1, edge_order=2)
        cs2_c3 = np.clip(np.gradient(p_c3, axis=1, edge_order=2) / np.maximum(np.gradient(eps_c3, axis=1, edge_order=2), 1e-6), 0.01, 1.0)
        c3_end = cs2_c3[:, -1]
        s3_end = np.clip((cs2_c3[:, -1] - cs2_c3[:, -13]) / (u_c3[-1] - u_c3[-13]), 0.02, 0.85)

    u_hi = np.linspace(2.53, 8.20, 190)
    dn_hi = RHO0 * float(u_hi[1] - u_hi[0])
    u_full_cs2 = np.concatenate([u_core, u_hi])
    cs2_full_mat = np.zeros((N_s, len(u_full_cs2)))

    n_cr, e_cr, p_cr = CRUST_TABLE[:, 0], CRUST_TABLE[:, 1], CRUST_TABLE[:, 2]
    n0_br, e0_br, p0_br = float(n_cr[-1]), float(e_cr[-1]), float(p_cr[-1])

    nl, el, pl = [], [], []
    for i in range(N_s):
        j0 = 2
        while j0 < N_u - 10 and (p_core[i, j0] <= 1.25 * p0_br or np.any(dp_dn[i, j0:] <= 0.05)):
            j0 += 1
        n1_br = float(n_core[j0]); p1_br = max(float(p_core[i, j0]), 1.35 * p0_br)
        gam = math.log(p1_br / p0_br) / math.log(n1_br / n0_br)
        n_br = np.linspace(n0_br, n1_br, 10)[1:-1]
        p_br = p0_br * ((n_br / n0_br) ** gam)
        eb_br = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n_br / n0_br) ** (gam - 1.0)) - 1.0)
        eb_t1 = (e0_br / n0_br) + (p0_br / (n0_br * (gam - 1.0))) * (((n1_br / n0_br) ** (gam - 1.0)) - 1.0)
        e_br = n_br * eb_br
        de_shift = eb_t1 - float(eps_core[i, j0] / n1_br)
        n_c_use = n_core[j0:]
        p_c_use = np.maximum.accumulate(np.maximum(p_core[i, j0:], p1_br))
        e_c_use = eps_core[i, j0:] + n_c_use * de_shift

        c0, s0 = float(c0_arr[i]), float(s0_arr[i])
        cs2_full_mat[i, :len(u_core)] = cs2_core[i]
        n_hi_i = RHO0 * u_hi
        e_hi_i = np.zeros(len(u_hi)); p_hi_i = np.zeros(len(u_hi))
        ep, pr, npv = float(e_c_use[-1]), float(p_c_use[-1]), float(n_c_use[-1])
        for k, uh in enumerate(u_hi):
            du_h = float(uh - 2.50)
            if mode == "direct_conformal":
                cs2_h = (1.0 / 3.0) + (c0 - 1.0 / 3.0) * math.exp(-((du_h / du_scale) ** 2))
            elif mode == "smooth_c1":
                # Exact C^1 match to FOPI EoS at u = 2.50, peaking near ~3.5 n_0 and returning to 1/3 by ~5.5 n_0
                cs2_h = (1.0 / 3.0) + ((c0 - 1.0 / 3.0) + s0 * du_h) * math.exp(-((du_h / du_scale) ** 2))
            elif mode == "hadronic":
                if uh <= 3.00:
                    cs2_h = float(np.interp(uh, u_c3, cs2_c3[i]))
                else:
                    cs2_h = min(1.0, float(c3_end[i] + s3_end[i] * (uh - 3.00)))
            cs2_h = min(1.0, max(0.05, cs2_h))
            cs2_full_mat[i, len(u_core) + k] = cs2_h
            nh = RHO0 * float(uh)
            h1 = (ep + pr) / npv
            em = ep + 0.5 * dn_hi * h1; pm = pr + 0.5 * dn_hi * cs2_h * h1
            hm = (em + pm) / (0.5 * (npv + nh))
            ep += dn_hi * hm; pr += dn_hi * cs2_h * hm; npv = nh
            e_hi_i[k] = ep; p_hi_i[k] = pr

        nl.append(np.concatenate([n_cr, n_br, n_c_use, n_hi_i]))
        el.append(np.concatenate([e_cr, e_br, e_c_use, e_hi_i]))
        pl.append(np.concatenate([p_cr, p_br, p_c_use, p_hi_i]))
    return nl, el, pl, u_full_cs2, cs2_full_mat


def compute_hpd_grid(n_list, e_list, p_list, pc_grid):
    r_edges = np.linspace(8.8, 16.3, 241)
    m_edges = np.linspace(0.16, 2.64, 241)
    H = np.zeros((240, 240), dtype=np.float64)
    for i in range(1, len(n_list)):
        Ma, Ra, _, _ = solve_mr_sequence(n_list[i], e_list[i], p_list[i], pc_grid, with_tidal=False)
        if len(Ma) < 6:
            continue
        im = int(np.argmax(Ma)) + 1
        Ri, Mi = Ra[:im], Ma[:im]
        vis = (Ri >= 8.75) & (Ri <= 16.45) & (Mi >= 0.15) & (Mi <= 2.65)
        Rv, Mv = Ri[vis], Mi[vis]
        if len(Rv) < 4:
            continue
        ds = np.hypot(np.diff(Rv) / 7.0, np.diff(Mv) / 2.40)
        sc = np.concatenate([[0.0], np.cumsum(ds)])
        if sc[-1] < 1e-5:
            continue
        su = np.linspace(0.0, sc[-1], max(70, int(300 * sc[-1])))
        h_i, _, _ = np.histogram2d(np.interp(su, sc, Mv), np.interp(su, sc, Rv), bins=[m_edges, r_edges])
        H += np.minimum(h_i, 1.0)
    H_sm = gaussian_filter(H, sigma=(3.8, 3.8))
    flat = np.sort(H_sm.ravel())[::-1]
    csum = np.cumsum(flat)
    z68 = float(flat[min(len(flat) - 1, int(np.searchsorted(csum, 0.68 * float(csum[-1]))))])
    rc = 0.5 * (r_edges[:-1] + r_edges[1:])
    mc = 0.5 * (m_edges[:-1] + m_edges[1:])
    return np.meshgrid(rc, mc), H_sm, z68


def main():
    set_aps_rc()
    surr = Fast8DEosSurrogate()
    sp = build_smooth_splines(surr)
    ch_full = np.load(DAN_DIR / "mcmc8d_fopi_04_15_full.npy")
    rng = np.random.default_rng(202612)
    N_sub = 100
    th_all = np.vstack([np.median(ch_full, axis=0, keepdims=True),
                        ch_full[rng.choice(len(ch_full), N_sub, replace=False)]])

    configs = [
        ("hadronic",         1.00, "#475569", ":",  1.8, r"No softening ($c_s^2 \leq 1$)"),
        ("smooth_c1",        1.80, "#991b1b", "-",  2.2, r"Peak $\to$ conformal ($c_s^2 \to 1/3$)"),
        ("direct_conformal", 0.30, "#1d4ed8", "--", 2.0, r"Direct $c_s^2 \to 1/3$ at $2.5\,n_0$"),
    ]

    pc_grid = np.geomspace(0.42, 1150.0, 46)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.8))
    fig.subplots_adjust(left=0.088, right=0.982, top=0.955, bottom=0.140, wspace=0.23)

    ax_c, ax_m = axes[0], axes[1]
    ax_c.axhline(1.0 / 3.0, color="0.35", lw=1.05, ls=":", zorder=2)
    ax_c.axvline(2.50, color="0.45", lw=1.0, ls="--", zorder=2)
    ax_c.axvspan(0.50, 2.50, color="#fef3c7", alpha=0.28, zorder=1)
    ax_c.text(1.50, 0.78, "FOPI EoS\n" + r"($n_B \leq 2.5\,n_0$)", fontsize=8.4, ha="center", va="center", color="0.22")
    ax_c.text(5.45, 0.285, r"$c_s^2/c^2 = 1/3$", fontsize=8.4, ha="center", color="0.25")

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

    mr_handles = []
    for mode, sc, col, ls, lw, lbl in configs:
        nl, el, pl, u_cs, cs_mat = build_matched_eos_at_2p5(surr, th_all, sp, mode=mode, du_scale=sc)
        cs_sub = cs_mat[1:]
        q16, q50, q84 = np.percentile(cs_sub, [16, 50, 84], axis=0)
        if mode in ("smooth_c1", "direct_conformal"):
            ax_c.fill_between(u_cs, q16, q84, color=col, alpha=0.20, zorder=3)
        ax_c.plot(u_cs, cs_mat[0], color=col, ls=ls, lw=lw, label=lbl, zorder=4)

        # Median curve TOV
        Ma0, Ra0, _, _ = solve_mr_sequence(nl[0], el[0], pl[0], pc_grid, with_tidal=False)
        im0 = int(np.argmax(Ma0)) + 1
        Rm0, Mm0 = Ra0[:im0], Ma0[:im0]
        mk = "o" if mode == "smooth_c1" else ("s" if mode == "direct_conformal" else "^")
        ax_m.plot(Rm0, Mm0, color=col, ls=ls, lw=lw, zorder=5)
        ax_m.plot([Rm0[-1]], [Mm0[-1]], marker=mk, ms=4.6, color=col, mec="white", mew=0.6, zorder=6)
        mr_handles.append(Line2D([0], [0], color=col, ls=ls, lw=lw, marker=mk, ms=4.2, label=lbl))

        if mode in ("smooth_c1", "direct_conformal"):
            from scipy.ndimage import gaussian_filter1d
            M_band = np.linspace(0.20, 2.45, 220)
            R_mat = np.full((len(nl) - 1, len(M_band)), np.nan)
            n_ok = 0
            for idx in range(1, len(nl)):
                Ma, Ra, _, _ = solve_mr_sequence(nl[idx], el[idx], pl[idx], pc_grid, with_tidal=False)
                if len(Ma) < 5:
                    continue
                im = int(np.argmax(Ma)) + 1
                Mv, Rv = Ma[:im], Ra[:im]
                if Mv[-1] < 0.50:
                    continue
                n_ok += 1
                ok = (M_band >= Mv[0]) & (M_band <= Mv[-1])
                if np.any(ok):
                    R_mat[idx - 1, ok] = np.interp(M_band[ok], Mv, Rv)
            cnt = np.sum(np.isfinite(R_mat), axis=0)
            mask = cnt >= max(8, int(round(0.16 * max(1, n_ok))))
            if np.sum(mask) >= 5:
                mu = M_band[mask]
                r_lo = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], 16.0, axis=0), sigma=1.4, mode="nearest")
                r_hi = gaussian_filter1d(np.nanpercentile(R_mat[:, mask], 84.0, axis=0), sigma=1.4, mode="nearest")
                fill_c = "#dc2626" if mode == "smooth_c1" else "#2563eb"
                ax_m.fill_betweenx(mu, r_lo, r_hi, color=fill_c, alpha=0.22, lw=0.0, zorder=2.8)
                ax_m.plot(r_lo, mu, color=fill_c, lw=0.7, alpha=0.55, zorder=3.0)
                ax_m.plot(r_hi, mu, color=fill_c, lw=0.7, alpha=0.55, zorder=3.0)

        # Summary printout
        R14, R20, L14, Mmax, nc_tov = [], [], [], [], []
        for i in range(1, len(nl)):
            wt = (i <= 70)
            Ma, Ra, La, nca = solve_mr_sequence(nl[i], el[i], pl[i], pc_grid, with_tidal=wt)
            if len(Ma) < 5: continue
            im = int(np.argmax(Ma)) + 1
            Mm, Rm, Lm, ncm = Ma[:im], Ra[:im], La[:im], nca[:im]
            Mmax.append(float(Mm[-1])); nc_tov.append(float(ncm[-1]))
            if Mm[-1] >= 1.40:
                R14.append(float(np.interp(1.40, Mm, Rm)))
                if wt: L14.append(float(np.interp(1.40, Mm, Lm)))
            if Mm[-1] >= 2.00:
                R20.append(float(np.interp(2.00, Mm, Rm)))
        def fq(arr):
            if len(arr) < 5: return f"N={len(arr)}"
            a = np.asarray(arr); l, m, h = np.percentile(a, [16, 50, 84])
            return f"{m:.2f} (+{h-m:.2f}/-{m-l:.2f})"
        p201 = 100.0 * float(np.mean(np.asarray(Mmax) >= 2.01))
        print(f"[{mode}] M_TOV={fq(Mmax)} M_sun (n_c,TOV={np.median(nc_tov):.2f} n0, P>=2.01={p201:.1f}%) | R1.4={fq(R14)} km | R2.0={fq(R20)} km | Lam1.4={fq(L14)}")

    ax_c.set_xlim(0.50, 6.50)
    ax_c.set_ylim(0.0, 1.02)
    ax_c.set_xlabel(r"$n_B / n_0$")
    ax_c.set_ylabel(r"$c_s^2 / c^2$")
    ax_c.legend(frameon=False, loc="lower right", fontsize=7.9)
    style_aps_ax(ax_c, square=True, panel_tag="(a)", tag_xy=(0.055, 0.94))

    obs_h = [Patch(facecolor=c, edgecolor=c, alpha=0.26, lw=1.0, label=l) for *_, c, l in obs_contours]
    ax_m.set_xlim(9.0, 16.0)
    ax_m.set_ylim(0.20, 2.60)
    ax_m.set_xlabel(r"$R$ [km]")
    ax_m.set_ylabel(r"$M$ [$M_\odot$]")
    ax_m.legend(handles=[*mr_handles, *obs_h], frameon=False, loc="lower left", fontsize=7.4,
                handlelength=1.6, labelspacing=0.30)
    style_aps_ax(ax_m, square=True, panel_tag="(b)", tag_xy=(0.87, 0.94))

    save_fig(fig, "aps_conformal_softening_cs2_and_mr.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
