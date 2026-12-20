#!/usr/bin/env python3
"""
8D Nuclear EoS + Full Saturating Lorentzian MDI Bayesian Inference & Pure-FOPI Publication Suite
Conditioned on FOPI Au+Au Semi-Central (0.25 < b_0 < 0.45) Flow Across 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 AGeV:
  theta_8D = (K_0 [MeV], Q_0 [MeV], m*_0/m_N, Lambda_0 [GeV], kappa_md, beta_Lambda, L [MeV], K_sym [MeV])

Generates 5 strictly pure-FOPI figures (NO HADES points overlaid):
  1. fopi_8d_mdi_corner_full.png               (8x8 Corner Plot: Full vs. No-Protons vs. Flat vs. Prior)
  2. fopi_8d_mdi_optical_potential_and_eos.png (2x2 P_SNM(n_B), Optical Potential U(rho,p), m*(u)/m_N, E_sym(n_B))
  3. fopi_8d_mdi_excitation_functions.png      (1x2 FOPI 0.4-1.5 AGeV dv1/dy0 & <v2> Excitation Functions)
  4. fopi_8d_mdi_6energy_v1_profiles.png       (2x3 Directed Flow v1(y_0) across 0.4-1.5 AGeV)
  5. fopi_8d_mdi_6energy_v2_profiles.png       (2x3 Elliptic Squeeze-Out v2(u_{t0}) across 0.4-1.5 AGeV)
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fopi_8d_mdi")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import (
    BOUNDS_8D_EOS, EPS2_LAM, FOPI_8D_DIR, PARAM_LABELS_8D, PARAM_NAMES_8D,
    PRIOR_8D_MU, PRIOR_8D_SD, Fast8DEosSurrogate, UniversalKriging8DEos, build_or_load_28_8d_specs,
)
from hades_eos_utils import HBARC, MN, RHO0, save_fig
from hades_yield_weight_utils import BatchedGPSet
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_fopi_400_to_1500_sat_mdi_design import FOPI_6E_SCHED
ENERGIES_6 = [el for el, _, _, _ in FOPI_6E_SCHED]
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_A, FOPI_JSON, FOPI_MASS, fit_fopi_exp_v1_slope, fopi_kinematics


def extract_8d_fopi_energy(dtag: str, elab: int, fopi_e: dict) -> dict:
    jg0 = json.load(open(FOPI_8D_DIR / f"{dtag}_e{elab:04d}_c2.integrate_ov1.json", "r", encoding="utf-8"))
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]
    dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    y_proj, u_proj = fopi_kinematics(float(elab))

    sp_grids = {s: {(int(iy), int(ip)): [float(w), float(wc1), float(wc2)]
                    for iy, ip, w, wc1, wc2 in jg0["species"][s]} for s in ("p", "d", "t", "3He", "4He")}
    acc_a3 = {}
    for s_sub in ("t", "3He"):
        for k, v in sp_grids[s_sub].items():
            prev = acc_a3.get(k)
            if prev is None:
                acc_a3[k] = [v[0], v[1], v[2]]
            else:
                prev[0] += v[0]; prev[1] += v[1]; prev[2] += v[2]
    sp_grids["A3"] = acc_a3

    out = {"v1_slope": {}, "v1_curve": {}, "v2_ut0": {}, "baryon_v1": {}, "baryon_v2": {}}
    y0_edges = np.linspace(-1.05, 1.05, 22)
    for sp in ("p", "d", "A3", "4He"):
        rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in sp_grids[sp].items()], dtype=np.float64)
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy; pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy; p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        y0_c = yc / y_proj; p_scale = FOPI_MASS[sp] * u_proj
        ov_u = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, 0.40, 1.15)
        mu = ov_u > 0.0
        w_u, wc1_u = ov_u[mu] * rows[mu, 2], ov_u[mu] * rows[mu, 3]
        w_th = float(np.sum(w_u[np.abs(y0_c[mu]) < 0.50]))
        out["baryon_v1"][sp] = float(FOPI_A[sp] * w_th)
        crv = []
        for b in range(len(y0_edges) - 1):
            e0, e1 = y0_edges[b] * y_proj, y0_edges[b + 1] * y_proj
            ym0 = 0.5 * (y0_edges[b] + y0_edges[b + 1])
            ov_pos = box_overlap_1d(y_lo[mu], y_hi[mu], e0, e1)
            ov_mir = box_overlap_1d(-y_hi[mu], -y_lo[mu], e0, e1)
            ws = float(np.sum((ov_pos + ov_mir) * w_u))
            if ws > 1e-6:
                v1b = 0.0 if abs(ym0) < 1e-9 else float(np.sum((ov_pos - ov_mir) * wc1_u) / ws)
                crv.append([round(ym0, 4), round(v1b, 5)])
        out["v1_curve"][sp] = crv
        crv_a = np.array(crv, dtype=float)
        sim_pts = [{"y0": p["y0"], "v1": float(np.interp(float(p["y0"]), crv_a[:, 0], crv_a[:, 1])), "err": p["err"]}
                   for p in fopi_e["v1_y0"][sp]]
        s1_m, _ = fit_fopi_exp_v1_slope(sim_pts)
        out["v1_slope"][sp] = [s1_m, float(np.clip(0.0055 / math.sqrt(max(w_th, 1e-4)), 0.003, 0.022))]

    for sp in ("p", "d", "t"):
        rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in sp_grids[sp].items()], dtype=np.float64)
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy; pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy; p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        p_scale = FOPI_MASS[sp] * u_proj
        ov_y = box_overlap_1d(y_lo, y_hi, -0.40 * y_proj, 0.40 * y_proj)
        out["v2_ut0"][sp] = {}; out["baryon_v2"][sp] = {}
        for b_i, ep in enumerate(fopi_e["v2_ut0_y0_lt_04"][sp]):
            ut_c = float(ep["ut0"])
            if ut_c < 0.24 or ut_c >= 1.00:
                continue
            ov_u = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, ut_c - 0.04, ut_c + 0.04)
            wt = ov_y * ov_u; ws = float(np.sum(wt * rows[:, 2]))
            v2b = float(np.sum(wt * rows[:, 4]) / ws) if ws > 1e-7 else None
            ev2b = float(np.clip(0.0028 / math.sqrt(max(ws, 1e-4)), 0.0022, 0.020)) if v2b is not None else None
            btag = f"u{b_i:02d}"
            out["v2_ut0"][sp][btag] = [v2b, ev2b]
            out["baryon_v2"][sp][btag] = float(FOPI_A[sp] * ws)
    return out


def assemble_completed_8d_runs() -> tuple[list, list]:
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    specs = build_or_load_28_8d_specs()
    cache_fp = FOPI_8D_DIR / "fopi_8d_mdi_extracted_cache.json"
    if cache_fp.exists():
        cached_rows = json.load(open(cache_fp, "r", encoding="utf-8"))
        if len(cached_rows) == len(specs):
            rows_fopi = cached_rows
        else:
            rows_fopi = []
    else:
        rows_fopi = []
    if not rows_fopi:
        for rtag, dm in specs:
            if not all((FOPI_8D_DIR / f"{rtag}_e{el:04d}_c2.integrate_ov1.json").exists() for el in ENERGIES_6):
                continue
            edict = {str(el): extract_8d_fopi_energy(rtag, el, fopi_all[str(el)]) for el in ENERGIES_6}
            rows_fopi.append({"name": rtag, "theta8_eos": [float(x) for x in dm["theta8"]], "fopi": edict})
        if len(rows_fopi) < 12:
            raise RuntimeError(f"Need >= 12 completed 8D design points across all 6 energies (found {len(rows_fopi)}).")
        json.dump(rows_fopi, open(cache_fp, "w", encoding="utf-8"))

    ref_r = rows_fopi[0]
    targets = []
    for el in ENERGIES_6:
        ek = str(el); fe = fopi_all[ek]; ref_e = ref_r["fopi"][ek]
        bv1_tot = max(sum(ref_e["baryon_v1"].values()), 1e-9)
        for sp in ("p", "d", "A3", "4He"):
            s_exp, e_exp = fit_fopi_exp_v1_slope(fe["v1_y0"][sp])
            om = 6.0 * (ref_e["baryon_v1"][sp] / bv1_tot)
            targets.append({"dataset": "fopi", "ek": ek, "elab": el, "obs_kind": "v1_slope", "sp": sp, "btag": "slope",
                            "exp": s_exp, "err": e_exp, "sys": max(0.04 * abs(s_exp), 0.012), "omega": float(np.clip(om, 0.15, 4.0))})
        bv2_tot = max(sum(sum(d.values()) for d in ref_e["baryon_v2"].values()), 1e-9)
        for sp in ("p", "d", "t"):
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00:
                    continue
                btag = f"u{b_i:02d}"; b_sh = ref_e["baryon_v2"][sp].get(btag, 0.0)
                if b_sh <= 1e-6:
                    continue
                v_exp, e_exp = float(ep["v2"]), float(ep["err"])
                om = 10.0 * (b_sh / bv2_tot)
                targets.append({"dataset": "fopi", "ek": ek, "elab": el, "obs_kind": "v2_ut0", "sp": sp, "btag": btag,
                                "ut0": ut_c, "exp": v_exp, "err": max(e_exp, 0.004), "sys": max(0.05 * abs(v_exp), 0.0035),
                                "omega": float(np.clip(om, 0.06, 2.5))})
    return rows_fopi, targets


def run_mcmc_8d(log_prob_fn, n_walkers: int = 128, n_steps: int = 3400, burn: int = 1200, seed: int = 207501):
    rng = np.random.default_rng(seed)
    ndim = len(BOUNDS_8D_EOS)
    pos = BOUNDS_8D_EOS[:, 0] + rng.uniform(0.18, 0.82, size=(n_walkers, ndim)) * (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
    lp = log_prob_fn(pos)
    for _ in range(20):
        bad = lp < -1e8
        if not np.any(bad):
            break
        pos[bad] = BOUNDS_8D_EOS[:, 0] + rng.uniform(0.15, 0.85, size=(int(np.sum(bad)), ndim)) * (BOUNDS_8D_EOS[:, 1] - BOUNDS_8D_EOS[:, 0])
        lp[bad] = log_prob_fn(pos[bad])
    chain, half = [], n_walkers // 2
    ia, ib = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_steps):
        for s_set, c_set in [(ia, ib), (ib, ia)]:
            z = ((rng.uniform(size=len(s_set)) + 1.0) ** 2) / 2.0
            comp = pos[rng.choice(c_set, size=len(s_set))]
            prop = comp + z[:, None] * (pos[s_set] - comp)
            lp_p = log_prob_fn(prop)
            acc = np.log(rng.uniform(size=len(s_set))) < ((ndim - 1) * np.log(z) + lp_p - lp[s_set])
            pos[s_set[acc]] = prop[acc]; lp[s_set[acc]] = lp_p[acc]
        if step >= burn and (step % 2 == 0):
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0)


def stat_dict_8d(arr: np.ndarray) -> dict:
    return {
        nm: {
            "median": float(np.percentile(arr[:, i], 50)),
            "mean": float(np.mean(arr[:, i])),
            "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
            "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
            "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))],
        }
        for i, nm in enumerate(PARAM_NAMES_8D)
    }


def run_8d_chains(X8: np.ndarray, rows_f: list, targets: list, surr: Fast8DEosSurrogate, seed_base: int, with_prior_flat: bool = False):
    Y = np.full((len(rows_f), len(targets)), np.nan)
    E = np.full((len(rows_f), len(targets)), np.nan)
    for i, rf in enumerate(rows_f):
        for j, t in enumerate(targets):
            ef = rf["fopi"][t["ek"]]
            mv, me = (ef["v1_slope"][t["sp"]] if t["obs_kind"] == "v1_slope"
                      else ef["v2_ut0"][t["sp"]].get(t["btag"], [None, None]))
            if mv is not None and me is not None:
                Y[i, j], E[i, j] = mv, me

    min_tr = min(16, max(10, len(rows_f) - 2))
    ey = np.array([t["exp"] for t in targets], dtype=float)
    ev0 = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets], dtype=float)
    om = np.array([t["omega"] for t in targets], dtype=float)
    # Empirical Birge / Kennedy-O'Hagan model-discrepancy calibration s^2 = min_i chi^2_i / sum(omega)
    # so d(log L)/dV <= 0 at the best-fit model and GP variance growth near 8D domain walls is penalized rather than rewarded.
    s2_birge = max(1.0, float(np.min(np.nansum(om[None, :] * ((Y - ey[None, :]) ** 2) / ev0[None, :], axis=1) / np.sum(om))))
    bset = BatchedGPSet(
        [(j, UniversalKriging8DEos(X8, Y[:, j], E[:, j]))
         for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y[:, j])) >= min_tr],
        BOUNDS_8D_EOS, ey, s2_birge * ev0, om,
    )

    def lp_fn(th: np.ndarray, use_data: bool, use_pr: bool) -> np.ndarray:
        inb = np.all((th >= BOUNDS_8D_EOS[:, 0]) & (th <= BOUNDS_8D_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, s1 = surr.eval_snm_batch(tb)
        _, s2 = surr.eval_esym_batch(tb)
        st = s1 & s2; ok = np.where(inb)[0][st]
        if len(ok) == 0:
            return out
        ts = tb[st]; ll = np.zeros(len(ts))
        if use_pr:
            ll -= 0.5 * np.sum(((ts - PRIOR_8D_MU[None, :]) / PRIOR_8D_SD[None, :]) ** 2, axis=1)
        if use_data:
            ll += bset.log_like(ts)
        out[ok] = ll
        return out

    ch_po = run_mcmc_8d(lambda t: lp_fn(t, True, True), seed=seed_base + 2)
    if not with_prior_flat:
        return None, None, ch_po
    ch_pr = run_mcmc_8d(lambda t: lp_fn(t, False, True), n_steps=2200, burn=750, seed=seed_base)
    ch_fl = run_mcmc_8d(lambda t: lp_fn(t, True, False), n_steps=3000, burn=1000, seed=seed_base + 1)
    return ch_pr, ch_fl, ch_po


def eval_optical_potential_mev(th_sub: np.ndarray, u_val: float, p_grid: np.ndarray, surr: Fast8DEosSurrogate) -> np.ndarray:
    """Variational SNM single-particle potential U(u, p) [MeV] including 3-body density rearrangement for posterior samples."""
    pF = HBARC * (1.5 * math.pi ** 2 * RHO0 * u_val) ** (1.0 / 3.0)
    r = (np.arange(20) + 0.5) / 20.0
    q_f = pF * r; Eq_f = np.sqrt(MN * MN + q_f * q_f); w_f = 3.0 * r * r / 20.0
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    Ep = np.sqrt(MN * MN + p_grid * p_grid)

    cmd = surr.cmd_batch_gev(th_sub[:, 2], th_sub[:, 3])
    h = 2.0e-3
    u5 = np.array([1.0 - 2 * h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2 * h])
    e5 = surr._e_kmp_mat(u5, cmd, th_sub[:, 3], th_sub[:, 4], th_sub[:, 5])
    e0 = e5[:, 2]
    d1 = (-e5[:, 4] + 8 * e5[:, 3] - 8 * e5[:, 1] + e5[:, 0]) / (12.0 * h)
    d2 = (-e5[:, 4] + 16 * e5[:, 3] - 30 * e0 + 16 * e5[:, 1] - e5[:, 0]) / (12.0 * h * h)
    d3 = (e5[:, 4] - 2 * e5[:, 3] + 2 * e5[:, 1] - e5[:, 0]) / (2.0 * h ** 3)
    r0, r1 = -0.0160 - e0, -d1
    r2, r3 = (th_sub[:, 0] * 1e-3) / 9.0 - d2, (th_sub[:, 1] * 1e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4
    u_sk_mev = (2.0 * c1 * u_val + (7.0 / 3.0) * c2 * (u_val ** (4.0 / 3.0))
                + 3.0 * c3 * (u_val ** 2) + 4.0 * c4 * (u_val ** 3)) * 1.0e3

    chi = np.maximum(0.25, 1.0 + th_sub[:, 5] * ((u_val * u_val + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
    dchi = (th_sub[:, 5] * u_val) / (3.0 * ((u_val * u_val + EPS2_LAM) ** (5.0 / 6.0)))
    psi = (1.0 + th_sub[:, 4]) / (1.0 + th_sub[:, 4] * u_val)
    dpsi = -th_sub[:, 4] * (1.0 + th_sub[:, 4]) / ((1.0 + th_sub[:, 4] * u_val) ** 2)
    lam_u = th_sub[:, 3] * chi
    eta_u = 1.0 / (lam_u * lam_u)
    deta_u = -2.0 * dchi / (th_sub[:, 3] * (chi ** 3))

    # Pairwise Fermi-sphere average for rearrangement term
    q2_ff = np.maximum(0.0, q_f[:, None, None] ** 2 + q_f[None, :, None] ** 2
                       - 2.0 * q_f[:, None, None] * q_f[None, :, None] * mu[None, None, :]
                       - (Eq_f[:, None, None] - Eq_f[None, :, None]) ** 2)
    w_ff = (w_f[:, None, None] * w_f[None, :, None] / 16.0)
    out = np.zeros((len(th_sub), len(p_grid)))
    for s_i in range(len(th_sub)):
        D_ff = 1.0 + q2_ff * eta_u[s_i]
        rearr = 0.5 * cmd[s_i] * (u_val ** 2) * float(np.sum(w_ff * (dpsi[s_i] / D_ff - psi[s_i] * q2_ff * deta_u[s_i] / (D_ff * D_ff)))) * 1e3
        for ip, pv in enumerate(p_grid):
            q2_pf = np.maximum(0.0, pv * pv + q_f[:, None] ** 2 - 2.0 * pv * q_f[:, None] * mu[None, :] - (Ep[ip] - Eq_f[:, None]) ** 2)
            dir_v = cmd[s_i] * u_val * psi[s_i] * float(np.sum(w_f * np.mean(1.0 / (1.0 + q2_pf * eta_u[s_i]), axis=1))) * 1e3
            out[s_i, ip] = u_sk_mev[s_i] + dir_v + rearr
    return out


def plot_8d_corner(ch_pr: np.ndarray, ch_fl: np.ndarray, ch_full: np.ndarray, ch_dt: np.ndarray, st_full: dict, n_targ: int, n_pts: int):
    ndim = 8
    plt.rcParams.update({"font.size": 7.8, "axes.titlesize": 8.0, "axes.labelsize": 8.1,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(ndim, ndim, figsize=(16.8, 16.0))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.888, bottom=0.052, wspace=0.10, hspace=0.12)
    fig.suptitle(
        r"Pure FOPI Au+Au ($0.4\text{–}1.5\;A$GeV, $0.25<b_0<0.45$) 8D Bayesian Inference: Nuclear EoS + Full Saturating Lorentzian MDI"
        "\n"
        rf"$\theta_{{8\mathrm{{D}}}}=(K_0, Q_0, m^*_0/m_N, \Lambda_0, \kappa_{{\rm md}}, \beta_\Lambda, L, K_{{\rm sym}})$ | "
        rf"{n_pts} Design Points $\times$ 6 Energies $\times$ 400 Events ({n_targ} Thermal Flow Targets)",
        fontsize=11.0, fontweight="bold", y=0.977,
    )
    fmts = [".1f", ".0f", ".3f", ".3f", ".2f", ".2f", ".1f", ".0f"]
    for i in range(ndim):
        lo_i, hi_i = BOUNDS_8D_EOS[i]
        for j in range(ndim):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            lo_j, hi_j = BOUNDS_8D_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 32)
                ax.hist(ch_pr[:, i], bins=bins, density=True, histtype="step", lw=1.4, ls="--", color="#d97706")
                ax.hist(ch_fl[:, i], bins=bins, density=True, histtype="step", lw=1.4, ls=":", color="#2563eb")
                ax.hist(ch_dt[:, i], bins=bins, density=True, histtype="step", lw=1.8, ls=(0, (5, 2)), color="#7c3aed")
                ax.hist(ch_full[:, i], bins=bins, density=True, color="#dc2626", alpha=0.33)
                ax.hist(ch_full[:, i], bins=bins, density=True, histtype="step", lw=2.1, color="#991b1b")
                s = st_full[PARAM_NAMES_8D[i]]; f = fmts[i]
                short_lbl = PARAM_LABELS_8D[i].split("[")[0].strip()
                ax.set_title(f"{short_lbl}=${s['median']:{f}}^{{+{s['err_hi']:{f}}}}_{{-{s['err_lo']:{f}}}}$",
                             fontsize=7.7, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_full[:, j], ch_full[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                hdt, x1, y1 = np.histogram2d(ch_dt[:, j], ch_dt[:, i], bins=20, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hdt.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hdt.T,
                               levels=[0.24 * hdt.max()], colors=["#7c3aed"], linewidths=1.5, linestyles=["--"])
                ax.plot([st_full[PARAM_NAMES_8D[j]]["median"]], [st_full[PARAM_NAMES_8D[i]]["median"]],
                        marker="*", ms=8.0, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < ndim - 1: ax.set_xticklabels([])
            else: ax.set_xlabel(PARAM_LABELS_8D[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(PARAM_LABELS_8D[i])
            ax.grid(alpha=0.20)

    handles = [
        Line2D([0], [0], color="#d97706", ls="--", lw=1.6, label=r"$\chi$EFT Saturation Prior + Flat MDI + Stability"),
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.6, label=r"FOPI $0.4\text{–}1.5\;A$GeV Flat 8D Likelihood"),
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=r"FOPI $0.4\text{–}1.5\;A$GeV Full ($p+\mathrm{Clusters}$)"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.9, label=r"FOPI $0.4\text{–}1.5\;A$GeV Clusters-Only ($d,t,^3$He,$^4$He)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.938), ncol=4, fontsize=8.6, frameon=True)
    save_fig(fig, "fopi_8d_mdi_corner_full.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_8d_mdi_corner_full.png")


def plot_8d_optical_and_eos(surr: Fast8DEosSurrogate, sub_f: np.ndarray, sub_dt: np.ndarray):
    _, p_f, _ = surr.eval_snm_batch(sub_f)
    _, p_dt, _ = surr.eval_snm_batch(sub_dt)
    u_g = surr.u_grid
    i2 = int(np.argmin(np.abs(u_g - 2.0)))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.880, bottom=0.070, wspace=0.20, hspace=0.28)
    fig.suptitle(
        r"Pure FOPI Au+Au ($0.4\text{–}1.5\;A$GeV) 8D Bayesian Posterior: Dense-Matter EoS & Inferred Optical Potential $U(\rho, p)$"
        "\n"
        rf"$P(2n_0)={np.median(p_f[:, i2]):.1f}^{{+{np.percentile(p_f[:, i2],84)-np.median(p_f[:, i2]):.1f}}}_{{-{np.median(p_f[:, i2])-np.percentile(p_f[:, i2],16):.1f}}}$ MeV/fm$^3$, "
        rf"$m^*_0/m_N={np.median(sub_f[:,2]):.3f}$, $\Lambda_0={np.median(sub_f[:,3]):.3f}$ GeV, "
        rf"$\kappa_{{\rm md}}={np.median(sub_f[:,4]):.2f}$, $\beta_\Lambda={np.median(sub_f[:,5]):.2f}$",
        fontsize=10.7, fontweight="bold", y=0.972,
    )

    ax = axes[0, 0]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.25, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.22, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_dt[:, mu], 16, axis=0), np.percentile(p_dt[:, mu], 84, axis=0), color="#7c3aed", alpha=0.20,
                    label=rf"8D Clusters-Only ($P(2n_0)={np.median(p_dt[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 16, axis=0), np.percentile(p_f[:, mu], 84, axis=0), color="#dc2626", alpha=0.30,
                    label=rf"8D Full FOPI 0.4–1.5 $A$GeV ($P(2n_0)={np.median(p_f[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_f[:, mu], 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    # (b) Inferred Single-Particle Optical Potential U(rho0, p) & U(2.5 rho0, p) vs Hama Dirac Phenomenology
    ax = axes[0, 1]
    p_g = np.linspace(0.02, 1.35, 34)
    u1_f = eval_optical_potential_mev(sub_f[:180], 1.0, p_g, surr)
    u25_f = eval_optical_potential_mev(sub_f[:180], 2.5, p_g, surr)
    hama_p = np.array([0.18, 0.30, 0.42, 0.55, 0.68, 0.82, 0.98, 1.15, 1.30])
    hama_u = np.array([-52.0, -40.0, -25.0, -8.0, +7.0, +18.0, +25.0, +28.0, +29.0])
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax.errorbar(hama_p, hama_u, yerr=7.5, fmt="o", ms=5.2, color="#1e293b", mfc="white", mew=1.35, capsize=2.2,
                label=r"Hama Dirac $p+A$ Optical Potential ($u=1$)")
    ax.fill_between(p_g, np.percentile(u1_f, 16, axis=0), np.percentile(u1_f, 84, axis=0), color="#0284c7", alpha=0.26)
    ax.plot(p_g, np.percentile(u1_f, 50, axis=0), color="#0284c7", ls="-", lw=2.35, label=r"Inferred 8D $U(n_0, p)$ (68% CI)")
    ax.fill_between(p_g, np.percentile(u25_f, 16, axis=0), np.percentile(u25_f, 84, axis=0), color="#dc2626", alpha=0.26)
    ax.plot(p_g, np.percentile(u25_f, 50, axis=0), color="#dc2626", ls="-", lw=2.35, label=r"Inferred 8D $U(2.5\,n_0, p)$ (68% CI)")
    ax.set_title(r"(b) Inferred Variational Optical Potential $U(n_B, p)$", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"Single-Particle Potential $U(n_B, p)$ [MeV]")
    ax.set_xlim(0.0, 1.35); ax.legend(fontsize=7.8, loc="lower right"); ax.grid(alpha=0.25)

    # (c) Joint Posterior (kappa_md, beta_Lambda) testing GBD (0,0) vs High-Density Saturation
    ax = axes[1, 0]
    lo_k, hi_k = BOUNDS_8D_EOS[4]; lo_b, hi_b = BOUNDS_8D_EOS[5]
    h2, xe, ye = np.histogram2d(sub_f[:, 4], sub_f[:, 5], bins=22, range=[[lo_k, hi_k], [lo_b, hi_b]], density=True)
    ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=6, cmap="Reds", alpha=0.80)
    hdt, x1, y1 = np.histogram2d(sub_dt[:, 4], sub_dt[:, 5], bins=20, range=[[lo_k, hi_k], [lo_b, hi_b]], density=True)
    if hdt.max() > 0:
        ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hdt.T, levels=[0.24 * hdt.max()], colors=["#7c3aed"], linewidths=2.0, linestyles=["--"])
    ax.plot([0.0], [0.0], marker="X", ms=10.0, color="#0f172a", mec="white", mew=1.2, label=r"Standard Linear GBD ($\kappa_{\rm md}=0,\;\beta_\Lambda=0$)")
    ax.plot([np.median(sub_f[:, 4])], [np.median(sub_f[:, 5])], marker="*", ms=12.0, color="#fbbf24", mec="#111827",
            label=rf"8D Posterior Median ($\kappa_{{\rm md}}={np.median(sub_f[:,4]):.2f},\;\beta_\Lambda={np.median(sub_f[:,5]):.2f}$)")
    ax.set_title(r"(c) High-Density MDI Saturation Posterior $(\kappa_{\rm md},\;\beta_\Lambda)$", fontweight="bold")
    ax.set_xlabel(r"Density-Saturation Parameter $\kappa_{\rm md}$"); ax.set_ylabel(r"Lorentzian Fermi-Broadening $\beta_\Lambda$")
    ax.set_xlim(lo_k, hi_k); ax.set_ylim(lo_b, hi_b); ax.legend(fontsize=7.8, loc="upper right"); ax.grid(alpha=0.25)

    # (d) Inferred Symmetry Energy E_sym(n_B / n_0)
    ax = axes[1, 1]
    u_fine = np.linspace(0.45, 3.00, 38)
    es_f, _ = surr.eval_esym_batch(sub_f, u_fine)
    es_dt, _ = surr.eval_esym_batch(sub_dt, u_fine)
    ax.fill_between(u_fine, np.percentile(es_dt, 16, axis=0), np.percentile(es_dt, 84, axis=0), color="#7c3aed", alpha=0.20,
                    label=rf"8D Clusters-Only ($L={np.median(sub_dt[:, 6]):.1f}, K_{{\rm sym}}={np.median(sub_dt[:, 7]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_fine, np.percentile(es_f, 16, axis=0), np.percentile(es_f, 84, axis=0), color="#dc2626", alpha=0.30,
                    label=rf"8D Full FOPI ($L={np.median(sub_f[:, 6]):.1f}, K_{{\rm sym}}={np.median(sub_f[:, 7]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_f, 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(d) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    save_fig(fig, "fopi_8d_mdi_optical_potential_and_eos.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_8d_mdi_optical_potential_and_eos.png")


def plot_8d_excitation_and_profiles(X8: np.ndarray, rows_f: list, sub_f: np.ndarray, sub_dt: np.ndarray):
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    eg = np.array([el / 1000.0 for el in ENERGIES_6])
    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"),
             ("A3", "$A=3$ ($t+^3$He)", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]

    # 1x2 Excitation Functions
    fig0, axes0 = plt.subplots(1, 2, figsize=(14.6, 6.0))
    fig0.subplots_adjust(left=0.068, right=0.982, top=0.815, bottom=0.112, wspace=0.19)
    fig0.suptitle(
        r"FOPI Au+Au ($0.4\text{–}1.5\;A$GeV, $0.25<b_0<0.45$) Flow Excitation Functions vs. 8D (EoS + 4 MDI) Bayesian Posterior",
        fontsize=11.0, fontweight="bold", y=0.955,
    )
    for sp, lbl, col, mk in sp_v1:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in ENERGIES_6:
            s_ex, e_ex = fit_fopi_exp_v1_slope(fopi_all[str(el)]["v1_y0"][sp])
            ex_v.append(s_ex); ex_e.append(e_ex)
            vals = [r["fopi"][str(el)]["v1_slope"][sp] for r in rows_f]
            gp = UniversalKriging8DEos(X8, np.array([v[0] for v in vals]), np.array([v[1] for v in vals]))
            mj, _ = gp.predict(sub_f); mdt, _ = gp.predict(sub_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        axes0[0].errorbar(eg, ex_v, yerr=ex_e, fmt=mk, ms=5.8, color=col, mfc="white", mew=1.4, capsize=2.5, label=f"FOPI {lbl}")
        axes0[0].fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        axes0[0].plot(eg, md_l, color=col, ls="-", lw=2.25); axes0[0].plot(eg, dt_l, color=col, ls="--", lw=1.6)
    axes0[0].set_title(r"(a) Directed-Flow Slope $dv_1/dy_0|_{y_0=0}$ ($u_{t0}>0.4$)", fontweight="bold")
    axes0[0].set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); axes0[0].set_ylabel(r"Slope $dv_1/dy_0|_{y_0=0}$")
    axes0[0].set_xlim(0.33, 1.57); axes0[0].set_xticks(eg); axes0[0].legend(fontsize=7.9, ncol=2); axes0[0].grid(alpha=0.25)

    axes0[1].axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, lbl, col, mk in sp_v2:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in ENERGIES_6:
            fe_v2 = fopi_all[str(el)]["v2_ut0_y0_lt_04"][sp]
            bins_use = [(b_i, ep) for b_i, ep in enumerate(fe_v2) if 0.45 <= float(ep["ut0"]) <= 0.86]
            w_ex = np.array([1.0 / max(float(ep["err"]), 0.004) ** 2 for _, ep in bins_use])
            ex_v.append(float(np.sum(w_ex * np.array([float(ep["v2"]) for _, ep in bins_use])) / np.sum(w_ex)))
            ex_e.append(float(1.0 / math.sqrt(np.sum(w_ex))))
            y_m = [float(np.average([r["fopi"][str(el)]["v2_ut0"][sp][f"u{b_i:02d}"][0] for b_i, _ in bins_use
                                     if r["fopi"][str(el)]["v2_ut0"][sp].get(f"u{b_i:02d}", [None])[0] is not None],
                                    weights=[float(w_ex[k]) for k, (b_i, _) in enumerate(bins_use)
                                             if r["fopi"][str(el)]["v2_ut0"][sp].get(f"u{b_i:02d}", [None])[0] is not None])) for r in rows_f]
            gp = UniversalKriging8DEos(X8, np.array(y_m), np.full(len(rows_f), 0.003))
            mj, _ = gp.predict(sub_f); mdt, _ = gp.predict(sub_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        axes0[1].errorbar(eg, ex_v, yerr=np.maximum(ex_e, 0.003), fmt=mk, ms=5.8, color=col, mfc="white", mew=1.4, capsize=2.5, label=f"FOPI {lbl}")
        axes0[1].fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        axes0[1].plot(eg, md_l, color=col, ls="-", lw=2.25); axes0[1].plot(eg, dt_l, color=col, ls="--", lw=1.6)
    axes0[1].plot([], [], color="#1e293b", ls="-", lw=2.2, label="8D Full + 68% CI")
    axes0[1].plot([], [], color="#1e293b", ls="--", lw=1.6, label="8D Clusters-Only Median")
    axes0[1].set_title(r"(b) Midrapidity Squeeze-Out $\langle v_2\rangle$ ($|y_0|<0.4,\;0.45\leq u_{t0}\leq 0.85$)", fontweight="bold")
    axes0[1].set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); axes0[1].set_ylabel(r"Elliptic Flow $\langle v_2\rangle$")
    axes0[1].set_xlim(0.33, 1.57); axes0[1].set_xticks(eg); axes0[1].legend(fontsize=7.8, ncol=2); axes0[1].grid(alpha=0.25)
    save_fig(fig0, "fopi_8d_mdi_excitation_functions.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig0)

    # 2x3 v1(y_0) and 2x3 v2(u_{t0})
    fig1, axes1 = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig1.subplots_adjust(left=0.062, right=0.985, top=0.805, bottom=0.072, wspace=0.17, hspace=0.25)
    fig1.suptitle("FOPI Au+Au Directed Flow $v_1(y_0)$ Across $0.4\\text{–}1.5\\;A$GeV ($0.25<b_0<0.45$) vs. 8D (EoS + 4 MDI) Posterior\n"
                  "400 Events/Energy, $100^3$ Wigner Single-Grid Sum + Deterministic Signed Cooper–Frye",
                  fontsize=10.8, fontweight="bold", y=0.972)
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig2.subplots_adjust(left=0.064, right=0.985, top=0.805, bottom=0.072, wspace=0.18, hspace=0.25)
    fig2.suptitle("FOPI Au+Au Midrapidity Squeeze-Out $v_2(u_{t0})$ Across $0.4\\text{–}1.5\\;A$GeV ($0.25<b_0<0.45,\\;|y_0|<0.40$) vs. 8D Posterior\n"
                  "400 Events/Energy, $100^3$ Wigner Single-Grid Sum + Deterministic Signed Cooper–Frye",
                  fontsize=10.8, fontweight="bold", y=0.972)

    for idx_e, el in enumerate(ENERGIES_6):
        ek = str(el); fe = fopi_all[ek]
        ax = axes1[idx_e // 3, idx_e % 3]
        ax.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v1:
            ep = fe["v1_y0"][sp][::2]
            ax.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.008) for p in ep],
                        fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.8, zorder=5)
            yg = np.array([pt[0] for pt in rows_f[0]["fopi"][ek]["v1_curve"][sp]], dtype=float)
            lo_c, md_c, hi_c, dt_c = [], [], [], []
            for ky in range(len(yg)):
                gp = UniversalKriging8DEos(X8, np.array([r["fopi"][ek]["v1_curve"][sp][ky][1] for r in rows_f]), np.full(len(rows_f), 0.004))
                mj, _ = gp.predict(sub_f); mdt, _ = gp.predict(sub_dt)
                lo_c.append(float(np.percentile(mj, 16))); md_c.append(float(np.percentile(mj, 50)))
                hi_c.append(float(np.percentile(mj, 84))); dt_c.append(float(np.percentile(mdt, 50)))
            ax.fill_between(yg, lo_c, hi_c, color=col, alpha=0.20); ax.plot(yg, md_c, color=col, ls="-", lw=2.25); ax.plot(yg, dt_c, color=col, ls="--", lw=1.6)
        ax.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV", fontweight="bold"); ax.set_xlabel(r"$y_0 = y_{\rm cm}/y_{\rm proj}$")
        if idx_e % 3 == 0: ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
        ax.set_xlim(-1.08, 1.08); ax.set_ylim(-0.85, 0.85); ax.grid(alpha=0.22)

        ax2 = axes2[idx_e // 3, idx_e % 3]
        ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        min_tr = min(16, max(10, len(rows_f) - 2))
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00: continue
                bt = f"u{b_i:02d}"
                vals = [r["fopi"][ek]["v2_ut0"][sp].get(bt, [None, None]) for r in rows_f]
                yv = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                ev = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                if np.count_nonzero(np.isfinite(yv)) < min_tr: continue
                gp = UniversalKriging8DEos(X8, yv, ev)
                mj, _ = gp.predict(sub_f); mdt, _ = gp.predict(sub_dt)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50)))
                hi_l.append(float(np.percentile(mj, 84))); dt_l.append(float(np.percentile(mdt, 50)))
            ax2.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=5.1, color=col, mfc="white", mew=1.35, capsize=1.9, zorder=5)
            ax2.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22); ax2.plot(ux_l, md_l, color=col, ls="-", lw=2.3); ax2.plot(ux_l, dt_l, color=col, ls="--", lw=1.65)
        ax2.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV", fontweight="bold"); ax2.set_xlabel(r"$u_{t0} = (p_T/m)/u_{\rm proj}$")
        if idx_e % 3 == 0: ax2.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$ ($|y_0|<0.4$)")
        ax2.set_xlim(0.22, 1.00); ax2.set_ylim(-0.22, 0.035); ax2.grid(alpha=0.22)

    h1 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.35, lw=2.0, ms=5.4, label=f"FOPI Data & GP {l}") for _, l, c, m in sp_v1]
    h2 = [Patch(facecolor="#dc2626", alpha=0.26, label="8D Full ($p$+clusters) 68% CI + Median (solid)"),
          Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label="8D Clusters-Only Median (dashed)")]
    fig1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.5, frameon=True)
    fig1.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.50, 0.876), ncol=2, fontsize=8.2, frameon=True)
    save_fig(fig1, "fopi_8d_mdi_6energy_v1_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220); plt.close(fig1)

    hv2 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.35, lw=2.0, ms=5.4, label=f"FOPI Data & GP {l}") for _, l, c, m in sp_v2]
    fig2.legend(handles=hv2, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=3, fontsize=8.6, frameon=True)
    fig2.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.50, 0.876), ncol=2, fontsize=8.2, frameon=True)
    save_fig(fig2, "fopi_8d_mdi_6energy_v2_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220); plt.close(fig2)
    print("Saved 6-energy v1 and v2 profile figures.")


def main():
    surr = Fast8DEosSurrogate()
    rows_f, targets = assemble_completed_8d_runs()
    X8 = np.array([r["theta8_eos"] for r in rows_f], dtype=float)
    dt_targets = [t for t in targets if t["sp"] != "p"]
    print(f"Running 8D Bayesian MCMC on {len(rows_f)} completed 8D design points ({len(targets)} Full / {len(dt_targets)} No-Protons FOPI targets)")

    ch_pr, ch_fl, ch_full = run_8d_chains(X8, rows_f, targets, surr, 208100, with_prior_flat=True)
    _, _, ch_dt = run_8d_chains(X8, rows_f, dt_targets, surr, 208200, with_prior_flat=False)

    np.save(FOPI_8D_DIR / "mcmc8d_fopi_04_15_full.npy", ch_full)
    np.save(FOPI_8D_DIR / "mcmc8d_fopi_04_15_no_protons.npy", ch_dt)
    summary = {
        "n_design_points": len(rows_f),
        "n_fopi_targets_full": len(targets),
        "n_fopi_targets_no_protons": len(dt_targets),
        "fopi_8d_full": stat_dict_8d(ch_full),
        "fopi_8d_no_protons": stat_dict_8d(ch_dt),
        "fopi_8d_flat_like": stat_dict_8d(ch_fl),
    }
    json.dump(summary, open(FOPI_8D_DIR / "fopi_8d_mdi_summary.json", "w"), indent=2)
    for key in ("fopi_8d_full", "fopi_8d_no_protons", "fopi_8d_flat_like"):
        print(f"=== {key} ===")
        for nm in PARAM_NAMES_8D:
            s = summary[key][nm]
            print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    plot_8d_corner(ch_pr, ch_fl, ch_full, ch_dt, summary["fopi_8d_full"], len(targets), len(rows_f))
    rng = np.random.default_rng(208501)
    sub_f = ch_full[rng.choice(len(ch_full), min(500, len(ch_full)), replace=False)]
    sub_dt = ch_dt[rng.choice(len(ch_dt), min(500, len(ch_dt)), replace=False)]
    plot_8d_optical_and_eos(surr, sub_f, sub_dt)
    plot_8d_excitation_and_profiles(X8, rows_f, sub_f, sub_dt)


if __name__ == "__main__":
    main()
