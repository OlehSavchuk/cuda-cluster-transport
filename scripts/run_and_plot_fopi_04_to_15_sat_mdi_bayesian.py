#!/usr/bin/env python3
"""
Pure-FOPI 6-Energy (0.4, 0.6, 0.8, 1.0, 1.2, 1.5 AGeV) 5D EoS + Saturating Lambda(u) MDI
Bayesian Inference & Publication Figure Suite (Single-Grid Sum HCGF, L = 0.7225 fm^2, Det. Signed CF):
  - Evaluates exact Saturating-MDI (kappa=0.18, beta_Lambda=0.18) EoS & Symmetry surrogates
  - Extracts nucleon-weighted semi-central (0.25 < b_0 < 0.45) thermal flow targets across all 6 energies:
      * dv1/dy0|_{y0=0} (|y_0| < 0.50, u_{t0} > 0.40) for p, d, A=3 (t+3He), and 4He
      * v2(u_{t0}) (|y_0| < 0.40, 0.24 <= u_{t0} < 1.00) for p, d, and t
  - Runs Goodman-Weare Ensemble MCMC for:
      1. Pure FOPI 0.4-1.5 AGeV Full (p + d + t + 3He + 4He)
      2. Pure FOPI 0.4-1.5 AGeV Clusters-Only / No-Protons (d + t + 3He + 4He)
      3. Low-Energy FOPI (0.4-0.8 AGeV) vs. High-Energy FOPI (1.0-1.5 AGeV) consistency split
  - Generates 4 strictly pure-FOPI figures (NO HADES points overlaid):
      * fopi_04_15_sat_mdi_5d_corner_full.png
      * fopi_04_15_sat_mdi_5d_eos_and_excitation.png
      * fopi_04_15_sat_mdi_6energy_v1_profiles.png
      * fopi_04_15_sat_mdi_6energy_v2_profiles.png
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_fopi_04_15_sat_mdi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from hades_eos_utils import HBARC, LAM_DEFAULT, RHO0, cmd_from_mstar_ratio, ekin_fermi, pair_fmd, save_fig
from hades_yield_weight_utils import BatchedGPSet
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS, run_mcmc_bounds, stat_dict
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_A, FOPI_JSON, FOPI_MASS, fit_fopi_exp_v1_slope, fopi_kinematics
from run_fopi_400_to_1500_sat_mdi_design import (
    FOPI_04_15_DIR, FOPI_6E_SCHED, SAT_BETA_LAM, SAT_KAPPA, build_18_sat_eos_specs,
)
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import CHIEFT_PRIOR_MU, CHIEFT_PRIOR_SD, PARAM_NAMES, UniversalKriging5DEos, eval_esym_batch
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch

m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS
EPS2_LAM = 1.0e-3
ENERGIES_6 = [el for el, _, _, _ in FOPI_6E_SCHED]


def chi_lam_sat(u: float) -> float:
    return max(0.25, 1.0 + SAT_BETA_LAM * ((u * u + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))


def psi_md_sat(u: float) -> float:
    return (1.0 + SAT_KAPPA) / (1.0 + SAT_KAPPA * u)


def e_kmp_snm_sat(u: float, cmd_gev: float) -> float:
    if u <= 1.0e-12:
        return 0.0
    pF = HBARC * (1.5 * math.pi ** 2 * RHO0 * u) ** (1.0 / 3.0)
    return ekin_fermi(pF) + 0.5 * cmd_gev * u * psi_md_sat(u) * pair_fmd(pF, pF, LAM_DEFAULT * chi_lam_sat(u))


def esym_kmp_sat_mev(u: float, cmd_gev: float, c_iso_gev: float = 0.0) -> float:
    if u <= 1.0e-12:
        return 0.0
    d0 = 0.02
    lam_u = LAM_DEFAULT * chi_lam_sat(u)
    psi_u = psi_md_sat(u)
    vals = []
    for dlt in (d0, 0.0):
        fn, fp = 0.5 * (1.0 + dlt), 0.5 * (1.0 - dlt)
        pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fn) ** (1.0 / 3.0)
        pFp = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fp) ** (1.0 / 3.0)
        e = fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp)
        e += 0.5 * u * psi_u * (
            (cmd_gev + c_iso_gev) * (fn * fn * pair_fmd(pFn, pFn, lam_u) + fp * fp * pair_fmd(pFp, pFp, lam_u))
            + 2.0 * (cmd_gev - c_iso_gev) * fn * fp * pair_fmd(pFn, pFp, lam_u)
        )
        vals.append(e)
    return float(((vals[0] - vals[1]) / (d0 * d0)) * 1.0e3)


def build_sat_mdi_wide_surrogates():
    ms_g = np.linspace(0.54, 0.90, 22)
    u_g = np.linspace(0.40, 3.10, 55)
    E_tab = np.zeros((len(ms_g), len(u_g)))
    D_tab = np.zeros((len(ms_g), 4))
    u_s = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ek_s = np.zeros((len(ms_g), len(u_s)))
    dk_s = np.zeros((len(ms_g), 3))
    h = 2.0e-3
    for i, ms in enumerate(ms_g):
        cmd = cmd_from_mstar_ratio(float(ms))
        for j, u in enumerate(u_g):
            E_tab[i, j] = e_kmp_snm_sat(float(u), cmd)
        em2, em1, e0, ep1, ep2 = [e_kmp_snm_sat(1.0 + k * h, cmd) for k in (-2, -1, 0, 1, 2)]
        D_tab[i] = [
            e0,
            (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h),
            (-ep2 + 16.0 * ep1 - 30.0 * e0 + 16.0 * em1 - em2) / (12.0 * h * h),
            (ep2 - 2.0 * ep1 + 2.0 * em1 - em2) / (2.0 * h ** 3),
        ]
        for j, u in enumerate(u_s):
            ek_s[i, j] = esym_kmp_sat_mev(float(u), cmd, 0.0)
        s0 = esym_kmp_sat_mev(1.0, cmd, 0.0)
        sp = esym_kmp_sat_mev(1.0 + h, cmd, 0.0)
        sm = esym_kmp_sat_mev(1.0 - h, cmd, 0.0)
        dk_s[i] = [s0, 3.0 * (sp - sm) / (2.0 * h), 9.0 * (sp - 2.0 * s0 + sm) / (h * h)]
    return ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s


def extract_fopi_single_grid_energy(dtag: str, elab: int, fopi_e: dict) -> dict:
    jg0 = json.load(open(FOPI_04_15_DIR / f"{dtag}_e{elab:04d}_c2.integrate_ov1.json", "r", encoding="utf-8"))
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]
    dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    y_proj, u_proj = fopi_kinematics(float(elab))

    sp_grids = {}
    for sname in ("p", "d", "t", "3He", "4He"):
        sp_grids[sname] = {(int(iy), int(ip)): [float(w), float(wc1), float(wc2)]
                           for iy, ip, w, wc1, wc2 in jg0["species"][sname]}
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
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy
        pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
        p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        y0_c = yc / y_proj
        p_scale = FOPI_MASS[sp] * u_proj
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
        es1_m = float(np.clip(0.010 / math.sqrt(max(w_th, 1e-4)), 0.005, 0.030))
        out["v1_slope"][sp] = [s1_m, es1_m]

    for sp in ("p", "d", "t"):
        rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in sp_grids[sp].items()], dtype=np.float64)
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy
        pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
        p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        p_scale = FOPI_MASS[sp] * u_proj
        ov_y = box_overlap_1d(y_lo, y_hi, -0.40 * y_proj, 0.40 * y_proj)
        out["v2_ut0"][sp] = {}
        out["baryon_v2"][sp] = {}
        for b_i, ep in enumerate(fopi_e["v2_ut0_y0_lt_04"][sp]):
            ut_c = float(ep["ut0"])
            if ut_c < 0.24 or ut_c >= 1.00:
                continue
            ov_u = box_overlap_1d(p_lo / p_scale, p_hi / p_scale, ut_c - 0.04, ut_c + 0.04)
            wt = ov_y * ov_u
            ws = float(np.sum(wt * rows[:, 2]))
            v2b = float(np.sum(wt * rows[:, 4]) / ws) if ws > 1e-7 else None
            ev2b = float(np.clip(0.005 / math.sqrt(max(ws, 1e-4)), 0.004, 0.028)) if v2b is not None else None
            btag = f"u{b_i:02d}"
            out["v2_ut0"][sp][btag] = [v2b, ev2b]
            out["baryon_v2"][sp][btag] = float(FOPI_A[sp] * ws)
    return out


def assemble_fopi_6e_runs_and_targets() -> tuple[list, list]:
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    specs = build_18_sat_eos_specs()
    cache_fp = FOPI_04_15_DIR / "fopi_6energies_sat_mdi_cache.json"
    rows_fopi = []
    for rtag, dm in specs:
        th5 = [float(dm["K0_mev"]), float(dm["Q0_mev"]), float(dm["mstar_ratio"]),
               float(dm["L_mev"]), float(dm["Ksym_mev"])]
        edict = {str(el): extract_fopi_single_grid_energy(rtag, el, fopi_all[str(el)]) for el in ENERGIES_6}
        rows_fopi.append({"name": rtag, "theta5_eos": th5, "fopi": edict})
    json.dump(rows_fopi, open(cache_fp, "w", encoding="utf-8"))

    ref_r = next(r for r in rows_fopi if r["name"] == "chieft")
    targets_fopi = []
    for el in ENERGIES_6:
        ek = str(el)
        fe = fopi_all[ek]
        ref_e = ref_r["fopi"][ek]
        bv1_tot = max(sum(ref_e["baryon_v1"].values()), 1e-9)
        for sp in ("p", "d", "A3", "4He"):
            s_exp, e_exp = fit_fopi_exp_v1_slope(fe["v1_y0"][sp])
            om = 6.0 * (ref_e["baryon_v1"][sp] / bv1_tot)
            targets_fopi.append({
                "dataset": "fopi", "ek": ek, "elab": el, "obs_kind": "v1_slope",
                "sp": sp, "btag": "slope", "exp": s_exp, "err": e_exp,
                "sys": max(0.04 * abs(s_exp), 0.012), "omega": float(np.clip(om, 0.15, 4.0)),
            })
        bv2_tot = max(sum(sum(d.values()) for d in ref_e["baryon_v2"].values()), 1e-9)
        for sp in ("p", "d", "t"):
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00:
                    continue
                btag = f"u{b_i:02d}"
                b_sh = ref_e["baryon_v2"][sp].get(btag, 0.0)
                if b_sh <= 1e-6:
                    continue
                v_exp, e_exp = float(ep["v2"]), float(ep["err"])
                om = 10.0 * (b_sh / bv2_tot)
                targets_fopi.append({
                    "dataset": "fopi", "ek": ek, "elab": el, "obs_kind": "v2_ut0",
                    "sp": sp, "btag": btag, "ut0": ut_c, "exp": v_exp, "err": max(e_exp, 0.004),
                    "sys": max(0.05 * abs(v_exp), 0.0035), "omega": float(np.clip(om, 0.06, 2.5)),
                })
    return rows_fopi, targets_fopi


def run_fopi_mcmc(X5: np.ndarray, rows_f: list, targets: list, surr: tuple, seed_base: int, run_prior_flat: bool = False):
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = surr
    Y = np.full((len(rows_f), len(targets)), np.nan)
    E = np.full((len(rows_f), len(targets)), np.nan)
    for i, rf in enumerate(rows_f):
        for j, t in enumerate(targets):
            ef = rf["fopi"][t["ek"]]
            mv, me = (ef["v1_slope"][t["sp"]] if t["obs_kind"] == "v1_slope"
                      else ef["v2_ut0"][t["sp"]].get(t["btag"], [None, None]))
            if mv is not None and me is not None:
                Y[i, j], E[i, j] = mv, me

    bset = BatchedGPSet(
        [(j, UniversalKriging5DEos(X5, Y[:, j], E[:, j]))
         for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y[:, j])) >= 12],
        BOUNDS_DT_EOS, np.array([t["exp"] for t in targets]),
        np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets]),
        np.array([t["omega"] for t in targets]),
    )

    def lp_fn(th: np.ndarray, use_data: bool, use_pr: bool) -> np.ndarray:
        inb = np.all((th >= BOUNDS_DT_EOS[:, 0]) & (th <= BOUNDS_DT_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, s1 = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
        _, s2 = eval_esym_batch(tb[:, 2], tb[:, 3], tb[:, 4], ms_g, u_s, ek_s, dk_s)
        st = s1 & s2; ok = np.where(inb)[0][st]
        if len(ok) == 0:
            return out
        ts = tb[st]; ll = np.zeros(len(ts))
        if use_pr:
            ll -= 0.5 * np.sum(((ts - CHIEFT_PRIOR_MU[None, :]) / CHIEFT_PRIOR_SD[None, :]) ** 2, axis=1)
        if use_data:
            ll += bset.log_like(ts)
        out[ok] = ll
        return out

    ch_po, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, True), BOUNDS_DT_EOS, n_steps=2600, burn=900, seed=seed_base + 2)
    if not run_prior_flat:
        return None, None, ch_po
    ch_pr, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, False, True), BOUNDS_DT_EOS, n_steps=1600, burn=500, seed=seed_base)
    ch_fl, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, False), BOUNDS_DT_EOS, n_steps=2200, burn=750, seed=seed_base + 1)
    return ch_pr, ch_fl, ch_po


def plot_fopi_corner(ch_pr: np.ndarray, ch_fl: np.ndarray, ch_full: np.ndarray, ch_dt: np.ndarray,
                     ch_lo: np.ndarray, ch_hi: np.ndarray, st_full: dict, n_targ: int):
    labels = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0 / m_N$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]"]
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.0, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(5, 5, figsize=(14.0, 13.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.862, bottom=0.065, wspace=0.12, hspace=0.14)
    fig.suptitle(
        r"Pure FOPI Au+Au ($0.4{{--}}1.5\;A$GeV, $0.25<b_0<0.45$) 5D Bayesian Inference with Saturating $\Lambda(u)$ MDI ($\kappa=0.18,\;\beta_\Lambda=0.18$)"
        "\n"
        rf"{n_targ} Nucleon-Weighted Thermal Flow Targets Across 6 Beam Energies ($0.4,\;0.6,\;0.8,\;1.0,\;1.2,\;1.5\;A$GeV): Full vs. Clusters-Only",
        fontsize=10.8, fontweight="bold", y=0.974,
    )
    for i in range(5):
        lo_i, hi_i = BOUNDS_DT_EOS[i]
        for j in range(5):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            lo_j, hi_j = BOUNDS_DT_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 34)
                ax.hist(ch_pr[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls="--", color="#d97706")
                ax.hist(ch_fl[:, i], bins=bins, density=True, histtype="step", lw=1.5, ls=":", color="#2563eb")
                ax.hist(ch_lo[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls="-.", color="#059669")
                ax.hist(ch_hi[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls=(0, (3, 1, 1, 1)), color="#0284c7")
                ax.hist(ch_dt[:, i], bins=bins, density=True, histtype="step", lw=2.0, ls=(0, (5, 2)), color="#7c3aed")
                ax.hist(ch_full[:, i], bins=bins, density=True, color="#dc2626", alpha=0.33)
                ax.hist(ch_full[:, i], bins=bins, density=True, histtype="step", lw=2.35, color="#991b1b")
                s = st_full[PARAM_NAMES[i]]
                fmt = ".3f" if i == 2 else ".1f"
                ax.set_title(f"{labels[i].split('[')[0].strip()} = ${s['median']:{fmt}}^{{+{s['err_hi']:{fmt}}}}_{{-{s['err_lo']:{fmt}}}}$",
                             fontsize=8.8, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_full[:, j], ch_full[:, i], bins=24, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                hdt, x1, y1 = np.histogram2d(ch_dt[:, j], ch_dt[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hdt.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hdt.T,
                               levels=[0.24 * hdt.max()], colors=["#7c3aed"], linewidths=1.8, linestyles=["--"])
                ax.plot([st_full[PARAM_NAMES[j]]["median"]], [st_full[PARAM_NAMES[i]]["median"]],
                        marker="*", ms=9.5, color="#fbbf24", mec="#111827", zorder=6)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < 4: ax.set_xticklabels([])
            else: ax.set_xlabel(labels[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(labels[i])
            ax.grid(alpha=0.22)

    handles = [
        Line2D([0], [0], color="#d97706", ls="--", lw=1.7, label=r"N$^3$LO $\chi$EFT Prior + Stability"),
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.7, label=r"FOPI $0.4{{--}}1.5\;A$GeV Flat Likelihood"),
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=r"FOPI $0.4{{--}}1.5\;A$GeV Full ($p+\mathrm{Clusters}$)"),
        Line2D([0], [0], color="#7c3aed", ls="--", lw=1.9, label=r"FOPI $0.4{{--}}1.5\;A$GeV Clusters-Only ($d,t,^3$He,$^4$He)"),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.7, label=r"Low-Energy FOPI ($0.4{{--}}0.8\;A$GeV)"),
        Line2D([0], [0], color="#0284c7", ls=(0, (3, 1, 1, 1)), lw=1.7, label=r"High-Energy FOPI ($1.0{{--}}1.5\;A$GeV)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.926), ncol=3, fontsize=8.1, frameon=True)
    save_fig(fig, "fopi_04_15_sat_mdi_5d_corner_full.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_04_15_sat_mdi_5d_corner_full.png")


def plot_fopi_6e_eos_and_excitation(X5: np.ndarray, rows_f: list, surr: tuple,
                                    sub_full: np.ndarray, sub_dt: np.ndarray):
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = surr
    _, p_f, _ = eval_ext_eos_batch(sub_full[:, 0], sub_full[:, 1], sub_full[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_dt, _ = eval_ext_eos_batch(sub_dt[:, 0], sub_dt[:, 1], sub_dt[:, 2], ms_g, u_g, E_tab, D_tab)
    i2 = int(np.argmin(np.abs(u_g - 2.0)))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4))
    fig.subplots_adjust(left=0.068, right=0.982, top=0.880, bottom=0.070, wspace=0.20, hspace=0.28)
    fig.suptitle(
        r"Pure FOPI Au+Au ($0.4{{--}}1.5\;A$GeV, $0.25<b_0<0.45$) Bayesian EoS & Excitation Functions (Saturating $\Lambda(u)$ MDI)"
        "\n"
        rf"Inferred Dense-Matter Pressure $P(2n_0)={np.median(p_f[:, i2]):.1f}^{{+{np.percentile(p_f[:, i2],84)-np.median(p_f[:, i2]):.1f}}}_{{-{np.median(p_f[:, i2])-np.percentile(p_f[:, i2],16):.1f}}}$ MeV/fm$^3$ & 6-Energy Flow Excitation ($0.4{{--}}1.5\;A$GeV)",
        fontsize=10.8, fontweight="bold", y=0.972,
    )

    ax = axes[0, 0]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.25, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.22, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_dt[:, mu], 16, axis=0), np.percentile(p_dt[:, mu], 84, axis=0), color="#7c3aed", alpha=0.20,
                    label=rf"FOPI No-Protons ($P(2n_0)={np.median(p_dt[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 16, axis=0), np.percentile(p_f[:, mu], 84, axis=0), color="#dc2626", alpha=0.30,
                    label=rf"FOPI $0.4{{--}}1.5\;A$GeV Full ($P(2n_0)={np.median(p_f[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_f[:, mu], 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    u_fine = np.linspace(0.45, 3.00, 35)
    def es_eval(sub):
        e0 = np.interp(sub[:, 2], ms_g, dk_s[:, 0]); Lk = np.interp(sub[:, 2], ms_g, dk_s[:, 1]); Kk = np.interp(sub[:, 2], ms_g, dk_s[:, 2])
        s0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (sub[:, 3] - 59.80)
        r0 = np.maximum(0.5, s0 - e0); r1 = (sub[:, 3] - Lk) / 3.0; r2 = (sub[:, 4] - Kk) / 9.0
        s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
        idx = np.clip(np.searchsorted(ms_g, sub[:, 2]) - 1, 0, len(ms_g) - 2)
        w = ((sub[:, 2] - ms_g[idx]) / (ms_g[idx + 1] - ms_g[idx]))[:, None]
        ek6 = (1.0 - w) * ek_s[idx] + w * ek_s[idx + 1]
        ek_f = np.array([np.interp(u_fine, u_s, row, left=row[0] * 0.85) for row in ek6])
        uf = u_fine[None, :]
        return ek_f + s1[:, None] * uf + s32[:, None] * (uf ** 1.5) + s2[:, None] * (uf ** 2)

    es_f, es_dt = es_eval(sub_full), es_eval(sub_dt)
    ax.fill_between(u_fine, np.percentile(es_dt, 16, axis=0), np.percentile(es_dt, 84, axis=0), color="#7c3aed", alpha=0.20,
                    label=rf"FOPI No-Protons ($L={np.median(sub_dt[:, 3]):.1f}, K_{{\rm sym}}={np.median(sub_dt[:, 4]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_fine, np.percentile(es_f, 16, axis=0), np.percentile(es_f, 84, axis=0), color="#dc2626", alpha=0.30,
                    label=rf"FOPI $0.4{{--}}1.5\;A$GeV Full ($L={np.median(sub_full[:, 3]):.1f}, K_{{\rm sym}}={np.median(sub_full[:, 4]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_f, 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=7.8, loc="upper left"); ax.grid(alpha=0.25)

    eg = np.array([el / 1000.0 for el in ENERGIES_6])
    ax = axes[1, 0]
    for sp, lbl, col, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"),
                             ("A3", "$A=3$ ($t+^3$He)", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in ENERGIES_6:
            s_ex, e_ex = fit_fopi_exp_v1_slope(fopi_all[str(el)]["v1_y0"][sp])
            ex_v.append(s_ex); ex_e.append(e_ex)
            vals = [r["fopi"][str(el)]["v1_slope"][sp] for r in rows_f]
            gp = UniversalKriging5DEos(X5, np.array([v[0] for v in vals], dtype=float), np.array([v[1] for v in vals], dtype=float))
            mj, _ = gp.predict(sub_full); mdt, _ = gp.predict(sub_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        ax.errorbar(eg, ex_v, yerr=ex_e, fmt=mk, ms=5.8, color=col, mfc="white", mew=1.4, capsize=2.5, label=f"FOPI {lbl}")
        ax.fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        ax.plot(eg, md_l, color=col, ls="-", lw=2.25)
        ax.plot(eg, dt_l, color=col, ls="--", lw=1.6, alpha=0.88)
    ax.set_title(r"(c) FOPI Directed-Flow Slope $dv_1/dy_0|_{y_0=0}$ ($0.4{{--}}1.5\;A$GeV, $u_{t0}>0.4$)", fontweight="bold")
    ax.set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); ax.set_ylabel(r"Slope $dv_1 / dy_0|_{y_0=0}$")
    ax.set_xlim(0.33, 1.57); ax.set_xticks(eg); ax.legend(fontsize=7.8, ncol=2, loc="upper right"); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, lbl, col, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in ENERGIES_6:
            fe_v2 = fopi_all[str(el)]["v2_ut0_y0_lt_04"][sp]
            bins_use = [(b_i, ep) for b_i, ep in enumerate(fe_v2) if 0.45 <= float(ep["ut0"]) <= 0.86]
            w_ex = np.array([1.0 / max(float(ep["err"]), 0.004) ** 2 for _, ep in bins_use])
            ex_v.append(float(np.sum(w_ex * np.array([float(ep["v2"]) for _, ep in bins_use])) / np.sum(w_ex)))
            ex_e.append(float(1.0 / math.sqrt(np.sum(w_ex))))
            y_m, e_m = [], []
            for r in rows_f:
                ef = r["fopi"][str(el)]
                vs, ws = [], []
                for idx_b, (b_i, _) in enumerate(bins_use):
                    vv, _ = ef["v2_ut0"][sp].get(f"u{b_i:02d}", [None, None])
                    if vv is not None:
                        vs.append(vv); ws.append(float(w_ex[idx_b]))
                y_m.append(float(np.average(vs, weights=ws)) if ws else np.nan); e_m.append(0.0045)
            gp = UniversalKriging5DEos(X5, np.array(y_m, dtype=float), np.array(e_m, dtype=float))
            mj, _ = gp.predict(sub_full); mdt, _ = gp.predict(sub_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        ax.errorbar(eg, ex_v, yerr=np.maximum(ex_e, 0.003), fmt=mk, ms=5.8, color=col, mfc="white", mew=1.4, capsize=2.5, label=f"FOPI {lbl}")
        ax.fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        ax.plot(eg, md_l, color=col, ls="-", lw=2.25)
        ax.plot(eg, dt_l, color=col, ls="--", lw=1.6, alpha=0.88)
    ax.plot([], [], color="#1e293b", ls="-", lw=2.2, label="FOPI Full ($p$+clusters) + 68% CI")
    ax.plot([], [], color="#1e293b", ls="--", lw=1.6, label="FOPI No-Protons Median")
    ax.set_title(r"(d) FOPI Squeeze-Out $\langle v_2\rangle$ ($0.4{{--}}1.5\;A$GeV, $|y_0|<0.4,\;0.45\leq u_{t0}\leq 0.85$)", fontweight="bold")
    ax.set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); ax.set_ylabel(r"Elliptic Flow $\langle v_2\rangle$")
    ax.set_xlim(0.33, 1.57); ax.set_xticks(eg); ax.legend(fontsize=7.7, ncol=2, loc="upper right"); ax.grid(alpha=0.25)

    save_fig(fig, "fopi_04_15_sat_mdi_5d_eos_and_excitation.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved fopi_04_15_sat_mdi_5d_eos_and_excitation.png")


def plot_fopi_6e_flow_profiles(X5: np.ndarray, rows_f: list, sub_full: np.ndarray, sub_dt: np.ndarray):
    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"),
             ("A3", "$A=3$ ($t+^3$He)", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]

    # Figure 3: 2x3 Directed Flow v1(y_0) across 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 AGeV
    fig1, axes1 = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig1.subplots_adjust(left=0.062, right=0.985, top=0.805, bottom=0.072, wspace=0.17, hspace=0.25)
    fig1.suptitle(
        r"FOPI Au+Au Directed Flow $v_1(y_0)$ Across $0.4{{--}}1.5\;A$GeV ($0.25 < b_0 < 0.45,\;u_{t0}>0.40$)"
        "\n"
        r"Pure-FOPI 5D Bayesian Posterior with Saturating $\Lambda(u)$ MDI ($\kappa=0.18,\;\beta_\Lambda=0.18$, Single-Grid Sum, Det. Signed CF)",
        fontsize=10.8, fontweight="bold", y=0.972,
    )
    for idx_e, el in enumerate(ENERGIES_6):
        ax = axes1[idx_e // 3, idx_e % 3]
        ek = str(el); fe = fopi_all[ek]
        ax.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v1:
            ep = fe["v1_y0"][sp][::2]
            ax.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(float(p["err"]), 0.008) for p in ep],
                        fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.8, zorder=5)
            y_grid = np.array([pt[0] for pt in rows_f[0]["fopi"][ek]["v1_curve"][sp]], dtype=float)
            lo_c, md_c, hi_c, dt_c = [], [], [], []
            for k_y in range(len(y_grid)):
                yv = np.array([r["fopi"][ek]["v1_curve"][sp][k_y][1] for r in rows_f], dtype=float)
                gp = UniversalKriging5DEos(X5, yv, np.full(len(rows_f), 0.007))
                mj, _ = gp.predict(sub_full); mdt, _ = gp.predict(sub_dt)
                lo_c.append(float(np.percentile(mj, 16))); md_c.append(float(np.percentile(mj, 50)))
                hi_c.append(float(np.percentile(mj, 84))); dt_c.append(float(np.percentile(mdt, 50)))
            ax.fill_between(y_grid, lo_c, hi_c, color=col, alpha=0.20, zorder=2)
            ax.plot(y_grid, md_c, color=col, ls="-", lw=2.25, zorder=4)
            ax.plot(y_grid, dt_c, color=col, ls="--", lw=1.6, alpha=0.88, zorder=3)
        ax.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV ($0.25<b_0<0.45$)", fontweight="bold")
        ax.set_xlabel(r"Normalized Rapidity $y_0 = y_{\rm cm} / y_{\rm proj}$")
        if idx_e % 3 == 0:
            ax.set_ylabel(r"Directed Flow $v_1(y_0)$")
        ax.set_xlim(-1.08, 1.08); ax.set_ylim(-0.85, 0.85); ax.grid(alpha=0.22)

    h1 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.35, lw=2.0, ms=5.4, label=f"FOPI Data & GP {l}") for _, l, c, m in sp_v1]
    h2 = [
        Patch(facecolor="#dc2626", alpha=0.26, label="FOPI 0.4–1.5 AGeV Full ($p$+clusters) 68% CI + Median (solid)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label="FOPI 0.4–1.5 AGeV Clusters-Only Median (dashed)"),
        Patch(facecolor="#fef08a", edgecolor="#eab308", alpha=0.55, label=r"Thermal Fit Window $|y_0| < 0.50$"),
    ]
    fig1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=4, fontsize=8.5, frameon=True)
    fig1.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.50, 0.876), ncol=3, fontsize=8.1, frameon=True)
    save_fig(fig1, "fopi_04_15_sat_mdi_6energy_v1_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig1)
    print("Saved fopi_04_15_sat_mdi_6energy_v1_profiles.png")

    # Figure 4: 2x3 Midrapidity Elliptic Squeeze-Out v2(u_{t0}) across 0.4, 0.6, 0.8, 1.0, 1.2, 1.5 AGeV
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.6, 9.6))
    fig2.subplots_adjust(left=0.064, right=0.985, top=0.805, bottom=0.072, wspace=0.18, hspace=0.25)
    fig2.suptitle(
        r"FOPI Au+Au Midrapidity Elliptic Squeeze-Out $v_2(u_{t0})$ Across $0.4{{--}}1.5\;A$GeV ($0.25 < b_0 < 0.45,\;|y_0|<0.40$)"
        "\n"
        r"Pure-FOPI 5D Bayesian Posterior with Saturating $\Lambda(u)$ MDI ($\kappa=0.18,\;\beta_\Lambda=0.18$, Single-Grid Sum, Det. Signed CF)",
        fontsize=10.8, fontweight="bold", y=0.972,
    )
    for idx_e, el in enumerate(ENERGIES_6):
        ax = axes2[idx_e // 3, idx_e % 3]
        ek = str(el); fe = fopi_all[ek]
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v2:
            ux_l, ex_l, er_l, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], [], []
            for b_i, ep in enumerate(fe["v2_ut0_y0_lt_04"][sp]):
                ut_c = float(ep["ut0"])
                if ut_c < 0.24 or ut_c >= 1.00:
                    continue
                bt = f"u{b_i:02d}"
                vals = [r["fopi"][ek]["v2_ut0"][sp].get(bt, [None, None]) for r in rows_f]
                yv = np.array([v[0] if v[0] is not None else np.nan for v in vals], dtype=float)
                ev = np.array([v[1] if v[1] is not None else np.nan for v in vals], dtype=float)
                if np.count_nonzero(np.isfinite(yv)) < 12:
                    continue
                gp = UniversalKriging5DEos(X5, yv, ev)
                mj, _ = gp.predict(sub_full); mdt, _ = gp.predict(sub_dt)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50)))
                hi_l.append(float(np.percentile(mj, 84))); dt_l.append(float(np.percentile(mdt, 50)))
            ax.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=5.1, color=col, mfc="white", mew=1.35, capsize=1.9, zorder=5)
            ax.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22, zorder=2)
            ax.plot(ux_l, md_l, color=col, ls="-", lw=2.3, zorder=4)
            ax.plot(ux_l, dt_l, color=col, ls="--", lw=1.65, alpha=0.88, zorder=3)
        ax.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV ($0.25<b_0<0.45$)", fontweight="bold")
        ax.set_xlabel(r"Scaled Transverse Velocity $u_{t0} = (p_T/m)/u_{\rm proj}$")
        if idx_e % 3 == 0:
            ax.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$ ($|y_0|<0.4$)")
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.22, 0.035); ax.grid(alpha=0.22)

    hv2 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.35, lw=2.0, ms=5.4, label=f"FOPI Data & GP {l}") for _, l, c, m in sp_v2]
    fig2.legend(handles=hv2, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=3, fontsize=8.6, frameon=True)
    fig2.legend(handles=h2[:2], loc="upper center", bbox_to_anchor=(0.50, 0.876), ncol=2, fontsize=8.2, frameon=True)
    save_fig(fig2, "fopi_04_15_sat_mdi_6energy_v2_profiles.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig2)
    print("Saved fopi_04_15_sat_mdi_6energy_v2_profiles.png")


def main():
    surr = build_sat_mdi_wide_surrogates()
    rows_fopi, fopi_targets = assemble_fopi_6e_runs_and_targets()
    X5 = np.array([r["theta5_eos"] for r in rows_fopi], dtype=float)
    dt_targets = [t for t in fopi_targets if t["sp"] != "p"]
    lo_targets = [t for t in fopi_targets if t["elab"] <= 800]
    hi_targets = [t for t in fopi_targets if t["elab"] >= 1000]
    print(f"Pure FOPI 0.4-1.5 AGeV Thermal Flow Targets: Total={len(fopi_targets)}, "
          f"No-Protons={len(dt_targets)}, Low-E(0.4-0.8)={len(lo_targets)}, High-E(1.0-1.5)={len(hi_targets)}")

    ch_pr, ch_fl, ch_full = run_fopi_mcmc(X5, rows_fopi, fopi_targets, surr, 206100, run_prior_flat=True)
    _, _, ch_dt = run_fopi_mcmc(X5, rows_fopi, dt_targets, surr, 206200, run_prior_flat=False)
    _, _, ch_lo = run_fopi_mcmc(X5, rows_fopi, lo_targets, surr, 206300, run_prior_flat=False)
    _, _, ch_hi = run_fopi_mcmc(X5, rows_fopi, hi_targets, surr, 206400, run_prior_flat=False)

    np.save(FOPI_04_15_DIR / "mcmc5d_fopi_04_15_full.npy", ch_full)
    np.save(FOPI_04_15_DIR / "mcmc5d_fopi_04_15_no_protons.npy", ch_dt)
    summary = {
        "n_fopi_targets_full": len(fopi_targets),
        "n_fopi_targets_no_protons": len(dt_targets),
        "fopi_04_15_full": stat_dict(ch_full),
        "fopi_04_15_no_protons": stat_dict(ch_dt),
        "fopi_04_08_low_e": stat_dict(ch_lo),
        "fopi_10_15_high_e": stat_dict(ch_hi),
    }
    json.dump(summary, open(FOPI_04_15_DIR / "fopi_04_15_sat_mdi_summary.json", "w"), indent=2)
    for key in ("fopi_04_15_full", "fopi_04_15_no_protons", "fopi_04_08_low_e", "fopi_10_15_high_e"):
        print(f"=== {key} ===")
        for nm in PARAM_NAMES:
            s = summary[key][nm]
            print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    plot_fopi_corner(ch_pr, ch_fl, ch_full, ch_dt, ch_lo, ch_hi, summary["fopi_04_15_full"], len(fopi_targets))
    rng = np.random.default_rng(206501)
    sub_f = ch_full[rng.choice(len(ch_full), min(600, len(ch_full)), replace=False)]
    sub_dt = ch_dt[rng.choice(len(ch_dt), min(600, len(ch_dt)), replace=False)]
    plot_fopi_6e_eos_and_excitation(X5, rows_fopi, surr, sub_f, sub_dt)
    plot_fopi_6e_flow_profiles(X5, rows_fopi, sub_f, sub_dt)


if __name__ == "__main__":
    main()
