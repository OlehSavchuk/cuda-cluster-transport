#!/usr/bin/env python3
"""
Joint Multi-Energy 5D Pure-EOS Bayesian Inference Combining HADES (1.23 AGeV, 0-40% Centralities)
and FOPI (1.0, 1.2, and 1.5 AGeV, Semi-Central 0.25 < b_0 < 0.45) with Deterministic Signed Cooper-Frye:
  - Extracts nucleon-weighted thermal flow targets at 1.0, 1.2, 1.5 AGeV:
      * dv1/dy0|_{y0=0} (|y_0| < 0.50, 0.40 <= u_{t0} < 1.15) for p, d, A=3 (t+3He), and 4He
      * v2(u_{t0}) (|y_0| < 0.40, 0.25 <= u_{t0} < 1.00) for p, d, and t
  - Runs 5D (K_0, Q_0, m*_0/m_N, L, K_sym) Bayesian MCMC across:
      1. Joint HADES + FOPI (1.0, 1.2, 1.23, 1.5 AGeV) — Full (p + d + t + 3He + 4He)
      2. Joint HADES + FOPI (1.0, 1.2, 1.23, 1.5 AGeV) — Clusters-Only (No Protons: d + t + 3He + 4He)
      3. FOPI-Only (1.0 + 1.2 + 1.5 AGeV) vs. HADES-Only (1.23 AGeV) consistency comparison
  - Generates:
      * joint_hades_fopi_5d_corner_full.png
      * joint_hades_fopi_5d_corner_no_protons.png
      * joint_hades_fopi_5d_eos_and_excitation.png
      * joint_hades_fopi_5d_flow_profiles_1000_1200_1500.png
"""
from __future__ import annotations

import json, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_joint_hades_fopi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import MN, mstar_ratio_from_cmd, save_fig
from hades_yield_weight_utils import BatchedGPSet, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d, build_18_deterministic_runs, fit_det_rapidity
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS, build_wide_surrogates, run_mcmc_bounds, stat_dict
from run_fopi_1000_1200_1500_5d_design import FOPI_5D_DIR, FOPI_ENERGY_SCHED
from run_hades_5d_ksym_500ev_design import KSYM_DIR
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import CHIEFT_PRIOR_MU, CHIEFT_PRIOR_SD, PARAM_NAMES, UniversalKriging5DEos, eval_esym_batch
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch
from run_hades_yield_weighted_bayesian import build_baryon_thermal_design_and_targets

m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS

FOPI_JSON = ROOT / "scripts" / "fopi_exp_auau_all.json"
FOPI_MASS = {"p": 0.938272, "d": 1.875613, "t": 2.808921, "3He": 2.808391, "A3": 2.808656, "4He": 3.727379}
FOPI_A = {"p": 1, "d": 2, "t": 3, "3He": 3, "A3": 3, "4He": 4}


def fopi_kinematics(elab_amev: float) -> tuple[float, float]:
    e_lab = MN + elab_amev * 1.0e-3
    p_lab = math.sqrt(max(0.0, e_lab * e_lab - MN * MN))
    y_proj = 0.25 * math.log((e_lab + p_lab) / (e_lab - p_lab))
    return y_proj, math.sinh(y_proj)


def fit_fopi_exp_v1_slope(pts: list[dict]) -> tuple[float, float]:
    sel = [p for p in pts if 0.02 < abs(float(p["y0"])) < 0.50]
    y0 = np.array([float(p["y0"]) for p in sel], dtype=float)
    v1 = np.array([float(p["v1"]) for p in sel], dtype=float)
    er = np.maximum(np.array([float(p["err"]) for p in sel], dtype=float), 0.006)
    X = np.column_stack([y0, y0 ** 3])
    W = np.diag(1.0 / (er ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ v1)
    return float(beta[0]), float(math.sqrt(max(cov[0, 0], 1e-6)))


def extract_fopi_run_energy(dtag: str, elab: int, fopi_e: dict) -> dict:
    jgs = [json.load(open(FOPI_5D_DIR / f"{dtag}_e{elab:04d}_c2_s{k}.integrate_ov1.json")) for k in (0, 1)]
    jg0 = jgs[0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]
    dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    y_proj, u_proj = fopi_kinematics(float(elab))
    dy0 = dy / y_proj

    sp_grids = {}
    for sname in ("p", "d", "t", "3He", "4He"):
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sname]:
                k = (int(iy), int(ip))
                prev = acc.get(k)
                if prev is None:
                    acc[k] = [w / len(jgs), wc1 / len(jgs), wc2 / len(jgs)]
                else:
                    prev[0] += w / len(jgs); prev[1] += wc1 / len(jgs); prev[2] += wc2 / len(jgs)
        sp_grids[sname] = acc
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


def assemble_fopi_18_runs_and_targets() -> tuple[list, list]:
    fopi_all = json.load(open(FOPI_JSON))["data"]
    cache_fp = FOPI_5D_DIR / "fopi_3energies_det_cf_cache.json"
    ms_102 = mstar_ratio_from_cmd(-0.102)
    run_specs = [
        ("chieft", [240.0, -394.7, ms_102, 59.80, -51.3]),
        ("sm",     [215.0, -436.3, ms_102, 92.99, -17.7]),
        ("hm",     [380.0, +254.3, ms_102, 92.99, -17.7]),
    ]
    meta_ks = json.load(open(KSYM_DIR / "ksym5d_design_metadata.json"))
    for dtag, dm in sorted(meta_ks.items()):
        run_specs.append((dtag, [float(dm["K0_mev"]), float(dm["Q0_mev"]), float(dm["mstar_ratio"]),
                                 float(dm["L_mev"]), float(dm["Ksym_mev"])]))

    if cache_fp.exists():
        rows_fopi = json.load(open(cache_fp))
    else:
        rows_fopi = []
        for rtag, th5 in run_specs:
            edict = {str(el): extract_fopi_run_energy(rtag, el, fopi_all[str(el)]) for el, _, _ in FOPI_ENERGY_SCHED}
            rows_fopi.append({"name": rtag, "theta5_eos": th5, "fopi": edict})
        json.dump(rows_fopi, open(cache_fp, "w"))

    ref_r = next(r for r in rows_fopi if r["name"] == "chieft")
    targets_fopi = []
    for el, _, _ in FOPI_ENERGY_SCHED:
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


def eval_target_matrix(rows_hades: list, rows_fopi: list, targets: list) -> tuple[np.ndarray, np.ndarray]:
    Y = np.full((len(rows_hades), len(targets)), np.nan)
    E = np.full((len(rows_hades), len(targets)), np.nan)
    for i in range(len(rows_hades)):
        rh, rf = rows_hades[i], rows_fopi[i]
        for j, t in enumerate(targets):
            if t.get("dataset") == "fopi":
                ef = rf["fopi"][t["ek"]]
                mv, me = (ef["v1_slope"][t["sp"]] if t["obs_kind"] == "v1_slope"
                          else ef["v2_ut0"][t["sp"]].get(t["btag"], [None, None]))
            else:
                cn = rh["cent"][t["ck"]][t["section"]][t["sp"]]
                mv, me = cn[t["wtag"]] if t["obs"] == "pair" else (
                    cn[t["obs"]] if t["section"] == "th_int" else cn[t["wtag"]][t["obs"]]
                )
            if mv is not None and me is not None:
                Y[i, j], E[i, j] = mv, me
    return Y, E


def run_multi_mcmc(X5: np.ndarray, rows_h: list, rows_f: list, targets: list, seed_base: int, run_prior_flat: bool = False):
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()
    Y, E = eval_target_matrix(rows_h, rows_f, targets)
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

    ch_po, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, True), BOUNDS_DT_EOS, n_steps=2500, burn=900, seed=seed_base + 2)
    if not run_prior_flat:
        return None, None, ch_po
    ch_pr, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, False, True), BOUNDS_DT_EOS, n_steps=1600, burn=500, seed=seed_base)
    ch_fl, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, False), BOUNDS_DT_EOS, n_steps=2200, burn=750, seed=seed_base + 1)
    return ch_pr, ch_fl, ch_po


def plot_joint_corner(ch_pr: np.ndarray, ch_fl: np.ndarray, ch_joint: np.ndarray,
                      ch_ref1: np.ndarray, ch_ref2: np.ndarray | None, st_joint: dict,
                      out_name: str, ttl: str, lbl_joint: str, lbl_ref1: str, lbl_ref2: str | None = None):
    labels = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0 / m_N$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]"]
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.1, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(5, 5, figsize=(13.9, 13.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.875, bottom=0.065, wspace=0.12, hspace=0.14)
    fig.suptitle(ttl, fontsize=11.0, fontweight="bold", y=0.974)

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
                ax.hist(ch_ref1[:, i], bins=bins, density=True, histtype="step", lw=1.9, ls="-.", color="#059669")
                if ch_ref2 is not None:
                    ax.hist(ch_ref2[:, i], bins=bins, density=True, histtype="step", lw=1.8, ls=(0, (4, 1.5)), color="#7c3aed")
                ax.hist(ch_joint[:, i], bins=bins, density=True, color="#dc2626", alpha=0.33)
                ax.hist(ch_joint[:, i], bins=bins, density=True, histtype="step", lw=2.35, color="#991b1b")
                s = st_joint[PARAM_NAMES[i]]
                fmt = ".3f" if i == 2 else ".1f"
                ax.set_title(f"{labels[i].split('[')[0].strip()} = ${s['median']:{fmt}}^{{+{s['err_hi']:{fmt}}}}_{{-{s['err_lo']:{fmt}}}}$",
                             fontsize=8.8, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_joint[:, j], ch_joint[:, i], bins=24, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                ax.contourf(0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), h2.T, levels=5, cmap="Reds", alpha=0.78)
                hr1, x1, y1 = np.histogram2d(ch_ref1[:, j], ch_ref1[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hr1.max() > 0:
                    ax.contour(0.5 * (x1[:-1] + x1[1:]), 0.5 * (y1[:-1] + y1[1:]), hr1.T,
                               levels=[0.24 * hr1.max()], colors=["#059669"], linewidths=1.6, linestyles=["-."])
                if ch_ref2 is not None:
                    hr2, x2, y2 = np.histogram2d(ch_ref2[:, j], ch_ref2[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                    if hr2.max() > 0:
                        ax.contour(0.5 * (x2[:-1] + x2[1:]), 0.5 * (y2[:-1] + y2[1:]), hr2.T,
                                   levels=[0.24 * hr2.max()], colors=["#7c3aed"], linewidths=1.5, linestyles=["--"])
                ax.plot([st_joint[PARAM_NAMES[j]]["median"]], [st_joint[PARAM_NAMES[i]]["median"]],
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
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.7, label="Joint Data Flat Likelihood"),
        Patch(facecolor="#dc2626", edgecolor="#991b1b", alpha=0.38, label=lbl_joint),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.9, label=lbl_ref1),
    ]
    if lbl_ref2 is not None:
        handles.append(Line2D([0], [0], color="#7c3aed", ls="--", lw=1.8, label=lbl_ref2))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.932), ncol=3, fontsize=8.2, frameon=True)
    save_fig(fig, out_name, [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print(f"Saved {out_name}")


def plot_joint_eos_and_excitation(X5: np.ndarray, rows_f: list, sub_j_pdt: np.ndarray, sub_j_dt: np.ndarray, sub_h_pdt: np.ndarray):
    fopi_all = json.load(open(FOPI_JSON))["data"]
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()
    _, p_j, _ = eval_ext_eos_batch(sub_j_pdt[:, 0], sub_j_pdt[:, 1], sub_j_pdt[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_dt, _ = eval_ext_eos_batch(sub_j_dt[:, 0], sub_j_dt[:, 1], sub_j_dt[:, 2], ms_g, u_g, E_tab, D_tab)
    _, p_h, _ = eval_ext_eos_batch(sub_h_pdt[:, 0], sub_h_pdt[:, 1], sub_h_pdt[:, 2], ms_g, u_g, E_tab, D_tab)
    i2 = int(np.argmin(np.abs(u_g - 2.0)))

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.0))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.072, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"Joint Multi-Energy Bayesian Inference (HADES $1.23\;A$GeV + FOPI $1.0, 1.2, 1.5\;A$GeV, Deterministic Signed CF)"
        "\n"
        rf"Dense-Matter EoS ($P(2n_0)={np.median(p_j[:, i2]):.1f}$ MeV/fm$^3$) & Semi-Central ($0.25<b_0<0.45$) FOPI Flow Excitation Functions",
        fontsize=10.9, fontweight="bold", y=0.972,
    )

    ax = axes[0, 0]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.25, label="Danielewicz Flow Band")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.22, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.plot(u_g[mu], np.percentile(p_h[:, mu], 50, axis=0), color="#059669", ls="-.", lw=2.0, label=rf"HADES-Only ($1.23\;A$GeV, $P(2n_0)={np.median(p_h[:, i2]):.1f}$)")
    ax.fill_between(u_g[mu], np.percentile(p_dt[:, mu], 16, axis=0), np.percentile(p_dt[:, mu], 84, axis=0), color="#7c3aed", alpha=0.20, label=rf"Joint No-Protons ($d+t+A3+^4$He, $P(2n_0)={np.median(p_dt[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_g[mu], np.percentile(p_j[:, mu], 16, axis=0), np.percentile(p_j[:, mu], 84, axis=0), color="#dc2626", alpha=0.30, label=rf"Joint HADES+FOPI Full ($P(2n_0)={np.median(p_j[:, i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_j[:, mu], 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.set_title(r"(a) Cold Symmetric Matter Pressure $P_{\rm SNM}(n_B/n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 58.0); ax.legend(fontsize=7.7, loc="upper left"); ax.grid(alpha=0.25)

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

    es_j, es_dt, es_h = es_eval(sub_j_pdt), es_eval(sub_j_dt), es_eval(sub_h_pdt)
    ax.plot(u_fine, np.percentile(es_h, 50, axis=0), color="#059669", ls="-.", lw=2.0, label=rf"HADES-Only ($L={np.median(sub_h_pdt[:, 3]):.1f}$ MeV)")
    ax.fill_between(u_fine, np.percentile(es_dt, 16, axis=0), np.percentile(es_dt, 84, axis=0), color="#7c3aed", alpha=0.20, label=rf"Joint No-Protons ($L={np.median(sub_j_dt[:, 3]):.1f}, K_{{\rm sym}}={np.median(sub_j_dt[:, 4]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.0)
    ax.fill_between(u_fine, np.percentile(es_j, 16, axis=0), np.percentile(es_j, 84, axis=0), color="#dc2626", alpha=0.30, label=rf"Joint HADES+FOPI ($L={np.median(sub_j_pdt[:, 3]):.1f}, K_{{\rm sym}}={np.median(sub_j_pdt[:, 4]):.0f}$)")
    ax.plot(u_fine, np.percentile(es_j, 50, axis=0), color="#dc2626", ls="-", lw=2.45)
    ax.errorbar([2.0], [51.0], yerr=[7.0], fmt="D", ms=6.5, color="#1e293b", capsize=3.5, label="ASY-EOS Heavy-Ion Flow ($2n_0$)")
    ax.set_title(r"(b) Inferred Symmetry Energy $E_{\rm sym}(n_B / n_0)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.45, 3.0); ax.set_ylim(10.0, 105.0); ax.legend(fontsize=7.7, loc="upper left"); ax.grid(alpha=0.25)

    # (c) FOPI 1.0, 1.2, 1.5 AGeV dv1/dy0 Excitation Function
    ax = axes[1, 0]
    eg = np.array([1.0, 1.2, 1.5])
    for sp, lbl, col, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"),
                             ("A3", "$A=3$ ($t+^3$He)", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in (1000, 1200, 1500):
            s_ex, e_ex = fit_fopi_exp_v1_slope(fopi_all[str(el)]["v1_y0"][sp])
            ex_v.append(s_ex); ex_e.append(e_ex)
            vals = [r["fopi"][str(el)]["v1_slope"][sp] for r in rows_f]
            gp = UniversalKriging5DEos(X5, np.array([v[0] for v in vals], dtype=float), np.array([v[1] for v in vals], dtype=float))
            mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        ax.errorbar(eg, ex_v, yerr=ex_e, fmt=mk, ms=6.2, color=col, mfc="white", mew=1.5, capsize=2.8, label=f"FOPI {lbl}")
        ax.fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        ax.plot(eg, md_l, color=col, ls="-", lw=2.3)
        ax.plot(eg, dt_l, color=col, ls="--", lw=1.65, alpha=0.88)
    ax.set_title(r"(c) FOPI Directed-Flow Slope $dv_1/dy_0|_{y_0=0}$ ($0.25<b_0<0.45,\;u_{t0}>0.4$)", fontweight="bold")
    ax.set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); ax.set_ylabel(r"Slope $dv_1 / dy_0|_{y_0=0}$")
    ax.set_xlim(0.93, 1.57); ax.set_xticks([1.0, 1.2, 1.5]); ax.legend(fontsize=7.8, ncol=2, loc="lower right"); ax.grid(alpha=0.25)

    # (d) FOPI 1.0, 1.2, 1.5 AGeV Midrapidity Thermal Squeeze-Out <v2> (0.45 <= u_{t0} <= 0.85)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for sp, lbl, col, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]:
        ex_v, ex_e, lo_l, md_l, hi_l, dt_l = [], [], [], [], [], []
        for el in (1000, 1200, 1500):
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
                    bt = f"u{b_i:02d}"
                    vv, _ = ef["v2_ut0"][sp].get(bt, [None, None])
                    if vv is not None:
                        vs.append(vv); ws.append(float(w_ex[idx_b]))
                y_m.append(float(np.average(vs, weights=ws)) if ws else np.nan)
                e_m.append(0.0045)
            gp = UniversalKriging5DEos(X5, np.array(y_m, dtype=float), np.array(e_m, dtype=float))
            mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
            lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50))); hi_l.append(float(np.percentile(mj, 84)))
            dt_l.append(float(np.percentile(mdt, 50)))
        ax.errorbar(eg, ex_v, yerr=np.maximum(ex_e, 0.003), fmt=mk, ms=6.2, color=col, mfc="white", mew=1.5, capsize=2.8, label=f"FOPI {lbl}")
        ax.fill_between(eg, lo_l, hi_l, color=col, alpha=0.22)
        ax.plot(eg, md_l, color=col, ls="-", lw=2.3)
        ax.plot(eg, dt_l, color=col, ls="--", lw=1.65, alpha=0.88)
    ax.plot([], [], color="#1e293b", ls="-", lw=2.2, label="Joint Full ($p$+clusters) + 68% CI")
    ax.plot([], [], color="#1e293b", ls="--", lw=1.65, label="Joint No-Protons Median")
    ax.set_title(r"(d) FOPI Thermal Squeeze-Out $\langle v_2\rangle$ ($|y_0|<0.4,\;0.45\leq u_{t0}\leq 0.85$)", fontweight="bold")
    ax.set_xlabel(r"Beam Kinetic Energy $E_{\rm lab}$ [$A$GeV]"); ax.set_ylabel(r"Elliptic Flow $\langle v_2\rangle$")
    ax.set_xlim(0.93, 1.57); ax.set_xticks([1.0, 1.2, 1.5]); ax.legend(fontsize=7.7, ncol=2, loc="lower left"); ax.grid(alpha=0.25)

    save_fig(fig, "joint_hades_fopi_5d_eos_and_excitation.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved joint_hades_fopi_5d_eos_and_excitation.png")


def plot_fopi_3energy_profiles(X5: np.ndarray, rows_f: list, sub_j_pdt: np.ndarray, sub_j_dt: np.ndarray):
    fopi_all = json.load(open(FOPI_JSON))["data"]
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.2))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.805, bottom=0.075, wspace=0.18, hspace=0.23)
    fig.suptitle(
        r"FOPI Semi-Central Au+Au ($0.25 < b_0 < 0.45$) at $1.0,\;1.2,\;\mathrm{and}\;1.5\;A$GeV vs. Joint HADES+FOPI 5D Bayesian Posterior"
        "\n"
        r"Deterministic Signed Cooper–Frye (`--cf-mode integrate`): Top $v_1(y_0)$ ($p, d, A=3, ^4\mathrm{He}$), Bottom $v_2(u_{t0})$ ($|y_0|<0.4,\;u_{t0}<1$)",
        fontsize=10.9, fontweight="bold", y=0.972,
    )

    sp_v1 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"),
             ("A3", "$A=3$ ($t+^3$He)", "#dc2626", "^"), ("4He", "$^4$He", "#7c3aed", "D")]
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#dc2626", "^")]

    for c_i, el in enumerate((1000, 1200, 1500)):
        ek = str(el)
        fe = fopi_all[ek]
        ax1, ax2 = axes[0, c_i], axes[1, c_i]
        ax1.axvspan(-0.50, 0.50, color="#fefce8", alpha=0.72, zorder=0)
        ax1.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax1.axvline(0.0, color="#94a3b8", lw=0.8, ls=":")
        for sp, _, col, mk in sp_v1:
            ep = fe["v1_y0"][sp][::2]
            ax1.errorbar([p["y0"] for p in ep], [p["v1"] for p in ep], yerr=[max(p["err"], 0.008) for p in ep],
                         fmt=mk, ms=4.8, color=col, mfc="white", mew=1.3, capsize=1.8, zorder=5)
            y_grid = np.array([pt[0] for pt in rows_f[0]["fopi"][ek]["v1_curve"][sp]], dtype=float)
            lo_c, md_c, hi_c, dt_c = [], [], [], []
            for k_y in range(len(y_grid)):
                yv = np.array([r["fopi"][ek]["v1_curve"][sp][k_y][1] for r in rows_f], dtype=float)
                ev = np.full(len(rows_f), 0.007)
                gp = UniversalKriging5DEos(X5, yv, ev)
                mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
                lo_c.append(float(np.percentile(mj, 16))); md_c.append(float(np.percentile(mj, 50)))
                hi_c.append(float(np.percentile(mj, 84))); dt_c.append(float(np.percentile(mdt, 50)))
            ax1.fill_between(y_grid, lo_c, hi_c, color=col, alpha=0.20, zorder=2)
            ax1.plot(y_grid, md_c, color=col, ls="-", lw=2.25, zorder=4)
            ax1.plot(y_grid, dt_c, color=col, ls="--", lw=1.6, alpha=0.88, zorder=3)
        ax1.set_title(rf"FOPI Au+Au ${el/1000.0:.1f}\;A$GeV ($0.25<b_0<0.45$)", fontweight="bold")
        ax1.set_xlabel(r"Normalized Rapidity $y_0 = y / y_{\rm proj}$")
        if c_i == 0:
            ax1.set_ylabel(r"Directed Flow $v_1(y_0)$ ($u_{t0}>0.4$)")
        ax1.set_xlim(-1.08, 1.08); ax1.set_ylim(-0.85, 0.85); ax1.grid(alpha=0.22)

        ax2.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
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
                mj, _ = gp.predict(sub_j_pdt); mdt, _ = gp.predict(sub_j_dt)
                ux_l.append(ut_c); ex_l.append(float(ep["v2"])); er_l.append(max(float(ep["err"]), 0.004))
                lo_l.append(float(np.percentile(mj, 16))); md_l.append(float(np.percentile(mj, 50)))
                hi_l.append(float(np.percentile(mj, 84))); dt_l.append(float(np.percentile(mdt, 50)))
            ax2.errorbar(ux_l, ex_l, yerr=er_l, fmt=mk, ms=5.2, color=col, mfc="white", mew=1.35, capsize=2.0, zorder=5)
            ax2.fill_between(ux_l, lo_l, hi_l, color=col, alpha=0.22, zorder=2)
            ax2.plot(ux_l, md_l, color=col, ls="-", lw=2.3, zorder=4)
            ax2.plot(ux_l, dt_l, color=col, ls="--", lw=1.65, alpha=0.88, zorder=3)
        ax2.set_xlabel(r"Scaled Transverse Velocity $u_{t0} = (p_T/m)/u_{\rm proj}$")
        if c_i == 0:
            ax2.set_ylabel(r"Elliptic Flow $v_2(u_{t0})$ ($|y_0|<0.4$)")
        ax2.set_xlim(0.22, 1.00); ax2.set_ylim(-0.22, 0.03); ax2.grid(alpha=0.22)

    h1 = [Line2D([0], [0], color=c, marker=m, mfc="white", mew=1.35, lw=2.0, ms=5.4, label=f"FOPI Data & GP {l}") for _, l, c, m in sp_v1]
    h2 = [
        Patch(facecolor="#dc2626", alpha=0.26, label="Joint HADES+FOPI Full ($p$+clusters) 68% CI + Median (solid)"),
        Line2D([0], [0], color="#1e293b", ls="--", lw=1.7, label="Joint HADES+FOPI No-Protons ($d+t+A3+^4$He) Median (dashed)"),
        Patch(facecolor="#fef08a", edgecolor="#eab308", alpha=0.55, label=r"Thermal Fit Window $|y_0| < 0.50$"),
    ]
    fig.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.50, 0.924), ncol=4, fontsize=8.5, frameon=True)
    fig.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.50, 0.878), ncol=3, fontsize=8.1, frameon=True)
    save_fig(fig, "joint_hades_fopi_5d_flow_profiles_1000_1200_1500.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved joint_hades_fopi_5d_flow_profiles_1000_1200_1500.png")


def main():
    _, _, hades_targets = build_baryon_thermal_design_and_targets()
    for t in hades_targets:
        t["dataset"] = "hades"
    rows_hades = build_18_deterministic_runs(load_fig9_midrap_v2_hep())
    rows_fopi, fopi_targets = assemble_fopi_18_runs_and_targets()
    joint_targets = hades_targets + fopi_targets

    X5 = np.array([r["theta5_eos"] for r in rows_hades])
    print(f"Loaded {len(hades_targets)} HADES (1.23 AGeV) + {len(fopi_targets)} FOPI (1.0, 1.2, 1.5 AGeV) = {len(joint_targets)} thermal targets")

    ch_pr, ch_fl_j, ch_po_j_pdt = run_multi_mcmc(X5, rows_hades, rows_fopi, joint_targets, 204100, run_prior_flat=True)
    _, ch_fl_jdt, ch_po_j_dt = run_multi_mcmc(X5, rows_hades, rows_fopi, [t for t in joint_targets if t["sp"] != "p"], 204200, run_prior_flat=True)
    _, _, ch_po_hades = run_multi_mcmc(X5, rows_hades, rows_fopi, hades_targets, 204300, run_prior_flat=False)
    _, _, ch_po_fopi = run_multi_mcmc(X5, rows_hades, rows_fopi, fopi_targets, 204400, run_prior_flat=False)

    np.save(FOPI_5D_DIR / "mcmc5d_joint_hades_fopi_pdt.npy", ch_po_j_pdt)
    np.save(FOPI_5D_DIR / "mcmc5d_joint_hades_fopi_dt.npy", ch_po_j_dt)
    np.save(FOPI_5D_DIR / "mcmc5d_fopi_only_pdt.npy", ch_po_fopi)

    summary = {
        "n_hades_targets": len(hades_targets),
        "n_fopi_targets": len(fopi_targets),
        "n_joint_targets": len(joint_targets),
        "joint_hades_fopi_full": stat_dict(ch_po_j_pdt),
        "joint_hades_fopi_no_protons": stat_dict(ch_po_j_dt),
        "hades_only_full": stat_dict(ch_po_hades),
        "fopi_only_full": stat_dict(ch_po_fopi),
    }
    json.dump(summary, open(FOPI_5D_DIR / "joint_hades_fopi_5d_summary.json", "w"), indent=2)
    for k in ("joint_hades_fopi_full", "joint_hades_fopi_no_protons", "hades_only_full", "fopi_only_full"):
        print(f"=== {k} ===")
        for nm in PARAM_NAMES:
            s = summary[k][nm]
            print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    plot_joint_corner(
        ch_pr, ch_fl_j, ch_po_j_pdt, ch_po_hades, ch_po_fopi, summary["joint_hades_fopi_full"],
        "joint_hades_fopi_5d_corner_full.png",
        "Joint Multi-Energy 5D Bayesian Inference: HADES ($1.23\\;A$GeV) + FOPI ($1.0, 1.2, 1.5\\;A$GeV) (Deterministic Signed CF)\n"
        f"{len(joint_targets)} Nucleon-Weighted Thermal Flow Targets ($p, d, t, ^3\\mathrm{{He}}, ^4\\mathrm{{He}}$ Across 4 Beam Energies)",
        r"Joint $\chi$EFT + HADES + FOPI ($1.0\text{–}1.5\;A$GeV)",
        r"HADES-Only ($1.23\;A$GeV, 0–40%)",
        r"FOPI-Only ($1.0, 1.2, 1.5\;A$GeV, $0.25<b_0<0.45$)",
    )
    plot_joint_corner(
        ch_pr, ch_fl_jdt, ch_po_j_dt, ch_po_j_pdt, None, summary["joint_hades_fopi_no_protons"],
        "joint_hades_fopi_5d_corner_no_protons.png",
        "Joint HADES ($1.23\\;A$GeV) + FOPI ($1.0, 1.2, 1.5\\;A$GeV) 5D Inference — IGNORING PROTONS (Clusters Only)\n"
        r"Conditioned Purely on Composite Clusters ($d, t, ^3\mathrm{He}, ^4\mathrm{He}$) vs. Full ($p+\mathrm{Clusters}$) Posterior",
        r"Joint HADES+FOPI Clusters-Only ($d, t, ^3$He, $^4$He)",
        r"Joint HADES+FOPI Full ($p + \mathrm{Clusters}$) Reference",
    )

    rng = np.random.default_rng(204501)
    sub_j_pdt = ch_po_j_pdt[rng.choice(len(ch_po_j_pdt), min(600, len(ch_po_j_pdt)), replace=False)]
    sub_j_dt = ch_po_j_dt[rng.choice(len(ch_po_j_dt), min(600, len(ch_po_j_dt)), replace=False)]
    sub_h = ch_po_hades[rng.choice(len(ch_po_hades), min(600, len(ch_po_hades)), replace=False)]
    plot_joint_eos_and_excitation(X5, rows_fopi, sub_j_pdt, sub_j_dt, sub_h)
    plot_fopi_3energy_profiles(X5, rows_fopi, sub_j_pdt, sub_j_dt)


if __name__ == "__main__":
    main()
