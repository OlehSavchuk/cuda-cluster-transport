#!/usr/bin/env python3
"""
5D Pure-EOS Nucleon-Number-Weighted (A_s * dN_s) Thermal-Window (u_{t0} < 1.0, |y_0| < 0.50)
Bayesian Inference with N3LO Chiral Effective Field Theory (chiEFT) Priors and Anisotropy Fixed ON:
  theta_5D = (K_0 [MeV], Q_0 [MeV], m*_0/m_N, L [MeV], K_sym [MeV])

Combines:
  - 15 new 500-event-per-centrality (2,000 events/EOS) 5D LHS GPU QMD + 4D Cooper-Frye runs
  - 25 cached Anisotropy-ON GPU QMD + 4D Cooper-Frye runs at their exact K_sym = 9 n_0^2 E_sym''(n_0)
Conditioned on 92 thermal nucleon-weighted HADES Au+Au 1.23 AGeV targets:
  - 20-30% Midrapidity v_2(p_T) (54 fine bins, |y_cm| < 0.05, u_{t0} < 1.0)
  - Centrality dependence (0-10%..30-40%) of dv_1/dy_0, v_2, and v_2'' = d^2 v_2 / dy_0^2.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import (
    CENT_TAGS, cmd_from_mstar_ratio, compute_legacy_ksym_mev, esym_kmp_mev,
    mstar_ratio_from_cmd, solve_extended_esym_3term, solve_symmetry_at_cmd,
)
from hades_thermal_ut0_utils import OUT_CENT_DIR, THERM_DIR
from hades_yield_weight_utils import YW_DIR, BatchedGPSet, load_fig9_midrap_v2_hep
from run_hades_5d_ksym_500ev_design import KSYM_DIR
from run_hades_bayesian_mcmc import DESIGN_DIR
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import build_fast_eos_surrogate, eval_ext_eos_batch, two_term_q0_mev
from run_hades_yield_weighted_bayesian import build_baryon_thermal_design_and_targets, extract_ctrp_baryon_thermal

BOUNDS_5D_EOS = np.array([
    [180.0, 385.0],   # K_0 [MeV]
    [-540.0, 260.0],  # Q_0 [MeV]
    [0.64,   0.89],   # m*_0 / m_N
    [38.0,   96.0],   # L [MeV]
    [-235.0,  55.0],  # K_sym [MeV]
])

# N3LO Chiral Effective Field Theory (Drischler et al.) Gaussian saturation priors (mean, sigma)
CHIEFT_PRIOR_MU = np.array([240.0, -350.0, 0.750, 59.8, -110.0])
CHIEFT_PRIOR_SD = np.array([20.0,   150.0, 0.060,  8.2,   70.0])
PARAM_NAMES = ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "Ksym_mev"]


class UniversalKriging5DEos:
    """Heteroscedastic Ordinary ARD Matern-5/2 GP over 5D pure-EOS space BOUNDS_5D_EOS (no spurious linear boundary drift)."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, y_err: np.ndarray):
        valid = np.isfinite(y) & np.isfinite(y_err) & (y_err < 0.35)
        if np.count_nonzero(valid) < 12:
            valid = np.isfinite(y) & np.isfinite(y_err)
        self.X = (X_raw[valid] - BOUNDS_5D_EOS[:, 0]) / (BOUNDS_5D_EOS[:, 1] - BOUNDS_5D_EOS[:, 0])
        self.y = y[valid]
        self.nug_mc = np.maximum(y_err[valid], 1.5e-3) ** 2
        H = np.column_stack([np.ones(len(self.X)), np.zeros_like(self.X)])
        m0 = float(np.average(self.y, weights=1.0 / np.maximum(self.nug_mc, 1.0e-5)))
        res0 = self.y - m0
        s0 = max(float(np.std(res0)), 2.0e-3)

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0]); ls = np.exp(hp[1:6]); sn2 = math.exp(2.0 * hp[6])
            K = self._kern(self.X, self.X, sf2, ls) + np.diag(self.nug_mc + sn2 + 1.0e-6 * sf2)
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1.0e9
            return 0.5 * (float(res0 @ np.linalg.solve(K, res0)) + logdet) + 0.06 * float(np.sum((hp[1:6] - 0.2) ** 2))

        opt = minimize(nll, [math.log(s0), 0.1, 0.2, 0.2, 0.4, 0.5, math.log(0.3 * s0)],
                       method="L-BFGS-B", bounds=[(-8, 2.5)] + [(-0.5, 1.8)] * 5 + [(-9.5, 0.0)])
        self.sf2 = math.exp(2.0 * opt.x[0]); self.ls = np.exp(opt.x[1:6]); self.sn2 = math.exp(2.0 * opt.x[6])
        self.H = H
        self.K = self._kern(self.X, self.X, self.sf2, self.ls) + np.diag(self.nug_mc + self.sn2 + 1.0e-6 * self.sf2)
        self.K_inv = np.linalg.inv(self.K)
        one = np.ones((len(self.X), 1))
        c00 = 1.0 / max(float((one.T @ self.K_inv @ one)[0, 0]), 1.0e-12)
        b0 = c00 * float((one.T @ (self.K_inv @ self.y))[0])
        self.C_beta = np.zeros((6, 6)); self.C_beta[0, 0] = c00
        self.beta = np.zeros(6); self.beta[0] = b0
        self.alpha = self.K_inv @ (self.y - b0)

    @staticmethod
    def _kern(A: np.ndarray, B: np.ndarray, sf2: float, ls: np.ndarray):
        diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1.0e-14)
        s5 = math.sqrt(5.0) * r
        return sf2 * (1.0 + s5 + (5.0 / 3.0) * (r * r)) * np.exp(-s5)

    def predict(self, X_raw_q: np.ndarray):
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS_5D_EOS[:, 0]) / (BOUNDS_5D_EOS[:, 1] - BOUNDS_5D_EOS[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Ks = self._kern(Xq, self.X, self.sf2, self.ls)
        mu = Hq @ self.beta + Ks @ self.alpha
        v_sk = np.maximum(0.0, self.sf2 + self.sn2 - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks))
        R = Hq - Ks @ (self.K_inv @ self.H)
        return mu, v_sk + np.maximum(0.0, np.einsum("ia,ab,ib->i", R, self.C_beta, R))


def build_fast_esym_surrogate():
    ms_grid = np.linspace(0.63, 0.90, 15)
    u_grid = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ek_tab = np.zeros((len(ms_grid), len(u_grid)))
    dk_tab = np.zeros((len(ms_grid), 3))  # e0, Lk, Kk at c_iso = 0
    h = 2.0e-3
    for i, ms in enumerate(ms_grid):
        cmd = cmd_from_mstar_ratio(float(ms))
        for j, u in enumerate(u_grid):
            ek_tab[i, j] = esym_kmp_mev(float(u), cmd, 0.0)
        e0, ep, em = esym_kmp_mev(1.0, cmd, 0.0), esym_kmp_mev(1.0 + h, cmd, 0.0), esym_kmp_mev(1.0 - h, cmd, 0.0)
        dk_tab[i] = [e0, 3.0 * (ep - em) / (2.0 * h), 9.0 * (ep - 2.0 * e0 + em) / (h * h)]
    return ms_grid, u_grid, ek_tab, dk_tab


def eval_esym_batch(ms: np.ndarray, L: np.ndarray, Ksym: np.ndarray, ms_g, u_g, ek_tab, dk_tab):
    e0 = np.interp(ms, ms_g, dk_tab[:, 0]); Lk = np.interp(ms, ms_g, dk_tab[:, 1]); Kk = np.interp(ms, ms_g, dk_tab[:, 2])
    s0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (L - 59.80)
    r0 = np.maximum(0.5, s0 - e0); r1 = (L - Lk) / 3.0; r2 = (Ksym - Kk) / 9.0
    s32 = 8.0 * (r1 - r0) - 4.0 * r2; s2 = 2.0 * r2 - 3.0 * (r1 - r0); s1 = r0 - s32 - s2
    idx = np.clip(np.searchsorted(ms_g, ms) - 1, 0, len(ms_g) - 2)
    w = ((ms - ms_g[idx]) / (ms_g[idx + 1] - ms_g[idx]))[:, None]
    ek = (1.0 - w) * ek_tab[idx] + w * ek_tab[idx + 1]
    u = u_g[None, :]
    es = ek + s1[:, None] * u + s32[:, None] * (u ** 1.5) + s2[:, None] * (u ** 2)
    stable = np.all((es >= 6.0) & (es <= 145.0), axis=1)
    return es, stable


def assemble_18_wigner100_5d_runs():
    ref, _, targets = build_baryon_thermal_design_and_targets()
    f9_hep = load_fig9_midrap_v2_hep()
    cache_fp = KSYM_DIR / "ksym5d_wigner100_cache.json"
    if cache_fp.exists():
        with open(cache_fp, "r", encoding="utf-8") as f:
            return ref, json.load(f), targets

    rows_5d = []
    # 1. Extract the 3 canonical anchor EOS (chieft, sm, hm) run on the 100^3 Wigner 500-ev/cent t_max=65.6 fm/c pipeline
    ms_102 = mstar_ratio_from_cmd(-0.102)
    anchors = [
        ("chieft", 240.0, -394.7, ms_102, 59.80, -51.3),
        ("sm",     215.0, -436.3, ms_102, 92.99, -17.7),
        ("hm",     380.0, +254.3, ms_102, 92.99, -17.7),
    ]
    for atag, k0, q0, ms, L_v, ksym_v in anchors:
        cdict = {ck: extract_ctrp_baryon_thermal(
            [KSYM_DIR / f"{atag}_{ck}_s0.aniso_on.ctrp", KSYM_DIR / f"{atag}_{ck}_s1.aniso_on.ctrp"], ck, f9_hep)
            for ck, _, _ in CENT_TAGS}
        rows_5d.append({
            "name": atag, "is_500ev": True,
            "theta5_eos": [float(k0), float(q0), float(ms), float(L_v), float(ksym_v)],
            "cent": cdict,
        })

    # 2. Extract the 15 space-filling 500-ev/cent 5D (K0, Q0, m*/m, L, K_sym) 100^3 Wigner GPU runs
    with open(KSYM_DIR / "ksym5d_design_metadata.json", "r", encoding="utf-8") as f:
        meta_ks = json.load(f)
    for dtag, dm in sorted(meta_ks.items()):
        cdict = {ck: extract_ctrp_baryon_thermal(
            [KSYM_DIR / f"{dtag}_{ck}_s0.aniso_on.ctrp", KSYM_DIR / f"{dtag}_{ck}_s1.aniso_on.ctrp"], ck, f9_hep)
            for ck, _, _ in CENT_TAGS}
        rows_5d.append({
            "name": dtag, "is_500ev": True,
            "theta5_eos": [float(dm["K0_mev"]), float(dm["Q0_mev"]), float(dm["mstar_ratio"]),
                           float(dm["L_mev"]), float(dm["Ksym_mev"])],
            "cent": cdict,
        })
    with open(cache_fp, "w", encoding="utf-8") as f:
        json.dump(rows_5d, f)
    return ref, rows_5d, targets


def run_mcmc_fast(log_prob_fn, n_walkers: int = 96, n_steps: int = 2400, burn: int = 800, seed: int = 202699):
    rng = np.random.default_rng(seed)
    ndim = len(BOUNDS_5D_EOS)
    pos = CHIEFT_PRIOR_MU + rng.normal(0.0, 0.45, size=(n_walkers, ndim)) * CHIEFT_PRIOR_SD
    pos = np.clip(pos, BOUNDS_5D_EOS[:, 0] + 1e-3, BOUNDS_5D_EOS[:, 1] - 1e-3)
    lp = log_prob_fn(pos)
    for _ in range(15):
        bad = lp < -1e8
        if not np.any(bad):
            break
        pos[bad] = BOUNDS_5D_EOS[:, 0] + (BOUNDS_5D_EOS[:, 1] - BOUNDS_5D_EOS[:, 0]) * rng.uniform(0.15, 0.85, size=(int(np.sum(bad)), ndim))
        lp[bad] = log_prob_fn(pos[bad])

    best_idx0 = int(np.argmax(lp))
    best_th, best_lp = pos[best_idx0].copy(), float(lp[best_idx0])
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
            pos[s_set[acc]] = prop[acc]; lp[s_set[acc]] = lp_p[acc]
            cur_max = int(np.argmax(lp))
            if float(lp[cur_max]) > best_lp:
                best_lp = float(lp[cur_max]); best_th = pos[cur_max].copy()
        if step >= burn and (step % 2 == 0):
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0), best_th, best_lp


def main():
    _, rows, targets = assemble_18_wigner100_5d_runs()
    print(f"Loaded {len(rows)} 100^3 Wigner Anisotropy-ON 5D GPU runs (500 ev/cent, t_max=68 fm/c) across {len(targets)} nucleon-weighted targets.")
    X5 = np.array([r["theta5_eos"] for r in rows])
    Y5 = np.full((len(rows), len(targets)), np.nan)
    E5 = np.full((len(rows), len(targets)), np.nan)
    for i, r in enumerate(rows):
        for j, t in enumerate(targets):
            cnode = r["cent"][t["ck"]][t["section"]][t["sp"]]
            mv, me = cnode[t["wtag"]] if t["obs"] == "pair" else (cnode[t["obs"]] if t["section"] == "th_int" else cnode[t["wtag"]][t["obs"]])
            if mv is not None and me is not None:
                Y5[i, j], E5[i, j] = mv, me

    exp_y = np.array([t["exp"] for t in targets])
    exp_v = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets])
    omega = np.array([t["omega"] for t in targets])
    bset = BatchedGPSet([(j, UniversalKriging5DEos(X5, Y5[:, j], E5[:, j])) for j in range(len(targets))
                         if np.count_nonzero(np.isfinite(Y5[:, j])) >= 12], BOUNDS_5D_EOS, exp_y, exp_v, omega)
    ms_g, u_g, E_tab, D_tab = build_fast_eos_surrogate()
    ms_s, u_s, ek_s, dk_s = build_fast_esym_surrogate()

    def lp_5d(th: np.ndarray, use_data: bool, use_chieft_prior: bool) -> np.ndarray:
        inb = np.all((th >= BOUNDS_5D_EOS[:, 0]) & (th <= BOUNDS_5D_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1.0e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, st_snm = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
        _, st_sym = eval_esym_batch(tb[:, 2], tb[:, 3], tb[:, 4], ms_s, u_s, ek_s, dk_s)
        stab = st_snm & st_sym
        ok = np.where(inb)[0][stab]
        if len(ok) == 0:
            return out
        ts = tb[stab]
        ll = np.zeros(len(ts))
        if use_chieft_prior:
            ll -= 0.5 * np.sum(((ts - CHIEFT_PRIOR_MU[None, :]) / CHIEFT_PRIOR_SD[None, :]) ** 2, axis=1)
        if use_data:
            ll += bset.log_like(ts)
        out[ok] = ll
        return out

    ch_prior, _, _ = run_mcmc_fast(lambda t: lp_5d(t, False, True),  n_steps=1800, burn=500, seed=202701)
    ch_flat, map_fl, _ = run_mcmc_fast(lambda t: lp_5d(t, True, False), n_steps=2400, burn=800, seed=202702)
    ch_post, map_po, lp_po = run_mcmc_fast(lambda t: lp_5d(t, True, True),  n_steps=2600, burn=900, seed=202703)

    np.save(KSYM_DIR / "mcmc5d_ksym_prior_only.npy", ch_prior)
    np.save(KSYM_DIR / "mcmc5d_ksym_flat_like.npy", ch_flat)
    np.save(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy", ch_post)

    def stat(arr):
        return {nm: {"median": float(np.percentile(arr[:, i], 50)),
                     "mean": float(np.mean(arr[:, i])),
                     "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
                     "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
                     "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))]}
                for i, nm in enumerate(PARAM_NAMES)}

    summary = {
        "n_runs": len(rows),
        "n_runs_500ev": int(sum(r["is_500ev"] for r in rows)),
        "n_targets": len(targets),
        "chieft_prior_spec": {"mean": CHIEFT_PRIOR_MU.tolist(), "sd": CHIEFT_PRIOR_SD.tolist()},
        "prior_only": {"stats": stat(ch_prior)},
        "flat_data_only": {"stats": stat(ch_flat), "map": map_fl.tolist()},
        "chieft_plus_hades_post": {"stats": stat(ch_post), "map": map_po.tolist(), "max_log_post": lp_po},
    }
    with open(KSYM_DIR / "ksym5d_bayesian_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for tag in ("prior_only", "flat_data_only", "chieft_plus_hades_post"):
        print(f"=== {tag} ===")
        for p, st in summary[tag]["stats"].items():
            print(f"  {p:12s}: {st['median']:8.3f} (+{st['err_hi']:.3f} / -{st['err_lo']:.3f})")
    print("MAP (chieft_plus_hades_post):", [round(x, 3) for x in map_po])


if __name__ == "__main__":
    main()
