#!/usr/bin/env python3
"""
Checkpointed 18-Point 4D Isovector Maximin Latin-Hypercube GPU QMD Campaign
for SpiRIT Central (b < 3.0 fm, E_lab/A = 270 MeV, theta_CM < 90 deg)
132Sn + 124Sn and 108Sn + 112Sn Collisions.

4D Isovector Parameter Space:
  theta_iso = (E_sym,0 [MeV], L [MeV], K_sym [MeV], Delta m*_np / delta)
with the 6D Isoscalar EoS + Saturating Lorentzian MDI fixed to our Unweighted (omega_j = 1)
FOPI 8D Bayesian Posterior Median:
  K_0 = 212.11 MeV, Q_0 = -414.30 MeV, m*_0/m_N = 0.8527 (C_md = -97.50 MeV),
  Lambda_0 = 0.7543 GeV, kappa_md = 0.4677, beta_Lambda = -0.0035.

Includes:
  - 2 high-statistics 2,000-event anchor runs from smoke_test (soft_L45 & stiff_L115)
  - 16 Maximin space-filling 4D Latin-Hypercube runs at N_ev = 800 events/system
    (t_max = 60.0 fm/c, dt = 0.30 fm/c, substeps = 2) using Common Random Numbers (CRN)
    to suppress inter-point Monte Carlo variance.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hades_eos_utils import HBARC, MN, RHO0
from spirit_sn_sn_utils import (
    ISO_ANCHOR,
    build_asymmetric_snsn_ctrp,
    cmd_iso_mev_from_dmstar_over_delta,
    evaluate_spirit_system_ctrp,
)

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
EXP_JSON = ROOT / "scripts" / "spirit_exp_sn_sn_270.json"
OUT_DIR = ROOT / "output" / "spirit_4d_isovector_bayesian"
RUNS_DIR = OUT_DIR / "runs"
SMOKE_DIR = OUT_DIR / "smoke_test"

# 4D Isovector prior/emulator bounds:
#   [E_sym,0 (MeV), L (MeV), K_sym (MeV), Delta m*_np / delta]
BOUNDS_4D_ISO = np.array([
    [29.5,  37.0],   # E_sym(rho_0) [MeV] (covers chiEFT 31.7 +- 1.1 & Estee 32.5 - 38.1)
    [32.0, 130.0],   # L [MeV]            (covers FOPI 50.2, chiEFT 59.8 & Estee 42 - 117)
    [-250.0, +70.0], # K_sym [MeV]
    [-0.32, +0.23],  # Delta m*_np / delta = (m_n* - m_p*) / (m_N * delta) at rho_0
], dtype=np.float64)

PARAM_NAMES_4D = ["Esym0_mev", "L_mev", "Ksym_mev", "dmstar_over_delta"]
PARAM_LABELS_4D = [
    r"$E_{\mathrm{sym},0}$ [MeV]",
    r"$L$ [MeV]",
    r"$K_{\mathrm{sym}}$ [MeV]",
    r"$\Delta m^*_{np} / \delta$",
]


def eval_exact_qmd_esym_curve(theta4: np.ndarray, u_grid: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Replicate C++ `calibrate_qmd_extended_symmetry_eos` + `qmd_symmetry_energy_gev(u)`
    to verify S_pot(rho_0) > 0 (zero clamping) and E_sym(u) > 0 across [0.25, 2.80].
    """
    es0_mev, L_mev, Ksym_mev, dms = [float(x) for x in theta4]
    c_iso_gev = cmd_iso_mev_from_dmstar_over_delta(dms) * 1.0e-3
    c_md_gev = ISO_ANCHOR["C_md_mev"] * 1.0e-3
    lam0 = ISO_ANCHOR["Lambda0_gev"]
    kap = ISO_ANCHOR["kappa_md"]
    bet = ISO_ANCHOR["beta_Lambda"]

    r = (np.arange(16) + 0.5) / 16.0
    w = 3.0 * r * r / 16.0
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    q_f = (np.arange(32) + 0.5) / 32.0

    def pair_fmd_q(pF1: float, pF2: float, lam: float) -> float:
        p1, p2 = pF1 * r, pF2 * r
        e1, e2 = np.sqrt(MN ** 2 + p1 ** 2), np.sqrt(MN ** 2 + p2 ** 2)
        q2 = np.maximum(0.0, p1[:, None, None] ** 2 + p2[None, :, None] ** 2
                        - 2.0 * p1[:, None, None] * p2[None, :, None] * mu[None, None, :]
                        - (e1[:, None, None] - e2[None, :, None]) ** 2)
        return float(np.sum((w[:, None, None] * w[None, :, None] / 16.0) / (1.0 + q2 / (lam * lam))))

    def ekin_f(pF: float) -> float:
        q = q_f * pF
        return float(3.0 * np.sum(q * q * (np.sqrt(MN ** 2 + q * q) - MN) * (pF / 32.0)) / (pF ** 3))

    def esym_kmp_gev(u: float) -> float:
        d0 = 0.02
        psi = (1.0 + kap) / (1.0 + kap * u)
        chi = max(0.25, 1.0 + bet * (((u * u + 1.0e-3) ** (1.0 / 6.0)) - 1.00016659727))
        lam = lam0 * chi

        def ev(d: float) -> float:
            fn, fp = 0.5 * (1.0 + d), 0.5 * (1.0 - d)
            pFn = HBARC * ((3.0 * math.pi ** 2 * RHO0 * u * fn) ** (1.0 / 3.0))
            pFp = HBARC * ((3.0 * math.pi ** 2 * RHO0 * u * fp) ** (1.0 / 3.0))
            e = fn * ekin_f(pFn) + fp * ekin_f(pFp)
            fnn = pair_fmd_q(pFn, pFn, lam)
            fpp = pair_fmd_q(pFp, pFp, lam)
            fnp = pair_fmd_q(pFn, pFp, lam)
            e += 0.5 * u * psi * ((c_md_gev + c_iso_gev) * (fn * fn * fnn + fp * fp * fpp)
                                  + 2.0 * (c_md_gev - c_iso_gev) * fn * fp * fnp)
            return e

        return (ev(d0) - ev(0.0)) / (d0 * d0)

    h = 2.0e-3
    e0 = esym_kmp_gev(1.0)
    ep, em = esym_kmp_gev(1.0 + h), esym_kmp_gev(1.0 - h)
    Lk = 3.0 * (ep - em) / (2.0 * h)
    Kk = 9.0 * (ep - 2.0 * e0 + em) / (h * h)

    s_pot_raw = es0_mev * 1.0e-3 - e0
    r0 = max(1.0e-4, s_pot_raw)
    r1 = (L_mev * 1.0e-3 - Lk) / 3.0
    r2 = (Ksym_mev * 1.0e-3 - Kk) / 9.0
    s32 = 8.0 * (r1 - r0) - 4.0 * r2
    s2 = 2.0 * r2 - 3.0 * (r1 - r0)
    s1 = r0 - s32 - s2

    es_mev = np.array([
        1.0e3 * (esym_kmp_gev(float(u)) + float(u) * (s1 + s32 * math.sqrt(float(u)) + s2 * float(u)))
        for u in u_grid
    ], dtype=np.float64)
    return es_mev, float(s_pot_raw * 1.0e3)


def is_thermodynamically_valid_4d(theta4: np.ndarray) -> bool:
    u_chk = np.array([0.30, 0.60, 1.00, 1.40, 1.80, 2.20, 2.60])
    es_mev, s_pot_mev = eval_exact_qmd_esym_curve(theta4, u_chk)
    # Require positive S_pot(rho_0) >= 0.4 MeV (zero clamping) and E_sym(u) > 4.0 MeV up to 2.6 n_0
    return (s_pot_mev >= 0.40) and bool(np.all(es_mev > 4.0))


def build_or_load_18_spirit_design() -> list[dict]:
    meta_fp = OUT_DIR / "spirit_4d_design_18pts.json"
    if meta_fp.exists():
        return json.load(open(meta_fp, "r", encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Anchor points 0 & 1: already-completed 2,000-event smoke-test points
    anchors = [
        {"id": "d00_soft_L45",  "nev": 2000, "source": "smoke", "smoke_stem": "soft_L45",
         "theta4": [32.50,  45.00, -130.00, +0.050]},
        {"id": "d01_stiff_L115", "nev": 2000, "source": "smoke", "smoke_stem": "stiff_L115",
         "theta4": [34.50, 115.00,  -40.00, +0.050]},
    ]
    for a in anchors:
        a["C_md_iso_mev"] = round(cmd_iso_mev_from_dmstar_over_delta(a["theta4"][3]), 4)

    # Generate 16 Maximin 4D Latin-Hypercube points subject to thermodynamic & S_pot > 0 validity
    rng = np.random.default_rng(20261221)
    n_lhs = 16
    span = BOUNDS_4D_ISO[:, 1] - BOUNDS_4D_ISO[:, 0]
    anc_u = np.array([(np.asarray(a["theta4"]) - BOUNDS_4D_ISO[:, 0]) / span for a in anchors])

    best_pts = None
    best_min_d = -1.0
    for _ in range(4000):
        # Stratified Latin-Hypercube draw in [0, 1]^4
        u = np.zeros((n_lhs, 4), dtype=np.float64)
        for dim in range(4):
            perm = rng.permutation(n_lhs)
            u[:, dim] = (perm + rng.uniform(0.08, 0.92, size=n_lhs)) / n_lhs
        th_cand = BOUNDS_4D_ISO[:, 0][None, :] + u * span[None, :]
        # Repair any invalid row by resampling within its stratum or adjusting K_sym / E_sym0 slightly
        ok = True
        for i in range(n_lhs):
            if not is_thermodynamically_valid_4d(th_cand[i]):
                fixed = False
                for _tr in range(40):
                    t_try = th_cand[i].copy()
                    t_try[0] = rng.uniform(max(BOUNDS_4D_ISO[0, 0], 31.5), BOUNDS_4D_ISO[0, 1])
                    t_try[2] = rng.uniform(-190.0, +60.0)
                    t_try[3] = rng.uniform(BOUNDS_4D_ISO[3, 0], min(BOUNDS_4D_ISO[3, 1], 0.19))
                    if is_thermodynamically_valid_4d(t_try):
                        th_cand[i] = t_try
                        u[i] = (t_try - BOUNDS_4D_ISO[:, 0]) / span
                        fixed = True
                        break
                if not fixed:
                    ok = False
                    break
        if not ok:
            continue
        all_u = np.vstack([anc_u, u])
        diff = all_u[:, None, :] - all_u[None, :, :]
        dmat = np.sqrt(np.sum(diff * diff, axis=2)) + np.eye(len(all_u)) * 10.0
        min_d = float(np.min(dmat))
        if min_d > best_min_d:
            best_min_d = min_d
            best_pts = th_cand.copy()

    assert best_pts is not None, "Failed to build valid 4D LHS design"
    specs = list(anchors)
    for k in range(n_lhs):
        th = [round(float(v), 4) for v in best_pts[k]]
        specs.append({
            "id": f"d{k+2:02d}",
            "nev": 800,
            "source": "lhs",
            "theta4": th,
            "C_md_iso_mev": round(cmd_iso_mev_from_dmstar_over_delta(th[3]), 4),
        })

    meta_fp.write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return specs


def run_one_system_job(spec: dict, sys_tag: str, init_fp: Path, sr_edges: list, dr_edges: list) -> tuple[str, str, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pid = spec["id"]
    obs_fp = RUNS_DIR / f"{pid}_{sys_tag}_obs.json"
    if obs_fp.exists() and obs_fp.stat().st_size > 128:
        return pid, sys_tag, 0.0, True

    if spec.get("source") == "smoke":
        smoke_ctrp = SMOKE_DIR / f"{spec['smoke_stem']}_{sys_tag}_final.ctrp"
        if smoke_ctrp.exists():
            obs = evaluate_spirit_system_ctrp(smoke_ctrp, sr_edges, dr_edges)
            obs_fp.write_text(json.dumps(obs, indent=2), encoding="utf-8")
            return pid, sys_tag, 0.0, True

    nev = int(spec["nev"])
    esym, L, ksym, _ = spec["theta4"]
    c_iso = float(spec["C_md_iso_mev"])
    out_ctrp = RUNS_DIR / f"{pid}_{sys_tag}_final.ctrp"
    tmp_ctrp = RUNS_DIR / f"{pid}_{sys_tag}_tmp.ctrp"

    cmd = [
        str(BIN_FP32), "--mode", "qmd",
        "--init-particles", str(init_fp),
        "--nevents", str(nev),
        "--elab-amev", "270.0",
        "--qmd-L", "0.7225",
        "--box", "80.0", "--grid", "32",
        "--steps", "200", "--dt", "0.30", "--substeps", "2",
        "--eos", "chieft",
        "--k0-mev", f"{ISO_ANCHOR['K0_mev']:.4f}",
        "--q0-mev", f"{ISO_ANCHOR['Q0_mev']:.4f}",
        "--cmd-mev", f"{ISO_ANCHOR['C_md_mev']:.4f}",
        "--lam-md-gev", f"{ISO_ANCHOR['Lambda0_gev']:.5f}",
        "--md-sat-kappa", f"{ISO_ANCHOR['kappa_md']:.5f}",
        "--md-lam-beta", f"{ISO_ANCHOR['beta_Lambda']:.5f}",
        "--esym-mev", f"{esym:.4f}",
        "--lsym-mev", f"{L:.4f}",
        "--ksym-mev", f"{ksym:.4f}",
        "--md-iso-mev", f"{c_iso:.4f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", "1.40",
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "none", "--decay-final", "on",
        "--seed", "424242" if sys_tag == "Sn132_Sn124" else "535353",
        "--out-particles", str(tmp_ctrp),
    ]
    t0 = time.time()
    cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt_s = time.time() - t0
    tmp_ctrp.replace(out_ctrp)
    (RUNS_DIR / f"{pid}_{sys_tag}.log").write_text(cp.stdout, encoding="utf-8")

    obs = evaluate_spirit_system_ctrp(out_ctrp, sr_edges, dr_edges)
    obs_fp.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return pid, sys_tag, dt_s, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="Concurrent GPU QMD jobs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    exp = json.load(open(EXP_JSON, "r", encoding="utf-8"))
    sr_edges = exp["estee_prl2021_fig2_sr_pt"]["pt_bin_edges_mev"]
    dr_edges = exp["estee_prl2021_fig4_dr_pt"]["pt_bin_edges_mev"]

    specs = build_or_load_18_spirit_design()
    print(f"=== 18-Point 4D Isovector Design for SpiRIT Sn+Sn (270 A MeV, b < 3.0 fm) ===", flush=True)
    for s in specs:
        es_u, spot = eval_exact_qmd_esym_curve(np.asarray(s["theta4"]), np.array([1.0, 1.5, 2.0]))
        print(f"  {s['id']:14s} | nev={s['nev']:4d} | Esym0={s['theta4'][0]:5.2f}, L={s['theta4'][1]:6.2f}, "
              f"Ksym={s['theta4'][2]:+7.2f}, dm*/d={s['theta4'][3]:+6.3f} (C_iso={s['C_md_iso_mev']:+7.2f} MeV) "
              f"| Esym(1.5,2.0n0)=({es_u[1]:5.2f},{es_u[2]:5.2f}) S_pot={spot:5.2f}", flush=True)

    if args.dry_run:
        return

    init_hi_800 = OUT_DIR / "init_Sn132_Sn124_nev800.ctrp"
    init_lo_800 = OUT_DIR / "init_Sn108_Sn112_nev800.ctrp"
    if not init_hi_800.exists():
        build_asymmetric_snsn_ctrp(init_hi_800, 132, 50, 124, 50, 800, b_max_fm=3.0, elab_amev=270.0, seed=31415)
    if not init_lo_800.exists():
        build_asymmetric_snsn_ctrp(init_lo_800, 108, 50, 112, 50, 800, b_max_fm=3.0, elab_amev=270.0, seed=27182)

    jobs = []
    for s in specs:
        jobs.append((s, "Sn132_Sn124", init_hi_800))
        jobs.append((s, "Sn108_Sn112", init_lo_800))

    t_all = time.time()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one_system_job, s, st, ifp, sr_edges, dr_edges): (s["id"], st) for s, st, ifp in jobs}
        for fut in as_completed(futs):
            pid, st, dt_s, cached = fut.result()
            done_cnt += 1
            obs = json.load(open(RUNS_DIR / f"{pid}_{st}_obs.json"))
            tag_c = "cached" if cached else f"{dt_s:.1f}s"
            print(f"[{done_cnt:2d}/{len(jobs)}] {pid:14s} | {st:11s} ({tag_c:7s}) | "
                  f"Y-={obs['Y_pim']:.4f}, Y+={obs['Y_pip']:.4f}, SR={obs['SR_tot']:.3f} +- {obs['SR_tot_err']:.3f}",
                  flush=True)

    print(f"Completed all {len(jobs)} SpiRIT 4D QMD jobs in {(time.time()-t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
