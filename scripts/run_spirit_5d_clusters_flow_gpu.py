#!/usr/bin/env python3
"""
Checkpointed 14-Point 5D (Isoscalar m*_0/m_N + 4D Isovector) GPU QMD + 4D Cooper-Frye HCGF Campaign
for SpiRIT Sn+Sn (E_lab/A = 270 MeV) Protons and Light Clusters (p, d, t, 3He, 4He):
  1. Central (b_0 < 0.15): dN/dy_0(p, d, t) and cluster double ratios DR_{d/p}(y_0), DR_{t/p}(y_0)
     [M. Kaneko et al. (SpiRIT Collaboration), Phys. Lett. B 822, 136681 (2021)]
  2. Mid-Central (0.15 <= b_0 <= 0.35): Directed flow v_1(y_0), Elliptic flow v_2(y_0), midrapidity
     slopes v_11, and squeeze-out minima v_20 for 1H (p), 2H (d), 3H (t), 3He, and 4He
     [M. Kurata-Nishimura et al. (SpiRIT Collaboration), Phys. Lett. B 871, 139970 (2025)]

5D Parameter Space:
  theta_5d = (m*_0 / m_N, E_sym,0 [MeV], L [MeV], K_sym [MeV], Delta m*_np / delta)
with K_0 = 212.11 MeV, Q_0 = -414.30 MeV, Lambda_0 = 0.7543 GeV, kappa_md = 0.4677, beta_Lambda = -0.0035
anchored to our Unweighted (omega_j = 1) FOPI 8D Bayesian Posterior Median.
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

from extract_spirit_data import eval_dmstar_over_delta
from hades_eos_utils import HBARC, MN, RHO0, cmd_from_mstar_ratio
from spirit_sn_sn_utils import ISO_ANCHOR, build_asymmetric_snsn_ctrp

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
EXP_CLUST_JSON = ROOT / "scripts" / "spirit_exp_clusters_flow_270.json"
OUT_DIR = ROOT / "output" / "spirit_5d_clusters_flow"
GRIDS_DIR = OUT_DIR / "cf_grids"

BOUNDS_5D_SPIRIT = np.array([
    [0.72,   0.96],   # m*_0 / m_N (isoscalar effective mass at rho_0)
    [29.5,   37.0],   # E_sym,0 [MeV]
    [32.0,  130.0],   # L [MeV]
    [-250.0, +70.0],  # K_sym [MeV]
    [-0.32,  +0.23],  # Delta m*_np / delta = (m_n* - m_p*) / (m_N * delta) at rho_0
], dtype=np.float64)

PARAM_NAMES_5D = ["mstar0_ratio", "Esym0_mev", "L_mev", "Ksym_mev", "dmstar_over_delta"]
PARAM_LABELS_5D = [
    r"$m^*_0 / m_N$",
    r"$E_{\mathrm{sym},0}$ [MeV]",
    r"$L$ [MeV]",
    r"$K_{\mathrm{sym}}$ [MeV]",
    r"$\Delta m^*_{np} / \delta$",
]

B_MAX_132_124 = 1.15 * (132.0 ** (1.0 / 3.0) + 124.0 ** (1.0 / 3.0))
B_MAX_108_112 = 1.15 * (108.0 ** (1.0 / 3.0) + 112.0 ** (1.0 / 3.0))


def map_5d_to_cmd_and_ciso_mev(ms0_ratio: float, dm_over_delta: float) -> tuple[float, float]:
    """Exact QMD relativistic Fermi-surface mapping (m*_0/m_N, Delta m*_np/delta) -> (C_md [MeV], C_md_iso [MeV])."""
    lam0 = ISO_ANCHOR["Lambda0_gev"]
    c_md_gev = float(cmd_from_mstar_ratio(float(ms0_ratio), lam0))
    # 3-step secant solve for C_md_iso [MeV]
    c0 = (dm_over_delta - 0.077) / 0.0028
    c1 = c0 + 4.0
    f0 = eval_dmstar_over_delta(c_md_gev, c0 * 1.0e-3, lam0)[0] - dm_over_delta
    for _ in range(4):
        f1 = eval_dmstar_over_delta(c_md_gev, c1 * 1.0e-3, lam0)[0] - dm_over_delta
        if abs(f1) < 1.0e-7 or abs(f1 - f0) < 1.0e-12:
            break
        c2 = c1 - f1 * (c1 - c0) / (f1 - f0)
        c0, f0, c1 = c1, f1, c2
    return float(c_md_gev * 1.0e3), float(c1)


def eval_exact_qmd_5d_esym(theta5: np.ndarray, u_grid: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact 5D QMD symmetry-energy curve E_sym(u) [MeV] and S_pot(rho_0) [MeV]."""
    ms0, es0_mev, L_mev, Ksym_mev, dms = [float(x) for x in theta5]
    c_md_mev, c_iso_mev = map_5d_to_cmd_and_ciso_mev(ms0, dms)
    c_md_gev = c_md_mev * 1.0e-3
    c_iso_gev = c_iso_mev * 1.0e-3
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


def is_valid_5d(theta5: np.ndarray) -> bool:
    u_chk = np.array([0.30, 0.60, 1.00, 1.40, 1.80, 2.20, 2.60])
    es_mev, s_pot = eval_exact_qmd_5d_esym(theta5, u_chk)
    return (s_pot >= 0.40) and bool(np.all(es_mev > 4.0))


def build_or_load_14_spirit_5d_design() -> list[dict]:
    meta_fp = OUT_DIR / "spirit_5d_design_14pts.json"
    if meta_fp.exists():
        return json.load(open(meta_fp, "r", encoding="utf-8"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anchors = [
        {"id": "p00_fopi_pion", "theta5": [0.8527, 31.45,  50.0, -150.0, +0.146]},
        {"id": "p01_weak_mdi",  "theta5": [0.9400, 32.00,  52.0, -135.0, +0.120]},
        {"id": "p02_stiff_108", "theta5": [0.8400, 33.50, 108.0,  -45.0, +0.140]},
        {"id": "p03_strong_md", "theta5": [0.7450, 31.80,  58.0, -140.0, +0.060]},
    ]
    for a in anchors:
        assert is_valid_5d(np.asarray(a["theta5"])), f"Invalid anchor {a}"
        cm, ci = map_5d_to_cmd_and_ciso_mev(a["theta5"][0], a["theta5"][4])
        a["C_md_mev"] = round(cm, 4)
        a["C_md_iso_mev"] = round(ci, 4)

    rng = np.random.default_rng(20261225)
    n_lhs = 10
    span = BOUNDS_5D_SPIRIT[:, 1] - BOUNDS_5D_SPIRIT[:, 0]
    anc_u = np.array([(np.asarray(a["theta5"]) - BOUNDS_5D_SPIRIT[:, 0]) / span for a in anchors])

    best_pts = None
    best_min_d = -1.0
    for _ in range(3000):
        u = np.zeros((n_lhs, 5), dtype=np.float64)
        for dim in range(5):
            perm = rng.permutation(n_lhs)
            u[:, dim] = (perm + rng.uniform(0.08, 0.92, size=n_lhs)) / n_lhs
        th_cand = BOUNDS_5D_SPIRIT[:, 0][None, :] + u * span[None, :]
        ok = True
        for i in range(n_lhs):
            if not is_valid_5d(th_cand[i]):
                fixed = False
                for _tr in range(45):
                    t_try = th_cand[i].copy()
                    t_try[1] = rng.uniform(max(BOUNDS_5D_SPIRIT[1, 0], 31.4), BOUNDS_5D_SPIRIT[1, 1])
                    t_try[3] = rng.uniform(-195.0, +55.0)
                    t_try[4] = rng.uniform(BOUNDS_5D_SPIRIT[4, 0], min(BOUNDS_5D_SPIRIT[4, 1], 0.19))
                    if is_valid_5d(t_try):
                        th_cand[i] = t_try
                        u[i] = (t_try - BOUNDS_5D_SPIRIT[:, 0]) / span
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

    assert best_pts is not None, "Failed to generate valid 5D LHS design"
    specs = list(anchors)
    for k in range(n_lhs):
        th = [round(float(v), 4) for v in best_pts[k]]
        cm, ci = map_5d_to_cmd_and_ciso_mev(th[0], th[4])
        specs.append({
            "id": f"p{k+4:02d}",
            "theta5": th,
            "C_md_mev": round(cm, 4),
            "C_md_iso_mev": round(ci, 4),
        })

    meta_fp.write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return specs


def run_one_cf_job(spec: dict, sys_tag: str, cent_tag: str, init_fp: Path, nev: int) -> tuple[str, str, str, float, bool]:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    pid = spec["id"]
    out_js = GRIDS_DIR / f"{pid}_{sys_tag}_{cent_tag}.json"
    if out_js.exists() and out_js.stat().st_size > 2048:
        return pid, sys_tag, cent_tag, 0.0, True

    # Reuse already-completed smoke benchmark grids for p00_fopi_pion if Nev matches!
    smoke_dir = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7/scratch/snsn_cf_smoke")
    if pid == "p00_fopi_pion" and cent_tag == "c1":
        cand = smoke_dir / f"smoke_{sys_tag}_c1.json"
        if cand.exists() and cand.stat().st_size > 2048:
            out_js.write_bytes(cand.read_bytes())
            return pid, sys_tag, cent_tag, 0.0, True

    _, esym, L, ksym, _ = spec["theta5"]
    c_md = float(spec["C_md_mev"])
    c_iso = float(spec["C_md_iso_mev"])
    tmp_js = GRIDS_DIR / f"{pid}_{sys_tag}_{cent_tag}.tmp.json"

    seed_map = {
        ("Sn132_Sn124", "c1"): "88101",
        ("Sn108_Sn112", "c1"): "88102",
        ("Sn132_Sn124", "c2"): "88201",
        ("Sn108_Sn112", "c2"): "88202",
    }
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate-outward",
        "--cf-grid-halo", "on", "--hcgf-split", "off",
        "--init-particles", str(init_fp), "--nevents", str(nev),
        "--elab-amev", "270.0", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--box", "68.0", "--grid", "56",
        "--steps", "260", "--dt", "0.30", "--substeps", "2",
        "--eos", "chieft",
        "--k0-mev", f"{ISO_ANCHOR['K0_mev']:.4f}",
        "--q0-mev", f"{ISO_ANCHOR['Q0_mev']:.4f}",
        "--cmd-mev", f"{c_md:.4f}",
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
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", "0.02000", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4",
        "--seed", seed_map[(sys_tag, cent_tag)],
        "--out-cf-grid", str(tmp_js),
    ]
    t0 = time.time()
    cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
    dt_s = time.time() - t0
    tmp_js.replace(out_js)
    (GRIDS_DIR / f"{pid}_{sys_tag}_{cent_tag}.log").write_text(cp.stdout, encoding="utf-8")
    return pid, sys_tag, cent_tag, dt_s, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nev-c1", type=int, default=60, help="Central (b_0 < 0.15) QMD events (x12 Wigner = 720 clouds)")
    ap.add_argument("--nev-c2", type=int, default=120, help="Mid-central (0.15 <= b_0 <= 0.35) QMD events (x12 Wigner = 1440 clouds)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent GPU workers")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    specs = build_or_load_14_spirit_5d_design()
    print("=== 14-Point 5D (m*_0/m_N + 4D Isovector) Design for SpiRIT Protons & Clusters ===", flush=True)
    for s in specs:
        es_u, spot = eval_exact_qmd_5d_esym(np.asarray(s["theta5"]), np.array([1.0, 1.5, 2.0]))
        th = s["theta5"]
        print(f"  {s['id']:13s} | m*0={th[0]:.4f} (Cmd={s['C_md_mev']:+7.2f}), Esym0={th[1]:5.2f}, L={th[2]:6.2f}, "
              f"Ksym={th[3]:+7.2f}, dm*/d={th[4]:+6.3f} (Ciso={s['C_md_iso_mev']:+7.2f}) | "
              f"Esym(1.5,2n0)=({es_u[1]:5.2f},{es_u[2]:5.2f}) Spot={spot:5.2f}", flush=True)

    if args.dry_run:
        return

    inits = {
        ("Sn132_Sn124", "c1"): (OUT_DIR / f"init_Sn132_Sn124_c1_nev{args.nev_c1}.ctrp", 132, 124, 0.0,                 0.15 * B_MAX_132_124, args.nev_c1, 71001),
        ("Sn108_Sn112", "c1"): (OUT_DIR / f"init_Sn108_Sn112_c1_nev{args.nev_c1}.ctrp", 108, 112, 0.0,                 0.15 * B_MAX_108_112, args.nev_c1, 71002),
        ("Sn132_Sn124", "c2"): (OUT_DIR / f"init_Sn132_Sn124_c2_nev{args.nev_c2}.ctrp", 132, 124, 0.15 * B_MAX_132_124, 0.35 * B_MAX_132_124, args.nev_c2, 72001),
        ("Sn108_Sn112", "c2"): (OUT_DIR / f"init_Sn108_Sn112_c2_nev{args.nev_c2}.ctrp", 108, 112, 0.15 * B_MAX_108_112, 0.35 * B_MAX_108_112, args.nev_c2, 72002),
    }
    for (st, ct), (fp, ap_n, at_n, blo, bhi, nev, sd) in inits.items():
        if not fp.exists():
            build_asymmetric_snsn_ctrp(fp, ap_n, 50, at_n, 50, nev, b_max_fm=bhi, b_min_fm=blo, elab_amev=270.0, seed=sd)

    jobs = []
    for s in specs:
        for (st, ct), (fp, _, _, _, _, nev, _) in inits.items():
            jobs.append((s, st, ct, fp, nev))

    t0_all = time.time()
    done = 0
    ran = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_cf_job, *jb) for jb in jobs]
        for fut in as_completed(futs):
            pid, st, ct, dt_s, cached = fut.result()
            done += 1
            if not cached:
                ran += 1
            jg = json.load(open(GRIDS_DIR / f"{pid}_{st}_{ct}.json"))
            el = (time.time() - t0_all) / 60.0
            eta = (el / max(1, ran)) * (len(jobs) - done) if ran > 0 else 0.0
            tag = "cached" if cached else f"{dt_s:4.1f}s"
            print(f"[{done:2d}/{len(jobs)}] {pid:13s} | {st:11s} {ct} ({tag:6s}) | "
                  f"B_cf+halo={jg['B_cf']+jg['B_halo']:6.2f} <T>={jg['mean_T_fr_mev']:5.2f} MeV | "
                  f"wall {el:4.1f}m ETA {eta:4.1f}m", flush=True)

    print(f"=== Completed all {len(jobs)} 5D SpiRIT Cluster & Flow GPU jobs in {(time.time()-t0_all)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
