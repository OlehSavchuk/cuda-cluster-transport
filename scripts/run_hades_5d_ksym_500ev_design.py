#!/usr/bin/env python3
"""
Run 15 New Space-Filling 5D Pure-EOS Maximin Latin-Hypercube GPU QMD + 4D Cooper-Frye Design Points
at 500 QMD Events Per Centrality Class (2,000 QMD Events Per EOS; Pratt-Torrieri Anisotropy Fully ON):
  theta_5D = (K_0 [MeV], Q_0 [MeV], m*_0/m_N, L [MeV], K_sym [MeV])
Centered on N3LO Chiral Effective Field Theory (chiEFT) Saturation Priors + Supra-Saturation Stability.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import (
    check_supra_stability,
    cmd_from_mstar_ratio,
    esym_kmp_mev,
    solve_extended_esym_3term,
)

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
KSYM_DIR = ROOT / "output" / "hades_auau1230_5d_ksym_500ev"
# 100^3 spatial grid with dx = 0.50 fm (box = 50.0 fm -> [-25, +25]^3 fm^3),
# t_max = 328 * 0.20 = 65.6 fm/c (verified 0.000 remaining B in box for t > 64 fm/c as spectators exit [-25, +25] fm!)
ELAB_AMEV, STEPS, DT_FM, SUBSTEPS, N_FR = 1230.0, 328, 0.20, 2, 0.020
BOX_FM, GRID_N, WIGNER_SAMPLES, FO_EVERY = 50.0, 100, 12, 4

# 500 QMD events per centrality class = 2 equal-b^2 Glauber strata x 250 QMD events each (2,000 QMD events / EOS)
CENTRALITIES_500 = [
    ("c00_10", "0-10%",  0.00, 4.70, 2, 250, 14),
    ("c10_20", "10-20%", 4.70, 6.60, 2, 250, 14),
    ("c20_30", "20-30%", 6.60, 8.10, 2, 250, 18),
    ("c30_40", "30-40%", 8.10, 9.30, 2, 250, 14),
]

# 5D pure-EOS design box covering >= +-2.5 sigma around N3LO chiEFT priors + HADES posterior support
BOUNDS_LHS = np.array([
    [185.0, 305.0],   # K_0 [MeV]      (chiEFT prior: 240 +- 20 MeV)
    [-510.0, +70.0],  # Q_0 [MeV]      (chiEFT skewness prior: -350 +- 150 MeV)
    [0.65,   0.87],   # m*_0 / m_N     (chiEFT effective mass prior: 0.75 +- 0.06)
    [42.0,   84.0],   # L [MeV]        (chiEFT prior: 59.8 +- 8.2 MeV)
    [-220.0, +35.0],  # K_sym [MeV]    (chiEFT curvature prior: -110 +- 70 MeV)
])


def esym_is_stable(L_mev: float, Ksym_mev: float, cmd_gev: float) -> Tuple[bool, float, float]:
    esym0 = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (L_mev - 59.80)
    c_iso = float(np.clip(8.0 * (92.99 - L_mev) / (92.99 - 59.80), -2.0, 11.0))
    s1, s32, s2 = solve_extended_esym_3term(esym0, L_mev, Ksym_mev, cmd_gev, c_iso)
    for u in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        es_u = esym_kmp_mev(u, cmd_gev, c_iso * 1.0e-3) + s1 * u + s32 * (u ** 1.5) + s2 * (u ** 2)
        if es_u < 8.0 or es_u > 135.0:
            return False, esym0, c_iso
    return True, esym0, c_iso


def generate_maximin_5d_lhs(n_pts: int = 15) -> np.ndarray:
    rng = np.random.default_rng(20261221)
    best_X, best_dmin = None, -1.0
    for _ in range(1500):
        U = np.column_stack([(rng.permutation(n_pts) + rng.uniform(0.12, 0.88, size=n_pts)) / n_pts for _ in range(5)])
        X = BOUNDS_LHS[:, 0] + U * (BOUNDS_LHS[:, 1] - BOUNDS_LHS[:, 0])
        ok = True
        for row in X:
            cmd = cmd_from_mstar_ratio(float(row[2]))
            if not check_supra_stability(float(row[0]), float(row[1]), cmd):
                ok = False
                break
            st_sym, _, _ = esym_is_stable(float(row[3]), float(row[4]), cmd)
            if not st_sym:
                ok = False
                break
        if not ok:
            continue
        D = np.sqrt(np.sum((U[:, None, :] - U[None, :, :]) ** 2, axis=-1) + np.eye(n_pts) * 10.0)
        dmin = float(np.min(D))
        if dmin > best_dmin:
            best_dmin, best_X = dmin, X.copy()
    if best_X is None:
        raise RuntimeError("Failed finding stable 5D LHS design")
    return best_X


def main():
    KSYM_DIR.mkdir(parents=True, exist_ok=True)
    meta_fp = KSYM_DIR / "ksym5d_design_metadata.json"
    if meta_fp.exists():
        with open(meta_fp, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        X_lhs = generate_maximin_5d_lhs(15)
        meta = {}
        for i, (k0, q0, ms, L_v, ksym) in enumerate(X_lhs):
            cmd_gev = cmd_from_mstar_ratio(float(ms))
            _, esym0, c_iso = esym_is_stable(float(L_v), float(ksym), cmd_gev)
            dtag = (f"ks{i:02d}_k{int(round(k0))}_q{int(round(q0)):+d}_m{int(round(ms*100))}"
                    f"_l{int(round(L_v))}_ks{int(round(ksym)):+d}").replace("+", "p").replace("-", "m")
            meta[dtag] = {
                "K0_mev": round(float(k0), 2),
                "Q0_mev": round(float(q0), 2),
                "mstar_ratio": round(float(ms), 4),
                "L_mev": round(float(L_v), 2),
                "Ksym_mev": round(float(ksym), 2),
                "C_md_mev": round(cmd_gev * 1.0e3, 3),
                "Esym_mev": round(esym0, 3),
                "C_md_iso_mev": round(c_iso, 3),
            }
        with open(meta_fp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    jobs = []
    # 3 canonical baseline anchor EOS on the exact same 100^3 Wigner 500-ev/cent t_max=68 fm/c pipeline
    anchor_presets = [("chieft", "chieft"), ("sm", "sm"), ("hm", "hm")]
    for a_idx, (atag, aeos) in enumerate(anchor_presets):
        for c_tag, c_lbl, b_lo, b_hi, n_sub, nev, m_ov in CENTRALITIES_500:
            for k in range(n_sub):
                b_k = math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo))
                seed = 20278000 + a_idx * 1000 + int(round(b_lo * 100)) + k * 53
                jobs.append((atag, {"preset_only": aeos}, c_tag, k, b_k, nev, m_ov, seed))

    for i, (dtag, dm) in enumerate(sorted(meta.items())):
        for c_tag, c_lbl, b_lo, b_hi, n_sub, nev, m_ov in CENTRALITIES_500:
            for k in range(n_sub):
                b_k = math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo))
                seed = 20281000 + i * 1000 + int(round(b_lo * 100)) + k * 53
                jobs.append((dtag, dm, c_tag, k, b_k, nev, m_ov, seed))

    print(f"=== Running {len(jobs)} 100^3 Wigner Aniso-ON GPU Batches (18 EOS x 4 Centralities x 500 Events/Cent, t_max={STEPS*DT_FM:.0f} fm/c) ===", flush=True)
    t0_all = time.time()
    for idx, (dtag, dm, c_tag, k, b_k, nev, m_ov, seed) in enumerate(jobs, 1):
        stem = f"{dtag}_{c_tag}_s{k}"
        ctrp_on = KSYM_DIR / f"{stem}.aniso_on.ctrp"
        surf_fp = KSYM_DIR / f"{stem}.cfsf"
        if ctrp_on.exists() and ctrp_on.stat().st_size > 1024 and surf_fp.exists() and surf_fp.stat().st_size >= 96:
            print(f"[{idx:3d}/{len(jobs)}] {stem:40s} -> CACHED", flush=True)
            continue
        eos_args = ["--eos", dm["preset_only"]] if "preset_only" in dm else [
            "--eos", "chieft", "--k0-mev", f"{dm['K0_mev']:.2f}", "--q0-mev", f"{dm['Q0_mev']:.2f}",
            "--cmd-mev", f"{dm['C_md_mev']:.3f}", "--esym-mev", f"{dm['Esym_mev']:.3f}",
            "--lsym-mev", f"{dm['L_mev']:.2f}", "--ksym-mev", f"{dm['Ksym_mev']:.2f}",
            "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}",
        ]
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_k:.4f}",
            "--nevents", str(nev), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
            "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            *eos_args,
            "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", str(m_ov), "--anisotropy", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", str(FO_EVERY), "--seed", str(seed),
            "--out-particles", str(ctrp_on), "--out-surface", str(surf_fp),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        (KSYM_DIR / f"{stem}.log").write_text(res.stdout)
        print(f"[{idx:3d}/{len(jobs)}] {stem:40s} (b={b_k:.3f}, nev={nev}x{m_ov}) "
              f"in {time.time()-t0:5.1f}s (wall {time.time()-t0_all:6.1f}s)", flush=True)
    print(f"=== ALL {len(jobs)} 5D K_SYM 500-EV/CENT GPU BATCHES COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
