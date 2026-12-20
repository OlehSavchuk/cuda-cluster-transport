#!/usr/bin/env python3
"""
Run 12 off-manifold 4D Maximin Latin-Hypercube Extended-Skyrme GPU QMD + 4D Cooper-Frye
EOS design points across (K_0, Q_0, m*_0/m_N, L) for all 4 HADES centrality classes
(0-10%, 10-20%, 20-30%, 30-40%), each outputting paired Pratt-Torrieri Anisotropy ON
(alpha_aniso=1) and Isotropic OFF (alpha_aniso=0) CTRP tables.

Combined with the 9 cached 2-term Skyrme EOS points (which lie on the exact submanifold
Q_0 = Q_0^{2-term}(K_0), m*_0/m_N = 0.793), this yields 42 microscopic 5D GPU design points.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import (
    HBARC,
    LAM_DEFAULT as LAM,
    MN,
    RHO0,
    check_supra_stability,
    cmd_from_mstar_ratio,
    e_kmp_snm,
    ekin_fermi,
    mstar_ratio_from_cmd,
    pair_fmd,
    solve_symmetry_at_cmd,
)

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
EXT_DIR = ROOT / "output" / "hades_auau1230_ext_skyrme_design"

ELAB_AMEV, STEPS, DT_FM, SUBSTEPS, N_FR = 1230.0, 220, 0.20, 2, 0.020

CENT_B = [
    ("c00_10", "0-10%",  3.130, 100, 25),
    ("c10_20", "10-20%", 5.700, 100, 25),
    ("c20_30", "20-30%", 7.370, 140, 30),
    ("c30_40", "30-40%", 8.710, 100, 25),
]


def generate_maximin_lhs_12():
    """Deterministic 12-point 4D Maximin Latin Hypercube over (K0, Q0, m*/m, L) with supra-saturation stability."""
    rng = np.random.default_rng(20261218)
    bounds = np.array([[195.0, 335.0], [-420.0, 180.0], [0.66, 0.89], [46.0, 104.0]])
    ms_g = np.linspace(0.65, 0.90, 12)
    us = np.linspace(1.02, 3.10, 24)
    ek_g = np.array([[e_kmp_snm(float(u), cmd_from_mstar_ratio(float(m))) for u in us] for m in ms_g])
    h = 2e-3
    dk_g = []
    for m in ms_g:
        cmd = cmd_from_mstar_ratio(float(m))
        em2, em1, e0, ep1, ep2 = [e_kmp_snm(1.0 + k * h, cmd) for k in (-2, -1, 0, 1, 2)]
        dk_g.append([e0, (-ep2 + 8 * ep1 - 8 * em1 + em2) / (12 * h),
                     (-ep2 + 16 * ep1 - 30 * e0 + 16 * em1 - em2) / (12 * h * h),
                     (ep2 - 2 * ep1 + 2 * em1 - em2) / (2 * h ** 3)])
    dk_g = np.array(dk_g)

    best_X, best_dmin = None, -1.0
    for _ in range(800):
        U = np.column_stack([(rng.permutation(12) + rng.uniform(0.15, 0.85, size=12)) / 12.0 for _ in range(4)])
        X = bounds[:, 0] + U * (bounds[:, 1] - bounds[:, 0])
        e0 = np.interp(X[:, 2], ms_g, dk_g[:, 0]); d1 = np.interp(X[:, 2], ms_g, dk_g[:, 1])
        d2 = np.interp(X[:, 2], ms_g, dk_g[:, 2]); d3 = np.interp(X[:, 2], ms_g, dk_g[:, 3])
        r0, r1, r2, r3 = -0.0160 - e0, -d1, (X[:, 0] * 1e-3) / 9.0 - d2, (X[:, 1] * 1e-3) / 27.0 - d3
        c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
        c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
        c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
        c1 = r0 - c2 - c3 - c4
        idx = np.clip(np.searchsorted(ms_g, X[:, 2]) - 1, 0, len(ms_g) - 2)
        w = ((X[:, 2] - ms_g[idx]) / (ms_g[idx + 1] - ms_g[idx]))[:, None]
        ek = (1.0 - w) * ek_g[idx] + w * ek_g[idx + 1]
        es = ek + c1[:, None] * us + c2[:, None] * (us ** (4.0 / 3.0)) + c3[:, None] * (us ** 2) + c4[:, None] * (us ** 3)
        ps = (us[:-1] ** 2) * np.diff(es, axis=1) / np.diff(us)
        if not np.all(np.diff(ps, axis=1) > 1.5e-4):
            continue
        D = np.sqrt(np.sum((U[:, None, :] - U[None, :, :]) ** 2, axis=-1) + np.eye(12) * 10.0)
        dmin = float(np.min(D))
        if dmin > best_dmin:
            best_dmin, best_X = dmin, X.copy()
    return best_X


def main():
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    X_lhs = generate_maximin_lhs_12()
    meta = {}
    jobs = []
    for i, (k0, q0, ms, L_t) in enumerate(X_lhs):
        dtag = f"ext{i:02d}_k{int(round(k0))}_q{int(round(q0)):+d}_m{int(round(ms*100))}_l{int(round(L_t))}".replace("+", "p").replace("-", "m")
        cmd_gev = cmd_from_mstar_ratio(float(ms))
        esym_mev, c_iso_mev, gam_sym = solve_symmetry_at_cmd(float(L_t), cmd_gev)
        meta[dtag] = {"K0_mev": round(float(k0), 2), "Q0_mev": round(float(q0), 2),
                      "mstar_ratio": round(float(ms), 4), "L_mev": round(float(L_t), 2),
                      "C_md_mev": round(cmd_gev * 1e3, 3), "Esym_mev": round(esym_mev, 3),
                      "C_md_iso_mev": round(c_iso_mev, 3), "gamma_sym": round(gam_sym, 5)}
        for c_tag, c_lbl, b_fm, nev, m_ov in CENT_B:
            seed = 20275000 + i * 500 + int(round(b_fm * 100))
            jobs.append((dtag, meta[dtag], c_tag, c_lbl, b_fm, nev, m_ov, seed))

    json.dump(meta, open(EXT_DIR / "ext_design_metadata.json", "w"), indent=2)
    print(f"=== HADES Extended-Skyrme 5D Bayesian Design: {len(jobs)} Paired GPU Batches ===", flush=True)
    t0_all = time.time()
    for idx, (dtag, dm, c_tag, c_lbl, b_fm, nev, m_ov, seed) in enumerate(jobs, 1):
        stem = f"{dtag}_{c_tag}"
        ctrp_on = EXT_DIR / f"{stem}.aniso_on.ctrp"
        ctrp_off = EXT_DIR / f"{stem}.aniso_off.ctrp"
        if ctrp_on.exists() and ctrp_off.exists() and ctrp_on.stat().st_size > 1024 and ctrp_off.stat().st_size > 1024:
            print(f"[{idx:2d}/{len(jobs)}] {stem:32s} -> CACHED", flush=True)
            continue
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_fm:.4f}",
            "--nevents", str(nev), "--box", "68.0", "--grid", "56",
            "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            "--eos", "chieft", "--k0-mev", f"{dm['K0_mev']:.2f}", "--q0-mev", f"{dm['Q0_mev']:.2f}",
            "--cmd-mev", f"{dm['C_md_mev']:.3f}", "--esym-mev", f"{dm['Esym_mev']:.3f}",
            "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}", "--sym-gamma", f"{dm['gamma_sym']:.5f}",
            "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", str(m_ov), "--anisotropy", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", "2", "--seed", str(seed),
            "--out-particles", str(ctrp_on), "--out-particles-iso", str(ctrp_off),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        (EXT_DIR / f"{stem}.log").write_text(res.stdout)
        print(f"[{idx:2d}/{len(jobs)}] {stem:32s} ({c_lbl:6s}) in {time.time()-t0:5.1f}s (wall {time.time()-t0_all:6.1f}s)", flush=True)
    print(f"=== ALL {len(jobs)} EXTENDED-SKYRME DESIGN BATCHES COMPLETE in {time.time()-t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
