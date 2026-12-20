#!/usr/bin/env python3
"""
Run the HADES Au+Au sqrt(s_NN) = 2.42 GeV (E_lab = 1.23 AGeV) Centrality, EOS,
Pratt-Torrieri Shear-Anisotropy, and 20-30% Triple-Differential Flow Campaign.

Centrality classes (HADES Glauber MC, EPJA 54, 85 (2018) & EPJA 59, 80 (2023) Table 4):
  - 0-10%  : b in [0.00, 4.70] fm  (<b_Glauber> = 3.13 fm, <eps2> = 0.121, <eps4> = 0.124)
  - 10-20% : b in [4.70, 6.60] fm  (<b_Glauber> = 5.70 fm, <eps2> = 0.235, <eps4> = 0.183)
  - 20-30% : b in [6.60, 8.10] fm  (<b_Glauber> = 7.37 fm, <eps2> = 0.325, <eps4> = 0.250)
  - 30-40% : b in [8.10, 9.30] fm  (<b_Glauber> = 8.71 fm, <eps2> = 0.401, <eps4> = 0.323)

Each GPU batch evolves the calibrated Antisymmetrized Lorentz-QMD + 24-Field Covariant
HCGF trajectory once and particlizes the identical 4D Cornelius hypersurface BOTH with:
  1. Pratt-Torrieri shear anisotropy ON  (--out-particles     *.aniso_on.ctrp)
  2. Isotropic local-equilibrium CF OFF  (--out-particles-iso *.aniso_off.ctrp)
"""
import math
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
OUT_DIR = ROOT / "output" / "hades_auau1230_centrality"

ELAB_AMEV = 1230.0
STEPS, DT_FM, SUBSTEPS = 220, 0.20, 2
N_FR = 0.160 / 8.0  # 0.020 fm^-3

# (cent_tag, label, b_min, b_max, n_sub, nev_per_sub, m_over)
CENTRALITIES = [
    ("c00_10", "0-10%",  0.00, 4.70, 2, 300, 25),
    ("c10_20", "10-20%", 4.70, 6.60, 2, 300, 25),
    ("c20_30", "20-30%", 6.60, 8.10, 2, 500, 35),
    ("c30_40", "30-40%", 8.10, 9.30, 2, 300, 25),
]

EOS_MODELS = [
    ("sm",     "md-soft"),   # K_0 = 215 MeV, E_sym = 34.1 MeV, L = 93.0 MeV
    ("hm",     "md-stiff"),  # K_0 = 380 MeV, E_sym = 34.1 MeV, L = 93.0 MeV
    ("chieft", "chieft"),    # N3LO chiEFT: K_0 = 240 MeV, E_sym = 31.7 MeV, L = 59.8 MeV, m_n* > m_p*
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for eos_tag, eos_cli in EOS_MODELS:
        for c_tag, c_lbl, b_lo, b_hi, n_sub, nev, m_ov in CENTRALITIES:
            for k in range(n_sub):
                b_k = math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo))
                eos_off = {"sm": 0, "hm": 1000, "chieft": 2000}[eos_tag]
                seed = 20261230 + eos_off + int(round(b_lo * 100)) + k * 37
                jobs.append((eos_tag, eos_cli, c_tag, c_lbl, k, b_k, nev, m_ov, seed))

    print(f"=== HADES Au+Au 1.23 AGeV Study: {len(jobs)} Paired GPU QMD+4D-CF Batches ===", flush=True)
    t0_all = time.time()
    for idx, (eos_tag, eos_cli, c_tag, c_lbl, k, b_k, nev, m_ov, seed) in enumerate(jobs, 1):
        stem = f"{eos_tag}_{c_tag}_s{k}"
        ctrp_on = OUT_DIR / f"{stem}.aniso_on.ctrp"
        ctrp_off = OUT_DIR / f"{stem}.aniso_off.ctrp"
        log_txt = OUT_DIR / f"{stem}.log"
        if ctrp_on.exists() and ctrp_off.exists() and ctrp_on.stat().st_size > 1024 and ctrp_off.stat().st_size > 1024:
            print(f"[{idx:2d}/{len(jobs)}] {stem:16s} ({c_lbl:6s}, b={b_k:.3f} fm) -> CACHED", flush=True)
            continue

        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_k:.4f}",
            "--nevents", str(nev), "--box", "68.0", "--grid", "56",
            "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            "--eos", eos_cli, "--in-medium-ec", "on", "--in-medium-xs", "on",
            "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
            "--fo-oversample", str(m_ov), "--anisotropy", "on",
            "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
            "--forbid-alpha-cond", "on", "--freezeout-every", "2",
            "--seed", str(seed),
            "--out-particles", str(ctrp_on),
            "--out-particles-iso", str(ctrp_off),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        dt_s = time.time() - t0
        log_txt.write_text(res.stdout)
        cons = [ln.strip() for ln in res.stdout.splitlines() if ("Cooper-Frye 4D" in ln or "Conservation   :" in ln)]
        summary = " | ".join(cons) if cons else "OK"
        print(f"[{idx:2d}/{len(jobs)}] {stem:16s} ({c_lbl:6s}, b={b_k:.3f} fm, nev={nev}x{m_ov}) "
              f"in {dt_s:5.1f}s (wall {time.time()-t0_all:6.1f}s) | {summary}", flush=True)

    print(f"=== ALL {len(jobs)} HADES BATCHES COMPLETE in {time.time() - t0_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
