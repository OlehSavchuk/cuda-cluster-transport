#!/usr/bin/env python3
"""
Checkpointed, resume-safe 100^3 fine-grid GPU runner for Separate vs. Single-Grid Sum HCGF
and Saturating Density-Dependent Lorentzian Lambda(u) MDI:
  - Saves each stratum JSON immediately to output/audit_separate_vs_sum_sat_mdi/
  - Supports `--dataset hades`, `--dataset fopi`, or `--dataset all` so batches run in fast
    4-6 minute disconnect-proof stages.
"""
from __future__ import annotations

import argparse, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
OUT_DIR = ROOT / "output" / "audit_separate_vs_sum_sat_mdi"

# Joint Multi-Energy 5D Bayesian Posterior Median EoS:
# K0 = 252.2 MeV, Q0 = -424.3 MeV, m*_0/m_N = 0.725 (GBD C_md = -114.6 MeV),
# E_sym(rho0) = 32.13 MeV, L = 65.80 MeV, K_sym = -3.9 MeV, C_md,iso = +6.55 MeV
BASE_EOS_ARGS = [
    "--eos", "chieft",
    "--k0-mev", "252.20", "--q0-mev", "-424.30",
    "--esym-mev", "32.13", "--lsym-mev", "65.80", "--ksym-mev", "-3.90",
    "--md-iso-mev", "6.55",
]

MODEL_CONFIGS = {
    "gbd_L072": [
        "--qmd-L", "0.7225", "--wigner-sigma", "0.85", "--xs-screen-nu", "1.40",
        "--cmd-mev", "-114.60", "--lam-md-gev", "0.560",
        "--md-sat-kappa", "0.00", "--md-lam-beta", "0.00",
    ],
    "sat_L072": [
        "--qmd-L", "0.7225", "--wigner-sigma", "0.85", "--xs-screen-nu", "1.40",
        "--cmd-mev", "-118.00", "--lam-md-gev", "0.560",
        "--md-sat-kappa", "0.18", "--md-lam-beta", "0.18",
    ],
    "sat_L110": [
        "--qmd-L", "1.1000", "--wigner-sigma", "0.85", "--xs-screen-nu", "1.40",
        "--cmd-mev", "-118.00", "--lam-md-gev", "0.560",
        "--md-sat-kappa", "0.18", "--md-lam-beta", "0.18",
    ],
}


def glauber_strata(b_lo: float, b_hi: float, n_sub: int = 2) -> list[float]:
    return [math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo)) for k in range(n_sub)]


def run_one_stratum(stem: str, elab_amev: float, b_fm: float, steps: int, nev: int, seed: int, extra_args: list[str]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_sep  = OUT_DIR / f"{stem}.sep_tot.json"
    f_part = OUT_DIR / f"{stem}.sep_part.json"
    f_spec = OUT_DIR / f"{stem}.sep_spec.json"
    f_sum  = OUT_DIR / f"{stem}.summed.json"
    f_log  = OUT_DIR / f"{stem}.log"
    if all(p.exists() and p.stat().st_size > 256 for p in (f_sep, f_part, f_spec, f_sum)):
        print(f"[SKIP] {stem} already cached on disk.", flush=True)
        return

    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "compare", "--cf-grid-halo", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{elab_amev:.1f}", "--impact-b", f"{b_fm:.4f}",
        "--nevents", str(nev), "--box", "50.0", "--grid", "100",
        "--steps", str(steps), "--dt", "0.20", "--substeps", "2",
        *BASE_EOS_ARGS, *extra_args,
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--max-cluster-A", "6",
        "--nfr", "0.02000", "--min-T-fr", "3.0", "--forbid-alpha-cond", "on",
        "--freezeout-every", "4", "--seed", str(seed),
        "--out-cf-grid", str(f_sep),
        "--out-cf-grid-part", str(f_part),
        "--out-cf-grid-spec", str(f_spec),
        "--out-cf-grid-summed", str(f_sum),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    f_log.write_text(res.stdout, encoding="utf-8")
    dt_s = time.time() - t0
    print(f"[DONE] {stem} (b={b_fm:.3f} fm, nev={nev}) in {dt_s:.1f}s", flush=True)
    for ln in res.stdout.splitlines():
        if any(k in ln for k in ("HCGF Sub-Fluids", "Streamed CFSF", "Conservation")):
            print("  " + ln, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hades", "fopi", "all"], default="all")
    ap.add_argument("--nev-per-stratum", type=int, default=140)  # 5 x 28 SMs -> 280 QMD events / centrality (3,360 Wigner clouds)
    args = ap.parse_args()

    if args.dataset in ("hades", "all"):
        b_hades = glauber_strata(6.60, 8.10, 2)
        for m_i, mkey in enumerate(["gbd_L072", "sat_L072", "sat_L110"]):
            for k, bk in enumerate(b_hades):
                run_one_stratum(
                    stem=f"hades1230_c20_30_{mkey}_s{k}",
                    elab_amev=1230.0, b_fm=bk, steps=328,
                    nev=args.nev_per_stratum, seed=20450000 + m_i * 500 + k * 79,
                    extra_args=MODEL_CONFIGS[mkey],
                )

    if args.dataset in ("fopi", "all"):
        b_max = 1.15 * 2.0 * (197.0 ** (1.0 / 3.0))
        b_fopi = glauber_strata(0.25 * b_max, 0.45 * b_max, 2)
        for m_i, mkey in enumerate(["gbd_L072", "sat_L072"]):
            for k, bk in enumerate(b_fopi):
                run_one_stratum(
                    stem=f"fopi1500_c2_{mkey}_s{k}",
                    elab_amev=1500.0, b_fm=bk, steps=306,
                    nev=args.nev_per_stratum, seed=20460000 + m_i * 500 + k * 79,
                    extra_args=MODEL_CONFIGS[mkey],
                )


if __name__ == "__main__":
    main()
