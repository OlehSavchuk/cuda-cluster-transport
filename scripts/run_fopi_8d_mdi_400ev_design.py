#!/usr/bin/env python3
"""
Checkpointed 28-Point 8D (EoS + 4 MDI Parameters) x 6 FOPI Energies (0.4-1.5 AGeV) = 168-Job
400-Event/Energy (4,800 Wigner Clouds/Energy = 28,800 Wigner Clouds/EoS) GPU Runner:
  theta_8D = (K_0, Q_0, m*_0/m_N, Lambda_0, kappa_md, beta_Lambda, L, K_sym)

Ordered design-point by design-point (all 6 energies per design point) so every 7-point stage
produces complete 0.4-1.5 AGeV excitation functions across the 8D space.
"""
from __future__ import annotations

import argparse, json, math, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fopi_8d_mdi_surrogate import FOPI_8D_DIR, Fast8DEosSurrogate, build_or_load_28_8d_specs
from run_fopi_400_to_1500_sat_mdi_design import B_RMS_FOPI, FOPI_6E_SCHED
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, GRID_N, N_FR, SUBSTEPS, WIGNER_SAMPLES


def run_one_8d_job(out_dir: Path, xs_urqmd_hi: str, pt_idx: int, dtag: str, dm: dict, elab: int, steps: int,
                   dt_fm: float, fo_every: int, nev: int, seed: int, save_surfaces: bool = False,
                   qmd_L: float = 0.7225, wigner_sigma: float = 0.85) -> tuple[str, float, bool, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dtag}_e{elab:04d}_c2"
    grid_fp = out_dir / f"{stem}.integrate_ov1.json"
    surf_dir = out_dir / "surfaces"
    surf_fp = surf_dir / f"{stem}.cfsf"
    if grid_fp.exists() and grid_fp.stat().st_size > 256 and (not save_surfaces or (surf_fp.exists() and surf_fp.stat().st_size > 10000)):
        try:
            jg = json.load(open(grid_fp, "r", encoding="utf-8"))
            if "species" in jg and "E_cf_gev" in jg:
                return stem, 0.0, True, f"pt={pt_idx:02d} B={jg['B_cf']:.1f} E={jg['E_cf_gev']:.1f}/{jg['E_surf_gev']:.1f}"
        except Exception:
            pass

    tmp_fp = out_dir / f"{stem}.tmp.json"
    tmp_sf = surf_dir / f"{stem}.tmp.cfsf"
    if save_surfaces:
        surf_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", f"{qmd_L:.4f}", "--wigner-sigma", f"{wigner_sigma:.4f}",
        "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{B_RMS_FOPI:.4f}",
        "--nevents", str(nev), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(SUBSTEPS),
        "--eos", "chieft",
        "--k0-mev", f"{dm['K0_mev']:.2f}",
        "--q0-mev", f"{dm['Q0_mev']:.2f}",
        "--cmd-mev", f"{dm['C_md_mev']:.3f}",
        "--lam-md-gev", f"{dm['lam0_gev']:.4f}",
        "--md-sat-kappa", f"{dm['kappa_md']:.4f}",
        "--md-lam-beta", f"{dm['beta_lam']:.4f}",
        "--esym-mev", f"{dm['Esym_mev']:.3f}",
        "--lsym-mev", f"{dm['L_mev']:.2f}",
        "--ksym-mev", f"{dm['Ksym_mev']:.2f}",
        "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", "1.40",
        "--xs-urqmd-hi", xs_urqmd_hi,
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", str(fo_every), "--seed", str(seed),
        "--out-cf-grid", str(tmp_fp),
    ]
    if save_surfaces:
        cmd += ["--out-surface", str(tmp_sf)]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    if save_surfaces and tmp_sf.exists():
        tmp_sf.replace(surf_fp)
    tmp_fp.replace(grid_fp)
    (out_dir / f"{stem}.log").write_text(res.stdout, encoding="utf-8")
    dt_s = time.time() - t0
    jg = json.load(open(grid_fp, "r", encoding="utf-8"))
    de_pct = 100.0 * (jg["E_cf_gev"] - jg["E_surf_gev"]) / max(abs(jg["E_surf_gev"]), 1e-9)
    info = f"pt={pt_idx:02d} B={jg['B_cf']:.1f} E={jg['E_cf_gev']:.1f}/{jg['E_surf_gev']:.1f} ({de_pct:+.3f}%)"
    return stem, dt_s, False, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-range", type=str, default="0,28", help="Start,end index slice in [0..28]")
    ap.add_argument("--nev", type=int, default=400, help="QMD events per energy (400 -> 4,800 Wigner clouds)")
    ap.add_argument("--workers", type=int, default=2, help="Concurrent GPU+Cornelius workers")
    ap.add_argument("--xs-urqmd-hi", type=str, default="off", help="Transition u_c for Danielewicz<->UrQMD XS")
    ap.add_argument("--out-dir", type=str, default="", help="Override output directory")
    ap.add_argument("--save-surfaces", action="store_true", help="Save binary 4D Cooper-Frye .cfsf hypersurfaces")
    ap.add_argument("--qmd-L", type=float, default=0.7225, help="QMD Gaussian wavepacket L [fm^2]")
    ap.add_argument("--wigner-sigma", type=float, default=0.85, help="Wigner spatial smearing sigma_r [fm]")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else FOPI_8D_DIR
    i_lo, i_hi = [int(x.strip()) for x in args.pt_range.split(",")]
    specs = build_or_load_28_8d_specs(Fast8DEosSurrogate())
    i_lo = max(0, i_lo); i_hi = min(len(specs), i_hi)

    # Order design-point by design-point (1500 down to 400 per point so fast energies balance long ones)
    jobs = []
    for pt_idx in range(i_lo, i_hi):
        dtag, dm = specs[pt_idx]
        for elab, steps, dt_fm, fo_every in reversed(FOPI_6E_SCHED):
            seed = 20710000 + pt_idx * 4000 + elab
            jobs.append((out_dir, args.xs_urqmd_hi, pt_idx, dtag, dm, elab, steps, dt_fm, fo_every, args.nev, seed, args.save_surfaces, args.qmd_L, args.wigner_sigma))

    print(f"=== Running 8D FOPI 0.4-1.5 AGeV Design Slice [{i_lo}..{i_hi}) -> {len(jobs)} Jobs "
          f"(nev={args.nev}, xs_urqmd_hi={args.xs_urqmd_hi}, out={out_dir.name}, workers={args.workers}) ===", flush=True)
    t0_all = time.time()
    n_ran = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_8d_job, *jb) for jb in jobs]
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            stem, dt_s, cached, info = fut.result()
            if cached:
                print(f"[{done_n:3d}/{len(jobs)}] {stem:45s} -> CACHED ({info})", flush=True)
            else:
                n_ran += 1
                el_s = time.time() - t0_all
                rate_s = el_s / max(1, n_ran)
                rem = len(jobs) - done_n
                print(f"[{done_n:3d}/{len(jobs)}] {stem:45s} ({dt_s:5.1f}s) | {info} | "
                      f"wall {el_s/60.0:5.1f}m | stage ETA {(rate_s*rem)/60.0:5.1f}m", flush=True)
    print(f"=== SLICE [{i_lo}..{i_hi}) COMPLETE: {len(jobs)} jobs finished in {(time.time()-t0_all)/60.0:.2f} min ===",
          flush=True)


if __name__ == "__main__":
    main()
