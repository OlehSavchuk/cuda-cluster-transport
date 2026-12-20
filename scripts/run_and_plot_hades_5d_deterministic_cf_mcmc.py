#!/usr/bin/env python3
"""
Deterministic Signed Cooper-Frye Quadrature (--cf-mode integrate) 5D Pure-EOS Bayesian Inference:
  1. Benchmarks exact (B, Q, E, |P|) surface conservation across all 4 Cooper-Frye modes
     (integrate, integrate-outward, signed M=18 & M=1, positive M=18) on saved 250-event .cfsf.
  2. Streams all 144 saved 500-event/centrality 100^3 Wigner .cfsf freeze-out surfaces through
     the zero-allocation O(1)-memory deterministic signed Cooper-Frye integrator (4 parallel workers).
  3. Runs 5D (K_0, Q_0, m*_0/m_N, L, K_sym) nucleon-weighted Bayesian MCMC for BOTH:
     - Full (p + d + t) thermal targets -> hades_5d_ksym_corner_deterministic_cf.png
     - Clusters-Only (d + t, No Protons) thermal targets -> hades_5d_ksym_corner_deterministic_cf_no_protons.png
     overlaying the 18x Monte Carlo Signed Sampling posteriors for direct comparison.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_det_cf_5d")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, Y_PROJ, mstar_ratio_from_cmd, save_fig, wmean_err
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import BatchedGPSet, fit_rapidity_yw, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_and_plot_hades_5d_no_protons import BOUNDS_DT_EOS, build_wide_surrogates, run_mcmc_bounds, stat_dict
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, GRID_N, KSYM_DIR, N_FR
import run_hades_5d_ksym_mcmc as m5
from run_hades_5d_ksym_mcmc import CHIEFT_PRIOR_MU, CHIEFT_PRIOR_SD, PARAM_NAMES, UniversalKriging5DEos, eval_esym_batch
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch
from run_hades_yield_weighted_bayesian import build_baryon_thermal_design_and_targets

GRID_CACHE_DIR = KSYM_DIR / "cf_int_grids"
DET_CACHE_JSON = KSYM_DIR / "ksym5d_deterministic_cf_cache.json"


def _eos_args_for_stem(stem: str) -> list[str]:
    if stem.startswith("chieft_"):
        return ["--eos", "chieft"]
    if stem.startswith("sm_"):
        return ["--eos", "sm"]
    if stem.startswith("hm_"):
        return ["--eos", "hm"]
    if stem.startswith("ksym5d_best_"):
        return ["--eos", "chieft", "--k0-mev", "252.00", "--q0-mev", "-214.90", "--cmd-mev", "-126.800",
                "--esym-mev", "31.340", "--lsym-mev", "54.81", "--ksym-mev", "-1.10", "--md-iso-mev", "9.200"]
    meta_ks = json.load(open(KSYM_DIR / "ksym5d_design_metadata.json"))
    for dtag, dm in meta_ks.items():
        if stem.startswith(dtag + "_"):
            return ["--eos", "chieft", "--k0-mev", f"{dm['K0_mev']:.2f}", "--q0-mev", f"{dm['Q0_mev']:.2f}",
                    "--cmd-mev", f"{dm['C_md_mev']:.3f}", "--esym-mev", f"{dm['Esym_mev']:.3f}",
                    "--lsym-mev", f"{dm['L_mev']:.2f}", "--ksym-mev", f"{dm['Ksym_mev']:.2f}",
                    "--md-iso-mev", f"{dm['C_md_iso_mev']:.3f}"]
    return ["--eos", "chieft"]


def run_single_cfsf_grid(stem: str, cf_mode: str = "integrate", ov: int = 1, force: bool = False) -> Path:
    GRID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_j = GRID_CACHE_DIR / f"{stem}.{cf_mode}_ov{ov}.json"
    if not force and out_j.exists() and out_j.stat().st_size > 128:
        return out_j
    legacy = GRID_CACHE_DIR / f"{stem}.{cf_mode}.json"
    if not force and ov == 1 and legacy.exists() and legacy.stat().st_size > 128:
        return legacy
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--in-surface", str(KSYM_DIR / f"{stem}.cfsf"),
        "--cf-mode", cf_mode, "--fo-oversample", str(ov),
        *_eos_args_for_stem(stem),
        "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
        "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}",
        "--min-T-fr", "3.0", "--forbid-alpha-cond", "on",
        "--out-cf-grid", str(out_j),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_j


def benchmark_4modes_conservation() -> dict:
    cons_fp = KSYM_DIR / "cooper_frye_4modes_conservation.json"
    if cons_fp.exists():
        return json.load(open(cons_fp))
    stem = "ksym5d_best_c20_30_s0"
    modes = [
        ("integrate",         1,  "Deterministic Signed CF Integral"),
        ("integrate-outward", 1,  "Deterministic Outward Positive-Flux (p.dSigma > 0)"),
        ("signed",            18, "Monte Carlo Signed Sampling (18x oversampled)"),
        ("signed",            1,  "Monte Carlo Signed Sampling (1x single-event)"),
        ("positive",          18, "Monte Carlo Positive-Clamped Sampling (18x)"),
    ]
    rep = {}
    print("=== Exact Surface Conservation Benchmark on ksym5d_best_c20_30_s0.cfsf (250 QMD Events) ===")
    for cm, ov, lbl in modes:
        jf = run_single_cfsf_grid(stem, cm, ov, force=True)
        d = json.load(open(jf))
        key = f"{cm}_ov{ov}"
        rep[key] = {
            "label": lbl,
            "B_surf": round(d["B_surf"], 4), "B_cf": round(d["B_cf"], 4),
            "dB_pct": round(100.0 * (d["B_cf"] - d["B_surf"]) / max(d["B_surf"], 1e-9), 4),
            "Q_surf": round(d["Q_surf"], 4), "Q_cf": round(d["Q_cf"], 4),
            "dQ_pct": round(100.0 * (d["Q_cf"] - d["Q_surf"]) / max(d["Q_surf"], 1e-9), 4),
            "E_surf_gev": round(d["E_surf_gev"], 4), "E_cf_gev": round(d["E_cf_gev"], 4),
            "dE_pct": round(100.0 * (d["E_cf_gev"] - d["E_surf_gev"]) / max(d["E_surf_gev"], 1e-9), 4),
            "Pmag_cf_gev": round(d["Pmag_cf_gev"], 4),
        }
        r = rep[key]
        print(f"  {key:22s}: B={r['B_cf']:7.3f}/{r['B_surf']:.3f} ({r['dB_pct']:+6.3f}%) | "
              f"Q={r['Q_cf']:7.3f}/{r['Q_surf']:.3f} ({r['dQ_pct']:+6.3f}%) | "
              f"E={r['E_cf_gev']:7.3f}/{r['E_surf_gev']:.3f} GeV ({r['dE_pct']:+6.3f}%) | |P|={r['Pmag_cf_gev']:.3f} GeV/c")
    json.dump(rep, open(KSYM_DIR / "cooper_frye_4modes_conservation.json", "w"), indent=2)
    return rep


def box_overlap_1d(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: float, hi_b: float) -> np.ndarray:
    return np.maximum(0.0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)) / np.maximum(hi_a - lo_a, 1e-12)


def fit_det_rapidity(y0_c: np.ndarray, dy0: float, w: np.ndarray, wc1: np.ndarray, wc2: np.ndarray):
    """Exact yield-weighted rapidity polynomial fits (dv1/dy0, v2(0), d^2v2/dy0^2) over |y_0| < 0.50 on deterministic CF grid."""
    edges = np.linspace(0.0, 0.50, 11)
    y_lo, y_hi = y0_c - 0.5 * dy0, y0_c + 0.5 * dy0
    sgn = np.where(y0_c >= 0.0, 1.0, -1.0)
    xb1, yb1, wb1, xb2, yb2, wb2 = [], [], [], [], [], []
    for i in range(len(edges) - 1):
        ov_pos = box_overlap_1d(y_lo, y_hi, edges[i], edges[i + 1])
        ov_neg = box_overlap_1d(-y_hi, -y_lo, edges[i], edges[i + 1])
        ov = ov_pos + ov_neg
        m = (np.abs(y0_c) < 0.52) & (ov > 0.0)
        if not np.any(m):
            continue
        wb = float(np.sum(ov[m] * w[m]))
        if wb <= 1e-6:
            continue
        xc = 0.5 * (edges[i] + edges[i + 1])
        v1b = float(np.sum((ov_pos[m] - ov_neg[m]) * wc1[m]) / wb)
        v2b = float(np.sum(ov[m] * wc2[m]) / wb)
        if xc > 0.03:
            xb1.append(xc); yb1.append(v1b); wb1.append(wb)
        xb2.append(xc); yb2.append(v2b); wb2.append(wb)
    s1 = None
    if len(xb1) >= 3:
        xa = np.asarray(xb1); X = np.column_stack([xa, xa ** 3]); W = np.diag(np.asarray(wb1) / np.mean(wb1))
        b = np.linalg.pinv(X.T @ W @ X) @ (X.T @ W @ np.asarray(yb1))
        s1 = float(b[0])
    v20, d2 = None, None
    if len(xb2) >= 4:
        xa = np.asarray(xb2); X = np.column_stack([np.ones_like(xa), 0.5 * (xa ** 2)]); W = np.diag(np.asarray(wb2) / np.mean(wb2))
        b = np.linalg.pinv(X.T @ W @ X) @ (X.T @ W @ np.asarray(yb2))
        v20, d2 = float(b[0]), float(b[1])
    w_tot = max(float(np.sum(w[np.abs(y0_c) < 0.50])), 1e-4)
    es = float(np.clip(0.009 / math.sqrt(w_tot), 0.005, 0.032))
    return s1, es, v20, es * 0.65, d2, es * 4.0


def extract_det_cent(stems: list[str], ck: str, f9_hep: dict) -> dict:
    jgs = [json.load(open(run_single_cfsf_grid(st, "integrate", 1))) for st in stems]
    jg0 = jgs[0]
    dy = (jg0["ymax"] - jg0["ymin"]) / jg0["ny"]
    dp = (jg0["pmax"] - jg0["pmin"]) / jg0["npt"]
    dy0 = dy / Y_PROJ

    out = {"fig10_th": {}, "th_int": {}, "fig9_v2_pt": {}}
    for sname, (_, _, mass) in SPECIES_INFO.items():
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sname]:
                k = (int(iy), int(ip))
                prev = acc.get(k)
                if prev is None:
                    acc[k] = [w / len(jgs), wc1 / len(jgs), wc2 / len(jgs)]
                else:
                    prev[0] += w / len(jgs); prev[1] += wc1 / len(jgs); prev[2] += wc2 / len(jgs)
        rows = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc.items()], dtype=np.float64)
        yc = jg0["ymin"] + (rows[:, 0] + 0.5) * dy
        pc = jg0["pmin"] + (rows[:, 1] + 0.5) * dp
        p_lo, p_hi = pc - 0.5 * dp, pc + 0.5 * dp
        y_lo, y_hi = yc - 0.5 * dy, yc + 0.5 * dy
        y0_c = yc / Y_PROJ
        ut0 = (pc / mass) / U_PROJ
        w, wc1, wc2 = rows[:, 2], rows[:, 3], rows[:, 4]

        mth = (ut0 >= 0.20) & (ut0 < 1.00)
        s1, es1, v20, ev20, d2, ed2 = fit_det_rapidity(y0_c[mth], dy0, w[mth], wc1[mth], wc2[mth])
        out["th_int"][sname] = {"dv1_dy0": [s1, es1], "v2": [v20, ev20], "d2v2_dy02": [d2, ed2]}

        out["fig10_th"][sname] = {}
        wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
        ov_mid = box_overlap_1d(y_lo, y_hi, -0.10, 0.10)
        for wtag, plo, phi in wins:
            ov_p = box_overlap_1d(p_lo, p_hi, plo, phi)
            mp = ov_p > 0.0
            fs1, fes1, _, _, fd2, fed2 = fit_det_rapidity(y0_c[mp], dy0, ov_p[mp] * w[mp], ov_p[mp] * wc1[mp], ov_p[mp] * wc2[mp])
            ov_2d = ov_p * ov_mid
            ws_m = float(np.sum(ov_2d * w))
            fv2 = float(np.sum(ov_2d * wc2) / ws_m) if ws_m > 1e-7 else None
            fev2 = float(np.clip(0.005 / math.sqrt(max(ws_m, 1e-3)), 0.004, 0.025)) if fv2 is not None else None
            out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fes1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

        if ck == "c20_30":
            out["fig9_v2_pt"][sname] = {}
            for b_i, (pt_c, _, _) in enumerate(f9_hep[sname]):
                ov_b = box_overlap_1d(p_lo, p_hi, pt_c - 0.025, pt_c + 0.025) * ov_mid
                ws_b = float(np.sum(ov_b * w))
                v2b = float(np.sum(ov_b * wc2) / ws_b) if ws_b > 1e-7 else None
                ev2b = float(np.clip(0.005 / math.sqrt(max(ws_b, 1e-4)), 0.004, 0.030)) if v2b is not None else None
                out["fig9_v2_pt"][sname][f"b{b_i:02d}"] = [v2b, ev2b]
    return out


def build_18_deterministic_runs(f9_hep: dict) -> list:
    if DET_CACHE_JSON.exists():
        return json.load(open(DET_CACHE_JSON))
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

    all_stems = [f"{rtag}_{ck}_s{k}" for rtag, _ in run_specs for ck, _, _ in CENT_TAGS for k in (0, 1)]
    t0 = time.time()
    print(f"Streaming deterministic signed Cooper-Frye integration across {len(all_stems)} .cfsf surfaces (2 workers, <1 GB RAM)...", flush=True)
    done_n = 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        for _ in ex.map(lambda s: run_single_cfsf_grid(s, "integrate", 1), all_stems):
            done_n += 1
            if done_n % 16 == 0 or done_n == len(all_stems):
                el = time.time() - t0
                eta = (el / done_n) * (len(all_stems) - done_n)
                print(f"  [{done_n:3d}/{len(all_stems)}] elapsed={el:5.1f}s | ETA={eta:5.1f}s", flush=True)
    print(f"All {len(all_stems)} .cfsf surfaces integrated in {time.time()-t0:.1f}s!", flush=True)

    rows = []
    for rtag, th5 in run_specs:
        cdict = {ck: extract_det_cent([f"{rtag}_{ck}_s0", f"{rtag}_{ck}_s1"], ck, f9_hep) for ck, _, _ in CENT_TAGS}
        rows.append({"name": rtag, "is_500ev": True, "theta5_eos": th5, "cent": cdict})
    json.dump(rows, open(DET_CACHE_JSON, "w"))
    return rows


def plot_det_vs_mc_corner(ch_prior: np.ndarray, ch_det_flat: np.ndarray, ch_det_post: np.ndarray,
                          ch_mc_post: np.ndarray, st_det: dict, out_name: str, title_top: str, post_lbl: str, mc_lbl: str):
    labels = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0 / m_N$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]"]
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.1, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(5, 5, figsize=(13.9, 13.1))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.065, wspace=0.12, hspace=0.14)
    fig.suptitle(title_top, fontsize=11.1, fontweight="bold", y=0.972)

    for i in range(5):
        lo_i, hi_i = BOUNDS_DT_EOS[i]
        for j in range(5):
            ax = axes[i, j]
            if j > i:
                ax.axis("off"); continue
            lo_j, hi_j = BOUNDS_DT_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 34)
                ax.hist(ch_prior[:, i], bins=bins, density=True, histtype="step", lw=1.7, ls="--", color="#d97706")
                ax.hist(ch_det_flat[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls=":", color="#2563eb")
                ax.hist(ch_mc_post[:, i], bins=bins, density=True, histtype="step", lw=2.0, ls="-.", color="#059669")
                ax.hist(ch_det_post[:, i], bins=bins, density=True, color="#dc2626", alpha=0.32)
                ax.hist(ch_det_post[:, i], bins=bins, density=True, histtype="step", lw=2.3, color="#b91c1c")
                s = st_det[PARAM_NAMES[i]]
                fmt = ".3f" if i == 2 else ".1f"
                ax.set_title(f"{labels[i].split('[')[0].strip()} = ${s['median']:{fmt}}^{{+{s['err_hi']:{fmt}}}}_{{-{s['err_lo']:{fmt}}}}$",
                             fontsize=8.8, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_det_post[:, j], ch_det_post[:, i], bins=24, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                ax.contourf(xc, yc, h2.T, levels=5, cmap="Reds", alpha=0.78)
                hm, xem, yem = np.histogram2d(ch_mc_post[:, j], ch_mc_post[:, i], bins=22, range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                if hm.max() > 0:
                    ax.contour(0.5 * (xem[:-1] + xem[1:]), 0.5 * (yem[:-1] + yem[1:]), hm.T,
                               levels=[0.22 * hm.max()], colors=["#059669"], linewidths=1.6, linestyles=["-."])
                ax.plot([st_det[PARAM_NAMES[j]]["median"]], [st_det[PARAM_NAMES[i]]["median"]],
                        marker="*", ms=9.5, color="#fbbf24", mec="#111827", zorder=6)
                ax.plot([float(np.median(ch_mc_post[:, j]))], [float(np.median(ch_mc_post[:, i]))],
                        marker="o", ms=5.5, color="#10b981", mec="#064e3b", zorder=5)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < 4: ax.set_xticklabels([])
            else: ax.set_xlabel(labels[j])
            if j > 0 or i == 0:
                if i > 0: ax.set_yticklabels([])
            elif i > 0: ax.set_ylabel(labels[i])
            ax.grid(alpha=0.22)

    handles = [
        Line2D([0], [0], color="#d97706", ls="--", lw=1.8, label=r"N$^3$LO $\chi$EFT Prior + Stability"),
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.8, label="Deterministic Signed CF Flat Likelihood"),
        Patch(facecolor="#dc2626", edgecolor="#b91c1c", alpha=0.38, label=post_lbl),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.9, marker="o", mfc="#10b981", ms=5.5, label=mc_lbl),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.932), ncol=2, fontsize=8.4, frameon=True)
    save_fig(fig, out_name, [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print(f"Saved {out_name}")


def main():
    cons_rep = benchmark_4modes_conservation()
    _, _, all_targets = build_baryon_thermal_design_and_targets()
    f9_hep = load_fig9_midrap_v2_hep()
    rows = build_18_deterministic_runs(f9_hep)

    m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS
    X5 = np.array([r["theta5_eos"] for r in rows])
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()

    def run_subset(targets_sub: list, seed_base: int):
        Y = np.full((len(rows), len(targets_sub)), np.nan)
        E = np.full((len(rows), len(targets_sub)), np.nan)
        for i, r in enumerate(rows):
            for j, t in enumerate(targets_sub):
                cn = r["cent"][t["ck"]][t["section"]][t["sp"]]
                mv, me = cn[t["wtag"]] if t["obs"] == "pair" else (cn[t["obs"]] if t["section"] == "th_int" else cn[t["wtag"]][t["obs"]])
                if mv is not None and me is not None:
                    Y[i, j], E[i, j] = mv, me
        bset = BatchedGPSet(
            [(j, UniversalKriging5DEos(X5, Y[:, j], E[:, j])) for j in range(len(targets_sub)) if np.count_nonzero(np.isfinite(Y[:, j])) >= 12],
            BOUNDS_DT_EOS, np.array([t["exp"] for t in targets_sub]),
            np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets_sub]), np.array([t["omega"] for t in targets_sub]),
        )
        def lp_fn(th: np.ndarray, use_data: bool, use_pr: bool) -> np.ndarray:
            inb = np.all((th >= BOUNDS_DT_EOS[:, 0]) & (th <= BOUNDS_DT_EOS[:, 1]), axis=1)
            out = np.full(len(th), -1e12)
            if not np.any(inb): return out
            tb = th[inb]
            _, _, st1 = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
            _, st2 = eval_esym_batch(tb[:, 2], tb[:, 3], tb[:, 4], ms_g, u_s, ek_s, dk_s)
            st = st1 & st2; ok = np.where(inb)[0][st]
            if len(ok) == 0: return out
            ts = tb[st]; ll = np.zeros(len(ts))
            if use_pr: ll -= 0.5 * np.sum(((ts - CHIEFT_PRIOR_MU[None, :]) / CHIEFT_PRIOR_SD[None, :]) ** 2, axis=1)
            if use_data: ll += bset.log_like(ts)
            out[ok] = ll
            return out
        ch_pr, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, False, True), BOUNDS_DT_EOS, n_steps=1600, burn=500, seed=seed_base)
        ch_fl, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, False), BOUNDS_DT_EOS, n_steps=2200, burn=750, seed=seed_base + 1)
        ch_po, _, _ = run_mcmc_bounds(lambda t: lp_fn(t, True, True),  BOUNDS_DT_EOS, n_steps=2400, burn=850, seed=seed_base + 2)
        return ch_pr, ch_fl, ch_po

    ch_pr, ch_fl_pdt, ch_po_pdt = run_subset(all_targets, 203100)
    dt_targets = [t for t in all_targets if t["sp"] != "p"]
    _, ch_fl_dt, ch_po_dt = run_subset(dt_targets, 203200)

    st_det_pdt, st_det_dt = stat_dict(ch_po_pdt), stat_dict(ch_po_dt)
    ch_mc_pdt = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    ch_mc_dt = np.load(KSYM_DIR / "mcmc5d_ksym_noprotons_post.npy")

    for tag, sd in [("DETERMINISTIC SIGNED CF (Full p+d+t)", st_det_pdt), ("DETERMINISTIC SIGNED CF (Clusters d+t Only)", st_det_dt)]:
        print(f"=== {tag} ===")
        for nm in PARAM_NAMES:
            s = sd[nm]; print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    json.dump({"conservation_4modes": cons_rep, "det_cf_full_pdt": st_det_pdt, "det_cf_noprotons_dt": st_det_dt},
              open(KSYM_DIR / "ksym5d_deterministic_cf_summary.json", "w"), indent=2)

    plot_det_vs_mc_corner(
        ch_pr, ch_fl_pdt, ch_po_pdt, ch_mc_pdt, st_det_pdt,
        "hades_5d_ksym_corner_deterministic_cf.png",
        "5D Pure-EOS Bayesian Inference with DETERMINISTIC Signed Cooper–Frye Integral (Full $p+d+t$, 500 Ev/Cent)\n"
        r"Zero Particlization Noise (`--cf-mode integrate`, $|y_{\rm cm}|<0.10$) vs. $18\times$ Monte Carlo Signed Sampling",
        r"Joint $\chi$EFT + HADES Posterior (Deterministic Signed CF Integral)",
        r"$18\times$ MC Signed Sampling Reference ($p+d+t$)",
    )
    plot_det_vs_mc_corner(
        ch_pr, ch_fl_dt, ch_po_dt, ch_mc_dt, st_det_dt,
        "hades_5d_ksym_corner_deterministic_cf_no_protons.png",
        "5D Pure-EOS Bayesian Inference with DETERMINISTIC Signed CF Integral — IGNORING PROTONS ($d+t$ Only)\n"
        r"Zero Particlization Noise (`--cf-mode integrate`, $|y_{\rm cm}|<0.10$) vs. $18\times$ MC Clusters-Only Reference",
        r"Joint $\chi$EFT + HADES ($d+t$ Only, Deterministic Signed CF Integral)",
        r"$18\times$ MC Signed Sampling ($d+t$ Only Reference)",
    )


if __name__ == "__main__":
    main()
