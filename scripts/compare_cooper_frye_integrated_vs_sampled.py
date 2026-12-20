#!/usr/bin/env python3
"""
Compare Deterministic Cooper-Frye Quadrature Integration (--cf-mode integrate & integrate-outward)
against 18x-Oversampled Monte Carlo Particle Sampling (--cf-mode signed) on the IDENTICAL Saved
500-Event 100^3 6D-Wigner Freeze-Out Hypersurfaces (.cfsf) in HADES Au+Au 1.23 AGeV.
"""
from __future__ import annotations

import json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cf_int")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, parse_hep_yaml, save_fig, wmean_err
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import fit_rapidity_yw
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, CKS, CLBLS, CX
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010
from run_hades_5d_ksym_500ev_design import BIN_FP32, BOX_FM, GRID_N, KSYM_DIR, N_FR


def load_integrated_plus_halo(stems: list[str], cf_mode: str, tmpd: Path, include_halo: bool = False) -> dict:
    """Integrate saved .cfsf hypersurfaces deterministically via streaming 100x100 (y_cm, p_T) Fourier grid (<35 MB RAM)."""
    sp_l, w_l, pt_l, y_l, c1_l, c2_l = [], [], [], [], [], []
    sp_id_map = {"p": 0, "d": 2, "t": 6}
    for stem in stems:
        cfsf = KSYM_DIR / f"{stem}.cfsf"
        ctrp_mc = KSYM_DIR / f"{stem}.aniso_on.ctrp"
        out_json = tmpd / f"{stem}.{cf_mode}.json"
        if not (out_json.exists() and out_json.stat().st_size > 64):
            cmd = [
                str(BIN_FP32), "--mode", "qmd", "--in-surface", str(cfsf), "--cf-mode", cf_mode,
                "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
                "--anisotropy", "on", "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}",
                "--min-T-fr", "3.0", "--forbid-alpha-cond", "on",
                "--out-cf-grid", str(out_json),
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        jg = json.load(open(out_json, "r"))
        dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
        dp = (jg["pmax"] - jg["pmin"]) / jg["npt"]
        for sk, sid in sp_id_map.items():
            cells = np.array(jg["species"][sk], dtype=np.float64)
            if len(cells) == 0:
                continue
            yc = jg["ymin"] + (cells[:, 0] + 0.5) * dy
            pc = jg["pmin"] + (cells[:, 1] + 0.5) * dp
            wv = cells[:, 2]
            denom = np.where(np.abs(wv) > 1e-12, wv, 1.0)
            sp_l.append(np.full(len(cells), sid, dtype=np.int16))
            w_l.append(wv / len(stems)); pt_l.append(pc); y_l.append(yc)
            c1_l.append(cells[:, 3] / denom); c2_l.append(cells[:, 4] / denom)

        if include_halo:
            hdr_m = ctio.read_ctrp_header(str(ctrp_mc))
            nev, ov_m = max(1, hdr_m["n_events"]), max(1, hdr_m["oversample"])
            dm = ctio.load_particles(str(ctrp_mc), backend="numpy", kinematics=False, species_names=False)
            sel = (dm["origin"] == 6) & ((dm["species_id"] == 0) | (dm["species_id"] == 2) | (dm["species_id"] == 6))
            if np.any(sel):
                w_u = np.minimum(dm["weight"][sel].astype(np.float64), 1.0 / ov_m) / (nev * len(stems))
                px = dm["px"][sel].astype(np.float64); py = dm["py"][sel].astype(np.float64)
                pz = dm["pz"][sel].astype(np.float64); E = dm["E"][sel].astype(np.float64)
                pt = np.hypot(px, py)
                ycm = 0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))
                inv = 1.0 / np.maximum(pt, 1e-12)
                cx, sy = px * inv, py * inv
                sp_l.append(dm["species_id"][sel]); w_l.append(w_u)
                pt_l.append(pt); y_l.append(ycm); c1_l.append(cx); c2_l.append(cx * cx - sy * sy)
    return {
        "sp": np.concatenate(sp_l), "w": np.concatenate(w_l),
        "pt": np.concatenate(pt_l), "y": np.concatenate(y_l),
        "c1": np.concatenate(c1_l), "c2": np.concatenate(c2_l),
    }


def load_sampled_mc(stems: list[str]) -> dict:
    sp_l, w_l, pt_l, y_l, c1_l, c2_l = [], [], [], [], [], []
    for stem in stems:
        fp = KSYM_DIR / f"{stem}.aniso_on.ctrp"
        hdr = ctio.read_ctrp_header(str(fp))
        nev, ov = max(1, hdr["n_events"]), max(1, hdr["oversample"])
        d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
        sel = (d["species_id"] == 0) | (d["species_id"] == 2) | (d["species_id"] == 6)
        orig = d["origin"][sel]
        wy = d["weight"][sel].astype(np.float64)
        w = np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy) / (nev * len(stems))
        px = d["px"][sel].astype(np.float64); py = d["py"][sel].astype(np.float64)
        pz = d["pz"][sel].astype(np.float64); E = d["E"][sel].astype(np.float64)
        pt = np.hypot(px, py)
        ycm = 0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))
        inv = 1.0 / np.maximum(pt, 1e-12)
        cx, sy = px * inv, py * inv
        sp_l.append(d["species_id"][sel]); w_l.append(w)
        pt_l.append(pt); y_l.append(ycm); c1_l.append(cx); c2_l.append(cx * cx - sy * sy)
    return {
        "sp": np.concatenate(sp_l), "w": np.concatenate(w_l),
        "pt": np.concatenate(pt_l), "y": np.concatenate(y_l),
        "c1": np.concatenate(c1_l), "c2": np.concatenate(c2_l),
    }


def eval_v2_pt(dat: dict, sid: int, pt_edges: np.ndarray, is_deterministic: bool = False):
    m = (dat["sp"] == sid) & (np.abs(dat["y"]) < 0.10)
    xs, ys, es = [], [], []
    for b in range(len(pt_edges) - 1):
        bm = m & (dat["pt"] >= pt_edges[b]) & (dat["pt"] < pt_edges[b + 1])
        w_b = dat["w"][bm]
        w_sum = float(w_b.sum())
        if w_sum <= (1e-9 if is_deterministic else 1e-6):
            continue
        mu = float(np.sum(w_b * dat["c2"][bm]) / w_sum)
        _, err, ne = wmean_err(dat["c2"][bm], w_b)
        if not is_deterministic and (ne < 12 or (err or 0.0) > 0.075):
            continue
        xs.append(0.5 * (pt_edges[b] + pt_edges[b + 1])); ys.append(mu); es.append(0.0 if is_deterministic else (err or 0.0))
    return np.array(xs), np.array(ys), np.array(es)


def eval_vn_y(dat: dict, sid: int, plo: float, phi: float, y_edges: np.ndarray, is_deterministic: bool = False):
    mp = (dat["sp"] == sid) & (dat["pt"] >= plo) & (dat["pt"] < phi)
    xs, v1s, e1s, v2s, e2s = [], [], [], [], []
    for b in range(len(y_edges) - 1):
        yc = 0.5 * (y_edges[b] + y_edges[b + 1])
        ay0, ay1 = sorted([abs(y_edges[b]), abs(y_edges[b + 1])])
        if y_edges[b] * y_edges[b + 1] < 0:
            ym = mp & (np.abs(dat["y"]) <= max(ay0, ay1))
            v1v, v1e = 0.0, 0.0
            _, v2e, n2 = wmean_err(dat["c2"][ym], dat["w"][ym])
            w_s = float(dat["w"][ym].sum())
            v2v = float(np.sum(dat["w"][ym] * dat["c2"][ym]) / w_s) if abs(w_s) > 1e-7 else None
        else:
            ym = mp & (np.abs(dat["y"]) >= ay0) & (np.abs(dat["y"]) < ay1)
            sgn = 1.0 if yc >= 0 else -1.0
            w_s = float(dat["w"][ym].sum())
            _, v1e, n2 = wmean_err(dat["c1"][ym] * np.sign(dat["y"][ym]) * sgn, dat["w"][ym])
            _, v2e, _ = wmean_err(dat["c2"][ym], dat["w"][ym])
            v1v = float(np.sum(dat["w"][ym] * dat["c1"][ym] * np.sign(dat["y"][ym]) * sgn) / w_s) if abs(w_s) > 1e-7 else None
            v2v = float(np.sum(dat["w"][ym] * dat["c2"][ym]) / w_s) if abs(w_s) > 1e-7 else None
        if v2v is None or (not is_deterministic and (n2 < 15 or (v2e or 0.0) > 0.075)):
            continue
        xs.append(yc); v1s.append(v1v); e1s.append(0.0 if is_deterministic else (v1e or 0.0))
        v2s.append(v2v); e2s.append(0.0 if is_deterministic else (v2e or 0.0))
    return np.array(xs), np.array(v1s), np.array(e1s), np.array(v2s), np.array(e2s)


def main():
    tmpd = KSYM_DIR / "cf_int_grids"
    tmpd.mkdir(parents=True, exist_ok=True)
    if True:
        t0 = time.time()
        stems_best_20_30 = ["ksym5d_best_c20_30_s0", "ksym5d_best_c20_30_s1"]
        stems_ks11_20_30 = ["ks11_k246_qm416_m66_l80_ksm54_c20_30_s0", "ks11_k246_qm416_m66_l80_ksm54_c20_30_s1"]

        mc_best = load_sampled_mc(stems_best_20_30)
        int_best = load_integrated_plus_halo(stems_best_20_30, "integrate", tmpd)
        out_best = load_integrated_plus_halo(stems_best_20_30, "integrate-outward", tmpd)
        mc_ks11 = load_sampled_mc(stems_ks11_20_30)
        int_ks11 = load_integrated_plus_halo(stems_ks11_20_30, "integrate", tmpd)

        # Centrality scan (0-10%..30-40%) at ksym5d_best: Sampled vs Signed-Integrated vs Outward-Integrated
        cent_cmp = {m: {s: {"dv1": [], "v2": []} for s in ("p", "d", "t")} for m in ("mc", "int", "out")}
        for ck in CKS:
            sts = [f"ksym5d_best_{ck}_s0", f"ksym5d_best_{ck}_s1"]
            d_map = {
                "mc": load_sampled_mc(sts),
                "int": int_best if ck == "c20_30" else load_integrated_plus_halo(sts, "integrate", tmpd),
                "out": out_best if ck == "c20_30" else load_integrated_plus_halo(sts, "integrate-outward", tmpd),
            }
            for mkey, dat in d_map.items():
                y0 = dat["y"] / Y_PROJ
                for sp, sid in [("p", 0), ("d", 2), ("t", 6)]:
                    mw = (dat["sp"] == sid) & (dat["pt"] >= 0.60) & (dat["pt"] < 0.90)
                    s1, *_ = fit_rapidity_yw(y0[mw], dat["c1"][mw], dat["c2"][mw], dat["w"][mw])
                    mid = mw & (np.abs(dat["y"]) < 0.10)
                    ws = float(dat["w"][mid].sum())
                    v2m = float(np.sum(dat["w"][mid] * dat["c2"][mid]) / ws) if abs(ws) > 1e-8 else np.nan
                    cent_cmp[mkey][sp]["dv1"].append(s1)
                    cent_cmp[mkey][sp]["v2"].append(v2m)

        print(f"Completed deterministic Cooper-Frye integration across all 10 .cfsf surfaces in {time.time()-t0:.1f}s")

        f9_010 = load_hades_v2_pt_ycm010()
        pt_edges = np.round(np.arange(0.24, 1.841, 0.08), 4)  # exact 4 * 0.02 GeV/c multiple (zero rebinning Moire)
        summary = {"yields_20_30_per_ev": {}}
        for sp, sid in [("p", 0), ("d", 2), ("t", 6)]:
            summary["yields_20_30_per_ev"][sp] = {
                "mc_signed": round(float(mc_best["w"][mc_best["sp"] == sid].sum()), 3),
                "cf_integrate_signed": round(float(int_best["w"][int_best["sp"] == sid].sum()), 3),
                "cf_integrate_outward": round(float(out_best["w"][out_best["sp"] == sid].sum()), 3),
            }
        json.dump(summary, open(KSYM_DIR / "cooper_frye_integrated_vs_sampled.json", "w"), indent=2)
        print("20-30% Species Yields per Event:", json.dumps(summary["yields_20_30_per_ev"], indent=2))

        plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.3, "axes.labelsize": 9.5,
                             "figure.facecolor": "white", "axes.facecolor": "white"})
        fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.8))
        fig.subplots_adjust(left=0.058, right=0.988, top=0.855, bottom=0.072, wspace=0.17, hspace=0.26)
        fig.suptitle(
            r"Deterministic Cooper–Frye Quadrature Integration vs. $18\times$ Monte Carlo Particle Sampling on Identical $.{\rm cfsf}$ Surfaces"
            "\n"
            r"HADES Au+Au ($1.23\;A$GeV, 500 QMD Events/Cent, $100^3$ 6D-Wigner HCGF): Eliminating High-$p_T$ Tail Noise & Testing Outward Cut",
            fontsize=11.1, fontweight="bold", y=0.974,
        )

        sp_specs = [("p", 0, 1, "Protons ($p$)", 0.76), ("d", 2, 2, "Deuterons ($d$)", 1.52), ("t", 6, 3, "Tritons ($t$)", 2.28)]
        for ic, (sp, sid, A, sttl, pt_th) in enumerate(sp_specs):
            ax = axes[0, ic]
            pts = np.array(f9_010[sp])[::2]
            ax.errorbar(pts[:, 0], pts[:, 1], yerr=np.maximum(pts[:, 2], 0.003), fmt="o", color="#0f172a",
                        mfc="white", mew=1.45, ms=5.2, capsize=1.8, zorder=8, label=r"HADES $|y_{\rm cm}|<0.10$")
            xm, ym, em = eval_v2_pt(mc_best, sid, pt_edges, False)
            xi, yi, _ = eval_v2_pt(int_best, sid, pt_edges, True)
            xo, yo, _ = eval_v2_pt(out_best, sid, pt_edges, True)
            xk_m, yk_m, ek_m = eval_v2_pt(mc_ks11, sid, pt_edges, False)
            xk_i, yk_i, _ = eval_v2_pt(int_ks11, sid, pt_edges, True)

            ax.fill_between(xm, ym - em, ym + em, color="#dc2626", alpha=0.17, label="5D Best: MC Sampled $\\pm 1\\sigma$")
            ax.plot(xm, ym, color="#dc2626", ls="--", lw=1.35, alpha=0.80)
            ax.plot(xi, yi, color="#dc2626", ls="-", lw=2.45, label="5D Best: Integrated (Signed CF)")
            ax.plot(xo, yo, color="#0284c7", ls=":", lw=1.95, label="5D Best: Integrated ($p^\\mu d\\Sigma_\\mu>0$)")
            ax.fill_between(xk_m, yk_m - ek_m, yk_m + ek_m, color="#7c3aed", alpha=0.13)
            ax.plot(xk_i, yk_i, color="#7c3aed", ls="-.", lw=2.15, label="Low-$m^*$ ks11: Integrated (Signed CF)")
            if pt_th < 1.85:
                ax.axvline(pt_th, color="#16a34a", ls="--", lw=1.1, alpha=0.8)
            ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
            ax.set_title(rf"({chr(97+ic)}) {sttl}: 20–30% $v_2(p_T;\,|y_{{\rm cm}}|<0.10)$", fontweight="bold")
            ax.set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]")
            if ic == 0:
                ax.set_ylabel(r"Midrapidity $v_2(p_T)$")
            ax.set_xlim(0.22, 1.86); ax.set_ylim(-0.32, 0.04); ax.grid(alpha=0.25)

        # (d) High-pT Rapidity Profile v2(y_cm) at 1.15-1.20 GeV/c for Deuterons & Tritons (where MC had noise!)
        ax = axes[1, 0]
        y_ed = np.linspace(-0.70, 0.70, 15)
        for sp_fn, sid, col, mk, slbl in [("deuterons", 2, "#1d4ed8", "s", "Deuterons $1.15<p_T<1.20$"),
                                          ("tritons",   6, "#dc2626", "^", "Tritons $1.15<p_T<1.20$")]:
            for ent in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml"):
                if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == "1.15 - 1.2" and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])
                    ax.errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.4, ms=5.0, zorder=7)
            xm, _, _, v2m, e2m = eval_vn_y(mc_ks11, sid, 1.12, 1.23, y_ed, False)
            xi, _, _, v2i, _ = eval_vn_y(int_ks11, sid, 1.12, 1.23, y_ed, True)
            ax.fill_between(xm, v2m - e2m, v2m + e2m, color=col, alpha=0.16)
            ax.plot(xm, v2m, color=col, ls="--", lw=1.3, alpha=0.80, label=f"{slbl} (MC Sampled)")
            ax.plot(xi, v2i, color=col, ls="-", lw=2.4, label=f"{slbl} (Integrated)")
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.set_xlim(-0.72, 0.72); ax.set_ylim(-0.24, 0.24)
        ax.set_title(r"(d) High-$p_T$ $v_2(y_{\rm cm})$ ($1.15\!-\!1.20$ GeV/$c$): Zero Tail Noise", fontweight="bold")
        ax.set_xlabel(r"Rapidity $y_{\rm cm}$"); ax.set_ylabel(r"$v_2(y_{\rm cm};\,p_T)$")
        ax.legend(fontsize=7.3, loc="upper center"); ax.grid(alpha=0.25)

        # (e) Centrality v2 (0.6 < pT < 0.9 GeV/c, |y_cm| < 0.10): Sampled vs Signed-Int vs Outward-Int
        ax = axes[1, 1]
        sp_map = {"Protons": ("p", "#0f766e", "o"), "Deuterons": ("d", "#1d4ed8", "s"), "Tritons": ("t", "#dc2626", "^")}
        for ent in parse_hep_yaml(HEP_EPJA / "figure_10_v2_centrality.yaml"):
            if "0.6" in ent["qualifiers"]["Pt [GeV/c]"]:
                sk, col, mk = sp_map[ent["qualifiers"]["Particle"]]
                pts = np.array(ent["points"])
                ax.errorbar(pts[:, 0], pts[:, 1], yerr=np.maximum(pts[:, 2], 0.003), fmt=mk, color=col, ms=5.5, capsize=2.0, zorder=6)
                ax.plot(CX, cent_cmp["mc"][sk]["v2"], color=col, ls="--", lw=1.45, alpha=0.85)
                ax.plot(CX, cent_cmp["int"][sk]["v2"], color=col, ls="-", lw=2.35, label=f"{ent['qualifiers']['Particle']}: Signed-Int vs MC")
                ax.plot(CX, cent_cmp["out"][sk]["v2"], color=col, ls=":", lw=1.85, alpha=0.90)
        ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":"); ax.set_xticks(CX); ax.set_xticklabels(CLBLS); ax.set_xlim(0, 40)
        ax.set_title(r"(e) Centrality $v_2$ ($0.6\!<\!p_T\!<\!0.9$): Sampled vs. Integrated", fontweight="bold")
        ax.set_xlabel("HADES Centrality Class"); ax.set_ylabel(r"Midrapidity $v_2$ ($|y_{\rm cm}|<0.10$)")
        ax.legend(fontsize=7.4, loc="lower left"); ax.grid(alpha=0.25)

        # (f) Rapidity Yield dN/dy_cm (20-30%, 5D Best): Sampled vs Signed-Integrated vs Outward-Integrated
        ax = axes[1, 2]
        yb_y = np.round(np.arange(-0.96, 0.961, 0.06), 4); dy_y = yb_y[1] - yb_y[0]; yc_y = 0.5 * (yb_y[:-1] + yb_y[1:])
        for sk, sid, col, lbl in [("p", 0, "#0f766e", "Protons ($p$)"), ("d", 2, "#1d4ed8", "Deuterons ($d$)"), ("t", 6, "#dc2626", "Tritons ($t$)")]:
            hm, _ = np.histogram(mc_best["y"][mc_best["sp"] == sid], bins=yb_y, weights=mc_best["w"][mc_best["sp"] == sid])
            hi, _ = np.histogram(int_best["y"][int_best["sp"] == sid], bins=yb_y, weights=int_best["w"][int_best["sp"] == sid])
            ho, _ = np.histogram(out_best["y"][out_best["sp"] == sid], bins=yb_y, weights=out_best["w"][out_best["sp"] == sid])
            ax.plot(yc_y, hm / dy_y, color=col, ls="--", lw=1.4, alpha=0.82)
            ax.plot(yc_y, hi / dy_y, color=col, ls="-", lw=2.35, label=rf"{lbl}: $N_{{\rm int}}={summary['yields_20_30_per_ev'][sk]['cf_integrate_signed']:.1f}$ (MC ${summary['yields_20_30_per_ev'][sk]['mc_signed']:.1f}$)")
            ax.plot(yc_y, ho / dy_y, color=col, ls=":", lw=1.75, alpha=0.88)
        ax.set_yscale("log"); ax.set_xlim(-0.95, 0.95); ax.set_ylim(0.5, 160.0)
        ax.set_title(r"(f) 20–30% Rapidity Spectra $dN/dy_{\rm cm}$: Exact $(B,Q)$ Match", fontweight="bold")
        ax.set_xlabel(r"Rapidity $y_{\rm cm}$"); ax.set_ylabel(r"$dN / dy_{\rm cm}$ [per event]")
        ax.legend(fontsize=7.3, loc="lower center"); ax.grid(alpha=0.25)

        h_top = [
            Line2D([0], [0], color="#0f172a", marker="o", mfc="white", mew=1.45, ls="none", ms=5.5, label=r"HADES Data"),
            Line2D([0], [0], color="#dc2626", ls="-",  lw=2.45, label=r"5D Best: Deterministic Signed CF Integral (`--cf-mode integrate`)"),
            Line2D([0], [0], color="#dc2626", ls="--", lw=1.45, label=r"5D Best: $18\times$ MC Particle Sampling (`--cf-mode signed` $\pm 1\sigma$)"),
            Line2D([0], [0], color="#0284c7", ls=":",  lw=1.95, label=r"5D Best: Outward Positive-Flux CF Integral ($p^\mu d\Sigma_\mu > 0$)"),
            Line2D([0], [0], color="#7c3aed", ls="-.", lw=2.15, label=r"Clusters Low-$m^*$ (`ks11`): Deterministic Signed CF Integral"),
        ]
        fig.legend(handles=h_top, loc="upper center", bbox_to_anchor=(0.51, 0.924), ncol=3, fontsize=8.0, frameon=True)
        save_fig(fig, "hades_5d_cooper_frye_integrated_vs_sampled.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
        plt.close(fig)
        print("Saved hades_5d_cooper_frye_integrated_vs_sampled.png")


if __name__ == "__main__":
    main()
