#!/usr/bin/env python3
"""
Analyze High-Statistics GPU QMD + 4D Cooper-Frye Runs for the Bayesian Best Equations of State
(best_ext 5D Extended Skyrme, best_min 3D Minimal Skyrme) vs. chiEFT, SM, HM, and Official HADES
Data Strictly in Mass-Scaled Thermal Coordinates (u_t0 < 1.0, |y_0| < 0.5).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, parse_hep_yaml, wmean_err
from hades_thermal_ut0_utils import (
    FIG8_SLICES,
    OUT_CENT_DIR,
    SPECIES_INFO,
    THERM_DIR,
    U_PROJ,
    extract_ctrp_thermal_observables,
    fit_even_v2_and_d2v2_dy02,
    fit_hep_slice_y0,
    fit_odd_dv1_dy0,
)


def load_blended_particles(base_dir: Path, stem_prefix: str, ck: str, alpha_aniso: float):
    """Load 2-stratum pooled CTRP arrays blending Anisotropy ON (weight alpha) and OFF (weight 1 - alpha)."""
    sp_l, w_l, pt_l, y0_l, c1_l, c2_l = [], [], [], [], [], []
    tags_weights = []
    if alpha_aniso > 1.0e-4:
        tags_weights.append(("aniso_on", alpha_aniso))
    if (1.0 - alpha_aniso) > 1.0e-4:
        tags_weights.append(("aniso_off", 1.0 - alpha_aniso))

    for an_tag, factor in tags_weights:
        for k in (0, 1):
            fp = base_dir / f"{stem_prefix}_{ck}_s{k}.{an_tag}.ctrp"
            hdr = ctio.read_ctrp_header(str(fp))
            ov = max(1, hdr["oversample"])
            d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
            sp = d["species_id"]
            keep = (sp == 0) | (sp == 2) | (sp == 6)
            sp, orig = sp[keep], d["origin"][keep]
            px, py, pz, E = d["px"][keep].astype(float), d["py"][keep].astype(float), d["pz"][keep].astype(float), d["E"][keep].astype(float)
            wy = d["weight"][keep].astype(float)
            w = factor * np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy)
            pt = np.hypot(px, py)
            y0 = (0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))) / Y_PROJ
            inv_pt = 1.0 / np.maximum(pt, 1e-12)
            cx, sy = px * inv_pt, py * inv_pt
            sp_l.append(sp); w_l.append(w); pt_l.append(pt); y0_l.append(y0)
            c1_l.append(cx); c2_l.append(cx * cx - sy * sy)

    return (
        np.concatenate(sp_l), np.concatenate(w_l), np.concatenate(pt_l),
        np.concatenate(y0_l), np.concatenate(c1_l), np.concatenate(c2_l),
    )


def analyze_model_full(base_dir: Path, prefix: str, alpha_aniso: float) -> Dict[str, dict]:
    """Extract centrality curves, u_t0 in [0, 1] curves, and y_0 in [-0.5, 0.5] profiles."""
    res: Dict[str, dict] = {"centrality": {}, "ut0_20_30": {}, "y0_20_30": {}}
    matched_slices = {
        "p": [("ut0_050", 0.33, 0.42, "0.35 - 0.4"), ("ut0_077", 0.53, 0.62, "0.55 - 0.6")],
        "d": [("ut0_050", 0.72, 0.83, "0.75 - 0.8"), ("ut0_077", 1.12, 1.23, "1.15 - 1.2")],
        "t": [("ut0_050", 1.11, 1.24, "1.15 - 1.2"), ("ut0_077", 1.70, 1.85, "1.75 - 1.8")],
    }
    ut_edges = np.linspace(0.12, 1.00, 10)  # 9 bins of width ~0.098 across u_t0 in [0.12, 1.00]
    y0_edges = np.linspace(-0.50, 0.50, 11)  # 10 bins across y_0 in [-0.50, +0.50]

    for ck, c_lbl, c_mid in CENT_TAGS:
        sp_a, w_a, pt_a, y0_a, c1_a, c2_a = load_blended_particles(base_dir, prefix, ck, alpha_aniso)
        c_out = {"c_mid": c_mid, "label": c_lbl, "fig10_th": {}, "ut0_matched": {}, "fig8_th": {}}
        for sname, (sid, A, mass) in SPECIES_INFO.items():
            ms = sp_a == sid
            ut0 = (pt_a / mass) / U_PROJ
            # Matched mass-scaled thermal peak u_t0 in [0.35, 0.80]
            mm = ms & (ut0 >= 0.35) & (ut0 < 0.80)
            s1, e1 = fit_odd_dv1_dy0(y0_a[mm], c1_a[mm], w_a[mm], 0.50)
            v20, ev20, d2v2, ed2v2 = fit_even_v2_and_d2v2_dy02(y0_a[mm], c2_a[mm], w_a[mm], 0.50)
            c_out["ut0_matched"][sname] = {"dv1_dy0": [s1, e1], "v2": [v20, ev20], "d2v2_dy02": [d2v2, ed2v2]}

            c_out["fig10_th"][sname] = {}
            wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
            for wtag, plo, phi in wins:
                mw = ms & (pt_a >= plo) & (pt_a < phi)
                fs1, fe1 = fit_odd_dv1_dy0(y0_a[mw], c1_a[mw], w_a[mw], 0.50)
                mid = mw & (np.abs(y0_a) < 0.18)
                fv2, fev2, _ = wmean_err(c2_a[mid], w_a[mid])
                _, _, fd2, fed2 = fit_even_v2_and_d2v2_dy02(y0_a[mw], c2_a[mw], w_a[mw], 0.50)
                c_out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fe1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

            if ck == "c20_30":
                c_out["fig8_th"][sname] = {}
                for qstr, plo, phi in FIG8_SLICES[sname]:
                    mw = ms & (pt_a >= plo) & (pt_a < phi)
                    fs1, fe1 = fit_odd_dv1_dy0(y0_a[mw], c1_a[mw], w_a[mw], 0.50)
                    fv2, fev2, fd2, fed2 = fit_even_v2_and_d2v2_dy02(y0_a[mw], c2_a[mw], w_a[mw], 0.50)
                    c_out["fig8_th"][sname][qstr] = {"dv1_dy0": [fs1, fe1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}
                # 1. Continuous u_t0 in [0.12, 1.0] profiles strictly inside |y_0| < 0.5
                ut_rows = []
                for b in range(len(ut_edges) - 1):
                    ulo, uhi = ut_edges[b], ut_edges[b + 1]
                    uc = 0.5 * (ulo + uhi)
                    mb = ms & (ut0 >= ulo) & (ut0 < uhi)
                    bs1, be1 = fit_odd_dv1_dy0(y0_a[mb], c1_a[mb], w_a[mb], 0.50)
                    bv2_fit, bev2_fit, bd2, bed2 = fit_even_v2_and_d2v2_dy02(y0_a[mb], c2_a[mb], w_a[mb], 0.50)
                    # Exact HADES Fig. 9 rapidity windows (|y_cm|<0.05 => |y_0|<0.068; 0.15<|y_cm|<0.25 => 0.203<|y_0|<0.338)
                    m_y005 = mb & (np.abs(y0_a) < (0.065 / Y_PROJ))
                    v2_f9, ev2_f9, _ = wmean_err(c2_a[m_y005], w_a[m_y005])
                    m_y020 = mb & (np.abs(y0_a) >= (0.14 / Y_PROJ)) & (np.abs(y0_a) < (0.26 / Y_PROJ))
                    v1_f9, ev1_f9, _ = wmean_err(c1_a[m_y020] * np.sign(y0_a[m_y020]), w_a[m_y020])
                    ut_rows.append({
                        "ut0": float(uc),
                        "dv1_dy0": [bs1, be1],
                        "v2_0": [bv2_fit, bev2_fit],
                        "d2v2_dy02": [bd2, bed2],
                        "v2_fig9": [v2_f9, ev2_f9],
                        "v1_fig9_y027": [v1_f9, ev1_f9],
                    })
                res["ut0_20_30"][sname] = ut_rows

                # 2. y_0 in [-0.50, +0.50] profiles at matched u_t0 ~ 0.50 and u_t0 ~ 0.77
                res["y0_20_30"][sname] = {}
                for stag, plo, phi, hep_q in matched_slices[sname]:
                    mp = ms & (pt_a >= plo) & (pt_a < phi)
                    s1_f, _ = fit_odd_dv1_dy0(y0_a[mp], c1_a[mp], w_a[mp], 0.50)
                    v20_f, _, d2_f, _ = fit_even_v2_and_d2v2_dy02(y0_a[mp], c2_a[mp], w_a[mp], 0.50)
                    pts_y = []
                    for b in range(len(y0_edges) - 1):
                        ylo, yhi = y0_edges[b], y0_edges[b + 1]
                        yc = 0.5 * (ylo + yhi)
                        # Exact symmetric Au+Au reflection folding: v1(-y0) = -v1(y0), v2(-y0) = +v2(y0)
                        alo, ahi = min(abs(ylo), abs(yhi)), max(abs(ylo), abs(yhi))
                        mf = mp & (np.abs(y0_a) >= alo - 1e-9) & (np.abs(y0_a) < ahi + 1e-9)
                        sgn_bin = 1.0 if yc >= 0.0 else -1.0
                        v1_fold = c1_a[mf] * np.sign(y0_a[mf]) * sgn_bin
                        v1b, ev1b, _ = wmean_err(v1_fold, w_a[mf])
                        v2b, ev2b, _ = wmean_err(c2_a[mf], w_a[mf])
                        pts_y.append({"y0": float(yc), "v1": [v1b, ev1b], "v2": [v2b, ev2b]})
                    res["y0_20_30"][sname][stag] = {
                        "hep_qualifier": hep_q,
                        "fit": {"dv1_dy0": s1_f, "v2_0": v20_f, "d2v2_dy02": d2_f},
                        "bins": pts_y,
                    }
        res["centrality"][ck] = c_out
    return res


def main():
    with open(THERM_DIR / "best_eos_qmd_metadata.json", "r", encoding="utf-8") as f:
        bmeta = json.load(f)
    al_ext = float(bmeta["best_ext"]["alpha_aniso"])
    al_min = float(bmeta["best_min"]["alpha_aniso"])

    models = {
        "best_ext":     analyze_model_full(THERM_DIR,    "best_ext", al_ext),
        "best_ext_iso": analyze_model_full(THERM_DIR,    "best_ext", 0.0),
        "best_min":     analyze_model_full(THERM_DIR,    "best_min", al_min),
        "chieft":       analyze_model_full(OUT_CENT_DIR, "chieft",   1.0),
        "sm":           analyze_model_full(OUT_CENT_DIR, "sm",       1.0),
        "hm":           analyze_model_full(OUT_CENT_DIR, "hm",       1.0),
    }

    with open(THERM_DIR / "thermal_bayesian_summary.json", "r", encoding="utf-8") as f:
        tsum = json.load(f)

    print("=== Reduced-Chi2/N Scorecard on Strictly Thermal (u_t0 < 1.0, |y_0| < 0.5) HADES Targets ===")
    scorecard = {}
    for mname, mdat in models.items():
        chi_by = {"dv1": [], "v2": [], "d2v2": []}
        for t in tsum["targets"]:
            ck, sec, sp, wtag, obs = t["ck"], t["section"], t["sp"], t["wtag"], t["obs"]
            node = mdat["centrality"][ck][sec][sp] if sec == "ut0_matched" else mdat["centrality"][ck][sec][sp][wtag]
            mv, me = node[obs]
            if mv is None:
                continue
            var_tot = t["err"] ** 2 + (t["sys"] * 0.5) ** 2 + (me or 0.0) ** 2
            chi_by[t["group"]].append(((mv - t["exp"]) ** 2) / max(var_tot, 1.0e-5))
        all_c = chi_by["dv1"] + chi_by["v2"] + chi_by["d2v2"]
        sc = {
            "dv1": float(np.mean(chi_by["dv1"])),
            "v2": float(np.mean(chi_by["v2"])),
            "d2v2": float(np.mean(chi_by["d2v2"])),
            "total": float(np.mean(all_c)),
            "n_pts": len(all_c),
        }
        scorecard[mname] = sc
        print(f"  {mname:13s}: chi2/N(dv1/dy0)={sc['dv1']:5.2f} | chi2/N(v2)={sc['v2']:5.2f} | "
              f"chi2/N(d2v2/dy0^2)={sc['d2v2']:5.2f} | COMBINED={sc['total']:5.2f} (N={sc['n_pts']})")

    out_bundle = {"metadata": bmeta, "scorecard": scorecard, "models": models}
    with open(THERM_DIR / "thermal_best_eos_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out_bundle, f)


if __name__ == "__main__":
    main()
