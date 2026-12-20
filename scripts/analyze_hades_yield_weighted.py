#!/usr/bin/env python3
"""
Analyze Direct GPU QMD + 4D Cooper-Frye Runs Under Nucleon-Number Weighting (A_s * dN_{s,c})
Strictly in Thermal Windows (u_{t0} < 1.0, |y_0| < 0.50):
  - 20-30% Midrapidity v_2(p_T) (EPJA 2023 Fig. 9, |y_cm| < 0.05, u_{t0} < 1.0)
  - Centrality dependence (0-10%..30-40%) of dv_1/dy_0, v_2, and v_2'' = d^2 v_2 / dy_0^2.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, parse_hep_yaml, wmean_err
from hades_thermal_ut0_utils import FIG8_SLICES, OUT_CENT_DIR, SPECIES_INFO, THERM_DIR, U_PROJ
from hades_yield_weight_utils import (
    YW_DIR, extract_fig9_v2_pt_from_kin, fit_hep_slice_yw, fit_rapidity_yw, load_fig9_midrap_v2_hep,
)


def load_blended_per_ev(base_dir: Path, prefix: str, ck: str, alpha_aniso: float):
    sp_l, w_l, pt_l, y0_l, c1_l, c2_l = [], [], [], [], [], []
    tw = []
    if alpha_aniso > 1.0e-4:
        tw.append(("aniso_on", alpha_aniso))
    if (1.0 - alpha_aniso) > 1.0e-4:
        tw.append(("aniso_off", 1.0 - alpha_aniso))
    for an_tag, fac in tw:
        tot_nev = 0
        w_sub = []
        for k in (0, 1):
            fp = base_dir / f"{prefix}_{ck}_s{k}.{an_tag}.ctrp"
            hdr = ctio.read_ctrp_header(str(fp))
            ov = max(1, hdr["oversample"])
            tot_nev += max(1, hdr.get("n_events", 1))
            d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
            sp = d["species_id"]
            keep = (sp == 0) | (sp == 2) | (sp == 6)
            sp, orig = sp[keep], d["origin"][keep]
            px, py, pz, E = d["px"][keep].astype(float), d["py"][keep].astype(float), d["pz"][keep].astype(float), d["E"][keep].astype(float)
            wy = d["weight"][keep].astype(float)
            w = fac * np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy)
            pt = np.hypot(px, py)
            y0 = (0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))) / Y_PROJ
            inv_pt = 1.0 / np.maximum(pt, 1e-12)
            cx, sy = px * inv_pt, py * inv_pt
            sp_l.append(sp); w_sub.append(w); pt_l.append(pt); y0_l.append(y0); c1_l.append(cx); c2_l.append(cx * cx - sy * sy)
        w_l.append(np.concatenate(w_sub) / max(float(tot_nev), 1.0))
    return np.concatenate(sp_l), np.concatenate(w_l), np.concatenate(pt_l), np.concatenate(y0_l), np.concatenate(c1_l), np.concatenate(c2_l)


def analyze_baryon_model(base_dir: Path, prefix: str, alpha_aniso: float, f9_hep: dict) -> Dict[str, Any]:
    res: Dict[str, Any] = {"centrality": {}, "v2_pt_20_30": {}, "baryon_profiles_20_30": {}}
    ut_fine = np.linspace(0.0, 1.50, 31)
    for ck, c_lbl, c_mid in CENT_TAGS:
        sp_a, w_a, pt_a, y0_a, c1_a, c2_a = load_blended_per_ev(base_dir, prefix, ck, alpha_aniso)
        c_out: Dict[str, Any] = {"c_mid": c_mid, "label": c_lbl, "th_int": {}, "fig10_th": {}, "fig9_v2_pt": {}}
        for sname, (sid, A, mass) in SPECIES_INFO.items():
            ms = sp_a == sid
            ut0 = (pt_a / mass) / U_PROJ
            mth = ms & (ut0 >= 0.20) & (ut0 < 1.00)
            s1, es1, v20, ev20, d2, ed2 = fit_rapidity_yw(y0_a[mth], c1_a[mth], c2_a[mth], w_a[mth])
            c_out["th_int"][sname] = {"dv1_dy0": [s1, es1], "v2": [v20, ev20], "d2v2_dy02": [d2, ed2]}

            c_out["fig10_th"][sname] = {}
            wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
            for wtag, plo, phi in wins:
                mw = ms & (pt_a >= plo) & (pt_a < phi)
                fs1, fes1, _, _, fd2, fed2 = fit_rapidity_yw(y0_a[mw], c1_a[mw], c2_a[mw], w_a[mw])
                mid = mw & (np.abs(y0_a) < 0.18)
                fv2, fev2, _ = wmean_err(c2_a[mid], w_a[mid])
                c_out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fes1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

            if ck == "c20_30":
                in_y = ms & (np.abs(y0_a) < 0.50)
                bp = A * np.maximum(w_a, 0.0)
                hut, _ = np.histogram(ut0[in_y], bins=ut_fine, weights=bp[in_y])
                du = ut_fine[1] - ut_fine[0]
                res["baryon_profiles_20_30"][sname] = {
                    "ut0_centers": (0.5 * (ut_fine[:-1] + ut_fine[1:])).tolist(),
                    "adn_dut0_per_ev": (hut / du).tolist(),
                    "baryon_th_tot": float(bp[in_y & (ut0 < 1.0)].sum()),
                }
        if ck == "c20_30":
            c_out["fig9_v2_pt"] = extract_fig9_v2_pt_from_kin(sp_a, w_a, pt_a, y0_a, c2_a, f9_hep)
            for sname, (_, A, mass) in SPECIES_INFO.items():
                rows_pt = []
                for b_i, (pt_c, _, _) in enumerate(f9_hep[sname]):
                    ut_c = (pt_c / mass) / U_PROJ
                    if ut_c < 1.00:
                        mv, me = c_out["fig9_v2_pt"][sname][f"b{b_i:02d}"]
                        rows_pt.append({"pt": float(pt_c), "ut0": float(ut_c), "A": A, "v2": [mv, me]})
                res["v2_pt_20_30"][sname] = rows_pt
        res["centrality"][ck] = c_out
    return res


def main():
    f9_hep = load_fig9_midrap_v2_hep()
    with open(YW_DIR / "reference_baryon_yield_map.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    with open(YW_DIR / "baryon_thermal_bayesian_summary.json", "r", encoding="utf-8") as f:
        bsum = json.load(f)
    with open(THERM_DIR / "best_eos_qmd_metadata.json", "r", encoding="utf-8") as f:
        tmeta = json.load(f)

    # Select active best-fit QMD directory (baryon_best_* if dedicated run present, else closest verified best QMD)
    bmeta_fp = YW_DIR / "baryon_best_eos_qmd_metadata.json"
    if bmeta_fp.exists():
        with open(bmeta_fp, "r", encoding="utf-8") as f:
            bmeta = json.load(f)
        b_dir, p_ext, p_min = YW_DIR, "baryon_best_ext", "baryon_best_min"
    else:
        with open(YW_DIR / "yw_best_eos_qmd_metadata.json", "r", encoding="utf-8") as f:
            ym_raw = json.load(f)
            bmeta = {"baryon_best_ext": ym_raw["yw_best_ext"], "baryon_best_min": ym_raw["yw_best_min"]}
        b_dir, p_ext, p_min = YW_DIR, "yw_best_ext", "yw_best_min"

    models = {
        "baryon_best_ext":     analyze_baryon_model(b_dir,        p_ext,      float(bmeta["baryon_best_ext"]["alpha_aniso"]), f9_hep),
        "baryon_best_ext_iso": analyze_baryon_model(b_dir,        p_ext,      0.0, f9_hep),
        "baryon_best_min":     analyze_baryon_model(b_dir,        p_min,      float(bmeta["baryon_best_min"]["alpha_aniso"]), f9_hep),
        "unw_box_best_ext":    analyze_baryon_model(THERM_DIR,    "best_ext", float(tmeta["best_ext"]["alpha_aniso"]),        f9_hep),
        "chieft":              analyze_baryon_model(OUT_CENT_DIR, "chieft",   1.0, f9_hep),
        "sm":                  analyze_baryon_model(OUT_CENT_DIR, "sm",       1.0, f9_hep),
        "hm":                  analyze_baryon_model(OUT_CENT_DIR, "hm",       1.0, f9_hep),
    }

    print("=== Nucleon-Weighted (A*dN) Thermal (u_t0 < 1, |y_0| < 0.5) Reduced-Chi2 Scorecard ===")
    scorecard = {}
    tbls = ("v2_pt_20_30", "cent_dv1", "cent_v2", "cent_d2v2")
    for mname, mdat in models.items():
        num = {g: 0.0 for g in tbls}; den = {g: 0.0 for g in tbls}
        for t in bsum["targets"]:
            om = float(t["omega"])
            cnode = mdat["centrality"][t["ck"]][t["section"]][t["sp"]]
            mv, me = cnode[t["wtag"]] if t["obs"] == "pair" else (cnode[t["obs"]] if t["section"] == "th_int" else cnode[t["wtag"]][t["obs"]])
            if mv is None:
                continue
            var_tot = t["err"] ** 2 + (0.5 * t["sys"]) ** 2 + (me or 0.0) ** 2
            num[t["table"]] += om * (((mv - t["exp"]) ** 2) / max(var_tot, 1.0e-5))
            den[t["table"]] += om
        sc = {g: float(num[g] / max(den[g], 1e-9)) for g in tbls}
        sc["total"] = float(sum(num.values()) / max(sum(den.values()), 1e-9))
        sc["neff"] = float(sum(den.values()))
        scorecard[mname] = sc
        print(f"  {mname:19s}: v2(pT)={sc['v2_pt_20_30']:5.2f} | dv1_cent={sc['cent_dv1']:5.2f} | "
              f"v2_cent={sc['cent_v2']:5.2f} | v2''_th={sc['cent_d2v2']:5.2f} | COMBINED={sc['total']:5.2f}")

    exp_th_20_30 = {}
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        acc = {"dv1_dy0": [], "v2": [], "d2v2_dy02": []}
        for qstr, _, _ in FIG8_SLICES[sp]:
            if qstr not in h1 or qstr not in h2:
                continue
            s1, es1, v20, ev20, d2, ed2 = fit_hep_slice_yw(h1[qstr], h2[qstr], ref["fig8_y0_prof"][sp][qstr])
            by = max(float(ref["fig8_baryon"][sp][qstr]), 0.0)
            if s1 is not None:
                acc["dv1_dy0"].append((by, s1, es1))
            if v20 is not None:
                acc["v2"].append((by, v20, ev20))
            if d2 is not None:
                acc["d2v2_dy02"].append((by, d2, ed2))
        exp_th_20_30[sp] = {}
        for k, tr in acc.items():
            ws = np.array([b for b, _, _ in tr]); f = ws / ws.sum()
            exp_th_20_30[sp][k] = [float(np.sum(f * np.array([v for _, v, _ in tr]))),
                                   float(math.sqrt(np.sum((f * np.array([e for _, _, e in tr])) ** 2)))]

    with open(YW_DIR / "baryon_thermal_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"baryon_meta": bmeta, "box_meta": tmeta, "scorecard": scorecard,
                   "exp_th_20_30": exp_th_20_30, "models": models}, f)


if __name__ == "__main__":
    main()
