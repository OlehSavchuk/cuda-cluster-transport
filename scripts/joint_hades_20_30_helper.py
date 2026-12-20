#!/usr/bin/env python3
"""
Helper to construct exact apples-to-apples HADES Au+Au 1.23 AGeV (20-30% Centrality)
points and differential profiles for direct overlay on the FOPI (1.0, 1.2, 1.5 AGeV)
excitation-function and differential flow figures:
  1. Thermal directed-flow profile v1(y0) & slope dv1/dy0|_{y0=0} over 0.40 <= u_{t0} < 1.15
     from HADES EPJ A 59, 80 (2023) Fig. 8 triple-differential slices + 18-EoS Det. CF grids.
  2. Thermal midrapidity elliptic flow v2(u_{t0}) (|y_cm| < 0.10, u_{t0} < 1.0) and
     mean <v2> over 0.45 <= u_{t0} <= 0.85 from HADES Figs. 8 & 9 + 18-EoS Det. CF grids.
"""
from __future__ import annotations

import json, math
import numpy as np
from hades_eos_utils import HEP_EPJA, Y_PROJ, parse_hep_yaml
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from plot_hades_5d_noprotons_observables import load_hades_v2_pt_ycm010
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d, run_single_cfsf_grid


def fit_cubic_v1_slope(pts: list[dict]) -> tuple[float, float]:
    sel = [p for p in pts if 0.02 < abs(float(p["y0"])) < 0.50]
    y0 = np.array([float(p["y0"]) for p in sel], dtype=float)
    v1 = np.array([float(p["v1"]) for p in sel], dtype=float)
    er = np.maximum(np.array([float(p["err"]) for p in sel], dtype=float), 0.006)
    X = np.column_stack([y0, y0 ** 3])
    W = np.diag(1.0 / (er ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ v1)
    return float(beta[0]), float(math.sqrt(max(cov[0, 0], 1e-6)))


def _load_c20_30_grid(rtag: str) -> tuple[dict, dict]:
    jgs = [json.load(open(run_single_cfsf_grid(f"{rtag}_c20_30_s{k}", "integrate", 1))) for k in (0, 1)]
    jg0 = jgs[0]
    sp_acc = {}
    for sp in ("p", "d", "t"):
        acc = {}
        for jg in jgs:
            for iy, ip, w, wc1, wc2 in jg["species"][sp]:
                key = (int(iy), int(ip))
                prev = acc.get(key)
                if prev is None:
                    acc[key] = [w / 2.0, wc1 / 2.0, wc2 / 2.0]
                else:
                    prev[0] += w / 2.0; prev[1] += wc1 / 2.0; prev[2] += wc2 / 2.0
        sp_acc[sp] = np.array([[k[0], k[1], v[0], v[1], v[2]] for k, v in acc.items()], dtype=np.float64)
    return jg0, sp_acc


def build_hades_20_30_multienergy_bridge(rows_hades: list) -> dict:
    rtags = [r["name"] for r in rows_hades]
    grids = {rt: _load_c20_30_grid(rt) for rt in rtags}
    jg_ref, ref_sp = grids["chieft"]
    dy = (jg_ref["ymax"] - jg_ref["ymin"]) / jg_ref["ny"]
    dp = (jg_ref["pmax"] - jg_ref["pmin"]) / jg_ref["npt"]

    out = {"exp_v1_y0": {}, "exp_v1_slope": {}, "sim_v1_y0": {rt: {} for rt in rtags},
           "sim_v1_slope": {rt: {} for rt in rtags}, "exp_v2_ut0": {}, "exp_v2_mean": {},
           "sim_v2_ut0": {rt: {} for rt in rtags}, "sim_v2_mean": {rt: {} for rt in rtags}}

    # 1. HADES 20-30% v1(y0) & dv1/dy0 over 0.40 <= u_{t0} < 1.15 using Fig. 8 slices weighted by ref yield
    fn_map = {"p": "protons", "d": "deuterons", "t": "tritons"}
    for sp, fn in fn_map.items():
        mass = SPECIES_INFO[sp][2]
        p_scale = mass * U_PROJ
        ents = parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{fn}.yaml")
        slices = []
        for e in ents:
            ptok = e["qualifiers"].get("$p_{t}$ [GeV/c]", "")
            if "-" not in ptok:
                continue
            plo, phi = [float(x) for x in ptok.split("-")]
            ut_mid = (0.5 * (plo + phi)) / p_scale
            if 0.37 <= ut_mid < 1.15:
                pts_by_ay = {}
                for ycm, v1, err in e["points"]:
                    ay = round(abs(float(ycm)), 2)
                    if ay < 0.05 or ay > 0.72:
                        continue
                    v_pos = float(v1) if float(ycm) > 0 else -float(v1)
                    pts_by_ay.setdefault(ay, []).append((v_pos, max(float(err), 0.005)))
                sym_map = {}
                for ay, lst in pts_by_ay.items():
                    ws = [1.0 / (s[1] ** 2) for s in lst]
                    sym_map[ay] = (sum(w * s[0] for w, s in zip(ws, lst)) / sum(ws), (1.0 / sum(ws)) ** 0.5)
                slices.append((plo, phi, sym_map))

        r_ref = ref_sp[sp]
        yc_r = jg_ref["ymin"] + (r_ref[:, 0] + 0.5) * dy
        pc_r = jg_ref["pmin"] + (r_ref[:, 1] + 0.5) * dp
        ays = sorted({ay for _, _, sm in slices for ay in sm.keys()})
        exp_pts = []
        slice_weights = {}
        for ay in ays:
            num, var_num, w_tot = 0.0, 0.0, 0.0
            for s_i, (plo, phi, sm) in enumerate(slices):
                if ay not in sm:
                    continue
                ov_p = box_overlap_1d(pc_r - 0.5 * dp, pc_r + 0.5 * dp, plo, phi)
                ov_y = (box_overlap_1d(yc_r - 0.5 * dy, yc_r + 0.5 * dy, ay - 0.05, ay + 0.05) +
                        box_overlap_1d(-yc_r - 0.5 * dy, -yc_r + 0.5 * dy, ay - 0.05, ay + 0.05))
                w_ref = float(np.sum(ov_p * ov_y * r_ref[:, 2]))
                if w_ref <= 1e-6:
                    continue
                slice_weights[(ay, s_i)] = w_ref
                num += w_ref * sm[ay][0]
                var_num += (w_ref * sm[ay][1]) ** 2
                w_tot += w_ref
            if w_tot > 0:
                v_m, e_m = num / w_tot, math.sqrt(var_num) / w_tot
                y0_v = ay / Y_PROJ
                exp_pts.append({"y0": -y0_v, "v1": -v_m, "err": e_m})
                exp_pts.append({"y0": +y0_v, "v1": +v_m, "err": e_m})
        exp_pts.sort(key=lambda d: d["y0"])
        out["exp_v1_y0"][sp] = exp_pts
        out["exp_v1_slope"][sp] = list(fit_cubic_v1_slope(exp_pts))

        for rt in rtags:
            jg, sp_d = grids[rt]
            rr = sp_d[sp]
            yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy
            pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
            sim_pts = []
            for ay in ays:
                num_s, den_s = 0.0, 0.0
                for s_i, (plo, phi, sm) in enumerate(slices):
                    w_ref = slice_weights.get((ay, s_i), 0.0)
                    if w_ref <= 0.0:
                        continue
                    ov_p = box_overlap_1d(pc - 0.5 * dp, pc + 0.5 * dp, plo, phi)
                    ov_pos = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, ay - 0.05, ay + 0.05)
                    ov_mir = box_overlap_1d(-yc - 0.5 * dy, -yc + 0.5 * dy, ay - 0.05, ay + 0.05)
                    ws_loc = float(np.sum(ov_p * (ov_pos + ov_mir) * rr[:, 2]))
                    if ws_loc > 1e-6:
                        v1_loc = float(np.sum(ov_p * (ov_pos - ov_mir) * rr[:, 3]) / ws_loc)
                        num_s += w_ref * v1_loc
                        den_s += w_ref
                if den_s > 0:
                    y0_v = ay / Y_PROJ
                    v_s = num_s / den_s
                    e_ref = next(p["err"] for p in exp_pts if abs(p["y0"] - y0_v) < 1e-6)
                    sim_pts.append({"y0": -y0_v, "v1": -v_s, "err": e_ref})
                    sim_pts.append({"y0": +y0_v, "v1": +v_s, "err": e_ref})
            sim_pts.sort(key=lambda d: d["y0"])
            out["sim_v1_y0"][rt][sp] = [[p["y0"], p["v1"]] for p in sim_pts]
            s1_s, _ = fit_cubic_v1_slope(sim_pts)
            out["sim_v1_slope"][rt][sp] = [s1_s, 0.006]

    # 2. HADES 20-30% midrapidity v2(u_{t0}) (|y_cm| < 0.10, u_{t0} < 1.0) & <v2> over 0.45 <= u_{t0} <= 0.85
    f9_y010 = load_hades_v2_pt_ycm010()
    for sp in ("p", "d", "t"):
        mass = SPECIES_INFO[sp][2]
        p_scale = mass * U_PROJ
        pts_u = []
        for b_i, (pt_c, v_ex, e_ex) in enumerate(f9_y010[sp]):
            ut_c = pt_c / p_scale
            if 0.24 <= ut_c < 0.99:
                pts_u.append((b_i, ut_c, v_ex, max(e_ex, 0.0035)))
        out["exp_v2_ut0"][sp] = [[u, v, e] for _, u, v, e in pts_u]
        sel_m = [(b_i, u, v, e) for b_i, u, v, e in pts_u if 0.45 <= u <= 0.86]
        w_ex = np.array([1.0 / (e ** 2) for _, _, _, e in sel_m])
        out["exp_v2_mean"][sp] = [float(np.sum(w_ex * np.array([v for _, _, v, _ in sel_m])) / np.sum(w_ex)),
                                  float(1.0 / math.sqrt(np.sum(w_ex)))]
        for r in rows_hades:
            rt = r["name"]
            f9_sim = r["cent"]["c20_30"]["fig9_v2_pt"][sp]
            out["sim_v2_ut0"][rt][sp] = [f9_sim.get(f"b{b_i:02d}", [None, None]) for b_i, *_ in pts_u]
            vs, ws = [], []
            for idx_m, (b_i, *_) in enumerate(sel_m):
                vv, _ = f9_sim.get(f"b{b_i:02d}", [None, None])
                if vv is not None:
                    vs.append(vv); ws.append(float(w_ex[idx_m]))
            out["sim_v2_mean"][rt][sp] = [float(np.average(vs, weights=ws)) if ws else np.nan, 0.0045]
    return out
