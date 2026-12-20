#!/usr/bin/env python3
"""
Analyze HADES Au+Au sqrt(s_NN) = 2.42 GeV (1.23 AGeV) QMD + 4D Cooper-Frye CTRP outputs
across 4 centralities (0-10%, 10-20%, 20-30%, 30-40%), 2 EOS (SM, HM), and 2 anisotropy
modes (Pratt-Torrieri ON vs Isotropic OFF), and pair with official HADES HEPData
(EPJ A 59, 80 (2023) [ins2132332] and PRL 125, 262301 (2020) [ins1797626]).
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, ELAB_GEV, HEP_EPJA, HEP_PRL, MN, P_LAB, Y_PROJ, parse_hep_yaml, wmean_err

OUT_DIR = ROOT / "output" / "hades_auau1230_centrality"

SPECIES_MAP = {"p": 0, "d": 2, "t": 6}
GLAUBER_EPS2 = {"c00_10": 0.121, "c10_20": 0.235, "c20_30": 0.325, "c30_40": 0.401}
GLAUBER_EPS4 = {"c00_10": 0.124, "c10_20": 0.183, "c20_30": 0.250, "c30_40": 0.323}


def load_pooled_cent(eos_tag: str, c_tag: str, aniso: str):
    """Load and concatenate the 2 equal-b^2 CTRP strata for one (EOS, centrality, aniso)."""
    sp_l, w_l, wy_l, pt_l, y_l, c1_l, c2_l, c3_l, c4_l = [], [], [], [], [], [], [], [], []
    n_ev_tot = 0
    for k in (0, 1):
        fp = OUT_DIR / f"{eos_tag}_{c_tag}_s{k}.{aniso}.ctrp"
        hdr = ctio.read_ctrp_header(str(fp))
        d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
        n_ev_tot += hdr["n_events"]
        ov = max(1, hdr["oversample"])
        sp = d["species_id"]
        keep = (sp == 0) | (sp == 2) | (sp == 6) | (sp == 7) | (sp == 8) | ((sp >= 28) & (sp <= 30))
        sp = sp[keep]
        orig = d["origin"][keep]
        px = d["px"][keep].astype(np.float64)
        py = d["py"][keep].astype(np.float64)
        pz = d["pz"][keep].astype(np.float64)
        E = d["E"][keep].astype(np.float64)
        w_yld = d["weight"][keep].astype(np.float64)
        # Prevent un-oversampled dilute-halo reweighting outliers (origin==6, w>>1) from creating 300x variance spikes in high-pT flow bins
        w = np.where(orig == 6, np.minimum(w_yld, 1.0 / ov), w_yld)
        pt = np.hypot(px, py)
        ycm = 0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))
        inv_pt = 1.0 / np.maximum(pt, 1e-12)
        cx, sy = px * inv_pt, py * inv_pt
        c1 = cx
        c2 = cx * cx - sy * sy
        c3 = cx * (cx * cx - 3.0 * sy * sy)
        c4 = c2 * c2 - (2.0 * cx * sy) ** 2
        sp_l.append(sp); w_l.append(w); wy_l.append(w_yld); pt_l.append(pt); y_l.append(ycm)
        c1_l.append(c1); c2_l.append(c2); c3_l.append(c3); c4_l.append(c4)
    return {
        "n_ev_eff": n_ev_tot,
        "sp": np.concatenate(sp_l), "w": np.concatenate(w_l), "w_yld": np.concatenate(wy_l),
        "pt": np.concatenate(pt_l), "y": np.concatenate(y_l),
        "c1": np.concatenate(c1_l), "c2": np.concatenate(c2_l),
        "c3": np.concatenate(c3_l), "c4": np.concatenate(c4_l),
    }


def odd_slope_dyp(y_arr: np.ndarray, vn_arr: np.ndarray, w_arr: np.ndarray, y_max: float = 0.50):
    """Fit odd harmonic v_n(y') = a1*y' + a3*(y')^3 using antisymmetrized y' = y_cm / Y_PROJ."""
    m = (np.abs(y_arr) > 0.02) & (np.abs(y_arr) <= y_max)
    if np.count_nonzero(m) < 25:
        return None, None
    yp = np.abs(y_arr[m]) / Y_PROJ
    vs = vn_arr[m] * np.sign(y_arr[m])
    w = w_arr[m]
    # Bin into 10 |y'| bins first for stable weighted least squares with signed CF weights
    edges = np.linspace(0.02 / Y_PROJ, y_max / Y_PROJ, 11)
    xb, yb, eb = [], [], []
    for i in range(10):
        bm = (yp >= edges[i]) & (yp < edges[i + 1])
        mu, err, ne = wmean_err(vs[bm], w[bm])
        if mu is not None and ne >= 8.0 and err is not None:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(mu)
            eb.append(max(err, 2e-3))
    if len(xb) < 3:
        return None, None
    X = np.column_stack([np.array(xb), np.array(xb) ** 3])
    W = np.diag(1.0 / (np.array(eb) ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ np.array(yb))
    return float(beta[0]), float(math.sqrt(max(0.0, cov[0, 0])))


def even_curv_dyp2(y_arr: np.ndarray, v2_arr: np.ndarray, w_arr: np.ndarray, y_max: float = 0.62):
    """Fit even harmonic v_2(y') = v_20 + 0.5 * (d^2 v_2 / dy'^2)|_{y'=0} * (y')^2 using folded |y'| = |y_cm| / Y_PROJ."""
    m = np.abs(y_arr) <= y_max
    if np.count_nonzero(m) < 30:
        return None, None
    yp = np.abs(y_arr[m]) / Y_PROJ
    v2 = v2_arr[m]
    w = w_arr[m]
    edges = np.linspace(0.0, y_max / Y_PROJ, 9)
    xb, yb, eb = [], [], []
    for i in range(8):
        bm = (yp >= edges[i]) & (yp < edges[i + 1])
        mu, err, ne = wmean_err(v2[bm], w[bm])
        if mu is not None and ne >= 10.0 and err is not None:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(mu)
            eb.append(max(err, 2.5e-3))
    if len(xb) < 4:
        return None, None
    xb_a = np.array(xb)
    X = np.column_stack([np.ones_like(xb_a), 0.5 * (xb_a ** 2)])
    W = np.diag(1.0 / (np.array(eb) ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ np.array(yb))
    return float(beta[1]), float(math.sqrt(max(0.0, cov[1, 1])))


def fit_hep_curv_dyp2(pts_list, y_max: float = 0.62):
    pts = np.array(pts_list)
    m = np.abs(pts[:, 0]) <= y_max
    if np.count_nonzero(m) < 4:
        return None, None
    yp = pts[m, 0] / Y_PROJ
    X = np.column_stack([np.ones_like(yp), 0.5 * (yp ** 2)])
    W = np.diag(1.0 / (np.maximum(pts[m, 2], 2.0e-3) ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ pts[m, 1])
    return float(beta[1]), float(math.sqrt(max(0.0, cov[1, 1])))


def extract_hades_exp_d2v2(y_max: float = 0.62):
    """Extract official HADES 20-30% d^2 v_2 / dy'^2 from EPJA Fig. 8 (pt_low, pt_high) and PRL Fig. 3 (pt_mid)."""
    exp = {}
    h3 = parse_hep_yaml(HEP_PRL / "figure_3_v2_y.yaml")
    for sp_k, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        exp[sp_k] = {}
        h8 = parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")
        for ent in h8:
            if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == "0.75 - 0.8":
                exp[sp_k]["pt_low"] = list(fit_hep_curv_dyp2(ent["points"], y_max))
        pts_hi = []
        for ent in h8:
            if ent["qualifiers"].get("$p_{t}$ [GeV/c]") in ("1.55 - 1.6", "1.75 - 1.8"):
                pts_hi.extend(ent["points"])
        if pts_hi:
            exp[sp_k]["pt_high"] = list(fit_hep_curv_dyp2(pts_hi, y_max))
        for ent in h3:
            if ent["qualifiers"].get("Particle") == sp_k:
                exp[sp_k]["pt_mid"] = list(fit_hep_curv_dyp2(ent["points"], y_max))
    return exp


def analyze_all():
    models = {}
    pt_wins_fig10 = [("pt_low", 0.60, 0.90), ("pt_mid", 1.00, 1.50), ("pt_high", 1.50, 1.80)]
    y_bins_1d = np.linspace(-0.75, 0.75, 16)  # 15 bins of width 0.10 matching HADES Fig. 8!
    pt_bins_1d = np.linspace(0.20, 2.00, 19)  # 18 bins of width 0.10 GeV/c
    pt_slices_3d = [(0.32, 0.43, "0.35 - 0.4"), (0.52, 0.63, "0.55 - 0.6"),
                    (0.72, 0.83, "0.75 - 0.8"), (0.92, 1.03, "0.95 - 1.0"),
                    (1.12, 1.23, "1.15 - 1.2"), (1.32, 1.43, "1.35 - 1.4"),
                    (1.52, 1.63, "1.55 - 1.6")]
    y_slices_3d = [(0.00, 0.12, "|y|<0.05"), (0.13, 0.27, "0.15<|y|<0.25"),
                   (0.33, 0.47, "0.35<|y|<0.45"), (0.53, 0.67, "0.55<|y|<0.65")]

    for eos in ("sm", "hm", "chieft"):
        for aniso in ("aniso_on", "aniso_off"):
            mkey = f"{eos}_{aniso}"
            models[mkey] = {"centrality": {}, "profiles": {}, "triple_20_30": {}}
            for c_tag, c_lbl, c_mid in CENT_TAGS:
                dat = load_pooled_cent(eos, c_tag, aniso)
                c_res = {"c_mid": c_mid, "label": c_lbl, "yields": {}, "fig10": {}}
                for sname, sid in [("p", 0), ("d", 2), ("t", 6), ("3He", 7), ("4He", 8), ("pi-", 28), ("pi+", 30)]:
                    c_res["yields"][sname] = float(np.sum(dat["w_yld"][dat["sp"] == sid]) / dat["n_ev_eff"])

                prof_c = {}
                for sname, sid in SPECIES_MAP.items():
                    ms = dat["sp"] == sid
                    pt_s, y_s, w_s = dat["pt"][ms], dat["y"][ms], dat["w"][ms]
                    c1_s, c2_s, c3_s, c4_s = dat["c1"][ms], dat["c2"][ms], dat["c3"][ms], dat["c4"][ms]

                    c_res["fig10"][sname] = {}
                    for ptag, plo, phi in pt_wins_fig10:
                        mp = (pt_s >= plo) & (pt_s < phi)
                        s1, e1 = odd_slope_dyp(y_s[mp], c1_s[mp], w_s[mp], y_max=0.52)
                        s3, e3 = odd_slope_dyp(y_s[mp], c3_s[mp], w_s[mp], y_max=0.52)
                        c2v, ec2v = even_curv_dyp2(y_s[mp], c2_s[mp], w_s[mp], y_max=0.62)
                        mmid = mp & (np.abs(y_s) < 0.14)
                        v2m, e2m, _ = wmean_err(c2_s[mmid], w_s[mmid])
                        v4m, e4m, _ = wmean_err(c4_s[mmid], w_s[mmid])
                        c_res["fig10"][sname][ptag] = {
                            "dv1_dyp": [s1, e1], "dv3_dyp": [s3, e3],
                            "v2": [v2m, e2m], "d2v2_dyp2": [c2v, ec2v], "v4": [v4m, e4m],
                            "v2_eps2": [v2m / GLAUBER_EPS2[c_tag] if v2m is not None else None,
                                        e2m / GLAUBER_EPS2[c_tag] if e2m is not None else None],
                            "d2v2_dyp2_eps2": [c2v / GLAUBER_EPS2[c_tag] if c2v is not None else None,
                                               ec2v / GLAUBER_EPS2[c_tag] if ec2v is not None else None],
                            "v4_eps22": [v4m / (GLAUBER_EPS2[c_tag] ** 2) if v4m is not None else None,
                                         e4m / (GLAUBER_EPS2[c_tag] ** 2) if e4m is not None else None],
                        }

                    # 1D profiles across centrality (PRL cut: 1.0 < pt < 1.5 for vn(y), |y|<0.15 for v2(pt)), +-y folded
                    vy_l, v2p_l = [], []
                    mp_prl = (pt_s >= 1.0) & (pt_s < 1.5)
                    for b in range(len(y_bins_1d) - 1):
                        yc = 0.5 * (y_bins_1d[b] + y_bins_1d[b + 1])
                        ay_lo, ay_hi = sorted([abs(y_bins_1d[b]), abs(y_bins_1d[b + 1])])
                        if y_bins_1d[b] * y_bins_1d[b + 1] < 0:
                            ym = mp_prl & (np.abs(y_s) <= max(ay_lo, ay_hi))
                            v1v, v1e = 0.0, 0.0
                            v2v, v2e, n1 = wmean_err(c2_s[ym], w_s[ym])
                        else:
                            ym = mp_prl & (np.abs(y_s) >= ay_lo) & (np.abs(y_s) < ay_hi)
                            sgn = 1.0 if yc >= 0 else -1.0
                            v1v, v1e, n1 = wmean_err(c1_s[ym] * np.sign(y_s[ym]) * sgn, w_s[ym])
                            v2v, v2e, _ = wmean_err(c2_s[ym], w_s[ym])
                        if v2v is not None and n1 >= 25:
                            vy_l.append([yc, v1v, v1e, v2v, v2e])
                    for b in range(len(pt_bins_1d) - 1):
                        pm = (np.abs(y_s) < 0.15) & (pt_s >= pt_bins_1d[b]) & (pt_s < pt_bins_1d[b + 1])
                        pc = 0.5 * (pt_bins_1d[b] + pt_bins_1d[b + 1])
                        v2v, v2e, n2 = wmean_err(c2_s[pm], w_s[pm])
                        v4v, v4e, _ = wmean_err(c4_s[pm], w_s[pm])
                        if v2v is not None and n2 >= 25:
                            v2p_l.append([pc, v2v, v2e, v4v, v4e])
                    prof_c[sname] = {"vn_y_pt10_15": vy_l, "v24_pt_midy": v2p_l}

                    if c_tag == "c20_30":
                        td_y, td_pt = {}, {}
                        for plo, phi, plbl in pt_slices_3d:
                            rows = []
                            mp3 = (pt_s >= plo) & (pt_s < phi)
                            for b in range(len(y_bins_1d) - 1):
                                yc = 0.5 * (y_bins_1d[b] + y_bins_1d[b + 1])
                                # Fold +-y symmetry for 2x precision: v1 odd, v2 even!
                                ay_lo, ay_hi = sorted([abs(y_bins_1d[b]), abs(y_bins_1d[b + 1])])
                                if y_bins_1d[b] * y_bins_1d[b + 1] < 0:
                                    ym = mp3 & (np.abs(y_s) <= max(ay_lo, ay_hi))
                                    v1v, v1e = 0.0, 0.0
                                    v2v, v2e, n2 = wmean_err(c2_s[ym], w_s[ym])
                                else:
                                    ym = mp3 & (np.abs(y_s) >= ay_lo) & (np.abs(y_s) < ay_hi)
                                    sgn = 1.0 if yc >= 0 else -1.0
                                    v1v, v1e, n2 = wmean_err(c1_s[ym] * np.sign(y_s[ym]) * sgn, w_s[ym])
                                    v2v, v2e, _ = wmean_err(c2_s[ym], w_s[ym])
                                if v2v is not None and n2 >= 25:
                                    rows.append([yc, v1v, v1e, v2v, v2e])
                            td_y[plbl] = rows

                        for ylo, yhi, ylbl in y_slices_3d:
                            rows = []
                            my3 = (np.abs(y_s) >= ylo) & (np.abs(y_s) < yhi)
                            for b in range(len(pt_bins_1d) - 1):
                                pc = 0.5 * (pt_bins_1d[b] + pt_bins_1d[b + 1])
                                pm = my3 & (pt_s >= pt_bins_1d[b]) & (pt_s < pt_bins_1d[b + 1])
                                # HADES Fig. 9 shows v1(pt) for negative y_cm slices (<0 => v1<0) & positive (>0 => v1>0); store positive-rapidity sign v1*sgn(y)
                                v1v, v1e, n2 = wmean_err(c1_s[pm] * np.sign(y_s[pm]), w_s[pm])
                                v2v, v2e, _ = wmean_err(c2_s[pm], w_s[pm])
                                v4v, v4e, _ = wmean_err(c4_s[pm], w_s[pm])
                                if v2v is not None and n2 >= 25:
                                    rows.append([pc, v1v, v1e, v2v, v2e, v4v, v4e])
                            td_pt[ylbl] = rows
                        models[mkey]["triple_20_30"][sname] = {"by_pt_vs_y": td_y, "by_y_vs_pt": td_pt}

                models[mkey]["centrality"][c_tag] = c_res
                models[mkey]["profiles"][c_tag] = prof_c

    out_json = OUT_DIR / "hades_analysis_summary.json"
    json.dump({"y_proj": Y_PROJ, "exp_d2v2_20_30": extract_hades_exp_d2v2(0.62), "models": models}, open(out_json, "w"), indent=2)
    print(f"Wrote {out_json} ({out_json.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    analyze_all()
