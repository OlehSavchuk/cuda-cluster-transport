#!/usr/bin/env python3
"""
Phase-Space Yield-Weighted HADES Au+Au (1.23 AGeV) Flow Extraction & 3D/5D Skyrme Bayesian Inference.

Weights every kinematic bin by its local normalized per-species yield density:
  - Rapidity fits v_1(y_0), v_2(y_0) (|y_0| < 0.50): weighted by (dN_{s,c}/dy_0)(y_0) / sigma_b^2
  - Integrated observables <dv1/dy0>_{dN}, <v2>_{dN}, <v2''>_{dN}: weighted by (dN_{s,c}/du_{t0}) du_{t0}
  - Bayesian GP log-likelihood across ALL HADES Fig. 10 & Fig. 8 slices (no hard p_T cut needed):
    each target j carries Kish-normalized per-species yield weight omega_j proportional to
    Delta N_{s,c}(Delta u_{t0,j}, |y_0|<0.5) / N_s, enforcing exact 1:1:1 species balance (p : d : t)
    while smoothly concentrating weight on each species' thermal blast peak.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, mstar_ratio_from_cmd, parse_hep_yaml, wmean_err
from hades_thermal_ut0_utils import OUT_CENT_DIR, SPECIES_INFO, THERM_DIR, U_PROJ
from run_hades_bayesian_mcmc import BOUNDS as BOUNDS3, DESIGN_DIR, LinearMaternGP
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import (
    BOUNDS5, UniversalKrigingGP5D, build_fast_eos_surrogate, eval_ext_eos_batch, two_term_q0_mev,
)
from run_hades_thermal_ut0_bayesian import run_goodman_weare

YW_DIR = ROOT / "output" / "hades_auau1230_yield_weighted"
ALL_FIG8_SLICES: List[Tuple[str, float, float]] = [
    ("0.35 - 0.4", 0.35, 0.40), ("0.55 - 0.6", 0.55, 0.60), ("0.75 - 0.8", 0.75, 0.80),
    ("0.95 - 1.0", 0.95, 1.00), ("1.15 - 1.2", 1.15, 1.20), ("1.35 - 1.4", 1.35, 1.40),
    ("1.55 - 1.6", 1.55, 1.60), ("1.75 - 1.8", 1.75, 1.80), ("1.95 - 2.0", 1.95, 2.00),
]
Y0_FIT_EDGES = np.linspace(0.0, 0.50, 6)  # 5 folded thermal rapidity bins across |y_0| in [0, 0.50]


def load_ctrp_kin(paths: List[Path]):
    sp_l, w_l, pt_l, y0_l, c1_l, c2_l = [], [], [], [], [], []
    tot_nev = 0
    for fp in paths:
        hdr = ctio.read_ctrp_header(str(fp))
        ov = max(1, hdr["oversample"])
        nev = max(1, hdr.get("n_events", 1))
        tot_nev += nev
        d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
        sp = d["species_id"]
        keep = (sp == 0) | (sp == 2) | (sp == 6)
        sp, orig = sp[keep], d["origin"][keep]
        px, py, pz, E = d["px"][keep].astype(float), d["py"][keep].astype(float), d["pz"][keep].astype(float), d["E"][keep].astype(float)
        wy = d["weight"][keep].astype(float)
        w = np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy)
        pt = np.hypot(px, py)
        y0 = (0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))) / Y_PROJ
        inv_pt = 1.0 / np.maximum(pt, 1e-12)
        cx, sy = px * inv_pt, py * inv_pt
        sp_l.append(sp); w_l.append(w); pt_l.append(pt); y0_l.append(y0); c1_l.append(cx); c2_l.append(cx * cx - sy * sy)
    w_per_ev = np.concatenate(w_l) / max(float(tot_nev), 1.0)
    return np.concatenate(sp_l), w_per_ev, np.concatenate(pt_l), np.concatenate(y0_l), np.concatenate(c1_l), np.concatenate(c2_l)


def load_fig9_midrap_v2_hep() -> Dict[str, List[List[float]]]:
    """Load official HADES EPJA 2023 Fig. 9 midrapidity (-0.05 < y_cm < 0.05) fine-p_T v_2(p_T) tables."""
    out: Dict[str, List[List[float]]] = {}
    for sp, fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        for ent in parse_hep_yaml(HEP_EPJA / f"figure_9_v2_pt_{fn}.yaml"):
            if ent["qualifiers"].get("$y_{cm}$") == "-0.05 - 0.05":
                out[sp] = ent["points"]
                break
    return out


def build_reference_yield_map() -> Dict[str, Any]:
    """Build EoS-ensemble-averaged per-event particle yield dN_{s,c} and nucleon yield A_s * dN_{s,c} in thermal windows."""
    ref: Dict[str, Any] = {"fig10_baryon": {}, "fig8_baryon": {}, "fig8_y0_prof": {}, "fig9_v2_pt_baryon": {}, "cent_th_baryon": {}}
    f9_hep = load_fig9_midrap_v2_hep()
    anchors = [("sm", OUT_CENT_DIR), ("chieft", OUT_CENT_DIR), ("hm", OUT_CENT_DIR), ("best_ext", THERM_DIR)]
    for ck, _, _ in CENT_TAGS:
        ref["fig10_baryon"][ck], ref["cent_th_baryon"][ck] = {}, {}
        acc_tot = {s: 0.0 for s in SPECIES_INFO}
        acc_f10 = {s: {"pt_06_09": 0.0, "pt_15_18": 0.0} for s in SPECIES_INFO}
        acc_f8 = {s: {q: np.zeros(len(Y0_FIT_EDGES) - 1) for q, _, _ in ALL_FIG8_SLICES} for s in SPECIES_INFO}
        acc_f9 = {s: np.zeros(len(f9_hep[s])) for s in SPECIES_INFO}
        for etag, bdir in anchors:
            fps = [bdir / f"{etag}_{ck}_s0.aniso_on.ctrp", bdir / f"{etag}_{ck}_s1.aniso_on.ctrp"]
            sp_a, w_a, pt_a, y0_a, _, _ = load_ctrp_kin(fps)  # w_a is already per-event multiplicity
            in_y = np.abs(y0_a) < 0.50
            in_mid = np.abs(y0_a * Y_PROJ) < 0.075  # midrapidity window scaled to |y_cm| < 0.05 via * (0.05 / 0.075)
            for sname, (sid, A, mass) in SPECIES_INFO.items():
                ut0 = (pt_a / mass) / U_PROJ
                ms_th = (sp_a == sid) & in_y & (ut0 < 1.0)
                ms_y = (sp_a == sid) & in_y
                bp = A * np.maximum(w_a, 0.0)  # Nucleon-number weight A_s * Delta N_i
                acc_tot[sname] += float(bp[ms_th].sum()) / len(anchors)
                acc_f10[sname]["pt_06_09"] += float(bp[ms_y & (pt_a >= 0.60) & (pt_a < 0.90)].sum()) / len(anchors)
                acc_f10[sname]["pt_15_18"] += float(bp[ms_y & (pt_a >= 1.50) & (pt_a < 1.80)].sum()) / len(anchors)
                if ck == "c20_30":
                    for q, plo, phi in ALL_FIG8_SLICES:
                        mp = ms_y & (pt_a >= plo) & (pt_a < phi)
                        hy, _ = np.histogram(np.abs(y0_a[mp]), bins=Y0_FIT_EDGES, weights=bp[mp])
                        acc_f8[sname][q] += hy / len(anchors)
                    ms_mid = (sp_a == sid) & in_mid
                    for b_i, (pt_c, _, _) in enumerate(f9_hep[sname]):
                        mp9 = ms_mid & (pt_a >= pt_c - 0.025) & (pt_a < pt_c + 0.025)
                        acc_f9[sname][b_i] += (0.05 / 0.075) * float(bp[mp9].sum()) / len(anchors)
        for sname in SPECIES_INFO:
            ref["cent_th_baryon"][ck][sname] = acc_tot[sname]
            ref["fig10_baryon"][ck][sname] = acc_f10[sname]
        if ck == "c20_30":
            for sname in SPECIES_INFO:
                ref["fig8_baryon"][sname] = {q: float(acc_f8[sname][q].sum()) for q, _, _ in ALL_FIG8_SLICES}
                ref["fig8_y0_prof"][sname] = {
                    q: (acc_f8[sname][q] / max(float(np.mean(acc_f8[sname][q])), 1e-12)).tolist()
                    for q, _, _ in ALL_FIG8_SLICES
                }
                ref["fig9_v2_pt_baryon"][sname] = acc_f9[sname].tolist()
    return ref


def fit_rapidity_yw(y0: np.ndarray, c1: np.ndarray, c2: np.ndarray, w: np.ndarray, y0_prof: Optional[List[float]] = None):
    """Fit dv1/dy0, v2(0), d^2v2/dy0^2 over |y_0| < 0.50 weighting each y_0 bin by dN/dy_0(y_0) / sigma_b^2."""
    m = np.abs(y0) < 0.50
    if np.count_nonzero(m) < 20:
        return None, None, None, None, None, None
    ay0, vs1, vs2, wm = np.abs(y0[m]), c1[m] * np.sign(y0[m]), c2[m], w[m]
    xb1, yb1, wb1, xb2, yb2, wb2 = [], [], [], [], [], []
    raw_dn = []
    bins_data = []
    for i in range(len(Y0_FIT_EDGES) - 1):
        bm = (ay0 >= Y0_FIT_EDGES[i]) & (ay0 < Y0_FIT_EDGES[i + 1])
        dn = max(float(np.maximum(wm[bm], 0.0).sum()), 0.0) if y0_prof is None else max(float(y0_prof[i]), 1e-6)
        raw_dn.append(dn)
        bins_data.append((0.5 * (Y0_FIT_EDGES[i] + Y0_FIT_EDGES[i + 1]), wmean_err(vs1[bm], wm[bm]), wmean_err(vs2[bm], wm[bm])))
    mean_dn = max(float(np.mean([d for d in raw_dn if d > 0])) if any(d > 0 for d in raw_dn) else 1.0, 1e-12)
    for dn, (xc, (m1, e1, n1), (m2, e2, n2)) in zip(raw_dn, bins_data):
        yw = max(dn / mean_dn, 1e-4)
        if m1 is not None and e1 is not None and n1 >= 5.0 and xc > 0.03:
            xb1.append(xc); yb1.append(m1); wb1.append(yw / (max(e1, 2.0e-3) ** 2))
        if m2 is not None and e2 is not None and n2 >= 5.0:
            xb2.append(xc); yb2.append(m2); wb2.append(yw / (max(e2, 2.5e-3) ** 2))
    s1, es1 = (None, None)
    if len(xb1) >= 3:
        xa = np.asarray(xb1); X = np.column_stack([xa, xa ** 3]); W = np.diag(wb1)
        cov = np.linalg.pinv(X.T @ W @ X); b = cov @ (X.T @ W @ np.asarray(yb1))
        s1, es1 = float(b[0]), float(math.sqrt(max(0.0, cov[0, 0])))
    v20, ev20, d2, ed2 = (None, None, None, None)
    if len(xb2) >= 3:
        xa = np.asarray(xb2); X = np.column_stack([np.ones_like(xa), 0.5 * (xa ** 2)]); W = np.diag(wb2)
        cov = np.linalg.pinv(X.T @ W @ X); b = cov @ (X.T @ W @ np.asarray(yb2))
        v20, ev20 = float(b[0]), float(math.sqrt(max(0.0, cov[0, 0])))
        d2, ed2 = float(b[1]), float(math.sqrt(max(0.0, cov[1, 1])))
    return s1, es1, v20, ev20, d2, ed2


def fit_hep_slice_yw(pts1: List[List[float]], pts2: List[List[float]], y0_prof: List[float]):
    """Fit HADES HEPData Fig. 8 slice over |y_0| < 0.50 weighting each y_0 point by dN/dy_0(y_0) / sigma^2."""
    def interp_yw(y0_abs: np.ndarray) -> np.ndarray:
        idx = np.clip(np.digitize(y0_abs, Y0_FIT_EDGES) - 1, 0, len(y0_prof) - 1)
        w = np.asarray([max(float(y0_prof[i]), 1e-3) for i in idx])
        return w / max(float(np.mean(w)), 1e-9)

    a1 = np.asarray(pts1, dtype=float); m1 = np.abs(a1[:, 0] / Y_PROJ) < 0.50
    s1, es1 = (None, None)
    if np.count_nonzero(m1) >= 3:
        y1 = a1[m1, 0] / Y_PROJ; yw1 = interp_yw(np.abs(y1))
        X1 = np.column_stack([y1, y1 ** 3]); W1 = np.diag(yw1 / (np.maximum(a1[m1, 2], 2.0e-3) ** 2))
        c1 = np.linalg.pinv(X1.T @ W1 @ X1); b1 = c1 @ (X1.T @ W1 @ a1[m1, 1])
        s1, es1 = float(b1[0]), float(math.sqrt(max(0.0, c1[0, 0])))

    a2 = np.asarray(pts2, dtype=float); m2 = np.abs(a2[:, 0] / Y_PROJ) < 0.50
    v20, ev20, d2, ed2 = (None, None, None, None)
    if np.count_nonzero(m2) >= 3:
        y2 = a2[m2, 0] / Y_PROJ; yw2 = interp_yw(np.abs(y2))
        X2 = np.column_stack([np.ones_like(y2), 0.5 * (y2 ** 2)]); W2 = np.diag(yw2 / (np.maximum(a2[m2, 2], 2.0e-3) ** 2))
        c2 = np.linalg.pinv(X2.T @ W2 @ X2); b2 = c2 @ (X2.T @ W2 @ a2[m2, 1])
        v20, ev20 = float(b2[0]), float(math.sqrt(max(0.0, c2[0, 0])))
        if np.count_nonzero(m2) >= 4:
            d2, ed2 = float(b2[1]), float(math.sqrt(max(0.0, c2[1, 1])))
    return s1, es1, v20, ev20, d2, ed2


def extract_fig9_v2_pt_from_kin(sp_a: np.ndarray, w_a: np.ndarray, pt_a: np.ndarray, y0_a: np.ndarray,
                                c2_a: np.ndarray, f9_hep: Dict[str, List[List[float]]]) -> Dict[str, Dict[str, List[Optional[float]]]]:
    """Extract midrapidity (|y_cm| < 0.10) fine-p_T v_2(p_T) across p, d, t."""
    in_mid = np.abs(y0_a * Y_PROJ) < 0.10
    out: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for sname, (sid, _, _) in SPECIES_INFO.items():
        ms = (sp_a == sid) & in_mid
        out[sname] = {}
        for b_i, (pt_c, _, _) in enumerate(f9_hep[sname]):
            mp = ms & (pt_a >= pt_c - 0.025) & (pt_a < pt_c + 0.025)
            v2b, ev2b, ne = wmean_err(c2_a[mp], w_a[mp])
            if ne < 4.0:
                v2b, ev2b = None, None
            out[sname][f"b{b_i:02d}"] = [v2b, ev2b]
    return out


class BatchedGPSet:
    """Vectorized batch evaluator for heterogeneous Universal-Kriging Matern-5/2 GPs grouped by active training size."""
    def __init__(self, idx_gp_pairs: List[Tuple[int, Any]], bounds: np.ndarray, exp_y: np.ndarray, exp_v: np.ndarray, omega: np.ndarray):
        self.bounds = bounds
        self.groups = []
        by_n: Dict[int, List[Tuple[int, Any]]] = {}
        for j, gp in idx_gp_pairs:
            by_n.setdefault(len(gp.X), []).append((j, gp))
        for n_tr, items in by_n.items():
            js = np.array([j for j, _ in items], dtype=int)
            gps = [gp for _, gp in items]
            self.groups.append({
                "X": np.stack([g.X for g in gps], axis=0),             # (G, N, D)
                "ls": np.stack([g.ls for g in gps], axis=0),           # (G, D)
                "sf2": np.array([g.sf2 for g in gps]),                 # (G,)
                "sn2": np.array([g.sn2 for g in gps]),                 # (G,)
                "beta": np.stack([g.beta for g in gps], axis=0),       # (G, D+1)
                "alpha": np.stack([g.alpha for g in gps], axis=0),     # (G, N)
                "K_inv": np.stack([g.K_inv for g in gps], axis=0),     # (G, N, N)
                "KinvH": np.stack([g.K_inv @ g.H for g in gps], axis=0),  # (G, N, D+1)
                "C_beta": np.stack([g.C_beta for g in gps], axis=0),   # (G, D+1, D+1)
                "ey": exp_y[js],
                "ev": exp_v[js],
                "om": omega[js],
            })

    def log_like(self, X_raw_q: np.ndarray) -> np.ndarray:
        Xq = (np.atleast_2d(X_raw_q) - self.bounds[:, 0]) / (self.bounds[:, 1] - self.bounds[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])  # (Q, D+1)
        ll = np.zeros(len(Xq))
        s5_c = math.sqrt(5.0)
        for g in self.groups:
            diff = (Xq[:, None, None, :] - g["X"][None, :, :, :]) / g["ls"][None, :, None, :]  # (Q, G, N, D)
            r2 = np.sum(diff * diff, axis=-1) + 1e-14
            r = np.sqrt(r2)
            s5 = s5_c * r
            Ks = g["sf2"][None, :, None] * (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)  # (Q, G, N)
            mu = np.einsum("qd,gd->qg", Hq, g["beta"]) + np.einsum("qgn,gn->qg", Ks, g["alpha"])
            v_sk = np.maximum(0.0, (g["sf2"] + g["sn2"])[None, :] - np.einsum("qgi,gij,qgj->qg", Ks, g["K_inv"], Ks))
            R = Hq[:, None, :] - np.einsum("qgn,gnd->qgd", Ks, g["KinvH"])
            var = v_sk + np.maximum(0.0, np.einsum("qga,gab,qgb->qg", R, g["C_beta"], R)) + g["ev"][None, :]
            ll -= 0.5 * np.sum(g["om"][None, :] * (((mu - g["ey"][None, :]) ** 2) / var + np.log(var)), axis=1)
        return ll
