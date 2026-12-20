#!/usr/bin/env python3
"""
Thermal-Window Mass-Scaled (u_t0 < 1.0, |y_0| < 0.5) Bayesian EOS Analysis for HADES Au+Au 1.23 AGeV.

Coordinates:
  y_0  = y_cm / y_proj                     (|y_0| < 0.5  <=>  |y_cm| < 0.370)
  u_t0 = (p_T / m_A) / sinh(y_proj)        (u_t0 < 1.0   <=>  p_T / A < 0.760 GeV/c)

Re-extracts dv1/dy_0|_{y_0=0}, v_2|_{y_0=0}, and v_2'' = d^2 v_2 / dy_0^2|_{y_0=0} strictly inside
(u_t0 < 1.0, |y_0| < 0.5) across all 42 microscopic 5D GPU QMD+4D-CF design runs (192 CTRP tables)
and official HADES HEPData (EPJ A 59, 80 (2023) Figs. 8, 9, 10), then runs 3D Minimal-Skyrme and
5D Extended-Skyrme Universal-Kriging GP + Ensemble MCMC to determine the thermal-window Best EOS.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, mstar_ratio_from_cmd, parse_hep_yaml, wmean_err
from run_hades_bayesian_mcmc import BOUNDS as BOUNDS3, DESIGN_DIR, LinearMaternGP
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import (
    BOUNDS5,
    UniversalKrigingGP5D,
    build_fast_eos_surrogate,
    eval_ext_eos_batch,
    two_term_q0_mev,
)

OUT_CENT_DIR = ROOT / "output" / "hades_auau1230_centrality"
THERM_DIR = ROOT / "output" / "hades_auau1230_thermal_best"

U_PROJ = math.sinh(Y_PROJ)  # 0.80946
SPECIES_INFO = {
    "p": (0, 1, 0.938272088),
    "d": (2, 2, 1.875612942),
    "t": (6, 3, 2.808921132),
}

# HADES EPJA Fig. 8 narrow p_T slices [GeV/c] strictly satisfying bin-center u_t0 < 1.0 for each species
FIG8_SLICES = {
    "p": [("0.35 - 0.4", 0.32, 0.43), ("0.55 - 0.6", 0.52, 0.63)],
    "d": [("0.35 - 0.4", 0.32, 0.43), ("0.55 - 0.6", 0.52, 0.63), ("0.75 - 0.8", 0.72, 0.83),
          ("0.95 - 1.0", 0.92, 1.03), ("1.15 - 1.2", 1.12, 1.23), ("1.35 - 1.4", 1.32, 1.43)],
    "t": [("0.55 - 0.6", 0.52, 0.63), ("0.75 - 0.8", 0.72, 0.83), ("0.95 - 1.0", 0.92, 1.03),
          ("1.15 - 1.2", 1.12, 1.23), ("1.35 - 1.4", 1.32, 1.43), ("1.55 - 1.6", 1.52, 1.63),
          ("1.75 - 1.8", 1.72, 1.83), ("1.95 - 2.0", 1.92, 2.03)],
}


def fit_odd_dv1_dy0(y0: np.ndarray, c1: np.ndarray, w: np.ndarray, y0_max: float = 0.50) -> Tuple[Optional[float], Optional[float]]:
    """Weighted antisymmetrized fit v_1(y_0) = s_1 * y_0 + s_3 * y_0^3 strictly inside |y_0| < y0_max."""
    m = (np.abs(y0) > 0.025) & (np.abs(y0) < y0_max)
    if np.count_nonzero(m) < 20:
        return None, None
    ay0 = np.abs(y0[m])
    vs = c1[m] * np.sign(y0[m])
    wm = w[m]
    edges = np.linspace(0.025, y0_max, 8)
    xb, yb, eb = [], [], []
    for i in range(len(edges) - 1):
        bm = (ay0 >= edges[i]) & (ay0 < edges[i + 1])
        mu, err, ne = wmean_err(vs[bm], wm[bm])
        if mu is not None and err is not None and ne >= 6.0:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(mu)
            eb.append(max(err, 2.0e-3))
    if len(xb) < 3:
        return None, None
    xa = np.asarray(xb)
    X = np.column_stack([xa, xa ** 3])
    W = np.diag(1.0 / (np.asarray(eb) ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ np.asarray(yb))
    return float(beta[0]), float(math.sqrt(max(0.0, cov[0, 0])))


def fit_even_v2_and_d2v2_dy02(
    y0: np.ndarray, c2: np.ndarray, w: np.ndarray, y0_max: float = 0.50
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Weighted folded quadratic fit v_2(y_0) = v_{2,0} + 0.5 * v_2'' * y_0^2 strictly inside |y_0| < y0_max."""
    m = np.abs(y0) < y0_max
    if np.count_nonzero(m) < 24:
        return None, None, None, None
    ay0 = np.abs(y0[m])
    v2 = c2[m]
    wm = w[m]
    edges = np.linspace(0.0, y0_max, 7)
    xb, yb, eb = [], [], []
    for i in range(len(edges) - 1):
        bm = (ay0 >= edges[i]) & (ay0 < edges[i + 1])
        mu, err, ne = wmean_err(v2[bm], wm[bm])
        if mu is not None and err is not None and ne >= 7.0:
            xb.append(0.5 * (edges[i] + edges[i + 1]))
            yb.append(mu)
            eb.append(max(err, 2.5e-3))
    if len(xb) < 3:
        return None, None, None, None
    xa = np.asarray(xb)
    X = np.column_stack([np.ones_like(xa), 0.5 * (xa ** 2)])
    W = np.diag(1.0 / (np.asarray(eb) ** 2))
    cov = np.linalg.pinv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ np.asarray(yb))
    return (
        float(beta[0]), float(math.sqrt(max(0.0, cov[0, 0]))),
        float(beta[1]), float(math.sqrt(max(0.0, cov[1, 1]))),
    )


def fit_hep_slice_y0(pts_v1: List[List[float]], pts_v2: List[List[float]], y0_max: float = 0.50):
    """Fit HADES HEPData Fig. 8 slice (dv1/dy0, v2(0), d^2v2/dy0^2) strictly using bins with |y_0| < y0_max."""
    a1 = np.asarray(pts_v1, dtype=float)
    m1 = np.abs(a1[:, 0] / Y_PROJ) < y0_max
    y0_1 = a1[m1, 0] / Y_PROJ
    X1 = np.column_stack([y0_1, y0_1 ** 3])
    W1 = np.diag(1.0 / (np.maximum(a1[m1, 2], 2.0e-3) ** 2))
    cov1 = np.linalg.pinv(X1.T @ W1 @ X1)
    b1 = cov1 @ (X1.T @ W1 @ a1[m1, 1])

    a2 = np.asarray(pts_v2, dtype=float)
    m2 = np.abs(a2[:, 0] / Y_PROJ) < y0_max
    y0_2 = a2[m2, 0] / Y_PROJ
    X2 = np.column_stack([np.ones_like(y0_2), 0.5 * (y0_2 ** 2)])
    W2 = np.diag(1.0 / (np.maximum(a2[m2, 2], 2.0e-3) ** 2))
    cov2 = np.linalg.pinv(X2.T @ W2 @ X2)
    b2 = cov2 @ (X2.T @ W2 @ a2[m2, 1])
    return (
        float(b1[0]), float(math.sqrt(max(0.0, cov1[0, 0]))),
        float(b2[0]), float(math.sqrt(max(0.0, cov2[0, 0]))),
        float(b2[1]), float(math.sqrt(max(0.0, cov2[1, 1]))),
    )


def extract_ctrp_thermal_observables(paths: List[Path], is_20_30: bool) -> Dict[str, dict]:
    """Extract thermal-window (u_t0 < 1.0, |y_0| < 0.5) observables from one or more pooled CTRP files."""
    sp_l, w_l, pt_l, y0_l, c1_l, c2_l = [], [], [], [], [], []
    for fp in paths:
        hdr = ctio.read_ctrp_header(str(fp))
        ov = max(1, hdr["oversample"])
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
        sp_l.append(sp); w_l.append(w); pt_l.append(pt); y0_l.append(y0)
        c1_l.append(cx); c2_l.append(cx * cx - sy * sy)

    sp_a, w_a, pt_a, y0_a = np.concatenate(sp_l), np.concatenate(w_l), np.concatenate(pt_l), np.concatenate(y0_l)
    c1_a, c2_a = np.concatenate(c1_l), np.concatenate(c2_l)

    out: Dict[str, dict] = {"fig10_th": {}, "ut0_matched": {}, "fig8_th": {}}
    for sname, (sid, A, mass) in SPECIES_INFO.items():
        ms = sp_a == sid
        ut0 = (pt_a / mass) / U_PROJ
        # 1. Matched mass-scaled thermal peak window: u_t0 in [0.35, 0.80] (p_T/A in [0.27, 0.61] GeV/c)
        mm = ms & (ut0 >= 0.35) & (ut0 < 0.80)
        s1, e1 = fit_odd_dv1_dy0(y0_a[mm], c1_a[mm], w_a[mm], 0.50)
        v20, ev20, d2v2, ed2v2 = fit_even_v2_and_d2v2_dy02(y0_a[mm], c2_a[mm], w_a[mm], 0.50)
        out["ut0_matched"][sname] = {"dv1_dy0": [s1, e1], "v2": [v20, ev20], "d2v2_dy02": [d2v2, ed2v2]}

        # 2. HADES Fig. 10 windows strictly keeping u_t0 < 1.0 (0.6-0.9 for p,d,t; plus 1.5-1.8 ONLY for t where u_t0=0.73)
        out["fig10_th"][sname] = {}
        wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
        for wtag, plo, phi in wins:
            mw = ms & (pt_a >= plo) & (pt_a < phi)
            fs1, fe1 = fit_odd_dv1_dy0(y0_a[mw], c1_a[mw], w_a[mw], 0.50)
            mid = mw & (np.abs(y0_a) < 0.18)
            fv2, fev2, _ = wmean_err(c2_a[mid], w_a[mid])
            _, _, fd2, fed2 = fit_even_v2_and_d2v2_dy02(y0_a[mw], c2_a[mw], w_a[mw], 0.50)
            out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fe1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

        # 3. 20-30% Fig. 8 narrow thermal slices (all u_t0 < 1.0, |y_0| < 0.5)
        if is_20_30:
            out["fig8_th"][sname] = {}
            for qstr, plo, phi in FIG8_SLICES[sname]:
                mw = ms & (pt_a >= plo) & (pt_a < phi)
                fs1, fe1 = fit_odd_dv1_dy0(y0_a[mw], c1_a[mw], w_a[mw], 0.50)
                fv2, fev2, fd2, fed2 = fit_even_v2_and_d2v2_dy02(y0_a[mw], c2_a[mw], w_a[mw], 0.50)
                out["fig8_th"][sname][qstr] = {"dv1_dy0": [fs1, fe1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}
    return out
