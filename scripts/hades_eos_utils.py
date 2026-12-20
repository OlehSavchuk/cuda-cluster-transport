#!/usr/bin/env python3
"""
Shared Nuclear-Matter EOS, HEPData Parsing, and Signed-Weight Statistical Utilities
for HADES Au+Au sqrt(s_NN) = 2.42 GeV (1.23 AGeV) Transport & Bayesian Inference Studies.

Consolidates:
  - Covariant Gale-Bertsch-Das Gupta MDI Fermi-sphere quadrature (vectorized 3D NumPy)
  - Relativistic Landau effective mass m*_0/m_N <-> C_md mapping at saturation density rho_0
  - Analytical 2-term and 4-term Extended Skyrme (K_0, Q_0) calibration & supra-saturation stability
  - Isovector symmetry-energy (E_sym, L) -> (gamma_sym, C_md,iso, S_pot) calibration
  - Exact Horvitz-Thompson ratio variance estimator for signed Cooper-Frye & halo particle weights
  - Official HEPData YAML parser and portable figure-export helper
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
HEP_EPJA = ROOT / "scripts" / "hades_hepdata_2400" / "epja2023"
HEP_PRL = ROOT / "scripts" / "hades_hepdata_2400" / "prl2020"

HBARC: float = 0.1973269804
MN: float = 0.93891875434
RHO0: float = 0.160
LAM_DEFAULT: float = 0.560

ELAB_GEV: float = 1.230
P_LAB: float = math.sqrt((MN + ELAB_GEV) ** 2 - MN * MN)
Y_PROJ: float = 0.25 * math.log((MN + ELAB_GEV + P_LAB) / (MN + ELAB_GEV - P_LAB))  # 0.73993

CENT_TAGS: List[Tuple[str, str, float]] = [
    ("c00_10", "0-10%", 5.0),
    ("c10_20", "10-20%", 15.0),
    ("c20_30", "20-30%", 25.0),
    ("c30_40", "30-40%", 35.0),
]


def pair_fmd(pF1: float, pF2: float, lam_gev: float = LAM_DEFAULT) -> float:
    """Vectorized 16x16x16 relativistic covariant MDI Fermi-sphere pair form factor <inv_gamma / (1 + q_T^2/Lambda^2)>."""
    if pF1 <= 1.0e-12 or pF2 <= 1.0e-12:
        return 1.0
    r = (np.arange(16) + 0.5) / 16.0
    w = 3.0 * r * r / 16.0
    p1, p2 = pF1 * r, pF2 * r
    e1, e2 = np.sqrt(MN ** 2 + p1 ** 2), np.sqrt(MN ** 2 + p2 ** 2)
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    psum = p1[:, None, None] ** 2 + p2[None, :, None] ** 2
    two_p1p2_mu = 2.0 * p1[:, None, None] * p2[None, :, None] * mu[None, None, :]
    q2 = np.maximum(0.0, psum - two_p1p2_mu - (e1[:, None, None] - e2[None, :, None]) ** 2)
    s12 = np.maximum(1.0e-12, (e1[:, None, None] + e2[None, :, None]) ** 2 - (psum + two_p1p2_mu))
    inv_gam = np.sqrt(s12) / (e1[:, None, None] + e2[None, :, None])
    return float(np.sum((w[:, None, None] * w[None, :, None] / 16.0) * inv_gam / (1.0 + q2 / (lam_gev ** 2))))


def ekin_fermi(pF: float) -> float:
    """Average relativistic kinetic energy <sqrt(m_N^2 + p^2) - m_N> [GeV] over a Fermi sphere of radius pF."""
    if pF <= 1.0e-12:
        return 0.0
    q = (np.arange(32) + 0.5) * (pF / 32.0)
    return float(3.0 * np.sum(q ** 2 * (np.sqrt(MN ** 2 + q ** 2) - MN) * (pF / 32.0)) / (pF ** 3))


def e_kmp_snm(u: float, cmd_gev: float, lam_gev: float = LAM_DEFAULT) -> float:
    """Symmetric nuclear matter kinetic + covariant MDI energy per nucleon [GeV] at reduced density u = rho / rho_0."""
    if u <= 1.0e-12:
        return 0.0
    pF = HBARC * (1.5 * math.pi ** 2 * RHO0 * u) ** (1.0 / 3.0)
    return ekin_fermi(pF) + 0.5 * cmd_gev * u * pair_fmd(pF, pF, lam_gev)


def cmd_from_mstar_ratio(mstar_ratio: float, lam_gev: float = LAM_DEFAULT) -> float:
    """Solve isoscalar MDI coupling C_md [GeV] from relativistic Landau effective mass m*(p_F)/m_N at rho_0."""
    pF = HBARC * (1.5 * math.pi ** 2 * RHO0) ** (1.0 / 3.0)
    EF = math.sqrt(MN ** 2 + pF ** 2)
    q = (np.arange(48) + 0.5) * (pF / 48.0)
    Eq = np.sqrt(MN ** 2 + q ** 2)
    wq = 3.0 * ((q / pF) ** 2) / 48.0
    mu = -1.0 + 2.0 * (np.arange(32) + 0.5) / 32.0

    def u_unit(pt: float) -> float:
        Et = math.sqrt(MN ** 2 + pt ** 2)
        qT2 = np.maximum(0.0, pt ** 2 + q[:, None] ** 2 - 2.0 * pt * q[:, None] * mu[None, :] - (Et - Eq[:, None]) ** 2)
        return float(np.sum(wq * np.mean(1.0 / (1.0 + qT2 / (lam_gev ** 2)), axis=1)))

    dp = 1.0e-4
    du_dp = (u_unit(pF + dp) - u_unit(pF - dp)) / (2.0 * dp)
    return float((1.0 / (mstar_ratio * MN) - 1.0 / EF) * (pF / du_dp))


def mstar_ratio_from_cmd(cmd_gev: float, lam_gev: float = LAM_DEFAULT) -> float:
    """Evaluate m*(p_F)/m_N at saturation density rho_0 from C_md [GeV]."""
    pF = HBARC * (1.5 * math.pi ** 2 * RHO0) ** (1.0 / 3.0)
    EF = math.sqrt(MN ** 2 + pF ** 2)
    c_ref = cmd_from_mstar_ratio(0.75, lam_gev)
    slope = (1.0 / (0.75 * MN) - 1.0 / EF) / c_ref
    return float(1.0 / (MN * (1.0 / EF + cmd_gev * slope)))


def solve_extended_skyrme_coeffs(
    K0_mev: float, Q0_mev: float, cmd_gev: float, lam_gev: float = LAM_DEFAULT
) -> Tuple[float, float, float, float]:
    """Return (c1, c2, c3, c4) [GeV] in e_sk(u) = c1*u + c2*u^(4/3) + c3*u^2 + c4*u^3 matching (E_0=-16 MeV, P_0=0, K_0, Q_0)."""
    h = 2.0e-3
    em2, em1, e0, ep1, ep2 = [e_kmp_snm(1.0 + k * h, cmd_gev, lam_gev) for k in (-2, -1, 0, 1, 2)]
    d1 = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h)
    d2 = (-ep2 + 16.0 * ep1 - 30.0 * e0 + 16.0 * em1 - em2) / (12.0 * h * h)
    d3 = (ep2 - 2.0 * ep1 + 2.0 * em1 - em2) / (2.0 * h ** 3)
    r0, r1 = -0.0160 - e0, -d1
    r2, r3 = (K0_mev * 1.0e-3) / 9.0 - d2, (Q0_mev * 1.0e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4
    return c1, c2, c3, c4


def check_supra_stability(K0_mev: float, Q0_mev: float, cmd_gev: float, lam_gev: float = LAM_DEFAULT) -> bool:
    """Verify thermodynamic stability dP_SNM/du > 0 across u in [1.02, 3.10]."""
    c1, c2, c3, c4 = solve_extended_skyrme_coeffs(K0_mev, Q0_mev, cmd_gev, lam_gev)
    us = np.linspace(1.02, 3.10, 28)
    es = np.array([e_kmp_snm(float(u), cmd_gev, lam_gev) + c1 * u + c2 * (u ** (4.0 / 3.0)) + c3 * u * u + c4 * (u ** 3) for u in us])
    ps = (us[:-1] ** 2) * np.diff(es) / np.diff(us)
    return bool(np.all(np.diff(ps) > 2.0e-4))


def solve_symmetry_at_cmd(L_mev: float, cmd_gev: float = -0.102, lam_gev: float = LAM_DEFAULT) -> Tuple[float, float, float]:
    """Calibrate (esym_mev, c_iso_mev, gamma_sym) for target symmetry slope L [MeV] along the chiEFT -> SM nuclear line."""
    esym_mev = 31.70 + ((34.08 - 31.70) / (92.99 - 59.80)) * (L_mev - 59.80)
    c_iso_mev = float(np.clip(8.0 * (92.99 - L_mev) / (92.99 - 59.80), -2.0, 11.0))
    c_iso = c_iso_mev * 1.0e-3

    def esym_kmp(u: float) -> float:
        d0 = 0.02
        vals = []
        for dlt in (d0, 0.0):
            fn, fp = 0.5 * (1.0 + dlt), 0.5 * (1.0 - dlt)
            pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fn) ** (1.0 / 3.0)
            pFp = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fp) ** (1.0 / 3.0)
            e = fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp)
            e += 0.5 * u * (
                (cmd_gev + c_iso) * (fn * fn * pair_fmd(pFn, pFn, lam_gev) + fp * fp * pair_fmd(pFp, pFp, lam_gev))
                + 2.0 * (cmd_gev - c_iso) * fn * fp * pair_fmd(pFn, pFp, lam_gev)
            )
            vals.append(e)
        return (vals[0] - vals[1]) / (d0 * d0)

    h = 1.0e-3
    ek0_mev = esym_kmp(1.0) * 1.0e3
    Lk_mev = 3.0 * ((esym_kmp(1.0 + h) - esym_kmp(1.0 - h)) / (2.0 * h)) * 1.0e3
    spot_mev = max(1.0, esym_mev - ek0_mev)
    gamma_sym = float(np.clip((L_mev - Lk_mev) / (3.0 * spot_mev), 0.08, 2.40))
    return esym_mev, c_iso_mev, gamma_sym


def esym_kmp_mev(u: float, cmd_gev: float, c_iso_gev: float = 0.0, lam_gev: float = LAM_DEFAULT) -> float:
    """Kinetic + covariant isoscalar/isovector MDI symmetry energy [MeV] at reduced density u = n_B / n_0."""
    if u <= 1.0e-12:
        return 0.0
    d0 = 0.02
    vals = []
    for dlt in (d0, 0.0):
        fn, fp = 0.5 * (1.0 + dlt), 0.5 * (1.0 - dlt)
        pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fn) ** (1.0 / 3.0)
        pFp = HBARC * (3.0 * math.pi ** 2 * RHO0 * u * fp) ** (1.0 / 3.0)
        e = fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp)
        e += 0.5 * u * (
            (cmd_gev + c_iso_gev) * (fn * fn * pair_fmd(pFn, pFn, lam_gev) + fp * fp * pair_fmd(pFp, pFp, lam_gev))
            + 2.0 * (cmd_gev - c_iso_gev) * fn * fp * pair_fmd(pFn, pFp, lam_gev)
        )
        vals.append(e)
    return float(((vals[0] - vals[1]) / (d0 * d0)) * 1.0e3)


def compute_legacy_ksym_mev(esym_mev: float, cmd_gev: float, c_iso_mev: float, gamma_sym: float) -> float:
    """Compute exact K_sym = 9 n_0^2 d^2 E_sym/dn_B^2|_{n_0} [MeV] for a power-law S_pot * u^{gamma_sym} run."""
    h = 2.0e-3
    c_iso_gev = c_iso_mev * 1.0e-3
    e0 = esym_kmp_mev(1.0, cmd_gev, c_iso_gev)
    ep = esym_kmp_mev(1.0 + h, cmd_gev, c_iso_gev)
    em = esym_kmp_mev(1.0 - h, cmd_gev, c_iso_gev)
    Kk = 9.0 * (ep - 2.0 * e0 + em) / (h * h)
    spot = max(0.1, esym_mev - e0)
    return float(Kk + 9.0 * gamma_sym * (gamma_sym - 1.0) * spot)


def solve_extended_esym_3term(esym_mev: float, L_mev: float, Ksym_mev: float,
                              cmd_gev: float, c_iso_mev: float = 0.0) -> Tuple[float, float, float]:
    """Return (S_1, S_{3/2}, S_2) [MeV] in e_sym,pot(u) = S_1*u + S_{3/2}*u^{3/2} + S_2*u^2 matching (E_sym, L, K_sym)."""
    h = 2.0e-3
    c_iso_gev = c_iso_mev * 1.0e-3
    e0 = esym_kmp_mev(1.0, cmd_gev, c_iso_gev)
    ep = esym_kmp_mev(1.0 + h, cmd_gev, c_iso_gev)
    em = esym_kmp_mev(1.0 - h, cmd_gev, c_iso_gev)
    Lk = 3.0 * (ep - em) / (2.0 * h)
    Kk = 9.0 * (ep - 2.0 * e0 + em) / (h * h)
    r0 = max(0.1, esym_mev - e0)
    r1 = (L_mev - Lk) / 3.0
    r2 = (Ksym_mev - Kk) / 9.0
    s32 = 8.0 * (r1 - r0) - 4.0 * r2
    s2 = 2.0 * r2 - 3.0 * (r1 - r0)
    s1 = r0 - s32 - s2
    return float(s1), float(s32), float(s2)


def wmean_err(vals: np.ndarray, w: np.ndarray) -> Tuple[Optional[float], Optional[float], float]:
    """
    Exact Horvitz-Thompson ratio mean & standard error for signed Cooper-Frye and heteroscedastic halo weights:
      mu = sum(w_i * x_i) / sum(w_i),
      SE(mu) = sqrt( sum(w_i^2 * (x_i - mu)^2) ) / |sum(w_i)|.
    """
    sw = float(np.sum(w))
    if abs(sw) < 1.0e-9 or len(w) < 3:
        return None, None, 0.0
    mu = float(np.sum(w * vals) / sw)
    w2 = w * w
    sw2 = float(np.sum(w2))
    n_eff = (sw * sw) / max(sw2, 1.0e-12)
    if n_eff <= 2.0:
        return mu, 0.0, n_eff
    se2 = float(np.sum(w2 * ((vals - mu) ** 2))) / max(sw * sw, 1.0e-18)
    return mu, math.sqrt(max(0.0, se2)), n_eff


def parse_hep_yaml(path: Path) -> List[Dict[str, Any]]:
    """Load an official HEPData YAML table into [{header, qualifiers, points: [[x, y, err_tot], ...]}]."""
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    iv = d["independent_variables"][0]["values"]
    xs = [float(v.get("value", 0.5 * (float(v.get("low", 0)) + float(v.get("high", 0))))) for v in iv]
    out: List[Dict[str, Any]] = []
    for dv in d["dependent_variables"]:
        quals = {q["name"]: str(q["value"]) for q in dv.get("qualifiers", [])}
        pts = []
        for x, v in zip(xs, dv["values"]):
            val = v.get("value")
            if not isinstance(val, (int, float)):
                continue
            errs = v.get("errors", [])
            e_tot = math.sqrt(sum(float(e.get("symerror", 0.0)) ** 2 for e in errs)) if errs else 0.0
            pts.append([x, float(val), e_tot])
        out.append({"header": dv["header"].get("name", ""), "qualifiers": quals, "points": pts})
    return out


def save_fig(fig: Any, filename: str, out_dirs: Sequence[Path], dpi: int = 210) -> None:
    """Save a matplotlib figure to one or more output directories (plus optional HADES_ARTIFACT_DIR env var)."""
    dirs: List[Path] = list(out_dirs)
    env_art = os.environ.get("HADES_ARTIFACT_DIR", "").strip()
    if env_art:
        p_art = Path(env_art)
        if p_art not in dirs:
            dirs.append(p_art)
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=dpi, bbox_inches="tight")
