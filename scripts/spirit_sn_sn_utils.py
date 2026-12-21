#!/usr/bin/env python3
"""
Asymmetric Sn+Sn (E_lab/A = 270 MeV, b < 3.0 fm) QMD Ground-State Initializer,
CTRP v1 Binary Columnar Reader/Writer, 4D Isovector -> QMD CLI Mapper, and
SpiRIT Acceptance Evaluator (theta_CM < 90 deg in total nucleus-nucleus CM frame)
for:
  - 132Sn + 124Sn (A_p=132, Z_p=50 on A_t=124, Z_t=50; delta = 0.21875)
  - 108Sn + 112Sn (A_p=108, Z_p=50 on A_t=112, Z_t=50; delta = 0.09091)
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from extract_spirit_data import eval_dmstar_over_delta
from hades_eos_utils import HBARC, MN, RHO0

CTRP_MAGIC = 0x50525443
CTRP_VERSION = 1

PROTON_ID, PROTON_PDG, MP_GEV = 0, 2212, 0.938272088
NEUTRON_ID, NEUTRON_PDG, MN_GEV = 1, 2112, 0.939565420
PI_MINUS_ID, PI_PLUS_ID = 28, 30
E2_COULOMB_GEV_FM = 0.001439964547842567

# Fixed Unweighted (omega_j = 1) FOPI 8D posterior-median isoscalar EoS & saturating Lorentzian MDI
ISO_ANCHOR = {
    "K0_mev": 212.1086,
    "Q0_mev": -414.3005,
    "mstar0_ratio": 0.852702,
    "C_md_mev": -97.5017,
    "Lambda0_gev": 0.754291,
    "kappa_md": 0.467661,
    "beta_Lambda": -0.003492,
}

# Exact affine relation at rho_0 = 0.16 fm^-3 for the Unweighted FOPI 8D isoscalar anchor:
#   Delta m*_np / delta = DM_AT_ZERO_CISO + DM_SLOPE_PER_MEV * C_md_iso [MeV]
DM_AT_ZERO_CISO = 0.0772590
DM_SLOPE_PER_MEV = 0.00280460


def cmd_iso_mev_from_dmstar_over_delta(dm_over_delta: float,
                                       c_md_gev: float = ISO_ANCHOR["C_md_mev"] * 1e-3,
                                       lam0_gev: float = ISO_ANCHOR["Lambda0_gev"]) -> float:
    """Invert (m_n* - m_p*) / (m_N * delta) at rho_0 -> --md-iso-mev (C_md_iso [MeV]) via 2 secant steps."""
    c0 = (dm_over_delta - DM_AT_ZERO_CISO) / DM_SLOPE_PER_MEV
    f0 = eval_dmstar_over_delta(c_md_gev, c0 * 1e-3, lam0_gev)[0] - dm_over_delta
    if abs(f0) < 1e-6:
        return float(c0)
    c1 = c0 + 2.0
    f1 = eval_dmstar_over_delta(c_md_gev, c1 * 1e-3, lam0_gev)[0] - dm_over_delta
    c2 = c1 - f1 * (c1 - c0) / (f1 - f0)
    return float(c2)


def align64(nbytes: int) -> int:
    return (nbytes + 63) & ~63


def write_ctrp_initial_events(
    path: Path,
    event_id: np.ndarray,
    species_id: np.ndarray,
    origin: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    n_events: int,
    elab_amev: float = 270.0,
    impact_b_rms: float = 2.1213,
    y_cm_beam: float = 0.3720,
):
    """Write 64-byte-aligned CTRP v1 columnar binary initial-state file for `--init-particles`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = int(len(event_id))
    is_p = (species_id == PROTON_ID)
    c_ev = np.asarray(event_id, dtype="<i4")
    c_pdg = np.where(is_p, PROTON_PDG, NEUTRON_PDG).astype("<i4")
    c_sp = np.asarray(species_id, dtype="<i2")
    c_A = np.ones(n_rows, dtype="<i1")
    c_Z = np.where(is_p, 1, 0).astype("<i1")
    c_orig = np.asarray(origin, dtype="<i1")
    c_w = np.ones(n_rows, dtype="<f4")
    c_t = np.zeros(n_rows, dtype="<f4")
    c_x = np.asarray(x, dtype="<f4")
    c_y = np.asarray(y, dtype="<f4")
    c_z = np.asarray(z, dtype="<f4")
    c_m = np.where(is_p, MP_GEV, MN_GEV).astype("<f4")
    c_px = np.asarray(px, dtype="<f4")
    c_py = np.asarray(py, dtype="<f4")
    c_pz = np.asarray(pz, dtype="<f4")
    c_E = np.sqrt(c_m.astype(np.float64) ** 2 + c_px.astype(np.float64) ** 2
                  + c_py.astype(np.float64) ** 2 + c_pz.astype(np.float64) ** 2).astype("<f4")

    hdr = struct.pack(
        "<IiQiiii8d32s",
        CTRP_MAGIC,
        CTRP_VERSION,
        n_rows,
        int(n_events),
        1,          # oversample
        0,          # step
        4,          # flags: Bit 2 = qmd_engine
        0.0,        # t_fm
        float(elab_amev),
        float(impact_b_rms),
        float(y_cm_beam),
        float(np.sum(c_E.astype(np.float64) - c_m.astype(np.float64)) / max(1, n_events)),
        0.0,
        80.0,
        0.016,
        b"\x00" * 32,
    )
    assert len(hdr) == 128

    cols = [c_ev, c_pdg, c_sp, c_A, c_Z, c_orig, c_w, c_t, c_x, c_y, c_z, c_E, c_px, c_py, c_pz, c_m]
    with open(path, "wb") as f:
        f.write(hdr)
        for col in cols:
            raw = col.tobytes()
            f.write(raw)
            pad = align64(len(raw)) - len(raw)
            if pad > 0:
                f.write(b"\x00" * pad)


def read_ctrp_columns(path: Path) -> dict[str, np.ndarray | dict]:
    """Zero-copy read of CTRP v1 binary particle table."""
    buf = path.read_bytes()
    magic, ver, n_rows, n_events, oversample, step, flags, *dvals, _ = struct.unpack("<IiQiiii8d32s", buf[:128])
    if magic != CTRP_MAGIC or ver != CTRP_VERSION:
        raise ValueError(f"Invalid CTRP header in {path}")
    off = 128
    specs = [
        ("event_id", "<i4"), ("pdg_id", "<i4"), ("species_id", "<i2"),
        ("A", "<i1"), ("Z", "<i1"), ("origin", "<i1"),
        ("weight", "<f4"), ("t", "<f4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("E", "<f4"), ("px", "<f4"), ("py", "<f4"), ("pz", "<f4"), ("mass", "<f4"),
    ]
    out: dict[str, np.ndarray | dict] = {
        "meta": {"n_rows": n_rows, "n_events": n_events, "oversample": oversample, "step": step, "flags": flags}
    }
    for name, dt in specs:
        arr = np.frombuffer(buf, dtype=dt, count=n_rows, offset=off)
        out[name] = arr
        off += align64(n_rows * np.dtype(dt).itemsize)
    return out


def sample_isotope_pool(A: int, Z: int, n_pool: int, width_L_fm2: float = 0.7225, seed: int = 202612) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a pool of `n_pool` bound rest-frame ground-state Sn nuclei (A, Z) with:
      - Separate proton/neutron empirical Woods-Saxon half-density radii (Danielewicz, Singh, Lee 2017 Sn skin scaling),
        deconvolved for QMD wavepacket width `width_L_fm2`
      - Minimum inter-nucleon separation `d_min = min(1.45, 1.42 * sqrt(width_L_fm2))`
      - Local Thomas-Fermi bound-state Fermi-momentum sampling (`alpha_F = 0.78`) with exact zero CM position & 3-momentum
        and exact alternating spin-balanced proton/neutron ordering (`Z` protons followed by `A-Z` neutrons).
    Returns:
      pos_pool: (n_pool, A, 3) [fm]
      mom_pool: (n_pool, A, 3) [GeV/c]
      sp_arr  : (A,) int16 species IDs (first Z are PROTON_ID=0, remaining A-Z are NEUTRON_ID=1)
    """
    rng = np.random.default_rng(seed + 1009 * A + 37 * Z)
    N = A - Z
    delta = (N - Z) / float(A)
    # Empirical Sn isotope charge & neutron half-density radii (reproduces Delta r_np(132Sn) ~ 0.24 fm, 108Sn ~ 0.03 fm)
    R0_c = 1.13 * (A ** (1.0 / 3.0))
    R0_p = R0_c - 0.16 * delta * (A ** (1.0 / 3.0))
    R0_n = R0_c + 0.28 * delta * (A ** (1.0 / 3.0))
    deconv = 5.0 * width_L_fm2 + 1.80
    Rws_p = max(1.2, math.sqrt(max(1.44, R0_p * R0_p - deconv)))
    Rws_n = max(1.2, math.sqrt(max(1.44, R0_n * R0_n - deconv)))
    a_ws_p, a_ws_n = 0.45, 0.47
    d_min = min(1.45, 1.42 * math.sqrt(max(0.10, width_L_fm2)))
    dmin2_0 = d_min * d_min

    sp_arr = np.empty(A, dtype=np.int16)
    sp_arr[:Z] = PROTON_ID
    sp_arr[Z:] = NEUTRON_ID

    # Interleave protons and neutrons during minimum-distance placement so neither species crowds out the core,
    # then permute into canonical [Z protons, N neutrons] order.
    place_is_p = np.zeros(A, dtype=bool)
    p_cnt = 0
    for i in range(A):
        tp = int(round((i + 1) * Z / float(A)))
        ip = (p_cnt < Z) and ((tp > p_cnt) or ((A - i) <= (Z - p_cnt)))
        place_is_p[i] = ip
        if ip:
            p_cnt += 1
    perm_to_canon = np.concatenate([np.where(place_is_p)[0], np.where(~place_is_p)[0]])

    pos_pool = np.zeros((n_pool, A, 3), dtype=np.float64)
    mom_pool = np.zeros((n_pool, A, 3), dtype=np.float64)
    inv_4L = 1.0 / (4.0 * width_L_fm2)
    norm_L = 1.0 / ((4.0 * math.pi * width_L_fm2) ** 1.5)

    for m in range(n_pool):
        pts = np.zeros((A, 3), dtype=np.float64)
        for i in range(A):
            ip = place_is_p[i]
            R_ws = Rws_p if ip else Rws_n
            a_ws = a_ws_p if ip else a_ws_n
            r_max = R_ws + 2.05 * a_ws
            cur_d2 = dmin2_0
            for tr in range(360):
                if tr == 180 or tr == 280:
                    cur_d2 *= 0.76
                if tr <= 330:
                    r = r_max * rng.random()
                    ws = 1.0 / (1.0 + math.exp((r - R_ws) / a_ws))
                    if rng.random() >= (r * r / (r_max * r_max)) * ws * 2.4:
                        continue
                else:
                    r = r_max * (rng.random() ** (1.0 / 3.0))
                cth = 1.0 - 2.0 * rng.random()
                sth = math.sqrt(max(0.0, 1.0 - cth * cth))
                phi = 2.0 * math.pi * rng.random()
                cand = np.array([r * sth * math.cos(phi), r * sth * math.sin(phi), r * cth])
                if i == 0 or tr == 359:
                    pts[i] = cand
                    break
                d2 = np.sum((pts[:i] - cand[None, :]) ** 2, axis=1)
                if np.all(d2 >= cur_d2):
                    pts[i] = cand
                    break

        pts = pts[perm_to_canon]
        pts -= np.mean(pts, axis=0, keepdims=True)

        # Pairwise QMD wavepacket overlap for local proton/neutron Thomas-Fermi density
        diff = pts[:, None, :] - pts[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        rij = np.where((r2 * inv_4L < 12.0) & (r2 > 0.0), norm_L * np.exp(-r2 * inv_4L), 0.0)
        same_iso = (sp_arr[:, None] == sp_arr[None, :])
        rho_iso = np.sum(np.where(same_iso, rij, 0.0), axis=1)
        pF_loc = HBARC * ((3.0 * (math.pi ** 2) * np.minimum(0.105, rho_iso)) ** (1.0 / 3.0))

        # Isotropic Fermi-sphere sampling with bound-state scaling alpha_F = 0.78
        um = rng.random(A) ** (1.0 / 3.0)
        cth = 1.0 - 2.0 * rng.random(A)
        sth = np.sqrt(np.maximum(0.0, 1.0 - cth * cth))
        phi = 2.0 * math.pi * rng.random(A)
        pmag = 0.78 * pF_loc * um
        moms = np.stack([pmag * sth * np.cos(phi), pmag * sth * np.sin(phi), pmag * cth], axis=1)
        moms -= np.mean(moms, axis=0, keepdims=True)

        pos_pool[m] = pts
        mom_pool[m] = moms

    return pos_pool, mom_pool, sp_arr


def build_asymmetric_snsn_ctrp(
    out_path: Path,
    A_proj: int,
    Z_proj: int,
    A_targ: int,
    Z_targ: int,
    n_events: int,
    b_max_fm: float = 3.0,
    elab_amev: float = 270.0,
    width_L_fm2: float = 0.7225,
    seed: int = 202612,
    b_min_fm: float = 0.0,
) -> dict:
    """
    Build `n_events` asymmetric Sn+Sn events in the exact total nucleus-nucleus CM frame (P_tot^CM = 0)
    with stratified cross-section-weighted impact parameters in [b_min_fm, b_max_fm).
    Projectile (origin = -1) starts at z < 0, x > 0 moving in +z; Target (origin = -2) starts at z > 0, x < 0 moving in -z.
    """
    n_pool = min(max(64, n_events // 8), 160)
    pos_p, mom_p, sp_p = sample_isotope_pool(A_proj, Z_proj, n_pool, width_L_fm2, seed=seed + 11)
    pos_t, mom_t, sp_t = sample_isotope_pool(A_targ, Z_targ, n_pool, width_L_fm2, seed=seed + 29)

    # Exact lab -> total-system CM Lorentz kinematics
    E1_lab = MN + elab_amev * 1.0e-3
    p1_lab = math.sqrt(E1_lab * E1_lab - MN * MN)
    beta_proj_lab = p1_lab / E1_lab
    beta_cm = (A_proj * p1_lab) / (A_proj * E1_lab + A_targ * MN)

    beta_p_cm = (beta_proj_lab - beta_cm) / (1.0 - beta_proj_lab * beta_cm)
    beta_t_cm = -beta_cm
    gam_p = 1.0 / math.sqrt(1.0 - beta_p_cm * beta_p_cm)
    gam_t = 1.0 / math.sqrt(1.0 - beta_t_cm * beta_t_cm)
    y_cm_beam = 0.5 * math.atanh(beta_p_cm)

    R_p = 1.14 * (A_proj ** (1.0 / 3.0))
    R_t = 1.14 * (A_targ ** (1.0 / 3.0))
    z_sep = 0.5 * (R_p + R_t) + 2.60

    rng = np.random.default_rng(seed + 777)
    A_tot = A_proj + A_targ
    n_rows = n_events * A_tot

    ev_col = np.repeat(np.arange(n_events, dtype=np.int32), A_tot)
    sp_one = np.concatenate([sp_p, sp_t])
    orig_one = np.concatenate([np.full(A_proj, -1, dtype=np.int8), np.full(A_targ, -2, dtype=np.int8)])
    sp_col = np.tile(sp_one, n_events)
    orig_col = np.tile(orig_one, n_events)

    m_p_vec = np.where(sp_p == PROTON_ID, MP_GEV, MN_GEV)
    m_t_vec = np.where(sp_t == PROTON_ID, MP_GEV, MN_GEV)

    x_all = np.empty((n_events, A_tot), dtype=np.float64)
    y_all = np.empty((n_events, A_tot), dtype=np.float64)
    z_all = np.empty((n_events, A_tot), dtype=np.float64)
    px_all = np.empty((n_events, A_tot), dtype=np.float64)
    py_all = np.empty((n_events, A_tot), dtype=np.float64)
    pz_all = np.empty((n_events, A_tot), dtype=np.float64)

    # Stratified impact parameters b_e in [b_min, b_max) following P(b) db = 2 b db / (b_max^2 - b_min^2)
    u_strat = (np.arange(n_events, dtype=np.float64) + 0.5) / n_events
    b_vals = np.sqrt(b_min_fm * b_min_fm + (b_max_fm * b_max_fm - b_min_fm * b_min_fm) * u_strat)
    rng.shuffle(b_vals)

    def rand_rot_matrices(n_mat: int) -> np.ndarray:
        # Haar-uniform SO(3) rotation matrices via QR decomposition with positive diagonal R
        G = rng.normal(size=(n_mat, 3, 3))
        Q, R = np.linalg.qr(G)
        d = np.sign(np.diagonal(R, axis1=1, axis2=2))
        d[d == 0] = 1.0
        Q = Q * d[:, None, :]
        det = np.linalg.det(Q)
        Q[det < 0, :, 0] *= -1.0
        return Q

    Rp_rot = rand_rot_matrices(n_events)
    Rt_rot = rand_rot_matrices(n_events)
    ip_idx = rng.integers(0, n_pool, size=n_events)
    it_idx = rng.integers(0, n_pool, size=n_events)

    rp = np.einsum("eab,ejb->eja", Rp_rot, pos_p[ip_idx])
    pp = np.einsum("eab,ejb->eja", Rp_rot, mom_p[ip_idx])
    rt = np.einsum("eab,ejb->eja", Rt_rot, pos_t[it_idx])
    pt = np.einsum("eab,ejb->eja", Rt_rot, mom_t[it_idx])

    Ep0 = np.sqrt(m_p_vec[None, :] ** 2 + np.sum(pp * pp, axis=2))
    Et0 = np.sqrt(m_t_vec[None, :] ** 2 + np.sum(pt * pt, axis=2))

    # Boost projectile (+z, beta_p_cm) and target (-z, beta_t_cm), placing CM of system at transverse x=0
    f_t = A_targ / float(A_tot)
    f_p = A_proj / float(A_tot)
    x_all[:, :A_proj] = rp[:, :, 0] + f_t * b_vals[:, None]
    y_all[:, :A_proj] = rp[:, :, 1]
    z_all[:, :A_proj] = rp[:, :, 2] / gam_p - z_sep
    px_all[:, :A_proj] = pp[:, :, 0]
    py_all[:, :A_proj] = pp[:, :, 1]
    pz_all[:, :A_proj] = gam_p * (pp[:, :, 2] + beta_p_cm * Ep0)

    x_all[:, A_proj:] = rt[:, :, 0] - f_p * b_vals[:, None]
    y_all[:, A_proj:] = rt[:, :, 1]
    z_all[:, A_proj:] = rt[:, :, 2] / gam_t + z_sep
    px_all[:, A_proj:] = pt[:, :, 0]
    py_all[:, A_proj:] = pt[:, :, 1]
    pz_all[:, A_proj:] = gam_t * (pt[:, :, 2] + beta_t_cm * Et0)

    # Enforce exact event-by-event P_tot^CM = (0, 0, 0)
    px_all -= np.mean(px_all, axis=1, keepdims=True)
    py_all -= np.mean(py_all, axis=1, keepdims=True)
    pz_all -= np.mean(pz_all, axis=1, keepdims=True)

    b_rms = float(np.sqrt(np.mean(b_vals * b_vals)))
    write_ctrp_initial_events(
        out_path,
        ev_col,
        sp_col,
        orig_col,
        x_all.ravel(),
        y_all.ravel(),
        z_all.ravel(),
        px_all.ravel(),
        py_all.ravel(),
        pz_all.ravel(),
        n_events=n_events,
        elab_amev=elab_amev,
        impact_b_rms=b_rms,
        y_cm_beam=y_cm_beam,
    )
    return {
        "n_events": n_events,
        "A_proj": A_proj, "Z_proj": Z_proj,
        "A_targ": A_targ, "Z_targ": Z_targ,
        "beta_cm_lab": beta_cm,
        "beta_proj_cm": beta_p_cm,
        "beta_targ_cm": beta_t_cm,
        "b_rms_fm": b_rms,
        "z_sep_fm": z_sep,
    }


def evaluate_spirit_system_ctrp(
    ctrp_path: Path,
    sr_pt_edges_mev: list[float],
    dr_pt_edges_mev: list[float],
) -> dict:
    """
    Evaluate SpiRIT charged-pion observables for theta_CM < 90 deg (pz > 0 in total nucleus-nucleus CM frame):
      - Total multiplicities Y(pi^-) = 2 * N(pi^-, pz > 0) / N_ev, Y(pi^+) = 2 * N(pi^+, pz > 0) / N_ev
      - Integrated single ratio SR = Y(pi^-) / Y(pi^+) + Poisson/delta-method uncertainty
      - 15-bin p_T-differential SR(p_T) matching Estee et al. PRL 126, 162701 (2021) Fig. 2
      - 7-bin p_T-differential SR_7(p_T) matching Estee et al. PRL 126, 162701 (2021) Fig. 4 binning
    """
    cols = read_ctrp_columns(ctrp_path)
    n_ev = max(1, int(cols["meta"]["n_events"]))
    sp = cols["species_id"]
    w = cols["weight"].astype(np.float64)
    px = cols["px"].astype(np.float64)
    py = cols["py"].astype(np.float64)
    pz = cols["pz"].astype(np.float64)

    # Identical SpiRIT polar angle acceptance cut: theta_CM < 90 deg <=> pz^CM > 0
    fwd = pz > 0.0
    m_pim = fwd & (sp == PI_MINUS_ID)
    m_pip = fwd & (sp == PI_PLUS_ID)

    pt_pim_mev = 1.0e3 * np.hypot(px[m_pim], py[m_pim])
    pt_pip_mev = 1.0e3 * np.hypot(px[m_pip], py[m_pip])
    w_pim = w[m_pim]
    w_pip = w[m_pip]

    sum_pim = float(np.sum(w_pim))
    sum_pip = float(np.sum(w_pip))
    sum_w2_pim = float(np.sum(w_pim * w_pim))
    sum_w2_pip = float(np.sum(w_pip * w_pip))

    # Jhang et al. PLB 2021 p. 4: Y(pi+-) = 2 * M(pi+-, theta_CM < 90 deg)
    y_pim = 2.0 * sum_pim / n_ev
    y_pip = 2.0 * sum_pip / n_ev
    y_pim_err = 2.0 * math.sqrt(max(1.0, sum_w2_pim)) / n_ev
    y_pip_err = 2.0 * math.sqrt(max(1.0, sum_w2_pip)) / n_ev

    sr_tot = sum_pim / max(sum_pip, 1.0e-9)
    sr_tot_err = sr_tot * math.sqrt(sum_w2_pim / max(sum_pim ** 2, 1.0) + sum_w2_pip / max(sum_pip ** 2, 1.0))

    def binned_ratio(edges_mev: list[float]):
        ed = np.asarray(edges_mev, dtype=np.float64)
        c_m, _ = np.histogram(pt_pim_mev, bins=ed, weights=w_pim)
        c_p, _ = np.histogram(pt_pip_mev, bins=ed, weights=w_pip)
        v_m, _ = np.histogram(pt_pim_mev, bins=ed, weights=w_pim * w_pim)
        v_p, _ = np.histogram(pt_pip_mev, bins=ed, weights=w_pip * w_pip)
        dp = np.diff(ed)
        pt_mid = 0.5 * (ed[:-1] + ed[1:])
        dndpt_m = c_m / (n_ev * dp)
        dndpt_p = c_p / (n_ev * dp)
        sr_b = np.where(c_p > 0.5, c_m / np.maximum(c_p, 1e-9), np.nan)
        sr_e = np.where(
            (c_p > 0.5) & (c_m > 0.5),
            sr_b * np.sqrt(np.maximum(v_m, 1.0) / np.maximum(c_m ** 2, 1.0)
                           + np.maximum(v_p, 1.0) / np.maximum(c_p ** 2, 1.0)),
            np.nan,
        )
        return {
            "pt_mid_mev": [round(float(x), 2) for x in pt_mid],
            "count_pim": [round(float(x), 2) for x in c_m],
            "count_pip": [round(float(x), 2) for x in c_p],
            "dM_dpT_pim": [float(x) for x in dndpt_m],
            "dM_dpT_pip": [float(x) for x in dndpt_p],
            "sr": [None if np.isnan(x) else round(float(x), 5) for x in sr_b],
            "sr_err": [None if np.isnan(x) else round(float(x), 5) for x in sr_e],
        }

    return {
        "n_events": n_ev,
        "Y_pim": round(y_pim, 5),
        "Y_pim_err": round(y_pim_err, 5),
        "Y_pip": round(y_pip, 5),
        "Y_pip_err": round(y_pip_err, 5),
        "SR_tot": round(sr_tot, 5),
        "SR_tot_err": round(sr_tot_err, 5),
        "sr_15bin": binned_ratio(sr_pt_edges_mev),
        "sr_7bin": binned_ratio(dr_pt_edges_mev),
    }
