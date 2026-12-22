#!/usr/bin/env python3
"""
7D Bayesian Inference of a Soft-to-Peak-to-Conformal (c_s^2 -> 1/3) Dense Nuclear EoS
+ In-Medium Cross-Section Scale (nu_xs in Danielewicz screening sigma_0 = nu_xs * rho^(-2/3))
against FOPI Au+Au (0.4, 1.0, 1.5 A GeV) Multi-Species Collective Flow + N3LO chiEFT.

7D Parameter Vector:
  theta7 = (K0 [MeV], Q0 [MeV], m*_0/m_N, A_step [MeV], u_t, w_t, nu_xs)
with conformal c_s^2 = 1/3 plateau turned on continuously at u_c = u_t + 2.5 * w_t
(when A_step > 1.0 MeV; smooth causal baseline when A_step ~ 0).

All 63 GPU runs (21 causal design points x 3 energies [0.4, 1.0, 1.5 A GeV], 100 events/run,
deterministic signed 4D Cooper-Frye quadrature) are cached in output/fopi_7d_cs2peak_xs_bayesian/runs/.
"""
from __future__ import annotations

import json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_7dpeak")

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import Fast8DEosSurrogate
from hades_eos_utils import RHO0
from run_fopi_qmd_all_energies import B_MAX_AUAU, ENERGY_TIME_GRID, N_FR
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_JSON, FOPI_MASS, fopi_kinematics
from run_and_plot_hades_5d_deterministic_cf_mcmc import box_overlap_1d
import make_conventional_aps_figures as fig_mod

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
OUT_DIR = ROOT / "output" / "fopi_7d_cs2peak_xs_bayesian"
RUNS_DIR = OUT_DIR / "runs"
ARTIFACT_DIR = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")
ASSETS_DIR = ROOT / "assets"

ENERGIES = [400, 1000, 1500]
NEV_C2 = 100
MN = 0.9389187

# Fixed chiEFT-consistent MDI-saturation & symmetry baseline
FIXED_LAM0 = 0.4450
FIXED_KAP  = 0.1090
FIXED_BL   = 0.0530
FIXED_ESYM = 31.198
FIXED_L    = 52.80
FIXED_KSYM = -187.00
FIXED_MISO = 9.687

# 7D parameter bounds: (K0, Q0, m*_0/m_N, A_step, u_t, w_t, nu_xs)
BOUNDS_7D = np.array([
    [145.0, 235.0],   # K0 [MeV]
    [-520.0, -240.0], # Q0 [MeV]
    [0.74, 0.89],     # m*_0 / m_N
    [0.0, 36.0],      # A_step [MeV]
    [1.80, 2.75],     # u_t = n_t / n_0
    [0.06, 0.24],     # w_t
    [0.85, 2.40],     # nu_xs (baseline 1.40; smaller = smaller XS, larger = larger XS)
], dtype=float)
NAMES_7D = ["K0", "Q0", "mstar0", "A_step", "u_t", "w_t", "nu_xs"]
LABELS_7D = [
    r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0/m_N$",
    r"$A_{\mathrm{step}}$ [MeV]", r"$u_t$", r"$w_t$", r"$\nu_{\mathrm{xs}}$",
]


def eval_snm_7d(surr: Fast8DEosSurrogate, th7: np.ndarray, u_g: np.ndarray):
    """Evaluate cold SNM e(u), P(u) [MeV/fm^3], c_s^2(u), and stability/causality flag."""
    K0, Q0, ms, A_step, ut, wt = [float(x) for x in th7[:6]]
    cmd = float(surr.cmd_batch_gev(np.array([ms]), np.array([FIXED_LAM0]))[0])
    u_k = np.linspace(0.45, 3.15, 136)
    ek_k = surr._e_kmp_mat(u_k, np.array([cmd]), np.array([FIXED_LAM0]),
                           np.array([FIXED_KAP]), np.array([FIXED_BL]))[0]
    ek_spl = CubicSpline(u_k, gaussian_filter1d(ek_k, sigma=0.8, mode="nearest"))

    def e_ex(u):
        if A_step <= 1.0e-4:
            return np.zeros_like(u, dtype=float)
        z = (u - ut) / wt
        z0 = -ut / wt
        sp = np.where(z > 30.0, z, np.log1p(np.exp(np.clip(z, -50, 30))))
        sp0 = np.log1p(np.exp(max(z0, -50)))
        return (A_step * 1e-3) * wt * (sp - sp0)

    h = 2.0e-3
    u5 = np.array([1.0 - 2*h, 1.0 - h, 1.0, 1.0 + h, 1.0 + 2*h])
    ev = surr._e_kmp_mat(u5, np.array([cmd]), np.array([FIXED_LAM0]),
                         np.array([FIXED_KAP]), np.array([FIXED_BL]))[0] + e_ex(u5)
    e0 = ev[2]
    d1 = (-ev[4] + 8*ev[3] - 8*ev[1] + ev[0]) / (12*h)
    d2 = (-ev[4] + 16*ev[3] - 30*e0 + 16*ev[1] - ev[0]) / (12*h*h)
    d3 = (ev[4] - 2*ev[3] + 2*ev[1] - ev[0]) / (2*h**3)
    r0, r1 = -0.0160 - e0, -d1
    r2, r3 = (K0 * 1e-3) / 9.0 - d2, (Q0 * 1e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4

    def e_tot_below(u):
        return ek_spl(u) + e_ex(u) + c1*u + c2*(u**(4/3)) + c3*(u**2) + c4*(u**3)

    uc = ut + 2.5 * wt if A_step > 1.0 else 0.0
    if uc > 1.05:
        et_c = float(e_tot_below(np.array([uc]))[0])
        det_c = float((e_tot_below(np.array([uc + h]))[0] - e_tot_below(np.array([uc - h]))[0]) / (2*h))
        eps_c = RHO0 * uc * (MN + et_c)
        p_c = RHO0 * uc * uc * det_c
        conf_a = 0.75 * (eps_c + p_c) / (RHO0 * (uc**(4/3)))
        conf_b = (eps_c - 0.75 * (eps_c + p_c)) / RHO0
        e_gev = np.where(u_g <= uc, e_tot_below(u_g), conf_a * np.cbrt(u_g) + conf_b / u_g - MN)
    else:
        e_gev = e_tot_below(u_g)

    eps = RHO0 * u_g * (MN + e_gev) * 1e3
    p_mev = RHO0 * (u_g**2) * np.gradient(e_gev * 1e3, u_g)
    cs2 = np.gradient(p_mev, u_g) / np.gradient(eps, u_g)
    mask_sup = (u_g >= 1.02) & (u_g <= 3.05)
    ok = bool(np.all(cs2[mask_sup] > 0.005) and np.all(cs2[mask_sup] < 0.995) and np.all(p_mev[u_g >= 1.05] > 0.0))
    return e_gev, p_mev, cs2, ok


def build_or_load_design(surr: Fast8DEosSurrogate, n_pts: int = 21) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    des_fp = OUT_DIR / "design_7d_cs2peak_xs.json"
    if des_fp.exists():
        return json.load(open(des_fp, "r", encoding="utf-8"))

    u_chk = np.linspace(0.50, 3.10, 261)
    # 3 physical anchor points: smooth baseline (A=0), u_t=2.10 peak, and u_t=2.60 peak
    anchors = [
        [212.7, -270.0, 0.815,  0.0, 2.20, 0.12, 1.40],
        [170.0, -420.0, 0.815, 28.0, 2.10, 0.08, 1.40],
        [160.0, -450.0, 0.815, 24.0, 2.60, 0.08, 1.40],
    ]
    pts = list(anchors)
    rng = np.random.default_rng(20261221)
    cand = []
    for _ in range(5000):
        th = BOUNDS_7D[:, 0] + rng.random(7) * (BOUNDS_7D[:, 1] - BOUNDS_7D[:, 0])
        _, _, _, ok = eval_snm_7d(surr, th, u_chk)
        if ok:
            cand.append(th)
        if len(cand) >= 500:
            break
    cand = np.asarray(cand, dtype=float)
    span = BOUNDS_7D[:, 1] - BOUNDS_7D[:, 0]
    while len(pts) < n_pts:
        sel = np.asarray(pts, dtype=float)
        dmin = np.min(np.linalg.norm((cand[:, None, :] - sel[None, :, :]) / span, axis=2), axis=1)
        best = int(np.argmax(dmin))
        pts.append(cand[best].tolist())

    design = []
    for i, th in enumerate(pts):
        cmd_mev = float(surr.cmd_batch_gev(np.array([th[2]]), np.array([FIXED_LAM0]))[0]) * 1e3
        uc = float(th[4] + 2.5 * th[5]) if th[3] > 1.0 else 0.0
        design.append({
            "id": i,
            "tag": f"p{i:02d}",
            "theta7": [round(float(x), 4) for x in th],
            "cmd_mev": round(cmd_mev, 3),
            "uc": round(uc, 4),
        })
    json.dump(design, open(des_fp, "w", encoding="utf-8"), indent=2)
    print(f"Created {len(design)}-point causal 7D LHS design -> {des_fp}")
    return design


def run_one_job(pt: dict, elab: int, seed: int) -> tuple[str, int, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = pt["tag"]
    grid_json = RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json"
    if grid_json.exists() and grid_json.stat().st_size > 1000:
        return tag, elab, 0.0, True

    K0, Q0, ms, A_step, ut, wt, nu_xs = pt["theta7"]
    uc = pt["uc"]
    steps, dt_fm, substeps = ENERGY_TIME_GRID[elab]
    b2_fm = math.sqrt(0.5 * (0.25**2 + 0.45**2)) * B_MAX_AUAU
    tmp_json = RUNS_DIR / f"{tag}_{elab:04d}.tmp.json"
    cmd = [
        str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "integrate",
        "--hcgf-split", "off",
        "--A-nuc", "197", "--Z-nuc", "79", "--qmd-L", "0.7225", "--wigner-sigma", "0.85",
        "--wigner-hcgf", "on", "--wigner-samples", "12",
        "--elab-amev", f"{float(elab):.1f}", "--impact-b", f"{b2_fm:.4f}",
        "--nevents", str(NEV_C2), "--box", "68.0", "--grid", "56",
        "--steps", str(steps), "--dt", f"{dt_fm:.2f}", "--substeps", str(substeps),
        "--eos", "chieft",
        "--k0-mev", f"{K0:.3f}", "--q0-mev", f"{Q0:.3f}",
        "--cmd-mev", f"{pt['cmd_mev']:.3f}", "--lam-md-gev", f"{FIXED_LAM0:.4f}",
        "--md-sat-kappa", f"{FIXED_KAP:.4f}", "--md-lam-beta", f"{FIXED_BL:.4f}",
        "--esym-mev", f"{FIXED_ESYM:.3f}", "--lsym-mev", f"{FIXED_L:.2f}",
        "--ksym-mev", f"{FIXED_KSYM:.2f}", "--md-iso-mev", f"{FIXED_MISO:.3f}",
        "--eos-step-mev", f"{A_step:.3f}", "--eos-step-ut", f"{ut:.4f}", "--eos-step-wt", f"{wt:.4f}",
        "--eos-conformal-uc", f"{uc:.4f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", f"{nu_xs:.4f}",
        "--inel-model", "huber-aichelin",
        "--pauli", "on", "--antisym", "off", "--lorentz-qmd", "on", "--coulomb", "on",
        "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
        "--fo-oversample", "1", "--anisotropy", "on", "--fo-potential", "on",
        "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
        "--forbid-alpha-cond", "on", "--freezeout-every", "4", "--seed", str(seed),
        "--out-cf-grid", str(tmp_json),
    ]
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_s = time.time() - t0
    if res.returncode != 0 or not tmp_json.exists():
        raise RuntimeError(f"Failed {tag} {elab}: rc={res.returncode}\n{res.stderr[-500:]}")
    tmp_json.replace(grid_json)
    return tag, elab, dt_s, False


def extract_observables(grid_json: Path, elab: int, fe: dict):
    jg = json.load(open(grid_json, "r", encoding="utf-8"))
    dy = (jg["ymax"] - jg["ymin"]) / jg["ny"]
    dp = (jg["pmax"] - jg["pmin"]) / jg["npt"]
    y_proj, u_proj = fopi_kinematics(float(elab))
    out = {}

    for sp in ("p", "d", "A3", "4He"):
        rows = (jg["species"].get("t", []) + jg["species"].get("3He", [])) if sp == "A3" else jg["species"].get(sp, [])
        if not rows:
            continue
        rr = np.asarray(rows, dtype=float)
        yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy
        pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
        p_sc = FOPI_MASS[sp] * u_proj
        ov_u4 = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, 0.40, 10.0)
        y0_bins = np.linspace(-0.45, 0.45, 10)
        y0_c, v1_c = [], []
        for k in range(len(y0_bins) - 1):
            ovy = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, y0_bins[k] * y_proj, y0_bins[k + 1] * y_proj)
            ws = float(np.sum(ovy * ov_u4 * rr[:, 2]))
            if ws > 1e-6:
                y0_c.append(0.5 * (y0_bins[k] + y0_bins[k + 1]))
                v1_c.append(float(np.sum(ovy * ov_u4 * rr[:, 3]) / ws))
        if len(y0_c) >= 4:
            ya = np.array(y0_c); va = np.array(v1_c)
            X = np.column_stack([ya, ya**3])
            coef, *_ = np.linalg.lstsq(X, va, rcond=None)
            out[("v1", elab, sp, 0.0)] = float(coef[0])

    for sp in ("p", "d", "t"):
        rows = jg["species"].get(sp, [])
        if not rows:
            continue
        rr = np.asarray(rows, dtype=float)
        yc = jg["ymin"] + (rr[:, 0] + 0.5) * dy
        pc = jg["pmin"] + (rr[:, 1] + 0.5) * dp
        p_sc = FOPI_MASS[sp] * u_proj
        ov_y = box_overlap_1d(yc - 0.5 * dy, yc + 0.5 * dy, -0.40 * y_proj, 0.40 * y_proj)
        for pt in fe["v2_ut0_y0_lt_04"][sp]:
            uc = float(pt["ut0"])
            if not (0.24 <= uc < 1.00):
                continue
            ov_u = box_overlap_1d((pc - 0.5 * dp) / p_sc, (pc + 0.5 * dp) / p_sc, uc - 0.04, uc + 0.04)
            ws = float(np.sum(ov_y * ov_u * rr[:, 2]))
            if ws > 1e-6:
                out[("v2", elab, sp, round(uc, 3))] = float(np.sum(ov_y * ov_u * rr[:, 4]) / ws)
    return out


class GP7D:
    """Anisotropic Matern-5/2 GP emulator over 7D normalized unit cube."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, nug: float = 0.005):
        self.X = (X_raw - BOUNDS_7D[:, 0]) / (BOUNDS_7D[:, 1] - BOUNDS_7D[:, 0])
        self.y_mean = float(np.mean(y))
        self.y_std = max(float(np.std(y)), 1e-4)
        self.yn = (y - self.y_mean) / self.y_std
        self.nug = max((nug / self.y_std) ** 2, 1e-3)
        d = self.X.shape[1]

        def kern(A, B, ls, sf2):
            diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
            r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
            s5 = math.sqrt(5.0) * r
            return sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0])
            ls = np.exp(hp[1:1 + d])
            sn2 = math.exp(2.0 * hp[1 + d])
            K = kern(self.X, self.X, ls, sf2) + np.diag(np.full(len(self.X), self.nug + sn2))
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1e9
            return 0.5 * (float(self.yn @ np.linalg.solve(K, self.yn)) + logdet) + 0.08 * float(np.sum((hp[1:1 + d] - 0.4) ** 2))

        p0 = [0.0] + [0.4] * d + [-2.5]
        bnds = [(-3.0, 2.0)] + [(-0.4, 2.2)] * d + [(-6.0, -0.5)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        hp = res.x
        self.sf2 = math.exp(2.0 * hp[0])
        self.ls = np.exp(hp[1:1 + d])
        self.sn2 = math.exp(2.0 * hp[1 + d])
        K = kern(self.X, self.X, self.ls, self.sf2) + np.diag(np.full(len(self.X), self.nug + self.sn2))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.yn))

    def predict(self, X_new: np.ndarray):
        Xn = (np.atleast_2d(X_new) - BOUNDS_7D[:, 0]) / (BOUNDS_7D[:, 1] - BOUNDS_7D[:, 0])
        diff = (Xn[:, None, :] - self.X[None, :, :]) / self.ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        s5 = math.sqrt(5.0) * r
        Ks = self.sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1e-8, self.sf2 - np.sum(v * v, axis=0)) * (self.y_std ** 2)
        return mu, var


def run_mcmc_7d(surr: Fast8DEosSurrogate, gps: list[GP7D], y_exp: np.ndarray, e_exp: np.ndarray,
                mask_obs: np.ndarray, s2_birge: float, seed: int = 42,
                n_walkers: int = 42, n_steps: int = 1000, burn: int = 350):
    u_chk = np.linspace(0.50, 3.05, 105)
    idx_125 = np.argmin(np.abs(u_chk - 1.25))
    idx_150 = np.argmin(np.abs(u_chk - 1.50))

    active_idx = np.where(mask_obs)[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_birge

    def log_post(th):
        if np.any(th < BOUNDS_7D[:, 0]) or np.any(th > BOUNDS_7D[:, 1]):
            return -np.inf
        _, p_snm, cs2, ok = eval_snm_7d(surr, th, u_chk)
        if not ok:
            return -np.inf
        # Gentle N3LO chiEFT SNM prior at 1.25 & 1.5 n_0 + Hama optical potential prior on m*_0/m_N
        lp = -0.5 * ((p_snm[idx_125] - 0.8) / 0.65) ** 2 - 0.5 * ((p_snm[idx_150] - 2.6) / 1.35) ** 2
        lp += -0.5 * ((th[2] - 0.80) / 0.06) ** 2
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th)
            tot_v = e2_e[k] + float(var[0]) * s2_birge
            chi2 += ((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v)
        return lp - 0.5 * chi2

    rng = np.random.default_rng(seed)
    walkers = []
    for _ in range(6000):
        th = BOUNDS_7D[:, 0] + rng.random(7) * (BOUNDS_7D[:, 1] - BOUNDS_7D[:, 0])
        lp = log_post(th)
        if np.isfinite(lp):
            walkers.append((th, lp))
        if len(walkers) >= n_walkers:
            break
    X_w = np.array([w[0] for w in walkers], dtype=float)
    lp_w = np.array([w[1] for w in walkers], dtype=float)

    a_stretch = 2.0
    chain = []
    acc = 0
    for step in range(n_steps):
        for half in (0, 1):
            idx_a = np.arange(half, n_walkers, 2)
            idx_b = np.arange(1 - half, n_walkers, 2)
            for i in idx_a:
                j = idx_b[rng.integers(len(idx_b))]
                z = ((a_stretch - 1.0) * rng.random() + 1.0) ** 2 / a_stretch
                prop = X_w[j] + z * (X_w[i] - X_w[j])
                lp_p = log_post(prop)
                if np.isfinite(lp_p) and math.log(rng.random()) < (7 - 1) * math.log(z) + (lp_p - lp_w[i]):
                    X_w[i] = prop
                    lp_w[i] = lp_p
                    acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            chain.append(X_w.copy())
    ch = np.vstack(chain)
    print(f"MCMC done: {len(ch)} draws, acc={acc / (n_steps * n_walkers):.2f}")
    return ch


def main():
    surr = Fast8DEosSurrogate()
    design = build_or_load_design(surr, n_pts=21)

    jobs = []
    seed = 82001
    for pt in design:
        for elab in ENERGIES:
            jobs.append((pt, elab, seed))
            seed += 13

    t0 = time.time()
    n_done = 0
    print(f"=== Launching {len(jobs)} GPU Jobs (21 pts x 3 energies [0.4,1.0,1.5], nev={NEV_C2}, workers=2) ===")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *j) for j in jobs]
        for f in as_completed(futs):
            tag, elab, dt_s, cached = f.result()
            n_done += 1
            if not cached or n_done % 15 == 0:
                wall = (time.time() - t0) / 60.0
                print(f"[{n_done:2d}/{len(jobs)}] {tag}_{elab:04d} ({dt_s:5.1f}s{' cached' if cached else ''}) | wall {wall:.1f}m", flush=True)

    fopi_all = json.load(open(FOPI_JSON, "r", encoding="utf-8"))["data"]
    exp_map = {}
    for elab in ENERGIES:
        fe = fopi_all[str(elab)]
        for sp in ("p", "d", "A3", "4He"):
            pts = [pt for pt in fe["v1_y0"][sp] if abs(float(pt["y0"])) <= 0.46]
            ya = np.array([float(pt["y0"]) for pt in pts]); va = np.array([float(pt["v1"]) for pt in pts])
            ea = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.005)
            X = np.column_stack([ya, ya**3]); W = np.diag(1.0 / (ea**2))
            cov = np.linalg.inv(X.T @ W @ X); coef = cov @ (X.T @ W @ va)
            val = float(coef[0])
            err = math.hypot(float(np.sqrt(cov[0, 0])), 0.15 * abs(val))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta7"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            obs_i.update(extract_observables(RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json", elab, fopi_all[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)

    print(f"Training {len(keys)} 7D GP emulators (clusters={int(np.sum(is_cluster))}, full={len(keys)})...")
    gps = [GP7D(X_des, Y_des[:, j], nug=0.005 if keys[j][0] == "v2" else 0.025) for j in range(len(keys))]

    chi2_c = np.min(np.mean(((Y_des[:, is_cluster] - y_exp[is_cluster]) / e_exp[is_cluster]) ** 2, axis=1))
    chi2_f = np.min(np.mean(((Y_des - y_exp) / e_exp) ** 2, axis=1))
    s2_c = max(1.0, float(chi2_c))
    s2_f = max(1.0, float(chi2_f))
    print(f"Birge s^2: Clusters-Only={s2_c:.2f}, Full={s2_f:.2f}")

    ch_c = run_mcmc_7d(surr, gps, y_exp, e_exp, is_cluster, s2_c, seed=101)
    ch_f = run_mcmc_7d(surr, gps, y_exp, e_exp, is_all, s2_f, seed=202)
    np.save(OUT_DIR / "mcmc7d_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc7d_full.npy", ch_f)

    def summarize(name, ch):
        print(f"\n=== 7D Posterior Summary: {name} ===")
        for d, nm in enumerate(NAMES_7D):
            l, m, h = np.percentile(ch[:, d], [16, 50, 84])
            print(f"  {nm:8s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")
        p_pos = 100.0 * float(np.mean(ch[:, 3] > 5.0))
        print(f"  P(A_step > 5 MeV) = {p_pos:.1f}%")

    summarize("Clusters-Only", ch_c)
    summarize("Full (p+Clusters)", ch_f)

    # 1. 7D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(7, 7, figsize=(10.8, 10.8))
    fig_c.subplots_adjust(left=0.08, right=0.985, top=0.97, bottom=0.075, wspace=0.07, hspace=0.07)
    for i in range(7):
        for j in range(7):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                bins = np.linspace(BOUNDS_7D[i, 0], BOUNDS_7D[i, 1], 24)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#1e3a8a", lw=1.6, ls="--")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.35)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.8)
                ax.set_yticks([])
                ax.set_xlim(BOUNDS_7D[i])
                l, m, h = np.percentile(ch_c[:, i], [16, 50, 84])
                ax.set_title(f"${m:.2f}^{{+{h-m:.2f}}}_{{-{m-l:.2f}}}$" if i >= 2 else f"${m:.0f}^{{+{h-m:.0f}}}_{{-{m-l:.0f}}}$", fontsize=7.4, pad=2.5)
            else:
                ax.scatter(ch_f[::8, j], ch_f[::8, i], s=1.8, color="#1e3a8a", alpha=0.14, rasterized=True)
                ax.scatter(ch_c[::6, j], ch_c[::6, i], s=2.2, color="#15803d", alpha=0.20, rasterized=True)
                ax.set_xlim(BOUNDS_7D[j]); ax.set_ylim(BOUNDS_7D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 6:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(LABELS_7D[j], fontsize=8.3)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(LABELS_7D[i], fontsize=8.3)
    fig_c.legend(handles=[
        Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.45, lw=1.4, label=r"Clusters-Only + $\chi\mathrm{EFT}$"),
        Line2D([0], [0], color="#1e3a8a", ls="--", lw=1.8, label=r"Full ($p+$Clusters) + $\chi\mathrm{EFT}$"),
    ], loc="upper right", bbox_to_anchor=(0.97, 0.96), frameon=False, fontsize=9.4)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_7d_cs2peak_xs_corner.png", dpi=240)
    plt.close(fig_c)

    # 2. EoS + c_s^2 + dv1/dy0 + 3-energy v2(u_t0)
    u_g = np.linspace(0.50, 3.10, 261)
    rng = np.random.default_rng(77)
    sub_c = ch_c[rng.choice(len(ch_c), min(250, len(ch_c)), replace=False)]
    sub_f = ch_f[rng.choice(len(ch_f), min(250, len(ch_f)), replace=False)]
    p_c_m, cs_c_m = [], []
    for th in sub_c:
        _, pm, cm, _ = eval_snm_7d(surr, th, u_g)
        p_c_m.append(pm); cs_c_m.append(cm)
    p_c_m = np.asarray(p_c_m); cs_c_m = np.asarray(cs_c_m)
    p_f_m, cs_f_m = [], []
    for th in sub_f:
        _, pm, cm, _ = eval_snm_7d(surr, th, u_g)
        p_f_m.append(pm); cs_f_m.append(cm)
    p_f_m = np.asarray(p_f_m); cs_f_m = np.asarray(cs_f_m)

    fig_e, axes_e = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig_e.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.090, wspace=0.25, hspace=0.25)

    # (a) P_SNM
    ax = axes_e[0, 0]
    u_dan = np.array([2.0, 2.5, 3.0, 3.5, 4.0])
    ax.fill_between(u_dan, [10, 22, 42, 72, 110], [21, 46, 88, 145, 215], color="#d1d5db", alpha=0.55, label="Danielewicz (2002)")
    ax.fill_between(u_g, np.percentile(p_c_m, 16, axis=0), np.percentile(p_c_m, 84, axis=0), color="#16a34a", alpha=0.28)
    ax.plot(u_g, np.median(p_c_m, axis=0), color="#15803d", lw=2.1, label="Clusters-Only (68% CI)")
    ax.fill_between(u_g, np.percentile(p_f_m, 16, axis=0), np.percentile(p_f_m, 84, axis=0), color="#2563eb", alpha=0.20)
    ax.plot(u_g, np.median(p_f_m, axis=0), color="#1e3a8a", ls="--", lw=1.9, label="Full $p+$Clusters (68% CI)")
    ax.set_xlim(0.5, 3.1); ax.set_ylim(0, 120)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$P_{\mathrm{SNM}}$ [$\mathrm{MeV\,fm^{-3}}$]")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    # (b) c_s^2 / c^2
    ax = axes_e[0, 1]
    ax.axhline(1.0 / 3.0, color="0.45", ls=":", lw=1.0, label=r"$c_s^2/c^2 = 1/3$")
    ax.fill_between(u_g, np.percentile(cs_c_m, 16, axis=0), np.percentile(cs_c_m, 84, axis=0), color="#16a34a", alpha=0.28)
    ax.plot(u_g, np.median(cs_c_m, axis=0), color="#15803d", lw=2.1, label="Clusters-Only")
    ax.fill_between(u_g, np.percentile(cs_f_m, 16, axis=0), np.percentile(cs_f_m, 84, axis=0), color="#2563eb", alpha=0.20)
    ax.plot(u_g, np.median(cs_f_m, axis=0), color="#1e3a8a", ls="--", lw=1.9, label="Full $p+$Clusters")
    ax.set_xlim(0.5, 3.1); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$c_s^2 / c^2$ (SNM)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.86, 0.14))

    # (c) dv1/dy0 excitation function
    ax = axes_e[0, 2]
    ex_gev = np.array([e / 1000.0 for e in ENERGIES])
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sub_pp = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    sub_ppf = ch_f[rng.choice(len(ch_f), 80, replace=False)]
    for sp, lbl_s, scol, mk in [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("4He", "$^4\\mathrm{He}$", "#6d28d9", "D")]:
        y_e, e_e, lo_c, med_c, hi_c, med_f = [], [], [], [], [], []
        for elab in ENERGIES:
            j = key_to_idx[("v1", elab, sp, 0.0)]
            y_e.append(y_exp[j]); e_e.append(e_exp[j])
            mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
            lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
            med_f.append(np.median(mf))
        ax.errorbar(ex_gev, y_e, yerr=e_e, fmt=mk, ms=4.5, color=scol, mfc="white", mew=1.2, capsize=2.0, label=lbl_s)
        ax.fill_between(ex_gev, lo_c, hi_c, color=scol, alpha=0.18)
        ax.plot(ex_gev, med_c, color=scol, lw=1.8)
        ax.plot(ex_gev, med_f, color=scol, ls="--", lw=1.4)
    ax.set_xlim(0.30, 1.60); ax.set_ylim(0.25, 1.45)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]"); ax.set_ylabel(r"$dv_1/dy_0|_{y_0=0}$")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    # (d)-(f) 3-energy v2(u_t0) posterior predictive
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    for ci, (elab, ptag) in enumerate([(400, "(d) $0.4\\;A\\,\\mathrm{GeV}$"),
                                       (1000, "(e) $1.0\\;A\\,\\mathrm{GeV}$"),
                                       (1500, "(f) $1.5\\;A\\,\\mathrm{GeV}$")]):
        ax = axes_e[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(ux, [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                        fmt=mk, ms=4.2, color=scol, mfc="white", mew=1.1, capsize=1.6, lw=0.9)
            ux_v, lo_c, med_c, hi_c, med_f = [], [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None:
                    continue
                mc, _ = gps[j].predict(sub_pp); mf, _ = gps[j].predict(sub_ppf)
                ux_v.append(u0)
                lo_c.append(np.percentile(mc, 16)); med_c.append(np.median(mc)); hi_c.append(np.percentile(mc, 84))
                med_f.append(np.median(mf))
            if ux_v:
                ax.fill_between(ux_v, lo_c, hi_c, color=scol, alpha=0.18)
                ax.plot(ux_v, med_c, color=scol, lw=1.8)
                ax.plot(ux_v, med_f, color=scol, ls="--", lw=1.4)
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
            ax.legend(handles=[Line2D([0], [0], color=col, marker=mk, mfc="white", mew=1.1, ls="-", lw=1.5, ms=4.4, label=lb) for _, lb, col, mk in sp_v2],
                      frameon=False, loc="lower left", fontsize=7.8)
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_e.savefig(d / "fopi_7d_cs2peak_xs_eos_and_flow.png", dpi=260)
    plt.close(fig_e)
    print("Saved fopi_7d_cs2peak_xs_corner.png and fopi_7d_cs2peak_xs_eos_and_flow.png")


if __name__ == "__main__":
    main()
