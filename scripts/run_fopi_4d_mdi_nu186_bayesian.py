#!/usr/bin/env python3
"""
4D Bayesian Extraction of the Momentum-Dependent Mean Field
  theta4 = (m*_0/m_N, Lambda_0 [GeV/c], kappa_md, beta_Lambda)
at FIXED larger in-medium cross-sections (nu_xs = 1.86) and FIXED best Soft->Peak->Conformal EoS
  (K0 = 176.5 MeV, Q0 = -324.6 MeV, A_step = 10.4 MeV, u_t = 2.55, w_t = 0.18, u_c = 3.00)
against FOPI Au+Au (0.4, 1.0, 1.5 A GeV) collective flow + Hama n_0 optical potential.

42 GPU jobs (14 causal 4D LHS points x 3 energies, 100 events/run, deterministic signed 4D Cooper-Frye)
cached in output/fopi_4d_mdi_nu186_bayesian/runs/.
"""
from __future__ import annotations

import json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_4dmdi")

import numpy as np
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
from run_and_plot_joint_hades_fopi_5d_bayesian import FOPI_JSON
from run_and_plot_fopi_8d_mdi_bayesian import eval_optical_potential_mev
from plot_extracted_8d_eos_esym_and_mdi import eval_mstar_curve
import make_conventional_aps_figures as fig_mod
import run_fopi_7d_cs2peak_xs_bayesian as b7

BIN_FP32 = ROOT / "build" / "cluster_transport_fp32"
OUT_DIR = ROOT / "output" / "fopi_4d_mdi_nu186_bayesian"
RUNS_DIR = OUT_DIR / "runs"
ARTIFACT_DIR = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")
ASSETS_DIR = ROOT / "assets"

ENERGIES = [400, 1000, 1500]
NEV_C2 = 100

# Fixed best 7D Soft -> Peak -> c_s^2=1/3 EoS & larger cross-section scale nu_xs = 1.86
FIXED_K0     = 176.5
FIXED_Q0     = -324.6
FIXED_ASTEP  = 10.4
FIXED_UT     = 2.55
FIXED_WT     = 0.18
FIXED_UC     = 3.00
FIXED_NU_XS  = 1.86
FIXED_ESYM   = 31.198
FIXED_L      = 52.80
FIXED_KSYM   = -187.00
FIXED_MISO   = 9.687

BOUNDS_4D = np.array([
    [0.68, 0.90],   # m*_0 / m_N
    [0.35, 0.85],   # Lambda_0 [GeV/c]
    [0.00, 0.60],   # kappa_md (0 = linear GBD)
    [-0.15, 0.25],  # beta_Lambda
], dtype=float)
NAMES_4D = ["mstar0", "Lambda0", "kappa_md", "beta_Lam"]
LABELS_4D = [r"$m^*_0/m_N$", r"$\Lambda_0$ [GeV/$c$]", r"$\kappa_{\mathrm{md}}$", r"$\beta_\Lambda$"]

# Hama proton-nucleus optical potential at n_0 (p [GeV/c], U [MeV])
HAMA_P = np.array([0.18, 0.30, 0.42, 0.55, 0.68, 0.82, 0.98, 1.15, 1.30])
HAMA_U = np.array([-52.0, -40.0, -25.0, -8.0, +7.0, +18.0, +25.0, +28.0, +29.0])


def build_or_load_design(surr: Fast8DEosSurrogate, n_pts: int = 14) -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    des_fp = OUT_DIR / "design_4d_mdi_nu186.json"
    if des_fp.exists():
        return json.load(open(des_fp, "r", encoding="utf-8"))

    # 3 anchors: current median, linear GBD (kappa=0), and strong saturation (kappa=0.5)
    anchors = [
        [0.788, 0.445, 0.109, +0.053],
        [0.750, 0.560, 0.000,  0.000],
        [0.800, 0.580, 0.500, +0.050],
    ]
    pts = list(anchors)
    rng = np.random.default_rng(20261222)
    cand = BOUNDS_4D[:, 0] + rng.random((2000, 4)) * (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
    span = BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0]
    while len(pts) < n_pts:
        sel = np.asarray(pts, dtype=float)
        dmin = np.min(np.linalg.norm((cand[:, None, :] - sel[None, :, :]) / span, axis=2), axis=1)
        pts.append(cand[int(np.argmax(dmin))].tolist())

    design = []
    for i, th in enumerate(pts):
        cmd_mev = float(surr.cmd_batch_gev(np.array([th[0]]), np.array([th[1]]))[0]) * 1e3
        design.append({
            "id": i,
            "tag": f"m{i:02d}",
            "theta4": [round(float(x), 4) for x in th],
            "cmd_mev": round(cmd_mev, 3),
        })
    json.dump(design, open(des_fp, "w", encoding="utf-8"), indent=2)
    print(f"Created {len(design)}-point 4D MDI LHS design -> {des_fp}")
    return design


def run_one_job(pt: dict, elab: int, seed: int) -> tuple[str, int, float, bool]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tag = pt["tag"]
    grid_json = RUNS_DIR / f"{tag}_{elab:04d}.integrate_ov1.json"
    if grid_json.exists() and grid_json.stat().st_size > 1000:
        return tag, elab, 0.0, True

    ms, lam0, kap, bl = pt["theta4"]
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
        "--k0-mev", f"{FIXED_K0:.3f}", "--q0-mev", f"{FIXED_Q0:.3f}",
        "--cmd-mev", f"{pt['cmd_mev']:.3f}", "--lam-md-gev", f"{lam0:.4f}",
        "--md-sat-kappa", f"{kap:.4f}", "--md-lam-beta", f"{bl:.4f}",
        "--esym-mev", f"{FIXED_ESYM:.3f}", "--lsym-mev", f"{FIXED_L:.2f}",
        "--ksym-mev", f"{FIXED_KSYM:.2f}", "--md-iso-mev", f"{FIXED_MISO:.3f}",
        "--eos-step-mev", f"{FIXED_ASTEP:.3f}", "--eos-step-ut", f"{FIXED_UT:.4f}", "--eos-step-wt", f"{FIXED_WT:.4f}",
        "--eos-conformal-uc", f"{FIXED_UC:.4f}",
        "--in-medium-ec", "on", "--in-medium-xs", "on", "--xs-screen-nu", f"{FIXED_NU_XS:.4f}",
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


class GP4D:
    """Anisotropic Matern-5/2 GP emulator over 4D normalized unit cube."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, nug: float = 0.005):
        self.X = (X_raw - BOUNDS_4D[:, 0]) / (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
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
            sf2 = math.exp(2.0 * hp[0]); ls = np.exp(hp[1:1 + d]); sn2 = math.exp(2.0 * hp[1 + d])
            K = kern(self.X, self.X, ls, sf2) + np.diag(np.full(len(self.X), self.nug + sn2))
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1e9
            return 0.5 * (float(self.yn @ np.linalg.solve(K, self.yn)) + logdet) + 0.06 * float(np.sum((hp[1:1 + d] - 0.35) ** 2))

        p0 = [0.0] + [0.35] * d + [-2.5]
        bnds = [(-3.0, 2.0)] + [(-0.4, 2.2)] * d + [(-6.0, -0.5)]
        res = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        hp = res.x
        self.sf2 = math.exp(2.0 * hp[0]); self.ls = np.exp(hp[1:1 + d]); self.sn2 = math.exp(2.0 * hp[1 + d])
        K = kern(self.X, self.X, self.ls, self.sf2) + np.diag(np.full(len(self.X), self.nug + self.sn2))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.yn))

    def predict(self, X_new: np.ndarray):
        Xn = (np.atleast_2d(X_new) - BOUNDS_4D[:, 0]) / (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
        diff = (Xn[:, None, :] - self.X[None, :, :]) / self.ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12)
        s5 = math.sqrt(5.0) * r
        Ks = self.sf2 * (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        v = np.linalg.solve(self.L, Ks.T)
        var = np.maximum(1e-8, self.sf2 - np.sum(v * v, axis=0)) * (self.y_std ** 2)
        return mu, var


def run_mcmc_4d(surr: Fast8DEosSurrogate, gps: list[GP4D], y_exp: np.ndarray, e_exp: np.ndarray,
                mask_obs: np.ndarray, s2_birge: float, use_hama: bool = True, seed: int = 42,
                n_walkers: int = 32, n_steps: int = 1000, burn: int = 350):
    active_idx = np.where(mask_obs)[0]
    y_e = y_exp[active_idx]
    e2_e = (e_exp[active_idx] ** 2) * s2_birge

    def log_post(th):
        if np.any(th < BOUNDS_4D[:, 0]) or np.any(th > BOUNDS_4D[:, 1]):
            return -np.inf
        lp = 0.0
        if use_hama:
            th8 = np.array([[FIXED_K0, FIXED_Q0, th[0], th[1], th[2], th[3], FIXED_L, FIXED_KSYM]])
            u_h = eval_optical_potential_mev(th8, 1.0, HAMA_P, surr)[0]
            # Gentle Hama n_0 optical-potential prior (10 MeV uncertainty per point)
            lp = -0.5 * float(np.sum(((u_h - HAMA_U) / 10.0) ** 2))
        chi2 = 0.0
        for k, j in enumerate(active_idx):
            mu, var = gps[j].predict(th)
            tot_v = e2_e[k] + float(var[0]) * s2_birge
            chi2 += ((float(mu[0]) - y_e[k]) ** 2) / tot_v + math.log(tot_v)
        return lp - 0.5 * chi2

    rng = np.random.default_rng(seed)
    X_w = BOUNDS_4D[:, 0] + rng.random((n_walkers, 4)) * (BOUNDS_4D[:, 1] - BOUNDS_4D[:, 0])
    lp_w = np.array([log_post(x) for x in X_w], dtype=float)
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
                if np.isfinite(lp_p) and math.log(rng.random()) < (4 - 1) * math.log(z) + (lp_p - lp_w[i]):
                    X_w[i] = prop; lp_w[i] = lp_p; acc += 1
        if step >= burn and (step - burn) % 3 == 0:
            chain.append(X_w.copy())
    ch = np.vstack(chain)
    print(f"MCMC 4D done: {len(ch)} draws, acc={acc / (n_steps * n_walkers):.2f}")
    return ch


def main():
    surr = Fast8DEosSurrogate()
    design = build_or_load_design(surr, n_pts=14)

    jobs = []
    seed = 83001
    for pt in design:
        for elab in ENERGIES:
            jobs.append((pt, elab, seed))
            seed += 11

    t0 = time.time()
    n_done = 0
    print(f"=== Launching {len(jobs)} GPU Jobs (14 4D-MDI pts x 3 energies, nu_xs={FIXED_NU_XS}, nev={NEV_C2}, workers=2) ===")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one_job, *j) for j in jobs]
        for f in as_completed(futs):
            tag, elab, dt_s, cached = f.result()
            n_done += 1
            if not cached or n_done % 14 == 0:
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
            val = float(coef[0]); err = math.hypot(float(np.sqrt(cov[0, 0])), 0.15 * abs(val))
            exp_map[("v1", elab, sp, 0.0)] = (val, err)
        for sp in ("p", "d", "t"):
            for pt in fe["v2_ut0_y0_lt_04"][sp]:
                uc = float(pt["ut0"])
                if 0.24 <= uc < 1.00:
                    exp_map[("v2", elab, sp, round(uc, 3))] = (float(pt["v2"]), max(float(pt["err"]), 0.005))

    keys = sorted(exp_map.keys())
    X_des = np.array([pt["theta4"] for pt in design], dtype=float)
    Y_des = np.zeros((len(design), len(keys)), dtype=float)
    for i, pt in enumerate(design):
        obs_i = {}
        for elab in ENERGIES:
            obs_i.update(b7.extract_observables(RUNS_DIR / f"{pt['tag']}_{elab:04d}.integrate_ov1.json", elab, fopi_all[str(elab)]))
        for j, k in enumerate(keys):
            Y_des[i, j] = obs_i.get(k, np.nan)

    valid_k = [j for j in range(len(keys)) if np.all(np.isfinite(Y_des[:, j]))]
    keys = [keys[j] for j in valid_k]
    Y_des = Y_des[:, valid_k]
    y_exp = np.array([exp_map[k][0] for k in keys], dtype=float)
    e_exp = np.array([exp_map[k][1] for k in keys], dtype=float)
    is_cluster = np.array([k[2] != "p" for k in keys], dtype=bool)
    is_all = np.ones(len(keys), dtype=bool)

    print(f"Training {len(keys)} 4D GP emulators (clusters={int(np.sum(is_cluster))}, full={len(keys)})...")
    gps = [GP4D(X_des, Y_des[:, j], nug=0.005 if keys[j][0] == "v2" else 0.025) for j in range(len(keys))]

    chi2_c = np.min(np.mean(((Y_des[:, is_cluster] - y_exp[is_cluster]) / e_exp[is_cluster]) ** 2, axis=1))
    chi2_f = np.min(np.mean(((Y_des - y_exp) / e_exp) ** 2, axis=1))
    s2_c = max(1.0, float(chi2_c)); s2_f = max(1.0, float(chi2_f))
    print(f"Birge s^2: Clusters-Only={s2_c:.2f}, Full={s2_f:.2f}")

    ch_c = run_mcmc_4d(surr, gps, y_exp, e_exp, is_cluster, s2_c, use_hama=True, seed=301)
    ch_f = run_mcmc_4d(surr, gps, y_exp, e_exp, is_all, s2_f, use_hama=True, seed=402)
    ch_flat = run_mcmc_4d(surr, gps, y_exp, e_exp, is_all, s2_f, use_hama=False, seed=503)
    np.save(OUT_DIR / "mcmc4d_clusters.npy", ch_c)
    np.save(OUT_DIR / "mcmc4d_full.npy", ch_f)
    np.save(OUT_DIR / "mcmc4d_full_nohama.npy", ch_flat)

    for nm_c, ch in [("Clusters-Only (+Hama)", ch_c), ("Full p+Clusters (+Hama)", ch_f), ("Full p+Clusters (FOPI-Only, No Hama)", ch_flat)]:
        print(f"\n=== 4D MDI Posterior: {nm_c} ===")
        for d, nm in enumerate(NAMES_4D):
            l, m, h = np.percentile(ch[:, d], [16, 50, 84])
            print(f"  {nm:10s} = {m:7.3f} (+{h-m:.3f}/-{m-l:.3f})")

    # 1. 4D Corner Plot
    fig_mod.set_aps_rc()
    fig_c, axes_c = plt.subplots(4, 4, figsize=(7.6, 7.6))
    fig_c.subplots_adjust(left=0.11, right=0.98, top=0.96, bottom=0.10, wspace=0.08, hspace=0.08)
    for i in range(4):
        for j in range(4):
            ax = axes_c[i, j]
            if j > i:
                ax.axis("off"); continue
            if i == j:
                bins = np.linspace(BOUNDS_4D[i, 0], BOUNDS_4D[i, 1], 24)
                ax.hist(ch_flat[:, i], bins=bins, density=True, histtype="step", color="0.45", lw=1.4, ls=":")
                ax.hist(ch_c[:, i], bins=bins, density=True, color="#16a34a", alpha=0.30)
                ax.hist(ch_c[:, i], bins=bins, density=True, histtype="step", color="#15803d", lw=1.6)
                ax.hist(ch_f[:, i], bins=bins, density=True, histtype="step", color="#dc2626", lw=1.9)
                ax.set_yticks([]); ax.set_xlim(BOUNDS_4D[i])
                l, m, h = np.percentile(ch_f[:, i], [16, 50, 84])
                ax.set_title(f"${m:.3f}^{{+{h-m:.3f}}}_{{-{m-l:.3f}}}$", fontsize=7.8, pad=2.5)
            else:
                ax.scatter(ch_c[::6, j], ch_c[::6, i], s=2.2, color="#15803d", alpha=0.18, rasterized=True)
                ax.scatter(ch_f[::6, j], ch_f[::6, i], s=2.2, color="#dc2626", alpha=0.20, rasterized=True)
                ax.set_xlim(BOUNDS_4D[j]); ax.set_ylim(BOUNDS_4D[i])
            fig_mod.style_aps_ax(ax, square=True)
            if i < 3: ax.set_xticklabels([])
            else: ax.set_xlabel(LABELS_4D[j], fontsize=9.0)
            if j > 0 or i == 0: ax.set_yticklabels([])
            else: ax.set_ylabel(LABELS_4D[i], fontsize=9.0)
    fig_c.legend(handles=[
        Line2D([0], [0], color="#dc2626", lw=2.0, label="Full ($p+$Clusters) + Hama"),
        Patch(facecolor="#16a34a", edgecolor="#15803d", alpha=0.38, lw=1.4, label="Clusters-Only + Hama"),
        Line2D([0], [0], color="0.45", ls=":", lw=1.6, label="Full (FOPI-Only, No Hama)"),
    ], loc="upper right", bbox_to_anchor=(0.97, 0.95), frameon=False, fontsize=8.8)
    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_c.savefig(d / "fopi_4d_mdi_nu186_corner.png", dpi=250)
    plt.close(fig_c)

    # 2. Optical potential U(n_B, p), m*(n_B)/m_N, <v2>(E_lab), and 3-energy v2(u_t0)
    rng = np.random.default_rng(77)
    sub_f = ch_f[rng.choice(len(ch_f), 160, replace=False)]
    sub_c = ch_c[rng.choice(len(ch_c), 160, replace=False)]
    th8_f = np.column_stack([np.full(len(sub_f), FIXED_K0), np.full(len(sub_f), FIXED_Q0),
                             sub_f, np.full(len(sub_f), FIXED_L), np.full(len(sub_f), FIXED_KSYM)])
    gbd_ref = np.array([[FIXED_K0, FIXED_Q0, 0.7505, 0.560, 0.0, 0.0, FIXED_L, FIXED_KSYM]])

    fig_p, axes_p = plt.subplots(2, 3, figsize=(11.6, 7.8))
    fig_p.subplots_adjust(left=0.075, right=0.985, top=0.955, bottom=0.090, wspace=0.25, hspace=0.25)

    # (a) Optical potential U(n_0, p) and U(2.5 n_0, p)
    ax = axes_p[0, 0]
    p_g = np.linspace(0.0, 1.38, 60)
    ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
    u10 = eval_optical_potential_mev(th8_f, 1.0, p_g, surr)
    u25 = eval_optical_potential_mev(th8_f, 2.5, p_g, surr)
    u25_gbd = eval_optical_potential_mev(gbd_ref, 2.5, p_g, surr)[0]
    ax.fill_between(p_g, np.percentile(u10, 16, axis=0), np.percentile(u10, 84, axis=0), color="#1d4ed8", alpha=0.25)
    ax.plot(p_g, np.median(u10, axis=0), color="#1e3a8a", lw=2.0, label=r"$U(n_0, p)$")
    ax.fill_between(p_g, np.percentile(u25, 16, axis=0), np.percentile(u25, 84, axis=0), color="#dc2626", alpha=0.28)
    ax.plot(p_g, np.median(u25, axis=0), color="#991b1b", lw=2.0, label=r"$U(2.5\,n_0, p)$")
    ax.plot(p_g, u25_gbd, color="0.30", ls=":", lw=1.6, label=r"Linear GBD ($2.5\,n_0$)")
    ax.errorbar(HAMA_P, HAMA_U, yerr=7.5, fmt="o", ms=4.2, color="black", mfc="white", mew=1.2, capsize=2.0, lw=1.0, label="Hama ($n_0$)")
    ax.set_xlim(0.0, 1.38); ax.set_ylim(-78.0, 185.0)
    ax.set_xlabel(r"$p$ [$\mathrm{GeV}/c$]"); ax.set_ylabel(r"$U(n_B, p)$ [MeV]")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(a)", tag_xy=(0.86, 0.14))

    # (b) Effective mass m*(n_B, p_F)/m_N
    ax = axes_p[0, 1]
    u_ms = np.linspace(0.10, 3.00, 32)
    ms_mat = eval_mstar_curve(th8_f, u_ms, surr)
    ms_gbd = eval_mstar_curve(gbd_ref, u_ms, surr)[0]
    ax.fill_between(u_ms, np.percentile(ms_mat, 16, axis=0), np.percentile(ms_mat, 84, axis=0), color="#dc2626", alpha=0.28, label="This work (68% CI)")
    ax.plot(u_ms, np.median(ms_mat, axis=0), color="#991b1b", lw=2.0)
    ax.plot(u_ms, ms_gbd, color="0.25", ls=":", lw=1.7, label=r"Linear GBD ($\kappa_{\mathrm{md}}=0$)")
    ax.set_xlim(0.10, 3.00); ax.set_ylim(0.55, 1.00)
    ax.set_xlabel(r"$n_B / n_0$"); ax.set_ylabel(r"$m^*(n_B, p_F) / m_N$")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(b)", tag_xy=(0.06, 0.14))

    # (c) <v2> vs E_lab
    ax = axes_p[0, 2]
    ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
    ex_gev = np.array([e / 1000.0 for e in ENERGIES])
    key_to_idx = {k: j for j, k in enumerate(keys)}
    sp_v2 = [("p", "$p$", "#0f766e", "o"), ("d", "$d$", "#1d4ed8", "s"), ("t", "$t$", "#b91c1c", "^")]
    sub_pp = ch_f[rng.choice(len(ch_f), 80, replace=False)]
    sub_ppc = ch_c[rng.choice(len(ch_c), 80, replace=False)]
    for sp, lbl_s, scol, mk in sp_v2:
        ye, ee, lo_f, med_f, hi_f, med_c = [], [], [], [], [], []
        for elab in ENERGIES:
            pts = [pt for pt in fopi_all[str(elab)]["v2_ut0_y0_lt_04"][sp] if 0.45 <= float(pt["ut0"]) <= 0.85]
            vals = np.array([float(pt["v2"]) for pt in pts])
            errs = np.maximum(np.array([float(pt["err"]) for pt in pts]), 0.004)
            ye.append(float(np.mean(vals))); ee.append(float(np.sqrt(np.mean(errs**2)) / math.sqrt(len(vals))))
            uc_l = [round(float(pt["ut0"]), 3) for pt in pts]
            mf_draws = np.mean([gps[key_to_idx[("v2", elab, sp, u0)]].predict(sub_pp)[0] for u0 in uc_l if ("v2", elab, sp, u0) in key_to_idx], axis=0)
            mc_draws = np.mean([gps[key_to_idx[("v2", elab, sp, u0)]].predict(sub_ppc)[0] for u0 in uc_l if ("v2", elab, sp, u0) in key_to_idx], axis=0)
            lo_f.append(np.percentile(mf_draws, 16)); med_f.append(np.median(mf_draws)); hi_f.append(np.percentile(mf_draws, 84))
            med_c.append(np.median(mc_draws))
        ax.errorbar(ex_gev, ye, yerr=ee, fmt=mk, ms=4.5, color=scol, mfc="white", mew=1.2, capsize=2.0, label=lbl_s)
        ax.fill_between(ex_gev, lo_f, hi_f, color=scol, alpha=0.20)
        ax.plot(ex_gev, med_f, color=scol, lw=1.9)
        ax.plot(ex_gev, med_c, color=scol, ls="--", lw=1.4)
    ax.set_xlim(0.30, 1.60); ax.set_ylim(-0.145, 0.020)
    ax.set_xlabel(r"$E_{\mathrm{lab}}$ [$A\,\mathrm{GeV}$]"); ax.set_ylabel(r"$\langle v_2 \rangle$ ($0.45\leq u_{t0}\leq 0.85$)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.8)
    fig_mod.style_aps_ax(ax, square=True, panel_tag="(c)", tag_xy=(0.86, 0.14))

    # (d)-(f) 3-energy v2(u_t0)
    for ci, (elab, ptag) in enumerate([(400, "(d) $0.4\\;A\\,\\mathrm{GeV}$"),
                                       (1000, "(e) $1.0\\;A\\,\\mathrm{GeV}$"),
                                       (1500, "(f) $1.5\\;A\\,\\mathrm{GeV}$")]):
        ax = axes_p[1, ci]
        ax.axhline(0.0, color="0.55", lw=0.75, ls="--")
        fe = fopi_all[str(elab)]
        for sp, lbl_s, scol, mk in sp_v2:
            ep = [p for p in fe["v2_ut0_y0_lt_04"][sp] if 0.24 <= float(p["ut0"]) < 1.00]
            ux = [float(p["ut0"]) for p in ep]
            ax.errorbar(ux, [p["v2"] for p in ep], yerr=[max(float(p["err"]), 0.004) for p in ep],
                        fmt=mk, ms=4.2, color=scol, mfc="white", mew=1.1, capsize=1.6, lw=0.9)
            ux_v, lo_f, med_f, hi_f = [], [], [], []
            for u0 in ux:
                j = key_to_idx.get(("v2", elab, sp, round(u0, 3)))
                if j is None: continue
                mf, _ = gps[j].predict(sub_pp)
                ux_v.append(u0); lo_f.append(np.percentile(mf, 16)); med_f.append(np.median(mf)); hi_f.append(np.percentile(mf, 84))
            if ux_v:
                ax.fill_between(ux_v, lo_f, hi_f, color=scol, alpha=0.20)
                ax.plot(ux_v, med_f, color=scol, lw=1.8)
        ax.set_xlim(0.22, 1.00); ax.set_ylim(-0.225, 0.045)
        ax.set_xlabel(r"$u_{t0}$")
        if ci == 0:
            ax.set_ylabel(r"$v_2(u_{t0})$ ($|y_0|<0.4$)")
        fig_mod.style_aps_ax(ax, square=True, panel_tag=ptag, tag_xy=(0.50, 0.94))

    for d in (ASSETS_DIR, ARTIFACT_DIR):
        fig_p.savefig(d / "fopi_4d_mdi_nu186_potential_and_flow.png", dpi=260)
    plt.close(fig_p)
    print("Saved fopi_4d_mdi_nu186_corner.png and fopi_4d_mdi_nu186_potential_and_flow.png")


if __name__ == "__main__":
    main()
