#!/usr/bin/env python3
"""
5D Universal-Kriging Gaussian-Process Emulator + Goodman-Weare Ensemble MCMC
for the Extended 4-Term Skyrme + Variable Effective-Mass Interaction:
  theta = (K_0 [MeV], Q_0 [MeV], m*_0/m_N, L [MeV], alpha_aniso in [0, 1])
Conditioned on HADES Au+Au (1.23 AGeV) Centrality Flow: dv1/dy', v2, d^2v2/d(y')^2.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_hades_flow import CENT_TAGS, HEP_EPJA, OUT_DIR, parse_hep_yaml
from run_hades_bayesian_mcmc import DESIGN_DIR, extract_single_ctrp_cent
from run_hades_ext_skyrme_design import EXT_DIR, RHO0, cmd_from_mstar_ratio, e_kmp_snm, mstar_ratio_from_cmd

BOUNDS5 = np.array([
    [180.0, 380.0],   # K_0 [MeV]
    [-500.0, 240.0],  # Q_0 [MeV]
    [0.65,  0.90],    # m*_0 / m_N
    [42.0,  110.0],   # L [MeV]
    [0.0,   1.0],     # alpha_aniso
])


def two_term_q0_mev(K0_mev: float, cmd_gev: float = -0.102) -> float:
    """Exact third-derivative skewness Q_0 [MeV] of the baseline 2-term Skyrme A*u + B*u^sigma."""
    h = 2e-3
    em2, em1, e0, ep1, ep2 = [e_kmp_snm(1.0 + k * h, cmd_gev) for k in (-2, -1, 0, 1, 2)]
    d1 = (-ep2 + 8 * ep1 - 8 * em1 + em2) / (12 * h)
    d2 = (-ep2 + 16 * ep1 - 30 * e0 + 16 * em1 - em2) / (12 * h * h)
    d3 = (ep2 - 2 * ep1 + 2 * em1 - em2) / (2 * h ** 3)
    denom = e0 - (-0.0160) - d1
    sig = (K0_mev * 1e-3 / 9.0 - d2) / denom
    bsk = ((sig + 1.0) / (sig - 1.0)) * denom
    q0_gev = 27.0 * (d3 + (bsk / (sig + 1.0)) * sig * (sig - 1.0) * (sig - 2.0))
    return float(q0_gev * 1e3)


def build_fast_eos_surrogate():
    """Precompute polynomial table of e_kmp(u; m*/m) on m*/m in [0.64, 0.91] for fast vectorized stability & pressure bands."""
    ms_grid = np.linspace(0.64, 0.91, 15)
    u_grid = np.linspace(0.40, 3.10, 55)
    E_tab = np.zeros((len(ms_grid), len(u_grid)))
    D_tab = np.zeros((len(ms_grid), 4))  # e0, d1, d2, d3 at u=1
    h = 2e-3
    for i, ms in enumerate(ms_grid):
        cmd = cmd_from_mstar_ratio(float(ms))
        for j, u in enumerate(u_grid):
            E_tab[i, j] = e_kmp_snm(float(u), cmd)
        em2, em1, e0, ep1, ep2 = [e_kmp_snm(1.0 + k * h, cmd) for k in (-2, -1, 0, 1, 2)]
        D_tab[i, 0] = e0
        D_tab[i, 1] = (-ep2 + 8 * ep1 - 8 * em1 + em2) / (12 * h)
        D_tab[i, 2] = (-ep2 + 16 * ep1 - 30 * e0 + 16 * em1 - em2) / (12 * h * h)
        D_tab[i, 3] = (ep2 - 2 * ep1 + 2 * em1 - em2) / (2 * h ** 3)
    return ms_grid, u_grid, E_tab, D_tab


def eval_ext_eos_batch(K0: np.ndarray, Q0: np.ndarray, ms: np.ndarray, ms_grid, u_grid, E_tab, D_tab):
    """Vectorized E_SNM/A(u) [MeV] and P_SNM(u) [MeV/fm^3] for batch of (K0, Q0, m*/m)."""
    e0 = np.interp(ms, ms_grid, D_tab[:, 0])
    d1 = np.interp(ms, ms_grid, D_tab[:, 1])
    d2 = np.interp(ms, ms_grid, D_tab[:, 2])
    d3 = np.interp(ms, ms_grid, D_tab[:, 3])
    r0 = -0.0160 - e0
    r1 = -d1
    r2 = (K0 * 1e-3) / 9.0 - d2
    r3 = (Q0 * 1e-3) / 27.0 - d3
    c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0)
    c4 = (r3 + (8.0 / 27.0) * c2) / 6.0
    c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4
    c1 = r0 - c2 - c3 - c4

    idx = np.clip(np.searchsorted(ms_grid, ms) - 1, 0, len(ms_grid) - 2)
    w = (ms - ms_grid[idx]) / (ms_grid[idx + 1] - ms_grid[idx])
    ek = (1.0 - w)[:, None] * E_tab[idx] + w[:, None] * E_tab[idx + 1]
    u = u_grid[None, :]
    e_tot_gev = ek + c1[:, None] * u + c2[:, None] * (u ** (4.0 / 3.0)) + c3[:, None] * (u ** 2) + c4[:, None] * (u ** 3)
    e_mev = e_tot_gev * 1e3
    du = u_grid[1] - u_grid[0]
    de_du = np.gradient(e_mev, du, axis=1)
    p_mev_fm3 = RHO0 * (u ** 2) * de_du
    # Supra-saturation stability: dP/du > 0 for u in [1.05, 3.0]
    u_sup = (u_grid >= 1.05) & (u_grid <= 3.00)
    dp_du = np.diff(p_mev_fm3[:, u_sup], axis=1)
    stable = np.all(dp_du > 0.05, axis=1)
    return e_mev, p_mev_fm3, stable


class UniversalKrigingGP5D:
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, y_err: np.ndarray):
        valid = np.isfinite(y) & np.isfinite(y_err) & (y_err < 0.35)
        if np.count_nonzero(valid) < 12:
            valid = np.isfinite(y) & np.isfinite(y_err)
        self.X = (X_raw[valid] - BOUNDS5[:, 0]) / (BOUNDS5[:, 1] - BOUNDS5[:, 0])
        self.y = y[valid]
        self.nug_mc = np.maximum(y_err[valid], 2e-3) ** 2
        H = np.column_stack([np.ones(len(self.X)), self.X])
        W = np.diag(1.0 / np.maximum(self.nug_mc, 1e-4))
        beta0 = np.linalg.pinv(H.T @ W @ H) @ (H.T @ W @ self.y)
        res0 = self.y - H @ beta0
        s0 = max(float(np.std(res0)), 2e-3)

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0])
            ls = np.exp(hp[1:6])
            sn2 = math.exp(2.0 * hp[6])
            K = self._kern(self.X, self.X, sf2, ls) + np.diag(self.nug_mc + sn2 + 1e-6 * sf2)
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1e9
            alpha = np.linalg.solve(K, res0)
            return 0.5 * (float(res0 @ alpha) + logdet) + 0.08 * float(np.sum(hp[1:6] ** 2))

        p0 = [math.log(s0), 0.15, 0.25, 0.25, 0.25, 0.20, math.log(0.35 * s0)]
        bnds = [(-8, 2.5)] + [(-0.40, 1.45)] * 5 + [(-9.0, 0.0)]
        opt = minimize(nll, p0, method="L-BFGS-B", bounds=bnds)
        self.sf2 = math.exp(2.0 * opt.x[0])
        self.ls = np.exp(opt.x[1:6])
        self.sn2 = math.exp(2.0 * opt.x[6])
        self.nug = self.nug_mc + self.sn2
        self.H = H
        self.K = self._kern(self.X, self.X, self.sf2, self.ls) + np.diag(self.nug + 1e-6 * self.sf2)
        self.K_inv = np.linalg.inv(self.K)
        self.C_beta = np.linalg.pinv(self.H.T @ self.K_inv @ self.H)
        self.beta = self.C_beta @ (self.H.T @ (self.K_inv @ self.y))
        self.res = self.y - self.H @ self.beta
        self.alpha = self.K_inv @ self.res

    @staticmethod
    def _kern(A: np.ndarray, B: np.ndarray, sf2: float, ls: np.ndarray):
        diff = (A[:, None, :] - B[None, :, :]) / ls[None, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-14)
        s5 = math.sqrt(5.0) * r
        return sf2 * (1.0 + s5 + (5.0 / 3.0) * (r * r)) * np.exp(-s5)

    def predict(self, X_raw_q: np.ndarray):
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS5[:, 0]) / (BOUNDS5[:, 1] - BOUNDS5[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Ks = self._kern(Xq, self.X, self.sf2, self.ls)
        mu = Hq @ self.beta + Ks @ self.alpha
        v_sk = np.maximum(0.0, self.sf2 + self.sn2 - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks))
        R = Hq - Ks @ (self.K_inv @ self.H)
        return mu, v_sk + np.maximum(0.0, np.einsum("ia,ab,ib->i", R, self.C_beta, R))

    def loo(self):
        d_inv = np.diag(self.K_inv)
        return self.y, self.y - self.alpha / d_inv, np.sqrt(np.maximum(1e-8, 1.0 / d_inv))


def stretch_mcmc_5d(log_prob_fn, init_valid_fn, n_walkers=96, n_burn=1100, n_steps=2800, seed=20261219):
    rng = np.random.default_rng(seed)
    pos = init_valid_fn(n_walkers, rng)
    lp = log_prob_fn(pos)
    chain = []
    a = 1.85
    half = n_walkers // 2
    ia, ib = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_burn + n_steps):
        for s_set, c_set in [(ia, ib), (ib, ia)]:
            z = ((a - 1.0) * rng.random(len(s_set)) + 1.0) ** 2 / a
            partners = pos[rng.choice(c_set, size=len(s_set), replace=True)]
            prop = partners + z[:, None] * (pos[s_set] - partners)
            lp_prop = log_prob_fn(prop)
            acc = np.log(rng.random(len(s_set))) < ((5 - 1) * np.log(z) + (lp_prop - lp[s_set]))
            pos[s_set[acc]] = prop[acc]
            lp[s_set[acc]] = lp_prop[acc]
        if step >= n_burn and (step - n_burn) % 2 == 0:
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0)


def main():
    ms_grid, u_grid, E_tab, D_tab = build_fast_eos_surrogate()
    ms_base = mstar_ratio_from_cmd(-0.102)
    base_rows = json.load(open(DESIGN_DIR / "design_observables_cache.json"))
    design_rows = []
    for r in base_rows:
        k0, l_v, al = r["theta"]
        q0 = two_term_q0_mev(float(k0), -0.102)
        design_rows.append({"name": r["name"], "theta5": [k0, q0, ms_base, l_v, al], "cent": r["cent"]})

    ext_cache = EXT_DIR / "ext_observables_cache.json"
    if ext_cache.exists():
        ext_rows = json.load(open(ext_cache))
    else:
        ext_meta = json.load(open(EXT_DIR / "ext_design_metadata.json"))
        ext_rows = []
        for dtag, dm in ext_meta.items():
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_single_ctrp_cent(EXT_DIR / f"{dtag}_{ck}.{an_tag}.ctrp") for ck, _, _ in CENT_TAGS}
                ext_rows.append({"name": f"{dtag}_{an_tag}",
                                 "theta5": [dm["K0_mev"], dm["Q0_mev"], dm["mstar_ratio"], dm["L_mev"], alpha],
                                 "cent": cdict})
        json.dump(ext_rows, open(ext_cache, "w"))
    design_rows.extend(ext_rows)
    X5 = np.array([r["theta5"] for r in design_rows])

    s3 = json.load(open(OUT_DIR / "hades_analysis_summary.json"))
    sp_map, cks = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}, [c[0] for c in CENT_TAGS]
    targets = []
    for fn, obs, grp, sfl in [("figure_10_v1_centrality.yaml", "dv1_dyp", "dv1", 0.050),
                              ("figure_10_v2_centrality.yaml", "v2", "v2", 0.015)]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            ptag = "pt_low" if "0.6" in ent["qualifiers"]["Pt [GeV/c]"] else "pt_high"
            if sp == "p" and ptag == "pt_high":
                continue
            for idx, (_, val, err) in enumerate(ent["points"]):
                targets.append((grp, cks[idx], sp, ptag, obs, float(val), float(err), math.hypot(sfl, 0.10 * abs(float(val)))))
    for sp in ("p", "d", "t"):
        for ptag in ("pt_low", "pt_mid", "pt_high"):
            if sp == "p" and ptag == "pt_high":
                continue
            ev, ee = s3["exp_d2v2_20_30"][sp][ptag]
            targets.append(("d2v2", "c20_30", sp, ptag, "d2v2_dyp2", float(ev), float(ee), math.hypot(0.050, 0.10 * abs(float(ev)))))

    gps, ly, lm, ls = [], [], [], []
    for grp, ck, sp, ptag, obs, val, err, sfl in targets:
        ym = np.array([r["cent"][ck][sp][ptag][obs][0] if r["cent"][ck][sp][ptag][obs][0] is not None else np.nan for r in design_rows])
        ye = np.array([r["cent"][ck][sp][ptag][obs][1] if r["cent"][ck][sp][ptag][obs][1] is not None else 0.06 for r in design_rows])
        gp = UniversalKrigingGP5D(X5, ym, ye)
        gps.append((grp, gp, val, err, sfl))
        y0, m0, s0 = gp.loo()
        ly.extend(y0.tolist()); lm.extend(m0.tolist()); ls.extend(s0.tolist())

    lo, hi = BOUNDS5[:, 0], BOUNDS5[:, 1]
    def make_lp(grps, chieft_L=False):
        sub = [g for g in gps if g[0] in grps]
        def lp_fn(Th):
            out = np.full(len(Th), -np.inf)
            in_b = np.all((Th >= lo) & (Th <= hi), axis=1)
            if not np.any(in_b):
                return out
            Tb = Th[in_b]
            _, _, stab = eval_ext_eos_batch(Tb[:, 0], Tb[:, 1], Tb[:, 2], ms_grid, u_grid, E_tab, D_tab)
            idx_ok = np.where(in_b)[0][stab]
            if len(idx_ok) == 0:
                return out
            Tok = Th[idx_ok]
            acc = np.zeros(len(Tok))
            if chieft_L:
                acc -= 0.5 * ((Tok[:, 3] - 59.80) / 4.10) ** 2
            for _, gp, val, err, sfl in sub:
                mu, v_gp = gp.predict(Tok)
                vt = err * err + sfl * sfl + v_gp
                acc -= 0.5 * (((mu - val) ** 2) / vt + np.log(vt))
            out[idx_ok] = acc
            return out
        return lp_fn

    def init_valid(nw, rng):
        pts = []
        while len(pts) < nw:
            cand = lo + (hi - lo) * rng.uniform(0.10, 0.90, size=(nw * 2, 5))
            _, _, st = eval_ext_eos_batch(cand[:, 0], cand[:, 1], cand[:, 2], ms_grid, u_grid, E_tab, D_tab)
            pts.extend(cand[st].tolist())
        return np.array(pts[:nw])

    chains = {
        "ext_joint":        stretch_mcmc_5d(make_lp({"dv1", "v2", "d2v2"}, False), init_valid, seed=301),
        "ext_joint_chieft": stretch_mcmc_5d(make_lp({"dv1", "v2", "d2v2"}, True),  init_valid, seed=302),
        "ext_dv1_only":     stretch_mcmc_5d(make_lp({"dv1"}, False),               init_valid, seed=303),
        "ext_v2_only":      stretch_mcmc_5d(make_lp({"v2"}, False),                init_valid, seed=304),
        "ext_d2v2_only":    stretch_mcmc_5d(make_lp({"d2v2"}, False),              init_valid, seed=305),
    }

    # Model Bayes Factor: Extended 5D Skyrme vs Minimal 3D 2-Term Skyrme submanifold (Q0=Q0_2term(K0), m*/m=0.7928)
    rng_bf = np.random.default_rng(909)
    mc5 = init_valid(25000, rng_bf)
    k3 = rng_bf.uniform(180.0, 380.0, size=25000)
    q3 = np.array([two_term_q0_mev(float(k)) for k in k3])
    mc3 = np.column_stack([k3, q3, np.full(25000, ms_base), rng_bf.uniform(42.0, 110.0, size=25000), rng_bf.uniform(0.0, 1.0, size=25000)])
    lp_f = make_lp({"dv1", "v2", "d2v2"}, True)
    l5, l3 = lp_f(mc5), lp_f(mc3)
    l5, l3 = l5[np.isfinite(l5)], l3[np.isfinite(l3)]
    mm = max(float(np.max(l5)), float(np.max(l3)))
    ln_bf_ext_vs_min = math.log(float(np.mean(np.exp(l5 - mm))) / max(1e-300, float(np.mean(np.exp(l3 - mm)))))

    # Cold SNM E/A(rho) and Pressure P_SNM(rho) bands from ext_joint_chieft and ext_joint
    eos_bands = {}
    for ck_name in ("ext_joint", "ext_joint_chieft"):
        dr = chains[ck_name][np.linspace(0, len(chains[ck_name]) - 1, 2000, dtype=int)]
        em, pm, _ = eval_ext_eos_batch(dr[:, 0], dr[:, 1], dr[:, 2], ms_grid, u_grid, E_tab, D_tab)
        eos_bands[ck_name] = {
            "u": u_grid.tolist(),
            "E_q": np.percentile(em, [2.5, 16.0, 50.0, 84.0, 97.5], axis=0).tolist(),
            "P_q": np.percentile(pm, [2.5, 16.0, 50.0, 84.0, 97.5], axis=0).tolist(),
        }

    ly_a, lm_a, ls_a = np.array(ly), np.array(lm), np.array(ls)
    r2_loo = 1.0 - float(np.sum((ly_a - lm_a) ** 2) / np.sum((ly_a - np.mean(ly_a)) ** 2))
    z_rms = float(np.sqrt(np.mean(((ly_a - lm_a) / np.maximum(ls_a, 1e-3)) ** 2)))
    out = {"n_design": len(design_rows), "n_targets": len(targets), "loo_r2": r2_loo, "loo_z_rms": z_rms,
           "ln_bf_ext_vs_min_chieft": ln_bf_ext_vs_min, "design_X5": X5.tolist(), "posteriors": {}, "eos_bands": eos_bands}
    pnames = ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "alpha_aniso"]
    for cname, ch in chains.items():
        ps = {}
        for j, pn in enumerate(pnames):
            q16, q50, q84, q025, q975 = np.percentile(ch[:, j], [16.0, 50.0, 84.0, 2.5, 97.5])
            ps[pn] = {"median": float(q50), "err_lo": float(q50 - q16), "err_hi": float(q84 - q50), "ci95": [float(q025), float(q975)]}
        out["posteriors"][cname] = ps
        np.save(EXT_DIR / f"mcmc5_{cname}.npy", ch[::4].astype(np.float32))

    json.dump(out, open(EXT_DIR / "ext_bayesian_summary.json", "w"), indent=2)
    print(f"=== EXTENDED-SKYRME 5D GP+MCMC COMPLETE ({len(design_rows)} design pts, R^2_LOO={r2_loo:.4f}, z_RMS={z_rms:.3f}) ===")
    print(f"Model Bayes Factor (chiEFT L-prior): ln B(Extended 5D Skyrme / Minimal 2-Term Skyrme) = {ln_bf_ext_vs_min:+.2f}")
    for cname, ps in out["posteriors"].items():
        print(f"  {cname:16s}: K0={ps['K0_mev']['median']:.1f}(+{ps['K0_mev']['err_hi']:.1f}/-{ps['K0_mev']['err_lo']:.1f}) | "
              f"Q0={ps['Q0_mev']['median']:+.0f}(+{ps['Q0_mev']['err_hi']:.0f}/-{ps['Q0_mev']['err_lo']:.0f}) | "
              f"m*/m={ps['mstar_ratio']['median']:.3f}(+{ps['mstar_ratio']['err_hi']:.3f}/-{ps['mstar_ratio']['err_lo']:.3f}) | "
              f"L={ps['L_mev']['median']:.1f}(+{ps['L_mev']['err_hi']:.1f}/-{ps['L_mev']['err_lo']:.1f}) | "
              f"alpha={ps['alpha_aniso']['median']:.2f}")


if __name__ == "__main__":
    main()
