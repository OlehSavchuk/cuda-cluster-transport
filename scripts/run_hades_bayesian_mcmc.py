#!/usr/bin/env python3
"""
Heteroscedastic Gaussian-Process Emulator + Goodman-Weare Affine-Invariant Ensemble MCMC
Bayesian EOS & Shear-Anisotropy Inference on HADES Au+Au (1.23 AGeV) Centrality Data:
  - Observables: dv1/dy'|_{y'=0} vs centrality, v2|_{y'=0} vs centrality, d^2v2/d(y')^2|_{y'=0} vs centrality
  - Parameters : theta = (K_0 [MeV], L [MeV], alpha_aniso in [0, 1])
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
import cluster_transport_io as ctio
from analyze_hades_flow import (CENT_TAGS, GLAUBER_EPS2, HEP_EPJA, OUT_DIR, SPECIES_MAP,
                                even_curv_dyp2, extract_hades_exp_d2v2, odd_slope_dyp, parse_hep_yaml, wmean_err)

DESIGN_DIR = ROOT / "output" / "hades_auau1230_bayes_design"
PT_WINS = [("pt_low", 0.60, 0.90), ("pt_mid", 1.00, 1.50), ("pt_high", 1.50, 1.80)]
BOUNDS = np.array([[175.0, 385.0], [40.0, 112.0], [0.0, 1.0]])  # K0, L, alpha_aniso


def extract_single_ctrp_cent(fp: Path):
    hdr = ctio.read_ctrp_header(str(fp))
    d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
    ov = max(1, hdr["oversample"])
    sp = d["species_id"]
    keep = (sp == 0) | (sp == 2) | (sp == 6) | (sp == 7) | (sp == 28) | (sp == 30)
    sp, orig = sp[keep], d["origin"][keep]
    px, py, pz, E = d["px"][keep].astype(float), d["py"][keep].astype(float), d["pz"][keep].astype(float), d["E"][keep].astype(float)
    wy = d["weight"][keep].astype(float)
    w = np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy)
    pt = np.hypot(px, py)
    ycm = 0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))
    inv_pt = 1.0 / np.maximum(pt, 1e-12)
    cx, sy = px * inv_pt, py * inv_pt
    c1, c2 = cx, cx * cx - sy * sy
    res = {"pim_pip": float(np.sum(wy[sp == 28]) / max(1e-9, np.sum(wy[sp == 30])))}
    for sname, sid in SPECIES_MAP.items():
        ms = sp == sid
        res[sname] = {}
        for ptag, plo, phi in PT_WINS:
            mp = ms & (pt >= plo) & (pt < phi)
            s1, e1 = odd_slope_dyp(ycm[mp], c1[mp], w[mp], y_max=0.52)
            c2v, ec2v = even_curv_dyp2(ycm[mp], c2[mp], w[mp], y_max=0.62)
            mmid = mp & (np.abs(ycm) < 0.14)
            v2m, e2m, _ = wmean_err(c2[mmid], w[mmid])
            res[sname][ptag] = {"dv1_dyp": [s1, e1], "v2": [v2m, e2m], "d2v2_dyp2": [c2v, ec2v]}
    return res


def build_design_and_targets():
    s3 = json.load(open(OUT_DIR / "hades_analysis_summary.json"))
    cache_fp = DESIGN_DIR / "design_observables_cache.json"
    if cache_fp.exists():
        design_rows = json.load(open(cache_fp))
    else:
        meta_new = json.load(open(DESIGN_DIR / "design_metadata.json"))
        design_rows = []
        anchors = [("sm", 215.0, 92.99), ("chieft", 240.0, 59.80), ("hm", 380.0, 92.99)]
        for etag, k0, L_v in anchors:
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                m = s3["models"][f"{etag}_{an_tag}"]["centrality"]
                cdict = {ck: {sp: m[ck]["fig10"][sp] for sp in ("p", "d", "t")} for ck, _, _ in CENT_TAGS}
                for ck, _, _ in CENT_TAGS:
                    cdict[ck]["pim_pip"] = m[ck]["yields"]["pi-"] / max(1e-9, m[ck]["yields"]["pi+"])
                design_rows.append({"name": f"{etag}_{an_tag}", "theta": [k0, L_v, alpha], "cent": cdict})

        for dtag, dm in meta_new.items():
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_single_ctrp_cent(DESIGN_DIR / f"{dtag}_{ck}.{an_tag}.ctrp") for ck, _, _ in CENT_TAGS}
                design_rows.append({"name": f"{dtag}_{an_tag}", "theta": [dm["K0_mev"], dm["L_mev"], alpha], "cent": cdict})
        json.dump(design_rows, open(cache_fp, "w"))

    # Assemble experimental target list: (group, ck, sp, ptag, obs, exp_val, exp_err, sys_floor)
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    cks = [c[0] for c in CENT_TAGS]
    targets = []
    for fn, obs, grp, sfl in [("figure_10_v1_centrality.yaml", "dv1_dyp", "dv1", 0.050),
                              ("figure_10_v2_centrality.yaml", "v2", "v2", 0.015)]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            ptag = "pt_low" if "0.6" in ent["qualifiers"]["Pt [GeV/c]"] else "pt_high"
            if sp == "p" and ptag == "pt_high":
                continue  # Free-proton thermal tail at 1.5<pT<1.8 GeV/c has insufficient rapidity-binned counts in QMD design
            for idx, (_, val, err) in enumerate(ent["points"]):
                targets.append((grp, cks[idx], sp, ptag, obs, float(val), float(err), math.hypot(sfl, 0.10 * abs(float(val)))))

    exp_d2 = s3["exp_d2v2_20_30"]
    for sp in ("p", "d", "t"):
        for ptag in ("pt_low", "pt_mid", "pt_high"):
            if sp == "p" and ptag == "pt_high":
                continue
            ev, ee = exp_d2[sp][ptag]
            targets.append(("d2v2", "c20_30", sp, ptag, "d2v2_dyp2", float(ev), float(ee), math.hypot(0.050, 0.10 * abs(float(ev)))))

    return design_rows, targets


class LinearMaternGP:
    """Linear-trend + ARD Matern-5/2 heteroscedastic Gaussian Process emulator with trainable stratum nugget."""
    def __init__(self, X_raw: np.ndarray, y: np.ndarray, y_err: np.ndarray):
        valid = np.isfinite(y) & np.isfinite(y_err) & (y_err < 0.24)
        if np.count_nonzero(valid) < 6:
            valid = np.isfinite(y) & np.isfinite(y_err)
        self.X = (X_raw[valid] - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])
        self.y = y[valid]
        self.nug_mc = np.maximum(y_err[valid], 2e-3) ** 2
        H = np.column_stack([np.ones(len(self.X)), self.X])
        W = np.diag(1.0 / np.maximum(self.nug_mc, 1e-4))
        self.beta = np.linalg.pinv(H.T @ W @ H) @ (H.T @ W @ self.y)
        self.res = self.y - H @ self.beta
        s0 = max(float(np.std(self.res)), 2e-3)

        def nll(hp):
            sf2 = math.exp(2.0 * hp[0])
            ls = np.exp(hp[1:4])
            sn2 = math.exp(2.0 * hp[4])
            K = self._kern(self.X, self.X, sf2, ls) + np.diag(self.nug_mc + sn2 + 1e-6 * sf2)
            sign, logdet = np.linalg.slogdet(K)
            if sign <= 0:
                return 1e9
            alpha = np.linalg.solve(K, self.res)
            return 0.5 * (float(self.res @ alpha) + logdet) + 0.10 * float(np.sum(hp[1:4] ** 2))

        opt = minimize(nll, [math.log(s0), 0.1, 0.2, 0.2, math.log(0.35 * s0)], method="L-BFGS-B",
                       bounds=[(-8, 2.5), (-0.45, 1.35), (-0.35, 1.45), (-0.35, 1.45), (-9.0, 0.0)])
        self.sf2 = math.exp(2.0 * opt.x[0])
        self.ls = np.exp(opt.x[1:4])
        self.sn2 = math.exp(2.0 * opt.x[4])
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
        Xq = (np.atleast_2d(X_raw_q) - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])
        Hq = np.column_stack([np.ones(len(Xq)), Xq])
        Ks = self._kern(Xq, self.X, self.sf2, self.ls)
        mu = Hq @ self.beta + Ks @ self.alpha
        v_sk = np.maximum(0.0, self.sf2 + self.sn2 - np.einsum("ij,jk,ik->i", Ks, self.K_inv, Ks))
        R = Hq - Ks @ (self.K_inv @ self.H)
        v_uk = v_sk + np.maximum(0.0, np.einsum("ia,ab,ib->i", R, self.C_beta, R))
        return mu, v_uk

    def loo_predictions(self):
        # Exact Dubrule Leave-One-Out formula for GP residuals: r_loo = (K^-1 r) / diag(K^-1)
        d_inv = np.diag(self.K_inv)
        mu_loo = self.y - self.alpha / d_inv
        var_loo = np.maximum(1e-8, 1.0 / d_inv - self.nug)
        return self.y, mu_loo, np.sqrt(var_loo + self.nug)


def stretch_mcmc(log_prob_fn, n_walkers=64, n_burn=900, n_steps=2600, seed=20261217):
    rng = np.random.default_rng(seed)
    lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
    pos = lo + (hi - lo) * rng.uniform(0.12, 0.88, size=(n_walkers, 3))
    lp = log_prob_fn(pos)
    chain = []
    a = 2.0
    half = n_walkers // 2
    idx_a, idx_b = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_burn + n_steps):
        for s_set, c_set in [(idx_a, idx_b), (idx_b, idx_a)]:
            z = ((a - 1.0) * rng.random(len(s_set)) + 1.0) ** 2 / a
            partners = pos[rng.choice(c_set, size=len(s_set), replace=True)]
            prop = partners + z[:, None] * (pos[s_set] - partners)
            in_b = np.all((prop >= lo) & (prop <= hi), axis=1)
            lp_prop = np.full(len(s_set), -np.inf)
            if np.any(in_b):
                lp_prop[in_b] = log_prob_fn(prop[in_b])
            log_acc = (3 - 1) * np.log(z) + (lp_prop - lp[s_set])
            acc = np.log(rng.random(len(s_set))) < log_acc
            pos[s_set[acc]] = prop[acc]
            lp[s_set[acc]] = lp_prop[acc]
        if step >= n_burn and (step - n_burn) % 2 == 0:
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0)


def main():
    design_rows, targets = build_design_and_targets()
    X_des = np.array([r["theta"] for r in design_rows])
    gps, loo_y, loo_mu, loo_sig = [], [], [], []
    for grp, ck, sp, ptag, obs, val, err, sfl in targets:
        ym = np.array([r["cent"][ck][sp][ptag][obs][0] if r["cent"][ck][sp][ptag][obs][0] is not None else np.nan for r in design_rows])
        ye = np.array([r["cent"][ck][sp][ptag][obs][1] if r["cent"][ck][sp][ptag][obs][1] is not None else 0.05 for r in design_rows])
        gp = LinearMaternGP(X_des, ym, ye)
        gps.append((grp, gp, val, err, sfl))
        yv, muv, sv = gp.loo_predictions()
        loo_y.extend(yv.tolist()); loo_mu.extend(muv.tolist()); loo_sig.extend(sv.tolist())

    # Also build GPs for ALL 4-centrality curves of (dv1/dy', v2, d2v2/dy'^2) in pt_low & pt_high for posterior predictive bands!
    curve_gps = {}
    for obs in ("dv1_dyp", "v2", "d2v2_dyp2"):
        for ptag in ("pt_low", "pt_high"):
            for sp in ("p", "d", "t"):
                for ck, _, _ in CENT_TAGS:
                    ym = np.array([r["cent"][ck][sp][ptag][obs][0] if r["cent"][ck][sp][ptag][obs][0] is not None else np.nan for r in design_rows])
                    ye = np.array([r["cent"][ck][sp][ptag][obs][1] if r["cent"][ck][sp][ptag][obs][1] is not None else 0.08 for r in design_rows])
                    if np.count_nonzero(np.isfinite(ym)) >= 8:
                        curve_gps[f"{obs}|{ptag}|{sp}|{ck}"] = LinearMaternGP(X_des, ym, ye)

    def make_log_prob(active_grps, chieft_L_prior=False):
        sub = [g for g in gps if g[0] in active_grps]
        def lp_fn(Th):
            acc = np.zeros(len(Th))
            if chieft_L_prior:
                acc -= 0.5 * ((Th[:, 1] - 59.80) / 4.10) ** 2
            for _, gp, val, err, sfl in sub:
                mu, v_gp = gp.predict(Th)
                vt = err * err + sfl * sfl + v_gp
                acc -= 0.5 * (((mu - val) ** 2) / vt + np.log(vt))
            return acc
        return lp_fn

    chains = {
        "joint":       stretch_mcmc(make_log_prob({"dv1", "v2", "d2v2"}, False), seed=101),
        "joint_chieft":stretch_mcmc(make_log_prob({"dv1", "v2", "d2v2"}, True),  seed=102),
        "dv1_only":    stretch_mcmc(make_log_prob({"dv1"}, False),               seed=103),
        "v2_only":     stretch_mcmc(make_log_prob({"v2"}, False),                seed=104),
        "d2v2_only":   stretch_mcmc(make_log_prob({"d2v2"}, False),              seed=105),
    }

    # Marginal Bayes Factor for Anisotropy ON (alpha=1) vs OFF (alpha=0)
    k_grid = np.linspace(175.0, 385.0, 60)
    l_grid = np.linspace(40.0, 112.0, 45)
    KK, LL = np.meshgrid(k_grid, l_grid)
    lp_joint = make_log_prob({"dv1", "v2", "d2v2"}, False)
    lp_on = lp_joint(np.column_stack([KK.ravel(), LL.ravel(), np.ones(KK.size)]))
    lp_off = lp_joint(np.column_stack([KK.ravel(), LL.ravel(), np.zeros(KK.size)]))
    mmax = max(float(np.max(lp_on)), float(np.max(lp_off)))
    ln_bf_aniso = math.log(float(np.mean(np.exp(lp_on - mmax))) / max(1e-300, float(np.mean(np.exp(lp_off - mmax)))))

    # Posterior predictive bands across centrality (0-10%..30-40%) using 1,500 draws from joint chain
    draws = chains["joint"][np.linspace(0, len(chains["joint"]) - 1, 1500, dtype=int)]
    pred_bands = {}
    for key, gp in curve_gps.items():
        mu_d, v_d = gp.predict(draws)
        # Include GP uncertainty draw
        samp = mu_d + np.random.default_rng(77).normal(0.0, np.sqrt(v_d))
        q025, q16, q50, q84, q975 = np.percentile(samp, [2.5, 16.0, 50.0, 84.0, 97.5])
        pred_bands[key] = [float(q025), float(q16), float(q50), float(q84), float(q975)]

    loo_y_a, loo_mu_a, loo_s_a = np.array(loo_y), np.array(loo_mu), np.array(loo_sig)
    r2_loo = 1.0 - float(np.sum((loo_y_a - loo_mu_a) ** 2) / np.sum((loo_y_a - np.mean(loo_y_a)) ** 2))
    z_rms = float(np.sqrt(np.mean(((loo_y_a - loo_mu_a) / np.maximum(loo_s_a, 1e-3)) ** 2)))

    summary = {"n_design": len(design_rows), "n_targets": len(targets),
               "loo_r2": r2_loo, "loo_z_rms": z_rms, "ln_bf_aniso_on_vs_off": ln_bf_aniso,
               "design_thetas": X_des.tolist(), "posteriors": {}, "pred_bands": pred_bands,
               "loo_scatter": [loo_y[:400], loo_mu[:400], loo_sig[:400]]}
    for cname, ch in chains.items():
        p_stats = {}
        for j, pname in enumerate(["K0_mev", "L_mev", "alpha_aniso"]):
            q16, q50, q84, q025, q975 = np.percentile(ch[:, j], [16.0, 50.0, 84.0, 2.5, 97.5])
            p_stats[pname] = {"median": float(q50), "err_lo": float(q50 - q16), "err_hi": float(q84 - q50),
                              "ci95": [float(q025), float(q975)], "mean": float(np.mean(ch[:, j])), "std": float(np.std(ch[:, j]))}
        summary["posteriors"][cname] = p_stats
        np.save(DESIGN_DIR / f"mcmc_{cname}.npy", ch[::4].astype(np.float32))

    json.dump(summary, open(DESIGN_DIR / "bayesian_summary.json", "w"), indent=2)
    print(f"=== BAYESIAN GP+MCMC COMPLETE ({len(design_rows)} design pts, {len(targets)} HADES constraints) ===")
    print(f"GP Emulator LOO-CV : R^2 = {r2_loo:.4f} | Standardized LOO z_RMS = {z_rms:.3f}")
    print(f"Bayes Factor Aniso : ln B(Aniso ON / OFF) = {ln_bf_aniso:+.2f} (B = {math.exp(min(ln_bf_aniso, 50)):.1f})")
    for cname, ps in summary["posteriors"].items():
        k, l, a = ps["K0_mev"], ps["L_mev"], ps["alpha_aniso"]
        print(f"  {cname:13s}: K0 = {k['median']:.1f} (+{k['err_hi']:.1f}/-{k['err_lo']:.1f}) MeV | "
              f"L = {l['median']:.1f} (+{l['err_hi']:.1f}/-{l['err_lo']:.1f}) MeV | "
              f"alpha_aniso = {a['median']:.2f} (+{a['err_hi']:.2f}/-{a['err_lo']:.2f})")


if __name__ == "__main__":
    main()
