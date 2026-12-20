#!/usr/bin/env python3
"""
Run Thermal-Window Mass-Scaled (u_t0 < 1.0, |y_0| < 0.5) Bayesian Inference (3D Minimal & 5D Extended Skyrme)
Conditioned on HADES Au+Au 1.23 AGeV dv1/dy_0|_{y_0=0}, v_2|_{y_0=0}, and d^2 v_2 / dy_0^2|_{y_0=0}.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import CENT_TAGS, HEP_EPJA, mstar_ratio_from_cmd, parse_hep_yaml
from hades_thermal_ut0_utils import (
    FIG8_SLICES,
    OUT_CENT_DIR,
    SPECIES_INFO,
    THERM_DIR,
    U_PROJ,
    extract_ctrp_thermal_observables,
    fit_hep_slice_y0,
)
from run_hades_bayesian_mcmc import BOUNDS as BOUNDS3, DESIGN_DIR, LinearMaternGP
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import (
    BOUNDS5,
    UniversalKrigingGP5D,
    build_fast_eos_surrogate,
    eval_ext_eos_batch,
    two_term_q0_mev,
)


def build_thermal_design_and_targets():
    THERM_DIR.mkdir(parents=True, exist_ok=True)
    cache_fp = THERM_DIR / "thermal_design_cache.json"
    ms_2term = mstar_ratio_from_cmd(-0.102)

    if cache_fp.exists():
        with open(cache_fp, "r", encoding="utf-8") as f:
            rows = json.load(f)
    else:
        rows = []
        # 1. 3 High-statistics 2-stratum anchor EOS x 2 aniso = 6 points
        for etag, k0, L_v in [("sm", 215.0, 92.99), ("chieft", 240.0, 59.80), ("hm", 380.0, 92.99)]:
            q0 = two_term_q0_mev(k0, -0.102)
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {}
                for ck, _, _ in CENT_TAGS:
                    fps = [OUT_CENT_DIR / f"{etag}_{ck}_s0.{an_tag}.ctrp", OUT_CENT_DIR / f"{etag}_{ck}_s1.{an_tag}.ctrp"]
                    cdict[ck] = extract_ctrp_thermal_observables(fps, ck == "c20_30")
                rows.append({"name": f"{etag}_{an_tag}", "is_2term": True,
                             "theta3": [k0, L_v, alpha], "theta5": [k0, q0, ms_2term, L_v, alpha], "cent": cdict})

        # 2. 6 space-filling 2-term Minimal-Skyrme design EOS x 2 aniso = 12 points
        with open(DESIGN_DIR / "design_metadata.json", "r", encoding="utf-8") as f:
            meta3 = json.load(f)
        for dtag, dm in sorted(meta3.items()):
            k0, L_v = float(dm["K0_mev"]), float(dm["L_mev"])
            q0 = two_term_q0_mev(k0, -0.102)
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_ctrp_thermal_observables([DESIGN_DIR / f"{dtag}_{ck}.{an_tag}.ctrp"], ck == "c20_30")
                         for ck, _, _ in CENT_TAGS}
                rows.append({"name": f"{dtag}_{an_tag}", "is_2term": True,
                             "theta3": [k0, L_v, alpha], "theta5": [k0, q0, ms_2term, L_v, alpha], "cent": cdict})

        # 3. 12 off-manifold 4-term Extended-Skyrme LHS design EOS x 2 aniso = 24 points (42 total!)
        with open(EXT_DIR / "ext_design_metadata.json", "r", encoding="utf-8") as f:
            meta5 = json.load(f)
        for dtag, dm in sorted(meta5.items()):
            k0, q0, ms, L_v = float(dm["K0_mev"]), float(dm["Q0_mev"]), float(dm["mstar_ratio"]), float(dm["L_mev"])
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_ctrp_thermal_observables([EXT_DIR / f"{dtag}_{ck}.{an_tag}.ctrp"], ck == "c20_30")
                         for ck, _, _ in CENT_TAGS}
                rows.append({"name": f"{dtag}_{an_tag}", "is_2term": False,
                             "theta3": None, "theta5": [k0, q0, ms, L_v, alpha], "cent": cdict})

        with open(cache_fp, "w", encoding="utf-8") as f:
            json.dump(rows, f)

    # Assemble strictly thermal-window (u_t0 < 1.0, |y_0| < 0.5) official HADES targets:
    # Tuple: (group, section, ck, sp, wtag, obs, ut0_mid, exp_val, exp_err, sys_err)
    targets: List[Tuple[str, str, str, str, str, str, float, float, float, float]] = []
    cks = [c[0] for c in CENT_TAGS]
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}

    # A. Centrality dependence (0-10%..30-40%, EPJA Fig. 10) strictly keeping u_t0 < 1.0 windows
    for fn, obs, grp, sfl in [("figure_10_v1_centrality.yaml", "dv1_dy0", "dv1", 0.040),
                              ("figure_10_v2_centrality.yaml", "v2",      "v2",  0.012)]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue  # Exclude non-thermal u_t0 > 1.0 high-pT tails for p (u_t0~2.17) and d (u_t0~1.09)
            wtag = "pt_06_09" if is_low else "pt_15_18"
            pt_mid = 0.75 if is_low else 1.65
            ut0_c = (pt_mid / SPECIES_INFO[sp][2]) / U_PROJ
            for idx, (_, val, err) in enumerate(ent["points"]):
                targets.append((grp, "fig10_th", cks[idx], sp, wtag, obs, ut0_c,
                                float(val), float(err), math.hypot(sfl, 0.08 * abs(float(val)))))

    # B. 20-30% thermal u_t0 < 1.0 slices fitted strictly over |y_0| < 0.5 (EPJA Fig. 8: dv1/dy0, v2, and pooled d^2v2/dy0^2)
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        mass = SPECIES_INFO[sp][2]
        d2_pool_v, d2_pool_w, ut_pool = [], [], []
        for qstr, plo, phi in FIG8_SLICES[sp]:
            if qstr not in h1 or qstr not in h2:
                continue
            s1, e1, v20, ev20, d2, ed2 = fit_hep_slice_y0(h1[qstr], h2[qstr], y0_max=0.50)
            ut0_c = (0.5 * (plo + phi) / mass) / U_PROJ
            targets.append(("dv1", "fig8_th", "c20_30", sp, qstr, "dv1_dy0", ut0_c, s1,  e1,   math.hypot(0.035, 0.08 * abs(s1))))
            targets.append(("v2",  "fig8_th", "c20_30", sp, qstr, "v2",      ut0_c, v20, ev20, math.hypot(0.010, 0.08 * abs(v20))))
            if 0.35 <= ut0_c <= 0.82 and ed2 > 0.0:
                w_iv = 1.0 / (ed2 * ed2)
                d2_pool_v.append(w_iv * d2)
                d2_pool_w.append(w_iv)
                ut_pool.append(w_iv * ut0_c)
        if d2_pool_w:
            wsum = sum(d2_pool_w)
            d2_m = sum(d2_pool_v) / wsum
            d2_e = math.sqrt(1.0 / wsum)
            ut_m = sum(ut_pool) / wsum
            targets.append(("d2v2", "ut0_matched", "c20_30", sp, "pooled", "d2v2_dy02", ut_m,
                            d2_m, d2_e, math.hypot(0.040, 0.10 * abs(d2_m))))

    return rows, targets


def run_goodman_weare(log_prob_fn, bounds: np.ndarray, n_walkers: int = 80, n_steps: int = 2400, burn: int = 800, seed: int = 20261217):
    rng = np.random.default_rng(seed)
    ndim = len(bounds)
    pos = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * rng.uniform(0.12, 0.88, size=(n_walkers, ndim))
    lp = log_prob_fn(pos)
    for _ in range(12):
        bad = lp < -1e8
        if not np.any(bad):
            break
        pos[bad] = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * rng.uniform(0.15, 0.85, size=(int(np.sum(bad)), ndim))
        lp[bad] = log_prob_fn(pos[bad])

    chain = []
    half = n_walkers // 2
    idx_a, idx_b = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_steps):
        for s_set, c_set in [(idx_a, idx_b), (idx_b, idx_a)]:
            z = ((rng.uniform(size=len(s_set)) + 1.0) ** 2) / 2.0
            comp = pos[rng.choice(c_set, size=len(s_set))]
            prop = comp + z[:, None] * (pos[s_set] - comp)
            lp_p = log_prob_fn(prop)
            acc = np.log(rng.uniform(size=len(s_set))) < ((ndim - 1) * np.log(z) + lp_p - lp[s_set])
            pos[s_set[acc]] = prop[acc]
            lp[s_set[acc]] = lp_p[acc]
        if step >= burn and (step % 2 == 0):
            chain.append(pos.copy())
    samples = np.concatenate(chain, axis=0)
    lp_all = log_prob_fn(samples)
    best_idx = int(np.argmax(lp_all))
    return samples, samples[best_idx].copy(), float(lp_all[best_idx])


def main():
    rows, targets = build_thermal_design_and_targets()
    print(f"Loaded {len(rows)} GPU design points and {len(targets)} strictly thermal (u_t0 < 1.0, |y_0| < 0.5) HADES targets.")
    by_grp = {g: sum(1 for t in targets if t[0] == g) for g in ("dv1", "v2", "d2v2")}
    print("Target breakdown:", by_grp)

    def pull_matrix(sub_rows):
        Y = np.full((len(sub_rows), len(targets)), np.nan)
        E = np.full((len(sub_rows), len(targets)), np.nan)
        for i, r in enumerate(sub_rows):
            for j, (_, sec, ck, sp, wtag, obs, _, _, _, _) in enumerate(targets):
                node = r["cent"][ck][sec][sp] if sec == "ut0_matched" else r["cent"][ck][sec][sp][wtag]
                mv, me = node[obs]
                if mv is not None and me is not None:
                    Y[i, j], E[i, j] = mv, me
        return Y, E

    exp_y = np.array([t[7] for t in targets])
    exp_v = np.array([t[8] ** 2 + t[9] ** 2 for t in targets])

    # 1. 3D Minimal-Skyrme Thermal-Window GP + MCMC (18 2-term points)
    rows3 = [r for r in rows if r["is_2term"]]
    X3 = np.array([r["theta3"] for r in rows3])
    Y3, E3 = pull_matrix(rows3)
    gps3 = [LinearMaternGP(X3, Y3[:, j], E3[:, j]) for j in range(len(targets))]

    def lp3(th, chieft_L: bool = False):
        inb = np.all((th >= BOUNDS3[:, 0]) & (th <= BOUNDS3[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        ll = np.zeros(len(tb))
        for j, gp in enumerate(gps3):
            mu, var = gp.predict(tb)
            ll -= 0.5 * ((mu - exp_y[j]) ** 2 / (var + exp_v[j]) + np.log(var + exp_v[j]))
        if chieft_L:
            ll -= 0.5 * (((tb[:, 1] - 59.8) / 8.2) ** 2)
        out[inb] = ll
        return out

    ch3_flat, map3_flat, _ = run_goodman_weare(lambda t: lp3(t, False), BOUNDS3, seed=202631)
    ch3_eft,  map3_eft,  _ = run_goodman_weare(lambda t: lp3(t, True),  BOUNDS3, seed=202632)

    # 2. 5D Extended-Skyrme Thermal-Window GP + MCMC (all 42 points)
    X5 = np.array([r["theta5"] for r in rows])
    Y5, E5 = pull_matrix(rows)
    gps5 = [UniversalKrigingGP5D(X5, Y5[:, j], E5[:, j]) for j in range(len(targets))]
    ms_g, u_g, E_tab, D_tab = build_fast_eos_surrogate()

    def lp5(th, chieft_L: bool = False):
        inb = np.all((th >= BOUNDS5[:, 0]) & (th <= BOUNDS5[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, stab = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
        ok = np.where(inb)[0][stab]
        if len(ok) == 0:
            return out
        ts = tb[stab]
        ll = np.zeros(len(ts))
        for j, gp in enumerate(gps5):
            mu, var = gp.predict(ts)
            ll -= 0.5 * ((mu - exp_y[j]) ** 2 / (var + exp_v[j]) + np.log(var + exp_v[j]))
        if chieft_L:
            ll -= 0.5 * (((ts[:, 3] - 59.8) / 8.2) ** 2)
        out[ok] = ll
        return out

    ch5_flat, map5_flat, _ = run_goodman_weare(lambda t: lp5(t, False), BOUNDS5, n_walkers=96, n_steps=2600, burn=900, seed=202651)
    ch5_eft,  map5_eft,  _ = run_goodman_weare(lambda t: lp5(t, True),  BOUNDS5, n_walkers=96, n_steps=2600, burn=900, seed=202652)

    def stat(arr, names):
        out = {}
        for i, nm in enumerate(names):
            q16, q50, q84 = np.percentile(arr[:, i], [16, 50, 84])
            q025, q975 = np.percentile(arr[:, i], [2.5, 97.5])
            out[nm] = {"median": float(q50), "err_lo": float(q50 - q16), "err_hi": float(q84 - q50),
                       "ci95": [float(q025), float(q975)], "mean": float(np.mean(arr[:, i]))}
        return out

    np.save(THERM_DIR / "mcmc3_thermal_flat.npy", ch3_flat)
    np.save(THERM_DIR / "mcmc3_thermal_chieft.npy", ch3_eft)
    np.save(THERM_DIR / "mcmc5_thermal_flat.npy", ch5_flat)
    np.save(THERM_DIR / "mcmc5_thermal_chieft.npy", ch5_eft)

    summary: Dict[str, Any] = {
        "n_targets_thermal": len(targets),
        "target_counts": by_grp,
        "targets": [
            {"group": t[0], "section": t[1], "ck": t[2], "sp": t[3], "wtag": t[4], "obs": t[5],
             "ut0": t[6], "exp": t[7], "err": t[8], "sys": t[9]}
            for t in targets
        ],
        "min3_flat": {"stats": stat(ch3_flat, ["K0_mev", "L_mev", "alpha_aniso"]), "map": map3_flat.tolist()},
        "min3_chieft": {"stats": stat(ch3_eft, ["K0_mev", "L_mev", "alpha_aniso"]), "map": map3_eft.tolist()},
        "ext5_flat": {"stats": stat(ch5_flat, ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "alpha_aniso"]), "map": map5_flat.tolist()},
        "ext5_chieft": {"stats": stat(ch5_eft, ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "alpha_aniso"]), "map": map5_eft.tolist()},
    }
    with open(THERM_DIR / "thermal_bayesian_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for tag in ("min3_flat", "min3_chieft", "ext5_flat", "ext5_chieft"):
        print(f"=== {tag} ===")
        for p, st in summary[tag]["stats"].items():
            print(f"  {p:12s}: {st['median']:8.3f} (+{st['err_hi']:.3f} / -{st['err_lo']:.3f}) | MAP={summary[tag]['map']}")


if __name__ == "__main__":
    main()
