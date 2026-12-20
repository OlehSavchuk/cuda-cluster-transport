#!/usr/bin/env python3
"""
Nucleon-Number-Weighted (A_s * dN_{s,c}) Thermal-Window (u_{t0} < 1.0, |y_0| < 0.50)
HADES Au+Au (1.23 AGeV) 3D Minimal-Skyrme & 5D Extended-Skyrme Bayesian Inference.

Exact Target Specification:
  1. Midrapidity v_2(p_T) at 20-30% centrality (EPJA 2023 Fig. 9, |y_cm| < 0.05), strictly thermal bins (u_{t0} < 1.0),
     weighted bin-by-bin with nucleon number B_{s}(p_T) = A_s * dN_s(p_T, |y_cm|<0.05).
  2. Centrality dependence (0-10%..30-40%) of dv_1/dy_0|_{y_0=0}, v_2|_{y_0=0}, and v_2'' = d^2 v_2 / dy_0^2|_{y_0=0}
     strictly in thermal windows (u_{t0} < 1.0, |y_0| < 0.50), weighted with nucleon number B_{s,c} = A_s * Delta N_{s,c}
     and using dN_{s,c}/dy_0(y_0) inside every rapidity derivative fit.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, mstar_ratio_from_cmd, parse_hep_yaml, wmean_err
from hades_thermal_ut0_utils import FIG8_SLICES, OUT_CENT_DIR, SPECIES_INFO, THERM_DIR, U_PROJ
from hades_yield_weight_utils import (
    YW_DIR, BatchedGPSet, build_reference_yield_map, extract_fig9_v2_pt_from_kin,
    fit_hep_slice_yw, fit_rapidity_yw, load_ctrp_kin, load_fig9_midrap_v2_hep,
)
from run_hades_bayesian_mcmc import BOUNDS as BOUNDS3, DESIGN_DIR, LinearMaternGP
from run_hades_ext_skyrme_design import EXT_DIR
from run_hades_ext_skyrme_mcmc import (
    BOUNDS5, UniversalKrigingGP5D, build_fast_eos_surrogate, eval_ext_eos_batch, two_term_q0_mev,
)
from run_hades_thermal_ut0_bayesian import run_goodman_weare


def extract_ctrp_baryon_thermal(paths: List[Path], ck: str, f9_hep: Dict[str, list]) -> Dict[str, Any]:
    sp_a, w_a, pt_a, y0_a, c1_a, c2_a = load_ctrp_kin(paths)
    out: Dict[str, Any] = {"fig10_th": {}, "th_int": {}, "fig9_v2_pt": {}}
    for sname, (sid, _, mass) in SPECIES_INFO.items():
        ms = sp_a == sid
        ut0 = (pt_a / mass) / U_PROJ
        # 1. Thermal-window nucleon/particle-weighted integral (0.20 <= u_{t0} < 1.0, |y_0| < 0.50)
        mth = ms & (ut0 >= 0.20) & (ut0 < 1.00)
        s1, es1, v20, ev20, d2, ed2 = fit_rapidity_yw(y0_a[mth], c1_a[mth], c2_a[mth], w_a[mth])
        out["th_int"][sname] = {"dv1_dy0": [s1, es1], "v2": [v20, ev20], "d2v2_dy02": [d2, ed2]}

        # 2. HADES Fig. 10 centrality windows strictly inside u_{t0} < 1.0
        out["fig10_th"][sname] = {}
        wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
        for wtag, plo, phi in wins:
            mw = ms & (pt_a >= plo) & (pt_a < phi)
            fs1, fes1, _, _, fd2, fed2 = fit_rapidity_yw(y0_a[mw], c1_a[mw], c2_a[mw], w_a[mw])
            mid = mw & (np.abs(y0_a * Y_PROJ) < 0.10)
            fv2, fev2, _ = wmean_err(c2_a[mid], w_a[mid])
            out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fes1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

    if ck == "c20_30":
        out["fig9_v2_pt"] = extract_fig9_v2_pt_from_kin(sp_a, w_a, pt_a, y0_a, c2_a, f9_hep)
    return out


def build_baryon_thermal_design_and_targets():
    YW_DIR.mkdir(parents=True, exist_ok=True)
    f9_hep = load_fig9_midrap_v2_hep()
    ref_fp = YW_DIR / "reference_baryon_yield_map.json"
    if ref_fp.exists():
        with open(ref_fp, "r", encoding="utf-8") as f:
            ref = json.load(f)
    else:
        ref = build_reference_yield_map()
        with open(ref_fp, "w", encoding="utf-8") as f:
            json.dump(ref, f, indent=2)

    cache_fp = YW_DIR / "baryon_thermal_design_cache.json"
    ms_2term = mstar_ratio_from_cmd(-0.102)
    if cache_fp.exists():
        with open(cache_fp, "r", encoding="utf-8") as f:
            rows = json.load(f)
    else:
        rows = []
        for etag, k0, L_v in [("sm", 215.0, 92.99), ("chieft", 240.0, 59.80), ("hm", 380.0, 92.99)]:
            q0 = two_term_q0_mev(k0, -0.102)
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_ctrp_baryon_thermal(
                    [OUT_CENT_DIR / f"{etag}_{ck}_s0.{an_tag}.ctrp", OUT_CENT_DIR / f"{etag}_{ck}_s1.{an_tag}.ctrp"], ck, f9_hep)
                    for ck, _, _ in CENT_TAGS}
                rows.append({"name": f"{etag}_{an_tag}", "is_2term": True,
                             "theta3": [k0, L_v, alpha], "theta5": [k0, q0, ms_2term, L_v, alpha], "cent": cdict})
        with open(DESIGN_DIR / "design_metadata.json", "r", encoding="utf-8") as f:
            meta3 = json.load(f)
        for dtag, dm in sorted(meta3.items()):
            k0, L_v = float(dm["K0_mev"]), float(dm["L_mev"])
            q0 = two_term_q0_mev(k0, -0.102)
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_ctrp_baryon_thermal([DESIGN_DIR / f"{dtag}_{ck}.{an_tag}.ctrp"], ck, f9_hep) for ck, _, _ in CENT_TAGS}
                rows.append({"name": f"{dtag}_{an_tag}", "is_2term": True,
                             "theta3": [k0, L_v, alpha], "theta5": [k0, q0, ms_2term, L_v, alpha], "cent": cdict})
        with open(EXT_DIR / "ext_design_metadata.json", "r", encoding="utf-8") as f:
            meta5 = json.load(f)
        for dtag, dm in sorted(meta5.items()):
            k0, q0, ms, L_v = float(dm["K0_mev"]), float(dm["Q0_mev"]), float(dm["mstar_ratio"]), float(dm["L_mev"])
            for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                cdict = {ck: extract_ctrp_baryon_thermal([EXT_DIR / f"{dtag}_{ck}.{an_tag}.ctrp"], ck, f9_hep) for ck, _, _ in CENT_TAGS}
                rows.append({"name": f"{dtag}_{an_tag}", "is_2term": False,
                             "theta3": None, "theta5": [k0, q0, ms, L_v, alpha], "cent": cdict})
        for mfile, bdir, pfx_ext, pfx_min in [
            (THERM_DIR / "best_eos_qmd_metadata.json", THERM_DIR, "best_ext", "best_min"),
            (YW_DIR / "yw_best_eos_qmd_metadata.json", YW_DIR, "yw_best_ext", "yw_best_min"),
        ]:
            if not mfile.exists():
                continue
            with open(mfile, "r", encoding="utf-8") as f:
                bm = json.load(f)
            b3, b5 = bm[pfx_min], bm[pfx_ext]
            if all((bdir / f"{pfx_min}_{ck}_s1.aniso_on.ctrp").exists() for ck, _, _ in CENT_TAGS):
                q0_3 = two_term_q0_mev(float(b3["K0_mev"]), -0.102)
                for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                    cm = {ck: extract_ctrp_baryon_thermal([bdir / f"{pfx_min}_{ck}_s0.{an_tag}.ctrp", bdir / f"{pfx_min}_{ck}_s1.{an_tag}.ctrp"], ck, f9_hep) for ck, _, _ in CENT_TAGS}
                    rows.append({"name": f"{pfx_min}_{an_tag}", "is_2term": True,
                                 "theta3": [float(b3["K0_mev"]), float(b3["L_mev"]), alpha],
                                 "theta5": [float(b3["K0_mev"]), q0_3, ms_2term, float(b3["L_mev"]), alpha], "cent": cm})
            if all((bdir / f"{pfx_ext}_{ck}_s1.aniso_on.ctrp").exists() for ck, _, _ in CENT_TAGS):
                for an_tag, alpha in [("aniso_on", 1.0), ("aniso_off", 0.0)]:
                    ce = {ck: extract_ctrp_baryon_thermal([bdir / f"{pfx_ext}_{ck}_s0.{an_tag}.ctrp", bdir / f"{pfx_ext}_{ck}_s1.{an_tag}.ctrp"], ck, f9_hep) for ck, _, _ in CENT_TAGS}
                    rows.append({"name": f"{pfx_ext}_{an_tag}", "is_2term": False, "theta3": None,
                                 "theta5": [float(b5["K0_mev"]), float(b5["Q0_mev"]), float(b5["mstar_ratio"]), float(b5["L_mev"]), alpha], "cent": ce})
        with open(cache_fp, "w", encoding="utf-8") as f:
            json.dump(rows, f)

    # Assemble strictly thermal (u_{t0} < 1.0, |y_0| < 0.50) targets weighted with nucleon number A_s * dN_{s,c}
    targets: List[Dict[str, Any]] = []
    cks = [c[0] for c in CENT_TAGS]
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}

    # 1. Midrapidity v_2(p_T) for 20-30% (EPJA 2023 Fig. 9, |y_cm| < 0.05), strictly thermal bins u_{t0} < 1.0
    for sp in ("p", "d", "t"):
        mass = SPECIES_INFO[sp][2]
        for b_i, (pt_c, val, err) in enumerate(f9_hep[sp]):
            ut0_c = (pt_c / mass) / U_PROJ
            if ut0_c >= 1.00:
                continue
            b_num = max(float(ref["fig9_v2_pt_baryon"][sp][b_i]), 1e-6)
            targets.append({"table": "v2_pt_20_30", "group": "v2_pt", "section": "fig9_v2_pt", "ck": "c20_30",
                            "sp": sp, "wtag": f"b{b_i:02d}", "obs": "pair", "pt": float(pt_c), "ut0": ut0_c,
                            "exp": float(val), "err": float(err), "sys": math.hypot(0.008, 0.06 * abs(float(val))),
                            "baryon_yield": b_num})

    # 2 & 3. Centrality dependence (0-10%..30-40%) of dv_1/dy_0 and v_2 in thermal bins (u_{t0} < 1.0)
    for fn, obs, tbl, sfl in [("figure_10_v1_centrality.yaml", "dv1_dy0", "cent_dv1", 0.038),
                              ("figure_10_v2_centrality.yaml", "v2",      "cent_v2",  0.011)]:
        for ent in parse_hep_yaml(HEP_EPJA / fn):
            sp = sp_map[ent["qualifiers"]["Particle"]]
            is_low = "0.6" in ent["qualifiers"]["Pt [GeV/c]"]
            if not is_low and sp != "t":
                continue  # Keep strictly thermal u_{t0} < 1.0 windows
            wtag = "pt_06_09" if is_low else "pt_15_18"
            ut0_c = ((0.75 if is_low else 1.65) / SPECIES_INFO[sp][2]) / U_PROJ
            for idx, (_, val, err) in enumerate(ent["points"]):
                ck = cks[idx]
                b_num = max(float(ref["fig10_baryon"][ck][sp][wtag]), 1e-6)
                targets.append({"table": tbl, "group": tbl, "section": "fig10_th", "ck": ck, "sp": sp, "wtag": wtag,
                                "obs": obs, "pt": (0.75 if is_low else 1.65), "ut0": ut0_c, "exp": float(val),
                                "err": float(err), "sys": math.hypot(sfl, 0.08 * abs(float(val))), "baryon_yield": b_num})

    # 4. Thermal-window (u_{t0} < 1.0, |y_0| < 0.50) nucleon-weighted v_2'' = d^2 v_2 / dy_0^2 (plus 20-30% thermal dv_1/dy_0)
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        s1_l, d2_l = [], []
        for qstr, _, _ in FIG8_SLICES[sp]:
            if qstr not in h1 or qstr not in h2:
                continue
            s1, es1, _, _, d2, ed2 = fit_hep_slice_yw(h1[qstr], h2[qstr], ref["fig8_y0_prof"][sp][qstr])
            by = max(float(ref["fig8_baryon"][sp][qstr]), 1e-6)
            if s1 is not None and es1 is not None:
                s1_l.append((by, s1, es1))
            if d2 is not None and ed2 is not None:
                d2_l.append((by, d2, ed2))
        b_tot_sp = max(float(ref["cent_th_baryon"]["c20_30"][sp]), 1e-6)
        if s1_l:
            ws = np.array([b for b, _, _ in s1_l]); f = ws / ws.sum()
            v_m = float(np.sum(f * np.array([v for _, v, _ in s1_l])))
            e_m = float(math.sqrt(np.sum((f * np.array([e for _, _, e in s1_l])) ** 2)))
            targets.append({"table": "cent_dv1", "group": "cent_dv1", "section": "th_int", "ck": "c20_30", "sp": sp,
                            "wtag": "th_int", "obs": "dv1_dy0", "pt": 0.0, "ut0": 0.55, "exp": v_m, "err": e_m,
                            "sys": math.hypot(0.035, 0.08 * abs(v_m)), "baryon_yield": b_tot_sp})
        if d2_l:
            ws = np.array([b for b, _, _ in d2_l]); f = ws / ws.sum()
            d_m = float(np.sum(f * np.array([v for _, v, _ in d2_l])))
            ed_m = float(math.sqrt(np.sum((f * np.array([e for _, _, e in d2_l])) ** 2)))
            targets.append({"table": "cent_d2v2", "group": "cent_d2v2", "section": "th_int", "ck": "c20_30", "sp": sp,
                            "wtag": "th_int", "obs": "d2v2_dy02", "pt": 0.0, "ut0": 0.55, "exp": d_m, "err": ed_m,
                            "sys": math.hypot(0.045, 0.10 * abs(d_m)), "baryon_yield": b_tot_sp})

    # Normalize nucleon-number weights within each observable table via Kish Neff = (sum B)^2 / sum(B^2)
    for tbl in ("v2_pt_20_30", "cent_dv1", "cent_v2", "cent_d2v2"):
        sub = [t for t in targets if t["table"] == tbl]
        bs = np.array([t["baryon_yield"] for t in sub], dtype=float)
        f = bs / max(float(bs.sum()), 1e-12)
        neff = float(1.0 / np.sum(f * f))
        for t, fk in zip(sub, f):
            t["baryon_frac"] = float(fk)
            t["omega"] = float(neff * fk)

    return ref, rows, targets


def main():
    ref, rows, targets = build_baryon_thermal_design_and_targets()
    print(f"Loaded {len(rows)} GPU QMD runs and {len(targets)} strictly thermal nucleon-weighted HADES targets.")
    for tbl in ("v2_pt_20_30", "cent_dv1", "cent_v2", "cent_d2v2"):
        sub = [t for t in targets if t["table"] == tbl]
        by_sp = {sp: round(sum(t["omega"] for t in sub if t["sp"] == sp), 2) for sp in ("p", "d", "t")}
        print(f"  Table {tbl:12s}: N={len(sub):2d} | Kish Neff={sum(by_sp.values()):5.2f} | Nucleon weights (p,d,t)={by_sp}")

    def pull_matrix(sub_rows):
        Y = np.full((len(sub_rows), len(targets)), np.nan)
        E = np.full((len(sub_rows), len(targets)), np.nan)
        for i, r in enumerate(sub_rows):
            for j, t in enumerate(targets):
                cnode = r["cent"][t["ck"]][t["section"]][t["sp"]]
                mv, me = cnode[t["wtag"]] if t["obs"] == "pair" else (cnode[t["obs"]] if t["section"] == "th_int" else cnode[t["wtag"]][t["obs"]])
                if mv is not None and me is not None:
                    Y[i, j], E[i, j] = mv, me
        return Y, E

    exp_y = np.array([t["exp"] for t in targets])
    exp_v = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in targets])
    omega = np.array([t["omega"] for t in targets])

    rows3 = [r for r in rows if r["is_2term"]]
    X3 = np.array([r["theta3"] for r in rows3])
    Y3, E3 = pull_matrix(rows3)
    bset3 = BatchedGPSet([(j, LinearMaternGP(X3, Y3[:, j], E3[:, j])) for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y3[:, j])) >= 8],
                         BOUNDS3, exp_y, exp_v, omega)

    def lp3(th, chieft_L: bool):
        inb = np.all((th >= BOUNDS3[:, 0]) & (th <= BOUNDS3[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]; ll = bset3.log_like(tb)
        if chieft_L:
            ll -= 0.5 * (((tb[:, 1] - 59.8) / 8.2) ** 2)
        out[inb] = ll
        return out

    ch3_flat, map3_flat, _ = run_goodman_weare(lambda t: lp3(t, False), BOUNDS3, seed=202691)
    ch3_eft,  map3_eft,  _ = run_goodman_weare(lambda t: lp3(t, True),  BOUNDS3, seed=202692)

    X5 = np.array([r["theta5"] for r in rows])
    Y5, E5 = pull_matrix(rows)
    bset5 = BatchedGPSet([(j, UniversalKrigingGP5D(X5, Y5[:, j], E5[:, j])) for j in range(len(targets)) if np.count_nonzero(np.isfinite(Y5[:, j])) >= 12],
                         BOUNDS5, exp_y, exp_v, omega)
    ms_g, u_g, E_tab, D_tab = build_fast_eos_surrogate()

    def lp5(th, chieft_L: bool):
        inb = np.all((th >= BOUNDS5[:, 0]) & (th <= BOUNDS5[:, 1]), axis=1)
        out = np.full(len(th), -1e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, stab = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
        ok = np.where(inb)[0][stab]
        if len(ok) == 0:
            return out
        ts = tb[stab]; ll = bset5.log_like(ts)
        if chieft_L:
            ll -= 0.5 * (((ts[:, 3] - 59.8) / 8.2) ** 2)
        out[ok] = ll
        return out

    ch5_flat, map5_flat, _ = run_goodman_weare(lambda t: lp5(t, False), BOUNDS5, n_walkers=96, n_steps=2600, burn=900, seed=202693)
    ch5_eft,  map5_eft,  _ = run_goodman_weare(lambda t: lp5(t, True),  BOUNDS5, n_walkers=96, n_steps=2600, burn=900, seed=202694)

    def stat(arr, names):
        return {nm: {"median": float(np.percentile(arr[:, i], 50)),
                     "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
                     "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
                     "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))]}
                for i, nm in enumerate(names)}

    np.save(YW_DIR / "mcmc3_baryon_th_flat.npy", ch3_flat); np.save(YW_DIR / "mcmc3_baryon_th_chieft.npy", ch3_eft)
    np.save(YW_DIR / "mcmc5_baryon_th_flat.npy", ch5_flat); np.save(YW_DIR / "mcmc5_baryon_th_chieft.npy", ch5_eft)
    summary = {
        "n_targets": len(targets),
        "sum_omega": float(omega.sum()),
        "targets": targets,
        "baryon_min3_flat": {"stats": stat(ch3_flat, ["K0_mev", "L_mev", "alpha_aniso"]), "map": map3_flat.tolist()},
        "baryon_min3_chieft": {"stats": stat(ch3_eft, ["K0_mev", "L_mev", "alpha_aniso"]), "map": map3_eft.tolist()},
        "baryon_ext5_flat": {"stats": stat(ch5_flat, ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "alpha_aniso"]), "map": map5_flat.tolist()},
        "baryon_ext5_chieft": {"stats": stat(ch5_eft, ["K0_mev", "Q0_mev", "mstar_ratio", "L_mev", "alpha_aniso"]), "map": map5_eft.tolist()},
    }
    with open(YW_DIR / "baryon_thermal_bayesian_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for tag in ("baryon_min3_flat", "baryon_min3_chieft", "baryon_ext5_flat", "baryon_ext5_chieft"):
        print(f"=== {tag} ===")
        for p, st in summary[tag]["stats"].items():
            print(f"  {p:12s}: {st['median']:8.3f} (+{st['err_hi']:.3f} / -{st['err_lo']:.3f})")


if __name__ == "__main__":
    main()
