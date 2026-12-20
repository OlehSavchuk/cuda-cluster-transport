#!/usr/bin/env python3
"""
Run 500-Event-Per-Centrality (2,000 Events Total, Anisotropy Fully ON) GPU QMD + 4D Cooper-Frye
Verification at the Inferred 5D (K_0, Q_0, m*_0/m_N, L, K_sym) chiEFT+HADES Bayesian Best-Fit EOS
and Compute the Direct-QMD Nucleon-Weighted (A_s * dN_s) Thermal Scorecard.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import CENT_TAGS, HEP_EPJA, Y_PROJ, cmd_from_mstar_ratio, parse_hep_yaml, wmean_err
from hades_thermal_ut0_utils import FIG8_SLICES, OUT_CENT_DIR, SPECIES_INFO, THERM_DIR, U_PROJ
from hades_yield_weight_utils import (
    YW_DIR, extract_fig9_v2_pt_from_kin, fit_hep_slice_yw, fit_rapidity_yw, load_ctrp_kin, load_fig9_midrap_v2_hep,
)
from run_hades_5d_ksym_500ev_design import (
    BIN_FP32, BOX_FM, CENTRALITIES_500, DT_FM, ELAB_AMEV, FO_EVERY, GRID_N, KSYM_DIR, N_FR, STEPS, SUBSTEPS, WIGNER_SAMPLES, esym_is_stable,
)


def analyze_aniso_on_model(base_dir: Path, prefix: str, f9_hep: dict) -> dict:
    res = {"centrality": {}, "v2_pt_20_30": {}, "baryon_profiles_20_30": {}}
    ut_fine = np.linspace(0.0, 1.50, 31)
    for ck, c_lbl, c_mid in CENT_TAGS:
        fps = [base_dir / f"{prefix}_{ck}_s0.aniso_on.ctrp", base_dir / f"{prefix}_{ck}_s1.aniso_on.ctrp"]
        sp_a, w_a, pt_a, y0_a, c1_a, c2_a = load_ctrp_kin(fps)
        c_out = {"c_mid": c_mid, "label": c_lbl, "th_int": {}, "fig10_th": {}, "fig9_v2_pt": {}}
        for sname, (sid, A, mass) in SPECIES_INFO.items():
            ms = sp_a == sid
            ut0 = (pt_a / mass) / U_PROJ
            mth = ms & (ut0 >= 0.20) & (ut0 < 1.00)
            s1, es1, v20, ev20, d2, ed2 = fit_rapidity_yw(y0_a[mth], c1_a[mth], c2_a[mth], w_a[mth])
            c_out["th_int"][sname] = {"dv1_dy0": [s1, es1], "v2": [v20, ev20], "d2v2_dy02": [d2, ed2]}

            c_out["fig10_th"][sname] = {}
            wins = [("pt_06_09", 0.60, 0.90)] + ([("pt_15_18", 1.50, 1.80)] if sname == "t" else [])
            for wtag, plo, phi in wins:
                mw = ms & (pt_a >= plo) & (pt_a < phi)
                fs1, fes1, _, _, fd2, fed2 = fit_rapidity_yw(y0_a[mw], c1_a[mw], c2_a[mw], w_a[mw])
                mid = mw & (np.abs(y0_a * Y_PROJ) < 0.10)
                fv2, fev2, _ = wmean_err(c2_a[mid], w_a[mid])
                c_out["fig10_th"][sname][wtag] = {"dv1_dy0": [fs1, fes1], "v2": [fv2, fev2], "d2v2_dy02": [fd2, fed2]}

            if ck == "c20_30":
                in_y = ms & (np.abs(y0_a) < 0.50)
                bp = A * np.maximum(w_a, 0.0)
                hut, _ = np.histogram(ut0[in_y], bins=ut_fine, weights=bp[in_y])
                res["baryon_profiles_20_30"][sname] = {
                    "ut0_centers": (0.5 * (ut_fine[:-1] + ut_fine[1:])).tolist(),
                    "adn_dut0_per_ev": (hut / (ut_fine[1] - ut_fine[0])).tolist(),
                    "baryon_th_tot": float(bp[in_y & (ut0 < 1.0)].sum()),
                }
        if ck == "c20_30":
            c_out["fig9_v2_pt"] = extract_fig9_v2_pt_from_kin(sp_a, w_a, pt_a, y0_a, c2_a, f9_hep)
            for sname, (_, A, mass) in SPECIES_INFO.items():
                rows_pt = []
                for b_i, (pt_c, _, _) in enumerate(f9_hep[sname]):
                    ut_c = (pt_c / mass) / U_PROJ
                    if ut_c < 1.00:
                        mv, me = c_out["fig9_v2_pt"][sname][f"b{b_i:02d}"]
                        rows_pt.append({"pt": float(pt_c), "ut0": float(ut_c), "A": A, "v2": [mv, me]})
                res["v2_pt_20_30"][sname] = rows_pt
        res["centrality"][ck] = c_out
    return res


def main():
    with open(KSYM_DIR / "ksym5d_bayesian_summary.json", "r", encoding="utf-8") as f:
        ksum = json.load(f)
    st = ksum["chieft_plus_hades_post"]["stats"]
    k0 = float(st["K0_mev"]["median"])
    q0 = float(st["Q0_mev"]["median"])
    ms = float(st["mstar_ratio"]["median"])
    Lv = float(st["L_mev"]["median"])
    ksym = float(st["Ksym_mev"]["median"])
    cmd_gev = cmd_from_mstar_ratio(ms)
    _, esym0, c_iso = esym_is_stable(Lv, ksym, cmd_gev)

    best_meta = {
        "K0_mev": k0, "Q0_mev": q0, "mstar_ratio": ms, "L_mev": Lv, "Ksym_mev": ksym,
        "C_md_mev": cmd_gev * 1.0e3, "Esym_mev": esym0, "C_md_iso_mev": c_iso, "anisotropy": "on",
    }
    with open(KSYM_DIR / "ksym5d_best_qmd_metadata.json", "w", encoding="utf-8") as f:
        json.dump(best_meta, f, indent=2)

    jobs = []
    for c_tag, _, b_lo, b_hi, n_sub, nev, m_ov in CENTRALITIES_500:
        for k in range(n_sub):
            b_k = math.sqrt(b_lo * b_lo + ((k + 0.5) / n_sub) * (b_hi * b_hi - b_lo * b_lo))
            seed = 20295000 + int(round(b_lo * 100)) + k * 59
            jobs.append((c_tag, k, b_k, nev, m_ov, seed))

    print(f"=== Running 8 Verification Batches (500 Events/Cent, Aniso ON) at 5D Best EOS ===", flush=True)
    t0_all = time.time()
    for idx, (c_tag, k, b_k, nev, m_ov, seed) in enumerate(jobs, 1):
        stem = f"ksym5d_best_{c_tag}_s{k}"
        ctrp_on = KSYM_DIR / f"{stem}.aniso_on.ctrp"
        surf_fp = KSYM_DIR / f"{stem}.cfsf"
        if not (ctrp_on.exists() and ctrp_on.stat().st_size > 1024 and surf_fp.exists() and surf_fp.stat().st_size >= 96):
            cmd = [
                str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
                "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
                "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
                "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_k:.4f}",
                "--nevents", str(nev), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
                "--steps", str(STEPS), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
                "--eos", "chieft", "--k0-mev", f"{k0:.2f}", "--q0-mev", f"{q0:.2f}",
                "--cmd-mev", f"{cmd_gev*1e3:.3f}", "--esym-mev", f"{esym0:.3f}",
                "--lsym-mev", f"{Lv:.2f}", "--ksym-mev", f"{ksym:.2f}", "--md-iso-mev", f"{c_iso:.3f}",
                "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
                "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
                "--cluster-mode", "freezeout", "--backflow", "ghost", "--sampling", "gc",
                "--fo-oversample", str(m_ov), "--anisotropy", "on",
                "--max-cluster-A", "6", "--nfr", f"{N_FR:.5f}", "--min-T-fr", "3.0",
                "--forbid-alpha-cond", "on", "--freezeout-every", str(FO_EVERY), "--seed", str(seed),
                "--out-particles", str(ctrp_on), "--out-surface", str(surf_fp),
            ]
            t0 = time.time()
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            (KSYM_DIR / f"{stem}.log").write_text(res.stdout)
            print(f"[{idx}/8] {stem:24s} (b={b_k:.3f}, nev={nev}x{m_ov}) in {time.time()-t0:5.1f}s", flush=True)
        else:
            print(f"[{idx}/8] {stem:24s} -> CACHED", flush=True)

    f9_hep = load_fig9_midrap_v2_hep()
    with open(YW_DIR / "reference_baryon_yield_map.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    with open(YW_DIR / "baryon_thermal_bayesian_summary.json", "r", encoding="utf-8") as f:
        bsum = json.load(f)

    models = {
        "ksym5d_best": analyze_aniso_on_model(KSYM_DIR, "ksym5d_best", f9_hep),
        "chieft":      analyze_aniso_on_model(KSYM_DIR, "chieft",      f9_hep),
        "sm":          analyze_aniso_on_model(KSYM_DIR, "sm",          f9_hep),
        "hm":          analyze_aniso_on_model(KSYM_DIR, "hm",          f9_hep),
    }

    print("=== 500-Event/Cent 5D (K0, Q0, m*/m, L, K_sym) Nucleon-Weighted Thermal Scorecard ===")
    scorecard = {}
    tbls = ("v2_pt_20_30", "cent_dv1", "cent_v2", "cent_d2v2")
    for mname, mdat in models.items():
        num = {g: 0.0 for g in tbls}; den = {g: 0.0 for g in tbls}
        for t in bsum["targets"]:
            om = float(t["omega"])
            cnode = mdat["centrality"][t["ck"]][t["section"]][t["sp"]]
            mv, me = cnode[t["wtag"]] if t["obs"] == "pair" else (cnode[t["obs"]] if t["section"] == "th_int" else cnode[t["wtag"]][t["obs"]])
            if mv is None:
                continue
            var_tot = t["err"] ** 2 + (0.5 * t["sys"]) ** 2 + (me or 0.0) ** 2
            num[t["table"]] += om * (((mv - t["exp"]) ** 2) / max(var_tot, 1.0e-5))
            den[t["table"]] += om
        sc = {g: float(num[g] / max(den[g], 1e-9)) for g in tbls}
        sc["total"] = float(sum(num.values()) / max(sum(den.values()), 1e-9))
        scorecard[mname] = sc
        print(f"  {mname:14s}: v2(pT)={sc['v2_pt_20_30']:5.2f} | dv1_cent={sc['cent_dv1']:5.2f} | "
              f"v2_cent={sc['cent_v2']:5.2f} | v2''_th={sc['cent_d2v2']:5.2f} | COMBINED={sc['total']:5.2f}")

    exp_th_20_30 = {}
    for sp, sp_fn in [("p", "protons"), ("d", "deuterons"), ("t", "tritons")]:
        h1 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")}
        h2 = {e["qualifiers"].get("$p_{t}$ [GeV/c]", ""): e["points"] for e in parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")}
        acc = {"dv1_dy0": [], "v2": [], "d2v2_dy02": []}
        for qstr, _, _ in FIG8_SLICES[sp]:
            if qstr in h1 and qstr in h2:
                s1, es1, v20, ev20, d2, ed2 = fit_hep_slice_yw(h1[qstr], h2[qstr], ref["fig8_y0_prof"][sp][qstr])
                by = max(float(ref["fig8_baryon"][sp][qstr]), 0.0)
                if s1 is not None: acc["dv1_dy0"].append((by, s1, es1))
                if v20 is not None: acc["v2"].append((by, v20, ev20))
                if d2 is not None: acc["d2v2_dy02"].append((by, d2, ed2))
        exp_th_20_30[sp] = {
            k: [float(np.sum((np.array([b for b, _, _ in tr]) / sum(b for b, _, _ in tr)) * np.array([v for _, v, _ in tr]))),
                float(math.sqrt(np.sum(((np.array([b for b, _, _ in tr]) / sum(b for b, _, _ in tr)) * np.array([e for _, _, e in tr])) ** 2)))]
            for k, tr in acc.items()
        }

    with open(KSYM_DIR / "ksym5d_best_analysis.json", "w", encoding="utf-8") as f:
        json.dump({"best_meta": best_meta, "scorecard": scorecard, "exp_th_20_30": exp_th_20_30, "models": models}, f)


if __name__ == "__main__":
    main()
