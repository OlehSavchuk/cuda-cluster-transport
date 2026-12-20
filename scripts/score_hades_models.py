#!/usr/bin/env python3
"""Compute reduced-chi^2/N scorecard and key physical observables across chiEFT, SM, and HM (Aniso ON/OFF)."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import HEP_EPJA, parse_hep_yaml


def main():
    with open(ROOT / "output/hades_auau1230_centrality/hades_analysis_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)["models"]
    h_v1 = parse_hep_yaml(HEP_EPJA / "figure_10_v1_centrality.yaml")
    h_v2 = parse_hep_yaml(HEP_EPJA / "figure_10_v2_centrality.yaml")
    h_v4 = parse_hep_yaml(HEP_EPJA / "figure_10_v4_centrality.yaml")

    cks = ["c00_10", "c10_20", "c20_30", "c30_40"]
    sp_map = {"Protons": "p", "Deuterons": "d", "Tritons": "t"}
    m_order = ["chieft_aniso_on", "chieft_aniso_off", "sm_aniso_on", "sm_aniso_off", "hm_aniso_on", "hm_aniso_off"]

    print("=== HADES EPJA 2023 Fig. 10 Centrality Reduced-Chi2/N Scorecard ===")
    for m in m_order:
        if m not in s:
            continue
        r_v1, r_v2, r_v4 = [], [], []
        for ent in h_v1:
            sp = sp_map[ent["qualifiers"]["Particle"]]
            ptag = "pt_low" if "0.6" in ent["qualifiers"]["Pt [GeV/c]"] else "pt_high"
            for idx, (_, val, err) in enumerate(ent["points"]):
                mv, me = s[m]["centrality"][cks[idx]]["fig10"][sp][ptag]["dv1_dyp"]
                if mv is not None:
                    r_v1.append((mv - val) ** 2 / max(err ** 2 + (me or 0) ** 2, 1e-4))
        for ent in h_v2:
            sp = sp_map[ent["qualifiers"]["Particle"]]
            ptag = "pt_low" if "0.6" in ent["qualifiers"]["Pt [GeV/c]"] else "pt_high"
            for idx, (_, val, err) in enumerate(ent["points"]):
                mv, me = s[m]["centrality"][cks[idx]]["fig10"][sp][ptag]["v2"]
                if mv is not None:
                    r_v2.append((mv - val) ** 2 / max(err ** 2 + (me or 0) ** 2 + 0.008 ** 2, 1e-5))
        for ent in h_v4:
            sp = sp_map[ent["qualifiers"]["Particle"]]
            ptag = "pt_low" if "0.6" in ent["qualifiers"]["Pt [GeV/c]"] else "pt_high"
            for idx, (_, val, err) in enumerate(ent["points"]):
                mv, me = s[m]["centrality"][cks[idx]]["fig10"][sp][ptag]["v4"]
                if mv is not None:
                    r_v4.append((mv - val) ** 2 / max(err ** 2 + (me or 0) ** 2 + 0.005 ** 2, 1e-5))
        tot = (sum(r_v1) + sum(r_v2) + sum(r_v4)) / max(1, len(r_v1) + len(r_v2) + len(r_v4))
        print(f"{m:17s}: chi2/N(dv1/dyp)={np.mean(r_v1):6.2f} ({len(r_v1)}) | "
              f"chi2/N(v2)={np.mean(r_v2):6.2f} ({len(r_v2)}) | "
              f"chi2/N(v4)={np.mean(r_v4):6.2f} ({len(r_v4)}) | combined={tot:6.2f}")

    print("\n=== Isospin Ratios pi-/pi+ and t/3He Across Centrality ===")
    for m in ["chieft_aniso_on", "sm_aniso_on", "hm_aniso_on"]:
        if m not in s:
            continue
        pims = [s[m]["centrality"][c]["yields"]["pi-"] / max(1e-9, s[m]["centrality"][c]["yields"]["pi+"]) for c in cks]
        thes = [s[m]["centrality"][c]["yields"]["t"] / max(1e-9, s[m]["centrality"][c]["yields"]["3He"]) for c in cks]
        print(f"{m:17s} | pi-/pi+ = {[round(x, 3) for x in pims]} | t/3He = {[round(x, 3) for x in thes]}")

    print("\n=== Detailed 20-30% Fig. 10 Flow Values (chiEFT vs SM vs HM vs HADES) ===")
    for sp, ptag, obs in [("p", "pt_low", "dv1_dyp"), ("p", "pt_low", "v2"), ("p", "pt_high", "dv1_dyp"),
                          ("d", "pt_high", "dv1_dyp"), ("d", "pt_high", "v2"),
                          ("t", "pt_high", "dv1_dyp"), ("t", "pt_high", "v2")]:
        vals = {m: round(s[m]["centrality"]["c20_30"]["fig10"][sp][ptag][obs][0], 4)
                for m in m_order if m in s and s[m]["centrality"]["c20_30"]["fig10"][sp][ptag][obs][0] is not None}
        print(f"  20-30% {sp} {ptag:7s} {obs:7s}: {vals}")


if __name__ == "__main__":
    main()
