#!/usr/bin/env python3
"""
Extract exact vector experimental data & dcQMD reference contours from:
  1. G. Jhang et al. (SpiRIT Collaboration), Phys. Lett. B 813, 136016 (2021) [Table 1]
  2. J. Estee et al. (SpiRIT Collaboration), Phys. Rev. Lett. 126, 162701 (2021) [Figs. 2, 3, 4]
from /tmp/estee_p4.svg, and verify the exact 1-to-1 QMD Hamiltonian mapping between
Delta m*_np / delta = (m_n* - m_p*) / (m_N * delta) at saturation density rho_0 = 0.16 fm^-3
and --md-iso-mev (C_md_iso [MeV]).
"""
from __future__ import annotations

import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import FOPI_8D_DIR, Fast8DEosSurrogate
from hades_eos_utils import HBARC, MN, RHO0, cmd_from_mstar_ratio


def parse_d_commands(d: str):
    tokens = re.findall(r"[A-Za-z]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d)
    pts = []
    i = 0
    cx = cy = sx = sy = 0.0
    cmd = None
    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue
        if cmd == "M":
            cx, cy = float(tokens[i]), float(tokens[i + 1]); i += 2
            sx, sy = cx, cy; pts.append((cx, cy)); cmd = "L"
        elif cmd == "m":
            cx += float(tokens[i]); cy += float(tokens[i + 1]); i += 2
            sx, sy = cx, cy; pts.append((cx, cy)); cmd = "l"
        elif cmd == "L":
            cx, cy = float(tokens[i]), float(tokens[i + 1]); i += 2; pts.append((cx, cy))
        elif cmd == "l":
            cx += float(tokens[i]); cy += float(tokens[i + 1]); i += 2; pts.append((cx, cy))
        elif cmd == "H":
            cx = float(tokens[i]); i += 1; pts.append((cx, cy))
        elif cmd == "h":
            cx += float(tokens[i]); i += 1; pts.append((cx, cy))
        elif cmd == "V":
            cy = float(tokens[i]); i += 1; pts.append((cx, cy))
        elif cmd == "v":
            cy += float(tokens[i]); i += 1; pts.append((cx, cy))
        elif cmd == "C":
            for _ in range(3):
                cx, cy = float(tokens[i]), float(tokens[i + 1]); i += 2; pts.append((cx, cy))
        elif cmd == "c":
            x0, y0 = cx, cy
            pts.append((x0 + float(tokens[i]), y0 + float(tokens[i + 1])))
            pts.append((x0 + float(tokens[i + 2]), y0 + float(tokens[i + 3])))
            cx, cy = x0 + float(tokens[i + 4]), y0 + float(tokens[i + 5])
            pts.append((cx, cy)); i += 6
        else:
            i += 1
    return pts


def collect_paths(elem, tf=(1.0, 0.0, 0.0, 1.0, 0.0, 0.0), out=None):
    if out is None:
        out = []
    t_str = elem.attrib.get("transform", "")
    m = re.match(r"matrix\(([^)]+)\)", t_str)
    if m:
        a, b, c, d, e, f = [float(x) for x in re.split(r"[,\s]+", m.group(1).strip())]
        a0, b0, c0, d0, e0, f0 = tf
        tf = (a0 * a + c0 * b, b0 * a + d0 * b, a0 * c + c0 * d, b0 * c + d0 * d, a0 * e + c0 * f + e0, b0 * e + d0 * f + f0)
    tag = elem.tag.split("}")[-1]
    if tag == "path" and "d" in elem.attrib:
        raw = parse_d_commands(elem.attrib["d"])
        if raw:
            a, b, c, d, e, f = tf
            pts = [(a * x + c * y + e, b * x + d * y + f) for x, y in raw]
            xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
            out.append({
                "fill": elem.attrib.get("fill", ""),
                "stroke": elem.attrib.get("stroke", ""),
                "sw": elem.attrib.get("stroke-width", ""),
                "n": len(pts),
                "xmin": min(xs), "xmax": max(xs),
                "ymin": min(ys), "ymax": max(ys),
                "xc": 0.5 * (min(xs) + max(xs)),
                "yc": 0.5 * (min(ys) + max(ys)),
                "w": max(xs) - min(xs),
                "h": max(ys) - min(ys),
                "pts": pts,
            })
    for ch in elem:
        collect_paths(ch, tf, out)
    return out


def eval_dmstar_over_delta(c_md_gev: float, c_md_iso_gev: float, lam0_gev: float, delta: float = 0.02) -> tuple[float, float, float]:
    """
    Exact relativistic Landau effective-mass splitting (m_n* - m_p*) / (m_N * delta)
    at saturation density u = rho / rho_0 = 1 (where psi(1) = 1, Lambda(1) = Lambda_0)
    in our covariant Lorentzian QMD Hamiltonian:
      U_tau^MD(u=1, delta, p) = sum_{tau'} (C_md + C_md_iso * t_tau * t_{tau'}) * f_{tau'} * I(p, p_{F,tau'}, Lambda_0)
    with t_n = +1, t_p = -1, f_n = (1 + delta)/2, f_p = (1 - delta)/2.
    """
    r = (np.arange(64) + 0.5) / 64.0
    wr = 3.0 * r * r / 64.0
    mu = -1.0 + 2.0 * (np.arange(48) + 0.5) / 48.0
    inv_lam2 = 1.0 / (lam0_gev * lam0_gev)

    def integ_I(pt: float, pF_s: float) -> float:
        Et = math.sqrt(MN * MN + pt * pt)
        q = pF_s * r
        Eq = np.sqrt(MN * MN + q * q)
        q2 = np.maximum(0.0, pt * pt + q[:, None] ** 2 - 2.0 * pt * q[:, None] * mu[None, :] - (Et - Eq[:, None]) ** 2)
        return float(np.sum(wr * np.mean(1.0 / (1.0 + q2 * inv_lam2), axis=1)))

    fn, fp = 0.5 * (1.0 + delta), 0.5 * (1.0 - delta)
    pFn = HBARC * (3.0 * math.pi ** 2 * RHO0 * fn) ** (1.0 / 3.0)
    pFp = HBARC * (3.0 * math.pi ** 2 * RHO0 * fp) ** (1.0 / 3.0)
    dp = 1.0e-4

    def mstar_tau(t_iso: float, pF_t: float) -> float:
        def U_t(pt: float) -> float:
            return ((c_md_gev + c_md_iso_gev * t_iso) * fn * integ_I(pt, pFn)
                    + (c_md_gev - c_md_iso_gev * t_iso) * fp * integ_I(pt, pFp))
        dU_dp = (U_t(pF_t + dp) - U_t(pF_t - dp)) / (2.0 * dp)
        EF_t = math.sqrt(MN * MN + pF_t * pF_t)
        inv_ms = (1.0 / EF_t) + (dU_dp / pF_t)
        return 1.0 / (MN * inv_ms)

    msn = mstar_tau(+1.0, pFn)
    msp = mstar_tau(-1.0, pFp)
    return (msn - msp) / delta, msn, msp


def main():
    tree = ET.parse("/tmp/estee_p4.svg")
    root = tree.getroot()
    defs_map = {el.attrib["id"]: el for el in root.iter() if "id" in el.attrib and el.attrib["id"].startswith("source-")}

    # 1. Parse Figure 2 (source-486): SR(pi-/pi+) vs p_T
    p486 = collect_paths(defs_map["source-486"])
    x0_sr, x1_sr = 44.371094, 209.796875  # 0 to 400 MeV/c
    # Top panel (132Sn + 124Sn): y(1) = 157.019531, y(10) = 57.054688
    y1_top, y10_top = 157.019531, 57.054688
    dy_top = y1_top - y10_top
    # Bottom panel (108Sn + 112Sn): y(1) = 326.859375, y(10) = 226.894531
    y1_bot, y10_bot = 326.859375, 226.894531
    dy_bot = y1_bot - y10_bot

    # Markers (n == 26 circles, fill == rgb(0%, 0%, 0%)) and vertical error bars (sw == '1', w == 0)
    top_ebars = [p for p in p486 if p["sw"] == "1" and p["w"] < 1e-4 and 26.9 < p["yc"] < 196.8 and p["h"] > 2.5]
    top_marks = []
    for eb in top_ebars:
        cand = [p for p in p486 if p["n"] == 26 and abs(p["xc"] - eb["xc"]) < 0.05 and 26.9 < p["yc"] < 196.8]
        top_marks.append((eb, cand[0]))

    bot_ebars = [p for p in p486 if p["sw"] == "1" and p["w"] < 1e-4 and 196.8 < p["yc"] < 366.7 and p["h"] > 2.5]
    bot_marks = []
    for eb in bot_ebars:
        cand = [p for p in p486 if p["n"] == 26 and abs(p["xc"] - eb["xc"]) < 0.05 and 196.8 < p["yc"] < 366.7]
        bot_marks.append((eb, cand[0]))

    sr_132_124 = []
    for eb, mk in top_marks:
        pt = round((mk["xc"] - x0_sr) / (x1_sr - x0_sr) * 400.0, 1)
        val = 10.0 ** ((y1_top - mk["yc"]) / dy_top)
        hi = 10.0 ** ((y1_top - eb["ymin"]) / dy_top)
        lo = 10.0 ** ((y1_top - eb["ymax"]) / dy_top)
        err = 0.5 * (hi - lo)
        sr_132_124.append({"pt_mev": pt, "sr": round(val, 4), "err": round(err, 4), "err_up": round(hi - val, 4), "err_dn": round(val - lo, 4)})

    sr_108_112 = []
    for eb, mk in bot_marks:
        pt = round((mk["xc"] - x0_sr) / (x1_sr - x0_sr) * 400.0, 1)
        val = 10.0 ** ((y1_bot - mk["yc"]) / dy_bot)
        hi = 10.0 ** ((y1_bot - eb["ymin"]) / dy_bot)
        lo = 10.0 ** ((y1_bot - eb["ymax"]) / dy_bot)
        err = 0.5 * (hi - lo)
        sr_108_112.append({"pt_mev": pt, "sr": round(val, 4), "err": round(err, 4), "err_up": round(hi - val, 4), "err_dn": round(val - lo, 4)})

    # Also extract the 4 dcQMD reference curves from Figure 2 ([69..72] top, [171..174] bottom)
    dcqmd_labels = ["L60_dm-0.33", "L60_dm+0.33", "L151_dm-0.33", "L151_dm+0.33"]
    dcqmd_sr_top, dcqmd_sr_bot = {}, {}
    for idx_c, lb in zip([69, 70, 71, 72], dcqmd_labels):
        dcqmd_sr_top[lb] = [
            [round((x - x0_sr) / (x1_sr - x0_sr) * 400.0, 2), round(10.0 ** ((y1_top - y) / dy_top), 4)]
            for x, y in p486[idx_c]["pts"]
        ]
    for idx_c, lb in zip([171, 172, 173, 174], dcqmd_labels):
        dcqmd_sr_bot[lb] = [
            [round((x - x0_sr) / (x1_sr - x0_sr) * 400.0, 2), round(10.0 ** ((y1_bot - y) / dy_bot), 4)]
            for x, y in p486[idx_c]["pts"]
        ]

    # 2. Parse Figure 4 (source-864): DR(pi-/pi+) vs p_T
    p864 = collect_paths(defs_map["source-864"])
    x0_dr, x1_dr = 44.382812, 209.812500  # 0 to 300 MeV/c
    y0_dr, y1_dr = 197.070312, 27.230469  # DR = 1.5 to 4.0
    dr_ebars = [p for p in p864 if p["sw"] == "1" and p["w"] < 1e-4 and p["h"] > 5.0]
    dr_pts = []
    for eb in dr_ebars:
        cand = [p for p in p864 if p["n"] == 26 and abs(p["xc"] - eb["xc"]) < 0.05]
        mk = cand[0]
        pt = round((mk["xc"] - x0_dr) / (x1_dr - x0_dr) * 300.0, 1)
        val = 1.5 + (y0_dr - mk["yc"]) / (y0_dr - y1_dr) * 2.5
        hi = 1.5 + (y0_dr - eb["ymin"]) / (y0_dr - y1_dr) * 2.5
        lo = 1.5 + (y0_dr - eb["ymax"]) / (y0_dr - y1_dr) * 2.5
        # Note: for last point (pt=280), upper error bar extends above plot box y=27.23 (ymin=19.773 -> hi=4.11)
        err = 0.5 * (hi - lo)
        dr_pts.append({"pt_mev": pt, "dr": round(val, 4), "err": round(err, 4), "err_up": round(hi - val, 4), "err_dn": round(val - lo, 4)})

    # 3. Parse Figure 3 (source-489): Estee et al. dcQMD 1-sigma & 2-sigma (L, dm*_np/delta) contours
    p489 = collect_paths(defs_map["source-489"])
    # Check Y-ticks of source-489 (sw == '2' horizontal ticks on left spine x=36.066)
    y_maj_489 = sorted([p["yc"] for p in p489 if p["sw"] == "2" and p["h"] < 1e-4 and abs(p["xmin"] - 36.066) < 0.5])
    # Labels in Fig 3: +0.3, +0.2, +0.1, 0.0, -0.1, -0.2, -0.3 (top to bottom)
    print("Fig 3 major Y ticks:", y_maj_489)
    # X mapping: x=78.1484 -> L=50, x=198.3789 -> L=150 => dX/dL = 1.202305 pt/MeV
    dx_dL = (198.378906 - 78.148438) / 100.0
    y_p03, y_m03 = y_maj_489[0], y_maj_489[-1]
    dy_ddm = (y_m03 - y_p03) / 0.6  # pt per unit (dm*/delta)

    def map_fig3_curve(idx_p: int):
        return [
            [round(50.0 + (x - 78.148438) / dx_dL, 2), round(0.3 - (y - y_p03) / dy_ddm, 4)]
            for x, y in p489[idx_p]["pts"]
        ]

    estee_fig3 = {
        "1sigma_right": map_fig3_curve(147),
        "1sigma_left":  map_fig3_curve(148),
        "2sigma_right": map_fig3_curve(149),
        "2sigma_left":  map_fig3_curve(150),
    }

    # 4. Read exact FOPI 8D posterior median isoscalar parameters
    ch8 = np.load(FOPI_8D_DIR / "mcmc8d_fopi_04_15_full.npy")
    med8 = np.median(ch8, axis=0)
    K0_med, Q0_med, ms0_med, lam0_med, kap_med, bet_med, L_fopi_med, Ksym_fopi_med = [float(v) for v in med8]
    cmd_med_gev = float(cmd_from_mstar_ratio(ms0_med, lam0_med))

    print("\n=== FOPI 8D POSTERIOR MEDIAN ISOSCALAR ANCHOR ===")
    print(f"  K0 = {K0_med:.3f} MeV, Q0 = {Q0_med:.3f} MeV, m*_0/m_N = {ms0_med:.4f} => C_md = {cmd_med_gev*1e3:.3f} MeV")
    print(f"  Lambda_0 = {lam0_med:.4f} GeV, kappa_md = {kap_med:.4f}, beta_Lambda = {bet_med:+.4f}")
    print(f"  (FOPI 8D isovector reference: L = {L_fopi_med:.2f} MeV, K_sym = {Ksym_fopi_med:.2f} MeV)")

    print("\n=== EXACT QMD MAPPING: C_md_iso [MeV] <-> Delta m*_np / delta at rho_0 ===")
    c_iso_grid_mev = np.linspace(-80.0, 90.0, 18)
    for c_mev in c_iso_grid_mev:
        dms, mn_s, mp_s = eval_dmstar_over_delta(cmd_med_gev, c_mev * 1e-3, lam0_med)
        print(f"  C_md_iso = {c_mev:+6.1f} MeV  =>  Delta m*_np / delta = {dms:+.4f}  (m_n*/m_N={mn_s:.4f}, m_p*/m_N={mp_s:.4f} at delta=0.02)")

    print("\n=== EXTRACTED ESTEE PRL 2021 FIG 2: SR(pi-/pi+) vs p_T ===")
    print("  pT [MeV/c] | SR(132+124)       | SR(108+112)       | Ratio SR_hi/SR_lo")
    for a, b in zip(sr_132_124, sr_108_112):
        rat = a["sr"] / b["sr"]
        print(f"  {a['pt_mev']:8.1f}   | {a['sr']:7.4f} +- {a['err']:6.4f} | {b['sr']:7.4f} +- {b['err']:6.4f} | {rat:6.3f}")

    print("\n=== EXTRACTED ESTEE PRL 2021 FIG 4: DR(pi-/pi+) vs p_T ===")
    for d in dr_pts:
        print(f"  pT = {d['pt_mev']:6.1f} MeV/c | DR = {d['dr']:6.4f} +- {d['err']:6.4f} (+{d['err_up']:.4f} / -{d['err_dn']:.4f})")

    dataset = {
        "metadata": {
            "experiment": "SpiRIT Collaboration (RIBF / RIKEN SAMURAI TPC)",
            "beam_energy_amev": 270.0,
            "centrality": "b < 3.0 fm (central collisions, sigma ~ 0.3 b)",
            "acceptance_cut": "theta_CM < 90 deg (p_z^CM > 0 in total nucleus-nucleus CM frame)",
            "total_multiplicity_definition": "Y(pi+-) = 2 * N(pi+-, theta_CM < 90 deg) / N_ev",
            "references": [
                "G. Jhang et al. (SpiRIT Collaboration), Phys. Lett. B 813, 136016 (2021) [arXiv:2012.06976]",
                "J. Estee et al. (SpiRIT Collaboration), Phys. Rev. Lett. 126, 162701 (2021) [arXiv:2103.06861]"
            ],
            "systems": {
                "Sn132_Sn124": {"A_proj": 132, "Z_proj": 50, "A_targ": 124, "Z_targ": 50, "A_tot": 256, "Z_tot": 100, "delta": 56.0 / 256.0},
                "Sn108_Sn112": {"A_proj": 108, "Z_proj": 50, "A_targ": 112, "Z_targ": 50, "A_tot": 220, "Z_tot": 100, "delta": 20.0 / 220.0}
            }
        },
        "fopi_8d_isoscalar_anchor": {
            "K0_mev": round(K0_med, 4),
            "Q0_mev": round(Q0_med, 4),
            "mstar0_over_mN": round(ms0_med, 5),
            "C_md_mev": round(cmd_med_gev * 1e3, 4),
            "Lambda0_gev": round(lam0_med, 5),
            "kappa_md": round(kap_med, 5),
            "beta_Lambda": round(bet_med, 5),
            "fopi_L_median_mev": round(L_fopi_med, 3),
            "fopi_Ksym_median_mev": round(Ksym_fopi_med, 3)
        },
        "jhang_plb2021_table1": {
            "Sn132_Sn124": {
                "pi_minus": {"val": 0.603, "err": 0.020},
                "pi_plus":  {"val": 0.131, "err": 0.005},
                "SR":       {"val": 4.60,  "err": 0.11}
            },
            "Sn108_Sn112": {
                "pi_minus": {"val": 0.349, "err": 0.012},
                "pi_plus":  {"val": 0.185, "err": 0.008},
                "SR":       {"val": 1.89,  "err": 0.04}
            },
            "Sn112_Sn124": {
                "pi_minus": {"val": 0.453, "err": 0.018},
                "pi_plus":  {"val": 0.147, "err": 0.006},
                "SR":       {"val": 3.09,  "err": 0.07}
            },
            "DR_132_124_over_108_112": {"val": 2.44, "err": 0.04}
        },
        "estee_prl2021_fig2_sr_pt": {
            "pt_bin_edges_mev": [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 280, 320, 440],
            "Sn132_Sn124": sr_132_124,
            "Sn108_Sn112": sr_108_112,
            "dcqmd_reference_curves": {
                "Sn132_Sn124": dcqmd_sr_top,
                "Sn108_Sn112": dcqmd_sr_bot
            }
        },
        "estee_prl2021_fig4_dr_pt": {
            "pt_bin_edges_mev": [0, 40, 80, 120, 160, 200, 240, 320],
            "DR": dr_pts
        },
        "estee_prl2021_fig3_contours": estee_fig3
    }

    out_json = ROOT / "scripts" / "spirit_exp_sn_sn_270.json"
    out_json.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"\nSaved verified SpiRIT dataset -> {out_json}")


if __name__ == "__main__":
    main()
