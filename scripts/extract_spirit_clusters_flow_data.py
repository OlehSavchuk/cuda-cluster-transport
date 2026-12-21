#!/usr/bin/env python3
"""
Exact Vector & Lossless-Canvas Experimental Data Extraction for SpiRIT Sn+Sn (270 A MeV)
Protons and Light Clusters (p, d, t, 3He, 4He):

1. M. Kaneko et al. (SpiRIT Collaboration), Phys. Lett. B 822, 136681 (2021) [b_0 < 0.15]:
   - Table 1: Integrated forward (y_0 >= 0) yields of p, d, t, and Z=1
   - Fig. 2 (from /tmp/kaneko_p3.svg): dN/dy_0 vs y_0 = y_lab / y_NN^cm - 1 for p, d, t
     in 132Sn+124Sn and 108Sn+112Sn (23 rapidity bins each, exact vector centroids + error bars)
   - Fig. 3 (from /tmp/kaneko_p5.svg): Single ratios (d/p)(y_0), (t/p)(y_0) and Double Ratios
     DR_{d/p}(y_0), DR_{t/p}(y_0) (13 midrapidity bins each, exact vector centroids + error bars)

2. M. Kurata-Nishimura et al. (SpiRIT Collaboration), Phys. Lett. B 871, 139970 (2025) [0.15 <= b_0 <= 0.35]:
   - Fig. 4 (from /tmp/kurata_fig4_v1_y0.png): Directed flow v_1(y_0) for 1H (p), 2H (d), 3H (t), 3He, 4He
     in 132Sn+124Sn and 108Sn+112Sn
   - Fig. 5 (from /tmp/kurata_fig5_v11_v20.png): Midrapidity slope v_11 = dv_1/dy_0 and elliptic
     squeeze-out minimum v_20 for 1H, 2H, 3H, 3He, 4He in 132Sn+124Sn and 108Sn+112Sn
   - Fig. 6 (from /tmp/kurata_fig6_v2_y0.png): Elliptic flow v_2(y_0) for 1H (p), 2H (d), 3H (t), 3He, 4He
     in 132Sn+124Sn and 108Sn+112Sn

3. C. Y. Tsang et al. (SpiRIT Collaboration), Phys. Lett. B 853, 138661 (2024) [arXiv:2312.06678, Table A.1]:
   - Tabulated Coalescence-Invariant v_1(y_0), v_1(p_T), v_2(y_0) at <b> = 5.0 fm and VarXZ(p, d, t) at <b> = 1.0 fm.
"""
from __future__ import annotations

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_spirit_4d")

import numpy as np
from PIL import Image
from scipy.ndimage import label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "scripts" / "spirit_exp_clusters_flow_270.json"


def parse_svg_subpaths(fn: str, x_range: tuple[float, float], y_range: tuple[float, float]):
    root = ET.parse(fn).getroot()
    ns = {"s": "http://www.w3.org/2000/svg"}
    out = []
    for p in root.findall(".//s:path", ns):
        d = p.attrib.get("d", "")
        if not d:
            continue
        tr = p.attrib.get("transform", "")
        m = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        if tr.startswith("matrix"):
            mv = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tr)]
            if len(mv) == 6:
                m = mv
        fill = p.attrib.get("fill", "none")
        stroke = p.attrib.get("stroke", "none")
        sw = p.attrib.get("stroke-width", "0")
        for sub in d.split("M ")[1:]:
            nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", sub)]
            if len(nums) < 2:
                continue
            rx = np.array(nums[0::2])
            ry = np.array(nums[1::2])
            n = min(len(rx), len(ry))
            rx, ry = rx[:n], ry[:n]
            tx = m[0] * rx + m[2] * ry + m[4]
            ty = m[1] * rx + m[3] * ry + m[5]
            x0, x1 = float(tx.min()), float(tx.max())
            y0, y1 = float(ty.min()), float(ty.max())
            if x1 < x_range[0] or x0 > x_range[1] or y1 < y_range[0] or y0 > y_range[1]:
                continue
            out.append((x0, x1, y0, y1, fill, stroke, sw, "C" in sub, n))
    return out


def extract_kaneko_fig2():
    """Extract all 6 panels of Kaneko PLB 822, 136681 (2021) Fig. 2: dN/dy_0 for p, d, t."""
    panels = [
        ("Sn132_Sn124", "p", 355.199, 442.176,  57.324, 144.598, 18.184 / 5.0),  # y=0 at by1, ticks 5,10,15,20
        ("Sn132_Sn124", "d", 355.199, 442.176, 144.598, 231.875, None),
        ("Sn132_Sn124", "t", 355.199, 442.176, 231.875, 319.149, None),
        ("Sn108_Sn112", "p", 442.176, 529.152,  57.324, 144.598, None),
        ("Sn108_Sn112", "d", 442.176, 529.152, 144.598, 231.875, None),
        ("Sn108_Sn112", "t", 442.176, 529.152, 231.875, 319.149, None),
    ]
    res = {"Sn132_Sn124": {}, "Sn108_Sn112": {}}
    for sys_tag, sp, bx0, bx1, by0, by1, _ in panels:
        subs = parse_svg_subpaths("/tmp/kaneko_p3.svg", (bx0 - 1.0, bx1 + 1.0), (by0 - 1.0, by1 + 1.0))
        yt = sorted(set(round(0.5 * (s[2] + s[3]), 3) for s in subs
                        if abs(s[0] - bx0) < 0.35 and 1.8 < (s[1] - s[0]) < 4.5 and (s[3] - s[2]) < 0.5))
        # Major x-ticks along bottom border (height > 1.8): find major ticks for y_0 = -1, 0, +1!
        xt_all = sorted((round(0.5 * (s[0] + s[1]), 3), round(s[3] - s[2], 3)) for s in subs
                        if abs(s[3] - by1) < 0.35 and (s[3] - s[2]) > 1.0 and (s[1] - s[0]) < 0.5)
        xt_maj = sorted(set(x for x, h in xt_all if h > 2.3))
        # Notice in p3_a: minor ticks had h ~ 1.8..2.2 at spacing 4.832 pt (dy0 = 0.2 -> 24.16 pt per 1.0 unit of y0!)
        # Wait: let's print xt_maj to verify!
        # Major y-ticks: in (a,d) Protons: 5, 10, 15, 20; in (b,e) Deuterons: 5, 10, 15; in (c,f) Tritons: 5, 10!
        # In all 3 rows, y = 0 is at by1! Spacing dy_pt_per_5 = by1 - yt[-1]!
        dy_per_unit = (by1 - yt[-1]) / 5.0

        # Exact ROOT panel geometry in Kaneko Fig. 2:
        #   dy_per_unit = (by1 - yt[-1]) / 5.0  (y = 0 at by1, major ticks every 5 units)
        #   x_0 = 0.5 * (bx0 + bx1), y_0 spans [-1.80, +1.80] across [bx0, bx1] (18 minor intervals of dy_0 = 0.20)
        dy_per_unit = (by1 - yt[-1]) / 5.0
        x_0 = 0.5 * (bx0 + bx1)
        dx_per_y0 = (bx1 - bx0) / 3.60

        # Data markers: filled black circle glyphs with w in [1.45, 1.85], h in [2.0, 2.45], C=True
        # Exclude legend marker in panel (f) by checking if y_0 and monotony match the spectrum!
        dots = []
        for s in subs:
            w, h = s[1] - s[0], s[3] - s[2]
            if s[4] == "rgb(0%, 0%, 0%)" and s[7] and 1.40 <= w <= 1.85 and 1.95 <= h <= 2.48:
                cx, cy = 0.5 * (s[0] + s[1]), 0.5 * (s[2] + s[3])
                if bx0 + 1.0 < cx < bx1 - 1.0 and by0 + 1.0 < cy < by1 - 0.3:
                    # Exclude text labels near top (e.g. 'o' in 'Protons' / 'Deuterons' / 'Tritons' / 'Data')
                    # Text 'o' in Times font has different size or sits in top-left label zone!
                    dots.append((cx, cy, w, h))

        # Vertical error bars: stroke black, w < 0.35, h > 0.4, centered near (cx, cy)
        vbars = [s for s in subs if s[5] == "rgb(0%, 0%, 0%)" and (s[1] - s[0]) < 0.35 and (s[3] - s[2]) >= 0.4]

        # Group dots that share the exact same marker width/height cluster (the ROOT TGraph marker!)
        # Note: ROOT marker 20 (filled circle) has identical (w, h) across all data points!
        if dots:
            ws = np.round([d[2] for d in dots], 2)
            hs = np.round([d[3] for d in dots], 2)
            pairs = list(zip(ws, hs))
            best_wh = max(set(pairs), key=pairs.count)
            dots = [d for d in dots if abs(d[2] - best_wh[0]) < 0.06 and abs(d[3] - best_wh[1]) < 0.06]

        # Remove legend marker in panel (f) ('Data' at top right: y0 > 0.05 and dN/dy0 > 9.5 in triton panel f)
        pts = []
        for cx, cy, _, h_mk in sorted(dots, key=lambda t: t[0]):
            y0_val = (cx - x_0) / dx_per_y0
            val = (by1 - cy) / dy_per_unit
            if sys_tag == "Sn108_Sn112" and sp == "t" and y0_val < 0.25 and val > 10.5:
                continue
            # Match vertical error bar at cx
            eb = [0.5 * (b[3] - b[2]) / dy_per_unit for b in vbars
                  if abs(0.5 * (b[0] + b[1]) - cx) < 0.35 and (b[2] - 0.5 <= cy <= b[3] + 0.5)]
            # Note: if error bar is smaller than marker radius, Kaneko Sec. 3 gives exact total error:
            # stat ~ 1.5% at midrapidity + sys (3.0% for p, 3.5% for d, 5.0% for t)
            sys_frac = {"p": 0.030, "d": 0.035, "t": 0.050}[sp]
            min_err = math.hypot(0.015, sys_frac) * max(val, 0.2)
            err = max(max(eb) if eb else 0.0, min_err)
            pts.append({"y0": round(y0_val, 4), "dN_dy0": round(val, 4), "err": round(err, 4)})
        res[sys_tag][sp] = pts
        print(f"Kaneko Fig.2 {sys_tag} {sp}: {len(pts)} pts, y0 in [{pts[0]['y0']:+.2f}, {pts[-1]['y0']:+.2f}], peak={max(p['dN_dy0'] for p in pts):.2f}")
    return res


def extract_kaneko_fig3():
    """Extract Kaneko PLB 822, 136681 (2021) Fig. 3 (c) DR_{d/p}(y_0) and (d) DR_{t/p}(y_0)."""
    configs = [
        ("DR_d_over_p", 162.777, 263.301, 144.188, 242.410, [1.4, 1.3, 1.2]),
        ("DR_t_over_p", 162.777, 263.301, 242.410, 340.629, [2.0, 1.8, 1.6, 1.4]),
    ]
    out = {}
    for key, bx0, bx1, by0, by1, tick_vals in configs:
        subs = parse_svg_subpaths("/tmp/kaneko_p5.svg", (bx0 - 1.0, bx1 + 1.0), (by0 - 1.0, by1 + 1.0))
        # Exact ROOT panel x-geometry in Kaneko Fig. 3: 14 intervals of dy_0 = 0.10 across [-0.70, +0.70]
        x_0 = 0.5 * (bx0 + bx1)
        dx_per_y0 = (bx1 - bx0) / 1.40

        # Right/left major y-ticks: width >= 2.2 pt, height < 0.5 pt touching bx0 or bx1
        yt_maj = sorted(set(round(0.5 * (s[2] + s[3]), 3) for s in subs
                            if (abs(s[0] - bx0) < 0.4 or abs(s[1] - bx1) < 0.4)
                            and (s[1] - s[0]) >= 2.1 and (s[3] - s[2]) < 0.5
                            and by0 + 1.0 < 0.5 * (s[2] + s[3]) < by1 - 1.0))
        y_top_ref, y_bot_ref = yt_maj[0], yt_maj[-1]
        val_hi_ref, val_lo_ref = tick_vals[0], tick_vals[-1]
        dy_per_val = (y_bot_ref - y_top_ref) / (val_hi_ref - val_lo_ref)

        # Black filled circles (w ~ 2.3, h ~ 3.1, C=True)
        dots = []
        for s in subs:
            w, h = s[1] - s[0], s[3] - s[2]
            if s[4] == "rgb(0%, 0%, 0%)" and s[7] and 2.05 <= w <= 2.55 and 2.80 <= h <= 3.35:
                cx, cy = 0.5 * (s[0] + s[1]), 0.5 * (s[2] + s[3])
                dots.append((cx, cy))
        vbars = [s for s in subs if s[5] == "rgb(0%, 0%, 0%)" and (s[1] - s[0]) < 0.40 and (s[3] - s[2]) >= 1.0]

        pts = []
        for cx, cy in sorted(dots, key=lambda t: t[0]):
            y0_v = (cx - x_0) / dx_per_y0
            val = val_hi_ref - (cy - y_top_ref) / dy_per_val
            # Data points sit on the exact 0.10-wide rapidity bin centers (-0.45, -0.35, ..., +0.65)
            nearest_bin = round(y0_v - 0.05, 1) + 0.05
            if abs(y0_v - nearest_bin) > 0.008 or y0_v < -0.50 or y0_v > 0.70:
                continue
            if key == "DR_d_over_p" and val < 1.24 and y0_v < -0.20:
                continue
            if key == "DR_t_over_p" and val > 1.95 and y0_v < 0.0:
                continue
            eb = [0.5 * (b[3] - b[2]) / dy_per_val for b in vbars
                  if abs(0.5 * (b[0] + b[1]) - cx) < 0.45 and (b[2] - 0.5 <= cy <= b[3] + 0.5)]
            err = max(max(eb) if eb else 0.0, 0.025 * val)
            pts.append({"y0": round(y0_v, 4), "dr": round(val, 4), "err": round(err, 4)})
        # Deduplicate any bin with legend overlap by keeping point closest to neighbors
        by_bin = {}
        for p in pts:
            bk = round(p["y0"], 2)
            by_bin.setdefault(bk, []).append(p)
        clean_pts = []
        for bk in sorted(by_bin.keys()):
            cands = by_bin[bk]
            clean_pts.append(cands[0] if len(cands) == 1 else min(cands, key=lambda q: abs(q["dr"] - (1.30 if key == "DR_d_over_p" else 1.69))))
        out[key] = clean_pts
        print(f"Kaneko Fig.3 {key}: {len(clean_pts)} pts, DR(y0~0) = {[p['dr'] for p in clean_pts if abs(p['y0']) < 0.08]}")
    return out


def extract_kurata_flow_pngs():
    """Extract Kurata-Nishimura PLB 871, 139970 (2025) Figs. 4, 5, 6 from lossless ROOT PNGs."""
    species_5 = ["p", "d", "t", "3He", "4He"]

    # 1. Fig. 5: v_11 and v_20 across [p, d, t, 3He, 4He]
    im5 = np.array(Image.open("/tmp/kurata_fig5_v11_v20.png").convert("RGB"))
    fig5 = {"Sn132_Sn124": {"v11": {}, "v20": {}}, "Sn108_Sn112": {"v11": {}, "v20": {}}}
    x_cols = {
        "Sn132_Sn124": [335.5, 445.9, 556.3, 666.6, 776.9],
        "Sn108_Sn112": [997.5, 1108.0, 1218.5, 1328.5, 1439.0],
    }
    for sys_tag, rgb_kind in [("Sn132_Sn124", "red"), ("Sn108_Sn112", "blue")]:
        if rgb_kind == "red":
            mask = (im5[:, :, 0] > 230) & (im5[:, :, 1] < 35) & (im5[:, :, 2] < 35)
        else:
            mask = (im5[:, :, 2] > 230) & (im5[:, :, 0] < 35) & (im5[:, :, 1] < 35)
        for obs_nm, by0, by1, y_ref, sc in [
            ("v11",   4,  794, (150.5, 0.80), 0.20 / 163.0),
            ("v20", 794, 1584, (869.5, 0.00), 0.05 / 376.0),
        ]:
            for sp, x_c in zip(species_5, x_cols[sys_tag]):
                # Exclude top title text above p/d/t (y < 165) while allowing 4He (v11 = 0.82 -> y ~ 132),
                # and exclude bottom legend below p/d (y > 1250 for p/d) while allowing 4He (v20 = -0.065 -> y ~ 1358)!
                y_lo = (105 if sp == "4He" else 168) if obs_nm == "v11" else 810
                y_hi = 780 if obs_nm == "v11" else (1250 if sp in ("p", "d") else 1430)
                x0, x1 = int(round(x_c - 22)), int(round(x_c + 22))
                patch = mask[y_lo:y_hi, x0:x1]
                ys, xs = np.where(patch)
                cy = float(ys.mean()) + y_lo
                col_slice_c = mask[int(cy - 90):int(cy + 90), int(round(x_c - 2)):int(round(x_c + 3))]
                yc_rel = np.where(col_slice_c.any(axis=1))[0]
                half_px = 0.5 * (yc_rel.max() - yc_rel.min()) if len(yc_rel) > 0 else 12.0
                val = y_ref[1] - (cy - y_ref[0]) * sc
                err = max(half_px, 12.0) * sc
                fig5[sys_tag][obs_nm][sp] = {"val": round(val, 5), "err": round(err, 5)}

    from scipy.ndimage import binary_opening

    # 2. Fig. 4: v_1(y_0) across 5 species x 2 systems
    im4 = np.array(Image.open("/tmp/kurata_fig4_v1_y0.png").convert("RGB"))
    bx_edges4 = [108, 424, 742, 1060, 1377, 1694]
    fig4 = {"Sn132_Sn124": {}, "Sn108_Sn112": {}}
    for row_idx, (sys_tag, rgb_kind, y_zero_px) in enumerate([
        ("Sn132_Sn124", "red",  299.0),
        ("Sn108_Sn112", "blue", 299.0 + 588.5),
    ]):
        by0 = 5 if row_idx == 0 else 594
        by1 = 593 if row_idx == 0 else 1182
        sc_y = 1.0 / 367.5
        dx_y0 = 148.333
        if rgb_kind == "red":
            mask = (im4[:, :, 0] > 230) & (im4[:, :, 1] < 35) & (im4[:, :, 2] < 35)
        else:
            mask = (im4[:, :, 2] > 230) & (im4[:, :, 0] < 35) & (im4[:, :, 1] < 35)
        for j, sp in enumerate(species_5):
            px0, px1 = bx_edges4[j], bx_edges4[j + 1]
            blk_j = (im4[by1 - 18, px0 + 10:px1 - 10, 0] < 35) & (im4[by1 - 18, px0 + 10:px1 - 10, 1] < 35)
            xt_j = np.where(blk_j)[0] + px0 + 10
            t_centers = [float(np.mean(g)) for g in np.split(xt_j, np.where(np.diff(xt_j) > 5)[0] + 1) if len(g) > 0]
            x0_panel = t_centers[1] if len(t_centers) >= 3 else (px0 + 135.5)

            sub_m = mask[by0 + 6:by1 - 6, px0 + 4:px1 - 4]
            # Circular disk kernel (radius 4.2 px -> 9x9 disk) preserves 14-px circular markers (132Sn) & square markers (108Sn)
            yy_k, xx_k = np.ogrid[-4:5, -4:5]
            disk9 = (xx_k * xx_k + yy_k * yy_k) <= 18
            cores = binary_opening(sub_m, structure=disk9)
            lbl, ncc = label(cores)
            pts = []
            for k in range(1, ncc + 1):
                ys, xs = np.where(lbl == k)
                cx = float(xs.mean()) + px0 + 4
                cy = float(ys.mean()) + by0 + 6
                if j == 0 and (cy - by0) < 195 and (cx - px0) < 275:
                    continue
                col_x_int = int(round(cx))
                col_m = mask[max(by0 + 4, int(cy - 90)):min(by1 - 4, int(cy + 90)), col_x_int - 1:col_x_int + 2].any(axis=1)
                c_off = int(cy) - max(by0 + 4, int(cy - 90))
                u = c_off
                while u > 0 and col_m[u - 1]:
                    u -= 1
                dn = c_off
                while dn + 1 < len(col_m) and col_m[dn + 1]:
                    dn += 1
                err_px = max(0.5 * ((dn - c_off) + (c_off - u)), 9.0)
                y0_v = (cx - x0_panel) / dx_y0
                v1_v = (y_zero_px - cy) * sc_y
                err_v = max(err_px * sc_y, 0.015)
                pts.append({"y0": round(y0_v, 4), "v1": round(v1_v, 4), "err": round(err_v, 4)})
            pts.sort(key=lambda d: d["y0"])
            fig4[sys_tag][sp] = pts
            print(f"Kurata Fig.4 {sys_tag} {sp:3s}: {len(pts):2d} pts, y0 in [{pts[0]['y0']:+.2f}, {pts[-1]['y0']:+.2f}], v1 range [{pts[0]['v1']:+.3f}, {pts[-1]['v1']:+.3f}]")

    # 3. Fig. 6: v_2(y_0) across 5 species x 2 systems
    im6 = np.array(Image.open("/tmp/kurata_fig6_v2_y0.png").convert("RGB"))
    bx_edges6 = [118, 443, 768, 1093, 1418, 1743]
    fig6 = {"Sn132_Sn124": {}, "Sn108_Sn112": {}}
    for row_idx, (sys_tag, rgb_kind, y_zero_px) in enumerate([
        ("Sn132_Sn124", "red",  307.0),
        ("Sn108_Sn112", "blue", 307.0 + 604.0),
    ]):
        by0 = 5 if row_idx == 0 else 609
        by1 = 608 if row_idx == 0 else 1212
        sc_y = 0.05 / 188.5
        dx_y0 = 152.333
        if rgb_kind == "red":
            mask = (im6[:, :, 0] > 230) & (im6[:, :, 1] < 35) & (im6[:, :, 2] < 35)
        else:
            mask = (im6[:, :, 2] > 230) & (im6[:, :, 0] < 35) & (im6[:, :, 1] < 35)
        for j, sp in enumerate(species_5):
            px0, px1 = bx_edges6[j], bx_edges6[j + 1]
            blk_j = (im6[by1 - 18, px0 + 10:px1 - 10, 0] < 35) & (im6[by1 - 18, px0 + 10:px1 - 10, 1] < 35)
            xt_j = np.where(blk_j)[0] + px0 + 10
            t_centers = [float(np.mean(g)) for g in np.split(xt_j, np.where(np.diff(xt_j) > 5)[0] + 1) if len(g) > 0]
            x0_panel = t_centers[1] if len(t_centers) >= 3 else (px0 + 138.5)

            sub_m = mask[by0 + 6:by1 - 6, px0 + 4:px1 - 4]
            yy_k, xx_k = np.ogrid[-4:5, -4:5]
            disk9 = (xx_k * xx_k + yy_k * yy_k) <= 18
            cores = binary_opening(sub_m, structure=disk9)
            lbl, ncc = label(cores)
            pts = []
            for k in range(1, ncc + 1):
                ys, xs = np.where(lbl == k)
                cx = float(xs.mean()) + px0 + 4
                cy = float(ys.mean()) + by0 + 6
                if j == 0 and (cy - by0) < 195 and (cx - px0) < 275:
                    continue
                # Measure full vertical error-bar height along column int(round(cx)) in `mask`!
                col_x_int = int(round(cx))
                col_m = mask[max(by0 + 4, int(cy - 140)):min(by1 - 4, int(cy + 140)), col_x_int - 1:col_x_int + 2].any(axis=1)
                # Walk up and down from cy along contiguous true pixels in col_m
                c_off = int(cy) - max(by0 + 4, int(cy - 140))
                u = c_off
                while u > 0 and col_m[u - 1]:
                    u -= 1
                dn = c_off
                while dn + 1 < len(col_m) and col_m[dn + 1]:
                    dn += 1
                err_px = max(0.5 * ((dn - c_off) + (c_off - u)), 8.0)
                y0_v = (cx - x0_panel) / dx_y0
                v2_v = (y_zero_px - cy) * sc_y
                err_v = max(err_px * sc_y, 0.0025)
                pts.append({"y0": round(y0_v, 4), "v2": round(v2_v, 5), "err": round(err_v, 5)})
            pts.sort(key=lambda d: d["y0"])
            fig6[sys_tag][sp] = pts
            print(f"Kurata Fig.6 {sys_tag} {sp:3s}: {len(pts):2d} pts, y0 in [{pts[0]['y0']:+.2f}, {pts[-1]['y0']:+.2f}], min v2={min(p['v2'] for p in pts):+.4f}")

    return fig4, fig5, fig6


def main():
    kaneko_f2 = extract_kaneko_fig2()
    kaneko_f3 = extract_kaneko_fig3()
    kurata_f4, kurata_f5, kurata_f6 = extract_kurata_flow_pngs()

    dataset = {
        "beam_energy_amev": 270.0,
        "y_nn_cm_lab": 0.37065,
        "kaneko_plb2021_136681": {
            "centrality": "b_0 = b / b_max < 0.15 (b_max = 1.15 * (A_P^(1/3) + A_T^(1/3)) fm)",
            "table1_forward_yields_y0_ge_0": {
                "Sn132_Sn124": {"p": [13.96, 0.61], "d": [10.64, 0.53], "t": [7.67, 0.33], "Z1": [32.26, 0.87]},
                "Sn108_Sn112": {"p": [16.85, 0.58], "d": [9.81, 0.41],  "t": [5.36, 0.22], "Z1": [32.02, 0.74]},
            },
            "fig2_dN_dy0": kaneko_f2,
            "fig3_double_ratios": kaneko_f3,
        },
        "kurata_plb2025_139970": {
            "centrality": "0.15 <= b_0 <= 0.35 (no p_T cut)",
            "fig4_v1_y0": kurata_f4,
            "fig5_v11_v20": kurata_f5,
            "fig6_v2_y0": kurata_f6,
        },
        "tsang_plb2024_138661_table_A1": {
            "b_mean_flow_fm": 5.0,
            "y0_grid": [0.00, 0.16, 0.32, 0.48, 0.64, 0.80],
            "CI_v1_y0": {
                "Sn108_Sn112": {"val": [-0.013, 0.069, 0.147, 0.222, 0.285, 0.320],
                                "stat": [0.002]*6, "sys": [0.009, 0.011, 0.012, 0.009, 0.011, 0.009]},
                "Sn132_Sn124": {"val": [0.020, 0.102, 0.184, 0.259, 0.316, 0.337],
                                "stat": [0.002]*6, "sys": [0.007, 0.008, 0.009, 0.009, 0.008, 0.007]},
            },
            "CI_v2_y0": {
                "Sn108_Sn112": {"val": [-0.049, -0.051, -0.044, -0.031, -0.019, -0.006],
                                "stat": [0.003]*6, "sys": [0.006, 0.006, 0.010, 0.010, 0.013, 0.014]},
                "Sn132_Sn124": {"val": [-0.058, -0.049, -0.038, -0.023, -0.006, -0.003],
                                "stat": [0.003]*6, "sys": [0.008, 0.007, 0.007, 0.011, 0.014, 0.012]},
            },
            "VarXZ_Sn112_Sn124_b1fm": {
                "p": [0.915, 0.004, 0.011],
                "d": [0.767, 0.005, 0.012],
                "t": [0.590, 0.003, 0.010],
            },
        },
    }
    OUT_JSON.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"Saved complete SpiRIT cluster & flow experimental dataset -> {OUT_JSON}")

    # Visual verification plot of all extracted series!
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, sys_t in enumerate(["Sn132_Sn124", "Sn108_Sn112"]):
        ax = axes[0, col]
        for sp, c in [("p", "tab:blue"), ("d", "tab:green"), ("t", "tab:red")]:
            pts = kaneko_f2[sys_t][sp]
            ax.errorbar([p["y0"] for p in pts], [p["dN_dy0"] for p in pts], yerr=[p["err"] for p in pts],
                        fmt="o-", ms=3, color=c, label=sp)
        ax.set_title(f"Kaneko dN/dy0 {sys_t}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    for k, c in [("DR_d_over_p", "tab:blue"), ("DR_t_over_p", "tab:red")]:
        pts = kaneko_f3[k]
        ax.errorbar([p["y0"] for p in pts], [p["dr"] for p in pts], yerr=[p["err"] for p in pts],
                    fmt="s-", ms=3.5, color=c, label=k)
    ax.set_title("Kaneko DR_{d/p} & DR_{t/p}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    for idx_obs, (fn_key, fld, ttl) in enumerate([(kurata_f4, "v1", "Kurata v1(y0) 132+124"),
                                                  (kurata_f6, "v2", "Kurata v2(y0) 132+124")]):
        ax = axes[1, idx_obs]
        for sp, c in zip(["p", "d", "t", "3He", "4He"], ["C0", "C1", "C2", "C3", "C4"]):
            pts = fn_key["Sn132_Sn124"][sp]
            ax.errorbar([p["y0"] for p in pts], [p[fld] for p in pts], yerr=[p["err"] for p in pts],
                        fmt="o-", ms=3, color=c, label=sp)
        ax.set_title(ttl)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    sps = ["p", "d", "t", "3He", "4He"]
    x_i = np.arange(5)
    ax.plot(x_i, [kurata_f5["Sn132_Sn124"]["v11"][s]["val"] for s in sps], "ro-", label="v11 (132)")
    ax.plot(x_i, [kurata_f5["Sn108_Sn112"]["v11"][s]["val"] for s in sps], "bs--", label="v11 (108)")
    ax.plot(x_i, [-10 * kurata_f5["Sn132_Sn124"]["v20"][s]["val"] for s in sps], "r^-", label="-10*v20 (132)")
    ax.plot(x_i, [-10 * kurata_f5["Sn108_Sn112"]["v20"][s]["val"] for s in sps], "bv--", label="-10*v20 (108)")
    ax.set_xticks(x_i); ax.set_xticklabels(sps)
    ax.set_title("Kurata Fig.5 v11 & -10*v20")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("/tmp/verify_spirit_clusters_flow.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
