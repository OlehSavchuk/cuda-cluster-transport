#!/usr/bin/env python3
"""
Plot 500-event/centrality 100^3 (dx = 0.50 fm, 12-pt 6D Wigner HCGF, t_max = 65.6 fm/c)
QMD + 4D Cooper-Frye comparisons against HADES Au+Au 1.23 AGeV (20-30% centrality)
triple-differential flow data (Eur. Phys. J. A 59, 80 (2023), Figs. 8 & 9):
  1. hades_5d_20_30_triple_diff_ycm.png : 2x3 grid of v1(y_cm; p_T) & v2(y_cm; p_T)
  2. hades_5d_20_30_triple_diff_pt.png  : 3x3 grid of v1(p_T; |y_cm|), v2(p_T; |y_cm|),
                                          and midrapidity (|y_cm|<0.05) 5D EoS isolation.
"""
import json, math, os, shutil, sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades5d_3d")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import HEP_EPJA, MN, P_LAB, Y_PROJ, parse_hep_yaml, wmean_err

DATA_DIR = ROOT / "output" / "hades_auau1230_5d_ksym_500ev"
ASSETS_DIR = ROOT / "assets"
BRAIN_DIR = Path("/home/olehs/.gemini/antigravity/brain/b742a01c-4a84-4699-ba24-1609314dddf7")

SPECIES = [("p", 0, 1, "protons", "Protons ($p$)"),
           ("d", 2, 2, "deuterons", "Deuterons ($d$)"),
           ("t", 6, 3, "tritons", "Tritons ($t$)")]
U_BEAM0 = (P_LAB / (2.0 * MN)) / math.sqrt(1.0 + (P_LAB / (2.0 * MN)) ** 2)  # sinh(Y_PROJ)
PT_THERM = {k: A * MN * math.sinh(Y_PROJ) for k, _, A, _, _ in SPECIES}  # u_t0 = 1.0 ceiling
Y_THERM = 0.50 * Y_PROJ  # |y_0| < 0.50 => |y_cm| < 0.370

MODELS = [
    ("ksym5d_best", r"5D Best ($K_0\!=\!252,\,m^*\!=\!0.74,\,L\!=\!55$)", "-",  2.35, 1.00, "#dc2626"),
    ("ks11_k246_qm416_m66_l80_ksm54", r"Clusters Low-$m^*$ ($K_0\!=\!246,\,m^*\!=\!0.66,\,L\!=\!80$)", "--", 1.85, 0.90, "#7c3aed"),
    ("chieft",      r"$\chi$EFT Anchor ($K_0\!=\!240,\,m^*\!=\!0.70,\,L\!=\!60$)", "-.", 1.65, 0.82, "#059669"),
    ("sm",          r"SM ($K_0\!=\!215,\,m^*\!=\!0.70,\,L\!=\!93$)",               ":",  1.70, 0.82, "#2563eb"),
    ("hm",          r"HM ($K_0\!=\!380,\,m^*\!=\!0.70,\,L\!=\!93$)",               (0, (4, 1.5, 1, 1.5)), 1.55, 0.78, "#d97706"),
]
PT_SLICES = [
    (0.32, 0.43, "0.35 - 0.4", "$0.35-0.40$ GeV/$c$", "#64748b", "o"),
    (0.52, 0.63, "0.55 - 0.6", "$0.55-0.60$ GeV/$c$", "#2563eb", "s"),
    (0.72, 0.83, "0.75 - 0.8", "$0.75-0.80$ GeV/$c$", "#059669", "^"),
    (1.12, 1.23, "1.15 - 1.2", "$1.15-1.20$ GeV/$c$", "#d97706", "D"),
    (1.52, 1.63, "1.55 - 1.6", "$1.55-1.60$ GeV/$c$", "#dc2626", "v"),
]
Y_SLICES = [
    (0.00, 0.10, "|y|<0.10",      "-0.05 - 0.05", r"$|y_{\rm cm}| < 0.10$ (HADES $<0.05$)", "#1e293b", "o"),
    (0.13, 0.27, "0.15<|y|<0.25", "0.15 - 0.25",  "$0.15 < |y_{\\rm cm}| < 0.25$", "#2563eb", "s"),
    (0.33, 0.47, "0.35<|y|<0.45", "0.35 - 0.45",  "$0.35 < |y_{\\rm cm}| < 0.45$", "#059669", "^"),
    (0.53, 0.67, "0.55<|y|<0.65", "0.55 - 0.65",  "$0.55 < |y_{\\rm cm}| < 0.65$", "#dc2626", "D"),
]


def load_20_30_triple(tag: str) -> dict:
    sp_l, w_l, pt_l, y_l, c1_l, c2_l = [], [], [], [], [], []
    for k in (0, 1):
        fp = DATA_DIR / f"{tag}_c20_30_s{k}.aniso_on.ctrp"
        hdr = ctio.read_ctrp_header(str(fp))
        ov = max(1, hdr["oversample"])
        d = ctio.load_particles(str(fp), backend="numpy", kinematics=False, species_names=False)
        sp = d["species_id"]
        keep = (sp == 0) | (sp == 2) | (sp == 6)
        sp = sp[keep]; orig = d["origin"][keep]
        px = d["px"][keep].astype(np.float64); py = d["py"][keep].astype(np.float64)
        pz = d["pz"][keep].astype(np.float64); E = d["E"][keep].astype(np.float64)
        wy = d["weight"][keep].astype(np.float64)
        w = np.where(orig == 6, np.minimum(wy, 1.0 / ov), wy)
        pt = np.hypot(px, py)
        ycm = 0.5 * np.log(np.maximum(E + pz, 1e-12) / np.maximum(E - pz, 1e-12))
        inv = 1.0 / np.maximum(pt, 1e-12)
        cx, sy = px * inv, py * inv
        sp_l.append(sp); w_l.append(w); pt_l.append(pt); y_l.append(ycm)
        c1_l.append(cx); c2_l.append(cx * cx - sy * sy)
    sp_a, w_a, pt_a, y_a = np.concatenate(sp_l), np.concatenate(w_l), np.concatenate(pt_l), np.concatenate(y_l)
    c1_a, c2_a = np.concatenate(c1_l), np.concatenate(c2_l)

    y_bins = np.linspace(-0.77, 0.77, 12)   # 11 symmetric bins of width 0.14
    pt_bins = np.array([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.92, 1.05, 1.20, 1.36, 1.54, 1.74, 1.96])
    out = {}
    for sk, sid, _, _, _ in SPECIES:
        m = sp_a == sid
        w_s, pt_s, y_s, c1_s, c2_s = w_a[m], pt_a[m], y_a[m], c1_a[m], c2_a[m]
        by_pt, by_y = {}, {}
        for plo, phi, ptok, *_ in PT_SLICES:
            mp = (pt_s >= plo - 0.015) & (pt_s < phi + 0.015)
            rows = []
            for b in range(len(y_bins) - 1):
                yc = 0.5 * (y_bins[b] + y_bins[b + 1])
                ay0, ay1 = sorted([abs(y_bins[b]), abs(y_bins[b + 1])])
                if y_bins[b] * y_bins[b + 1] < 0:
                    ym = mp & (np.abs(y_s) <= max(ay0, ay1))
                    v1v, v1e = 0.0, 0.0
                    v2v, v2e, n2 = wmean_err(c2_s[ym], w_s[ym])
                else:
                    ym = mp & (np.abs(y_s) >= ay0) & (np.abs(y_s) < ay1)
                    sgn = 1.0 if yc >= 0 else -1.0
                    v1v, v1e, n2 = wmean_err(c1_s[ym] * np.sign(y_s[ym]) * sgn, w_s[ym])
                    v2v, v2e, _ = wmean_err(c2_s[ym], w_s[ym])
                if v2v is not None and n2 >= 45 and (v2e or 0.0) < 0.062:
                    rows.append([yc, v1v, v1e or 0.0, v2v, v2e or 0.0])
            by_pt[ptok] = rows
        for ylo, yhi, ymk, *_ in Y_SLICES:
            my = (np.abs(y_s) < 0.10) if ylo == 0.0 else ((np.abs(y_s) >= ylo - 0.01) & (np.abs(y_s) < yhi + 0.01))
            rows = []
            for b in range(len(pt_bins) - 1):
                pc = 0.5 * (pt_bins[b] + pt_bins[b + 1])
                pm = my & (pt_s >= pt_bins[b]) & (pt_s < pt_bins[b + 1])
                v1v, v1e, n2 = wmean_err(c1_s[pm] * np.sign(y_s[pm]), w_s[pm])
                v2v, v2e, _ = wmean_err(c2_s[pm], w_s[pm])
                if v2v is not None and n2 >= 45 and (v2e or 0.0) < 0.062:
                    rows.append([pc, v1v, v1e or 0.0, v2v, v2e or 0.0])
            by_y[ymk] = rows
        out[sk] = {"by_pt_vs_y": by_pt, "by_y_vs_pt": by_y}
    return out


def save_both(fig, name: str):
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = ASSETS_DIR / name
    fig.savefig(p1, dpi=220)
    if BRAIN_DIR.exists():
        shutil.copy2(p1, BRAIN_DIR / name)
    print(f"Saved {p1} and copied to artifact dir")
    plt.close(fig)


def score_triple_diff(all_m: dict) -> dict:
    scores = {}
    for mtag, mlbl, *_ in MODELS:
        s_th_all, n_th_all, s_th_dt, n_th_dt, s_full, n_full = 0.0, 0, 0.0, 0, 0.0, 0
        for sk, _, _, sp_fn, _ in SPECIES:
            pt_max = PT_THERM[sk]
            for obs_idx, fn_tag in ((1, "v1"), (3, "v2")):
                h8 = parse_hep_yaml(HEP_EPJA / f"figure_8_{fn_tag}_ycm_{sp_fn}.yaml")
                for _, _, ptok, *_ in PT_SLICES:
                    rows = np.array(all_m[mtag][sk]["by_pt_vs_y"].get(ptok, []))
                    if len(rows) < 3:
                        continue
                    p_mid = 0.5 * sum(float(z) for z in ptok.split("-"))
                    for ent in h8:
                        if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == ptok and len(ent["points"]) > 0:
                            for x_e, y_e, e_e in ent["points"]:
                                if x_e < rows[0, 0] or x_e > rows[-1, 0]:
                                    continue
                                ym_i = float(np.interp(x_e, rows[:, 0], rows[:, obs_idx]))
                                em_i = float(np.interp(x_e, rows[:, 0], rows[:, obs_idx + 1]))
                                sig2 = max(e_e ** 2 + em_i ** 2 + 0.008 ** 2, 1e-6)
                                c2 = ((ym_i - y_e) ** 2) / sig2
                                s_full += c2; n_full += 1
                                if abs(x_e) <= Y_THERM and p_mid <= pt_max:
                                    s_th_all += c2; n_th_all += 1
                                    if sk in ("d", "t"):
                                        s_th_dt += c2; n_th_dt += 1
        scores[mtag] = {
            "label": mlbl,
            "chi2_ndf_thermal_pdt": round(s_th_all / max(1, n_th_all), 3),
            "n_pts_thermal_pdt": n_th_all,
            "chi2_ndf_thermal_dt": round(s_th_dt / max(1, n_th_dt), 3),
            "n_pts_thermal_dt": n_th_dt,
            "chi2_ndf_full_pdt": round(s_full / max(1, n_full), 3),
            "n_pts_full_pdt": n_full,
        }
    return scores


def plot_vs_ycm(all_m: dict):
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.6, "axes.labelsize": 9.6,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(16.2, 8.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.056, right=0.988, top=0.842, bottom=0.075, wspace=0.075, hspace=0.17)
    fig.suptitle(
        r"HADES Au+Au ($1.23\;A$GeV, 20–30%): Triple-Differential $v_1(y_{\rm cm};\,p_T)$ & $v_2(y_{\rm cm};\,p_T)$ "
        r"vs. $100^3$ 6D-Wigner 5D Bayesian EoS (500 Events, EPJ A 59, 80 Fig. 8)",
        fontsize=11.4, fontweight="bold", y=0.976
    )

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.4, ms=5.3, lw=1.9, label=lbl)
               for _, _, _, lbl, c, mk in PT_SLICES]
    handles.append(Patch(facecolor="#dcfce7", edgecolor="#86efac", alpha=0.8, label=r"Thermal $|y_0|<0.50$ ($|y_{\rm cm}|<0.37$)"))
    for _, mlbl, ls, lw, _, _ in MODELS[:4]:
        handles.append(Line2D([0], [0], color="#1e293b", ls=ls, lw=lw, label=mlbl))
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.51, 0.936), fontsize=7.9, frameon=True)

    for ic, (sk, _, _, sp_fn, sp_title) in enumerate(SPECIES):
        axes[0, ic].set_title(f"{sp_title}  ($u_{{t0}}<1 \\Rightarrow p_T<{PT_THERM[sk]:.2f}$ GeV/$c$)", fontweight="bold")
        h_v1 = parse_hep_yaml(HEP_EPJA / f"figure_8_v1_ycm_{sp_fn}.yaml")
        h_v2 = parse_hep_yaml(HEP_EPJA / f"figure_8_v2_ycm_{sp_fn}.yaml")
        for r in (0, 1):
            axes[r, ic].axvspan(-Y_THERM, Y_THERM, color="#f0fdf4", zorder=0)
            for sgn in (-1.0, 1.0):
                axes[r, ic].axvline(sgn * Y_THERM, color="#86efac", lw=1.0, ls="--", zorder=1)
            axes[r, ic].axhline(0.0, color="#94a3b8", lw=0.8, ls="--", zorder=1)
            axes[r, ic].grid(alpha=0.24)

        for _, _, ptok, _, col, mk in PT_SLICES:
            for ent in h_v1:
                if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == ptok and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])
                    axes[0, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                         mew=1.35, ms=5.0, elinewidth=1.05, capsize=1.9, zorder=7)
            for ent in h_v2:
                if ent["qualifiers"].get("$p_{t}$ [GeV/c]") == ptok and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])
                    axes[1, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white",
                                         mew=1.35, ms=5.0, elinewidth=1.05, capsize=1.9, zorder=7)
            for idx_m, (mtag, _, ls, lw, al, _) in enumerate(MODELS[:4]):
                rows = np.array(all_m[mtag][sk]["by_pt_vs_y"].get(ptok, []))
                if len(rows) >= 3:
                    axes[0, ic].plot(rows[:, 0], rows[:, 1], ls=ls, lw=lw, color=col, alpha=al, zorder=5 - idx_m)
                    axes[1, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw, color=col, alpha=al, zorder=5 - idx_m)
                    if idx_m == 0:
                        axes[0, ic].fill_between(rows[:, 0], rows[:, 1] - rows[:, 2], rows[:, 1] + rows[:, 2],
                                                 color=col, alpha=0.13, zorder=3)
                        axes[1, ic].fill_between(rows[:, 0], rows[:, 3] - rows[:, 4], rows[:, 3] + rows[:, 4],
                                                 color=col, alpha=0.13, zorder=3)
        axes[0, ic].set_xlim(-0.74, 0.74); axes[0, ic].set_ylim(-0.76, 0.76)
        axes[1, ic].set_xlim(-0.74, 0.74); axes[1, ic].set_ylim(-0.34, 0.34)
        axes[1, ic].set_xlabel(r"Center-of-Mass Rapidity $y_{\rm cm}$")

    axes[0, 0].set_ylabel(r"Triple-Differential $v_1(y_{\rm cm};\,p_T)$")
    axes[1, 0].set_ylabel(r"Triple-Differential $v_2(y_{\rm cm};\,p_T)$")
    save_both(fig, "hades_5d_20_30_triple_diff_ycm.png")


def plot_vs_pt(all_m: dict):
    fig, axes = plt.subplots(3, 3, figsize=(16.2, 11.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.058, right=0.988, top=0.865, bottom=0.058, wspace=0.075, hspace=0.21)
    fig.suptitle(
        r"HADES Au+Au ($1.23\;A$GeV, 20–30%): Triple-Differential $v_1(p_T;\,|y_{\rm cm}|)$, $v_2(p_T;\,|y_{\rm cm}|)$ "
        r"& Midrapidity 5D EoS Isolation (500 Events, EPJ A 59, 80 Fig. 9)",
        fontsize=11.3, fontweight="bold", y=0.977
    )

    handles = [Line2D([0], [0], color=c, marker=mk, mfc="white", mew=1.4, ms=5.2, lw=1.9, label=lbl)
               for _, _, _, _, lbl, c, mk in Y_SLICES]
    for _, mlbl, ls, lw, _, _ in MODELS[:4]:
        handles.append(Line2D([0], [0], color="#334155", ls=ls, lw=lw, label=mlbl))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.51, 0.938), fontsize=7.9, frameon=True)

    for ic, (sk, _, _, sp_fn, sp_title) in enumerate(SPECIES):
        axes[0, ic].set_title(sp_title, fontweight="bold")
        h_v1 = parse_hep_yaml(HEP_EPJA / f"figure_9_v1_pt_{sp_fn}.yaml")
        h_v2 = parse_hep_yaml(HEP_EPJA / f"figure_9_v2_pt_{sp_fn}.yaml")
        pt_th = PT_THERM[sk]
        for r in (0, 1, 2):
            if pt_th < 1.98:
                axes[r, ic].axvline(pt_th, color="#16a34a", lw=1.15, ls="--", alpha=0.8, zorder=1)
                if r == 2:
                    axes[r, ic].text(pt_th - 0.03, 0.015, r"$u_{t0}\!=\!1$", color="#15803d",
                                     fontsize=8.0, ha="right", va="top", fontweight="bold")
            axes[r, ic].axhline(0.0, color="#94a3b8", lw=0.8, ls="--", zorder=1)
            axes[r, ic].grid(alpha=0.24)

        for _, _, ymk, hkey, _, col, mk in Y_SLICES[1:]:
            for ent in h_v1:
                if ent["qualifiers"].get("$y_{cm}$") == hkey and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])[::2]
                    axes[0, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.35, ms=4.8, zorder=7)
            for idx_m, (mtag, _, ls, lw, al, _) in enumerate(MODELS[:4]):
                rows = np.array(all_m[mtag][sk]["by_y_vs_pt"].get(ymk, []))
                if len(rows) >= 2:
                    axes[0, ic].plot(rows[:, 0], rows[:, 1], ls=ls, lw=lw, color=col, alpha=al, zorder=5 - idx_m)
                    if idx_m == 0:
                        axes[0, ic].fill_between(rows[:, 0], rows[:, 1] - rows[:, 2], rows[:, 1] + rows[:, 2], color=col, alpha=0.12)

        for _, _, ymk, hkey, _, col, mk in Y_SLICES:
            for ent in h_v2:
                if ent["qualifiers"].get("$y_{cm}$") == hkey and len(ent["points"]) > 0:
                    pts = np.array(ent["points"])[::2]
                    axes[1, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt=mk, color=col, mfc="white", mew=1.35, ms=4.8, zorder=7)
            for idx_m, (mtag, _, ls, lw, al, _) in enumerate(MODELS[:4]):
                rows = np.array(all_m[mtag][sk]["by_y_vs_pt"].get(ymk, []))
                if len(rows) >= 2:
                    axes[1, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw, color=col, alpha=al, zorder=5 - idx_m)
                    if idx_m == 0:
                        axes[1, ic].fill_between(rows[:, 0], rows[:, 3] - rows[:, 4], rows[:, 3] + rows[:, 4], color=col, alpha=0.12)

        for ent in h_v2:
            if ent["qualifiers"].get("$y_{cm}$") == "-0.05 - 0.05" and len(ent["points"]) > 0:
                pts = np.array(ent["points"])[::2]
                axes[2, ic].errorbar(pts[:, 0], pts[:, 1], yerr=pts[:, 2], fmt="o", color="#0f172a", mfc="white",
                                     mew=1.5, ms=5.3, zorder=8, label=r"HADES $|y_{\rm cm}|<0.05$")
        for idx_m, (mtag, mlbl, ls, lw, _, mcol) in enumerate(MODELS):
            rows = np.array(all_m[mtag][sk]["by_y_vs_pt"].get("|y|<0.10", []))
            if len(rows) >= 2:
                axes[2, ic].plot(rows[:, 0], rows[:, 3], ls=ls, lw=lw + 0.15, color=mcol, label=mlbl, zorder=6 - idx_m)
                if idx_m in (0, 1):
                    axes[2, ic].fill_between(rows[:, 0], rows[:, 3] - rows[:, 4], rows[:, 3] + rows[:, 4], color=mcol, alpha=0.13)
        if ic == 2:
            axes[2, ic].legend(loc="lower left", fontsize=7.5, frameon=True)

        axes[0, ic].set_xlim(0.20, 1.98); axes[0, ic].set_ylim(-0.04, 0.74)
        axes[1, ic].set_xlim(0.20, 1.98); axes[1, ic].set_ylim(-0.32, 0.22)
        axes[2, ic].set_xlim(0.20, 1.98); axes[2, ic].set_ylim(-0.32, 0.04)
        axes[2, ic].set_xlabel(r"Transverse Momentum $p_T$ [GeV/$c$]")

    axes[0, 0].set_ylabel(r"Triple-Diff. $v_1(p_T;\,|y_{\rm cm}|)\cdot\mathrm{sgn}(y)$")
    axes[1, 0].set_ylabel(r"Triple-Diff. $v_2(p_T;\,|y_{\rm cm}|)$")
    axes[2, 0].set_ylabel(r"Midrapidity $v_2(p_T;\,|y_{\rm cm}|<0.10)$")
    save_both(fig, "hades_5d_20_30_triple_diff_pt.png")


if __name__ == "__main__":
    all_m = {mtag: load_20_30_triple(mtag) for mtag, *_ in MODELS}
    scores = score_triple_diff(all_m)
    out_j = DATA_DIR / "triple_diff_20_30_summary.json"
    json.dump(scores, open(out_j, "w"), indent=2)
    print("Triple-differential 20-30% reduced chi2 summary:")
    for k, v in scores.items():
        print(f"  {k:32s}: thermal(p+d+t)={v['chi2_ndf_thermal_pdt']:.2f} ({v['n_pts_thermal_pdt']} pts) | "
              f"thermal(d+t)={v['chi2_ndf_thermal_dt']:.2f} ({v['n_pts_thermal_dt']} pts) | "
              f"full(p+d+t)={v['chi2_ndf_full_pdt']:.2f} ({v['n_pts_full_pdt']} pts)")
    plot_vs_ycm(all_m)
    plot_vs_pt(all_m)
