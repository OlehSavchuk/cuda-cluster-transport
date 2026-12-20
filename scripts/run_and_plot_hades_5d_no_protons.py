#!/usr/bin/env python3
"""
5D Pure-EOS (K_0, Q_0, m*_0/m_N, L, K_sym) Nucleon-Weighted Bayesian Inference & Corner Plot
IGNORING PROTONS (Conditioned Exclusively on Composite Clusters: Deuterons d and Tritons t)
from the 18 500-Event/Centrality 100^3 Wigner GPU QMD + 4D Cooper-Frye Runs.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_noprotons")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from hades_eos_utils import cmd_from_mstar_ratio, e_kmp_snm, esym_kmp_mev, save_fig
from hades_thermal_ut0_utils import SPECIES_INFO, U_PROJ
from hades_yield_weight_utils import YW_DIR, BatchedGPSet, load_fig9_midrap_v2_hep
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR, SP_STYLE
from run_hades_5d_ksym_500ev_design import KSYM_DIR
from run_hades_5d_ksym_mcmc import (
    CHIEFT_PRIOR_MU, CHIEFT_PRIOR_SD, PARAM_NAMES,
    UniversalKriging5DEos, assemble_18_wigner100_5d_runs,
    eval_esym_batch,
)
from run_hades_ext_skyrme_mcmc import eval_ext_eos_batch

BOUNDS_DT_EOS = np.array([
    [180.0, 385.0],   # K_0 [MeV]
    [-540.0, 260.0],  # Q_0 [MeV]
    [0.55,   0.89],   # m*_0 / m_N (widened to 0.55 to resolve full clusters-only effective-mass peak!)
    [38.0,   96.0],   # L [MeV]
    [-235.0,  55.0],  # K_sym [MeV]
])


def build_wide_surrogates():
    ms_g = np.linspace(0.54, 0.90, 22)
    u_g = np.linspace(0.40, 3.10, 55)
    E_tab = np.zeros((len(ms_g), len(u_g)))
    D_tab = np.zeros((len(ms_g), 4))
    u_s = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ek_s = np.zeros((len(ms_g), len(u_s)))
    dk_s = np.zeros((len(ms_g), 3))
    h = 2.0e-3
    for i, ms in enumerate(ms_g):
        cmd = cmd_from_mstar_ratio(float(ms))
        for j, u in enumerate(u_g):
            E_tab[i, j] = e_kmp_snm(float(u), cmd)
        em2, em1, e0, ep1, ep2 = [e_kmp_snm(1.0 + k * h, cmd) for k in (-2, -1, 0, 1, 2)]
        D_tab[i] = [e0, (-ep2 + 8 * ep1 - 8 * em1 + em2) / (12 * h),
                    (-ep2 + 16 * ep1 - 30 * e0 + 16 * em1 - em2) / (12 * h * h),
                    (ep2 - 2 * ep1 + 2 * em1 - em2) / (2 * h ** 3)]
        for j, u in enumerate(u_s):
            ek_s[i, j] = esym_kmp_mev(float(u), cmd, 0.0)
        s0, sp, sm = esym_kmp_mev(1.0, cmd, 0.0), esym_kmp_mev(1.0 + h, cmd, 0.0), esym_kmp_mev(1.0 - h, cmd, 0.0)
        dk_s[i] = [s0, 3.0 * (sp - sm) / (2.0 * h), 9.0 * (sp - 2.0 * s0 + sm) / (h * h)]
    return ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s


def run_mcmc_bounds(log_prob_fn, bounds: np.ndarray, n_walkers: int = 96, n_steps: int = 2600, burn: int = 900, seed: int = 202812):
    rng = np.random.default_rng(seed)
    ndim = len(bounds)
    pos = np.clip(CHIEFT_PRIOR_MU + rng.normal(0.0, 0.45, size=(n_walkers, ndim)) * CHIEFT_PRIOR_SD,
                  bounds[:, 0] + 1e-3, bounds[:, 1] - 1e-3)
    lp = log_prob_fn(pos)
    for _ in range(15):
        bad = lp < -1e8
        if not np.any(bad):
            break
        pos[bad] = bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * rng.uniform(0.15, 0.85, size=(int(np.sum(bad)), ndim))
        lp[bad] = log_prob_fn(pos[bad])
    best_th, best_lp = pos[int(np.argmax(lp))].copy(), float(np.max(lp))
    chain, half = [], n_walkers // 2
    ia, ib = np.arange(0, half), np.arange(half, n_walkers)
    for step in range(n_steps):
        for s_set, c_set in [(ia, ib), (ib, ia)]:
            z = ((rng.uniform(size=len(s_set)) + 1.0) ** 2) / 2.0
            comp = pos[rng.choice(c_set, size=len(s_set))]
            prop = comp + z[:, None] * (pos[s_set] - comp)
            lp_p = log_prob_fn(prop)
            acc = np.log(rng.uniform(size=len(s_set))) < ((ndim - 1) * np.log(z) + lp_p - lp[s_set])
            pos[s_set[acc]] = prop[acc]; lp[s_set[acc]] = lp_p[acc]
            cm = int(np.argmax(lp))
            if float(lp[cm]) > best_lp:
                best_lp, best_th = float(lp[cm]), pos[cm].copy()
        if step >= burn and (step % 2 == 0):
            chain.append(pos.copy())
    return np.concatenate(chain, axis=0), best_th, best_lp


def stat_dict(arr: np.ndarray) -> dict:
    return {
        nm: {
            "median": float(np.percentile(arr[:, i], 50)),
            "mean": float(np.mean(arr[:, i])),
            "err_lo": float(np.percentile(arr[:, i], 50) - np.percentile(arr[:, i], 16)),
            "err_hi": float(np.percentile(arr[:, i], 84) - np.percentile(arr[:, i], 50)),
            "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))],
        }
        for i, nm in enumerate(PARAM_NAMES)
    }


def main():
    ref, rows, all_targets = assemble_18_wigner100_5d_runs()
    dt_targets = [t for t in all_targets if t["sp"] != "p"]
    print(f"Filtered targets (NO PROTONS, d + t only): {len(dt_targets)} / {len(all_targets)} targets "
          f"(sum omega = {sum(t['omega'] for t in dt_targets):.2f})")

    X5 = np.array([r["theta5_eos"] for r in rows])
    Y_dt = np.full((len(rows), len(dt_targets)), np.nan)
    E_dt = np.full((len(rows), len(dt_targets)), np.nan)
    for i, r in enumerate(rows):
        for j, t in enumerate(dt_targets):
            cnode = r["cent"][t["ck"]][t["section"]][t["sp"]]
            mv, me = cnode[t["wtag"]] if t["obs"] == "pair" else (
                cnode[t["obs"]] if t["section"] == "th_int" else cnode[t["wtag"]][t["obs"]]
            )
            if mv is not None and me is not None:
                Y_dt[i, j], E_dt[i, j] = mv, me

    exp_y = np.array([t["exp"] for t in dt_targets])
    exp_v = np.array([t["err"] ** 2 + t["sys"] ** 2 for t in dt_targets])
    omega = np.array([t["omega"] for t in dt_targets])
    import run_hades_5d_ksym_mcmc as m5
    m5.BOUNDS_5D_EOS = BOUNDS_DT_EOS
    bset_dt = BatchedGPSet(
        [(j, UniversalKriging5DEos(X5, Y_dt[:, j], E_dt[:, j])) for j in range(len(dt_targets))
         if np.count_nonzero(np.isfinite(Y_dt[:, j])) >= 12],
        BOUNDS_DT_EOS, exp_y, exp_v, omega,
    )
    ms_g, u_g, E_tab, D_tab, u_s, ek_s, dk_s = build_wide_surrogates()

    def lp_dt(th: np.ndarray, use_data: bool, use_chieft_prior: bool) -> np.ndarray:
        inb = np.all((th >= BOUNDS_DT_EOS[:, 0]) & (th <= BOUNDS_DT_EOS[:, 1]), axis=1)
        out = np.full(len(th), -1.0e12)
        if not np.any(inb):
            return out
        tb = th[inb]
        _, _, st_snm = eval_ext_eos_batch(tb[:, 0], tb[:, 1], tb[:, 2], ms_g, u_g, E_tab, D_tab)
        _, st_sym = eval_esym_batch(tb[:, 2], tb[:, 3], tb[:, 4], ms_g, u_s, ek_s, dk_s)
        stab = st_snm & st_sym
        ok = np.where(inb)[0][stab]
        if len(ok) == 0:
            return out
        ts = tb[stab]
        ll = np.zeros(len(ts))
        if use_chieft_prior:
            ll -= 0.5 * np.sum(((ts - CHIEFT_PRIOR_MU[None, :]) / CHIEFT_PRIOR_SD[None, :]) ** 2, axis=1)
        if use_data:
            ll += bset_dt.log_like(ts)
        out[ok] = ll
        return out

    ch_prior, _, _ = run_mcmc_bounds(lambda t: lp_dt(t, False, True), BOUNDS_DT_EOS, n_steps=1800, burn=500, seed=202810)
    ch_pdt_post = np.load(KSYM_DIR / "mcmc5d_ksym_chieft_post.npy")
    ch_dt_flat, map_fl, _ = run_mcmc_bounds(lambda t: lp_dt(t, True, False), BOUNDS_DT_EOS, n_steps=2400, burn=800, seed=202811)
    ch_dt_post, map_po, lp_po = run_mcmc_bounds(lambda t: lp_dt(t, True, True), BOUNDS_DT_EOS, n_steps=2600, burn=900, seed=202812)

    np.save(KSYM_DIR / "mcmc5d_ksym_noprotons_flat.npy", ch_dt_flat)
    np.save(KSYM_DIR / "mcmc5d_ksym_noprotons_post.npy", ch_dt_post)

    st_fl = stat_dict(ch_dt_flat)
    st_po = stat_dict(ch_dt_post)
    st_pdt = stat_dict(ch_pdt_post)
    for tag, sd in [("flat_no_protons (d+t only)", st_fl),
                    ("chieft_plus_hades_no_protons (d+t only)", st_po),
                    ("reference_with_protons (p+d+t)", st_pdt)]:
        print(f"=== {tag} ===")
        for nm in PARAM_NAMES:
            s = sd[nm]
            print(f"  {nm:12s}: {s['median']:8.3f} (+{s['err_hi']:.3f} / -{s['err_lo']:.3f})")

    with open(KSYM_DIR / "ksym5d_noprotons_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_targets_dt": len(dt_targets),
            "flat_no_protons": {"stats": st_fl, "map": [float(x) for x in map_fl]},
            "chieft_plus_hades_no_protons": {"stats": st_po, "map": [float(x) for x in map_po], "max_lp": lp_po},
            "reference_with_protons": {"stats": st_pdt},
        }, f, indent=2)

    # --- Plot 5x5 Corner Posterior (No Protons: d + t only vs. p + d + t reference) ---
    labels = [r"$K_0$ [MeV]", r"$Q_0$ [MeV]", r"$m^*_0 / m_N$", r"$L$ [MeV]", r"$K_{\rm sym}$ [MeV]"]
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.1, "axes.labelsize": 9.0,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(5, 5, figsize=(13.9, 13.1))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.065, wspace=0.12, hspace=0.14)
    fig.suptitle(
        "5D Pure-EOS Nucleon-Weighted Bayesian Inference IGNORING PROTONS (Clusters $d + t$ Only, 500 Ev/Cent)\n"
        r"Comparing N$^3$LO $\chi$EFT Prior vs. HADES $(d+t)$ Likelihood vs. Joint $(d+t)$ Posterior & Full $(p+d+t)$ Reference",
        fontsize=11.3, fontweight="bold", y=0.972,
    )

    for i in range(5):
        lo_i, hi_i = BOUNDS_DT_EOS[i]
        for j in range(5):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            lo_j, hi_j = BOUNDS_DT_EOS[j]
            if i == j:
                bins = np.linspace(lo_i, hi_i, 34)
                ax.hist(ch_prior[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls="--", color="#d97706")
                ax.hist(ch_dt_flat[:, i], bins=bins, density=True, histtype="step", lw=1.6, ls=":", color="#2563eb")
                ax.hist(ch_pdt_post[:, i], bins=bins, density=True, histtype="step", lw=1.7, ls="-.", color="#059669")
                ax.hist(ch_dt_post[:, i], bins=bins, density=True, color="#7c3aed", alpha=0.34)
                ax.hist(ch_dt_post[:, i], bins=bins, density=True, histtype="step", lw=2.3, color="#6d28d9")
                s = st_po[PARAM_NAMES[i]]
                fmt = ".3f" if i == 2 else ".1f"
                ax.set_title(f"{labels[i].split('[')[0].strip()} = ${s['median']:{fmt}}^{{+{s['err_hi']:{fmt}}}}_{{-{s['err_lo']:{fmt}}}}$",
                             fontsize=8.8, fontweight="bold")
                ax.set_xlim(lo_i, hi_i); ax.set_yticks([])
            else:
                h2, xe, ye = np.histogram2d(ch_dt_post[:, j], ch_dt_post[:, i], bins=24,
                                            range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                xc, yc = 0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:])
                ax.contourf(xc, yc, h2.T, levels=5, cmap="Purples", alpha=0.82)
                hpdt, _, _ = np.histogram2d(ch_pdt_post[:, j], ch_pdt_post[:, i], bins=24,
                                            range=[[lo_j, hi_j], [lo_i, hi_i]], density=True)
                lv_68 = np.percentile(hpdt[hpdt > 0], 55) if np.any(hpdt > 0) else 0.0
                if lv_68 > 0.0:
                    ax.contour(xc, yc, hpdt.T, levels=[lv_68], colors=["#059669"], linewidths=1.35, linestyles=["-."])
                ax.plot([st_po[PARAM_NAMES[j]]["median"]], [st_po[PARAM_NAMES[i]]["median"]],
                        marker="*", ms=9.8, color="#fbbf24", mec="#111827", zorder=5)
                ax.plot([st_pdt[PARAM_NAMES[j]]["median"]], [st_pdt[PARAM_NAMES[i]]["median"]],
                        marker="o", ms=5.5, color="#10b981", mec="#064e3b", zorder=4)
                ax.set_xlim(lo_j, hi_j); ax.set_ylim(lo_i, hi_i)
            if i < 4:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(labels[j])
            if j > 0 or i == 0:
                if i > 0:
                    ax.set_yticklabels([])
            elif i > 0:
                ax.set_ylabel(labels[i])
            ax.grid(alpha=0.22)

    handles = [
        Line2D([0], [0], color="#d97706", ls="--", lw=1.7, label=r"N$^3$LO $\chi$EFT Prior + Stability"),
        Line2D([0], [0], color="#2563eb", ls=":",  lw=1.7, label="HADES Clusters ($d+t$, No $p$) Flat Likelihood"),
        Patch(facecolor="#7c3aed", edgecolor="#6d28d9", alpha=0.42, label=r"Joint $\chi$EFT + HADES ($d+t$ Only, No Protons)"),
        Line2D([0], [0], color="#059669", ls="-.", lw=1.7, marker="o", mfc="#10b981", ms=5.5, label=r"Full ($p+d+t$) Joint Posterior Reference"),
        Line2D([0], [0], color="#111827", marker="*", mfc="#fbbf24", ls="none", ms=10.0, label=r"Clusters-Only ($d+t$) Median"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.930), ncol=3, fontsize=8.4, frameon=True)
    save_fig(fig, "hades_5d_ksym_corner_no_protons.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_ksym_corner_no_protons.png")


if __name__ == "__main__":
    main()
