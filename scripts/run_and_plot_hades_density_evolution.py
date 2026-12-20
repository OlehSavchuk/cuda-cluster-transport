#!/usr/bin/env python3
"""
Extract and Plot Space-Time Baryon Density Evolution n_B(t) / n_0 in HADES Au+Au 1.23 AGeV
on the 100^3 (dx = 0.50 fm) 12-Point 6D-Wigner HCGF Grid:
  - Peak rest-frame density n_{B,max}(t)/n_0, central core <n_B(t)>_{r<2 fm}/n_0,
    coordinate-frame J^0_{B,max}(t)/n_0, and baryon-weighted <n_B(t)>_B/n_0 across
    all 4 HADES centralities (0-10%, 10-20%, 20-30%, 30-40%).
  - EoS stiffness sensitivity in 0-10% central collisions: Soft SM (K0=215),
    5D Best (K0=248.5, m*=0.709), No-Protons (K0=241.8, m*=0.660), Stiff HM (K0=380).
  - Space-time compression distribution (fraction of baryon-time spent at n_B / n_0)
    and reaction-plane (x, z) density + Eckart flow snapshot at peak compression.
"""
from __future__ import annotations

import json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hades_dens")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_transport_io as ctio
from hades_eos_utils import RHO0, cmd_from_mstar_ratio, save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_hades_5d_ksym_500ev_design import (
    BIN_FP32, BOX_FM, CENTRALITIES_500, DT_FM, ELAB_AMEV, GRID_N, KSYM_DIR, N_FR, SUBSTEPS, WIGNER_SAMPLES, esym_is_stable,
)

OUT_JSON = KSYM_DIR / "hades_density_vs_time_summary.json"
NEV_DIAG = 75
STEPS_DIAG = 200          # t_max = 40.0 fm/c covers full compression + expansion (n_B < 0.08 n_0 by 40 fm/c)
DUMP_EVERY = 3            # dt_dump = 0.60 fm/c -> 67 time snapshots


def run_hcgf_density_trace(tag: str, b_fm: float, eos_flag: str, extra_eos_args: list[str], keep_peak_slice: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"hcgf_{tag}_", dir="/tmp") as tmpd:
        tdir = Path(tmpd) / "tmunu"
        cmd = [
            str(BIN_FP32), "--mode", "qmd", "--fo-surface", "cooper-frye", "--cf-mode", "signed",
            "--A-nuc", "197", "--Z-nuc", "79", "--qmd-sigma", "0.85",
            "--wigner-hcgf", "on", "--wigner-samples", str(WIGNER_SAMPLES),
            "--elab-amev", f"{ELAB_AMEV:.1f}", "--impact-b", f"{b_fm:.4f}",
            "--nevents", str(NEV_DIAG), "--box", f"{BOX_FM:.1f}", "--grid", str(GRID_N),
            "--steps", str(STEPS_DIAG), "--dt", f"{DT_FM:.2f}", "--substeps", str(SUBSTEPS),
            "--eos", eos_flag, *extra_eos_args,
            "--in-medium-ec", "on", "--in-medium-xs", "on", "--inel-model", "huber-aichelin",
            "--pauli", "on", "--antisym", "on", "--lorentz-qmd", "on", "--coulomb", "on",
            "--cluster-mode", "none",
            "--dump-tmunu-dir", str(tdir), "--dump-tmunu-every", str(DUMP_EVERY),
            "--seed", "20301100",
        ]
        t0 = time.time()
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        bins = sorted(tdir.glob("tmunu_grid_*.bin"))

        ts, nb_max_l, nb_p999_l, nb_r15_l, nb_r25_l, jb0_max_l, nb_bw_l, eps_max_l = ([] for _ in range(8))
        hist_edges = np.linspace(0.0, 3.4, 69)
        bw_hist_comp = np.zeros(len(hist_edges) - 1, dtype=np.float64)
        peak_val = -1.0
        peak_slice = None

        for bf in bins:
            g = ctio.load_tmunu(str(bf), backend="numpy")
            t_fm = float(g["t_fm"])
            nb = g["nB_E"].astype(np.float64) / RHO0      # Invariant rest-frame n_B / n_0
            jb0 = g["JB0"].astype(np.float64) / RHO0      # CM coordinate-frame J^0_B / n_0
            eps = g["eps_E"].astype(np.float64)           # Rest-frame energy density [GeV/fm^3]
            xs, ys, zs = g["x"], g["y"], g["z"]
            zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
            r2 = xx * xx + yy * yy + zz * zz

            m15 = r2 <= (1.5 ** 2)
            m25 = r2 <= (2.5 ** 2)
            act = nb[nb > 0.05]
            p999 = float(np.percentile(act, 99.9)) if len(act) >= 20 else float(nb.max())
            c15 = float(nb[m15].mean())
            c25 = float(nb[m25].mean())
            nmax = float(nb.max())
            jmax = float(jb0.max())
            w_b = np.maximum(jb0, 0.0)
            w_sum = max(float(w_b.sum()), 1e-12)
            nb_bw = float(np.sum(w_b * nb) / w_sum)

            if 8.0 <= t_fm <= 22.0:
                h_t, _ = np.histogram(nb.ravel(), bins=hist_edges, weights=w_b.ravel())
                bw_hist_comp += h_t

            if keep_peak_slice and c15 > peak_val:
                peak_val = c15
                iy0 = len(ys) // 2
                nb_xz = 0.5 * (nb[:, iy0 - 1, :] + nb[:, iy0, :])
                vx_xz = 0.5 * (g["vx_E"][:, iy0 - 1, :] + g["vx_E"][:, iy0, :]).astype(np.float64)
                vz_xz = 0.5 * (g["vz_E"][:, iy0 - 1, :] + g["vz_E"][:, iy0, :]).astype(np.float64)
                peak_slice = {
                    "t_fm": t_fm, "x": xs.tolist(), "z": zs.tolist(),
                    "nb_xz": nb_xz.tolist(), "vx_xz": vx_xz.tolist(), "vz_xz": vz_xz.tolist(),
                }

            ts.append(t_fm); nb_max_l.append(nmax); nb_p999_l.append(p999)
            nb_r15_l.append(c15); nb_r25_l.append(c25); jb0_max_l.append(jmax)
            nb_bw_l.append(nb_bw); eps_max_l.append(float(eps[m15].mean()))

        print(f"  [{tag:18s}] b={b_fm:4.2f} fm in {time.time()-t0:4.1f}s | "
              f"max(n_B/n0)={max(nb_max_l):.2f} | max(<n_B>_{{r<1.5fm}}/n0)={max(nb_r15_l):.2f} | "
              f"max(J^0_B/n0)={max(jb0_max_l):.2f}", flush=True)
        return {
            "b_fm": b_fm, "t_fm": ts, "nb_max": nb_max_l, "nb_p999": nb_p999_l,
            "nb_r15": nb_r15_l, "nb_r25": nb_r25_l, "jb0_max": jb0_max_l,
            "nb_baryon_weighted": nb_bw_l, "eps_r15_gev_fm3": eps_max_l,
            "hist_edges": hist_edges.tolist(),
            "bw_hist_8_22fm": (bw_hist_comp / max(float(bw_hist_comp.sum()), 1e-12)).tolist(),
            "peak_slice": peak_slice,
        }


def eos_cli_args(k0: float, q0: float, ms: float, Lv: float, ksym: float) -> list[str]:
    cmd_gev = cmd_from_mstar_ratio(ms)
    _, esym0, c_iso = esym_is_stable(Lv, ksym, cmd_gev)
    return [
        "--k0-mev", f"{k0:.2f}", "--q0-mev", f"{q0:.2f}",
        "--cmd-mev", f"{cmd_gev*1e3:.3f}", "--esym-mev", f"{esym0:.3f}",
        "--lsym-mev", f"{Lv:.2f}", "--ksym-mev", f"{ksym:.2f}", "--md-iso-mev", f"{c_iso:.3f}",
    ]


def plot_density_evolution(data: dict):
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.4, "axes.labelsize": 9.6,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.885, bottom=0.075, wspace=0.20, hspace=0.27)
    fig.suptitle(
        r"HADES Au+Au ($1.23\;A$GeV, $\sqrt{s_{NN}}=2.42$ GeV): Space-Time Baryon Density Evolution $n_B(t)/n_0$ "
        r"($100^3$ 6D-Wigner HCGF, $\Delta x = 0.50$ fm)"
        "\n"
        r"Distinguishing Invariant Rest-Frame Density $n_B = \sqrt{J_B^\mu J_{B,\mu}}$ (Thermodynamic EoS Input) "
        r"from Lorentz-Boosted CM Density $J_B^0 = \gamma\,n_B$",
        fontsize=11.0, fontweight="bold", y=0.972,
    )

    cent_specs = [
        ("cent_c00_10", "0–10% ($b=3.3$ fm)",  "#dc2626"),
        ("cent_c10_20", "10–20% ($b=5.8$ fm)", "#d97706"),
        ("cent_c20_30", "20–30% ($b=7.3$ fm)", "#2563eb"),
        ("cent_c30_40", "30–40% ($b=8.6$ fm)", "#059669"),
    ]

    # (a) Centrality dependence of n_B(t) / n_0
    ax = axes[0, 0]
    for idx, (ckey, clbl, col) in enumerate(cent_specs):
        d = data[ckey]
        t = np.array(d["t_fm"])
        c25 = np.array(d["nb_r25"]); c15 = np.array(d["nb_r15"]); p999 = np.array(d["nb_p999"])
        ax.plot(t, c25, color=col, ls="-", lw=2.35,
                label=rf"{clbl}: fireball $\langle n_B\rangle_{{r<2.5}}$ (${c25.max():.2f}\,n_0$) | core $r\!<\!1.5$ (${c15.max():.2f}\,n_0$)")
        ax.plot(t, c15, color=col, ls="--", lw=1.45, alpha=0.88)
        ax.fill_between(t, c25, c15, color=col, alpha=0.14)
    d0 = data["cent_c00_10"]
    ax.plot(d0["t_fm"], d0["nb_p999"], color="#991b1b", ls="-.", lw=1.5,
            label=rf"0–10% 99.9th-pct local peak $n_{{B,99.9\%}}$ (${max(d0['nb_p999']):.2f}\,n_0$)")
    ax.plot(d0["t_fm"], d0["jb0_max"], color="#450a0a", ls=":", lw=1.5,
            label=rf"0–10% CM frame $J^0_{{B,\max}}=\gamma n_B$ (${max(d0['jb0_max']):.2f}\,n_0$)")
    for yv in (1.0, 2.0, 3.0):
        ax.axhline(yv, color="#64748b", lw=0.85, ls=":")
    ax.set_title(r"(a) Rest-Frame Baryon Density vs. Time Across HADES Centralities", fontweight="bold")
    ax.set_xlabel(r"Collision Time $t$ [fm/$c$]"); ax.set_ylabel(r"Reduced Baryon Density $n_B / n_0$")
    ax.set_xlim(0.0, 40.0); ax.set_ylim(0.0, 5.55); ax.legend(fontsize=7.3, loc="upper right"); ax.grid(alpha=0.25)

    # (b) EoS Stiffness Sensitivity in 0-10% Central Collisions
    ax = axes[0, 1]
    eos_specs = [
        ("eos_sm_c00_10",      "Soft SM ($K_0=215$ MeV)",                  "#2563eb", ":"),
        ("cent_c00_10",        "Full 5D Best ($K_0=248.5, m^*=0.709$)",    "#dc2626", "-"),
        ("eos_dt_c00_10",      "No-Protons 5D ($K_0=242, m^*=0.660$)",     "#7c3aed", "--"),
        ("eos_hm_c00_10",      "Stiff HM ($K_0=380$ MeV)",                 "#d97706", "-."),
    ]
    for ekey, elbl, col, ls in eos_specs:
        d = data[ekey]
        t = np.array(d["t_fm"]); c15 = np.array(d["nb_r15"]); c25 = np.array(d["nb_r25"]); bw = np.array(d["nb_baryon_weighted"])
        ax.plot(t, c15, color=col, ls=ls, lw=2.3,
                label=rf"{elbl}: $r\!<\!1.5$ ${c15.max():.2f}\,n_0$ ($r\!<\!2.5$: ${c25.max():.2f}\,n_0$)")
        ax.plot(t, bw, color=col, ls=ls, lw=1.35, alpha=0.70)
    ax.text(22.2, 1.48, r"Upper curves: inner core $\langle n_B\rangle_{r<1.5\,{\rm fm}}/n_0$" "\n"
                        r"Lower curves: whole-system $\langle n_B\rangle_B/n_0$",
            fontsize=8.0, color="#334155", bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1"))
    for yv in (1.0, 2.0, 3.0):
        ax.axhline(yv, color="#64748b", lw=0.85, ls=":")
    ax.set_title(r"(b) EoS Sensitivity of Peak Compression (0–10% Central Au+Au)", fontweight="bold")
    ax.set_xlabel(r"Collision Time $t$ [fm/$c$]"); ax.set_ylabel(r"Reduced Rest-Frame Density $n_B / n_0$")
    ax.set_xlim(0.0, 40.0); ax.set_ylim(0.0, 4.70); ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)

    # (c) Space-time baryon compression distribution (8 <= t <= 22 fm/c)
    ax = axes[1, 0]
    for ckey, clbl, col in cent_specs:
        d = data[ckey]
        edges = np.array(d["hist_edges"]); xc = 0.5 * (edges[:-1] + edges[1:]); dx = edges[1] - edges[0]
        p = np.array(d["bw_hist_8_22fm"])
        f15 = 100.0 * float(p[xc >= 1.5].sum())
        f20 = 100.0 * float(p[xc >= 2.0].sum())
        f25 = 100.0 * float(p[xc >= 2.5].sum())
        ax.plot(xc, p / dx, color=col, lw=2.25,
                label=rf"{clbl.split()[0]}: $>1.5n_0$: {f15:.1f}% | $>2n_0$: {f20:.1f}% | $>2.5n_0$: {f25:.1f}%")
        ax.fill_between(xc, 0.0, p / dx, color=col, alpha=0.10)
    for xv in (1.0, 1.5, 2.0, 2.5, 3.0):
        ax.axvline(xv, color="#94a3b8", lw=0.9, ls="--")
    ax.set_title(r"(c) Probed Density Distribution $dP_B/d(n_B/n_0)$ ($8 \leq t \leq 22$ fm/$c$)", fontweight="bold")
    ax.set_xlabel(r"Probed Invariant Rest-Frame Density $n_B / n_0$"); ax.set_ylabel(r"Baryon-Time Probability Density")
    ax.set_xlim(0.05, 3.38); ax.set_ylim(0.0, None); ax.legend(fontsize=7.6, loc="upper right"); ax.grid(alpha=0.25)

    # (d) Reaction-plane (x, z) snapshot at peak compression in 20-30% Au+Au
    ax = axes[1, 1]
    ps = data["cent_c20_30"]["peak_slice"]
    xs, zs = np.array(ps["x"]), np.array(ps["z"])
    nb_xz = np.array(ps["nb_xz"])   # [iz, ix]
    vx_xz = np.array(ps["vx_xz"]); vz_xz = np.array(ps["vz_xz"])
    im = ax.pcolormesh(zs, xs, nb_xz.T, cmap="inferno", vmin=0.0, vmax=max(2.7, float(nb_xz.max())), shading="auto")
    fig.colorbar(im, ax=ax, label=r"Rest-Frame Density $n_B(x, y=0, z)\;/\;n_0$")
    ax.contour(zs, xs, nb_xz.T, levels=[0.5, 1.0, 1.5, 2.0, 2.4], colors="white", linewidths=0.85, alpha=0.8)
    st = 4
    ZZ, XX = np.meshgrid(zs[::st], xs[::st], indexing="ij")
    mask_q = nb_xz[::st, ::st] > 0.18
    ax.quiver(ZZ[mask_q], XX[mask_q], vz_xz[::st, ::st][mask_q], vx_xz[::st, ::st][mask_q],
              color="#38bdf8", scale=4.2, width=0.0042, alpha=0.90)
    ax.set_title(rf"(d) 20–30% Reaction-Plane Snapshot at Peak Compression ($t = {ps['t_fm']:.1f}$ fm/$c$, max ${nb_xz.max():.2f}\,n_0$)",
                 fontweight="bold")
    ax.set_xlabel(r"Beam Axis $z$ [fm]"); ax.set_ylabel(r"Impact-Parameter Axis $x$ [fm]")
    ax.set_xlim(-14.0, 14.0); ax.set_ylim(-12.0, 12.0); ax.grid(alpha=0.20)

    save_fig(fig, "hades_5d_density_evolution_vs_time.png", [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print("Saved hades_5d_density_evolution_vs_time.png")


def main():
    if OUT_JSON.exists():
        plot_density_evolution(json.load(open(OUT_JSON)))
        return
    ksum = json.load(open(KSYM_DIR / "ksym5d_bayesian_summary.json"))["chieft_plus_hades_post"]["stats"]
    nsum = json.load(open(KSYM_DIR / "ksym5d_noprotons_summary.json"))["chieft_plus_hades_no_protons"]["stats"]
    args_pdt = eos_cli_args(ksum["K0_mev"]["median"], ksum["Q0_mev"]["median"], ksum["mstar_ratio"]["median"],
                            ksum["L_mev"]["median"], ksum["Ksym_mev"]["median"])
    args_dt = eos_cli_args(nsum["K0_mev"]["median"], nsum["Q0_mev"]["median"], nsum["mstar_ratio"]["median"],
                           nsum["L_mev"]["median"], nsum["Ksym_mev"]["median"])

    b_cent = {c_tag: math.sqrt(0.5 * (b_lo * b_lo + b_hi * b_hi)) for c_tag, _, b_lo, b_hi, *_ in CENTRALITIES_500}
    data = {}
    for c_tag, b_v in b_cent.items():
        data[f"cent_{c_tag}"] = run_hcgf_density_trace(f"pdt_{c_tag}", b_v, "chieft", args_pdt, keep_peak_slice=(c_tag == "c20_30"))
    b0 = b_cent["c00_10"]
    data["eos_dt_c00_10"] = run_hcgf_density_trace("dt_c00_10", b0, "chieft", args_dt)
    data["eos_sm_c00_10"] = run_hcgf_density_trace("sm_c00_10", b0, "sm", [])
    data["eos_hm_c00_10"] = run_hcgf_density_trace("hm_c00_10", b0, "hm", [])

    json.dump(data, open(OUT_JSON, "w"))
    plot_density_evolution(data)


if __name__ == "__main__":
    main()
