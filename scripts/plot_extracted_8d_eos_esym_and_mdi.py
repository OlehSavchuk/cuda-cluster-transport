#!/usr/bin/env python3
"""
Plot the Extracted 8D Bayesian Equation of State, Symmetry Energy, and Momentum-Dependent Mean-Field:
  (a) Cold Symmetric Nuclear Matter Energy per Nucleon E_SNM/A(n_B/n_0) [MeV] (68% & 95% CI)
  (b) Cold Symmetric Nuclear Matter Pressure P_SNM(n_B/n_0) [MeV/fm^3] vs. Danielewicz & N3LO chiEFT
  (c) Symmetry Energy E_sym(n_B/n_0) [MeV] vs. N3LO chiEFT, IAS (0.65 n_0), & ASY-EOS (2 n_0)
  (d) Pure Momentum-Dependent Potential Delta U_md(n_B, p) = U(n_B, p) - U(n_B, 0) vs. Linear GBD
  (e) Full Variational Single-Particle Mean-Field U_tot(n_B, p) across n_B/n_0 = 0.5, 1.0, 1.5, 2.0, 2.5 vs. Hama
  (f) Extracted Landau Effective Mass Ratio m*(n_B, p_F)/m_N & Lorentzian Scale Lambda(n_B) vs. Density
"""
from __future__ import annotations

import argparse, math, os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_extracted_8d_eos_mdi")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from fopi_8d_mdi_surrogate import EPS2_LAM, FOPI_8D_DIR, Fast8DEosSurrogate
from hades_eos_utils import HBARC, MN, RHO0, save_fig
from plot_hades_5d_ksym_study import ARTIFACT_DIR, ASSETS_DIR
from run_and_plot_fopi_8d_mdi_bayesian import eval_optical_potential_mev


def eval_mstar_curve(th_sub: np.ndarray, u_arr: np.ndarray, surr: Fast8DEosSurrogate) -> np.ndarray:
    """Evaluate relativistic Landau effective mass m*(u, p_F(u))/m_N along the Fermi surface for posterior samples."""
    cmd = surr.cmd_batch_gev(th_sub[:, 2], th_sub[:, 3])
    r = (np.arange(24) + 0.5) / 24.0; w_f = 3.0 * r * r / 24.0
    mu = -1.0 + 2.0 * (np.arange(16) + 0.5) / 16.0
    out = np.zeros((len(th_sub), len(u_arr)))
    dp = 1.5e-4
    for iu, uv in enumerate(u_arr):
        pF = HBARC * (1.5 * math.pi ** 2 * RHO0 * uv) ** (1.0 / 3.0)
        EF = math.sqrt(MN * MN + pF * pF)
        qf = pF * r; Eqf = np.sqrt(MN * MN + qf * qf)
        chi = np.maximum(0.25, 1.0 + th_sub[:, 5] * ((uv * uv + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
        psi = (1.0 + th_sub[:, 4]) / (1.0 + th_sub[:, 4] * uv)
        eta = 1.0 / ((th_sub[:, 3] * chi) ** 2)

        def u_dir(pt):
            Et = math.sqrt(MN * MN + pt * pt)
            q2 = np.maximum(0.0, pt * pt + qf[:, None] ** 2 - 2.0 * pt * qf[:, None] * mu[None, :] - (Et - Eqf[:, None]) ** 2)
            # shape: (N_samples, 24, 16)
            inv_d = 1.0 / (1.0 + eta[:, None, None] * q2[None, :, :])
            return cmd * uv * psi * np.sum(w_f[None, :] * np.mean(inv_d, axis=2), axis=1)

        dudp = (u_dir(pF + dp) - u_dir(pF - dp)) / (2.0 * dp)
        inv_ms = (1.0 / EF) + dudp / pF
        out[:, iu] = 1.0 / (MN * np.maximum(inv_ms, 0.25))
    return out


def plot_extracted_suite(src_dir: Path, out_name: str, title_tag: str):
    surr = Fast8DEosSurrogate()
    ch_f = np.load(src_dir / "mcmc8d_fopi_04_15_full.npy")
    ch_dt = np.load(src_dir / "mcmc8d_fopi_04_15_no_protons.npy")
    rng = np.random.default_rng(202612)
    sub_f = ch_f[rng.choice(len(ch_f), min(600, len(ch_f)), replace=False)]
    sub_dt = ch_dt[rng.choice(len(ch_dt), min(600, len(ch_dt)), replace=False)]

    e_f, p_f, _ = surr.eval_snm_batch(sub_f)
    e_dt, p_dt, _ = surr.eval_snm_batch(sub_dt)
    u_g = surr.u_grid
    i2 = int(np.argmin(np.abs(u_g - 2.0)))

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 9.6, "axes.labelsize": 9.2,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.6))
    fig.subplots_adjust(left=0.052, right=0.955, top=0.885, bottom=0.068, wspace=0.22, hspace=0.27)
    fig.suptitle(
        rf"Extracted 8D Nuclear Equation of State, Symmetry Energy & Momentum-Dependent Mean-Field ({title_tag})"
        "\n"
        rf"$K_0={np.median(sub_f[:,0]):.1f}^{{+{np.percentile(sub_f[:,0],84)-np.median(sub_f[:,0]):.1f}}}_{{-{np.median(sub_f[:,0])-np.percentile(sub_f[:,0],16):.1f}}}$ MeV, "
        rf"$Q_0={np.median(sub_f[:,1]):.0f}$ MeV, $P(2n_0)={np.median(p_f[:,i2]):.2f}$ MeV/fm$^3$, "
        rf"$m^*_0/m_N={np.median(sub_f[:,2]):.3f}$, $\Lambda_0={np.median(sub_f[:,3]):.3f}$ GeV, "
        rf"$\kappa_{{\rm md}}={np.median(sub_f[:,4]):.2f}$, $\beta_\Lambda={np.median(sub_f[:,5]):.2f}$, $L={np.median(sub_f[:,6]):.1f}$ MeV",
        fontsize=10.9, fontweight="bold", y=0.974,
    )

    # (a) Cold Symmetric Matter Energy per Nucleon E_SNM / A (n_B / n_0)
    ax = axes[0, 0]
    e_sm, _, _ = surr.eval_snm_batch(np.array([[215.0, -436.3, 0.7505, 0.560, 0.0, 0.0, 93.0, -18.0]]))
    e_hm, _, _ = surr.eval_snm_batch(np.array([[380.0, +254.3, 0.7505, 0.560, 0.0, 0.0, 93.0, -18.0]]))
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    ax.fill_between(u_g, np.percentile(e_f, 2.5, axis=0), np.percentile(e_f, 97.5, axis=0), color="#fca5a5", alpha=0.28, label="8D Full 95% CI")
    ax.fill_between(u_g, np.percentile(e_f, 16, axis=0), np.percentile(e_f, 84, axis=0), color="#dc2626", alpha=0.38, label="8D Full 68% CI")
    ax.plot(u_g, np.percentile(e_f, 50, axis=0), color="#991b1b", ls="-", lw=2.45, label="8D Full Median")
    ax.plot(u_g, np.percentile(e_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.05, label="8D Clusters-Only Median")
    ax.plot(u_g, e_sm[0], color="#0284c7", ls="-.", lw=1.55, alpha=0.85, label="Soft SM ($K_0=215$ MeV)")
    ax.plot(u_g, e_hm[0], color="#475569", ls=":", lw=1.65, alpha=0.85, label="Stiff HM ($K_0=380$ MeV)")
    ax.plot([1.0], [-16.0], marker="o", ms=5.8, color="#111827", zorder=6)
    ax.set_title(r"(a) Symmetric Matter Binding Energy $E_{\rm SNM}/A(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm SNM}/A - m_N$ [MeV]")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(-20.0, 95.0); ax.legend(fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    # (b) Cold Symmetric Matter Pressure P_SNM(n_B / n_0)
    ax = axes[0, 1]
    mu = (u_g >= 1.0) & (u_g <= 3.0)
    ax.fill_between([2.0, 2.5, 3.0], [9.0, 19.0, 32.0], [17.5, 33.0, 56.0], color="#94a3b8", alpha=0.28, label="Danielewicz Flow Constraint")
    ax.fill_between([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 1.3, 3.3, 6.2, 10.0], [0.0, 1.8, 4.9, 9.8, 16.8], color="#f59e0b", alpha=0.25, label=r"Drischler N$^3$LO $\chi$EFT")
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 2.5, axis=0), np.percentile(p_f[:, mu], 97.5, axis=0), color="#fca5a5", alpha=0.26, label="8D Full 95% CI")
    ax.fill_between(u_g[mu], np.percentile(p_f[:, mu], 16, axis=0), np.percentile(p_f[:, mu], 84, axis=0), color="#dc2626", alpha=0.38,
                    label=rf"8D Full 68% CI ($P(2n_0)={np.median(p_f[:,i2]):.1f}$)")
    ax.plot(u_g[mu], np.percentile(p_f[:, mu], 50, axis=0), color="#991b1b", ls="-", lw=2.45)
    ax.plot(u_g[mu], np.percentile(p_dt[:, mu], 50, axis=0), color="#7c3aed", ls="--", lw=2.05,
            label=rf"8D Clusters-Only ($P(2n_0)={np.median(p_dt[:,i2]):.1f}$)")
    ax.set_title(r"(b) Symmetric Matter Pressure $P_{\rm SNM}(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$P_{\rm SNM}$ [MeV / fm$^3$]")
    ax.set_xlim(1.0, 3.0); ax.set_ylim(0.0, 102.0); ax.legend(fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    # (c) Extracted Symmetry Energy E_sym(n_B / n_0)
    ax = axes[0, 2]
    u_fine = np.linspace(0.40, 3.00, 48)
    es_f, _ = surr.eval_esym_batch(sub_f, u_fine)
    es_dt, _ = surr.eval_esym_batch(sub_dt, u_fine)
    ax.fill_between([0.5, 0.75, 1.0, 1.25, 1.5], [19.5, 25.5, 30.2, 34.0, 37.0], [22.2, 28.8, 33.8, 39.2, 44.5],
                    color="#f59e0b", alpha=0.25, label=r"N$^3$LO $\chi$EFT $E_{\rm sym}$ Band")
    ax.fill_between(u_fine, np.percentile(es_f, 2.5, axis=0), np.percentile(es_f, 97.5, axis=0), color="#fca5a5", alpha=0.24, label="8D Full 95% CI")
    ax.fill_between(u_fine, np.percentile(es_f, 16, axis=0), np.percentile(es_f, 84, axis=0), color="#dc2626", alpha=0.36,
                    label=rf"8D Full 68% CI ($L={np.median(sub_f[:,6]):.1f}$ MeV)")
    ax.plot(u_fine, np.percentile(es_f, 50, axis=0), color="#991b1b", ls="-", lw=2.45)
    ax.plot(u_fine, np.percentile(es_dt, 50, axis=0), color="#7c3aed", ls="--", lw=2.05,
            label=rf"8D Clusters-Only ($L={np.median(sub_dt[:,6]):.1f}$ MeV)")
    ax.errorbar([0.65], [25.4], yerr=[1.1], fmt="s", ms=5.8, color="#0f766e", capsize=3.0, label=r"IAS Nuclear Masses ($0.65\,n_0$)")
    ax.errorbar([2.00], [51.0], yerr=[7.0], fmt="D", ms=6.2, color="#1e293b", capsize=3.5, label=r"ASY-EOS Flow ($2.0\,n_0$)")
    ax.set_title(r"(c) Extracted Symmetry Energy $E_{\rm sym}(n_B)$", fontweight="bold")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"$E_{\rm sym}(n_B)$ [MeV]")
    ax.set_xlim(0.40, 3.00); ax.set_ylim(12.0, 95.0); ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.25)

    # (d) Pure Momentum-Dependent Mean-Field Repulsion Delta U_md(u, p) = U(u, p) - U(u, 0)
    ax = axes[1, 0]
    p_g = np.linspace(0.001, 1.40, 36)
    sub_u = sub_f[:180]
    for uv, col_u, lbl_u in [(1.0, "#0284c7", r"$n_B = 1.0\,n_0$"), (2.0, "#ea580c", r"$n_B = 2.0\,n_0$"), (2.5, "#dc2626", r"$n_B = 2.5\,n_0$")]:
        utot = eval_optical_potential_mev(sub_u, uv, p_g, surr)
        du_md = utot - utot[:, 0:1]
        ax.fill_between(p_g, np.percentile(du_md, 16, axis=0), np.percentile(du_md, 84, axis=0), color=col_u, alpha=0.22)
        ax.plot(p_g, np.percentile(du_md, 50, axis=0), color=col_u, ls="-", lw=2.3, label=f"Extracted $\\Delta U_{{\\rm md}}$ ({lbl_u})")
    # Compare against linear-in-rho GBD (kappa=0, beta=0) at 2.5 n_0
    gbd_ref = np.array([[240.0, -394.7, 0.7505, 0.560, 0.0, 0.0, 59.8, -51.3]])
    u_gbd25 = eval_optical_potential_mev(gbd_ref, 2.5, p_g, surr)[0]
    ax.plot(p_g, u_gbd25 - u_gbd25[0], color="#334155", ls=":", lw=2.0, label=r"Linear GBD ($\kappa_{\rm md}=0$) at $2.5\,n_0$")
    ax.set_title(r"(d) Momentum-Dependent Part $\Delta U_{\rm md}(n_B, p) = U(p) - U(0)$", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"$\Delta U_{\rm md}(n_B, p)$ [MeV]")
    ax.set_xlim(0.0, 1.40); ax.set_ylim(0.0, 165.0); ax.legend(fontsize=7.6, loc="upper left"); ax.grid(alpha=0.25)

    # (e) Total Variational Single-Particle Mean-Field U_tot(n_B, p) across 5 Densities vs Hama Optical Data
    ax = axes[1, 1]
    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls=":")
    for uv, col_u in [(0.5, "#0d9488"), (1.0, "#0284c7"), (1.5, "#7c3aed"), (2.0, "#ea580c"), (2.5, "#dc2626")]:
        utot = eval_optical_potential_mev(sub_u, uv, p_g, surr)
        ax.fill_between(p_g, np.percentile(utot, 16, axis=0), np.percentile(utot, 84, axis=0), color=col_u, alpha=0.18)
        ax.plot(p_g, np.percentile(utot, 50, axis=0), color=col_u, ls="-", lw=2.15, label=rf"$U_{{\rm tot}}({uv:.1f}\,n_0,\;p)$")
    hama_p = np.array([0.18, 0.30, 0.42, 0.55, 0.68, 0.82, 0.98, 1.15, 1.30])
    hama_u = np.array([-52.0, -40.0, -25.0, -8.0, +7.0, +18.0, +25.0, +28.0, +29.0])
    ax.errorbar(hama_p, hama_u, yerr=7.5, fmt="o", ms=5.0, color="#111827", mfc="white", mew=1.35, capsize=2.0,
                label=r"Hama Dirac $p+A$ ($1.0\,n_0$)")
    ax.set_title(r"(e) Total Single-Particle Mean-Field $U_{\rm tot}(n_B, p)$", fontweight="bold")
    ax.set_xlabel(r"Nucleon Momentum $p$ [GeV/$c$]"); ax.set_ylabel(r"$U_{\rm tot}(n_B, p)$ [MeV]")
    ax.set_xlim(0.0, 1.40); ax.set_ylim(-82.0, 145.0); ax.legend(fontsize=7.5, ncol=2, loc="upper left"); ax.grid(alpha=0.25)

    # (f) Landau Effective Mass Ratio m*(n_B, p_F)/m_N & Lorentzian Scale Lambda(n_B)
    ax = axes[1, 2]
    u_ms = np.linspace(0.10, 3.00, 32)
    ms_mat = eval_mstar_curve(sub_u, u_ms, surr)
    ms_gbd = eval_mstar_curve(gbd_ref, u_ms, surr)[0]
    ax.fill_between(u_ms, np.percentile(ms_mat, 16, axis=0), np.percentile(ms_mat, 84, axis=0), color="#dc2626", alpha=0.28)
    l1, = ax.plot(u_ms, np.percentile(ms_mat, 50, axis=0), color="#991b1b", ls="-", lw=2.4, label=r"Extracted $m^*(n_B, p_F)/m_N$ (68% CI)")
    l2, = ax.plot(u_ms, ms_gbd, color="#334155", ls=":", lw=1.95, label=r"Linear GBD $m^*/m_N$ ($\kappa_{\rm md}=0$)")
    ax.set_xlabel(r"Reduced Baryon Density $n_B / n_0$"); ax.set_ylabel(r"Effective Mass Ratio $m^*(n_B, p_F) / m_N$", color="#991b1b")
    ax.set_xlim(0.10, 3.00); ax.set_ylim(0.52, 1.02); ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    chi_m = np.maximum(0.25, 1.0 + sub_u[:, 5:6] * ((u_ms[None, :] ** 2 + EPS2_LAM) ** (1.0 / 6.0) - (1.0 + EPS2_LAM) ** (1.0 / 6.0)))
    lam_m = sub_u[:, 3:4] * chi_m
    ax_r.fill_between(u_ms, np.percentile(lam_m, 16, axis=0), np.percentile(lam_m, 84, axis=0), color="#0284c7", alpha=0.18)
    l3, = ax_r.plot(u_ms, np.percentile(lam_m, 50, axis=0), color="#0284c7", ls="--", lw=2.2, label=r"Extracted Range $\Lambda(n_B)$ [GeV/$c$]")
    ax_r.set_ylabel(r"Lorentzian Momentum Scale $\Lambda(n_B)$ [GeV/$c$]", color="#0284c7")
    ax_r.set_ylim(0.35, 0.95)
    ax.set_title(r"(f) Saturating Effective Mass $m^*(n_B)/m_N$ & Scale $\Lambda(n_B)$", fontweight="bold")
    ax.legend(handles=[l1, l2, l3], fontsize=7.5, loc="lower left")

    save_fig(fig, out_name, [ASSETS_DIR, ARTIFACT_DIR], dpi=220)
    plt.close(fig)
    print(f"Saved {out_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=str(FOPI_8D_DIR))
    ap.add_argument("--out", type=str, default="fopi_8d_extracted_eos_esym_and_mdi_meanfield.png")
    ap.add_argument("--tag", type=str, default=r"FOPI $0.4\text{–}1.5\;A$GeV")
    args = ap.parse_args()
    plot_extracted_suite(Path(args.dir), args.out, args.tag)


if __name__ == "__main__":
    main()
