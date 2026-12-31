// =================================================================================================
// qmd_ensemble.cuh — Multi-Event Relativistic Covariant QMD + HCGF GPU Transport Engine
//
// Physics & Numerical Architecture:
//   1. Hamiltonian & Equations of Motion:
//      - 2-term (SM/HM/ChiEFT) or 4-term Extended Skyrme local density functional (A_sk, B_sk,
//        C_sk, D_sk) calibrated analytically to (rho_0, E_0, K_0, Q_0) together with isovector
//        symmetry energy S_pot * u^{gamma_sym} * delta^2 (matching N3LO ChiEFT E_sym, L).
//      - Covariant Lorentz-invariant momentum-dependent (MDI) Gale-Bertsch-Das Gupta interaction
//        with pair transverse separation q_T^2 and energy-dependent optical potential, evaluated
//        with Lorentz-contracted Gaussian wavepackets (sigma_r = 0.85 fm) and subluminal clamping.
//      - Symplectic velocity-Verlet propagation with optional Antisymmetrized Slater-Gram Cholesky
//        Fermionic Pauli potential or CoMD phase-space constraint + ground-state cooling.
//   2. Stochastic Two-Body Collisions & Detailed Balance:
//      - Cugnon/Huber-Aichelin NN <-> N Delta, Delta Delta, s-wave + resonance pion absorption/decay,
//        medium-screened G-matrix cross sections, canonical in-medium (m_1^*, m_2^*) detailed-balance
//        Jacobian, and Hugenholtz-Van Hove pair-environment potential conservation.
//   3. Hybrid Coarse-Grained Freeze-Out (HCGF):
//      - Deposits covariant J_B^mu, J_Q^mu, quasi-pion J_{pi+Delta}^mu, and kinetic + interaction
//        T^{mu nu} onto a smoothed 3D CIC grid, solves the exact Eckart rest frame + subcell
//        velocity-gradient deconvolution, and captures the self-adjoint Cauchy exterior halo.
// =================================================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/inelastic_channels.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/cooper_frye_hypersurface.cuh"
#include "sim/flow_observables.cuh"
#include "sim/grid.cuh"
#include "sim/hcgf_io.cuh"
#include "sim/observables.cuh"
#include "sim/particles.cuh"
#include "sim/stepper.cuh"

namespace transport {

struct QmdConfig {
    int n_events = 100;
    int slot_stride = 640;          // Max live particles per QMD event
    double width_L_fm2 = 0.7225;    // QMD wavepacket spatial variance L = sigma_r^2 [fm^2] (sigma_r = 0.85 fm; configurable via --qmd-L)
    double coll_L_fm2 = 0.45;       // Localized CM-frame binary-collision overlap variance L_c [fm^2]
    double min_init_dist_fm = 1.45; // Minimum initial intra-nuclear nucleon separation [fm]
    double dt_fm = 0.25;
    int collision_substeps = 2;
    bool pauli_blocking = true;
    bool antisymmetrized = false;   // Spin-resolved Slater-determinant Gram blocking + CoMD det(B)-ascending exchange
    double comd_f_max = 0.85;       // Slater exchange-hole ceiling (~1 - 2^-3) for sum_{k!=i} |<phi_k|phi_i>|^2
    bool in_medium_energy_conservation = true;
    bool in_medium_cross_sections = true;
    bool subcell_grad_deconv = true; // Subtract O(dx^2/6) CIC sub-cell Hubble velocity-gradient variance from HCGF T_fr & Pkin*
    bool wigner_hcgf = false;        // Sample 6D quantum Wigner (r, p) Gaussian wavepackets onto HCGF coarse-graining grid
    int wigner_samples = 12;         // Number of Wigner phase-space samples per particle (rounded to multiples of 6 octahedral shells)
    double wigner_sigma_r_fm = 0.85; // HCGF Eulerian spatial smearing cap [fm] (<=0 uses full sqrt(L); 0.85 fm preserves collective flow gradients)
    int cg_smooth_passes = 0;        // Eulerian coarse-graining passes (0 = CIC only, preserves flow gradients)
    std::uint64_t seed = 20261124ULL;
};

// =================================================================================================
// QmdEosParams: Full Relativistic QMD Mean-Field Hamiltonian Specification
//   H = sum_i sqrt(m_i^2 + p_i^2) + sum_i B_i e_sk(u_i) + V_sym(gamma_sym) + V_MD(q_T^2)
//       + V_sur(grad rho) + V_Pauli(r_ij, q_T,ij) + V_Coul(erf(kappa r_ij)/r_ij)
// where u_i = tilde_rho_i / rho_0 is the Lorentz-covariant pair-CM Gaussian overlap density and:
//   - Minimal 2-term Skyrme : e_sk(u) = (1/2) A_sk u + [B_sk / (sigma + 1)] u^sigma
//   - Extended 4-term Skyrme: e_sk(u) = (1/2) A_sk u + (3/7) B_sk u^(4/3) + (1/3) C_sk u^2 + (1/4) D_sk u^3
//     independently matching saturation E_0 = -16 MeV, P(rho_0) = 0, K_0, and skewness Q_0.
// =================================================================================================
struct QmdEosParams {
    bool enabled = false;
    bool coulomb_enabled = false;
    bool lorentz_wavepackets = false;      // Lorentz-invariant pair-CM overlap density rho_inv = (4*pi*L)^(-3/2) exp(-r_cm^2/4L)
    bool covariant_md = true;              // Poincare-invariant transverse relative momentum q_T^2 in Hama MDI potential
    bool pauli_potential_enabled = false;  // Antisymmetrized PQMD/Dorso-Randrup 6D Gaussian exchange potential V_Pauli
    EOSPreset preset = EOSPreset::None;
    double rho0_fm3 = 0.16;
    double A_sk_gev = 0.0;
    double B_sk_gev = 0.0;
    double sigma_exp = 1.26;
    double C_sk_gev = 0.0;                 // Extended 3-body Skyrme u^2 single-particle coeff (e_loc += (1/3) C_sk u^2)
    double D_sk_gev = 0.0;                 // Extended 4-body Skyrme u^3 single-particle coeff (e_loc += (1/4) D_sk u^3)
    double step_A_gev = 0.0;               // Optional localized threshold step stiffening amplitude [GeV] (default 0 = off)
    double step_ut = 1.85;                 // Threshold onset density u_t = n_t / n_0 for step stiffening
    double step_wt = 0.20;                 // Transition width w_t in u = n / n_0 for step stiffening
    double c5_sk_gev = 0.0;                // Optional higher-power u^5 term in e_loc [GeV] (default 0 = off)
    double conformal_uc = 0.0;             // Optional conformal c_s^2=1/3 matching density u_c > 0 (default 0 = off)
    double conf_a_gev = 0.0;               // Precomputed A_conf/rho_0 [GeV] for e_tot(u>u_c) = conf_a*u^(1/3) + conf_b/u - mN
    double conf_b_gev = 0.0;               // Precomputed B_conf/rho_0 [GeV]
    double conf_ek_c = 0.0;                // Precomputed e_kmp(u_c) [GeV]
    double conf_dek_c = 0.0;               // Precomputed de_kmp/du(u_c) [GeV]
    static constexpr int CS2_TAB_N = 128;
    static constexpr double CS2_U_MAX = 9.0;
    bool cs2_peak_mode = false;            // Direct analytic c_s^2(u) -> 1/3 + Gaussian peak for u >= 1
    double cs2_peak_amp = 0.0;             // Gaussian peak height A_peak in c_s^2(u)
    double cs2_peak_up = 3.0;              // Gaussian peak density u_peak = n_peak / n_0
    double cs2_peak_wp = 0.60;             // Gaussian peak width w_peak in u
    double cs2_peak_lam = 0.30;            // Calibrated baseline relaxation rate lambda
    float cs2_e_tab[CS2_TAB_N]{};          // Precomputed e_loc(u) [GeV] for u in [1.0, CS2_U_MAX]
    float cs2_de_tab[CS2_TAB_N]{};         // Precomputed de_loc/du(u) [GeV] for u in [1.0, CS2_U_MAX]
    bool extended_skyrme = false;
    double Q0_mev = -350.0;                // Nuclear saturation skewness Q_0 = 27 rho_0^3 d^3(E/A)/drho^3|_{rho_0} [MeV]
    double S_pot_gev = 0.0185;
    double gamma_sym = 1.0;                // Density-power exponent gamma_sym in V_sym = (S_pot/rho0) sum_i t3_i u_i^(gamma_sym-1) rho3_i
    bool extended_sym = false;             // 3-term extended symmetry potential phi(u) = a1 + a32*(u^2+eps^2)^(1/4) + a2*u
    double a1_sym = 1.0;
    double a32_sym = 0.0;
    double a2_sym = 0.0;
    double Ksym_mev = -110.0;              // Symmetry curvature K_sym = 9 rho_0^2 d^2 E_sym/drho^2|_{rho_0} [MeV]
    double C_md_gev = 0.0;
    double C_md_iso_gev = 0.0;             // Isovector Lane MDI strength [GeV] (<0: m_n* < m_p*, >0: m_n* > m_p*)
    double Lambda_md_gev = 0.550;
    double md_sat_kappa = 0.0;             // Saturating MDI density proportionality psi(u) = (1 + kappa)/(1 + kappa*u)
    double md_lam_beta = 0.0;              // Density-dependent Lorentzian width Lambda(u) = Lambda_0 * [1 + beta*((u^2+1e-3)^(1/6) - 1.001^(1/6))]
    double K0_mev = 215.0;
    double V_pauli_gev = 0.032;            // Repulsive antisymmetrized Pauli exchange strength [GeV]
    double q0_pauli_fm = 1.2021;           // Spatial exchange scale q_0 = sqrt(2*L) [fm] (exact wavepacket overlap range)
    double p0_pauli_gev = 0.1642;          // Momentum exchange scale p_0 = hbar*c / q_0 [GeV/c]
    double g_sur_gev_fm2 = 0.0;            // ImQMD normal-ordered surface-gradient strength g_sur [GeV * fm^2]
    HD_INLINE bool is_active() const {
        return enabled || coulomb_enabled || pauli_potential_enabled || (g_sur_gev_fm2 != 0.0);
    }
    HD_INLINE bool has_nonlin_sym() const {
        return enabled && (extended_sym || std::fabs(gamma_sym - 1.0) > 1.0e-9);
    }
    HD_INLINE bool has_md() const {
        return enabled && (std::fabs(C_md_gev) > 1.0e-12 || std::fabs(C_md_iso_gev) > 1.0e-12);
    }
    HD_INLINE bool has_density_dep_md() const {
        return has_md() && (std::fabs(md_sat_kappa) > 1.0e-9 || std::fabs(md_lam_beta) > 1.0e-9);
    }
    HD_INLINE bool has_p_dep_velocity() const {
        return has_md() ||
               (lorentz_wavepackets && is_active()) ||
               pauli_potential_enabled;
    }
};

inline FreezeoutEosParams make_freezeout_eos_from_qmd(const QmdEosParams& q) {
    FreezeoutEosParams f{};
    f.enabled = q.enabled;
    f.rho0_fm3 = q.rho0_fm3;
    f.A_sk_gev = q.A_sk_gev; f.B_sk_gev = q.B_sk_gev; f.sigma_exp = q.sigma_exp;
    f.C_sk_gev = q.C_sk_gev; f.D_sk_gev = q.D_sk_gev;
    f.S_pot_gev = q.S_pot_gev; f.gamma_sym = q.gamma_sym;
    f.extended_sym = q.extended_sym;
    f.a1_sym = q.a1_sym; f.a32_sym = q.a32_sym; f.a2_sym = q.a2_sym;
    f.C_md_gev = q.C_md_gev; f.C_md_iso_gev = q.C_md_iso_gev; f.Lambda_md_gev = q.Lambda_md_gev;
    f.md_sat_kappa = q.md_sat_kappa; f.md_lam_beta = q.md_lam_beta;
    return f;
}

template <typename T>
HD_INLINE void eval_qmd_md_density_factors(T u_in, const QmdEosParams& eos,
                                           T& out_psi, T& out_dpsi_du,
                                           T& out_inv_lam2, T& out_dinv_lam2_du) {
    const T inv_l02 = (eos.Lambda_md_gev > 1.0e-9)
        ? (T(1) / static_cast<T>(eos.Lambda_md_gev * eos.Lambda_md_gev)) : T(0);
    if (!eos.has_density_dep_md()) {
        out_psi = T(1);
        out_dpsi_du = T(0);
        out_inv_lam2 = inv_l02;
        out_dinv_lam2_du = T(0);
        return;
    }
    const T u = (u_in > T(0)) ? u_in : T(0);
    const T kap = static_cast<T>(eos.md_sat_kappa);
    const T bet = static_cast<T>(eos.md_lam_beta);
    const T den = T(1) + kap * u;
    out_psi = (T(1) + kap) / den;
    out_dpsi_du = -(kap * out_psi) / den;
    const T r2 = u * u + T(1.0e-3);
    const T r16 = std::cbrt(std::sqrt(r2));
    const T chi_raw = T(1) + bet * (r16 - T(1.00016659727));
    const T chi = (chi_raw > T(0.25)) ? chi_raw : T(0.25);
    const T dchi_du = (chi_raw > T(0.25)) ? (bet * (u * r16 / (T(3) * r2))) : T(0);
    out_inv_lam2 = inv_l02 / (chi * chi);
    out_dinv_lam2_du = -T(2) * out_inv_lam2 * (dchi_du / chi);
}

inline double eval_qmd_md_psi_host(double u, double kap) {
    return (1.0 + kap) / (1.0 + kap * std::max(0.0, u));
}

inline double eval_qmd_md_lambda_gev_host(double u, double lam0_gev, double bet) {
    const double us = std::max(0.0, u);
    const double r16 = std::cbrt(std::sqrt(us * us + 1.0e-3));
    const double chi = std::max(0.25, 1.0 + bet * (r16 - 1.00016659727));
    return lam0_gev * chi;
}

inline double qmd_cold_pair_md_factor(double u, double rho0_fm3, double Lambda_gev, bool covariant_md = true) {
    if (u <= 1.0e-12) return 1.0;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    const double inv_lam2 = 1.0 / (Lambda_gev * Lambda_gev);
    if (!covariant_md) {
        const double two_pF_lam = (2.0 * pF) / Lambda_gev;
        constexpr int N_Q = 48;
        const double ds = 1.0 / N_Q;
        double acc = 0.0;
        for (int k = 0; k < N_Q; ++k) {
            const double s = (k + 0.5) * ds;
            const double w_overlap = 24.0 * s * s * (1.0 - 1.5 * s + 0.5 * s * s * s);
            const double q_lam = two_pF_lam * s;
            acc += (w_overlap / (1.0 + q_lam * q_lam)) * ds;
        }
        return acc;
    }
    const double mN = phys::MASS_NUCLEON_AVG;
    constexpr int N_R = 16, N_M = 16;
    double p_tab[N_R], E_tab[N_R], wr_tab[N_R];
    for (int i = 0; i < N_R; ++i) {
        const double r = (i + 0.5) / N_R;
        p_tab[i] = pF * r;
        E_tab[i] = std::sqrt(mN * mN + p_tab[i] * p_tab[i]);
        wr_tab[i] = 3.0 * r * r / N_R;
    }
    const double wm = 1.0 / N_M;
    double acc = 0.0;
    for (int i = 0; i < N_R; ++i) {
        for (int j = 0; j < N_R; ++j) {
            const double wr_ij = wr_tab[i] * wr_tab[j] * wm;
            const double p1 = p_tab[i], p2 = p_tab[j];
            const double dE2 = (E_tab[i] - E_tab[j]) * (E_tab[i] - E_tab[j]);
            const double p12_sum = p1 * p1 + p2 * p2;
            for (int m = 0; m < N_M; ++m) {
                const double mu = -1.0 + 2.0 * (m + 0.5) / N_M;
                const double qT2 = std::max(0.0, p12_sum - 2.0 * p1 * p2 * mu - dE2);
                acc += wr_ij / (1.0 + qT2 * inv_lam2);
            }
        }
    }
    return acc;
}

inline double qmd_cold_kin_plus_md_gev(double u, double rho0_fm3, double C_md_gev, double Lambda_gev, bool covariant_md = true,
                                       double md_sat_kappa = 0.0, double md_lam_beta = 0.0) {
    if (u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    constexpr int N_Q = 32;
    const double dp = pF / N_Q;
    double kin = 0.0;
    for (int k = 0; k < N_Q; ++k) {
        const double p = (k + 0.5) * dp;
        kin += p * p * (std::sqrt(mN * mN + p * p) - mN) * dp;
    }
    const double psi_u = eval_qmd_md_psi_host(u, md_sat_kappa);
    const double lam_u = eval_qmd_md_lambda_gev_host(u, Lambda_gev, md_lam_beta);
    return 3.0 * kin / (pF * pF * pF) + 0.5 * C_md_gev * u * psi_u * qmd_cold_pair_md_factor(u, rho0_fm3, lam_u, covariant_md);
}

inline double qmd_pqmd_stationary_kmp_gev(double u, double rho0_fm3, double C_md_gev, double Lambda_gev,
                                          double Vp_gev, double q0_fm, double p0_gev, bool covariant_md = true,
                                          double md_sat_kappa = 0.0, double md_lam_beta = 0.0) {
    if (u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    const double dp0 = 0.25 * rho0_fm3 * std::pow(2.0 * phys::PI * q0_fm * q0_fm, 1.5);
    const double psi_u = eval_qmd_md_psi_host(u, md_sat_kappa);
    const double lam_u = eval_qmd_md_lambda_gev_host(u, Lambda_gev, md_lam_beta);
    const double inv_lam2 = (lam_u > 0.0) ? (1.0 / (lam_u * lam_u)) : 0.0;
    const double inv_2p02 = 1.0 / (2.0 * p0_gev * p0_gev);
    const bool use_md = (std::fabs(C_md_gev) > 1.0e-12);
    const double c_ws6 = 1.44 * std::cbrt(6.0) * (phys::HBARC / (q0_fm * p0_gev));
    constexpr double two_inv_sqrt_pi = 1.1283791670955125739;
    constexpr int N_R = 16, N_M = 16;

    auto eval_at_pmax = [&](double p_max) -> double {
        const double xi0_sq = c_ws6 * (p_max / pF);
        double p_tab[N_R], E_tab[N_R], wr_tab[N_R];
        double ekin = 0.0;
        for (int i = 0; i < N_R; ++i) {
            const double r = (i + 0.5) / N_R;
            p_tab[i] = p_max * r;
            E_tab[i] = std::sqrt(mN * mN + p_tab[i] * p_tab[i]);
            wr_tab[i] = 3.0 * r * r / N_R;
            ekin += wr_tab[i] * (E_tab[i] - mN);
        }
        const double wm = 1.0 / N_M;
        double f_md = 0.0, f_pauli = 0.0;
        for (int i = 0; i < N_R; ++i) {
            for (int j = 0; j < N_R; ++j) {
                const double w = wr_tab[i] * wr_tab[j] * wm;
                const double p1 = p_tab[i], p2 = p_tab[j];
                const double E1 = E_tab[i], E2 = E_tab[j];
                const double dE2 = covariant_md ? ((E1 - E2) * (E1 - E2)) : 0.0;
                const double psum = p1 * p1 + p2 * p2;
                for (int m = 0; m < N_M; ++m) {
                    const double mu = -1.0 + 2.0 * (m + 0.5) / N_M;
                    const double q2 = std::max(0.0, psum - 2.0 * p1 * p2 * mu - dE2);
                    const double s12 = (E1 + E2) * (E1 + E2) - (psum + 2.0 * p1 * p2 * mu);
                    const double inv_gam = covariant_md ? (std::sqrt(std::max(1.0e-12, s12)) / (E1 + E2)) : 1.0;
                    if (use_md) f_md += (w * inv_gam) / (1.0 + q2 * inv_lam2);
                    const double qp = q2 * inv_2p02;
                    const double a2 = std::max(0.0, xi0_sq - qp);
                    double tail = 1.0;
                    if (a2 > 0.0) {
                        const double sa = std::sqrt(a2);
                        tail = std::erfc(sa) + two_inv_sqrt_pi * sa * std::exp(-a2);
                    }
                    f_pauli += (w * inv_gam * tail) * std::exp(-qp);
                }
            }
        }
        return ekin + 0.5 * C_md_gev * u * psi_u * f_md + 0.5 * Vp_gev * dp0 * u * f_pauli;
    };

    double a = 0.04, b = 0.36;
    const double gr = 0.6180339887498948482;
    double c = b - gr * (b - a), d = a + gr * (b - a);
    double fc = eval_at_pmax(c), fd = eval_at_pmax(d);
    for (int it = 0; it < 30; ++it) {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = eval_at_pmax(c); }
        else         { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = eval_at_pmax(d); }
    }
    return eval_at_pmax(0.5 * (a + b));
}

inline void recalibrate_qmd_skyrme_from_md(QmdEosParams& p) {
    if (!p.enabled) return;
    constexpr double E_BIND_GEV = -0.0160;
    const double h = p.pauli_potential_enabled ? 1.0e-3 : 1.0e-4;
    auto eval_kmp = [&](double u_val) {
        double e_base = p.pauli_potential_enabled
            ? qmd_pqmd_stationary_kmp_gev(u_val, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev,
                                          p.V_pauli_gev, p.q0_pauli_fm, p.p0_pauli_gev, p.covariant_md,
                                          p.md_sat_kappa, p.md_lam_beta)
            : qmd_cold_kin_plus_md_gev(u_val, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev, p.covariant_md,
                                       p.md_sat_kappa, p.md_lam_beta);
        if (p.step_A_gev != 0.0 && p.step_wt > 1.0e-6) {
            const double z = (u_val - p.step_ut) / p.step_wt;
            const double z0 = -p.step_ut / p.step_wt;
            const double sp = (z > 30.0) ? z : std::log1p(std::exp(std::max(z, -50.0)));
            const double sp0 = std::log1p(std::exp(std::max(z0, -50.0)));
            e_base += p.step_A_gev * p.step_wt * (sp - sp0);
        }
        if (p.c5_sk_gev != 0.0) {
            const double u2 = u_val * u_val;
            e_base += p.c5_sk_gev * (u2 * u2 * u_val);
        }
        return e_base;
    };
    const double e0 = eval_kmp(1.0);
    const double ep = eval_kmp(1.0 + h);
    const double em = eval_kmp(1.0 - h);
    const double de = (ep - em) / (2.0 * h);
    const double d2e = (ep - 2.0 * e0 + em) / (h * h);
    const double denom = e0 - E_BIND_GEV - de;

    p.sigma_exp = (p.K0_mev * 1.0e-3 / 9.0 - d2e) / denom;
    p.B_sk_gev = ((p.sigma_exp + 1.0) / (p.sigma_exp - 1.0)) * denom;
    p.A_sk_gev = -2.0 * (de + (p.sigma_exp / (p.sigma_exp + 1.0)) * p.B_sk_gev);
    p.C_sk_gev = 0.0;
    p.D_sk_gev = 0.0;
    p.extended_skyrme = false;
}

// Calibrate 4-term Extended Skyrme U_loc(u) = A_sk*u + B_sk*u^(4/3) + C_sk*u^2 + D_sk*u^3
// to match E(rho_0) = -16.0 MeV, P(rho_0) = 0, incompressibility K_0 [MeV], and skewness Q_0 [MeV]
// independently at the active momentum-dependent interaction (C_md_gev, Lambda_md_gev).
inline void calibrate_qmd_extended_skyrme(QmdEosParams& p, double K0_mev, double Q0_mev) {
    if (!p.enabled) return;
    constexpr double E_BIND_GEV = -0.0160;
    constexpr double h = 2.0e-3;
    auto eval_kmp = [&](double u_val) {
        double e_base = p.pauli_potential_enabled
            ? qmd_pqmd_stationary_kmp_gev(u_val, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev,
                                          p.V_pauli_gev, p.q0_pauli_fm, p.p0_pauli_gev, p.covariant_md,
                                          p.md_sat_kappa, p.md_lam_beta)
            : qmd_cold_kin_plus_md_gev(u_val, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev, p.covariant_md,
                                       p.md_sat_kappa, p.md_lam_beta);
        if (p.step_A_gev != 0.0 && p.step_wt > 1.0e-6) {
            const double z = (u_val - p.step_ut) / p.step_wt;
            const double z0 = -p.step_ut / p.step_wt;
            const double sp = (z > 30.0) ? z : std::log1p(std::exp(std::max(z, -50.0)));
            const double sp0 = std::log1p(std::exp(std::max(z0, -50.0)));
            e_base += p.step_A_gev * p.step_wt * (sp - sp0);
        }
        if (p.c5_sk_gev != 0.0) {
            const double u2 = u_val * u_val;
            e_base += p.c5_sk_gev * (u2 * u2 * u_val);
        }
        return e_base;
    };
    const double em2 = eval_kmp(1.0 - 2.0 * h), em1 = eval_kmp(1.0 - h), e0 = eval_kmp(1.0);
    const double ep1 = eval_kmp(1.0 + h),       ep2 = eval_kmp(1.0 + 2.0 * h);
    const double d1 = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h);
    const double d2 = (-ep2 + 16.0 * ep1 - 30.0 * e0 + 16.0 * em1 - em2) / (12.0 * h * h);
    const double d3 = (ep2 - 2.0 * ep1 + 2.0 * em1 - em2) / (2.0 * h * h * h);

    // Solve 4x4 system for e_loc(u) = c1*u + c2*u^(4/3) + c3*u^2 + c4*u^3 at u = 1:
    //   c1 +     c2 +   c3 +   c4 = r0
    //   c1 + 4/3 c2 + 2 c3 + 3 c4 = r1
    //        4/9 c2 + 2 c3 + 6 c4 = r2
    //      -8/27 c2        + 6 c4 = r3
    const double r0 = E_BIND_GEV - e0;
    const double r1 = -d1;
    const double r2 = (K0_mev * 1.0e-3) / 9.0 - d2;
    const double r3 = (Q0_mev * 1.0e-3) / 27.0 - d3;
    // Eliminate c1 via (r1 - r0) = (1/3) c2 + c3 + 2 c4 => c3 = (r1 - r0) - (1/3) c2 - 2 c4
    // Substitute c3 into r2: (4/9 - 2/3) c2 + 2 c4 = r2 - 2(r1 - r0) => (-2/9) c2 + 2 c4 = r2 - 2(r1 - r0)
    // Subtract (1/3) of r3 equation ((-8/81) c2 + 2 c4 = r3/3): (-2/9 + 8/81) c2 = (-10/81) c2 = r2 - 2(r1 - r0) - r3/3
    const double c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0);
    const double c4 = (r3 + (8.0 / 27.0) * c2) / 6.0;
    const double c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4;
    const double c1 = r0 - c2 - c3 - c4;

    p.K0_mev = K0_mev;
    p.Q0_mev = Q0_mev;
    p.sigma_exp = 4.0 / 3.0;
    p.A_sk_gev = 2.0 * c1;
    p.B_sk_gev = (7.0 / 3.0) * c2;
    p.C_sk_gev = 3.0 * c3;
    p.D_sk_gev = 4.0 * c4;
    p.extended_skyrme = true;

    // Optional exact conformal (c_s^2 = 1/3) continuation for u > conformal_uc:
    // Match (eps_c, P_c) continuously at u_c to eps(u) = A*u^(4/3) + B => dP/deps = 1/3 identically.
    if (p.conformal_uc > 1.05) {
        const double uc = p.conformal_uc;
        const double hc = 2.0e-3;
        auto eval_kmp_only = [&](double uv) {
            return p.pauli_potential_enabled
                ? qmd_pqmd_stationary_kmp_gev(uv, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev,
                                              p.V_pauli_gev, p.q0_pauli_fm, p.p0_pauli_gev, p.covariant_md,
                                              p.md_sat_kappa, p.md_lam_beta)
                : qmd_cold_kin_plus_md_gev(uv, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev, p.covariant_md,
                                           p.md_sat_kappa, p.md_lam_beta);
        };
        auto eval_tot_below = [&](double uv) {
            return eval_kmp(uv) + c1 * uv + c2 * std::pow(uv, 4.0 / 3.0) + c3 * uv * uv + c4 * uv * uv * uv;
        };
        const double et_c = eval_tot_below(uc);
        const double det_c = (eval_tot_below(uc + hc) - eval_tot_below(uc - hc)) / (2.0 * hc);
        const double mN = phys::MASS_NUCLEON_AVG;
        const double eps_c = p.rho0_fm3 * uc * (mN + et_c);
        const double p_c   = p.rho0_fm3 * uc * uc * det_c;
        p.conf_a_gev = 0.75 * (eps_c + p_c) / (p.rho0_fm3 * std::pow(uc, 4.0 / 3.0));
        p.conf_b_gev = (eps_c - 0.75 * (eps_c + p_c)) / p.rho0_fm3;
        p.conf_ek_c  = eval_kmp_only(uc);
        p.conf_dek_c = (eval_kmp_only(uc + hc) - eval_kmp_only(uc - hc)) / (2.0 * hc);
    }
}

// Calibrate Direct Analytic Speed-of-Sound Peak EoS for u >= 1:
//   c_s^2(u) = 1/3 - (1/3 - c_{s,1}^2) exp(-lam*(u-1)) + A_peak * [g(u) - g(1)*exp(-lam*(u-1))]
//   with g(u) = exp(-0.5 * ((u - u_peak)/w_peak)^2), matching E_0=-16 MeV, P(1)=0, K_0, Q_0 at u=1
//   and approaching c_s^2 -> 1/3 smoothly at high density without any piecewise matching.
inline void calibrate_qmd_cs2_peak_eos(QmdEosParams& p, double K0_mev, double Q0_mev,
                                       double A_peak, double u_peak, double w_peak) {
    if (!p.enabled) return;
    p.step_A_gev = 0.0;
    p.c5_sk_gev = 0.0;
    p.conformal_uc = 0.0;
    p.cs2_peak_mode = false;
    calibrate_qmd_extended_skyrme(p, K0_mev, Q0_mev);

    constexpr double E_BIND_GEV = -0.0160;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double rho0 = p.rho0_fm3;
    const double e1_tot = mN + E_BIND_GEV;
    const double cs2_1 = (K0_mev * 1.0e-3) / (9.0 * e1_tot);
    const double s1 = ((4.0 * K0_mev / 9.0 + Q0_mev / 27.0) * 1.0e-3) / e1_tot - cs2_1 * cs2_1;

    const double wp = std::max(0.08, w_peak);
    const double z1 = (1.0 - u_peak) / wp;
    const double g1 = std::exp(-0.5 * z1 * z1);
    const double dg1 = g1 * ((u_peak - 1.0) / (wp * wp));
    const double denom = (1.0 / 3.0 - cs2_1) + A_peak * g1;
    const double lam = std::max(0.05, (s1 - A_peak * dg1) / std::max(0.05, denom));

    auto eval_cs2 = [&](double u) {
        const double du = std::max(0.0, u - 1.0);
        const double ex = std::exp(-lam * du);
        const double z = (u - u_peak) / wp;
        const double g = std::exp(-0.5 * z * z);
        const double v = (1.0 / 3.0) - (1.0 / 3.0 - cs2_1) * ex + A_peak * (g - g1 * ex);
        return std::min(0.985, std::max(0.005, v));
    };
    auto eval_kmp = [&](double uv) {
        return p.pauli_potential_enabled
            ? qmd_pqmd_stationary_kmp_gev(uv, rho0, p.C_md_gev, p.Lambda_md_gev,
                                          p.V_pauli_gev, p.q0_pauli_fm, p.p0_pauli_gev, p.covariant_md,
                                          p.md_sat_kappa, p.md_lam_beta)
            : qmd_cold_kin_plus_md_gev(uv, rho0, p.C_md_gev, p.Lambda_md_gev, p.covariant_md,
                                       p.md_sat_kappa, p.md_lam_beta);
    };

    const int N = QmdEosParams::CS2_TAB_N;
    const double du_grid = (QmdEosParams::CS2_U_MAX - 1.0) / static_cast<double>(N - 1);
    constexpr int SUB = 8;
    const double h_rk = du_grid / static_cast<double>(SUB);
    constexpr double h_fd = 2.0e-3;

    double eps = rho0 * e1_tot;
    double pr  = 0.0;
    for (int k = 0; k < N; ++k) {
        const double uk = 1.0 + static_cast<double>(k) * du_grid;
        const double etot = eps / (rho0 * uk) - mN;
        const double detot = pr / (rho0 * uk * uk);
        const double ek = eval_kmp(uk);
        const double dek = (eval_kmp(uk + h_fd) - eval_kmp(uk - h_fd)) / (2.0 * h_fd);
        p.cs2_e_tab[k]  = static_cast<float>(etot - ek);
        p.cs2_de_tab[k] = static_cast<float>(detot - dek);
        if (k + 1 < N) {
            double u = uk;
            for (int s = 0; s < SUB; ++s) {
                auto rhs = [&](double uu, double ee, double pp, double& de, double& dp) {
                    const double hh = (ee + pp) / uu;
                    de = hh;
                    dp = eval_cs2(uu) * hh;
                };
                double k1e, k1p, k2e, k2p, k3e, k3p, k4e, k4p;
                rhs(u, eps, pr, k1e, k1p);
                rhs(u + 0.5 * h_rk, eps + 0.5 * h_rk * k1e, pr + 0.5 * h_rk * k1p, k2e, k2p);
                rhs(u + 0.5 * h_rk, eps + 0.5 * h_rk * k2e, pr + 0.5 * h_rk * k2p, k3e, k3p);
                rhs(u + h_rk, eps + h_rk * k3e, pr + h_rk * k3p, k4e, k4p);
                eps += (h_rk / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e);
                pr  += (h_rk / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
                u += h_rk;
            }
        }
    }
    p.cs2_peak_amp = A_peak;
    p.cs2_peak_up  = u_peak;
    p.cs2_peak_wp  = wp;
    p.cs2_peak_lam = lam;
    p.cs2_peak_mode = true;
}

inline void calibrate_qmd_chieft_symmetry_eos(QmdEosParams& p,
                                              double target_esym_gev = 0.03170,
                                              double target_L_gev = 0.05980,
                                              double C_md_iso_gev = 0.0080);

inline QmdEosParams make_qmd_eos_params(EOSPreset preset, bool coulomb_enabled = false,
                                        bool covariant_md = true, bool pauli_pot_enabled = false) {
    QmdEosParams p{};
    p.preset = preset;
    p.coulomb_enabled = coulomb_enabled;
    p.covariant_md = covariant_md;
    if (preset == EOSPreset::None) return p;

    p.enabled = true;
    p.pauli_potential_enabled = pauli_pot_enabled;
    p.g_sur_gev_fm2 = pauli_pot_enabled ? 0.0180 : 0.0;
    p.rho0_fm3 = 0.16;
    p.S_pot_gev = 0.0185;
    p.Lambda_md_gev = pauli_pot_enabled ? 0.580 : 0.560;
    const double cmd_active = pauli_pot_enabled ? -0.115 : -0.102;

    if (preset == EOSPreset::SkyrmeSoft)       { p.C_md_gev = 0.0;        p.K0_mev = 200.0; }
    else if (preset == EOSPreset::SkyrmeStiff) { p.C_md_gev = 0.0;        p.K0_mev = 380.0; }
    else if (preset == EOSPreset::MDSoft)      { p.C_md_gev = cmd_active; p.K0_mev = 215.0; }
    else if (preset == EOSPreset::ChiEFT)      { p.C_md_gev = cmd_active; p.K0_mev = 240.0; }
    else                                       { p.C_md_gev = cmd_active; p.K0_mev = 380.0; }

    recalibrate_qmd_skyrme_from_md(p);
    if (preset == EOSPreset::ChiEFT) calibrate_qmd_chieft_symmetry_eos(p);
    return p;
}

inline double qmd_cold_eos_energy_per_nucleon_gev(double u, const QmdEosParams& p) {
    if (u <= 1.0e-12) return 0.0;
    const double e_kmp = p.pauli_potential_enabled
        ? qmd_pqmd_stationary_kmp_gev(u, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev,
                                      p.V_pauli_gev, p.q0_pauli_fm, p.p0_pauli_gev, p.covariant_md,
                                      p.md_sat_kappa, p.md_lam_beta)
        : qmd_cold_kin_plus_md_gev(u, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev, p.covariant_md,
                                   p.md_sat_kappa, p.md_lam_beta);
    double e_ex = 0.0;
    if (p.step_A_gev != 0.0 && p.step_wt > 1.0e-6) {
        const double z = (u - p.step_ut) / p.step_wt;
        const double z0 = -p.step_ut / p.step_wt;
        const double sp = (z > 30.0) ? z : std::log1p(std::exp(std::max(z, -50.0)));
        const double sp0 = std::log1p(std::exp(std::max(z0, -50.0)));
        e_ex += p.step_A_gev * p.step_wt * (sp - sp0);
    }
    if (p.c5_sk_gev != 0.0) {
        const double u2 = u * u;
        e_ex += p.c5_sk_gev * (u2 * u2 * u);
    }
    return e_kmp + 0.5 * p.A_sk_gev * u + (p.B_sk_gev / (p.sigma_exp + 1.0)) * std::pow(u, p.sigma_exp)
                 + (p.C_sk_gev / 3.0) * u * u + (p.D_sk_gev / 4.0) * u * u * u + e_ex;
}

// Cold nuclear matter symmetry energy E_sym(u = rho / rho_0) [GeV] including relativistic Fermi kinetic energy,
// isoscalar + isovector covariant MDI exchange/Hartree curvature, and density-power local potential S_pot * u^gamma_sym.
inline double qmd_symmetry_energy_gev(double u, const QmdEosParams& p) {
    if (!p.enabled || u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double psi_u = eval_qmd_md_psi_host(u, p.md_sat_kappa);
    const double lam_u = eval_qmd_md_lambda_gev_host(u, p.Lambda_md_gev, p.md_lam_beta);
    const double inv_lam2 = (lam_u > 0.0) ? (1.0 / (lam_u * lam_u)) : 0.0;
    const bool use_md = p.has_md();

    auto pair_fmd = [&](double pF1, double pF2) -> double {
        if (!use_md || pF1 <= 1.0e-12 || pF2 <= 1.0e-12) return 1.0;
        constexpr int N_R = 16, N_M = 16;
        double p1[N_R], e1[N_R], w1[N_R], p2[N_R], e2[N_R], w2[N_R];
        for (int i = 0; i < N_R; ++i) {
            const double r = (i + 0.5) / N_R;
            p1[i] = pF1 * r; e1[i] = std::sqrt(mN * mN + p1[i] * p1[i]); w1[i] = 3.0 * r * r / N_R;
            p2[i] = pF2 * r; e2[i] = std::sqrt(mN * mN + p2[i] * p2[i]); w2[i] = 3.0 * r * r / N_R;
        }
        const double wm = 1.0 / N_M;
        double acc = 0.0;
        for (int i = 0; i < N_R; ++i) {
            for (int j = 0; j < N_R; ++j) {
                const double w = w1[i] * w2[j] * wm;
                const double dE2 = p.covariant_md ? ((e1[i] - e2[j]) * (e1[i] - e2[j])) : 0.0;
                const double psum = p1[i] * p1[i] + p2[j] * p2[j];
                for (int m = 0; m < N_M; ++m) {
                    const double mu = -1.0 + 2.0 * (m + 0.5) / N_M;
                    const double q2 = std::max(0.0, psum - 2.0 * p1[i] * p2[j] * mu - dE2);
                    acc += w / (1.0 + q2 * inv_lam2);
                }
            }
        }
        return acc;
    };
    auto ekin_fermi = [&](double pF) -> double {
        if (pF <= 1.0e-12) return 0.0;
        constexpr int N_Q = 32;
        const double dp = pF / N_Q;
        double acc = 0.0;
        for (int k = 0; k < N_Q; ++k) {
            const double q = (k + 0.5) * dp;
            acc += q * q * (std::sqrt(mN * mN + q * q) - mN) * dp;
        }
        return 3.0 * acc / (pF * pF * pF);
    };
    auto eval_asym_kmp = [&](double delta) -> double {
        const double fn = 0.5 * (1.0 + delta), fp = 0.5 * (1.0 - delta);
        const double pFn = phys::HBARC * std::cbrt(3.0 * phys::PI * phys::PI * p.rho0_fm3 * u * fn);
        const double pFp = phys::HBARC * std::cbrt(3.0 * phys::PI * phys::PI * p.rho0_fm3 * u * fp);
        double e = fn * ekin_fermi(pFn) + fp * ekin_fermi(pFp);
        if (use_md) {
            const double f_nn = pair_fmd(pFn, pFn), f_pp = pair_fmd(pFp, pFp), f_np = pair_fmd(pFn, pFp);
            e += 0.5 * u * psi_u * ((p.C_md_gev + p.C_md_iso_gev) * (fn * fn * f_nn + fp * fp * f_pp) +
                                    2.0 * (p.C_md_gev - p.C_md_iso_gev) * fn * fp * f_np);
        }
        return e;
    };

    constexpr double d0 = 0.02;
    const double esym_kmp = (eval_asym_kmp(d0) - eval_asym_kmp(0.0)) / (d0 * d0);
    if (p.extended_sym) {
        return esym_kmp + p.S_pot_gev * u * (p.a1_sym + p.a32_sym * std::sqrt(u) + p.a2_sym * u);
    }
    return esym_kmp + p.S_pot_gev * std::pow(u, p.gamma_sym);
}

// Configure density-power symmetry exponent gamma_sym and isovector Lane MDI strength C_md_iso_gev,
// adjusting S_pot_gev so E_sym(rho_0) equals esym_rho0_gev (or preserves baseline E_sym(rho_0) when esym_rho0_gev <= 0).
inline void configure_qmd_symmetry_eos(QmdEosParams& p, double gamma_sym, double C_md_iso_gev, double esym_rho0_gev = -1.0) {
    p.extended_sym = false;
    if (!p.enabled) {
        p.gamma_sym = gamma_sym;
        p.C_md_iso_gev = C_md_iso_gev;
        return;
    }
    const double target_esym = (esym_rho0_gev > 0.0) ? esym_rho0_gev : qmd_symmetry_energy_gev(1.0, p);
    p.gamma_sym = gamma_sym;
    p.C_md_iso_gev = C_md_iso_gev;
    p.S_pot_gev = 0.0;
    const double esym_kin_md = qmd_symmetry_energy_gev(1.0, p);
    p.S_pot_gev = target_esym - esym_kin_md;
}

inline void calibrate_qmd_chieft_symmetry_eos(QmdEosParams& p,
                                              double target_esym_gev,
                                              double target_L_gev,
                                              double C_md_iso_gev) {
    if (!p.enabled) return;
    p.extended_sym = false;
    p.C_md_iso_gev = C_md_iso_gev;
    p.S_pot_gev = 0.0;
    p.gamma_sym = 1.0;
    constexpr double h = 1.0e-3;
    const double ek0 = qmd_symmetry_energy_gev(1.0, p);
    const double Lk = 3.0 * (qmd_symmetry_energy_gev(1.0 + h, p) - qmd_symmetry_energy_gev(1.0 - h, p)) / (2.0 * h);
    p.S_pot_gev = std::max(1.0e-4, target_esym_gev - ek0);
    p.gamma_sym = std::clamp((target_L_gev - Lk) / (3.0 * p.S_pot_gev), 0.10, 2.50);
}

// Calibrate 3-term extended local symmetry potential S_pot * u * (a1 + a32*u^(1/2) + a2*u)
// to reproduce arbitrary (E_sym(rho_0), L, K_sym) simultaneously.
inline void calibrate_qmd_extended_symmetry_eos(QmdEosParams& p,
                                                double target_esym_gev,
                                                double target_L_gev,
                                                double target_Ksym_gev,
                                                double C_md_iso_gev = 0.0) {
    if (!p.enabled) return;
    p.extended_sym = false;
    p.C_md_iso_gev = C_md_iso_gev;
    p.S_pot_gev = 0.0;
    p.gamma_sym = 1.0;
    constexpr double h = 2.0e-3;
    const double e0 = qmd_symmetry_energy_gev(1.0, p);
    const double ep = qmd_symmetry_energy_gev(1.0 + h, p), em = qmd_symmetry_energy_gev(1.0 - h, p);
    const double Lk = 3.0 * (ep - em) / (2.0 * h);
    const double Kk = 9.0 * (ep - 2.0 * e0 + em) / (h * h);
    const double r0 = std::max(1.0e-4, target_esym_gev - e0);
    const double r1 = (target_L_gev - Lk) / 3.0;
    const double r2 = (target_Ksym_gev - Kk) / 9.0;
    const double s32 = 8.0 * (r1 - r0) - 4.0 * r2;
    const double s2 = 2.0 * r2 - 3.0 * (r1 - r0);
    const double s1 = r0 - s32 - s2;
    p.S_pot_gev = r0;
    p.a1_sym = s1 / r0;
    p.a32_sym = s32 / r0;
    p.a2_sym = s2 / r0;
    p.Ksym_mev = target_Ksym_gev * 1.0e3;
    p.extended_sym = true;
}

struct QmdEnsembleView {
    int n_events = 0;
    int stride = 0;
    int* event_cnt = nullptr;
    int* active = nullptr;
    Real* x = nullptr;
    Real* y = nullptr;
    Real* z = nullptr;
    Real* E = nullptr;
    Real* px = nullptr;
    Real* py = nullptr;
    Real* pz = nullptr;
    Real* mass = nullptr;
    int* species = nullptr;
    int* collided = nullptr;
    std::uint8_t* ever_dense = nullptr;
    Real* vx = nullptr;
    Real* vy = nullptr;
    Real* vz = nullptr;
    Real* fx = nullptr;
    Real* fy = nullptr;
    Real* fz = nullptr;
    Real* v_nuc = nullptr;
    Real* v_coul = nullptr;
    Real* rho_tilde = nullptr;
    std::int8_t* spin = nullptr;
    std::int8_t* hcgf_grp = nullptr;
};

namespace qmd_detail {

constexpr int QMD_SHMEM_MAX = 1376;
constexpr int QMD_CLOSE_MAX = 2 * QMD_SHMEM_MAX;
constexpr int QMD_HIT_MAX = 64;

// Compact shared-memory packing of species (0..57 in bits 0..7) + fermion spin projection (bit 8: 0=down, 1=up)
HD_INLINE constexpr std::int16_t pack_ssp(int sp_id, int spin_sgn) {
    return (sp_id < 0) ? std::int16_t(-1)
                       : static_cast<std::int16_t>((sp_id & 0xFF) | (((spin_sgn >= 0) ? 1 : 0) << 8));
}
HD_INLINE constexpr int unpack_sp(std::int16_t s) {
    return (s < 0) ? -1 : (static_cast<int>(s) & 0xFF);
}
HD_INLINE constexpr int unpack_spin_sgn(std::int16_t s) {
    return ((static_cast<int>(s) >> 8) & 1) ? +1 : -1;
}

template <typename T>
struct LorentzPairGeom {
    T r2_eff = T(0), gam = T(1), gam2 = T(1), b_dot_r = T(0), inv_esum = T(0);
    T bx = T(0), by = T(0), bz = T(0);
    T deff_x = T(0), deff_y = T(0), deff_z = T(0);
};

template <typename T>
HD_INLINE LorentzPairGeom<T> eval_lorentz_pair_geom(T dx, T dy, T dz,
                                                    T Ei, T pxi, T pyi, T pzi,
                                                    T Ej, T pxj, T pyj, T pzj,
                                                    bool lorentz_on) {
    LorentzPairGeom<T> g{};
    const T r2_lab = dx * dx + dy * dy + dz * dz;
    g.r2_eff = r2_lab;
    g.deff_x = dx; g.deff_y = dy; g.deff_z = dz;
    if (!lorentz_on) return g;
    const T esum = Ei + Ej;
    if (esum <= T(1.0e-9)) return g;
    g.inv_esum = T(1) / esum;
    g.bx = (pxi + pxj) * g.inv_esum;
    g.by = (pyi + pyj) * g.inv_esum;
    g.bz = (pzi + pzj) * g.inv_esum;
    const T b2 = g.bx * g.bx + g.by * g.by + g.bz * g.bz;
    const T one_m_b2 = (b2 < T(0.995)) ? (T(1) - b2) : T(0.005);
    g.gam2 = T(1) / one_m_b2;
    g.gam = std::sqrt(g.gam2);
    g.b_dot_r = g.bx * dx + g.by * dy + g.bz * dz;
    const T g2_br = g.gam2 * g.b_dot_r;
    g.r2_eff = r2_lab + g2_br * g.b_dot_r;
    g.deff_x = dx + g2_br * g.bx;
    g.deff_y = dy + g2_br * g.by;
    g.deff_z = dz + g2_br * g.bz;
    return g;
}

// Exact canonical momentum-derivative velocity contribution from Lorentz-invariant pair-CM wavepackets
// rho_{ij,inv} = (4*pi*L)^(-3/2) exp(-r2_cm / 4L): accumulates coeff_ln_rho * d(ln rho_inv)/dp_i + coeff_r2 * d(r2_cm)/dp_i
template <typename T>
HD_INLINE void accum_lorentz_canonical_vel(const LorentzPairGeom<T>& g, T v0x, T v0y, T v0z,
                                           T inv_2L, T coeff_ln_rho, T coeff_r2,
                                           T& vxi, T& vyi, T& vzi) {
    if (g.inv_esum <= T(0)) return;
    const T c_deff = (coeff_r2 * T(2) - coeff_ln_rho * inv_2L) * g.gam2 * g.b_dot_r;
    const T Gx = c_deff * g.deff_x;
    const T Gy = c_deff * g.deff_y;
    const T Gz = c_deff * g.deff_z;
    const T bG = g.bx * Gx + g.by * Gy + g.bz * Gz;
    vxi += g.inv_esum * (Gx - bG * v0x);
    vyi += g.inv_esum * (Gy - bG * v0y);
    vzi += g.inv_esum * (Gz - bG * v0z);
}

// Poincare-invariant transverse relative four-momentum squared q_{T,12}^2 = -(u1 - u2)^2 + [(u1 - u2).(u1 + u2)]^2 / (u1 + u2)^2 >= 0
// (where u_i^mu = p_i^mu / B_i) and its exact analytical momentum gradient d(q_{T,12}^2)/dp_1 for canonical velocities & Jacobians.
template <typename T>
HD_INLINE T eval_qmd_md_q2_and_grad(T B1, T E1, T px1, T py1, T pz1,
                                    T B2, T E2, T px2, T py2, T pz2,
                                    bool covariant_md,
                                    T& dq2_dpx1, T& dq2_dpy1, T& dq2_dpz1) {
    const T inv_B1 = T(1) / B1, inv_B2 = T(1) / B2;
    const T u1x = px1 * inv_B1, u1y = py1 * inv_B1, u1z = pz1 * inv_B1;
    const T u2x = px2 * inv_B2, u2y = py2 * inv_B2, u2z = pz2 * inv_B2;
    const T dux = u1x - u2x, duy = u1y - u2y, duz = u1z - u2z;
    const T du2 = dux * dux + duy * duy + duz * duz;
    if (!covariant_md) {
        const T two_iB1 = T(2) * inv_B1;
        dq2_dpx1 = two_iB1 * dux;
        dq2_dpy1 = two_iB1 * duy;
        dq2_dpz1 = two_iB1 * duz;
        return du2;
    }
    const T e1 = E1 * inv_B1, e2 = E2 * inv_B2;
    const T sux = u1x + u2x, suy = u1y + u2y, suz = u1z + u2z;
    const T se = e1 + e2;
    const T inv_se = T(1) / ((se > T(1.0e-9)) ? se : T(1.0e-9));
    // Cancellation-free FP32 invariant mass-per-baryon squared: e^2 - |u|^2 = (e - |u|)(e + |u|)
    const T u1_mag = std::sqrt(u1x * u1x + u1y * u1y + u1z * u1z);
    const T u2_mag = std::sqrt(u2x * u2x + u2y * u2y + u2z * u2z);
    const T mb1_2 = (e1 > u1_mag) ? ((e1 - u1_mag) * (e1 + u1_mag)) : T(0);
    const T mb2_2 = (e2 > u2_mag) ? ((e2 - u2_mag) * (e2 + u2_mag)) : T(0);
    const T dm2 = mb1_2 - mb2_2;
    const T du_su = dux * sux + duy * suy + duz * suz;
    const T de = (dm2 + du_su) * inv_se;
    const T e_dot_u = e1 * e2 - (u1x * u2x + u1y * u2y + u1z * u2z);
    const T s_u_raw = mb1_2 + mb2_2 + T(2) * ((e_dot_u > T(0)) ? e_dot_u : T(0));
    const T s_u = (s_u_raw > T(1.0e-8)) ? s_u_raw : T(1.0e-8);
    const T su2 = sux * sux + suy * suy + suz * suz;
    const T inv_se2 = inv_se * inv_se;
    const T qT2_raw = du2 - (du_su * (du_su + T(2) * dm2)) * inv_se2 + (dm2 * dm2 * su2) * (inv_se2 / s_u);
    const T inv_E1 = T(1) / ((E1 > T(1.0e-9)) ? E1 : T(1.0e-9));
    const T v1x = px1 * inv_E1, v1y = py1 * inv_E1, v1z = pz1 * inv_E1;
    const T r = dm2 / s_u;
    const T r2 = r * r;
    const T two_iB1 = T(2) * inv_B1;
    dq2_dpx1 = two_iB1 * ((dux - de * v1x) - r2 * (se * v1x - sux));
    dq2_dpy1 = two_iB1 * ((duy - de * v1y) - r2 * (se * v1y - suy));
    dq2_dpz1 = two_iB1 * ((duz - de * v1z) - r2 * (se * v1z - suz));
    return (qT2_raw > T(0)) ? qT2_raw : T(0);
}

// Unified host/device Gaussian overlap exponent cutoff (exp(-12) ~ 6.1e-6)
inline constexpr double QMD_GAUSS_CUT_EXP = 12.0;

template <typename T>
HD_INLINE T min_image_delta(T d, T L, BoundaryMode bmode) {
    if (bmode != BoundaryMode::PeriodicBox) return d;
    const T half = T(0.5) * L;
    if (d >  half) d -= L;
    else if (d < -half) d += L;
    return d;
}

HD_INLINE Real baryon_t3_iso(int sp_id) {
    Real wp = Real(0), wn = Real(0);
    get_effective_pn_weights(sp_id, wp, wn);
    return wn - wp;
}

// Local Skyrme energy per baryon e_sk(u) [GeV] and density derivative de_sk/du [GeV] for 2-term, 4-term, step/u^5, or direct cs2-peak EoS.
template <typename T>
HD_INLINE T eval_qmd_skyrme_e_per_baryon(T u, const QmdEosParams& eos) {
    if (!eos.enabled || u <= T(0)) return T(0);
    if (eos.cs2_peak_mode && u > T(1)) {
        constexpr int N = QmdEosParams::CS2_TAB_N;
        const T u_max = static_cast<T>(QmdEosParams::CS2_U_MAX);
        const T du = (u_max - T(1)) / static_cast<T>(N - 1);
        if (u >= u_max) {
            return static_cast<T>(eos.cs2_e_tab[N - 1]) + static_cast<T>(eos.cs2_de_tab[N - 1]) * (u - u_max);
        }
        const T pos = (u - T(1)) / du;
        int idx = static_cast<int>(pos);
        if (idx < 0) idx = 0;
        if (idx >= N - 1) idx = N - 2;
        const T t = pos - static_cast<T>(idx);
        const T t2 = t * t, t3 = t2 * t;
        const T e0 = static_cast<T>(eos.cs2_e_tab[idx]);
        const T e1 = static_cast<T>(eos.cs2_e_tab[idx + 1]);
        const T d0 = static_cast<T>(eos.cs2_de_tab[idx]) * du;
        const T d1 = static_cast<T>(eos.cs2_de_tab[idx + 1]) * du;
        return (T(2) * t3 - T(3) * t2 + T(1)) * e0
             + (t3 - T(2) * t2 + t) * d0
             + (T(-2) * t3 + T(3) * t2) * e1
             + (t3 - t2) * d1;
    }
    if (eos.conformal_uc > 1.05 && u > static_cast<T>(eos.conformal_uc)) {
        const T uc = static_cast<T>(eos.conformal_uc);
        const T mN = static_cast<T>(phys::MASS_NUCLEON_AVG);
        const T e_conf = static_cast<T>(eos.conf_a_gev) * std::cbrt(u) + static_cast<T>(eos.conf_b_gev) / u - mN;
        const T e_kmp_lin = static_cast<T>(eos.conf_ek_c) + static_cast<T>(eos.conf_dek_c) * (u - uc);
        return e_conf - e_kmp_lin;
    }
    const T sig = static_cast<T>(eos.sigma_exp);
    T e = T(0.5) * static_cast<T>(eos.A_sk_gev) * u +
          (static_cast<T>(eos.B_sk_gev) / (sig + T(1))) * std::pow(u, sig) +
          (static_cast<T>(eos.C_sk_gev) / T(3)) * (u * u) +
          T(0.25) * static_cast<T>(eos.D_sk_gev) * (u * u * u);
    if (eos.step_A_gev != 0.0 && eos.step_wt > 1.0e-6) {
        const T wt = static_cast<T>(eos.step_wt);
        const T ut = static_cast<T>(eos.step_ut);
        const T z = (u - ut) / wt;
        const T z0 = -ut / wt;
        const T sp = (z > T(30)) ? z : ((z < T(-30)) ? T(0) : std::log(T(1) + std::exp(z)));
        const T sp0 = (z0 < T(-30)) ? T(0) : std::log(T(1) + std::exp(z0));
        e += static_cast<T>(eos.step_A_gev) * wt * (sp - sp0);
    }
    if (eos.c5_sk_gev != 0.0) {
        const T u2 = u * u;
        e += static_cast<T>(eos.c5_sk_gev) * (u2 * u2 * u);
    }
    return e;
}

template <typename T>
HD_INLINE T eval_qmd_skyrme_de_du(T u, const QmdEosParams& eos) {
    if (!eos.enabled) return T(0);
    const T us = (u > T(1.0e-10)) ? u : T(1.0e-10);
    if (eos.cs2_peak_mode && us > T(1)) {
        constexpr int N = QmdEosParams::CS2_TAB_N;
        const T u_max = static_cast<T>(QmdEosParams::CS2_U_MAX);
        const T du = (u_max - T(1)) / static_cast<T>(N - 1);
        if (us >= u_max) {
            return static_cast<T>(eos.cs2_de_tab[N - 1]);
        }
        const T pos = (us - T(1)) / du;
        int idx = static_cast<int>(pos);
        if (idx < 0) idx = 0;
        if (idx >= N - 1) idx = N - 2;
        const T t = pos - static_cast<T>(idx);
        const T t2 = t * t;
        const T e0 = static_cast<T>(eos.cs2_e_tab[idx]);
        const T e1 = static_cast<T>(eos.cs2_e_tab[idx + 1]);
        const T d0 = static_cast<T>(eos.cs2_de_tab[idx]);
        const T d1 = static_cast<T>(eos.cs2_de_tab[idx + 1]);
        return ((T(6) * t2 - T(6) * t) / du) * (e0 - e1)
             + (T(3) * t2 - T(4) * t + T(1)) * d0
             + (T(3) * t2 - T(2) * t) * d1;
    }
    if (eos.conformal_uc > 1.05 && us > static_cast<T>(eos.conformal_uc)) {
        const T de_conf = (static_cast<T>(eos.conf_a_gev) / T(3)) * std::pow(us, T(-2) / T(3))
                        - static_cast<T>(eos.conf_b_gev) / (us * us);
        return de_conf - static_cast<T>(eos.conf_dek_c);
    }
    const T sig = static_cast<T>(eos.sigma_exp);
    T de = T(0.5) * static_cast<T>(eos.A_sk_gev) +
           static_cast<T>(eos.B_sk_gev) * (sig / (sig + T(1))) * std::pow(us, sig - T(1)) +
           (T(2) / T(3)) * static_cast<T>(eos.C_sk_gev) * us +
           T(0.75) * static_cast<T>(eos.D_sk_gev) * (us * us);
    if (eos.step_A_gev != 0.0 && eos.step_wt > 1.0e-6) {
        const T z = (us - static_cast<T>(eos.step_ut)) / static_cast<T>(eos.step_wt);
        const T sigm = (z > T(30)) ? T(1) : ((z < T(-30)) ? T(0) : (T(1) / (T(1) + std::exp(-z))));
        de += static_cast<T>(eos.step_A_gev) * sigm;
    }
    if (eos.c5_sk_gev != 0.0) {
        const T u2 = us * us;
        de += T(5) * static_cast<T>(eos.c5_sk_gev) * (u2 * u2);
    }
    return de;
}

// Excess nonlinear Skyrme pressure P_sk,corr = rho_0 u (u de_sk/du - e_sk) [GeV/fm^3] for covariant HCGF T^{mu nu}.
template <typename T>
HD_INLINE T eval_qmd_skyrme_pressure_corr(T u, const QmdEosParams& eos) {
    if (!eos.enabled || u <= T(0)) return T(0);
    const T rho0 = static_cast<T>(eos.rho0_fm3);
    return rho0 * u * (u * eval_qmd_skyrme_de_du(u, eos) - eval_qmd_skyrme_e_per_baryon(u, eos));
}

// Exact Hugenholtz-Van Hove & spectator-rearrangement Skyrme pair+environment insertion energy [GeV]:
//   Delta V_sk = B_a e_sk(u_a) + B_b e_sk(u_b) + B_a u_{a,env} e'_sk(u_{a,env}) + B_b u_{b,env} e'_sk(u_{b,env})
// Properties:
//   1. Exact single-nucleon HVH potential U_sk(u) = e_sk(u) + u e'_sk(u) = A u + B u^sig + C u^2 + D u^3 for (B_a=1, B_b=0);
//   2. Exact 2-body limit A_sk (B_a u_{a,env} + B_b u_{b,env} + B_a B_b r_ab) for linear Skyrme (B_sk=C_sk=D_sk=0);
//   3. Exact 1 <-> 2 resonance formation/decay cancellation when B_a + B_b = B_R at fixed CM coordinate.
template <typename T>
HD_INLINE T eval_qmd_skyrme_pair_env_pot(T Ba, T ua_env, T Bb, T ub_env, T r_ab, const QmdEosParams& eos) {
    if (!eos.enabled) return T(0);
    const T ua = ua_env + ((Bb > T(0)) ? (Bb * r_ab) : T(0));
    const T ub = ub_env + ((Ba > T(0)) ? (Ba * r_ab) : T(0));
    T pot = T(0);
    if (Ba > T(0)) {
        pot += Ba * eval_qmd_skyrme_e_per_baryon(ua, eos);
        if (ua_env > T(1.0e-10)) pot += Ba * ua_env * eval_qmd_skyrme_de_du(ua_env, eos);
    }
    if (Bb > T(0)) {
        pot += Bb * eval_qmd_skyrme_e_per_baryon(ub, eos);
        if (ub_env > T(1.0e-10)) pot += Bb * ub_env * eval_qmd_skyrme_de_du(ub_env, eos);
    }
    return pot;
}

HD_INLINE Real eval_gprime_skyrme(Real rho_t, const QmdEosParams& eos) {
    if (!eos.enabled) return Real(0);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    return inv_rho0 * eval_qmd_skyrme_de_du(rho_t * inv_rho0, eos);
}

// Smooth C^infinity density-power or 3-term extended symmetry factor phi(u) and d(phi)/du
template <typename T>
HD_INLINE T eval_sym_phi(T u, double gamma_sym) {
    if (std::fabs(gamma_sym - 1.0) <= 1.0e-9) return T(1);
    constexpr T eps2 = T(2.5e-5);  // eps_u = 0.005 (8e-4 fm^-3): smooth at vacuum, 1.0000125 at rho_0
    return std::pow(u * u + eps2, T(0.5 * (gamma_sym - 1.0)));
}

template <typename T>
HD_INLINE T eval_sym_dphi_du(T u, double gamma_sym) {
    if (std::fabs(gamma_sym - 1.0) <= 1.0e-9) return T(0);
    constexpr T eps2 = T(2.5e-5);
    const T r2 = u * u + eps2;
    return T(gamma_sym - 1.0) * u * std::pow(r2, T(0.5 * (gamma_sym - 3.0)));
}

template <typename T>
HD_INLINE T eval_sym_phi(T u, const QmdEosParams& eos) {
    if (eos.extended_sym) {
        constexpr T eps2 = T(2.5e-5);
        return static_cast<T>(eos.a1_sym) +
               static_cast<T>(eos.a32_sym) * std::pow(u * u + eps2, T(0.25)) +
               static_cast<T>(eos.a2_sym) * u;
    }
    return eval_sym_phi(u, eos.gamma_sym);
}

template <typename T>
HD_INLINE T eval_sym_dphi_du(T u, const QmdEosParams& eos) {
    if (eos.extended_sym) {
        constexpr T eps2 = T(2.5e-5);
        return static_cast<T>(0.5 * eos.a32_sym) * u * std::pow(u * u + eps2, T(-0.75)) +
               static_cast<T>(eos.a2_sym);
    }
    return eval_sym_dphi_du(u, eos.gamma_sym);
}

// Lorentz-invariant pair-CM Gaussian overlap density (normalized to int d^3r rho_coll == 1 in any frame)
HD_INLINE Real eval_qmd_pair_cm_overlap(Real dx, Real dy, Real dz,
                                        const FourVector& p1, const FourVector& p2,
                                        Real inv_4Lc, Real norm_Lc) {
    const Real r2_lab = dx * dx + dy * dy + dz * dz;
    const Real esum = p1.t + p2.t;
    if (esum <= Real(1.0e-9)) return norm_Lc * std::exp(-r2_lab * inv_4Lc);
    const Real inv_e = Real(1) / esum;
    const Real bx = (p1.x + p2.x) * inv_e, by = (p1.y + p2.y) * inv_e, bz = (p1.z + p2.z) * inv_e;
    const Real b2 = bx * bx + by * by + bz * bz;
    const Real one_m_b2 = (b2 < Real(0.9990)) ? (Real(1) - b2) : Real(0.0010);
    const Real gam12 = Real(1) / std::sqrt(one_m_b2);
    const Real b_dot_r = bx * dx + by * dy + bz * dz;
    const Real r2_cm = r2_lab + (gam12 * gam12) * (b_dot_r * b_dot_r);
    if (r2_cm * inv_4Lc > Real(16)) return Real(0);
    return gam12 * norm_Lc * std::exp(-r2_cm * inv_4Lc);
}

// Gaussian wavepacket pair Coulomb potential & force coefficient
template <typename T>
HD_INLINE T qmd_coulomb_pot(T qij, T r2, T kappa) {
    constexpr T two_inv_sqrt_pi = T(1.1283791670955125739);
    if (r2 > T(1.0e-6)) {
        const T r = std::sqrt(r2);
        return qij * std::erf(kappa * r) / r;
    }
    return qij * (two_inv_sqrt_pi * kappa);
}

HD_INLINE void qmd_coulomb_pot_and_force(Real qij, Real r2, Real kappa, Real& out_vcoul_half, Real& out_fc) {
    constexpr Real two_inv_sqrt_pi = static_cast<Real>(1.1283791670955125739);
    if (r2 > Real(1.0e-6)) {
        const Real r = std::sqrt(r2), s = kappa * r, erfs = std::erf(s);
        out_vcoul_half = Real(0.5) * qij * erfs / r;
        out_fc = qij * (erfs - two_inv_sqrt_pi * s * std::exp(-s * s)) / (r2 * r);
    } else {
        out_vcoul_half = Real(0.5) * qij * (two_inv_sqrt_pi * kappa);
        out_fc = qij * (Real(2.0 / 3.0) * two_inv_sqrt_pi * kappa * kappa * kappa);
    }
}

HD_FUNC Real qmd_single_formation_majorant_fm2(int id1, int id2, const FourVector& p1, const FourVector& p2,
                                               Real sqrt_s, const ReactionKernelFlags& rxn_cfg,
                                               const SpectralNormTable& norms, bool use_med_xs, int& out_res,
                                               Real u_sel = Real(-1), Real* out_w_sel = nullptr) {
    out_res = -1;
    if (out_w_sel) *out_w_sel = Real(0);
    if (!rxn_cfg.enable_resonance_2to1_and_decays) return Real(0);
    const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
    if (sp1.is_excited || sp2.is_excited) return Real(0);
    const int B_tot = sp1.baryon_num + sp2.baryon_num, Z_tot = sp1.charge + sp2.charge;

    int cands[18];
    int nc = 0;
    if (B_tot == 1 && Z_tot >= -1 && Z_tot <= 2) {
        cands[nc++] = DELTA_MINUS + (Z_tot + 1);
    } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 2 && Z_tot >= 0 && Z_tot <= 2) {
        cands[nc++] = D_STAR_NN + Z_tot;
    } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 4) {
        if (Z_tot == 2)      { for (int r = HE4_2021; r <= HE4_2989; ++r) cands[nc++] = r; }
        else if (Z_tot == 1) { const int rs[4] = {H4_RES, H4_1M_350, H4_0M_527, H4_1M_602}; for (int k = 0; k < 4; ++k) cands[nc++] = rs[k]; }
        else if (Z_tot == 3) { const int rs[4] = {LI4_RES, LI4_1M_439, LI4_0M_615, LI4_1M_692}; for (int k = 0; k < 4; ++k) cands[nc++] = rs[k]; }
    } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 5) {
        if (Z_tot == 2)      { const int rs[3] = {HE5_GS, HE5_127, HE5_1684}; for (int k = 0; k < 3; ++k) cands[nc++] = rs[k]; }
        else if (Z_tot == 3) { const int rs[3] = {LI5_GS, LI5_149, LI5_1687}; for (int k = 0; k < 3; ++k) cands[nc++] = rs[k]; }
    } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 6 && Z_tot == 3) {
        const int rs[3] = {LI6_219, LI6_431, LI6_565};
        for (int k = 0; k < 3; ++k) cands[nc++] = rs[k];
    }
    if (nc == 0) return Real(0);

    Real cw[18];
    Real w_sum = Real(0);
#if defined(__CUDA_ARCH__)
    #pragma unroll 1
#endif
    for (int i = 0; i < nc; ++i) {
        const Real wi = use_med_xs ? formation_in_medium_majorant_fm2(id1, id2, p1, p2, sqrt_s, cands[i], norms)
                                   : formation_vmoller_sigma_fm2(id1, id2, p1, p2, sqrt_s, cands[i], norms);
        cw[i] = wi;
        if (wi > Real(0)) {
            if (out_res < 0) { out_res = cands[i]; if (out_w_sel) *out_w_sel = wi; }
            w_sum += wi;
        }
    }
    if (w_sum <= Real(0)) { out_res = -1; return Real(0); }
    if (nc > 1 && u_sel >= Real(0)) {
        const Real tgt = u_sel * w_sum;
        Real acc = Real(0);
        for (int i = 0; i < nc; ++i) {
            if (cw[i] <= Real(0)) continue;
            acc += cw[i];
            out_res = cands[i];
            if (out_w_sel) *out_w_sel = cw[i];
            if (tgt <= acc) break;
        }
    }
    return w_sum;
}

// Exact 6D Gaussian Wigner / Slater-projector occupancy f_a in [0, 1] inside event e (host/device fallback)
HD_NOINLINE Real eval_wigner_pauli_host_or_dev(const QmdEnsembleView& v, int base, int n_e,
                                             int excl1, int excl2, int sp_id,
                                             Real rx, Real ry, Real rz, Real px, Real py, Real pz,
                                             Real width_L, const GridConfig& gcfg,
                                             int spin_sgn = +1, bool lorentz_on = false, bool antisym_on = false) {
    if (sp_id != PROTON && sp_id != NEUTRON) return Real(0);
    const Real pauli_L = (width_L > Real(2.15)) ? width_L : Real(2.15);
    const Real inv_2L = Real(1) / (Real(2) * pauli_L);
    const Real inv_hbar = Real(1) / static_cast<Real>(phys::HBARC);
    const Real two_L_hbar2 = (Real(2) * pauli_L) * inv_hbar * inv_hbar;
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const Real mN = static_cast<Real>(get_species_info(sp_id).pole_mass_gev);
    const Real E0 = std::sqrt(mN * mN + px * px + py * py + pz * pz);

    constexpr int K_MAX = 12;
    int top_k[K_MAX] = {};
    Real top_ov2[K_MAX] = {};
    int n_top = 0;

    Real f_sum = Real(0), tot_ov2 = Real(0);
    for (int k = 0; k < n_e; ++k) {
        if (k == excl1 || k == excl2) continue;
        const int idx = base + k;
        if (!v.active[idx] || v.species[idx] != sp_id) continue;
        if (antisym_on && v.spin != nullptr && ((v.spin[idx] >= 0 ? +1 : -1) != (spin_sgn >= 0 ? +1 : -1))) continue;
        const Real dx = min_image_delta(rx - v.x[idx], lx, gcfg.boundary);
        const Real dy = min_image_delta(ry - v.y[idx], ly, gcfg.boundary);
        const Real dz = min_image_delta(rz - v.z[idx], lz, gcfg.boundary);
        Real r2 = dx * dx + dy * dy + dz * dz;
        const Real dpx = px - v.px[idx], dpy = py - v.py[idx], dpz = pz - v.pz[idx];
        Real p2 = dpx * dpx + dpy * dpy + dpz * dpz;
        if (lorentz_on) {
            const Real Ek = std::sqrt(mN * mN + v.px[idx] * v.px[idx] + v.py[idx] * v.py[idx] + v.pz[idx] * v.pz[idx]);
            const Real inv_es = Real(1) / (E0 + Ek);
            const Real bx = (px + v.px[idx]) * inv_es, by = (py + v.py[idx]) * inv_es, bz = (pz + v.pz[idx]) * inv_es;
            const Real b2 = bx * bx + by * by + bz * bz;
            const Real gam2 = Real(1) / ((b2 < Real(0.995)) ? (Real(1) - b2) : Real(0.005));
            const Real br = bx * dx + by * dy + bz * dz;
            r2 += gam2 * br * br;
            const Real dE = E0 - Ek;
            const Real p4 = p2 - dE * dE;
            if (p4 > Real(0)) p2 = p4;
        }
        if (r2 * inv_2L > Real(12)) continue;
        const Real arg = r2 * inv_2L + p2 * two_L_hbar2;
        if (arg < Real(12)) {
            f_sum += (antisym_on ? Real(8) : Real(4)) * std::exp(-arg);
        }
        if (antisym_on && arg < Real(16)) {
            const Real ov2 = std::exp(Real(-0.5) * arg);
            tot_ov2 += ov2;
            int pos = n_top;
            if (n_top < K_MAX) ++n_top;
            else if (ov2 > top_ov2[K_MAX - 1]) pos = K_MAX - 1;
            else pos = -1;
            if (pos >= 0) {
                while (pos > 0 && ov2 > top_ov2[pos - 1]) {
                    top_ov2[pos] = top_ov2[pos - 1];
                    top_k[pos] = top_k[pos - 1];
                    --pos;
                }
                top_ov2[pos] = ov2;
                top_k[pos] = k;
            }
        }
    }
    if (!antisym_on) return (f_sum < Real(1)) ? f_sum : Real(1);
    if (n_top == 0) return Real(0);

    Real rk_x[K_MAX], rk_y[K_MAX], rk_z[K_MAX], br[K_MAX], bi[K_MAX];
    const Real inv_8L = Real(1) / (Real(8) * pauli_L);
    const Real half_L_hbar2 = Real(0.5) * pauli_L * inv_hbar * inv_hbar;
    Real core_ov2_sum = Real(0);
    for (int m = 0; m < n_top; ++m) {
        const int idxm = base + top_k[m];
        const Real dx = min_image_delta(v.x[idxm] - rx, lx, gcfg.boundary);
        const Real dy = min_image_delta(v.y[idxm] - ry, ly, gcfg.boundary);
        const Real dz = min_image_delta(v.z[idxm] - rz, lz, gcfg.boundary);
        rk_x[m] = dx; rk_y[m] = dy; rk_z[m] = dz;
        core_ov2_sum += top_ov2[m];
        const Real amp = std::sqrt(top_ov2[m]);
        const Real ph = Real(0.5) * inv_hbar * ((v.px[idxm] + px) * dx + (v.py[idxm] + py) * dy + (v.pz[idxm] + pz) * dz);
        br[m] = amp * std::cos(ph);
        bi[m] = amp * std::sin(ph);
    }
    Real Lr[K_MAX][K_MAX] = {}, Li[K_MAX][K_MAX] = {}, yr[K_MAX] = {}, yi[K_MAX] = {};
    Real f_core = Real(0);
    for (int m = 0; m < n_top; ++m) {
        const int idxm = base + top_k[m];
        for (int j = 0; j < m; ++j) {
            const int idxj = base + top_k[j];
            const Real drx = rk_x[m] - rk_x[j], dry = rk_y[m] - rk_y[j], drz = rk_z[m] - rk_z[j];
            const Real dpx = v.px[idxm] - v.px[idxj], dpy = v.py[idxm] - v.py[idxj], dpz = v.pz[idxm] - v.pz[idxj];
            Real r2_mj = drx * drx + dry * dry + drz * drz;
            Real p2_mj = dpx * dpx + dpy * dpy + dpz * dpz;
            if (lorentz_on) {
                const Real Em = std::sqrt(mN * mN + v.px[idxm] * v.px[idxm] + v.py[idxm] * v.py[idxm] + v.pz[idxm] * v.pz[idxm]);
                const Real Ej = std::sqrt(mN * mN + v.px[idxj] * v.px[idxj] + v.py[idxj] * v.py[idxj] + v.pz[idxj] * v.pz[idxj]);
                const Real inv_es = Real(1) / (Em + Ej);
                const Real bx = (v.px[idxm] + v.px[idxj]) * inv_es, by = (v.py[idxm] + v.py[idxj]) * inv_es, bz = (v.pz[idxm] + v.pz[idxj]) * inv_es;
                const Real b2 = bx * bx + by * by + bz * bz;
                const Real gam2 = Real(1) / ((b2 < Real(0.995)) ? (Real(1) - b2) : Real(0.005));
                const Real br_d = bx * drx + by * dry + bz * drz;
                r2_mj += gam2 * br_d * br_d;
                const Real dE = Em - Ej;
                const Real p4 = p2_mj - dE * dE;
                if (p4 > Real(0)) p2_mj = p4;
            }
            const Real amp = std::exp(-r2_mj * inv_8L - p2_mj * half_L_hbar2);
            const Real ph = Real(0.5) * inv_hbar * ((v.px[idxm] + v.px[idxj]) * drx + (v.py[idxm] + v.py[idxj]) * dry + (v.pz[idxm] + v.pz[idxj]) * drz);
            Real sr = amp * std::cos(ph), si = amp * std::sin(ph);
            for (int p = 0; p < j; ++p) {
                sr -= (Lr[m][p] * Lr[j][p] + Li[m][p] * Li[j][p]);
                si -= (Li[m][p] * Lr[j][p] - Lr[m][p] * Li[j][p]);
            }
            Lr[m][j] = sr / Lr[j][j];
            Li[m][j] = si / Lr[j][j];
        }
        Real diag = Real(1.0005);
        for (int p = 0; p < m; ++p) diag -= (Lr[m][p] * Lr[m][p] + Li[m][p] * Li[m][p]);
        Lr[m][m] = std::sqrt((diag > Real(1.0e-5)) ? diag : Real(1.0e-5));
        Real sr = br[m], si = bi[m];
        for (int p = 0; p < m; ++p) {
            sr -= (Lr[m][p] * yr[p] - Li[m][p] * yi[p]);
            si -= (Lr[m][p] * yi[p] + Li[m][p] * yr[p]);
        }
        yr[m] = sr / Lr[m][m];
        yi[m] = si / Lr[m][m];
        f_core += yr[m] * yr[m] + yi[m] * yi[m];
    }
    const Real tail_ov2 = (tot_ov2 > core_ov2_sum) ? (tot_ov2 - core_ov2_sum) : Real(0);
    Real f_tot = f_core + tail_ov2;
    if (gcfg.boundary != BoundaryMode::PeriodicBox && n_top >= 3 && f_sum > f_tot) f_tot = f_sum;
    return (f_tot < Real(1)) ? f_tot : Real(1);
}

// Evaluate MDI + symmetry + Coulomb pair-plus-environment potential for candidate (sp_a, r_a, p_a) and (sp_b, r_b, p_b)
HD_NOINLINE Real eval_pair_env_potential_gev(const QmdEnsembleView& v, int base, int n_e,
                                           int excl1, int excl2,
                                           int sp_a, Real xa, Real ya, Real za, Real pxa, Real pya, Real pza,
                                           int sp_b, Real xb, Real yb, Real zb, Real pxb, Real pyb, Real pzb,
                                           Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                           Real Ea_override = Real(-1), Real Eb_override = Real(-1)) {
    if (!eos.is_active()) return Real(0);
    const SpeciesInfo ia = get_species_info(sp_a);
    const SpeciesInfo ib = (sp_b >= 0) ? get_species_info(sp_b) : SpeciesInfo{};
    const Real Ba = static_cast<Real>(ia.baryon_num), Bb = (sp_b >= 0) ? static_cast<Real>(ib.baryon_num) : Real(0);
    const Real Za = static_cast<Real>(ia.charge),     Zb = (sp_b >= 0) ? static_cast<Real>(ib.charge)     : Real(0);
    const Real t3a = baryon_t3_iso(sp_a),             t3b = (sp_b >= 0) ? baryon_t3_iso(sp_b)             : Real(0);

    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real kappa = std::sqrt(inv_4L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real c_md_iso_r0 = static_cast<Real>(eos.C_md_iso_gev) * inv_rho0;
    const Real s_pot_r0 = static_cast<Real>(eos.S_pot_gev) * inv_rho0;
    const Real s_sym_r0 = Real(2) * s_pot_r0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const Real c_sur_r0 = static_cast<Real>(eos.g_sur_gev_fm2) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.has_md();
    const Real vp0 = static_cast<Real>(eos.V_pauli_gev);
    const Real alpha_r = Real(1) / (Real(2) * static_cast<Real>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const Real alpha_p = Real(1) / (Real(2) * static_cast<Real>(eos.p0_pauli_gev * eos.p0_pauli_gev));
    const int spin_a = (excl1 >= 0 && excl1 < n_e && v.spin) ? ((v.spin[base + excl1] < 0) ? -1 : +1) : +1;
    const int spin_b = (excl2 >= 0 && excl2 < n_e && v.spin) ? ((v.spin[base + excl2] < 0) ? -1 : +1) : -spin_a;

    const Real ma_eff = (excl1 >= 0 && excl1 < n_e && v.species[base + excl1] == sp_a)
        ? v.mass[base + excl1] : static_cast<Real>(ia.pole_mass_gev);
    const Real mb_eff = (sp_b >= 0)
        ? ((excl2 >= 0 && excl2 < n_e && v.species[base + excl2] == sp_b) ? v.mass[base + excl2] : static_cast<Real>(ib.pole_mass_gev))
        : Real(0);
    const Real Ea = (Ea_override > Real(0)) ? Ea_override
                  : ((Ba > Real(0)) ? std::sqrt(ma_eff * ma_eff + pxa * pxa + pya * pya + pza * pza) : Real(0));
    const Real Eb = (Eb_override > Real(0)) ? Eb_override
                  : ((sp_b >= 0 && Bb > Real(0)) ? std::sqrt(mb_eff * mb_eff + pxb * pxb + pyb * pyb + pzb * pzb) : Real(0));

    const bool ddep_md = eos.has_density_dep_md();
    Real ua_md = Real(1), ub_md = Real(1);
    if (ddep_md) {
        Real ra_e = Real(0), rb_e = Real(0), rab_0 = Real(0);
        auto ov_r = [&](Real B1, Real E1, Real x1, Real y1, Real z1, Real px1, Real py1, Real pz1,
                        Real B2, Real E2, Real x2, Real y2, Real z2, Real px2, Real py2, Real pz2) -> Real {
            if (B1 <= Real(0) || B2 <= Real(0)) return Real(0);
            const Real dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
            const Real dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
            const Real dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
            const auto lg = eval_lorentz_pair_geom(dx, dy, dz, E1, px1, py1, pz1, E2, px2, py2, pz2, eos.lorentz_wavepackets);
            return (lg.r2_eff * inv_4L < Real(QMD_GAUSS_CUT_EXP)) ? (norm_L * std::exp(-lg.r2_eff * inv_4L)) : Real(0);
        };
        if (sp_b >= 0) rab_0 = ov_r(Ba, Ea, xa, ya, za, pxa, pya, pza, Bb, Eb, xb, yb, zb, pxb, pyb, pzb);
        for (int k = 0; k < n_e; ++k) {
            if (k == excl1 || k == excl2 || !v.active[base + k]) continue;
            const int idx = base + k;
            const Real Bk = static_cast<Real>(get_species_info(v.species[idx]).baryon_num);
            if (Bk <= Real(0)) continue;
            ra_e += Bk * ov_r(Ba, Ea, xa, ya, za, pxa, pya, pza, Bk, v.E[idx], v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx]);
            if (sp_b >= 0) rb_e += Bk * ov_r(Bb, Eb, xb, yb, zb, pxb, pyb, pzb, Bk, v.E[idx], v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx]);
        }
        ua_md = (ra_e + ((sp_b >= 0) ? (Bb * rab_0) : Real(0))) * inv_rho0;
        ub_md = (sp_b >= 0) ? ((rb_e + Ba * rab_0) * inv_rho0) : Real(0);
    }

    auto pair_v = [&](int sp1, int sgn1, Real B1, Real t1, Real Z1, Real E1, Real x1, Real y1, Real z1, Real px1, Real py1, Real pz1, Real u1_md,
                      int sp2, int sgn2, Real B2, Real t2, Real Z2, Real E2, Real x2, Real y2, Real z2, Real px2, Real py2, Real pz2, Real u2_md,
                      Real& rij_out) -> Real {
        rij_out = Real(0);
        const Real dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const Real dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const Real dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        const auto lg = eval_lorentz_pair_geom(dx, dy, dz, E1, px1, py1, pz1, E2, px2, py2, pz2, eos.lorentz_wavepackets);
        const Real r2 = lg.r2_eff;
        Real u_tot = Real(0);
        if ((eos.enabled || c_sur_r0 != Real(0)) && B1 > Real(0) && B2 > Real(0) && r2 * inv_4L < Real(QMD_GAUSS_CUT_EXP)) {
            const Real rij = norm_L * std::exp(-r2 * inv_4L);
            rij_out = rij;
            if (eos.enabled) {
                if (!nonlin_sym) u_tot += s_sym_r0 * t1 * t2 * rij;
                if (use_md) {
                    Real gx_d = Real(0), gy_d = Real(0), gz_d = Real(0);
                    const Real q2 = eval_qmd_md_q2_and_grad(B1, E1, px1, py1, pz1, B2, E2, px2, py2, pz2,
                                                            eos.covariant_md, gx_d, gy_d, gz_d);
                    Real L_pair = Real(1) / (Real(1) + q2 * inv_lam2);
                    if (ddep_md) {
                        Real p1 = Real(1), dp1 = Real(0), il1 = inv_lam2, dil1 = Real(0);
                        Real p2 = Real(1), dp2 = Real(0), il2 = inv_lam2, dil2 = Real(0);
                        eval_qmd_md_density_factors(u1_md, eos, p1, dp1, il1, dil1);
                        eval_qmd_md_density_factors(u2_md, eos, p2, dp2, il2, dil2);
                        L_pair = Real(0.5) * (p1 / (Real(1) + q2 * il1) + p2 / (Real(1) + q2 * il2));
                    }
                    u_tot += (c_md_r0 * B1 * B2 + c_md_iso_r0 * t1 * t2) * rij * L_pair;
                }
            }
            if (c_sur_r0 != Real(0)) {
                u_tot += c_sur_r0 * (B1 * B2) * (Real(3) * inv_2L - r2 * inv_2L * inv_2L) * rij;
            }
        }
        if (eos.pauli_potential_enabled && (sp1 == PROTON || sp1 == NEUTRON) && sp1 == sp2 && sgn1 == sgn2 && r2 * alpha_r < Real(14)) {
            Real gx_d = Real(0), gy_d = Real(0), gz_d = Real(0);
            const Real pq2 = eval_qmd_md_q2_and_grad(Real(1), E1, px1, py1, pz1, Real(1), E2, px2, py2, pz2,
                                                     eos.covariant_md, gx_d, gy_d, gz_d);
            const Real arg_p = r2 * alpha_r + pq2 * alpha_p;
            if (arg_p < Real(14)) u_tot += vp0 * std::exp(-arg_p);
        }
        if (eos.coulomb_enabled && Z1 != Real(0) && Z2 != Real(0)) {
            u_tot += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
        return u_tot;
    };

    Real pot = Real(0), rho_a_env = Real(0), rho_b_env = Real(0), rij_ab = Real(0);
    Real rho3_a_env = Real(0), rho3_b_env = Real(0), sym_k_env = Real(0);
    const Real tb_eff = (sp_b >= 0) ? t3b : Real(0);
    if (sp_b >= 0) {
        pot += pair_v(sp_a, spin_a, Ba, t3a, Za, Ea, xa, ya, za, pxa, pya, pza, ua_md,
                      sp_b, spin_b, Bb, t3b, Zb, Eb, xb, yb, zb, pxb, pyb, pzb, ub_md, rij_ab);
    }
    for (int k = 0; k < n_e; ++k) {
        if (k == excl1 || k == excl2) continue;
        const int idx = base + k;
        if (!v.active[idx]) continue;
        const int spk = v.species[idx];
        const int spink = (v.spin && v.spin[idx] < 0) ? -1 : +1;
        const SpeciesInfo ik = get_species_info(spk);
        const Real Bk = static_cast<Real>(ik.baryon_num), Zk = static_cast<Real>(ik.charge);
        if (Bk == Real(0) && Zk == Real(0)) continue;
        const Real t3k = baryon_t3_iso(spk);
        const Real uk_md = (v.rho_tilde != nullptr) ? (v.rho_tilde[idx] * inv_rho0) : Real(1);
        Real rij_ak = Real(0), rij_bk = Real(0);
        pot += pair_v(sp_a, spin_a, Ba, t3a, Za, Ea, xa, ya, za, pxa, pya, pza, ua_md,
                      spk, spink, Bk, t3k, Zk, v.E[idx], v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx], uk_md, rij_ak);
        rho_a_env += Bk * rij_ak;
        rho3_a_env += t3k * rij_ak;
        if (sp_b >= 0) {
            pot += pair_v(sp_b, spin_b, Bb, t3b, Zb, Eb, xb, yb, zb, pxb, pyb, pzb, ub_md,
                          spk, spink, Bk, t3k, Zk, v.E[idx], v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx], uk_md, rij_bk);
            rho_b_env += Bk * rij_bk;
            rho3_b_env += t3k * rij_bk;
        }
        if (nonlin_sym && Bk > Real(0)) {
            sym_k_env += s_pot_r0 * t3k * eval_sym_phi(uk_md, eos) * (t3a * rij_ak + tb_eff * rij_bk);
        }
    }
    if (nonlin_sym) {
        const Real ua = (rho_a_env + ((sp_b >= 0) ? (Bb * rij_ab) : Real(0))) * inv_rho0;
        const Real ub = (sp_b >= 0) ? ((rho_b_env + Ba * rij_ab) * inv_rho0) : Real(0);
        pot += sym_k_env + s_pot_r0 * t3a * eval_sym_phi(ua, eos) * (rho3_a_env + tb_eff * rij_ab);
        if (sp_b >= 0 && Bb > Real(0)) {
            pot += s_pot_r0 * tb_eff * eval_sym_phi(ub, eos) * (rho3_b_env + t3a * rij_ab);
        }
    }
    if (eos.enabled) {
        const Real ua_env = rho_a_env * inv_rho0;
        const Real ub_env = (sp_b >= 0) ? (rho_b_env * inv_rho0) : Real(0);
        const Real r_ab = (sp_b >= 0) ? (rij_ab * inv_rho0) : Real(0);
        pot += eval_qmd_skyrme_pair_env_pot(Ba, ua_env, (sp_b >= 0) ? Bb : Real(0), ub_env, r_ab, eos);
    }
    return pot;
}

// Solve 1D CM momentum q_out so E_a(q) + E_b(q) + V_env(q) == omega_target inside event e
HD_NOINLINE bool solve_qmd_2body_momenta(const QmdEnsembleView& v, int base, int n_e, int excl1, int excl2,
                                       int sp_a, Real ma, Real xa, Real ya, Real za,
                                       int sp_b, Real mb, Real xb, Real yb, Real zb,
                                       Real Pxt, Real Pyt, Real Pzt,
                                       Real nx, Real ny, Real nz, Real q_vac, Real omega_target,
                                       Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                       FourVector& pa_out, FourVector& pb_out,
                                       Real* out_q_med = nullptr, Real* out_jac_ratio = nullptr) {
    const Real P2 = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const bool use_md = eos.has_md();
    const SpeciesInfo ia = get_species_info(sp_a), ib = get_species_info(sp_b);
    const Real Ba = static_cast<Real>(ia.baryon_num), Bb = static_cast<Real>(ib.baryon_num);
    const Real Za = static_cast<Real>(ia.charge), Zb = static_cast<Real>(ib.charge);
    const Real t3a = baryon_t3_iso(sp_a), t3b = baryon_t3_iso(sp_b);

    // Precompute q-independent Coulomb + symmetry energy ONCE
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real kappa = std::sqrt(inv_4L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real c_md_iso_r0 = static_cast<Real>(eos.C_md_iso_gev) * inv_rho0;
    const Real s_pot_r0 = static_cast<Real>(eos.S_pot_gev) * inv_rho0;
    const Real s_sym_r0 = Real(2) * s_pot_r0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const Real c_sur_r0 = static_cast<Real>(eos.g_sur_gev_fm2) * inv_rho0;
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());

    Real v_const = Real(0), w_ab_md = Real(0);

    auto accum_static = [&](Real B1, Real t1, Real Z1, Real x1, Real y1, Real z1,
                            Real B2, Real t2, Real Z2, Real x2, Real y2, Real z2, Real& rij_out) {
        rij_out = Real(0);
        const Real dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const Real dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const Real dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        const Real r2 = dx * dx + dy * dy + dz * dz;
        if ((eos.enabled || c_sur_r0 != Real(0)) && B1 > Real(0) && B2 > Real(0) && r2 * inv_4L < Real(QMD_GAUSS_CUT_EXP)) {
            rij_out = norm_L * std::exp(-r2 * inv_4L);
            if (eos.enabled && !nonlin_sym) v_const += s_sym_r0 * t1 * t2 * rij_out;
            if (c_sur_r0 != Real(0)) v_const += c_sur_r0 * (B1 * B2) * (Real(3) * inv_2L - r2 * inv_2L * inv_2L) * rij_out;
        }
        if (eos.coulomb_enabled && Z1 != Real(0) && Z2 != Real(0)) {
            v_const += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
    };

    if (eos.is_active()) {
        Real rij_ab = Real(0), rho_a_env = Real(0), rho_b_env = Real(0);
        Real rho3_a_env = Real(0), rho3_b_env = Real(0), sym_k_env = Real(0);
        accum_static(Ba, t3a, Za, xa, ya, za, Bb, t3b, Zb, xb, yb, zb, rij_ab);
        if (use_md && Ba > Real(0) && Bb > Real(0)) w_ab_md = (c_md_r0 * Ba * Bb + c_md_iso_r0 * t3a * t3b) * rij_ab;

        for (int k = 0; k < n_e; ++k) {
            if (k == excl1 || k == excl2) continue;
            const int idx = base + k;
            if (!v.active[idx]) continue;
            const int spk = v.species[idx];
            const SpeciesInfo ik = get_species_info(spk);
            const Real Bk = static_cast<Real>(ik.baryon_num), Zk = static_cast<Real>(ik.charge);
            if (Bk == Real(0) && Zk == Real(0)) continue;
            const Real t3k = baryon_t3_iso(spk);
            Real r_ak = Real(0), r_bk = Real(0);
            accum_static(Ba, t3a, Za, xa, ya, za, Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], r_ak);
            accum_static(Bb, t3b, Zb, xb, yb, zb, Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], r_bk);
            if (eos.enabled && Bk > Real(0)) {
                rho_a_env += Bk * r_ak; rho_b_env += Bk * r_bk;
            }
            if (nonlin_sym && Bk > Real(0)) {
                rho3_a_env += t3k * r_ak; rho3_b_env += t3k * r_bk;
                const Real uk = (v.rho_tilde != nullptr) ? (v.rho_tilde[idx] * inv_rho0) : Real(1);
                sym_k_env += s_pot_r0 * t3k * eval_sym_phi(uk, eos) * (t3a * r_ak + t3b * r_bk);
            }
        }
        if (nonlin_sym) {
            const Real ua = (rho_a_env + Bb * rij_ab) * inv_rho0;
            const Real ub = (rho_b_env + Ba * rij_ab) * inv_rho0;
            v_const += sym_k_env;
            if (Ba > Real(0)) v_const += s_pot_r0 * t3a * eval_sym_phi(ua, eos) * (rho3_a_env + t3b * rij_ab);
            if (Bb > Real(0)) v_const += s_pot_r0 * t3b * eval_sym_phi(ub, eos) * (rho3_b_env + t3a * rij_ab);
        }
        if (eos.enabled && !eos.lorentz_wavepackets) {
            const Real ua_env = rho_a_env * inv_rho0, ub_env = rho_b_env * inv_rho0, r_ab = rij_ab * inv_rho0;
            v_const += eval_qmd_skyrme_pair_env_pot(Ba, ua_env, Bb, ub_env, r_ab, eos);
        }
    }

    const bool use_full_pot = (eos.lorentz_wavepackets && (eos.enabled || eos.coulomb_enabled || c_sur_r0 != Real(0))) ||
                              eos.pauli_potential_enabled || eos.has_density_dep_md();
    auto eval_q = [&](Real q, FourVector& pa, FourVector& pb) -> Real {
        const Real ea_cm = std::sqrt(ma * ma + q * q), eb_cm = std::sqrt(mb * mb + q * q);
        const Real m_inv = ea_cm + eb_cm, Et = std::sqrt(m_inv * m_inv + P2);
        const Real gam = Et / m_inv;
        const Real bx = (Et > Real(0)) ? (Pxt / Et) : Real(0);
        const Real by = (Et > Real(0)) ? (Pyt / Et) : Real(0);
        const Real bz = (Et > Real(0)) ? (Pzt / Et) : Real(0);
        pa = lorentz_boost_from_cm(ma, ea_cm,  q * nx,  q * ny,  q * nz, bx, by, bz, gam);
        pb = lorentz_boost_from_cm(mb, eb_cm, -q * nx, -q * ny, -q * nz, bx, by, bz, gam);
        if (use_full_pot) {
            return pa.t + pb.t + eval_pair_env_potential_gev(
                v, base, n_e, excl1, excl2, sp_a, xa, ya, za, pa.x, pa.y, pa.z,
                sp_b, xb, yb, zb, pb.x, pb.y, pb.z, width_L, eos, gcfg, pa.t, pb.t);
        }
        Real e_tot = pa.t + pb.t + v_const;
        if (use_md) {
            Real gx_d = Real(0), gy_d = Real(0), gz_d = Real(0);
            if (w_ab_md != Real(0)) {
                const Real q2 = eval_qmd_md_q2_and_grad(Ba, pa.t, pa.x, pa.y, pa.z, Bb, pb.t, pb.x, pb.y, pb.z,
                                                        eos.covariant_md, gx_d, gy_d, gz_d);
                e_tot += w_ab_md / (Real(1) + q2 * inv_lam2);
            }
            for (int k = 0; k < n_e; ++k) {
                if (k == excl1 || k == excl2) continue;
                const int idx = base + k;
                if (!v.active[idx]) continue;
                const int spk = v.species[idx];
                const Real Bk = static_cast<Real>(get_species_info(spk).baryon_num);
                if (Bk <= Real(0)) continue;
                const Real t3k = baryon_t3_iso(spk);
                if (Ba > Real(0)) {
                    const Real dx = min_image_delta(xa - v.x[idx], lx, gcfg.boundary);
                    const Real dy = min_image_delta(ya - v.y[idx], ly, gcfg.boundary);
                    const Real dz = min_image_delta(za - v.z[idx], lz, gcfg.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 * inv_4L < Real(10)) {
                        const Real q2 = eval_qmd_md_q2_and_grad(Ba, pa.t, pa.x, pa.y, pa.z,
                                                                Bk, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                                                                eos.covariant_md, gx_d, gy_d, gz_d);
                        e_tot += ((c_md_r0 * Ba * Bk + c_md_iso_r0 * t3a * t3k) * norm_L * std::exp(-r2 * inv_4L)) / (Real(1) + q2 * inv_lam2);
                    }
                }
                if (Bb > Real(0)) {
                    const Real dx = min_image_delta(xb - v.x[idx], lx, gcfg.boundary);
                    const Real dy = min_image_delta(yb - v.y[idx], ly, gcfg.boundary);
                    const Real dz = min_image_delta(zb - v.z[idx], lz, gcfg.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 * inv_4L < Real(10)) {
                        const Real q2 = eval_qmd_md_q2_and_grad(Bb, pb.t, pb.x, pb.y, pb.z,
                                                                Bk, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                                                                eos.covariant_md, gx_d, gy_d, gz_d);
                        e_tot += ((c_md_r0 * Bb * Bk + c_md_iso_r0 * t3b * t3k) * norm_L * std::exp(-r2 * inv_4L)) / (Real(1) + q2 * inv_lam2);
                    }
                }
            }
        }
        return e_tot;
    };

    if (!use_md && !use_full_pot) {
        // Closed-form exact solution when potential is momentum-independent!
        const Real E_kin_target = omega_target - v_const;
        const Real s_eff = E_kin_target * E_kin_target - P2;
        if (E_kin_target <= Real(0) || s_eff <= (ma + mb) * (ma + mb) + Real(1.0e-8)) return false;
        const Real q_exact = two_body_p_cm(std::sqrt(s_eff), ma, mb);
        if (q_exact <= Real(0)) return false;
        eval_q(q_exact, pa_out, pb_out);
        if (out_q_med != nullptr) *out_q_med = q_exact;
        if (out_jac_ratio != nullptr) *out_jac_ratio = Real(1);
        return true;
    }

    Real q_fin = Real(0);
    if (!mf_detail::illinois_solve_q_1d([&](Real q) { return eval_q(q, pa_out, pb_out) - omega_target; }, q_vac, q_fin)) {
        return false;
    }
    if (out_q_med != nullptr) *out_q_med = q_fin;
    if (out_jac_ratio != nullptr) {
        Real Mab = Real(0), dEkin_dq = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
        mf_detail::two_body_dp_dq(ma, mb, Pxt, Pyt, Pzt, nx, ny, nz, q_fin, Mab, dEkin_dq, gx, gy, gz);
        if (use_full_pot) {
            const Real dq = std::max(Real(5.0e-4), Real(2.0e-3) * q_fin);
            const Real q_lo = std::max(Real(1.0e-6), q_fin - dq), q_hi = q_fin + dq;
            FourVector pa_t{}, pb_t{};
            const Real dOmega_dq = (eval_q(q_hi, pa_t, pb_t) - eval_q(q_lo, pa_t, pb_t)) / (q_hi - q_lo);
            *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, dOmega_dq - dEkin_dq);
            return true;
        }
        Real dUmd_dq = Real(0);
        if (w_ab_md != Real(0)) {
            Real gax = Real(0), gay = Real(0), gaz = Real(0), gbx = Real(0), gby = Real(0), gbz = Real(0);
            const Real q2 = eval_qmd_md_q2_and_grad(Ba, pa_out.t, pa_out.x, pa_out.y, pa_out.z,
                                                    Bb, pb_out.t, pb_out.x, pb_out.y, pb_out.z,
                                                    eos.covariant_md, gax, gay, gaz);
            eval_qmd_md_q2_and_grad(Bb, pb_out.t, pb_out.x, pb_out.y, pb_out.z,
                                    Ba, pa_out.t, pa_out.x, pa_out.y, pa_out.z,
                                    eos.covariant_md, gbx, gby, gbz);
            const Real D = Real(1) + q2 * inv_lam2;
            dUmd_dq += -(w_ab_md * inv_lam2 / (D * D)) * ((gax - gbx) * gx + (gay - gby) * gy + (gaz - gbz) * gz);
        }
        for (int k = 0; k < n_e; ++k) {
            if (k == excl1 || k == excl2) continue;
            const int idx = base + k;
            if (!v.active[idx]) continue;
            const int spk = v.species[idx];
            const Real Bk = static_cast<Real>(get_species_info(spk).baryon_num);
            if (Bk <= Real(0)) continue;
            const Real t3k = baryon_t3_iso(spk);
            if (Ba > Real(0)) {
                const Real dx = min_image_delta(xa - v.x[idx], lx, gcfg.boundary);
                const Real dy = min_image_delta(ya - v.y[idx], ly, gcfg.boundary);
                const Real dz = min_image_delta(za - v.z[idx], lz, gcfg.boundary);
                const Real r2 = dx * dx + dy * dy + dz * dz;
                if (r2 * inv_4L < Real(10)) {
                    const Real wa = (c_md_r0 * Ba * Bk + c_md_iso_r0 * t3a * t3k) * norm_L * std::exp(-r2 * inv_4L);
                    Real gax = Real(0), gay = Real(0), gaz = Real(0);
                    const Real q2 = eval_qmd_md_q2_and_grad(Ba, pa_out.t, pa_out.x, pa_out.y, pa_out.z,
                                                            Bk, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                                                            eos.covariant_md, gax, gay, gaz);
                    const Real D = Real(1) + q2 * inv_lam2;
                    dUmd_dq += -(wa * inv_lam2 / (D * D)) * (gax * gx + gay * gy + gaz * gz);
                }
            }
            if (Bb > Real(0)) {
                const Real dx = min_image_delta(xb - v.x[idx], lx, gcfg.boundary);
                const Real dy = min_image_delta(yb - v.y[idx], ly, gcfg.boundary);
                const Real dz = min_image_delta(zb - v.z[idx], lz, gcfg.boundary);
                const Real r2 = dx * dx + dy * dy + dz * dz;
                if (r2 * inv_4L < Real(10)) {
                    const Real wb = (c_md_r0 * Bb * Bk + c_md_iso_r0 * t3b * t3k) * norm_L * std::exp(-r2 * inv_4L);
                    Real gbx = Real(0), gby = Real(0), gbz = Real(0);
                    const Real q2 = eval_qmd_md_q2_and_grad(Bb, pb_out.t, pb_out.x, pb_out.y, pb_out.z,
                                                            Bk, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                                                            eos.covariant_md, gbx, gby, gbz);
                    const Real D = Real(1) + q2 * inv_lam2;
                    dUmd_dq += +(wb * inv_lam2 / (D * D)) * (gbx * gx + gby * gy + gbz * gz);
                }
            }
        }
        *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, dUmd_dq);
    }
    return true;
}

// Compute pair total rate w_tot = v_moller * sigma_tot [fm^2] for QMD wavepacket pair
HD_FUNC Real compute_pair_wtot_fm2(int id1, Real m1, const FourVector& p1,
                                   int id2, Real m2, const FourVector& p2,
                                   const CrossSectionConfig& xs_cfg,
                                   const ReactionKernelFlags& rxn_cfg,
                                   const SpectralNormTable& norms,
                                   bool use_med_xs,
                                   PairKinematics& kin_out,
                                   Real rho_med_fm3 = Real(0)) {
    kin_out = compute_pair_kinematics(p1, m1, p2, m2);
    constexpr Real pcm_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-12);
    if (kin_out.p_cm <= pcm_eps || kin_out.v_moller <= pcm_eps) return Real(0);
    if (!rxn_cfg.enable_nuclear_clusters &&
        (get_species_info(id1).baryon_num >= 2 || get_species_info(id2).baryon_num >= 2)) {
        return Real(0);
    }

    constexpr Real EL_MED_MAJ = Real(1.65);
    const Real rho_el = use_med_xs ? rho_med_fm3 : Real(0);
    const Real w_el_vac = rxn_cfg.enable_elastic ? (kin_out.v_moller * elastic_cross_section_fm2(id1, id2, kin_out, xs_cfg, rho_el)) : Real(0);
    Real w_tot = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;
    if (rxn_cfg.enable_inelastic_2to2) {
        w_tot += scan_inelastic_2to2_majorants(id1, id2, p1, p2, kin_out.sqrt_s,
                                               rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                               rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms);
    }
    int dummy_res = -1;
    w_tot += qmd_single_formation_majorant_fm2(id1, id2, p1, p2, kin_out.sqrt_s, rxn_cfg, norms, use_med_xs, dummy_res);
    return w_tot;
}

// Execute an already-selected QMD pair reaction inside event e (slots k1, k2 relative to base)
HD_NOINLINE int commit_qmd_pair_reaction(QmdEnsembleView& v, int base, int n_e, int k1, int k2,
                                     Real w_tot_expected, const GridConfig& gcfg,
                                     const CrossSectionConfig& xs_cfg, const ReactionKernelFlags& rxn_cfg,
                                     const SpectralNormTable& norms, const QmdEosParams& eos,
                                     Real width_L, bool conserve_med_ec, bool pauli_on, bool antisym_on,
                                     PhiloxRng& rng, unsigned long long* d_pauli_blk) {
    const int idx1 = base + k1, idx2 = base + k2;
    if (!v.active[idx1] || !v.active[idx2]) return 0;

    const int id1 = v.species[idx1], id2 = v.species[idx2];
    const int spin1 = (v.spin && v.spin[idx1] < 0) ? -1 : +1;
    const int spin2 = (v.spin && v.spin[idx2] < 0) ? -1 : +1;
    const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
    const FourVector p1_in{v.E[idx1], v.px[idx1], v.py[idx1], v.pz[idx1]};
    const FourVector p2_in{v.E[idx2], v.px[idx2], v.py[idx2], v.pz[idx2]};
    const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
    if (kin.p_cm <= Real(1.0e-7) || kin.v_moller <= Real(1.0e-7)) return 0;

    const bool use_med_ec = conserve_med_ec && eos.is_active();
    const bool use_med_xs = rxn_cfg.in_medium_xs && use_med_ec;
    constexpr Real EL_MED_MAJ = Real(1.65);

    const Real rho_pair = (use_med_xs && v.rho_tilde) ? (Real(0.5) * (v.rho_tilde[idx1] + v.rho_tilde[idx2])) : Real(0);
    const Real w_el_vac = rxn_cfg.enable_elastic ? (kin.v_moller * elastic_cross_section_fm2(id1, id2, kin, xs_cfg, rho_pair)) : Real(0);
    const Real w_el = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;

    int inel_ch[24], inel_out3[24], inel_out4[24], n_inel = 0;
    Real inel_w[24];
    const Real w_inel_sum = rxn_cfg.enable_inelastic_2to2
        ? scan_inelastic_2to2_majorants(id1, id2, p1_in, p2_in, kin.sqrt_s,
                                        rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                        rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms,
                                        inel_ch, inel_out3, inel_out4, inel_w, &n_inel, 24)
        : Real(0);

    int form_res = -1;
    const Real w_form = qmd_single_formation_majorant_fm2(id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, norms, use_med_xs, form_res);

    const Real w_tot = w_el + w_inel_sum + w_form;
    if (w_tot <= Real(0)) return 0;
    (void)w_tot_expected;
    const Real sel = rng.uniform_real() * w_tot;

    const Real x1 = v.x[idx1], y1 = v.y[idx1], z1 = v.z[idx1];
    const Real x2 = v.x[idx2], y2 = v.y[idx2], z2 = v.z[idx2];
    const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
    const Real P2t = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const Real omega_in = use_med_ec
        ? (p1_in.t + p2_in.t + eval_pair_env_potential_gev(
              v, base, n_e, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
              id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg))
        : (p1_in.t + p2_in.t);

    auto check_pauli = [&](int s3, Real rx3, Real ry3, Real rz3, const FourVector& p3,
                           int s4, Real rx4, Real ry4, Real rz4, const FourVector& p4) -> bool {
        if (!pauli_on) return true;
        const Real f3 = eval_wigner_pauli_host_or_dev(v, base, n_e, k1, k2, s3, rx3, ry3, rz3, p3.x, p3.y, p3.z,
                                                      width_L, gcfg, spin1, eos.lorentz_wavepackets, antisym_on);
        const Real f4 = eval_wigner_pauli_host_or_dev(v, base, n_e, k1, k2, s4, rx4, ry4, rz4, p4.x, p4.y, p4.z,
                                                      width_L, gcfg, spin2, eos.lorentz_wavepackets, antisym_on);
        if (rng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) {
            if (d_pauli_blk) *d_pauli_blk += 1ULL;
            return false;
        }
        return true;
    };

    if (sel < w_el) {
        Real cos_theta = Real(0), phi = Real(0);
        sample_elastic_angles(id1, id2, kin, xs_cfg, rng, cos_theta, phi);
        FourVector p1_out{}, p2_out{};
        if (use_med_ec) {
            Real nx = Real(0), ny = Real(0), nz = Real(1);
            cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
            Real q_med = kin.p_cm, jac_ratio = Real(1);
            if (!solve_qmd_2body_momenta(
                    v, base, n_e, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                    Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in, width_L, eos, gcfg, p1_out, p2_out,
                    use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr)) {
                return 0;
            }
            if (use_med_xs) {
                const Real w_med_j = eval_2to2_elastic_med_weight(w_el_vac, m1, m2, kin.p_cm, kin.sqrt_s, q_med, jac_ratio);
                const Real w_hi = eval_urqmd_hi_weight(rho_pair, xs_cfg);
                const Real w_acc = (Real(1) - w_hi) * w_med_j + w_hi * w_el_vac;
                if (rng.uniform_real() * w_el >= w_acc) return 0;
            }
        } else {
            scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cos_theta, phi, p1_out, p2_out);
        }
        if (!check_pauli(id1, x1, y1, z1, p1_out, id2, x2, y2, z2, p2_out)) return 0;
        v.E[idx1] = p1_out.t; v.px[idx1] = p1_out.x; v.py[idx1] = p1_out.y; v.pz[idx1] = p1_out.z;
        v.E[idx2] = p2_out.t; v.px[idx2] = p2_out.x; v.py[idx2] = p2_out.y; v.pz[idx2] = p2_out.z;
        v.collided[idx1] = v.collided[idx2] = 1;
        return 1;
    }

    if (sel < w_el + w_inel_sum && n_inel > 0) {
        const Real target = sel - w_el;
        Real acc = Real(0);
        int chosen = n_inel - 1;
        for (int k = 0; k < n_inel; ++k) {
            acc += inel_w[k];
            if (target <= acc) { chosen = k; break; }
        }
        const int chosen_ch = inel_ch[chosen];
        const int out3 = inel_out3[chosen], out4 = inel_out4[chosen];
        const SpeciesInfo sp3 = get_species_info(out3), sp4 = get_species_info(out4);
        Real m3 = static_cast<Real>(sp3.pole_mass_gev), m4 = static_cast<Real>(sp4.pole_mass_gev);

        Real sigma_sym_med = Real(0), s_sym_sqrt = kin.sqrt_s;
        if (use_med_xs) {
            const BinaryInelasticChannel bch = get_inelastic_2to2_channel(chosen_ch);
            const Real ma0 = static_cast<Real>(get_species_info(bch.a).pole_mass_gev);
            const Real mb0 = static_cast<Real>(get_species_info(bch.b).pole_mass_gev);
            const Real mc0 = static_cast<Real>(get_species_info(bch.c).pole_mass_gev);
            const Real md0 = static_cast<Real>(get_species_info(bch.d).pole_mass_gev);
            const Real fa = ma0 / (ma0 + mb0), fb = Real(1) - fa;
            const Real fc = mc0 / (mc0 + md0), fd = Real(1) - fc;
            const Real u_ab0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, bch.a, x1, y1, z1, fa * Pxt, fa * Pyt, fa * Pzt,
                bch.b, x2, y2, z2, fb * Pxt, fb * Pyt, fb * Pzt, width_L, eos, gcfg);
            const Real u_cd0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, bch.c, x1, y1, z1, fc * Pxt, fc * Pyt, fc * Pzt,
                bch.d, x2, y2, z2, fd * Pxt, fd * Pyt, fd * Pzt, width_L, eos, gcfg);
            const Real e_sym = omega_in - Real(0.5) * (u_ab0 + u_cd0);
            const Real s_sym2 = e_sym * e_sym - P2t;
            if (e_sym <= Real(0) || s_sym2 <= Real(0)) return 0;
            s_sym_sqrt = std::sqrt(s_sym2);
            sigma_sym_med = inelastic_2to2_sigma_sym_fm2(chosen_ch, s_sym_sqrt, rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms);
            if (sigma_sym_med <= Real(0)) return 0;
            if (is_obe_delta_channel(chosen_ch)) {
                const Real u_med = std::min(Real(2.5), rho_pair / static_cast<Real>(eos.rho0_fm3));
                sigma_sym_med *= (Real(1) + Real(0.45) * u_med);
            }
        }

        Real s_avail_sqrt = kin.sqrt_s;
        if (use_med_ec && (sp3.is_excited || sp4.is_excited)) {
            const Real f3 = m3 / (m3 + m4), f4 = Real(1) - f3;
            const Real u0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, out3, x1, y1, z1, f3 * Pxt, f3 * Pyt, f3 * Pzt,
                out4, x2, y2, z2, f4 * Pxt, f4 * Pyt, f4 * Pzt, width_L, eos, gcfg);
            const Real ek = omega_in - u0 + (use_med_xs ? Real(0.008) : Real(0));
            const Real s_eff = ek * ek - P2t;
            if (ek <= Real(0) || s_eff <= Real(0)) return 0;
            s_avail_sqrt = std::sqrt(s_eff);
        }
        if (sp3.is_excited && !sp4.is_excited) {
            if (s_avail_sqrt <= resonance_min_mass(out3) + m4 + Real(1.0e-5)) return 0;
            m3 = sample_breit_wigner_2to2_mass(out3, s_avail_sqrt, m4, rng);
        } else if (!sp3.is_excited && sp4.is_excited) {
            if (s_avail_sqrt <= m3 + resonance_min_mass(out4) + Real(1.0e-5)) return 0;
            m4 = sample_breit_wigner_2to2_mass(out4, s_avail_sqrt, m3, rng);
        } else if (sp3.is_excited && sp4.is_excited) {
            if (!sample_double_breit_wigner_2to2_masses(out3, out4, s_avail_sqrt, norms, rng, m3, m4)) return 0;
        }

        const Real p_cm_out = two_body_p_cm(s_avail_sqrt, m3, m4);
        if (!use_med_ec && p_cm_out <= Real(0)) return 0;
        Real cos_theta = Real(0), phi = Real(0);
        sample_inelastic_angles(chosen_ch, s_sym_sqrt, rxn_cfg.inel_model, xs_cfg.angular_mode, rng, cos_theta, phi);
        FourVector p3_out{}, p4_out{};
        if (use_med_ec) {
            Real nx = Real(0), ny = Real(0), nz = Real(1);
            cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
            Real q_med = p_cm_out, jac_ratio = Real(1);
            if (!solve_qmd_2body_momenta(
                    v, base, n_e, k1, k2, out3, m3, x1, y1, z1, out4, m4, x2, y2, z2,
                    Pxt, Pyt, Pzt, nx, ny, nz, p_cm_out, omega_in, width_L, eos, gcfg, p3_out, p4_out,
                    use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr)) {
                return 0;
            }
            if (use_med_xs && rng.uniform_real() * inel_w[chosen] >=
                    eval_2to2_inel_med_weight(out3, out4, m3, m4, p1_in.t, p2_in.t, s_avail_sqrt,
                                              p_cm_out, q_med, jac_ratio, sigma_sym_med, norms)) {
                return 0;
            }
        } else {
            scatter_general_2to2(p1_in, p2_in, kin.sqrt_s, m3, m4, p_cm_out, cos_theta, phi, p3_out, p4_out);
        }
        if (!check_pauli(out3, x1, y1, z1, p3_out, out4, x2, y2, z2, p4_out)) return 0;

        v.species[idx1] = out3; v.mass[idx1] = m3;
        v.E[idx1] = p3_out.t; v.px[idx1] = p3_out.x; v.py[idx1] = p3_out.y; v.pz[idx1] = p3_out.z;
        v.species[idx2] = out4; v.mass[idx2] = m4;
        v.E[idx2] = p4_out.t; v.px[idx2] = p4_out.x; v.py[idx2] = p4_out.y; v.pz[idx2] = p4_out.z;
        v.collided[idx1] = v.collided[idx2] = 2;
        if (v.hcgf_grp && get_species_info(id1).baryon_num != sp3.baryon_num) {
            const std::int8_t tg = v.hcgf_grp[idx1];
            v.hcgf_grp[idx1] = v.hcgf_grp[idx2];
            v.hcgf_grp[idx2] = tg;
        }
        if (v.ever_dense) {
            const std::uint8_t ed = (v.ever_dense[idx1] || v.ever_dense[idx2]) ? 1 : 0;
            v.ever_dense[idx1] = v.ever_dense[idx2] = ed;
        }
        return 2;
    }

    if (form_res >= 0 && w_form > Real(0)) {
        Real w_form_sel = w_form;
        qmd_single_formation_majorant_fm2(
            id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, norms, use_med_xs, form_res,
            (sel - w_el - w_inel_sum) / w_form, &w_form_sel);
        if (form_res < 0 || w_form_sel <= Real(0)) return 0;
        const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
        // Place baryon+meson resonance at the baryon coordinate so Skyrme overlap densities stay exact
        Real rx = x1, ry = y1, rz = z1;
        if (sp1.baryon_num == 0 && sp2.baryon_num > 0) {
            rx = x2; ry = y2; rz = z2;
        } else if (sp1.baryon_num > 0 && sp2.baryon_num > 0) {
            const Real es = p1_in.t + p2_in.t;
            rx = (p1_in.t * x1 + p2_in.t * x2) / es;
            ry = (p1_in.t * y1 + p2_in.t * y2) / es;
            rz = (p1_in.t * z1 + p2_in.t * z2) / es;
        }
        Real E_R = p1_in.t + p2_in.t;
        if (use_med_ec) {
            const Real E_R0 = omega_in - eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), width_L, eos, gcfg, p1_in.t + p2_in.t);
            E_R = (E_R0 > Real(0))
                ? (omega_in - eval_pair_env_potential_gev(
                      v, base, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                      -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), width_L, eos, gcfg, E_R0))
                : E_R0;
        }
        const Real m_R_sq = E_R * E_R - P2t;
        const Real m_th = resonance_min_mass(form_res) + Real(1.0e-5);
        if (E_R <= Real(0) || m_R_sq <= m_th * m_th) return 0;
        const Real m_R_formed = std::sqrt(m_R_sq);
        if (use_med_xs) {
            const Real w_form_med = formation_in_medium_vmoller_sigma_fm2(
                id1, id2, p1_in, p2_in, kin.sqrt_s, m_R_formed, form_res, norms);
            if (rng.uniform_real() * w_form_sel >= w_form_med) return 0;
        }

        v.species[idx1] = form_res;
        v.mass[idx1] = m_R_formed;
        v.E[idx1] = E_R; v.px[idx1] = Pxt; v.py[idx1] = Pyt; v.pz[idx1] = Pzt;
        v.x[idx1] = rx; v.y[idx1] = ry; v.z[idx1] = rz;
        v.collided[idx1] = 3;
        if (v.hcgf_grp && sp1.baryon_num == 0 && sp2.baryon_num > 0) v.hcgf_grp[idx1] = v.hcgf_grp[idx2];
        if (v.ever_dense) v.ever_dense[idx1] = (v.ever_dense[idx1] || v.ever_dense[idx2]) ? 1 : 0;
        v.active[idx2] = 0;
        return 3;
    }
    return 0;
}

// Evaluate QMD forces, velocities, and potentials for a single event on CPU or fallback
HD_NOINLINE void eval_event_forces_host(QmdEnsembleView& v, int e, Real width_L,
                                    const QmdEosParams& eos, const GridConfig& gcfg) {
    const int base = e * v.stride, n_e = v.event_cnt[e];
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real kappa = std::sqrt(inv_4L);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real s_pot_r0 = static_cast<Real>(eos.S_pot_gev) * inv_rho0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real c_md_iso_r0 = static_cast<Real>(eos.C_md_iso_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.has_md();
    const Real c_sur_r0 = static_cast<Real>(eos.g_sur_gev_fm2) * inv_rho0;
    const Real vp0 = static_cast<Real>(eos.V_pauli_gev);
    const Real alpha_r = Real(1) / (Real(2) * static_cast<Real>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const Real alpha_p = Real(1) / (Real(2) * static_cast<Real>(eos.p0_pauli_gev * eos.p0_pauli_gev));
#ifndef __CUDA_ARCH__
    std::vector<Real> gp_host(static_cast<std::size_t>(std::max(1, n_e)), Real(0));
#endif

    for (int i = 0; i < n_e; ++i) {
        const int idx = base + i;
        if (!v.active[idx]) { v.rho_tilde[idx] = Real(0); continue; }
        const int spi = v.species[idx];
        const SpeciesInfo si = get_species_info(spi);
        if (!eos.enabled || si.baryon_num <= 0) { v.rho_tilde[idx] = Real(0); continue; }
        Real rt = Real(0), rt3 = Real(0);
        for (int j = 0; j < n_e; ++j) {
            const int jdx = base + j;
            if (j == i || !v.active[jdx]) continue;
            const int spj = v.species[jdx];
            const int bj = get_species_info(spj).baryon_num;
            if (bj <= 0) continue;
            const Real dx = min_image_delta(v.x[idx] - v.x[jdx], lx, gcfg.boundary);
            const Real dy = min_image_delta(v.y[idx] - v.y[jdx], ly, gcfg.boundary);
            const Real dz = min_image_delta(v.z[idx] - v.z[jdx], lz, gcfg.boundary);
            const auto lg = eval_lorentz_pair_geom(
                dx, dy, dz, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx], eos.lorentz_wavepackets);
            if (lg.r2_eff * inv_4L < Real(12)) {
                const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                rt += static_cast<Real>(bj) * rij;
                if (nonlin_sym) rt3 += baryon_t3_iso(spj) * rij;
            }
        }
        v.rho_tilde[idx] = rt;
#ifndef __CUDA_ARCH__
        Real gpi = eval_gprime_skyrme(rt, eos);
        if (nonlin_sym) {
            const Real Bi = static_cast<Real>(si.baryon_num);
            gpi += (s_pot_r0 * inv_rho0) * (baryon_t3_iso(spi) / Bi) * eval_sym_dphi_du(rt * inv_rho0, eos) * rt3;
        }
        gp_host[static_cast<std::size_t>(i)] = gpi;
#endif
    }
#ifndef __CUDA_ARCH__
    if (eos.has_density_dep_md()) {
        for (int i = 0; i < n_e; ++i) {
            const int idx = base + i;
            if (!v.active[idx]) continue;
            const int spi = v.species[idx];
            const Real Bi = static_cast<Real>(get_species_info(spi).baryon_num);
            if (Bi <= Real(0)) continue;
            const Real t3i = baryon_t3_iso(spi), ui = v.rho_tilde[idx] * inv_rho0;
            Real psi_i = Real(1), dpsi_i = Real(0), eta_i = inv_lam2, deta_i = Real(0);
            eval_qmd_md_density_factors(ui, eos, psi_i, dpsi_i, eta_i, deta_i);
            Real gp_md = Real(0);
            for (int j = 0; j < n_e; ++j) {
                const int jdx = base + j;
                if (j == i || !v.active[jdx]) continue;
                const int spj = v.species[jdx];
                const Real Bj = static_cast<Real>(get_species_info(spj).baryon_num);
                if (Bj <= Real(0)) continue;
                const Real dx = min_image_delta(v.x[idx] - v.x[jdx], lx, gcfg.boundary);
                const Real dy = min_image_delta(v.y[idx] - v.y[jdx], ly, gcfg.boundary);
                const Real dz = min_image_delta(v.z[idx] - v.z[jdx], lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                    v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx], eos.lorentz_wavepackets);
                if (lg.r2_eff * inv_4L >= Real(12)) continue;
                const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                Real gx_d = Real(0), gy_d = Real(0), gz_d = Real(0);
                const Real q2 = eval_qmd_md_q2_and_grad(
                    Bi, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                    Bj, v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx],
                    eos.covariant_md, gx_d, gy_d, gz_d);
                const Real Di = Real(1) + q2 * eta_i;
                const Real dL_du = dpsi_i / Di - (psi_i * q2 * deta_i) / (Di * Di);
                gp_md += (c_md_r0 * Bi * Bj + c_md_iso_r0 * t3i * baryon_t3_iso(spj)) * rij * dL_du;
            }
            gp_host[static_cast<std::size_t>(i)] += (Real(0.5) * inv_rho0 / Bi) * gp_md;
        }
    }
#endif

    auto eval_gp_dev = [&](int slot, int sp_s, Real B_s) -> Real {
        Real gp_v = eval_gprime_skyrme(v.rho_tilde[base + slot], eos);
        if (nonlin_sym && B_s > Real(0)) {
            const int s_idx = base + slot;
            Real rt3_s = Real(0);
            for (int m = 0; m < n_e; ++m) {
                const int mdx = base + m;
                if (m == slot || !v.active[mdx]) continue;
                const int spm = v.species[mdx];
                if (get_species_info(spm).baryon_num <= 0) continue;
                const Real dxm = min_image_delta(v.x[s_idx] - v.x[mdx], lx, gcfg.boundary);
                const Real dym = min_image_delta(v.y[s_idx] - v.y[mdx], ly, gcfg.boundary);
                const Real dzm = min_image_delta(v.z[s_idx] - v.z[mdx], lz, gcfg.boundary);
                const auto lgm = eval_lorentz_pair_geom(
                    dxm, dym, dzm, v.E[s_idx], v.px[s_idx], v.py[s_idx], v.pz[s_idx],
                    v.E[mdx], v.px[mdx], v.py[mdx], v.pz[mdx], eos.lorentz_wavepackets);
                if (lgm.r2_eff * inv_4L < Real(12)) {
                    rt3_s += baryon_t3_iso(spm) * (norm_L * std::exp(-lgm.r2_eff * inv_4L));
                }
            }
            gp_v += (s_pot_r0 * inv_rho0) * (baryon_t3_iso(sp_s) / B_s) *
                    eval_sym_dphi_du(v.rho_tilde[s_idx] * inv_rho0, eos) * rt3_s;
        }
        return gp_v;
    };

    for (int i = 0; i < n_e; ++i) {
        const int idx = base + i;
        if (!v.active[idx]) continue;
        const Real inv_E = Real(1) / v.E[idx];
        const Real v0x = v.px[idx] * inv_E, v0y = v.py[idx] * inv_E, v0z = v.pz[idx] * inv_E;
        Real vxi = v0x, vyi = v0y, vzi = v0z;
        Real fxi = Real(0), fyi = Real(0), fzi = Real(0), vnuc = Real(0), vcoul = Real(0);

        if (eos.is_active()) {
            const int spi = v.species[idx];
            const int spini = v.spin ? static_cast<int>(v.spin[idx]) : +1;
            const SpeciesInfo si = get_species_info(spi);
            const Real Bi = static_cast<Real>(si.baryon_num), Zi = static_cast<Real>(si.charge);
            const Real t3i = baryon_t3_iso(spi);
            const Real ui = v.rho_tilde[idx] * inv_rho0;
            const Real phi_i = nonlin_sym ? eval_sym_phi(ui, eos) : Real(1);
#ifndef __CUDA_ARCH__
            const Real gpi = (eos.enabled && Bi > Real(0)) ? gp_host[static_cast<std::size_t>(i)] : Real(0);
            (void)eval_gp_dev;
#else
            const Real gpi = (eos.enabled && Bi > Real(0)) ? eval_gp_dev(i, spi, Bi) : Real(0);
#endif
            const bool ddep_md = eos.has_density_dep_md();
            Real psi_i_md = Real(1), dpsi_i_md = Real(0), eta_i_md = inv_lam2, deta_i_md = Real(0);
            if (ddep_md && Bi > Real(0)) eval_qmd_md_density_factors(ui, eos, psi_i_md, dpsi_i_md, eta_i_md, deta_i_md);
            if (eos.enabled && Bi > Real(0) && ui > Real(0)) {
                vnuc += Bi * eval_qmd_skyrme_e_per_baryon(ui, eos);
            }

            for (int j = 0; j < n_e; ++j) {
                if (j == i) continue;
                const int jdx = base + j;
                if (!v.active[jdx]) continue;
                const int spj = v.species[jdx];
                const int spinj = v.spin ? static_cast<int>(v.spin[jdx]) : +1;
                const SpeciesInfo sj = get_species_info(spj);
                const Real Bj = static_cast<Real>(sj.baryon_num), Zj = static_cast<Real>(sj.charge);
                if (Bj == Real(0) && Zj == Real(0)) continue;

                const Real dx = min_image_delta(v.x[idx] - v.x[jdx], lx, gcfg.boundary);
                const Real dy = min_image_delta(v.y[idx] - v.y[jdx], ly, gcfg.boundary);
                const Real dz = min_image_delta(v.z[idx] - v.z[jdx], lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                    v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx], eos.lorentz_wavepackets);
                Real coeff_ln_rho = Real(0), coeff_r2 = Real(0);

                if ((eos.enabled || c_sur_r0 != Real(0)) && Bi > Real(0) && Bj > Real(0) && lg.r2_eff * inv_4L < Real(12)) {
                    const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                    Real f_pair = Real(0);
                    if (eos.enabled) {
#ifndef __CUDA_ARCH__
                        const Real gpj = gp_host[static_cast<std::size_t>(j)];
#else
                        const Real gpj = eval_gp_dev(j, spj, Bj);
#endif
                        const Real t3j = baryon_t3_iso(spj);
                        const Real phi_j = nonlin_sym ? eval_sym_phi(v.rho_tilde[jdx] * inv_rho0, eos) : Real(1);
                        const Real sym_ij = s_pot_r0 * t3i * t3j * (phi_i + phi_j);
                        f_pair += Bi * Bj * (gpi + gpj) + sym_ij;
                        vnuc += Real(0.5) * sym_ij * rij;
                        if (use_md) {
                            Real dq2_dx = Real(0), dq2_dy = Real(0), dq2_dz = Real(0);
                            const Real q2 = eval_qmd_md_q2_and_grad(
                                Bi, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                                Bj, v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx],
                                eos.covariant_md, dq2_dx, dq2_dy, dq2_dz);
                            const Real c_md_ij = c_md_r0 * (Bi * Bj) + c_md_iso_r0 * (t3i * t3j);
                            Real L_avg = Real(1) / (Real(1) + q2 * inv_lam2);
                            Real dL_dq2 = inv_lam2 * (L_avg * L_avg);
                            if (ddep_md) {
                                Real pj_f = Real(1), dpj_f = Real(0), ej_f = inv_lam2, dej_f = Real(0);
                                eval_qmd_md_density_factors(v.rho_tilde[jdx] * inv_rho0, eos, pj_f, dpj_f, ej_f, dej_f);
                                const Real Di = Real(1) + q2 * eta_i_md, Dj = Real(1) + q2 * ej_f;
                                L_avg  = Real(0.5) * (psi_i_md / Di + pj_f / Dj);
                                dL_dq2 = Real(0.5) * ((psi_i_md * eta_i_md) / (Di * Di) + (pj_f * ej_f) / (Dj * Dj));
                            }
                            f_pair += c_md_ij * L_avg;
                            vnuc += Real(0.5) * (c_md_ij * rij) * L_avg;
                            const Real md_gfac = (c_md_ij * rij) * dL_dq2;
                            vxi -= md_gfac * dq2_dx; vyi -= md_gfac * dq2_dy; vzi -= md_gfac * dq2_dz;
                        }
                    }
                    if (c_sur_r0 != Real(0)) {
                        const Real r2_4L2 = lg.r2_eff * inv_2L * inv_2L;
                        f_pair += c_sur_r0 * (Bi * Bj) * (Real(5) * inv_2L - r2_4L2);
                        vnuc += Real(0.5) * c_sur_r0 * (Bi * Bj) * (Real(3) * inv_2L - r2_4L2) * rij;
                    }
                    const Real fac = f_pair * rij * inv_2L;
                    fxi += fac * lg.deff_x; fyi += fac * lg.deff_y; fzi += fac * lg.deff_z;
                    coeff_ln_rho += f_pair * rij;
                }
                if (eos.pauli_potential_enabled && (spi == PROTON || spi == NEUTRON) && spi == spj && ((spini >= 0) == (spinj >= 0)) && lg.r2_eff * alpha_r < Real(14)) {
                    Real pgx = Real(0), pgy = Real(0), pgz = Real(0);
                    const Real pq2 = eval_qmd_md_q2_and_grad(
                        Real(1), v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                        Real(1), v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx],
                        eos.covariant_md, pgx, pgy, pgz);
                    const Real arg_p = lg.r2_eff * alpha_r + pq2 * alpha_p;
                    if (arg_p < Real(14)) {
                        const Real vp = vp0 * std::exp(-arg_p);
                        vnuc += Real(0.5) * vp;
                        const Real fp_r = Real(2) * alpha_r * vp, fp_p = alpha_p * vp;
                        fxi += fp_r * lg.deff_x; fyi += fp_r * lg.deff_y; fzi += fp_r * lg.deff_z;
                        vxi -= fp_p * pgx; vyi -= fp_p * pgy; vzi -= fp_p * pgz;
                        coeff_r2 -= alpha_r * vp;
                    }
                }
                if (eos.coulomb_enabled && Zi != Real(0) && Zj != Real(0)) {
                    Real vc_add = Real(0), fc = Real(0);
                    qmd_coulomb_pot_and_force(Zi * Zj * e2, lg.r2_eff, kappa, vc_add, fc);
                    vcoul += vc_add;
                    fxi += fc * lg.deff_x; fyi += fc * lg.deff_y; fzi += fc * lg.deff_z;
                    coeff_r2 -= Real(0.5) * fc;
                }
                if (eos.lorentz_wavepackets && (coeff_ln_rho != Real(0) || coeff_r2 != Real(0))) {
                    accum_lorentz_canonical_vel(lg, v0x, v0y, v0z, inv_2L, coeff_ln_rho, coeff_r2, vxi, vyi, vzi);
                }
            }
        }
        const Real v2_can = vxi * vxi + vyi * vyi + vzi * vzi;
        if (v2_can > Real(0.9990)) {
            const Real sc = std::sqrt(Real(0.9990) / v2_can);
            vxi *= sc; vyi *= sc; vzi *= sc;
        }
        v.vx[idx] = vxi; v.vy[idx] = vyi; v.vz[idx] = vzi;
        v.fx[idx] = fxi; v.fy[idx] = fyi; v.fz[idx] = fzi;
        v.v_nuc[idx] = vnuc; v.v_coul[idx] = vcoul;
    }
}

#if TRANSPORT_HAS_CUDA
// Shared-memory batched QMD force & velocity kernel: 1 CUDA block = 1 QMD event
template <int TPB = 256>
__global__ void qmd_forces_batched_kernel(QmdEnsembleView v, Real width_L,
                                          QmdEosParams eos, GridConfig gcfg) {
    const int e = blockIdx.x;
    if (e >= v.n_events) return;
    const int base = e * v.stride;
    const int n_e = v.event_cnt[e];
    if (n_e <= 0) return;

    __shared__ float sx[QMD_SHMEM_MAX], sy[QMD_SHMEM_MAX], sz[QMD_SHMEM_MAX];
    __shared__ float spx[QMD_SHMEM_MAX], spy[QMD_SHMEM_MAX], spz[QMD_SHMEM_MAX];
    __shared__ float sE[QMD_SHMEM_MAX], sgp[QMD_SHMEM_MAX];
    __shared__ std::int16_t ssp[QMD_SHMEM_MAX];

    const bool use_shmem = (n_e <= QMD_SHMEM_MAX);
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real kappa = std::sqrt(inv_4L);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real s_pot_r0 = static_cast<Real>(eos.S_pot_gev) * inv_rho0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real c_md_iso_r0 = static_cast<Real>(eos.C_md_iso_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.has_md();
    const Real c_sur_r0 = static_cast<Real>(eos.g_sur_gev_fm2) * inv_rho0;
    const Real vp0 = static_cast<Real>(eos.V_pauli_gev);
    const Real alpha_r = Real(1) / (Real(2) * static_cast<Real>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const Real alpha_p = Real(1) / (Real(2) * static_cast<Real>(eos.p0_pauli_gev * eos.p0_pauli_gev));

    if (!use_shmem) {
        if (threadIdx.x == 0) eval_event_forces_host(v, e, width_L, eos, gcfg);
        return;
    }

    for (int i = threadIdx.x; i < n_e; i += TPB) {
        const int idx = base + i;
        if (!v.active[idx]) {
            ssp[i] = -1; sE[i] = 1.0f; sgp[i] = 0.0f;
            sx[i] = sy[i] = sz[i] = spx[i] = spy[i] = spz[i] = 0.0f;
        } else {
            sx[i] = static_cast<float>(v.x[idx]); sy[i] = static_cast<float>(v.y[idx]); sz[i] = static_cast<float>(v.z[idx]);
            spx[i] = static_cast<float>(v.px[idx]); spy[i] = static_cast<float>(v.py[idx]); spz[i] = static_cast<float>(v.pz[idx]);
            sE[i] = static_cast<float>(v.E[idx]);
            ssp[i] = pack_ssp(v.species[idx], v.spin ? static_cast<int>(v.spin[idx]) : +1);
            sgp[i] = 0.0f;
        }
    }
    __syncthreads();

    // Pass 1: overlap density rho_tilde (with optional Lorentz-contracted pair-CM Gaussians) and g'(rho_tilde)
    if (eos.enabled) {
        for (int i = threadIdx.x; i < n_e; i += TPB) {
            const int spi = unpack_sp(ssp[i]);
            const int bi = (spi >= 0) ? get_species_info(spi).baryon_num : 0;
            if (bi <= 0) { v.rho_tilde[base + i] = Real(0); sgp[i] = 0.0f; continue; }
            const Real xi = sx[i], yi = sy[i], zi = sz[i];
            const Real Ei = sE[i], pxi = spx[i], pyi = spy[i], pzi = spz[i];
            Real rt = Real(0), rt3 = Real(0);
            for (int j = 0; j < n_e; ++j) {
                const int spj = unpack_sp(ssp[j]);
                if (j == i || spj < 0) continue;
                const int bj = get_species_info(spj).baryon_num;
                if (bj <= 0) continue;
                const Real dx = min_image_delta(xi - static_cast<Real>(sx[j]), lx, gcfg.boundary);
                const Real dy = min_image_delta(yi - static_cast<Real>(sy[j]), ly, gcfg.boundary);
                const Real dz = min_image_delta(zi - static_cast<Real>(sz[j]), lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, Ei, pxi, pyi, pzi,
                    static_cast<Real>(sE[j]), static_cast<Real>(spx[j]), static_cast<Real>(spy[j]), static_cast<Real>(spz[j]),
                    eos.lorentz_wavepackets);
                if (lg.r2_eff * inv_4L < Real(12)) {
                    const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                    rt += static_cast<Real>(bj) * rij;
                    if (nonlin_sym) rt3 += baryon_t3_iso(spj) * rij;
                }
            }
            v.rho_tilde[base + i] = rt;
            Real gpi = eval_gprime_skyrme(rt, eos);
            if (nonlin_sym) {
                gpi += (s_pot_r0 * inv_rho0) * (baryon_t3_iso(spi) / static_cast<Real>(bi)) *
                       eval_sym_dphi_du(rt * inv_rho0, eos) * rt3;
            }
            sgp[i] = static_cast<float>(gpi);
        }
        __syncthreads();

        // Pass 1b: exact 3-body density-rearrangement derivative g_i^MD for saturating / Lambda(u) MDI
        if (eos.has_density_dep_md()) {
            for (int i = threadIdx.x; i < n_e; i += TPB) {
                const int spi = unpack_sp(ssp[i]);
                const int bi = (spi >= 0) ? get_species_info(spi).baryon_num : 0;
                if (bi <= 0) continue;
                const Real Bi = static_cast<Real>(bi);
                const Real t3i = baryon_t3_iso(spi);
                const Real ui = v.rho_tilde[base + i] * inv_rho0;
                Real psi_i = Real(1), dpsi_i = Real(0), eta_i = inv_lam2, deta_i = Real(0);
                eval_qmd_md_density_factors(ui, eos, psi_i, dpsi_i, eta_i, deta_i);
                const Real xi = sx[i], yi = sy[i], zi = sz[i];
                const Real Ei = sE[i], pxi = spx[i], pyi = spy[i], pzi = spz[i];
                Real gp_md = Real(0);
                for (int j = 0; j < n_e; ++j) {
                    const int spj = unpack_sp(ssp[j]);
                    if (j == i || spj < 0) continue;
                    const int bj = get_species_info(spj).baryon_num;
                    if (bj <= 0) continue;
                    const Real Bj = static_cast<Real>(bj);
                    const Real dx = min_image_delta(xi - static_cast<Real>(sx[j]), lx, gcfg.boundary);
                    const Real dy = min_image_delta(yi - static_cast<Real>(sy[j]), ly, gcfg.boundary);
                    const Real dz = min_image_delta(zi - static_cast<Real>(sz[j]), lz, gcfg.boundary);
                    const Real Ej = static_cast<Real>(sE[j]), pxj = static_cast<Real>(spx[j]), pyj = static_cast<Real>(spy[j]), pzj = static_cast<Real>(spz[j]);
                    const auto lg = eval_lorentz_pair_geom(dx, dy, dz, Ei, pxi, pyi, pzi, Ej, pxj, pyj, pzj, eos.lorentz_wavepackets);
                    if (lg.r2_eff * inv_4L >= Real(12)) continue;
                    const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                    Real gx_d = Real(0), gy_d = Real(0), gz_d = Real(0);
                    const Real q2 = eval_qmd_md_q2_and_grad(Bi, Ei, pxi, pyi, pzi, Bj, Ej, pxj, pyj, pzj,
                                                            eos.covariant_md, gx_d, gy_d, gz_d);
                    const Real Di = Real(1) + q2 * eta_i;
                    const Real dL_du = dpsi_i / Di - (psi_i * q2 * deta_i) / (Di * Di);
                    gp_md += (c_md_r0 * Bi * Bj + c_md_iso_r0 * t3i * baryon_t3_iso(spj)) * rij * dL_du;
                }
                sgp[i] += static_cast<float>((Real(0.5) * inv_rho0 / Bi) * gp_md);
            }
            __syncthreads();
        }
    }

    // Pass 2: forces, MDI/Lorentz/Pauli canonical velocity renormalization, and exact potentials
    for (int i = threadIdx.x; i < n_e; i += TPB) {
        const int idx = base + i;
        const std::int16_t sspi_raw = ssp[i];
        if (sspi_raw < 0) continue;
        const Real Ei = v.E[idx];
        const Real inv_E = Real(1) / Ei;
        const Real v0x = v.px[idx] * inv_E, v0y = v.py[idx] * inv_E, v0z = v.pz[idx] * inv_E;
        Real vxi = v0x, vyi = v0y, vzi = v0z;
        Real fxi = Real(0), fyi = Real(0), fzi = Real(0), vnuc = Real(0), vcoul = Real(0);

        if (eos.is_active()) {
            const int spi = unpack_sp(sspi_raw);
            const SpeciesInfo si = get_species_info(spi);
            const Real Bi = static_cast<Real>(si.baryon_num), Zi = static_cast<Real>(si.charge);
            const Real t3i = baryon_t3_iso(spi), gpi = sgp[i];
            const Real xi = sx[i], yi = sy[i], zi = sz[i];
            const Real pxi = spx[i], pyi = spy[i], pzi = spz[i];
            const Real ui = (eos.enabled && Bi > Real(0)) ? (v.rho_tilde[idx] * inv_rho0) : Real(0);
            const Real phi_i = nonlin_sym ? eval_sym_phi(ui, eos) : Real(1);
            const bool ddep_md = eos.has_density_dep_md();
            Real psi_i_md = Real(1), dpsi_i_md = Real(0), eta_i_md = inv_lam2, deta_i_md = Real(0);
            if (ddep_md && Bi > Real(0)) eval_qmd_md_density_factors(ui, eos, psi_i_md, dpsi_i_md, eta_i_md, deta_i_md);
            if (eos.enabled && Bi > Real(0) && ui > Real(0)) {
                vnuc += Bi * eval_qmd_skyrme_e_per_baryon(ui, eos);
            }

            for (int j = 0; j < n_e; ++j) {
                const std::int16_t sspj_raw = ssp[j];
                if (j == i || sspj_raw < 0) continue;
                const int spj = unpack_sp(sspj_raw);
                const SpeciesInfo sj = get_species_info(spj);
                const Real Bj = static_cast<Real>(sj.baryon_num), Zj = static_cast<Real>(sj.charge);
                if (Bj == Real(0) && Zj == Real(0)) continue;

                const Real dx = min_image_delta(xi - static_cast<Real>(sx[j]), lx, gcfg.boundary);
                const Real dy = min_image_delta(yi - static_cast<Real>(sy[j]), ly, gcfg.boundary);
                const Real dz = min_image_delta(zi - static_cast<Real>(sz[j]), lz, gcfg.boundary);
                const Real Ej = static_cast<Real>(sE[j]), pxj = static_cast<Real>(spx[j]), pyj = static_cast<Real>(spy[j]), pzj = static_cast<Real>(spz[j]);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, Ei, pxi, pyi, pzi, Ej, pxj, pyj, pzj, eos.lorentz_wavepackets);
                Real coeff_ln_rho = Real(0), coeff_r2 = Real(0);

                if ((eos.enabled || c_sur_r0 != Real(0)) && Bi > Real(0) && Bj > Real(0) && lg.r2_eff * inv_4L < Real(12)) {
                    const Real rij = norm_L * std::exp(-lg.r2_eff * inv_4L);
                    Real f_pair = Real(0);
                    if (eos.enabled) {
                        const Real t3j = baryon_t3_iso(spj);
                        const Real phi_j = nonlin_sym ? eval_sym_phi(v.rho_tilde[base + j] * inv_rho0, eos) : Real(1);
                        const Real sym_ij = s_pot_r0 * t3i * t3j * (phi_i + phi_j);
                        f_pair += Bi * Bj * (gpi + static_cast<Real>(sgp[j])) + sym_ij;
                        vnuc += Real(0.5) * sym_ij * rij;
                        if (use_md) {
                            Real dq2_dx = Real(0), dq2_dy = Real(0), dq2_dz = Real(0);
                            const Real q2 = eval_qmd_md_q2_and_grad(
                                Bi, Ei, pxi, pyi, pzi, Bj, Ej, pxj, pyj, pzj,
                                eos.covariant_md, dq2_dx, dq2_dy, dq2_dz);
                            const Real c_md_ij = c_md_r0 * (Bi * Bj) + c_md_iso_r0 * (t3i * t3j);
                            Real L_avg = Real(1) / (Real(1) + q2 * inv_lam2);
                            Real dL_dq2 = inv_lam2 * (L_avg * L_avg);
                            if (ddep_md) {
                                Real pj_f = Real(1), dpj_f = Real(0), ej_f = inv_lam2, dej_f = Real(0);
                                eval_qmd_md_density_factors(v.rho_tilde[base + j] * inv_rho0, eos, pj_f, dpj_f, ej_f, dej_f);
                                const Real Di = Real(1) + q2 * eta_i_md, Dj = Real(1) + q2 * ej_f;
                                L_avg  = Real(0.5) * (psi_i_md / Di + pj_f / Dj);
                                dL_dq2 = Real(0.5) * ((psi_i_md * eta_i_md) / (Di * Di) + (pj_f * ej_f) / (Dj * Dj));
                            }
                            f_pair += c_md_ij * L_avg;
                            vnuc += Real(0.5) * (c_md_ij * rij) * L_avg;
                            const Real md_gfac = (c_md_ij * rij) * dL_dq2;
                            vxi -= md_gfac * dq2_dx; vyi -= md_gfac * dq2_dy; vzi -= md_gfac * dq2_dz;
                        }
                    }
                    if (c_sur_r0 != Real(0)) {
                        const Real r2_4L2 = lg.r2_eff * inv_2L * inv_2L;
                        f_pair += c_sur_r0 * (Bi * Bj) * (Real(5) * inv_2L - r2_4L2);
                        vnuc += Real(0.5) * c_sur_r0 * (Bi * Bj) * (Real(3) * inv_2L - r2_4L2) * rij;
                    }
                    const Real fac = f_pair * rij * inv_2L;
                    fxi += fac * lg.deff_x; fyi += fac * lg.deff_y; fzi += fac * lg.deff_z;
                    coeff_ln_rho += f_pair * rij;
                }
                if (eos.pauli_potential_enabled && (spi == PROTON || spi == NEUTRON) && sspi_raw == sspj_raw && lg.r2_eff * alpha_r < Real(14)) {
                    Real pgx = Real(0), pgy = Real(0), pgz = Real(0);
                    const Real pq2 = eval_qmd_md_q2_and_grad(
                        Real(1), Ei, pxi, pyi, pzi, Real(1), Ej, pxj, pyj, pzj,
                        eos.covariant_md, pgx, pgy, pgz);
                    const Real arg_p = lg.r2_eff * alpha_r + pq2 * alpha_p;
                    if (arg_p < Real(14)) {
                        const Real vp = vp0 * std::exp(-arg_p);
                        vnuc += Real(0.5) * vp;
                        const Real fp_r = Real(2) * alpha_r * vp, fp_p = alpha_p * vp;
                        fxi += fp_r * lg.deff_x; fyi += fp_r * lg.deff_y; fzi += fp_r * lg.deff_z;
                        vxi -= fp_p * pgx; vyi -= fp_p * pgy; vzi -= fp_p * pgz;
                        coeff_r2 -= alpha_r * vp;
                    }
                }
                if (eos.coulomb_enabled && Zi != Real(0) && Zj != Real(0)) {
                    Real vc_add = Real(0), fc = Real(0);
                    qmd_coulomb_pot_and_force(Zi * Zj * e2, lg.r2_eff, kappa, vc_add, fc);
                    vcoul += vc_add;
                    fxi += fc * lg.deff_x; fyi += fc * lg.deff_y; fzi += fc * lg.deff_z;
                    coeff_r2 -= Real(0.5) * fc;
                }
                if (eos.lorentz_wavepackets && (coeff_ln_rho != Real(0) || coeff_r2 != Real(0))) {
                    accum_lorentz_canonical_vel(lg, v0x, v0y, v0z, inv_2L, coeff_ln_rho, coeff_r2, vxi, vyi, vzi);
                }
            }
        }
        const Real v2_can = vxi * vxi + vyi * vyi + vzi * vzi;
        if (v2_can > Real(0.9990)) {
            const Real sc = std::sqrt(Real(0.9990) / v2_can);
            vxi *= sc; vyi *= sc; vzi *= sc;
        }
        v.vx[idx] = vxi; v.vy[idx] = vyi; v.vz[idx] = vzi;
        v.fx[idx] = fxi; v.fy[idx] = fyi; v.fz[idx] = fzi;
        v.v_nuc[idx] = vnuc; v.v_coul[idx] = vcoul;
    }
}

__global__ void qmd_advance_from_base_kernel(QmdEnsembleView v, const Real* x0, const Real* y0, const Real* z0,
                                             const Real* px0, const Real* py0, const Real* pz0,
                                             Real dt, GridConfig gcfg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;

    Real nx = x0[idx] + dt * v.vx[idx];
    Real ny = y0[idx] + dt * v.vy[idx];
    Real nz = z0[idx] + dt * v.vz[idx];
    if (gcfg.boundary == BoundaryMode::PeriodicBox) {
        nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
        ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
        nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
    }
    const Real npx = px0[idx] + dt * v.fx[idx];
    const Real npy = py0[idx] + dt * v.fy[idx];
    const Real npz = pz0[idx] + dt * v.fz[idx];
    const Real m = v.mass[idx];
    v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
    v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
    v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
}

__global__ void qmd_kick_or_drift_kernel(QmdEnsembleView v, Real dt_kick, Real dt_drift, GridConfig gcfg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;

    if (dt_kick != Real(0)) {
        const Real npx = v.px[idx] + dt_kick * v.fx[idx];
        const Real npy = v.py[idx] + dt_kick * v.fy[idx];
        const Real npz = v.pz[idx] + dt_kick * v.fz[idx];
        const Real m = v.mass[idx];
        v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
        v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
    }
    if (dt_drift != Real(0)) {
        const Real inv_E = Real(1) / v.E[idx];
        Real nx = v.x[idx] + dt_drift * (v.px[idx] * inv_E);
        Real ny = v.y[idx] + dt_drift * (v.py[idx] * inv_E);
        Real nz = v.z[idx] + dt_drift * (v.pz[idx] * inv_E);
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
            ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
            nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
        }
        v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
    }
}

__device__ __forceinline__ float warp_allreduce_sum_f(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    }
    return __shfl_sync(0xFFFFFFFFU, val, 0);
}

// Warp-0 cooperative 6D Pauli occupancy:
//  - Standard mode (`antisym_on == false`): spin-averaged 6D Gaussian Wigner overlap (with optional Lorentz pair-CM contraction).
//  - Antisymmetrized mode (`antisym_on == true`): spin-resolved (`ssp[k] == ssp_trial`) Lorentz-covariant Wigner density
//    combined with exact K x K (K <= 8) complex Hermitian Slater-determinant Gram-matrix Cholesky subspace projection
//    f_Slater = ||L^{-1} b||^2 = b^H (B + eps I)^{-1} b in [0, 1].
__device__ __noinline__ Real eval_wigner_pauli_warp(int lane, int n_e, int excl1, int excl2,
                                                       std::int16_t ssp_trial,
                                                       Real rx, Real ry, Real rz, Real px, Real py, Real pz,
                                                       Real width_L, const GridConfig& gcfg,
                                                       const float* sx, const float* sy, const float* sz,
                                                       const float* spx, const float* spy, const float* spz,
                                                       const std::int16_t* ssp,
                                                       bool lorentz_on = false, bool antisym_on = false,
                                                       float* out_raw_wig = nullptr) {
    const int sp_id = unpack_sp(ssp_trial);
    if (sp_id != PROTON && sp_id != NEUTRON) {
        if (out_raw_wig) *out_raw_wig = 0.0f;
        return Real(0);
    }
    const float pauli_L = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
    const float inv_2L = 1.0f / (2.0f * pauli_L);
    const float two_L_hbar2 = (2.0f * pauli_L) / static_cast<float>(phys::HBARC * phys::HBARC);
    const float inv_hbar = 1.0f / static_cast<float>(phys::HBARC);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float rxf = static_cast<float>(rx), ryf = static_cast<float>(ry), rzf = static_cast<float>(rz);
    const float pxf = static_cast<float>(px), pyf = static_cast<float>(py), pzf = static_cast<float>(pz);
    const float mN = static_cast<float>(get_species_info(sp_id).pole_mass_gev);
    const float E0 = sqrtf(mN * mN + pxf * pxf + pyf * pyf + pzf * pzf);
    const float wig_pref = antisym_on ? 8.0f : 4.0f;

    auto pair_r2_p2 = [&](float dx, float dy, float dz, float pkx, float pky, float pkz,
                          float& r2_out, float& p2_out) {
        r2_out = dx * dx + dy * dy + dz * dz;
        const float dpx = pxf - pkx, dpy = pyf - pky, dpz = pzf - pkz;
        p2_out = dpx * dpx + dpy * dpy + dpz * dpz;
        if (lorentz_on) {
            const float Ek = sqrtf(mN * mN + pkx * pkx + pky * pky + pkz * pkz);
            const float inv_es = 1.0f / (E0 + Ek);
            const float bx = (pxf + pkx) * inv_es, by = (pyf + pky) * inv_es, bz = (pzf + pkz) * inv_es;
            const float b2 = bx * bx + by * by + bz * bz;
            const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            const float br = bx * dx + by * dy + bz * dz;
            r2_out += gam2 * br * br;
            const float dE = E0 - Ek;
            const float p4_sq = p2_out - dE * dE;
            p2_out = (p4_sq > 0.0f) ? p4_sq : p2_out;
        }
    };

    float loc = 0.0f;
    float loc_ov2 = 0.0f;
    float best_ov1 = 0.0f, best_ov2 = 0.0f;
    int best_k1 = -1, best_k2 = -1;
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        if (antisym_on ? (ssp[k] != ssp_trial) : (unpack_sp(ssp[k]) != sp_id)) continue;
        float dx = rxf - sx[k], dy = ryf - sy[k], dz = rzf - sz[k];
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        float r2_eff = 0.0f, p2_eff = 0.0f;
        pair_r2_p2(dx, dy, dz, spx[k], spy[k], spz[k], r2_eff, p2_eff);
        if (r2_eff * inv_2L > 12.0f) continue;
        const float arg = r2_eff * inv_2L + p2_eff * two_L_hbar2;
        if (arg < 12.0f) loc += wig_pref * expf(-arg);
        if (antisym_on && arg < 16.0f) {
            const float ov2 = expf(-0.5f * arg);
            loc_ov2 += ov2;
            if (ov2 > best_ov1) {
                best_ov2 = best_ov1; best_k2 = best_k1;
                best_ov1 = ov2;     best_k1 = k;
            } else if (ov2 > best_ov2) {
                best_ov2 = ov2;     best_k2 = k;
            }
        }
    }
    const float raw_wig = warp_allreduce_sum_f(loc);
    if (!antisym_on) {
        if (out_raw_wig) *out_raw_wig = raw_wig;
        return static_cast<Real>((raw_wig < 1.0f) ? raw_wig : 1.0f);
    }

    const float tot_ov2 = warp_allreduce_sum_f(loc_ov2);
    if (out_raw_wig) *out_raw_wig = tot_ov2;

    // Gather up to K <= 12 strongest identical-(spin,isospin) wavepackets across Warp 0 and evaluate
    // exact complex Hermitian Slater-determinant subspace projection f_Slater = ||L^{-1} b||^2 + tail
    constexpr int K_MAX = 12;
    int top_k[K_MAX] = {};
    float top_ov2[K_MAX] = {};
    int n_top = 0;
    auto push_cand = [&](float w_c, int k_c) {
        if (k_c < 0 || w_c < 1.0e-4f || lane != 0) return;
        int pos = n_top;
        if (n_top < K_MAX) ++n_top;
        else if (w_c > top_ov2[K_MAX - 1]) pos = K_MAX - 1;
        else pos = -1;
        if (pos >= 0) {
            while (pos > 0 && w_c > top_ov2[pos - 1]) {
                top_ov2[pos] = top_ov2[pos - 1];
                top_k[pos] = top_k[pos - 1];
                --pos;
            }
            top_ov2[pos] = w_c;
            top_k[pos] = k_c;
        }
    };
    for (int src = 0; src < 32; ++src) {
        push_cand(__shfl_sync(0xFFFFFFFFU, best_ov1, src), __shfl_sync(0xFFFFFFFFU, best_k1, src));
        push_cand(__shfl_sync(0xFFFFFFFFU, best_ov2, src), __shfl_sync(0xFFFFFFFFU, best_k2, src));
    }

    float f_slater = 0.0f;
    if (lane == 0 && n_top > 0) {
        float rk_x[K_MAX], rk_y[K_MAX], rk_z[K_MAX];
        float br[K_MAX], bi[K_MAX];
        const float inv_8L = 1.0f / (8.0f * pauli_L);
        const float half_L_hbar2 = (0.5f * pauli_L) * inv_hbar * inv_hbar;
        float core_ov2_sum = 0.0f;
        for (int m = 0; m < n_top; ++m) {
            const int km = top_k[m];
            // Local minimum-image chart centered at trial r0 = (0,0,0): r_tilde_m = min_img(r_km - r0)
            float dx = sx[km] - rxf, dy = sy[km] - ryf, dz = sz[km] - rzf;
            if (gcfg.boundary == BoundaryMode::PeriodicBox) {
                if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
                if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
                if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
            }
            rk_x[m] = dx; rk_y[m] = dy; rk_z[m] = dz;
            core_ov2_sum += top_ov2[m];
            const float amp = sqrtf(top_ov2[m]);
            const float ph = 0.5f * inv_hbar * ((spx[km] + pxf) * dx + (spy[km] + pyf) * dy + (spz[km] + pzf) * dz);
            br[m] = amp * cosf(ph);
            bi[m] = amp * sinf(ph);
        }

        float Lr[K_MAX][K_MAX] = {}, Li[K_MAX][K_MAX] = {};
        float yr[K_MAX] = {}, yi[K_MAX] = {};
        float f_core = 0.0f;
        for (int m = 0; m < n_top; ++m) {
            const int km = top_k[m];
            for (int j = 0; j < m; ++j) {
                const int kj = top_k[j];
                const float drx = rk_x[m] - rk_x[j], dry = rk_y[m] - rk_y[j], drz = rk_z[m] - rk_z[j];
                const float dpx = spx[km] - spx[kj], dpy = spy[km] - spy[kj], dpz = spz[km] - spz[kj];
                float r2_mj = drx * drx + dry * dry + drz * drz;
                float p2_mj = dpx * dpx + dpy * dpy + dpz * dpz;
                if (lorentz_on) {
                    const float Em = sqrtf(mN * mN + spx[km] * spx[km] + spy[km] * spy[km] + spz[km] * spz[km]);
                    const float Ej = sqrtf(mN * mN + spx[kj] * spx[kj] + spy[kj] * spy[kj] + spz[kj] * spz[kj]);
                    const float inv_es = 1.0f / (Em + Ej);
                    const float bx = (spx[km] + spx[kj]) * inv_es, by = (spy[km] + spy[kj]) * inv_es, bz = (spz[km] + spz[kj]) * inv_es;
                    const float b2 = bx * bx + by * by + bz * bz;
                    const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
                    const float br_d = bx * drx + by * dry + bz * drz;
                    r2_mj += gam2 * br_d * br_d;
                    const float dE = Em - Ej;
                    const float p4 = p2_mj - dE * dE;
                    p2_mj = (p4 > 0.0f) ? p4 : p2_mj;
                }
                const float amp = expf(-r2_mj * inv_8L - p2_mj * half_L_hbar2);
                const float ph = 0.5f * inv_hbar * ((spx[km] + spx[kj]) * drx + (spy[km] + spy[kj]) * dry + (spz[km] + spz[kj]) * drz);
                float sr = amp * cosf(ph), si = amp * sinf(ph);
                for (int p = 0; p < j; ++p) {
                    sr -= (Lr[m][p] * Lr[j][p] + Li[m][p] * Li[j][p]);
                    si -= (Li[m][p] * Lr[j][p] - Lr[m][p] * Li[j][p]);
                }
                Lr[m][j] = sr / Lr[j][j];
                Li[m][j] = si / Lr[j][j];
            }
            float diag = 1.0005f;
            for (int p = 0; p < m; ++p) diag -= (Lr[m][p] * Lr[m][p] + Li[m][p] * Li[m][p]);
            Lr[m][m] = sqrtf((diag > 1.0e-5f) ? diag : 1.0e-5f);

            float sum_r = br[m], sum_i = bi[m];
            for (int p = 0; p < m; ++p) {
                sum_r -= (Lr[m][p] * yr[p] - Li[m][p] * yi[p]);
                sum_i -= (Lr[m][p] * yi[p] + Li[m][p] * yr[p]);
            }
            yr[m] = sum_r / Lr[m][m];
            yi[m] = sum_i / Lr[m][m];
            f_core += yr[m] * yr[m] + yi[m] * yi[m];
        }
        const float tail_ov2 = (tot_ov2 > core_ov2_sum) ? (tot_ov2 - core_ov2_sum) : 0.0f;
        f_slater = f_core + tail_ov2;
        if (gcfg.boundary != BoundaryMode::PeriodicBox && n_top >= 3 && raw_wig > f_slater) f_slater = raw_wig;
        if (f_slater > 1.0f) f_slater = 1.0f;
    }
    f_slater = __shfl_sync(0xFFFFFFFFU, f_slater, 0);
    return static_cast<Real>((f_slater < 1.0f) ? f_slater : 1.0f);
}

// Fast Warp-0 spin-resolved coherent-state overlap sum sum_k |<phi_k | phi_i>|^2 for CoMD det(B)-ascent
__device__ __noinline__ float eval_comd_overlap_warp(
    int lane, int n_e, int excl1, int excl2, std::int16_t ssp_i,
    float rxf, float ryf, float rzf, float pxf, float pyf, float pzf,
    Real width_L, const GridConfig& gcfg,
    const float* sx, const float* sy, const float* sz,
    const float* spx, const float* spy, const float* spz,
    const std::int16_t* ssp, const std::uint8_t* s_busy,
    const int* v_collided, int base, int col_i,
    bool lorentz_on, int* out_best_k = nullptr) {
    (void)v_collided; (void)base; (void)col_i;
    const float pauli_L = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
    const float L_eff = 2.0f * pauli_L;  // Minimum-uncertainty CoMD packet: wide r (4.15 fm), sharp p (95 MeV/c), int d6z/h^3 = 1
    const float inv_4L_sp = 1.0f / (4.0f * pauli_L);
    const float inv_4L = 1.0f / (4.0f * L_eff);
    const float L_hbar2 = L_eff / static_cast<float>(phys::HBARC * phys::HBARC);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float mN = static_cast<float>(get_species_info(unpack_sp(ssp_i)).pole_mass_gev);
    const float E0 = sqrtf(mN * mN + pxf * pxf + pyf * pyf + pzf * pzf);
    const bool is_pbox = (gcfg.boundary == BoundaryMode::PeriodicBox);

    float loc_ov2 = 0.0f;
    float best_sc = 0.0f;
    int best_k = -1;
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        if (k == excl1 || k == excl2 || ssp[k] != ssp_i) continue;
        float dx = rxf - sx[k], dy = ryf - sy[k], dz = rzf - sz[k];
        if (is_pbox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        const float dpx = pxf - spx[k], dpy = pyf - spy[k], dpz = pzf - spz[k];
        float p2 = dpx * dpx + dpy * dpy + dpz * dpz;
        if (lorentz_on) {
            const float Ek = sqrtf(mN * mN + spx[k] * spx[k] + spy[k] * spy[k] + spz[k] * spz[k]);
            const float inv_es = 1.0f / (E0 + Ek);
            const float bx = (pxf + spx[k]) * inv_es, by = (pyf + spy[k]) * inv_es, bz = (pzf + spz[k]) * inv_es;
            const float b2 = bx * bx + by * by + bz * bz;
            const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            const float br = bx * dx + by * dy + bz * dz;
            r2 += gam2 * br * br;
            const float dE = E0 - Ek;
            const float p4 = p2 - dE * dE;
            if (p4 > 0.0f) p2 = p4;
        }
        const float u2 = r2 * inv_4L + p2 * L_hbar2;
        if (u2 < 9.0f) loc_ov2 += expf(-u2);
        if (out_best_k && r2 * inv_4L_sp < 5.0f && !s_busy[k] && (is_pbox || p2 < 0.16f)) {
            const float p2_eff = is_pbox ? p2 : fminf(p2, 0.12f);
            const float sc = expf(-r2 * inv_4L_sp) * (p2_eff + 0.01f);
            if (sc > best_sc) { best_sc = sc; best_k = k; }
        }
    }
    if (out_best_k) {
        float g_sc = best_sc;
        int g_k = best_k;
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sc = __shfl_down_sync(0xFFFFFFFFU, g_sc, off);
            const int o_k = __shfl_down_sync(0xFFFFFFFFU, g_k, off);
            if (o_sc > g_sc) { g_sc = o_sc; g_k = o_k; }
        }
        *out_best_k = __shfl_sync(0xFFFFFFFFU, g_k, 0);
    }
    return warp_allreduce_sum_f(loc_ov2);
}

// Warp-0 cooperative pair+environment potential & 1D CM momentum root solver in shared memory
__device__ __noinline__ Real eval_pair_env_pot_warp(int lane, int n_e, int excl1, int excl2,
                                                       int sp_a, Real xa, Real ya, Real za, Real pxa, Real pya, Real pza,
                                                       int sp_b, Real xb, Real yb, Real zb, Real pxb, Real pyb, Real pzb,
                                                       Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                                       const float* sx, const float* sy, const float* sz,
                                                       const float* spx, const float* spy, const float* spz,
                                                       const std::int16_t* ssp, const Real* v_rt_ev = nullptr,
                                                       const Real* v_E_ev = nullptr,
                                                       Real Ea_override = Real(-1), Real Eb_override = Real(-1)) {
    if (!eos.is_active()) return Real(0);
    const SpeciesInfo ia = get_species_info(sp_a);
    const SpeciesInfo ib = (sp_b >= 0) ? get_species_info(sp_b) : SpeciesInfo{};
    const float Ba = static_cast<float>(ia.baryon_num), Bb = (sp_b >= 0) ? static_cast<float>(ib.baryon_num) : 0.0f;
    const float Za = static_cast<float>(ia.charge), Zb = (sp_b >= 0) ? static_cast<float>(ib.charge) : 0.0f;
    const float t3a = static_cast<float>(baryon_t3_iso(sp_a));
    const float t3b = (sp_b >= 0) ? static_cast<float>(baryon_t3_iso(sp_b)) : 0.0f;

    const float inv_4L = 1.0f / (4.0f * static_cast<float>(width_L));
    const float inv_2L = 1.0f / (2.0f * static_cast<float>(width_L));
    const float kappa = sqrtf(inv_4L);
    const float norm_L = static_cast<float>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const float inv_rho0 = 1.0f / static_cast<float>(eos.rho0_fm3);
    const float c_md_r0 = static_cast<float>(eos.C_md_gev) * inv_rho0;
    const float c_md_iso_r0 = static_cast<float>(eos.C_md_iso_gev) * inv_rho0;
    const float s_pot_r0 = static_cast<float>(eos.S_pot_gev) * inv_rho0;
    const float s_sym_r0 = 2.0f * s_pot_r0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const float c_sur_r0 = static_cast<float>(eos.g_sur_gev_fm2) * inv_rho0;
    const float inv_lam2 = 1.0f / static_cast<float>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const float e2 = static_cast<float>(phys::E2_COULOMB_GEV_FM);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const bool use_md = eos.has_md();
    const float vp0 = static_cast<float>(eos.V_pauli_gev);
    const float alpha_r = 1.0f / (2.0f * static_cast<float>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const float alpha_p = 1.0f / (2.0f * static_cast<float>(eos.p0_pauli_gev * eos.p0_pauli_gev));
    const int spin_a = (excl1 >= 0 && excl1 < n_e && ssp[excl1] >= 0) ? unpack_spin_sgn(ssp[excl1]) : +1;
    const int spin_b = (excl2 >= 0 && excl2 < n_e && ssp[excl2] >= 0) ? unpack_spin_sgn(ssp[excl2]) : -spin_a;
    const std::int16_t ssp_a = pack_ssp(sp_a, spin_a);
    const std::int16_t ssp_b = (sp_b >= 0) ? pack_ssp(sp_b, spin_b) : static_cast<std::int16_t>(-1);
    const float ma_f = static_cast<float>(ia.pole_mass_gev);
    const float mb_f = (sp_b >= 0) ? static_cast<float>(ib.pole_mass_gev) : 0.0f;
    const float pxaf = static_cast<float>(pxa), pyaf = static_cast<float>(pya), pzaf = static_cast<float>(pza);
    const float pxbf = static_cast<float>(pxb), pybf = static_cast<float>(pyb), pzbf = static_cast<float>(pzb);
    const float Ea_f = (Ea_override > Real(0)) ? static_cast<float>(Ea_override)
                                               : sqrtf(ma_f * ma_f + pxaf * pxaf + pyaf * pyaf + pzaf * pzaf);
    const float Eb_f = (Eb_override > Real(0)) ? static_cast<float>(Eb_override)
                                               : sqrtf(mb_f * mb_f + pxbf * pxbf + pybf * pybf + pzbf * pzbf);

    const bool ddep_md = eos.has_density_dep_md();
    const int n_lim_0 = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    float ua_md = 1.0f, ub_md = 1.0f;
    if (ddep_md) {
        auto ov_f = [&](float B1, float E1, float x1, float y1, float z1, float p1x, float p1y, float p1z,
                        float B2, float E2, float x2, float y2, float z2, float p2x, float p2y, float p2z) -> float {
            if (B1 <= 0.0f || B2 <= 0.0f) return 0.0f;
            const float dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
            const float dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
            const float dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
            float r2 = dx * dx + dy * dy + dz * dz;
            if (eos.lorentz_wavepackets) r2 = eval_lorentz_pair_geom(dx, dy, dz, E1, p1x, p1y, p1z, E2, p2x, p2y, p2z, true).r2_eff;
            return (r2 * inv_4L < 12.0f) ? (norm_L * expf(-r2 * inv_4L)) : 0.0f;
        };
        float ra_l = 0.0f, rb_l = 0.0f, rab_l = 0.0f;
        if (lane == 0 && sp_b >= 0) rab_l = ov_f(Ba, Ea_f, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za), pxaf, pyaf, pzaf,
                                                 Bb, Eb_f, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb), pxbf, pybf, pzbf);
        for (int k = lane; k < n_lim_0; k += 32) {
            if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
            const SpeciesInfo ik = get_species_info(unpack_sp(ssp[k]));
            const float Bk = static_cast<float>(ik.baryon_num);
            if (Bk <= 0.0f) continue;
            const float mk_f = static_cast<float>(ik.pole_mass_gev);
            const float Ek_f = (v_E_ev != nullptr) ? static_cast<float>(v_E_ev[k]) : sqrtf(mk_f * mk_f + spx[k] * spx[k] + spy[k] * spy[k] + spz[k] * spz[k]);
            ra_l += Bk * ov_f(Ba, Ea_f, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za), pxaf, pyaf, pzaf, Bk, Ek_f, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k]);
            if (sp_b >= 0) rb_l += Bk * ov_f(Bb, Eb_f, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb), pxbf, pybf, pzbf, Bk, Ek_f, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k]);
        }
        const float rab_all = (sp_b >= 0) ? __shfl_sync(0xFFFFFFFFU, rab_l, 0) : 0.0f;
        ua_md = (warp_allreduce_sum_f(ra_l) + ((sp_b >= 0) ? (Bb * rab_all) : 0.0f)) * inv_rho0;
        ub_md = (sp_b >= 0) ? ((warp_allreduce_sum_f(rb_l) + Ba * rab_all) * inv_rho0) : 0.0f;
    }

    auto pair_vf = [&](std::int16_t tag1, int id1, float E1, float B1, float t1, float Z1, float x1, float y1, float z1, float p1x, float p1y, float p1z, float u1_md,
                       std::int16_t tag2, float E2, float B2, float t2, float Z2, float x2, float y2, float z2, float p2x, float p2y, float p2z, float u2_md,
                       float& rij_out) {
        rij_out = 0.0f;
        const float dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const float dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const float dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        float r2 = dx * dx + dy * dy + dz * dz;
        if (eos.lorentz_wavepackets) {
            const auto gm = eval_lorentz_pair_geom(dx, dy, dz, E1, p1x, p1y, p1z, E2, p2x, p2y, p2z, true);
            r2 = gm.r2_eff;
        }
        float u = 0.0f;
        if ((eos.enabled || c_sur_r0 != 0.0f) && B1 > 0.0f && B2 > 0.0f && r2 * inv_4L < 12.0f) {
            const float rij = norm_L * expf(-r2 * inv_4L);
            rij_out = rij;
            if (eos.enabled) {
                if (!nonlin_sym) u += s_sym_r0 * t1 * t2 * rij;
                if (use_md) {
                    float gx_d = 0.0f, gy_d = 0.0f, gz_d = 0.0f;
                    const float q2 = eval_qmd_md_q2_and_grad(B1, E1, p1x, p1y, p1z, B2, E2, p2x, p2y, p2z,
                                                             eos.covariant_md, gx_d, gy_d, gz_d);
                    float L_pair = 1.0f / (1.0f + q2 * inv_lam2);
                    if (ddep_md) {
                        float p1 = 1.0f, dp1 = 0.0f, il1 = inv_lam2, dil1 = 0.0f;
                        float p2 = 1.0f, dp2 = 0.0f, il2 = inv_lam2, dil2 = 0.0f;
                        eval_qmd_md_density_factors(u1_md, eos, p1, dp1, il1, dil1);
                        eval_qmd_md_density_factors(u2_md, eos, p2, dp2, il2, dil2);
                        L_pair = 0.5f * (p1 / (1.0f + q2 * il1) + p2 / (1.0f + q2 * il2));
                    }
                    u += (c_md_r0 * B1 * B2 + c_md_iso_r0 * t1 * t2) * rij * L_pair;
                }
            }
            if (c_sur_r0 != 0.0f) {
                u += c_sur_r0 * (B1 * B2) * (3.0f * inv_2L - r2 * inv_2L * inv_2L) * rij;
            }
        }
        if (eos.pauli_potential_enabled && (id1 == PROTON || id1 == NEUTRON) && tag1 == tag2 && r2 * alpha_r < 14.0f) {
            float gx_d = 0.0f, gy_d = 0.0f, gz_d = 0.0f;
            const float pq2 = eval_qmd_md_q2_and_grad(1.0f, E1, p1x, p1y, p1z, 1.0f, E2, p2x, p2y, p2z,
                                                      eos.covariant_md, gx_d, gy_d, gz_d);
            const float arg_p = r2 * alpha_r + pq2 * alpha_p;
            if (arg_p < 14.0f) u += vp0 * expf(-arg_p);
        }
        if (eos.coulomb_enabled && Z1 != 0.0f && Z2 != 0.0f) {
            u += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
        return u;
    };

    float loc = 0.0f, rho_a_loc = 0.0f, rho_b_loc = 0.0f, rij_ab_lane0 = 0.0f;
    float r3a_loc = 0.0f, r3b_loc = 0.0f, sym_k_loc = 0.0f;
    if (lane == 0) {
        if (sp_b >= 0) {
            loc += pair_vf(ssp_a, sp_a, Ea_f, Ba, t3a, Za, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za),
                           pxaf, pyaf, pzaf, ua_md,
                           ssp_b, Eb_f, Bb, t3b, Zb, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb),
                           pxbf, pybf, pzbf, ub_md, rij_ab_lane0);
        }
    }
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        const std::int16_t sspk = ssp[k];
        if (k == excl1 || k == excl2 || sspk < 0) continue;
        const int spk = unpack_sp(sspk);
        const SpeciesInfo ik = get_species_info(spk);
        const float Bk = static_cast<float>(ik.baryon_num), Zk = static_cast<float>(ik.charge);
        if (Bk == 0.0f && Zk == 0.0f) continue;
        const float t3k = static_cast<float>(baryon_t3_iso(spk));
        const float mk_f = static_cast<float>(ik.pole_mass_gev);
        const float Ek_f = (v_E_ev != nullptr) ? static_cast<float>(v_E_ev[k])
                                               : sqrtf(mk_f * mk_f + spx[k] * spx[k] + spy[k] * spy[k] + spz[k] * spz[k]);
        const float uk_md = (v_rt_ev != nullptr) ? (static_cast<float>(v_rt_ev[k]) * inv_rho0) : 1.0f;
        float rij_ak = 0.0f, rij_bk = 0.0f;
        loc += pair_vf(ssp_a, sp_a, Ea_f, Ba, t3a, Za, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za),
                       pxaf, pyaf, pzaf, ua_md,
                       sspk, Ek_f, Bk, t3k, Zk, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k], uk_md, rij_ak);
        rho_a_loc += Bk * rij_ak;
        r3a_loc += t3k * rij_ak;
        if (sp_b >= 0) {
            loc += pair_vf(ssp_b, sp_b, Eb_f, Bb, t3b, Zb, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb),
                           pxbf, pybf, pzbf, ub_md,
                           sspk, Ek_f, Bk, t3k, Zk, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k], uk_md, rij_bk);
            rho_b_loc += Bk * rij_bk;
            r3b_loc += t3k * rij_bk;
        }
        if (nonlin_sym && Bk > 0.0f) {
            sym_k_loc += s_pot_r0 * t3k * eval_sym_phi(uk_md, eos) * (t3a * rij_ak + t3b * rij_bk);
        }
    }
    float pot_tot = warp_allreduce_sum_f(loc);
    if (eos.enabled) {
        const float rho_a_env = warp_allreduce_sum_f(rho_a_loc);
        const float rho_b_env = (sp_b >= 0) ? warp_allreduce_sum_f(rho_b_loc) : 0.0f;
        const float rij_ab = (sp_b >= 0) ? __shfl_sync(0xFFFFFFFFU, rij_ab_lane0, 0) : 0.0f;
        const float ua_env = rho_a_env * inv_rho0, ub_env = rho_b_env * inv_rho0, r_ab = rij_ab * inv_rho0;
        const float ua = ua_env + ((sp_b >= 0) ? (Bb * r_ab) : 0.0f);
        const float ub = (sp_b >= 0) ? (ub_env + Ba * r_ab) : 0.0f;
        if (nonlin_sym) {
            const float r3a_env = warp_allreduce_sum_f(r3a_loc);
            const float r3b_env = (sp_b >= 0) ? warp_allreduce_sum_f(r3b_loc) : 0.0f;
            pot_tot += warp_allreduce_sum_f(sym_k_loc);
            if (Ba > 0.0f) pot_tot += s_pot_r0 * t3a * eval_sym_phi(ua, eos) * (r3a_env + t3b * rij_ab);
            if (sp_b >= 0 && Bb > 0.0f) pot_tot += s_pot_r0 * t3b * eval_sym_phi(ub, eos) * (r3b_env + t3a * rij_ab);
        }
        pot_tot += eval_qmd_skyrme_pair_env_pot(Ba, ua_env, (sp_b >= 0) ? Bb : 0.0f, ub_env, r_ab, eos);
    }
    return static_cast<Real>(pot_tot);
}

__device__ __noinline__ bool solve_qmd_2body_warp(int lane, int n_e, int excl1, int excl2,
                                                     int sp_a, Real ma, Real xa, Real ya, Real za,
                                                     int sp_b, Real mb, Real xb, Real yb, Real zb,
                                                     Real Pxt, Real Pyt, Real Pzt,
                                                     Real nx, Real ny, Real nz, Real q_vac, Real omega_target,
                                                     Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                                     const float* sx, const float* sy, const float* sz,
                                                     const float* spx, const float* spy, const float* spz,
                                                     const std::int16_t* ssp,
                                                     float* s_wa, float* s_wb,
                                                     FourVector& pa_out, FourVector& pb_out,
                                                     Real* out_q_med = nullptr, Real* out_jac_ratio = nullptr,
                                                     const Real* v_rt_ev = nullptr,
                                                     const Real* v_E_ev = nullptr) {
    const Real P2 = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const bool use_md = eos.has_md();
    const SpeciesInfo ia = get_species_info(sp_a), ib = get_species_info(sp_b);
    const float Ba = static_cast<float>(ia.baryon_num), Bb = static_cast<float>(ib.baryon_num);
    const float Za = static_cast<float>(ia.charge), Zb = static_cast<float>(ib.charge);
    const float t3a = static_cast<float>(baryon_t3_iso(sp_a)), t3b = static_cast<float>(baryon_t3_iso(sp_b));

    const float inv_4L = 1.0f / (4.0f * static_cast<float>(width_L));
    const float kappa = sqrtf(inv_4L);
    const float norm_L = static_cast<float>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const float inv_rho0 = 1.0f / static_cast<float>(eos.rho0_fm3);
    const float c_md_r0 = static_cast<float>(eos.C_md_gev) * inv_rho0;
    const float c_md_iso_r0 = static_cast<float>(eos.C_md_iso_gev) * inv_rho0;
    const float s_pot_r0 = static_cast<float>(eos.S_pot_gev) * inv_rho0;
    const float s_sym_r0 = 2.0f * s_pot_r0;
    const bool nonlin_sym = eos.has_nonlin_sym();
    const float c_sur_r0 = static_cast<float>(eos.g_sur_gev_fm2) * inv_rho0;
    const float inv_2L = 1.0f / (2.0f * static_cast<float>(width_L));
    const float inv_lam2 = 1.0f / static_cast<float>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const float e2 = static_cast<float>(phys::E2_COULOMB_GEV_FM);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float xaf = static_cast<float>(xa), yaf = static_cast<float>(ya), zaf = static_cast<float>(za);
    const float xbf = static_cast<float>(xb), ybf = static_cast<float>(yb), zbf = static_cast<float>(zb);

    auto stat_pair = [&](float B1, float t1, float Z1, float x1, float y1, float z1,
                         float B2, float t2, float Z2, float x2, float y2, float z2, float& rij_out) {
        rij_out = 0.0f;
        const float dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const float dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const float dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        const float r2 = dx * dx + dy * dy + dz * dz;
        float vc = 0.0f;
        if ((eos.enabled || c_sur_r0 != 0.0f) && B1 > 0.0f && B2 > 0.0f && r2 * inv_4L < 12.0f) {
            rij_out = norm_L * expf(-r2 * inv_4L);
            if (eos.enabled && !nonlin_sym) vc += s_sym_r0 * t1 * t2 * rij_out;
            if (c_sur_r0 != 0.0f) vc += c_sur_r0 * (B1 * B2) * (3.0f * inv_2L - r2 * inv_2L * inv_2L) * rij_out;
        }
        if (eos.coulomb_enabled && Z1 != 0.0f && Z2 != 0.0f) {
            vc += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
        return vc;
    };

    float v_const_loc = 0.0f, w_ab_md = 0.0f;
    float r_ab = 0.0f, rho_a_loc = 0.0f, rho_b_loc = 0.0f, r3a_loc = 0.0f, r3b_loc = 0.0f;
    const float vc_ab = stat_pair(Ba, t3a, Za, xaf, yaf, zaf, Bb, t3b, Zb, xbf, ybf, zbf, r_ab);
    if (lane == 0) v_const_loc += vc_ab;
    if (use_md && Ba > 0.0f && Bb > 0.0f) w_ab_md = (c_md_r0 * Ba * Bb + c_md_iso_r0 * t3a * t3b) * r_ab;

    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        s_wa[k] = 0.0f; s_wb[k] = 0.0f;
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        const int spk = unpack_sp(ssp[k]);
        const SpeciesInfo ik = get_species_info(spk);
        const float Bk = static_cast<float>(ik.baryon_num), Zk = static_cast<float>(ik.charge);
        if (Bk == 0.0f && Zk == 0.0f) continue;
        const float t3k = static_cast<float>(baryon_t3_iso(spk));
        float r_ak = 0.0f, r_bk = 0.0f;
        v_const_loc += stat_pair(Ba, t3a, Za, xaf, yaf, zaf, Bk, t3k, Zk, sx[k], sy[k], sz[k], r_ak);
        v_const_loc += stat_pair(Bb, t3b, Zb, xbf, ybf, zbf, Bk, t3k, Zk, sx[k], sy[k], sz[k], r_bk);
        if (use_md && Bk > 0.0f) {
            s_wa[k] = (Ba > 0.0f) ? ((c_md_r0 * Ba * Bk + c_md_iso_r0 * t3a * t3k) * r_ak) : 0.0f;
            s_wb[k] = (Bb > 0.0f) ? ((c_md_r0 * Bb * Bk + c_md_iso_r0 * t3b * t3k) * r_bk) : 0.0f;
        }
        if (eos.enabled && Bk > 0.0f) {
            rho_a_loc += Bk * r_ak; rho_b_loc += Bk * r_bk;
        }
        if (nonlin_sym && Bk > 0.0f) {
            r3a_loc += t3k * r_ak; r3b_loc += t3k * r_bk;
            const float uk = (v_rt_ev != nullptr) ? (static_cast<float>(v_rt_ev[k]) * inv_rho0) : 1.0f;
            v_const_loc += s_pot_r0 * t3k * eval_sym_phi(uk, eos) * (t3a * r_ak + t3b * r_bk);
        }
    }
    float v_const_f = warp_allreduce_sum_f(v_const_loc);
    if (eos.enabled) {
        const float r_ab_all = __shfl_sync(0xFFFFFFFFU, r_ab, 0);
        const float ua_env = warp_allreduce_sum_f(rho_a_loc) * inv_rho0;
        const float ub_env = warp_allreduce_sum_f(rho_b_loc) * inv_rho0;
        const float r_ab_u = r_ab_all * inv_rho0;
        const float ua = ua_env + Bb * r_ab_u;
        const float ub = ub_env + Ba * r_ab_u;
        if (nonlin_sym) {
            const float r3a = warp_allreduce_sum_f(r3a_loc), r3b = warp_allreduce_sum_f(r3b_loc);
            if (Ba > 0.0f) v_const_f += s_pot_r0 * t3a * eval_sym_phi(ua, eos) * (r3a + t3b * r_ab_all);
            if (Bb > 0.0f) v_const_f += s_pot_r0 * t3b * eval_sym_phi(ub, eos) * (r3b + t3a * r_ab_all);
        }
        if (!eos.lorentz_wavepackets) {
            v_const_f += eval_qmd_skyrme_pair_env_pot(Ba, ua_env, Bb, ub_env, r_ab_u, eos);
        }
    }
    const Real v_const = static_cast<Real>(v_const_f);

    const bool use_lc_pot = (eos.lorentz_wavepackets && (eos.enabled || eos.coulomb_enabled || c_sur_r0 != 0.0f)) ||
                            eos.pauli_potential_enabled || eos.has_density_dep_md();
    auto eval_q = [&](Real q, FourVector& pa, FourVector& pb) -> Real {
        const Real ea_cm = std::sqrt(ma * ma + q * q), eb_cm = std::sqrt(mb * mb + q * q);
        const Real m_inv = ea_cm + eb_cm, Et = std::sqrt(m_inv * m_inv + P2);
        const Real gam = Et / m_inv;
        const Real bx = (Et > Real(0)) ? (Pxt / Et) : Real(0);
        const Real by = (Et > Real(0)) ? (Pyt / Et) : Real(0);
        const Real bz = (Et > Real(0)) ? (Pzt / Et) : Real(0);
        pa = lorentz_boost_from_cm(ma, ea_cm,  q * nx,  q * ny,  q * nz, bx, by, bz, gam);
        pb = lorentz_boost_from_cm(mb, eb_cm, -q * nx, -q * ny, -q * nz, bx, by, bz, gam);
        if (use_lc_pot) {
            return pa.t + pb.t + eval_pair_env_pot_warp(
                lane, n_e, excl1, excl2, sp_a, xa, ya, za, pa.x, pa.y, pa.z,
                sp_b, xb, yb, zb, pb.x, pb.y, pb.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp,
                v_rt_ev, v_E_ev, pa.t, pb.t);
        }
        if (!use_md) return pa.t + pb.t + v_const;

        const float Eaf = static_cast<float>(pa.t), paf_x = static_cast<float>(pa.x), paf_y = static_cast<float>(pa.y), paf_z = static_cast<float>(pa.z);
        const float Ebf = static_cast<float>(pb.t), pbf_x = static_cast<float>(pb.x), pbf_y = static_cast<float>(pb.y), pbf_z = static_cast<float>(pb.z);

        float md_loc = 0.0f, gx_d = 0.0f, gy_d = 0.0f, gz_d = 0.0f;
        if (lane == 0 && w_ab_md != 0.0f) {
            const float q2 = eval_qmd_md_q2_and_grad(Ba, Eaf, paf_x, paf_y, paf_z, Bb, Ebf, pbf_x, pbf_y, pbf_z,
                                                     eos.covariant_md, gx_d, gy_d, gz_d);
            md_loc += w_ab_md / (1.0f + q2 * inv_lam2);
        }
        for (int k = lane; k < n_lim; k += 32) {
            const float wa = s_wa[k], wb = s_wb[k];
            if (wa == 0.0f && wb == 0.0f) continue;
            const SpeciesInfo ik = get_species_info(unpack_sp(ssp[k]));
            const float Bk = static_cast<float>(ik.baryon_num), mk_f = static_cast<float>(ik.pole_mass_gev);
            const float pkx = spx[k], pky = spy[k], pkz = spz[k];
            const float Ek = (v_E_ev != nullptr) ? static_cast<float>(v_E_ev[k])
                                                 : sqrtf(mk_f * mk_f + pkx * pkx + pky * pky + pkz * pkz);
            if (wa != 0.0f) {
                const float q2 = eval_qmd_md_q2_and_grad(Ba, Eaf, paf_x, paf_y, paf_z, Bk, Ek, pkx, pky, pkz,
                                                         eos.covariant_md, gx_d, gy_d, gz_d);
                md_loc += wa / (1.0f + q2 * inv_lam2);
            }
            if (wb != 0.0f) {
                const float q2 = eval_qmd_md_q2_and_grad(Bb, Ebf, pbf_x, pbf_y, pbf_z, Bk, Ek, pkx, pky, pkz,
                                                         eos.covariant_md, gx_d, gy_d, gz_d);
                md_loc += wb / (1.0f + q2 * inv_lam2);
            }
        }
        return pa.t + pb.t + v_const + static_cast<Real>(warp_allreduce_sum_f(md_loc));
    };

    if (!use_md && !use_lc_pot) {
        const Real E_kin_target = omega_target - v_const;
        const Real s_eff = E_kin_target * E_kin_target - P2;
        if (E_kin_target <= Real(0) || s_eff <= (ma + mb) * (ma + mb) + Real(1.0e-8)) return false;
        const Real q_exact = two_body_p_cm(std::sqrt(s_eff), ma, mb);
        if (q_exact <= Real(0)) return false;
        eval_q(q_exact, pa_out, pb_out);
        if (out_q_med != nullptr) *out_q_med = q_exact;
        if (out_jac_ratio != nullptr) *out_jac_ratio = Real(1);
        return true;
    }

    Real q_fin = Real(0);
    if (!mf_detail::illinois_solve_q_1d([&](Real q) { return eval_q(q, pa_out, pb_out) - omega_target; }, q_vac, q_fin)) {
        return false;
    }
    if (out_q_med != nullptr) *out_q_med = q_fin;
    if (out_jac_ratio != nullptr) {
        Real Mab = Real(0), dEkin_dq = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
        mf_detail::two_body_dp_dq(ma, mb, Pxt, Pyt, Pzt, nx, ny, nz, q_fin, Mab, dEkin_dq, gx, gy, gz);
        if (use_lc_pot) {
            const Real dq = std::max(Real(5.0e-4), Real(2.0e-3) * q_fin);
            const Real q_lo = std::max(Real(1.0e-6), q_fin - dq), q_hi = q_fin + dq;
            FourVector pa_t{}, pb_t{};
            const Real dOmega_dq = (eval_q(q_hi, pa_t, pb_t) - eval_q(q_lo, pa_t, pb_t)) / (q_hi - q_lo);
            *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, dOmega_dq - dEkin_dq);
            return true;
        }
        const float gxf = static_cast<float>(gx), gyf = static_cast<float>(gy), gzf = static_cast<float>(gz);
        const float Eaf = static_cast<float>(pa_out.t), paf_x = static_cast<float>(pa_out.x), paf_y = static_cast<float>(pa_out.y), paf_z = static_cast<float>(pa_out.z);
        const float Ebf = static_cast<float>(pb_out.t), pbf_x = static_cast<float>(pb_out.x), pbf_y = static_cast<float>(pb_out.y), pbf_z = static_cast<float>(pb_out.z);

        float dmd_loc = 0.0f;
        if (lane == 0 && w_ab_md != 0.0f) {
            float gax = 0.0f, gay = 0.0f, gaz = 0.0f, gbx = 0.0f, gby = 0.0f, gbz = 0.0f;
            const float q2 = eval_qmd_md_q2_and_grad(Ba, Eaf, paf_x, paf_y, paf_z, Bb, Ebf, pbf_x, pbf_y, pbf_z,
                                                     eos.covariant_md, gax, gay, gaz);
            eval_qmd_md_q2_and_grad(Bb, Ebf, pbf_x, pbf_y, pbf_z, Ba, Eaf, paf_x, paf_y, paf_z,
                                    eos.covariant_md, gbx, gby, gbz);
            const float D = 1.0f + q2 * inv_lam2;
            dmd_loc += -(w_ab_md * inv_lam2 / (D * D)) * ((gax - gbx) * gxf + (gay - gby) * gyf + (gaz - gbz) * gzf);
        }
        for (int k = lane; k < n_lim; k += 32) {
            const float wa = s_wa[k], wb = s_wb[k];
            if (wa == 0.0f && wb == 0.0f) continue;
            const SpeciesInfo ik = get_species_info(unpack_sp(ssp[k]));
            const float Bk = static_cast<float>(ik.baryon_num), mk_f = static_cast<float>(ik.pole_mass_gev);
            const float pkx = spx[k], pky = spy[k], pkz = spz[k];
            const float Ek = (v_E_ev != nullptr) ? static_cast<float>(v_E_ev[k])
                                                 : sqrtf(mk_f * mk_f + pkx * pkx + pky * pky + pkz * pkz);
            if (wa != 0.0f) {
                float gax = 0.0f, gay = 0.0f, gaz = 0.0f;
                const float q2 = eval_qmd_md_q2_and_grad(Ba, Eaf, paf_x, paf_y, paf_z, Bk, Ek, pkx, pky, pkz,
                                                         eos.covariant_md, gax, gay, gaz);
                const float D = 1.0f + q2 * inv_lam2;
                dmd_loc += -(wa * inv_lam2 / (D * D)) * (gax * gxf + gay * gyf + gaz * gzf);
            }
            if (wb != 0.0f) {
                float gbx = 0.0f, gby = 0.0f, gbz = 0.0f;
                const float q2 = eval_qmd_md_q2_and_grad(Bb, Ebf, pbf_x, pbf_y, pbf_z, Bk, Ek, pkx, pky, pkz,
                                                         eos.covariant_md, gbx, gby, gbz);
                const float D = 1.0f + q2 * inv_lam2;
                dmd_loc += +(wb * inv_lam2 / (D * D)) * (gbx * gxf + gby * gyf + gbz * gzf);
            }
        }
        *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, static_cast<Real>(warp_allreduce_sum_f(dmd_loc)));
    }
    return true;
}

// Per-event slot compaction + Warp-0 cooperative 1->2 decays & 2-body collisions + Slater/CoMD Pauli
template <int TPB = 256>
__global__ void qmd_collisions_and_decays_kernel(QmdEnsembleView v, Real dt_sub,
                                                 Real width_L, Real coll_L,
                                                 GridConfig gcfg, CrossSectionConfig xs_cfg,
                                                 ReactionKernelFlags rxn_cfg,
                                                 const SpectralNormTable* d_norms,
                                                 QmdEosParams eos, bool conserve_med_ec, bool pauli_on,
                                                 bool antisym_on, Real comd_f_max,
                                                 std::uint64_t seed, std::uint64_t step_tag,
                                                 unsigned long long* d_stats, double* d_max_prob) {
    const int e = blockIdx.x;
    if (e >= v.n_events) return;
    const int base = e * v.stride;

    __shared__ int s_n_live;
    __shared__ int s_n_close;
    __shared__ int s_n_hits;
    __shared__ std::uint32_t s_close[QMD_CLOSE_MAX];
    __shared__ std::uint32_t s_hits[QMD_HIT_MAX];
    __shared__ float s_hit_w[QMD_HIT_MAX];
    __shared__ std::uint8_t s_busy[QMD_SHMEM_MAX];
    __shared__ std::int16_t ssp[QMD_SHMEM_MAX];
    __shared__ float sx[QMD_SHMEM_MAX], sy[QMD_SHMEM_MAX], sz[QMD_SHMEM_MAX];
    __shared__ float spx[QMD_SHMEM_MAX], spy[QMD_SHMEM_MAX], spz[QMD_SHMEM_MAX];
    // Alias Warp-0 MDI work arrays onto s_close (non-overlapping phases: Step 1b & Step 4 vs Step 2 & Step 3)
    float* s_wa = reinterpret_cast<float*>(s_close);
    float* s_wb = s_wa + QMD_SHMEM_MAX;

    // Step 1a: Compact dead slots inside event e
    if (threadIdx.x == 0) {
        const int n_old = v.event_cnt[e];
        int w = 0;
        for (int r = 0; r < n_old; ++r) {
            if (!v.active[base + r]) continue;
            if (w != r) {
                const int src = base + r, dst = base + w;
                v.active[dst] = 1; v.active[src] = 0;
                v.x[dst] = v.x[src]; v.y[dst] = v.y[src]; v.z[dst] = v.z[src];
                v.E[dst] = v.E[src]; v.px[dst] = v.px[src]; v.py[dst] = v.py[src]; v.pz[dst] = v.pz[src];
                v.mass[dst] = v.mass[src]; v.species[dst] = v.species[src];
                v.collided[dst] = v.collided[src]; v.ever_dense[dst] = v.ever_dense[src];
                if (v.rho_tilde) v.rho_tilde[dst] = v.rho_tilde[src];
                if (v.spin) v.spin[dst] = v.spin[src];
                if (v.hcgf_grp) v.hcgf_grp[dst] = v.hcgf_grp[src];
            }
            ++w;
        }
        v.event_cnt[e] = w;
        s_n_live = w;
        s_n_close = 0;
        s_n_hits = 0;
    }
    __syncthreads();

    int n_w = s_n_live;
    for (int k = threadIdx.x; k < n_w && k < QMD_SHMEM_MAX; k += TPB) {
        const int idx = base + k;
        sx[k] = static_cast<float>(v.x[idx]); sy[k] = static_cast<float>(v.y[idx]); sz[k] = static_cast<float>(v.z[idx]);
        spx[k] = static_cast<float>(v.px[idx]); spy[k] = static_cast<float>(v.py[idx]); spz[k] = static_cast<float>(v.pz[idx]);
        ssp[k] = pack_ssp(v.species[idx], (v.spin && v.spin[idx] < 0) ? -1 : +1);
        s_busy[k] = 0;
    }
    __syncthreads();

    const bool use_med_ec_global = conserve_med_ec && eos.is_active();
    const bool use_med_xs_global = rxn_cfg.in_medium_xs && use_med_ec_global;
    const Real* v_rt_ev = v.rho_tilde ? (v.rho_tilde + base) : nullptr;
    const Real* v_E_ev = v.E + base;

    // Step 1b: Warp-0 cooperative 1->2 resonance decays in shared memory
    if (rxn_cfg.enable_resonance_2to1_and_decays && threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int n_cur = n_w;
        unsigned long long n_dec = 0, n_pblk = 0;
        for (int k = 0; k < n_w && n_cur < v.stride && n_cur < QMD_SHMEM_MAX; ++k) {
            if (ssp[k] < 0) continue;
            const int res_id = unpack_sp(ssp[k]);
            const int res_spin = unpack_spin_sgn(ssp[k]);
            if (res_id < 0 || !get_species_info(res_id).is_excited) continue;
            const int idx = base + k;
            const Real m_R = v.mass[idx], E_R = v.E[idx];
            const ResonanceDecaySpec dspec = get_decay_spec(res_id);
            Real br_w[3] = {};
            const Real br_sum = eval_1to2_decay_branch_weights(res_id, m_R, use_med_xs_global, dspec, br_w);
            if (br_sum <= Real(0)) continue;
            PhiloxRng drng(seed ^ 0xDEC41ULL, step_tag, static_cast<std::uint64_t>(idx));
            const Real p_dec = -std::expm1(-(br_sum / static_cast<Real>(phys::HBARC)) * (m_R / E_R) * dt_sub);
            if (drng.uniform_real() >= p_dec) continue;

            const Real tgt = drng.uniform_real() * br_sum;
            Real acc = Real(0); int ch = 0;
            for (int b = 0; b < dspec.n_branches; ++b) { acc += br_w[b]; if (tgt <= acc) { ch = b; break; } }
            const int d1 = dspec.branches[ch].d1, d2 = dspec.branches[ch].d2;
            const Real ma = static_cast<Real>(get_species_info(d1).pole_mass_gev);
            const Real mb = static_cast<Real>(get_species_info(d2).pole_mass_gev);
            if (!use_med_xs_global && m_R <= ma + mb + Real(1.0e-5)) continue;

            const Real rx = sx[k], ry = sy[k], rz = sz[k];
            const FourVector p_res{E_R, static_cast<Real>(spx[k]), static_cast<Real>(spy[k]), static_cast<Real>(spz[k])};
            const Real cth = Real(1) - Real(2) * drng.uniform_real();
            const Real phi = static_cast<Real>(phys::TWO_PI) * drng.uniform_real();
            FourVector pa{}, pb{};
            if (use_med_ec_global) {
                const Real omega_in = E_R + eval_pair_env_pot_warp(
                    lane, n_cur, k, -1, res_id, rx, ry, rz, p_res.x, p_res.y, p_res.z,
                    -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                    width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev, E_R);
                const Real sth = std::sqrt(std::max(Real(0), Real(1) - cth * cth));
                Real q_med = Real(0), jac_ratio = Real(1);
                if (!solve_qmd_2body_warp(
                        lane, n_cur, k, -1, d1, ma, rx, ry, rz, d2, mb, rx, ry, rz,
                        p_res.x, p_res.y, p_res.z, sth * std::cos(phi), sth * std::sin(phi), cth,
                        two_body_p_cm(m_R, ma, mb), omega_in, width_L, eos, gcfg,
                        sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, pa, pb,
                        use_med_xs_global ? &q_med : nullptr, use_med_xs_global ? &jac_ratio : nullptr, v_rt_ev, v_E_ev)) {
                    continue;
                }
                if (use_med_xs_global && drng.uniform_real() * br_w[ch] >=
                        eval_1to2_decay_med_weight(res_id, ch, m_R, ma, mb, q_med, jac_ratio)) {
                    continue;
                }
            } else {
                decay_isotropic_1to2(p_res, m_R, ma, mb, cth, phi, pa, pb);
            }
            const std::int16_t ssp_d1 = pack_ssp(d1, res_spin);
            const std::int16_t ssp_d2 = pack_ssp(d2, -res_spin);
            if (pauli_on) {
                const Real fa = eval_wigner_pauli_warp(lane, n_cur, k, -1, ssp_d1, rx, ry, rz, pa.x, pa.y, pa.z,
                                                       width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                const Real fb = eval_wigner_pauli_warp(lane, n_cur, k, -1, ssp_d2, rx, ry, rz, pb.x, pb.y, pb.z,
                                                       width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                if (drng.uniform_real() >= (Real(1) - fa) * (Real(1) - fb)) { if (lane == 0) ++n_pblk; continue; }
            }
            const int k_out2 = n_cur++;
            if (lane == 0) {
                v.species[idx] = d1; v.mass[idx] = ma;
                v.E[idx] = pa.t; v.px[idx] = pa.x; v.py[idx] = pa.y; v.pz[idx] = pa.z;
                v.collided[idx] = 4;
                if (v.spin) v.spin[idx] = static_cast<std::int8_t>(res_spin);
                spx[k] = static_cast<float>(pa.x); spy[k] = static_cast<float>(pa.y); spz[k] = static_cast<float>(pa.z);
                ssp[k] = ssp_d1;

                const int out2 = base + k_out2;
                v.active[out2] = 1;
                v.x[out2] = rx; v.y[out2] = ry; v.z[out2] = rz;
                v.E[out2] = pb.t; v.px[out2] = pb.x; v.py[out2] = pb.y; v.pz[out2] = pb.z;
                v.mass[out2] = mb; v.species[out2] = d2;
                v.collided[out2] = 4; v.ever_dense[out2] = v.ever_dense[idx];
                if (v.rho_tilde) v.rho_tilde[out2] = (get_species_info(d2).baryon_num > 0) ? v.rho_tilde[idx] : Real(0);
                if (v.rho_tilde && get_species_info(d1).baryon_num <= 0) v.rho_tilde[idx] = Real(0);
                if (v.spin) v.spin[out2] = static_cast<std::int8_t>(-res_spin);
                if (v.hcgf_grp) v.hcgf_grp[out2] = v.hcgf_grp[idx];
                sx[k_out2] = static_cast<float>(rx); sy[k_out2] = static_cast<float>(ry); sz[k_out2] = static_cast<float>(rz);
                spx[k_out2] = static_cast<float>(pb.x); spy[k_out2] = static_cast<float>(pb.y); spz[k_out2] = static_cast<float>(pb.z);
                ssp[k_out2] = ssp_d2;
                s_busy[k_out2] = 0;
                ++n_dec;
            }
            __syncwarp(0xFFFFFFFFU);
        }
        if (lane == 0) {
            v.event_cnt[e] = n_cur;
            s_n_live = n_cur;
            if (n_dec > 0) atomicAdd(&d_stats[4], n_dec);
            if (n_pblk > 0) atomicAdd(&d_stats[6], n_pblk);
        }
    }
    __syncthreads();

    const int n_e = s_n_live;
    if (n_e < 2) return;
    const Real inv_4Lc = Real(1) / (Real(4) * coll_L);
    const Real norm_Lc = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(coll_L), 1.5));
    const Real r2_cut = Real(32) * coll_L;
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());

    // Step 2: Unbiased randomized parallel spatial filter of close intra-event pairs
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    const int total_pairs = (n_lim * (n_lim - 1)) / 2;
    __shared__ int s_pair_off, s_pair_stride;
    if (threadIdx.x == 0) {
        if (total_pairs > 1) {
            PhiloxRng prng_perm(seed ^ 0x51A7E2ULL, step_tag, static_cast<std::uint64_t>(e));
            s_pair_off = static_cast<int>(prng_perm.uniform_int(static_cast<std::uint32_t>(total_pairs)));
            int pst = static_cast<int>(prng_perm.uniform_int(static_cast<std::uint32_t>(total_pairs - 1))) + 1;
            for (int tr = 0; tr < total_pairs; ++tr) {
                int a = pst, b = total_pairs;
                while (b != 0) { const int t = a % b; a = b; b = t; }
                if (a == 1) break;
                pst = (pst % (total_pairs - 1)) + 1;
            }
            s_pair_stride = pst;
        } else {
            s_pair_off = 0;
            s_pair_stride = 1;
        }
    }
    __syncthreads();

    for (int m_idx = threadIdx.x; m_idx < total_pairs; m_idx += TPB) {
        const int p_idx = static_cast<int>(
            (static_cast<std::uint64_t>(s_pair_off) + static_cast<std::uint64_t>(m_idx) * static_cast<std::uint64_t>(s_pair_stride)) %
            static_cast<std::uint64_t>(total_pairs));
        const int i = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * static_cast<float>(p_idx))) * 0.5f);
        const int i_adj = (i * (i - 1) / 2 > p_idx) ? (i - 1) : ((i + 1) * i / 2 <= p_idx ? (i + 1) : i);
        const int j = p_idx - (i_adj * (i_adj - 1)) / 2;
        if (pauli_on && v.collided[base + j] < 0 && v.collided[base + j] == v.collided[base + i_adj]) continue;
        const Real dx = min_image_delta(static_cast<Real>(sx[j] - sx[i_adj]), lx, gcfg.boundary);
        const Real dy = min_image_delta(static_cast<Real>(sy[j] - sy[i_adj]), ly, gcfg.boundary);
        const Real dz = min_image_delta(static_cast<Real>(sz[j] - sz[i_adj]), lz, gcfg.boundary);
        if (dx * dx + dy * dy + dz * dz < r2_cut) {
            const int slot = atomicAdd(&s_n_close, 1);
            if (slot < QMD_CLOSE_MAX) {
                s_close[slot] = static_cast<std::uint32_t>(j) | (static_cast<std::uint32_t>(i_adj) << 16);
            }
        }
    }
    __syncthreads();

    const int n_close_tot = s_n_close;
    if (n_close_tot == 0) return;
    const int n_pool = (n_close_tot < QMD_CLOSE_MAX) ? n_close_tot : QMD_CLOSE_MAX;
    constexpr int MAX_PAIR_EVAL = 4 * TPB;
    const int n_eval = (n_pool < MAX_PAIR_EVAL) ? n_pool : MAX_PAIR_EVAL;
    const Real sub_mult = static_cast<Real>(n_close_tot) / static_cast<Real>(n_eval);

    __shared__ int s_sub_off, s_sub_stride;
    if (threadIdx.x == 0) {
        atomicAdd(&d_stats[0], static_cast<unsigned long long>(n_eval));
        if (n_pool > MAX_PAIR_EVAL) {
            PhiloxRng brng(seed ^ 0x77AA33ULL, step_tag, static_cast<std::uint64_t>(e));
            s_sub_off = static_cast<int>(brng.uniform_int(static_cast<std::uint32_t>(n_pool)));
            int st = static_cast<int>(brng.uniform_int(static_cast<std::uint32_t>(n_pool - 1))) + 1;
            for (int tr = 0; tr < n_pool; ++tr) {
                int a = st, b = n_pool;
                while (b != 0) { const int t = a % b; a = b; b = t; }
                if (a == 1) break;
                st = (st % (n_pool - 1)) + 1;
            }
            s_sub_stride = st;
        } else {
            s_sub_off = 0;
            s_sub_stride = 1;
        }
    }
    __syncthreads();

    // Step 3: Up to 2 pairs per thread parallel cross-section + wavepacket-overlap probability test
    Real l_max_p = Real(0);
    unsigned long long l_ovf = 0;
    for (int t_eval = threadIdx.x; t_eval < n_eval; t_eval += TPB) {
        const int c = (s_sub_off + t_eval * s_sub_stride) % n_pool;
        const std::uint32_t pk = s_close[c];
        const int k1 = static_cast<int>(pk & 0xFFFFU), k2 = static_cast<int>(pk >> 16);
        const int idx1 = base + k1, idx2 = base + k2;
        const Real dx = min_image_delta(static_cast<Real>(sx[k1] - sx[k2]), lx, gcfg.boundary);
        const Real dy = min_image_delta(static_cast<Real>(sy[k1] - sy[k2]), ly, gcfg.boundary);
        const Real dz = min_image_delta(static_cast<Real>(sz[k1] - sz[k2]), lz, gcfg.boundary);
        const FourVector p1_ev{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
        const FourVector p2_ev{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
        const Real rho_ij = eval_qmd_pair_cm_overlap(dx, dy, dz, p1_ev, p2_ev, inv_4Lc, norm_Lc);
        if (rho_ij <= Real(0)) continue;

        PairKinematics kin{};
        const Real rho_p0 = (use_med_xs_global && v.rho_tilde) ? (Real(0.5) * (v.rho_tilde[idx1] + v.rho_tilde[idx2])) : Real(0);
        const Real w_tot = compute_pair_wtot_fm2(
            unpack_sp(ssp[k1]), v.mass[idx1], p1_ev,
            unpack_sp(ssp[k2]), v.mass[idx2], p2_ev,
            xs_cfg, rxn_cfg, *d_norms, use_med_xs_global, kin, rho_p0);
        const Real prob = w_tot * dt_sub * rho_ij * sub_mult;
        if (prob > l_max_p) l_max_p = prob;
        if (prob > Real(1)) ++l_ovf;

        PhiloxRng prng(seed, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
        if (prng.uniform_real() < prob) {
            const int h = atomicAdd(&s_n_hits, 1);
            if (h < QMD_HIT_MAX) { s_hits[h] = pk; s_hit_w[h] = static_cast<float>(w_tot); }
        }
    }
    if (l_ovf > 0) atomicAdd(&d_stats[5], l_ovf);
    if (l_max_p > Real(0)) portable_atomic_max_double(d_max_prob, static_cast<double>(l_max_p));
    __syncthreads();

    // Step 4: Warp-0 cooperative reaction commits in shared memory (~1-8 hits/substep, 32-wide reduction)
    if (threadIdx.x < 32 && s_n_hits > 0) {
        const int lane = threadIdx.x;
        const int nh = (s_n_hits < QMD_HIT_MAX) ? s_n_hits : QMD_HIT_MAX;
        if (lane == 0) {
            PhiloxRng srng(seed ^ 0x511FFULL, step_tag, static_cast<std::uint64_t>(e));
            for (int k = nh - 1; k > 0; --k) {
                const int j = static_cast<int>(srng.uniform_int(static_cast<std::uint32_t>(k + 1)));
                const std::uint32_t tp = s_hits[k]; s_hits[k] = s_hits[j]; s_hits[j] = tp;
                const float tw = s_hit_w[k]; s_hit_w[k] = s_hit_w[j]; s_hit_w[j] = tw;
            }
        }
        __syncwarp(0xFFFFFFFFU);

        unsigned long long c_el = 0, c_in = 0, c_fm = 0, c_pb = 0;
        const bool use_med_ec = use_med_ec_global;
        const bool use_med_xs = use_med_xs_global;
        constexpr Real EL_MED_MAJ = Real(1.65);

        for (int h = 0; h < nh; ++h) {
            const std::uint32_t pk = s_hits[h];
            const int k1 = static_cast<int>(pk & 0xFFFFU), k2 = static_cast<int>(pk >> 16);
            if (s_busy[k1] || s_busy[k2] || ssp[k1] < 0 || ssp[k2] < 0) continue;

            const int idx1 = base + k1, idx2 = base + k2;
            const std::int16_t ssp1 = ssp[k1], ssp2 = ssp[k2];
            const int id1 = unpack_sp(ssp1), id2 = unpack_sp(ssp2);
            const int spin1 = unpack_spin_sgn(ssp1), spin2 = unpack_spin_sgn(ssp2);
            const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
            const FourVector p1_in{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
            const FourVector p2_in{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
            const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
            if (kin.p_cm <= Real(1.0e-7) || kin.v_moller <= Real(1.0e-7)) continue;

            const Real rho_p1 = (use_med_xs && v.rho_tilde) ? (Real(0.5) * (v.rho_tilde[idx1] + v.rho_tilde[idx2])) : Real(0);
            const Real w_el_vac = rxn_cfg.enable_elastic ? (kin.v_moller * elastic_cross_section_fm2(id1, id2, kin, xs_cfg, rho_p1)) : Real(0);
            const Real w_el = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;
            int inel_ch[24], inel_out3[24], inel_out4[24], n_inel = 0;
            Real inel_w[24];
            const Real w_inel_sum = rxn_cfg.enable_inelastic_2to2
                ? scan_inelastic_2to2_majorants(id1, id2, p1_in, p2_in, kin.sqrt_s,
                                                rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                                rxn_cfg.inelastic_scale, rxn_cfg.inel_model, *d_norms,
                                                inel_ch, inel_out3, inel_out4, inel_w, &n_inel, 24)
                : Real(0);
            int form_res = -1;
            const Real w_form = qmd_single_formation_majorant_fm2(id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, *d_norms, use_med_xs, form_res);
            const Real w_tot = w_el + w_inel_sum + w_form;
            if (w_tot <= Real(0)) continue;

            PhiloxRng crng(seed ^ 0xA1B2C3ULL, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
            const Real sel = crng.uniform_real() * w_tot;
            const Real x1 = sx[k1], y1 = sy[k1], z1 = sz[k1];
            const Real x2 = sx[k2], y2 = sy[k2], z2 = sz[k2];
            const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
            const Real P2t = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
            const Real omega_in = use_med_ec
                ? (p1_in.t + p2_in.t + eval_pair_env_pot_warp(
                      lane, n_e, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
                      id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp,
                      v_rt_ev, v_E_ev, p1_in.t, p2_in.t))
                : (p1_in.t + p2_in.t);

            int rc = 0;
            if (sel < w_el) {
                Real cos_theta = Real(0), phi = Real(0);
                sample_elastic_angles(id1, id2, kin, xs_cfg, crng, cos_theta, phi);
                FourVector p1_out{}, p2_out{};
                bool ok = true;
                if (use_med_ec) {
                    Real nx = Real(0), ny = Real(0), nz = Real(1);
                    cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
                    Real q_med = kin.p_cm, jac_ratio = Real(1);
                    ok = solve_qmd_2body_warp(
                        lane, n_e, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                        Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in,
                        width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p1_out, p2_out,
                        use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr, v_rt_ev, v_E_ev);
                    if (ok && use_med_xs) {
                        const Real w_med_j = eval_2to2_elastic_med_weight(w_el_vac, m1, m2, kin.p_cm, kin.sqrt_s, q_med, jac_ratio);
                        const Real w_hi = eval_urqmd_hi_weight(rho_p1, xs_cfg);
                        const Real w_acc = (Real(1) - w_hi) * w_med_j + w_hi * w_el_vac;
                        if (crng.uniform_real() * w_el >= w_acc) ok = false;
                    }
                } else {
                    scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cos_theta, phi, p1_out, p2_out);
                }
                if (ok && pauli_on) {
                    const Real f3 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp1, x1, y1, z1, p1_out.x, p1_out.y, p1_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    const Real f4 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp2, x2, y2, z2, p2_out.x, p2_out.y, p2_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    if (crng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) { if (lane == 0) ++c_pb; ok = false; }
                }
                if (ok) {
                    if (lane == 0) {
                        v.E[idx1] = p1_out.t; v.px[idx1] = p1_out.x; v.py[idx1] = p1_out.y; v.pz[idx1] = p1_out.z;
                        v.E[idx2] = p2_out.t; v.px[idx2] = p2_out.x; v.py[idx2] = p2_out.y; v.pz[idx2] = p2_out.z;
                        v.collided[idx1] = v.collided[idx2] = 1;
                        spx[k1] = static_cast<float>(p1_out.x); spy[k1] = static_cast<float>(p1_out.y); spz[k1] = static_cast<float>(p1_out.z);
                        spx[k2] = static_cast<float>(p2_out.x); spy[k2] = static_cast<float>(p2_out.y); spz[k2] = static_cast<float>(p2_out.z);
                    }
                    rc = 1;
                }
            } else if (sel < w_el + w_inel_sum && n_inel > 0) {
                const Real target = sel - w_el;
                Real acc = Real(0); int chosen = n_inel - 1;
                for (int k = 0; k < n_inel; ++k) { acc += inel_w[k]; if (target <= acc) { chosen = k; break; } }
                const int chosen_ch = inel_ch[chosen];
                const int out3 = inel_out3[chosen], out4 = inel_out4[chosen];
                const SpeciesInfo sp3 = get_species_info(out3), sp4 = get_species_info(out4);
                Real m3 = static_cast<Real>(sp3.pole_mass_gev), m4 = static_cast<Real>(sp4.pole_mass_gev);
                Real s_avail_sqrt = kin.sqrt_s, s_sym_sqrt = kin.sqrt_s;
                bool ok = true;
                Real sigma_sym_med = Real(0);
                if (use_med_xs) {
                    const BinaryInelasticChannel bch = get_inelastic_2to2_channel(chosen_ch);
                    const Real ma0 = static_cast<Real>(get_species_info(bch.a).pole_mass_gev);
                    const Real mb0 = static_cast<Real>(get_species_info(bch.b).pole_mass_gev);
                    const Real mc0 = static_cast<Real>(get_species_info(bch.c).pole_mass_gev);
                    const Real md0 = static_cast<Real>(get_species_info(bch.d).pole_mass_gev);
                    const Real fa = ma0 / (ma0 + mb0), fb = Real(1) - fa;
                    const Real fc = mc0 / (mc0 + md0), fd = Real(1) - fc;
                    const Real u_ab0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, bch.a, x1, y1, z1, fa * Pxt, fa * Pyt, fa * Pzt,
                        bch.b, x2, y2, z2, fb * Pxt, fb * Pyt, fb * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev);
                    const Real u_cd0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, bch.c, x1, y1, z1, fc * Pxt, fc * Pyt, fc * Pzt,
                        bch.d, x2, y2, z2, fd * Pxt, fd * Pyt, fd * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev);
                    const Real e_sym = omega_in - Real(0.5) * (u_ab0 + u_cd0);
                    const Real s_sym2 = e_sym * e_sym - P2t;
                    if (e_sym <= Real(0) || s_sym2 <= Real(0)) ok = false;
                    else {
                        s_sym_sqrt = std::sqrt(s_sym2);
                        sigma_sym_med = inelastic_2to2_sigma_sym_fm2(chosen_ch, s_sym_sqrt, rxn_cfg.inelastic_scale, rxn_cfg.inel_model, *d_norms);
                        if (sigma_sym_med <= Real(0)) ok = false;
                        else if (is_obe_delta_channel(chosen_ch)) {
                            const Real u_med = std::min(Real(2.5), rho_p1 / static_cast<Real>(eos.rho0_fm3));
                            sigma_sym_med *= (Real(1) + Real(0.45) * u_med);
                        }
                    }
                }
                if (ok && use_med_ec && (sp3.is_excited || sp4.is_excited)) {
                    const Real f3 = m3 / (m3 + m4), f4 = Real(1) - f3;
                    const Real u0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, out3, x1, y1, z1, f3 * Pxt, f3 * Pyt, f3 * Pzt,
                        out4, x2, y2, z2, f4 * Pxt, f4 * Pyt, f4 * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev);
                    const Real ek = omega_in - u0 + (use_med_xs ? Real(0.008) : Real(0));
                    const Real s_eff = ek * ek - P2t;
                    if (ek <= Real(0) || s_eff <= Real(0)) ok = false;
                    else s_avail_sqrt = std::sqrt(s_eff);
                }
                if (ok && sp3.is_excited && !sp4.is_excited) {
                    if (s_avail_sqrt <= resonance_min_mass(out3) + m4 + Real(1.0e-5)) ok = false;
                    else m3 = sample_breit_wigner_2to2_mass(out3, s_avail_sqrt, m4, crng);
                } else if (ok && !sp3.is_excited && sp4.is_excited) {
                    if (s_avail_sqrt <= m3 + resonance_min_mass(out4) + Real(1.0e-5)) ok = false;
                    else m4 = sample_breit_wigner_2to2_mass(out4, s_avail_sqrt, m3, crng);
                } else if (ok && sp3.is_excited && sp4.is_excited) {
                    if (!sample_double_breit_wigner_2to2_masses(out3, out4, s_avail_sqrt, *d_norms, crng, m3, m4)) ok = false;
                }
                const Real p_cm_out = ok ? two_body_p_cm(s_avail_sqrt, m3, m4) : Real(0);
                if (ok && !use_med_ec && p_cm_out <= Real(0)) ok = false;
                FourVector p3_out{}, p4_out{};
                if (ok) {
                    Real cos_theta = Real(0), phi = Real(0);
                    sample_inelastic_angles(chosen_ch, s_sym_sqrt, rxn_cfg.inel_model, xs_cfg.angular_mode, crng, cos_theta, phi);
                    if (use_med_ec) {
                        Real nx = Real(0), ny = Real(0), nz = Real(1);
                        cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
                        Real q_med = p_cm_out, jac_ratio = Real(1);
                        ok = solve_qmd_2body_warp(
                            lane, n_e, k1, k2, out3, m3, x1, y1, z1, out4, m4, x2, y2, z2,
                            Pxt, Pyt, Pzt, nx, ny, nz,
                            p_cm_out, omega_in, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p3_out, p4_out,
                            use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr, v_rt_ev, v_E_ev);
                        if (ok && use_med_xs && crng.uniform_real() * inel_w[chosen] >=
                                eval_2to2_inel_med_weight(out3, out4, m3, m4, p1_in.t, p2_in.t, s_avail_sqrt,
                                                          p_cm_out, q_med, jac_ratio, sigma_sym_med, *d_norms)) {
                            ok = false;
                        }
                    } else {
                        scatter_general_2to2(p1_in, p2_in, kin.sqrt_s, m3, m4, p_cm_out, cos_theta, phi, p3_out, p4_out);
                    }
                }
                const std::int16_t ssp_out3 = pack_ssp(out3, spin1), ssp_out4 = pack_ssp(out4, spin2);
                if (ok && pauli_on) {
                    const Real f3 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp_out3, x1, y1, z1, p3_out.x, p3_out.y, p3_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    const Real f4 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp_out4, x2, y2, z2, p4_out.x, p4_out.y, p4_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    if (crng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) { if (lane == 0) ++c_pb; ok = false; }
                }
                if (ok) {
                    if (lane == 0) {
                        v.species[idx1] = out3; v.mass[idx1] = m3;
                        v.E[idx1] = p3_out.t; v.px[idx1] = p3_out.x; v.py[idx1] = p3_out.y; v.pz[idx1] = p3_out.z;
                        v.species[idx2] = out4; v.mass[idx2] = m4;
                        v.E[idx2] = p4_out.t; v.px[idx2] = p4_out.x; v.py[idx2] = p4_out.y; v.pz[idx2] = p4_out.z;
                        v.collided[idx1] = v.collided[idx2] = 2;
                        if (v.hcgf_grp && get_species_info(id1).baryon_num != sp3.baryon_num) {
                            const std::int8_t tg = v.hcgf_grp[idx1];
                            v.hcgf_grp[idx1] = v.hcgf_grp[idx2];
                            v.hcgf_grp[idx2] = tg;
                        }
                        const std::uint8_t ed = (v.ever_dense[idx1] || v.ever_dense[idx2]) ? 1 : 0;
                        v.ever_dense[idx1] = v.ever_dense[idx2] = ed;
                        ssp[k1] = ssp_out3; ssp[k2] = ssp_out4;
                        spx[k1] = static_cast<float>(p3_out.x); spy[k1] = static_cast<float>(p3_out.y); spz[k1] = static_cast<float>(p3_out.z);
                        spx[k2] = static_cast<float>(p4_out.x); spy[k2] = static_cast<float>(p4_out.y); spz[k2] = static_cast<float>(p4_out.z);
                    }
                    rc = 2;
                }
            } else if (form_res >= 0 && w_form > Real(0)) {
                Real w_form_sel = w_form;
                qmd_single_formation_majorant_fm2(
                    id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, *d_norms, use_med_xs, form_res,
                    (sel - w_el - w_inel_sum) / w_form, &w_form_sel);
                const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
                Real rx = x1, ry = y1, rz = z1;
                if (sp1.baryon_num == 0 && sp2.baryon_num > 0) { rx = x2; ry = y2; rz = z2; }
                else if (sp1.baryon_num > 0 && sp2.baryon_num > 0) {
                    const Real es = p1_in.t + p2_in.t;
                    rx = (p1_in.t * x1 + p2_in.t * x2) / es; ry = (p1_in.t * y1 + p2_in.t * y2) / es; rz = (p1_in.t * z1 + p2_in.t * z2) / es;
                }
                Real E_R = p1_in.t + p2_in.t;
                if (use_med_ec && form_res >= 0) {
                    const Real E_R0 = omega_in - eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                        -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                        width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev, p1_in.t + p2_in.t);
                    E_R = (E_R0 > Real(0))
                        ? (omega_in - eval_pair_env_pot_warp(
                              lane, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                              -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                              width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, v_rt_ev, v_E_ev, E_R0))
                        : E_R0;
                }
                const Real m_R_sq = E_R * E_R - P2t;
                const Real m_th = (form_res >= 0) ? (resonance_min_mass(form_res) + Real(1.0e-5)) : Real(1.0e9);
                if (form_res >= 0 && w_form_sel > Real(0) && E_R > Real(0) && m_R_sq > m_th * m_th) {
                    const Real m_R_formed = std::sqrt(m_R_sq);
                    bool ok_fm = true;
                    if (use_med_xs) {
                        const Real w_form_med = formation_in_medium_vmoller_sigma_fm2(
                            id1, id2, p1_in, p2_in, kin.sqrt_s, m_R_formed, form_res, *d_norms);
                        if (crng.uniform_real() * w_form_sel >= w_form_med) ok_fm = false;
                    }
                    if (ok_fm) {
                        if (lane == 0) {
                            v.species[idx1] = form_res; v.mass[idx1] = m_R_formed;
                            v.E[idx1] = E_R; v.px[idx1] = Pxt; v.py[idx1] = Pyt; v.pz[idx1] = Pzt;
                            v.x[idx1] = rx; v.y[idx1] = ry; v.z[idx1] = rz;
                            v.collided[idx1] = 3;
                            if (v.hcgf_grp && sp1.baryon_num == 0 && sp2.baryon_num > 0) v.hcgf_grp[idx1] = v.hcgf_grp[idx2];
                            v.ever_dense[idx1] = (v.ever_dense[idx1] || v.ever_dense[idx2]) ? 1 : 0;
                            v.active[idx2] = 0;
                            ssp[k1] = pack_ssp(form_res, spin1); ssp[k2] = -1;
                            sx[k1] = static_cast<float>(rx); sy[k1] = static_cast<float>(ry); sz[k1] = static_cast<float>(rz);
                            spx[k1] = static_cast<float>(Pxt); spy[k1] = static_cast<float>(Pyt); spz[k1] = static_cast<float>(Pzt);
                        }
                        rc = 3;
                    }
                }
            }
            if (rc > 0 && lane == 0) {
                s_busy[k1] = s_busy[k2] = 1;
                if (rc == 1) ++c_el; else if (rc == 2) ++c_in; else if (rc == 3) ++c_fm;
            }
            __syncwarp(0xFFFFFFFFU);
        }
        if (lane == 0) {
            if (c_el > 0) atomicAdd(&d_stats[1], c_el);
            if (c_in > 0) atomicAdd(&d_stats[2], c_in);
            if (c_fm > 0) atomicAdd(&d_stats[3], c_fm);
            if (c_pb > 0) atomicAdd(&d_stats[6], c_pb);
        }
    }

    // Step 5: 8-Warp parallel CoMD screening + Warp-0 det(B)-ascending fermion exchange pass (Papa et al., PRC 64, 024612)
    // Active in stationary periodic Fermi boxes when conservative V_Pauli (PQMD) is off; skipped in open HIC to preserve collective flow.
    if (antisym_on && (gcfg.boundary == BoundaryMode::PeriodicBox) && !eos.pauli_potential_enabled && pauli_on && rxn_cfg.enable_elastic && ((step_tag & 1ULL) == 0ULL) && n_e >= 2) {
        __syncthreads();
        const int n_co = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
        if (threadIdx.x == 0) {
            s_n_hits = 0;
            int co_off0 = 0, co_st0 = 1;
            if (n_co > 1) {
                PhiloxRng cr(seed ^ 0xC04D55ULL, step_tag, static_cast<std::uint64_t>(e));
                co_off0 = static_cast<int>(cr.uniform_int(static_cast<std::uint32_t>(n_co)));
                co_st0 = static_cast<int>(cr.uniform_int(static_cast<std::uint32_t>(n_co - 1))) + 1;
                for (int tr = 0; tr < n_co; ++tr) {
                    int a = co_st0, b = n_co;
                    while (b != 0) { const int t = a % b; a = b; b = t; }
                    if (a == 1) break;
                    co_st0 = (co_st0 % (n_co - 1)) + 1;
                }
            }
            s_n_live = co_off0;
            s_n_close = co_st0;
        }
        __syncthreads();

        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int co_off = s_n_live, co_st = s_n_close;
        const int max_chk = (n_co < 160) ? n_co : 160;
        const float fmax_co = static_cast<float>(comd_f_max);
        const float pauli_Lf = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
        const float L_efff = 2.0f * pauli_Lf;
        const float inv_4Lp = 1.0f / (4.0f * L_efff);
        const float L_hb2 = L_efff / static_cast<float>(phys::HBARC * phys::HBARC);

        // Phase 5a: All 8 warps screen candidate nucleons in parallel for Pauli overlap violations
        for (int it = warp_id; it < max_chk; it += (TPB / 32)) {
            const int k1 = static_cast<int>((static_cast<std::uint64_t>(co_off) +
                           static_cast<std::uint64_t>(it) * static_cast<std::uint64_t>(co_st)) % static_cast<std::uint64_t>(n_co));
            if (s_busy[k1] || ssp[k1] < 0) continue;
            const std::int16_t ssp1 = ssp[k1];
            const int id1 = unpack_sp(ssp1);
            if (id1 != PROTON && id1 != NEUTRON) continue;
            int k2 = -1;
            const float f1_pre = eval_comd_overlap_warp(
                lane, n_co, k1, -1, ssp1, sx[k1], sy[k1], sz[k1], spx[k1], spy[k1], spz[k1],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[base + k1],
                eos.lorentz_wavepackets, &k2);
            if (lane == 0 && f1_pre > fmax_co && k2 >= 0 && !s_busy[k2] && ssp[k2] >= 0) {
                const int slot = atomicAdd(&s_n_hits, 1);
                if (slot < 24) {
                    s_hits[slot] = static_cast<std::uint32_t>(k1) | (static_cast<std::uint32_t>(k2) << 16);
                }
            }
        }
        __syncthreads();

        // Phase 5b: Warp 0 commits conflict-free energy-conserving rotations on screened violators
        const int n_viol = (s_n_hits < 24) ? s_n_hits : 24;
        for (int it = 0; threadIdx.x < 32 && it < n_viol; ++it) {
            const int k1 = static_cast<int>(s_hits[it] & 0xFFFFU);
            const int k2 = static_cast<int>(s_hits[it] >> 16);
            if (s_busy[k1] || s_busy[k2] || ssp[k1] < 0 || ssp[k2] < 0) continue;
            const std::int16_t ssp1 = ssp[k1];
            const int id1 = unpack_sp(ssp1);
            if (id1 != PROTON && id1 != NEUTRON) continue;
            const int idx1 = base + k1;
            const float f1_old = eval_comd_overlap_warp(
                lane, n_co, k1, -1, ssp1, sx[k1], sy[k1], sz[k1], spx[k1], spy[k1], spz[k1],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[idx1],
                eos.lorentz_wavepackets, nullptr);
            if (f1_old <= fmax_co) continue;

            const std::int16_t ssp2 = ssp[k2];
            const int id2 = unpack_sp(ssp2);
            if (id2 != PROTON && id2 != NEUTRON) continue;
            const int idx2 = base + k2;
            const float f2_old = eval_comd_overlap_warp(
                lane, n_co, k2, -1, ssp2, sx[k2], sy[k2], sz[k2], spx[k2], spy[k2], spz[k2],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[idx2],
                eos.lorentz_wavepackets, nullptr);
            const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
            const FourVector p1_in{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
            const FourVector p2_in{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
            const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
            if (kin.p_cm <= Real(1.0e-6)) continue;

            const Real x1 = sx[k1], y1 = sy[k1], z1 = sz[k1], x2 = sx[k2], y2 = sy[k2], z2 = sz[k2];
            const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
            const Real omega_in = use_med_ec_global
                ? (p1_in.t + p2_in.t + eval_pair_env_pot_warp(
                      lane, n_co, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
                      id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp,
                      v_rt_ev, v_E_ev, p1_in.t, p2_in.t))
                : (p1_in.t + p2_in.t);
            const float dx12 = static_cast<float>(min_image_delta(x1 - x2, lx, gcfg.boundary));
            const float dy12 = static_cast<float>(min_image_delta(y1 - y2, ly, gcfg.boundary));
            const float dz12 = static_cast<float>(min_image_delta(z1 - z2, lz, gcfg.boundary));
            float r2_12 = dx12 * dx12 + dy12 * dy12 + dz12 * dz12;
            if (eos.lorentz_wavepackets) {
                const float inv_es = 1.0f / static_cast<float>(p1_in.t + p2_in.t);
                const float bx = static_cast<float>(Pxt) * inv_es, by = static_cast<float>(Pyt) * inv_es, bz = static_cast<float>(Pzt) * inv_es;
                const float b2 = bx * bx + by * by + bz * bz;
                const float br = bx * dx12 + by * dy12 + bz * dz12;
                r2_12 += (br * br) / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            }

            PhiloxRng erng(seed ^ 0xE7C4A9ULL, step_tag,
                           (static_cast<std::uint64_t>(e) << 32) | static_cast<std::uint32_t>((k1 << 16) | k2));
            for (int tr = 0; tr < 4; ++tr) {
                const Real cth = Real(1) - Real(2) * erng.uniform_real();
                const Real phi = static_cast<Real>(phys::TWO_PI) * erng.uniform_real();
                FourVector p1_try{}, p2_try{};
                bool ok = true;
                if (use_med_ec_global) {
                    Real nx = Real(0), ny = Real(0), nz = Real(1);
                    cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cth, phi, nx, ny, nz);
                    ok = solve_qmd_2body_warp(lane, n_co, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                                              Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in, width_L, eos, gcfg,
                                              sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p1_try, p2_try,
                                              nullptr, nullptr, v_rt_ev, v_E_ev);
                } else {
                    scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cth, phi, p1_try, p2_try);
                }
                if (!ok) continue;
                const float dpx = static_cast<float>(p1_try.x - p2_try.x);
                const float dpy = static_cast<float>(p1_try.y - p2_try.y);
                const float dpz = static_cast<float>(p1_try.z - p2_try.z);
                float p2_12 = dpx * dpx + dpy * dpy + dpz * dpz;
                if (eos.lorentz_wavepackets) {
                    const float dE = static_cast<float>(p1_try.t - p2_try.t);
                    if (p2_12 > dE * dE) p2_12 -= dE * dE;
                }
                const float ov12 = (ssp2 == ssp1) ? expf(-r2_12 * inv_4Lp - p2_12 * L_hb2) : 0.0f;
                const float f1_new = ov12 + eval_comd_overlap_warp(
                    lane, n_co, k1, k2, ssp1, sx[k1], sy[k1], sz[k1],
                    static_cast<float>(p1_try.x), static_cast<float>(p1_try.y), static_cast<float>(p1_try.z),
                    width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, 0, eos.lorentz_wavepackets, nullptr);
                const float f2_new = ov12 + eval_comd_overlap_warp(
                    lane, n_co, k1, k2, ssp2, sx[k2], sy[k2], sz[k2],
                    static_cast<float>(p2_try.x), static_cast<float>(p2_try.y), static_cast<float>(p2_try.z),
                    width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, 0, eos.lorentz_wavepackets, nullptr);
                if (f1_new + f2_new < f1_old + f2_old - 1.0e-4f && fmaxf(f1_new, f2_new) <= fmaxf(f1_old, f2_old)) {
                    if (lane == 0) {
                        v.E[idx1] = p1_try.t; v.px[idx1] = p1_try.x; v.py[idx1] = p1_try.y; v.pz[idx1] = p1_try.z;
                        v.E[idx2] = p2_try.t; v.px[idx2] = p2_try.x; v.py[idx2] = p2_try.y; v.pz[idx2] = p2_try.z;
                        spx[k1] = static_cast<float>(p1_try.x); spy[k1] = static_cast<float>(p1_try.y); spz[k1] = static_cast<float>(p1_try.z);
                        spx[k2] = static_cast<float>(p2_try.x); spy[k2] = static_cast<float>(p2_try.y); spz[k2] = static_cast<float>(p2_try.z);
                        s_busy[k1] = s_busy[k2] = 1;
                    }
                    __syncwarp(0xFFFFFFFFU);
                    break;
                }
            }
        }
    }
}

__global__ void latch_qmd_hcgf_grp_kernel(QmdEnsembleView v) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot || !v.hcgf_grp) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) { v.hcgf_grp[idx] = 0; return; }
    const int col = v.collided[idx];
    const bool is_pi = is_pion(v.species[idx]);
    v.hcgf_grp[idx] = (!is_pi && col == -1) ? std::int8_t(1)
                                            : ((!is_pi && col == -2) ? std::int8_t(2) : std::int8_t(0));
}

// Deposit QMD ensemble baryons & quasi-pions (pi + Delta) with canonical velocity onto 28-field HCGF grid
__global__ void deposit_qmd_hcgf_cic_kernel(QmdEnsembleView v, GridConfig gcfg, int nc, float inv_ev_dV,
                                            bool use_p_vel, float* d_raw, int grp_filter = -1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;
    if (grp_filter >= 0 && (v.hcgf_grp ? static_cast<int>(v.hcgf_grp[idx]) : 0) != grp_filter) return;

    const int sp_id = v.species[idx];
    const SpeciesInfo sp = get_species_info(sp_id);
    const bool is_pi = is_pion(sp_id);
    if (sp.baryon_num <= 0 && !is_pi) return;

    int c8[8]; float w8[8];
    if (!mf_detail::cic_stencil_8(static_cast<float>(v.x[idx]), static_cast<float>(v.y[idx]),
                                  static_cast<float>(v.z[idx]), gcfg, c8, w8)) return;

    const float px = static_cast<float>(v.px[idx]), py = static_cast<float>(v.py[idx]), pz = static_cast<float>(v.pz[idx]);
    if (is_pi) {
        const float inv_E = 1.0f / fmaxf(1.0e-6f, static_cast<float>(v.E[idx]));
        const float vx = px * inv_E, vy = py * inv_E, vz = pz * inv_E;
        const float qp = static_cast<float>(sp.charge);
        const float qvals[8] = {1.0f, vx, vy, vz, qp, qp * vx, qp * vy, qp * vz};
        for (int m = 0; m < 8; ++m) {
            const float w = w8[m] * inv_ev_dV;
            const int c = c8[m];
            for (int f = 0; f < 8; ++f) atomicAdd(&d_raw[(20 + f) * nc + c], w * qvals[f]);
        }
        return;
    }

    const bool is_del = is_delta(sp_id);
    const float m_gs = is_del ? static_cast<float>(phys::MASS_NUCLEON_AVG)
                              : static_cast<float>(v.mass[idx]);
    const float E_gs = sqrtf(m_gs * m_gs + px * px + py * py + pz * pz);
    const float inv_E_gs = 1.0f / E_gs;
    float vx = px * inv_E_gs, vy = py * inv_E_gs, vz = pz * inv_E_gs;
    if (use_p_vel) {
        const float inv_E_adv = 1.0f / static_cast<float>(v.E[idx]);
        vx += static_cast<float>(v.vx[idx]) - px * inv_E_adv;
        vy += static_cast<float>(v.vy[idx]) - py * inv_E_adv;
        vz += static_cast<float>(v.vz[idx]) - pz * inv_E_adv;
        const float v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > 0.9980f) {
            const float sc = 0.9990f / sqrtf(v2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    const float B = static_cast<float>(sp.baryon_num);
    const float Q = is_del ? ((1.0f + static_cast<float>(sp.charge)) / 3.0f) : static_cast<float>(sp.charge);
    const float t0x = 0.5f * (px + E_gs * vx), t0y = 0.5f * (py + E_gs * vy), t0z = 0.5f * (pz + E_gs * vz);
    const float txy = 0.5f * (px * vy + vx * py), txz = 0.5f * (px * vz + vx * pz), tyz = 0.5f * (py * vz + vy * pz);

    const float v_nuc = static_cast<float>(v.v_nuc[idx]);
    const float vals[20] = {
        E_gs, t0x, t0y, t0z, px * vx, txy, txz, py * vy, tyz, pz * vz,
        E_gs, B * v_nuc, B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
    };
    const float qpi_q = is_del ? ((2.0f * static_cast<float>(sp.charge) - 1.0f) / 3.0f) : 0.0f;
    for (int m = 0; m < 8; ++m) {
        const float w = w8[m] * inv_ev_dV;
        const int c = c8[m];
        for (int f = 0; f < 20; ++f) atomicAdd(&d_raw[f * nc + c], w * vals[f]);
        if (is_del) {
            atomicAdd(&d_raw[20 * nc + c], w);
            atomicAdd(&d_raw[21 * nc + c], w * vx);
            atomicAdd(&d_raw[22 * nc + c], w * vy);
            atomicAdd(&d_raw[23 * nc + c], w * vz);
            atomicAdd(&d_raw[24 * nc + c], w * qpi_q);
            atomicAdd(&d_raw[25 * nc + c], w * qpi_q * vx);
            atomicAdd(&d_raw[26 * nc + c], w * qpi_q * vy);
            atomicAdd(&d_raw[27 * nc + c], w * qpi_q * vz);
        }
    }
}

__global__ void finalize_qmd_hcgf_kernel(const float* __restrict__ d_raw, float* d_out, int nc, QmdEosParams eos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    float T00 = d_raw[0 * nc + c], t0x = d_raw[1 * nc + c], t0y = d_raw[2 * nc + c], t0z = d_raw[3 * nc + c];
    float txx = d_raw[4 * nc + c], txy = d_raw[5 * nc + c], txz = d_raw[6 * nc + c];
    float tyy = d_raw[7 * nc + c], tyz = d_raw[8 * nc + c], tzz = d_raw[9 * nc + c];
    const float T00_kin = d_raw[10 * nc + c], jv0 = d_raw[11 * nc + c];
    const float jb0 = d_raw[12 * nc + c], jbx = d_raw[13 * nc + c], jby = d_raw[14 * nc + c], jbz = d_raw[15 * nc + c];
    const float jq0 = d_raw[16 * nc + c], jqx = d_raw[17 * nc + c], jqy = d_raw[18 * nc + c], jqz = d_raw[19 * nc + c];

    float nb_e = 0.0f, eps_e = 0.0f, P_e = 0.0f, vx_e = 0.0f, vy_e = 0.0f, vz_e = 0.0f;
    hcgf_detail::eval_eckart_frame(jb0, jbx, jby, jbz, T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
                                   nb_e, eps_e, P_e, vx_e, vy_e, vz_e);
    float pkin_star[6] = {};
    if (nb_e > 1.0e-12f) {
        hcgf_detail::project_stress_to_rest_frame(vx_e, vy_e, vz_e, T00_kin, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz, pkin_star);
        if (eos.enabled) {
            // =====================================================================================
            // Covariant Eckart-Frame Interaction Stress-Energy Tensor:
            //   T_int^{mu nu} = (V_int* + P_int*) u_E^mu u_E^nu - P_int* eta^{mu nu}
            // where u_E^mu = J_B^mu / sqrt(J_B^2) is the baryon Eckart 4-velocity, V_int* = n_{B,E} v_bar
            // is the local rest-frame potential energy density, and P_int* = n_{B,E} v_bar + P_sk,corr + P_sym,corr
            // satisfies exact thermodynamic homogeneity e + P = n_B d(n_B e)/dn_B.
            // For HRG EoS inversion (eps_e), max(v_bar, v_mf_coarse) subtracts sub-grid QMD cluster
            // self-binding already represented by bound nuclear masses -B_A in the 58-species HRG table.
            // =====================================================================================
            const float v_bar = jv0 / fmaxf(jb0, 1.0e-12f);
            const float v_int = fmaxf(0.50f * nb_e * static_cast<float>(phys::MASS_NUCLEON_AVG) - eps_e, nb_e * v_bar);
            const float rho0 = static_cast<float>(eos.rho0_fm3);
            const float u_nb = nb_e / rho0;
            const float p_sk_corr = qmd_detail::eval_qmd_skyrme_pressure_corr(u_nb, eos);
            const float u0 = 1.0f / sqrtf(fmaxf(1.0e-3f, 1.0f - (vx_e * vx_e + vy_e * vy_e + vz_e * vz_e)));
            const float nq_lrf = u0 * (jq0 - (vx_e * jqx + vy_e * jqy + vz_e * jqz));
            const float yp_loc = fminf(0.98f, fmaxf(0.02f, nq_lrf / nb_e));
            const float delta = 1.0f - 2.0f * yp_loc;
            float p_sym_corr = 0.0f;
            if (eos.has_nonlin_sym()) {
                p_sym_corr = static_cast<float>(eos.S_pot_gev) * rho0 * (u_nb * u_nb * u_nb) *
                             qmd_detail::eval_sym_dphi_du(u_nb, eos) * (delta * delta);
            }
            float p_md_corr = 0.0f;
            if (eos.has_density_dep_md()) {
                float psi_m = 1.0f, dpsi_m = 0.0f, il2_m = 0.0f, dil2_m = 0.0f;
                eval_qmd_md_density_factors(u_nb, eos, psi_m, dpsi_m, il2_m, dil2_m);
                const float e_kin_b = fmaxf(0.0f, eps_e / nb_e - static_cast<float>(phys::MASS_NUCLEON_AVG));
                const float q2_m = 4.0f * static_cast<float>(phys::MASS_NUCLEON_AVG) * e_kin_b;
                const float D_m = 1.0f + q2_m * il2_m;
                const float c_m = 0.5f * (static_cast<float>(eos.C_md_gev) + static_cast<float>(eos.C_md_iso_gev) * (delta * delta));
                p_md_corr = rho0 * (u_nb * u_nb * u_nb) * c_m * (dpsi_m / D_m - psi_m * q2_m * dil2_m / (D_m * D_m));
            }
            const float p_int = (nb_e * v_bar) + p_sk_corr + p_sym_corr + p_md_corr;
            const float w_int = v_int + p_int;
            const float ux = u0 * vx_e, uy = u0 * vy_e, uz = u0 * vz_e;
            T00 += w_int * u0 * u0 - p_int;
            t0x += w_int * u0 * ux; t0y += w_int * u0 * uy; t0z += w_int * u0 * uz;
            txx += w_int * ux * ux + p_int; txy += w_int * ux * uy; txz += w_int * ux * uz;
            tyy += w_int * uy * uy + p_int; tyz += w_int * uy * uz; tzz += w_int * uz * uz + p_int;

            eps_e += v_int;
            P_e += p_int;
        }
    }
    const float vals[24] = {
        T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
        jb0, jbx, jby, jbz, jq0, jqx, jqy, jqz,
        eps_e, P_e, nb_e, vx_e, vy_e, vz_e
    };
    for (int f = 0; f < 24; ++f) d_out[f * nc + c] = vals[f];
    for (int s = 0; s < 6; ++s)  d_out[(24 + s) * nc + c] = pkin_star[s];
}

__global__ void deconvolve_qmd_hcgf_subcell_grad_kernel(float* d_out, int nc, GridConfig gcfg) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const float* nb_f = d_out + 20 * nc;
    if (nb_f[c] <= 1.0e-5f) return;
    float pk[6];
    for (int s = 0; s < 6; ++s) pk[s] = d_out[(24 + s) * nc + c];
    float eps_e = d_out[18 * nc + c], P_e = d_out[19 * nc + c];
    hcgf_detail::eval_subcell_grad_deconv_cell(
        c, gcfg, nb_f, d_out + 21 * nc, d_out + 22 * nc, d_out + 23 * nc,
        pk, eps_e, P_e);
    d_out[18 * nc + c] = eps_e;
    d_out[19 * nc + c] = P_e;
    for (int s = 0; s < 6; ++s) d_out[(24 + s) * nc + c] = pk[s];
}

__global__ void mark_qmd_ever_dense_kernel(QmdEnsembleView v, GridConfig gcfg, int nc,
                                           const float* __restrict__ d_nb, float n_fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx] || v.ever_dense[idx]) return;
    const int sp_id = v.species[idx];
    if (get_species_info(sp_id).baryon_num <= 0 && !is_pion(sp_id)) return;

    const int c = fo_detail::open_grid_cell(v.x[idx], v.y[idx], v.z[idx], gcfg);
    if (c >= 0 && c < nc && d_nb[c] >= n_fr) v.ever_dense[idx] = 1;
}
#endif

struct WignerShell6 {
    float rx[6], ry[6], rz[6];
    float w_lab[6];
    float vx[6], vy[6], vz[6];
    float tmunu[6][10];
};

// Sample one 6-point Haar-uniform SO(3) octahedral shell (r_{i,m}, p_{i,m}) from the relativistic
// 6D Gaussian Wigner distribution W_i(r, p) (sigma_r = sqrt(L), sigma_p = hbar*c / (2*sqrt(L))),
// with exact covariant single-packet zero-point energy-pressure subtraction so the 6-point shell
// preserves exact lab baryon current, charge current, and canonical MDI stress-energy tensor T^{mu nu}.
HD_INLINE void sample_wigner_octahedral_shell(
    std::uint64_t seed, std::uint64_t step_tag, int e, int k, int shell_id, int n_shells,
    float x0, float y0, float z0, float px, float py, float pz,
    float m_gs, float E_adv, float vx_qmd, float vy_qmd, float vz_qmd,
    bool use_p_vel, float sigma_r, float sigma_p, const GridConfig& gcfg,
    WignerShell6& out) {
    PhiloxRng rng(seed ^ 0x5749474EULL, step_tag,
                  (static_cast<std::uint64_t>(e) << 32) |
                  (static_cast<std::uint64_t>(k & 0xFFFFF) << 8) |
                  static_cast<std::uint64_t>(shell_id & 0xFF));
    auto draw_gauss2 = [&](float& g1, float& g2) {
        const float u1 = fmaxf(1.0e-7f, static_cast<float>(rng.uniform()));
        const float ph = static_cast<float>(phys::TWO_PI) * static_cast<float>(rng.uniform());
        const float rad = std::sqrt(-2.0f * std::log(u1));
        g1 = rad * std::cos(ph);
        g2 = rad * std::sin(ph);
    };

    const float E_gs = std::sqrt(m_gs * m_gs + px * px + py * py + pz * pz);
    const float inv_E_gs = 1.0f / fmaxf(1.0e-6f, E_gs);
    const float bx = px * inv_E_gs, by = py * inv_E_gs, bz = pz * inv_E_gs;
    const float gam = E_gs / fmaxf(1.0e-6f, m_gs);
    const float c_lor_r = gam / (gam + 1.0f);

    float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
    if (use_p_vel && E_adv > 1.0e-6f) {
        const float inv_Ea = 1.0f / E_adv;
        dvx = vx_qmd - px * inv_Ea;
        dvy = vy_qmd - py * inv_Ea;
        dvz = vz_qmd - pz * inv_Ea;
    }

    float dr_lab[3][3];
    for (int a = 0; a < 3; ++a) {
        float g0, g1, g2, g3;
        draw_gauss2(g0, g1);
        draw_gauss2(g2, g3);
        float dx_s = sigma_r * g0, dy_s = sigma_r * g1, dz_s = sigma_r * g2;
        const float r2 = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s;
        const float r_cap = 3.4f * sigma_r;
        if (r2 > r_cap * r_cap && r2 > 1.0e-12f) {
            const float sc = r_cap / std::sqrt(r2);
            dx_s *= sc; dy_s *= sc; dz_s *= sc;
        }
        const float br = bx * dx_s + by * dy_s + bz * dz_s;
        dr_lab[a][0] = dx_s - c_lor_r * br * bx;
        dr_lab[a][1] = dy_s - c_lor_r * br * by;
        dr_lab[a][2] = dz_s - c_lor_r * br * bz;
    }

    float gp0, gp1, gp2, gp3;
    draw_gauss2(gp0, gp1);
    draw_gauss2(gp2, gp3);
    const float p_star = fminf(3.2f, std::sqrt(gp0 * gp0 + gp1 * gp1 + gp2 * gp2)) * sigma_p;

    // Arvo Haar-uniform SO(3) orthonormal momentum frame R[:, 0..2]
    const float th1 = static_cast<float>(phys::TWO_PI) * static_cast<float>(rng.uniform());
    const float th2 = static_cast<float>(phys::TWO_PI) * static_cast<float>(rng.uniform());
    const float u3 = static_cast<float>(rng.uniform());
    const float c1 = std::cos(th1), s1 = std::sin(th1), su3 = std::sqrt(u3);
    const float hv[3] = {std::cos(th2) * su3, std::sin(th2) * su3, std::sqrt(fmaxf(0.0f, 1.0f - u3))};
    const float Rz[3][3] = {{c1, s1, 0.0f}, {-s1, c1, 0.0f}, {0.0f, 0.0f, 1.0f}};
    float R[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int q = 0; q < 3; ++q)
                s += -(((i == q) ? 1.0f : 0.0f) - 2.0f * hv[i] * hv[q]) * Rz[q][j];
            R[i][j] = s;
        }

    const float E_star = std::sqrt(m_gs * m_gs + p_star * p_star);
    const float e_zpe = E_star - m_gs;
    const float p_zpe = (p_star * p_star) / (3.0f * fmaxf(1.0e-6f, E_star));
    const float w_zpe = e_zpe + p_zpe;
    const float inv_gam = 1.0f / gam;
    const float inv_gam_Es = 1.0f / fmaxf(1.0e-6f, gam * E_star);
    const float u0 = gam, ux = px / fmaxf(1.0e-6f, m_gs), uy = py / fmaxf(1.0e-6f, m_gs), uz = pz / fmaxf(1.0e-6f, m_gs);
    const float tzpe[10] = {
        inv_gam * (w_zpe * u0 * u0 - p_zpe),
        inv_gam * (w_zpe * u0 * ux), inv_gam * (w_zpe * u0 * uy), inv_gam * (w_zpe * u0 * uz),
        inv_gam * (w_zpe * ux * ux + p_zpe), inv_gam * (w_zpe * ux * uy), inv_gam * (w_zpe * ux * uz),
        inv_gam * (w_zpe * uy * uy + p_zpe), inv_gam * (w_zpe * uy * uz), inv_gam * (w_zpe * uz * uz + p_zpe)
    };

    const float inv_nw = 1.0f / static_cast<float>(6 * std::max(1, n_shells));
    const float m_over_Es = m_gs / fmaxf(1.0e-6f, E_star);
    const bool periodic = (gcfg.boundary == BoundaryMode::PeriodicBox);
    const float xmin = static_cast<float>(gcfg.xmin), ymin = static_cast<float>(gcfg.ymin), zmin = static_cast<float>(gcfg.zmin);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());

    for (int a = 0; a < 3; ++a) {
        for (int sg = 0; sg < 2; ++sg) {
            const int m = 2 * a + sg;
            const float eta = (sg == 0) ? 1.0f : -1.0f;
            float rx = x0 + eta * dr_lab[a][0];
            float ry = y0 + eta * dr_lab[a][1];
            float rz = z0 + eta * dr_lab[a][2];
            if (periodic) {
                rx = detail::wrap_periodic(rx, xmin, lx);
                ry = detail::wrap_periodic(ry, ymin, ly);
                rz = detail::wrap_periodic(rz, zmin, lz);
            }
            out.rx[m] = rx; out.ry[m] = ry; out.rz[m] = rz;

            const float dpx = eta * p_star * R[0][a];
            const float dpy = eta * p_star * R[1][a];
            const float dpz = eta * p_star * R[2][a];
            const float bp = bx * dpx + by * dpy + bz * dpz;
            const float w_raw = fmaxf(1.0e-4f, 1.0f + bp / fmaxf(1.0e-6f, E_star));
            const float E_wig = gam * E_star * w_raw;
            const float bc = gam * (c_lor_r * bp + E_star);
            const float px_w = dpx + bc * bx, py_w = dpy + bc * by, pz_w = dpz + bc * bz;
            const float inv_Ew = 1.0f / fmaxf(1.0e-6f, E_wig);
            float vx_m = px_w * inv_Ew + dvx, vy_m = py_w * inv_Ew + dvy, vz_m = pz_w * inv_Ew + dvz;
            const float v2 = vx_m * vx_m + vy_m * vy_m + vz_m * vz_m;
            if (v2 > 0.9980f) {
                const float sc = 0.9990f / std::sqrt(v2);
                vx_m *= sc; vy_m *= sc; vz_m *= sc;
            }
            out.w_lab[m] = inv_nw * w_raw;
            out.vx[m] = vx_m; out.vy[m] = vy_m; out.vz[m] = vz_m;

            const float px_c = m_over_Es * px_w, py_c = m_over_Es * py_w, pz_c = m_over_Es * pz_w;
            out.tmunu[m][0] = inv_nw * (E_wig * E_wig * inv_gam_Es - tzpe[0]);
            out.tmunu[m][1] = inv_nw * (E_wig * px_w  * inv_gam_Es - tzpe[1] + 0.5f * w_raw * E_gs * dvx);
            out.tmunu[m][2] = inv_nw * (E_wig * py_w  * inv_gam_Es - tzpe[2] + 0.5f * w_raw * E_gs * dvy);
            out.tmunu[m][3] = inv_nw * (E_wig * pz_w  * inv_gam_Es - tzpe[3] + 0.5f * w_raw * E_gs * dvz);
            out.tmunu[m][4] = inv_nw * (px_w  * px_w  * inv_gam_Es - tzpe[4] + px_c * dvx);
            out.tmunu[m][5] = inv_nw * (px_w  * py_w  * inv_gam_Es - tzpe[5] + 0.5f * (px_c * dvy + dvx * py_c));
            out.tmunu[m][6] = inv_nw * (px_w  * pz_w  * inv_gam_Es - tzpe[6] + 0.5f * (px_c * dvz + dvx * pz_c));
            out.tmunu[m][7] = inv_nw * (py_w  * py_w  * inv_gam_Es - tzpe[7] + py_c * dvy);
            out.tmunu[m][8] = inv_nw * (py_w  * pz_w  * inv_gam_Es - tzpe[8] + 0.5f * (py_c * dvz + dvy * pz_c));
            out.tmunu[m][9] = inv_nw * (pz_w  * pz_w  * inv_gam_Es - tzpe[9] + pz_c * dvz);
        }
    }
}

#if TRANSPORT_HAS_CUDA
__global__ void deposit_qmd_hcgf_wigner_kernel(QmdEnsembleView v, GridConfig gcfg, int nc, float inv_ev_dV,
                                               bool use_p_vel, float sigma_r, float sigma_p, int n_shells,
                                               std::uint64_t seed, std::uint64_t step_tag, float* d_raw, int grp_filter = -1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;
    if (grp_filter >= 0 && (v.hcgf_grp ? static_cast<int>(v.hcgf_grp[idx]) : 0) != grp_filter) return;

    const int sp_id = v.species[idx];
    const SpeciesInfo sp = get_species_info(sp_id);
    const bool is_pi = is_pion(sp_id);
    if (sp.baryon_num <= 0 && !is_pi) return;

    const bool is_del = (!is_pi && is_delta(sp_id));
    const float m_gs = is_del ? static_cast<float>(phys::MASS_NUCLEON_AVG)
                              : static_cast<float>(v.mass[idx]);
    const float x0 = static_cast<float>(v.x[idx]), y0 = static_cast<float>(v.y[idx]), z0 = static_cast<float>(v.z[idx]);
    const float px = static_cast<float>(v.px[idx]), py = static_cast<float>(v.py[idx]), pz = static_cast<float>(v.pz[idx]);
    const float E_adv = static_cast<float>(v.E[idx]);
    const float vx_q = use_p_vel ? static_cast<float>(v.vx[idx]) : 0.0f;
    const float vy_q = use_p_vel ? static_cast<float>(v.vy[idx]) : 0.0f;
    const float vz_q = use_p_vel ? static_cast<float>(v.vz[idx]) : 0.0f;
    const float B = static_cast<float>(sp.baryon_num);
    const float Q = is_del ? ((1.0f + static_cast<float>(sp.charge)) / 3.0f) : static_cast<float>(sp.charge);
    const float v_nuc = is_pi ? 0.0f : static_cast<float>(v.v_nuc[idx]);
    const float qp_pi = is_pi ? static_cast<float>(sp.charge)
                              : (is_del ? ((2.0f * static_cast<float>(sp.charge) - 1.0f) / 3.0f) : 0.0f);

    WignerShell6 sh;
    int c8[8]; float w8[8];
    for (int s = 0; s < n_shells; ++s) {
        sample_wigner_octahedral_shell(seed, step_tag, e, k, s, n_shells,
                                       x0, y0, z0, px, py, pz, m_gs, E_adv, vx_q, vy_q, vz_q,
                                       !is_pi && use_p_vel, sigma_r, sigma_p, gcfg, sh);
        for (int m = 0; m < 6; ++m) {
            if (!mf_detail::cic_stencil_8(sh.rx[m], sh.ry[m], sh.rz[m], gcfg, c8, w8)) continue;
            const float wl = sh.w_lab[m];
            const float vx = sh.vx[m], vy = sh.vy[m], vz = sh.vz[m];
            if (is_pi) {
                const float qvals[8] = {wl, wl * vx, wl * vy, wl * vz,
                                        wl * qp_pi, wl * qp_pi * vx, wl * qp_pi * vy, wl * qp_pi * vz};
                for (int ci = 0; ci < 8; ++ci) {
                    const float w = w8[ci] * inv_ev_dV;
                    const int c = c8[ci];
                    for (int f = 0; f < 8; ++f) atomicAdd(&d_raw[(20 + f) * nc + c], w * qvals[f]);
                }
            } else {
                const float vals[20] = {
                    sh.tmunu[m][0], sh.tmunu[m][1], sh.tmunu[m][2], sh.tmunu[m][3],
                    sh.tmunu[m][4], sh.tmunu[m][5], sh.tmunu[m][6], sh.tmunu[m][7], sh.tmunu[m][8], sh.tmunu[m][9],
                    sh.tmunu[m][0], wl * B * v_nuc,
                    wl * B, wl * B * vx, wl * B * vy, wl * B * vz,
                    wl * Q, wl * Q * vx, wl * Q * vy, wl * Q * vz
                };
                for (int ci = 0; ci < 8; ++ci) {
                    const float w = w8[ci] * inv_ev_dV;
                    const int c = c8[ci];
                    for (int f = 0; f < 20; ++f) atomicAdd(&d_raw[f * nc + c], w * vals[f]);
                    if (is_del) {
                        const float wd = w * wl;
                        atomicAdd(&d_raw[20 * nc + c], wd);
                        atomicAdd(&d_raw[21 * nc + c], wd * vx);
                        atomicAdd(&d_raw[22 * nc + c], wd * vy);
                        atomicAdd(&d_raw[23 * nc + c], wd * vz);
                        atomicAdd(&d_raw[24 * nc + c], wd * qp_pi);
                        atomicAdd(&d_raw[25 * nc + c], wd * qp_pi * vx);
                        atomicAdd(&d_raw[26 * nc + c], wd * qp_pi * vy);
                        atomicAdd(&d_raw[27 * nc + c], wd * qp_pi * vz);
                    }
                }
            }
        }
    }
}
#endif

}  // namespace qmd_detail

class QmdEnsemble {
public:
    QmdEnsemble(const QmdConfig& cfg, const QmdEosParams& eos,
                const CrossSectionConfig& xs_cfg, const ReactionConfig& rxn_cfg,
                const GridConfig& gcfg)
        : cfg_(cfg), eos_(eos), xs_cfg_(xs_cfg), rxn_cfg_(rxn_cfg), gcfg_(gcfg) {
        rxn_cfg_.norms = compute_spectral_norm_table();
        d_norms_.resize(1);
        d_norms_.copy_from_host(&rxn_cfg_.norms, 1);
        d_stats_.resize(7);
        d_stats_.zero();
        d_max_prob_.resize(1);
        d_max_prob_.zero();
        allocate(cfg_.n_events, cfg_.slot_stride);
    }

    // Initialize M_ev independent QMD heavy-ion collision events (aligned Psi_RP = 0)
    void init_heavy_ion(int A_nuc, int Z_nuc, double elab_kin_amev, double impact_b_fm, double& out_y_cm_beam) {
        using namespace phys;
        const double E_lab = MASS_NUCLEON_AVG + elab_kin_amev * MEV_TO_GEV;
        const double p_lab = std::sqrt(E_lab * E_lab - MASS_NUCLEON_AVG * MASS_NUCLEON_AVG);
        out_y_cm_beam = 0.25 * std::log((E_lab + p_lab) / (E_lab - p_lab));

        const double beta_cm = std::tanh(out_y_cm_beam), gamma_cm = std::cosh(out_y_cm_beam);
        const double R_0 = 1.14 * std::cbrt(static_cast<double>(A_nuc));
        const double R_ws = std::max(1.2, std::sqrt(std::max(1.44, R_0 * R_0 - (5.0 * cfg_.width_L_fm2 + 1.80))));
        const double a_ws = 0.45, r_max = R_ws + 1.95 * a_ws;
        const double z0 = R_0 + 2.5;
        const double d_min_eff = std::min(cfg_.min_init_dist_fm, 1.42 * std::sqrt(std::max(0.10, cfg_.width_L_fm2)));
        const double dmin2 = d_min_eff * d_min_eff;
        const double inv_4L = 1.0 / (4.0 * cfg_.width_L_fm2);
        const double inv_2L = 1.0 / (2.0 * cfg_.width_L_fm2);
        const double kappa_c = std::sqrt(inv_4L);
        const double norm_L = 1.0 / std::pow(4.0 * PI * cfg_.width_L_fm2, 1.5);
        const bool relax_bound = eos_.enabled && (A_nuc >= 4);
        const bool use_md_init = relax_bound && eos_.has_md();
        const double inv_lam2 = use_md_init ? (1.0 / (eos_.Lambda_md_gev * eos_.Lambda_md_gev)) : 0.0;
        const double A_d = static_cast<double>(A_nuc), Z_d = static_cast<double>(Z_nuc);
        const double L_pauli = std::max(2.15, cfg_.width_L_fm2);
        const double t_zpe_gev = (3.0 * HBARC * HBARC) / (8.0 * MASS_NUCLEON_AVG * L_pauli);
        const double e_bw_target_gev = -1.0e-3 * std::max(4.5,
            15.56 - 17.23 * std::pow(A_d, -1.0 / 3.0)
                  - 0.697 * (Z_d * std::max(0.0, Z_d - 1.0)) * std::pow(A_d, -4.0 / 3.0)
                  - 23.285 * ((A_d - 2.0 * Z_d) * (A_d - 2.0 * Z_d)) / (A_d * A_d));

        const int n_ev = cfg_.n_events, stride = cfg_.slot_stride;
        std::vector<int> h_cnt(n_ev, 2 * A_nuc);
        std::vector<HostParticle> staged(static_cast<std::size_t>(n_ev * stride));

        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int nw = (n_ev >= 16 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, n_ev)) : 1;

        const bool use_pqmd_cool = relax_bound && eos_.pauli_potential_enabled;
        const int n_pool = use_pqmd_cool ? std::max(1, std::min(2 * n_ev, 64)) : 0;
        std::vector<std::vector<HostParticle>> pqmd_pool(static_cast<std::size_t>(n_pool));
        if (use_pqmd_cool) {
            const double aws_p = 0.48, rmax_p = R_ws + 2.2 * aws_p;
            const double dmin2_p = std::min(dmin2, 1.25 * 1.25);
            const double inv_A = 1.0 / A_d;
            GridConfig open_g{};
            open_g.boundary = BoundaryMode::OpenExpanding;
            const Real L_real = static_cast<Real>(cfg_.width_L_fm2);
            QmdEosParams cool_eos = eos_;
            cool_eos.lorentz_wavepackets = eos_.lorentz_wavepackets;

            auto build_pool = [&](int m0, int m1) {
                std::vector<int> cnt1(1, A_nuc), act(A_nuc, 1), sp_v(A_nuc, 0), col_v(A_nuc, -1);
                std::vector<std::uint8_t> evd_v(A_nuc, 0);
                std::vector<std::int8_t> spn_v(A_nuc, 1);
                std::vector<Real> xv(A_nuc), yv(A_nuc), zv(A_nuc), Ev(A_nuc), pxv(A_nuc), pyv(A_nuc), pzv(A_nuc), mv(A_nuc);
                std::vector<Real> vxv(A_nuc), vyv(A_nuc), vzv(A_nuc), fxv(A_nuc), fyv(A_nuc), fzv(A_nuc);
                std::vector<Real> vnv(A_nuc), vcv(A_nuc), rtv(A_nuc);
                QmdEnsembleView tv{};
                tv.n_events = 1; tv.stride = A_nuc; tv.event_cnt = cnt1.data(); tv.active = act.data();
                tv.x = xv.data(); tv.y = yv.data(); tv.z = zv.data();
                tv.E = Ev.data(); tv.px = pxv.data(); tv.py = pyv.data(); tv.pz = pzv.data(); tv.mass = mv.data();
                tv.species = sp_v.data(); tv.collided = col_v.data(); tv.ever_dense = evd_v.data(); tv.spin = spn_v.data();
                tv.vx = vxv.data(); tv.vy = vyv.data(); tv.vz = vzv.data();
                tv.fx = fxv.data(); tv.fy = fyv.data(); tv.fz = fzv.data();
                tv.v_nuc = vnv.data(); tv.v_coul = vcv.data(); tv.rho_tilde = rtv.data();

                for (int m = m0; m < m1; ++m) {
                    PhiloxRng prng(cfg_.seed ^ 0x50514D44ULL, 9100ULL + static_cast<std::uint64_t>(m), 0ULL);
                    double sx = 0.0, sy = 0.0, sz = 0.0, spx0 = 0.0, spy0 = 0.0, spz0 = 0.0;
                    int p_pl = 0, n_pl = 0;
                    for (int i = 0; i < A_nuc; ++i) {
                        const int tp = static_cast<int>(std::llround((i + 1) * Z_d / A_d));
                        const bool ip = (p_pl < Z_nuc) && ((tp > p_pl) || ((A_nuc - i) <= (Z_nuc - p_pl)));
                        double x = 0.0, y = 0.0, z = 0.0, cd2 = dmin2_p;
                        for (int tr = 0; tr < 400; ++tr) {
                            if (tr == 200 || tr == 320) cd2 *= 0.75;
                            const double r = (tr > 360) ? (rmax_p * std::cbrt(prng.uniform())) : (rmax_p * prng.uniform());
                            if (tr <= 360) {
                                const double ws = 1.0 / (1.0 + std::exp((r - R_ws) / aws_p));
                                if (prng.uniform() >= (r * r / (rmax_p * rmax_p)) * ws * 2.4) continue;
                            }
                            const double cth = 1.0 - 2.0 * prng.uniform();
                            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                            const double phi = TWO_PI * prng.uniform();
                            x = r * sth * std::cos(phi); y = r * sth * std::sin(phi); z = r * cth;
                            bool ok = (tr == 399);
                            if (!ok) {
                                ok = true;
                                for (int j = 0; j < i; ++j) {
                                    const double dx = x - static_cast<double>(xv[j]);
                                    const double dy = y - static_cast<double>(yv[j]);
                                    const double dz = z - static_cast<double>(zv[j]);
                                    if (dx * dx + dy * dy + dz * dz < cd2) { ok = false; break; }
                                }
                            }
                            if (ok) break;
                        }
                        xv[i] = static_cast<Real>(x); yv[i] = static_cast<Real>(y); zv[i] = static_cast<Real>(z);
                        sp_v[i] = ip ? PROTON : NEUTRON;
                        spn_v[i] = static_cast<std::int8_t>(ip ? ((p_pl++ & 1) ? -1 : +1) : ((n_pl++ & 1) ? -1 : +1));
                        mv[i] = static_cast<Real>(get_species_info(sp_v[i]).pole_mass_gev);
                        const double g1 = std::sqrt(-2.0 * std::log(std::max(1.0e-12, prng.uniform())));
                        const double ph1 = TWO_PI * prng.uniform();
                        const double g2 = std::sqrt(-2.0 * std::log(std::max(1.0e-12, prng.uniform())));
                        const double ph2 = TWO_PI * prng.uniform();
                        const double px_i = 0.12 * g1 * std::cos(ph1);
                        const double py_i = 0.12 * g1 * std::sin(ph1);
                        const double pz_i = 0.12 * g2 * std::cos(ph2);
                        pxv[i] = static_cast<Real>(px_i); pyv[i] = static_cast<Real>(py_i); pzv[i] = static_cast<Real>(pz_i);
                        sx += x; sy += y; sz += z; spx0 += px_i; spy0 += py_i; spz0 += pz_i;
                    }
                    for (int i = 0; i < A_nuc; ++i) {
                        xv[i] -= static_cast<Real>(sx * inv_A); yv[i] -= static_cast<Real>(sy * inv_A); zv[i] -= static_cast<Real>(sz * inv_A);
                        pxv[i] -= static_cast<Real>(spx0 * inv_A); pyv[i] -= static_cast<Real>(spy0 * inv_A); pzv[i] -= static_cast<Real>(spz0 * inv_A);
                        Ev[i] = std::sqrt(mv[i] * mv[i] + pxv[i] * pxv[i] + pyv[i] * pyv[i] + pzv[i] * pzv[i]);
                    }
                    for (int st = 0; st < 80; ++st) {
                        qmd_detail::eval_event_forces_host(tv, 0, L_real, cool_eos, open_g);
                        const double dec = (st < 50) ? 0.80 : 0.35;
                        double cx = 0.0, cy = 0.0, cz = 0.0, cpx = 0.0, cpy = 0.0, cpz = 0.0;
                        for (int i = 0; i < A_nuc; ++i) {
                            const double fx = static_cast<double>(fxv[i]), fy = static_cast<double>(fyv[i]), fz = static_cast<double>(fzv[i]);
                            const double vx = static_cast<double>(vxv[i]), vy = static_cast<double>(vyv[i]), vz = static_cast<double>(vzv[i]);
                            const double fn = std::sqrt(fx * fx + fy * fy + fz * fz);
                            const double vn = std::sqrt(vx * vx + vy * vy + vz * vz);
                            const double sr = (dec * 0.90) / std::max(1.0, fn / 0.035);
                            const double sp = (dec * 0.32) / std::max(1.0, vn / 0.14);
                            xv[i] = static_cast<Real>(static_cast<double>(xv[i]) + sr * fx);
                            yv[i] = static_cast<Real>(static_cast<double>(yv[i]) + sr * fy);
                            zv[i] = static_cast<Real>(static_cast<double>(zv[i]) + sr * fz);
                            pxv[i] = static_cast<Real>(static_cast<double>(pxv[i]) - sp * vx);
                            pyv[i] = static_cast<Real>(static_cast<double>(pyv[i]) - sp * vy);
                            pzv[i] = static_cast<Real>(static_cast<double>(pzv[i]) - sp * vz);
                            cx += static_cast<double>(xv[i]); cy += static_cast<double>(yv[i]); cz += static_cast<double>(zv[i]);
                            cpx += static_cast<double>(pxv[i]); cpy += static_cast<double>(pyv[i]); cpz += static_cast<double>(pzv[i]);
                        }
                        for (int i = 0; i < A_nuc; ++i) {
                            xv[i] -= static_cast<Real>(cx * inv_A); yv[i] -= static_cast<Real>(cy * inv_A); zv[i] -= static_cast<Real>(cz * inv_A);
                            pxv[i] -= static_cast<Real>(cpx * inv_A); pyv[i] -= static_cast<Real>(cpy * inv_A); pzv[i] -= static_cast<Real>(cpz * inv_A);
                            Ev[i] = std::sqrt(mv[i] * mv[i] + pxv[i] * pxv[i] + pyv[i] * pyv[i] + pzv[i] * pzv[i]);
                        }
                    }
                    pqmd_pool[m].resize(A_nuc);
                    for (int i = 0; i < A_nuc; ++i) {
                        HostParticle hp{};
                        hp.x = static_cast<double>(xv[i]); hp.y = static_cast<double>(yv[i]); hp.z = static_cast<double>(zv[i]);
                        hp.E = static_cast<double>(Ev[i]); hp.px = static_cast<double>(pxv[i]); hp.py = static_cast<double>(pyv[i]); hp.pz = static_cast<double>(pzv[i]);
                        hp.mass = static_cast<double>(mv[i]); hp.species = sp_v[i]; hp.spin = static_cast<int>(spn_v[i]);
                        pqmd_pool[m][i] = hp;
                    }
                }
            };
            const int nw_p = (n_pool >= 4 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, n_pool)) : 1;
            if (nw_p > 1) {
                std::vector<std::thread> tpool;
                for (int w = 0; w < nw_p; ++w) tpool.emplace_back(build_pool, (w * n_pool) / nw_p, ((w + 1) * n_pool) / nw_p);
                for (auto& th : tpool) th.join();
            } else {
                build_pool(0, n_pool);
            }
        }

        auto build_events = [&](int e0, int e1) {
            std::vector<HostParticle> nuc(A_nuc);
            std::vector<double> rij_m(static_cast<std::size_t>(A_nuc * A_nuc), 0.0);
            std::vector<double> ut(A_nuc, 0.0), gp(A_nuc, 0.0), pF_loc(A_nuc, 0.0), u_stat(A_nuc, 0.0), u_md(A_nuc, 0.0);
            std::vector<double> fx_r(A_nuc, 0.0), fy_r(A_nuc, 0.0), fz_r(A_nuc, 0.0);
            std::vector<double> wx(A_nuc, 0.0), wy(A_nuc, 0.0), wz(A_nuc, 0.0);
            constexpr double two_inv_sqrt_pi = 1.1283791670955125739;

            for (int e = e0; e1 > e; ++e) {
                HostParticle* ev_out = staged.data() + static_cast<std::size_t>(e * stride);
                for (int side = 0; side < 2; ++side) {
                    PhiloxRng rng(cfg_.seed, 7000ULL + static_cast<std::uint64_t>(e), static_cast<std::uint64_t>(side));
                    const double inv_A = 1.0 / A_d;
                    double spx = 0.0, spy = 0.0, spz = 0.0;
                    if (use_pqmd_cool) {
                        const int slot_id = 2 * e + side;
                        nuc = pqmd_pool[slot_id % n_pool];
                        if (slot_id >= n_pool) {
                            // Exact Arvo Haar-uniform SO(3) rotation preserving H_PQMD, F_i = 0, and v_{g,i} = 0
                            const double th1 = TWO_PI * rng.uniform(), th2 = TWO_PI * rng.uniform(), u3 = rng.uniform();
                            const double c1 = std::cos(th1), s1 = std::sin(th1);
                            const double su3 = std::sqrt(u3), vx = std::cos(th2) * su3, vy = std::sin(th2) * su3, vz = std::sqrt(std::max(0.0, 1.0 - u3));
                            const double Rz[3][3] = {{c1, s1, 0.0}, {-s1, c1, 0.0}, {0.0, 0.0, 1.0}};
                            const double v[3] = {vx, vy, vz};
                            double R[3][3];
                            for (int a = 0; a < 3; ++a) {
                                for (int b = 0; b < 3; ++b) {
                                    double s = 0.0;
                                    for (int k = 0; k < 3; ++k) {
                                        const double h_ak = ((a == k) ? 1.0 : 0.0) - 2.0 * v[a] * v[k];
                                        s += -h_ak * Rz[k][b];
                                    }
                                    R[a][b] = s;
                                }
                            }
                            for (int i = 0; i < A_nuc; ++i) {
                                const double rx = nuc[i].x, ry = nuc[i].y, rz = nuc[i].z;
                                const double px = nuc[i].px, py = nuc[i].py, pz = nuc[i].pz;
                                nuc[i].x  = R[0][0] * rx + R[0][1] * ry + R[0][2] * rz;
                                nuc[i].y  = R[1][0] * rx + R[1][1] * ry + R[1][2] * rz;
                                nuc[i].z  = R[2][0] * rx + R[2][1] * ry + R[2][2] * rz;
                                nuc[i].px = R[0][0] * px + R[0][1] * py + R[0][2] * pz;
                                nuc[i].py = R[1][0] * px + R[1][1] * py + R[1][2] * pz;
                                nuc[i].pz = R[2][0] * px + R[2][1] * py + R[2][2] * pz;
                            }
                        }
                    } else {
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    int p_placed = 0, n_placed = 0;
                    for (int i = 0; i < A_nuc; ++i) {
                        const int target_p = static_cast<int>(std::llround((i + 1) * Z_d / A_d));
                        const bool is_p = (p_placed < Z_nuc) && ((target_p > p_placed) || ((A_nuc - i) <= (Z_nuc - p_placed)));
                        double x = 0.0, y = 0.0, z = 0.0, cur_d2 = dmin2;
                        for (int tr = 0; tr < 360; ++tr) {
                            if (tr == 180 || tr == 280) cur_d2 *= 0.76;
                            const double r = (tr > 330) ? (r_max * std::cbrt(rng.uniform())) : (r_max * rng.uniform());
                            if (tr <= 330) {
                                const double ws = 1.0 / (1.0 + std::exp((r - R_ws) / a_ws));
                                if (rng.uniform() >= (r * r / (r_max * r_max)) * ws * 2.4) continue;
                            }
                            const double cth = 1.0 - 2.0 * rng.uniform();
                            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                            const double phi = TWO_PI * rng.uniform();
                            x = r * sth * std::cos(phi); y = r * sth * std::sin(phi); z = r * cth;
                            bool ok = (tr == 359);
                            if (!ok) {
                                ok = true;
                                for (int j = 0; j < i; ++j) {
                                    const double dx = x - nuc[j].x, dy = y - nuc[j].y, dz = z - nuc[j].z;
                                    if (dx * dx + dy * dy + dz * dz < cur_d2) { ok = false; break; }
                                }
                            }
                            if (ok) break;
                        }
                        nuc[i] = HostParticle{};
                        nuc[i].x = x; nuc[i].y = y; nuc[i].z = z;
                        nuc[i].species = is_p ? PROTON : NEUTRON;
                        nuc[i].spin = is_p ? ((p_placed++ & 1) ? -1 : +1) : ((n_placed++ & 1) ? -1 : +1);
                        nuc[i].mass = get_species_info(nuc[i].species).pole_mass_gev;
                        sx += x; sy += y; sz += z;
                    }
                    for (int i = 0; i < A_nuc; ++i) {
                        nuc[i].x -= sx * inv_A; nuc[i].y -= sy * inv_A; nuc[i].z -= sz * inv_A;
                    }

                    // Overdamped rest-frame Thomas-Fermi + 4-term Skyrme + gamma_sym Symmetry + Surface + Coulomb centroid relaxation.
                    // Relaxes initial Woods-Saxon Monte Carlo Poisson density fluctuations to the stationary minimum of the exact
                    // active QMD mean-field functional (including nonlinear gamma_sym neutron-skin forces and Fermi kinetic pressure
                    // (3/5)*(p_{F0}^2 / 2m_N)*(rho/rho_0)^(2/3)) so projectile/target nuclei do not breathe at t = 0+.
                    if (relax_bound) {
                        const double inv_r0 = 1.0 / eos_.rho0_fm3;
                        const double s_pot_r0 = eos_.S_pot_gev * inv_r0;
                        const bool nonlin_s = eos_.has_nonlin_sym();
                        const double c_sur = eos_.g_sur_gev_fm2 * inv_r0;
                        const double f_md0 = use_md_init ? qmd_cold_pair_md_factor(1.0, eos_.rho0_fm3, eos_.Lambda_md_gev, eos_.covariant_md) : 0.0;
                        const double md_eff = use_md_init ? (0.5 * eos_.C_md_gev * f_md0) : 0.0;
                        const double pF0 = HBARC * std::cbrt(1.5 * PI * PI * eos_.rho0_fm3);
                        const double e_tf0 = 0.60 * (pF0 * pF0) / (2.0 * MASS_NUCLEON_AVG);
                        std::vector<double> rt3_r(A_nuc, 0.0);
                        for (int rs = 0; rs < 20; ++rs) {
                            for (int i = 0; i < A_nuc; ++i) { ut[i] = rt3_r[i] = fx_r[i] = fy_r[i] = fz_r[i] = 0.0; }
                            for (int i = 0; i < A_nuc; ++i) {
                                const double ti = (nuc[i].species == PROTON) ? -1.0 : +1.0;
                                for (int j = i + 1; j < A_nuc; ++j) {
                                    const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                                    const double r2 = dx * dx + dy * dy + dz * dz;
                                    const double r_ij = (r2 * inv_4L < 12.0) ? (norm_L * std::exp(-r2 * inv_4L)) : 0.0;
                                    rij_m[i * A_nuc + j] = rij_m[j * A_nuc + i] = r_ij;
                                    ut[i] += r_ij * inv_r0; ut[j] += r_ij * inv_r0;
                                    if (nonlin_s) {
                                        const double tj = (nuc[j].species == PROTON) ? -1.0 : +1.0;
                                        rt3_r[i] += tj * r_ij; rt3_r[j] += ti * r_ij;
                                    }
                                }
                            }
                            for (int i = 0; i < A_nuc; ++i) {
                                const double us = std::max(0.05, ut[i]);
                                gp[i] = inv_r0 * (qmd_detail::eval_qmd_skyrme_de_du(us, eos_)
                                                  + md_eff + (2.0 / 3.0) * e_tf0 * std::pow(us, -1.0 / 3.0));
                                if (nonlin_s) {
                                    const double ti = (nuc[i].species == PROTON) ? -1.0 : +1.0;
                                    gp[i] += (s_pot_r0 * inv_r0) * ti * qmd_detail::eval_sym_dphi_du(us, eos_) * rt3_r[i];
                                }
                            }
                            for (int i = 0; i < A_nuc; ++i) {
                                const double ti = (nuc[i].species == PROTON) ? -1.0 : +1.0;
                                const bool pi_c = (nuc[i].species == PROTON);
                                const double phi_i = nonlin_s ? qmd_detail::eval_sym_phi(ut[i], eos_) : 1.0;
                                for (int j = i + 1; j < A_nuc; ++j) {
                                    const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                                    const double r2 = dx * dx + dy * dy + dz * dz;
                                    const double r_ij = rij_m[i * A_nuc + j];
                                    const double tj = (nuc[j].species == PROTON) ? -1.0 : +1.0;
                                    const double phi_j = nonlin_s ? qmd_detail::eval_sym_phi(ut[j], eos_) : 1.0;
                                    double fp_ij = (gp[i] + gp[j]) + s_pot_r0 * ti * tj * (phi_i + phi_j);
                                    if (c_sur != 0.0) fp_ij += c_sur * (5.0 * inv_2L - r2 * inv_2L * inv_2L);
                                    double fcoef = (r_ij > 0.0) ? (fp_ij * r_ij * inv_2L) : 0.0;
                                    if (eos_.coulomb_enabled && pi_c && nuc[j].species == PROTON) {
                                        if (r2 > 1.0e-6) {
                                            const double r = std::sqrt(r2), s = kappa_c * r;
                                            fcoef += E2_COULOMB_GEV_FM * (std::erf(s) - two_inv_sqrt_pi * s * std::exp(-s * s)) / (r2 * r);
                                        } else {
                                            fcoef += E2_COULOMB_GEV_FM * ((2.0 / 3.0) * two_inv_sqrt_pi * kappa_c * kappa_c * kappa_c);
                                        }
                                    }
                                    fx_r[i] += fcoef * dx; fy_r[i] += fcoef * dy; fz_r[i] += fcoef * dz;
                                    fx_r[j] -= fcoef * dx; fy_r[j] -= fcoef * dy; fz_r[j] -= fcoef * dz;
                                }
                            }
                            double cx = 0.0, cy = 0.0, cz = 0.0;
                            const double step_sc = (rs < 12) ? 0.60 : 0.35;
                            for (int i = 0; i < A_nuc; ++i) {
                                const double fn = std::sqrt(fx_r[i] * fx_r[i] + fy_r[i] * fy_r[i] + fz_r[i] * fz_r[i]);
                                const double sc = step_sc / std::max(1.0, fn / 0.045);
                                nuc[i].x += sc * fx_r[i]; nuc[i].y += sc * fy_r[i]; nuc[i].z += sc * fz_r[i];
                                cx += nuc[i].x; cy += nuc[i].y; cz += nuc[i].z;
                            }
                            for (int i = 0; i < A_nuc; ++i) {
                                nuc[i].x -= cx * inv_A; nuc[i].y -= cy * inv_A; nuc[i].z -= cz * inv_A;
                            }
                        }
                    }

                    // Self-consistent Pauli-excluded bound-state Thomas-Fermi momentum sampling (e_sp,i <= -E_sep < 0)
                    const double inv_r0 = 1.0 / std::max(1.0e-6, eos_.rho0_fm3), sig = eos_.sigma_exp;
                    const double s_pot_r0 = eos_.S_pot_gev * inv_r0, c_md_r0 = eos_.C_md_gev * inv_r0, c_md_iso_r0 = eos_.C_md_iso_gev * inv_r0;
                    const double c_sur = eos_.g_sur_gev_fm2 * inv_r0;
                    const double L_eff_co = 2.0 * L_pauli;
                    const double inv_4L_co = 1.0 / (4.0 * L_eff_co);
                    const double L_hb2_co = L_eff_co / (HBARC * HBARC);
                    for (int i = 0; i < A_nuc; ++i) {
                        double rho_tot = 0.0;
                        for (int j = 0; j < A_nuc; ++j) {
                            if (j == i) { rij_m[i * A_nuc + j] = 0.0; continue; }
                            const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            const double r_ij = (r2 * inv_4L < 12.0) ? (norm_L * std::exp(-r2 * inv_4L)) : 0.0;
                            rij_m[i * A_nuc + j] = r_ij;
                            rho_tot += r_ij;
                        }
                        ut[i] = rho_tot * inv_r0;
                    }
                    double epot_stat = 0.0;
                    for (int i = 0; i < A_nuc; ++i) {
                        double rho_iso = 0.0, sym_i = 0.0, sur_i = 0.0, coul_i = 0.0;
                        const double ti = (nuc[i].species == PROTON) ? -1.0 : +1.0;
                        const bool pi_c = (nuc[i].species == PROTON);
                        const double phi_i = qmd_detail::eval_sym_phi(ut[i], eos_);
                        for (int j = 0; j < A_nuc; ++j) {
                            if (j == i) continue;
                            const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            const double r_ij = rij_m[i * A_nuc + j];
                            if (nuc[j].species == nuc[i].species) rho_iso += r_ij;
                            const double tj = (nuc[j].species == PROTON) ? -1.0 : +1.0;
                            sym_i += s_pot_r0 * ti * tj * (phi_i + qmd_detail::eval_sym_phi(ut[j], eos_)) * r_ij;
                            if (c_sur != 0.0) sur_i += c_sur * (3.0 * inv_2L - r2 * inv_2L * inv_2L) * r_ij;
                            if (eos_.coulomb_enabled && pi_c && nuc[j].species == PROTON) {
                                coul_i += (r2 > 1.0e-6) ? (E2_COULOMB_GEV_FM * std::erf(kappa_c * std::sqrt(r2)) / std::sqrt(r2))
                                                        : (E2_COULOMB_GEV_FM * two_inv_sqrt_pi * kappa_c);
                            }
                        }
                        pF_loc[i] = HBARC * std::cbrt(3.0 * PI * PI * std::min(0.10, rho_iso));
                        u_stat[i] = relax_bound ? (eos_.A_sk_gev * ut[i] + eos_.B_sk_gev * std::pow(ut[i], sig)
                                                   + eos_.C_sk_gev * ut[i] * ut[i] + eos_.D_sk_gev * ut[i] * ut[i] * ut[i] + sym_i + sur_i + coul_i) : 0.0;
                        if (relax_bound) {
                            epot_stat += 0.5 * eos_.A_sk_gev * ut[i] + (eos_.B_sk_gev / (sig + 1.0)) * std::pow(ut[i], sig)
                                       + (eos_.C_sk_gev / 3.0) * ut[i] * ut[i] + 0.25 * eos_.D_sk_gev * ut[i] * ut[i] * ut[i]
                                       + 0.5 * (sym_i + sur_i + coul_i);
                        }
                        double best_wx = 0.0, best_wy = 0.0, best_wz = 0.0, best_ov = 1.0e9;
                        const int n_try = cfg_.antisymmetrized ? 12 : 1;
                        for (int tr = 0; tr < n_try; ++tr) {
                            const double um = std::cbrt(rng.uniform());
                            const double cth = 1.0 - 2.0 * rng.uniform();
                            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                            const double phi = TWO_PI * rng.uniform();
                            const double twx = um * sth * std::cos(phi), twy = um * sth * std::sin(phi), twz = um * cth;
                            const double tpx = 0.80 * pF_loc[i] * twx, tpy = 0.80 * pF_loc[i] * twy, tpz = 0.80 * pF_loc[i] * twz;
                            double ov = 0.0;
                            if (n_try > 1) {
                                for (int j = 0; j < i; ++j) {
                                    if (nuc[j].species != nuc[i].species || nuc[j].spin != nuc[i].spin) continue;
                                    const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                                    const double r2 = dx * dx + dy * dy + dz * dz;
                                    if (r2 * inv_4L_co > 8.0) continue;
                                    const double dpx = tpx - 0.80 * nuc[j].px, dpy = tpy - 0.80 * nuc[j].py, dpz = tpz - 0.80 * nuc[j].pz;
                                    const double u2 = r2 * inv_4L_co + (dpx * dpx + dpy * dpy + dpz * dpz) * L_hb2_co;
                                    if (u2 < 9.0) ov += std::exp(-u2);
                                }
                            }
                            if (ov < best_ov) { best_ov = ov; best_wx = twx; best_wy = twy; best_wz = twz; }
                            if (ov <= cfg_.comd_f_max) break;
                        }
                        wx[i] = best_wx; wy[i] = best_wy; wz[i] = best_wz;
                        nuc[i].px = pF_loc[i] * wx[i]; nuc[i].py = pF_loc[i] * wy[i]; nuc[i].pz = pF_loc[i] * wz[i];
                        nuc[i].E = std::sqrt(nuc[i].mass * nuc[i].mass +
                                             nuc[i].px * nuc[i].px + nuc[i].py * nuc[i].py + nuc[i].pz * nuc[i].pz);
                    }

                    if (relax_bound) {
                        constexpr double E_SEP_MIN_GEV = 0.0110;
                        double alpha_F = 0.80;
                        for (int it = 0; it < 4; ++it) {
                            double epot_md = 0.0;
                            for (int i = 0; i < A_nuc; ++i) {
                                double umd = 0.0;
                                if (use_md_init) {
                                    const double ti = (nuc[i].species == PROTON) ? -1.0 : +1.0;
                                    double pi_m = 1.0, dpi_m = 0.0, ili_m = inv_lam2, dili_m = 0.0;
                                    eval_qmd_md_density_factors(ut[i], eos_, pi_m, dpi_m, ili_m, dili_m);
                                    for (int j = 0; j < A_nuc; ++j) {
                                        const double r_ij = rij_m[i * A_nuc + j];
                                        if (r_ij <= 0.0) continue;
                                        const double tj = (nuc[j].species == PROTON) ? -1.0 : +1.0;
                                        double gx_d = 0.0, gy_d = 0.0, gz_d = 0.0;
                                        const double q2 = qmd_detail::eval_qmd_md_q2_and_grad(
                                            1.0, nuc[i].E, nuc[i].px, nuc[i].py, nuc[i].pz,
                                            1.0, nuc[j].E, nuc[j].px, nuc[j].py, nuc[j].pz,
                                            eos_.covariant_md, gx_d, gy_d, gz_d);
                                        double pj_m = 1.0, dpj_m = 0.0, ilj_m = inv_lam2, dilj_m = 0.0;
                                        eval_qmd_md_density_factors(ut[j], eos_, pj_m, dpj_m, ilj_m, dilj_m);
                                        const double L_ij = 0.5 * (pi_m / (1.0 + q2 * ili_m) + pj_m / (1.0 + q2 * ilj_m));
                                        umd += (c_md_r0 + c_md_iso_r0 * ti * tj) * r_ij * L_ij;
                                    }
                                    epot_md += 0.5 * umd;
                                }
                                u_md[i] = umd;
                            }
                            spx = spy = spz = 0.0;
                            for (int i = 0; i < A_nuc; ++i) {
                                const double max_ek = std::max(0.0002, -(u_stat[i] + u_md[i]) - E_SEP_MIN_GEV);
                                const double p_bnd = std::sqrt(std::max(0.0, (nuc[i].mass + max_ek) * (nuc[i].mass + max_ek) -
                                                                             nuc[i].mass * nuc[i].mass));
                                const double pcap = std::min(alpha_F * pF_loc[i], p_bnd);
                                nuc[i].px = pcap * wx[i]; nuc[i].py = pcap * wy[i]; nuc[i].pz = pcap * wz[i];
                                spx += nuc[i].px; spy += nuc[i].py; spz += nuc[i].pz;
                            }
                            double ekin_sum = 0.0;
                            for (int i = 0; i < A_nuc; ++i) {
                                nuc[i].px -= spx * inv_A; nuc[i].py -= spy * inv_A; nuc[i].pz -= spz * inv_A;
                                nuc[i].E = std::sqrt(nuc[i].mass * nuc[i].mass +
                                                     nuc[i].px * nuc[i].px + nuc[i].py * nuc[i].py + nuc[i].pz * nuc[i].pz);
                                ekin_sum += (nuc[i].E - nuc[i].mass);
                            }
                            if (it < 3 && ekin_sum > 1.0e-5) {
                                const double e_kin_tgt = std::clamp(A_d * (e_bw_target_gev - t_zpe_gev) - (epot_stat + epot_md),
                                                                    0.0075 * A_d, 0.0115 * A_d);
                                alpha_F = std::clamp(alpha_F * std::sqrt(e_kin_tgt / ekin_sum), 0.70, 0.92);
                            }
                        }
                        spx = spy = spz = 0.0;
                    } else {
                        for (int i = 0; i < A_nuc; ++i) { spx += nuc[i].px; spy += nuc[i].py; spz += nuc[i].pz; }
                    }
                    } // end !use_pqmd_cool

                    const double x_sh = (side == 0) ? (+0.5 * impact_b_fm) : (-0.5 * impact_b_fm);
                    const double z_sh = (side == 0) ? (-z0) : (+z0);
                    const double bz = (side == 0) ? (+beta_cm) : (-beta_cm);
                    for (int i = 0; i < A_nuc; ++i) {
                        HostParticle hp = nuc[i];
                        hp.x += x_sh;
                        hp.z = hp.z / gamma_cm + z_sh;
                        const double px0 = hp.px - spx * inv_A, py0 = hp.py - spy * inv_A, pz0 = hp.pz - spz * inv_A;
                        const double E0 = std::sqrt(hp.mass * hp.mass + px0 * px0 + py0 * py0 + pz0 * pz0);
                        const FourVector pl = lorentz_boost_from_cm(hp.mass, E0, px0, py0, pz0, 0.0, 0.0, bz, gamma_cm);
                        hp.E = pl.t; hp.px = pl.x; hp.py = pl.y; hp.pz = pl.z;
                        hp.collided = (side == 0) ? -1 : -2;
                        ev_out[side * A_nuc + i] = hp;
                    }
                }
                // Enforce exact zero CM 3-momentum in every individual QMD event
                double tpx = 0.0, tpy = 0.0, tpz = 0.0;
                for (int i = 0; i < 2 * A_nuc; ++i) { tpx += ev_out[i].px; tpy += ev_out[i].py; tpz += ev_out[i].pz; }
                const double inv_tot = 1.0 / (2 * A_nuc);
                for (int i = 0; i < 2 * A_nuc; ++i) {
                    ev_out[i].px -= tpx * inv_tot; ev_out[i].py -= tpy * inv_tot; ev_out[i].pz -= tpz * inv_tot;
                    ev_out[i].E = std::sqrt(ev_out[i].mass * ev_out[i].mass +
                                            ev_out[i].px * ev_out[i].px + ev_out[i].py * ev_out[i].py + ev_out[i].pz * ev_out[i].pz);
                }
            }
        };

        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) pool.emplace_back(build_events, (w * n_ev) / nw, ((w + 1) * n_ev) / nw);
            for (auto& th : pool) th.join();
        } else {
            build_events(0, n_ev);
        }
        upload_events(h_cnt, staged);
        refresh_potentials();
        reset_conservation_baseline();
    }

    // Upload custom per-event particle lists (for box, spinodal, or analytical unit tests)
    void upload_event_lists(const std::vector<std::vector<HostParticle>>& events) {
        const int n_ev = static_cast<int>(events.size());
        cfg_.n_events = n_ev;
        int max_n = 16;
        for (const auto& ev : events) max_n = std::max(max_n, static_cast<int>(ev.size()));
        if (max_n + 64 > cfg_.slot_stride) cfg_.slot_stride = std::min(qmd_detail::QMD_SHMEM_MAX, max_n + 128);
        allocate(cfg_.n_events, cfg_.slot_stride);

        std::vector<int> h_cnt(n_ev, 0);
        std::vector<HostParticle> staged(static_cast<std::size_t>(n_ev * cfg_.slot_stride));
        for (int e = 0; e < n_ev; ++e) {
            h_cnt[e] = std::min(cfg_.slot_stride, static_cast<int>(events[e].size()));
            for (int k = 0; k < h_cnt[e]; ++k) staged[e * cfg_.slot_stride + k] = events[e][k];
        }
        upload_events(h_cnt, staged);
        refresh_potentials();
        reset_conservation_baseline();
    }

    void refresh_potentials() {
        QmdEnsembleView v = view();
#if TRANSPORT_HAS_CUDA
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(
            v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        CUDA_CHECK(cudaGetLastError());
#else
        parallel_events([&](int e) { qmd_detail::eval_event_forces_host(v, e, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_); });
#endif
    }

    // Symplectic Strang-split QMD step: half-propagate -> substeps (decays + collisions) -> half-propagate
    void step() {
        const Real half_dt = static_cast<Real>(0.5 * cfg_.dt_fm);
        const int n_sub = std::max(1, cfg_.collision_substeps);
        const Real dt_sub = static_cast<Real>(cfg_.dt_fm / n_sub);

        propagate_hamiltonian(half_dt);
        for (int sub = 0; sub < n_sub; ++sub) {
            run_collisions_and_decays(dt_sub, step_counter_ * 16ULL + static_cast<std::uint64_t>(sub));
        }
        if (n_sub > 0 && eos_.is_active()) refresh_potentials();
        propagate_hamiltonian(half_dt);
        ++step_counter_;
    }

    // Latch persistent HCGF sub-fluid membership at the start of freeze-out extraction:
    //   0 = Participants & produced mesons/resonances (collided >= 0),
    //   1 = Uncollided Projectile Spectators (collided == -1),
    //   2 = Uncollided Target Spectators (collided == -2).
    void latch_hcgf_subgroups() {
        if (subgroups_latched_) return;
        QmdEnsembleView v = view();
        const int tot = cfg_.n_events * cfg_.slot_stride;
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        qmd_detail::latch_qmd_hcgf_grp_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(v);
        CUDA_CHECK(cudaGetLastError());
#else
        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * v.stride;
            for (int k = 0; k < v.event_cnt[e]; ++k) {
                const int idx = base + k;
                if (!v.active[idx]) { v.hcgf_grp[idx] = 0; continue; }
                const int col = v.collided[idx];
                const bool is_pi = is_pion(v.species[idx]);
                v.hcgf_grp[idx] = (!is_pi && col == -1) ? std::int8_t(1)
                                                        : ((!is_pi && col == -2) ? std::int8_t(2) : std::int8_t(0));
            }
        }
#endif
        subgroups_latched_ = true;
    }

    // Coarse-grain the entire M_ev QMD ensemble (or subgroup grp_filter in {0,1,2}) onto a 24-field Eulerian HCGF snapshot
    const HcgfGridSnapshot& compute_hcgf_snapshot(bool full_24_fields, double mark_dense_nfr = -1.0, int grp_filter = -1) {
        const int nc = gcfg_.num_cells();
        if (nc <= 0) return snap_;
#if TRANSPORT_HAS_CUDA
        if (d_cg_raw_.size() != static_cast<std::size_t>(28 * nc)) {
            d_cg_raw_.resize(static_cast<std::size_t>(28 * nc));
            d_cg_tmp_.resize(static_cast<std::size_t>(28 * nc));
            d_cg_out_.resize(static_cast<std::size_t>(30 * nc));
        }
        for (int f = 0; f < 24; ++f) {
            if (full_24_fields || f == 10 || f == 14 || f >= 18) snap_.fields[f].resize(static_cast<std::size_t>(nc));
        }
        for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s].resize(static_cast<std::size_t>(nc));
        for (int m = 0; m < 4; ++m) {
            snap_.qpi_j[m].resize(static_cast<std::size_t>(nc));
            snap_.qpi_jq[m].resize(static_cast<std::size_t>(nc));
        }

        d_cg_raw_.zero();
        constexpr int TPB = 256;
        const int tot = cfg_.n_events * cfg_.slot_stride;
        const float inv_ev_dV = static_cast<float>(1.0 / (static_cast<double>(cfg_.n_events) * gcfg_.cell_volume_fm3()));
        QmdEnsembleView v = view();

        const int n_wig_shells = std::max(1, (cfg_.wigner_samples + 5) / 6);
        const float qmd_sig_r = static_cast<float>(std::sqrt(std::max(0.05, cfg_.width_L_fm2)));
        const float wig_sig_r = (cfg_.wigner_sigma_r_fm > 0.0)
            ? std::min(qmd_sig_r, static_cast<float>(cfg_.wigner_sigma_r_fm)) : qmd_sig_r;
        const float wig_sig_p = static_cast<float>(phys::HBARC) / (2.0f * qmd_sig_r);
        if (cfg_.wigner_hcgf) {
            // Persistent co-moving Wigner phase-space cloud per (event, slot) (step_tag = 0ULL):
            // 1.18M independent 6D (r, p) samples across 250 events with zero temporal MC flicker in d(n_B)/dt.
            qmd_detail::deposit_qmd_hcgf_wigner_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(
                v, gcfg_, nc, inv_ev_dV, eos_.has_p_dep_velocity(), wig_sig_r, wig_sig_p,
                n_wig_shells, cfg_.seed, 0ULL, d_cg_raw_.data(), grp_filter);
        } else {
            qmd_detail::deposit_qmd_hcgf_cic_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(
                v, gcfg_, nc, inv_ev_dV, eos_.has_p_dep_velocity(), d_cg_raw_.data(), grp_filter);
        }
        const int b28 = (28 * nc + TPB - 1) / TPB;
        const float* cur_raw = d_cg_raw_.data();
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            hcgf_detail::smooth_hcgf_batch_kernel<<<b28, TPB>>>(d_cg_raw_.data(), d_cg_tmp_.data(), nc, 28, 0, gcfg_);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b28, TPB>>>(d_cg_tmp_.data(), d_cg_raw_.data(), nc, 28, 1, gcfg_);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b28, TPB>>>(d_cg_raw_.data(), d_cg_tmp_.data(), nc, 28, 2, gcfg_);
            d_cg_raw_.swap(d_cg_tmp_);
            cur_raw = d_cg_raw_.data();
        }
        qmd_detail::finalize_qmd_hcgf_kernel<<<(nc + TPB - 1) / TPB, TPB>>>(cur_raw, d_cg_out_.data(), nc, eos_);
        if (cfg_.subcell_grad_deconv) {
            qmd_detail::deconvolve_qmd_hcgf_subcell_grad_kernel<<<(nc + TPB - 1) / TPB, TPB>>>(d_cg_out_.data(), nc, gcfg_);
        }
        if (mark_dense_nfr > 0.0 && grp_filter < 0) {
            qmd_detail::mark_qmd_ever_dense_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(
                v, gcfg_, nc, d_cg_out_.data() + 20 * nc, static_cast<float>(mark_dense_nfr));
        }
        CUDA_CHECK(cudaGetLastError());

        const std::size_t bytes = static_cast<std::size_t>(nc) * sizeof(float);
        for (int f = 0; f < 24; ++f) {
            if (!snap_.fields[f].empty())
                CUDA_CHECK(cudaMemcpy(snap_.fields[f].data(), d_cg_out_.data() + f * nc, bytes, cudaMemcpyDeviceToHost));
        }
        for (int s = 0; s < 6; ++s) {
            CUDA_CHECK(cudaMemcpy(snap_.pkin_eckart[s].data(), d_cg_out_.data() + (24 + s) * nc, bytes, cudaMemcpyDeviceToHost));
        }
        for (int m = 0; m < 4; ++m) {
            CUDA_CHECK(cudaMemcpy(snap_.qpi_j[m].data(),  cur_raw + (20 + m) * nc, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(snap_.qpi_jq[m].data(), cur_raw + (24 + m) * nc, bytes, cudaMemcpyDeviceToHost));
        }
        if (mark_dense_nfr > 0.0 && grp_filter < 0 && !has_halo_snapshot_) capture_halo_complement(snap_, mark_dense_nfr);
        return snap_;
#else
        (void)full_24_fields;
        for (auto& f : snap_.fields) f.assign(nc, 0.0f);
        for (auto& s : snap_.pkin_eckart) s.assign(nc, 0.0f);
        for (int m = 0; m < 4; ++m) { snap_.qpi_j[m].assign(nc, 0.0f); snap_.qpi_jq[m].assign(nc, 0.0f); }
        std::vector<double> raw[28], tmp(nc, 0.0);
        for (auto& r : raw) r.assign(nc, 0.0);
        const double inv_ev_dV = 1.0 / (static_cast<double>(cfg_.n_events) * gcfg_.cell_volume_fm3());
        QmdEnsembleView v = view();

        const int n_wig_shells = std::max(1, (cfg_.wigner_samples + 5) / 6);
        const float qmd_sig_r = static_cast<float>(std::sqrt(std::max(0.05, cfg_.width_L_fm2)));
        const float wig_sig_r = (cfg_.wigner_sigma_r_fm > 0.0)
            ? std::min(qmd_sig_r, static_cast<float>(cfg_.wigner_sigma_r_fm)) : qmd_sig_r;
        const float wig_sig_p = static_cast<float>(phys::HBARC) / (2.0f * qmd_sig_r);
        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            for (int k = 0; k < v.event_cnt[e]; ++k) {
                const int idx = base + k;
                if (!v.active[idx]) continue;
                if (grp_filter >= 0 && (v.hcgf_grp ? static_cast<int>(v.hcgf_grp[idx]) : 0) != grp_filter) continue;
                const int sp_id = v.species[idx];
                const SpeciesInfo sp = get_species_info(sp_id);
                const bool is_pi = is_pion(sp_id);
                if (sp.baryon_num <= 0 && !is_pi) continue;
                if (cfg_.wigner_hcgf) {
                    const bool is_del = (!is_pi && is_delta(sp_id));
                    const float m_gs = is_del ? static_cast<float>(phys::MASS_NUCLEON_AVG) : static_cast<float>(v.mass[idx]);
                    const bool use_pv = (!is_pi && eos_.has_p_dep_velocity());
                    const float B = static_cast<float>(sp.baryon_num);
                    const float Q = is_del ? ((1.0f + static_cast<float>(sp.charge)) / 3.0f) : static_cast<float>(sp.charge);
                    const float v_nuc = is_pi ? 0.0f : static_cast<float>(v.v_nuc[idx]);
                    const float qp_pi = is_pi ? static_cast<float>(sp.charge)
                                              : (is_del ? ((2.0f * static_cast<float>(sp.charge) - 1.0f) / 3.0f) : 0.0f);
                    qmd_detail::WignerShell6 sh;
                    for (int s = 0; s < n_wig_shells; ++s) {
                        qmd_detail::sample_wigner_octahedral_shell(
                            cfg_.seed, 0ULL, e, k, s, n_wig_shells,
                            static_cast<float>(v.x[idx]), static_cast<float>(v.y[idx]), static_cast<float>(v.z[idx]),
                            static_cast<float>(v.px[idx]), static_cast<float>(v.py[idx]), static_cast<float>(v.pz[idx]),
                            m_gs, static_cast<float>(v.E[idx]),
                            use_pv ? static_cast<float>(v.vx[idx]) : 0.0f,
                            use_pv ? static_cast<float>(v.vy[idx]) : 0.0f,
                            use_pv ? static_cast<float>(v.vz[idx]) : 0.0f,
                            use_pv, wig_sig_r, wig_sig_p, gcfg_, sh);
                        for (int m = 0; m < 6; ++m) {
                            int cw8[8]; float ww8[8];
                            if (!mf_detail::cic_stencil_8(sh.rx[m], sh.ry[m], sh.rz[m], gcfg_, cw8, ww8)) continue;
                            const double wl = sh.w_lab[m], vx = sh.vx[m], vy = sh.vy[m], vz = sh.vz[m];
                            if (is_pi) {
                                const double qv[8] = {wl, wl * vx, wl * vy, wl * vz, wl * qp_pi, wl * qp_pi * vx, wl * qp_pi * vy, wl * qp_pi * vz};
                                for (int ci = 0; ci < 8; ++ci)
                                    for (int f = 0; f < 8; ++f) raw[20 + f][cw8[ci]] += ww8[ci] * inv_ev_dV * qv[f];
                            } else {
                                const double vals[20] = {
                                    sh.tmunu[m][0], sh.tmunu[m][1], sh.tmunu[m][2], sh.tmunu[m][3],
                                    sh.tmunu[m][4], sh.tmunu[m][5], sh.tmunu[m][6], sh.tmunu[m][7], sh.tmunu[m][8], sh.tmunu[m][9],
                                    sh.tmunu[m][0], wl * B * v_nuc,
                                    wl * B, wl * B * vx, wl * B * vy, wl * B * vz,
                                    wl * Q, wl * Q * vx, wl * Q * vy, wl * Q * vz
                                };
                                for (int ci = 0; ci < 8; ++ci) {
                                    const double w = ww8[ci] * inv_ev_dV;
                                    for (int f = 0; f < 20; ++f) raw[f][cw8[ci]] += w * vals[f];
                                    if (is_del) {
                                        const double wd = w * wl;
                                        raw[20][cw8[ci]] += wd; raw[21][cw8[ci]] += wd * vx; raw[22][cw8[ci]] += wd * vy; raw[23][cw8[ci]] += wd * vz;
                                        raw[24][cw8[ci]] += wd * qp_pi; raw[25][cw8[ci]] += wd * qp_pi * vx; raw[26][cw8[ci]] += wd * qp_pi * vy; raw[27][cw8[ci]] += wd * qp_pi * vz;
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                int c8[8]; double w8[8];
                if (!mf_detail::cic_stencil_8(static_cast<double>(v.x[idx]), static_cast<double>(v.y[idx]),
                                              static_cast<double>(v.z[idx]), gcfg_, c8, w8)) continue;
                const double px = v.px[idx], py = v.py[idx], pz = v.pz[idx];
                if (is_pi) {
                    const double inv_E = 1.0 / std::max(1.0e-6, static_cast<double>(v.E[idx]));
                    const double vx = px * inv_E, vy = py * inv_E, vz = pz * inv_E;
                    const double qp = static_cast<double>(sp.charge);
                    const double qvals[8] = {1.0, vx, vy, vz, qp, qp * vx, qp * vy, qp * vz};
                    for (int m = 0; m < 8; ++m)
                        for (int f = 0; f < 8; ++f) raw[20 + f][c8[m]] += w8[m] * inv_ev_dV * qvals[f];
                    continue;
                }
                const bool is_del = is_delta(sp_id);
                const double m_gs = is_del ? phys::MASS_NUCLEON_AVG : static_cast<double>(v.mass[idx]);
                const double E_gs = std::sqrt(m_gs * m_gs + px * px + py * py + pz * pz);
                const double inv_E_gs = 1.0 / E_gs;
                double vx = px * inv_E_gs, vy = py * inv_E_gs, vz = pz * inv_E_gs;
                if (eos_.has_p_dep_velocity()) {
                    const double inv_E_adv = 1.0 / static_cast<double>(v.E[idx]);
                    vx += static_cast<double>(v.vx[idx]) - px * inv_E_adv;
                    vy += static_cast<double>(v.vy[idx]) - py * inv_E_adv;
                    vz += static_cast<double>(v.vz[idx]) - pz * inv_E_adv;
                    const double v2 = vx * vx + vy * vy + vz * vz;
                    if (v2 > 0.9980) { const double sc = 0.9990 / std::sqrt(v2); vx *= sc; vy *= sc; vz *= sc; }
                }
                const double B = sp.baryon_num;
                const double Q = is_del ? ((1.0 + sp.charge) / 3.0) : static_cast<double>(sp.charge);
                const double vals[20] = {
                    E_gs, 0.5 * (px + E_gs * vx), 0.5 * (py + E_gs * vy), 0.5 * (pz + E_gs * vz),
                    px * vx, 0.5 * (px * vy + vx * py), 0.5 * (px * vz + vx * pz),
                    py * vy, 0.5 * (py * vz + vy * pz), pz * vz,
                    E_gs, B * static_cast<double>(v.v_nuc[idx]), B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
                };
                const double qpi_q = is_del ? ((2.0 * sp.charge - 1.0) / 3.0) : 0.0;
                for (int m = 0; m < 8; ++m) {
                    const double w = w8[m] * inv_ev_dV;
                    for (int f = 0; f < 20; ++f) raw[f][c8[m]] += w * vals[f];
                    if (is_del) {
                        raw[20][c8[m]] += w; raw[21][c8[m]] += w * vx; raw[22][c8[m]] += w * vy; raw[23][c8[m]] += w * vz;
                        raw[24][c8[m]] += w * qpi_q; raw[25][c8[m]] += w * qpi_q * vx; raw[26][c8[m]] += w * qpi_q * vy; raw[27][c8[m]] += w * qpi_q * vz;
                    }
                }
            }
        }
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            for (auto& r : raw) hydro_detail::smooth_host_field_3d(r, tmp, gcfg_);
        }
        for (int c = 0; c < nc; ++c) {
            for (int m = 0; m < 4; ++m) {
                snap_.qpi_j[m][c]  = static_cast<float>(raw[20 + m][c]);
                snap_.qpi_jq[m][c] = static_cast<float>(raw[24 + m][c]);
            }
            double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vx_e = 0.0, vy_e = 0.0, vz_e = 0.0, pk[6] = {};
            hcgf_detail::eval_eckart_frame(
                raw[12][c], raw[13][c], raw[14][c], raw[15][c],
                raw[0][c], raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
                nb_e, eps_e, P_e, vx_e, vy_e, vz_e);
            if (nb_e > 1.0e-12) {
                hcgf_detail::project_stress_to_rest_frame(
                    vx_e, vy_e, vz_e, raw[10][c], raw[1][c], raw[2][c], raw[3][c],
                    raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c], pk);
                if (eos_.enabled) {
                    const double v_bar = raw[11][c] / std::max(raw[12][c], 1.0e-12);
                    const double v_int = std::max(0.50 * nb_e * phys::MASS_NUCLEON_AVG - eps_e, nb_e * v_bar);
                    const double rho0 = eos_.rho0_fm3, u_nb = nb_e / rho0;
                    const double u0 = 1.0 / std::sqrt(std::max(1.0e-3, 1.0 - (vx_e * vx_e + vy_e * vy_e + vz_e * vz_e)));
                    const double nq_lrf = u0 * (raw[16][c] - (vx_e * raw[17][c] + vy_e * raw[18][c] + vz_e * raw[19][c]));
                    const double yp_loc = std::clamp(nq_lrf / nb_e, 0.02, 0.98);
                    const double delta = 1.0 - 2.0 * yp_loc;
                    double p_sym_corr = 0.0;
                    if (eos_.has_nonlin_sym()) {
                        p_sym_corr = eos_.S_pot_gev * rho0 * (u_nb * u_nb * u_nb) *
                                     qmd_detail::eval_sym_dphi_du(u_nb, eos_) * (delta * delta);
                    }
                    // Canonical thermodynamic interaction pressure: P_int = n_B * v_bar + rho0 * u * (u * e'_sk(u) - e_sk(u)) + P_sym,corr
                    const double p_int = (nb_e * v_bar) + qmd_detail::eval_qmd_skyrme_pressure_corr(u_nb, eos_) + p_sym_corr;
                    const double w_int = v_int + p_int;
                    const double ux = u0 * vx_e, uy = u0 * vy_e, uz = u0 * vz_e;
                    raw[0][c] += w_int * u0 * u0 - p_int;
                    raw[1][c] += w_int * u0 * ux; raw[2][c] += w_int * u0 * uy; raw[3][c] += w_int * u0 * uz;
                    raw[4][c] += w_int * ux * ux + p_int; raw[5][c] += w_int * ux * uy; raw[6][c] += w_int * ux * uz;
                    raw[7][c] += w_int * uy * uy + p_int; raw[8][c] += w_int * uy * uz; raw[9][c] += w_int * uz * uz + p_int;
                    eps_e += v_int;
                    P_e += p_int;
                }
            }
            for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s][c] = static_cast<float>(pk[s]);
            const double vals[24] = {
                raw[0][c], raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
                raw[12][c], raw[13][c], raw[14][c], raw[15][c], raw[16][c], raw[17][c], raw[18][c], raw[19][c],
                eps_e, P_e, nb_e, vx_e, vy_e, vz_e
            };
            for (int f = 0; f < 24; ++f) snap_.fields[f][c] = static_cast<float>(vals[f]);
        }
        if (cfg_.subcell_grad_deconv) {
            for (int c = 0; c < nc; ++c) {
                if (snap_.fields[20][c] <= 1.0e-5f) continue;
                float pk_f[6];
                for (int s = 0; s < 6; ++s) pk_f[s] = snap_.pkin_eckart[s][c];
                float eps_f = snap_.fields[18][c], P_f = snap_.fields[19][c];
                hcgf_detail::eval_subcell_grad_deconv_cell(
                    c, gcfg_, snap_.fields[20].data(),
                    snap_.fields[21].data(), snap_.fields[22].data(), snap_.fields[23].data(),
                    pk_f, eps_f, P_f);
                snap_.fields[18][c] = eps_f;
                snap_.fields[19][c] = P_f;
                for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s][c] = pk_f[s];
            }
        }
        if (mark_dense_nfr > 0.0 && grp_filter < 0) {
            for (int e = 0; e < cfg_.n_events; ++e) {
                const int base = e * cfg_.slot_stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx] || v.ever_dense[idx]) continue;
                    const int sp_id = v.species[idx];
                    if (get_species_info(sp_id).baryon_num <= 0 && !is_pion(sp_id)) continue;
                    const int c = fo_detail::open_grid_cell(v.x[idx], v.y[idx], v.z[idx], gcfg_);
                    if (c >= 0 && c < nc && snap_.fields[20][c] >= mark_dense_nfr) v.ever_dense[idx] = 1;
                }
            }
            if (!has_halo_snapshot_) capture_halo_complement(snap_, mark_dense_nfr);
        }
        return snap_;
#endif
    }

    void reset_conservation_baseline() {
        subgroups_latched_ = false;
        has_halo_snapshot_ = false;
        halo_snapshot_.clear();
        pion_halo_snapshot_.clear();
        halo_q_target_ = halo_n_target_ = 0.0;
        double ep0 = 0.0;
        const GlobalObservables o0 = compute_observables(ep0);
        const double inv_ev = 1.0 / static_cast<double>(std::max(1, cfg_.n_events));
        init_cons_.B = static_cast<double>(o0.baryon_tot) * inv_ev;
        init_cons_.Q = static_cast<double>(o0.charge_tot) * inv_ev;
        init_cons_.E_gev = (o0.E_tot + ep0) * inv_ev;
        init_cons_.Px_gev = o0.Px_tot * inv_ev;
        init_cons_.Py_gev = o0.Py_tot * inv_ev;
        init_cons_.Pz_gev = o0.Pz_tot * inv_ev;
    }

    // Self-adjoint smoothed-CIC Cauchy exterior halo complement at the initial freeze-out slice t_start:
    // guarantees B_dense(t_start) + B_halo == B_tot and Q_dense(t_start) + Q_halo + Q_pi == Q_tot to 1e-14.
    void extract_halo_for_snapshot(const HcgfGridSnapshot& snap, double n_fr, int grp_filter,
                                   std::vector<HostParticle>& out_baryons,
                                   std::vector<HostParticle>* out_pions = nullptr) const {
        out_baryons.clear();
        if (out_pions) out_pions->clear();
        const int nc = gcfg_.num_cells();
        if (nc <= 0 || snap.fields[20].size() != static_cast<std::size_t>(nc)) return;
        std::vector<double> mask(nc, 0.0), tmp(nc, 0.0);
        for (int c = 0; c < nc; ++c) mask[c] = (snap.fields[20][c] >= n_fr) ? 1.0 : 0.0;
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            hydro_detail::smooth_host_field_3d(mask, tmp, gcfg_);
        }
        const auto cur_p = download_all();
        std::vector<std::int8_t> hgrp;
        if (grp_filter >= 0 && d_hcgf_grp_.size() == static_cast<std::size_t>(cfg_.n_events * cfg_.slot_stride)) {
            hgrp.resize(d_hcgf_grp_.size(), 0);
            d_hcgf_grp_.copy_to_host(hgrp.data(), hgrp.size());
        }
        std::vector<int> ev_slot(std::max(1, cfg_.n_events), 0);
        const int n_wig_shells = std::max(1, (cfg_.wigner_samples + 5) / 6);
        const float qmd_sig_r = static_cast<float>(std::sqrt(std::max(0.05, cfg_.width_L_fm2)));
        const float wig_sig_r = (cfg_.wigner_sigma_r_fm > 0.0)
            ? std::min(qmd_sig_r, static_cast<float>(cfg_.wigner_sigma_r_fm)) : qmd_sig_r;
        const float wig_sig_p = static_cast<float>(phys::HBARC) / (2.0f * qmd_sig_r);
        for (const auto& hp : cur_p) {
            const int e_id = std::clamp(hp.event_id, 0, std::max(1, cfg_.n_events) - 1);
            const int k_slot = ev_slot[e_id]++;
            const SpeciesInfo sp = get_species_info(hp.species);
            const bool is_pi = is_pion(hp.species);
            if (sp.baryon_num <= 0 && !is_pi) continue;
            if (grp_filter >= 0) {
                const int idx_flat = e_id * cfg_.slot_stride + k_slot;
                const int g_p = (!hgrp.empty() && subgroups_latched_)
                    ? static_cast<int>(hgrp[idx_flat])
                    : ((!is_pi && hp.collided == -1) ? 1 : ((!is_pi && hp.collided == -2) ? 2 : 0));
                if (g_p != grp_filter) continue;
            }
            double f_dense = 0.0;
            if (cfg_.wigner_hcgf) {
                const float m_gs = (!is_pi && is_delta(hp.species))
                    ? static_cast<float>(phys::MASS_NUCLEON_AVG) : static_cast<float>(hp.mass);
                qmd_detail::WignerShell6 sh;
                for (int s = 0; s < n_wig_shells; ++s) {
                    qmd_detail::sample_wigner_octahedral_shell(
                        cfg_.seed, 0ULL, e_id, k_slot, s, n_wig_shells,
                        static_cast<float>(hp.x), static_cast<float>(hp.y), static_cast<float>(hp.z),
                        static_cast<float>(hp.px), static_cast<float>(hp.py), static_cast<float>(hp.pz),
                        m_gs, static_cast<float>(hp.E), 0.0f, 0.0f, 0.0f, false, wig_sig_r, wig_sig_p, gcfg_, sh);
                    for (int m = 0; m < 6; ++m) {
                        int cw8[8]; float ww8[8];
                        if (mf_detail::cic_stencil_8(sh.rx[m], sh.ry[m], sh.rz[m], gcfg_, cw8, ww8)) {
                            double loc = 0.0;
                            for (int ci = 0; ci < 8; ++ci) loc += ww8[ci] * mask[cw8[ci]];
                            f_dense += sh.w_lab[m] * loc;
                        }
                    }
                }
            } else {
                int c8[8]; double w8[8];
                if (mf_detail::cic_stencil_8(hp.x, hp.y, hp.z, gcfg_, c8, w8)) {
                    for (int m = 0; m < 8; ++m) f_dense += w8[m] * mask[c8[m]];
                }
            }
            const double w_halo = 1.0 - std::clamp(f_dense, 0.0, 1.0);
            if (w_halo <= 1.0e-7) continue;
            if (is_pi) {
                if (out_pions) {
                    HostParticle h = hp; h.collided = 6; h.weight = w_halo;
                    out_pions->push_back(h);
                }
                continue;
            }
            if (!is_delta(hp.species)) {
                HostParticle h = hp; h.collided = 6; h.weight = w_halo;
                out_baryons.push_back(h);
            } else {
                const double q_n = (1.0 + sp.charge) / 3.0;
                const double p2 = hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz;
                if (q_n > 1.0e-7) {
                    HostParticle hp_p = hp;
                    hp_p.species = PROTON; hp_p.mass = phys::MASS_PROTON;
                    hp_p.E = std::sqrt(hp_p.mass * hp_p.mass + p2);
                    hp_p.collided = 6; hp_p.weight = w_halo * q_n;
                    out_baryons.push_back(hp_p);
                }
                if (1.0 - q_n > 1.0e-7) {
                    HostParticle hp_n = hp;
                    hp_n.species = NEUTRON; hp_n.mass = phys::MASS_NEUTRON;
                    hp_n.E = std::sqrt(hp_n.mass * hp_n.mass + p2);
                    hp_n.collided = 6; hp_n.weight = w_halo * (1.0 - q_n);
                    out_baryons.push_back(hp_n);
                }
                if (out_pions) {
                    for (HostParticle d : decay_all_unstable_deterministic({hp})) {
                        if (is_pion(d.species)) {
                            d.collided = 6;
                            d.weight = host_particle_weight(d) * w_halo;
                            if (d.weight > 1.0e-8) out_pions->push_back(d);
                        }
                    }
                }
            }
        }
    }

    void capture_halo_complement(const HcgfGridSnapshot& snap, double n_fr) {
        extract_halo_for_snapshot(snap, n_fr, -1, halo_snapshot_, &pion_halo_snapshot_);
        halo_q_target_ = halo_n_target_ = 0.0;
        for (const auto& h : halo_snapshot_) {
            if (h.species == PROTON) halo_q_target_ += h.weight;
            else if (h.species == NEUTRON) halo_n_target_ += h.weight;
        }
        has_halo_snapshot_ = true;
    }

    // Download all live QMD particles across all events (plus total E_pot)
    std::vector<HostParticle> download_all(double* out_epot_tot_gev = nullptr,
                                           std::vector<std::uint8_t>* out_ever_dense = nullptr) const {
        const std::size_t tot = static_cast<std::size_t>(cfg_.n_events * cfg_.slot_stride);
        std::vector<int> h_cnt(cfg_.n_events), h_act(tot), h_sp(tot), h_col(tot);
        std::vector<Real> hx(tot), hy(tot), hz(tot), hE(tot), hpx(tot), hpy(tot), hpz(tot), hm(tot), hvn(tot), hvc(tot);
        std::vector<std::uint8_t> hed(tot);
        std::vector<std::int8_t> hspin(tot, 1);

        d_event_cnt_.copy_to_host(h_cnt.data(), cfg_.n_events);
        d_active_.copy_to_host(h_act.data(), tot);
        d_x_.copy_to_host(hx.data(), tot); d_y_.copy_to_host(hy.data(), tot); d_z_.copy_to_host(hz.data(), tot);
        d_E_.copy_to_host(hE.data(), tot); d_px_.copy_to_host(hpx.data(), tot); d_py_.copy_to_host(hpy.data(), tot); d_pz_.copy_to_host(hpz.data(), tot);
        d_mass_.copy_to_host(hm.data(), tot);
        d_species_.copy_to_host(h_sp.data(), tot);
        d_collided_.copy_to_host(h_col.data(), tot);
        d_ever_dense_.copy_to_host(hed.data(), tot);
        d_spin_.copy_to_host(hspin.data(), tot);
        if (out_epot_tot_gev) {
            d_v_nuc_.copy_to_host(hvn.data(), tot);
            d_v_coul_.copy_to_host(hvc.data(), tot);
        }

        std::vector<HostParticle> out;
        out.reserve(static_cast<std::size_t>(cfg_.n_events * 420));
        if (out_ever_dense) out_ever_dense->clear();
        double epot = 0.0;
        const double t_now = step_counter_ * cfg_.dt_fm;

        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            for (int k = 0; k < h_cnt[e]; ++k) {
                const std::size_t idx = static_cast<std::size_t>(base + k);
                if (!h_act[idx]) continue;
                out.push_back(HostParticle{
                    t_now,
                    static_cast<double>(hx[idx]), static_cast<double>(hy[idx]), static_cast<double>(hz[idx]),
                    static_cast<double>(hE[idx]), static_cast<double>(hpx[idx]), static_cast<double>(hpy[idx]), static_cast<double>(hpz[idx]),
                    static_cast<double>(hm[idx]), h_sp[idx], h_col[idx], 0, e, static_cast<int>(hspin[idx])
                });
                if (out_ever_dense) out_ever_dense->push_back(hed[idx]);
                if (out_epot_tot_gev) epot += static_cast<double>(hvn[idx]) + static_cast<double>(hvc[idx]);
            }
        }
        if (out_epot_tot_gev) *out_epot_tot_gev = epot;
        return out;
    }

    // Combine 3+1D Cooper-Frye hypersurface particles with QMD pions + Cauchy exterior dilute halo complement
    std::vector<HostParticle> build_cooper_frye_final_state(CooperFryeHypersurface& cf_surf,
                                                            long long& out_halo_baryons,
                                                            CooperFryeConservationReport* out_rep = nullptr,
                                                            bool deterministic_decay = false,
                                                            bool update_summary_stats = true) const {
        double ep_fin = 0.0;
        std::vector<std::uint8_t> ever_dense;
        const auto qmd_raw = download_all(out_rep ? &ep_fin : nullptr, &ever_dense);
        auto cf_raw = cf_surf.sample_particles(cfg_.n_events, cfg_.seed, update_summary_stats);
        const bool cf_emits_pi = cf_surf.emits_quasi_pions();

        std::vector<HostParticle> pions_out, halo_out, ext_late;
        if (cf_emits_pi && has_halo_snapshot_) {
            pions_out = pion_halo_snapshot_;
        }
        double late_q = 0.0, late_n = 0.0;

        for (std::size_t i = 0; i < qmd_raw.size(); ++i) {
            const HostParticle& hp = qmd_raw[i];
            const SpeciesInfo sp = get_species_info(hp.species);
            if (sp.baryon_num == 0) {
                if (!cf_emits_pi) {
                    pions_out.push_back(hp);
                } else if (!has_halo_snapshot_ && !ever_dense[i]) {
                    pions_out.push_back(hp);
                }
                continue;
            }
            if (!ever_dense[i]) {
                if (!is_delta(hp.species)) {
                    HostParticle h = hp; h.collided = 6; h.weight = 1.0;
                    ext_late.push_back(h);
                    if (h.species == PROTON) late_q += 1.0;
                    else if (h.species == NEUTRON) late_n += 1.0;
                } else {
                    const double q_n = (1.0 + sp.charge) / 3.0;
                    const double p2 = hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz;
                    if (q_n > 1.0e-7) {
                        HostParticle hp_p = hp; hp_p.species = PROTON; hp_p.mass = phys::MASS_PROTON;
                        hp_p.E = std::sqrt(hp_p.mass * hp_p.mass + p2);
                        hp_p.collided = 6; hp_p.weight = q_n;
                        ext_late.push_back(hp_p); late_q += q_n;
                    }
                    if (1.0 - q_n > 1.0e-7) {
                        HostParticle hp_n = hp; hp_n.species = NEUTRON; hp_n.mass = phys::MASS_NEUTRON;
                        hp_n.E = std::sqrt(hp_n.mass * hp_n.mass + p2);
                        hp_n.collided = 6; hp_n.weight = 1.0 - q_n;
                        ext_late.push_back(hp_n); late_n += (1.0 - q_n);
                    }
                    if (cf_emits_pi && !has_halo_snapshot_) {
                        for (const auto& d : decay_all_unstable_deterministic({hp})) {
                            if (get_species_info(d.species).baryon_num == 0) pions_out.push_back(d);
                        }
                    }
                }
            }
            if (!cf_emits_pi && is_delta(hp.species) && (has_halo_snapshot_ || ever_dense[i])) {
                if (deterministic_decay) {
                    for (const auto& d : decay_all_unstable_deterministic({hp})) {
                        if (get_species_info(d.species).baryon_num == 0) pions_out.push_back(d);
                    }
                } else {
                    PhiloxRng drng(cfg_.seed ^ 0xD317AULL, 888ULL, static_cast<std::uint64_t>(i));
                    HostParticle hnuc = hp, hpi{};
                    fo_detail::force_decay_delta_to_nucleon_pion(hnuc, hpi, drng);
                    if (get_species_info(hpi.species).baryon_num == 0) pions_out.push_back(hpi);
                }
            }
        }
        if (has_halo_snapshot_) {
            if (late_q > 0.5 && late_n > 0.5) {
                const double wq = halo_q_target_ / late_q, wn = halo_n_target_ / late_n;
                halo_out.reserve(ext_late.size());
                for (HostParticle h : ext_late) {
                    h.weight *= (h.species == PROTON) ? wq : wn;
                    if (h.weight > 1.0e-8) halo_out.push_back(h);
                }
            } else {
                halo_out = halo_snapshot_;
            }
        } else {
            halo_out = std::move(ext_late);
        }
        double halo_b_sum = 0.0;
        for (const auto& h : halo_out) halo_b_sum += host_particle_weight(h) * get_species_info(h.species).baryon_num;
        out_halo_baryons = static_cast<long long>(std::llround(halo_b_sum));

        if (out_rep) {
            out_rep->qmd_initial = init_cons_;
            out_rep->qmd_final = sum_particles_conservation(qmd_raw, cfg_.n_events);
            out_rep->qmd_final.E_gev += ep_fin / std::max(1, cfg_.n_events);
            out_rep->hcgf_surface = cf_surf.total_hydro_conservation();
            if (cf_emits_pi) out_rep->hcgf_surface.Q += cf_surf.total_quasi_pion_charge_flux();
            ConservationQuantities cf_cq{};
            const double inv_ev = 1.0 / static_cast<double>(std::max(1, cfg_.n_events));
            for_each_decayed_particle(cf_raw, deterministic_decay, cfg_.seed, [&](const HostParticle& hp) {
                const double w = host_particle_weight(hp) * inv_ev;
                const SpeciesInfo sp = get_species_info(hp.species);
                cf_cq.B += w * sp.baryon_num;
                cf_cq.Q += w * sp.charge;
                cf_cq.E_gev  += w * hp.E;
                cf_cq.Px_gev += w * hp.px;
                cf_cq.Py_gev += w * hp.py;
                cf_cq.Pz_gev += w * hp.pz;
            });
            out_rep->cf_particlized = cf_cq;
            out_rep->halo_baryons   = sum_particles_conservation(halo_out, cfg_.n_events);
            out_rep->free_pions     = sum_particles_conservation(pions_out, cfg_.n_events);
            auto& tot = out_rep->total_asymptotic;
            tot.B = out_rep->cf_particlized.B + out_rep->halo_baryons.B + out_rep->free_pions.B;
            tot.Q = out_rep->cf_particlized.Q + out_rep->halo_baryons.Q + out_rep->free_pions.Q;
            tot.E_gev  = out_rep->cf_particlized.E_gev  + out_rep->halo_baryons.E_gev  + out_rep->free_pions.E_gev;
            tot.Px_gev = out_rep->cf_particlized.Px_gev + out_rep->halo_baryons.Px_gev + out_rep->free_pions.Px_gev;
            tot.Py_gev = out_rep->cf_particlized.Py_gev + out_rep->halo_baryons.Py_gev + out_rep->free_pions.Py_gev;
            tot.Pz_gev = out_rep->cf_particlized.Pz_gev + out_rep->halo_baryons.Pz_gev + out_rep->free_pions.Pz_gev;
            out_rep->neg_flux_baryon_frac = cf_surf.neg_flux_baryon_frac();
        }

        cf_raw.reserve(cf_raw.size() + halo_out.size() + pions_out.size());
        cf_raw.insert(cf_raw.end(), halo_out.begin(), halo_out.end());
        std::vector<HostParticle>().swap(halo_out);
        cf_raw.insert(cf_raw.end(), pions_out.begin(), pions_out.end());
        std::vector<HostParticle>().swap(pions_out);
        return cf_raw;
    }

    GlobalObservables compute_observables(double& out_epot_gev) const {
        const auto hp_vec = download_all(&out_epot_gev);
        GlobalObservables obs{};
        obs.n_active = static_cast<int>(hp_vec.size());
        for (const auto& hp : hp_vec) {
            const SpeciesInfo sp = get_species_info(hp.species);
            obs.E_tot += hp.E;
            obs.Px_tot += hp.px; obs.Py_tot += hp.py; obs.Pz_tot += hp.pz;
            obs.baryon_tot += sp.baryon_num;
            obs.charge_tot += sp.charge;
            const double inv_e = 1.0 / hp.E;
            obs.Txx_sum += (hp.px * hp.px) * inv_e; obs.Tyy_sum += (hp.py * hp.py) * inv_e; obs.Tzz_sum += (hp.pz * hp.pz) * inv_e;
            obs.r_sq_sum += hp.x * hp.x + hp.y * hp.y + hp.z * hp.z;
            obs.counts[hp.species] += 1;
            obs.kinetic_energy_sum[hp.species] += (hp.E - hp.mass);
            obs.mass_sum[hp.species] += hp.mass;
        }
        return obs;
    }

    StepStats read_stats() const {
        unsigned long long h[7] = {};
        double mp = 0.0;
        d_stats_.copy_to_host(h, 7);
        d_max_prob_.copy_to_host(&mp, 1);
        return StepStats{h[0], h[1], h[2], h[3], h[4], h[5], h[6], mp};
    }

    // Exact Periodic-Torus Bloch Slater-determinant occupation P_{n,n} = [C (C^H C + eps I)^{-1} C^H]_{n,n} in [0, 1]
    // (sum_n P_{n,n} == N_f identically on the 3-torus [0, L_box)^3 without open-cube boundary leakage),
    // binned into spherical momentum shells around `p_grid_gev`.
    void eval_periodic_torus_slater_distribution(const std::vector<double>& p_grid_gev,
                                                 std::vector<double>& out_f_antisym,
                                                 std::vector<double>& out_f_hartree,
                                                 int max_events = 4) const {
        const auto all_p = download_all();
        const int n_ev_use = std::min(cfg_.n_events, std::max(1, max_events));
        const double L_wp = std::max(2.15, cfg_.width_L_fm2);
        const double L_hb2 = L_wp / (phys::HBARC * phys::HBARC);
        const double inv_hb = 1.0 / phys::HBARC;
        const double dpx_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.lx());
        const double dpy_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.ly());
        const double dpz_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.lz());

        constexpr int N_HALF = 6;
        std::vector<double> mx, my, mz, mmag;
        for (int ix = -N_HALF; ix <= N_HALF; ++ix)
            for (int iy = -N_HALF; iy <= N_HALF; ++iy)
                for (int iz = -N_HALF; iz <= N_HALF; ++iz) {
                    const double px = ix * dpx_m, py = iy * dpy_m, pz = iz * dpz_m;
                    mx.push_back(px); my.push_back(py); mz.push_back(pz);
                    mmag.push_back(std::sqrt(px * px + py * py + pz * pz));
                }
        const int n_modes = static_cast<int>(mmag.size());
        std::vector<double> f_as_m(n_modes, 0.0), f_ht_m(n_modes, 0.0);
        int n_sec = 0;

        for (int e = 0; e < n_ev_use; ++e) {
            for (int sp_id : {PROTON, NEUTRON}) {
                for (int sp_sgn : {+1, -1}) {
                    std::vector<const HostParticle*> grp;
                    for (const auto& hp : all_p)
                        if (hp.event_id == e && hp.species == sp_id && ((hp.spin >= 0 ? +1 : -1) == sp_sgn)) grp.push_back(&hp);
                    const int nf = static_cast<int>(grp.size());
                    if (nf == 0) continue;
                    ++n_sec;

                    std::vector<double> Cr(static_cast<std::size_t>(n_modes * nf)), Ci(static_cast<std::size_t>(n_modes * nf));
                    for (int m = 0; m < nf; ++m) {
                        double norm2 = 0.0;
                        for (int q = 0; q < n_modes; ++q) {
                            const double dxp = mx[q] - grp[m]->px, dyp = my[q] - grp[m]->py, dzp = mz[q] - grp[m]->pz;
                            const double a = std::exp(-L_hb2 * (dxp * dxp + dyp * dyp + dzp * dzp));
                            Cr[q * nf + m] = a;
                            norm2 += a * a;
                        }
                        const double inv_nm = 1.0 / std::sqrt(std::max(1.0e-15, norm2));
                        for (int q = 0; q < n_modes; ++q) {
                            const double a = Cr[q * nf + m] * inv_nm;
                            f_ht_m[q] += a * a;
                            const double ph = -inv_hb * (mx[q] * grp[m]->x + my[q] * grp[m]->y + mz[q] * grp[m]->z);
                            Cr[q * nf + m] = a * std::cos(ph);
                            Ci[q * nf + m] = a * std::sin(ph);
                        }
                    }

                    std::vector<double> Lr(static_cast<std::size_t>(nf * nf), 0.0), Li(static_cast<std::size_t>(nf * nf), 0.0);
                    for (int m = 0; m < nf; ++m) {
                        for (int j = 0; j <= m; ++j) {
                            double sr = (m == j) ? 1.0e-6 : 0.0, si = 0.0;
                            for (int q = 0; q < n_modes; ++q) {
                                const double crm = Cr[q * nf + m], cim = Ci[q * nf + m];
                                const double crj = Cr[q * nf + j], cij = Ci[q * nf + j];
                                // B_{mj} = (C^H C)_{mj} = sum_q conj(C_{q,m}) C_{q,j}
                                sr += crm * crj + cim * cij;
                                si += crm * cij - cim * crj;
                            }
                            for (int p = 0; p < j; ++p) {
                                sr -= (Lr[m * nf + p] * Lr[j * nf + p] + Li[m * nf + p] * Li[j * nf + p]);
                                si -= (Li[m * nf + p] * Lr[j * nf + p] - Lr[m * nf + p] * Li[j * nf + p]);
                            }
                            if (m == j) Lr[m * nf + m] = std::sqrt(std::max(1.0e-9, sr));
                            else { Lr[m * nf + j] = sr / Lr[j * nf + j]; Li[m * nf + j] = si / Lr[j * nf + j]; }
                        }
                    }

                    std::vector<double> yr(nf), yi(nf);
                    for (int q = 0; q < n_modes; ++q) {
                        double p_diag = 0.0;
                        for (int m = 0; m < nf; ++m) {
                            // (C^H)_{m,q} = conj(C_{q,m}) = Cr - i Ci
                            double sr = Cr[q * nf + m], si = -Ci[q * nf + m];
                            for (int p = 0; p < m; ++p) {
                                sr -= (Lr[m * nf + p] * yr[p] - Li[m * nf + p] * yi[p]);
                                si -= (Lr[m * nf + p] * yi[p] + Li[m * nf + p] * yr[p]);
                            }
                            yr[m] = sr / Lr[m * nf + m];
                            yi[m] = si / Lr[m * nf + m];
                            p_diag += yr[m] * yr[m] + yi[m] * yi[m];
                        }
                        f_as_m[q] += p_diag;
                    }
                }
            }
        }

        out_f_antisym.assign(p_grid_gev.size(), 0.0);
        out_f_hartree.assign(p_grid_gev.size(), 0.0);
        if (n_sec <= 0 || p_grid_gev.empty()) return;
        const double sig_b = 0.55 * dpx_m;
        for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
            double ws = 0.0, as_s = 0.0, ht_s = 0.0;
            for (int q = 0; q < n_modes; ++q) {
                const double d = (mmag[q] - p_grid_gev[ip]) / sig_b;
                if (std::fabs(d) > 3.5) continue;
                const double w = std::exp(-0.5 * d * d);
                ws += w;
                as_s += w * (f_as_m[q] / n_sec);
                ht_s += w * (f_ht_m[q] / n_sec);
            }
            if (ws > 1.0e-12) { out_f_antisym[ip] = as_s / ws; out_f_hartree[ip] = ht_s / ws; }
        }
    }

    int num_events() const { return cfg_.n_events; }
    int slot_stride() const { return cfg_.slot_stride; }

    // Quantum Slater-determinant one-body momentum occupation f_AS(|p|) = ((2 pi hbar)^3 / V_box) ||L^{-1} c(p)||^2
    // averaged over spherical momentum shells and spin-isospin sectors (p+, p-, n+, n-).
    void eval_slater_momentum_distribution(const std::vector<double>& p_grid_gev,
                                           std::vector<double>& out_f_antisym,
                                           std::vector<double>& out_f_hartree,
                                           int max_events = 8) const {
        const auto all_p = download_all();
        const int n_ev_use = std::min(cfg_.n_events, std::max(1, max_events));
        const double L_use = std::max(2.15, cfg_.width_L_fm2);
        const double inv_8L = 1.0 / (8.0 * L_use);
        const double half_L_hb2 = (0.5 * L_use) / (phys::HBARC * phys::HBARC);
        const double L_hb2 = L_use / (phys::HBARC * phys::HBARC);
        const double inv_hb = 1.0 / phys::HBARC;
        const double c_norm2 = std::pow(2.0 * L_use / (phys::PI * phys::HBARC * phys::HBARC), 1.5);
        const double two_pi_hc = phys::TWO_PI * phys::HBARC;
        const double h3_over_V = (two_pi_hc * two_pi_hc * two_pi_hc) / std::max(1.0, gcfg_.lx() * gcfg_.ly() * gcfg_.lz());

        // 12-point icosahedral-like spherical shell quadrature on S^2
        constexpr int N_ANG = 12;
        double dirs[N_ANG][3];
        for (int a = 0; a < N_ANG; ++a) {
            const double z = 1.0 - 2.0 * (a + 0.5) / N_ANG;
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = 2.399963229728653 * a;
            dirs[a][0] = r * std::cos(phi); dirs[a][1] = r * std::sin(phi); dirs[a][2] = z;
        }

        out_f_antisym.assign(p_grid_gev.size(), 0.0);
        out_f_hartree.assign(p_grid_gev.size(), 0.0);
        int n_sectors = 0;

        for (int e = 0; e < n_ev_use; ++e) {
            for (int sp_id : {PROTON, NEUTRON}) {
                for (int sp_sgn : {+1, -1}) {
                    std::vector<const HostParticle*> grp;
                    for (const auto& hp : all_p) {
                        if (hp.event_id == e && hp.species == sp_id && ((hp.spin >= 0 ? +1 : -1) == sp_sgn)) grp.push_back(&hp);
                    }
                    const int nf = static_cast<int>(grp.size());
                    if (nf == 0) continue;
                    ++n_sectors;

                    std::vector<double> Lr(static_cast<std::size_t>(nf * nf), 0.0), Li(static_cast<std::size_t>(nf * nf), 0.0);
                    for (int m = 0; m < nf; ++m) {
                        for (int j = 0; j < m; ++j) {
                            const double dx = grp[m]->x - grp[j]->x, dy = grp[m]->y - grp[j]->y, dz = grp[m]->z - grp[j]->z;
                            const double dpx = grp[m]->px - grp[j]->px, dpy = grp[m]->py - grp[j]->py, dpz = grp[m]->pz - grp[j]->pz;
                            const double amp = std::exp(-(dx * dx + dy * dy + dz * dz) * inv_8L -
                                                        (dpx * dpx + dpy * dpy + dpz * dpz) * half_L_hb2);
                            const double ph = 0.5 * inv_hb * ((grp[m]->px + grp[j]->px) * dx +
                                                              (grp[m]->py + grp[j]->py) * dy +
                                                              (grp[m]->pz + grp[j]->pz) * dz);
                            double sr = amp * std::cos(ph), si = amp * std::sin(ph);
                            for (int q = 0; q < j; ++q) {
                                sr -= (Lr[m * nf + q] * Lr[j * nf + q] + Li[m * nf + q] * Li[j * nf + q]);
                                si -= (Li[m * nf + q] * Lr[j * nf + q] - Lr[m * nf + q] * Li[j * nf + q]);
                            }
                            Lr[m * nf + j] = sr / Lr[j * nf + j];
                            Li[m * nf + j] = si / Lr[j * nf + j];
                        }
                        double diag = 1.0002;
                        for (int q = 0; q < m; ++q) diag -= (Lr[m * nf + q] * Lr[m * nf + q] + Li[m * nf + q] * Li[m * nf + q]);
                        Lr[m * nf + m] = std::sqrt(std::max(1.0e-6, diag));
                    }

                    std::vector<double> cr(nf), ci(nf), yr(nf), yi(nf);
                    for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
                        const double pmag = p_grid_gev[ip];
                        double acc_as = 0.0, acc_ht = 0.0;
                        for (int a = 0; a < N_ANG; ++a) {
                            const double px = pmag * dirs[a][0], py = pmag * dirs[a][1], pz = pmag * dirs[a][2];
                            double ht = 0.0, as_v = 0.0;
                            for (int m = 0; m < nf; ++m) {
                                const double dpx = px - grp[m]->px, dpy = py - grp[m]->py, dpz = pz - grp[m]->pz;
                                const double w2 = c_norm2 * std::exp(-2.0 * L_hb2 * (dpx * dpx + dpy * dpy + dpz * dpz));
                                ht += w2;
                                const double amp = std::sqrt(w2);
                                const double ph = inv_hb * (px * grp[m]->x + py * grp[m]->y + pz * grp[m]->z);
                                cr[m] = amp * std::cos(ph);
                                ci[m] = amp * std::sin(ph);
                                double sr = cr[m], si = ci[m];
                                for (int q = 0; q < m; ++q) {
                                    sr -= (Lr[m * nf + q] * yr[q] - Li[m * nf + q] * yi[q]);
                                    si -= (Lr[m * nf + q] * yi[q] + Li[m * nf + q] * yr[q]);
                                }
                                yr[m] = sr / Lr[m * nf + m];
                                yi[m] = si / Lr[m * nf + m];
                                as_v += yr[m] * yr[m] + yi[m] * yi[m];
                            }
                            acc_ht += ht;
                            acc_as += as_v;
                        }
                        out_f_hartree[ip] += h3_over_V * (acc_ht / N_ANG);
                        out_f_antisym[ip] += h3_over_V * (acc_as / N_ANG);
                    }
                }
            }
        }
        if (n_sectors > 0) {
            for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
                out_f_hartree[ip] /= n_sectors;
                out_f_antisym[ip] /= n_sectors;
            }
        }
    }

    const std::vector<HostParticle>& halo_baryons() const { return halo_snapshot_; }

    QmdEnsembleView view() {
        return QmdEnsembleView{
            cfg_.n_events, cfg_.slot_stride,
            d_event_cnt_.data(), d_active_.data(),
            d_x_.data(), d_y_.data(), d_z_.data(),
            d_E_.data(), d_px_.data(), d_py_.data(), d_pz_.data(),
            d_mass_.data(), d_species_.data(), d_collided_.data(), d_ever_dense_.data(),
            d_vx_.data(), d_vy_.data(), d_vz_.data(),
            d_fx_.data(), d_fy_.data(), d_fz_.data(),
            d_v_nuc_.data(), d_v_coul_.data(), d_rho_tilde_.data(), d_spin_.data(), d_hcgf_grp_.data()
        };
    }
    QmdEnsembleView view() const {
        return const_cast<QmdEnsemble*>(this)->view();
    }

private:
    template <typename Fn>
    void parallel_events(Fn&& fn) {
        const int n_ev = cfg_.n_events;
        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int nw = (n_ev >= 8 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, n_ev)) : 1;
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
                const int e0 = (w * n_ev) / nw, e1 = ((w + 1) * n_ev) / nw;
                pool.emplace_back([&, e0, e1]() { for (int e = e0; e < e1; ++e) fn(e); });
            }
            for (auto& th : pool) th.join();
        } else {
            for (int e = 0; e < n_ev; ++e) fn(e);
        }
    }

    void allocate(int n_ev, int stride) {
        const std::size_t tot = static_cast<std::size_t>(n_ev * stride);
        d_event_cnt_.resize(n_ev);
        for (auto* b : {&d_active_, &d_species_, &d_collided_}) b->resize(tot);
        d_ever_dense_.resize(tot);
        d_spin_.resize(tot);
        d_hcgf_grp_.resize(tot);
        for (auto* b : {&d_x_, &d_y_, &d_z_, &d_E_, &d_px_, &d_py_, &d_pz_, &d_mass_,
                        &d_vx_, &d_vy_, &d_vz_, &d_fx_, &d_fy_, &d_fz_,
                        &d_v_nuc_, &d_v_coul_, &d_rho_tilde_,
                        &d_x0_, &d_y0_, &d_z0_, &d_px0_, &d_py0_, &d_pz0_}) {
            b->resize(tot);
        }
    }

    void upload_events(const std::vector<int>& h_cnt, const std::vector<HostParticle>& staged) {
        const std::size_t tot = staged.size();
        std::vector<int> h_act(tot, 0), h_sp(tot, PROTON), h_col(tot, 0);
        std::vector<std::uint8_t> hed(tot, 0);
        std::vector<std::int8_t> hspin(tot, 1);
        std::vector<Real> hx(tot, Real(0)), hy(tot, Real(0)), hz(tot, Real(0));
        std::vector<Real> hE(tot, Real(1)), hpx(tot, Real(0)), hpy(tot, Real(0)), hpz(tot, Real(0)), hm(tot, Real(1));

        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            int spin_bal[2] = {0, 0};
            for (int k = 0; k < h_cnt[e]; ++k) {
                const std::size_t idx = static_cast<std::size_t>(base + k);
                const HostParticle& hp = staged[idx];
                h_act[idx] = 1;
                hx[idx] = static_cast<Real>(hp.x); hy[idx] = static_cast<Real>(hp.y); hz[idx] = static_cast<Real>(hp.z);
                hE[idx] = static_cast<Real>(hp.E); hpx[idx] = static_cast<Real>(hp.px); hpy[idx] = static_cast<Real>(hp.py); hpz[idx] = static_cast<Real>(hp.pz);
                hm[idx] = static_cast<Real>(hp.mass);
                h_sp[idx] = hp.species; h_col[idx] = hp.collided;
                int sp_sgn = hp.spin;
                if (sp_sgn == 0) {
                    const int iso_slot = (hp.species == NEUTRON) ? 1 : 0;
                    sp_sgn = ((spin_bal[iso_slot]++ & 1) == 0) ? +1 : -1;
                }
                hspin[idx] = static_cast<std::int8_t>((sp_sgn >= 0) ? +1 : -1);
            }
        }
        d_event_cnt_.copy_from_host(h_cnt.data(), cfg_.n_events);
        d_active_.copy_from_host(h_act.data(), tot);
        d_ever_dense_.copy_from_host(hed.data(), tot);
        d_spin_.copy_from_host(hspin.data(), tot);
        d_hcgf_grp_.zero();
        d_x_.copy_from_host(hx.data(), tot); d_y_.copy_from_host(hy.data(), tot); d_z_.copy_from_host(hz.data(), tot);
        d_E_.copy_from_host(hE.data(), tot); d_px_.copy_from_host(hpx.data(), tot); d_py_.copy_from_host(hpy.data(), tot); d_pz_.copy_from_host(hpz.data(), tot);
        d_mass_.copy_from_host(hm.data(), tot);
        d_species_.copy_from_host(h_sp.data(), tot);
        d_collided_.copy_from_host(h_col.data(), tot);
    }

    void propagate_hamiltonian(Real dt) {
        QmdEnsembleView v = view();
        const bool use_p_vel = eos_.has_p_dep_velocity();
        const int tot = cfg_.n_events * cfg_.slot_stride;
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        const int blocks = (tot + TPB - 1) / TPB;
        if (!eos_.is_active()) {
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0), dt, gcfg_);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (!use_p_vel) {
            // Symplectic Kick-Drift-Kick Velocity-Verlet
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0.5) * dt, dt, gcfg_);
            qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0.5) * dt, Real(0), gcfg_);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // 2nd-order Midpoint Predictor-Corrector for momentum-dependent QMD
        const std::size_t bytes = static_cast<std::size_t>(tot) * sizeof(Real);
        CUDA_CHECK(cudaMemcpy(d_x0_.data(), v.x, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_y0_.data(), v.y, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_z0_.data(), v.z, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_px0_.data(), v.px, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_py0_.data(), v.py, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pz0_.data(), v.pz, bytes, cudaMemcpyDeviceToDevice));

        qmd_detail::qmd_advance_from_base_kernel<<<blocks, TPB>>>(
            v, d_x0_.data(), d_y0_.data(), d_z0_.data(), d_px0_.data(), d_py0_.data(), d_pz0_.data(), Real(0.5) * dt, gcfg_);
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        qmd_detail::qmd_advance_from_base_kernel<<<blocks, TPB>>>(
            v, d_x0_.data(), d_y0_.data(), d_z0_.data(), d_px0_.data(), d_py0_.data(), d_pz0_.data(), dt, gcfg_);
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        CUDA_CHECK(cudaGetLastError());
#else
        auto kick_drift_host = [&](Real dk, Real dd) {
            parallel_events([&](int e) {
                const int base = e * v.stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx]) continue;
                    if (dk != Real(0)) {
                        v.px[idx] += dk * v.fx[idx]; v.py[idx] += dk * v.fy[idx]; v.pz[idx] += dk * v.fz[idx];
                        const Real m = v.mass[idx];
                        v.E[idx] = std::sqrt(m * m + v.px[idx] * v.px[idx] + v.py[idx] * v.py[idx] + v.pz[idx] * v.pz[idx]);
                    }
                    if (dd != Real(0)) {
                        const Real inv_E = Real(1) / v.E[idx];
                        Real nx = v.x[idx] + dd * (v.px[idx] * inv_E);
                        Real ny = v.y[idx] + dd * (v.py[idx] * inv_E);
                        Real nz = v.z[idx] + dd * (v.pz[idx] * inv_E);
                        if (gcfg_.boundary == BoundaryMode::PeriodicBox) {
                            nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg_.xmin), static_cast<Real>(gcfg_.lx()));
                            ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg_.ymin), static_cast<Real>(gcfg_.ly()));
                            nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg_.zmin), static_cast<Real>(gcfg_.lz()));
                        }
                        v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
                    }
                }
            });
        };
        if (!eos_.is_active()) { kick_drift_host(Real(0), dt); return; }
        if (!use_p_vel) {
            kick_drift_host(Real(0.5) * dt, dt);
            refresh_potentials();
            kick_drift_host(Real(0.5) * dt, Real(0));
            return;
        }
        for (int i = 0; i < tot; ++i) {
            d_x0_.data()[i] = v.x[i]; d_y0_.data()[i] = v.y[i]; d_z0_.data()[i] = v.z[i];
            d_px0_.data()[i] = v.px[i]; d_py0_.data()[i] = v.py[i]; d_pz0_.data()[i] = v.pz[i];
        }
        auto adv_host = [&](Real hdt) {
            parallel_events([&](int e) {
                const int base = e * v.stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx]) continue;
                    Real nx = d_x0_.data()[idx] + hdt * v.vx[idx];
                    Real ny = d_y0_.data()[idx] + hdt * v.vy[idx];
                    Real nz = d_z0_.data()[idx] + hdt * v.vz[idx];
                    if (gcfg_.boundary == BoundaryMode::PeriodicBox) {
                        nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg_.xmin), static_cast<Real>(gcfg_.lx()));
                        ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg_.ymin), static_cast<Real>(gcfg_.ly()));
                        nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg_.zmin), static_cast<Real>(gcfg_.lz()));
                    }
                    const Real npx = d_px0_.data()[idx] + hdt * v.fx[idx];
                    const Real npy = d_py0_.data()[idx] + hdt * v.fy[idx];
                    const Real npz = d_pz0_.data()[idx] + hdt * v.fz[idx];
                    const Real m = v.mass[idx];
                    v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
                    v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
                    v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
                }
            });
        };
        adv_host(Real(0.5) * dt);
        refresh_potentials();
        adv_host(dt);
        refresh_potentials();
#endif
    }

    void run_collisions_and_decays(Real dt_sub, std::uint64_t step_tag) {
        if (!rxn_cfg_.enable_elastic && !rxn_cfg_.enable_inelastic_2to2 && !rxn_cfg_.enable_resonance_2to1_and_decays) return;
        QmdEnsembleView v = view();
        ReactionKernelFlags kflags{
            rxn_cfg_.enable_elastic, rxn_cfg_.enable_inelastic_2to2,
            rxn_cfg_.enable_resonance_2to1_and_decays, rxn_cfg_.enable_nuclear_clusters,
            cfg_.in_medium_cross_sections, rxn_cfg_.inel_model,
            static_cast<Real>(rxn_cfg_.inelastic_scale)
        };
#if TRANSPORT_HAS_CUDA
        qmd_detail::qmd_collisions_and_decays_kernel<256><<<cfg_.n_events, 256>>>(
            v, dt_sub, static_cast<Real>(cfg_.width_L_fm2), static_cast<Real>(cfg_.coll_L_fm2),
            gcfg_, xs_cfg_, kflags, d_norms_.data(), eos_, cfg_.in_medium_energy_conservation,
            cfg_.pauli_blocking, cfg_.antisymmetrized, static_cast<Real>(cfg_.comd_f_max),
            cfg_.seed, step_tag, d_stats_.data(), d_max_prob_.data());
        CUDA_CHECK(cudaGetLastError());
#else
        const Real inv_4Lc = static_cast<Real>(1.0 / (4.0 * cfg_.coll_L_fm2));
        const Real norm_Lc = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * cfg_.coll_L_fm2, 1.5));
        const Real r2_cut = static_cast<Real>(32.0 * cfg_.coll_L_fm2);
        const Real lx = static_cast<Real>(gcfg_.lx()), ly = static_cast<Real>(gcfg_.ly()), lz = static_cast<Real>(gcfg_.lz());
        const bool use_med_ec_host = cfg_.in_medium_energy_conservation && eos_.is_active();
        const bool use_med_xs_host = cfg_.in_medium_cross_sections && use_med_ec_host;

        parallel_events([&](int e) {
            const int base = e * v.stride;
            int w = 0;
            for (int r = 0; r < v.event_cnt[e]; ++r) {
                if (!v.active[base + r]) continue;
                if (w != r) {
                    const int src = base + r, dst = base + w;
                    v.active[dst] = 1; v.active[src] = 0;
                    v.x[dst] = v.x[src]; v.y[dst] = v.y[src]; v.z[dst] = v.z[src];
                    v.E[dst] = v.E[src]; v.px[dst] = v.px[src]; v.py[dst] = v.py[src]; v.pz[dst] = v.pz[src];
                    v.mass[dst] = v.mass[src]; v.species[dst] = v.species[src];
                    v.collided[dst] = v.collided[src]; v.ever_dense[dst] = v.ever_dense[src];
                    if (v.rho_tilde) v.rho_tilde[dst] = v.rho_tilde[src];
                    if (v.spin) v.spin[dst] = v.spin[src];
                    if (v.hcgf_grp) v.hcgf_grp[dst] = v.hcgf_grp[src];
                }
                ++w;
            }
            int n_cur = w;
            unsigned long long n_dec = 0, n_pblk = 0, n_el = 0, n_in = 0, n_fm = 0, n_tested = 0, n_ovf = 0;
            Real l_max_p = Real(0);

            if (kflags.enable_resonance_2to1_and_decays) {
                for (int k = 0; k < w && n_cur < v.stride; ++k) {
                    const int idx = base + k, res_id = v.species[idx];
                    if (!get_species_info(res_id).is_excited) continue;
                    const Real m_R = v.mass[idx], E_R = v.E[idx];
                    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
                    Real br_w[3] = {};
                    const Real br_sum = eval_1to2_decay_branch_weights(res_id, m_R, use_med_xs_host, dspec, br_w);
                    if (br_sum <= Real(0)) continue;
                    PhiloxRng drng(cfg_.seed ^ 0xDEC41ULL, step_tag, static_cast<std::uint64_t>(idx));
                    if (drng.uniform_real() >= -std::expm1(-(br_sum / static_cast<Real>(phys::HBARC)) * (m_R / E_R) * dt_sub)) continue;

                    const Real tgt = drng.uniform_real() * br_sum;
                    Real acc = Real(0); int ch = 0;
                    for (int b = 0; b < dspec.n_branches; ++b) { acc += br_w[b]; if (tgt <= acc) { ch = b; break; } }
                    const int d1 = dspec.branches[ch].d1, d2 = dspec.branches[ch].d2;
                    const Real ma = static_cast<Real>(get_species_info(d1).pole_mass_gev);
                    const Real mb = static_cast<Real>(get_species_info(d2).pole_mass_gev);
                    if (!use_med_xs_host && m_R <= ma + mb + Real(1.0e-5)) continue;

                    const Real rx = v.x[idx], ry = v.y[idx], rz = v.z[idx];
                    const FourVector p_res{E_R, v.px[idx], v.py[idx], v.pz[idx]};
                    const Real cth = Real(1) - Real(2) * drng.uniform_real();
                    const Real phi = static_cast<Real>(phys::TWO_PI) * drng.uniform_real();
                    FourVector pa{}, pb{};
                    if (use_med_ec_host) {
                        const Real omega_in = E_R + qmd_detail::eval_pair_env_potential_gev(
                            v, base, n_cur, k, -1, res_id, rx, ry, rz, p_res.x, p_res.y, p_res.z,
                            -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
                        const Real sth = std::sqrt(std::max(Real(0), Real(1) - cth * cth));
                        Real q_med = Real(0), jac_ratio = Real(1);
                        if (!qmd_detail::solve_qmd_2body_momenta(
                                v, base, n_cur, k, -1, d1, ma, rx, ry, rz, d2, mb, rx, ry, rz,
                                p_res.x, p_res.y, p_res.z, sth * std::cos(phi), sth * std::sin(phi), cth,
                                two_body_p_cm(m_R, ma, mb), omega_in, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_, pa, pb,
                                use_med_xs_host ? &q_med : nullptr, use_med_xs_host ? &jac_ratio : nullptr)) continue;
                        if (use_med_xs_host && drng.uniform_real() * br_w[ch] >=
                                eval_1to2_decay_med_weight(res_id, ch, m_R, ma, mb, q_med, jac_ratio)) continue;
                    } else {
                        decay_isotropic_1to2(p_res, m_R, ma, mb, cth, phi, pa, pb);
                    }
                    const int res_spin = (v.spin && v.spin[idx] < 0) ? -1 : +1;
                    if (cfg_.pauli_blocking) {
                        const Real fa = qmd_detail::eval_wigner_pauli_host_or_dev(
                            v, base, n_cur, k, -1, d1, rx, ry, rz, pa.x, pa.y, pa.z,
                            static_cast<Real>(cfg_.width_L_fm2), gcfg_, res_spin, eos_.lorentz_wavepackets, cfg_.antisymmetrized);
                        const Real fb = qmd_detail::eval_wigner_pauli_host_or_dev(
                            v, base, n_cur, k, -1, d2, rx, ry, rz, pb.x, pb.y, pb.z,
                            static_cast<Real>(cfg_.width_L_fm2), gcfg_, -res_spin, eos_.lorentz_wavepackets, cfg_.antisymmetrized);
                        if (drng.uniform_real() >= (Real(1) - fa) * (Real(1) - fb)) { ++n_pblk; continue; }
                    }
                    v.species[idx] = d1; v.mass[idx] = ma;
                    v.E[idx] = pa.t; v.px[idx] = pa.x; v.py[idx] = pa.y; v.pz[idx] = pa.z;
                    v.collided[idx] = 4;
                    if (v.spin) v.spin[idx] = static_cast<std::int8_t>(res_spin);
                    const int out2 = base + n_cur++;
                    v.active[out2] = 1; v.x[out2] = rx; v.y[out2] = ry; v.z[out2] = rz;
                    v.E[out2] = pb.t; v.px[out2] = pb.x; v.py[out2] = pb.y; v.pz[out2] = pb.z;
                    v.mass[out2] = mb; v.species[out2] = d2; v.collided[out2] = 4; v.ever_dense[out2] = v.ever_dense[idx];
                    if (v.rho_tilde) v.rho_tilde[out2] = (get_species_info(d2).baryon_num > 0) ? v.rho_tilde[idx] : Real(0);
                    if (v.rho_tilde && get_species_info(d1).baryon_num <= 0) v.rho_tilde[idx] = Real(0);
                    if (v.spin) v.spin[out2] = static_cast<std::int8_t>(-res_spin);
                    if (v.hcgf_grp) v.hcgf_grp[out2] = v.hcgf_grp[idx];
                    ++n_dec;
                }
            }
            v.event_cnt[e] = n_cur;

            std::vector<std::uint32_t> hits;
            std::vector<Real> hit_w;
            for (int i = 1; i < n_cur; ++i) {
                for (int j = 0; j < i; ++j) {
                    if (cfg_.pauli_blocking && v.collided[base + j] < 0 && v.collided[base + j] == v.collided[base + i]) continue;
                    const Real dx = qmd_detail::min_image_delta(v.x[base + j] - v.x[base + i], lx, gcfg_.boundary);
                    const Real dy = qmd_detail::min_image_delta(v.y[base + j] - v.y[base + i], ly, gcfg_.boundary);
                    const Real dz = qmd_detail::min_image_delta(v.z[base + j] - v.z[base + i], lz, gcfg_.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= r2_cut) continue;
                    const FourVector p1_ev{v.E[base + j], v.px[base + j], v.py[base + j], v.pz[base + j]};
                    const FourVector p2_ev{v.E[base + i], v.px[base + i], v.py[base + i], v.pz[base + i]};
                    const Real rho_ij = qmd_detail::eval_qmd_pair_cm_overlap(dx, dy, dz, p1_ev, p2_ev, inv_4Lc, norm_Lc);
                    if (rho_ij <= Real(0)) continue;
                    ++n_tested;
                    PairKinematics kin{};
                    const Real rho_ph = (use_med_xs_host && v.rho_tilde) ? (Real(0.5) * (v.rho_tilde[base + j] + v.rho_tilde[base + i])) : Real(0);
                    const Real wt = qmd_detail::compute_pair_wtot_fm2(
                        v.species[base + j], v.mass[base + j], p1_ev,
                        v.species[base + i], v.mass[base + i], p2_ev,
                        xs_cfg_, kflags, rxn_cfg_.norms, use_med_xs_host, kin, rho_ph);
                    const Real prob = wt * dt_sub * rho_ij;
                    if (prob > l_max_p) l_max_p = prob;
                    if (prob > Real(1)) ++n_ovf;
                    const std::uint32_t pk = static_cast<std::uint32_t>(j) | (static_cast<std::uint32_t>(i) << 16);
                    PhiloxRng prng(cfg_.seed, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
                    if (prng.uniform_real() < prob) { hits.push_back(pk); hit_w.push_back(wt); }
                }
            }
            if (!hits.empty()) {
                PhiloxRng srng(cfg_.seed ^ 0x511FFULL, step_tag, static_cast<std::uint64_t>(e));
                for (int k = static_cast<int>(hits.size()) - 1; k > 0; --k) {
                    const int j = static_cast<int>(srng.uniform_int(static_cast<std::uint32_t>(k + 1)));
                    std::swap(hits[k], hits[j]); std::swap(hit_w[k], hit_w[j]);
                }
                std::vector<std::uint8_t> busy(n_cur, 0);
                for (std::size_t h = 0; h < hits.size(); ++h) {
                    const int k1 = static_cast<int>(hits[h] & 0xFFFFU), k2 = static_cast<int>(hits[h] >> 16);
                    if (busy[k1] || busy[k2]) continue;
                    PhiloxRng crng(cfg_.seed ^ 0xA1B2C3ULL, step_tag, (static_cast<std::uint64_t>(e) << 32) | hits[h]);
                    const int rc = qmd_detail::commit_qmd_pair_reaction(
                        v, base, n_cur, k1, k2, hit_w[h], gcfg_, xs_cfg_, kflags, rxn_cfg_.norms,
                        eos_, static_cast<Real>(cfg_.width_L_fm2), cfg_.in_medium_energy_conservation,
                        cfg_.pauli_blocking, cfg_.antisymmetrized, crng, &n_pblk);
                    if (rc > 0) {
                        busy[k1] = busy[k2] = 1;
                        if (rc == 1) ++n_el; else if (rc == 2) ++n_in; else if (rc == 3) ++n_fm;
                    }
                }
            }
            portable_atomic_add_ull(&d_stats_.data()[0], n_tested);
            portable_atomic_add_ull(&d_stats_.data()[1], n_el);
            portable_atomic_add_ull(&d_stats_.data()[2], n_in);
            portable_atomic_add_ull(&d_stats_.data()[3], n_fm);
            portable_atomic_add_ull(&d_stats_.data()[4], n_dec);
            portable_atomic_add_ull(&d_stats_.data()[5], n_ovf);
            portable_atomic_add_ull(&d_stats_.data()[6], n_pblk);
            if (l_max_p > Real(0)) portable_atomic_max_double(d_max_prob_.data(), static_cast<double>(l_max_p));
        });
#endif
    }

    QmdConfig cfg_{};
    QmdEosParams eos_{};
    CrossSectionConfig xs_cfg_{};
    ReactionConfig rxn_cfg_{};
    GridConfig gcfg_{};
    std::uint64_t step_counter_ = 0;

    DeviceBuffer<int> d_event_cnt_, d_active_, d_species_, d_collided_;
    DeviceBuffer<std::uint8_t> d_ever_dense_;
    DeviceBuffer<std::int8_t> d_spin_, d_hcgf_grp_;
    DeviceBuffer<Real> d_x_, d_y_, d_z_, d_E_, d_px_, d_py_, d_pz_, d_mass_;
    DeviceBuffer<Real> d_vx_, d_vy_, d_vz_, d_fx_, d_fy_, d_fz_, d_v_nuc_, d_v_coul_, d_rho_tilde_;
    DeviceBuffer<Real> d_x0_, d_y0_, d_z0_, d_px0_, d_py0_, d_pz0_;
    DeviceBuffer<SpectralNormTable> d_norms_;
    DeviceBuffer<unsigned long long> d_stats_;
    DeviceBuffer<double> d_max_prob_;

    HcgfGridSnapshot snap_;
    bool subgroups_latched_ = false;
    bool has_halo_snapshot_ = false;
    double halo_q_target_ = 0.0, halo_n_target_ = 0.0;
    std::vector<HostParticle> halo_snapshot_, pion_halo_snapshot_;
    ConservationQuantities init_cons_{};
#if TRANSPORT_HAS_CUDA
    DeviceBuffer<float> d_cg_raw_, d_cg_tmp_, d_cg_out_;
#endif
};

}  // namespace transport
