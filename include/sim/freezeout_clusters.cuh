// =================================================================================================
// freezeout_clusters.cuh — Quantum 58-Species Cluster-HRG EoS Solver & Thermal Decay Engine
//
// Physics Overview:
//   - Solves local grand-canonical equilibrium (T, mu_B, mu_Q) from (n_B, Y_p, e_th) across 54
//     nuclear species (p, n, d, t, 3He, 4He, A=5..9 ground + excited resonances up to 9B; Deltas
//     excluded on the freeze-out surface) with exact quantum Fermi-Dirac / Bose-Einstein 10-point
//     Gauss-Laguerre quadrature and Pauli-Ropke-Mott medium binding-energy shifts Delta B_c(n_B, T).
//   - Prevents unphysical Bose-Einstein alpha condensation when forbid_alpha_condensation = true
//     and enforces a floor temperature T >= min_T_mev in ultra-cold spectator cells.
//   - Solves chemical-nonequilibrium pion fugacities (mu_pi, mu_{Q,pi}) from conserved quasi-pion
//     fluxes (n_{pi+Delta}, q_{pi+Delta}) and performs sequential multi-stage strong/EM cluster
//     resonance decays down to asymptotic FOPI/HADES observables.
// =================================================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/species.cuh"
#include "sim/grid.cuh"
#include "sim/hcgf_io.cuh"
#include "sim/init_conditions.cuh"
#include "sim/particles.cuh"

namespace transport {

enum class ClusterMode : int {
    Microscopic = 0,
    None = 1,
    FreezeoutThermal = 2
};

enum class BackflowMode : int {
    RemeltInDense = 0,
    OutwardOnly = 1,
    GhostFreeStream = 2
};

enum class FreezeoutSampling : int {
    MicrocanonicalParcel = 0,
    GrandCanonical = 1
};

enum class CooperFryeMode : int {
    SignedSampling = 0,          // Unbiased signed Cooper-Frye sampling retaining p^mu dSigma_mu < 0 with negative weights
    DirectIntegration = 1,       // Deterministic phase-space quadrature across 4D Cornelius hypersurface (signed p^mu dSigma_mu)
    PositiveClamped = 2,         // Legacy (p^mu dSigma_mu)_+ positive-only rejection
    DirectOutwardIntegration = 3 // Deterministic outward-only (p^mu dSigma_mu > 0) quadrature normalized to net Gauss (B_surf, Q_surf)
};

struct FreezeoutEosParams {
    bool enabled = false;
    double rho0_fm3 = 0.16;
    double A_sk_gev = 0.0;
    double B_sk_gev = 0.0;
    double sigma_exp = 1.26;
    double C_sk_gev = 0.0;
    double D_sk_gev = 0.0;
    double S_pot_gev = 0.0185;
    double gamma_sym = 1.0;
    bool extended_sym = false;
    double a1_sym = 1.0;
    double a32_sym = 0.0;
    double a2_sym = 0.0;
    double C_md_gev = 0.0;
    double C_md_iso_gev = 0.0;
    double Lambda_md_gev = 0.560;
    double md_sat_kappa = 0.0;
    double md_lam_beta = 0.0;
};

inline FreezeoutEosParams make_freezeout_eos_from_mf(const MeanFieldConfig& m) {
    FreezeoutEosParams f{};
    f.enabled = m.enabled;
    f.rho0_fm3 = m.rho0_fm3;
    f.A_sk_gev = m.A_sk_gev; f.B_sk_gev = m.B_sk_gev; f.sigma_exp = m.sigma_exp;
    f.C_sk_gev = m.C_sk_gev; f.D_sk_gev = m.D_sk_gev;
    f.S_pot_gev = m.S_pot_gev; f.gamma_sym = m.gamma_sym;
    f.extended_sym = m.extended_sym;
    f.a1_sym = m.a1_sym; f.a32_sym = m.a32_sym; f.a2_sym = m.a2_sym;
    f.C_md_gev = m.C_md_gev; f.C_md_iso_gev = m.C_md_iso_gev; f.Lambda_md_gev = m.Lambda_md_gev;
    f.md_sat_kappa = m.md_sat_kappa; f.md_lam_beta = m.md_lam_beta;
    return f;
}

struct FreezeoutConfig {
    ClusterMode mode = ClusterMode::Microscopic;
    BackflowMode backflow = BackflowMode::GhostFreeStream;
    FreezeoutSampling sampling = FreezeoutSampling::MicrocanonicalParcel;
    CooperFryeMode cf_mode = CooperFryeMode::SignedSampling;
    int oversample_factor = 1;
    double n_fr_fm3 = 0.040;
    double melt_factor = 1.15;
    double min_time_fm = 0.0;
    double peak_track_time_fm = 0.0;
    bool require_peak_crossing = true;
    bool quantum_statistics = true;
    int max_cluster_A = 6;
    bool include_excited_clusters = true;
    bool local_anisotropy = true;
    bool include_freezeout_potential = true; // Active EoS U_s(rho_fr, delta, p*) + exact per-element (B, Q, E) conservation
    double min_T_mev = 3.0;                  // Minimal freeze-out temperature floor [MeV]
    bool forbid_alpha_condensation = true;   // Forbid composite boson BEC condensation (non-condensing statistics)
    bool freezeout_pions_mu_pi = false;      // Solve non-equilibrium pion chemical potential mu_pi from J_{pi+Delta}^mu on 4D CF surface
    std::string cells_csv_path;
    std::string surface_bin_path;            // Binary 4D Cooper-Frye hypersurface output (.cfsf, 96B header + 128B/element)
};

struct FreezeoutCellRecord {
    int step = 0, cell_id = 0;
    double t_fm = 0.0, x_fm = 0.0, y_fm = 0.0, z_fm = 0.0;
    double nB_eckart_fm3 = 0.0, e_rest_mev_per_b = 0.0;
    double T_mev = 0.0, muB_mev = 0.0, muQ_mev = 0.0;
    double ux = 0.0, uy = 0.0, uz = 0.0;
    double aniso_stretch = 1.0, shear_xy = 0.0;
    int baryons_converted = 0, clusters_formed = 0, back_emitted = 0;
};

namespace fo_detail {

template <typename T>
HD_INLINE int open_grid_cell(T x, T y, T z, const GridConfig& g) {
    const int ix = static_cast<int>(std::floor((x - static_cast<T>(g.xmin)) * static_cast<T>(g.nx) / static_cast<T>(g.xmax - g.xmin)));
    const int iy = static_cast<int>(std::floor((y - static_cast<T>(g.ymin)) * static_cast<T>(g.ny) / static_cast<T>(g.ymax - g.ymin)));
    const int iz = static_cast<int>(std::floor((z - static_cast<T>(g.zmin)) * static_cast<T>(g.nz) / static_cast<T>(g.zmax - g.zmin)));
    if (ix < 0 || ix >= g.nx || iy < 0 || iy >= g.ny || iz < 0 || iz >= g.nz) return -1;
    return ix + g.nx * (iy + g.ny * iz);
}

HD_INLINE double fo_dclamp(double v, double lo, double hi) { return (v < lo) ? lo : ((v > hi) ? hi : v); }
HD_INLINE double fo_dmax(double a, double b) { return (a > b) ? a : b; }
HD_INLINE double fo_dmin(double a, double b) { return (a < b) ? a : b; }

// Single-nucleon freeze-out mean-field potential U_N(u, delta, t3, p_N^2, T) [GeV], MD dispersion shift
// dU_md(p_N^2) = U_md(p_N^2) - U_md(0) [GeV], and momentum derivative dU_md/d(p_N^2) [GeV^-1] (t3 = (N-Z)/A in [-1,+1]).
HD_INLINE void eval_freezeout_nucleon_potential(const FreezeoutEosParams& eos,
                                                double nB_fm3, double Yp, double t3_per_A,
                                                double pN2_gev2, double T_gev,
                                                double& out_U_tot_gev,
                                                double& out_dU_md_gev,
                                                double& out_dU_dpN2) {
    out_U_tot_gev = out_dU_md_gev = out_dU_dpN2 = 0.0;
    if (!eos.enabled || nB_fm3 <= 1.0e-12 || eos.rho0_fm3 <= 1.0e-12) return;
    const double u = nB_fm3 / eos.rho0_fm3;
    const double delta = 1.0 - 2.0 * Yp;
    const double u_sk = eos.A_sk_gev * u + eos.B_sk_gev * std::pow(u, eos.sigma_exp) +
                        eos.C_sk_gev * (u * u) + eos.D_sk_gev * (u * u * u);
    double phi_s = 1.0, dphi_du = 0.0;
    constexpr double eps2 = 2.5e-5;
    if (eos.extended_sym) {
        phi_s = eos.a1_sym + eos.a32_sym * std::pow(u * u + eps2, 0.25) + eos.a2_sym * u;
        dphi_du = 0.5 * eos.a32_sym * u * std::pow(u * u + eps2, -0.75) + eos.a2_sym;
    } else if (std::fabs(eos.gamma_sym - 1.0) > 1.0e-9) {
        phi_s = std::pow(u * u + eps2, 0.5 * (eos.gamma_sym - 1.0));
        dphi_du = (eos.gamma_sym - 1.0) * u * std::pow(u * u + eps2, 0.5 * (eos.gamma_sym - 3.0));
    }
    const double u_sym = eos.S_pot_gev * (u * u) * dphi_du * (delta * delta) +
                         2.0 * t3_per_A * eos.S_pot_gev * u * phi_s * delta;
    double u_md = 0.0, u_md0 = 0.0;
    if (eos.Lambda_md_gev > 1.0e-6 && (std::fabs(eos.C_md_gev) > 1.0e-12 || std::fabs(eos.C_md_iso_gev) > 1.0e-12)) {
        const double kap = eos.md_sat_kappa, bet = eos.md_lam_beta;
        const double den_k = 1.0 + kap * u;
        const double psi_u = (1.0 + kap) / den_k;
        const double dpsi_du = -(kap * psi_u) / den_k;
        const double r2_l = u * u + 1.0e-3;
        const double r16 = std::cbrt(std::sqrt(r2_l));
        const double chi_raw = 1.0 + bet * (r16 - 1.00016659727);
        const double chi_l = (chi_raw > 0.25) ? chi_raw : 0.25;
        const double dchi_du = (chi_raw > 0.25) ? (bet * (u * r16 / (3.0 * r2_l))) : 0.0;
        const double inv_lam2 = 1.0 / (eos.Lambda_md_gev * eos.Lambda_md_gev * chi_l * chi_l);
        const double dinv_lam2_du = -2.0 * inv_lam2 * (dchi_du / chi_l);
        const double c_base = (eos.C_md_gev + t3_per_A * delta * eos.C_md_iso_gev);
        const double c_eff = c_base * u * psi_u;
        const double q2_th = 3.0 * phys::MASS_NUCLEON_AVG * fo_dmax(0.0, T_gev);
        const double D0 = 1.0 + q2_th * inv_lam2;
        const double D  = D0 + fo_dmax(0.0, pN2_gev2) * inv_lam2;
        const double u_rearr = 0.5 * (eos.C_md_gev + eos.C_md_iso_gev * (delta * delta)) * (u * u) *
                               (dpsi_du / D0 - psi_u * q2_th * dinv_lam2_du / (D0 * D0));
        u_md0 = c_eff / D0 + u_rearr;
        u_md  = c_eff / D  + u_rearr;
        out_dU_dpN2 = -(c_eff * inv_lam2) / (D * D);
    }
    out_U_tot_gev = u_sk + u_sym + u_md;
    out_dU_md_gev = u_md - u_md0;
}

// Coarse-grained local interaction energy per baryon v_mf [GeV] and interaction pressure P_int* [GeV/fm^3]
// matching finalize_qmd_hcgf_kernel for exact PdV spatial flux work subtraction in T_tot^{0 mu} dSigma_mu.
HD_INLINE void eval_freezeout_int_pressure(const FreezeoutEosParams& eos, double nB_fm3, double Yp,
                                           double e_kin_hint_gev, double& out_v_mf_gev, double& out_P_int_gev_fm3) {
    out_v_mf_gev = out_P_int_gev_fm3 = 0.0;
    if (!eos.enabled || nB_fm3 <= 1.0e-12 || eos.rho0_fm3 <= 1.0e-12) return;
    const double rho0 = eos.rho0_fm3, u = nB_fm3 / rho0, sig = eos.sigma_exp, delta = 1.0 - 2.0 * Yp;
    const double e_sk = 0.5 * eos.A_sk_gev * u + (eos.B_sk_gev / (sig + 1.0)) * std::pow(u, sig) +
                        (eos.C_sk_gev / 3.0) * (u * u) + 0.25 * eos.D_sk_gev * (u * u * u);
    const double p_sk_corr = (((sig - 1.0) / (sig + 1.0)) * eos.B_sk_gev * std::pow(u, sig + 1.0) +
                              (eos.C_sk_gev / 3.0) * (u * u * u) + 0.5 * eos.D_sk_gev * (u * u * u * u)) * rho0;
    double phi_s = 1.0, dphi_du = 0.0;
    constexpr double eps2 = 2.5e-5;
    if (eos.extended_sym) {
        phi_s = eos.a1_sym + eos.a32_sym * std::pow(u * u + eps2, 0.25) + eos.a2_sym * u;
        dphi_du = 0.5 * eos.a32_sym * u * std::pow(u * u + eps2, -0.75) + eos.a2_sym;
    } else if (std::fabs(eos.gamma_sym - 1.0) > 1.0e-9) {
        phi_s = std::pow(u * u + eps2, 0.5 * (eos.gamma_sym - 1.0));
        dphi_du = (eos.gamma_sym - 1.0) * u * std::pow(u * u + eps2, 0.5 * (eos.gamma_sym - 3.0));
    }
    const double p_sym_corr = eos.S_pot_gev * rho0 * (u * u * u) * dphi_du * (delta * delta);
    const double kap = eos.md_sat_kappa, bet = eos.md_lam_beta;
    const double den_k = 1.0 + kap * u;
    const double psi_u = (1.0 + kap) / den_k;
    const double dpsi_du = -(kap * psi_u) / den_k;
    const double r2_l = u * u + 1.0e-3;
    const double r16 = std::cbrt(std::sqrt(r2_l));
    const double chi_raw = 1.0 + bet * (r16 - 1.00016659727);
    const double chi_l = (chi_raw > 0.25) ? chi_raw : 0.25;
    const double dchi_du = (chi_raw > 0.25) ? (bet * (u * r16 / (3.0 * r2_l))) : 0.0;
    const double inv_lam2 = (eos.Lambda_md_gev > 1.0e-6) ? (1.0 / (eos.Lambda_md_gev * eos.Lambda_md_gev * chi_l * chi_l)) : 0.0;
    const double dinv_lam2_du = -2.0 * inv_lam2 * (dchi_du / chi_l);
    const double q2_mf = 4.0 * phys::MASS_NUCLEON_AVG * fo_dmax(0.0, e_kin_hint_gev);
    const double D_mf = 1.0 + q2_mf * inv_lam2;
    const double c_mf = 0.5 * (eos.C_md_gev + eos.C_md_iso_gev * (delta * delta));
    const double e_md = (c_mf * u * psi_u) / D_mf;
    const double p_md_corr = rho0 * (u * u * u) * c_mf * (dpsi_du / D_mf - psi_u * q2_mf * dinv_lam2_du / (D_mf * D_mf));
    out_v_mf_gev = e_sk + eos.S_pot_gev * u * phi_s * (delta * delta) + e_md;
    out_P_int_gev_fm3 = nB_fm3 * out_v_mf_gev + p_sk_corr + p_sym_corr + p_md_corr;
}

HD_INLINE void nucleon_fermi_dirac_moments(double m, int g, double T_gev, double u_chem,
                                           double& n_fm3, double& dn_du, double& e_kin_gev_fm3) {
    using namespace phys;
    constexpr int N_Q = 28;
    const double s_max = std::sqrt(fo_dmax(18.0, u_chem + 16.0));
    const double ds = s_max / N_Q;
    const double pref = (static_cast<double>(g) * T_gev) / (2.0 * PI * PI * HBARC * HBARC * HBARC);
    n_fm3 = dn_du = e_kin_gev_fm3 = 0.0;
    for (int j = 0; j < N_Q; ++j) {
        const double s = (j + 0.5) * ds, u = s * s, K = T_gev * u;
        const double p = std::sqrt(K * (K + 2.0 * m));
        const double f = 1.0 / (std::exp(fo_dclamp(u - u_chem, -80.0, 80.0)) + 1.0);
        const double w = pref * (2.0 * s * ds) * p * (m + K);
        n_fm3 += w * f;
        dn_du += w * f * (1.0 - f);
        e_kin_gev_fm3 += w * f * K;
    }
}

HD_INLINE void species_thermal_base(int sp_id, double T_gev, double& phi0_fm3, double& k_mean_gev, double& bind_shift_gev) {
    using namespace phys;
    const SpeciesInfo sp = get_species_info(sp_id);
    const double m = sp.pole_mass_gev;
    bind_shift_gev = m - (sp.charge * MASS_PROTON + (sp.baryon_num - sp.charge) * MASS_NEUTRON);
    constexpr int N_Q = 40;
    constexpr double S_MAX = 6.2, ds = S_MAX / N_Q;
    double i_n = 0.0, i_k = 0.0;
    for (int j = 0; j < N_Q; ++j) {
        const double s = (j + 0.5) * ds, u = s * s, K = T_gev * u;
        const double w = (2.0 * s) * std::sqrt(K * (K + 2.0 * m)) * (m + K) * std::exp(-u) * ds;
        i_n += w; i_k += w * K;
    }
    phi0_fm3 = (static_cast<double>(sp.degeneracy) / (2.0 * PI * PI * HBARC * HBARC * HBARC)) * T_gev * i_n;
    k_mean_gev = (i_n > 0.0) ? (i_k / i_n) : (1.5 * T_gev);
}

inline double& alpha_bshift_gev_ref() {
    static double shift_gev = 0.0;
    return shift_gev;
}

struct ThermalBaseLut {
    static constexpr int N_T = 1024;
    static constexpr double T_MIN = 0.0014, T_MAX = 0.1660;
    double phi0[NUM_SPECIES][N_T] = {};
    double kmean[NUM_SPECIES][N_T] = {};
    double bshift[NUM_SPECIES] = {};

    ThermalBaseLut() {
        const double dT = (T_MAX - T_MIN) / (N_T - 1);
        const double a_shift = alpha_bshift_gev_ref();
        for (int id = 0; id < NUM_SPECIES; ++id) {
            const SpeciesInfo sp = get_species_info(id);
            if (is_delta(id) || (!is_pion(id) && sp.baryon_num <= 0)) continue;
            for (int k = 0; k < N_T; ++k) {
                species_thermal_base(id, T_MIN + k * dT, phi0[id][k], kmean[id][k], bshift[id]);
            }
            if (a_shift != 0.0 && sp.baryon_num >= 4) {
                bshift[id] += a_shift;
            }
        }
    }

    HD_INLINE void eval(int id, double T_gev, double& out_phi0, double& out_kmean, double& out_bshift) const {
        if (T_gev <= T_MIN || T_gev >= T_MAX) {
            species_thermal_base(id, T_gev, out_phi0, out_kmean, out_bshift);
            out_bshift = bshift[id];
            return;
        }
        out_bshift = bshift[id];
        const double x = (T_gev - T_MIN) * ((N_T - 1) / (T_MAX - T_MIN));
        int idx = static_cast<int>(x);
        if (idx < 0) idx = 0;
        if (idx > N_T - 2) idx = N_T - 2;
        const double f = x - idx;
        out_phi0  = phi0[id][idx]  + f * (phi0[id][idx + 1]  - phi0[id][idx]);
        out_kmean = kmean[id][idx] + f * (kmean[id][idx + 1] - kmean[id][idx]);
    }
};

inline const ThermalBaseLut& get_thermal_base_lut() {
    static const ThermalBaseLut lut{};
    return lut;
}

HD_INLINE void eval_hrg_species_moments(int id, double T_gev, double inv_T, double phi0_id, double kmean_id, double b_val,
                                        double u_p, double u_n, bool quantum_stats, int n_qterms,
                                        bool bec_pole, bool forbid_alpha_cond,
                                        double& na, double& dna_deta, double& e_tot_a) {
    static constexpr double INV_Q15[7] = {0.0, 1.0, 0.35355339059327379, 0.19245008972987526, 0.125, 0.089442719099991588, 0.068041381743977170};
    static constexpr double INV_Q05[7] = {0.0, 1.0, 0.70710678118654752, 0.57735026918962576, 0.5, 0.44721359549995794, 0.40824829046386302};
    static constexpr double INV_Q25[7] = {0.0, 1.0, 0.17677669529663689, 0.064150029909958421, 0.03125, 0.017888543819998318, 0.011340230290662862};
    const SpeciesInfo sp = get_species_info(id);
    const double Z = sp.charge, N = sp.baryon_num - sp.charge;
    const bool is_boson = (sp.baryon_num % 2 == 0);
    const double eta_raw = Z * u_p + N * u_n - b_val * inv_T;
    if (quantum_stats && !is_boson && (id == PROTON || id == NEUTRON || (bec_pole && eta_raw > -0.25))) {
        double e_kin = 0.0;
        nucleon_fermi_dirac_moments(sp.pole_mass_gev, sp.degeneracy, T_gev, eta_raw, na, dna_deta, e_kin);
        e_tot_a = na * b_val + e_kin;
        return;
    }
    const double max_eta = is_boson ? (bec_pole ? -1.0e-6 : (forbid_alpha_cond ? 50.0 : -0.012)) : 60.0;
    const double eta = fo_dclamp(eta_raw, -200.0, max_eta);
    const double z1 = std::exp(eta);
    if (n_qterms == 1 || z1 < 1.0e-5 || (forbid_alpha_cond && is_boson)) {
        na = dna_deta = phi0_id * z1;
        e_tot_a = na * (b_val + kmean_id);
        return;
    }
    double s_n = 0.0, s_dn = 0.0, s_k = 0.0, zq = z1;
    for (int q = 1; q <= n_qterms; ++q) {
        const double ez = ((!is_boson && (q % 2 == 0)) ? -1.0 : 1.0) * zq;
        s_n += ez * INV_Q15[q]; s_dn += ez * INV_Q05[q]; s_k += ez * INV_Q25[q];
        zq *= z1;
    }
    double n0_bec = 0.0, dn0_bec = 0.0;
    if (bec_pole && quantum_stats && is_boson && eta > -1.0) {
        const double denom = std::expm1(-eta);
        n0_bec = (sp.degeneracy * 2.0e-5) / denom;
        dn0_bec = n0_bec * std::exp(-eta) / denom;
    }
    na = fo_dmax(0.0, phi0_id * s_n + n0_bec);
    dna_deta = fo_dmax(0.0, phi0_id * s_dn + dn0_bec);
    e_tot_a = na * b_val + phi0_id * kmean_id * s_k;
}

HD_INLINE double solve_hrg_fugacities_lut(const ThermalBaseLut& lut,
                                          double T_gev, double nB_fm3, double Yp, bool inc_exc, int max_A,
                                          double n_out[NUM_SPECIES], double& out_up, double& out_un,
                                          bool quantum_stats = true, bool warm_start = false, bool bec_pole = false,
                                          bool forbid_alpha_cond = false) {
    if (forbid_alpha_cond) bec_pole = false;
    const double np_tgt = fo_dmax(1.0e-9, Yp * nB_fm3);
    const double nn_tgt = fo_dmax(1.0e-9, (1.0 - Yp) * nB_fm3);

    double phi0[NUM_SPECIES] = {}, kmean[NUM_SPECIES] = {}, bshift[NUM_SPECIES] = {};
    int active_ids[NUM_SPECIES], n_act_sp = 0;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (is_pion(id) || is_delta(id) || sp.baryon_num <= 0 || sp.baryon_num > max_A) continue;
        if (sp.is_excited && !inc_exc) continue;
        lut.eval(id, T_gev, phi0[id], kmean[id], bshift[id]);
        if (phi0[id] > 0.0) active_ids[n_act_sp++] = id;
    }

    double up = warm_start ? fo_dclamp(out_up, -150.0, 50.0) : std::log(np_tgt / fo_dmax(phi0[PROTON], 1.0e-30));
    double un = warm_start ? fo_dclamp(out_un, -150.0, 50.0) : std::log(nn_tgt / fo_dmax(phi0[NEUTRON], 1.0e-30));
    const int n_qterms = quantum_stats ? 6 : 1;
    const double inv_T = 1.0 / T_gev;

    if (bec_pole && quantum_stats && !warm_start) {
        for (int k = 0; k < n_act_sp; ++k) {
            const int id = active_ids[k];
            const SpeciesInfo sp = get_species_info(id);
            if (sp.baryon_num < 2 || (sp.baryon_num % 2 != 0)) continue;
            const double Z = sp.charge, N = sp.baryon_num - sp.charge;
            const double excess = (Z * up + N * un - bshift[id] * inv_T) - (-0.08);
            if (excess > 0.0) {
                const double shift = excess / sp.baryon_num;
                up -= shift; un -= shift;
            }
        }
    }

    const int max_it = bec_pole ? 40 : 20;
    const double step_cap = bec_pole ? 2.5 : 1.8;
    for (int it = 0; it < max_it; ++it) {
        double fp = -np_tgt, fn = -nn_tgt, jpp = 1.0e-30, jpn = 0.0, jnn = 1.0e-30;
        for (int k = 0; k < n_act_sp; ++k) {
            const int id = active_ids[k];
            const SpeciesInfo sp = get_species_info(id);
            const double Z = sp.charge, N = sp.baryon_num - sp.charge;
            double na = 0.0, dnd = 0.0, ea = 0.0;
            eval_hrg_species_moments(id, T_gev, inv_T, phi0[id], kmean[id], bshift[id],
                                     up, un, quantum_stats, n_qterms, bec_pole, forbid_alpha_cond, na, dnd, ea);
            fp += Z * na; fn += N * na;
            jpp += Z * Z * dnd; jpn += Z * N * dnd; jnn += N * N * dnd;
        }
        if (std::fabs(fp) + std::fabs(fn) < 1.0e-11 * nB_fm3) break;
        const double det = jpp * jnn - jpn * jpn;
        if (det <= 1.0e-60) break;
        double dup = fo_dclamp(( jnn * fp - jpn * fn) / det, -step_cap, step_cap);
        double dun = fo_dclamp((-jpn * fp + jpp * fn) / det, -step_cap, step_cap);
        if (bec_pole && quantum_stats) {
            double alpha = 1.0;
            for (int k = 0; k < n_act_sp; ++k) {
                const int id = active_ids[k];
                const SpeciesInfo sp = get_species_info(id);
                if (sp.baryon_num < 2 || (sp.baryon_num % 2 != 0)) continue;
                const double Z = sp.charge, N = sp.baryon_num - sp.charge;
                const double eta_cur = Z * up + N * un - bshift[id] * inv_T;
                const double d_eta = -(Z * dup + N * dun);
                if (d_eta > 0.0 && eta_cur + alpha * d_eta >= -2.0e-6) {
                    alpha = fo_dmin(alpha, 0.85 * fo_dmax(0.0, (-2.0e-6 - eta_cur) / d_eta));
                }
            }
            dup *= alpha; dun *= alpha;
        }
        up -= dup; un -= dun;
    }
    out_up = up; out_un = un;
    for (int id = 0; id < NUM_SPECIES; ++id) n_out[id] = 0.0;
    double e_sum = 0.0;
    for (int k = 0; k < n_act_sp; ++k) {
        const int id = active_ids[k];
        double dnd = 0.0, ea = 0.0;
        eval_hrg_species_moments(id, T_gev, inv_T, phi0[id], kmean[id], bshift[id],
                                 up, un, quantum_stats, n_qterms, bec_pole, forbid_alpha_cond, n_out[id], dnd, ea);
        e_sum += ea;
    }
    return e_sum / fo_dmax(nB_fm3, 1.0e-12);
}

inline double solve_hrg_fugacities(double T_gev, double nB_fm3, double Yp, bool inc_exc, int max_A,
                                   double n_out[NUM_SPECIES], double& out_up, double& out_un,
                                   bool quantum_stats = true, bool warm_start = false, bool bec_pole = false,
                                   bool forbid_alpha_cond = false) {
    return solve_hrg_fugacities_lut(get_thermal_base_lut(), T_gev, nB_fm3, Yp, inc_exc, max_A,
                                    n_out, out_up, out_un, quantum_stats, warm_start, bec_pole, forbid_alpha_cond);
}

HD_INLINE void invert_local_cluster_eos_lut(const ThermalBaseLut& lut,
                                            double nB_fm3, double Yp, double e_th_gev, bool inc_exc, int max_A,
                                            double& T_gev, double& muB_gev, double& muQ_gev,
                                            double n_eq[NUM_SPECIES], bool quantum_stats = true, bool bec_pole = false,
                                            double min_T_gev = 0.0015, bool forbid_alpha_cond = false) {
    if (forbid_alpha_cond) bec_pole = false;
    double T_lo = fo_dclamp(min_T_gev, 0.0015, 0.150), T_hi = 0.165, up = 0.0, un = 0.0;
    double f_lo = solve_hrg_fugacities_lut(lut, T_lo, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats, false, bec_pole, forbid_alpha_cond) - e_th_gev;
    if (f_lo >= 0.0) {
        T_gev = T_lo;
    } else {
        double up_hi = up, un_hi = un;
        double f_hi = solve_hrg_fugacities_lut(lut, T_hi, nB_fm3, Yp, inc_exc, max_A, n_eq, up_hi, un_hi, quantum_stats, false, bec_pole, forbid_alpha_cond) - e_th_gev;
        if (f_hi <= 0.0) {
            T_gev = T_hi; up = up_hi; un = un_hi;
        } else {
            double T_cur = fo_dclamp(0.67 * fo_dmax(0.003, e_th_gev + 0.012), T_lo + 1.0e-4, T_hi - 1.0e-4);
            int prev_side = 0;
            for (int b = 0; b < 24 && (T_hi - T_lo >= 5.0e-7); ++b) {
                const double f_cur = solve_hrg_fugacities_lut(lut, T_cur, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats, false, bec_pole, forbid_alpha_cond) - e_th_gev;
                if (std::fabs(f_cur) < 5.0e-8) { T_lo = T_hi = T_cur; break; }
                if (f_cur < 0.0) {
                    T_lo = T_cur; f_lo = f_cur;
                    if (prev_side == -1) f_hi *= 0.5;
                    prev_side = -1;
                } else {
                    T_hi = T_cur; f_hi = f_cur;
                    if (prev_side == +1) f_lo *= 0.5;
                    prev_side = +1;
                }
                if (b % 4 == 3) {
                    T_cur = 0.5 * (T_lo + T_hi);
                } else {
                    const double pad = 0.05 * (T_hi - T_lo), denom = f_hi - f_lo;
                    const double T_sec = (std::fabs(denom) > 1.0e-18) ? (T_lo - f_lo * (T_hi - T_lo) / denom) : (0.5 * (T_lo + T_hi));
                    T_cur = (T_sec > T_lo + pad && T_sec < T_hi - pad) ? T_sec : (0.5 * (T_lo + T_hi));
                }
            }
            T_gev = 0.5 * (T_lo + T_hi);
            solve_hrg_fugacities_lut(lut, T_gev, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats, false, bec_pole, forbid_alpha_cond);
        }
    }
    muB_gev = phys::MASS_NEUTRON + T_gev * un;
    muQ_gev = (phys::MASS_PROTON + T_gev * up) - muB_gev;
}

inline void invert_local_cluster_eos(double nB_fm3, double Yp, double e_th_gev, bool inc_exc, int max_A,
                                     double& T_gev, double& muB_gev, double& muQ_gev,
                                     double n_eq[NUM_SPECIES], bool quantum_stats = true, bool bec_pole = false,
                                     double min_T_gev = 0.0015, bool forbid_alpha_cond = false) {
    invert_local_cluster_eos_lut(get_thermal_base_lut(), nB_fm3, Yp, e_th_gev, inc_exc, max_A,
                                 T_gev, muB_gev, muQ_gev, n_eq, quantum_stats, bec_pole, min_T_gev, forbid_alpha_cond);
}

// Solve non-equilibrium pion chemical potential mu_pi and isovector pion potential mu_{Q,pi} from local
// quasi-pion number density n_{qpi} = n_{pi+Delta}^* and quasi-pion charge density n_{Q,qpi}^* at freeze-out T_gev.
inline void solve_pion_chemical_potentials(double T_gev, double n_qpi_fm3, double n_qpi_charge_fm3,
                                           bool quantum_stats,
                                           double& out_mu_pi_gev, double& out_mu_qpi_gev,
                                           double& out_n_pim, double& out_n_pi0, double& out_n_pip) {
    out_mu_pi_gev = out_mu_qpi_gev = 0.0;
    out_n_pim = out_n_pi0 = out_n_pip = 0.0;
    if (n_qpi_fm3 <= 1.0e-12 || T_gev <= 1.0e-4) return;

    const ThermalBaseLut& lut = get_thermal_base_lut();
    const int n_q = quantum_stats ? 6 : 1;
    const int ids[3] = {PION_MINUS, PION_ZERO, PION_PLUS};
    const double chg[3] = {-1.0, 0.0, +1.0};
    double m_pi[3], phi_q[3][7] = {};
    for (int c = 0; c < 3; ++c) {
        m_pi[c] = get_species_info(ids[c]).pole_mass_gev;
        for (int q = 1; q <= n_q; ++q) {
            double km_d = 0.0, bs_d = 0.0;
            lut.eval(ids[c], T_gev / static_cast<double>(q), phi_q[c][q], km_d, bs_d);
        }
    }

    auto eval_bose_pi = [&](int c, double u_pi, double u_q, double& n_val, double& dn_deta) {
        const double eta = u_pi + chg[c] * u_q - (m_pi[c] / T_gev);
        constexpr double ETA_CAP = -0.020;
        const double e_eval = std::clamp(std::min(eta, ETA_CAP), -180.0, ETA_CAP);
        double s_n = 0.0, s_dn = 0.0;
        for (int q = 1; q <= n_q; ++q) {
            const double term = phi_q[c][q] * std::exp(q * e_eval);
            s_n += term;
            s_dn += q * term;
        }
        if (eta > ETA_CAP) {
            n_val = s_n + s_dn * (eta - ETA_CAP);
            dn_deta = s_dn;
        } else {
            n_val = s_n;
            dn_deta = std::max(1.0e-30, s_dn);
        }
    };

    const double q_tgt = std::clamp(n_qpi_charge_fm3, -0.94 * n_qpi_fm3, 0.94 * n_qpi_fm3);
    const double phi_sum = std::max(1.0e-30, phi_q[0][1] + phi_q[1][1] + phi_q[2][1]);
    double u_pi = (m_pi[1] / T_gev) + std::log(n_qpi_fm3 / phi_sum);
    double u_q = 0.5 * std::log((n_qpi_fm3 + q_tgt) / std::max(1.0e-30, n_qpi_fm3 - q_tgt));

    for (int it = 0; it < 16; ++it) {
        double n3[3], dn3[3];
        for (int c = 0; c < 3; ++c) eval_bose_pi(c, u_pi, u_q, n3[c], dn3[c]);
        const double f_n = (n3[0] + n3[1] + n3[2]) - n_qpi_fm3;
        const double f_q = (n3[2] - n3[0]) - q_tgt;
        if (std::fabs(f_n) + std::fabs(f_q) < 1.0e-12 * n_qpi_fm3) break;
        const double j_nn = dn3[0] + dn3[1] + dn3[2];
        const double j_nq = dn3[2] - dn3[0];
        const double j_qq = dn3[0] + dn3[2] + 1.0e-30;
        const double det = j_nn * j_qq - j_nq * j_nq;
        if (det <= 1.0e-60) break;
        const double du_pi = std::clamp(( j_qq * f_n - j_nq * f_q) / det, -2.0, 2.0);
        const double du_q  = std::clamp((-j_nq * f_n + j_nn * f_q) / det, -2.0, 2.0);
        u_pi -= du_pi;
        u_q  -= du_q;
    }

    double dn_d = 0.0;
    eval_bose_pi(0, u_pi, u_q, out_n_pim, dn_d);
    eval_bose_pi(1, u_pi, u_q, out_n_pi0, dn_d);
    eval_bose_pi(2, u_pi, u_q, out_n_pip, dn_d);
    out_mu_pi_gev  = T_gev * u_pi;
    out_mu_qpi_gev = T_gev * u_q;
}

inline void force_decay_delta_to_nucleon_pion(HostParticle& hp_nuc_inout, HostParticle& hp_pion_out, PhiloxRng& rng) {
    const ResonanceDecaySpec dspec = get_decay_spec(hp_nuc_inout.species);
    double br_w[3] = {}, br_sum = 0.0;
    for (int b = 0; b < dspec.n_branches; ++b) {
        br_w[b] = branch_partial_width_gev(hp_nuc_inout.species, b, hp_nuc_inout.mass);
        br_sum += br_w[b];
    }
    int ch = 0;
    const double tgt = rng.uniform() * std::max(1.0e-12, br_sum);
    double acc = 0.0;
    for (int b = 0; b < dspec.n_branches; ++b) {
        acc += br_w[b];
        if (tgt <= acc) { ch = b; break; }
    }
    const int d1 = dspec.branches[ch].d1, d2 = dspec.branches[ch].d2;
    const double ma = get_species_info(d1).pole_mass_gev, mb = get_species_info(d2).pole_mass_gev;
    const double m_eff = std::max(hp_nuc_inout.mass, ma + mb + 1.0e-4);
    const double E_eff = std::sqrt(m_eff * m_eff + hp_nuc_inout.px * hp_nuc_inout.px +
                                   hp_nuc_inout.py * hp_nuc_inout.py + hp_nuc_inout.pz * hp_nuc_inout.pz);
    FourVector pa{}, pb{};
    decay_isotropic_1to2(FourVector{E_eff, hp_nuc_inout.px, hp_nuc_inout.py, hp_nuc_inout.pz}, m_eff, ma, mb,
                         1.0 - 2.0 * rng.uniform(), phys::TWO_PI * rng.uniform(), pa, pb);
    hp_pion_out = hp_nuc_inout;
    hp_nuc_inout.species = d1; hp_nuc_inout.mass = ma; hp_nuc_inout.E = pa.t;
    hp_nuc_inout.px = pa.x; hp_nuc_inout.py = pa.y; hp_nuc_inout.pz = pa.z;
    hp_pion_out.species = d2; hp_pion_out.mass = mb; hp_pion_out.E = pb.t;
    hp_pion_out.px = pb.x; hp_pion_out.py = pb.y; hp_pion_out.pz = pb.z;
}

inline int sample_poisson(double lam, PhiloxRng& rng) {
    if (lam <= 0.0) return 0;
    if (lam > 25.0) {
        const int k = static_cast<int>(std::llround(lam + std::sqrt(lam) * rng.normal()));
        return (k > 0) ? k : 0;
    }
    const double L = std::exp(-lam);
    int k = 0;
    double p = 1.0;
    do { ++k; p *= std::max(1.0e-15, rng.uniform()); } while (p > L);
    return k - 1;
}

inline bool sample_conservative_kbody(const std::vector<int>& sp_ids, const std::vector<double>& masses,
                                      double T_gev, double E_tot, double Px, double Py, double Pz,
                                      bool check_outward, double dt_nb, double gnx, double gny, double gnz,
                                      PhiloxRng& rng, std::vector<FourVector>& out_p4, int& out_inward_cnt,
                                      const double* Lambda_opt = nullptr) {
    static constexpr double I3[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double* L = Lambda_opt ? Lambda_opt : I3;
    const int K = static_cast<int>(sp_ids.size());
    const double P2 = Px * Px + Py * Py + Pz * Pz;
    if (K < 2 || E_tot * E_tot <= P2) return false;
    const double Mc = std::sqrt(E_tot * E_tot - P2);
    double m_sum = 0.0;
    for (double m : masses) m_sum += m;
    if (m_sum >= Mc - 1.0e-5) return false;

    const double bx = Px / E_tot, by = Py / E_tot, bz = Pz / E_tot, gam = E_tot / Mc;
    std::vector<double> qx(K), qy(K), qz(K);
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (int k = 0; k < K; ++k) {
        double dx = 0.0, dy = 0.0, dz = 0.0;
        for (int tr = 0; tr < (check_outward ? 16 : 1); ++tr) {
            const FourVector q4 = sample_maxwell_juttner(masses[k], T_gev, rng);
            dx = L[0] * q4.x + L[1] * q4.y + L[2] * q4.z;
            dy = L[3] * q4.x + L[4] * q4.y + L[5] * q4.z;
            dz = L[6] * q4.x + L[7] * q4.y + L[8] * q4.z;
            if (!check_outward) break;
            const double ed = std::sqrt(masses[k] * masses[k] + dx * dx + dy * dy + dz * dz);
            const FourVector pl = lorentz_boost_from_cm(masses[k], ed, dx, dy, dz, bx, by, bz, gam);
            if (dt_nb + (pl.x * gnx + pl.y * gny + pl.z * gnz) / pl.t <= 0.0) break;
        }
        qx[k] = dx; qy[k] = dy; qz[k] = dz;
        sx += dx; sy += dy; sz += dz;
    }
    double ke_unit = 0.0;
    for (int k = 0; k < K; ++k) {
        const double wf = masses[k] / m_sum;
        qx[k] -= wf * sx; qy[k] -= wf * sy; qz[k] -= wf * sz;
        ke_unit += (qx[k] * qx[k] + qy[k] * qy[k] + qz[k] * qz[k]) / (2.0 * masses[k]);
    }
    double eta = (ke_unit > 1.0e-18) ? std::sqrt(std::max(1.0e-8, (Mc - m_sum) / ke_unit)) : 1.0;
    for (int it = 0; it < 18; ++it) {
        double f = -Mc, df = 0.0;
        for (int k = 0; k < K; ++k) {
            const double q2 = qx[k] * qx[k] + qy[k] * qy[k] + qz[k] * qz[k];
            const double ek = std::sqrt(masses[k] * masses[k] + eta * eta * q2);
            f += ek; df += (eta * q2) / ek;
        }
        if (std::fabs(f) < 1.0e-14 || df <= 1.0e-20) break;
        eta = std::max(1.0e-5, eta - f / df);
    }
    out_p4.resize(K);
    out_inward_cnt = 0;
    for (int k = 0; k < K; ++k) {
        const double px_c = eta * qx[k], py_c = eta * qy[k], pz_c = eta * qz[k];
        const double e_c = std::sqrt(masses[k] * masses[k] + px_c * px_c + py_c * py_c + pz_c * pz_c);
        out_p4[k] = lorentz_boost_from_cm(masses[k], e_c, px_c, py_c, pz_c, bx, by, bz, gam);
        if (dt_nb + (out_p4[k].x * gnx + out_p4[k].y * gny + out_p4[k].z * gnz) / out_p4[k].t > 0.0) ++out_inward_cnt;
    }
    return true;
}

struct DevCandParticle {
    int orig_idx = 0;
    HostParticle hp{};
};

#if TRANSPORT_HAS_CUDA
template <int = 0>
__global__ void mark_backflow_cells_kernel(ParticleSoAView p, GridConfig gcfg, int nc,
                                           const float* __restrict__ d_nb, float n_melt,
                                           std::uint8_t* d_cell_mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n || !p.active[i] || p.freezeout_tag[i] == 0) return;
    if (get_species_info(p.species[i]).baryon_num <= 0) return;
    const int c = open_grid_cell(p.x[i], p.y[i], p.z[i], gcfg);
    if (c >= 0 && c < nc && d_nb[c] > n_melt) d_cell_mask[c] = 2;
}

template <bool Extract>
__global__ void scan_or_extract_fo_candidates_kernel(ParticleSoAView p, GridConfig gcfg, int nc,
                                                     const std::uint8_t* __restrict__ d_cell_mask,
                                                     int* d_count, DevCandParticle* d_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n || !p.active[i]) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    if (sp.baryon_num <= 0) return;
    const int c = open_grid_cell(p.x[i], p.y[i], p.z[i], gcfg);
    if (c < 0 || c >= nc) return;
    const std::uint8_t m = d_cell_mask[c];
    if (m == 0) return;

    const bool match_fo = ((m & 1u) != 0u) && (p.freezeout_tag[i] == 0) && (sp.baryon_num == 1);
    const bool match_bf = ((m & 2u) != 0u);
    if (!match_fo && !match_bf) return;

    const int slot = atomicAdd(d_count, 1);
    if constexpr (Extract) {
        d_out[slot] = DevCandParticle{i, HostParticle{
            p.t[i], p.x[i], p.y[i], p.z[i], p.E[i], p.px[i], p.py[i], p.pz[i],
            p.mass[i], p.species[i], p.collided[i], p.freezeout_tag[i]
        }};
        p.active[i] = 0;
    }
}
#endif

}  // namespace fo_detail

class FreezeoutCellClusterizer {
public:
    FreezeoutCellClusterizer() = default;
    explicit FreezeoutCellClusterizer(const FreezeoutConfig& cfg, const GridConfig& gcfg) { configure(cfg, gcfg); }

    void configure(const FreezeoutConfig& cfg, const GridConfig& gcfg) {
        cfg_ = cfg;
        gcfg_ = gcfg;
        const int nc = std::max(0, gcfg.num_cells());
        peak_nb_.assign(nc, 0.0);
        prev_nb_.assign(nc, 0.0);
        dnb_dt_vec_.assign(nc, 0.0);
        dense_nucleons_.assign(nc, {});
        back_clusters_.assign(nc, {});
        cell_baryons_.assign(nc, {});
        touched_dn_.clear(); touched_bc_.clear(); touched_cb_.clear();
        prev_t_fm_ = -1.0;
        records_.clear();
        total_baryons_converted_ = total_clusters_formed_ = reabsorbed_nucleons_ = 0;
        remelted_clusters_ = back_emitted_total_ = thinned_oversamples_ = 0;
    }

    HcgfGridSnapshot process_step(ParticleSystem& particles, int step, double t_fm, int n_test,
                                  const MeanFieldConfig& mf_cfg, std::uint64_t seed,
                                  bool force_finalize = false, bool full_tmunu = false) {
        const bool excl_frozen = (cfg_.mode == ClusterMode::FreezeoutThermal);
        const int nc = gcfg_.num_cells();
        if (nc <= 0) return HcgfGridSnapshot{};
        if (cfg_.mode == ClusterMode::Microscopic) {
            return gpu_ws_.compute(particles, n_test, gcfg_, mf_cfg, excl_frozen, true);
        }

        const double n_melt = cfg_.melt_factor * cfg_.n_fr_fm3;
        const HcgfGridSnapshot& snap = gpu_ws_.compute(
            particles, n_test, gcfg_, mf_cfg, excl_frozen, full_tmunu, static_cast<float>(n_melt));

        const double dt_snap = (prev_t_fm_ >= 0.0 && t_fm > prev_t_fm_) ? (t_fm - prev_t_fm_) : 1.0;
        const bool do_bf_check = !force_finalize && snap.has_frozen_particles && snap.has_backflow_candidates &&
                                 (cfg_.backflow != BackflowMode::GhostFreeStream);
        h_cell_mask_.assign(static_cast<std::size_t>(nc), 0);
        bool any_fo_cell = false;
        for (int c = 0; c < nc; ++c) {
            const double nb = snap.fields[20][c];
            if (t_fm >= cfg_.peak_track_time_fm && nb > peak_nb_[c]) peak_nb_[c] = nb;
            const double dnb = (prev_t_fm_ >= 0.0) ? ((nb - prev_nb_[c]) / dt_snap) : 0.0;
            dnb_dt_vec_[c] = dnb;
            prev_nb_[c] = nb;
            if (force_finalize || t_fm >= cfg_.min_time_fm) {
                const bool post_sep = (t_fm >= 1.35 * cfg_.min_time_fm) && (nb < cfg_.n_fr_fm3) && (dnb <= 0.0);
                const bool crossed = ((peak_nb_[c] >= cfg_.n_fr_fm3) && (nb < cfg_.n_fr_fm3) && (dnb <= 0.0)) || post_sep;
                if (force_finalize || (cfg_.require_peak_crossing ? crossed : (nb < cfg_.n_fr_fm3))) {
                    h_cell_mask_[c] = 1;
                    any_fo_cell = true;
                }
            }
        }
        prev_t_fm_ = t_fm;
        if ((!force_finalize && t_fm < cfg_.min_time_fm) || (!any_fo_cell && !do_bf_check)) return snap;

#if TRANSPORT_HAS_CUDA
        std::vector<HostParticle> host_p;
        {
            const int np_slots = particles.slot_size();
            if (np_slots <= 0) return snap;
            if (d_cell_mask_.size() != static_cast<std::size_t>(nc)) d_cell_mask_.resize(static_cast<std::size_t>(nc));
            if (d_cand_cnt_.size() == 0) d_cand_cnt_.resize(1);
            if (d_nb_tmp_.size() != static_cast<std::size_t>(nc)) d_nb_tmp_.resize(static_cast<std::size_t>(nc));

            d_cell_mask_.copy_from_host(h_cell_mask_.data(), static_cast<std::size_t>(nc));
            constexpr int TPB = 256;
            const int p_blocks = (np_slots + TPB - 1) / TPB;
            ParticleSoAView pv = particles.view();
            if (do_bf_check) {
                d_nb_tmp_.copy_from_host(snap.fields[20].data(), static_cast<std::size_t>(nc));
                fo_detail::mark_backflow_cells_kernel<<<p_blocks, TPB>>>(
                    pv, gcfg_, nc, d_nb_tmp_.data(), static_cast<float>(n_melt), d_cell_mask_.data());
            }
            d_cand_cnt_.zero();
            fo_detail::scan_or_extract_fo_candidates_kernel<false><<<p_blocks, TPB>>>(
                pv, gcfg_, nc, d_cell_mask_.data(), d_cand_cnt_.data(), nullptr);
            CUDA_CHECK(cudaGetLastError());
            int n_cand = 0;
            d_cand_cnt_.copy_to_host(&n_cand, 1);
            if (n_cand <= 0) return snap;

            if (d_cands_.size() < static_cast<std::size_t>(n_cand)) d_cands_.resize(static_cast<std::size_t>(n_cand) * 3 / 2 + 256);
            d_cand_cnt_.zero();
            fo_detail::scan_or_extract_fo_candidates_kernel<true><<<p_blocks, TPB>>>(
                pv, gcfg_, nc, d_cell_mask_.data(), d_cand_cnt_.data(), d_cands_.data());
            CUDA_CHECK(cudaGetLastError());
            particles.bump_mutation_epoch();

            h_cands_.resize(static_cast<std::size_t>(n_cand));
            d_cands_.copy_to_host(h_cands_.data(), static_cast<std::size_t>(n_cand));
            std::sort(h_cands_.begin(), h_cands_.end(),
                      [](const fo_detail::DevCandParticle& a, const fo_detail::DevCandParticle& b) { return a.orig_idx < b.orig_idx; });
            host_p.resize(static_cast<std::size_t>(n_cand));
            for (int k = 0; k < n_cand; ++k) host_p[k] = h_cands_[k].hp;
        }
#else
        auto host_p = particles.download();
#endif
        std::vector<std::uint8_t> remove_mask(host_p.size(), 0);
        std::vector<HostParticle> spawned;

        for (int c : touched_dn_) dense_nucleons_[c].clear();
        for (int c : touched_bc_) back_clusters_[c].clear();
        for (int c : touched_cb_) cell_baryons_[c].clear();
        touched_dn_.clear(); touched_bc_.clear(); touched_cb_.clear();

        if (!force_finalize && snap.has_frozen_particles && cfg_.backflow != BackflowMode::GhostFreeStream) {
            PhiloxRng thin_rng(seed ^ 0x7A11C0DEULL, static_cast<std::uint64_t>(step), 0ULL);
            double species_acc[NUM_SPECIES] = {};
            for (int id = 0; id < NUM_SPECIES; ++id) species_acc[id] = thin_rng.uniform();

            for (std::size_t i = 0; i < host_p.size(); ++i) {
                const SpeciesInfo sp = get_species_info(host_p[i].species);
                if (sp.baryon_num <= 0) continue;
                const int c = fo_detail::open_grid_cell(host_p[i].x, host_p[i].y, host_p[i].z, gcfg_);
                if (c < 0 || snap.fields[20][c] <= n_melt) continue;

                if (host_p[i].freezeout_tag > 1) {
                    species_acc[host_p[i].species] += 1.0 / static_cast<double>(host_p[i].freezeout_tag);
                    if (species_acc[host_p[i].species] >= 1.0) {
                        species_acc[host_p[i].species] -= 1.0;
                        host_p[i].freezeout_tag = 1;
                    } else {
                        remove_mask[i] = 1;
                        ++thinned_oversamples_;
                        continue;
                    }
                }
                if (host_p[i].freezeout_tag != 0 && sp.baryon_num == 1) {
                    host_p[i].freezeout_tag = 0;
                    ++reabsorbed_nucleons_;
                }
                if (host_p[i].freezeout_tag == 0 && sp.baryon_num == 1 && !sp.is_excited) {
                    if (dense_nucleons_[c].empty()) touched_dn_.push_back(c);
                    dense_nucleons_[c].push_back(i);
                } else if (host_p[i].freezeout_tag != 0 && sp.baryon_num >= 2) {
                    if (back_clusters_[c].empty()) touched_bc_.push_back(c);
                    back_clusters_[c].push_back(i);
                }
            }

            std::sort(touched_bc_.begin(), touched_bc_.end());
            for (int c : touched_bc_) {
                PhiloxRng mrng(seed ^ 0x4E1700ULL, static_cast<std::uint64_t>(step), static_cast<std::uint64_t>(c));
                std::size_t partner_cursor = 0;
                for (std::size_t cl_idx : back_clusters_[c]) {
                    if (remove_mask[cl_idx]) continue;
                    const HostParticle& hcl = host_p[cl_idx];
                    const SpeciesInfo spc = get_species_info(hcl.species);
                    const int Z = spc.charge, N = spc.baryon_num - spc.charge;
                    if (Z < 0 || N < 0) continue;

                    std::vector<int> melt_sp;
                    std::vector<double> melt_m;
                    for (int z = 0; z < Z; ++z) { melt_sp.push_back(PROTON);  melt_m.push_back(phys::MASS_PROTON); }
                    for (int n = 0; n < N; ++n) { melt_sp.push_back(NEUTRON); melt_m.push_back(phys::MASS_NEUTRON); }

                    double Et = hcl.E, Pxt = hcl.px, Pyt = hcl.py, Pzt = hcl.pz;
                    std::size_t used_partner = static_cast<std::size_t>(-1);
                    const std::size_t n_dn = dense_nucleons_[c].size();
                    for (std::size_t att = 0; att < n_dn; ++att) {
                        const std::size_t cand = dense_nucleons_[c][(partner_cursor++) % n_dn];
                        if (remove_mask[cand]) continue;
                        const HostParticle& hb = host_p[cand];
                        const double E2 = Et + hb.E, Px2 = Pxt + hb.px, Py2 = Pyt + hb.py, Pz2 = Pzt + hb.pz;
                        const double m_need = Z * phys::MASS_PROTON + N * phys::MASS_NEUTRON + hb.mass + 1.0e-3;
                        if (E2 * E2 - (Px2 * Px2 + Py2 * Py2 + Pz2 * Pz2) > m_need * m_need) {
                            Et = E2; Pxt = Px2; Pyt = Py2; Pzt = Pz2;
                            melt_sp.push_back(hb.species); melt_m.push_back(hb.mass);
                            used_partner = cand;
                            break;
                        }
                    }
                    std::vector<FourVector> p_out;
                    int dummy_in = 0;
                    if (fo_detail::sample_conservative_kbody(
                            melt_sp, melt_m, 0.015, Et, Pxt, Pyt, Pzt, false, 0.0, 0.0, 0.0, 0.0, mrng, p_out, dummy_in)) {
                        remove_mask[cl_idx] = 1;
                        const bool has_partner = (used_partner != static_cast<std::size_t>(-1));
                        const std::size_t n_spawn = has_partner ? (melt_sp.size() - 1) : melt_sp.size();
                        if (has_partner) {
                            HostParticle& hbp = host_p[used_partner];
                            const FourVector& pb = p_out.back();
                            hbp.E = pb.t; hbp.px = pb.x; hbp.py = pb.y; hbp.pz = pb.z;
                            hbp.collided = 2; hbp.freezeout_tag = 0;
                        }
                        for (std::size_t k = 0; k < n_spawn; ++k) {
                            HostParticle hn = hcl;
                            hn.species = melt_sp[k]; hn.mass = melt_m[k];
                            hn.E = p_out[k].t; hn.px = p_out[k].x; hn.py = p_out[k].y; hn.pz = p_out[k].z;
                            hn.collided = 2; hn.freezeout_tag = 0;
                            spawned.push_back(hn);
                        }
                        ++remelted_clusters_;
                    }
                }
            }
        }

        for (std::size_t i = 0; i < host_p.size(); ++i) {
            if (remove_mask[i] || host_p[i].freezeout_tag != 0 || get_species_info(host_p[i].species).baryon_num != 1) continue;
            const int c = fo_detail::open_grid_cell(host_p[i].x, host_p[i].y, host_p[i].z, gcfg_);
            if (c < 0) continue;
            if (cell_baryons_[c].empty()) touched_cb_.push_back(c);
            cell_baryons_[c].push_back(i);
        }

        std::sort(touched_cb_.begin(), touched_cb_.end());
        struct TriggeredCell {
            int c = 0;
            bool crossed_downward = false;
            PhiloxRng rng{0ULL, 0ULL, 0ULL};
        };
        std::vector<TriggeredCell> trig_cells;
        trig_cells.reserve(touched_cb_.size());

        for (int c : touched_cb_) {
            auto& idxs = cell_baryons_[c];
            const double nb_cell = snap.fields[20][c];
            const bool post_sep_expanding = (t_fm >= 1.35 * cfg_.min_time_fm) && (nb_cell < cfg_.n_fr_fm3) && (dnb_dt_vec_[c] <= 0.0);
            const bool crossed_downward = ((peak_nb_[c] >= cfg_.n_fr_fm3) && (nb_cell < cfg_.n_fr_fm3) && (dnb_dt_vec_[c] <= 0.0)) || post_sep_expanding;
            if (!force_finalize && !(cfg_.require_peak_crossing ? crossed_downward : (nb_cell < cfg_.n_fr_fm3))) continue;

            PhiloxRng rng(seed ^ 0xC1057E2ULL, static_cast<std::uint64_t>(step), static_cast<std::uint64_t>(c));
            for (std::size_t idx : idxs) {
                HostParticle& hp = host_p[idx];
                if (!is_delta(hp.species)) continue;
                HostParticle hpi{};
                fo_detail::force_decay_delta_to_nucleon_pion(hp, hpi, rng);
                hpi.freezeout_tag = 1;
                spawned.push_back(hpi);
            }
            trig_cells.push_back(TriggeredCell{c, crossed_downward, rng});
        }

        struct CellThermo {
            int ix = 0, iy = 0, iz = 0, Np = 0, Nn = 0, Bc = 0;
            bool free_stream_only = false;
            double Ec = 0.0, Ec_t00 = 0.0, Pxc = 0.0, Pyc = 0.0, Pzc = 0.0;
            double vx_e = 0.0, vy_e = 0.0, vz_e = 0.0, u0 = 1.0, T_gev = 0.0, vol_scale = 0.0;
            double Pstar[6] = {};
            double Lambda[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
            double n_eq[NUM_SPECIES] = {};
            FreezeoutCellRecord rec{};
            std::vector<HostParticle> gc_spawned;
        };
        const std::size_t n_trig = trig_cells.size();
        std::vector<CellThermo> thermos(n_trig);

        auto compute_thermo_range = [&](std::size_t m0, std::size_t m1) {
            for (std::size_t m = m0; m < m1; ++m) {
                const int c = trig_cells[m].c;
                const bool crossed_downward = trig_cells[m].crossed_downward;
                const auto& idxs = cell_baryons_[c];
                const double nb_cell = snap.fields[20][c];
                CellThermo& th = thermos[m];

                int Np = 0, Nn = 0;
                double Ec = 0.0, Pxc = 0.0, Pyc = 0.0, Pzc = 0.0;
                double jbx_c = 0.0, jby_c = 0.0, jbz_c = 0.0;
                double txx_c = 0.0, txy_c = 0.0, txz_c = 0.0, tyy_c = 0.0, tyz_c = 0.0, tzz_c = 0.0;
                for (std::size_t idx : idxs) {
                    const HostParticle& hp = host_p[idx];
                    if (hp.species == PROTON) ++Np; else ++Nn;
                    Ec += hp.E; Pxc += hp.px; Pyc += hp.py; Pzc += hp.pz;
                    const double inv_e = 1.0 / hp.E;
                    const double vx_p = hp.px * inv_e, vy_p = hp.py * inv_e, vz_p = hp.pz * inv_e;
                    jbx_c += vx_p; jby_c += vy_p; jbz_c += vz_p;
                    txx_c += hp.px * vx_p; txy_c += hp.px * vy_p; txz_c += hp.px * vz_p;
                    tyy_c += hp.py * vy_p; tyz_c += hp.py * vz_p; tzz_c += hp.pz * vz_p;
                }
                const int Bc = Np + Nn;
                const double P2 = Pxc * Pxc + Pyc * Pyc + Pzc * Pzc;
                const double m_rest_nuc = Np * phys::MASS_PROTON + Nn * phys::MASS_NEUTRON;

                double vx_e = jbx_c / static_cast<double>(Bc);
                double vy_e = jby_c / static_cast<double>(Bc);
                double vz_e = jbz_c / static_cast<double>(Bc);
                if (cfg_.sampling == FreezeoutSampling::GrandCanonical && Bc < 8 && snap.fields[10][c] > 1.0e-5f) {
                    vx_e = snap.fields[21][c]; vy_e = snap.fields[22][c]; vz_e = snap.fields[23][c];
                }
                const double ve2 = std::min(0.9990, vx_e * vx_e + vy_e * vy_e + vz_e * vz_e);
                const double u0 = 1.0 / std::sqrt(1.0 - ve2);
                const double ux = u0 * vx_e, uy = u0 * vy_e, uz = u0 * vz_e;
                const double nb_raw = static_cast<double>(Bc) / (std::max(1, n_test) * gcfg_.cell_volume_fm3() * u0);

                if (gcfg_.boundary == BoundaryMode::OpenExpanding && cfg_.require_peak_crossing &&
                    peak_nb_[c] < cfg_.n_fr_fm3 && std::max(nb_cell, nb_raw) < 0.25 * cfg_.n_fr_fm3) {
                    th.free_stream_only = true;
                    th.Bc = Bc;
                    if (cfg_.mode != ClusterMode::None && cfg_.sampling == FreezeoutSampling::GrandCanonical) {
                        const int m_over = std::max(1, cfg_.oversample_factor);
                        th.gc_spawned.reserve(static_cast<std::size_t>(Bc * m_over));
                        for (std::size_t idx : idxs) {
                            for (int d = 0; d < m_over; ++d) {
                                HostParticle hp = host_p[idx];
                                hp.freezeout_tag = m_over;
                                th.gc_spawned.push_back(hp);
                            }
                        }
                    }
                    continue;
                }

                const double nb_loc = std::clamp(std::max(nb_cell, nb_raw), 0.005, cfg_.n_fr_fm3);
                const double nB_eff = (crossed_downward && !force_finalize) ? cfg_.n_fr_fm3 : nb_loc;

                double e_pot_cell_gev = 0.0;
                if (mf_cfg.enabled) {
                    const double rho_b_lab = nB_eff * u0;
                    const double delta_c = static_cast<double>(Nn - Np) / static_cast<double>(Bc);
                    double md_avg = 0.0;
                    if (std::fabs(mf_cfg.C_md_gev) > 1.0e-12) {
                        const double pfx = Pxc / Bc, pfy = Pyc / Bc, pfz = Pzc / Bc;
                        const double inv_lam2 = 1.0 / (mf_cfg.Lambda_md_gev * mf_cfg.Lambda_md_gev);
                        for (std::size_t idx : idxs) {
                            const HostParticle& hp = host_p[idx];
                            const double qx = hp.px - pfx, qy = hp.py - pfy, qz = hp.pz - pfz;
                            md_avg += 1.0 / (1.0 + (qx * qx + qy * qy + qz * qz) * inv_lam2);
                        }
                        md_avg /= static_cast<double>(Bc);
                    }
                    const double psi_val = (rho_b_lab / mf_cfg.rho0_fm3) * md_avg;
                    const double v_pot_dens = hcgf_detail::eval_skyrme_md_t00_pot_density(rho_b_lab, delta_c, psi_val, mf_cfg);
                    e_pot_cell_gev = static_cast<double>(Bc) * (v_pot_dens / std::max(rho_b_lab, 1.0e-10));
                }

                const double E_floor = std::sqrt(P2 + (0.992 * m_rest_nuc) * (0.992 * m_rest_nuc));
                const double Ec_t00 = mf_cfg.enabled ? std::max(E_floor, Ec + e_pot_cell_gev) : Ec;
                double e_th_gev = (u0 * Ec_t00 - (Pxc * ux + Pyc * uy + Pzc * uz) - m_rest_nuc) / static_cast<double>(Bc);
                if (cfg_.sampling != FreezeoutSampling::GrandCanonical && Bc == 1 && nb_cell > 1.0e-5 && snap.fields[18][c] > 0.0f) {
                    e_th_gev = 0.5 * ((static_cast<double>(snap.fields[18][c]) / nb_cell) - m_rest_nuc);
                }
                e_th_gev = std::clamp(e_th_gev, -0.0065, 0.350);
                const bool use_smooth_yp = (cfg_.sampling == FreezeoutSampling::GrandCanonical) || (Bc < 16);
                const double Yp = (!use_smooth_yp || snap.fields[10][c] <= 1.0e-6f)
                                      ? (static_cast<double>(Np) / static_cast<double>(Bc))
                                      : std::clamp(static_cast<double>(snap.fields[14][c]) / static_cast<double>(snap.fields[10][c]), 0.001, 0.999);

                double T_gev = 0.0, muB_gev = 0.0, muQ_gev = 0.0;
                fo_detail::invert_local_cluster_eos(nB_eff, Yp, e_th_gev, cfg_.include_excited_clusters,
                                                    cfg_.max_cluster_A, T_gev, muB_gev, muQ_gev, th.n_eq, cfg_.quantum_statistics);

                if (Bc >= 8) {
                    const double inv_n_dV = 1.0 / (std::max(1, n_test) * gcfg_.cell_volume_fm3());
                    hcgf_detail::project_stress_to_rest_frame(
                        vx_e, vy_e, vz_e,
                        Ec * inv_n_dV, Pxc * inv_n_dV, Pyc * inv_n_dV, Pzc * inv_n_dV,
                        txx_c * inv_n_dV, txy_c * inv_n_dV, txz_c * inv_n_dV,
                        tyy_c * inv_n_dV, tyz_c * inv_n_dV, tzz_c * inv_n_dV, th.Pstar);
                } else {
                    for (int s = 0; s < 6; ++s) th.Pstar[s] = snap.pkin_eckart[s][c];
                }
                double alphas[3] = {1.0, 1.0, 1.0};
                if (cfg_.local_anisotropy) hcgf_detail::compute_pratt_torrieri_lambda(th.Pstar, th.Lambda, alphas);
                const double a_min = std::min({alphas[0], alphas[1], alphas[2]}), a_max = std::max({alphas[0], alphas[1], alphas[2]});
                const double p_xy_sum = th.Pstar[0] + th.Pstar[3];

                const int ix = c % gcfg_.nx, iy = (c / gcfg_.nx) % gcfg_.ny, iz = c / (gcfg_.nx * gcfg_.ny);
                th.ix = ix; th.iy = iy; th.iz = iz;
                th.Np = Np; th.Nn = Nn; th.Bc = Bc;
                th.Ec = Ec; th.Ec_t00 = Ec_t00; th.Pxc = Pxc; th.Pyc = Pyc; th.Pzc = Pzc;
                th.vx_e = vx_e; th.vy_e = vy_e; th.vz_e = vz_e; th.u0 = u0; th.T_gev = T_gev;

                double nB_hrg = 0.0;
                for (int id = 0; id < NUM_SPECIES; ++id) nB_hrg += get_species_info(id).baryon_num * th.n_eq[id];
                th.vol_scale = (nB_hrg > 1.0e-12) ? (static_cast<double>(Bc) / nB_hrg) : 0.0;

                th.rec = FreezeoutCellRecord{
                    step, c, t_fm,
                    gcfg_.xmin + (ix + 0.5) * gcfg_.dx(),
                    gcfg_.ymin + (iy + 0.5) * gcfg_.dy(),
                    gcfg_.zmin + (iz + 0.5) * gcfg_.dz(),
                    nb_cell, e_th_gev * 1.0e3, T_gev * 1.0e3, muB_gev * 1.0e3, muQ_gev * 1.0e3,
                    ux, uy, uz,
                    (a_min > 0.0) ? (a_max / a_min) : 1.0,
                    (p_xy_sum > 1.0e-14) ? ((th.Pstar[0] - th.Pstar[3]) / p_xy_sum) : 0.0,
                    Bc, 0, 0
                };

                if (cfg_.mode != ClusterMode::None && cfg_.sampling == FreezeoutSampling::GrandCanonical) {
                    PhiloxRng& rng = trig_cells[m].rng;
                    double gnx = 0.0, gny = 0.0, gnz = 0.0;
                    mf_detail::cell_centered_grad(snap.fields[20].data(), ix, iy, iz, gcfg_, gnx, gny, gnz);
                    const bool outward_cut = (!force_finalize && cfg_.backflow == BackflowMode::OutwardOnly);
                    double vxg = vx_e, vyg = vy_e, vzg = vz_e, u0g = u0;
                    if (Bc < 8 && snap.fields[10][c] > 1.0e-5f) {
                        vxg = snap.fields[21][c]; vyg = snap.fields[22][c]; vzg = snap.fields[23][c];
                        u0g = 1.0 / std::sqrt(1.0 - std::min(0.9990, vxg * vxg + vyg * vyg + vzg * vzg));
                    }
                    const int m_over = std::max(1, cfg_.oversample_factor);
                    int n_cl_gc = 0, inward_gc = 0;
                    std::size_t slot_cur = 0;
                    th.gc_spawned.reserve(static_cast<std::size_t>(Bc * m_over));

                    for (int id = 0; id < NUM_SPECIES; ++id) {
                        const SpeciesInfo sp = get_species_info(id);
                        if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) || th.n_eq[id] <= 0.0) continue;
                        if (sp.is_excited && !cfg_.include_excited_clusters) continue;
                        const int n_draw = fo_detail::sample_poisson(static_cast<double>(m_over) * th.vol_scale * th.n_eq[id], rng);
                        for (int d = 0; d < n_draw; ++d) {
                            const double mk = sp.is_excited ? sample_thermal_breit_wigner_mass(id, T_gev, rng) : sp.pole_mass_gev;
                            const FourVector q = sample_maxwell_juttner(mk, T_gev, rng);
                            const double pxs = th.Lambda[0] * q.x + th.Lambda[1] * q.y + th.Lambda[2] * q.z;
                            const double pys = th.Lambda[3] * q.x + th.Lambda[4] * q.y + th.Lambda[5] * q.z;
                            const double pzs = th.Lambda[6] * q.x + th.Lambda[7] * q.y + th.Lambda[8] * q.z;
                            const double es = std::sqrt(mk * mk + pxs * pxs + pys * pys + pzs * pzs);
                            const FourVector plab = lorentz_boost_from_cm(mk, es, pxs, pys, pzs, vxg, vyg, vzg, u0g);

                            if (dnb_dt_vec_[c] + (plab.x * gnx + plab.y * gny + plab.z * gnz) / plab.t > 0.0) {
                                ++inward_gc;
                                if (outward_cut) continue;
                            }
                            HostParticle hp = host_p[idxs[slot_cur % idxs.size()]];
                            if (slot_cur >= idxs.size()) {
                                hp.x = gcfg_.xmin + (ix + rng.uniform()) * gcfg_.dx();
                                hp.y = gcfg_.ymin + (iy + rng.uniform()) * gcfg_.dy();
                                hp.z = gcfg_.zmin + (iz + rng.uniform()) * gcfg_.dz();
                            }
                            ++slot_cur;
                            hp.species = id; hp.mass = mk;
                            hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
                            hp.collided = 5; hp.freezeout_tag = m_over;
                            th.gc_spawned.push_back(hp);
                            if (sp.baryon_num >= 2) ++n_cl_gc;
                        }
                    }
                    th.rec.clusters_formed = static_cast<int>(std::llround(static_cast<double>(n_cl_gc) / m_over));
                    th.rec.back_emitted = static_cast<int>(std::llround(static_cast<double>(inward_gc) / m_over));
                }
            }
        };

        if (n_trig > 0) {
            (void)fo_detail::get_thermal_base_lut();
            const unsigned int hw = std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
            if (n_trig >= 16 && hw > 1) {
                const std::size_t n_th = std::min<std::size_t>(hw, (n_trig + 7) / 8);
                std::vector<std::thread> pool;
                pool.reserve(n_th);
                for (std::size_t t = 0; t < n_th; ++t) {
                    pool.emplace_back(compute_thermo_range, (t * n_trig) / n_th, ((t + 1) * n_trig) / n_th);
                }
                for (auto& th_obj : pool) th_obj.join();
            } else {
                compute_thermo_range(0, n_trig);
            }
        }

        if (cfg_.mode != ClusterMode::None && cfg_.sampling == FreezeoutSampling::GrandCanonical) {
            std::size_t total_gc_add = 0;
            for (std::size_t m = 0; m < n_trig; ++m) total_gc_add += thermos[m].gc_spawned.size();
            spawned.reserve(spawned.size() + total_gc_add);
        }

        struct ReadyMicroCell {
            int cell_id = 0, ix = 0, iy = 0, iz = 0, morton_blk = 0, Np = 0, Nn = 0, Bc = 0;
            double Ec = 0.0, Ec_t00 = 0.0, Pxc = 0.0, Pyc = 0.0, Pzc = 0.0;
            double T_gev = 0.0, dnb_dt = 0.0, gnx = 0.0, gny = 0.0, gnz = 0.0;
            double Pstar[6] = {}, n_expect[NUM_SPECIES] = {};
            std::size_t rec_idx = 0;
        };
        std::vector<ReadyMicroCell> ready_cells;

        for (std::size_t m = 0; m < n_trig; ++m) {
            const int c = trig_cells[m].c;
            auto& idxs = cell_baryons_[c];
            CellThermo& th = thermos[m];
            if (th.free_stream_only) {
                if (cfg_.mode != ClusterMode::None && cfg_.sampling == FreezeoutSampling::GrandCanonical) {
                    spawned.insert(spawned.end(), th.gc_spawned.begin(), th.gc_spawned.end());
                    for (std::size_t idx : idxs) remove_mask[idx] = 1;
                } else {
                    for (std::size_t idx : idxs) host_p[idx].freezeout_tag = 1;
                }
                continue;
            }
            if (cfg_.mode == ClusterMode::None) {
                for (std::size_t idx : idxs) host_p[idx].freezeout_tag = 1;
                records_.push_back(th.rec);
                continue;
            }
            if (cfg_.sampling == FreezeoutSampling::GrandCanonical) {
                spawned.insert(spawned.end(), th.gc_spawned.begin(), th.gc_spawned.end());
                for (std::size_t idx : idxs) remove_mask[idx] = 1;
                records_.push_back(th.rec);
                total_baryons_converted_ += th.Bc;
                total_clusters_formed_ += th.rec.clusters_formed;
                back_emitted_total_ += th.rec.back_emitted;
                continue;
            }

            ReadyMicroCell mc{};
            mc.cell_id = c; mc.ix = th.ix; mc.iy = th.iy; mc.iz = th.iz;
            mc.morton_blk = ((th.iz / 3) * 1024) + ((th.iy / 3) * 32) + (th.ix / 3);
            mc.Np = th.Np; mc.Nn = th.Nn; mc.Bc = th.Bc;
            mc.Ec = th.Ec; mc.Ec_t00 = th.Ec_t00; mc.Pxc = th.Pxc; mc.Pyc = th.Pyc; mc.Pzc = th.Pzc;
            mc.T_gev = th.T_gev; mc.dnb_dt = dnb_dt_vec_[c];
            mf_detail::cell_centered_grad(snap.fields[20].data(), th.ix, th.iy, th.iz, gcfg_, mc.gnx, mc.gny, mc.gnz);
            for (int s = 0; s < 6; ++s) mc.Pstar[s] = th.Pstar[s];
            for (int id = 0; id < NUM_SPECIES; ++id) mc.n_expect[id] = th.vol_scale * th.n_eq[id];
            mc.rec_idx = records_.size();
            records_.push_back(th.rec);
            ready_cells.push_back(mc);
        }

        if (ready_cells.size() > 1 &&
            std::any_of(ready_cells.begin(), ready_cells.end(), [](const ReadyMicroCell& m) { return m.Bc < 28; })) {
            std::stable_sort(ready_cells.begin(), ready_cells.end(),
                             [](const ReadyMicroCell& a, const ReadyMicroCell& b) { return a.morton_blk < b.morton_blk; });
        }

        constexpr int MIN_PARCEL_B = 28;
        for (std::size_t p0 = 0; p0 < ready_cells.size(); ) {
            std::size_t p1 = p0 + 1;
            int Bp = ready_cells[p0].Bc;
            while (p1 < ready_cells.size() && Bp < MIN_PARCEL_B) Bp += ready_cells[p1++].Bc;

            int Np = 0, Nn = 0;
            double Ep = 0.0, Ep_t00 = 0.0, Pxp = 0.0, Pyp = 0.0, Pzp = 0.0;
            double T_w = 0.0, dnb_w = 0.0, gnx_w = 0.0, gny_w = 0.0, gnz_w = 0.0;
            double Pstar_p[6] = {}, n_exp_p[NUM_SPECIES] = {};
            std::vector<std::size_t> p_idxs;
            p_idxs.reserve(static_cast<std::size_t>(Bp));

            for (std::size_t m = p0; m < p1; ++m) {
                const ReadyMicroCell& mc = ready_cells[m];
                Np += mc.Np; Nn += mc.Nn;
                Ep += mc.Ec; Ep_t00 += mc.Ec_t00;
                Pxp += mc.Pxc; Pyp += mc.Pyc; Pzp += mc.Pzc;
                T_w += mc.Bc * mc.T_gev; dnb_w += mc.Bc * mc.dnb_dt;
                gnx_w += mc.Bc * mc.gnx; gny_w += mc.Bc * mc.gny; gnz_w += mc.Bc * mc.gnz;
                for (int s = 0; s < 6; ++s) Pstar_p[s] += mc.Bc * mc.Pstar[s];
                for (int id = 0; id < NUM_SPECIES; ++id) n_exp_p[id] += mc.n_expect[id];
                for (std::size_t idx : cell_baryons_[mc.cell_id]) p_idxs.push_back(idx);
            }
            if (Bp < 2) {
                for (std::size_t idx : p_idxs) host_p[idx].freezeout_tag = 1;
                p0 = p1; continue;
            }
            const double inv_Bp = 1.0 / static_cast<double>(Bp);
            const double T_gev = T_w * inv_Bp;
            for (int s = 0; s < 6; ++s) Pstar_p[s] *= inv_Bp;
            double Lambda_p[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, alp_p[3] = {1.0, 1.0, 1.0};
            if (cfg_.local_anisotropy) hcgf_detail::compute_pratt_torrieri_lambda(Pstar_p, Lambda_p, alp_p);

            const double P2 = Pxp * Pxp + Pyp * Pyp + Pzp * Pzp;
            const double m_rest_nuc = Np * phys::MASS_PROTON + Nn * phys::MASS_NEUTRON;
            const double Mp_kin = (Ep * Ep > P2) ? std::sqrt(Ep * Ep - P2) : m_rest_nuc;
            const double Mp = mf_cfg.enabled ? std::max(m_rest_nuc - 0.0065 * Bp, std::sqrt(std::max(0.0, Ep_t00 * Ep_t00 - P2))) : Mp_kin;

            PhiloxRng rng(seed ^ 0xC1057E2ULL, static_cast<std::uint64_t>(step), static_cast<std::uint64_t>(ready_cells[p0].cell_id) + 0x55AAULL);
            std::vector<int> out_species;
            int rem_p = Np, rem_n = Nn, n_cl_formed = 0;
            double m_out_pole = 0.0;
            for (int target_A = cfg_.max_cluster_A; target_A >= 2; --target_A) {
                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num != target_A || n_exp_p[id] <= 0.0) continue;
                    const int Z = sp.charge, N = sp.baryon_num - sp.charge;
                    if (Z < 0 || N < 0) continue;
                    const int n_draw = fo_detail::sample_poisson(n_exp_p[id], rng);
                    for (int d = 0; d < n_draw; ++d) {
                        const int after_rem = (rem_p - Z) + (rem_n - N) + static_cast<int>(out_species.size()) + 1;
                        const double m_cand = m_out_pole + sp.pole_mass_gev + (rem_p - Z) * phys::MASS_PROTON + (rem_n - N) * phys::MASS_NEUTRON;
                        if (rem_p >= Z && rem_n >= N && after_rem >= 2 && (mf_cfg.enabled || m_cand < Mp_kin - 1.0e-3)) {
                            out_species.push_back(id);
                            m_out_pole += sp.pole_mass_gev;
                            rem_p -= Z; rem_n -= N;
                            ++n_cl_formed;
                        }
                    }
                }
            }

            records_[ready_cells[p0].rec_idx].clusters_formed = n_cl_formed;
            total_baryons_converted_ += Bp;
            total_clusters_formed_ += n_cl_formed;
            if (n_cl_formed == 0) {
                for (std::size_t idx : p_idxs) host_p[idx].freezeout_tag = 1;
                p0 = p1; continue;
            }
            for (int k = 0; k < rem_p; ++k) out_species.push_back(PROTON);
            for (int k = 0; k < rem_n; ++k) out_species.push_back(NEUTRON);

            const int K = static_cast<int>(out_species.size());
            std::vector<double> mk(K);
            double m_sum = 0.0;
            for (int k = 0; k < K; ++k) {
                const SpeciesInfo sp = get_species_info(out_species[k]);
                mk[k] = sp.is_excited ? sample_thermal_breit_wigner_mass(out_species[k], T_gev, rng) : sp.pole_mass_gev;
                m_sum += mk[k];
            }
            if (!mf_cfg.enabled && m_sum >= Mp - 1.0e-5) {
                m_sum = 0.0;
                for (int k = 0; k < K; ++k) { mk[k] = get_species_info(out_species[k]).pole_mass_gev; m_sum += mk[k]; }
            }

            const bool outward_cut = (!force_finalize && cfg_.backflow == BackflowMode::OutwardOnly);
            const double Mp_use = mf_cfg.enabled ? std::max(Mp, m_sum + 0.0012 * K) : Mp;
            const double Ep_use = mf_cfg.enabled ? std::sqrt(Mp_use * Mp_use + P2) : Ep;
            const double T_kin_sample = std::max(0.0015, std::min(T_gev, 0.67 * (Mp_use - m_sum) / std::max(1, K - 1)));
            std::vector<FourVector> p_out;
            int inward_cnt = 0;
            if (!fo_detail::sample_conservative_kbody(
                    out_species, mk, T_kin_sample, Ep_use, Pxp, Pyp, Pzp,
                    outward_cut, dnb_w * inv_Bp, gnx_w * inv_Bp, gny_w * inv_Bp, gnz_w * inv_Bp,
                    rng, p_out, inward_cnt, cfg_.local_anisotropy ? Lambda_p : nullptr)) {
                p0 = p1; continue;
            }
            records_[ready_cells[p0].rec_idx].back_emitted = inward_cnt;
            back_emitted_total_ += inward_cnt;

            for (int k = 0; k < K; ++k) {
                HostParticle hp = host_p[p_idxs[k % p_idxs.size()]];
                hp.species = out_species[k]; hp.mass = mk[k];
                hp.E = p_out[k].t; hp.px = p_out[k].x; hp.py = p_out[k].y; hp.pz = p_out[k].z;
                hp.collided = 5; hp.freezeout_tag = 1;
                spawned.push_back(hp);
            }
            for (std::size_t idx : p_idxs) remove_mask[idx] = 1;
            p0 = p1;
        }

        next_p_.clear();
        next_p_.reserve(host_p.size() + spawned.size());
        for (std::size_t i = 0; i < host_p.size(); ++i) {
            if (!remove_mask[i]) next_p_.push_back(host_p[i]);
        }
        next_p_.insert(next_p_.end(), spawned.begin(), spawned.end());
#if TRANSPORT_HAS_CUDA
        particles.append_host(next_p_);
#else
        particles.upload(next_p_);
#endif
        return snap;
    }

    void write_freezeout_cells_csv() const {
        if (cfg_.cells_csv_path.empty()) return;
        std::ofstream f(cfg_.cells_csv_path);
        f << "step,cell_id,t_fm,x_fm,y_fm,z_fm,nB_eckart_fm3,e_rest_mev_per_b,T_mev,muB_mev,muQ_mev,"
             "ux,uy,uz,aniso_stretch,shear_xy,baryons_converted,clusters_formed,back_emitted\n";
        for (const auto& r : records_) {
            f << r.step << "," << r.cell_id << "," << r.t_fm << ","
              << r.x_fm << "," << r.y_fm << "," << r.z_fm << ","
              << r.nB_eckart_fm3 << "," << r.e_rest_mev_per_b << ","
              << r.T_mev << "," << r.muB_mev << "," << r.muQ_mev << ","
              << r.ux << "," << r.uy << "," << r.uz << ","
              << r.aniso_stretch << "," << r.shear_xy << ","
              << r.baryons_converted << "," << r.clusters_formed << "," << r.back_emitted << "\n";
        }
    }

    int total_cells_frozen() const { return static_cast<int>(records_.size()); }
    long long total_baryons_converted() const { return total_baryons_converted_; }
    long long total_clusters_formed() const { return total_clusters_formed_; }
    long long reabsorbed_nucleons() const { return reabsorbed_nucleons_; }
    long long remelted_clusters() const { return remelted_clusters_; }
    long long back_emitted_total() const { return back_emitted_total_; }
    long long thinned_oversamples() const { return thinned_oversamples_; }

private:
    FreezeoutConfig cfg_;
    GridConfig gcfg_;
    HcgfGpuWorkspace gpu_ws_;
    std::vector<double> peak_nb_, prev_nb_, dnb_dt_vec_;
    std::vector<std::vector<std::size_t>> dense_nucleons_, back_clusters_, cell_baryons_;
    std::vector<int> touched_dn_, touched_bc_, touched_cb_;
    std::vector<HostParticle> next_p_;
    std::vector<std::uint8_t> h_cell_mask_;
#if TRANSPORT_HAS_CUDA
    DeviceBuffer<std::uint8_t> d_cell_mask_;
    DeviceBuffer<int> d_cand_cnt_;
    DeviceBuffer<float> d_nb_tmp_;
    DeviceBuffer<fo_detail::DevCandParticle> d_cands_;
    std::vector<fo_detail::DevCandParticle> h_cands_;
#endif
    double prev_t_fm_ = -1.0;
    std::vector<FreezeoutCellRecord> records_;
    long long total_baryons_converted_ = 0, total_clusters_formed_ = 0;
    long long reabsorbed_nucleons_ = 0, remelted_clusters_ = 0;
    long long back_emitted_total_ = 0, thinned_oversamples_ = 0;
};

}  // namespace transport
