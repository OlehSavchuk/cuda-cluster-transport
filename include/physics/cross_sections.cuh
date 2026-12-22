#pragma once

#include <cmath>
#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/species.cuh"

namespace transport {

enum class CrossSectionModel : int {
    ConstantIsotropic = 0,
    ParametricGlauber = 1
};

enum class AngularMode : int {
    Isotropic = 0,
    ForwardDiffractive = 1
};

struct CrossSectionConfig {
    CrossSectionModel model = CrossSectionModel::ParametricGlauber;
    AngularMode angular_mode = AngularMode::ForwardDiffractive;
    double sigma_const_mb = 40.0;
    double sigma_nn_max_mb = 250.0;
    double excited_radius_scale = 1.0;
    double density_screen_nu = 0.0;   // Optional Danielewicz (NPA 673, 375) geometric screening sigma_0 = nu * rho^(-2/3) [fm^2] (0 = off)
    double density_screen_nu_hi = 0.0;// Optional high-p_cm screening scale nu_hi (0 = constant nu; >0: ramps nu -> nu_hi at p_0)
    double density_screen_p0_gev = 0.80; // Transition scale p_0 [GeV/c] for nu(p_cm) ramp
    double gmat_p0_gev = 0.0;         // Optional Brueckner G-matrix Fermi-overlap screening scale p_0 [GeV/c] (0 = off; m* Jacobian handles default med-xs)
    double urqmd_hi_uc = 0.0;         // Transition u_c = rho_c / rho_0 for Danielewicz (low-rho) -> UrQMD (high-rho) interpolation (0 = off)
    double urqmd_hi_power = 4.0;      // Hill exponent n in w_hi(u) = u^n / (u^n + u_c^n)
    double urqmd_hi_max_mb = 55.0;    // UrQMD dense-matter low-p_cm NN elastic cap [mb]
};

HD_INLINE Real eval_urqmd_hi_weight(Real rho_med_fm3, const CrossSectionConfig& cfg) {
    if (cfg.urqmd_hi_uc <= 0.0 || rho_med_fm3 <= Real(1.0e-5)) return Real(0);
    const Real u = rho_med_fm3 * Real(1.0 / 0.160);
    const Real uc = static_cast<Real>(cfg.urqmd_hi_uc);
    const Real p = static_cast<Real>(cfg.urqmd_hi_power);
    const Real un = std::pow(u, p);
    return un / (un + std::pow(uc, p));
}

HD_INLINE Real smoothstep01(Real x) {
    if (x <= Real(0)) return Real(0);
    if (x >= Real(1)) return Real(1);
    return x * x * (Real(3) - Real(2) * x);
}

// NN elastic cross section [mb] bridging S-wave ERE, Kikuchi-Kawai, and Cugnon/PDG fits
HD_INLINE Real sigma_nn_elastic_mb(bool same_isospin, Real gamma_rel, Real sigma_max_mb) {
    using namespace phys;
    constexpr Real mN = static_cast<Real>(MASS_NUCLEON_AVG);
    constexpr Real hc = static_cast<Real>(HBARC);
    constexpr Real pi_r = static_cast<Real>(PI);
    constexpr Real fm2_mb = static_cast<Real>(FM2_TO_MB);
    if (gamma_rel <= Real(1) + Real(1.0e-6)) return sigma_max_mb;

    const Real p_lab = mN * std::sqrt(gamma_rel * gamma_rel - Real(1));
    const Real beta_lab = p_lab / (mN * gamma_rel);
    const Real k_fm = (mN * std::sqrt(Real(0.5) * (gamma_rel - Real(1)))) / hc;

    Real sigma_ere_mb = Real(0);
    if (same_isospin) {
        const Real pt = Real(-1.0 / -18.9) + Real(0.5 * 2.75) * k_fm * k_fm;
        sigma_ere_mb = fm2_mb * (Real(2) * pi_r) / (k_fm * k_fm + pt * pt);
    } else {
        const Real pt_t = Real(-1.0 / 5.424) + Real(0.5 * 1.759) * k_fm * k_fm;
        const Real pt_s = Real(-1.0 / -23.748) + Real(0.5 * 2.750) * k_fm * k_fm;
        sigma_ere_mb = fm2_mb * ((Real(3) * pi_r) / (k_fm * k_fm + pt_t * pt_t) +
                                 pi_r / (k_fm * k_fm + pt_s * pt_s));
    }

    const Real b_c = (beta_lab > Real(0.08)) ? beta_lab : Real(0.08);
    const Real sigma_kk_mb = same_isospin
        ? (Real(10.63) / (b_c * b_c) - Real(29.92) / b_c + Real(42.9))
        : (Real(34.10) / (b_c * b_c) - Real(82.20) / b_c + Real(82.2));

    const Real p_c = (p_lab > Real(0.5)) ? p_lab : Real(0.5);
    const Real sigma_he_mb = same_isospin
        ? (Real(30.9) / std::pow(p_c, Real(0.55)) - Real(20.0) / (p_c * p_c + Real(1.1)) + Real(5.2))
        : (Real(31.5) / std::pow(p_c, Real(0.52)) + Real(5.0));

    const Real w_kk = smoothstep01((k_fm - Real(0.25)) * Real(1.0 / (0.42 - 0.25)));
    const Real w_he = smoothstep01((p_lab - Real(0.70)) * Real(1.0 / (1.00 - 0.70)));
    Real sigma_mb = (Real(1) - w_kk) * sigma_ere_mb + w_kk * sigma_kk_mb;
    sigma_mb = (Real(1) - w_he) * sigma_mb + w_he * sigma_he_mb;
    return (sigma_mb > sigma_max_mb) ? sigma_max_mb : ((sigma_mb < Real(1)) ? Real(1) : sigma_mb);
}

HD_INLINE Real elastic_cross_section_fm2(int id1, int id2,
                                         const PairKinematics& kin,
                                         const CrossSectionConfig& cfg,
                                         Real rho_med_fm3 = Real(0)) {
    using namespace phys;
    constexpr Real mb2fm2 = static_cast<Real>(MB_TO_FM2);
    constexpr Real pi_r = static_cast<Real>(PI);
    if (cfg.model == CrossSectionModel::ConstantIsotropic) {
        return static_cast<Real>(cfg.sigma_const_mb) * mb2fm2;
    }

    const SpeciesInfo sp1 = get_species_info(id1);
    const SpeciesInfo sp2 = get_species_info(id2);
    const int A1 = sp1.baryon_num, A2 = sp2.baryon_num;

    auto eff_r = [&](const SpeciesInfo& s) -> Real {
        return static_cast<Real>(s.rms_radius_fm) * (s.is_excited ? static_cast<Real>(cfg.excited_radius_scale) : Real(1));
    };

    if (A1 == 0 && A2 == 0) return Real(12.0) * mb2fm2;
    if (A1 == 0 || A2 == 0) {
        const SpeciesInfo sp_b = (A1 == 0) ? sp2 : sp1;
        const SpeciesInfo sp_pi = (A1 == 0) ? sp1 : sp2;
        const Real sig_piN = (Real(10.0) / (Real(1) + Real(0.25) * kin.p_cm * kin.p_cm) + Real(2.0)) * mb2fm2;
        if (sp_b.baryon_num == 1) return sig_piN;
        const Real Rb = eff_r(sp_b), Rpi = static_cast<Real>(sp_pi.rms_radius_fm);
        const Real area = pi_r * Real(2.0 / 3.0) * (Rb * Rb + Rpi * Rpi);
        return area * std::log1p((static_cast<Real>(sp_b.baryon_num) * sig_piN) / area);
    }

    const Real sig_max = static_cast<Real>(cfg.sigma_nn_max_mb);
    if (A1 == 1 && A2 == 1) {
        Real sig_fm2 = Real(0);
        if (is_delta(id1) || is_delta(id2)) {
            sig_fm2 = Real(0.5) * (sigma_nn_elastic_mb(true, kin.gamma_rel, sig_max) +
                                   sigma_nn_elastic_mb(false, kin.gamma_rel, sig_max)) * mb2fm2;
        } else {
            sig_fm2 = sigma_nn_elastic_mb(sp1.charge == sp2.charge, kin.gamma_rel, sig_max) * mb2fm2;
        }
        const Real sig_vac_fm2 = sig_fm2;
        if (rho_med_fm3 > Real(1.0e-4)) {
            if (cfg.gmat_p0_gev > 1.0e-4) {
                const Real x_pf = kin.p_cm * static_cast<Real>(1.0 / cfg.gmat_p0_gev);
                const Real x2 = x_pf * x_pf;
                const Real x6 = x2 * x2 * x2;
                const Real u_med = std::min(Real(2.5), rho_med_fm3 / Real(0.16));
                const Real floor_g = Real(1.0) / (Real(1.0) + Real(0.55) * u_med);
                sig_fm2 *= (floor_g + x6) / (Real(1.0) + x6);
            }
            if (cfg.density_screen_nu > 0.0) {
                // Pure Danielewicz (NPA 673, 375) geometric inter-particle spacing ceiling sigma_0 = nu(p_cm) * rho^(-2/3)
                Real nu_eff = static_cast<Real>(cfg.density_screen_nu);
                if (cfg.density_screen_nu_hi > 0.0 && cfg.density_screen_p0_gev > 1.0e-4) {
                    const Real xp = kin.p_cm / static_cast<Real>(cfg.density_screen_p0_gev);
                    const Real x2 = xp * xp;
                    const Real x6 = x2 * x2 * x2;
                    nu_eff += (static_cast<Real>(cfg.density_screen_nu_hi) - nu_eff) * (x6 / (Real(1.0) + x6));
                }
                const Real sig0_fm2 = nu_eff * std::pow(rho_med_fm3, Real(-2.0 / 3.0));
                sig_fm2 = sig0_fm2 * std::tanh(sig_fm2 / sig0_fm2);
            }
            const Real w_hi = eval_urqmd_hi_weight(rho_med_fm3, cfg);
            if (w_hi > Real(0)) {
                const Real sig_urqmd_fm2 = std::min(sig_vac_fm2, static_cast<Real>(cfg.urqmd_hi_max_mb) * mb2fm2);
                sig_fm2 = (Real(1) - w_hi) * sig_fm2 + w_hi * sig_urqmd_fm2;
            }
        }
        return sig_fm2;
    }

    const Real sig_same = sigma_nn_elastic_mb(true, kin.gamma_rel, sig_max) * mb2fm2;
    const Real sig_diff = sigma_nn_elastic_mb(false, kin.gamma_rel, sig_max) * mb2fm2;
    Real Z1 = Real(0), N1 = Real(0), Z2 = Real(0), N2 = Real(0);
    get_effective_pn_weights(id1, Z1, N1);
    get_effective_pn_weights(id2, Z2, N2);

    const Real R1 = eff_r(sp1), R2 = eff_r(sp2);
    const Real area = pi_r * Real(2.0 / 3.0) * (R1 * R1 + R2 * R2);
    const Real ab_sig = (Z1 * Z2 + N1 * N2) * sig_same + (Z1 * N2 + N1 * Z2) * sig_diff;
    return area * std::log1p(ab_sig / area);
}

HD_INLINE void sample_elastic_angles(int id1, int id2,
                                     const PairKinematics& kin,
                                     const CrossSectionConfig& cfg,
                                     PhiloxRng& rng,
                                     Real& cos_theta, Real& phi) {
    using namespace phys;
    phi = static_cast<Real>(TWO_PI) * rng.uniform_real();
    if (cfg.model == CrossSectionModel::ConstantIsotropic || cfg.angular_mode == AngularMode::Isotropic) {
        cos_theta = Real(1) - Real(2) * rng.uniform_real();
        return;
    }

    const SpeciesInfo sp1 = get_species_info(id1);
    const SpeciesInfo sp2 = get_species_info(id2);
    if (sp1.baryon_num == 0 || sp2.baryon_num == 0) {
        cos_theta = Real(1) - Real(2) * rng.uniform_real();
        return;
    }
    // Cugnon / SAID NN elastic t-slope B(p_cm): a = 2 B p_cm^2 -> 0 (S-wave isotropic at threshold),
    // OPE forward/backward peaking at 90-300 MeV, and diffractive B -> 5.7 (GeV/c)^-2 above 0.8 A GeV.
    const Real x_ope = kin.p_cm * Real(1.0 / 0.350);
    const Real x_ope4 = (x_ope * x_ope) * (x_ope * x_ope);
    Real B_gev_inv2 = Real(5.6) + Real(10.5) / (Real(1.0) + x_ope4);
    if (sp1.baryon_num > 1 || sp2.baryon_num > 1) {
        const Real R1 = static_cast<Real>(sp1.rms_radius_fm) * (sp1.is_excited ? static_cast<Real>(cfg.excited_radius_scale) : Real(1));
        const Real R2 = static_cast<Real>(sp2.rms_radius_fm) * (sp2.is_excited ? static_cast<Real>(cfg.excited_radius_scale) : Real(1));
        B_gev_inv2 += (R1 * R1 + R2 * R2) * static_cast<Real>(1.0 / (3.0 * HBARC_SQ));
    }

    const Real a = Real(2) * B_gev_inv2 * kin.p_cm * kin.p_cm;
    const Real u = rng.uniform_real();
    if (a < Real(1.0e-4)) {
        cos_theta = Real(1) - Real(2) * u;
    } else if (a > Real(40.0)) {
        cos_theta = Real(1) + std::log(Real(1) - u) / a;
        if (cos_theta < Real(-1)) cos_theta = Real(-1);
    } else {
        cos_theta = Real(1) + std::log(Real(1) + u * std::expm1(Real(-2) * a)) / a;
    }

    const bool sym_baryon1 = (sp1.baryon_num == 1 && sp2.baryon_num == 1);
    if ((id1 == id2 || sym_baryon1) && rng.uniform_real() < Real(0.5)) {
        cos_theta = -cos_theta;
    }
}

}  // namespace transport
