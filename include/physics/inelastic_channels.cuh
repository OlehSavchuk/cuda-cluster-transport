#pragma once

#include <cmath>
#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/kinematics.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"

namespace transport {

enum class InelasticModel : int {
    HuberAichelin = 0,       // Huber & Aichelin, Nucl. Phys. A 573, 587 (1994) OBE NN <-> NDelta + cosh(b cos theta)
    TmepOno2019 = 1,         // TMEP Ono et al., Phys. Rev. C 100, 044617 (2019) box benchmark NN <-> NDelta
    ParametricFormFactor = 2 // Legacy rational form-factor parametrization
};

// Reversible 2 <-> 2 inelastic channel a + b <-> c + d parameterized by symmetric reduced strength
struct BinaryInelasticChannel {
    int a, b, c, d;
    Real strength_fm2_gev2;
    Real inv_form_scale_gev2;
};

constexpr int NUM_INELASTIC_2TO2_CHANNELS = 82;

#define TR_CH_ROW(A, B, C, D, S, F) \
    {A, B, C, D, static_cast<Real>(S), static_cast<Real>(1.0 / (F))}

#define TR_INEL_TABLE_INIT { \
    TR_CH_ROW(PROTON,   TRITON,   NEUTRON,  HELION,   18.0, 1.5), \
    TR_CH_ROW(DEUTERON, DEUTERON, PROTON,   TRITON,   22.0, 1.8), \
    TR_CH_ROW(DEUTERON, DEUTERON, NEUTRON,  HELION,   22.0, 1.8), \
    TR_CH_ROW(DEUTERON, TRITON,   NEUTRON,  ALPHA,    36.0, 2.0), \
    TR_CH_ROW(DEUTERON, HELION,   PROTON,   ALPHA,    36.0, 2.0), \
    TR_CH_ROW(TRITON,   HELION,   DEUTERON, ALPHA,    24.0, 2.2), \
    TR_CH_ROW(PROTON,   DEUTERON, PROTON,   D_STAR_PN, 48.0, 1.2), \
    TR_CH_ROW(PROTON,   DEUTERON, NEUTRON,  D_STAR_PP, 48.0, 1.2), \
    TR_CH_ROW(NEUTRON,  DEUTERON, NEUTRON,  D_STAR_PN, 48.0, 1.2), \
    TR_CH_ROW(NEUTRON,  DEUTERON, PROTON,   D_STAR_NN, 48.0, 1.2), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2021, 16.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2101, 14.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2184, 12.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2333, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2364, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2425, 11.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2528, 11.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2595, 11.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2640, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2742, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2797, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2831, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2837, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2839, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2864, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2867, 10.0, 2.0), \
    TR_CH_ROW(PROTON, ALPHA, PROTON, HE4_2989, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2021, 16.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2101, 14.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2184, 12.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2333, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2364, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2425, 11.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2528, 11.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2595, 11.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2640, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2742, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2797, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2831, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2837, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2839, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2864, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2867, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, NEUTRON, HE4_2989, 10.0, 2.0), \
    TR_CH_ROW(NEUTRON, ALPHA, PROTON,  H4_RES,   12.0, 2.0), \
    TR_CH_ROW(PROTON,  ALPHA, NEUTRON, LI4_RES,  12.0, 2.0), \
    TR_CH_ROW(PROTON,  PROTON,  NEUTRON, DELTA_PLUSPLUS, 6.3, 1.4), \
    TR_CH_ROW(PROTON,  PROTON,  PROTON,  DELTA_PLUS,     2.1, 1.4), \
    TR_CH_ROW(PROTON,  NEUTRON, PROTON,  DELTA_ZERO,     2.1, 1.4), \
    TR_CH_ROW(PROTON,  NEUTRON, NEUTRON, DELTA_PLUS,     2.1, 1.4), \
    TR_CH_ROW(NEUTRON, NEUTRON, PROTON,  DELTA_MINUS,    6.3, 1.4), \
    TR_CH_ROW(NEUTRON, NEUTRON, NEUTRON, DELTA_ZERO,     2.1, 1.4), \
    TR_CH_ROW(PROTON,  PROTON,  DEUTERON, PION_PLUS,     1.8, 0.6), \
    TR_CH_ROW(PROTON,  NEUTRON, DEUTERON, PION_ZERO,     0.9, 0.6), \
    TR_CH_ROW(NEUTRON, NEUTRON, DEUTERON, PION_MINUS,    1.8, 0.6), \
    TR_CH_ROW(PION_MINUS, PROTON,  PION_ZERO, NEUTRON,   1.2, 0.8), \
    TR_CH_ROW(PION_PLUS,  NEUTRON, PION_ZERO, PROTON,    1.2, 0.8), \
    TR_CH_ROW(TRITON,  ALPHA,  NEUTRON, LI6_GS,  24.0, 2.0), \
    TR_CH_ROW(HELION,  ALPHA,  PROTON,  LI6_GS,  24.0, 2.0), \
    TR_CH_ROW(TRITON,  ALPHA,  PROTON,  HE6_GS,  18.0, 2.0), \
    TR_CH_ROW(PROTON,  LI6_GS, PROTON,  LI6_219, 32.0, 1.5), \
    TR_CH_ROW(NEUTRON, LI6_GS, NEUTRON, LI6_219, 32.0, 1.5), \
    TR_CH_ROW(PROTON,  PROTON,  DELTA_ZERO,  DELTA_PLUSPLUS, 3.6, 1.6), \
    TR_CH_ROW(PROTON,  PROTON,  DELTA_PLUS,  DELTA_PLUS,     2.4, 1.6), \
    TR_CH_ROW(PROTON,  NEUTRON, DELTA_MINUS, DELTA_PLUSPLUS, 5.4, 1.6), \
    TR_CH_ROW(PROTON,  NEUTRON, DELTA_ZERO,  DELTA_PLUS,     3.0, 1.6), \
    TR_CH_ROW(NEUTRON, NEUTRON, DELTA_MINUS, DELTA_PLUS,     3.6, 1.6), \
    TR_CH_ROW(NEUTRON, NEUTRON, DELTA_ZERO,  DELTA_ZERO,     2.4, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_PLUSPLUS, DELTA_PLUS,  DELTA_PLUSPLUS, 9.0, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_PLUS,     DELTA_ZERO,  DELTA_PLUSPLUS, 7.5, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_PLUS,     DELTA_PLUS,  DELTA_PLUS,     0.5, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_ZERO,     DELTA_MINUS, DELTA_PLUSPLUS, 4.5, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_ZERO,     DELTA_ZERO,  DELTA_PLUS,     2.5, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_MINUS,    DELTA_MINUS, DELTA_PLUS,     4.5, 1.6), \
    TR_CH_ROW(PROTON,  DELTA_MINUS,    DELTA_ZERO,  DELTA_ZERO,     1.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_PLUSPLUS, DELTA_ZERO,  DELTA_PLUSPLUS, 4.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_PLUSPLUS, DELTA_PLUS,  DELTA_PLUS,     1.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_PLUS,     DELTA_MINUS, DELTA_PLUSPLUS, 4.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_PLUS,     DELTA_ZERO,  DELTA_PLUS,     2.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_ZERO,     DELTA_MINUS, DELTA_PLUS,     7.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_ZERO,     DELTA_ZERO,  DELTA_ZERO,     0.5, 1.6), \
    TR_CH_ROW(NEUTRON, DELTA_MINUS,    DELTA_MINUS, DELTA_ZERO,     9.0, 1.6)  \
}

inline constexpr BinaryInelasticChannel kHostInelasticTable[NUM_INELASTIC_2TO2_CHANNELS] = TR_INEL_TABLE_INIT;
#if TRANSPORT_HAS_CUDA
static __device__ __constant__ const BinaryInelasticChannel kDevInelasticTable[NUM_INELASTIC_2TO2_CHANNELS] = TR_INEL_TABLE_INIT;
#endif
#undef TR_CH_ROW
#undef TR_INEL_TABLE_INIT

HD_INLINE constexpr BinaryInelasticChannel get_inelastic_2to2_channel(int idx) {
#if defined(__CUDA_ARCH__)
    return kDevInelasticTable[idx];
#else
    return kHostInelasticTable[idx];
#endif
}

HD_INLINE constexpr bool is_nn_ndelta_channel(int ch_idx) {
    return ch_idx >= 46 && ch_idx <= 51;
}

HD_INLINE constexpr bool is_nn_deltadelta_channel(int ch_idx) {
    return ch_idx >= 62 && ch_idx <= 67;
}

HD_INLINE constexpr bool is_ndelta_deltadelta_channel(int ch_idx) {
    return ch_idx >= 68 && ch_idx <= 81;
}

HD_INLINE constexpr bool is_delta_delta_channel(int ch_idx) {
    return ch_idx >= 62 && ch_idx <= 81;
}

HD_INLINE constexpr bool is_obe_delta_channel(int ch_idx) {
    return is_nn_ndelta_channel(ch_idx) || is_delta_delta_channel(ch_idx);
}

HD_INLINE constexpr bool channel_involves_nuclear_cluster(int ch_idx) {
    return (ch_idx <= 45) || (ch_idx >= 52 && ch_idx <= 54) || (ch_idx >= 57 && ch_idx <= 61);
}

HD_INLINE bool match_inelastic_2to2_channel(int ch_idx, int id1, int id2, int& out_id3, int& out_id4) {
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    bool matched = false;
    if ((id1 == ch.a && id2 == ch.b) || (id1 == ch.b && id2 == ch.a)) {
        out_id3 = ch.c; out_id4 = ch.d;
        matched = true;
    } else if ((id1 == ch.c && id2 == ch.d) || (id1 == ch.d && id2 == ch.c)) {
        out_id3 = ch.a; out_id4 = ch.b;
        matched = true;
    }
    if (matched) {
        const int b1 = get_species_info(id1).baryon_num, b2 = get_species_info(id2).baryon_num;
        const int b3 = get_species_info(out_id3).baryon_num, b4 = get_species_info(out_id4).baryon_num;
        if ((b1 - b2) * (b3 - b4) < 0) {
            const int tmp = out_id3; out_id3 = out_id4; out_id4 = tmp;
        }
    }
    return matched;
}

// Huber & Aichelin, Nucl. Phys. A 573, 587 (1994) OBE NN -> NDelta(1232) cross section [mb]
// Exact I=1 -> 3/2 Clebsch-Gordan weights: 3/4 for pp->nDelta++, nn->pDelta-; 1/4 for pp->pDelta+, pn->pDelta0, pn->nDelta+, nn->nDelta0
HD_INLINE Real huber_aichelin_nn_ndelta_mb(int ch_idx, Real sqrt_s) {
    if (!is_nn_ndelta_channel(ch_idx)) return Real(0);
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    const Real m_th = static_cast<Real>(get_species_info(ch.c).pole_mass_gev) + resonance_min_mass(ch.d);
    if (sqrt_s <= m_th) return Real(0);
    const Real x = sqrt_s - m_th;
    const Real x2 = x * x;
    const Real f_th = x / std::sqrt(x2 + Real(0.024 * 0.024));
    const Real sig_34_mb = (Real(27.0) * x2 * f_th) / (Real(0.0135) + x2 + Real(0.55) * x2 * x * std::sqrt(x));
    const Real cg_scale = (ch_idx == 46 || ch_idx == 50) ? Real(1) : Real(1.0 / 3.0);
    return cg_scale * sig_34_mb;
}

// TMEP Ono et al., Phys. Rev. C 100, 044617 (2019) Eq. (5) NN -> NDelta(1232) cross section [mb]
HD_INLINE Real tmep_ono_nn_ndelta_mb(int ch_idx, Real sqrt_s) {
    if (!is_nn_ndelta_channel(ch_idx)) return Real(0);
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    const Real m_th = static_cast<Real>(get_species_info(ch.c).pole_mass_gev) + resonance_min_mass(ch.d);
    if (sqrt_s <= m_th) return Real(0);
    const Real x = sqrt_s - m_th, x2 = x * x;
    const Real sig_I1_mb = (Real(20.0) * x2) / (Real(0.015) + x2);
    const Real cg_w = (ch_idx == 46 || ch_idx == 50) ? Real(0.75) : Real(0.25);
    return cg_w * sig_I1_mb;
}

// Huber & Aichelin, Nucl. Phys. A 573, 587 (1994) OBE NN -> Delta(1232) Delta(1232) cross section [mb]
// Exact SU(2) OBE isovector (T_1 . T_2) Clebsch-Gordan weights relative to sigma_pp->DD_tot:
//   pp -> D0 D++ : 3/5,  pp -> D+ D+ : 2/5  (sum_pp = 1.0)
//   pn -> D- D++ : 9/10, pn -> D0 D+ : 1/2  (sum_pn = 1.4)
//   nn -> D- D+  : 3/5,  nn -> D0 D0 : 2/5  (sum_nn = 1.0)
HD_INLINE Real huber_aichelin_nn_deltadelta_mb(int ch_idx, Real sqrt_s) {
    if (!is_nn_deltadelta_channel(ch_idx)) return Real(0);
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    const Real m_th = resonance_min_mass(ch.c) + resonance_min_mass(ch.d);
    if (sqrt_s <= m_th + Real(0.002)) return Real(0);
    const Real x = sqrt_s - m_th;
    const Real x2 = x * x;
    const Real r = x2 / (x2 + Real(0.26 * 0.26));
    const Real f_dd = r * std::sqrt(r) * std::sqrt(std::sqrt(r)); // r^{1.75} -> x^{3.5} at threshold
    const Real sig_pp_tot_mb = (Real(10.5) * x2 * f_dd) /
                               (Real(0.12) + x2 + Real(0.22) * x2 * x * std::sqrt(x));
    constexpr Real kNNDDWeights[6] = {
        Real(0.6), Real(0.4), Real(0.9), Real(0.5), Real(0.6), Real(0.4)
    };
    return kNNDDWeights[ch_idx - 62] * sig_pp_tot_mb;
}

// Huber & Aichelin, Nucl. Phys. A 573, 587 (1994) OBE N Delta(1232) -> Delta(1232) Delta(1232) cross section [mb]
// Exact SU(2) OBE (S_{N->Delta} . T_{Delta->Delta}) Clebsch-Gordan weights N_ch / 18 relative to p + D++ -> D+ + D++:
//   pD++: {18};  pD+: {15, 1};  pD0: {9, 5};  pD-: {9, 3};
//   nD++: {9, 3}; nD+: {9, 5};  nD0: {15, 1}; nD-: {18}
HD_INLINE Real huber_aichelin_ndelta_deltadelta_mb(int ch_idx, Real sqrt_s) {
    if (!is_ndelta_deltadelta_channel(ch_idx)) return Real(0);
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    const Real m_th = resonance_min_mass(ch.c) + resonance_min_mass(ch.d);
    if (sqrt_s <= m_th + Real(0.002)) return Real(0);
    const Real x = sqrt_s - m_th;
    const Real x2 = x * x;
    const Real r = x2 / (x2 + Real(0.22 * 0.22));
    const Real f_dd = r * std::sqrt(r) * std::sqrt(std::sqrt(r));
    const Real sig_ref_mb = (Real(24.0) * x2 * f_dd) /
                            (Real(0.075) + x2 + Real(0.35) * x2 * x * std::sqrt(x));
    constexpr int kNDDDNum18[14] = {18, 15, 1, 9, 5, 9, 3, 9, 3, 9, 5, 15, 1, 18};
    return (static_cast<Real>(kNDDDNum18[ch_idx - 68]) / Real(18)) * sig_ref_mb;
}

// Huber & Aichelin (1994) Table II CM angular slope b(sqrt_s) in dsigma/dOmega ~ cosh(b(sqrt_s) cos theta)
HD_INLINE Real huber_aichelin_inelastic_slope_b(Real sqrt_s) {
    if (sqrt_s <= Real(2.135)) return Real(0);
    const Real ds = sqrt_s - Real(2.135);
    return (Real(9.2) * std::pow(ds, Real(1.15))) / (Real(0.30) + std::pow(ds, Real(0.85)));
}

HD_INLINE Real huber_aichelin_deltadelta_slope_b(Real sqrt_s) {
    if (sqrt_s <= Real(2.380)) return Real(0);
    const Real ds = sqrt_s - Real(2.380);
    return (Real(6.8) * std::pow(ds, Real(1.15))) / (Real(0.35) + std::pow(ds, Real(0.85)));
}

HD_INLINE void sample_inelastic_angles(int ch_idx, Real sqrt_s, InelasticModel model, AngularMode ang_mode,
                                       PhiloxRng& rng, Real& cos_theta, Real& phi) {
    phi = static_cast<Real>(phys::TWO_PI) * rng.uniform_real();
    if (ang_mode == AngularMode::Isotropic || model != InelasticModel::HuberAichelin || !is_obe_delta_channel(ch_idx)) {
        cos_theta = Real(1) - Real(2) * rng.uniform_real();
        return;
    }
    const Real b = is_nn_ndelta_channel(ch_idx)
        ? huber_aichelin_inelastic_slope_b(sqrt_s)
        : huber_aichelin_deltadelta_slope_b(sqrt_s);
    const Real u = rng.uniform_real();
    if (b < Real(1.0e-4)) {
        cos_theta = Real(1) - Real(2) * u;
        return;
    }
    if (b > Real(35.0)) {
        cos_theta = Real(1) + std::log(Real(1) - u) / b;
        if (cos_theta < Real(-1)) cos_theta = Real(-1);
    } else {
        cos_theta = Real(1) + std::log(Real(1) + u * std::expm1(Real(-2) * b)) / b;
    }
    if (rng.uniform_real() < Real(0.5)) cos_theta = -cos_theta;
}

HD_FUNC Real inelastic_2to2_sigma_sym_fm2(int ch_idx, Real sqrt_s_sym, Real scale_factor,
                                          InelasticModel model, const SpectralNormTable& norms) {
    const BinaryInelasticChannel ch = get_inelastic_2to2_channel(ch_idx);
    if (is_nn_ndelta_channel(ch_idx) && model != InelasticModel::ParametricFormFactor) {
        const Real sig_mb = (model == InelasticModel::TmepOno2019)
            ? tmep_ono_nn_ndelta_mb(ch_idx, sqrt_s_sym)
            : huber_aichelin_nn_ndelta_mb(ch_idx, sqrt_s_sym);
        if (sig_mb <= Real(0)) return Real(0);
        const Real ma = static_cast<Real>(get_species_info(ch.a).pole_mass_gev);
        const Real mb = static_cast<Real>(get_species_info(ch.b).pole_mass_gev);
        const Real mc = static_cast<Real>(get_species_info(ch.c).pole_mass_gev);
        const Real p_nn = two_body_p_cm(sqrt_s_sym, ma, mb);
        const Real i_nd = phase_space_spectral_integral(ch.d, sqrt_s_sym, mc, norms);
        if (p_nn <= Real(0) || i_nd <= Real(1.0e-12)) return Real(0);
        const Real s = sqrt_s_sym * sqrt_s_sym;
        const Real sym_raw = scale_factor * (sig_mb * static_cast<Real>(phys::MB_TO_FM2)) *
                             (s * p_nn) / (Real(8) * i_nd);
        return (sym_raw < Real(250)) ? sym_raw : Real(250);
    }
    if (is_delta_delta_channel(ch_idx)) {
        if (model == InelasticModel::TmepOno2019) return Real(0);
        if (model == InelasticModel::HuberAichelin) {
            const bool is_nn_dd = is_nn_deltadelta_channel(ch_idx);
            const Real sig_mb = is_nn_dd
                ? huber_aichelin_nn_deltadelta_mb(ch_idx, sqrt_s_sym)
                : huber_aichelin_ndelta_deltadelta_mb(ch_idx, sqrt_s_sym);
            if (sig_mb <= Real(0)) return Real(0);
            const Real ma = static_cast<Real>(get_species_info(ch.a).pole_mass_gev);
            const Real p_in_eff = is_nn_dd
                ? two_body_p_cm(sqrt_s_sym, ma, static_cast<Real>(get_species_info(ch.b).pole_mass_gev))
                : phase_space_spectral_integral(ch.b, sqrt_s_sym, ma, norms);
            const Real i_dd = double_delta_phase_space_integral(ch.c, ch.d, sqrt_s_sym, norms);
            if (p_in_eff <= Real(0) || i_dd <= Real(0)) return Real(0);
            const Real s = sqrt_s_sym * sqrt_s_sym;
            const Real S_cd = (ch.c == ch.d) ? Real(2) : Real(1);
            const Real sym_raw = scale_factor * (sig_mb * static_cast<Real>(phys::MB_TO_FM2)) *
                                 (S_cd * s * p_in_eff) / (Real(16) * i_dd);
            return (sym_raw < Real(250)) ? sym_raw : Real(250);
        }
    }
    const Real m_ab = get_species_info(ch.a).pole_mass_gev + get_species_info(ch.b).pole_mass_gev;
    const Real m_cd_min = resonance_min_mass(ch.c) + resonance_min_mass(ch.d);
    const Real m_th = (m_ab > m_cd_min) ? m_ab : m_cd_min;
    const Real s = sqrt_s_sym * sqrt_s_sym, s_th = m_th * m_th;
    if (s <= s_th) return Real(0);
    return scale_factor * ch.strength_fm2_gev2 / (Real(1) + (s - s_th) * ch.inv_form_scale_gev2);
}

HD_FUNC Real inelastic_2to2_vmoller_sigma_fm2(int ch_idx, int id1, int id2,
                                              const FourVector& p1, const FourVector& p2,
                                              Real sqrt_s, const SpectralNormTable& norms,
                                              Real scale_factor, int& out_id3, int& out_id4,
                                              InelasticModel model = InelasticModel::HuberAichelin) {
    int out1 = -1, out2 = -1;
    if (!match_inelastic_2to2_channel(ch_idx, id1, id2, out1, out2)) return Real(0);
    out_id3 = out1;
    out_id4 = out2;

    const Real sigma_sym = inelastic_2to2_sigma_sym_fm2(ch_idx, sqrt_s, scale_factor, model, norms);
    if (sigma_sym <= Real(0)) return Real(0);

    const SpeciesInfo sp_out1 = get_species_info(out1);
    const SpeciesInfo sp_out2 = get_species_info(out2);

    Real p_out_eff = Real(0);
    if (!sp_out1.is_excited && !sp_out2.is_excited) {
        p_out_eff = two_body_p_cm(sqrt_s, sp_out1.pole_mass_gev, sp_out2.pole_mass_gev);
    } else if (!sp_out1.is_excited && sp_out2.is_excited) {
        p_out_eff = phase_space_spectral_integral(out2, sqrt_s, sp_out1.pole_mass_gev, norms);
    } else if (sp_out1.is_excited && !sp_out2.is_excited) {
        p_out_eff = phase_space_spectral_integral(out1, sqrt_s, sp_out2.pole_mass_gev, norms);
    } else {
        p_out_eff = double_delta_phase_space_integral(out1, out2, sqrt_s, norms);
    }
    if (p_out_eff <= Real(0)) return Real(0);

    const Real S_out = (out1 == out2) ? Real(2) : Real(1);
    const Real g_out = static_cast<Real>(sp_out1.degeneracy * sp_out2.degeneracy);
    return (g_out / S_out) * p_out_eff * sigma_sym / (sqrt_s * p1.t * p2.t);
}

// Shared Stage-A inelastic channel scanner (returns sum of majorant weights; optionally populates arrays)
HD_FUNC Real scan_inelastic_2to2_majorants(int id1, int id2, const FourVector& p1, const FourVector& p2,
                                           Real sqrt_s, bool enable_clusters, bool use_med_xs,
                                           Real scale_factor, InelasticModel model,
                                           const SpectralNormTable& norms,
                                           int* out_ch = nullptr, int* out_id3 = nullptr,
                                           int* out_id4 = nullptr, Real* out_w = nullptr,
                                           int* out_n = nullptr, int max_keep = 24) {
    if (out_n) *out_n = 0;
    const Real nn_cut = use_med_xs ? Real(1.790) : Real(2.010);
    if (!enable_clusters && id1 <= NEUTRON && id2 <= NEUTRON && sqrt_s <= nn_cut) return Real(0);

    constexpr int HADRON_ONLY_CHS[28] = {
        46, 47, 48, 49, 50, 51, 55, 56,
        62, 63, 64, 65, 66, 67,
        68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81
    };
    const int n_scan = enable_clusters ? NUM_INELASTIC_2TO2_CHANNELS : 28;
    Real w_sum = Real(0);
    int n_kept = 0;
#if defined(__CUDA_ARCH__)
    #pragma unroll 1
#endif
    for (int ci = 0; ci < n_scan; ++ci) {
        const int ch = enable_clusters ? ci : HADRON_ONLY_CHS[ci];
        int o3 = -1, o4 = -1;
        if (!match_inelastic_2to2_channel(ch, id1, id2, o3, o4)) continue;
        Real w = inelastic_2to2_vmoller_sigma_fm2(ch, id1, id2, p1, p2, sqrt_s, norms, scale_factor, o3, o4, model);
        if (use_med_xs) {
            const SpeciesInfo sp3 = get_species_info(o3), sp4 = get_species_info(o4);
            const Real m_th_out = (sp3.is_excited ? resonance_min_mass(o3) : static_cast<Real>(sp3.pole_mass_gev)) +
                                  (sp4.is_excited ? resonance_min_mass(o4) : static_cast<Real>(sp4.pole_mass_gev));
            const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
            const Real m_th_in = (sp1.is_excited ? resonance_min_mass(id1) : static_cast<Real>(sp1.pole_mass_gev)) +
                                 (sp2.is_excited ? resonance_min_mass(id2) : static_cast<Real>(sp2.pole_mass_gev));
            const Real m_th = ((m_th_out > m_th_in) ? m_th_out : m_th_in) + Real(0.020);
            int t3 = -1, t4 = -1;
            const Real wp1 = inelastic_2to2_vmoller_sigma_fm2(ch, id1, id2, p1, p2, sqrt_s + Real(0.11), norms, scale_factor, t3, t4, model);
            const Real wp2 = inelastic_2to2_vmoller_sigma_fm2(ch, id1, id2, p1, p2, sqrt_s + Real(0.22), norms, scale_factor, t3, t4, model);
            const Real s_lo1 = ((sqrt_s - Real(0.05)) > m_th) ? (sqrt_s - Real(0.05)) : m_th;
            const Real s_lo2 = ((sqrt_s - Real(0.11)) > m_th) ? (sqrt_s - Real(0.11)) : m_th;
            const Real wm1 = (sqrt_s > m_th)
                ? inelastic_2to2_vmoller_sigma_fm2(ch, id1, id2, p1, p2, s_lo1, norms, scale_factor, t3, t4, model)
                : Real(0);
            const Real wm2 = (sqrt_s > m_th && s_lo2 < s_lo1 - Real(1.0e-4))
                ? inelastic_2to2_vmoller_sigma_fm2(ch, id1, id2, p1, p2, s_lo2, norms, scale_factor, t3, t4, model)
                : Real(0);
            Real wmax = (wp1 > w) ? wp1 : w;
            if (wp2 > wmax) wmax = wp2;
            if (wm1 > wmax) wmax = wm1;
            if (wm2 > wmax) wmax = wm2;
            // Stage-A majorant safety factor for in-medium threshold shifts & QMD (1 + 0.45*min(2.5,u_med))*jac_ratio <= 1.91
            const Real mig_maj = is_obe_delta_channel(ch) ? Real(2.15) : Real(1.35);
            w = mig_maj * wmax;
        }
        if (w > Real(0)) {
            if (!out_ch || n_kept < max_keep) {
                if (out_ch)  { out_ch[n_kept] = ch; out_id3[n_kept] = o3; out_id4[n_kept] = o4; out_w[n_kept] = w; }
                ++n_kept;
                w_sum += w;
            }
        }
    }
    if (out_n) *out_n = n_kept;
    return w_sum;
}

HD_INLINE Real eval_2to2_elastic_med_weight(Real w_el_vac, Real m1, Real m2,
                                            Real p_cm_vac, Real sqrt_s_vac,
                                            Real q_med, Real jac_ratio) {
    const Real M12_med = std::sqrt(m1 * m1 + q_med * q_med) + std::sqrt(m2 * m2 + q_med * q_med);
    return w_el_vac * (q_med / p_cm_vac) * (sqrt_s_vac / M12_med) * jac_ratio;
}

HD_FUNC Real eval_2to2_inel_med_weight(int out3, int out4, Real m3, Real m4,
                                       Real E1_in, Real E2_in, Real s_avail_sqrt,
                                       Real p_cm_out, Real q_med, Real jac_ratio,
                                       Real sigma_sym_med, const SpectralNormTable& norms) {
    const SpeciesInfo sp3 = get_species_info(out3), sp4 = get_species_info(out4);
    const Real M34_med = std::sqrt(m3 * m3 + q_med * q_med) + std::sqrt(m4 * m4 + q_med * q_med);
    const Real S_out = (out3 == out4) ? Real(2) : Real(1);
    const Real g_out = static_cast<Real>(sp3.degeneracy * sp4.degeneracy);
    if (!sp3.is_excited && !sp4.is_excited) {
        return (g_out / S_out) * (q_med / M34_med) * jac_ratio * sigma_sym_med / (E1_in * E2_in);
    }
    if (p_cm_out <= Real(1.0e-12)) return Real(0);
    const Real ips = (sp3.is_excited && sp4.is_excited)
        ? double_delta_phase_space_integral(out3, out4, s_avail_sqrt, norms)
        : (sp3.is_excited ? phase_space_spectral_integral(out3, s_avail_sqrt, m4, norms)
                          : phase_space_spectral_integral(out4, s_avail_sqrt, m3, norms));
    return (g_out / S_out) * ips * (q_med / p_cm_out) * (Real(1) / M34_med) * jac_ratio * sigma_sym_med / (E1_in * E2_in);
}

}  // namespace transport
