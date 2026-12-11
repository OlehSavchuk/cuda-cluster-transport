#pragma once

#include <cmath>
#include <cstdint>
#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/species.cuh"

namespace transport {

struct DecayBranch {
    int d1 = -1, d2 = -1, L = 0;
    Real br_pole = Real(0);
};

struct ResonanceDecaySpec {
    int n_branches = 0;
    DecayBranch branches[3]{};
};

struct SpectralNormTable {
    static constexpr int DELTA_LUT_N = 96;
    static constexpr double DELTA_S_MIN = 2.010;
    static constexpr double DELTA_S_MAX = 3.650;
    Real norm[NUM_SPECIES];
    float delta_ps_lut[8][DELTA_LUT_N]{};
};

HD_INLINE constexpr ResonanceDecaySpec get_decay_spec(int res_id) {
    switch (res_id) {
        case D_STAR_NN: return {1, {{NEUTRON, NEUTRON, 0, Real(1)}}};
        case D_STAR_PN: return {1, {{PROTON,  NEUTRON, 0, Real(1)}}};
        case D_STAR_PP: return {1, {{PROTON,  PROTON,  0, Real(1)}}};
        case HE4_2021:  return {1, {{PROTON,  TRITON,  0, Real(1)}}};

        case HE4_2101: case HE4_2184: case HE4_2333: case HE4_2364:
            return {2, {{PROTON, TRITON, 1, static_cast<Real>(0.55)}, {NEUTRON, HELION, 1, static_cast<Real>(0.45)}}};

        case HE4_2640: case HE4_2797:
            return {2, {{PROTON, TRITON, 1, static_cast<Real>(0.50)}, {NEUTRON, HELION, 1, static_cast<Real>(0.50)}}};

        case HE4_2425: case HE4_2528: case HE4_2595: case HE4_2837: case HE4_2839: case HE4_2864:
            return {3, {{PROTON, TRITON, 1, static_cast<Real>(0.45)},
                        {NEUTRON, HELION, 1, static_cast<Real>(0.45)},
                        {DEUTERON, DEUTERON, 1, static_cast<Real>(0.10)}}};

        case HE4_2742: case HE4_2867: case HE4_2989:
            return {3, {{PROTON, TRITON, 2, static_cast<Real>(0.40)},
                        {NEUTRON, HELION, 2, static_cast<Real>(0.40)},
                        {DEUTERON, DEUTERON, 0, static_cast<Real>(0.20)}}};

        case HE4_2831:
            return {3, {{PROTON, TRITON, 0, static_cast<Real>(0.45)},
                        {NEUTRON, HELION, 0, static_cast<Real>(0.45)},
                        {DEUTERON, DEUTERON, 2, static_cast<Real>(0.10)}}};

        case H4_RES: case H4_1M_350: case H4_0M_527: case H4_1M_602:
            return {1, {{NEUTRON, TRITON, 1, Real(1)}}};
        case LI4_RES: case LI4_1M_439: case LI4_0M_615: case LI4_1M_692:
            return {1, {{PROTON, HELION, 1, Real(1)}}};

        case H5_GS:    return {1, {{TRITON, D_STAR_NN, 0, Real(1)}}};
        case HE5_GS: case HE5_127: return {1, {{ALPHA, NEUTRON, 1, Real(1)}}};
        case HE5_1684: return {2, {{ALPHA, NEUTRON, 2, static_cast<Real>(0.50)}, {DEUTERON, TRITON, 0, static_cast<Real>(0.50)}}};
        case LI5_GS: case LI5_149: return {1, {{ALPHA, PROTON, 1, Real(1)}}};
        case LI5_1687: return {2, {{ALPHA, PROTON, 2, static_cast<Real>(0.50)}, {DEUTERON, HELION, 0, static_cast<Real>(0.50)}}};

        case H6_GS:   return {1, {{H5_GS,  NEUTRON,   1, Real(1)}}};
        case HE6_180: return {1, {{HE5_GS, NEUTRON,   1, Real(1)}}};
        case LI6_219: case LI6_431: return {1, {{ALPHA, DEUTERON, 2, Real(1)}}};
        case LI6_537: return {1, {{HE5_GS, PROTON,    1, Real(1)}}};
        case LI6_565: return {1, {{ALPHA,  DEUTERON,  0, Real(1)}}};
        case BE6_GS:  return {1, {{ALPHA,  D_STAR_PP, 0, Real(1)}}};
        case BE6_167: return {2, {{LI5_GS, PROTON, 1, static_cast<Real>(0.50)}, {ALPHA, D_STAR_PP, 2, static_cast<Real>(0.50)}}};

        case DELTA_MINUS:    return {1, {{NEUTRON, PION_MINUS, 1, Real(1)}}};
        case DELTA_ZERO:     return {2, {{NEUTRON, PION_ZERO, 1, static_cast<Real>(2.0 / 3.0)},
                                         {PROTON, PION_MINUS, 1, static_cast<Real>(1.0 / 3.0)}}};
        case DELTA_PLUS:     return {2, {{PROTON, PION_ZERO, 1, static_cast<Real>(2.0 / 3.0)},
                                         {NEUTRON, PION_PLUS, 1, static_cast<Real>(1.0 / 3.0)}}};
        case DELTA_PLUSPLUS: return {1, {{PROTON, PION_PLUS, 1, Real(1)}}};
        default:             return {};
    }
}

HD_INLINE Real resonance_min_mass(int res_id) {
    const SpeciesInfo sp = get_species_info(res_id);
    if (!sp.is_excited) return static_cast<Real>(sp.pole_mass_gev);
    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
    Real m_min = Real(1.0e9);
    for (int b = 0; b < dspec.n_branches; ++b) {
        const Real mth = static_cast<Real>(get_species_info(dspec.branches[b].d1).pole_mass_gev +
                                           get_species_info(dspec.branches[b].d2).pole_mass_gev);
        if (mth < m_min) m_min = mth;
    }
    return m_min;
}

HD_INLINE Real resonance_max_mass(int res_id) {
    const SpeciesInfo sp = get_species_info(res_id);
    if (!sp.is_excited) return sp.pole_mass_gev;
    const Real span = (Real(10) * sp.width_gev > Real(0.120)) ? (Real(10) * sp.width_gev) : Real(0.120);
    return sp.pole_mass_gev + span;
}

HD_INLINE Real blatt_weisskopf_sq(int L, Real q_gev) {
    constexpr Real INV_LAM2 = Real(1.0 / (0.20 * 0.20));
    if (L <= 0) return Real(1);
    const Real x2 = (q_gev * q_gev) * INV_LAM2;
    if (L == 1) return x2 / (Real(1) + x2);
    const Real x4 = x2 * x2;
    return x4 / (Real(9) + Real(3) * x2 + x4);
}

HD_INLINE Real branch_reduced_width_over_q(int res_id, int branch_idx, Real m) {
    const SpeciesInfo sp = get_species_info(res_id);
    const DecayBranch br = get_decay_spec(res_id).branches[branch_idx];
    const Real ma = static_cast<Real>(get_species_info(br.d1).pole_mass_gev);
    const Real mb = static_cast<Real>(get_species_info(br.d2).pole_mass_gev);
    if (m <= ma + mb) return Real(0);

    const Real m0 = static_cast<Real>(sp.pole_mass_gev);
    const Real q0 = two_body_p_cm(m0, ma, mb);
    if (q0 <= Real(1.0e-12)) return Real(0);
    const Real q = two_body_p_cm(m, ma, mb);
    return (static_cast<Real>(sp.width_gev * br.br_pole) / q0) * (m0 / m) *
           (blatt_weisskopf_sq(br.L, q) / blatt_weisskopf_sq(br.L, q0));
}

HD_INLINE Real branch_partial_width_gev(int res_id, int branch_idx, Real m) {
    const DecayBranch br = get_decay_spec(res_id).branches[branch_idx];
    const Real q = two_body_p_cm(m, static_cast<Real>(get_species_info(br.d1).pole_mass_gev),
                                 static_cast<Real>(get_species_info(br.d2).pole_mass_gev));
    return (q > Real(0)) ? (q * branch_reduced_width_over_q(res_id, branch_idx, m)) : Real(0);
}

HD_INLINE Real total_width_gev(int res_id, Real m) {
    if (!get_species_info(res_id).is_excited) return Real(0);
    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
    Real g_tot = Real(0);
    for (int b = 0; b < dspec.n_branches; ++b) g_tot += branch_partial_width_gev(res_id, b, m);
    return g_tot;
}

HD_FUNC Real spectral_function_raw(int res_id, Real m) {
    const SpeciesInfo sp = get_species_info(res_id);
    if (!sp.is_excited || m <= resonance_min_mass(res_id) || m > resonance_max_mass(res_id)) return Real(0);
    const Real g_tot = total_width_gev(res_id, m);
    if (g_tot <= Real(0)) return Real(0);
    const Real m0 = static_cast<Real>(sp.pole_mass_gev);
    const Real dm2 = (m - m0) * (m + m0);
    const Real mg = m * g_tot;
    return static_cast<Real>(2.0 / phys::PI) * (m * mg) / (dm2 * dm2 + mg * mg);
}

HD_INLINE Real spectral_function(int res_id, Real m, const SpectralNormTable& norms) {
    const Real nrm = static_cast<Real>(norms.norm[res_id]);
    return (nrm > Real(0)) ? (spectral_function_raw(res_id, m) / nrm) : Real(0);
}

template <typename T>
HD_FUNC T phase_space_spectral_integral_quad(int res_id, T sqrt_s, T m_spec, const SpectralNormTable& norms) {
    const T m_min = static_cast<T>(resonance_min_mass(res_id));
    const T m_hi_kin = sqrt_s - m_spec;
    constexpr T eps = (sizeof(T) == 4) ? T(1.0e-6) : static_cast<T>(1.0e-9);
    if (m_hi_kin <= m_min + eps) return T(0);

    const T m_max = static_cast<T>(resonance_max_mass(res_id));
    const T upper = (m_hi_kin < m_max) ? m_hi_kin : m_max;
    constexpr T gx[4] = {T(0.183434642495649805), T(0.525532409916328986), T(0.796666477413626740), T(0.960289856497536232)};
    constexpr T gw[4] = {T(0.362683783378361983), T(0.313706645877887287), T(0.222381034453374471), T(0.101228536290376259)};

    const T m0 = static_cast<T>(get_species_info(res_id).pole_mass_gev);
    const T split = (m0 > m_min + T(1.0e-5) && m0 < upper - T(1.0e-5)) ? m0 : (T(0.5) * (m_min + upper));
    const T segs[3] = {m_min, split, upper};

    T total = T(0);
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const T mid = T(0.5) * (segs[s_idx] + segs[s_idx + 1]);
        const T half = T(0.5) * (segs[s_idx + 1] - segs[s_idx]);
        if (half <= T(0)) continue;
        for (int q = 0; q < 4; ++q) {
            const T m_lo = mid - half * gx[q], m_up = mid + half * gx[q];
            const T f_lo = static_cast<T>(spectral_function(res_id, static_cast<Real>(m_lo), norms)) *
                           static_cast<T>(two_body_p_cm(static_cast<Real>(sqrt_s), static_cast<Real>(m_spec), static_cast<Real>(m_lo)));
            const T f_up = static_cast<T>(spectral_function(res_id, static_cast<Real>(m_up), norms)) *
                           static_cast<T>(two_body_p_cm(static_cast<Real>(sqrt_s), static_cast<Real>(m_spec), static_cast<Real>(m_up)));
            total += half * gw[q] * (f_lo + f_up);
        }
    }
    return total;
}

inline SpectralNormTable compute_spectral_norm_table() {
    SpectralNormTable tbl{};
    constexpr double gl_x[4] = {0.183434642495649805, 0.525532409916328986, 0.796666477413626740, 0.960289856497536232};
    constexpr double gl_w[4] = {0.362683783378361983, 0.313706645877887287, 0.222381034453374471, 0.101228536290376259};

    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (!sp.is_excited) { tbl.norm[id] = Real(1); continue; }
        const double m_min = resonance_min_mass(id), m_max = resonance_max_mass(id), m0 = sp.pole_mass_gev;
        const double w_core = 6.0 * sp.width_gev;
        const double b1 = ((m0 - w_core) > m_min) ? (m0 - w_core) : (0.5 * (m_min + m0));
        const double b2 = (m0 > m_min && m0 < m_max) ? m0 : (0.5 * (m_min + m_max));
        const double b3 = ((m0 + w_core) < m_max) ? (m0 + w_core) : (0.5 * (m0 + m_max));
        const double bounds[5] = {m_min, b1, b2, b3, m_max};

        double sum = 0.0;
        for (int seg = 0; seg < 4; ++seg) {
            constexpr int N_SUB = 96;
            const double a = bounds[seg], b = bounds[seg + 1];
            if (b <= a) continue;
            const double h = (b - a) / N_SUB;
            for (int k = 0; k < N_SUB; ++k) {
                const double mid = a + (k + 0.5) * h, half = 0.5 * h;
                for (int q = 0; q < 4; ++q) {
                    sum += half * gl_w[q] * (spectral_function_raw(id, static_cast<Real>(mid - half * gl_x[q])) +
                                             spectral_function_raw(id, static_cast<Real>(mid + half * gl_x[q])));
                }
            }
        }
        tbl.norm[id] = static_cast<Real>((sum > 0.0) ? sum : 1.0);
    }

    constexpr double ds = (SpectralNormTable::DELTA_S_MAX - SpectralNormTable::DELTA_S_MIN) / (SpectralNormTable::DELTA_LUT_N - 1);
    for (int d = 0; d < 4; ++d) {
        const int res_id = DELTA_MINUS + d;
        for (int k = 0; k < SpectralNormTable::DELTA_LUT_N; ++k) {
            const double sqs = SpectralNormTable::DELTA_S_MIN + k * ds;
            tbl.delta_ps_lut[0 + d][k] = static_cast<float>(phase_space_spectral_integral_quad(res_id, sqs, phys::MASS_PROTON, tbl));
            tbl.delta_ps_lut[4 + d][k] = static_cast<float>(phase_space_spectral_integral_quad(res_id, sqs, phys::MASS_NEUTRON, tbl));
        }
    }
    return tbl;
}

HD_FUNC Real phase_space_spectral_integral(int res_id, Real sqrt_s, Real m_spec, const SpectralNormTable& norms) {
    if (is_delta(res_id) && sqrt_s >= static_cast<Real>(2.095) && sqrt_s <= static_cast<Real>(SpectralNormTable::DELTA_S_MAX)) {
        const int d_idx = res_id - DELTA_MINUS;
        const int n_idx = (std::fabs(m_spec - static_cast<Real>(phys::MASS_PROTON)) < Real(1.0e-4)) ? 0
                        : ((std::fabs(m_spec - static_cast<Real>(phys::MASS_NEUTRON)) < Real(1.0e-4)) ? 4 : -1);
        if (n_idx >= 0 && norms.delta_ps_lut[n_idx + d_idx][SpectralNormTable::DELTA_LUT_N - 1] > 0.0f) {
            constexpr Real inv_ds = static_cast<Real>((SpectralNormTable::DELTA_LUT_N - 1) /
                                                      (SpectralNormTable::DELTA_S_MAX - SpectralNormTable::DELTA_S_MIN));
            const Real u = (sqrt_s - static_cast<Real>(SpectralNormTable::DELTA_S_MIN)) * inv_ds;
            int k = static_cast<int>(u);
            if (k >= SpectralNormTable::DELTA_LUT_N - 1) k = SpectralNormTable::DELTA_LUT_N - 2;
            const float f = static_cast<float>(u) - static_cast<float>(k);
            const float* row = norms.delta_ps_lut[n_idx + d_idx];
            return static_cast<Real>((1.0f - f) * row[k] + f * row[k + 1]);
        }
    }
    return phase_space_spectral_integral_quad<Real>(res_id, sqrt_s, m_spec, norms);
}

HD_INLINE Real eval_1to2_decay_branch_weights(int res_id, Real m_R, bool use_med_xs,
                                              const ResonanceDecaySpec& dspec, Real br_w[3]) {
    Real br_sum = Real(0);
    for (int b = 0; b < dspec.n_branches; ++b) {
        const Real g0 = branch_partial_width_gev(res_id, b, m_R);
        if (use_med_xs) {
            const Real gp1 = branch_partial_width_gev(res_id, b, m_R + Real(0.10));
            const Real gp2 = branch_partial_width_gev(res_id, b, m_R + Real(0.22));
            Real gmax = (gp1 > g0) ? gp1 : g0;
            if (gp2 > gmax) gmax = gp2;
            br_w[b] = Real(1.25) * gmax;
        } else {
            br_w[b] = g0;
        }
        br_sum += br_w[b];
    }
    return br_sum;
}

HD_INLINE Real eval_1to2_decay_med_weight(int res_id, int branch_idx, Real m_R,
                                          Real ma, Real mb, Real q_med, Real jac_ratio) {
    const Real Mab_med = std::sqrt(ma * ma + q_med * q_med) + std::sqrt(mb * mb + q_med * q_med);
    return branch_partial_width_gev(res_id, branch_idx, Mab_med) * (m_R / Mab_med) * jac_ratio;
}

HD_FUNC Real sample_breit_wigner_2to2_mass(int res_id, Real sqrt_s, Real m_spec, PhiloxRng& rng) {
    const SpeciesInfo sp = get_species_info(res_id);
    if (!sp.is_excited) return static_cast<Real>(sp.pole_mass_gev);

    const Real m_min = resonance_min_mass(res_id);
    const Real m_max_supp = resonance_max_mass(res_id);
    const Real upper = ((sqrt_s - m_spec) < m_max_supp) ? (sqrt_s - m_spec) : m_max_supp;
    if (upper <= m_min + Real(1.0e-6)) return m_min + Real(0.5) * (upper - m_min);

    const Real m0 = static_cast<Real>(sp.pole_mass_gev);
    const Real w0 = m0 * static_cast<Real>(sp.width_gev);
    const Real th_min = std::atan(((m_min - m0) * (m_min + m0)) / w0);
    const Real th_max = std::atan(((upper - m0) * (upper + m0)) / w0);
    const Real p_max = two_body_p_cm(sqrt_s, m_spec, m_min);
    if (p_max <= Real(0)) return Real(0.5) * (m_min + upper);

    constexpr Real INV_RATIO_BOUND = Real(1.0 / 8.5);
    for (int iter = 0; iter < 128; ++iter) {
        const Real th = th_min + (th_max - th_min) * rng.uniform_real();
        const Real m2 = m0 * m0 + w0 * std::tan(th);
        if (m2 <= m_min * m_min || m2 >= upper * upper) continue;
        const Real m = std::sqrt(m2);
        const Real g_tot = total_width_gev(res_id, m);
        if (g_tot <= Real(0)) continue;

        const Real dm2 = (m - m0) * (m + m0);
        const Real mg = m * g_tot;
        const Real bw_ratio = (mg / w0) * ((dm2 * dm2 + w0 * w0) / (dm2 * dm2 + mg * mg));
        const Real pcm_ratio = two_body_p_cm(sqrt_s, m_spec, m) / p_max;
        if (rng.uniform_real() < (bw_ratio * pcm_ratio) * INV_RATIO_BOUND) return m;
    }
    return Real(0.5) * (m_min + upper);
}

HD_FUNC Real formation_in_medium_vmoller_sigma_fm2(int id1, int id2,
                                                   const FourVector& p1, const FourVector& p2,
                                                   Real kin_sqrt_s, Real m_R_formed,
                                                   int res_id, const SpectralNormTable& norms) {
    if (m_R_formed <= resonance_min_mass(res_id) || m_R_formed > resonance_max_mass(res_id)) return Real(0);
    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
    int match_branch = -1;
    for (int b = 0; b < dspec.n_branches; ++b) {
        const int d1 = dspec.branches[b].d1, d2 = dspec.branches[b].d2;
        if ((id1 == d1 && id2 == d2) || (id1 == d2 && id2 == d1)) { match_branch = b; break; }
    }
    if (match_branch < 0) return Real(0);

    const Real A_val = spectral_function(res_id, m_R_formed, norms);
    const Real red_gamma = branch_reduced_width_over_q(res_id, match_branch, kin_sqrt_s);
    if (A_val <= Real(0) || red_gamma <= Real(0)) return Real(0);

    const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2), spR = get_species_info(res_id);
    const Real S_ab = (id1 == id2) ? Real(2) : Real(1);
    const Real spin_factor = static_cast<Real>(spR.degeneracy) / static_cast<Real>(sp1.degeneracy * sp2.degeneracy);
    return (m_R_formed / (p1.t * p2.t)) * S_ab * spin_factor *
           static_cast<Real>(2.0 * phys::PI * phys::PI * phys::HBARC_SQ) * A_val * red_gamma;
}

HD_FUNC Real formation_in_medium_majorant_fm2(int id1, int id2,
                                              const FourVector& p1, const FourVector& p2,
                                              Real kin_sqrt_s, int res_id,
                                              const SpectralNormTable& norms,
                                              Real max_shift_gev = Real(0.22)) {
    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
    int match_branch = -1;
    for (int b = 0; b < dspec.n_branches; ++b) {
        const int d1 = dspec.branches[b].d1, d2 = dspec.branches[b].d2;
        if ((id1 == d1 && id2 == d2) || (id1 == d2 && id2 == d1)) { match_branch = b; break; }
    }
    if (match_branch < 0) return Real(0);
    const Real red_gamma = branch_reduced_width_over_q(res_id, match_branch, kin_sqrt_s);
    if (red_gamma <= Real(0)) return Real(0);

    const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2), spR = get_species_info(res_id);
    const Real m_min = resonance_min_mass(res_id) + Real(1.0e-5);
    const Real m_max = resonance_max_mass(res_id) - Real(1.0e-5);
    Real a = kin_sqrt_s - max_shift_gev;
    Real b = kin_sqrt_s + max_shift_gev;
    if (a < m_min) a = m_min;
    if (b > m_max) b = m_max;
    if (b <= a) return Real(0);

    auto mA = [&](Real m) -> Real {
        return (m > m_min && m < m_max) ? (m * spectral_function(res_id, m, norms)) : Real(0);
    };
    const Real mid = Real(0.5) * (a + b);
    Real peak = mA(a);
    const Real p_mid = mA(mid); if (p_mid > peak) peak = p_mid;
    const Real p_b = mA(b);     if (p_b > peak) peak = p_b;
    const Real m0 = static_cast<Real>(spR.pole_mass_gev);
    if (m0 >= a && m0 <= b) {
        const Real p0 = mA(m0);
        if (p0 > peak) peak = p0;
    }
    if (peak <= Real(0)) return Real(0);

    const Real S_ab = (id1 == id2) ? Real(2) : Real(1);
    const Real spin_factor = static_cast<Real>(spR.degeneracy) / static_cast<Real>(sp1.degeneracy * sp2.degeneracy);
    return Real(1.15) * (peak / (p1.t * p2.t)) * S_ab * spin_factor *
           static_cast<Real>(2.0 * phys::PI * phys::PI * phys::HBARC_SQ) * red_gamma;
}

HD_FUNC Real formation_vmoller_sigma_fm2(int id1, int id2,
                                         const FourVector& p1, const FourVector& p2,
                                         Real sqrt_s, int res_id, const SpectralNormTable& norms) {
    return formation_in_medium_vmoller_sigma_fm2(id1, id2, p1, p2, sqrt_s, sqrt_s, res_id, norms);
}

}  // namespace transport
