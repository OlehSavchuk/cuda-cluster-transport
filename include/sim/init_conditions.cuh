#pragma once

#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/grid.cuh"
#include "sim/particles.cuh"

namespace transport {

// Relativistic Maxwell-Juttner 4-momentum sampler using a 4-Gamma mixture envelope
HD_INLINE FourVector sample_maxwell_juttner(double mass, double T_gev, PhiloxRng& rng) {
    using namespace phys;
    if (T_gev <= 1.0e-12) return FourVector{mass, 0.0, 0.0, 0.0};

    constexpr double SQRT_PI = 1.7724538509055160273;
    const double rt_2m = ::sqrt(2.0 * mass);
    const double t15 = T_gev * ::sqrt(T_gev), t20 = T_gev * T_gev;
    const double w0 = mass * rt_2m * (0.5 * SQRT_PI) * t15;
    const double w1 = mass * t20;
    const double w2 = rt_2m * (0.75 * SQRT_PI) * t20 * ::sqrt(T_gev);
    const double w3 = 2.0 * t20 * T_gev;
    const double w_sum = w0 + w1 + w2 + w3;

    double K = 0.0;
    while (true) {
        const double sel = w_sum * rng.uniform();
        double y = 0.0;
        if (sel < w0) {
            const double z = rng.normal();
            y = 0.5 * z * z - ::log(rng.uniform());
        } else if (sel < w0 + w1) {
            y = -::log(rng.uniform()) - ::log(rng.uniform());
        } else if (sel < w0 + w1 + w2) {
            const double z = rng.normal();
            y = 0.5 * z * z - ::log(rng.uniform()) - ::log(rng.uniform());
        } else {
            y = -::log(rng.uniform()) - ::log(rng.uniform()) - ::log(rng.uniform());
        }
        K = T_gev * y;
        const double denom = rt_2m * ::sqrt(K) + K;
        if (denom > 0.0 && rng.uniform() < ::sqrt(K * (K + 2.0 * mass)) / denom) break;
    }

    const double p_mag = ::sqrt(K * (K + 2.0 * mass));
    const double cos_th = 1.0 - 2.0 * rng.uniform();
    const double s2 = 1.0 - cos_th * cos_th;
    const double sin_th = ::sqrt((s2 > 0.0) ? s2 : 0.0);
    const double phi = TWO_PI * rng.uniform();
    return FourVector{mass + K, p_mag * sin_th * ::cos(phi), p_mag * sin_th * ::sin(phi), p_mag * cos_th};
}

inline double fixed_mass_mj_density_fm3(double m, int degeneracy, double T_gev, double mu_gev) {
    using namespace phys;
    const double fugacity_arg = (mu_gev - m) / T_gev;
    if (fugacity_arg < -500.0) return 0.0;

    constexpr int N_PTS = 96;
    constexpr double S_MAX = 7.5, ds = S_MAX / N_PTS;
    double integral = 0.0;
    for (int j = 0; j < N_PTS; ++j) {
        const double s = (j + 0.5) * ds, u = s * s, K = T_gev * u;
        integral += (2.0 * s) * std::sqrt(K * (K + 2.0 * m)) * (m + K) * std::exp(-u) * ds;
    }
    const double pref = static_cast<double>(degeneracy) / (2.0 * PI * PI * HBARC * HBARC * HBARC);
    return pref * T_gev * integral * std::exp(fugacity_arg);
}

inline double equilibrium_density_fm3(int species_id, double T_gev, double mu_B_gev, double mu_Q_gev,
                                      bool use_breit_wigner = true, const SpectralNormTable* norms_ptr = nullptr) {
    const SpeciesInfo sp = get_species_info(species_id);
    const double mu = sp.baryon_num * mu_B_gev + sp.charge * mu_Q_gev;
    if (!sp.is_excited || !use_breit_wigner) {
        return fixed_mass_mj_density_fm3(sp.pole_mass_gev, sp.degeneracy, T_gev, mu);
    }

    const SpectralNormTable local_norms = norms_ptr ? (*norms_ptr) : compute_spectral_norm_table();
    const double m_min = resonance_min_mass(species_id), m_max = resonance_max_mass(species_id), m0 = sp.pole_mass_gev;
    const double segs[3] = {m_min, (m0 > m_min && m0 < m_max) ? m0 : 0.5 * (m_min + m_max), m_max};
    constexpr double gx[4] = {0.183434642495649805, 0.525532409916328986, 0.796666477413626740, 0.960289856497536232};
    constexpr double gw[4] = {0.362683783378361983, 0.313706645877887287, 0.222381034453374471, 0.101228536290376259};

    double sum = 0.0;
    for (int s = 0; s < 2; ++s) {
        constexpr int N_SUB = 32;
        const double h = (segs[s + 1] - segs[s]) / N_SUB;
        for (int k = 0; k < N_SUB; ++k) {
            const double mid = segs[s] + (k + 0.5) * h, half = 0.5 * h;
            for (int q = 0; q < 4; ++q) {
                const double m1 = mid - half * gx[q], m2 = mid + half * gx[q];
                sum += half * gw[q] * (spectral_function(species_id, m1, local_norms) * fixed_mass_mj_density_fm3(m1, sp.degeneracy, T_gev, mu) +
                                       spectral_function(species_id, m2, local_norms) * fixed_mass_mj_density_fm3(m2, sp.degeneracy, T_gev, mu));
            }
        }
    }
    return sum;
}

inline double sample_thermal_breit_wigner_mass(int res_id, double T_gev, PhiloxRng& rng) {
    const SpeciesInfo sp = get_species_info(res_id);
    if (!sp.is_excited || T_gev <= 1.0e-7) return sp.pole_mass_gev;

    const double m_min = resonance_min_mass(res_id), m_max = resonance_max_mass(res_id);
    if (m_max <= m_min + 1.0e-8) return m_min + 0.5 * (m_max - m_min);
    const double m0 = sp.pole_mass_gev, gam0 = sp.width_gev, w0 = m0 * gam0;

    auto k2_corr = [T_gev](double m) {
        const double u = T_gev / m;
        return 1.0 + u * (1.875 + u * (0.8203125 - u * 0.3076171875));
    };
    const double inv_k2_min = 1.0 / k2_corr(m_min), inv_m_min = 1.0 / m_min, inv_T = 1.0 / T_gev;

    auto mj_weight = [&](double m) {
        const double mr = m * inv_m_min;
        return (mr * std::sqrt(mr)) * std::exp(-(m - m_min) * inv_T) * (k2_corr(m) * inv_k2_min);
    };
    auto x_width = [&](double m) {
        return (m > m_min) ? ((m * static_cast<double>(total_width_gev(res_id, static_cast<Real>(m)))) / w0) : 0.0;
    };

    double edges[14];
    int ne = 0;
    edges[ne++] = m_min;
    const double lo_top = (m0 < m_max) ? m0 : m_max;
    if (lo_top > m_min + 2.0e-8) {
        constexpr double mults[3] = {8.0, 2.5, 0.7};
        int added_lo = 0;
        for (double mult : mults) {
            const double c = m0 - mult * gam0;
            if (c > edges[ne - 1] + 1.0e-8 && c < lo_top - 1.0e-8) {
                edges[ne++] = c;
                ++added_lo;
            }
        }
        if (added_lo == 0) edges[ne++] = 0.5 * (m_min + lo_top);
        if (lo_top > edges[ne - 1] + 1.0e-8) edges[ne++] = lo_top;
    }
    const double hi_bot = (m0 > m_min) ? m0 : m_min;
    if (m_max > hi_bot + 2.0e-8) {
        const double d_max = m_max - hi_bot;
        const double d_min = std::min(0.7 * gam0, 0.15 * d_max);
        constexpr int N_HI = 6;
        const double ratio = std::pow(d_max / std::max(1.0e-12, d_min), 1.0 / N_HI);
        double step = d_min;
        for (int k = 0; k < N_HI; ++k) {
            const double c = hi_bot + step;
            step *= ratio;
            if (c > edges[ne - 1] + 1.0e-8 && c < m_max - 1.0e-8) edges[ne++] = c;
        }
        if (m_max > edges[ne - 1] + 1.0e-9) edges[ne++] = m_max;
    }
    if (ne < 2) return m0;

    const int nb = ne - 1;
    double u_peak[13], area[13], area_sum = 0.0;
    const double pref = 2.0 / (phys::PI * w0);
    for (int j = 0; j < nb; ++j) {
        const double ma_b = edges[j], mb_b = edges[j + 1];
        const double x_lo = x_width(ma_b), x_hi = x_width(mb_b);
        const double ya = ((ma_b - m0) * (ma_b + m0)) / w0;
        const double yb = ((mb_b - m0) * (mb_b + m0)) / w0;
        const double ymin2 = (ma_b <= m0 && m0 <= mb_b) ? 0.0 : std::min(ya * ya, yb * yb);
        const double x_pk = std::min(x_hi, std::max(x_lo, std::sqrt(ymin2)));
        const double den = ymin2 + x_pk * x_pk;
        const double a_bound = (den > 0.0) ? (pref * mb_b * x_pk / den) : 0.0;
        const double mr_hi = mb_b * inv_m_min;
        const double k2_hi = std::max(k2_corr(ma_b), k2_corr(mb_b)) * inv_k2_min;
        const double mj_bound = (mr_hi * std::sqrt(mr_hi)) * std::exp(-(ma_b - m_min) * inv_T) * k2_hi;
        u_peak[j] = 1.002 * a_bound * mj_bound;
        area[j] = u_peak[j] * (mb_b - ma_b);
        area_sum += area[j];
    }
    if (area_sum <= 0.0) return m0;

    for (int iter = 0; iter < 128; ++iter) {
        const double r = rng.uniform() * area_sum;
        double acc = 0.0;
        int jb = nb - 1;
        for (int j = 0; j < nb; ++j) {
            acc += area[j];
            if (r <= acc) { jb = j; break; }
        }
        if (u_peak[jb] <= 0.0) continue;
        const double m = edges[jb] + rng.uniform() * (edges[jb + 1] - edges[jb]);
        if (m <= m_min || m >= m_max) continue;
        const double f_true = static_cast<double>(spectral_function_raw(res_id, static_cast<Real>(m))) * mj_weight(m);
        if (rng.uniform() * u_peak[jb] < f_true) return m;
    }
    return m0;
}

struct MixtureConfig {
    bool include_nucleons = true;
    bool include_ground_clusters = true;
    bool include_excited_dstar = true;
    bool include_excited_he4 = true;
    bool include_a56_cascade = false;
    bool include_pions = false;
    bool include_deltas = false;
    bool use_breit_wigner = true;
    double cluster_yield_boost = 1.0;
    double excited_yield_boost = 1.0;
};

inline std::vector<double> build_species_densities(double T_gev, double mu_B_gev, double mu_Q_gev, const MixtureConfig& mix) {
    const SpectralNormTable norms = compute_spectral_norm_table();
    std::vector<double> weights(NUM_SPECIES, 0.0);
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (is_pion(id) && !mix.include_pions) continue;
        if (is_delta(id) && !mix.include_deltas) continue;
        if (sp.baryon_num == 1 && !sp.is_excited && !mix.include_nucleons) continue;
        if (sp.baryon_num >= 2 && !sp.is_excited && !mix.include_ground_clusters) continue;
        if (sp.baryon_num == 2 && sp.is_excited && !mix.include_excited_dstar) continue;
        if (sp.baryon_num >= 4 && sp.is_excited && !mix.include_excited_he4) continue;
        if (is_a56_excited(id) && !mix.include_a56_cascade) continue;

        double w = equilibrium_density_fm3(id, T_gev, mu_B_gev, mu_Q_gev, mix.use_breit_wigner, &norms);
        if (sp.baryon_num >= 2) w *= mix.cluster_yield_boost;
        if (sp.is_excited) w *= mix.excited_yield_boost;
        weights[id] = w;
    }
    return weights;
}

inline std::vector<double> build_species_probabilities(double T_gev, double mu_B_gev, double mu_Q_gev, const MixtureConfig& mix) {
    auto weights = build_species_densities(T_gev, mu_B_gev, mu_Q_gev, mix);
    double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    if (sum <= 0.0) { weights[PROTON] = 0.5; weights[NEUTRON] = 0.5; sum = 1.0; }
    for (double& w : weights) w /= sum;
    return weights;
}

inline std::vector<double> build_species_cdf(double T_gev, double mu_B_gev, double mu_Q_gev, const MixtureConfig& mix) {
    const auto probs = build_species_probabilities(T_gev, mu_B_gev, mu_Q_gev, mix);
    std::vector<double> cdf(NUM_SPECIES, 0.0);
    double acc = 0.0;
    for (int i = 0; i < NUM_SPECIES; ++i) { acc += probs[i]; cdf[i] = acc; }
    cdf.back() = 1.0;
    return cdf;
}

inline int grand_canonical_test_particles(const GridConfig& grid, int n_test, double T_gev,
                                          double mu_B_gev, double mu_Q_gev, const MixtureConfig& mix) {
    const auto dens = build_species_densities(T_gev, mu_B_gev, mu_Q_gev, mix);
    const double n_tot = std::accumulate(dens.begin(), dens.end(), 0.0);
    return static_cast<int>(std::llround(static_cast<double>(n_test) * grid.lx() * grid.ly() * grid.lz() * n_tot));
}

inline int sample_species_from_cdf(const std::vector<double>& cdf, PhiloxRng& rng) {
    const double u = rng.uniform();
    for (int id = 0; id < static_cast<int>(cdf.size()); ++id) if (u <= cdf[id]) return id;
    return static_cast<int>(cdf.size()) - 1;
}

inline std::vector<HostParticle> init_box_ensemble(int n_particles, const GridConfig& grid,
                                                   double T_perp_gev, double T_z_gev,
                                                   double mu_B_gev, double mu_Q_gev,
                                                   const MixtureConfig& mix, std::uint64_t seed) {
    const double T_eff = (2.0 * T_perp_gev + T_z_gev) / 3.0;
    const auto cdf = build_species_cdf(T_eff, mu_B_gev, mu_Q_gev, mix);
    std::vector<HostParticle> out(n_particles);

    for (int i = 0; i < n_particles; ++i) {
        PhiloxRng rng(seed, 100ULL, static_cast<std::uint64_t>(i));
        const int sp_id = sample_species_from_cdf(cdf, rng);
        const SpeciesInfo sp = get_species_info(sp_id);
        const double m = (sp.is_excited && mix.use_breit_wigner) ? sample_thermal_breit_wigner_mass(sp_id, T_eff, rng) : sp.pole_mass_gev;

        HostParticle hp{};
        hp.x = grid.xmin + grid.lx() * rng.uniform();
        hp.y = grid.ymin + grid.ly() * rng.uniform();
        hp.z = grid.zmin + grid.lz() * rng.uniform();
        hp.species = sp_id;
        hp.mass = m;
        if (std::fabs(T_perp_gev - T_z_gev) < 1.0e-12) {
            const FourVector p4 = sample_maxwell_juttner(m, T_perp_gev, rng);
            hp.E = p4.t; hp.px = p4.x; hp.py = p4.y; hp.pz = p4.z;
        } else {
            const FourVector pt = sample_maxwell_juttner(m, T_perp_gev, rng);
            const FourVector pl = sample_maxwell_juttner(m, T_z_gev, rng);
            hp.px = pt.x; hp.py = pt.y; hp.pz = pl.z;
            hp.E = std::sqrt(m * m + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }
        out[i] = hp;
    }
    return out;
}

inline std::vector<HostParticle> init_expanding_fireball(int n_particles, double radius_rms_fm, double beta_surface,
                                                         double T_local_gev, double mu_B_gev, double mu_Q_gev,
                                                         const MixtureConfig& mix, std::uint64_t seed) {
    const auto cdf = build_species_cdf(T_local_gev, mu_B_gev, mu_Q_gev, mix);
    const double sigma_r = radius_rms_fm / std::sqrt(3.0);
    std::vector<HostParticle> out(n_particles);

    for (int i = 0; i < n_particles; ++i) {
        PhiloxRng rng(seed, 200ULL, static_cast<std::uint64_t>(i));
        const int sp_id = sample_species_from_cdf(cdf, rng);
        const SpeciesInfo sp = get_species_info(sp_id);
        const double m = (sp.is_excited && mix.use_breit_wigner) ? sample_thermal_breit_wigner_mass(sp_id, T_local_gev, rng) : sp.pole_mass_gev;

        const double x = sigma_r * rng.normal(), y = sigma_r * rng.normal(), z = sigma_r * rng.normal();
        const double r = std::sqrt(x * x + y * y + z * z);
        const double beta_mag = (r > 1.0e-9) ? (beta_surface * std::tanh(r / radius_rms_fm)) : 0.0;
        const double inv_r = (r > 1.0e-9) ? (beta_mag / r) : 0.0;
        const double gamma = 1.0 / std::sqrt(1.0 - beta_mag * beta_mag);
        const FourVector p_loc = sample_maxwell_juttner(m, T_local_gev, rng);
        const FourVector p_lab = lorentz_boost_from_cm(m, p_loc.t, p_loc.x, p_loc.y, p_loc.z, x * inv_r, y * inv_r, z * inv_r, gamma);

        out[i] = HostParticle{0.0, x, y, z, p_lab.t, p_lab.x, p_lab.y, p_lab.z, m, sp_id, 0, 0};
    }
    return out;
}

inline std::vector<HostParticle> init_colliding_slabs(int n_particles, const GridConfig& grid,
                                                      double beta_beam, double T_internal_gev,
                                                      double mu_B_gev, double mu_Q_gev,
                                                      const MixtureConfig& mix, std::uint64_t seed) {
    const double T_chem = (T_internal_gev < 0.055) ? 0.055 : T_internal_gev;
    const auto cdf = build_species_cdf(T_chem, mu_B_gev, mu_Q_gev, mix);
    const double gamma = 1.0 / std::sqrt(1.0 - beta_beam * beta_beam);
    const double cx = 0.5 * (grid.xmin + grid.xmax), cy = 0.5 * (grid.ymin + grid.ymax), cz = 0.5 * (grid.zmin + grid.zmax);
    const double Lx = grid.lx(), sig_perp = 0.16 * grid.ly(), slab_half = 0.065 * Lx;

    std::vector<HostParticle> out(n_particles);
    for (int i = 0; i < n_particles; ++i) {
        PhiloxRng rng(seed, 300ULL, static_cast<std::uint64_t>(i));
        const int sp_id = sample_species_from_cdf(cdf, rng);
        const SpeciesInfo sp = get_species_info(sp_id);
        const double m = (sp.is_excited && mix.use_breit_wigner) ? sample_thermal_breit_wigner_mass(sp_id, T_chem, rng) : sp.pole_mass_gev;

        const bool left_slab = (i % 2 == 0);
        const double x = detail::wrap_periodic((left_slab ? (cx - 0.30 * Lx) : (cx + 0.30 * Lx)) + slab_half * (2.0 * rng.uniform() - 1.0), grid.xmin, grid.lx());
        const double y = detail::wrap_periodic(cy + sig_perp * rng.normal(), grid.ymin, grid.ly());
        const double z = detail::wrap_periodic(cz + sig_perp * rng.normal(), grid.zmin, grid.lz());

        const FourVector p_loc = sample_maxwell_juttner(m, T_internal_gev, rng);
        const FourVector p_lab = lorentz_boost_from_cm(m, p_loc.t, p_loc.x, p_loc.y, p_loc.z, left_slab ? beta_beam : -beta_beam, 0.0, 0.0, gamma);
        out[i] = HostParticle{0.0, x, y, z, p_lab.t, p_lab.x, p_lab.y, p_lab.z, m, sp_id, 0, 0};
    }
    return out;
}

inline std::vector<HostParticle> init_heavy_ion_collision(int A_nuc, int Z_nuc, int n_test,
                                                          double elab_kin_amev, double impact_b_fm,
                                                          std::uint64_t seed, double& out_y_cm_beam) {
    using namespace phys;
    const double E_lab = MASS_NUCLEON_AVG + elab_kin_amev * MEV_TO_GEV;
    const double p_lab = std::sqrt(E_lab * E_lab - MASS_NUCLEON_AVG * MASS_NUCLEON_AVG);
    out_y_cm_beam = 0.25 * std::log((E_lab + p_lab) / (E_lab - p_lab));

    const double beta_cm = std::tanh(out_y_cm_beam), gamma_cm = std::cosh(out_y_cm_beam);
    const double R_ws = 1.12 * std::cbrt(static_cast<double>(A_nuc)), a_ws = 0.54;
    const double r_max = R_ws + 8.0 * a_ws, z0 = R_ws + 2.5;

    const int n_per_nuc = A_nuc * n_test, z_per_nuc = Z_nuc * n_test;
    std::vector<HostParticle> out;
    out.reserve(2 * n_per_nuc);

    for (int side = 0; side < 2; ++side) {
        std::vector<HostParticle> nuc(n_per_nuc);
        double sx = 0.0, sy = 0.0, sz = 0.0, spx = 0.0, spy = 0.0, spz = 0.0;

        for (int i = 0; i < n_per_nuc; ++i) {
            PhiloxRng rng(seed, 400ULL + side, static_cast<std::uint64_t>(i));
            const bool is_p = (i < z_per_nuc);
            const int sp_id = is_p ? PROTON : NEUTRON;
            const double m = get_species_info(sp_id).pole_mass_gev;

            double r = 0.0, ws_f = 0.0;
            while (true) {
                r = r_max * rng.uniform();
                ws_f = 1.0 / (1.0 + std::exp((r - R_ws) / a_ws));
                if (rng.uniform() < (r * r / (r_max * r_max)) * ws_f * 2.4) break;
            }
            const double cth = 1.0 - 2.0 * rng.uniform();
            const double sth = std::sqrt((1.0 - cth * cth > 0.0) ? (1.0 - cth * cth) : 0.0);
            const double phi = TWO_PI * rng.uniform();

            const double frac_iso = static_cast<double>(is_p ? Z_nuc : (A_nuc - Z_nuc)) / A_nuc;
            const double pF = HBARC * std::cbrt(3.0 * PI * PI * (0.168 * frac_iso * ws_f));
            const double pmag = pF * std::cbrt(rng.uniform());
            const double pcth = 1.0 - 2.0 * rng.uniform();
            const double psth = std::sqrt((1.0 - pcth * pcth > 0.0) ? (1.0 - pcth * pcth) : 0.0);
            const double pphi = TWO_PI * rng.uniform();

            nuc[i].x = r * sth * std::cos(phi);
            nuc[i].y = r * sth * std::sin(phi);
            nuc[i].z = r * cth;
            nuc[i].px = pmag * psth * std::cos(pphi);
            nuc[i].py = pmag * psth * std::sin(pphi);
            nuc[i].pz = pmag * pcth;
            nuc[i].mass = m;
            nuc[i].species = sp_id;
            sx += nuc[i].x; sy += nuc[i].y; sz += nuc[i].z;
            spx += nuc[i].px; spy += nuc[i].py; spz += nuc[i].pz;
        }

        const double inv_n = 1.0 / static_cast<double>(n_per_nuc);
        const double x_shift = (side == 0) ? (+0.5 * impact_b_fm) : (-0.5 * impact_b_fm);
        const double z_shift = (side == 0) ? (-z0) : (+z0);
        const double bz = (side == 0) ? (+beta_cm) : (-beta_cm);

        for (int i = 0; i < n_per_nuc; ++i) {
            HostParticle& hp = nuc[i];
            hp.x = (hp.x - sx * inv_n) + x_shift;
            hp.y = (hp.y - sy * inv_n);
            hp.z = (hp.z - sz * inv_n) / gamma_cm + z_shift;

            const double px0 = hp.px - spx * inv_n, py0 = hp.py - spy * inv_n, pz0 = hp.pz - spz * inv_n;
            const double E0 = std::sqrt(hp.mass * hp.mass + px0 * px0 + py0 * py0 + pz0 * pz0);
            const FourVector plab = lorentz_boost_from_cm(hp.mass, E0, px0, py0, pz0, 0.0, 0.0, bz, gamma_cm);
            hp.t = 0.0; hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
            hp.collided = (side == 0) ? -1 : -2;
            out.push_back(hp);
        }
    }

    double tot_px = 0.0, tot_py = 0.0, tot_pz = 0.0;
    for (const auto& hp : out) { tot_px += hp.px; tot_py += hp.py; tot_pz += hp.pz; }
    const double inv_tot = 1.0 / static_cast<double>(out.size());
    for (auto& hp : out) {
        hp.px -= tot_px * inv_tot; hp.py -= tot_py * inv_tot; hp.pz -= tot_pz * inv_tot;
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
    }
    return out;
}

inline std::vector<HostParticle> init_canonical_md_box_ensemble(
    const GridConfig& grid, int n_test, double T_gev, double mu_B_eff_gev, double mu_Q_gev,
    const MixtureConfig& mix, double C_md_gev, double Lambda_md_gev, double rho0_fm3,
    std::uint64_t seed, double* out_u_dual = nullptr) {
    if (std::fabs(C_md_gev) <= 1.0e-12) {
        if (out_u_dual) *out_u_dual = 0.0;
        const int n_init = grand_canonical_test_particles(grid, n_test, T_gev, mu_B_eff_gev, mu_Q_gev, mix);
        return init_box_ensemble(n_init, grid, T_gev, T_gev, mu_B_eff_gev, mu_Q_gev, mix, seed);
    }

    const SpectralNormTable norms = compute_spectral_norm_table();
    const double vol = grid.lx() * grid.ly() * grid.lz();
    const double lam2 = Lambda_md_gev * Lambda_md_gev;
    const double vol_pref = (vol * static_cast<double>(n_test)) /
                            (2.0 * phys::PI * phys::PI * phys::HBARC * phys::HBARC_SQ);

    auto species_allowed = [&](int id) {
        const SpeciesInfo sp = get_species_info(id);
        if (is_pion(id) && !mix.include_pions) return false;
        if (is_delta(id) && !mix.include_deltas) return false;
        if (sp.baryon_num == 1 && !sp.is_excited && !mix.include_nucleons) return false;
        if (sp.baryon_num >= 2 && !sp.is_excited && !mix.include_ground_clusters) return false;
        if (sp.baryon_num == 2 && sp.is_excited && !mix.include_excited_dstar) return false;
        if (sp.baryon_num >= 4 && sp.is_excited && !mix.include_excited_he4) return false;
        if (is_a56_excited(id) && !mix.include_a56_cascade) return false;
        return true;
    };

    const int n0 = grand_canonical_test_particles(grid, n_test, T_gev, mu_B_eff_gev, mu_Q_gev, mix);
    std::vector<HostParticle> cur = init_box_ensemble(n0 > 2 ? n0 : 2, grid, T_gev, T_gev, mu_B_eff_gev, mu_Q_gev, mix, seed);
    double u_dual = -0.10;

    for (int iter = 0; iter < 5; ++iter) {
        // Exact dual MD potential of MeanFieldGrid (eval_node_potentials): u_md_dual = 0.5 * C_md * (rho_B / rho0)
        double baryon_sum = 0.0;
        for (const auto& hp : cur) {
            const int B = get_species_info(hp.species).baryon_num;
            if (B > 0) baryon_sum += static_cast<double>(B);
        }
        u_dual = 0.5 * (C_md_gev / rho0_fm3) * (baryon_sum / (vol * static_cast<double>(n_test)));

        std::vector<HostParticle> next_p;
        PhiloxRng pos_rng(seed ^ 0x51515ULL, static_cast<std::uint64_t>(iter), 1ULL);
        std::size_t uid = 0;

        for (int id = 0; id < NUM_SPECIES; ++id) {
            if (!species_allowed(id)) continue;
            const SpeciesInfo sp = get_species_info(id);
            const double B = static_cast<double>(sp.baryon_num);
            const double fug = std::exp((B * mu_B_eff_gev + sp.charge * mu_Q_gev) / T_gev);
            const bool bw_on = sp.is_excited && mix.use_breit_wigner;
            const int n_m = bw_on ? 48 : 1;
            const double m_lo = resonance_min_mass(id), m_hi = resonance_max_mass(id);

            double z_int = 0.0;
            for (int im = 0; im < n_m; ++im) {
                const double m = bw_on ? (m_lo + (im + 0.5) * (m_hi - m_lo) / n_m) : sp.pole_mass_gev;
                const double w_m = bw_on ? (spectral_function(id, m, norms) * (m_hi - m_lo) / n_m) : 1.0;
                if (w_m <= 0.0) continue;
                constexpr int NP = 96;
                const double p_max = 2.4 * (B > 1.0 ? B : 1.0), dp = p_max / NP;
                double p_int = 0.0;
                for (int ip = 0; ip < NP; ++ip) {
                    const double p = (ip + 0.5) * dp;
                    const double q2 = (B > 0.0) ? ((p * p) / (B * B)) : 0.0;
                    const double dU = (B > 0.0) ? (B * u_dual / (1.0 + q2 / lam2) - B * u_dual) : 0.0;
                    p_int += p * p * std::exp(-(std::sqrt(m * m + p * p) + dU) / T_gev) * dp;
                }
                z_int += w_m * p_int;
            }
            double mean_cnt = vol_pref * sp.degeneracy * fug * z_int;
            if (sp.baryon_num >= 2) mean_cnt *= mix.cluster_yield_boost;
            if (sp.is_excited) mean_cnt *= mix.excited_yield_boost;
            const int cnt = static_cast<int>(std::llround(mean_cnt));
            if (cnt <= 0) continue;

            const double dU_min = (B > 0.0 && u_dual > 0.0) ? (-B * u_dual) : 0.0;
            for (int c = 0; c < cnt; ++c) {
                PhiloxRng pr(seed ^ 0x98765ULL, static_cast<std::uint64_t>(iter), uid++);
                double m = sp.pole_mass_gev;
                FourVector fv{};
                while (true) {
                    if (bw_on) m = sample_thermal_breit_wigner_mass(id, T_gev, pr);
                    fv = sample_maxwell_juttner(m, T_gev, pr);
                    if (B > 0.0) {
                        const double q2 = (fv.x * fv.x + fv.y * fv.y + fv.z * fv.z) / (B * B);
                        const double dU = B * u_dual / (1.0 + q2 / lam2) - B * u_dual - dU_min;
                        if (pr.uniform() > std::exp(-dU / T_gev)) continue;
                    }
                    break;
                }
                HostParticle hp{};
                hp.x = grid.xmin + grid.lx() * pos_rng.uniform();
                hp.y = grid.ymin + grid.ly() * pos_rng.uniform();
                hp.z = grid.zmin + grid.lz() * pos_rng.uniform();
                hp.species = id; hp.mass = m;
                hp.E = fv.t; hp.px = fv.x; hp.py = fv.y; hp.pz = fv.z;
                next_p.push_back(hp);
            }
        }
        cur.swap(next_p);
    }

    PhiloxRng shuf(seed ^ 0xABCDEFULL, 777ULL, 1ULL);
    for (int i = static_cast<int>(cur.size()) - 1; i > 0; --i) {
        const int j = static_cast<int>(shuf.uniform_int(static_cast<std::uint32_t>(i + 1)));
        std::swap(cur[i], cur[j]);
    }
    if (out_u_dual) *out_u_dual = u_dual;
    return cur;
}

// TMEP Box Benchmark 1/2 (Zhang et al. 2018 / Ono et al. 2019): exact fixed (Z, N) Maxwell-Juttner nucleon box
inline std::vector<HostParticle> init_fixed_nucleon_mj_box(
    int n_protons, int n_neutrons, const GridConfig& grid, double T_gev, std::uint64_t seed) {
    const int n_tot = n_protons + n_neutrons;
    std::vector<HostParticle> out(n_tot);
    double spx = 0.0, spy = 0.0, spz = 0.0;
    for (int i = 0; i < n_tot; ++i) {
        PhiloxRng rng(seed, 501ULL, static_cast<std::uint64_t>(i));
        const int sp_id = (i < n_protons) ? PROTON : NEUTRON;
        const double m = get_species_info(sp_id).pole_mass_gev;
        const FourVector p4 = sample_maxwell_juttner(m, T_gev, rng);
        out[i] = HostParticle{
            0.0,
            grid.xmin + grid.lx() * rng.uniform(),
            grid.ymin + grid.ly() * rng.uniform(),
            grid.zmin + grid.lz() * rng.uniform(),
            p4.t, p4.x, p4.y, p4.z, m, sp_id, 0, 0
        };
        spx += p4.x; spy += p4.y; spz += p4.z;
    }
    if (n_tot > 0) {
        const double inv_n = 1.0 / static_cast<double>(n_tot);
        for (auto& hp : out) {
            hp.px -= spx * inv_n; hp.py -= spy * inv_n; hp.pz -= spz * inv_n;
            hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }
    }
    PhiloxRng shuf(seed ^ 0x55AA11ULL, 502ULL, 1ULL);
    for (int i = n_tot - 1; i > 0; --i) {
        std::swap(out[i], out[shuf.uniform_int(static_cast<std::uint32_t>(i + 1))]);
    }
    return out;
}

// TMEP Box Benchmark 1B (Zhang et al., PRC 97, 034918 (2018)): degenerate Fermi-Dirac nucleon box
inline std::vector<HostParticle> init_fermi_dirac_nucleon_box(
    int n_protons, int n_neutrons, const GridConfig& grid, double T_gev, int n_test, std::uint64_t seed) {
    using namespace phys;
    const double vol = grid.lx() * grid.ly() * grid.lz();
    const int counts[2] = {n_protons, n_neutrons};
    const int ids[2] = {PROTON, NEUTRON};

    auto solve_mu = [&](double m, double rho_target) -> double {
        if (rho_target <= 1.0e-12) return m - 0.5;
        const double pF0 = HBARC * std::cbrt(3.0 * PI * PI * rho_target);
        if (T_gev <= 1.0e-5) return std::sqrt(m * m + pF0 * pF0);
        double lo = m - 15.0 * T_gev, hi = std::sqrt(m * m + pF0 * pF0) + 5.0 * T_gev;
        const double pref = 1.0 / (PI * PI * HBARC * HBARC_SQ);
        auto eval_rho = [&](double mu) {
            const double p_max = std::sqrt(std::max(0.0, (mu + 18.0 * T_gev) * (mu + 18.0 * T_gev) - m * m));
            constexpr int NP = 256;
            const double dp = std::max(0.4, p_max) / NP;
            double s = 0.0;
            for (int k = 0; k < NP; ++k) {
                const double p = (k + 0.5) * dp;
                const double E = std::sqrt(m * m + p * p);
                s += (p * p * dp) / (1.0 + std::exp(std::clamp((E - mu) / T_gev, -80.0, 80.0)));
            }
            return pref * s;
        };
        for (int it = 0; it < 40; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (eval_rho(mid) < rho_target) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
    };

    std::vector<HostParticle> out;
    out.reserve(n_protons + n_neutrons);
    double spx = 0.0, spy = 0.0, spz = 0.0;
    std::uint64_t uid = 0;
    for (int iso = 0; iso < 2; ++iso) {
        const int cnt = counts[iso];
        if (cnt <= 0) continue;
        const double m = get_species_info(ids[iso]).pole_mass_gev;
        const double rho_q = static_cast<double>(cnt) / (std::max(1, n_test) * vol);
        const double pF = HBARC * std::cbrt(3.0 * PI * PI * rho_q);
        const double mu = solve_mu(m, rho_q);
        const double p_max = (T_gev <= 1.0e-5) ? pF : (pF + 14.0 * std::sqrt(2.0 * m * T_gev) + 12.0 * T_gev);
        double w_peak = 0.0;
        for (int k = 0; k < 256; ++k) {
            const double p = (k + 0.5) * p_max / 256.0;
            const double f = (T_gev <= 1.0e-5) ? ((p <= pF) ? 1.0 : 0.0)
                                               : (1.0 / (1.0 + std::exp(std::clamp((std::sqrt(m * m + p * p) - mu) / T_gev, -80.0, 80.0))));
            w_peak = std::max(w_peak, p * p * f);
        }
        w_peak *= 1.04;

        for (int c = 0; c < cnt; ++c) {
            PhiloxRng rng(seed, 601ULL + iso, uid++);
            double pmag = 0.0;
            if (T_gev <= 1.0e-5) {
                pmag = pF * std::cbrt(rng.uniform());
            } else {
                while (true) {
                    const double p_try = p_max * rng.uniform();
                    const double f = 1.0 / (1.0 + std::exp(std::clamp((std::sqrt(m * m + p_try * p_try) - mu) / T_gev, -80.0, 80.0)));
                    if (rng.uniform() * w_peak <= p_try * p_try * f) { pmag = p_try; break; }
                }
            }
            const double cth = 1.0 - 2.0 * rng.uniform();
            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
            const double phi = TWO_PI * rng.uniform();
            const double px = pmag * sth * std::cos(phi), py = pmag * sth * std::sin(phi), pz = pmag * cth;
            out.push_back(HostParticle{
                0.0,
                grid.xmin + grid.lx() * rng.uniform(),
                grid.ymin + grid.ly() * rng.uniform(),
                grid.zmin + grid.lz() * rng.uniform(),
                std::sqrt(m * m + pmag * pmag), px, py, pz, m, ids[iso], 0, 0
            });
            spx += px; spy += py; spz += pz;
        }
    }
    const int n_tot = static_cast<int>(out.size());
    if (n_tot > 0) {
        const double inv_n = 1.0 / static_cast<double>(n_tot);
        for (auto& hp : out) {
            hp.px -= spx * inv_n; hp.py -= spy * inv_n; hp.pz -= spz * inv_n;
            hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }
    }
    PhiloxRng shuf(seed ^ 0x77BB33ULL, 603ULL, 1ULL);
    for (int i = n_tot - 1; i > 0; --i) {
        std::swap(out[i], out[shuf.uniform_int(static_cast<std::uint32_t>(i + 1))]);
    }
    return out;
}

// TMEP Box Benchmark 3 (Colonna et al., PRC 104, 024603 (2021)): sinusoidal standing wave rho(z) = rho0*(1 + A*sin(2*pi*z/Lz))
inline std::vector<HostParticle> init_vlasov_standing_wave_box(
    int n_protons, int n_neutrons, const GridConfig& grid, double amp, double T_gev, int n_test, std::uint64_t seed) {
    using namespace phys;
    const double vol = grid.lx() * grid.ly() * grid.lz();
    const double kz = TWO_PI / grid.lz();
    const double a_cl = std::clamp(amp, -0.90, 0.90);
    const int n_tot = n_protons + n_neutrons;
    std::vector<HostParticle> out(n_tot);
    double spx = 0.0, spy = 0.0, spz = 0.0;

    for (int i = 0; i < n_tot; ++i) {
        PhiloxRng rng(seed, 701ULL, static_cast<std::uint64_t>(i));
        const int sp_id = (i < n_protons) ? PROTON : NEUTRON;
        const double m = get_species_info(sp_id).pole_mass_gev;
        double z = grid.zmin;
        while (true) {
            const double z_try = grid.zmin + grid.lz() * rng.uniform();
            if (rng.uniform() * (1.0 + std::fabs(a_cl)) <= 1.0 + a_cl * std::sin(kz * (z_try - grid.zmin))) {
                z = z_try;
                break;
            }
        }
        const double rho_q_loc = (static_cast<double>((sp_id == PROTON) ? n_protons : n_neutrons) / (std::max(1, n_test) * vol)) *
                                 (1.0 + a_cl * std::sin(kz * (z - grid.zmin)));
        double px = 0.0, py = 0.0, pz = 0.0, E = m;
        if (T_gev > 1.0e-4) {
            const FourVector p4 = sample_maxwell_juttner(m, T_gev, rng);
            E = p4.t; px = p4.x; py = p4.y; pz = p4.z;
        } else {
            const double pF = HBARC * std::cbrt(3.0 * PI * PI * std::max(0.0, rho_q_loc));
            const double pmag = pF * std::cbrt(rng.uniform());
            const double cth = 1.0 - 2.0 * rng.uniform();
            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
            const double phi = TWO_PI * rng.uniform();
            px = pmag * sth * std::cos(phi); py = pmag * sth * std::sin(phi); pz = pmag * cth;
            E = std::sqrt(m * m + pmag * pmag);
        }
        out[i] = HostParticle{
            0.0,
            grid.xmin + grid.lx() * rng.uniform(),
            grid.ymin + grid.ly() * rng.uniform(),
            z, E, px, py, pz, m, sp_id, 0, 0
        };
        spx += px; spy += py; spz += pz;
    }
    if (n_tot > 0) {
        const double inv_n = 1.0 / static_cast<double>(n_tot);
        for (auto& hp : out) {
            hp.px -= spx * inv_n; hp.py -= spy * inv_n; hp.pz -= spz * inv_n;
            hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }
    }
    return out;
}

// Ono-Horiuchi / Feldmeier AMD Slater-determinant periodic nucleon box:
// Jittered per-(spin,isospin) body lattice + zero-point-deconvolved centroid Fermi sphere
// (<p_cent^2> + (5/4) hbar^2 / L_wp = <p^2>_FD) so the antisymmetrized Slater operator
// Tr[B^{-1} |phi><phi|(p)] reproduces a sharp quantum Fermi-Dirac sea with f_Slater(0) -> 0.95, f_Slater(p_F) -> 0.50.
inline std::vector<HostParticle> init_amd_slater_nucleon_box(
    int n_protons, int n_neutrons, const GridConfig& grid, double width_L_fm2, std::uint64_t seed) {
    using namespace phys;
    const double vol = grid.lx() * grid.ly() * grid.lz();
    const double L_wp = std::max(2.15, width_L_fm2);
    std::vector<HostParticle> out;
    out.reserve(static_cast<std::size_t>(n_protons + n_neutrons));
    double spx = 0.0, spy = 0.0, spz = 0.0;

    const int counts[2] = {n_protons, n_neutrons};
    const int ids[2] = {PROTON, NEUTRON};
    for (int iso = 0; iso < 2; ++iso) {
        for (int sp_idx = 0; sp_idx < 2; ++sp_idx) {
            const int sp_sgn = (sp_idx == 0) ? +1 : -1;
            const int nf = (sp_idx == 0) ? ((counts[iso] + 1) / 2) : (counts[iso] / 2);
            if (nf <= 0) continue;
            const int nc = std::max(1, static_cast<int>(std::ceil(std::cbrt(static_cast<double>(nf)))));
            const double rho_f = static_cast<double>(nf) / vol;
            const double pF = HBARC * std::cbrt(6.0 * PI * PI * rho_f);
            const double pF_cent = std::sqrt(std::max(0.0025, pF * pF - 1.25 * (HBARC * HBARC) / L_wp));
            const double m = get_species_info(ids[iso]).pole_mass_gev;

            for (int k = 0; k < nf; ++k) {
                PhiloxRng rng(seed, 810ULL + static_cast<std::uint64_t>(2 * iso + sp_idx), static_cast<std::uint64_t>(k));
                const int ix = k % nc, iy = (k / nc) % nc, iz = (k / (nc * nc)) % nc;
                const double jx = detail::wrap_periodic(grid.xmin + (ix + 0.5 + 0.44 * (rng.uniform() - 0.5)) * (grid.lx() / nc), grid.xmin, grid.lx());
                const double jy = detail::wrap_periodic(grid.ymin + (iy + 0.5 + 0.44 * (rng.uniform() - 0.5)) * (grid.ly() / nc), grid.ymin, grid.ly());
                const double jz = detail::wrap_periodic(grid.zmin + (iz + 0.5 + 0.44 * (rng.uniform() - 0.5)) * (grid.lz() / nc), grid.zmin, grid.lz());
                const double pmag = pF_cent * std::cbrt(rng.uniform());
                const double cth = 1.0 - 2.0 * rng.uniform();
                const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                const double phi = TWO_PI * rng.uniform();
                const double px = pmag * sth * std::cos(phi), py = pmag * sth * std::sin(phi), pz = pmag * cth;
                out.push_back(HostParticle{0.0, jx, jy, jz, std::sqrt(m * m + pmag * pmag), px, py, pz, m, ids[iso], 0, 0, 0, sp_sgn});
                spx += px; spy += py; spz += pz;
            }
        }
    }
    if (!out.empty()) {
        const double inv_n = 1.0 / static_cast<double>(out.size());
        for (auto& hp : out) {
            hp.px -= spx * inv_n; hp.py -= spy * inv_n; hp.pz -= spz * inv_n;
            hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }
    }
    return out;
}

}  // namespace transport
