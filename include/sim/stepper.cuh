#pragma once

#include <cmath>
#include <cstdint>
#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/inelastic_channels.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/pauli_blocking.cuh"
#include "physics/resonances.cuh"
#include "sim/grid.cuh"
#include "sim/particles.cuh"

namespace transport {

enum class CollisionScheme : int {
    DisjointPairs = 0,
    AllPairs = 1
};

struct ReactionConfig {
    bool enable_elastic = true;
    bool enable_inelastic_2to2 = true;
    bool enable_resonance_2to1_and_decays = true;
    bool enable_nuclear_clusters = true;
    InelasticModel inel_model = InelasticModel::HuberAichelin;
    double inelastic_scale = 1.0;
    SpectralNormTable norms{};
};

struct ReactionKernelFlags {
    bool enable_elastic = true;
    bool enable_inelastic_2to2 = true;
    bool enable_resonance_2to1_and_decays = true;
    bool enable_nuclear_clusters = true;
    bool in_medium_xs = false;
    InelasticModel inel_model = InelasticModel::HuberAichelin;
    Real inelastic_scale = Real(1);
};

struct StepperConfig {
    double dt_fm = 0.2;
    int n_test = 1;
    int collision_substeps = 1;
    CollisionScheme scheme = CollisionScheme::DisjointPairs;
    bool in_medium_energy_conservation = true;
    bool in_medium_cross_sections = false;
    bool exact_hamiltonian_projection = false;
    bool pauli_blocking = false;
    double pauli_p_half_gev = 0.72;
    std::uint64_t seed = 20261124ULL;
};

struct StepStats {
    unsigned long long pairs_tested = 0;
    unsigned long long collisions_elastic = 0;
    unsigned long long collisions_inelastic_2to2 = 0;
    unsigned long long formations_2to1 = 0;
    unsigned long long decays_1to2 = 0;
    unsigned long long prob_overflows = 0;
    unsigned long long pauli_blocked = 0;
    double max_prob_seen = 0.0;

    unsigned long long total_binary_reactions() const {
        return collisions_elastic + collisions_inelastic_2to2 + formations_2to1;
    }
};

namespace detail {

HD_INLINE void drift_single_particle(ParticleSoAView& p, int i, Real dt, const GridConfig& gcfg) {
    if (!p.active[i]) return;
    const Real inv_E = Real(1) / p.E[i];
    Real nx = p.x[i] + (p.px[i] * inv_E) * dt;
    Real ny = p.y[i] + (p.py[i] * inv_E) * dt;
    Real nz = p.z[i] + (p.pz[i] * inv_E) * dt;
    if (gcfg.boundary == BoundaryMode::PeriodicBox) {
        nx = wrap_periodic(nx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
        ny = wrap_periodic(ny, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
        nz = wrap_periodic(nz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
    }
    p.x[i] = nx; p.y[i] = ny; p.z[i] = nz; p.t[i] += dt;
}

HD_INLINE int compact_and_shuffle_cell_indices(const ParticleSoAView& p, int* indices, int raw_count, PhiloxRng& rng) {
    int live = 0;
    for (int a = 0; a < raw_count; ++a) {
        if (p.active[indices[a]]) indices[live++] = indices[a];
    }
    for (int k = live - 1; k > 0; --k) {
        const int j = static_cast<int>(rng.uniform_int(static_cast<std::uint32_t>(k + 1)));
        const int tmp = indices[k]; indices[k] = indices[j]; indices[j] = tmp;
    }
    return live;
}

HD_FUNC int try_pair_reaction(ParticleSoAView& p, int idx1, int idx2, Real rate_prefactor,
                              const GridConfig& gcfg, const CrossSectionConfig& xs_cfg,
                              const ReactionKernelFlags& rxn_cfg, const SpectralNormTable& norms,
                              const MeanFieldView& mf_view, bool conserve_med_ec,
                              const PauliPhaseSpaceView& pauli_view, PhiloxRng& rng,
                              unsigned long long* d_overflows, unsigned long long* d_pauli_blk,
                              Real* l_max_prob) {
    if (!p.active[idx1] || !p.active[idx2]) return 0;
    if (p.freezeout_tag[idx1] != 0 || p.freezeout_tag[idx2] != 0) return 0;
    if (pauli_view.cfg.enabled && p.collided[idx1] < 0 && p.collided[idx1] == p.collided[idx2]) return 0;

    const Real m1 = p.mass[idx1], m2 = p.mass[idx2];
    const FourVector p1_in{p.E[idx1], p.px[idx1], p.py[idx1], p.pz[idx1]};
    const FourVector p2_in{p.E[idx2], p.px[idx2], p.py[idx2], p.pz[idx2]};
    const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
    constexpr Real pcm_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-12);
    constexpr Real vmol_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-15);
    if (kin.p_cm <= pcm_eps || kin.v_moller <= vmol_eps) return 0;

    const int id1 = p.species[idx1], id2 = p.species[idx2];
    if (!rxn_cfg.enable_nuclear_clusters &&
        (get_species_info(id1).baryon_num >= 2 || get_species_info(id2).baryon_num >= 2)) {
        return 0;
    }

    const bool use_med_ec = conserve_med_ec && mf_view.cfg.is_active();
    const bool use_med_xs = rxn_cfg.in_medium_xs && use_med_ec;
    constexpr Real EL_MED_MAJ = Real(1.65);

    const Real w_el_vac = rxn_cfg.enable_elastic ? (kin.v_moller * elastic_cross_section_fm2(id1, id2, kin, xs_cfg)) : Real(0);
    const Real w_el = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;

    int inel_ch[24], inel_out3[24], inel_out4[24], n_inel = 0;
    Real inel_w[24];
    const Real w_inel_sum = rxn_cfg.enable_inelastic_2to2
        ? scan_inelastic_2to2_majorants(id1, id2, p1_in, p2_in, kin.sqrt_s,
                                        rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                        rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms,
                                        inel_ch, inel_out3, inel_out4, inel_w, &n_inel, 24)
        : Real(0);

    const Real x1 = p.x[idx1], y1 = p.y[idx1], z1 = p.z[idx1];
    const Real x2 = p.x[idx2], y2 = p.y[idx2], z2 = p.z[idx2];
    const Real Px_tot = p1_in.x + p2_in.x, Py_tot = p1_in.y + p2_in.y, Pz_tot = p1_in.z + p2_in.z;
    const Real P2_tot = Px_tot * Px_tot + Py_tot * Py_tot + Pz_tot * Pz_tot;
    bool have_omega_in = false;
    Real cached_omega_in = p1_in.t + p2_in.t;
    auto get_omega_in = [&]() -> Real {
        if (!have_omega_in) {
            cached_omega_in = use_med_ec
                ? ((p1_in.t + mf_detail::eval_particle_potential_gev(mf_view, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z)) +
                   (p2_in.t + mf_detail::eval_particle_potential_gev(mf_view, id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z)))
                : (p1_in.t + p2_in.t);
            have_omega_in = true;
        }
        return cached_omega_in;
    };

    int form_res[18], n_form = 0;
    Real form_w[18], w_form_sum = Real(0);
    if (rxn_cfg.enable_resonance_2to1_and_decays) {
        const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
        if (!sp1.is_excited && !sp2.is_excited) {
            bool have_mR_med = false;
            Real cached_mR_med = kin.sqrt_s;
            auto get_mR_med = [&](int cand) -> Real {
                if (!use_med_xs) return kin.sqrt_s;
                if (!have_mR_med) {
                    const Real E_kin_sum = p1_in.t + p2_in.t;
                    Real rx = (p1_in.t * x1 + p2_in.t * x2) / E_kin_sum;
                    Real ry = (p1_in.t * y1 + p2_in.t * y2) / E_kin_sum;
                    Real rz = (p1_in.t * z1 + p2_in.t * z2) / E_kin_sum;
                    if (gcfg.boundary == BoundaryMode::PeriodicBox) {
                        rx = wrap_periodic(rx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
                        ry = wrap_periodic(ry, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
                        rz = wrap_periodic(rz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
                    }
                    const Real E_R = get_omega_in() - mf_detail::eval_particle_potential_gev(mf_view, cand, rx, ry, rz, Px_tot, Py_tot, Pz_tot);
                    const Real mR2 = E_R * E_R - P2_tot;
                    cached_mR_med = (E_R > Real(0) && mR2 > Real(0)) ? std::sqrt(mR2) : Real(0);
                    have_mR_med = true;
                }
                return cached_mR_med;
            };
            auto add_cand = [&](int cand) {
                if (cand < 0 || n_form >= 18) return;
                const Real mR_eval = get_mR_med(cand);
                const Real w = formation_in_medium_vmoller_sigma_fm2(id1, id2, p1_in, p2_in, kin.sqrt_s, mR_eval, cand, norms);
                if (w > Real(0)) { form_res[n_form] = cand; form_w[n_form] = w; w_form_sum += w; ++n_form; }
            };
            const int B_tot = sp1.baryon_num + sp2.baryon_num, Z_tot = sp1.charge + sp2.charge;
            if (B_tot == 1 && Z_tot >= -1 && Z_tot <= 2) {
                add_cand(DELTA_MINUS + (Z_tot + 1));
            } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 2 && Z_tot >= 0 && Z_tot <= 2) {
                add_cand(D_STAR_NN + Z_tot);
            } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 4) {
                if (Z_tot == 2)      { for (int r = HE4_2021; r <= HE4_2989; ++r) add_cand(r); }
                else if (Z_tot == 1) { for (int r : {H4_RES, H4_1M_350, H4_0M_527, H4_1M_602}) add_cand(r); }
                else if (Z_tot == 3) { for (int r : {LI4_RES, LI4_1M_439, LI4_0M_615, LI4_1M_692}) add_cand(r); }
            } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 5) {
                if (Z_tot == 2)      { for (int r : {HE5_GS, HE5_127, HE5_1684}) add_cand(r); }
                else if (Z_tot == 3) { for (int r : {LI5_GS, LI5_149, LI5_1687}) add_cand(r); }
            } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 6 && Z_tot == 3) {
                for (int r : {LI6_219, LI6_431, LI6_565}) add_cand(r);
            }
        }
    }

    const Real w_tot = w_el + w_inel_sum + w_form_sum;
    const Real prob_tot = w_tot * rate_prefactor;
    if (prob_tot <= Real(0)) return 0;
    if (prob_tot > *l_max_prob) *l_max_prob = prob_tot;
    if (prob_tot > Real(1)) portable_atomic_add_ull(d_overflows, 1ULL);

    const Real u_draw = rng.uniform_real();
    if (u_draw >= prob_tot) return 0;

    const Real sel = (prob_tot <= Real(1)) ? (u_draw / rate_prefactor) : (rng.uniform_real() * w_tot);
    const Real omega_in = get_omega_in();

    if (sel < w_el) {
        Real cos_theta = Real(0), phi = Real(0);
        sample_elastic_angles(id1, id2, kin, xs_cfg, rng, cos_theta, phi);
        FourVector p1_out{}, p2_out{};
        if (use_med_ec) {
            Real nx = Real(0), ny = Real(0), nz = Real(1);
            cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
            Real q_med = kin.p_cm, jac_ratio = Real(1);
            if (!mf_detail::solve_in_medium_2body_momenta(
                    mf_view, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                    Px_tot, Py_tot, Pz_tot, nx, ny, nz, kin.p_cm, omega_in,
                    p1_out.t, p1_out.x, p1_out.y, p1_out.z, p2_out.t, p2_out.x, p2_out.y, p2_out.z,
                    use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr)) {
                return 0;
            }
            if (use_med_xs && rng.uniform_real() * w_el >=
                    eval_2to2_elastic_med_weight(w_el_vac, m1, m2, kin.p_cm, kin.sqrt_s, q_med, jac_ratio)) {
                return 0;
            }
        } else {
            scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cos_theta, phi, p1_out, p2_out);
        }
        if (pauli_view.cfg.enabled) {
            const Real f3 = eval_pauli_f(pauli_view, id1, x1, y1, z1, p1_out.x, p1_out.y, p1_out.z);
            const Real f4 = eval_pauli_f(pauli_view, id2, x2, y2, z2, p2_out.x, p2_out.y, p2_out.z);
            if (rng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) {
                if (d_pauli_blk) portable_atomic_add_ull(d_pauli_blk, 1ULL);
                return 0;
            }
        }
        p.E[idx1] = p1_out.t; p.px[idx1] = p1_out.x; p.py[idx1] = p1_out.y; p.pz[idx1] = p1_out.z;
        p.E[idx2] = p2_out.t; p.px[idx2] = p2_out.x; p.py[idx2] = p2_out.y; p.pz[idx2] = p2_out.z;
        p.collided[idx1] = p.collided[idx2] = 1;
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

        Real sigma_sym_med = Real(0), s_sym_sqrt = kin.sqrt_s;
        if (use_med_xs) {
            Real xm = Real(0.5) * (x1 + x2), ym = Real(0.5) * (y1 + y2), zm = Real(0.5) * (z1 + z2);
            if (gcfg.boundary == BoundaryMode::PeriodicBox) {
                xm = wrap_periodic(xm, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
                ym = wrap_periodic(ym, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
                zm = wrap_periodic(zm, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
            }
            const BinaryInelasticChannel bch = get_inelastic_2to2_channel(chosen_ch);
            const Real ma0 = static_cast<Real>(get_species_info(bch.a).pole_mass_gev);
            const Real mb0 = static_cast<Real>(get_species_info(bch.b).pole_mass_gev);
            const Real mc0 = static_cast<Real>(get_species_info(bch.c).pole_mass_gev);
            const Real md0 = static_cast<Real>(get_species_info(bch.d).pole_mass_gev);
            const Real fa = ma0 / (ma0 + mb0), fb = Real(1) - fa;
            const Real fc = mc0 / (mc0 + md0), fd = Real(1) - fc;
            const Real u_ab0 = mf_detail::eval_particle_potential_gev(mf_view, bch.a, xm, ym, zm, fa * Px_tot, fa * Py_tot, fa * Pz_tot) +
                               mf_detail::eval_particle_potential_gev(mf_view, bch.b, xm, ym, zm, fb * Px_tot, fb * Py_tot, fb * Pz_tot);
            const Real u_cd0 = mf_detail::eval_particle_potential_gev(mf_view, bch.c, xm, ym, zm, fc * Px_tot, fc * Py_tot, fc * Pz_tot) +
                               mf_detail::eval_particle_potential_gev(mf_view, bch.d, xm, ym, zm, fd * Px_tot, fd * Py_tot, fd * Pz_tot);
            const Real e_sym = omega_in - Real(0.5) * (u_ab0 + u_cd0);
            const Real s_sym2 = e_sym * e_sym - P2_tot;
            if (e_sym <= Real(0) || s_sym2 <= Real(0)) return 0;
            s_sym_sqrt = std::sqrt(s_sym2);
            sigma_sym_med = inelastic_2to2_sigma_sym_fm2(chosen_ch, s_sym_sqrt, rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms);
            if (sigma_sym_med <= Real(0)) return 0;
        }

        Real m3 = static_cast<Real>(sp3.pole_mass_gev), m4 = static_cast<Real>(sp4.pole_mass_gev);
        Real s_avail_sqrt = kin.sqrt_s;
        if (use_med_ec && (sp3.is_excited || sp4.is_excited)) {
            const Real f3 = m3 / (m3 + m4), f4 = Real(1) - f3;
            const Real u0 = mf_detail::eval_particle_potential_gev(mf_view, out3, x1, y1, z1, f3 * Px_tot, f3 * Py_tot, f3 * Pz_tot) +
                            mf_detail::eval_particle_potential_gev(mf_view, out4, x2, y2, z2, f4 * Px_tot, f4 * Py_tot, f4 * Pz_tot);
            const Real e_kin_avail = omega_in - u0 + (use_med_xs ? Real(0.008) : Real(0));
            const Real s_eff = e_kin_avail * e_kin_avail - P2_tot;
            if (e_kin_avail <= Real(0) || s_eff <= Real(0)) return 0;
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
            if (!mf_detail::solve_in_medium_2body_momenta(
                    mf_view, out3, m3, x1, y1, z1, out4, m4, x2, y2, z2,
                    Px_tot, Py_tot, Pz_tot, nx, ny, nz, p_cm_out, omega_in,
                    p3_out.t, p3_out.x, p3_out.y, p3_out.z, p4_out.t, p4_out.x, p4_out.y, p4_out.z,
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

        if (pauli_view.cfg.enabled) {
            const Real f3 = eval_pauli_f(pauli_view, out3, x1, y1, z1, p3_out.x, p3_out.y, p3_out.z);
            const Real f4 = eval_pauli_f(pauli_view, out4, x2, y2, z2, p4_out.x, p4_out.y, p4_out.z);
            if (rng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) {
                if (d_pauli_blk) portable_atomic_add_ull(d_pauli_blk, 1ULL);
                return 0;
            }
        }

        p.species[idx1] = out3; p.mass[idx1] = m3;
        p.E[idx1] = p3_out.t; p.px[idx1] = p3_out.x; p.py[idx1] = p3_out.y; p.pz[idx1] = p3_out.z;
        p.species[idx2] = out4; p.mass[idx2] = m4;
        p.E[idx2] = p4_out.t; p.px[idx2] = p4_out.x; p.py[idx2] = p4_out.y; p.pz[idx2] = p4_out.z;
        p.collided[idx1] = p.collided[idx2] = 2;
        return 2;
    }

    if (n_form > 0) {
        const Real target = sel - w_el - w_inel_sum;
        Real acc = Real(0);
        int chosen = n_form - 1;
        for (int k = 0; k < n_form; ++k) {
            acc += form_w[k];
            if (target <= acc) { chosen = k; break; }
        }
        const int res_id = form_res[chosen];
        const Real E_kin_sum = p1_in.t + p2_in.t;
        Real rx = (p1_in.t * x1 + p2_in.t * x2) / E_kin_sum;
        Real ry = (p1_in.t * y1 + p2_in.t * y2) / E_kin_sum;
        Real rz = (p1_in.t * z1 + p2_in.t * z2) / E_kin_sum;
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            rx = wrap_periodic(rx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
            ry = wrap_periodic(ry, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
            rz = wrap_periodic(rz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
        }

        const Real E_R = use_med_ec
            ? (omega_in - mf_detail::eval_particle_potential_gev(mf_view, res_id, rx, ry, rz, Px_tot, Py_tot, Pz_tot))
            : E_kin_sum;
        const Real m_R_sq = E_R * E_R - P2_tot;
        const Real m_th_pad = resonance_min_mass(res_id) + Real(1.0e-5);
        if (E_R <= Real(0) || m_R_sq <= m_th_pad * m_th_pad) return 0;

        p.species[idx1] = res_id;
        p.mass[idx1] = std::sqrt(m_R_sq);
        p.E[idx1] = E_R; p.px[idx1] = Px_tot; p.py[idx1] = Py_tot; p.pz[idx1] = Pz_tot;
        p.x[idx1] = rx; p.y[idx1] = ry; p.z[idx1] = rz;
        p.collided[idx1] = 3;
        p.active[idx2] = 0; p.cell_id[idx2] = -1; p.collided[idx2] = 0;
        return 3;
    }
    return 0;
}

HD_FUNC bool try_resonance_decay(ParticleSoAView& p, int i, Real dt, const MeanFieldView& mf_view,
                                 bool conserve_med_ec, bool in_medium_xs,
                                 const PauliPhaseSpaceView& pauli_view, PhiloxRng& rng) {
    if (!p.active[i]) return false;
    const int res_id = p.species[i];
    if (!get_species_info(res_id).is_excited) return false;

    const Real m_R = p.mass[i], E_R = p.E[i];
    const bool use_med_ec = conserve_med_ec && (p.freezeout_tag[i] == 0) && mf_view.cfg.is_active();
    const bool use_med_xs = in_medium_xs && use_med_ec;

    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
    Real br_w[3] = {};
    const Real br_sum = eval_1to2_decay_branch_weights(res_id, m_R, use_med_xs, dspec, br_w);
    if (br_sum <= Real(0)) return false;

    const Real prob_decay = -std::expm1(-(br_sum / static_cast<Real>(phys::HBARC)) * (m_R / E_R) * dt);
    if (rng.uniform_real() >= prob_decay) return false;

    const Real target = rng.uniform_real() * br_sum;
    Real acc = Real(0);
    int chosen = 0;
    for (int b = 0; b < dspec.n_branches; ++b) {
        acc += br_w[b];
        if (target <= acc) { chosen = b; break; }
    }

    const int d1_id = dspec.branches[chosen].d1, d2_id = dspec.branches[chosen].d2;
    const Real ma = static_cast<Real>(get_species_info(d1_id).pole_mass_gev);
    const Real mb = static_cast<Real>(get_species_info(d2_id).pole_mass_gev);
    constexpr Real m_eps = (sizeof(Real) == 4) ? Real(1.0e-5) : static_cast<Real>(1.0e-12);
    if (!use_med_xs && m_R <= ma + mb + m_eps) return false;

    const Real rx = p.x[i], ry = p.y[i], rz = p.z[i], rt = p.t[i];
    const FourVector p_res{E_R, p.px[i], p.py[i], p.pz[i]};
    const Real cos_theta = Real(1) - Real(2) * rng.uniform_real();
    const Real phi = static_cast<Real>(phys::TWO_PI) * rng.uniform_real();
    FourVector pa_out{}, pb_out{};
    if (use_med_ec) {
        const Real omega_in = E_R + mf_detail::eval_particle_potential_gev(mf_view, res_id, rx, ry, rz, p_res.x, p_res.y, p_res.z);
        const Real sth2 = Real(1) - cos_theta * cos_theta;
        const Real sth = std::sqrt((sth2 > Real(0)) ? sth2 : Real(0));
        Real q_med = Real(0), jac_ratio = Real(1);
        if (!mf_detail::solve_in_medium_2body_momenta(
                mf_view, d1_id, ma, rx, ry, rz, d2_id, mb, rx, ry, rz,
                p_res.x, p_res.y, p_res.z, sth * std::cos(phi), sth * std::sin(phi), cos_theta,
                two_body_p_cm(m_R, ma, mb), omega_in,
                pa_out.t, pa_out.x, pa_out.y, pa_out.z, pb_out.t, pb_out.x, pb_out.y, pb_out.z,
                use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr)) {
            return false;
        }
        if (use_med_xs && rng.uniform_real() * br_w[chosen] >=
                eval_1to2_decay_med_weight(res_id, chosen, m_R, ma, mb, q_med, jac_ratio)) {
            return false;
        }
    } else {
        decay_isotropic_1to2(p_res, m_R, ma, mb, cos_theta, phi, pa_out, pb_out);
    }

    if (pauli_view.cfg.enabled && p.freezeout_tag[i] == 0) {
        const Real fa = eval_pauli_f(pauli_view, d1_id, rx, ry, rz, pa_out.x, pa_out.y, pa_out.z);
        const Real fb = eval_pauli_f(pauli_view, d2_id, rx, ry, rz, pb_out.x, pb_out.y, pb_out.z);
        if (rng.uniform_real() >= (Real(1) - fa) * (Real(1) - fb)) return false;
    }

    const int slot_b = portable_atomic_add_int(p.d_n_slots, 1);
    if (slot_b >= p.capacity) {
        portable_atomic_add_int(p.d_n_slots, -1);
        return false;
    }

    p.species[i] = d1_id; p.mass[i] = ma;
    p.E[i] = pa_out.t; p.px[i] = pa_out.x; p.py[i] = pa_out.y; p.pz[i] = pa_out.z;
    p.collided[i] = 4;

    p.active[slot_b] = 1;
    p.t[slot_b] = rt; p.x[slot_b] = rx; p.y[slot_b] = ry; p.z[slot_b] = rz;
    p.species[slot_b] = d2_id; p.mass[slot_b] = mb;
    p.E[slot_b] = pb_out.t; p.px[slot_b] = pb_out.x; p.py[slot_b] = pb_out.y; p.pz[slot_b] = pb_out.z;
    p.cell_id[slot_b] = -1; p.collided[slot_b] = 4; p.freezeout_tag[slot_b] = p.freezeout_tag[i];
    return true;
}

#if TRANSPORT_HAS_CUDA

__global__ void drift_particles_kernel(ParticleSoAView p, Real dt, GridConfig gcfg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) drift_single_particle(p, i, dt, gcfg);
}

__global__ void decay_resonances_kernel(ParticleSoAView p, int n_initial_slots, Real dt,
                                        MeanFieldView mf_view, bool conserve_med_ec, bool in_medium_xs,
                                        PauliPhaseSpaceView pauli_view, std::uint64_t seed,
                                        std::uint64_t decay_step_id, unsigned long long* d_decays) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_initial_slots || !p.active[i] || !get_species_info(p.species[i]).is_excited) return;
    PhiloxRng rng(seed, decay_step_id, static_cast<std::uint64_t>(i) + 0x9E3779B9ULL);
    if (try_resonance_decay(p, i, dt, mf_view, conserve_med_ec, in_medium_xs, pauli_view, rng)) atomicAdd(d_decays, 1ULL);
}

HD_INLINE std::uint32_t feistel_mix32(std::uint32_t v) {
    v ^= v >> 16; v *= 0x7feb352du;
    v ^= v >> 15; v *= 0x846ca68bu;
    v ^= v >> 16;
    return v;
}

HD_INLINE int feistel_permute_index(std::uint32_t v, std::uint32_t n, std::uint32_t half_lo,
                                    std::uint32_t mask_lo, std::uint32_t mask_hi,
                                    std::uint32_t k0, std::uint32_t k1, std::uint32_t k2, std::uint32_t k3) {
    if (n <= 2u) return static_cast<int>(v ^ (k0 & 1u));
    do {
        std::uint32_t L = v >> half_lo, R = v & mask_lo;
        L = (L ^ feistel_mix32(R ^ k0)) & mask_hi;
        R = (R ^ feistel_mix32(L ^ k1)) & mask_lo;
        L = (L ^ feistel_mix32(R ^ k2)) & mask_hi;
        R = (R ^ feistel_mix32(L ^ k3)) & mask_lo;
        v = (L << half_lo) | R;
    } while (v >= n);
    return static_cast<int>(v);
}

__global__ void collide_disjoint_pairs_kernel(ParticleSoAView p, GridView g, CrossSectionConfig xs_cfg,
                                              ReactionKernelFlags rxn_flags,
                                              const SpectralNormTable* __restrict__ d_norms,
                                              MeanFieldView mf_view, bool conserve_med_ec,
                                              PauliPhaseSpaceView pauli_view, Real sub_dt, int n_test,
                                              bool is_first_substep, std::uint64_t seed,
                                              std::uint64_t step_counter, unsigned long long* d_stats,
                                              double* d_max_prob) {
    __shared__ int sh_live_count;
    if (blockIdx.x >= g.num_active_cells) return;
    const int cid = g.active_cells[blockIdx.x];
    const int raw_count = g.cell_counts[cid];
    if (raw_count < 2) return;
    int* cell_indices = g.sorted_indices + g.cell_start[cid];

    if (is_first_substep) {
        if (threadIdx.x == 0) sh_live_count = raw_count;
    } else {
        int local_dead = 0;
        for (int a = threadIdx.x; a < raw_count; a += blockDim.x) {
            if (!p.active[cell_indices[a]]) { local_dead = 1; break; }
        }
        if (!__syncthreads_or(local_dead)) {
            if (threadIdx.x == 0) sh_live_count = raw_count;
        } else if (threadIdx.x == 0) {
            int live = 0;
            for (int a = 0; a < raw_count; ++a) if (p.active[cell_indices[a]]) cell_indices[live++] = cell_indices[a];
            sh_live_count = live;
        }
    }
    __syncthreads();

    const int count = sh_live_count;
    if (count < 2) return;

    const std::uint32_t ucount = static_cast<std::uint32_t>(count);
    std::uint32_t b = 2u;
    while ((1u << b) < ucount && b < 30u) ++b;
    const std::uint32_t half_lo = b >> 1, half_hi = b - half_lo;
    const std::uint32_t mask_lo = (1u << half_lo) - 1u, mask_hi = (1u << half_hi) - 1u;
    const std::uint32_t base_lo = static_cast<std::uint32_t>(seed ^ (step_counter * 0x9E3779B97F4A7C15ULL));
    const std::uint32_t base_hi = static_cast<std::uint32_t>((seed >> 32) ^ (static_cast<std::uint64_t>(cid) * 0xBF58476D1CE4E5B9ULL));
    const std::uint32_t k0 = feistel_mix32(base_lo ^ (static_cast<std::uint32_t>(cid) * 2654435761u));
    const std::uint32_t k1 = feistel_mix32(base_hi ^ (static_cast<std::uint32_t>(step_counter) * 2246822519u));
    const std::uint32_t k2 = feistel_mix32(k0 ^ 0xA5A5A5A5u), k3 = feistel_mix32(k1 ^ 0x5A5A5A5Au);

    const int num_disjoint = count / 2;
    const Real total_pairs = Real(0.5) * static_cast<Real>(count) * static_cast<Real>(count - 1);
    const Real dV = static_cast<Real>(g.cfg.dx() * g.cfg.dy() * g.cfg.dz());
    const Real rate_prefactor = (total_pairs / static_cast<Real>(num_disjoint)) * sub_dt / (static_cast<Real>(n_test) * dV);

    unsigned long long l_tested = 0, l_el = 0, l_inel = 0, l_form = 0;
    Real l_max_prob = Real(0);

    for (int k = threadIdx.x; k < num_disjoint; k += blockDim.x) {
        const int idx1 = cell_indices[feistel_permute_index(static_cast<std::uint32_t>(2 * k), ucount, half_lo, mask_lo, mask_hi, k0, k1, k2, k3)];
        const int idx2 = cell_indices[feistel_permute_index(static_cast<std::uint32_t>(2 * k + 1), ucount, half_lo, mask_lo, mask_hi, k0, k1, k2, k3)];
        PhiloxRng rng(seed, step_counter, (static_cast<std::uint64_t>(cid) << 24) ^ static_cast<std::uint64_t>(k + 1));
        ++l_tested;
        const int outcome = try_pair_reaction(
            p, idx1, idx2, rate_prefactor, g.cfg, xs_cfg, rxn_flags, *d_norms, mf_view, conserve_med_ec,
            pauli_view, rng, &d_stats[4], &d_stats[6], &l_max_prob);
        if (outcome == 1) ++l_el;
        else if (outcome == 2) ++l_inel;
        else if (outcome == 3) ++l_form;
    }

    if (l_tested > 0) atomicAdd(&d_stats[0], l_tested);
    if (l_el > 0)     atomicAdd(&d_stats[1], l_el);
    if (l_inel > 0)   atomicAdd(&d_stats[2], l_inel);
    if (l_form > 0)   atomicAdd(&d_stats[3], l_form);
    if (static_cast<double>(l_max_prob) > *d_max_prob) portable_atomic_max_double(d_max_prob, static_cast<double>(l_max_prob));
}

template <bool ElasticOnly = false>
__global__ void collide_all_pairs_kernel(ParticleSoAView p, GridView g, CrossSectionConfig xs_cfg,
                                         ReactionKernelFlags rxn_flags,
                                         const SpectralNormTable* __restrict__ d_norms,
                                         MeanFieldView mf_view, bool conserve_med_ec,
                                         PauliPhaseSpaceView pauli_view, Real sub_dt, int n_test,
                                         std::uint64_t seed, std::uint64_t step_counter,
                                         unsigned long long* d_stats, double* d_max_prob) {
    const int active_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (active_idx >= g.num_active_cells) return;
    const int cid = g.active_cells[active_idx];
    const int raw_count = g.cell_counts[cid];
    if (raw_count < 2) return;

    int* cell_indices = g.sorted_indices + g.cell_start[cid];
    PhiloxRng rng(seed, step_counter, static_cast<std::uint64_t>(cid));
    const int count = compact_and_shuffle_cell_indices(p, cell_indices, raw_count, rng);
    if (count < 2) return;

    for (int a = 0; a < count; ++a) if (p.collided[cell_indices[a]] > 0) p.collided[cell_indices[a]] = 0;

    const Real dV = static_cast<Real>(g.cfg.dx() * g.cfg.dy() * g.cfg.dz());
    const Real rate_prefactor = sub_dt / (static_cast<Real>(n_test) * dV);
    unsigned long long l_tested = 0, l_el = 0, l_inel = 0, l_form = 0;
    Real l_max_prob = Real(0);

    for (int a = 0; a < count - 1; ++a) {
        const int idx1 = cell_indices[a];
        if (!p.active[idx1] || p.collided[idx1] > 0) continue;
        for (int b = a + 1; b < count; ++b) {
            const int idx2 = cell_indices[b];
            if (!p.active[idx2] || p.collided[idx2] > 0) continue;
            ++l_tested;
            int outcome = 0;
            if constexpr (ElasticOnly) {
                if (rxn_flags.enable_elastic && !(pauli_view.cfg.enabled && p.collided[idx1] < 0 && p.collided[idx1] == p.collided[idx2])) {
                    const Real m1 = p.mass[idx1], m2 = p.mass[idx2];
                    const FourVector p1_in{p.E[idx1], p.px[idx1], p.py[idx1], p.pz[idx1]};
                    const FourVector p2_in{p.E[idx2], p.px[idx2], p.py[idx2], p.pz[idx2]};
                    const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
                    constexpr Real pcm_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-12);
                    constexpr Real vmol_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-15);
                    if (kin.p_cm > pcm_eps && kin.v_moller > vmol_eps) {
                        const int id1 = p.species[idx1], id2 = p.species[idx2];
                        if (rxn_flags.enable_nuclear_clusters ||
                            (get_species_info(id1).baryon_num < 2 && get_species_info(id2).baryon_num < 2)) {
                            const Real prob = kin.v_moller * elastic_cross_section_fm2(id1, id2, kin, xs_cfg) * rate_prefactor;
                            if (prob > l_max_prob) l_max_prob = prob;
                            if (prob > Real(1)) portable_atomic_add_ull(&d_stats[4], 1ULL);
                            if (rng.uniform_real() < prob) {
                                Real cos_th = Real(0), phi = Real(0);
                                sample_elastic_angles(id1, id2, kin, xs_cfg, rng, cos_th, phi);
                                FourVector p1_out{}, p2_out{};
                                scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cos_th, phi, p1_out, p2_out);
                                bool ok_p = true;
                                if (pauli_view.cfg.enabled) {
                                    const Real f3 = eval_pauli_f(pauli_view, id1, p.x[idx1], p.y[idx1], p.z[idx1], p1_out.x, p1_out.y, p1_out.z);
                                    const Real f4 = eval_pauli_f(pauli_view, id2, p.x[idx2], p.y[idx2], p.z[idx2], p2_out.x, p2_out.y, p2_out.z);
                                    if (rng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) {
                                        portable_atomic_add_ull(&d_stats[6], 1ULL);
                                        ok_p = false;
                                    }
                                }
                                if (ok_p) {
                                    p.E[idx1] = p1_out.t; p.px[idx1] = p1_out.x; p.py[idx1] = p1_out.y; p.pz[idx1] = p1_out.z;
                                    p.E[idx2] = p2_out.t; p.px[idx2] = p2_out.x; p.py[idx2] = p2_out.y; p.pz[idx2] = p2_out.z;
                                    p.collided[idx1] = p.collided[idx2] = 1;
                                    outcome = 1;
                                }
                            }
                        }
                    }
                }
            } else {
                outcome = try_pair_reaction(
                    p, idx1, idx2, rate_prefactor, g.cfg, xs_cfg, rxn_flags, *d_norms, mf_view, conserve_med_ec,
                    pauli_view, rng, &d_stats[4], &d_stats[6], &l_max_prob);
            }
            if (outcome > 0) {
                if (outcome == 1) ++l_el;
                else if (outcome == 2) ++l_inel;
                else if (outcome == 3) ++l_form;
                break;
            }
        }
    }

    if (l_tested > 0) atomicAdd(&d_stats[0], l_tested);
    if (l_el > 0)     atomicAdd(&d_stats[1], l_el);
    if (l_inel > 0)   atomicAdd(&d_stats[2], l_inel);
    if (l_form > 0)   atomicAdd(&d_stats[3], l_form);
    if (static_cast<double>(l_max_prob) > *d_max_prob) portable_atomic_max_double(d_max_prob, static_cast<double>(l_max_prob));
}

#endif  // TRANSPORT_HAS_CUDA

}  // namespace detail

class TransportStepper {
public:
    TransportStepper(const StepperConfig& step_cfg, const CrossSectionConfig& xs_cfg,
                     ReactionConfig rxn_cfg = ReactionConfig{})
        : step_cfg_(step_cfg), xs_cfg_(xs_cfg), rxn_cfg_(rxn_cfg) {
        rxn_cfg_.norms = compute_spectral_norm_table();
        d_norms_.resize(1);
        d_norms_.copy_from_host(&rxn_cfg_.norms, 1);
        PauliGridConfig pcfg{};
        pcfg.enabled = step_cfg_.pauli_blocking;
        pcfg.p_half_gev = step_cfg_.pauli_p_half_gev;
        if (pcfg.p_half_gev > 0.85) pcfg.np = 16;
        pauli_grid_.configure(pcfg);
        d_ull_stats_.resize(7);
        d_max_prob_.resize(1);
        reset_stats();
    }

    void reset_stats() { d_ull_stats_.zero(); d_max_prob_.zero(); }

    void step(ParticleSystem& particles, SpatialGrid& grid, MeanFieldGrid* mf = nullptr) {
        const double half_dt = 0.5 * step_cfg_.dt_fm;
        const bool use_mf = (mf != nullptr && mf->config().is_active());

        if (use_mf) {
            const bool need_coul0 = !coul_valid_ || (particles.mutation_epoch() != last_coul_epoch_);
            mf->rebuild_potentials(particles, step_cfg_.n_test, need_coul0);
            if (step_cfg_.exact_hamiltonian_projection && !has_h_target_) {
                double e0 = 0.0;
                for (const auto& hp : particles.download()) e0 += hp.E;
                h_target_gev_ = e0 + mf->compute_potential_energy_test_gev(step_cfg_.n_test);
                has_h_target_ = true;
            }
            mf->kick(particles, half_dt);
            mf->drift(particles, half_dt);
            if (step_cfg_.in_medium_energy_conservation) mf->rebuild_potentials(particles, step_cfg_.n_test, true);
        } else {
            drift(particles, grid.config(), half_dt);
        }

        const MeanFieldView mf_view = use_mf ? mf->view() : MeanFieldView{};
        if (step_cfg_.pauli_blocking) {
            pauli_grid_.sync_grid_bounds(grid.config());
            pauli_grid_.rebuild(particles, step_cfg_.n_test);
        }
        if (rxn_cfg_.enable_resonance_2to1_and_decays) decay_resonances(particles, half_dt, step_index_ * 2ULL, mf_view);
        grid.build(particles);
        collide(particles, grid, mf_view);
        if (rxn_cfg_.enable_resonance_2to1_and_decays) decay_resonances(particles, half_dt, step_index_ * 2ULL + 1ULL, mf_view);

        if (use_mf) {
            mf->rebuild_potentials(particles, step_cfg_.n_test, false);
            mf->drift(particles, half_dt);
            mf->rebuild_potentials(particles, step_cfg_.n_test, true);
            mf->kick(particles, half_dt);
            if (step_cfg_.exact_hamiltonian_projection && has_h_target_) {
                mf->project_exact_hamiltonian(particles, step_cfg_.n_test, h_target_gev_);
            }
        } else {
            drift(particles, grid.config(), half_dt);
        }

        particles.compact_if_fragmented();
        if (use_mf) { coul_valid_ = true; last_coul_epoch_ = particles.mutation_epoch(); }
        ++step_index_;
    }

    void drift(ParticleSystem& particles, const GridConfig& gcfg, double dt) {
        const int np = particles.slot_size();
        if (np == 0) return;
        ParticleSoAView pview = particles.view();
        const Real dt_r = static_cast<Real>(dt);
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        detail::drift_particles_kernel<<<(np + TPB - 1) / TPB, TPB>>>(pview, dt_r, gcfg);
        CUDA_CHECK(cudaGetLastError());
#else
        for (int i = 0; i < np; ++i) detail::drift_single_particle(pview, i, dt_r, gcfg);
#endif
    }

    void decay_resonances(ParticleSystem& particles, double dt, std::uint64_t decay_id,
                          const MeanFieldView& mf_view = MeanFieldView{}) {
        const int n_est = particles.slot_size();
        if (n_est == 0) return;
        particles.ensure_headroom(n_est / 2 + 4096);
        const int n_cur = particles.slot_size();
        if (n_cur == 0) return;

        ParticleSoAView pview = particles.view();
        const PauliPhaseSpaceView pauli_view = pauli_grid_.view();
        unsigned long long* d_decays = d_ull_stats_.data() + 5;
        const bool med_ec = step_cfg_.in_medium_energy_conservation;
        const bool med_xs = step_cfg_.in_medium_cross_sections;
        const Real dt_r = static_cast<Real>(dt);
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        detail::decay_resonances_kernel<<<(n_cur + TPB - 1) / TPB, TPB>>>(
            pview, n_cur, dt_r, mf_view, med_ec, med_xs, pauli_view, step_cfg_.seed ^ 0xA5A5A5A5ULL, decay_id, d_decays);
        CUDA_CHECK(cudaGetLastError());
#else
        for (int i = 0; i < n_cur; ++i) {
            PhiloxRng rng(step_cfg_.seed ^ 0xA5A5A5A5ULL, decay_id, static_cast<std::uint64_t>(i) + 0x9E3779B9ULL);
            if (detail::try_resonance_decay(pview, i, dt_r, mf_view, med_ec, med_xs, pauli_view, rng)) *d_decays += 1ULL;
        }
#endif
    }

    void collide(ParticleSystem& particles, SpatialGrid& grid, const MeanFieldView& mf_view = MeanFieldView{}) {
        const int n_active_cells = grid.num_active_cells();
        if (particles.slot_size() < 2 || n_active_cells <= 0) return;

        const int n_sub = (step_cfg_.collision_substeps > 0) ? step_cfg_.collision_substeps : 1;
        const Real sub_dt = static_cast<Real>(step_cfg_.dt_fm / static_cast<double>(n_sub));
        const bool med_ec = step_cfg_.in_medium_energy_conservation;

        ParticleSoAView pview = particles.view();
        GridView gview = grid.view();
        const PauliPhaseSpaceView pauli_view = pauli_grid_.view();
        unsigned long long* d_stats = d_ull_stats_.data();
        double* d_maxp = d_max_prob_.data();

        const ReactionKernelFlags rxn_flags{
            rxn_cfg_.enable_elastic, rxn_cfg_.enable_inelastic_2to2,
            rxn_cfg_.enable_resonance_2to1_and_decays, rxn_cfg_.enable_nuclear_clusters,
            step_cfg_.in_medium_cross_sections, rxn_cfg_.inel_model,
            static_cast<Real>(rxn_cfg_.inelastic_scale)
        };

        for (int sub = 0; sub < n_sub; ++sub) {
            const std::uint64_t sub_counter = step_index_ * static_cast<std::uint64_t>(n_sub) + static_cast<std::uint64_t>(sub);
#if TRANSPORT_HAS_CUDA
            if (step_cfg_.scheme == CollisionScheme::DisjointPairs) {
                detail::collide_disjoint_pairs_kernel<<<n_active_cells, 256>>>(
                    pview, gview, xs_cfg_, rxn_flags, d_norms_.data(), mf_view, med_ec, pauli_view, sub_dt, step_cfg_.n_test,
                    (sub == 0), step_cfg_.seed, sub_counter, d_stats, d_maxp);
            } else {
                constexpr int TPB = 128;
                const bool elastic_only = !rxn_flags.enable_inelastic_2to2 &&
                                          !rxn_flags.enable_resonance_2to1_and_decays &&
                                          !(med_ec && mf_view.cfg.is_active());
                if (elastic_only) {
                    detail::collide_all_pairs_kernel<true><<<(n_active_cells + TPB - 1) / TPB, TPB>>>(
                        pview, gview, xs_cfg_, rxn_flags, d_norms_.data(), mf_view, med_ec, pauli_view, sub_dt, step_cfg_.n_test,
                        step_cfg_.seed, sub_counter, d_stats, d_maxp);
                } else {
                    detail::collide_all_pairs_kernel<false><<<(n_active_cells + TPB - 1) / TPB, TPB>>>(
                        pview, gview, xs_cfg_, rxn_flags, d_norms_.data(), mf_view, med_ec, pauli_view, sub_dt, step_cfg_.n_test,
                        step_cfg_.seed, sub_counter, d_stats, d_maxp);
                }
            }
            CUDA_CHECK(cudaGetLastError());
#else
            const Real dV = static_cast<Real>(gview.cfg.cell_volume_fm3());
            Real l_maxp = static_cast<Real>(*d_maxp);
            for (int a_idx = 0; a_idx < n_active_cells; ++a_idx) {
                const int cid = gview.active_cells[a_idx];
                const int raw_count = gview.cell_counts[cid];
                if (raw_count < 2) continue;
                int* cell_indices = gview.sorted_indices + gview.cell_start[cid];

                if (step_cfg_.scheme == CollisionScheme::DisjointPairs) {
                    PhiloxRng shuf_rng(step_cfg_.seed, sub_counter, static_cast<std::uint64_t>(cid) * 2ULL);
                    const int count = detail::compact_and_shuffle_cell_indices(pview, cell_indices, raw_count, shuf_rng);
                    if (count < 2) continue;
                    const int num_disjoint = count / 2;
                    const Real total_pairs = Real(0.5) * static_cast<Real>(count) * static_cast<Real>(count - 1);
                    const Real prefactor = (total_pairs / static_cast<Real>(num_disjoint)) * sub_dt / (static_cast<Real>(step_cfg_.n_test) * dV);

                    for (int k = 0; k < num_disjoint; ++k) {
                        PhiloxRng rng(step_cfg_.seed, sub_counter, (static_cast<std::uint64_t>(cid) << 24) ^ static_cast<std::uint64_t>(k + 1));
                        d_stats[0] += 1ULL;
                        const int outcome = detail::try_pair_reaction(
                            pview, cell_indices[2 * k], cell_indices[2 * k + 1], prefactor, gview.cfg, xs_cfg_,
                            rxn_flags, rxn_cfg_.norms, mf_view, med_ec, pauli_view, rng, &d_stats[4], &d_stats[6], &l_maxp);
                        if (outcome >= 1 && outcome <= 3) d_stats[outcome] += 1ULL;
                    }
                } else {
                    PhiloxRng rng(step_cfg_.seed, sub_counter, static_cast<std::uint64_t>(cid));
                    const int count = detail::compact_and_shuffle_cell_indices(pview, cell_indices, raw_count, rng);
                    if (count < 2) continue;
                    for (int a = 0; a < count; ++a) if (pview.collided[cell_indices[a]] > 0) pview.collided[cell_indices[a]] = 0;
                    const Real prefactor = sub_dt / (static_cast<Real>(step_cfg_.n_test) * dV);

                    for (int a = 0; a < count - 1; ++a) {
                        const int idx1 = cell_indices[a];
                        if (!pview.active[idx1] || pview.collided[idx1] > 0) continue;
                        for (int b = a + 1; b < count; ++b) {
                            const int idx2 = cell_indices[b];
                            if (!pview.active[idx2] || pview.collided[idx2] > 0) continue;
                            d_stats[0] += 1ULL;
                            const int outcome = detail::try_pair_reaction(
                                pview, idx1, idx2, prefactor, gview.cfg, xs_cfg_, rxn_flags, rxn_cfg_.norms,
                                mf_view, med_ec, pauli_view, rng, &d_stats[4], &d_stats[6], &l_maxp);
                            if (outcome > 0) {
                                if (outcome <= 3) d_stats[outcome] += 1ULL;
                                break;
                            }
                        }
                    }
                }
            }
            if (static_cast<double>(l_maxp) > *d_maxp) *d_maxp = static_cast<double>(l_maxp);
#endif
        }
    }

    StepStats read_stats() const {
        unsigned long long h_ull[7] = {};
        double h_maxp = 0.0;
        d_ull_stats_.copy_to_host(h_ull, 7);
        d_max_prob_.copy_to_host(&h_maxp, 1);
        return StepStats{h_ull[0], h_ull[1], h_ull[2], h_ull[3], h_ull[5], h_ull[4], h_ull[6], h_maxp};
    }

    std::uint64_t step_index() const { return step_index_; }
    const StepperConfig& stepper_config() const { return step_cfg_; }
    const CrossSectionConfig& xs_config() const { return xs_cfg_; }
    const ReactionConfig& reaction_config() const { return rxn_cfg_; }
    const PauliPhaseSpaceGrid& pauli_grid() const { return pauli_grid_; }

private:
    StepperConfig step_cfg_;
    CrossSectionConfig xs_cfg_;
    ReactionConfig rxn_cfg_;
    PauliPhaseSpaceGrid pauli_grid_;
    std::uint64_t step_index_ = 0;
    bool has_h_target_ = false, coul_valid_ = false;
    std::uint64_t last_coul_epoch_ = 0;
    double h_target_gev_ = 0.0;
    DeviceBuffer<SpectralNormTable> d_norms_;
    DeviceBuffer<unsigned long long> d_ull_stats_;
    DeviceBuffer<double> d_max_prob_;
};

}  // namespace transport
