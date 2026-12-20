#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "io/columnar_io.cuh"
#include "io/config_file.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/inelastic_channels.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/cooper_frye_hypersurface.cuh"
#include "sim/flow_observables.cuh"
#include "sim/freezeout_clusters.cuh"
#include "sim/grid.cuh"
#include "sim/hcgf_io.cuh"
#include "sim/hydro_io.cuh"
#include "sim/init_conditions.cuh"
#include "sim/observables.cuh"
#include "sim/particles.cuh"
#include "sim/qmd_ensemble.cuh"
#include "sim/stepper.cuh"

namespace {

using namespace transport;

#define TEST_ASSERT(cond, msg)                                                         \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

GridConfig make_cube_grid(int n, double lo, double hi, BoundaryMode b = BoundaryMode::PeriodicBox) {
    GridConfig g{};
    g.boundary = b;
    g.nx = g.ny = g.nz = n;
    g.xmin = g.ymin = g.zmin = lo;
    g.xmax = g.ymax = g.zmax = hi;
    return g;
}

double dp_norm(const GlobalObservables& a, const GlobalObservables& b) {
    const double dx = a.Px_tot - b.Px_tot, dy = a.Py_tot - b.Py_tot, dz = a.Pz_tot - b.Pz_tot;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

void test_species_table() {
    int n_excited = 0, n_mesons = 0;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        TEST_ASSERT(sp.id == id, "Species ID mismatch");
        TEST_ASSERT(sp.baryon_num >= 0 && sp.baryon_num <= 6, "Baryon number out of range");
        TEST_ASSERT(sp.charge >= -1 && sp.charge <= 4, "Charge out of range");
        TEST_ASSERT(sp.degeneracy == sp.two_J + 1, "Spin degeneracy mismatch g != 2J + 1");
        if (sp.baryon_num == 0) {
            ++n_mesons;
            TEST_ASSERT(sp.pole_mass_gev > 0.13 && sp.pole_mass_gev < 0.15, "Unphysical pion mass");
        } else {
            TEST_ASSERT(sp.pole_mass_gev > 0.90 * sp.baryon_num, "Unphysical baryon/cluster pole mass");
        }
        TEST_ASSERT(sp.rms_radius_fm > 0.5, "Unphysical RMS radius");
        double wp = -1.0, wn = -1.0;
        get_effective_pn_weights(id, wp, wn);
        TEST_ASSERT(wp >= 0.0 && wn >= 0.0 && std::fabs((wp + wn) - sp.baryon_num) < 1.0e-12,
                    "Effective p/n weights must be non-negative and sum to baryon number A");
        if (sp.is_excited) {
            ++n_excited;
            TEST_ASSERT(sp.width_gev > 0.0, "Excited state must have positive width");
        }
    }
    TEST_ASSERT(n_mesons == 3 && n_excited == 47,
                "Expected 3 pions + 47 excited states (4 Delta + 43 A=2..6 nuclear resonances)");
    std::printf("[PASS] test_species_table (58 species: 11 ground + 47 resonances)\n");
}

void test_relativistic_kinematics() {
    PhiloxRng rng(42ULL, 1ULL, 1ULL);

    const double m1 = get_species_info(HE4_2021).pole_mass_gev;
    const double m2 = get_species_info(D_STAR_PN).pole_mass_gev;
    const double p_cm_true = 0.002;
    const double E1_cm = std::sqrt(m1 * m1 + p_cm_true * p_cm_true);
    const double E2_cm = std::sqrt(m2 * m2 + p_cm_true * p_cm_true);

    const double bx = 0.25, by = -0.35, bz = 0.65;
    const double gamma = 1.0 / std::sqrt(1.0 - (bx * bx + by * by + bz * bz));
    const FourVector p1_lab = lorentz_boost_from_cm(m1, E1_cm, 0.0, 0.0,  p_cm_true, bx, by, bz, gamma);
    const FourVector p2_lab = lorentz_boost_from_cm(m2, E2_cm, 0.0, 0.0, -p_cm_true, bx, by, bz, gamma);

    const PairKinematics kin = compute_pair_kinematics(p1_lab, m1, p2_lab, m2);
    TEST_ASSERT(std::fabs(kin.p_cm - p_cm_true) / p_cm_true < 1.0e-11,
                "Cancellation-free p_cm failed near threshold under Lorentz boost");

    const double md = get_species_info(DEUTERON).pole_mass_gev;
    const double mt = get_species_info(TRITON).pole_mass_gev;
    const double mn = get_species_info(NEUTRON).pole_mass_gev;
    const double ma = get_species_info(ALPHA).pole_mass_gev;
    const FourVector pd{std::sqrt(md * md + 0.20 * 0.20 + 0.15 * 0.15 + 0.24 * 0.24), 0.20, -0.15, 0.24};
    const FourVector pt{std::sqrt(mt * mt + 0.10 * 0.10 + 0.25 * 0.25 + 0.13 * 0.13), -0.10, 0.25, -0.13};
    const PairKinematics kin_dt = compute_pair_kinematics(pd, md, pt, mt);
    const double pcm_na = two_body_p_cm(kin_dt.sqrt_s, mn, ma);

    for (int trial = 0; trial < 100; ++trial) {
        const double cos_th = 1.0 - 2.0 * rng.uniform();
        const double phi = phys::TWO_PI * rng.uniform();
        FourVector pn_out{}, pa_out{}, dec1{}, dec2{};
        scatter_general_2to2(pd, pt, kin_dt.sqrt_s, mn, ma, pcm_na, cos_th, phi, pn_out, pa_out);
        TEST_ASSERT(std::fabs((pn_out.t + pa_out.t) - (pd.t + pt.t)) < 1.0e-13, "2->2 energy violation");
        TEST_ASSERT(std::fabs((pn_out.x + pa_out.x) - (pd.x + pt.x)) < 1.0e-13, "2->2 momentum violation");

        const FourVector p_res{pd.t + pt.t, pd.x + pt.x, pd.y + pt.y, pd.z + pt.z};
        decay_isotropic_1to2(p_res, kin_dt.sqrt_s, mn, ma, cos_th, phi, dec1, dec2);
        TEST_ASSERT(std::fabs((dec1.t + dec2.t) - p_res.t) < 1.0e-13, "1->2 decay energy violation");
    }
    std::printf("[PASS] test_relativistic_kinematics (elastic, exothermic 2->2, and 1->2 decay exact to 1e-13)\n");
}

void test_cross_section_hierarchy() {
    CrossSectionConfig cfg{};
    cfg.model = CrossSectionModel::ParametricGlauber;
    const double mp = phys::MASS_PROTON;
    const FourVector p_beam{std::sqrt(mp * mp + 0.45 * 0.45), 0.0, 0.0, 0.45};

    auto sig_with_proton = [&](int target_id) {
        const double mt = get_species_info(target_id).pole_mass_gev;
        const FourVector p_targ{mt, 0.0, 0.0, 0.0};
        return elastic_cross_section_fm2(PROTON, target_id, compute_pair_kinematics(p_beam, mp, p_targ, mt), cfg) *
               phys::FM2_TO_MB;
    };

    const double sig_pp = sig_with_proton(PROTON);
    const double sig_pn = sig_with_proton(NEUTRON);
    const double sig_pd = sig_with_proton(DEUTERON);
    const double sig_pdstar = sig_with_proton(D_STAR_PN);
    const double sig_phe4 = sig_with_proton(ALPHA);
    const double sig_phe4_exc = sig_with_proton(HE4_2021);

    TEST_ASSERT(sig_pn > sig_pp && sig_pd > sig_pp && sig_phe4 > sig_pd, "Cluster cross-section ordering failed");
    TEST_ASSERT(sig_pdstar > sig_pd && sig_phe4_exc > sig_phe4, "Excited-state spatial swelling ordering failed");
    std::printf("[PASS] test_cross_section_hierarchy (pp=%.1f, pn=%.1f, pd=%.1f, pd*=%.1f, p4He=%.1f, p4He*=%.1f mb)\n",
                sig_pp, sig_pn, sig_pd, sig_pdstar, sig_phe4, sig_phe4_exc);
}

void test_breit_wigner_spectral_properties() {
    const SpectralNormTable norms = compute_spectral_norm_table();

    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (!sp.is_excited) continue;

        const double m_min = resonance_min_mass(id);
        const double m_max = resonance_max_mass(id);
        const double m0 = sp.pole_mass_gev;

        TEST_ASSERT(m0 > m_min, "Resonance pole mass must lie above lowest decay threshold");
        TEST_ASSERT(total_width_gev(id, m_min - 1.0e-5) == 0.0, "Width must vanish below threshold");
        TEST_ASSERT(spectral_function(id, m_min - 1.0e-5, norms) == 0.0, "Spectral function must vanish below threshold");
        TEST_ASSERT(std::fabs(total_width_gev(id, m0) - sp.width_gev) / sp.width_gev < 1.0e-12,
                    "Total width at pole mass m0 must equal sp.width_gev");

        const double w_c = 8.0 * sp.width_gev;
        const double segs[4] = {m_min, std::max(m_min, m0 - w_c), std::min(m_max, m0 + w_c), m_max};
        double area = 0.0;
        for (int sg = 0; sg < 3; ++sg) {
            if (segs[sg + 1] <= segs[sg]) continue;
            constexpr int N_CHK = 2000;
            const double dm = (segs[sg + 1] - segs[sg]) / N_CHK;
            for (int k = 0; k < N_CHK; ++k)
                area += spectral_function(id, segs[sg] + (k + 0.5) * dm, norms) * dm;
        }
        TEST_ASSERT(std::fabs(area - 1.0) < 5.0e-3, "Breit-Wigner spectral function failed unit integral check");

        const ResonanceDecaySpec dspec = get_decay_spec(id);
        TEST_ASSERT(dspec.n_branches >= 1, "Excited state must have at least 1 decay branch");
        for (int b = 0; b < dspec.n_branches; ++b) {
            const SpeciesInfo da = get_species_info(dspec.branches[b].d1);
            const SpeciesInfo db = get_species_info(dspec.branches[b].d2);
            TEST_ASSERT(da.baryon_num + db.baryon_num == sp.baryon_num && da.charge + db.charge == sp.charge,
                        "Baryon or charge conservation violated in decay table");
        }
    }

    for (int ch = 0; ch < NUM_INELASTIC_2TO2_CHANNELS; ++ch) {
        const BinaryInelasticChannel c = get_inelastic_2to2_channel(ch);
        const SpeciesInfo sa = get_species_info(c.a), sb = get_species_info(c.b);
        const SpeciesInfo sc = get_species_info(c.c), sd = get_species_info(c.d);
        TEST_ASSERT(sa.baryon_num + sb.baryon_num == sc.baryon_num + sd.baryon_num &&
                    sa.charge + sb.charge == sc.charge + sd.charge,
                    "Baryon or charge conservation violated in 2 <-> 2 channel table");
    }
    std::printf("[PASS] test_breit_wigner_spectral_properties (47 spectral functions + %d inelastic channels verified)\n",
                NUM_INELASTIC_2TO2_CHANNELS);
}

void test_stochastic_boltzmann_rate() {
    const GridConfig gcfg = make_cube_grid(1, 0.0, 10.0);
    MixtureConfig mix{};
    mix.include_ground_clusters = mix.include_excited_dstar = mix.include_excited_he4 = false;

    const int n_part = 251;
    auto host_p = init_box_ensemble(n_part, gcfg, 0.050, 0.050, 0.900, 0.0, mix, 777ULL);

    CrossSectionConfig xs_cfg{};
    xs_cfg.model = CrossSectionModel::ConstantIsotropic;
    xs_cfg.angular_mode = AngularMode::Isotropic;
    xs_cfg.sigma_const_mb = 30.0;
    const double sigma_fm2 = 30.0 * phys::MB_TO_FM2;

    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.05;
    step_cfg.n_test = 5;
    step_cfg.collision_substeps = 1;

    ReactionConfig rxn_cfg{};
    rxn_cfg.enable_elastic = true;
    rxn_cfg.enable_inelastic_2to2 = rxn_cfg.enable_resonance_2to1_and_decays = false;

    double exact_rate_per_step = 0.0;
    for (int i = 0; i < n_part; ++i) {
        const FourVector pi{host_p[i].E, host_p[i].px, host_p[i].py, host_p[i].pz};
        for (int j = i + 1; j < n_part; ++j) {
            const FourVector pj{host_p[j].E, host_p[j].px, host_p[j].py, host_p[j].pz};
            const PairKinematics kin = compute_pair_kinematics(pi, host_p[i].mass, pj, host_p[j].mass);
            exact_rate_per_step += kin.v_moller * sigma_fm2 * step_cfg.dt_fm / (step_cfg.n_test * gcfg.cell_volume_fm3());
        }
    }

    for (CollisionScheme scheme : {CollisionScheme::DisjointPairs, CollisionScheme::AllPairs}) {
        step_cfg.scheme = scheme;
        TransportStepper stepper(step_cfg, xs_cfg, rxn_cfg);
        SpatialGrid grid(gcfg);
        ParticleSystem particles;

        constexpr int N_TRIALS = 2000;
        for (int t = 0; t < N_TRIALS; ++t) {
            particles.upload(host_p);
            grid.build(particles);
            stepper.step(particles, grid);
        }
        const double expected_total = exact_rate_per_step * N_TRIALS;
        const double observed_total = static_cast<double>(stepper.read_stats().collisions_elastic);
        const double rel_diff = std::fabs(observed_total - expected_total) / expected_total;

        TEST_ASSERT(rel_diff < 0.09, "Stochastic Boltzmann collision rate deviated from analytic expectation");
        std::printf("[PASS] test_stochastic_boltzmann_rate [%s]: obs=%.1f vs exact=%.1f (diff=%.2f%%)\n",
                    (scheme == CollisionScheme::DisjointPairs) ? "DisjointPairs" : "AllPairs",
                    observed_total, expected_total, 100.0 * rel_diff);
    }
}

void test_detailed_balance_2to1_resonances() {
    const GridConfig gcfg = make_cube_grid(5, 0.0, 15.0);
    MixtureConfig mix{};
    mix.include_nucleons = mix.include_excited_dstar = mix.use_breit_wigner = true;
    mix.include_ground_clusters = mix.include_excited_he4 = false;
    mix.cluster_yield_boost = mix.excited_yield_boost = 1.0;

    const double T_gev = 0.060, mu_B_gev = 0.850;
    const int n_test = 60;
    const int n_init = grand_canonical_test_particles(gcfg, n_test, T_gev, mu_B_gev, 0.0, mix);
    auto host_p = init_box_ensemble(n_init, gcfg, T_gev, T_gev, mu_B_gev, 0.0, mix, 2026ULL);

    CrossSectionConfig xs_cfg{};
    xs_cfg.model = CrossSectionModel::ConstantIsotropic;
    xs_cfg.sigma_const_mb = 20.0;

    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.10;
    step_cfg.n_test = n_test;
    step_cfg.collision_substeps = 2;

    ReactionConfig rxn_cfg{};
    rxn_cfg.enable_elastic = rxn_cfg.enable_resonance_2to1_and_decays = true;
    rxn_cfg.enable_inelastic_2to2 = false;

    ParticleSystem particles;
    particles.upload(host_p);
    SpatialGrid grid(gcfg);
    TransportStepper stepper(step_cfg, xs_cfg, rxn_cfg);
    ObservableCalculator obs_calc;

    const GlobalObservables obs0 = obs_calc.compute(particles);
    const int dstar0 = obs0.counts[D_STAR_NN] + obs0.counts[D_STAR_PN] + obs0.counts[D_STAR_PP];
    const double m_dstar0 = obs0.mean_mass(D_STAR_PN);

    for (int s = 0; s < 80; ++s) stepper.step(particles, grid);

    const GlobalObservables obs1 = obs_calc.compute(particles);
    const StepStats st = stepper.read_stats();
    const int dstar1 = obs1.counts[D_STAR_NN] + obs1.counts[D_STAR_PN] + obs1.counts[D_STAR_PP];
    const double m_dstar1 = obs1.mean_mass(D_STAR_PN);

    TEST_ASSERT(st.formations_2to1 > 1000 && st.decays_1to2 > 1000, "Expected >1000 2<->1 events");
    const double rate_imb = std::fabs(static_cast<double>(st.formations_2to1) - static_cast<double>(st.decays_1to2)) /
                            static_cast<double>(st.formations_2to1);
    const double yield_drift = std::fabs(static_cast<double>(dstar1 - dstar0)) / static_cast<double>(dstar0);

    TEST_ASSERT(rate_imb < 0.08, "2 <-> 1 formation/decay rate detailed balance violated");
    TEST_ASSERT(yield_drift < 0.12, "Equilibrium d* yield drifted under 2 <-> 1 dynamics");
    TEST_ASSERT(std::fabs(m_dstar1 - m_dstar0) < 0.004, "Off-shell Breit-Wigner mean mass drifted");
    TEST_ASSERT(std::fabs(obs1.E_tot - obs0.E_tot) / obs0.E_tot < 1.0e-11, "Energy conservation violated");
    TEST_ASSERT(obs1.baryon_tot == obs0.baryon_tot && obs1.charge_tot == obs0.charge_tot, "B/Q violated");

    std::printf("[PASS] test_detailed_balance_2to1_resonances (form=%llu vs dec=%llu [%.2f%%], N_d*: %d -> %d, <m_d*>: %.4f -> %.4f GeV)\n",
                st.formations_2to1, st.decays_1to2, 100.0 * rate_imb, dstar0, dstar1, m_dstar0, m_dstar1);
}

void test_detailed_balance_full_chemical_network() {
    const GridConfig gcfg = make_cube_grid(10, 0.0, 18.0);
    MixtureConfig mix{};
    mix.use_breit_wigner = true;
    mix.cluster_yield_boost = mix.excited_yield_boost = 1.0;

    const double T_gev = 0.060, mu_B_gev = 0.820;
    const int n_test = 30;
    const int n_init = grand_canonical_test_particles(gcfg, n_test, T_gev, mu_B_gev, 0.0, mix);
    auto host_p = init_box_ensemble(n_init, gcfg, T_gev, T_gev, mu_B_gev, 0.0, mix, 8888ULL);

    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.10;
    step_cfg.n_test = n_test;
    step_cfg.collision_substeps = 2;

    ReactionConfig rxn_cfg{};
    rxn_cfg.inelastic_scale = 1.5;

    ParticleSystem particles;
    particles.upload(host_p);
    SpatialGrid grid(gcfg);
    TransportStepper stepper(step_cfg, CrossSectionConfig{}, rxn_cfg);
    ObservableCalculator obs_calc;

    const GlobalObservables obs0 = obs_calc.compute(particles);
    const int d0 = obs0.counts[DEUTERON];
    const int dstar0 = obs0.counts[D_STAR_NN] + obs0.counts[D_STAR_PN] + obs0.counts[D_STAR_PP];

    for (int s = 0; s < 60; ++s) stepper.step(particles, grid);

    const GlobalObservables obs1 = obs_calc.compute(particles);
    const StepStats st = stepper.read_stats();
    const int d1 = obs1.counts[DEUTERON];
    const int dstar1 = obs1.counts[D_STAR_NN] + obs1.counts[D_STAR_PN] + obs1.counts[D_STAR_PP];

    TEST_ASSERT(st.collisions_inelastic_2to2 > 400, "Expected substantial 2<->2 inelastic reactions");
    TEST_ASSERT(std::fabs(static_cast<double>(d1 - d0)) / std::max(1, d0) < 0.14, "Deuteron yield drifted");
    TEST_ASSERT(std::fabs(static_cast<double>(dstar1 - dstar0)) / std::max(1, dstar0) < 0.14, "d* yield drifted");
    TEST_ASSERT(std::fabs(obs1.E_tot - obs0.E_tot) / obs0.E_tot < 1.0e-11, "Energy conservation violated");
    TEST_ASSERT(obs1.baryon_tot == obs0.baryon_tot && obs1.charge_tot == obs0.charge_tot, "B/Q violated");

    std::printf("[PASS] test_detailed_balance_full_chemical_network (inel22=%llu, form=%llu, dec=%llu, d:%d->%d, d*:%d->%d)\n",
                st.collisions_inelastic_2to2, st.formations_2to1, st.decays_1to2, d0, d1, dstar0, dstar1);
}

void test_dynamic_cluster_nucleosynthesis() {
    const GridConfig gcfg = make_cube_grid(5, 0.0, 13.0);
    MixtureConfig mix{};
    mix.include_ground_clusters = mix.include_excited_dstar = mix.include_excited_he4 = false;

    auto host_p = init_box_ensemble(24000, gcfg, 0.060, 0.060, 0.860, 0.0, mix, 4242ULL);

    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.15;
    step_cfg.n_test = 10;
    step_cfg.collision_substeps = 2;

    ReactionConfig rxn_cfg{};
    rxn_cfg.inelastic_scale = 2.5;

    ParticleSystem particles;
    particles.upload(host_p);
    SpatialGrid grid(gcfg);
    TransportStepper stepper(step_cfg, CrossSectionConfig{}, rxn_cfg);
    ObservableCalculator obs_calc;

    const GlobalObservables obs0 = obs_calc.compute(particles);
    TEST_ASSERT(obs0.counts[PROTON] + obs0.counts[NEUTRON] == 24000, "Initial state must be 100% nucleons");

    for (int s = 0; s < 80; ++s) stepper.step(particles, grid);

    const GlobalObservables obs1 = obs_calc.compute(particles);
    const int n_d = obs1.counts[DEUTERON];
    const int n_dstar = obs1.counts[D_STAR_NN] + obs1.counts[D_STAR_PN] + obs1.counts[D_STAR_PP];
    const int n_a3 = obs1.counts[TRITON] + obs1.counts[HELION];
    const int n_he4 = obs1.counts[ALPHA];
    int n_a4star = 0;
    for (int id = 0; id < NUM_SPECIES; ++id)
        if (is_a4_excited(id)) n_a4star += obs1.counts[id];

    TEST_ASSERT(n_d > 200 && n_dstar > 200 && n_a3 > 15 && n_he4 + n_a4star >= 3,
                "Failed to synthesize d, d*, A=3, and A=4 clusters from pure nucleons");
    TEST_ASSERT(std::fabs(obs1.E_tot - obs0.E_tot) / obs0.E_tot < 1.0e-11, "Energy conservation violated");
    TEST_ASSERT(obs1.baryon_tot == obs0.baryon_tot && obs1.charge_tot == obs0.charge_tot, "B/Q violated");

    std::printf("[PASS] test_dynamic_cluster_nucleosynthesis (0 clusters -> d=%d, d*=%d, A3=%d, 4He=%d, 4He*=%d, |dE|/E=%.2e)\n",
                n_d, n_dstar, n_a3, n_he4, n_a4star, std::fabs(obs1.E_tot - obs0.E_tot) / obs0.E_tot);
}

void test_reactive_expanding_fireball() {
    const GridConfig gcfg = make_cube_grid(8, -12.0, 12.0, BoundaryMode::OpenExpanding);
    MixtureConfig mix{};
    mix.cluster_yield_boost = 3.0;
    mix.excited_yield_boost = 6.0;

    ParticleSystem particles;
    particles.upload(init_expanding_fireball(8000, 5.0, 0.35, 0.050, 0.850, 0.0, mix, 31415ULL));

    SpatialGrid grid(gcfg);
    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.25;
    step_cfg.n_test = 10;
    step_cfg.collision_substeps = 2;

    TransportStepper stepper(step_cfg, CrossSectionConfig{}, ReactionConfig{});
    ObservableCalculator obs_calc;

    const GlobalObservables obs0 = obs_calc.compute(particles);
    for (int s = 0; s < 40; ++s) stepper.step(particles, grid);
    const GlobalObservables obs1 = obs_calc.compute(particles);
    const StepStats st = stepper.read_stats();

    TEST_ASSERT(obs1.rms_radius() > obs0.rms_radius() + 1.5, "Fireball RMS radius did not expand");
    TEST_ASSERT(std::fabs(obs1.E_tot - obs0.E_tot) / obs0.E_tot < 1.0e-11, "Energy conservation violated");
    TEST_ASSERT(obs1.baryon_tot == obs0.baryon_tot && obs1.charge_tot == obs0.charge_tot, "B/Q violated");
    TEST_ASSERT(st.decays_1to2 > 50 && st.collisions_inelastic_2to2 > 20, "Expected active inelastic/decay channels");

    std::printf("[PASS] test_reactive_expanding_fireball (R_rms: %.2f -> %.2f fm, el=%llu, inel=%llu, form=%llu, dec=%llu)\n",
                obs0.rms_radius(), obs1.rms_radius(), st.collisions_elastic,
                st.collisions_inelastic_2to2, st.formations_2to1, st.decays_1to2);
}

void test_eos_saturation_and_momentum_dependence() {
    for (EOSPreset preset : {EOSPreset::SkyrmeSoft, EOSPreset::SkyrmeStiff, EOSPreset::MDSoft, EOSPreset::MDStiff}) {
        const MeanFieldConfig cfg = make_mean_field_config(preset);
        constexpr double h = 1.0e-4;
        const double e0 = cold_eos_energy_per_nucleon_gev(1.0, cfg);
        const double ep = cold_eos_energy_per_nucleon_gev(1.0 + h, cfg);
        const double em = cold_eos_energy_per_nucleon_gev(1.0 - h, cfg);
        const double de = (ep - em) / (2.0 * h);
        const double K0_num_mev = 9.0 * ((ep - 2.0 * e0 + em) / (h * h)) * 1.0e3;

        TEST_ASSERT(std::fabs(e0 * 1.0e3 - (-16.0)) < 1.0e-5, "EoS E/A(rho0) != -16.0 MeV");
        TEST_ASSERT(std::fabs(de) < 1.0e-7, "EoS saturation pressure != 0");
        TEST_ASSERT(std::fabs(K0_num_mev - cfg.K0_mev) < 0.05, "EoS K_0 mismatch at rho_0");
    }

    const MeanFieldConfig md = make_mean_field_config(EOSPreset::MDSoft);
    double alpha1 = 1.0, da = 0.0, d2a = 0.0;
    cold_fermi_md_factors(1.0, md.rho0_fm3, md.Lambda_md_gev, alpha1, da, d2a);
    const double u_p0 = (md.A_sk_gev + md.B_sk_gev + 0.5 * md.C_md_gev * (alpha1 + 1.0)) * 1.0e3;
    const double u_p1 = (md.A_sk_gev + md.B_sk_gev +
                         0.5 * md.C_md_gev * (alpha1 + 1.0 / (1.0 + 1.0 / (md.Lambda_md_gev * md.Lambda_md_gev)))) * 1.0e3;
    TEST_ASSERT(u_p0 < -60.0 && u_p1 > 0.0, "MD optical potential failed attractive-to-repulsive transition");

    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * md.rho0_fm3);
    const double denom = 1.0 + (pF * pF) / (md.Lambda_md_gev * md.Lambda_md_gev);
    const double mstar_over_m =
        1.0 / (1.0 - (phys::MASS_NUCLEON_AVG * md.C_md_gev) / (md.Lambda_md_gev * md.Lambda_md_gev * denom * denom));
    TEST_ASSERT(mstar_over_m > 0.65 && mstar_over_m < 0.75, "Expected Landau m*(p_F)/m ~ 0.70 for MDSoft");

    std::printf("[PASS] test_eos_saturation_and_md (E/A=-16.00 MeV, K0=200/215/380 MeV, U(0)=%.1f->U(1GeV)=+%.1f MeV, m*/m=%.3f)\n",
                u_p0, u_p1, mstar_over_m);
}

void test_vlasov_meanfield_conservation_and_spinodal() {
    const GridConfig gcfg = make_cube_grid(12, -12.0, 12.0);
    MixtureConfig mix{};
    mix.cluster_yield_boost = 3.0;
    mix.excited_yield_boost = 4.0;

    ParticleSystem particles;
    particles.upload(init_expanding_fireball(12000, 5.2, 0.05, 0.015, 0.860, -0.005, mix, 555ULL));

    SpatialGrid grid(gcfg);
    MeanFieldGrid mf(make_mean_field_config(EOSPreset::MDSoft), gcfg);
    StepperConfig step_cfg{};
    step_cfg.dt_fm = 0.20;
    step_cfg.n_test = 150;

    ReactionConfig rxn_cfg{};
    rxn_cfg.enable_elastic = rxn_cfg.enable_inelastic_2to2 = rxn_cfg.enable_resonance_2to1_and_decays = false;

    TransportStepper stepper(step_cfg, CrossSectionConfig{}, rxn_cfg);
    ObservableCalculator obs_calc;

    mf.rebuild_potentials(particles, step_cfg.n_test);
    const GlobalObservables obs0 = obs_calc.compute(particles);
    const double H0 = obs0.E_tot + mf.compute_potential_energy_test_gev(step_cfg.n_test);

    for (int s = 0; s < 40; ++s) stepper.step(particles, grid, &mf);

    mf.rebuild_potentials(particles, step_cfg.n_test);
    const GlobalObservables obs1 = obs_calc.compute(particles);
    const double H1 = obs1.E_tot + mf.compute_potential_energy_test_gev(step_cfg.n_test);
    const double dP = dp_norm(obs1, obs0);
    const double rel_dH = std::fabs(H1 - H0) / H0;

    TEST_ASSERT(dP < 1.0e-11, "Total 3-momentum conservation violated on CIC Vlasov lattice");
    TEST_ASSERT(rel_dH < 1.0e-3, "Symplectic Vlasov Hamiltonian drift exceeded tolerance");

    const GridConfig sp_grid = make_cube_grid(10, 0.0, 20.0);
    MixtureConfig nuc_only{};
    nuc_only.include_ground_clusters = nuc_only.include_excited_dstar = nuc_only.include_excited_he4 = false;
    auto sp_init = init_box_ensemble(12800, sp_grid, 0.004, 0.004, 0.900, 0.0, nuc_only, 909ULL);
    for (auto& hp : sp_init) {
        hp.x = detail::wrap_periodic(hp.x + 0.55 * std::sin(2.0 * phys::TWO_PI * hp.x / 20.0), 0.0, 20.0);
        hp.y = detail::wrap_periodic(hp.y + 0.55 * std::sin(2.0 * phys::TWO_PI * hp.y / 20.0), 0.0, 20.0);
    }

    auto run_contrast = [&](EOSPreset pset) {
        ParticleSystem ps; ps.upload(sp_init);
        SpatialGrid sg(sp_grid);
        MeanFieldGrid mfg(make_mean_field_config(pset != EOSPreset::None ? pset : EOSPreset::MDSoft), sp_grid);
        StepperConfig sc{}; sc.dt_fm = 0.50; sc.n_test = 30;
        ReactionConfig rc{}; rc.enable_inelastic_2to2 = rc.enable_resonance_2to1_and_decays = false;
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        for (int s = 0; s < 75; ++s) stp.step(ps, sg, (pset != EOSPreset::None) ? &mfg : nullptr);
        mfg.rebuild_potentials(ps, sc.n_test);
        return mfg.density_contrast_rms();
    };

    const double c_free = run_contrast(EOSPreset::None);
    const double c_md = run_contrast(EOSPreset::MDSoft);
    TEST_ASSERT(c_md > 1.8 * c_free, "Expected spinodal mean-field attraction to amplify density clumping");

    std::printf("[PASS] test_vlasov_and_spinodal (|dP|=%.2e, |dH|/H=%.2e, spinodal contrast: free=%.3f vs MD=%.3f)\n",
                dP, rel_dH, c_free, c_md);
}

void test_hic_and_hydro_binary_output() {
    double y_cm = 0.0;
    const int A_nuc = 197, Z_nuc = 79, n_test = 15;
    auto hic_p = init_heavy_ion_collision(A_nuc, Z_nuc, n_test, 250.0, 5.5, 4242ULL, y_cm);
    TEST_ASSERT(static_cast<int>(hic_p.size()) == 2 * A_nuc * n_test, "HIC nucleon count mismatch");
    TEST_ASSERT(std::fabs(y_cm - 0.35723) < 1.0e-3, "Au+Au 250 AMeV y_cm_beam mismatch");

    ParticleSystem ps; ps.upload(hic_p);
    const GlobalObservables obs = ObservableCalculator{}.compute(ps);
    TEST_ASSERT(obs.baryon_tot == 2LL * A_nuc * n_test && obs.charge_tot == 2LL * Z_nuc * n_test, "HIC B/Q mismatch");
    TEST_ASSERT(std::sqrt(obs.Px_tot * obs.Px_tot + obs.Py_tot * obs.Py_tot + obs.Pz_tot * obs.Pz_tot) < 1.0e-11,
                "HIC equal-velocity CM frame total 3-momentum non-zero");

    const GridConfig gcfg = make_cube_grid(16, -24.0, 24.0, BoundaryMode::OpenExpanding);
    const std::string tmp_dir = "/tmp/test_chyd_dump";
    write_hydro_grid_binary(tmp_dir, 0, 0, 0.0, n_test, gcfg, make_mean_field_config(EOSPreset::MDSoft), hic_p);

    std::ifstream in(tmp_dir + "/hydro_grid_0000.bin", std::ios::binary);
    TEST_ASSERT(in.good(), "Failed to open binary CHYD hydro grid file");
    HydroGridHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(HydroGridHeader));
    TEST_ASSERT(hdr.magic == 0x44594843U && hdr.n_fields == 8 && hdr.nx == 16, "CHYD header invalid");

    const int nc = gcfg.num_cells();
    std::vector<float> fields(static_cast<std::size_t>(8 * nc));
    in.read(reinterpret_cast<char*>(fields.data()), static_cast<std::streamsize>(fields.size() * sizeof(float)));
    in.close();
    std::filesystem::remove_all(tmp_dir);

    double b_int = 0.0, max_nb_lrf = 0.0, max_eps_lrf = 0.0;
    const double dV = gcfg.cell_volume_fm3();
    for (int c = 0; c < nc; ++c) {
        b_int += static_cast<double>(fields[c]) * dV;
        max_nb_lrf = std::max(max_nb_lrf, static_cast<double>(fields[nc + c]));
        max_eps_lrf = std::max(max_eps_lrf, static_cast<double>(fields[4 * nc + c]));
    }
    TEST_ASSERT(std::fabs(b_int - 2.0 * A_nuc) / (2.0 * A_nuc) < 2.0e-3, "Integrated rho_B_lab * dV != 2 * A_nuc");
    TEST_ASSERT(max_nb_lrf > 0.10 && max_eps_lrf > 0.09, "Expected nuclear-density core in CHYD fields");
    std::printf("[PASS] test_hic_and_hydro_binary_output (int rho_B dV = %.2f / %d, max n_B = %.3f fm^-3, max eps = %.3f GeV/fm^3)\n",
                b_int, 2 * A_nuc, max_nb_lrf, max_eps_lrf);
}

void test_in_medium_collision_energy_conservation() {
    const GridConfig gcfg = make_cube_grid(10, 0.0, 20.0);
    MixtureConfig mix{};
    mix.cluster_yield_boost = mix.excited_yield_boost = 2.0;
    auto init_p = init_box_ensemble(20000, gcfg, 0.035, 0.135, 0.860, 0.0, mix, 7777ULL);

    auto run_aniso_md = [&](bool med_ec, bool exact_proj, double& out_rel_dH, double& out_dP) {
        ParticleSystem ps; ps.upload(init_p);
        SpatialGrid sg(gcfg);
        MeanFieldGrid mf(make_mean_field_config(EOSPreset::MDStiff), gcfg);
        StepperConfig sc{};
        sc.dt_fm = 0.20;
        sc.n_test = 16;
        sc.collision_substeps = 2;
        sc.in_medium_energy_conservation = med_ec;
        sc.exact_hamiltonian_projection = exact_proj;
        TransportStepper stp(sc, CrossSectionConfig{}, ReactionConfig{});
        ObservableCalculator oc;

        mf.rebuild_potentials(ps, sc.n_test);
        const GlobalObservables o0 = oc.compute(ps);
        const double H0 = o0.E_tot + mf.compute_potential_energy_test_gev(sc.n_test);
        for (int s = 0; s < 45; ++s) stp.step(ps, sg, &mf);
        mf.rebuild_potentials(ps, sc.n_test);
        const GlobalObservables o1 = oc.compute(ps);
        const double H1 = o1.E_tot + mf.compute_potential_energy_test_gev(sc.n_test);

        TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot, "B/Q violated in in-medium EC");
        out_rel_dH = std::fabs(H1 - H0) / std::fabs(H0);
        out_dP = dp_norm(o1, o0);
    };

    double dH_off = 0.0, dP_off = 0.0, dH_on = 0.0, dP_on = 0.0, dH_ex = 0.0, dP_ex = 0.0;
    run_aniso_md(false, false, dH_off, dP_off);
    run_aniso_md(true, false, dH_on, dP_on);
    run_aniso_md(true, true, dH_ex, dP_ex);
    TEST_ASSERT(dP_on < 1.0e-10 && dP_ex < 1.0e-10, "3-momentum drift in in-medium EC mode");
    TEST_ASSERT(dH_on < 0.35 * dH_off && dH_on < 1.0e-3, "In-medium EC failed to suppress MD energy drift");
    TEST_ASSERT(dH_ex < 1.0e-11, "Exact Hamiltonian projection failed to lock |dH|/H < 1e-11");
    std::printf("[PASS] test_in_medium_collision_energy_conservation (|dH|/H: OFF=%.2e -> ON=%.2e -> EXACT=%.2e, |dP|=%.2e)\n",
                dH_off, dH_on, dH_ex, dP_ex);
}

void test_pion_delta_cross_sections_and_detailed_balance() {
    const SpectralNormTable norms = compute_spectral_norm_table();
    const double mp = get_species_info(PROTON).pole_mass_gev;
    const double mpi = get_species_info(PION_PLUS).pole_mass_gev;
    const double m0 = get_species_info(DELTA_PLUSPLUS).pole_mass_gev;
    const double q0 = two_body_p_cm(m0, mp, mpi);
    const FourVector p_p{std::sqrt(mp * mp + q0 * q0), 0.0, 0.0, q0};
    const FourVector p_pi{std::sqrt(mpi * mpi + q0 * q0), 0.0, 0.0, -q0};
    const PairKinematics kin = compute_pair_kinematics(p_p, mp, p_pi, mpi);

    const double sig_dpp_mb =
        (formation_vmoller_sigma_fm2(PROTON, PION_PLUS, p_p, p_pi, m0, DELTA_PLUSPLUS, norms) / kin.v_moller) * phys::FM2_TO_MB;
    const double sig_d0_mb =
        (formation_vmoller_sigma_fm2(PROTON, PION_MINUS, p_p, p_pi, m0, DELTA_ZERO, norms) / kin.v_moller) * phys::FM2_TO_MB;
    TEST_ASSERT(sig_dpp_mb > 180.0 && sig_dpp_mb < 220.0, "Expected PDG ~198 mb peak for pi+ p -> Delta++");
    TEST_ASSERT(std::fabs(sig_dpp_mb / sig_d0_mb - 3.0) < 0.02, "Expected 3:1 Clebsch-Gordan ratio");

    const GridConfig gcfg = make_cube_grid(8, 0.0, 16.0);
    MixtureConfig mix{};
    mix.include_ground_clusters = mix.include_pions = mix.include_deltas = true;
    mix.include_excited_dstar = mix.include_excited_he4 = false;

    const double T_gev = 0.105, mu_B_gev = 0.720;
    const int n_test = 25;
    const int n_init = grand_canonical_test_particles(gcfg, n_test, T_gev, mu_B_gev, 0.0, mix);
    ParticleSystem ps;
    ps.upload(init_box_ensemble(n_init, gcfg, T_gev, T_gev, mu_B_gev, 0.0, mix, 9191ULL));

    SpatialGrid grid(gcfg);
    StepperConfig sc{}; sc.dt_fm = 0.08; sc.n_test = n_test; sc.collision_substeps = 2;
    TransportStepper stepper(sc, CrossSectionConfig{}, ReactionConfig{});
    ObservableCalculator oc;

    const GlobalObservables o0 = oc.compute(ps);
    const int pi0_tot = o0.counts[PION_MINUS] + o0.counts[PION_ZERO] + o0.counts[PION_PLUS];
    const int del0_tot = o0.counts[DELTA_MINUS] + o0.counts[DELTA_ZERO] + o0.counts[DELTA_PLUS] + o0.counts[DELTA_PLUSPLUS];
    for (int s = 0; s < 50; ++s) stepper.step(ps, grid);
    const GlobalObservables o1 = oc.compute(ps);
    const StepStats st = stepper.read_stats();
    const int pi1_tot = o1.counts[PION_MINUS] + o1.counts[PION_ZERO] + o1.counts[PION_PLUS];
    const int del1_tot = o1.counts[DELTA_MINUS] + o1.counts[DELTA_ZERO] + o1.counts[DELTA_PLUS] + o1.counts[DELTA_PLUSPLUS];

    TEST_ASSERT(st.formations_2to1 > 1000 && st.decays_1to2 > 1000 && st.collisions_inelastic_2to2 > 300,
                "Expected active pi+N <-> Delta and N+N <-> N+Delta reactions");
    TEST_ASSERT(std::fabs(static_cast<double>(pi1_tot - pi0_tot)) / pi0_tot < 0.10, "Pion equilibrium yield drifted");
    TEST_ASSERT(std::fabs(static_cast<double>(del1_tot - del0_tot)) / del0_tot < 0.14, "Delta equilibrium yield drifted");
    TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot, "Signed Q or B violated");
    TEST_ASSERT(std::fabs(o1.E_tot - o0.E_tot) / o0.E_tot < 1.0e-11, "Energy conservation violated in pi-Delta box");
    std::printf("[PASS] test_pion_delta_detailed_balance (sig_pk=%.1f/%.1f mb [%.2f], pi:%d->%d, Delta:%d->%d)\n",
                sig_dpp_mb, sig_d0_mb, sig_dpp_mb / sig_d0_mb, pi0_tot, pi1_tot, del0_tot, del1_tot);
}

void test_hic_pion_and_delta_production() {
    double y_cm = 0.0;
    const int A_nuc = 197, Z_nuc = 79, n_test = 15;
    auto hic_p = init_heavy_ion_collision(A_nuc, Z_nuc, n_test, 800.0, 3.0, 2027ULL, y_cm);

    const GridConfig gcfg = make_cube_grid(16, -20.0, 20.0, BoundaryMode::OpenExpanding);
    ParticleSystem ps; ps.upload(hic_p);
    SpatialGrid sg(gcfg);
    MeanFieldGrid mf(make_mean_field_config(EOSPreset::MDSoft), gcfg);
    StepperConfig sc{};
    sc.dt_fm = 0.25; sc.n_test = n_test; sc.collision_substeps = 2;
    sc.in_medium_energy_conservation = sc.exact_hamiltonian_projection = true;

    TransportStepper stp(sc, CrossSectionConfig{}, ReactionConfig{});
    ObservableCalculator oc;
    mf.rebuild_potentials(ps, n_test);
    const GlobalObservables o0 = oc.compute(ps);
    const double H0 = o0.E_tot + mf.compute_potential_energy_test_gev(n_test);

    int peak_delta = 0;
    for (int s = 0; s < 110; ++s) {
        stp.step(ps, sg, &mf);
        if (s % 10 == 0) {
            const GlobalObservables om = oc.compute(ps);
            peak_delta = std::max(peak_delta,
                om.counts[DELTA_MINUS] + om.counts[DELTA_ZERO] + om.counts[DELTA_PLUS] + om.counts[DELTA_PLUSPLUS]);
        }
    }
    mf.rebuild_potentials(ps, n_test);
    const GlobalObservables o1 = oc.compute(ps);
    const double H1 = o1.E_tot + mf.compute_potential_energy_test_gev(n_test);

    int n_pim = 0, n_pi0 = 0, n_pip = 0;
    for (const auto& hp : decay_all_unstable_for_detection(ps.download(), sc.seed)) {
        if (hp.species == PION_MINUS) ++n_pim;
        else if (hp.species == PION_ZERO) ++n_pi0;
        else if (hp.species == PION_PLUS) ++n_pip;
    }
    TEST_ASSERT(peak_delta > 40 && (n_pim + n_pi0 + n_pip) > 150, "Expected Delta/pion production in Au+Au @ 800 AMeV");
    TEST_ASSERT(n_pim > n_pip, "Expected neutron-rich Au+Au isospin excess pi- > pi+");
    TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot, "B/Q violated in Au+Au");
    TEST_ASSERT(std::fabs(H1 - H0) / std::fabs(H0) < 1.0e-11, "Exact MD Hamiltonian conservation violated");
    std::printf("[PASS] test_hic_pion_and_delta_production (peak Delta=%d, pi-=%d, pi0=%d, pi+=%d, pi-/pi+=%.2f, |dH|/H=%.2e)\n",
                peak_delta, n_pim, n_pi0, n_pip, static_cast<double>(n_pim) / std::max(1, n_pip),
                std::fabs(H1 - H0) / std::fabs(H0));
}

void test_hcgf_tmunu_and_landau_frame() {
    const GridConfig gcfg = make_cube_grid(8, 0.0, 16.0);
    MixtureConfig mix{};
    mix.include_ground_clusters = mix.include_excited_dstar = mix.include_excited_he4 = mix.include_pions = false;
    mix.include_deltas = true;

    const int n_test = 20;
    auto host_p = init_box_ensemble(12000, gcfg, 0.060, 0.060, 0.780, -0.010, mix, 6161ULL);
    const double bx = 0.28, by = -0.18, bz = 0.42;
    const double bmag = std::sqrt(bx * bx + by * by + bz * bz);
    const double gam = 1.0 / std::sqrt(1.0 - bmag * bmag);
    double E_baryon = 0.0, Pz_baryon = 0.0, B_sum = 0.0, Q_baryon = 0.0;
    for (std::size_t idx = 0; idx < host_p.size(); ++idx) {
        auto& hp = host_p[idx];
        PhiloxRng jr(9090ULL, 1ULL, idx);
        FourVector p_cm{};
        while (true) {
            p_cm = sample_maxwell_juttner(hp.mass, 0.060, jr);
            if (jr.uniform() * (1.0 + bmag) <= (1.0 + (bx * p_cm.x + by * p_cm.y + bz * p_cm.z) / p_cm.t)) break;
        }
        const FourVector plab = lorentz_boost_from_cm(hp.mass, p_cm.t, p_cm.x, p_cm.y, p_cm.z, bx, by, bz, gam);
        hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
        const SpeciesInfo sp = get_species_info(hp.species);
        E_baryon += hp.E / n_test; Pz_baryon += hp.pz / n_test;
        B_sum += static_cast<double>(sp.baryon_num) / n_test;
        Q_baryon += static_cast<double>(sp.charge) / n_test;
    }

    for (int k = 0; k < 4000; ++k) {
        HostParticle pi{};
        pi.x = pi.y = pi.z = 8.0;
        pi.species = (k % 2 == 0) ? PION_MINUS : PION_PLUS;
        pi.mass = get_species_info(pi.species).pole_mass_gev;
        pi.px = -0.75; pi.py = 0.55; pi.pz = -1.10;
        pi.E = std::sqrt(pi.mass * pi.mass + pi.px * pi.px + pi.py * pi.py + pi.pz * pi.pz);
        host_p.push_back(pi);
    }

    const HcgfGridSnapshot snap = compute_hcgf_tmunu_snapshot(n_test, gcfg, make_mean_field_config(EOSPreset::None), host_p);
    const std::string tmp_dir = "/tmp/test_hcgf_tmunu";
    write_hcgf_tmunu_binary(tmp_dir, 0, 0, 0.0, gcfg, snap);
    std::ifstream in(tmp_dir + "/tmunu_grid_0000.bin", std::ios::binary);
    HcgfTmunuHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(HcgfTmunuHeader));
    in.close();
    std::filesystem::remove_all(tmp_dir);
    TEST_ASSERT(hdr.magic == 0x46474348U && hdr.n_fields == 24, "Invalid HCGF T^munu binary header");

    const double dV = gcfg.cell_volume_fm3();
    const int nc = gcfg.num_cells();
    double iT00 = 0.0, iT0z = 0.0, iJB0 = 0.0, iJQ0 = 0.0, vx_avg = 0.0, vy_avg = 0.0, vz_avg = 0.0;
    for (int c = 0; c < nc; ++c) {
        iT00 += snap.fields[0][c] * dV; iT0z += snap.fields[3][c] * dV;
        iJB0 += snap.fields[10][c] * dV; iJQ0 += snap.fields[14][c] * dV;
        vx_avg += snap.fields[21][c] / nc; vy_avg += snap.fields[22][c] / nc; vz_avg += snap.fields[23][c] / nc;
    }
    TEST_ASSERT(std::fabs(iT00 - E_baryon) / E_baryon < 1.0e-3 && std::fabs(iT0z - Pz_baryon) / Pz_baryon < 1.0e-3,
                "Baryon-only T^00 or T^0z leaked pion contributions");
    TEST_ASSERT(std::fabs(iJB0 - B_sum) / B_sum < 1.0e-3 && std::fabs(iJQ0 - Q_baryon) < 5.0e-2, "J_B^0 or J_Q^0 mismatch");
    TEST_ASSERT(std::fabs(vx_avg - bx) < 0.008 && std::fabs(vy_avg - by) < 0.008 && std::fabs(vz_avg - bz) < 0.008,
                "Eckart 4-velocity failed to recover baryon collective boost");

    const MeanFieldConfig mf_md = make_mean_field_config(EOSPreset::MDSoft);
    ParticleSystem ps_md; ps_md.upload(host_p);
    MeanFieldGrid mfg(mf_md, gcfg);
    mfg.rebuild_potentials(ps_md, n_test);
    const double Epot_phys = mfg.compute_potential_energy_test_gev(n_test) / n_test;
    const HcgfGridSnapshot snap_md = compute_hcgf_tmunu_snapshot(n_test, gcfg, mf_md, host_p);
    double iT00_md = 0.0, iT0z_md = 0.0;
    for (int c = 0; c < nc; ++c) { iT00_md += snap_md.fields[0][c] * dV; iT0z_md += snap_md.fields[3][c] * dV; }
    TEST_ASSERT(std::fabs(iT00_md - (E_baryon + Epot_phys)) / std::fabs(E_baryon + Epot_phys) < 1.0e-4 &&
                std::fabs(iT0z_md - Pz_baryon) / std::fabs(Pz_baryon) < 1.0e-4,
                "T^00 failed exact E_kin + E_pot conservation or T^0z was corrupted by potential");

    std::printf("[PASS] test_hcgf_baryon_eckart_frame (int T00_B=%.2f/%.2f GeV [E_pot=%.2f in T00], v_E=(%.3f,%.3f,%.3f))\n",
                iT00_md, E_baryon + Epot_phys, Epot_phys, vx_avg, vy_avg, vz_avg);
}

void test_pure_hadron_and_grid_freezeout_clusters() {
    double y_cm = 0.0;
    const int A_nuc = 197, Z_nuc = 79, n_test = 20;
    const auto hic_init = init_heavy_ion_collision(A_nuc, Z_nuc, n_test, 250.0, 5.5, 3030ULL, y_cm);
    const GridConfig gcfg = make_cube_grid(16, -24.0, 24.0, BoundaryMode::OpenExpanding);

    auto run_mode = [&](ClusterMode cmode, int& out_d, int& out_a34, double& out_rel_dE, double& out_dP) {
        ParticleSystem ps; ps.upload(hic_init);
        SpatialGrid sg(gcfg);
        MeanFieldConfig mf_off = make_mean_field_config(EOSPreset::None);
        StepperConfig sc{}; sc.dt_fm = 0.30; sc.n_test = n_test; sc.collision_substeps = 2;
        ReactionConfig rc{}; rc.enable_nuclear_clusters = (cmode == ClusterMode::Microscopic);
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        FreezeoutConfig fc{}; fc.mode = cmode; fc.n_fr_fm3 = 0.045; fc.min_time_fm = 25.0;
        FreezeoutCellClusterizer foc(fc, gcfg);
        ObservableCalculator oc;

        const GlobalObservables o0 = oc.compute(ps);
        for (int s = 1; s <= 150; ++s) {
            stp.step(ps, sg);
            if (cmode != ClusterMode::Microscopic && (s % 4 == 0 || s == 150))
                foc.process_step(ps, s, s * sc.dt_fm, n_test, mf_off, sc.seed, s == 150);
        }
        const GlobalObservables o1 = oc.compute(ps);
        TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot, "B/Q violated in freeze-out");
        out_rel_dE = std::fabs(o1.E_tot - o0.E_tot) / o0.E_tot;
        out_dP = dp_norm(o1, o0);
        out_d = out_a34 = 0;
        for (const auto& hp : decay_all_unstable_for_detection(ps.download(), sc.seed)) {
            if (hp.species == DEUTERON) ++out_d;
            else if (hp.species == TRITON || hp.species == HELION || hp.species == ALPHA) ++out_a34;
        }
    };

    int d_none = 0, a_none = 0, d_fo = 0, a_fo = 0;
    double dE_none = 0.0, dP_none = 0.0, dE_fo = 0.0, dP_fo = 0.0;
    run_mode(ClusterMode::None, d_none, a_none, dE_none, dP_none);
    run_mode(ClusterMode::FreezeoutThermal, d_fo, a_fo, dE_fo, dP_fo);

    TEST_ASSERT(d_none == 0 && a_none == 0, "Expected zero clusters in pure N+Delta+pi mode");
    TEST_ASSERT(d_fo > 150 && a_fo > 30, "Expected thermal d, t, 3He, 4He from n < n_fr freeze-out cells");
    TEST_ASSERT(dE_fo < 1.0e-11 && dP_fo < 1.0e-10, "4-momentum violated in thermal freeze-out");

    const GridConfig box_g = make_cube_grid(4, 0.0, 8.0);
    MixtureConfig m_nuc{};
    m_nuc.include_ground_clusters = m_nuc.include_excited_dstar = m_nuc.include_excited_he4 = false;
    auto dense_p = init_box_ensemble(800, box_g, 0.035, 0.035, 0.880, 0.0, m_nuc, 1234ULL);
    for (int k = 0; k < 25; ++k) {
        HostParticle cl{};
        cl.x = 1.0 + 6.0 * ((k * 7) % 25) / 25.0;
        cl.y = 1.0 + 6.0 * ((k * 11) % 25) / 25.0;
        cl.z = 1.0 + 6.0 * ((k * 13) % 25) / 25.0;
        cl.species = (k % 2 == 0) ? DEUTERON : ALPHA;
        cl.mass = get_species_info(cl.species).pole_mass_gev;
        cl.px = -0.55; cl.py = 0.25; cl.pz = -0.45;
        cl.E = std::sqrt(cl.mass * cl.mass + cl.px * cl.px + cl.py * cl.py + cl.pz * cl.pz);
        cl.freezeout_tag = 1;
        dense_p.push_back(cl);
    }
    ParticleSystem ps_m; ps_m.upload(dense_p);
    ObservableCalculator oc_m;
    const GlobalObservables om0 = oc_m.compute(ps_m);
    FreezeoutConfig fcm{}; fcm.mode = ClusterMode::FreezeoutThermal; fcm.n_fr_fm3 = 0.040; fcm.min_time_fm = 0.0;
    {
        // Default GhostFreeStream leaves emitted clusters free-streaming without re-entering the medium
        ParticleSystem ps_fs; ps_fs.upload(dense_p);
        FreezeoutCellClusterizer foc_fs(fcm, box_g);
        foc_fs.process_step(ps_fs, 1, 1.0, 15, make_mean_field_config(EOSPreset::None), 99ULL, false);
        TEST_ASSERT(foc_fs.remelted_clusters() == 0, "Default GhostFreeStream should not remelt emitted clusters");
    }
    fcm.backflow = BackflowMode::RemeltInDense;
    FreezeoutCellClusterizer foc_m(fcm, box_g);
    foc_m.process_step(ps_m, 1, 1.0, 15, make_mean_field_config(EOSPreset::None), 99ULL, false);
    const GlobalObservables om1 = oc_m.compute(ps_m);
    TEST_ASSERT(foc_m.remelted_clusters() == 25 && om1.counts[DEUTERON] == 0 && om1.counts[ALPHA] == 0,
                "Back-emitted clusters failed to Mott-dissociate inside dense core");
    TEST_ASSERT(om1.baryon_tot == om0.baryon_tot && om1.charge_tot == om0.charge_tot &&
                std::fabs(om1.E_tot - om0.E_tot) / om0.E_tot < 1.0e-13,
                "Conservation violated during Mott re-melting");

    std::printf("[PASS] test_eckart_freezeout_and_remelt (d=%d, A3+4=%d, remelt=25/25, |dE|/E=%.2e, |dP|=%.2e)\n",
                d_fo, a_fo, dE_fo, dP_fo);
}

void test_a456_isotopes_and_cascade_decays() {
    std::vector<HostParticle> res_in;
    const int test_ids[] = {H6_GS, HE6_180, LI6_219, LI6_537, BE6_GS, BE6_167, H5_GS, HE5_GS, LI5_GS};
    long long b_in = 0, q_in = 0;
    double E_in = 0.0, Px_in = 0.0;
    for (int id : test_ids) {
        const SpeciesInfo sp = get_species_info(id);
        HostParticle hp{};
        hp.species = id;
        hp.mass = sp.pole_mass_gev + 0.001;
        hp.px = 0.30; hp.py = -0.20; hp.pz = 0.40;
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        res_in.push_back(hp);
        b_in += sp.baryon_num; q_in += sp.charge; E_in += hp.E; Px_in += hp.px;
    }
    const auto dec = decay_all_unstable_for_detection(res_in, 2028ULL);
    long long b_out = 0, q_out = 0;
    double E_out = 0.0, Px_out = 0.0;
    int n_alpha = 0;
    for (const auto& hp : dec) {
        const SpeciesInfo sp = get_species_info(hp.species);
        TEST_ASSERT(!sp.is_excited, "Cascade failed to reach stable ground-state daughters");
        b_out += sp.baryon_num; q_out += sp.charge; E_out += hp.E; Px_out += hp.px;
        if (hp.species == ALPHA) ++n_alpha;
    }
    TEST_ASSERT(b_out == b_in && q_out == q_in, "B/Q conservation violated in A=5,6 cascade decays");
    TEST_ASSERT(std::fabs(E_out - E_in) / E_in < 1.0e-13 && std::fabs(Px_out - Px_in) < 1.0e-13,
                "4-momentum conservation violated in A=5,6 cascade decays");
    TEST_ASSERT(n_alpha >= 7, "Expected >= 7 4He daughters from A=5,6 cascades");

    double n4[NUM_SPECIES] = {}, n6[NUM_SPECIES] = {}, T4 = 0.0, T6 = 0.0, muB = 0.0, muQ = 0.0;
    fo_detail::invert_local_cluster_eos(0.020, 0.40, 0.008, true, 4, T4, muB, muQ, n4);
    fo_detail::invert_local_cluster_eos(0.020, 0.40, 0.008, true, 6, T6, muB, muQ, n6);
    const double alpha_feed6 = n6[ALPHA] + n6[HE5_GS] + n6[HE5_127] + n6[LI5_GS] + n6[LI5_149] +
                               n6[HE6_180] + n6[LI6_219] + n6[LI6_431] + n6[LI6_537] + n6[LI6_565] +
                               n6[BE6_GS] + n6[BE6_167];
    TEST_ASSERT(n6[HE6_GS] > 0.0 && n6[LI6_GS] > 0.0, "Expected positive bound 6He and 6Li densities");
    TEST_ASSERT(alpha_feed6 > 1.25 * n4[ALPHA], "Expected A=5,6 alpha-decaying isotopes to boost total 4He yield");
    std::printf("[PASS] test_a456_isotopes_and_cascade_decays (cascades->%zu ground daughters, 4He_tot(A<=6)/4He(A<=4)=%.2f)\n",
                dec.size(), alpha_feed6 / n4[ALPHA]);
}

void test_hcgf_pratt_torrieri_momentum_anisotropy() {
    const double vx = 0.22, vy = -0.14, vz = 0.31;
    const double u0 = 1.0 / std::sqrt(1.0 - (vx * vx + vy * vy + vz * vz));
    const double ux = u0 * vx, uy = u0 * vy, uz = u0 * vz, ig = 1.0 / (u0 + 1.0);
    const double B[4][4] = {
        {u0, ux, uy, uz},
        {ux, 1.0 + ux * ux * ig, ux * uy * ig, ux * uz * ig},
        {uy, uy * ux * ig, 1.0 + uy * uy * ig, uy * uz * ig},
        {uz, uz * ux * ig, uz * uy * ig, 1.0 + uz * uz * ig}
    };
    const double T0[4][4] = {
        {0.020, 0.0, 0.0, 0.0},
        {0.0, 0.0010, 0.0, 0.00045},
        {0.0, 0.0, 0.0026, 0.0},
        {0.0, 0.00045, 0.0, 0.0009}
    };
    double Tlab[4][4] = {};
    for (int m = 0; m < 4; ++m)
        for (int n = 0; n < 4; ++n)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) Tlab[m][n] += B[m][a] * B[n][b] * T0[a][b];

    double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vxe = 0.0, vye = 0.0, vze = 0.0, Pstar[6] = {};
    hcgf_detail::eval_eckart_frame(0.020 * u0, 0.020 * ux, 0.020 * uy, 0.020 * uz,
                                   Tlab[0][0], Tlab[0][1], Tlab[0][2], Tlab[0][3],
                                   Tlab[1][1], Tlab[1][2], Tlab[1][3], Tlab[2][2], Tlab[2][3], Tlab[3][3],
                                   nb_e, eps_e, P_e, vxe, vye, vze);
    hcgf_detail::project_stress_to_rest_frame(vxe, vye, vze,
                                              Tlab[0][0], Tlab[0][1], Tlab[0][2], Tlab[0][3],
                                              Tlab[1][1], Tlab[1][2], Tlab[1][3], Tlab[2][2], Tlab[2][3], Tlab[3][3],
                                              Pstar);
    TEST_ASSERT(std::fabs(Pstar[0] - 0.0010) < 1.0e-14 && std::fabs(Pstar[3] - 0.0026) < 1.0e-14 &&
                std::fabs(Pstar[2] - 0.00045) < 1.0e-14 && std::fabs((Pstar[0] + Pstar[3] + Pstar[5]) / 3.0 - P_e) < 1.0e-14,
                "Eckart rest-frame 3x3 stress projection mismatch");

    double L[9] = {}, alp[3] = {};
    hcgf_detail::compute_pratt_torrieri_lambda(Pstar, L, alp);
    const double detL = L[0] * (L[4] * L[8] - L[5] * L[7]) - L[1] * (L[3] * L[8] - L[5] * L[6]) +
                        L[2] * (L[3] * L[7] - L[4] * L[6]);
    TEST_ASSERT(std::fabs(detL - 1.0) < 1.0e-14 && std::fabs(L[1] - L[3]) < 1.0e-15,
                "Pratt-Torrieri Lambda must be symmetric with exact det(Lambda) == 1");

    const GridConfig gcfg = make_cube_grid(4, 0.0, 12.0);
    PhiloxRng rng(9911ULL, 0ULL, 0ULL);
    std::vector<HostParticle> base_p;
    double E0 = 0.0, Px0 = 0.0;
    for (int i = 0; i < 3200; ++i) {
        HostParticle hp{};
        hp.species = (i % 5 < 2) ? PROTON : NEUTRON;
        hp.mass = get_species_info(hp.species).pole_mass_gev;
        hp.x = 12.0 * rng.uniform(); hp.y = 12.0 * rng.uniform(); hp.z = 12.0 * rng.uniform();
        const double qx = std::sqrt(hp.mass * 0.005) * rng.normal();
        const double qy = std::sqrt(hp.mass * 0.024) * rng.normal();
        const double qz = std::sqrt(hp.mass * 0.010) * rng.normal();
        const double eq = std::sqrt(hp.mass * hp.mass + qx * qx + qy * qy + qz * qz);
        const FourVector pl = lorentz_boost_from_cm(hp.mass, eq, qx, qy, qz, 0.14, 0.0, 0.22, 1.0 / std::sqrt(1.0 - 0.068));
        hp.E = pl.t; hp.px = pl.x; hp.py = pl.y; hp.pz = pl.z;
        base_p.push_back(hp);
        E0 += hp.E; Px0 += hp.px;
    }
    auto eval_cl_squeeze = [&](bool aniso_on, int& n_cl_out) {
        ParticleSystem ps; ps.upload(base_p);
        FreezeoutConfig fc{}; fc.mode = ClusterMode::FreezeoutThermal; fc.n_fr_fm3 = 0.030; fc.local_anisotropy = aniso_on;
        FreezeoutCellClusterizer clz(fc, gcfg);
        clz.process_step(ps, 1, 5.0, 100, make_mean_field_config(EOSPreset::None), 4242ULL, true);
        double E1 = 0.0, Px1 = 0.0, kxx = 0.0, kyy = 0.0;
        n_cl_out = 0;
        for (const auto& hp : ps.download()) {
            E1 += hp.E; Px1 += hp.px;
            if (get_species_info(hp.species).baryon_num >= 2) {
                ++n_cl_out;
                const FourVector pc = lorentz_boost_from_cm(hp.mass, hp.E, hp.px, hp.py, hp.pz, -0.14, 0.0, -0.22, 1.0 / std::sqrt(1.0 - 0.068));
                kxx += (pc.x * pc.x) / hp.mass; kyy += (pc.y * pc.y) / hp.mass;
            }
        }
        TEST_ASSERT(std::fabs(E1 - E0) / E0 < 1.0e-12 && std::fabs(Px1 - Px0) < 1.0e-10, "Anisotropic FO violated P^mu");
        return (kyy - kxx) / std::max(kyy + kxx, 1.0e-12);
    };
    int n_cl_iso = 0, n_cl_pt = 0;
    const double sq_iso = eval_cl_squeeze(false, n_cl_iso);
    const double sq_pt  = eval_cl_squeeze(true,  n_cl_pt);
    TEST_ASSERT(n_cl_pt == n_cl_iso && n_cl_pt > 50, "det(Lambda)=1 must preserve exact cluster multiplicities");
    TEST_ASSERT(std::fabs(sq_iso) < 0.10 && sq_pt > 0.42, "Pratt-Torrieri failed to imprint local squeeze-out onto clusters");
    std::printf("[PASS] test_hcgf_pratt_torrieri_momentum_anisotropy (detL=%.6f, N_cl=%d, eps_cl: iso=%+.3f -> PT=%+.3f)\n",
                detL, n_cl_pt, sq_iso, sq_pt);
}

void test_pauli_blocking_and_interacting_hcgf() {
    double y_dummy = 0.0;
    auto two_au = init_heavy_ion_collision(197, 79, 80, 0.01, 0.0, 7777ULL, y_dummy);
    std::vector<HostParticle> one_au(two_au.begin(), two_au.begin() + 197 * 80);
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (const auto& hp : one_au) { cx += hp.x; cy += hp.y; cz += hp.z; }
    cx /= one_au.size(); cy /= one_au.size(); cz /= one_au.size();
    for (auto& hp : one_au) { hp.x -= cx; hp.y -= cy; hp.z -= cz; hp.collided = 0; }

    ParticleSystem ps_chk; ps_chk.upload(one_au);
    PauliGridConfig pcfg{}; pcfg.enabled = true;
    PauliPhaseSpaceGrid pgrid(pcfg);
    pgrid.rebuild(ps_chk, 80);
    const auto h_fp = pgrid.download_fp(), h_fn = pgrid.download_fn();
    const PauliPhaseSpaceView h_pview{pgrid.config(), h_fp.data(), h_fn.data()};
    const double f_core = eval_pauli_f(h_pview, NEUTRON, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    const double f_high = eval_pauli_f(h_pview, NEUTRON, 0.0, 0.0, 0.0, 0.0, 0.0, 0.48);
    TEST_ASSERT(f_core > 0.82 && f_high < 0.05, "6D Pauli grid failed cold Fermi-sea occupancy check");

    const GridConfig gcfg = make_cube_grid(16, -16.0, 16.0, BoundaryMode::OpenExpanding);
    auto run_cold_au = [&](bool pauli_on, unsigned long long& el_out, unsigned long long& blk_out) {
        ParticleSystem ps; ps.upload(one_au);
        SpatialGrid sg(gcfg);
        StepperConfig sc{}; sc.dt_fm = 0.25; sc.n_test = 80; sc.pauli_blocking = pauli_on; sc.in_medium_energy_conservation = false;
        ReactionConfig rc{}; rc.enable_inelastic_2to2 = rc.enable_resonance_2to1_and_decays = false;
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        for (int s = 0; s < 8; ++s) stp.step(ps, sg);
        const StepStats st = stp.read_stats();
        el_out = st.collisions_elastic; blk_out = st.pauli_blocked;
    };
    unsigned long long el_off = 0, blk_off = 0, el_on = 0, blk_on = 0;
    run_cold_au(false, el_off, blk_off);
    run_cold_au(true,  el_on,  blk_on);
    TEST_ASSERT(el_off > 500 && el_on < 0.22 * el_off && blk_on > 3 * el_on,
                "Pauli blocking failed to suppress cold intra-nuclear Fermi-sea collisions");

    double T_q = 0.0, muB_q = 0.0, muQ_q = 0.0, n_q[NUM_SPECIES] = {};
    fo_detail::invert_local_cluster_eos(0.020, 0.401, 0.0020, true, 6, T_q, muB_q, muQ_q, n_q, true);
    const double alpha_tot = (340.0 / 0.020) * (n_q[ALPHA] + n_q[HE5_GS] + n_q[HE5_127] + n_q[LI5_GS] +
                             n_q[LI5_149] + n_q[HE6_180] + n_q[LI6_219] + n_q[LI6_431] + n_q[LI6_537] +
                             n_q[LI6_565] + n_q[BE6_GS] + n_q[BE6_167]);
    TEST_ASSERT(T_q * 1.0e3 > 6.5 && T_q * 1.0e3 < 13.5 && alpha_tot > 20.0,
                "Quantum INCG EoS failed expected T_fr ~ 9-11 MeV and enhanced 4He yield");
    std::printf("[PASS] test_pauli_blocking_and_interacting_hcgf (f_core=%.2f, cold NN blocked=%.1f%%, T_fr=%.2f MeV, 4He=%.1f)\n",
                f_core, 100.0 * static_cast<double>(blk_on) / std::max(1ULL, el_on + blk_on), T_q * 1.0e3, alpha_tot);
}

void test_poisson_coulomb_potential_and_energy_conservation() {
    constexpr int Z = 79, N_NEUT = 118, NT = 120;
    constexpr double R_SPH = 6.8;
    std::vector<HostParticle> sph;
    sph.reserve((Z + N_NEUT) * NT);
    for (int i = 0; i < (Z + N_NEUT) * NT; ++i) {
        PhiloxRng rng(314159ULL, 0ULL, static_cast<std::uint64_t>(i));
        const double r = R_SPH * std::cbrt(rng.uniform());
        const double cth = 1.0 - 2.0 * rng.uniform();
        const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
        const double phi = phys::TWO_PI * rng.uniform();
        HostParticle hp{};
        hp.species = (i < Z * NT) ? PROTON : NEUTRON;
        hp.mass = hp.E = get_species_info(hp.species).pole_mass_gev;
        hp.x = r * sth * std::cos(phi); hp.y = r * sth * std::sin(phi); hp.z = r * cth;
        sph.push_back(hp);
    }

    const GridConfig gcfg = make_cube_grid(24, -24.0, 24.0, BoundaryMode::OpenExpanding);
    MeanFieldConfig c_only{}; c_only.enabled = false; c_only.coulomb_enabled = true; c_only.gaussian_smooth_passes = 0;
    ParticleSystem ps0; ps0.upload(sph);
    MeanFieldGrid mfg0(c_only, gcfg);
    mfg0.rebuild_potentials(ps0, NT);

    const double phi_c_exact = 1.5 * Z * phys::E2_COULOMB_GEV_FM / R_SPH;
    const double phi_ext_exact = Z * phys::E2_COULOMB_GEV_FM / 15.0;
    const double ecoul_exact = 0.6 * Z * Z * phys::E2_COULOMB_GEV_FM / R_SPH;
    const auto h_phi_coul = mfg0.download_phi_coul();
    const double phi_c_num = mf_detail::sample_cic_scalar(h_phi_coul.data(), 0.0, 0.0, 0.0, gcfg);
    const double phi_ext_num = mf_detail::sample_cic_scalar(h_phi_coul.data(), 15.0, 0.0, 0.0, gcfg);
    const double ecoul_num = mfg0.compute_coulomb_energy_test_gev(NT) / NT;
    TEST_ASSERT(std::fabs(phi_c_num - phi_c_exact) / phi_c_exact < 0.05 &&
                std::fabs(phi_ext_num - phi_ext_exact) / phi_ext_exact < 0.03 &&
                std::fabs(ecoul_num - ecoul_exact) / ecoul_exact < 0.05,
                "3D Poisson open-boundary Coulomb potential/energy mismatch vs analytic sphere");

    auto run_vlasov_sphere = [&](bool coul_on, double& pr_p_out, double& rel_dH_out, double& dP_out) {
        MeanFieldConfig mf_cfg = make_mean_field_config(EOSPreset::MDSoft);
        mf_cfg.coulomb_enabled = coul_on;
        ParticleSystem ps; ps.upload(sph);
        MeanFieldGrid mfg(mf_cfg, gcfg);
        SpatialGrid sg(gcfg);
        StepperConfig sc{}; sc.dt_fm = 0.20; sc.n_test = NT;
        ReactionConfig rc{}; rc.enable_elastic = rc.enable_inelastic_2to2 = rc.enable_resonance_2to1_and_decays = false;
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        ObservableCalculator oc;

        mfg.rebuild_potentials(ps, NT);
        const GlobalObservables o0 = oc.compute(ps);
        const double H0 = o0.E_tot + mfg.compute_potential_energy_test_gev(NT);
        for (int s = 0; s < 30; ++s) stp.step(ps, sg, &mfg);
        mfg.rebuild_potentials(ps, NT);
        const GlobalObservables o1 = oc.compute(ps);
        const double H1 = o1.E_tot + mfg.compute_potential_energy_test_gev(NT);

        pr_p_out = 0.0;
        for (const auto& hp : ps.download()) {
            if (hp.species != PROTON) continue;
            const double r = std::max(1.0e-6, std::sqrt(hp.x * hp.x + hp.y * hp.y + hp.z * hp.z));
            pr_p_out += ((hp.x * hp.px + hp.y * hp.py + hp.z * hp.pz) / r) / (Z * NT);
        }
        rel_dH_out = std::fabs(H1 - H0) / std::fabs(H0);
        dP_out = dp_norm(o1, o0);
    };
    double pr_off = 0.0, dh_off = 0.0, dp_off = 0.0, pr_on = 0.0, dh_on = 0.0, dp_on = 0.0;
    run_vlasov_sphere(false, pr_off, dh_off, dp_off);
    run_vlasov_sphere(true,  pr_on,  dh_on,  dp_on);
    TEST_ASSERT(pr_on - pr_off > 0.006 && dh_on < 3.0e-4 && dp_on < 1.0e-10,
                "Coulomb Vlasov expansion failed proton radial push or Hamiltonian/momentum conservation");
    std::printf("[PASS] test_poisson_coulomb_potential_and_energy_conservation (Phi0=%.2f/%.2f MeV, E_C=%.3f/%.3f GeV, dp_r_Coul=%+.1f MeV/c, |dH|/H=%.2e)\n",
                phi_c_num * 1e3, phi_c_exact * 1e3, ecoul_num, ecoul_exact, (pr_on - pr_off) * 1e3, dh_on);
}

void test_grand_canonical_freezeout_sampling() {
    const GridConfig gcfg = make_cube_grid(10, 0.0, 10.0);
    constexpr int NT = 200, B_PHYS = 15, Z_PHYS = 6;
    PhiloxRng rng(884422ULL, 0ULL, 0ULL);
    std::vector<HostParticle> init_p;
    for (int i = 0; i < B_PHYS * NT; ++i) {
        HostParticle hp{};
        hp.species = (i < Z_PHYS * NT) ? PROTON : NEUTRON;
        hp.mass = get_species_info(hp.species).pole_mass_gev;
        hp.x = 10.0 * rng.uniform(); hp.y = 10.0 * rng.uniform(); hp.z = 10.0 * rng.uniform();
        hp.px = std::sqrt(hp.mass * 0.004) * rng.normal();
        hp.py = std::sqrt(hp.mass * 0.014) * rng.normal();
        hp.pz = std::sqrt(hp.mass * 0.006) * rng.normal();
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        init_p.push_back(hp);
    }

    ParticleSystem ps; ps.upload(init_p);
    FreezeoutConfig fc{};
    fc.mode = ClusterMode::FreezeoutThermal;
    fc.sampling = FreezeoutSampling::GrandCanonical;
    fc.n_fr_fm3 = 0.025;
    fc.local_anisotropy = true;
    FreezeoutCellClusterizer clz(fc, gcfg);
    clz.process_step(ps, 1, 5.0, NT, make_mean_field_config(EOSPreset::MDSoft), 2026ULL, true);

    double b_out = 0.0, q_out = 0.0, n_d = 0.0, n_he4 = 0.0, kxx = 0.0, kyy = 0.0;
    for (const auto& hp : decay_all_unstable_for_detection(ps.download(), 2026ULL)) {
        const SpeciesInfo sp = get_species_info(hp.species);
        b_out += sp.baryon_num / static_cast<double>(NT);
        q_out += sp.charge / static_cast<double>(NT);
        if (hp.species == DEUTERON) n_d += 1.0 / NT;
        if (hp.species == ALPHA) n_he4 += 1.0 / NT;
        if (sp.baryon_num >= 2) {
            kxx += (hp.px * hp.px) / hp.mass;
            kyy += (hp.py * hp.py) / hp.mass;
        }
    }
    const double sq_gc = (kyy - kxx) / std::max(kyy + kxx, 1.0e-12);
    TEST_ASSERT(std::fabs(b_out - B_PHYS) / B_PHYS < 0.05 && std::fabs(q_out - Z_PHYS) / Z_PHYS < 0.06,
                "GrandCanonical sampling violated ensemble <B> or <Q> consistency");
    TEST_ASSERT(n_d > 0.6 && n_he4 > 0.8 && sq_gc > 0.25,
                "GrandCanonical sampling failed cluster yield or Pratt-Torrieri anisotropy transfer");
    std::printf("[PASS] test_grand_canonical_freezeout_sampling (<B>=%.2f/%d, <Q>=%.2f/%d, d=%.2f, 4He=%.2f, eps_cl=%+.3f)\n",
                b_out, B_PHYS, q_out, Z_PHYS, n_d, n_he4, sq_gc);
}

void test_freezeout_oversampling_and_backflow_remelt() {
    const GridConfig gcfg = make_cube_grid(10, 0.0, 10.0);
    constexpr int NT = 15, B_PHYS = 15, Z_PHYS = 6, M_OVER = 40;
    PhiloxRng rng(991155ULL, 0ULL, 0ULL);
    std::vector<HostParticle> init_p;
    for (int i = 0; i < B_PHYS * NT; ++i) {
        HostParticle hp{};
        hp.species = (i < Z_PHYS * NT) ? PROTON : NEUTRON;
        hp.mass = get_species_info(hp.species).pole_mass_gev;
        hp.x = 10.0 * rng.uniform(); hp.y = 10.0 * rng.uniform(); hp.z = 10.0 * rng.uniform();
        hp.px = std::sqrt(hp.mass * 0.004) * rng.normal();
        hp.py = std::sqrt(hp.mass * 0.014) * rng.normal();
        hp.pz = std::sqrt(hp.mass * 0.006) * rng.normal();
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        init_p.push_back(hp);
    }

    constexpr int M_CMP = 160;
    double b_ens = 0.0, q_ens = 0.0, cl_ens = 0.0;
    for (int r = 0; r < M_CMP; ++r) {
        ParticleSystem ps1; ps1.upload(init_p);
        FreezeoutConfig fc1{};
        fc1.mode = ClusterMode::FreezeoutThermal;
        fc1.sampling = FreezeoutSampling::GrandCanonical;
        fc1.oversample_factor = 1;
        fc1.n_fr_fm3 = 0.025;
        FreezeoutCellClusterizer clz1(fc1, gcfg);
        clz1.process_step(ps1, 1, 5.0, NT, make_mean_field_config(EOSPreset::MDSoft), 4000ULL + r * 97ULL, true);
        for (const auto& hp : ps1.download()) {
            const SpeciesInfo sp = get_species_info(hp.species);
            b_ens += sp.baryon_num;
            q_ens += sp.charge;
            if (sp.baryon_num >= 2) cl_ens += 1.0;
        }
    }
    b_ens /= M_CMP; q_ens /= M_CMP; cl_ens /= M_CMP;

    ParticleSystem ps; ps.upload(init_p);
    FreezeoutConfig fc{};
    fc.mode = ClusterMode::FreezeoutThermal;
    fc.sampling = FreezeoutSampling::GrandCanonical;
    fc.oversample_factor = M_CMP;
    fc.n_fr_fm3 = 0.025;
    FreezeoutCellClusterizer clz(fc, gcfg);
    clz.process_step(ps, 1, 5.0, NT, make_mean_field_config(EOSPreset::MDSoft), 3030ULL, true);

    const GlobalObservables obs_ov = ObservableCalculator{}.compute(ps);
    int raw_cl = 0;
    for (const auto& hp : ps.download())
        if (get_species_info(hp.species).baryon_num >= 2) ++raw_cl;

    TEST_ASSERT(std::fabs(raw_cl / static_cast<double>(M_CMP) - cl_ens) / cl_ens < 0.06 &&
                std::fabs(static_cast<double>(obs_ov.baryon_tot) - b_ens) / b_ens < 0.03 &&
                std::fabs(static_cast<double>(obs_ov.charge_tot) - q_ens) / q_ens < 0.04,
                "1x M_CMP=160 pass failed to match 160x M_OVER=1 ensemble mean");

    const GridConfig g2 = make_cube_grid(4, 0.0, 8.0);
    constexpr int NT2 = 10;
    std::vector<HostParticle> core_p;
    for (int i = 0; i < 160; ++i) {
        HostParticle hp{};
        hp.species = (i % 2 == 0) ? PROTON : NEUTRON;
        hp.mass = get_species_info(hp.species).pole_mass_gev;
        hp.x = 2.5 + rng.uniform(); hp.y = 2.5 + rng.uniform(); hp.z = 2.5 + rng.uniform();
        hp.px = 0.14 * rng.normal(); hp.py = 0.14 * rng.normal(); hp.pz = 0.14 * rng.normal();
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        core_p.push_back(hp);
    }
    auto append_backflow = [&](int sp, int mult, double px, double py, double pz) {
        for (int i = 0; i < M_OVER * mult; ++i) {
            HostParticle h{};
            h.species = sp;
            h.mass = get_species_info(sp).pole_mass_gev;
            h.x = h.y = h.z = 3.0;
            h.px = px; h.py = py; h.pz = pz;
            h.E = std::sqrt(h.mass * h.mass + px * px + py * py + pz * pz);
            h.freezeout_tag = M_OVER;
            core_p.push_back(h);
        }
    };
    append_backflow(DEUTERON, 12,  0.12, -0.08,  0.05);
    append_backflow(PROTON,    8, -0.10,  0.06, -0.04);

    ParticleSystem ps2; ps2.upload(core_p);
    FreezeoutConfig fc2{};
    fc2.mode = ClusterMode::FreezeoutThermal;
    fc2.backflow = BackflowMode::RemeltInDense;
    fc2.sampling = FreezeoutSampling::GrandCanonical;
    fc2.oversample_factor = M_OVER;
    fc2.n_fr_fm3 = 0.020;
    fc2.min_time_fm = 0.0;
    FreezeoutCellClusterizer clz2(fc2, g2);
    clz2.process_step(ps2, 1, 2.0, NT2, make_mean_field_config(EOSPreset::None), 9090ULL, false);

    int active_dense_b = 0, active_dense_q = 0, rem_frozen_cl = 0;
    for (const auto& hp : ps2.download()) {
        const SpeciesInfo sp = get_species_info(hp.species);
        if (hp.freezeout_tag == 0) {
            active_dense_b += sp.baryon_num;
            active_dense_q += sp.charge;
        } else if (sp.baryon_num >= 2) {
            ++rem_frozen_cl;
        }
    }
    TEST_ASSERT(clz2.remelted_clusters() == 12 && clz2.reabsorbed_nucleons() == 8 &&
                clz2.thinned_oversamples() == (480 - 12) + (320 - 8) && rem_frozen_cl == 0,
                "Backflow systematic resampling + Mott remelt did not promote exact 12 d + 8 p");
    TEST_ASSERT(active_dense_b == 160 + 24 + 8 && active_dense_q == 80 + 12 + 8,
                "Backflow resampling + remelt violated N_test-scaled baryon or charge conservation");
    std::printf("[PASS] test_freezeout_oversampling_and_backflow_remelt (M=%d: raw_cl=%d, remelt=%lld/12 d, reabs=%lld/8 p, thinned=%lld, B_dense=%d/192)\n",
                M_OVER, raw_cl, clz2.remelted_clusters(), clz2.reabsorbed_nucleons(),
                clz2.thinned_oversamples(), active_dense_b);
}

void test_cooper_frye_4d_hypersurface_and_flux() {
    // 1. Uniform cooling periodic box: verify 24-simplex 4D Kuhn triangulation recovers exact dSigma_0 == V and dSigma_i == 0
    const GridConfig pbox = make_cube_grid(6, 0.0, 12.0, BoundaryMode::PeriodicBox);
    FreezeoutConfig fc{};
    fc.mode = ClusterMode::FreezeoutThermal;
    fc.sampling = FreezeoutSampling::GrandCanonical;
    fc.n_fr_fm3 = 0.020;

    auto make_uniform_slice = [&](double nb_val) {
        HcgfGridSnapshot s{};
        const int nc = pbox.num_cells();
        for (auto& f : s.fields) f.assign(nc, 0.0f);
        for (auto& pk : s.pkin_eckart) pk.assign(nc, 0.0002f);
        for (int c = 0; c < nc; ++c) {
            s.fields[20][c] = static_cast<float>(nb_val);
            s.fields[10][c] = static_cast<float>(nb_val);
            s.fields[14][c] = static_cast<float>(0.40 * nb_val);
            const float eps = static_cast<float>(nb_val * (phys::MASS_NUCLEON_AVG + 0.010));
            s.fields[0][c] = eps;
            s.fields[18][c] = eps;
        }
        return s;
    };

    CooperFryeHypersurface cf_flat(fc, pbox);
    cf_flat.push_slice(0, 0.0, make_uniform_slice(0.040), true);
    cf_flat.push_slice(1, 1.0, make_uniform_slice(0.000), true);
    double ds0 = 0.0, dsx = 0.0, dsy = 0.0, dsz = 0.0;
    for (const auto& el : cf_flat.elements()) {
        ds0 += el.dSigma[0]; dsx += std::fabs(el.dSigma[1]); dsy += std::fabs(el.dSigma[2]); dsz += std::fabs(el.dSigma[3]);
    }
    TEST_ASSERT(std::fabs(ds0 - 1728.0) < 1.0e-9 && (dsx + dsy + dsz) < 1.0e-12,
                "4D Kuhn hypercube marching failed exact constant-time hypersurface volume");

    // 2. 3+1D radially expanding relativistic Hubble fireball: verify spatial+temporal dSigma_mu, Gauss baryon flux & Cooper-Frye sampling
    const GridConfig fgrid = make_cube_grid(32, -16.0, 16.0, BoundaryMode::OpenExpanding);
    const int nc = fgrid.num_cells();
    const double dV = fgrid.cell_volume_fm3();
    constexpr double B_TOT = 200.0, YP = 0.40, R0 = 3.2, VS = 0.20;

    auto make_hubble_slice = [&](double t) {
        HcgfGridSnapshot s{};
        for (auto& f : s.fields) f.assign(nc, 0.0f);
        for (auto& pk : s.pkin_eckart) pk.assign(nc, 0.0f);
        const double R = R0 + VS * t;
        const double norm = B_TOT / std::pow(2.0 * phys::PI * R * R, 1.5);
        for (int iz = 0; iz < fgrid.nz; ++iz) {
            const double z = fgrid.zmin + (iz + 0.5) * fgrid.dz();
            for (int iy = 0; iy < fgrid.ny; ++iy) {
                const double y = fgrid.ymin + (iy + 0.5) * fgrid.dy();
                for (int ix = 0; ix < fgrid.nx; ++ix) {
                    const double x = fgrid.xmin + (ix + 0.5) * fgrid.dx();
                    const int c = ix + fgrid.nx * (iy + fgrid.ny * iz);
                    const double r = std::sqrt(x * x + y * y + z * z);
                    const double vmag = std::min(0.92, (VS / R) * r);
                    const double vx = (r > 1.0e-9) ? (vmag * x / r) : 0.0;
                    const double vy = (r > 1.0e-9) ? (vmag * y / r) : 0.0;
                    const double vz = (r > 1.0e-9) ? (vmag * z / r) : 0.0;
                    const double u0 = 1.0 / std::sqrt(1.0 - vmag * vmag);
                    const double ux = u0 * vx, uy = u0 * vy, uz = u0 * vz;

                    const double rho_lab = norm * std::exp(-(r * r) / (2.0 * R * R));
                    const double nb = rho_lab / u0;
                    const double eps = nb * (phys::MASS_NUCLEON_AVG + 0.008);
                    const double P = nb * 0.0055;
                    const double w = eps + P;

                    s.fields[10][c] = static_cast<float>(rho_lab);
                    s.fields[11][c] = static_cast<float>(rho_lab * vx);
                    s.fields[12][c] = static_cast<float>(rho_lab * vy);
                    s.fields[13][c] = static_cast<float>(rho_lab * vz);
                    s.fields[14][c] = static_cast<float>(YP * rho_lab);
                    s.fields[15][c] = static_cast<float>(YP * rho_lab * vx);
                    s.fields[16][c] = static_cast<float>(YP * rho_lab * vy);
                    s.fields[17][c] = static_cast<float>(YP * rho_lab * vz);

                    s.fields[0][c] = static_cast<float>(w * u0 * u0 - P);
                    s.fields[1][c] = static_cast<float>(w * u0 * ux);
                    s.fields[2][c] = static_cast<float>(w * u0 * uy);
                    s.fields[3][c] = static_cast<float>(w * u0 * uz);
                    s.fields[4][c] = static_cast<float>(w * ux * ux + P);
                    s.fields[5][c] = static_cast<float>(w * ux * uy);
                    s.fields[6][c] = static_cast<float>(w * ux * uz);
                    s.fields[7][c] = static_cast<float>(w * uy * uy + P);
                    s.fields[8][c] = static_cast<float>(w * uy * uz);
                    s.fields[9][c] = static_cast<float>(w * uz * uz + P);

                    s.fields[18][c] = static_cast<float>(eps);
                    s.fields[19][c] = static_cast<float>(P);
                    s.fields[20][c] = static_cast<float>(nb);
                    s.fields[21][c] = static_cast<float>(vx);
                    s.fields[22][c] = static_cast<float>(vy);
                    s.fields[23][c] = static_cast<float>(vz);
                    s.pkin_eckart[0][c] = s.pkin_eckart[3][c] = s.pkin_eckart[5][c] = static_cast<float>(P);
                }
            }
        }
        return s;
    };

    const HcgfGridSnapshot s_init = make_hubble_slice(0.0);
    double b_core0 = 0.0;
    for (int c = 0; c < nc; ++c) {
        if (s_init.fields[20][c] >= fc.n_fr_fm3) b_core0 += s_init.fields[10][c] * dV;
    }

    fc.oversample_factor = 20;
    CooperFryeHypersurface cf_hub(fc, fgrid);
    cf_hub.push_slice(0, 0.0, s_init, true);
    for (int step = 1; step <= 36; ++step) {
        const double t = step * 0.60;
        const HcgfGridSnapshot s_t = make_hubble_slice(t);
        cf_hub.push_slice(step, t, s_t, true);
        if (step == 36) cf_hub.finalize_cap(step, t, s_t);
    }

    double sum_abs_ds0 = 0.0, sum_abs_dsv = 0.0;
    for (const auto& el : cf_hub.elements()) {
        sum_abs_ds0 += std::fabs(el.dSigma[0]);
        sum_abs_dsv += std::sqrt(el.dSigma[1] * el.dSigma[1] + el.dSigma[2] * el.dSigma[2] + el.dSigma[3] * el.dSigma[3]);
    }
    const double b_flux = cf_hub.total_baryon_flux();
    TEST_ASSERT(cf_hub.num_elements() > 400 && sum_abs_dsv > 0.25 * sum_abs_ds0,
                "Expected non-trivial 3+1D space+time hypersurface normals in expanding fireball");
    TEST_ASSERT(std::fabs(b_flux - b_core0) / b_core0 < 0.04,
                "4D Gauss baryon flux int J_B.dSigma deviated from initial core baryon number");

    constexpr int N_EV = 25;
    const auto sampled = decay_all_unstable_for_detection(cf_hub.sample_particles(N_EV, 202611ULL), 202611ULL);
    double b_samp = 0.0, q_samp = 0.0, pr_sum = 0.0, n_cl = 0.0;
    for (const auto& hp : sampled) {
        const double w = host_particle_weight(hp) / N_EV;
        const SpeciesInfo sp = get_species_info(hp.species);
        b_samp += w * sp.baryon_num;
        q_samp += w * sp.charge;
        if (sp.baryon_num >= 2) n_cl += w;
        const double r = std::sqrt(hp.x * hp.x + hp.y * hp.y + hp.z * hp.z);
        if (r > 0.5) pr_sum += w * (hp.x * hp.px + hp.y * hp.py + hp.z * hp.pz) / r;
    }
    TEST_ASSERT(std::fabs(b_samp - b_flux) / b_flux < 0.04 && std::fabs(q_samp - YP * b_flux) / (YP * b_flux) < 0.05,
                "Cooper-Frye Poisson-thinning sampler violated <B> or <Q> flux");
    TEST_ASSERT(n_cl > 15.0 && pr_sum > 10.0, "Expected radial collective push and abundant A>=2 clusters from Cooper-Frye");
    std::printf("[PASS] test_cooper_frye_4d_hypersurface_and_flux (els=%d, |dS_vec|/|dS0|=%.2f, B_flux=%.1f/%.1f, <B>=%.1f, cl=%.1f)\n",
                cf_hub.num_elements(), sum_abs_dsv / sum_abs_ds0, b_flux, b_core0, b_samp, n_cl);
}

void test_qmd_ensemble_conservation_wigner_pauli_and_cooper_frye() {
    // 1. Verify QMD double-Fermi-sphere EoS calibration hits saturation across all 4 nuclear EoS presets
    for (EOSPreset pset : {EOSPreset::SkyrmeSoft, EOSPreset::SkyrmeStiff, EOSPreset::MDSoft, EOSPreset::MDStiff}) {
        const QmdEosParams qp = make_qmd_eos_params(pset, false);
        constexpr double h = 1.0e-4;
        const double e0 = qmd_cold_eos_energy_per_nucleon_gev(1.0, qp);
        const double ep = qmd_cold_eos_energy_per_nucleon_gev(1.0 + h, qp);
        const double em = qmd_cold_eos_energy_per_nucleon_gev(1.0 - h, qp);
        const double de = (ep - em) / (2.0 * h);
        const double K0_num = 9.0 * ((ep - 2.0 * e0 + em) / (h * h)) * 1.0e3;
        TEST_ASSERT(std::fabs(e0 * 1.0e3 - (-16.0)) < 1.0e-4 && std::fabs(de) < 1.0e-6 && std::fabs(K0_num - qp.K0_mev) < 0.05,
                    "QMD EoS saturation E/A, pressure, or K_0 mismatch");
    }

    // 2. Verify 6D Wigner-overlap Pauli blocking inside cold QMD 197Au nuclei
    const GridConfig g_cold = make_cube_grid(20, -20.0, 20.0, BoundaryMode::OpenExpanding);
    auto run_cold_qmd = [&](bool pauli_on, unsigned long long& el_out, unsigned long long& blk_out) {
        QmdConfig qc{};
        qc.n_events = 8; qc.dt_fm = 0.25; qc.collision_substeps = 2; qc.pauli_blocking = pauli_on;
        ReactionConfig rc{}; rc.enable_inelastic_2to2 = rc.enable_resonance_2to1_and_decays = rc.enable_nuclear_clusters = false;
        QmdEnsemble qmd(qc, make_qmd_eos_params(EOSPreset::None, false), CrossSectionConfig{}, rc, g_cold);
        double y_d = 0.0;
        qmd.init_heavy_ion(197, 79, 0.02, 0.0, y_d);
        auto all_p = qmd.download_all();
        std::vector<std::vector<HostParticle>> single_au(qc.n_events);
        for (int e = 0; e < qc.n_events; ++e) {
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (int i = 0; i < 197; ++i) {
                HostParticle hp = all_p[e * 394 + i];
                hp.collided = 0;
                cx += hp.x / 197.0; cy += hp.y / 197.0; cz += hp.z / 197.0;
                single_au[e].push_back(hp);
            }
            for (auto& hp : single_au[e]) { hp.x -= cx; hp.y -= cy; hp.z -= cz; }
        }
        qmd.upload_event_lists(single_au);
        for (int s = 0; s < 8; ++s) qmd.step();
        const StepStats st = qmd.read_stats();
        el_out = st.collisions_elastic; blk_out = st.pauli_blocked;
    };
    unsigned long long el_off = 0, blk_off = 0, el_on = 0, blk_on = 0;
    run_cold_qmd(false, el_off, blk_off);
    run_cold_qmd(true,  el_on,  blk_on);
    TEST_ASSERT(el_off > 80 && el_on < 0.30 * el_off && blk_on > 2 * el_on,
                "6D Wigner-overlap Pauli blocking failed to suppress cold intra-nuclear QMD collisions");

    // 3. Batched Ensemble Au+Au @ 400 A MeV QMD (MDSoft + Coulomb + Delta/pi) + ensemble T^munu + 3+1D Cooper-Frye
    const GridConfig g_hic = make_cube_grid(48, -34.0, 34.0, BoundaryMode::OpenExpanding);
    QmdConfig qcfg{};
    qcfg.n_events = 24;
    qcfg.dt_fm = 0.30;
    qcfg.collision_substeps = 2;
    qcfg.pauli_blocking = true;
    qcfg.in_medium_energy_conservation = true;
    qcfg.seed = 202699ULL;

    ReactionConfig rxn{};
    rxn.enable_nuclear_clusters = false;
    const QmdEosParams qeos = make_qmd_eos_params(EOSPreset::MDSoft, true);
    QmdEnsemble qmd(qcfg, qeos, CrossSectionConfig{}, rxn, g_hic);

    double y_cm = 0.0;
    qmd.init_heavy_ion(197, 79, 400.0, 5.5, y_cm);

    double epot0 = 0.0;
    const GlobalObservables o0 = qmd.compute_observables(epot0);
    const double H0 = o0.E_tot + epot0;

    FreezeoutConfig fc{};
    fc.mode = ClusterMode::FreezeoutThermal;
    fc.sampling = FreezeoutSampling::GrandCanonical;
    fc.oversample_factor = 10;
    fc.n_fr_fm3 = 0.020;
    fc.min_time_fm = 16.5;
    CooperFryeHypersurface cf_surf(fc, g_hic);

    constexpr int N_STEPS = 140;
    for (int s = 0; s <= N_STEPS; ++s) {
        const double t_now = s * qcfg.dt_fm;
        if ((s % 2 == 0 && t_now >= fc.min_time_fm) || s == N_STEPS) {
            const HcgfGridSnapshot& snap = qmd.compute_hcgf_snapshot(true, fc.n_fr_fm3);
            cf_surf.push_slice(s, t_now, snap, true);
            if (s == N_STEPS) cf_surf.finalize_cap(s, t_now, snap);
        }
        if (s < N_STEPS) qmd.step();
    }

    double epot1 = 0.0;
    const GlobalObservables o1 = qmd.compute_observables(epot1);
    const double H1 = o1.E_tot + epot1;
    const double rel_dH = std::fabs(H1 - H0) / std::fabs(H0);
    const double dP = dp_norm(o1, o0);

    TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot,
                "Baryon or signed electric charge violated in batched QMD ensemble");
    TEST_ASSERT(dP < 1.0e-3 && rel_dH < 2.5e-3,
                "Momentum or Hamiltonian drift exceeded tolerance in MD+Coulomb QMD ensemble");

    long long halo_b = 0;
    const auto cf_final = decay_all_unstable_for_detection(qmd.build_cooper_frye_final_state(cf_surf, halo_b), qcfg.seed);
    double b_tot_ev = 0.0, d_ev = 0.0, he4_ev = 0.0;
    for (const auto& hp : cf_final) {
        const double w = host_particle_weight(hp) / qcfg.n_events;
        b_tot_ev += w * get_species_info(hp.species).baryon_num;
        if (hp.species == DEUTERON) d_ev += w;
        if (hp.species == ALPHA) he4_ev += w;
    }
    TEST_ASSERT(cf_surf.num_elements() > 200 && std::fabs(b_tot_ev - 394.0) / 394.0 < 0.07,
                "QMD + 3+1D Cooper-Frye violated total per-event baryon accounting");
    TEST_ASSERT(d_ev > 10.0 && he4_ev > 2.0,
                "Expected realistic deuteron and alpha yields from QMD + Cooper-Frye in Au+Au @ 400 AMeV");
    std::printf("[PASS] test_qmd_ensemble_and_cooper_frye (cold Pauli blk=%.1f%%, |dH|/H=%.2e, |dP|=%.2e, CF els=%d, <B>=%.1f/394, d=%.1f, 4He=%.1f)\n",
                100.0 * static_cast<double>(blk_on) / std::max(1ULL, el_on + blk_on),
                rel_dH, dP, cf_surf.num_elements(), b_tot_ev, d_ev, he4_ev);
}

void test_in_medium_md_cross_sections_and_detailed_balance() {
    // 1. Exact analytical Jacobian vs numerical finite difference + angular anisotropy in BUU MeanFieldView
    const GridConfig g1 = make_cube_grid(2, 0.0, 4.0, BoundaryMode::PeriodicBox);
    const int nc = g1.num_cells();
    std::vector<Real> h_rhop(nc, Real(0.10)), h_rhon(nc, Real(0.10));
    std::vector<Real> h_px(nc, Real(0)), h_py(nc, Real(0)), h_pz(nc, Real(0));
    std::vector<Real> h_uloc_p(nc, Real(-0.045)), h_uloc_n(nc, Real(-0.045));
    std::vector<Real> h_udual(nc, Real(-0.145));

    MeanFieldView h_mf{};
    h_mf.cfg = make_mean_field_config(EOSPreset::MDSoft);
    h_mf.gcfg = g1;
    h_mf.rho_p = h_rhop.data(); h_mf.rho_n = h_rhon.data();
    h_mf.px_sum = h_px.data(); h_mf.py_sum = h_py.data(); h_mf.pz_sum = h_pz.data();
    h_mf.u_loc_p = h_uloc_p.data(); h_mf.u_loc_n = h_uloc_n.data();
    h_mf.u_md_dual = h_udual.data();

    const Real mp = static_cast<Real>(phys::MASS_PROTON);
    const Real md = static_cast<Real>(phys::MASS_DELTA_1232);
    const Real mpi = static_cast<Real>(phys::MASS_PION_CHARGED);
    {
        // Unequal-mass boosted pair (p + Delta+) at arbitrary scattering angle
        const Real Px = Real(0.55), Py = Real(-0.22), Pz = Real(0.38);
        const Real nx = Real(0.48), ny = Real(-0.64), nz = Real(0.60); // unit vector: 0.2304+0.4096+0.36=1.0
        const Real omega0 = Real(2.38);
        Real E3 = 0, p3x = 0, p3y = 0, p3z = 0, E4 = 0, p4x = 0, p4y = 0, p4z = 0;
        Real q0 = 0, jac_ana = 0;
        const bool ok0 = mf_detail::solve_in_medium_2body_momenta(
            h_mf, PROTON, mp, Real(2.0), Real(2.0), Real(2.0),
            DELTA_PLUS, md, Real(2.0), Real(2.0), Real(2.0),
            Px, Py, Pz, nx, ny, nz, Real(0.42), omega0,
            E3, p3x, p3y, p3z, E4, p4x, p4y, p4z, &q0, &jac_ana);
        TEST_ASSERT(ok0 && q0 > Real(0.15) && jac_ana < Real(0.88),
                    "Expected suppressed Landau effective-mass Jacobian R_jac < 0.88 in MDSoft matter");

        const Real eps = (sizeof(Real) == 4) ? Real(2.0e-4) : Real(1.0e-5);
        Real Ep3 = 0, xp3 = 0, yp3 = 0, zp3 = 0, Ep4 = 0, xp4 = 0, yp4 = 0, zp4 = 0, qp = 0;
        Real Em3 = 0, xm3 = 0, ym3 = 0, zm3 = 0, Em4 = 0, xm4 = 0, ym4 = 0, zm4 = 0, qm = 0;
        mf_detail::solve_in_medium_2body_momenta(
            h_mf, PROTON, mp, Real(2.0), Real(2.0), Real(2.0),
            DELTA_PLUS, md, Real(2.0), Real(2.0), Real(2.0),
            Px, Py, Pz, nx, ny, nz, Real(0.42), omega0 + eps,
            Ep3, xp3, yp3, zp3, Ep4, xp4, yp4, zp4, &qp, nullptr);
        mf_detail::solve_in_medium_2body_momenta(
            h_mf, PROTON, mp, Real(2.0), Real(2.0), Real(2.0),
            DELTA_PLUS, md, Real(2.0), Real(2.0), Real(2.0),
            Px, Py, Pz, nx, ny, nz, Real(0.42), omega0 - eps,
            Em3, xm3, ym3, zm3, Em4, xm4, ym4, zm4, &qm, nullptr);
        const double om_p = (Ep3 + Ep4) +
            mf_detail::eval_particle_potential_gev(h_mf, PROTON, Real(2.0), Real(2.0), Real(2.0), xp3, yp3, zp3) +
            mf_detail::eval_particle_potential_gev(h_mf, DELTA_PLUS, Real(2.0), Real(2.0), Real(2.0), xp4, yp4, zp4);
        const double om_m = (Em3 + Em4) +
            mf_detail::eval_particle_potential_gev(h_mf, PROTON, Real(2.0), Real(2.0), Real(2.0), xm3, ym3, zm3) +
            mf_detail::eval_particle_potential_gev(h_mf, DELTA_PLUS, Real(2.0), Real(2.0), Real(2.0), xm4, ym4, zm4);
        const double jac_fd = ((Ep3 + Ep4) - (Em3 + Em4)) / (om_p - om_m);
        const double tol = (sizeof(Real) == 4) ? 2.0e-4 : 1.0e-9;
        TEST_ASSERT(std::fabs(static_cast<double>(jac_ana) - jac_fd) < tol,
                    "BUU analytical Jacobian dE_kin/dOmega disagrees with finite difference");

        // Angle-dependent differential weight check (Item 2): p + pi+ moving through nuclear matter at rest
        const Real Pz_boost = Real(0.95);
        const Real om_ppi = Real(1.52);
        Real q_par = 0, jac_par = 0, q_perp = 0, jac_perp = 0;
        mf_detail::solve_in_medium_2body_momenta(
            h_mf, PROTON, mp, Real(2.0), Real(2.0), Real(2.0),
            PION_PLUS, mpi, Real(2.0), Real(2.0), Real(2.0),
            Real(0), Real(0), Pz_boost, Real(0), Real(0), Real(1), Real(0.30), om_ppi,
            E3, p3x, p3y, p3z, E4, p4x, p4y, p4z, &q_par, &jac_par);
        mf_detail::solve_in_medium_2body_momenta(
            h_mf, PROTON, mp, Real(2.0), Real(2.0), Real(2.0),
            PION_PLUS, mpi, Real(2.0), Real(2.0), Real(2.0),
            Real(0), Real(0), Pz_boost, Real(1), Real(0), Real(0), Real(0.30), om_ppi,
            E3, p3x, p3y, p3z, E4, p4x, p4y, p4z, &q_perp, &jac_perp);
        const double M_par = std::sqrt(mp * mp + q_par * q_par) + std::sqrt(mpi * mpi + q_par * q_par);
        const double M_perp = std::sqrt(mp * mp + q_perp * q_perp) + std::sqrt(mpi * mpi + q_perp * q_perp);
        const double w_par = (q_par / M_par) * jac_par;
        const double w_perp = (q_perp / M_perp) * jac_perp;
        TEST_ASSERT(std::fabs(q_par - q_perp) > Real(0.01) && std::fabs(w_par - w_perp) / w_perp > 0.05,
                    "Expected angle-dependent in-medium phase-space & Jacobian weight for boosted p+pi scattering");
    }

    // 2. Exact analytical Jacobian vs finite difference in QMD wavepacket potential
    double qmd_jac_err = 0.0;
    {
        constexpr int NQ = 24;
        std::vector<int> q_cnt = {NQ}, q_act(NQ, 1), q_sp(NQ, PROTON), q_col(NQ, 0);
        std::vector<std::uint8_t> q_ed(NQ, 0);
        std::vector<Real> qx(NQ), qy(NQ), qz(NQ), qE(NQ), qpx(NQ), qpy(NQ), qpz(NQ), qm(NQ, mp), qzbuf(NQ, Real(0));
        PhiloxRng prng(4455ULL, 0ULL, 1ULL);
        for (int k = 0; k < NQ; ++k) {
            qx[k] = static_cast<Real>(-1.8 + 3.6 * prng.uniform());
            qy[k] = static_cast<Real>(-1.8 + 3.6 * prng.uniform());
            qz[k] = static_cast<Real>(-1.8 + 3.6 * prng.uniform());
            qpx[k] = static_cast<Real>(-0.20 + 0.40 * prng.uniform());
            qpy[k] = static_cast<Real>(-0.20 + 0.40 * prng.uniform());
            qpz[k] = static_cast<Real>(-0.20 + 0.40 * prng.uniform());
            qE[k] = std::sqrt(mp * mp + qpx[k] * qpx[k] + qpy[k] * qpy[k] + qpz[k] * qpz[k]);
            q_sp[k] = (k % 2 == 0) ? PROTON : NEUTRON;
        }
        QmdEnsembleView qv{
            1, NQ, q_cnt.data(), q_act.data(), qx.data(), qy.data(), qz.data(),
            qE.data(), qpx.data(), qpy.data(), qpz.data(), qm.data(), q_sp.data(), q_col.data(), q_ed.data(),
            qzbuf.data(), qzbuf.data(), qzbuf.data(), qzbuf.data(), qzbuf.data(), qzbuf.data(),
            qzbuf.data(), qzbuf.data(), qzbuf.data()
        };
        const QmdEosParams qeos = make_qmd_eos_params(EOSPreset::MDSoft, true);
        const GridConfig gq = make_cube_grid(8, -10.0, 10.0, BoundaryMode::OpenExpanding);
        FourVector pa0{}, pb0{}, pap{}, pbp{}, pam{}, pbm{};
        Real q_med = 0, jac_qmd = 0;
        const Real om_q = Real(2.06);
        const bool okq = qmd_detail::solve_qmd_2body_momenta(
            qv, 0, NQ, 0, 1, PROTON, mp, Real(0.2), Real(-0.1), Real(0.1),
            NEUTRON, mp, Real(-0.2), Real(0.1), Real(-0.1),
            Real(0.45), Real(-0.15), Real(0.30), Real(0.60), Real(0.0), Real(0.80),
            Real(0.35), om_q, Real(1.08), qeos, gq, pa0, pb0, &q_med, &jac_qmd);
        TEST_ASSERT(okq && jac_qmd < Real(0.88), "Expected QMD MDSoft Jacobian suppression < 0.88");

        const Real eps = (sizeof(Real) == 4) ? Real(2.0e-4) : Real(1.0e-5);
        qmd_detail::solve_qmd_2body_momenta(
            qv, 0, NQ, 0, 1, PROTON, mp, Real(0.2), Real(-0.1), Real(0.1),
            NEUTRON, mp, Real(-0.2), Real(0.1), Real(-0.1),
            Real(0.45), Real(-0.15), Real(0.30), Real(0.60), Real(0.0), Real(0.80),
            Real(0.35), om_q + eps, Real(1.08), qeos, gq, pap, pbp);
        qmd_detail::solve_qmd_2body_momenta(
            qv, 0, NQ, 0, 1, PROTON, mp, Real(0.2), Real(-0.1), Real(0.1),
            NEUTRON, mp, Real(-0.2), Real(0.1), Real(-0.1),
            Real(0.45), Real(-0.15), Real(0.30), Real(0.60), Real(0.0), Real(0.80),
            Real(0.35), om_q - eps, Real(1.08), qeos, gq, pam, pbm);
        const double om_qp = pap.t + pbp.t + qmd_detail::eval_pair_env_potential_gev(
            qv, 0, NQ, 0, 1, PROTON, Real(0.2), Real(-0.1), Real(0.1), pap.x, pap.y, pap.z,
            NEUTRON, Real(-0.2), Real(0.1), Real(-0.1), pbp.x, pbp.y, pbp.z, Real(1.08), qeos, gq);
        const double om_qm = pam.t + pbm.t + qmd_detail::eval_pair_env_potential_gev(
            qv, 0, NQ, 0, 1, PROTON, Real(0.2), Real(-0.1), Real(0.1), pam.x, pam.y, pam.z,
            NEUTRON, Real(-0.2), Real(0.1), Real(-0.1), pbm.x, pbm.y, pbm.z, Real(1.08), qeos, gq);
        const double jac_qmd_fd = ((pap.t + pbp.t) - (pam.t + pbm.t)) / (om_qp - om_qm);
        qmd_jac_err = std::fabs(static_cast<double>(jac_qmd) - jac_qmd_fd);
        TEST_ASSERT(qmd_jac_err < 1.0e-9, "QMD analytical Jacobian disagrees with numerical finite difference");
    }

    // 3. Macroscopic (m*/m)^2 collision suppression in dense MDSoft nuclear matter (GPU BUU + GPU QMD)
    const GridConfig g_box = make_cube_grid(6, 0.0, 10.0, BoundaryMode::PeriodicBox); // V = 1000 fm^3
    MixtureConfig nuc_mix{};
    nuc_mix.include_ground_clusters = nuc_mix.include_excited_dstar = nuc_mix.include_excited_he4 = false;
    const auto dense_init = init_box_ensemble(9600, g_box, 0.065, 0.065, 0.850, 0.0, nuc_mix, 7171ULL); // rho = 0.24 fm^-3 at n_test=40

    auto run_buu_xs = [&](bool med_xs_on) -> unsigned long long {
        ParticleSystem ps; ps.upload(dense_init);
        SpatialGrid sg(g_box);
        MeanFieldGrid mf(make_mean_field_config(EOSPreset::MDSoft), g_box);
        StepperConfig sc{};
        sc.dt_fm = 0.15; sc.n_test = 40; sc.collision_substeps = 2;
        sc.in_medium_energy_conservation = true;
        sc.in_medium_cross_sections = med_xs_on;
        sc.seed = 8181ULL;
        ReactionConfig rc{};
        rc.enable_inelastic_2to2 = rc.enable_resonance_2to1_and_decays = rc.enable_nuclear_clusters = false;
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        for (int s = 0; s < 25; ++s) stp.step(ps, sg, &mf);
        return stp.read_stats().collisions_elastic;
    };
    const unsigned long long el_buu_vac = run_buu_xs(false);
    const unsigned long long el_buu_med = run_buu_xs(true);
    const double supp_buu = static_cast<double>(el_buu_med) / std::max(1ULL, el_buu_vac);
    TEST_ASSERT(el_buu_vac > 1000 && supp_buu > 0.55 && supp_buu < 0.88,
                "Expected physical in-medium (m*/m) Jacobian suppression of elastic collisions in MDSoft BUU");

    // 4. Canonical detailed balance of p + n + pi <-> Delta in live MDSoft momentum-dependent mean field
    const GridConfig g_db = make_cube_grid(6, 0.0, 12.0, BoundaryMode::PeriodicBox); // V = 1728 fm^3
    const MeanFieldConfig mf_db_cfg = make_mean_field_config(EOSPreset::MDSoft);
    const double T_db = 0.095, mu_B_db = 0.800; // GeV (with nuclear attraction U_B ~ -50 MeV)
    const int n_test_db = 40;

    // Self-consistently determine uniform u_md_dual = 0.5 * C_md * (rho_B / rho0) and sample the exact
    // canonical thermal Breit-Wigner + MD Boltzmann distribution P(m, p) ~ A(m) exp(-(E(m,p) + U_MD(p)) / T)
    MixtureConfig db_mix{};
    db_mix.include_ground_clusters = db_mix.include_excited_dstar = db_mix.include_excited_he4 = false;
    db_mix.include_pions = db_mix.include_deltas = true;
    double u_dual_est = 0.0;
    const auto trial_p = init_canonical_md_box_ensemble(
        g_db, n_test_db, T_db, mu_B_db, 0.0, db_mix,
        mf_db_cfg.C_md_gev, mf_db_cfg.Lambda_md_gev, mf_db_cfg.rho0_fm3,
        31415ULL, &u_dual_est);

    ParticleSystem ps_db; ps_db.upload(trial_p);
    SpatialGrid sg_db(g_db);
    MeanFieldGrid mf_db(mf_db_cfg, g_db);
    StepperConfig sc_db{};
    sc_db.dt_fm = 0.08; sc_db.n_test = n_test_db; sc_db.collision_substeps = 2;
    sc_db.in_medium_energy_conservation = true;
    sc_db.in_medium_cross_sections = true;
    sc_db.exact_hamiltonian_projection = true;
    sc_db.seed = 202626ULL;
    ReactionConfig rc_db{};
    rc_db.enable_nuclear_clusters = false;
    TransportStepper stp_db(sc_db, CrossSectionConfig{}, rc_db);
    ObservableCalculator oc_db;

    const GlobalObservables o_db0 = oc_db.compute(ps_db);
    const int pi_db0 = o_db0.counts[PION_MINUS] + o_db0.counts[PION_ZERO] + o_db0.counts[PION_PLUS];
    const int del_db0 = o_db0.counts[DELTA_MINUS] + o_db0.counts[DELTA_ZERO] + o_db0.counts[DELTA_PLUS] + o_db0.counts[DELTA_PLUSPLUS];

    for (int s = 0; s < 60; ++s) stp_db.step(ps_db, sg_db, &mf_db);

    const GlobalObservables o_db1 = oc_db.compute(ps_db);
    const StepStats st_db = stp_db.read_stats();
    const int pi_db1 = o_db1.counts[PION_MINUS] + o_db1.counts[PION_ZERO] + o_db1.counts[PION_PLUS];
    const int del_db1 = o_db1.counts[DELTA_MINUS] + o_db1.counts[DELTA_ZERO] + o_db1.counts[DELTA_PLUS] + o_db1.counts[DELTA_PLUSPLUS];
    const double rel_21 = std::fabs(static_cast<double>(st_db.formations_2to1) - static_cast<double>(st_db.decays_1to2)) /
                          std::max(1.0, static_cast<double>(st_db.formations_2to1));
    const double rel_pi = std::fabs(static_cast<double>(pi_db1 - pi_db0)) / std::max(1, pi_db0);
    const double rel_del = std::fabs(static_cast<double>(del_db1 - del_db0)) / std::max(1, del_db0);

    TEST_ASSERT(st_db.formations_2to1 > 800 && st_db.decays_1to2 > 800,
                "Expected active N+pi <-> Delta turnover in MDSoft detailed-balance box");
    TEST_ASSERT(rel_21 < 0.10 && rel_pi < 0.12 && rel_del < 0.12,
                "In-medium MDSoft cross sections & Jacobian violated canonical N+pi <-> Delta detailed balance");

    std::printf("[PASS] test_in_medium_md_xs_and_detailed_balance (QMD jac err=%.2e, el med/vac=%.3f, MD-DB form=%llu dec=%llu, pi:%d->%d, Del:%d->%d)\n",
                qmd_jac_err, supp_buu, st_db.formations_2to1, st_db.decays_1to2, pi_db0, pi_db1, del_db0, del_db1);
}

void test_huber_aichelin_cross_sections_and_detailed_balance() {
    const SpectralNormTable norms = compute_spectral_norm_table();
    const double mp = phys::MASS_PROTON, mn = phys::MASS_NEUTRON;

    // 1. Threshold, OBE peak (~21-22 mb), high-energy falloff, and exact I=1 -> 3/2 Clebsch-Gordan ratios
    TEST_ASSERT(huber_aichelin_nn_ndelta_mb(46, Real(2.005)) == Real(0), "Huber-Aichelin must vanish below NN->NDelta threshold");
    const double s_600 = 2.160, s_pk = 2.330, s_hi = 3.500;
    const double sig_600 = huber_aichelin_nn_ndelta_mb(46, static_cast<Real>(s_600));
    const double sig_pk  = huber_aichelin_nn_ndelta_mb(46, static_cast<Real>(s_pk));
    const double sig_hi  = huber_aichelin_nn_ndelta_mb(46, static_cast<Real>(s_hi));
    TEST_ASSERT(sig_600 > 13.0 && sig_600 < 19.0, "Expected ~16 mb for pp->nDelta++ near Elab=600 MeV");
    TEST_ASSERT(sig_pk > 20.0 && sig_pk < 24.0 && sig_hi < sig_pk, "Expected ~22 mb Huber-Aichelin peak and high-energy OBE falloff");

    const double sig_pp_dpp = huber_aichelin_nn_ndelta_mb(46, Real(2.35));
    const double sig_pp_dp  = huber_aichelin_nn_ndelta_mb(47, Real(2.35));
    const double sig_pn_d0  = huber_aichelin_nn_ndelta_mb(48, Real(2.35));
    const double sig_pn_dp  = huber_aichelin_nn_ndelta_mb(49, Real(2.35));
    const double sig_nn_dm  = huber_aichelin_nn_ndelta_mb(50, Real(2.35));
    const double sig_nn_d0  = huber_aichelin_nn_ndelta_mb(51, Real(2.35));
    TEST_ASSERT(std::fabs(sig_pp_dpp / sig_pp_dp - 3.0) < 0.03 &&
                std::fabs(sig_nn_dm / sig_nn_d0 - 3.0) < 0.03 &&
                std::fabs((sig_pp_dpp + sig_pp_dp) / (sig_pn_d0 + sig_pn_dp) - 2.0) < 0.03,
                "Huber-Aichelin channels 46..51 violated I=1 -> 3/2 Clebsch-Gordan ratios");

    // 2. Exact forward recovery and off-shell spectral-integral detailed balance for n + Delta++(m_Delta) -> p + p
    const double sqs = 2.32, m_del = 1.215;
    const double p_pp = two_body_p_cm(sqs, mp, mp);
    const FourVector p1_pp{std::sqrt(mp * mp + p_pp * p_pp), 0.0, 0.0,  p_pp};
    const FourVector p2_pp{std::sqrt(mp * mp + p_pp * p_pp), 0.0, 0.0, -p_pp};
    const PairKinematics kin_pp = compute_pair_kinematics(p1_pp, mp, p2_pp, mp);
    int o3 = -1, o4 = -1;
    const double w_fwd = inelastic_2to2_vmoller_sigma_fm2(
        46, PROTON, PROTON, p1_pp, p2_pp, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
    const double sig_fwd_mb = (w_fwd / kin_pp.v_moller) * phys::FM2_TO_MB;
    const double sig_ha_ref = huber_aichelin_nn_ndelta_mb(46, static_cast<Real>(sqs));
    TEST_ASSERT(std::fabs(sig_fwd_mb - sig_ha_ref) / sig_ha_ref < 1.0e-4,
                "Forward v_moller*sigma failed to recover exact Huber-Aichelin cross section");

    const double p_nd = two_body_p_cm(sqs, mn, m_del);
    const FourVector p1_nd{std::sqrt(mn * mn + p_nd * p_nd),       0.0, 0.0,  p_nd};
    const FourVector p2_nd{std::sqrt(m_del * m_del + p_nd * p_nd), 0.0, 0.0, -p_nd};
    const PairKinematics kin_nd = compute_pair_kinematics(p1_nd, mn, p2_nd, m_del);
    const double w_rev = inelastic_2to2_vmoller_sigma_fm2(
        46, NEUTRON, DELTA_PLUSPLUS, p1_nd, p2_nd, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
    const double sig_rev_mb = (w_rev / kin_nd.v_moller) * phys::FM2_TO_MB;
    const double i_nd = phase_space_spectral_integral(DELTA_PLUSPLUS, static_cast<Real>(sqs), static_cast<Real>(mn), norms);
    // g_p*g_p / (S_pp * g_n * g_Delta) = 4 / (2 * 2 * 4) = 1/4
    const double sig_rev_exact = 0.25 * (p_pp * p_pp) / (p_nd * i_nd) * sig_ha_ref;
    const double rev_rel_err = std::fabs(sig_rev_mb - sig_rev_exact) / sig_rev_exact;
    TEST_ASSERT(rev_rel_err < 1.0e-4, "Reverse NDelta->NN violated Wolf/Danielewicz/TMEP spectral detailed balance");

    // 3. Huber-Aichelin cosh(b(s) cos theta) CM angular distribution moments vs analytical expectation
    PhiloxRng arng(202694ULL, 1ULL, 1ULL);
    double c1_lo = 0.0, c2_lo = 0.0, c1_hi = 0.0, c2_hi = 0.0;
    constexpr int N_ANG = 20000;
    for (int k = 0; k < N_ANG; ++k) {
        Real cth = Real(0), phi = Real(0);
        sample_inelastic_angles(46, Real(2.10), InelasticModel::HuberAichelin, AngularMode::ForwardDiffractive, arng, cth, phi);
        c1_lo += cth; c2_lo += cth * cth;
        sample_inelastic_angles(46, Real(2.55), InelasticModel::HuberAichelin, AngularMode::ForwardDiffractive, arng, cth, phi);
        c1_hi += cth; c2_hi += cth * cth;
    }
    c1_lo /= N_ANG; c2_lo /= N_ANG; c1_hi /= N_ANG; c2_hi /= N_ANG;
    const double b_hi = huber_aichelin_inelastic_slope_b(Real(2.55));
    const double c2_hi_exact = 1.0 - (2.0 / (b_hi * std::tanh(b_hi))) + 2.0 / (b_hi * b_hi);
    TEST_ASSERT(std::fabs(c1_lo) < 0.02 && std::fabs(c2_lo - 1.0 / 3.0) < 0.015, "Near-threshold HA angular distribution should be isotropic");
    TEST_ASSERT(std::fabs(c1_hi) < 0.02 && c2_hi > 0.58 && std::fabs(c2_hi - c2_hi_exact) < 0.015,
                "High-energy HA cosh(b cos theta) angular moments disagreed with exact analytical formula");

    std::printf("[PASS] test_huber_aichelin_xs_and_db (pp->nDel++ pk=%.1f mb, rev DB err=%.2e, <cos^2 th>@2.55=%.3f vs %.3f)\n",
                sig_pk, rev_rel_err, c2_hi, c2_hi_exact);
}

void test_tmep_collision_pauli_pion_and_vlasov_slab_benchmarks() {
    // TMEP Box geometry: L = 20 fm (V = 8000 fm^3), rho0 = 0.16 fm^-3 -> 1280 nucleons/event
    const GridConfig g_tmep = make_cube_grid(10, 0.0, 20.0, BoundaryMode::PeriodicBox);
    const double vol = g_tmep.lx() * g_tmep.ly() * g_tmep.lz();

    // --- TMEP Benchmark 1A (Zhang et al., PRC 97, 034918 (2018)): Boltzmann collision rate at T=60 MeV, sigma=40 mb ---
    CrossSectionConfig xs40{};
    xs40.model = CrossSectionModel::ConstantIsotropic;
    xs40.angular_mode = AngularMode::Isotropic;
    xs40.sigma_const_mb = 40.0;
    ReactionConfig rxn_el{};
    rxn_el.enable_elastic = true;
    rxn_el.enable_inelastic_2to2 = rxn_el.enable_resonance_2to1_and_decays = rxn_el.enable_nuclear_clusters = false;

    const int n_test_1a = 12;
    const auto box_t60 = init_fixed_nucleon_mj_box(640 * n_test_1a, 640 * n_test_1a, g_tmep, 0.060, 1801ULL);
    // Exact thermal <v_moller> by Monte Carlo pair sampling over the initialized Maxwell-Juttner ensemble
    double vmol_sum = 0.0;
    constexpr int N_PAIR_MC = 40000;
    PhiloxRng mrng(1802ULL, 1ULL, 1ULL);
    for (int k = 0; k < N_PAIR_MC; ++k) {
        const int i = static_cast<int>(mrng.uniform_int(static_cast<std::uint32_t>(box_t60.size())));
        int j = static_cast<int>(mrng.uniform_int(static_cast<std::uint32_t>(box_t60.size() - 1)));
        if (j >= i) ++j;
        vmol_sum += compute_pair_kinematics(
            FourVector{box_t60[i].E, box_t60[i].px, box_t60[i].py, box_t60[i].pz}, box_t60[i].mass,
            FourVector{box_t60[j].E, box_t60[j].px, box_t60[j].py, box_t60[j].pz}, box_t60[j].mass).v_moller;
    }
    const double vmol_avg = vmol_sum / N_PAIR_MC;
    const double rho0 = 1280.0 / vol;
    const double rate_exact_per_ev_fm = 0.5 * rho0 * 1280.0 * vmol_avg * (40.0 * phys::MB_TO_FM2);

    double rate_buu = 0.0, rate_qmd = 0.0;
    {
        ParticleSystem ps; ps.upload(box_t60);
        SpatialGrid sg(g_tmep);
        StepperConfig sc{};
        sc.dt_fm = 0.10; sc.n_test = n_test_1a; sc.collision_substeps = 2; sc.pauli_blocking = false; sc.seed = 1803ULL;
        TransportStepper stp(sc, xs40, rxn_el);
        for (int s = 0; s < 20; ++s) stp.step(ps, sg);
        rate_buu = static_cast<double>(stp.read_stats().collisions_elastic) / (n_test_1a * 20 * sc.dt_fm);
    }
    {
        QmdConfig qcfg{};
        qcfg.n_events = 12; qcfg.slot_stride = 1344; qcfg.dt_fm = 0.10; qcfg.collision_substeps = 2;
        qcfg.pauli_blocking = false; qcfg.in_medium_energy_conservation = false; qcfg.seed = 1804ULL;
        QmdEnsemble qmd(qcfg, make_qmd_eos_params(EOSPreset::None, false), xs40, rxn_el, g_tmep);
        std::vector<std::vector<HostParticle>> evs(qcfg.n_events);
        for (int e = 0; e < qcfg.n_events; ++e) evs[e] = init_fixed_nucleon_mj_box(640, 640, g_tmep, 0.060, 1810ULL + e);
        qmd.upload_event_lists(evs);
        for (int s = 0; s < 20; ++s) qmd.step();
        rate_qmd = static_cast<double>(qmd.read_stats().collisions_elastic) / (qcfg.n_events * 20 * qcfg.dt_fm);
    }
    TEST_ASSERT(std::fabs(rate_buu - rate_exact_per_ev_fm) / rate_exact_per_ev_fm < 0.06,
                "TMEP Zhang 2018 BUU Boltzmann collision rate deviated from exact integral");
    TEST_ASSERT(std::fabs(rate_qmd - rate_exact_per_ev_fm) / rate_exact_per_ev_fm < 0.08,
                "TMEP Zhang 2018 QMD Boltzmann collision rate deviated from exact integral");

    // --- TMEP Benchmark 1B (Zhang et al., PRC 97, 034918 (2018)): Fermi-Dirac T=5 MeV Pauli blocking ---
    double pauli_supp_buu = 1.0, pauli_supp_qmd = 1.0;
    {
        const int nt_fd = 15;
        const auto fd_init = init_fermi_dirac_nucleon_box(640 * nt_fd, 640 * nt_fd, g_tmep, 0.005, nt_fd, 1901ULL);
        auto run_fd_buu = [&](bool pauli_on) {
            ParticleSystem ps; ps.upload(fd_init);
            SpatialGrid sg(g_tmep);
            StepperConfig sc{};
            sc.dt_fm = 0.20; sc.n_test = nt_fd; sc.collision_substeps = 2;
            sc.pauli_blocking = pauli_on; sc.pauli_p_half_gev = 0.54; sc.seed = 1902ULL;
            TransportStepper stp(sc, xs40, rxn_el);
            for (int s = 0; s < 15; ++s) stp.step(ps, sg);
            return stp.read_stats().collisions_elastic;
        };
        pauli_supp_buu = static_cast<double>(run_fd_buu(true)) / std::max(1ULL, run_fd_buu(false));

        std::vector<std::vector<HostParticle>> fd_evs(8);
        for (int e = 0; e < 8; ++e) fd_evs[e] = init_fermi_dirac_nucleon_box(640, 640, g_tmep, 0.005, 1, 1910ULL + e);
        auto run_fd_qmd = [&](bool pauli_on) {
            QmdConfig qc{};
            qc.n_events = 8; qc.slot_stride = 1344; qc.dt_fm = 0.20; qc.collision_substeps = 2;
            qc.pauli_blocking = pauli_on; qc.in_medium_energy_conservation = false; qc.seed = 1920ULL;
            QmdEnsemble qmd(qc, make_qmd_eos_params(EOSPreset::None, false), xs40, rxn_el, g_tmep);
            qmd.upload_event_lists(fd_evs);
            for (int s = 0; s < 15; ++s) qmd.step();
            return qmd.read_stats().collisions_elastic;
        };
        pauli_supp_qmd = static_cast<double>(run_fd_qmd(true)) / std::max(1ULL, run_fd_qmd(false));
    }
    TEST_ASSERT(pauli_supp_buu < 0.28 && pauli_supp_qmd < 0.32,
                "TMEP Zhang 2018 degenerate T=5 MeV box failed strong Pauli blocking suppression");

    // --- TMEP Benchmark 2 (Ono et al., PRC 100, 044617 (2019)): Asymmetric (delta=0.2) NN <-> NDelta <-> Npi box ---
    double pi_like_per_ev = 0.0, pim_over_pip = 0.0;
    {
        const int nt_ono = 30;
        const auto ono_init = init_fixed_nucleon_mj_box(512 * nt_ono, 768 * nt_ono, g_tmep, 0.060, 2019ULL);
        ParticleSystem ps; ps.upload(ono_init);
        SpatialGrid sg(g_tmep);
        StepperConfig sc{};
        sc.dt_fm = 0.20; sc.n_test = nt_ono; sc.collision_substeps = 2; sc.pauli_blocking = false; sc.seed = 2020ULL;
        ReactionConfig rc{};
        rc.enable_nuclear_clusters = false;
        rc.inel_model = InelasticModel::HuberAichelin;
        TransportStepper stp(sc, xs40, rc);
        ObservableCalculator oc;
        const GlobalObservables o0 = oc.compute(ps);
        double pim_acc = 0.0, pi0_acc = 0.0, pip_acc = 0.0;
        int n_plat = 0;
        for (int s = 1; s <= 160; ++s) {
            stp.step(ps, sg); // 32 fm/c chemical equilibration; plateau-average t = 24..32 fm/c
            if (s >= 120 && (s % 5 == 0)) {
                const GlobalObservables os = oc.compute(ps);
                pim_acc += os.counts[PION_MINUS] + os.counts[DELTA_MINUS] + (1.0 / 3.0) * os.counts[DELTA_ZERO];
                pi0_acc += os.counts[PION_ZERO]  + (2.0 / 3.0) * (os.counts[DELTA_ZERO] + os.counts[DELTA_PLUS]);
                pip_acc += os.counts[PION_PLUS]  + os.counts[DELTA_PLUSPLUS] + (1.0 / 3.0) * os.counts[DELTA_PLUS];
                ++n_plat;
            }
        }
        const GlobalObservables o1 = oc.compute(ps);
        TEST_ASSERT(o1.baryon_tot == o0.baryon_tot && o1.charge_tot == o0.charge_tot &&
                    std::fabs(o1.E_tot - o0.E_tot) / o0.E_tot < 1.0e-11,
                    "TMEP Ono 2019 pion-Delta box violated B, Q, or E conservation");
        const double pim_eq = pim_acc / n_plat;
        const double pi0_eq = pi0_acc / n_plat;
        const double pip_eq = pip_acc / n_plat;
        pi_like_per_ev = (pim_eq + pi0_eq + pip_eq) / nt_ono;
        pim_over_pip = pim_eq / std::max(1.0, pip_eq);
        TEST_ASSERT(pi_like_per_ev > 35.0 && pi_like_per_ev < 95.0,
                    "TMEP Ono 2019 equilibrium pi+Delta multiplicity out of physical statistical range");
        TEST_ASSERT(pim_over_pip > 1.85 && pim_over_pip < 2.95,
                    "TMEP Ono 2019 delta=0.2 neutron-rich box failed isospin pi-/pi+ enhancement");
    }

    // --- TMEP Benchmark 3 & Slab (Colonna et al., PRC 104, 024603 (2021)): Vlasov zero-sound standing wave & slabs ---
    auto measure_vlasov_zero_crossing_fm = [&](EOSPreset preset, double& out_min_a1) -> double {
        const GridConfig g_vl = make_cube_grid(16, 0.0, 20.0, BoundaryMode::PeriodicBox);
        const int nt_vl = 12;
        const auto w_init = init_vlasov_standing_wave_box(640 * nt_vl, 640 * nt_vl, g_vl, 0.20, 0.0, nt_vl, 2021ULL);
        ParticleSystem ps; ps.upload(w_init);
        SpatialGrid sg(g_vl);
        MeanFieldGrid mf(make_mean_field_config(preset), g_vl);
        StepperConfig sc{}; sc.dt_fm = 0.40; sc.n_test = nt_vl; sc.pauli_blocking = false;
        ReactionConfig rc_off{};
        rc_off.enable_elastic = rc_off.enable_inelastic_2to2 = rc_off.enable_resonance_2to1_and_decays = rc_off.enable_nuclear_clusters = false;
        TransportStepper stp(sc, xs40, rc_off);

        const double kz = phys::TWO_PI / g_vl.lz();
        auto eval_a1 = [&]() {
            const auto hv = ps.download();
            double s = 0.0;
            for (const auto& hp : hv) s += std::sin(kz * hp.z);
            return 2.0 * s / static_cast<double>(hv.size());
        };
        double prev_a1 = eval_a1(), t_cross = 999.0;
        out_min_a1 = prev_a1;
        for (int s = 1; s <= 145; ++s) {
            stp.step(ps, sg, &mf);
            const double cur_a1 = eval_a1();
            out_min_a1 = std::min(out_min_a1, cur_a1);
            if (t_cross > 900.0 && prev_a1 > 0.0 && cur_a1 <= 0.0) {
                t_cross = (s - 1 + prev_a1 / (prev_a1 - cur_a1)) * sc.dt_fm;
            }
            prev_a1 = cur_a1;
        }
        return t_cross;
    };
    double min_soft = 0.0, min_stiff = 0.0;
    const double t0_soft  = measure_vlasov_zero_crossing_fm(EOSPreset::SkyrmeSoft,  min_soft);
    const double t0_stiff = measure_vlasov_zero_crossing_fm(EOSPreset::SkyrmeStiff, min_stiff);
    TEST_ASSERT(min_soft < -0.015 && min_stiff < -0.04 && t0_stiff < t0_soft && t0_stiff > 15.0 && t0_soft < 48.0,
                "TMEP Colonna 2021 Vlasov standing wave failed coherent oscillation or omega_stiff > omega_soft ordering");

    // 1D Colliding Nuclear Slabs stopping & energy conservation check
    double slab_aniso0 = 0.0, slab_aniso1 = 0.0, slab_dH = 0.0;
    {
        const GridConfig g_sl = make_cube_grid(12, 0.0, 24.0, BoundaryMode::PeriodicBox);
        MixtureConfig smix{};
        smix.include_ground_clusters = smix.include_excited_dstar = smix.include_excited_he4 = false;
        const int nt_sl = 10;
        const auto sl_init = init_colliding_slabs(4000, g_sl, 0.42, 0.010, 0.850, 0.0, smix, 2022ULL);
        ParticleSystem ps; ps.upload(sl_init);
        SpatialGrid sg(g_sl);
        MeanFieldGrid mf(make_mean_field_config(EOSPreset::MDSoft), g_sl);
        mf.rebuild_potentials(ps, nt_sl);
        StepperConfig sc{};
        sc.dt_fm = 0.25; sc.n_test = nt_sl; sc.collision_substeps = 2;
        sc.in_medium_energy_conservation = sc.in_medium_cross_sections = sc.exact_hamiltonian_projection = true;
        ReactionConfig rc{}; rc.enable_nuclear_clusters = false;
        TransportStepper stp(sc, CrossSectionConfig{}, rc);
        ObservableCalculator oc;
        auto x_over_perp = [](const GlobalObservables& o) {
            return (2.0 * o.Txx_sum) / std::max(1.0e-12, o.Tyy_sum + o.Tzz_sum);
        };
        const GlobalObservables o0 = oc.compute(ps);
        const double H0 = o0.E_tot + mf.compute_potential_energy_test_gev(nt_sl);
        slab_aniso0 = x_over_perp(o0);
        for (int s = 0; s < 55; ++s) stp.step(ps, sg, &mf);
        mf.rebuild_potentials(ps, nt_sl);
        const GlobalObservables o1 = oc.compute(ps);
        const double H1 = o1.E_tot + mf.compute_potential_energy_test_gev(nt_sl);
        slab_aniso1 = x_over_perp(o1);
        slab_dH = std::fabs(H1 - H0) / std::fabs(H0);
        TEST_ASSERT(slab_aniso0 > 8.0 && slab_aniso1 < 0.45 * slab_aniso0 && slab_dH < 1.0e-10,
                    "Colliding nuclear slabs failed longitudinal stopping or Hamiltonian conservation");
    }

    std::printf("[PASS] test_tmep_box_and_slab_benchmarks (Zhang rate BUU/QMD/ex=%.1f/%.1f/%.1f fm^-1, Pauli=%.2f/%.2f; Ono N_pi+Del=%.1f pi-/pi+=%.2f; Colonna t_zero stiff/soft=%.2f/%.2f fm/c; Slab Pxx/Pperp %.1f->%.2f)\n",
                rate_buu, rate_qmd, rate_exact_per_ev_fm, pauli_supp_buu, pauli_supp_qmd,
                pi_like_per_ev, pim_over_pip, t0_stiff, t0_soft, slab_aniso0, slab_aniso1);
}

void test_config_input_and_ctrp_columnar_io() {
    // 1. Verify standard PDG nuclear/hadron codes & token parsing across key ground/excited species
    TEST_ASSERT(get_species_pdg(PROTON) == 2212 && get_species_pdg(NEUTRON) == 2112, "Nucleon PDG mismatch");
    TEST_ASSERT(get_species_pdg(PION_MINUS) == -211 && get_species_pdg(PION_ZERO) == 111 && get_species_pdg(PION_PLUS) == 211, "Pion PDG mismatch");
    TEST_ASSERT(get_species_pdg(DEUTERON) == 1000010020 && get_species_pdg(TRITON) == 1000010030 &&
                get_species_pdg(HELION) == 1000020030 && get_species_pdg(ALPHA) == 1000020040, "Light-cluster PDG mismatch");
    for (int id : {PROTON, NEUTRON, DEUTERON, TRITON, HELION, ALPHA, PION_MINUS, PION_ZERO, PION_PLUS, DELTA_PLUSPLUS, HE6_GS, LI6_GS}) {
        TEST_ASSERT(parse_species_token(get_species_name(id)) == id, "Name -> species token parse failed");
        const std::string pdg_str = std::to_string(get_species_pdg(id));
        TEST_ASSERT(parse_species_token(pdg_str.c_str()) == id, "PDG -> species token parse failed");
    }

    const std::string tmp_dir = "/tmp/ct_test_io_" + std::to_string(987654ULL);
    std::filesystem::create_directories(tmp_dir);

    // 2. Verify TOML input deck parsing & comments/booleans
    const std::string toml_path = tmp_dir + "/test_deck.toml";
    {
        std::ofstream tf(toml_path);
        tf << "# Test TOML configuration\n"
           << "[run]\n"
           << "mode = \"qmd\" # inline comment\n"
           << "nevents = 64\n"
           << "qmd_sigma_fm = 0.85\n"
           << "dt_fm = 0.25\n"
           << "[system]\n"
           << "A_nuc = 197\n"
           << "elab_amev = 1200.0\n"
           << "[physics]\n"
           << "eos = 'md-soft'\n"
           << "pauli = true\n"
           << "coulomb = false\n"
           << "inel_model = \"huber-aichelin\"\n"
           << "[freezeout]\n"
           << "fo_oversample = 10\n"
           << "[output]\n"
           << "output_dir = \"" << tmp_dir << "/out\"\n";
    }
    std::vector<std::string> parsed_args;
    std::string err;
    TEST_ASSERT(ConfigInputDeck::parse_file_to_cli_args(toml_path, parsed_args, &err), err.c_str());
    auto find_val = [&](const std::string& flag) -> std::string {
        for (std::size_t i = 0; i + 1 < parsed_args.size(); ++i) {
            if (parsed_args[i] == flag) return parsed_args[i + 1];
        }
        return "";
    };
    TEST_ASSERT(find_val("--mode") == "qmd" && find_val("--nevents") == "64" &&
                find_val("--qmd-sigma") == "0.85" &&
                find_val("--eos") == "md-soft" && find_val("--pauli") == "on" &&
                find_val("--coulomb") == "off" && find_val("--fo-oversample") == "10",
                "TOML input deck key->CLI translation mismatch");

    // 3. Verify 64-byte-aligned CTRP columnar binary write/read & initial-particle loader
    std::vector<HostParticle> orig;
    const int sp_cycle[7] = {PROTON, NEUTRON, DEUTERON, TRITON, HELION, ALPHA, PION_MINUS};
    for (int i = 0; i < 37; ++i) {
        const int sp = sp_cycle[i % 7];
        const double m = get_species_info(sp).pole_mass_gev;
        HostParticle hp{};
        hp.t = 32.5;
        hp.x = -4.0 + 0.25 * i; hp.y = 1.5 - 0.1 * i; hp.z = 0.4 * i;
        hp.px = 0.05 * (i - 18); hp.py = -0.03 * (i - 10); hp.pz = 0.12 * (i - 15);
        hp.mass = m;
        hp.E = std::sqrt(m * m + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        hp.species = sp;
        hp.collided = (i % 5);
        hp.freezeout_tag = (sp >= DEUTERON && sp <= ALPHA) ? 10 : 1;
        hp.event_id = i % 4;
        orig.push_back(hp);
    }

    CtrpMetadata meta_in{};
    meta_in.n_events = 4; meta_in.oversample = 10; meta_in.step = 130;
    meta_in.decayed_to_stable = true; meta_in.qmd_engine = true;
    meta_in.t_fm = 32.5; meta_in.elab_amev = 1200.0; meta_in.impact_b_fm = 5.5;
    meta_in.y_cm_beam = 0.721; meta_in.E_kin_gev = 145.0; meta_in.E_pot_gev = -3.2;
    meta_in.box_L_fm = 60.0; meta_in.n_fr_fm3 = 0.08;

    const std::string ctrp_path = tmp_dir + "/particles_test.ctrp";
    TEST_ASSERT(write_ctrp_particles(ctrp_path, orig, meta_in), "Failed writing CTRP binary table");
    const auto fbytes = std::filesystem::file_size(ctrp_path);
    TEST_ASSERT(fbytes % 64ULL == 0ULL, "CTRP binary file size must be an exact multiple of 64 bytes");

    std::vector<HostParticle> read_back;
    CtrpMetadata meta_out{};
    TEST_ASSERT(read_ctrp_particles(ctrp_path, read_back, &meta_out), "Failed reading CTRP binary table");
    TEST_ASSERT(read_back.size() == orig.size() && meta_out.n_events == 4 && meta_out.oversample == 10 &&
                meta_out.decayed_to_stable && meta_out.qmd_engine && std::fabs(meta_out.elab_amev - 1200.0) < 1.0e-9,
                "CTRP metadata round-trip mismatch");
    for (std::size_t i = 0; i < orig.size(); ++i) {
        TEST_ASSERT(read_back[i].species == orig[i].species &&
                    read_back[i].event_id == orig[i].event_id &&
                    std::fabs(read_back[i].px - orig[i].px) < 1.0e-6 &&
                    std::fabs(read_back[i].x - orig[i].x) < 1.0e-5,
                    "CTRP particle column round-trip mismatch");
    }

    // 4. Verify CSV initial-particle loader (`load_initial_particles_file`)
    const std::string csv_init = tmp_dir + "/init_custom.csv";
    {
        std::ofstream cf(csv_init);
        cf << "event_id,species,x,y,z,px,py,pz\n"
           << "0,p,-1.0,0.0,-3.0,0.0,0.0,0.45\n"
           << "0,2112,1.0,0.0,3.0,0.0,0.0,-0.45\n"
           << "1,4He,0.0,0.5,0.0,0.12,-0.08,0.20\n";
    }
    std::vector<HostParticle> csv_p, ctrp_init_p;
    int csv_nev = 0, ctrp_nev = 0;
    TEST_ASSERT(load_initial_particles_file(csv_init, csv_p, csv_nev, &err), err.c_str());
    TEST_ASSERT(csv_p.size() == 3 && csv_nev == 2 && csv_p[0].species == PROTON &&
                csv_p[1].species == NEUTRON && csv_p[2].species == ALPHA && csv_p[2].event_id == 1,
                "CSV initial-particle loader mismatch");
    TEST_ASSERT(load_initial_particles_file(ctrp_path, ctrp_init_p, ctrp_nev, &err), err.c_str());
    TEST_ASSERT(ctrp_init_p.size() == orig.size() && ctrp_nev == 4 && ctrp_init_p[2].freezeout_tag == 0,
                "CTRP initial-particle loader mismatch");

    std::filesystem::remove_all(tmp_dir);
    std::printf("[PASS] test_config_input_and_ctrp_columnar_io (TOML deck, 64B-aligned CTRP %llu B, PDG + CSV/CTRP init)\n",
                static_cast<unsigned long long>(fbytes));
}

void test_antisymmetrized_state_and_lorentz_wavepackets() {
    const GridConfig g_open = make_cube_grid(12, -12.0, 12.0, BoundaryMode::OpenExpanding);

    // 1. Lorentz-invariant potential density + covariant q_T^2 MDI invariance & Maruyama collision overlap
    {
        HostParticle p1_rest{}, p2_rest{};
        p1_rest.species = PROTON; p2_rest.species = NEUTRON;
        p1_rest.mass = phys::MASS_PROTON; p2_rest.mass = phys::MASS_NEUTRON;
        p1_rest.x = 0.25;  p1_rest.y = -0.15; p1_rest.z = -0.75;
        p2_rest.x = -0.25; p2_rest.y = +0.15; p2_rest.z = +0.75;
        p1_rest.px = +0.14; p1_rest.py = -0.09; p1_rest.pz = +0.18;
        p2_rest.px = -0.14; p2_rest.py = +0.09; p2_rest.pz = -0.18;
        p1_rest.E = std::sqrt(p1_rest.mass * p1_rest.mass + p1_rest.px * p1_rest.px + p1_rest.py * p1_rest.py + p1_rest.pz * p1_rest.pz);
        p2_rest.E = std::sqrt(p2_rest.mass * p2_rest.mass + p2_rest.px * p2_rest.px + p2_rest.py * p2_rest.py + p2_rest.pz * p2_rest.pz);

        const double y_b = 0.85, gam_b = std::cosh(y_b), bet_b = std::tanh(y_b);
        HostParticle p1_bst = p1_rest, p2_bst = p2_rest;
        p1_bst.z = p1_rest.z / gam_b; p2_bst.z = p2_rest.z / gam_b;
        p1_bst.pz = gam_b * (p1_rest.pz + bet_b * p1_rest.E);
        p1_bst.E  = gam_b * (p1_rest.E  + bet_b * p1_rest.pz);
        p2_bst.pz = gam_b * (p2_rest.pz + bet_b * p2_rest.E);
        p2_bst.E  = gam_b * (p2_rest.E  + bet_b * p2_rest.pz);

        QmdConfig qc{}; qc.n_events = 1; qc.slot_stride = 16; qc.width_L_fm2 = 1.08;
        QmdEosParams eos_sph = make_qmd_eos_params(EOSPreset::MDSoft, false);
        eos_sph.covariant_md = false;
        QmdEosParams eos_lc = make_qmd_eos_params(EOSPreset::MDSoft, false);
        eos_lc.lorentz_wavepackets = true;
        eos_lc.covariant_md = true;
        ReactionConfig rc_off{};
        rc_off.enable_elastic = rc_off.enable_inelastic_2to2 = rc_off.enable_resonance_2to1_and_decays = false;

        QmdEnsemble q_rest(qc, eos_lc, CrossSectionConfig{}, rc_off, g_open);
        QmdEnsemble q_bst_lc(qc, eos_lc, CrossSectionConfig{}, rc_off, g_open);
        QmdEnsemble q_bst_sph(qc, eos_sph, CrossSectionConfig{}, rc_off, g_open);
        q_rest.upload_event_lists({{p1_rest, p2_rest}});
        q_bst_lc.upload_event_lists({{p1_bst, p2_bst}});
        q_bst_sph.upload_event_lists({{p1_bst, p2_bst}});

        double ep_rest = 0.0, ep_bst_lc = 0.0, ep_bst_sph = 0.0;
        q_rest.download_all(&ep_rest);
        q_bst_lc.download_all(&ep_bst_lc);
        q_bst_sph.download_all(&ep_bst_sph);

        const double L = 1.08, inv_4L = 1.0 / (4.0 * L), norm_L = 1.0 / std::pow(4.0 * phys::PI * L, 1.5);
        const FourVector fv1{static_cast<Real>(p1_bst.E), static_cast<Real>(p1_bst.px), static_cast<Real>(p1_bst.py), static_cast<Real>(p1_bst.pz)};
        const FourVector fv2{static_cast<Real>(p2_bst.E), static_cast<Real>(p2_bst.px), static_cast<Real>(p2_bst.py), static_cast<Real>(p2_bst.pz)};
        const double rho_coll = qmd_detail::eval_qmd_pair_cm_overlap(
            static_cast<Real>(p1_bst.x - p2_bst.x), static_cast<Real>(p1_bst.y - p2_bst.y), static_cast<Real>(p1_bst.z - p2_bst.z),
            fv1, fv2, static_cast<Real>(inv_4L), static_cast<Real>(norm_L));
        const double rho_coll_rest = norm_L * std::exp(-(0.50 * 0.50 + 0.30 * 0.30 + 1.50 * 1.50) * inv_4L);
        TEST_ASSERT(std::fabs(ep_bst_lc - ep_rest) / std::fabs(ep_rest) < 1.0e-4 &&
                    std::fabs(ep_bst_sph - ep_rest) / std::fabs(ep_rest) > 0.10 &&
                    std::fabs(rho_coll / rho_coll_rest - gam_b) < 2.0e-3,
                    "Invariant pair-CM density + covariant q_T^2 MDI failed Lorentz boost invariance");
    }

    // 2. Analytical vs central finite-difference verification of Lorentz-contracted forces F = -dH/dr
    //    and canonical velocities v = +dH/dp across Skyrme + Symmetry + MDI + Pauli potential + Coulomb,
    //    followed by multi-step GPU relativistic Hamiltonian conservation.
    double max_grad_err = 0.0, rel_dH_lc = 0.0;
    {
        QmdEosParams eos_full = make_qmd_eos_params(EOSPreset::MDSoft, true);
        eos_full.lorentz_wavepackets = true;
        eos_full.pauli_potential_enabled = true;

        std::vector<HostParticle> base_p(4);
        const int sps[4] = {PROTON, PROTON, NEUTRON, NEUTRON};
        const int spn[4] = {+1, +1, +1, -1};
        const double crd[4][6] = {
            {-0.45,  0.20, -0.55,  0.28, -0.14,  0.62},
            { 0.50, -0.35,  0.40, -0.22,  0.19,  0.48},
            {-0.30, -0.40,  0.25,  0.15,  0.24, -0.52},
            { 0.35,  0.50, -0.20, -0.18, -0.25, -0.44}
        };
        for (int i = 0; i < 4; ++i) {
            base_p[i].species = sps[i]; base_p[i].spin = spn[i];
            base_p[i].mass = get_species_info(sps[i]).pole_mass_gev;
            base_p[i].x = crd[i][0]; base_p[i].y = crd[i][1]; base_p[i].z = crd[i][2];
            base_p[i].px = crd[i][3]; base_p[i].py = crd[i][4]; base_p[i].pz = crd[i][5];
            base_p[i].E = std::sqrt(base_p[i].mass * base_p[i].mass +
                                    crd[i][3] * crd[i][3] + crd[i][4] * crd[i][4] + crd[i][5] * crd[i][5]);
        }

        auto eval_host_H = [&](const std::vector<HostParticle>& st, double* f0_out, double* v0_out) {
            int cnt = 4, act[4] = {1, 1, 1, 1}, sp[4], col[4] = {};
            std::uint8_t ed[4] = {};
            std::int8_t sp_arr[4];
            Real x[4], y[4], z[4], E[4], px[4], py[4], pz[4], m[4], vx[4], vy[4], vz[4], fx[4], fy[4], fz[4], vn[4], vc[4], rt[4];
            for (int i = 0; i < 4; ++i) {
                sp[i] = st[i].species; sp_arr[i] = static_cast<std::int8_t>(st[i].spin);
                x[i] = st[i].x; y[i] = st[i].y; z[i] = st[i].z;
                px[i] = st[i].px; py[i] = st[i].py; pz[i] = st[i].pz;
                m[i] = st[i].mass;
                E[i] = std::sqrt(m[i] * m[i] + px[i] * px[i] + py[i] * py[i] + pz[i] * pz[i]);
            }
            QmdEnsembleView vw{1, 4, &cnt, act, x, y, z, E, px, py, pz, m, sp, col, ed, vx, vy, vz, fx, fy, fz, vn, vc, rt, sp_arr};
            qmd_detail::eval_event_forces_host(vw, 0, Real(1.08), eos_full, g_open);
            if (f0_out) { f0_out[0] = fx[0]; f0_out[1] = fy[0]; f0_out[2] = fz[0]; }
            if (v0_out) { v0_out[0] = vx[0]; v0_out[1] = vy[0]; v0_out[2] = vz[0]; }
            double H = 0.0;
            for (int i = 0; i < 4; ++i) H += E[i] + vn[i] + vc[i];
            return H;
        };

        double f_an[3] = {}, v_an[3] = {};
        eval_host_H(base_p, f_an, v_an);
        constexpr double eps = 1.0e-5;
        for (int a = 0; a < 3; ++a) {
            auto sp_p = base_p, sp_m = base_p;
            (&sp_p[0].x)[a] += eps; (&sp_m[0].x)[a] -= eps;
            const double f_fd = -(eval_host_H(sp_p, nullptr, nullptr) - eval_host_H(sp_m, nullptr, nullptr)) / (2.0 * eps);
            max_grad_err = std::max(max_grad_err, std::fabs(f_an[a] - f_fd));

            auto pp_p = base_p, pp_m = base_p;
            (&pp_p[0].px)[a] += eps; (&pp_m[0].px)[a] -= eps;
            const double v_fd = +(eval_host_H(pp_p, nullptr, nullptr) - eval_host_H(pp_m, nullptr, nullptr)) / (2.0 * eps);
            max_grad_err = std::max(max_grad_err, std::fabs(v_an[a] - v_fd));
        }
        TEST_ASSERT(max_grad_err < 1.0e-7,
                    "Lorentz-contracted + V_Pauli analytical canonical velocity/force deviated from finite-difference dH");

        // GPU multi-step relativistic collision (40Ca+40Ca @ 1.0 A GeV, pure Vlasov/QMD Hamiltonian flow)
        QmdConfig qc_lc{};
        qc_lc.n_events = 2; qc_lc.slot_stride = 128; qc_lc.dt_fm = 0.15; qc_lc.width_L_fm2 = 1.08;
        ReactionConfig rc_off{};
        rc_off.enable_elastic = rc_off.enable_inelastic_2to2 = rc_off.enable_resonance_2to1_and_decays = false;
        QmdEnsemble q_dyn(qc_lc, eos_full, CrossSectionConfig{}, rc_off, g_open);
        double y_cm = 0.0;
        q_dyn.init_heavy_ion(40, 20, 1000.0, 2.0, y_cm);
        double ep0 = 0.0, ep1 = 0.0;
        const GlobalObservables o0 = q_dyn.compute_observables(ep0);
        const double H0 = o0.E_tot + ep0;
        for (int s = 0; s < 50; ++s) q_dyn.step();
        const GlobalObservables o1 = q_dyn.compute_observables(ep1);
        const double H1 = o1.E_tot + ep1;
        rel_dH_lc = std::fabs(H1 - H0) / std::fabs(H0);
        const double dP_lc = std::sqrt((o1.Px_tot - o0.Px_tot) * (o1.Px_tot - o0.Px_tot) +
                                       (o1.Py_tot - o0.Py_tot) * (o1.Py_tot - o0.Py_tot) +
                                       (o1.Pz_tot - o0.Pz_tot) * (o1.Pz_tot - o0.Pz_tot));
        TEST_ASSERT(rel_dH_lc < 1.5e-4 && dP_lc < 1.0e-3,
                    "Lorentz-contracted QMD + V_Pauli midpoint integrator failed total Hamiltonian or momentum conservation");
    }

    // 3. Spin-resolved Slater-determinant Gram projector (idempotence & spin orthogonality)
    {
        int cnt = 2, act[2] = {1, 1}, sp[2] = {PROTON, PROTON}, col[2] = {};
        std::uint8_t ed[2] = {};
        std::int8_t sp_arr[2] = {+1, +1};
        Real x[2] = {0, 0}, y[2] = {0, 0}, z[2] = {0, 0}, E[2] = {1, 1}, px[2] = {0.1, 0.1}, py[2] = {0, 0}, pz[2] = {0, 0}, m[2] = {0.938, 0.938};
        QmdEnsembleView vw{1, 2, &cnt, act, x, y, z, E, px, py, pz, m, sp, col, ed,
                           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, sp_arr};
        const Real f_same = qmd_detail::eval_wigner_pauli_host_or_dev(
            vw, 0, 2, -1, -1, PROTON, 0, 0, 0, 0.1, 0, 0, 2.15, g_open, +1, false, true);
        const Real f_opp = qmd_detail::eval_wigner_pauli_host_or_dev(
            vw, 0, 2, -1, -1, PROTON, 0, 0, 0, 0.1, 0, 0, 2.15, g_open, -1, false, true);
        TEST_ASSERT(f_same > Real(0.999) && f_same <= Real(1.0) && f_opp == Real(0),
                    "Slater-determinant Gram projector failed idempotence or opposite-spin transparency");
    }

    // 4. Antisymmetrized QMD (Slater+CoMD) & pBUU-grade 6D trilinear BUU in T=5 MeV Fermi-Dirac box
    const double L_box = std::cbrt(500.0 / 0.16);
    const GridConfig g_box = make_cube_grid(10, 0.0, L_box, BoundaryMode::PeriodicBox);
    CrossSectionConfig xs40{};
    xs40.model = CrossSectionModel::ConstantIsotropic;
    xs40.sigma_const_mb = 40.0;
    xs40.angular_mode = AngularMode::Isotropic;
    ReactionConfig rxn_el{};
    rxn_el.enable_elastic = true;
    rxn_el.enable_inelastic_2to2 = rxn_el.enable_resonance_2to1_and_decays = rxn_el.enable_nuclear_clusters = false;

    double f0_as_qmd = 0.0, slater_norm_ratio = 0.0, buu_pbuu_supp = 1.0, buu_f_low = 0.0;
    {
        std::vector<std::vector<HostParticle>> evs(16);
        for (int e = 0; e < 16; ++e) evs[e] = init_fermi_dirac_nucleon_box(250, 250, g_box, 0.005, 1, 3030ULL + e);
        QmdConfig qc{};
        qc.n_events = 16; qc.slot_stride = 576; qc.width_L_fm2 = 2.15;
        qc.dt_fm = 0.50; qc.collision_substeps = 2;
        qc.pauli_blocking = true; qc.antisymmetrized = true;
        qc.in_medium_energy_conservation = false; qc.seed = 3040ULL;
        QmdEnsemble qmd(qc, make_qmd_eos_params(EOSPreset::None, false), xs40, rxn_el, g_box);
        qmd.upload_event_lists(evs);
        double ep0 = 0.0, ep1 = 0.0;
        const GlobalObservables o0 = qmd.compute_observables(ep0);
        for (int s = 0; s < 30; ++s) qmd.step(); // 15 fm/c
        const GlobalObservables o1 = qmd.compute_observables(ep1);
        TEST_ASSERT(std::fabs(o1.E_tot - o0.E_tot) / o0.E_tot < 1.0e-6,
                    "Antisymmetrized CoMD/Slater QMD violated box energy conservation");

        const auto fin = qmd.download_all();
        int n_low = 0;
        for (const auto& hp : fin) {
            const double p = std::sqrt(hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
            if (p < 0.14) ++n_low;
        }
        const double h3 = std::pow(phys::TWO_PI * phys::HBARC, 3.0);
        const double v_shell = (4.0 / 3.0) * phys::PI * std::pow(0.14, 3.0);
        f0_as_qmd = (static_cast<double>(n_low) / 16.0) * h3 / (4.0 * g_box.lx() * g_box.ly() * g_box.lz() * v_shell);
        TEST_ASSERT(f0_as_qmd > 0.70 && f0_as_qmd < 1.18,
                    "Antisymmetrized QMD failed to prevent classical f(p->0) > 1.2 collapse");

        std::vector<double> p_grid(30), f_as, f_ht;
        const double dp = 0.02;
        for (int i = 0; i < 30; ++i) p_grid[i] = (i + 0.5) * dp;
        qmd.eval_slater_momentum_distribution(p_grid, f_as, f_ht, 4);
        double n_int = 0.0;
        for (int i = 0; i < 30; ++i) {
            n_int += 4.0 * phys::PI * p_grid[i] * p_grid[i] * dp * f_as[i] * (g_box.lx() * g_box.ly() * g_box.lz()) / h3;
        }
        slater_norm_ratio = n_int / 125.0; // 125 fermions per (spin, isospin) state
        TEST_ASSERT(slater_norm_ratio > 0.96 && slater_norm_ratio < 1.04 &&
                    f_as[0] <= 1.0 && f_as[2] < f_ht[2] && f_as[14] > f_ht[14],
                    "Quantum Slater-determinant one-body momentum distribution failed trace normalization or Pauli exchange repulsion");

        // Verify Ono-Horiuchi / Feldmeier AMD deconvolved state on periodic 3-torus:
        // Hartree piles up above 1.35 at p -> 0 while antisymmetrized Bloch Slater projector sits at ~0.94 <= 1 and ~0.50 at p_F!
        std::vector<std::vector<HostParticle>> amd_evs(4);
        for (int e = 0; e < 4; ++e) amd_evs[e] = init_amd_slater_nucleon_box(250, 250, g_box, 4.30, 3150ULL + e);
        QmdConfig qc_amd = qc; qc_amd.n_events = 4; qc_amd.width_L_fm2 = 4.30;
        QmdEnsemble qmd_amd(qc_amd, make_qmd_eos_params(EOSPreset::None, false), xs40, rxn_el, g_box);
        qmd_amd.upload_event_lists(amd_evs);
        std::vector<double> f_tor_as, f_tor_ht;
        qmd_amd.eval_periodic_torus_slater_distribution(p_grid, f_tor_as, f_tor_ht, 4);
        TEST_ASSERT(f_tor_ht[0] > 1.20 && f_tor_as[0] > 0.85 && f_tor_as[0] <= 1.0 &&
                    f_tor_as[0] < f_tor_ht[0] && f_tor_as[12] > 0.30 && f_tor_as[12] < 0.62 &&
                    f_tor_as[14] > f_tor_ht[14] && f_tor_as[20] < 0.04,
                    "Periodic-torus AMD Bloch Slater projector failed Fermi-Dirac quantum step reconstruction");
    }
    {
        const int nt_pb = 120;
        const auto fd_pb = init_fermi_dirac_nucleon_box(250 * nt_pb, 250 * nt_pb, g_box, 0.005, nt_pb, 3090ULL);
        auto run_pb = [&](bool pauli_on, double& out_flow) {
            ParticleSystem ps; ps.upload(fd_pb);
            SpatialGrid sg(g_box);
            StepperConfig sc{};
            sc.dt_fm = 0.50; sc.n_test = nt_pb; sc.collision_substeps = 2;
            sc.pauli_blocking = pauli_on; sc.seed = 3095ULL;
            TransportStepper stp(sc, xs40, rxn_el);
            for (int s = 0; s < 16; ++s) stp.step(ps, sg);
            const auto hv = ps.download();
            int nl = 0;
            for (const auto& hp : hv) {
                if (hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz < 0.14 * 0.14) ++nl;
            }
            const double h3 = std::pow(phys::TWO_PI * phys::HBARC, 3.0);
            out_flow = (static_cast<double>(nl) / nt_pb) * h3 /
                       (4.0 * g_box.lx() * g_box.ly() * g_box.lz() * (4.0 / 3.0) * phys::PI * std::pow(0.14, 3.0));
            return stp.read_stats().collisions_elastic;
        };
        double dummy = 0.0;
        const auto c_on = run_pb(true, buu_f_low);
        const auto c_off = run_pb(false, dummy);
        buu_pbuu_supp = static_cast<double>(c_on) / std::max(1ULL, c_off);
        TEST_ASSERT(buu_pbuu_supp < 0.09 && buu_f_low > 0.85 && buu_f_low < 1.08,
                    "pBUU-grade 6D trilinear Pauli grid failed >91% suppression or flat T=5 MeV Fermi core");
    }

    // 4. Verify self-consistently calibrated Covariant PQMD + surface-gradient cooled Au-197 ground state (0 evaporation over 60 fm/c)
    double pqmd_evap_b = 0.0, pqmd_rms = 0.0;
    {
        for (EOSPreset ps : {EOSPreset::SkyrmeSoft, EOSPreset::SkyrmeStiff, EOSPreset::MDSoft, EOSPreset::MDStiff}) {
            const QmdEosParams pe = make_qmd_eos_params(ps, false, true, true);
            constexpr double h = 1.0e-3;
            const double e0 = qmd_cold_eos_energy_per_nucleon_gev(1.0, pe);
            const double ep = qmd_cold_eos_energy_per_nucleon_gev(1.0 + h, pe);
            const double em = qmd_cold_eos_energy_per_nucleon_gev(1.0 - h, pe);
            const double de = (ep - em) / (2.0 * h);
            const double k0 = 9.0e3 * (ep - 2.0 * e0 + em) / (h * h);
            TEST_ASSERT(std::fabs(e0 + 0.0160) < 1.0e-4 && std::fabs(de) < 1.0e-4 && std::fabs(k0 - pe.K0_mev) < 0.25,
                        "PQMD stationary 6D Wigner-Seitz EoS calibration missed E/A=-16 MeV, P=0, or K0");
        }
        const GridConfig g_au = make_cube_grid(20, -40.0, 40.0, BoundaryMode::OpenExpanding);
        QmdConfig qc_au{};
        qc_au.n_events = 3; qc_au.width_L_fm2 = 0.7225; qc_au.dt_fm = 0.50; qc_au.collision_substeps = 2;
        qc_au.pauli_blocking = true; qc_au.antisymmetrized = true; qc_au.seed = 20261222ULL;
        QmdEosParams pe_au = make_qmd_eos_params(EOSPreset::MDSoft, true, true, true);
        pe_au.lorentz_wavepackets = true;
        ReactionConfig rx_au{}; rx_au.enable_nuclear_clusters = false;
        QmdEnsemble qmd_au(qc_au, pe_au, CrossSectionConfig{}, rx_au, g_au);
        double y_au = 0.0;
        qmd_au.init_heavy_ion(197, 79, 0.05, 24.0, y_au);
        double ep0_au = 0.0, ep1_au = 0.0;
        const GlobalObservables o0_au = qmd_au.compute_observables(ep0_au);
        const double h0_au = o0_au.E_tot + ep0_au;
        for (int st = 0; st < 120; ++st) qmd_au.step();
        const GlobalObservables o1_au = qmd_au.compute_observables(ep1_au);
        const double h1_au = o1_au.E_tot + ep1_au;
        const double rel_dh_au = std::fabs(h1_au - h0_au) / std::max(1.0, std::fabs(h0_au));
        const auto p_au = qmd_au.download_all();
        int tot_evap = 0; double sum_rms = 0.0;
        for (int e = 0; e < qc_au.n_events; ++e) {
            for (int s = 0; s < 2; ++s) {
                double cx = 0.0, cy = 0.0, cz = 0.0; int nc_s = 0;
                for (const auto& hp : p_au) {
                    if (hp.event_id != e || ((s == 0) ? (hp.x <= 0.0) : (hp.x > 0.0))) continue;
                    cx += hp.x; cy += hp.y; cz += hp.z; ++nc_s;
                }
                cx /= std::max(1, nc_s); cy /= std::max(1, nc_s); cz /= std::max(1, nc_s);
                double r2s = 0.0; int nb_s = 0;
                for (const auto& hp : p_au) {
                    if (hp.event_id != e || ((s == 0) ? (hp.x <= 0.0) : (hp.x > 0.0))) continue;
                    const double dx = hp.x - cx, dy = hp.y - cy, dz = hp.z - cz;
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > 81.0) ++tot_evap;
                    else { r2s += r2; ++nb_s; }
                }
                sum_rms += std::sqrt(r2s / std::max(1, nb_s) + 3.0 * qc_au.width_L_fm2);
            }
        }
        pqmd_evap_b = static_cast<double>(tot_evap) / (2.0 * qc_au.n_events);
        pqmd_rms = sum_rms / (2.0 * qc_au.n_events);
        TEST_ASSERT(pqmd_evap_b < 0.5 && pqmd_rms > 5.05 && pqmd_rms < 5.75 && rel_dh_au < 1.0e-4,
                    "Cooled Covariant PQMD Au-197 ground state failed zero-evaporation or R_rms/dH invariants");
    }

    std::printf("[PASS] test_antisymmetrized_state_and_lorentz_wavepackets (LC grad_err=%.2e, dH/H=%.2e; PQMD Au197 evap=%.2f, R=%.2f fm; AS-QMD f0=%.3f, Tr=%.3f; pBUU supp=%.3f, f0=%.3f)\n",
                max_grad_err, rel_dH_lc, pqmd_evap_b, pqmd_rms, f0_as_qmd, slater_norm_ratio, buu_pbuu_supp, buu_f_low);
}

void test_cooper_frye_direct_integration_signed_sampling_and_5d_conservation() {
    const GridConfig g_hic = make_cube_grid(44, -30.0, 30.0, BoundaryMode::OpenExpanding);
    QmdConfig qcfg{};
    qcfg.n_events = 40;
    qcfg.dt_fm = 0.25;
    qcfg.collision_substeps = 2;
    qcfg.pauli_blocking = true;
    qcfg.antisymmetrized = true;
    qcfg.in_medium_energy_conservation = true;
    qcfg.in_medium_cross_sections = true;
    qcfg.seed = 20261215ULL;

    ReactionConfig rxn{};
    rxn.enable_nuclear_clusters = false;
    QmdEosParams qeos = make_qmd_eos_params(EOSPreset::MDSoft, true);
    qeos.lorentz_wavepackets = true;
    QmdEnsemble qmd(qcfg, qeos, CrossSectionConfig{}, rxn, g_hic);

    double y_cm = 0.0;
    qmd.init_heavy_ion(197, 79, 800.0, 5.5, y_cm);

    FreezeoutConfig fc{};
    fc.mode = ClusterMode::FreezeoutThermal;
    fc.sampling = FreezeoutSampling::GrandCanonical;
    fc.cf_mode = CooperFryeMode::DirectIntegration;
    fc.oversample_factor = 20;
    fc.n_fr_fm3 = 0.060;
    fc.min_time_fm = 13.0;
    CooperFryeHypersurface cf_int(fc, g_hic);

    FreezeoutConfig fc_sgn = fc;
    fc_sgn.cf_mode = CooperFryeMode::SignedSampling;
    CooperFryeHypersurface cf_sgn(fc_sgn, g_hic);

    FreezeoutConfig fc_pos = fc;
    fc_pos.cf_mode = CooperFryeMode::PositiveClamped;
    CooperFryeHypersurface cf_pos(fc_pos, g_hic);

    FreezeoutConfig fc_out = fc;
    fc_out.cf_mode = CooperFryeMode::DirectOutwardIntegration;
    CooperFryeHypersurface cf_out(fc_out, g_hic);

    constexpr int N_STEPS = 104;
    for (int s = 0; s <= N_STEPS; ++s) {
        const double t_now = s * qcfg.dt_fm;
        if ((s % 2 == 0 && t_now >= fc.min_time_fm) || s == N_STEPS) {
            const HcgfGridSnapshot& snap = qmd.compute_hcgf_snapshot(true, fc.n_fr_fm3);
            cf_int.push_slice(s, t_now, snap, true);
            cf_sgn.push_slice(s, t_now, snap, true);
            cf_pos.push_slice(s, t_now, snap, true);
            cf_out.push_slice(s, t_now, snap, true);
            if (s == N_STEPS) {
                cf_int.finalize_cap(s, t_now, snap);
                cf_sgn.finalize_cap(s, t_now, snap);
                cf_pos.finalize_cap(s, t_now, snap);
                cf_out.finalize_cap(s, t_now, snap);
            }
        }
        if (s < N_STEPS) qmd.step();
    }

    long long halo_i = 0, halo_s = 0, halo_p = 0, halo_o = 0;
    CooperFryeConservationReport rep_int{}, rep_sgn{}, rep_pos{}, rep_out{};
    qmd.build_cooper_frye_final_state(cf_int, halo_i, &rep_int, true);
    qmd.build_cooper_frye_final_state(cf_sgn, halo_s, &rep_sgn, false);
    qmd.build_cooper_frye_final_state(cf_pos, halo_p, &rep_pos, false);
    qmd.build_cooper_frye_final_state(cf_out, halo_o, &rep_out, true);

    // 1. Direct deterministic hypersurface integration (both signed and outward-only) matches HCGF surface B and Q fluxes to machine precision
    const double rel_b_surf = std::fabs(rep_int.cf_particlized.B - rep_int.hcgf_surface.B) / std::max(1.0, rep_int.hcgf_surface.B);
    const double rel_q_surf = std::fabs(rep_int.cf_particlized.Q - rep_int.hcgf_surface.Q) / std::max(1.0, rep_int.hcgf_surface.Q);
    const double rel_b_out  = std::fabs(rep_out.cf_particlized.B - rep_out.hcgf_surface.B) / std::max(1.0, rep_out.hcgf_surface.B);
    const double rel_q_out  = std::fabs(rep_out.cf_particlized.Q - rep_out.hcgf_surface.Q) / std::max(1.0, rep_out.hcgf_surface.Q);
    if (!(rel_b_surf < 1.0e-10 && rel_q_surf < 1.0e-10 && rel_b_out < 1.0e-10 && rel_q_out < 1.0e-10)) {
        std::fprintf(stderr, "Surf flux debug: rel_b=%.3e rel_q=%.3e out_b=%.3e out_q=%.3e\n",
                     rel_b_surf, rel_q_surf, rel_b_out, rel_q_out);
    }
    TEST_ASSERT(rel_b_surf < 1.0e-10 && rel_q_surf < 1.0e-10 &&
                rel_b_out < 1.0e-10 && rel_q_out < 1.0e-10 && rep_out.neg_flux_baryon_frac == 0.0,
                "Direct Cooper-Frye hypersurface integration failed exact B or Q flux matching on Sigma");

    // 2. Negative p^mu dSigma_mu < 0 contributions are non-zero and eliminate positive-only (p.dSigma)_+ overproduction
    TEST_ASSERT(rep_int.neg_flux_baryon_frac > 1.0e-3 && rep_sgn.neg_flux_baryon_frac > 1.0e-3 &&
                rep_pos.cf_particlized.B > rep_int.cf_particlized.B,
                "Expected negative Cooper-Frye flux contributions to cancel positive-clamped overproduction");
    TEST_ASSERT(std::fabs(rep_sgn.cf_particlized.B - rep_int.cf_particlized.B) / std::max(1.0, rep_int.cf_particlized.B) < 0.03 &&
                std::fabs(rep_sgn.cf_particlized.Q - rep_int.cf_particlized.Q) / std::max(1.0, rep_int.cf_particlized.Q) < 0.035,
                "Signed Cooper-Frye sampling deviated from direct hypersurface integration in B or Q");

    // 3. Global 5-invariant conservation check (B, Q, E, Px, Py, Pz) from t = 0 initial QMD to asymptotic final state
    const double rel_B = std::fabs(rep_int.total_asymptotic.B - rep_int.qmd_initial.B) / rep_int.qmd_initial.B;
    const double rel_Q = std::fabs(rep_int.total_asymptotic.Q - rep_int.qmd_initial.Q) / rep_int.qmd_initial.Q;
    const double rel_E = std::fabs(rep_int.total_asymptotic.E_gev - rep_int.qmd_initial.E_gev) / rep_int.qmd_initial.E_gev;
    const double abs_P = std::sqrt(rep_int.total_asymptotic.Px_gev * rep_int.total_asymptotic.Px_gev +
                                   rep_int.total_asymptotic.Py_gev * rep_int.total_asymptotic.Py_gev +
                                   rep_int.total_asymptotic.Pz_gev * rep_int.total_asymptotic.Pz_gev);
    const double rel_P = abs_P / std::max(1.0, rep_int.qmd_initial.E_gev);
    if (!(rel_B < 0.025 && rel_Q < 0.025 && rel_E < 0.045 && rel_P < 0.030)) {
        std::fprintf(stderr, "5D Conserv debug: rel_B=%.4f rel_Q=%.4f rel_E=%.4f rel_P=%.4f (|P|=%.3f GeV/c)\n",
                     rel_B, rel_Q, rel_E, rel_P, abs_P);
    }
    TEST_ASSERT(rel_B < 0.025 && rel_Q < 0.025 && rel_E < 0.045 && rel_P < 0.030,
                "End-to-end QMD -> HCGF -> 4D Cooper-Frye 5-invariant (B, Q, E, P) conservation exceeded tolerance");

    std::printf("[PASS] test_cooper_frye_direct_integration_and_5d_conservation (surf dB=%.2e dQ=%.2e; B=%.2f/%.0f, Q=%.2f/%.0f, E=%.2f/%.2f GeV, |P|/E0=%.2e, neg=%.2f%%)\n",
                rel_b_surf, rel_q_surf, rep_int.total_asymptotic.B, rep_int.qmd_initial.B,
                rep_int.total_asymptotic.Q, rep_int.qmd_initial.Q,
                rep_int.total_asymptotic.E_gev, rep_int.qmd_initial.E_gev,
                rel_P, 100.0 * rep_int.neg_flux_baryon_frac);
}

void test_md_stress_energy_tensor_and_eckart_boost() {
    constexpr int M_EV = 12, N_B = 160;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * 0.160);
    PhiloxRng rng(20261211ULL, 77ULL, 0ULL);

    auto make_box = [&](double y_boost) {
        const double gam = std::cosh(y_boost), bet = std::tanh(y_boost);
        GridConfig g = make_cube_grid(4, 0.0, 10.0, BoundaryMode::PeriodicBox);
        g.zmax = 10.0 / gam;
        std::vector<std::vector<HostParticle>> evs(M_EV);
        PhiloxRng rloc = rng;
        for (int e = 0; e < M_EV; ++e) {
            evs[e].reserve(N_B);
            for (int i = 0; i < N_B; ++i) {
                HostParticle hp{};
                hp.event_id = e;
                hp.species = (i < N_B / 2) ? PROTON : NEUTRON;
                hp.mass = get_species_info(hp.species).pole_mass_gev;
                hp.spin = (i % 2 == 0) ? +1 : -1;
                hp.x = 10.0 * rloc.uniform();
                hp.y = 10.0 * rloc.uniform();
                hp.z = (10.0 * rloc.uniform()) / gam;
                double pm = 0.0, cth = 0.0, sth = 0.0, phi = 0.0, pz0 = 0.0, px0 = 0.0, py0 = 0.0, E0 = 0.0;
                for (;;) {
                    pm = pF * std::cbrt(rloc.uniform());
                    cth = 1.0 - 2.0 * rloc.uniform();
                    sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                    phi = phys::TWO_PI * rloc.uniform();
                    pz0 = pm * cth;
                    px0 = pm * sth * std::cos(phi) + 0.25 * pz0;
                    py0 = pm * sth * std::sin(phi);
                    E0 = std::sqrt(hp.mass * hp.mass + px0 * px0 + py0 * py0 + pz0 * pz0);
                    if (std::fabs(bet) < 1.0e-12 || rloc.uniform() * (1.0 + std::fabs(bet)) <= (1.0 + bet * pz0 / E0)) break;
                }
                hp.px = px0; hp.py = py0;
                hp.pz = gam * (pz0 + bet * E0);
                hp.E  = gam * (E0 + bet * pz0);
                evs[e].push_back(hp);
            }
        }
        return std::make_pair(g, evs);
    };

    QmdConfig qcfg{}; qcfg.n_events = M_EV; qcfg.width_L_fm2 = 0.7225; qcfg.cg_smooth_passes = 0;
    ReactionConfig rxn{}; rxn.enable_elastic = rxn.enable_inelastic_2to2 = rxn.enable_resonance_2to1_and_decays = false;
    QmdEosParams eos_md = make_qmd_eos_params(EOSPreset::MDSoft, false);
    eos_md.lorentz_wavepackets = true;
    QmdEosParams eos_free = make_qmd_eos_params(EOSPreset::None, false);

    auto [g0, ev0] = make_box(0.0);
    auto [gb, evb] = make_box(0.80);
    QmdEnsemble q_free(qcfg, eos_free, CrossSectionConfig{}, rxn, g0);  q_free.upload_event_lists(ev0);
    QmdEnsemble q_freeb(qcfg, eos_free, CrossSectionConfig{}, rxn, gb); q_freeb.upload_event_lists(evb);
    QmdEnsemble q_md0(qcfg, eos_md, CrossSectionConfig{}, rxn, g0);     q_md0.upload_event_lists(ev0);
    QmdEnsemble q_mdb(qcfg, eos_md, CrossSectionConfig{}, rxn, gb);     q_mdb.upload_event_lists(evb);

    auto avg_snap = [](const HcgfGridSnapshot& s, int nc) {
        double nb = 0.0, eps = 0.0, pe = 0.0, pqp = 0.0, pxz = 0.0;
        for (int c = 0; c < nc; ++c) {
            nb  += s.fields[20][c]; eps += s.fields[18][c]; pe += s.fields[19][c];
            pqp += (s.pkin_eckart[0][c] + s.pkin_eckart[3][c] + s.pkin_eckart[5][c]) / 3.0;
            pxz += s.pkin_eckart[2][c];
        }
        return std::array<double, 5>{nb / nc, eps / nc, pe / nc, pqp / nc, pxz / nc};
    };
    const auto a_free  = avg_snap(q_free.compute_hcgf_snapshot(true),  g0.num_cells());
    const auto a_freeb = avg_snap(q_freeb.compute_hcgf_snapshot(true), gb.num_cells());
    const auto a_md0   = avg_snap(q_md0.compute_hcgf_snapshot(true),   g0.num_cells());
    const auto a_mdb   = avg_snap(q_mdb.compute_hcgf_snapshot(true),   gb.num_cells());

    const double e_fr0_mev = ((a_free[1]  / a_free[0])  - phys::MASS_NUCLEON_AVG) * 1.0e3;
    const double e_frb_mev = ((a_freeb[1] / a_freeb[0]) - phys::MASS_NUCLEON_AVG) * 1.0e3;
    const double e_md0_mev = ((a_md0[1]   / a_md0[0])   - phys::MASS_NUCLEON_AVG) * 1.0e3;
    const double e_mdb_mev = ((a_mdb[1]   / a_mdb[0])   - phys::MASS_NUCLEON_AVG) * 1.0e3;
    TEST_ASSERT(std::fabs(e_frb_mev - e_fr0_mev) < 1.0 && std::fabs(a_freeb[4] - a_free[4]) / a_free[4] < 0.08,
                "4x4 Eckart boost violated exact Lorentz invariance of relativistic kinetic T'00 or PxPz");
    TEST_ASSERT(a_md0[3] > 1.25 * a_free[3] && a_md0[4] > 1.25 * a_free[4],
                "Effective-mass group velocity failed to enhance both diagonal P_qp and off-diagonal PxPz");
    TEST_ASSERT(std::fabs(a_md0[2]) < 0.30 * a_md0[3],
                "Virial interaction pressure P_int failed to cancel quasiparticle pressure near cold saturation");
    TEST_ASSERT(std::fabs(e_mdb_mev - e_md0_mev) < 4.0 && a_mdb[4] > 1.25 * a_freeb[4],
                "4x4 Eckart boost of covariant MD T^munu failed rest-frame Hamiltonian or boosted PxPz covariance");
    std::printf("[PASS] test_md_stress_energy_tensor_and_eckart_boost (P_qp/P_free=%.3f, PxPz_md/free=%.3f, P_E=%.4f vs P_qp=%.4f GeV/fm^3, e*_0=%.2f vs e*_boost=%.2f MeV)\n",
                a_md0[3] / a_free[3], a_md0[4] / a_free[4], a_md0[2], a_md0[3], e_md0_mev, e_mdb_mev);
}

void test_screening_quasi_pion_mupi_subcell_deconv_and_isovector_md_eos() {
    // 1. (#2) Danielewicz geometric NN cross-section screening & Fermi-degeneracy shear filter
    CrossSectionConfig xsc{};
    xsc.density_screen_nu = 1.15;
    const Real mp = static_cast<Real>(phys::MASS_PROTON), mn = static_cast<Real>(phys::MASS_NEUTRON);
    const FourVector p_lo1{std::sqrt(mp * mp + Real(0.08 * 0.08)), Real(0), Real(0), Real(0.08)};
    const FourVector p_lo2{std::sqrt(mn * mn + Real(0.08 * 0.08)), Real(0), Real(0), Real(-0.08)};
    const PairKinematics kin_lo = compute_pair_kinematics(p_lo1, mp, p_lo2, mn);
    const Real sig_vac_lo = elastic_cross_section_fm2(PROTON, NEUTRON, kin_lo, xsc, Real(0));
    const Real sig_med_lo = elastic_cross_section_fm2(PROTON, NEUTRON, kin_lo, xsc, Real(0.16));
    const FourVector p_hi1{std::sqrt(mp * mp + Real(0.75 * 0.75)), Real(0), Real(0), Real(0.75)};
    const FourVector p_hi2{std::sqrt(mn * mn + Real(0.75 * 0.75)), Real(0), Real(0), Real(-0.75)};
    const PairKinematics kin_hi = compute_pair_kinematics(p_hi1, mp, p_hi2, mn);
    const Real sig_vac_hi = elastic_cross_section_fm2(PROTON, NEUTRON, kin_hi, xsc, Real(0));
    const Real sig_med_hi = elastic_cross_section_fm2(PROTON, NEUTRON, kin_hi, xsc, Real(0.16));
    TEST_ASSERT(sig_vac_lo > Real(15.0) && sig_med_lo < Real(4.0) && (sig_med_hi / sig_vac_hi) > Real(0.70),
                "Geometric density screening failed low-energy S-wave cap or high-energy asymptotic transparency");


    // 2. (#3) Non-equilibrium quasi-pion Bose-Einstein (mu_pi, mu_Q,pi) inversion & 4D Cooper-Frye Noether charge closure
    double mu_pi = 0.0, mu_qpi = 0.0, n_pim = 0.0, n_pi0 = 0.0, n_pip = 0.0;
    fo_detail::solve_pion_chemical_potentials(0.022, 0.015, -0.004, true, mu_pi, mu_qpi, n_pim, n_pi0, n_pip);
    const double n_pi_sum = n_pim + n_pi0 + n_pip;
    const double q_pi_sum = n_pip - n_pim;
    TEST_ASSERT(mu_pi > 0.05 && mu_qpi < -0.005 &&
                std::fabs(n_pi_sum - 0.015) < 1.0e-5 && std::fabs(q_pi_sum - (-0.004)) < 1.0e-5,
                "Quantum Bose-Einstein quasi-pion chemical potential solver failed (n_qpi, n_Q,qpi) inversion");

    {
        const GridConfig g_cf = make_cube_grid(16, -12.0, 12.0, BoundaryMode::OpenExpanding);
        QmdConfig qc_pi{}; qc_pi.n_events = 8; qc_pi.width_L_fm2 = 0.7225;
        ReactionConfig rx_pi{}; rx_pi.enable_elastic = rx_pi.enable_inelastic_2to2 = rx_pi.enable_resonance_2to1_and_decays = false;
        const QmdEosParams eos_pi = make_qmd_eos_params(EOSPreset::MDSoft, false);
        std::vector<std::vector<HostParticle>> ev_pi(qc_pi.n_events);
        PhiloxRng rpi(918273ULL, 0ULL, 1ULL);
        for (int e = 0; e < qc_pi.n_events; ++e) {
            for (int i = 0; i < 64; ++i) {
                HostParticle hp{};
                hp.event_id = e;
                // Mix of protons, neutrons, Delta^-, Delta^++, pi^-, pi^+ with net Q = 22 per event, B = 60 per event
                if (i < 22)      hp.species = PROTON;
                else if (i < 50) hp.species = NEUTRON;
                else if (i < 56) hp.species = DELTA_MINUS;
                else if (i < 60) hp.species = DELTA_PLUSPLUS;
                else if (i < 62) hp.species = PION_MINUS;
                else             hp.species = PION_PLUS;
                hp.mass = get_species_info(hp.species).pole_mass_gev;
                const bool in_core = (i % 8 != 0);  // Both dense core and exterior halo carry Deltas & pions
                const double rad = in_core ? 2.2 : 8.5;
                hp.x = rad * (-1.0 + 2.0 * rpi.uniform());
                hp.y = rad * (-1.0 + 2.0 * rpi.uniform());
                hp.z = rad * (-1.0 + 2.0 * rpi.uniform());
                hp.px = 0.14 * (-1.0 + 2.0 * rpi.uniform());
                hp.py = 0.14 * (-1.0 + 2.0 * rpi.uniform());
                hp.pz = 0.14 * (-1.0 + 2.0 * rpi.uniform());
                hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
                ev_pi[e].push_back(hp);
            }
        }
        QmdEnsemble q_pi(qc_pi, eos_pi, CrossSectionConfig{}, rx_pi, g_cf);
        q_pi.upload_event_lists(ev_pi);

        FreezeoutConfig f_pi{};
        f_pi.mode = ClusterMode::FreezeoutThermal;
        f_pi.cf_mode = CooperFryeMode::DirectOutwardIntegration;
        f_pi.freezeout_pions_mu_pi = true;
        f_pi.n_fr_fm3 = 0.04;
        CooperFryeHypersurface surf_pi(f_pi, g_cf);
        const auto& s_pi = q_pi.compute_hcgf_snapshot(true, f_pi.n_fr_fm3);
        surf_pi.push_slice(0, 0.0, s_pi, true);
        surf_pi.finalize_cap(0, 0.0, s_pi);

        long long hb = 0;
        CooperFryeConservationReport rep_pi{};
        const auto fin_pi = q_pi.build_cooper_frye_final_state(surf_pi, hb, &rep_pi, true);
        TEST_ASSERT(surf_pi.emits_quasi_pions() && surf_pi.total_quasi_pion_flux() > 5.0,
                    "Expected positive quasi-pion flux on 4D Cooper-Frye cap");
        TEST_ASSERT(std::fabs(rep_pi.total_asymptotic.B - rep_pi.qmd_initial.B) < 1.0e-3 &&
                    std::fabs(rep_pi.total_asymptotic.Q - rep_pi.qmd_initial.Q) < 1.0e-2,
                    "Quasi-pion + baryon HCGF Noether charge conservation failed to close Q_asymptotic == Q_initial");
        (void)fin_pi;
    }

    // 3. (#4) Sub-cell CIC Hubble velocity-gradient thermal & shear deconvolution
    {
        const GridConfig gd = make_cube_grid(12, -9.0, 9.0, BoundaryMode::OpenExpanding);
        const int nc = gd.num_cells();
        std::vector<float> nb_u(nc, 0.12f), vx_u(nc, 0.35f), vy_u(nc, -0.20f), vz_u(nc, 0.45f);
        float pk_u[6] = {0.010f, 0.0f, 0.0f, 0.010f, 0.0f, 0.010f};
        float eps_u = 0.120f, P_u = 0.010f;
        const int c_mid = 6 + 12 * (6 + 12 * 6);
        hcgf_detail::eval_subcell_grad_deconv_cell(c_mid, gd, nb_u.data(), vx_u.data(), vy_u.data(), vz_u.data(), pk_u, eps_u, P_u);
        TEST_ASSERT(std::fabs(eps_u - 0.120f) < 1.0e-7f && std::fabs(pk_u[0] - 0.010f) < 1.0e-7f,
                    "Sub-cell deconvolution modified uniform boosted fluid without velocity gradients");

        std::vector<float> vx_h(nc, 0.0f), vy_h(nc, 0.0f), vz_h(nc, 0.0f);
        for (int iz = 0; iz < 12; ++iz) {
            for (int iy = 0; iy < 12; ++iy) {
                for (int ix = 0; ix < 12; ++ix) {
                    const int c = ix + 12 * (iy + 12 * iz);
                    vx_h[c] = static_cast<float>(0.075 * (gd.xmin + (ix + 0.5) * gd.dx()));
                    vy_h[c] = static_cast<float>(0.075 * (gd.ymin + (iy + 0.5) * gd.dy()));
                    vz_h[c] = static_cast<float>(0.075 * (gd.zmin + (iz + 0.5) * gd.dz()));
                }
            }
        }
        float pk_h[6] = {0.012f, 0.0f, 0.0f, 0.012f, 0.0f, 0.012f};
        float eps_h = 0.120f, P_h = 0.012f;
        hcgf_detail::eval_subcell_grad_deconv_cell(c_mid, gd, nb_u.data(), vx_h.data(), vy_h.data(), vz_h.data(), pk_h, eps_h, P_h);
        const double de_per_b_mev = ((0.120 - eps_h) / 0.12) * 1.0e3;
        TEST_ASSERT(de_per_b_mev > 1.2 && pk_h[0] < 0.012f && pk_h[0] > 0.005f,
                    "Sub-cell deconvolution failed to subtract artificial CIC Hubble velocity-gradient heat");
    }

    // 4. (#5) Density-power symmetry energy gamma_sym & isovector Lane MDI (m_n* != m_p*) exact forces, Jacobians & GPU dH/H
    double max_f_err = 0.0, max_v_err = 0.0, rel_dh_iso = 0.0, djac_split = 0.0;
    {
        QmdEosParams eos_soft_sym = make_qmd_eos_params(EOSPreset::MDSoft, false);
        configure_qmd_symmetry_eos(eos_soft_sym, 0.55, -0.028, 0.032);  // m_n* < m_p*, E_sym(rho_0) = 32 MeV
        QmdEosParams eos_stiff_sym = make_qmd_eos_params(EOSPreset::MDSoft, false);
        configure_qmd_symmetry_eos(eos_stiff_sym, 1.45, +0.028, 0.032); // m_n* > m_p*, E_sym(rho_0) = 32 MeV

        TEST_ASSERT(std::fabs(qmd_symmetry_energy_gev(1.0, eos_soft_sym) - 0.032) < 2.0e-4 &&
                    std::fabs(qmd_symmetry_energy_gev(1.0, eos_stiff_sym) - 0.032) < 2.0e-4 &&
                    qmd_symmetry_energy_gev(2.0, eos_stiff_sym) > qmd_symmetry_energy_gev(2.0, eos_soft_sym) + 0.009,
                    "configure_qmd_symmetry_eos failed E_sym(rho_0)=32 MeV anchor or supra-saturation slope ordering");

        // Neutron-rich wavepacket cluster: check m_n* < m_p* vs m_n* > m_p* collision Jacobian splitting & finite difference
        constexpr int NQ = 22;
        const GridConfig gq = make_cube_grid(8, -10.0, 10.0, BoundaryMode::OpenExpanding);
        std::vector<HostParticle> ev1(NQ);
        PhiloxRng pr(77123ULL, 0ULL, 1ULL);
        double px_s = 0.0, py_s = 0.0, pz_s = 0.0;
        for (int k = 0; k < NQ; ++k) {
            HostParticle& hp = ev1[k];
            hp.event_id = 0;
            hp.species = (k < 5) ? PROTON : NEUTRON; // strongly neutron-rich (17n, 5p -> delta = +0.545)
            hp.mass = get_species_info(hp.species).pole_mass_gev;
            hp.spin = (k & 1) ? -1 : +1;
            hp.x = -1.4 + 2.8 * pr.uniform();
            hp.y = -1.4 + 2.8 * pr.uniform();
            hp.z = -1.4 + 2.8 * pr.uniform();
            hp.px = -0.18 + 0.36 * pr.uniform();
            hp.py = -0.18 + 0.36 * pr.uniform();
            hp.pz = -0.18 + 0.36 * pr.uniform();
            px_s += hp.px; py_s += hp.py; pz_s += hp.pz;
        }
        for (auto& hp : ev1) {
            hp.px -= px_s / NQ; hp.py -= py_s / NQ; hp.pz -= pz_s / NQ;
            hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        }

        // Verify exact analytical Jacobian vs finite difference and nn vs pp effective-mass splitting
        std::vector<int> q_cnt = {NQ}, q_act(NQ, 1), q_sp(NQ), q_col(NQ, 0);
        std::vector<std::uint8_t> q_ed(NQ, 0);
        std::vector<std::int8_t> q_spn(NQ, 1);
        std::vector<Real> qx(NQ), qy(NQ), qz(NQ), qE(NQ), qpx(NQ), qpy(NQ), qpz(NQ), qm(NQ);
        std::vector<Real> qvx(NQ), qvy(NQ), qvz(NQ), qfx(NQ), qfy(NQ), qfz(NQ), qvn(NQ), qvc(NQ), qrt(NQ);
        for (int k = 0; k < NQ; ++k) {
            qx[k] = static_cast<Real>(ev1[k].x); qy[k] = static_cast<Real>(ev1[k].y); qz[k] = static_cast<Real>(ev1[k].z);
            qpx[k] = static_cast<Real>(ev1[k].px); qpy[k] = static_cast<Real>(ev1[k].py); qpz[k] = static_cast<Real>(ev1[k].pz);
            qE[k] = static_cast<Real>(ev1[k].E); qm[k] = static_cast<Real>(ev1[k].mass);
            q_sp[k] = ev1[k].species; q_spn[k] = static_cast<std::int8_t>(ev1[k].spin);
        }
        QmdEnsembleView qv{
            1, NQ, q_cnt.data(), q_act.data(), qx.data(), qy.data(), qz.data(),
            qE.data(), qpx.data(), qpy.data(), qpz.data(), qm.data(), q_sp.data(), q_col.data(), q_ed.data(),
            qvx.data(), qvy.data(), qvz.data(), qfx.data(), qfy.data(), qfz.data(),
            qvn.data(), qvc.data(), qrt.data(), q_spn.data()
        };
        const Real L_t = Real(0.85);
        qmd_detail::eval_event_forces_host(qv, 0, L_t, eos_soft_sym, gq);

        FourVector pa{}, pb{}, pap{}, pbp{}, pam{}, pbm{};
        Real q_nn_neg = 0, j_nn_neg = 0, q_pp_neg = 0, j_pp_neg = 0;
        Real q_nn_pos = 0, j_nn_pos = 0, q_pp_pos = 0, j_pp_pos = 0;
        const Real om_t = Real(2.08);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, NEUTRON, mn, Real(0.1), Real(0.0), Real(0.0),
                                            NEUTRON, mn, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t, L_t, eos_soft_sym, gq, pa, pb, &q_nn_neg, &j_nn_neg);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, PROTON, mp, Real(0.1), Real(0.0), Real(0.0),
                                            PROTON, mp, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t, L_t, eos_soft_sym, gq, pa, pb, &q_pp_neg, &j_pp_neg);

        qmd_detail::eval_event_forces_host(qv, 0, L_t, eos_stiff_sym, gq);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, NEUTRON, mn, Real(0.1), Real(0.0), Real(0.0),
                                            NEUTRON, mn, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t, L_t, eos_stiff_sym, gq, pa, pb, &q_nn_pos, &j_nn_pos);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, PROTON, mp, Real(0.1), Real(0.0), Real(0.0),
                                            PROTON, mp, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t, L_t, eos_stiff_sym, gq, pa, pb, &q_pp_pos, &j_pp_pos);
        djac_split = static_cast<double>(j_pp_neg - j_nn_neg);
        TEST_ASSERT(j_nn_neg < j_pp_neg && j_nn_pos > j_pp_pos,
                    "Isovector MDI failed to split neutron vs proton effective-mass Jacobians in opposite directions");

        const Real eps_j = (sizeof(Real) == 4) ? Real(2.0e-4) : Real(1.0e-5);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, NEUTRON, mn, Real(0.1), Real(0.0), Real(0.0),
                                            NEUTRON, mn, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t + eps_j, L_t, eos_stiff_sym, gq, pap, pbp);
        qmd_detail::solve_qmd_2body_momenta(qv, 0, NQ, 0, 5, NEUTRON, mn, Real(0.1), Real(0.0), Real(0.0),
                                            NEUTRON, mn, Real(-0.1), Real(0.0), Real(0.0),
                                            Real(0.35), Real(0.0), Real(0.25), Real(0.6), Real(0.0), Real(0.8),
                                            Real(0.38), om_t - eps_j, L_t, eos_stiff_sym, gq, pam, pbm);
        const double om_p = pap.t + pbp.t + qmd_detail::eval_pair_env_potential_gev(
            qv, 0, NQ, 0, 5, NEUTRON, Real(0.1), Real(0.0), Real(0.0), pap.x, pap.y, pap.z,
            NEUTRON, Real(-0.1), Real(0.0), Real(0.0), pbp.x, pbp.y, pbp.z, L_t, eos_stiff_sym, gq);
        const double om_m = pam.t + pbm.t + qmd_detail::eval_pair_env_potential_gev(
            qv, 0, NQ, 0, 5, NEUTRON, Real(0.1), Real(0.0), Real(0.0), pam.x, pam.y, pam.z,
            NEUTRON, Real(-0.1), Real(0.0), Real(0.0), pbm.x, pbm.y, pbm.z, L_t, eos_stiff_sym, gq);
        const double j_fd = ((pap.t + pbp.t) - (pam.t + pbm.t)) / (om_p - om_m);
        TEST_ASSERT(std::fabs(static_cast<double>(j_nn_pos) - j_fd) < ((sizeof(Real) == 4) ? 5.0e-4 : 1.0e-9),
                    "Isovector MDI analytical Jacobian disagrees with finite difference");

        // Exact analytical vs finite-difference canonical force -dH/dr_i and velocity dH/dp_i with Lorentz wavepackets + gamma_sym != 1 + C_md,iso != 0
        QmdEosParams eos_full = eos_soft_sym;
        eos_full.lorentz_wavepackets = true;
        eos_full.coulomb_enabled = true;
        eos_full.g_sur_gev_fm2 = 0.018;
        auto eval_H_host = [&]() -> double {
            qmd_detail::eval_event_forces_host(qv, 0, L_t, eos_full, gq);
            double H = 0.0;
            for (int k = 0; k < NQ; ++k) H += static_cast<double>((qE[k] - qm[k]) + qvn[k] + qvc[k]);
            return H;
        };
        (void)eval_H_host();
        const std::vector<Real> fx_a = qfx, fy_a = qfy, fz_a = qfz, vx_a = qvx, vy_a = qvy, vz_a = qvz;
        if constexpr (sizeof(Real) == 8) {
            const Real h = Real(5.0e-6);
            for (int i : {0, 4, 9, 17}) {
                const Real x0 = qx[i];
                qx[i] = x0 + h; const double Hp = eval_H_host();
                qx[i] = x0 - h; const double Hm = eval_H_host();
                qx[i] = x0;
                max_f_err = std::max(max_f_err, std::fabs(static_cast<double>(fx_a[i]) - (-(Hp - Hm) / (2.0 * h))));

                const Real p0 = qpz[i], e0 = qE[i];
                qpz[i] = p0 + h; qE[i] = std::sqrt(qm[i] * qm[i] + qpx[i] * qpx[i] + qpy[i] * qpy[i] + qpz[i] * qpz[i]);
                const double Hvp = eval_H_host();
                qpz[i] = p0 - h; qE[i] = std::sqrt(qm[i] * qm[i] + qpx[i] * qpx[i] + qpy[i] * qpy[i] + qpz[i] * qpz[i]);
                const double Hvm = eval_H_host();
                qpz[i] = p0; qE[i] = e0;
                max_v_err = std::max(max_v_err, std::fabs(static_cast<double>(vz_a[i]) - ((Hvp - Hvm) / (2.0 * h))));
            }
            TEST_ASSERT(max_f_err < 1.0e-9 && max_v_err < 1.0e-9,
                        "Analytical forces or velocities for gamma_sym != 1 + C_md,iso != 0 disagree with finite difference");
        }

        // GPU ensemble Hamiltonian conservation over 80 steps with gamma_sym=0.55 + C_md,iso=-28 MeV + Lorentz + Coulomb + surface
        QmdConfig q_gpu_cfg{}; q_gpu_cfg.n_events = 4; q_gpu_cfg.width_L_fm2 = 0.85; q_gpu_cfg.dt_fm = 0.20;
        ReactionConfig rx_off{}; rx_off.enable_elastic = rx_off.enable_inelastic_2to2 = rx_off.enable_resonance_2to1_and_decays = false;
        std::vector<std::vector<HostParticle>> evs4(4, ev1);
        for (int e = 0; e < 4; ++e) for (auto& hp : evs4[e]) hp.event_id = e;
        QmdEnsemble q_gpu(q_gpu_cfg, eos_full, CrossSectionConfig{}, rx_off, gq);
        q_gpu.upload_event_lists(evs4);
        double ep0 = 0.0, ep1 = 0.0;
        const GlobalObservables ob0 = q_gpu.compute_observables(ep0);
        for (int s = 0; s < 80; ++s) q_gpu.step();
        const GlobalObservables ob1 = q_gpu.compute_observables(ep1);
        rel_dh_iso = std::fabs((ob1.E_tot + ep1) - (ob0.E_tot + ep0)) / std::fabs(ob0.E_tot + ep0);
        TEST_ASSERT(rel_dh_iso < 5.0e-5 && dp_norm(ob1, ob0) < 1.0e-5,
                    "GPU Hamiltonian conservation failed for density-power symmetry + isovector MDI");
    }
    std::printf("[PASS] test_screening_quasi_pion_mupi_subcell_deconv_and_isovector_md_eos (mu_pi=%.1f MeV, dJac_np=%.3f, |dF|=%.2e, |dV|=%.2e, GPU |dH|/H=%.2e)\n",
                mu_pi * 1.0e3, djac_split, max_f_err, max_v_err, rel_dh_iso);
}

void test_huber_aichelin_double_delta_channels_and_detailed_balance() {
    const SpectralNormTable norms = compute_spectral_norm_table();
    const double mp = get_species_info(PROTON).pole_mass_gev;

    // 1. Verify desingularized I_{DeltaDelta}(sqrt_s) LUT vs direct 2D quadrature & joint (m3, m4) spectral sampler
    double max_lut_rel_err = 0.0;
    for (double sqs : {2.18, 2.28, 2.464, 2.75, 3.40}) {
        const double lut_val = static_cast<double>(
            double_delta_phase_space_integral(DELTA_ZERO, DELTA_PLUSPLUS, static_cast<Real>(sqs), norms));
        const double quad_val = double_phase_space_spectral_integral_quad<double>(DELTA_ZERO, DELTA_PLUSPLUS, sqs, norms);
        const double rel = std::fabs(lut_val - quad_val) / std::max(1.0e-18, quad_val);
        max_lut_rel_err = std::max(max_lut_rel_err, rel);
    }
    TEST_ASSERT(max_lut_rel_err < 6.0e-3, "Double-Delta spectral phase-space LUT deviated from 2D Gauss-Legendre quadrature");

    PhiloxRng srng(202695ULL, 11ULL, 7ULL);
    double max_mean_mass_err = 0.0;
    for (double sqs : {2.30, 2.72}) {
        constexpr int NSAMP = 16000;
        double sum_m = 0.0;
        for (int k = 0; k < NSAMP; ++k) {
            Real m3 = Real(0), m4 = Real(0);
            const bool ok = sample_double_breit_wigner_2to2_masses(
                DELTA_ZERO, DELTA_PLUSPLUS, static_cast<Real>(sqs), norms, srng, m3, m4);
            TEST_ASSERT(ok && m3 > resonance_min_mass(DELTA_ZERO) && m4 > resonance_min_mass(DELTA_PLUSPLUS) &&
                        (m3 + m4) < static_cast<Real>(sqs),
                        "sample_double_breit_wigner_2to2_masses produced invalid off-shell mass pair");
            sum_m += 0.5 * static_cast<double>(m3 + m4);
        }
        const double mc_mean = sum_m / NSAMP;
        // Exact <m3> from 1D marginal quadrature int m3 * A_3(m3) * I_4(sqs, m3) dm3 / I_34(sqs)
        const double m3_min = resonance_min_mass(DELTA_ZERO);
        const double up3 = std::min<double>(resonance_max_mass(DELTA_ZERO), sqs - resonance_min_mass(DELTA_PLUSPLUS));
        constexpr int NQ = 320;
        const double h = (up3 - m3_min) / NQ;
        double num = 0.0, den = 0.0;
        for (int j = 0; j < NQ; ++j) {
            const double m = m3_min + (j + 0.5) * h;
            const double w = static_cast<double>(spectral_function(DELTA_ZERO, static_cast<Real>(m), norms)) *
                             phase_space_spectral_integral_quad<double>(DELTA_PLUSPLUS, sqs, m, norms);
            num += m * w;
            den += w;
        }
        const double exact_mean = num / std::max(1.0e-30, den);
        max_mean_mass_err = std::max(max_mean_mass_err, std::fabs(mc_mean - exact_mean));
    }
    TEST_ASSERT(max_mean_mass_err < 0.0035,
                "Joint double-Breit-Wigner (m3, m4) sampler mean mass disagreed with exact double-spectral expectation");

    // 2. Verify Huber-Aichelin NN->DeltaDelta & NDelta->DeltaDelta cross sections, SU(2) CG ratios, and TmepOno2019 isolation
    auto ch_mth = [](int ch_id) -> Real {
        const BinaryInelasticChannel c = get_inelastic_2to2_channel(ch_id);
        return resonance_min_mass(c.c) + resonance_min_mass(c.d);
    };
    const Real x_ref = Real(0.75);
    const double sig_pp_d0dpp = huber_aichelin_nn_deltadelta_mb(62, ch_mth(62) + x_ref);
    const double sig_pp_dpdp  = huber_aichelin_nn_deltadelta_mb(63, ch_mth(63) + x_ref);
    const double sig_pn_dmdpp = huber_aichelin_nn_deltadelta_mb(64, ch_mth(64) + x_ref);
    const double sig_pn_d0dp  = huber_aichelin_nn_deltadelta_mb(65, ch_mth(65) + x_ref);
    const double sig_pp_tot   = sig_pp_d0dpp + sig_pp_dpdp;
    TEST_ASSERT(sig_pp_tot > 4.5 && sig_pp_tot < 8.0, "Huber-Aichelin pp -> DeltaDelta peak cross section out of OBE range");
    TEST_ASSERT(std::fabs(sig_pp_d0dpp / sig_pp_dpdp - 1.5) < 1.0e-6 &&
                std::fabs(sig_pn_dmdpp / sig_pn_d0dp - 1.8) < 1.0e-6,
                "NN -> DeltaDelta violated exact SU(2) OPE 3:2 or 9:5 Clebsch-Gordan ratios");

    const double sig_nd_ref = huber_aichelin_ndelta_deltadelta_mb(68, ch_mth(68) + x_ref); // p + D++ -> D+ + D++ (18/18)
    const double sig_nd_15  = huber_aichelin_ndelta_deltadelta_mb(69, ch_mth(69) + x_ref); // p + D+  -> D0 + D++ (15/18)
    const double sig_nd_01  = huber_aichelin_ndelta_deltadelta_mb(70, ch_mth(70) + x_ref); // p + D+  -> D+ + D+  ( 1/18)
    const double sig_nd_iso = huber_aichelin_ndelta_deltadelta_mb(81, ch_mth(81) + x_ref); // n + D-  -> D- + D0  (18/18)
    TEST_ASSERT(sig_nd_ref > 12.0 && sig_nd_ref < 18.0, "Huber-Aichelin p+Delta++ -> Delta+Delta++ peak out of OBE range");
    TEST_ASSERT(std::fabs(sig_nd_15 / sig_nd_01 - 15.0) < 1.0e-5 &&
                std::fabs(sig_nd_ref - sig_nd_iso) / sig_nd_ref < 1.0e-6,
                "NDelta -> DeltaDelta violated exact SU(2) 15:1 CG ratio or proton-neutron isospin symmetry");
    for (int ch = 62; ch <= 81; ++ch) {
        TEST_ASSERT(inelastic_2to2_sigma_sym_fm2(ch, Real(2.80), Real(1), InelasticModel::TmepOno2019, norms) == Real(0),
                    "TmepOno2019 model leaked non-zero Delta-Delta cross section");
    }

    // 3. Exact microscopic Wolf / Liouville detailed balance for both distinct (S_cd=1) and identical (S_cd=2) DeltaDelta pairs
    double max_db_rel_err = 0.0;
    for (int ch : {62, 63}) { // pp <-> D0 D++ (S_cd=1) and pp <-> D+ D+ (S_cd=2)
        const BinaryInelasticChannel bc = get_inelastic_2to2_channel(ch);
        const double sqs = 2.74, m3 = 1.195, m4 = 1.265;
        const double p_pp = two_body_p_cm(sqs, mp, mp);
        const double p_dd = two_body_p_cm(sqs, m3, m4);
        const FourVector pa{std::sqrt(mp * mp + p_pp * p_pp), 0.0, 0.0,  p_pp};
        const FourVector pb{std::sqrt(mp * mp + p_pp * p_pp), 0.0, 0.0, -p_pp};
        const FourVector pc{std::sqrt(m3 * m3 + p_dd * p_dd), 0.0, 0.0,  p_dd};
        const FourVector pd{std::sqrt(m4 * m4 + p_dd * p_dd), 0.0, 0.0, -p_dd};
        const PairKinematics kin_pp = compute_pair_kinematics(pa, mp, pb, mp);
        const PairKinematics kin_dd = compute_pair_kinematics(pc, m3, pd, m4);
        int o3 = -1, o4 = -1;
        const double w_fwd = inelastic_2to2_vmoller_sigma_fm2(
            ch, PROTON, PROTON, pa, pb, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
        const double w_rev = inelastic_2to2_vmoller_sigma_fm2(
            ch, bc.c, bc.d, pc, pd, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
        const double sig_fwd_mb = (w_fwd / kin_pp.v_moller) * phys::FM2_TO_MB;
        const double sig_rev_mb = (w_rev / kin_dd.v_moller) * phys::FM2_TO_MB;
        const double sig_ha = huber_aichelin_nn_deltadelta_mb(ch, static_cast<Real>(sqs));
        const double i_dd = double_delta_phase_space_integral(bc.c, bc.d, static_cast<Real>(sqs), norms);
        const double S_cd = (bc.c == bc.d) ? 2.0 : 1.0;
        // Wolf reverse identity: (g_p^2 / S_pp) / (g_D^2 / S_cd) = (4/2) / (16/S_cd) = S_cd / 8
        const double sig_rev_exact = (S_cd / 8.0) * (p_pp * p_pp) / (p_dd * i_dd) * sig_ha;
        max_db_rel_err = std::max(max_db_rel_err, std::fabs(sig_fwd_mb - sig_ha) / sig_ha);
        max_db_rel_err = std::max(max_db_rel_err, std::fabs(sig_rev_mb - sig_rev_exact) / sig_rev_exact);
    }
    for (int ch : {68, 70}) { // p D++ <-> D+ D++ (S_cd=1) and p D+ <-> D+ D+ (S_cd=2)
        const BinaryInelasticChannel bc = get_inelastic_2to2_channel(ch);
        const double sqs = 2.78, m2 = 1.210, m3 = 1.185, m4 = 1.275;
        const double p_in  = two_body_p_cm(sqs, mp, m2);
        const double p_out = two_body_p_cm(sqs, m3, m4);
        const FourVector p1{std::sqrt(mp * mp + p_in * p_in),   0.0, 0.0,  p_in};
        const FourVector p2{std::sqrt(m2 * m2 + p_in * p_in),   0.0, 0.0, -p_in};
        const FourVector p3{std::sqrt(m3 * m3 + p_out * p_out), 0.0, 0.0,  p_out};
        const FourVector p4{std::sqrt(m4 * m4 + p_out * p_out), 0.0, 0.0, -p_out};
        int o3 = -1, o4 = -1;
        const double w_fwd = inelastic_2to2_vmoller_sigma_fm2(
            ch, bc.a, bc.b, p1, p2, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
        const double w_rev = inelastic_2to2_vmoller_sigma_fm2(
            ch, bc.c, bc.d, p3, p4, static_cast<Real>(sqs), norms, Real(1), o3, o4, InelasticModel::HuberAichelin);
        const double i_nd = phase_space_spectral_integral(bc.b, static_cast<Real>(sqs), static_cast<Real>(mp), norms);
        const double i_dd = double_delta_phase_space_integral(bc.c, bc.d, static_cast<Real>(sqs), norms);
        const double S_cd = (bc.c == bc.d) ? 2.0 : 1.0;
        // Exact invariant flux reciprocity: 8 * E1*E2*w_fwd / I_DD == (16 / S_cd) * E3*E4*w_rev / I_ND
        const double lhs = 8.0 * p1.t * p2.t * w_fwd / i_dd;
        const double rhs = (16.0 / S_cd) * p3.t * p4.t * w_rev / i_nd;
        max_db_rel_err = std::max(max_db_rel_err, std::fabs(lhs - rhs) / std::max(1.0e-30, lhs));
    }
    TEST_ASSERT(max_db_rel_err < ((sizeof(Real) == 4) ? 1.0e-4 : 1.0e-12),
                "Double-Delta NN<->DD or NDelta<->DD violated exact microscopic Wolf/Liouville detailed balance");

    // 4. Live GPU Periodic-Box Canonical Detailed Balance of Pure 2<->2 (NN <-> NDelta <-> DeltaDelta) & Full QMD Network
    const GridConfig gbox = make_cube_grid(6, 0.0, 12.0, BoundaryMode::PeriodicBox);
    MixtureConfig mix_nd{};
    mix_nd.include_ground_clusters = mix_nd.include_excited_dstar = mix_nd.include_excited_he4 = mix_nd.include_pions = false;
    mix_nd.include_deltas = true;
    const double T_box = 0.145, muB_box = 0.760;
    const int nt_box = 28;
    const int n_init_nd = grand_canonical_test_particles(gbox, nt_box, T_box, muB_box, 0.0, mix_nd);
    const auto init_nd = init_box_ensemble(n_init_nd, gbox, T_box, T_box, muB_box, 0.0, mix_nd, 941994ULL);

    ParticleSystem ps_nd; ps_nd.upload(init_nd);
    SpatialGrid sg_nd(gbox);
    StepperConfig sc_nd{}; sc_nd.dt_fm = 0.08; sc_nd.n_test = nt_box; sc_nd.collision_substeps = 2; sc_nd.seed = 941995ULL;
    ReactionConfig rx_nd{};
    rx_nd.enable_nuclear_clusters = false;
    rx_nd.enable_resonance_2to1_and_decays = false; // Isolate pure 2<->2 NN <-> NDelta <-> DeltaDelta network!
    rx_nd.inel_model = InelasticModel::HuberAichelin;
    TransportStepper stp_nd(sc_nd, CrossSectionConfig{}, rx_nd);
    ObservableCalculator oc;
    const GlobalObservables o0_nd = oc.compute(ps_nd);
    const int del0_nd = o0_nd.counts[DELTA_MINUS] + o0_nd.counts[DELTA_ZERO] + o0_nd.counts[DELTA_PLUS] + o0_nd.counts[DELTA_PLUSPLUS];
    for (int s = 0; s < 75; ++s) stp_nd.step(ps_nd, sg_nd);
    const GlobalObservables o1_nd = oc.compute(ps_nd);
    const StepStats st_nd = stp_nd.read_stats();
    const int del1_nd = o1_nd.counts[DELTA_MINUS] + o1_nd.counts[DELTA_ZERO] + o1_nd.counts[DELTA_PLUS] + o1_nd.counts[DELTA_PLUSPLUS];
    const double rel_del_drift = std::fabs(static_cast<double>(del1_nd - del0_nd)) / std::max(1, del0_nd);
    TEST_ASSERT(st_nd.collisions_inelastic_2to2 > 1500 && rel_del_drift < 0.065,
                "Pure 2<->2 NN<->NDelta<->DeltaDelta thermal box drifted away from canonical Delta equilibrium");
    TEST_ASSERT(o1_nd.baryon_tot == o0_nd.baryon_tot && o1_nd.charge_tot == o0_nd.charge_tot &&
                std::fabs(o1_nd.E_tot - o0_nd.E_tot) / o0_nd.E_tot < ((sizeof(Real) == 4) ? 1.0e-4 : 1.0e-11),
                "Pure 2<->2 NN<->NDelta<->DeltaDelta box violated B, Q, or E conservation");

    // 5. QMD Ensemble Warp-0 Kernel Verification with Full NN <-> NDelta <-> DeltaDelta <-> NNpipi + MD EoS
    const GridConfig gbox_qmd = make_cube_grid(9, 0.0, 18.0, BoundaryMode::PeriodicBox); // L/2 = 9 fm > r_cut = 5.89 fm
    QmdConfig qc_dd{};
    qc_dd.n_events = 12; qc_dd.dt_fm = 0.15; qc_dd.collision_substeps = 2;
    qc_dd.pauli_blocking = false; qc_dd.in_medium_energy_conservation = true; qc_dd.in_medium_cross_sections = true;
    qc_dd.seed = 941996ULL;
    ReactionConfig rx_qmd{};
    rx_qmd.enable_nuclear_clusters = false;
    rx_qmd.inel_model = InelasticModel::HuberAichelin;
    QmdEosParams eos_qmd = make_qmd_eos_params(EOSPreset::MDSoft, false);
    eos_qmd.lorentz_wavepackets = true;
    std::vector<std::vector<HostParticle>> q_evs(qc_dd.n_events);
    for (int e = 0; e < qc_dd.n_events; ++e) {
        q_evs[e] = init_fixed_nucleon_mj_box(160, 160, gbox_qmd, 0.155, 942100ULL + e);
        for (auto& hp : q_evs[e]) hp.event_id = e;
    }
    QmdEnsemble qmd_dd(qc_dd, eos_qmd, CrossSectionConfig{}, rx_qmd, gbox_qmd);
    qmd_dd.upload_event_lists(q_evs);
    double ep0 = 0.0, ep1 = 0.0;
    const GlobalObservables qo0 = qmd_dd.compute_observables(ep0);
    for (int s = 0; s < 40; ++s) qmd_dd.step();
    const GlobalObservables qo1 = qmd_dd.compute_observables(ep1);
    const StepStats qst = qmd_dd.read_stats();
    const double q_rel_dH = std::fabs((qo1.E_tot + ep1) - (qo0.E_tot + ep0)) / std::fabs(qo0.E_tot + ep0);
    if (!(qst.collisions_inelastic_2to2 > 300 && qst.decays_1to2 > 200 &&
          qo1.baryon_tot == qo0.baryon_tot && qo1.charge_tot == qo0.charge_tot && q_rel_dH < 3.5e-3)) {
        std::fprintf(stderr, "QMD DD debug: inel=%llu form=%llu dec=%llu B=%lld/%lld Q=%lld/%lld q_rel_dH=%.4e\n",
                     static_cast<unsigned long long>(qst.collisions_inelastic_2to2),
                     static_cast<unsigned long long>(qst.formations_2to1),
                     static_cast<unsigned long long>(qst.decays_1to2),
                     static_cast<long long>(qo1.baryon_tot), static_cast<long long>(qo0.baryon_tot),
                     static_cast<long long>(qo1.charge_tot), static_cast<long long>(qo0.charge_tot),
                     q_rel_dH);
    }
    TEST_ASSERT(qst.collisions_inelastic_2to2 > 300 && qst.decays_1to2 > 200 &&
                qo1.baryon_tot == qo0.baryon_tot && qo1.charge_tot == qo0.charge_tot && q_rel_dH < 3.5e-3,
                "QMD Warp-0 kernel with Huber-Aichelin Delta-Delta channels violated B, Q, or MD Hamiltonian conservation");

    std::printf("[PASS] test_huber_aichelin_double_delta_channels_and_detailed_balance (LUT err=%.2e, <m_D> err=%.2f MeV, pp->DD=%.2f mb, pD++->D+D++=%.2f mb, DB=%.2e, box Del:%d->%d [%.2f%%], QMD inel=%llu |dH|/H=%.2e)\n",
                max_lut_rel_err, max_mean_mass_err * 1.0e3, sig_pp_tot, sig_nd_ref, max_db_rel_err,
                del0_nd, del1_nd, 100.0 * rel_del_drift,
                static_cast<unsigned long long>(qst.collisions_inelastic_2to2), q_rel_dH);
}

void test_audit_regressions_narrow_bw_cusp_lorentz_jacobian_and_io() {
    const SpectralNormTable norms = compute_spectral_norm_table();

    // 1. Narrow-resonance phase-space spectral quadrature (Fix R1: LI6_219 Gamma0=24 keV, HE4_2021 Gamma0=500 keV)
    auto ref_ps_integral = [&](int res_id, double sq_s, double m_sp) -> double {
        const SpeciesInfo sp = get_species_info(res_id);
        const double m_min = resonance_min_mass(res_id);
        const double upper = std::min(static_cast<double>(resonance_max_mass(res_id)), sq_s - m_sp);
        if (upper <= m_min) return 0.0;
        const double m0 = sp.pole_mass_gev, w_c = 8.0 * sp.width_gev;
        double bds[6] = {m_min,
                         std::clamp(m0 - w_c, m_min, upper),
                         std::clamp(m0, m_min, upper),
                         std::clamp(m0 + w_c, m_min, upper),
                         std::clamp(m0 + 32.0 * sp.width_gev, m_min, upper),
                         upper};
        double sum = 0.0;
        for (int sg = 0; sg < 5; ++sg) {
            const double a = bds[sg], b = bds[sg + 1];
            if (b <= a + 1.0e-12) continue;
            constexpr int NS = 1024;
            const double h = (b - a) / NS;
            for (int k = 0; k < NS; ++k) {
                const double m = a + (k + 0.5) * h;
                sum += static_cast<double>(spectral_function(res_id, static_cast<Real>(m), norms)) *
                       static_cast<double>(two_body_p_cm(static_cast<Real>(sq_s), static_cast<Real>(m_sp), static_cast<Real>(m))) * h;
            }
        }
        return sum;
    };

    double max_narrow_quad_err = 0.0;
    for (int rid : {LI6_219, HE4_2021, HE4_2101, D_STAR_PN}) {
        const double m_sp = phys::MASS_PROTON;
        const double m_min = resonance_min_mass(rid), m_max = resonance_max_mass(rid);
        for (double frac : {0.10, 0.45, 1.00}) {
            const double sq_s = m_sp + m_min + frac * (m_max - m_min);
            const double ex = ref_ps_integral(rid, sq_s, m_sp);
            const double qd = static_cast<double>(phase_space_spectral_integral_quad<Real>(
                rid, static_cast<Real>(sq_s), static_cast<Real>(m_sp), norms));
            const double rel = std::fabs(qd - ex) / std::max(1.0e-18, ex);
            if (rel > max_narrow_quad_err) max_narrow_quad_err = rel;
        }
    }
    TEST_ASSERT(max_narrow_quad_err < 5.0e-3,
                "Narrow-resonance Breit-Wigner phase-space quadrature exceeded 0.5% error");

    // 2. Unclipped narrow L=1,2 off-shell mass sampler moments (Fix R2: HE4_2101, LI6_219)
    PhiloxRng srng(20261214ULL, 17ULL, 1ULL);
    double max_sampler_mean_err = 0.0;
    for (int rid : {HE4_2101, LI6_219}) {
        const SpeciesInfo sp = get_species_info(rid);
        const double m_sp = phys::MASS_PROTON;
        const double m_min = resonance_min_mass(rid), m_max = resonance_max_mass(rid);
        const double sq_s = m_sp + m_max + 0.05;
        const double m0 = sp.pole_mass_gev, w_c = 8.0 * sp.width_gev;
        const double bds[5] = {m_min, std::max(m_min, m0 - w_c), m0, std::min(m_max, m0 + w_c), m_max};
        double den = 0.0, num = 0.0;
        for (int sg = 0; sg < 4; ++sg) {
            if (bds[sg + 1] <= bds[sg]) continue;
            constexpr int NS = 2000;
            const double h = (bds[sg + 1] - bds[sg]) / NS;
            for (int k = 0; k < NS; ++k) {
                const double m = bds[sg] + (k + 0.5) * h;
                const double w = static_cast<double>(spectral_function(rid, static_cast<Real>(m), norms)) *
                                 static_cast<double>(two_body_p_cm(static_cast<Real>(sq_s), static_cast<Real>(m_sp), static_cast<Real>(m))) * h;
                den += w;
                num += m * w;
            }
        }
        const double exact_mean = num / std::max(1.0e-30, den);
        double mc_sum = 0.0;
        constexpr int N_MC = 6000;
        for (int k = 0; k < N_MC; ++k) {
            const double md = static_cast<double>(sample_breit_wigner_2to2_mass(
                rid, static_cast<Real>(sq_s), static_cast<Real>(m_sp), srng));
            TEST_ASSERT(md > m_min && md < m_max, "Sampled Breit-Wigner mass fell outside resonance support");
            mc_sum += md;
        }
        const double err_mev = std::fabs((mc_sum / N_MC) - exact_mean) * 1.0e3;
        if (err_mev > max_sampler_mean_err) max_sampler_mean_err = err_mev;
    }
    TEST_ASSERT(max_sampler_mean_err < 2.0,
                "Narrow L=1,2 Breit-Wigner sampler mean deviated from exact tail-weighted expectation");

    // 3. D_STAR_PN S-wave threshold Flatte cusp majorant dominance (Fix R3)
    {
        const double mp = phys::MASS_PROTON, mn = phys::MASS_NEUTRON;
        const double q_in = 0.30;
        const FourVector p1{std::sqrt(mp * mp + q_in * q_in), 0.0, 0.0,  q_in};
        const FourVector p2{std::sqrt(mn * mn + q_in * q_in), 0.0, 0.0, -q_in};
        const Real kin_s = static_cast<Real>(p1.t + p2.t);
        const Real maj = formation_in_medium_majorant_fm2(PROTON, NEUTRON, p1, p2, kin_s, D_STAR_PN, norms, Real(0.22));
        const Real m_cusp = resonance_min_mass(D_STAR_PN) + Real(5.0e-5);
        const Real sig_cusp = formation_in_medium_vmoller_sigma_fm2(PROTON, NEUTRON, p1, p2, kin_s, m_cusp, D_STAR_PN, norms);
        TEST_ASSERT(sig_cusp > Real(0) && maj >= sig_cusp,
                    "formation_in_medium_majorant_fm2 failed to bound D_STAR_PN S-wave threshold cusp");
    }

    // 4. Lorentz-contracted QMD 2-body momentum solver Jacobian R_jac consistency (Fix Q1)
    double jac_rel_err = 0.0;
    {
        const GridConfig g_open = make_cube_grid(8, 0.0, 20.0, BoundaryMode::OpenExpanding);
        QmdConfig qc{};
        qc.n_events = 1; qc.slot_stride = 16; qc.width_L_fm2 = 0.7225;
        QmdEosParams eos_lc = make_qmd_eos_params(EOSPreset::MDSoft, true, 0.7225);
        eos_lc.lorentz_wavepackets = true;
        eos_lc.pauli_potential_enabled = false;
        QmdEnsemble qmd_lc(qc, eos_lc, CrossSectionConfig{}, ReactionConfig{}, g_open);
        std::vector<std::vector<HostParticle>> ev(1);
        auto mk_p = [](int sp, double x, double y, double z, double px, double py, double pz) {
            const double m = get_species_info(sp).pole_mass_gev;
            return HostParticle{0.0, x, y, z, std::sqrt(m * m + px * px + py * py + pz * pz), px, py, pz, m, sp, 0, 0, 0, 1};
        };
        ev[0].push_back(mk_p(PROTON,  -0.35,  0.10, -0.20,  0.55,  0.10,  0.35));
        ev[0].push_back(mk_p(NEUTRON,  0.35, -0.10,  0.20,  0.15, -0.20, -0.45));
        ev[0].push_back(mk_p(PROTON,   0.20,  0.40,  0.10,  0.30,  0.05,  0.20));
        ev[0].push_back(mk_p(NEUTRON, -0.25, -0.30,  0.15, -0.20,  0.15,  0.10));
        qmd_lc.upload_event_lists(ev);
        qmd_lc.refresh_potentials();

        std::vector<int> h_cnt(1, 4), h_act(16, 0), h_sp(16, 0), h_col(16, 0);
        std::vector<std::uint8_t> hed(16, 0);
        std::vector<std::int8_t> hspin(16, 1);
        std::vector<Real> hx(16), hy(16), hz(16), hE(16), hpx(16), hpy(16), hpz(16), hm(16), hrt(16, Real(0.16));
        for (int k = 0; k < 4; ++k) {
            h_act[k] = 1; h_sp[k] = ev[0][k].species;
            hx[k] = static_cast<Real>(ev[0][k].x); hy[k] = static_cast<Real>(ev[0][k].y); hz[k] = static_cast<Real>(ev[0][k].z);
            hE[k] = static_cast<Real>(ev[0][k].E); hpx[k] = static_cast<Real>(ev[0][k].px); hpy[k] = static_cast<Real>(ev[0][k].py); hpz[k] = static_cast<Real>(ev[0][k].pz);
            hm[k] = static_cast<Real>(ev[0][k].mass);
        }
        QmdEnsembleView hv{1, 16, h_cnt.data(), h_act.data(), hx.data(), hy.data(), hz.data(),
                           hE.data(), hpx.data(), hpy.data(), hpz.data(), hm.data(), h_sp.data(), h_col.data(), hed.data(),
                           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, hrt.data(), hspin.data()};
        const Real Pxt = hpx[0] + hpx[1], Pyt = hpy[0] + hpy[1], Pzt = hpz[0] + hpz[1];
        const Real om_in = hE[0] + hE[1] + qmd_detail::eval_pair_env_potential_gev(
            hv, 0, 4, 0, 1, h_sp[0], hx[0], hy[0], hz[0], hpx[0], hpy[0], hpz[0],
            h_sp[1], hx[1], hy[1], hz[1], hpx[1], hpy[1], hpz[1],
            static_cast<Real>(qc.width_L_fm2), eos_lc, g_open, hE[0], hE[1]);
        FourVector pa_out{}, pb_out{};
        Real q_med = Real(0), jac_code = Real(0);
        const bool ok_s = qmd_detail::solve_qmd_2body_momenta(
            hv, 0, 4, 0, 1, h_sp[0], hm[0], hx[0], hy[0], hz[0], h_sp[1], hm[1], hx[1], hy[1], hz[1],
            Pxt, Pyt, Pzt, Real(0.6), Real(0.0), Real(0.8), Real(0.35), om_in,
            static_cast<Real>(qc.width_L_fm2), eos_lc, g_open, pa_out, pb_out, &q_med, &jac_code);
        TEST_ASSERT(ok_s && q_med > Real(0), "Lorentz-contracted QMD 2-body momentum solver failed");

        auto eval_om_kin = [&](Real q, Real& e_kin) -> Real {
            const Real ea = std::sqrt(hm[0] * hm[0] + q * q), eb = std::sqrt(hm[1] * hm[1] + q * q);
            const Real minv = ea + eb, Et = std::sqrt(minv * minv + Pxt * Pxt + Pyt * Pyt + Pzt * Pzt);
            const Real gam = Et / minv, bx = Pxt / Et, by = Pyt / Et, bz = Pzt / Et;
            const FourVector pa = lorentz_boost_from_cm(hm[0], ea,  Real(0.6) * q, Real(0),  Real(0.8) * q, bx, by, bz, gam);
            const FourVector pb = lorentz_boost_from_cm(hm[1], eb, -Real(0.6) * q, Real(0), -Real(0.8) * q, bx, by, bz, gam);
            e_kin = pa.t + pb.t;
            return e_kin + qmd_detail::eval_pair_env_potential_gev(
                hv, 0, 4, 0, 1, h_sp[0], hx[0], hy[0], hz[0], pa.x, pa.y, pa.z,
                h_sp[1], hx[1], hy[1], hz[1], pb.x, pb.y, pb.z,
                static_cast<Real>(qc.width_L_fm2), eos_lc, g_open, pa.t, pb.t);
        };
        const Real dq = Real(1.0e-3) * q_med;
        Real ek_hi = Real(0), ek_lo = Real(0);
        const Real om_hi = eval_om_kin(q_med + dq, ek_hi);
        const Real om_lo = eval_om_kin(q_med - dq, ek_lo);
        const double jac_fd = static_cast<double>(ek_hi - ek_lo) / static_cast<double>(om_hi - om_lo);
        jac_rel_err = std::fabs(static_cast<double>(jac_code) - jac_fd) / std::fabs(jac_fd);
        TEST_ASSERT(jac_rel_err < ((sizeof(Real) == 4) ? 1.5e-2 : 1.0e-3),
                    "Lorentz-contracted QMD collision Jacobian R_jac disagreed with exact total derivative");
    }

    // 5. Nonlinear gamma_sym != 1 isoscalar symmetry potential derivative in MeanFieldView (Fix Q2)
    {
        MeanFieldConfig mfc{};
        mfc.enabled = true; mfc.rho0_fm3 = 0.16;
        mfc.A_sk_gev = mfc.B_sk_gev = mfc.C_md_gev = 0.0;
        mfc.S_pot_gev = 0.020; mfc.gamma_sym = 0.65;
        Real rp = Real(0.072), rn = Real(0.128), ulp = Real(0), uln = Real(0), umd = Real(0), psi = Real(0);
        MeanFieldView mfv{};
        mfv.cfg = mfc;
        mfv.rho_p = &rp; mfv.rho_n = &rn; mfv.psi_md = &psi;
        mfv.u_loc_p = &ulp; mfv.u_loc_n = &uln; mfv.u_md_dual = &umd;
        mf_detail::eval_node_potentials(mfv, 0);
        const double rb = static_cast<double>(rp + rn), u = rb / mfc.rho0_fm3, del = static_cast<double>(rn - rp) / rb;
        const double e_sym_dens = mfc.S_pot_gev * rb * std::pow(u, mfc.gamma_sym) * (del * del);
        const double euler_lhs = static_cast<double>(rp) * static_cast<double>(ulp) + static_cast<double>(rn) * static_cast<double>(uln);
        const double euler_rhs = (mfc.gamma_sym + 1.0) * e_sym_dens;
        TEST_ASSERT(std::fabs(euler_lhs - euler_rhs) / euler_rhs < 1.0e-5,
                    "MeanFieldView nonlinear gamma_sym potential violated Euler homogeneity identity");
    }

    // 6. TOML ConfigInputDeck full 12-key coverage (Fix I1)
    {
        const std::string tpath = "/tmp/ct_test_audit_deck.toml";
        {
            std::ofstream tf(tpath);
            tf << "[physics]\n"
               << "sym_gamma = 0.75\n"
               << "md_iso_mev = -18.0\n"
               << "esym_mev = 31.5\n"
               << "cmd_mev = 62.0\n"
               << "lam_md_gev = 0.42\n"
               << "g_sur_mev = 22.0\n"
               << "gmat_p0_gev = 0.28\n"
               << "xs_screen_nu = 0.60\n"
               << "[freezeout]\n"
               << "cf_pions = true\n"
               << "subcell_deconv = false\n"
               << "min_t_fr = 3.0\n"
               << "forbid_alpha_cond = true\n";
        }
        std::vector<std::string> pargs;
        std::string perr;
        TEST_ASSERT(ConfigInputDeck::parse_file_to_cli_args(tpath, pargs, &perr), perr.c_str());
        auto fval = [&](const std::string& fl) -> std::string {
            for (std::size_t i = 0; i + 1 < pargs.size(); ++i) if (pargs[i] == fl) return pargs[i + 1];
            return "";
        };
        TEST_ASSERT(fval("--sym-gamma") == "0.75" && fval("--md-iso-mev") == "-18.0" &&
                    fval("--esym-mev") == "31.5" && fval("--cmd-mev") == "62.0" &&
                    fval("--lam-md-gev") == "0.42" && fval("--g-sur-mev") == "22.0" &&
                    fval("--gmat-p0-gev") == "0.28" && fval("--xs-screen-nu") == "0.60" &&
                    fval("--cf-pions") == "on" && fval("--subcell-deconv") == "off" &&
                    fval("--min-T-fr") == "3.0" && fval("--forbid-alpha-cond") == "on",
                    "TOML ConfigInputDeck failed translating newly added physics/freezeout keys");
        std::filesystem::remove(tpath);
    }

    std::printf("[PASS] test_audit_regressions_narrow_bw_cusp_lorentz_jacobian_and_io (narrow BW quad err=%.2e, sampler <m> err=%.2f MeV, Lorentz R_jac err=%.2e)\n",
                max_narrow_quad_err, max_sampler_mean_err, jac_rel_err);
}

void test_chieft_extended_skyrme_hvh_pair_pot_and_signed_weights() {
    // 1. Out-of-bounds species sentinel safety + periodic minimum-image Z wrap fix
    TEST_ASSERT(get_species_info(-1).id == -1 && get_species_info(-1).baryon_num == 0 &&
                get_species_info(999).id == -1 && get_species_info(999).baryon_num == 0,
                "get_species_info out-of-bounds sentinel guard failed");
    TEST_ASSERT(std::fabs(qmd_detail::min_image_delta(11.0, 20.0, BoundaryMode::PeriodicBox) - (-9.0)) < 1.0e-12 &&
                std::fabs(qmd_detail::min_image_delta(-12.5, 20.0, BoundaryMode::PeriodicBox) - 7.5) < 1.0e-12,
                "min_image_delta periodic wrap failed");

    // 2. N3LO ChiEFT preset calibration in both QMD and BUU (K0 = 240 MeV, E_sym = 31.70 MeV, L = 59.80 MeV)
    constexpr double h = 1.0e-3;
    const QmdEosParams q_chi = make_qmd_eos_params(EOSPreset::ChiEFT, false, true, false);
    const MeanFieldConfig m_chi = make_mean_field_config(EOSPreset::ChiEFT);
    const double q_e0 = qmd_cold_eos_energy_per_nucleon_gev(1.0, q_chi) * 1.0e3;
    const double q_de = ((qmd_cold_eos_energy_per_nucleon_gev(1.0 + h, q_chi) -
                          qmd_cold_eos_energy_per_nucleon_gev(1.0 - h, q_chi)) / (2.0 * h)) * 1.0e3;
    const double q_k0 = 9.0 * ((qmd_cold_eos_energy_per_nucleon_gev(1.0 + h, q_chi) -
                                2.0 * qmd_cold_eos_energy_per_nucleon_gev(1.0, q_chi) +
                                qmd_cold_eos_energy_per_nucleon_gev(1.0 - h, q_chi)) / (h * h)) * 1.0e3;
    const double q_esym = qmd_symmetry_energy_gev(1.0, q_chi) * 1.0e3;
    const double q_L = 3.0 * ((qmd_symmetry_energy_gev(1.0 + h, q_chi) -
                               qmd_symmetry_energy_gev(1.0 - h, q_chi)) / (2.0 * h)) * 1.0e3;
    TEST_ASSERT(std::fabs(q_e0 - (-16.0)) < 0.05 && std::fabs(q_de) < 0.05 &&
                std::fabs(q_k0 - 240.0) < 0.6 && std::fabs(q_esym - 31.70) < 0.05 && std::fabs(q_L - 59.80) < 0.35,
                "QMD ChiEFT preset violated (E0, P0, K0, Esym, L) calibration targets");

    const double m_e0 = cold_eos_energy_per_nucleon_gev(1.0, m_chi) * 1.0e3;
    const double m_k0 = 9.0 * ((cold_eos_energy_per_nucleon_gev(1.0 + h, m_chi) -
                                2.0 * cold_eos_energy_per_nucleon_gev(1.0, m_chi) +
                                cold_eos_energy_per_nucleon_gev(1.0 - h, m_chi)) / (h * h)) * 1.0e3;
    const double m_esym = mean_field_symmetry_energy_gev(1.0, m_chi) * 1.0e3;
    const double m_L = 3.0 * ((mean_field_symmetry_energy_gev(1.0 + h, m_chi) -
                               mean_field_symmetry_energy_gev(1.0 - h, m_chi)) / (2.0 * h)) * 1.0e3;
    TEST_ASSERT(std::fabs(m_e0 - (-16.0)) < 0.05 && std::fabs(m_k0 - 240.0) < 0.6 &&
                std::fabs(m_esym - 31.70) < 0.05 && std::fabs(m_L - 59.80) < 0.35,
                "BUU ChiEFT preset violated (E0, K0, Esym, L) calibration targets");

    // 3. 4-Term Extended Skyrme (K0 = 245 MeV, Q0 = -450 MeV) + thermodynamic pressure & HVH identities
    QmdEosParams q_ext = q_chi;
    MeanFieldConfig m_ext = m_chi;
    calibrate_qmd_extended_skyrme(q_ext, 245.0, -450.0);
    calibrate_mean_field_extended_skyrme(m_ext, 245.0, -450.0);
    constexpr double h3 = 2.0e-3;
    auto fd_q0 = [&](auto&& fn) {
        return 27.0 * ((fn(1.0 + 2.0 * h3) - 2.0 * fn(1.0 + h3) + 2.0 * fn(1.0 - h3) - fn(1.0 - 2.0 * h3))
                       / (2.0 * h3 * h3 * h3)) * 1.0e3;
    };
    const double q_ext_k0 = 9.0 * ((qmd_cold_eos_energy_per_nucleon_gev(1.0 + h, q_ext) -
                                    2.0 * qmd_cold_eos_energy_per_nucleon_gev(1.0, q_ext) +
                                    qmd_cold_eos_energy_per_nucleon_gev(1.0 - h, q_ext)) / (h * h)) * 1.0e3;
    const double q_ext_q0 = fd_q0([&](double u) { return qmd_cold_eos_energy_per_nucleon_gev(u, q_ext); });
    const double m_ext_q0 = fd_q0([&](double u) { return cold_eos_energy_per_nucleon_gev(u, m_ext); });
    TEST_ASSERT(std::fabs(q_ext_k0 - 245.0) < 0.6 && std::fabs(q_ext_q0 - (-450.0)) < 2.5 &&
                std::fabs(m_ext_q0 - (-450.0)) < 2.5,
                "4-term Extended Skyrme failed K0/Q0 skewness calibration");

    for (double u_t : {0.65, 1.0, 1.85, 2.70}) {
        const double p_corr = qmd_detail::eval_qmd_skyrme_pressure_corr(u_t, q_ext);
        const double p_therm = q_ext.rho0_fm3 * u_t *
            (u_t * qmd_detail::eval_qmd_skyrme_de_du(u_t, q_ext) - qmd_detail::eval_qmd_skyrme_e_per_baryon(u_t, q_ext));
        TEST_ASSERT(std::fabs(p_corr - p_therm) < 1.0e-12, "Extended Skyrme pressure violated thermodynamic identity");

        // Exact single-nucleon Hugenholtz-Van Hove potential U_sk(u) = e_sk(u) + u e'_sk(u) and 1 <-> 2 resonance identity
        const double u_hvh = qmd_detail::eval_qmd_skyrme_pair_env_pot(1.0, u_t, 0.0, 0.0, 0.0, q_ext);
        const double u_loc = q_ext.A_sk_gev * u_t + q_ext.B_sk_gev * std::pow(u_t, q_ext.sigma_exp) +
                             q_ext.C_sk_gev * u_t * u_t + q_ext.D_sk_gev * u_t * u_t * u_t;
        TEST_ASSERT(std::fabs(u_hvh - u_loc) < 1.0e-12, "Skyrme pair-env potential violated single-nucleon HVH theorem");

        const double v_pair_2 = qmd_detail::eval_qmd_skyrme_pair_env_pot(1.0, u_t, 1.0, u_t, 0.0, q_ext);
        const double v_res_1  = qmd_detail::eval_qmd_skyrme_pair_env_pot(2.0, u_t, 0.0, 0.0, 0.0, q_ext);
        TEST_ASSERT(std::fabs(v_pair_2 - v_res_1) < 1.0e-12, "Skyrme pair-env potential violated 1 <-> 2 baryon-number additivity");
    }

    // 4. Signed m_over == 1 CTRP round-trip, ObservableCalculator signed freezeout_tag, & TOML k0/q0/out_particles_iso
    {
        std::vector<HostParticle> pv(2);
        pv[0] = HostParticle{10.0, 0.0, 0.0, 0.0, 1.05, 0.30, 0.0, 0.20, phys::MASS_PROTON, PROTON, 5, +1, 0, +1, +1.0};
        pv[1] = HostParticle{10.0, 0.5, 0.0, 0.0, 1.05, 0.30, 0.0, 0.20, phys::MASS_PROTON, PROTON, 5, -1, 0, -1, -1.0};
        const std::string cpath = "/tmp/ct_test_signed_m1.ctrp";
        CtrpMetadata cm{}; cm.n_events = 1; cm.oversample = 1;
        TEST_ASSERT(write_ctrp_particles(cpath, pv, cm), "Failed writing signed m_over=1 CTRP");
        std::vector<HostParticle> pr;
        TEST_ASSERT(read_ctrp_particles(cpath, pr), "Failed reading signed m_over=1 CTRP");
        std::filesystem::remove(cpath);
        TEST_ASSERT(pr.size() == 2 && pr[0].freezeout_tag == 1 && pr[1].freezeout_tag == -1 &&
                    std::fabs(host_particle_weight(pr[1]) - (-1.0)) < 1.0e-6,
                    "Signed m_over=1 CTRP round-trip lost negative freezeout_tag/weight");

        ParticleSystem ps; ps.upload(pr);
        ObservableCalculator oc;
        const GlobalObservables go = oc.compute(ps);
        TEST_ASSERT(go.baryon_tot == 0 && go.charge_tot == 0 && std::fabs(go.E_tot) < 1.0e-6,
                    "ObservableCalculator failed canceling (+1, -1) signed freezeout_tag pair");

        const std::string tpath = "/tmp/ct_test_ext_skyrme.toml";
        {
            std::ofstream tf(tpath);
            tf << "[physics]\neos = \"chieft\"\nk0_mev = 250.0\nq0_mev = -460.0\nlsym_mev = 62.5\nksym_mev = -175.0\n"
               << "[output]\nout_particles_iso = \"/tmp/iso.ctrp\"\n";
        }
        std::vector<std::string> pargs; std::string perr;
        TEST_ASSERT(ConfigInputDeck::parse_file_to_cli_args(tpath, pargs, &perr), perr.c_str());
        std::filesystem::remove(tpath);
        auto fval = [&](const std::string& fl) -> std::string {
            for (std::size_t i = 0; i + 1 < pargs.size(); ++i) if (pargs[i] == fl) return pargs[i + 1];
            return "";
        };
        TEST_ASSERT(fval("--k0-mev") == "250.0" && fval("--q0-mev") == "-460.0" &&
                    fval("--lsym-mev") == "62.5" && fval("--ksym-mev") == "-175.0" &&
                    fval("--out-particles-iso") == "/tmp/iso.ctrp",
                    "TOML ConfigInputDeck failed translating k0_mev / q0_mev / lsym_mev / ksym_mev / out_particles_iso");
    }

    // 5. 3-Term Extended Symmetry Potential (E_sym, L, K_sym) Calibration & GPU QMD Hamiltonian Conservation
    for (double ksym_tgt : {-195.0, +25.0}) {
        QmdEosParams qs = q_ext;
        MeanFieldConfig ms = m_ext;
        calibrate_qmd_extended_symmetry_eos(qs, 0.0321, 0.0640, ksym_tgt * 1.0e-3, -0.008);
        calibrate_mean_field_extended_symmetry_eos(ms, 0.0321, 0.0640, ksym_tgt * 1.0e-3);
        const double qs0 = qmd_symmetry_energy_gev(1.0, qs) * 1.0e3;
        const double qL = 3.0 * ((qmd_symmetry_energy_gev(1.0 + h, qs) - qmd_symmetry_energy_gev(1.0 - h, qs)) / (2.0 * h)) * 1.0e3;
        const double qK = 9.0 * ((qmd_symmetry_energy_gev(1.0 + h, qs) - 2.0 * qmd_symmetry_energy_gev(1.0, qs) +
                                  qmd_symmetry_energy_gev(1.0 - h, qs)) / (h * h)) * 1.0e3;
        const double ms0 = mean_field_symmetry_energy_gev(1.0, ms) * 1.0e3;
        const double mL = 3.0 * ((mean_field_symmetry_energy_gev(1.0 + h, ms) - mean_field_symmetry_energy_gev(1.0 - h, ms)) / (2.0 * h)) * 1.0e3;
        const double mK = 9.0 * ((mean_field_symmetry_energy_gev(1.0 + h, ms) - 2.0 * mean_field_symmetry_energy_gev(1.0, ms) +
                                  mean_field_symmetry_energy_gev(1.0 - h, ms)) / (h * h)) * 1.0e3;
        TEST_ASSERT(std::fabs(qs0 - 32.1) < 0.05 && std::fabs(qL - 64.0) < 0.35 && std::fabs(qK - ksym_tgt) < 1.2 &&
                    std::fabs(ms0 - 32.1) < 0.05 && std::fabs(mL - 64.0) < 0.35 && std::fabs(mK - ksym_tgt) < 1.2,
                    "Extended symmetry potential failed (E_sym, L, K_sym) calibration");
    }
    {
        QmdEosParams qs = q_ext;
        qs.lorentz_wavepackets = true;
        calibrate_qmd_extended_symmetry_eos(qs, 0.0318, 0.0610, -0.185, -0.005);
        GridConfig gq{}; gq.nx = gq.ny = gq.nz = 8; gq.xmin = gq.ymin = gq.zmin = 0.0; gq.xmax = gq.ymax = gq.zmax = 14.0;
        gq.boundary = BoundaryMode::PeriodicBox;
        std::vector<HostParticle> ev1;
        for (int k = 0; k < 24; ++k) {
            const int sp = (k < 15) ? NEUTRON : PROTON;
            const double m = get_species_info(sp).pole_mass_gev;
            const double rx = 7.0 + 4.2 * std::cos(1.37 * k), ry = 7.0 + 4.2 * std::sin(2.11 * k), rz = 7.0 + 4.2 * std::cos(2.89 * k);
            const double px = 0.25 * std::sin(1.73 * k), py = 0.25 * std::cos(2.41 * k), pz = 0.25 * std::sin(3.07 * k);
            ev1.push_back(HostParticle{0.0, rx, ry, rz, std::sqrt(m * m + px * px + py * py + pz * pz),
                                       px, py, pz, m, sp, 0, 0, 0, +1, 1.0});
        }
        QmdConfig qcfg{}; qcfg.n_events = 2; qcfg.width_L_fm2 = 0.75; qcfg.dt_fm = 0.15;
        ReactionConfig rx_off{}; rx_off.enable_elastic = rx_off.enable_inelastic_2to2 = rx_off.enable_resonance_2to1_and_decays = false;
        std::vector<std::vector<HostParticle>> evs2(2, ev1);
        for (auto& hp : evs2[1]) hp.event_id = 1;
        QmdEnsemble q_gpu(qcfg, qs, CrossSectionConfig{}, rx_off, gq);
        q_gpu.upload_event_lists(evs2);
        double ep0 = 0.0, ep1 = 0.0;
        const GlobalObservables ob0 = q_gpu.compute_observables(ep0);
        for (int s = 0; s < 50; ++s) q_gpu.step();
        const GlobalObservables ob1 = q_gpu.compute_observables(ep1);
        const double rel_dh = std::fabs((ob1.E_tot + ep1) - (ob0.E_tot + ep0)) / std::fabs(ob0.E_tot + ep0);
        TEST_ASSERT(rel_dh < 5.0e-5, "GPU QMD Hamiltonian conservation failed with 3-term extended K_sym symmetry potential");
    }

    std::printf("[PASS] test_chieft_extended_skyrme_hvh_pair_pot_and_signed_weights (ChiEFT K0=%.1f Esym=%.2f L=%.2f MeV; ExtSkyrme K0=%.1f Q0=%.1f MeV + K_sym)\n",
                q_k0, q_esym, q_L, q_ext_k0, q_ext_q0);
}

void test_wigner_hcgf_spectator_box_exit_and_cfsf_surface() {
    using namespace transport;
    // 1. Verify 6D Wigner (r, p) HCGF exact 4-momentum/baryon/charge conservation & ZPE cancellation
    GridConfig gp{};
    gp.nx = gp.ny = gp.nz = 20;
    gp.xmin = gp.ymin = gp.zmin = 0.0;
    gp.xmax = gp.ymax = gp.zmax = 10.0;  // dx = 0.50 fm
    gp.boundary = BoundaryMode::PeriodicBox;

    QmdEosParams qeos = make_qmd_eos_params(EOSPreset::ChiEFT, false, true, false);
    qeos.lorentz_wavepackets = true;
    calibrate_qmd_extended_skyrme(qeos, 250.0, -150.0);
    calibrate_qmd_extended_symmetry_eos(qeos, 0.0317, 0.0580, -0.110, 0.0);

    std::vector<HostParticle> ev;
    double b_exp = 0.0, q_exp = 0.0, pz_exp = 0.0, e_kin_exp = 0.0;
    for (int k = 0; k < 40; ++k) {
        const int sp = (k % 2 == 0) ? PROTON : NEUTRON;
        const double m = get_species_info(sp).pole_mass_gev;
        const double x = 5.0 + 3.1 * std::cos(1.13 * k);
        const double y = 5.0 + 3.1 * std::sin(1.79 * k);
        const double z = 5.0 + 3.1 * std::cos(2.37 * k);
        const double px = 0.0, py = 0.0, pz = 0.65;  // cold boosted packet (beta_z ~ 0.57)
        const double E = std::sqrt(m * m + pz * pz);
        ev.push_back(HostParticle{0.0, x, y, z, E, px, py, pz, m, sp, 0, 0, 0, +1, 1.0});
        b_exp += 1.0;
        q_exp += get_species_info(sp).charge;
        pz_exp += pz;
        e_kin_exp += E;
    }
    QmdConfig qcfg{};
    qcfg.n_events = 4;
    qcfg.width_L_fm2 = 0.7225;
    qcfg.wigner_hcgf = true;
    qcfg.wigner_samples = 12;
    qcfg.subcell_grad_deconv = false;
    ReactionConfig rx_off{};
    rx_off.enable_elastic = rx_off.enable_inelastic_2to2 = rx_off.enable_resonance_2to1_and_decays = false;
    std::vector<std::vector<HostParticle>> evs(4, ev);
    for (int e = 0; e < 4; ++e) for (auto& hp : evs[e]) hp.event_id = e;

    QmdEnsemble qmd(qcfg, qeos, CrossSectionConfig{}, rx_off, gp);
    qmd.upload_event_lists(evs);
    const HcgfGridSnapshot& snap = qmd.compute_hcgf_snapshot(true, -1.0);
    const double dV = gp.cell_volume_fm3();
    double jb_sum = 0.0, jq_sum = 0.0, t0z_sum = 0.0, e_th_w = 0.0, nb_w = 0.0;
    for (int c = 0; c < gp.num_cells(); ++c) {
        jb_sum  += snap.fields[10][c] * dV;
        jq_sum  += snap.fields[14][c] * dV;
        t0z_sum += snap.fields[3][c]  * dV;
        if (snap.fields[20][c] > 0.02f) {
            const double nb = snap.fields[20][c];
            e_th_w += nb * (snap.fields[18][c] / nb - phys::MASS_NUCLEON_AVG);
            nb_w += nb;
        }
    }
    TEST_ASSERT(std::fabs(jb_sum - b_exp) < 2.0e-3, "Wigner HCGF failed baryon integral conservation");
    TEST_ASSERT(std::fabs(jq_sum - q_exp) < 2.0e-3, "Wigner HCGF failed charge integral conservation");
    TEST_ASSERT(std::fabs(t0z_sum - pz_exp) / std::max(1.0, std::fabs(pz_exp)) < 0.025,
                "Wigner HCGF failed boosted longitudinal momentum integral");
    TEST_ASSERT(nb_w > 0.0 && (e_th_w / nb_w) < 0.004,
                "Wigner HCGF cold boosted matter exhibited spurious ZPE heating (> 4 MeV/A)");

    // 2. Verify open-box spectator boundary-wall exit conservation & .cfsf binary surface round-trip
    GridConfig go{};
    go.nx = go.ny = go.nz = 24;
    go.xmin = go.ymin = go.zmin = -6.0;
    go.xmax = go.ymax = go.zmax = +6.0;  // dx = 0.50 fm, open [-6, +6]^3 box
    go.boundary = BoundaryMode::OpenExpanding;
    QmdEosParams qfree{};
    qfree.enabled = false;
    std::vector<std::vector<HostParticle>> blob_evs(16);
    PhiloxRng brng(991122ULL, 1ULL, 0ULL);
    for (int e = 0; e < 16; ++e) {
        for (int k = 0; k < 50; ++k) {
            const int sp = (k % 2 == 0) ? PROTON : NEUTRON;
            const double m = get_species_info(sp).pole_mass_gev;
            const double rx = 1.1 * (brng.uniform() - 0.5);
            const double ry = 1.1 * (brng.uniform() - 0.5);
            const double rz = 1.5 + 1.1 * (brng.uniform() - 0.5);
            const double pz = 0.85, E = std::sqrt(m * m + pz * pz);  // v_z ~ 0.67 c -> exits +6 fm by t ~ 11 fm/c
            blob_evs[e].push_back(HostParticle{0.0, rx, ry, rz, E, 0.0, 0.0, pz, m, sp, -1, 0, e, +1, 1.0});
        }
    }
    QmdConfig qbo = qcfg;
    qbo.n_events = 16;
    qbo.dt_fm = 0.25;
    QmdEnsemble q_exit(qbo, qfree, CrossSectionConfig{}, rx_off, go);
    q_exit.upload_event_lists(blob_evs);

    const std::string cfsf_path = "/tmp/test_wigner_box_exit.cfsf";
    FreezeoutConfig fcfg{};
    fcfg.mode = ClusterMode::FreezeoutThermal;
    fcfg.cf_mode = CooperFryeMode::DirectIntegration;
    fcfg.n_fr_fm3 = 0.025;
    fcfg.surface_bin_path = cfsf_path;
    CooperFryeHypersurface cfs(fcfg, go);

    for (int st = 0; st <= 52; ++st) {
        const double t_fm = st * qbo.dt_fm;
        const auto& sn = q_exit.compute_hcgf_snapshot(true, fcfg.n_fr_fm3);
        cfs.push_slice(st, t_fm, sn, true);
        if (st == 52) cfs.finalize_cap(st, t_fm, sn);
        if (st < 52) q_exit.step();
    }
    long long halo_b = 0;
    CooperFryeConservationReport rep{};
    const auto fin_p = q_exit.build_cooper_frye_final_state(cfs, halo_b, &rep, true);
    (void)fin_p;
    int n_wall = 0, n_cap = 0;
    for (const auto& el : cfs.elements()) {
        if (el.is_box_wall) ++n_wall;
        if (el.is_cap) ++n_cap;
    }
    TEST_ASSERT(n_wall > 0 && n_cap == 0, "Spectator blob did not exit cleanly through open box wall");
    TEST_ASSERT(std::fabs(rep.total_asymptotic.B - 50.0) < 0.75, "Box-wall spectator exit violated baryon conservation");
    TEST_ASSERT(cfs.write_elements_binary(16, 1230.0, 0.0), "Failed to write .cfsf binary freeze-out surface");
    std::ifstream ifs(cfsf_path, std::ios::binary | std::ios::ate);
    TEST_ASSERT(ifs.is_open(), "Cannot reopen .cfsf binary surface");
    const std::size_t fsz = static_cast<std::size_t>(ifs.tellg());
    TEST_ASSERT(fsz == sizeof(CooperFryeHypersurface::CfsfHeader) +
                       static_cast<std::size_t>(cfs.num_elements()) * sizeof(CooperFryeHypersurface::CfsfRecord),
                ".cfsf file size mismatch");
    std::remove(cfsf_path.c_str());

    std::printf("[PASS] test_wigner_hcgf_spectator_box_exit_and_cfsf_surface (Wigner JB=%.2f/%.0f, wall_els=%d, B_tot=%.2f/50)\n",
                jb_sum, b_exp, n_wall, rep.total_asymptotic.B);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const std::string filt = (argc > 1 && argv[1] != nullptr) ? std::string(argv[1]) : std::string{};
    auto run_if = [&](const char* name, void (*fn)()) {
        if (filt.empty() || std::string(name).find(filt) != std::string::npos) fn();
    };
    std::printf("=== Running CUDA Cluster Transport Verification Suite ===\n");
    std::printf("Backend: %s\n", transport::backend_description().c_str());

    run_if("test_species_table", test_species_table);
    run_if("test_relativistic_kinematics", test_relativistic_kinematics);
    run_if("test_cross_section_hierarchy", test_cross_section_hierarchy);
    run_if("test_breit_wigner_spectral_properties", test_breit_wigner_spectral_properties);
    run_if("test_stochastic_boltzmann_rate", test_stochastic_boltzmann_rate);
    run_if("test_detailed_balance_2to1_resonances", test_detailed_balance_2to1_resonances);
    run_if("test_detailed_balance_full_chemical_network", test_detailed_balance_full_chemical_network);
    run_if("test_dynamic_cluster_nucleosynthesis", test_dynamic_cluster_nucleosynthesis);
    run_if("test_reactive_expanding_fireball", test_reactive_expanding_fireball);
    run_if("test_eos_saturation_and_momentum_dependence", test_eos_saturation_and_momentum_dependence);
    run_if("test_vlasov_meanfield_conservation_and_spinodal", test_vlasov_meanfield_conservation_and_spinodal);
    run_if("test_hic_and_hydro_binary_output", test_hic_and_hydro_binary_output);
    run_if("test_in_medium_collision_energy_conservation", test_in_medium_collision_energy_conservation);
    run_if("test_pion_delta_cross_sections_and_detailed_balance", test_pion_delta_cross_sections_and_detailed_balance);
    run_if("test_hic_pion_and_delta_production", test_hic_pion_and_delta_production);
    run_if("test_hcgf_tmunu_and_landau_frame", test_hcgf_tmunu_and_landau_frame);
    run_if("test_pure_hadron_and_grid_freezeout_clusters", test_pure_hadron_and_grid_freezeout_clusters);
    run_if("test_a456_isotopes_and_cascade_decays", test_a456_isotopes_and_cascade_decays);
    run_if("test_hcgf_pratt_torrieri_momentum_anisotropy", test_hcgf_pratt_torrieri_momentum_anisotropy);
    run_if("test_pauli_blocking_and_interacting_hcgf", test_pauli_blocking_and_interacting_hcgf);
    run_if("test_poisson_coulomb_potential_and_energy_conservation", test_poisson_coulomb_potential_and_energy_conservation);
    run_if("test_grand_canonical_freezeout_sampling", test_grand_canonical_freezeout_sampling);
    run_if("test_freezeout_oversampling_and_backflow_remelt", test_freezeout_oversampling_and_backflow_remelt);
    run_if("test_cooper_frye_4d_hypersurface_and_flux", test_cooper_frye_4d_hypersurface_and_flux);
    run_if("test_qmd_ensemble_conservation_wigner_pauli_and_cooper_frye", test_qmd_ensemble_conservation_wigner_pauli_and_cooper_frye);
    run_if("test_in_medium_md_cross_sections_and_detailed_balance", test_in_medium_md_cross_sections_and_detailed_balance);
    run_if("test_huber_aichelin_cross_sections_and_detailed_balance", test_huber_aichelin_cross_sections_and_detailed_balance);
    run_if("test_tmep_collision_pauli_pion_and_vlasov_slab_benchmarks", test_tmep_collision_pauli_pion_and_vlasov_slab_benchmarks);
    run_if("test_config_input_and_ctrp_columnar_io", test_config_input_and_ctrp_columnar_io);
    run_if("test_antisymmetrized_state_and_lorentz_wavepackets", test_antisymmetrized_state_and_lorentz_wavepackets);
    run_if("test_cooper_frye_direct_integration_signed_sampling_and_5d_conservation", test_cooper_frye_direct_integration_signed_sampling_and_5d_conservation);
    run_if("test_md_stress_energy_tensor_and_eckart_boost", test_md_stress_energy_tensor_and_eckart_boost);
    run_if("test_screening_quasi_pion_mupi_subcell_deconv_and_isovector_md_eos", test_screening_quasi_pion_mupi_subcell_deconv_and_isovector_md_eos);
    run_if("test_huber_aichelin_double_delta_channels_and_detailed_balance", test_huber_aichelin_double_delta_channels_and_detailed_balance);
    run_if("test_audit_regressions_narrow_bw_cusp_lorentz_jacobian_and_io", test_audit_regressions_narrow_bw_cusp_lorentz_jacobian_and_io);
    run_if("test_chieft_extended_skyrme_hvh_pair_pot_and_signed_weights", test_chieft_extended_skyrme_hvh_pair_pot_and_signed_weights);
    run_if("test_wigner_hcgf_spectator_box_exit_and_cfsf_surface", test_wigner_hcgf_spectator_box_exit_and_cfsf_surface);

    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
