#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "io/columnar_io.cuh"
#include "io/config_file.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/inelastic_channels.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/cooper_frye_gpu.cuh"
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

#pragma pack(push, 1)
struct FrameHeader {
    std::uint32_t magic = 0x43545232U;
    std::int32_t step = 0, n_saved = 0, n_total = 0;
    double t_fm = 0.0, E_tot_gev = 0.0, aniso_pz_pt = 0.0, rms_r_fm = 0.0;
    std::uint64_t el_cum = 0, inel_cum = 0, form_cum = 0, decay_cum = 0;
    std::int32_t count_nuc = 0, count_d = 0, count_dstar = 0, count_a3 = 0, count_he4 = 0, count_a4star = 0;
    double box_xmin = 0.0, box_xmax = 0.0, box_ymin = 0.0, box_ymax = 0.0, box_zmin = 0.0, box_zmax = 0.0;
};

struct FrameParticleRecord {
    float x, y, z, px, py, pz, E, mass;
    std::int16_t species, collided;
};
#pragma pack(pop)

void write_binary_frame(const std::string& dump_dir, int frame_idx, int step, double t_fm,
                        const GridConfig& gcfg, const GlobalObservables& obs,
                        const StepStats& st, const std::vector<HostParticle>& host_p, int max_save) {
    std::filesystem::create_directories(dump_dir);
    char fname[512];
    std::snprintf(fname, sizeof(fname), "%s/frame_%04d.bin", dump_dir.c_str(), frame_idx);

    const int n_total = static_cast<int>(host_p.size());
    const int stride = (max_save > 0 && n_total > max_save) ? (n_total / max_save) : 1;
    const int cap = (max_save > 0 && max_save < n_total) ? max_save : n_total;
    std::vector<FrameParticleRecord> recs;
    recs.reserve(cap);

    for (int i = 0; i < n_total && static_cast<int>(recs.size()) < cap; i += stride) {
        const HostParticle& hp = host_p[i];
        recs.push_back(FrameParticleRecord{
            static_cast<float>(hp.x), static_cast<float>(hp.y), static_cast<float>(hp.z),
            static_cast<float>(hp.px), static_cast<float>(hp.py), static_cast<float>(hp.pz),
            static_cast<float>(hp.E), static_cast<float>(hp.mass),
            static_cast<std::int16_t>(hp.species), static_cast<std::int16_t>(hp.collided)
        });
    }

    int n_a4_exc = 0;
    for (int id = 0; id < NUM_SPECIES; ++id) if (is_a4_excited(id)) n_a4_exc += obs.counts[id];

    FrameHeader hdr{};
    hdr.step = step; hdr.n_saved = static_cast<std::int32_t>(recs.size()); hdr.n_total = obs.n_active;
    hdr.t_fm = t_fm; hdr.E_tot_gev = obs.E_tot;
    hdr.aniso_pz_pt = obs.pressure_anisotropy(); hdr.rms_r_fm = obs.rms_radius();
    hdr.el_cum = st.collisions_elastic; hdr.inel_cum = st.collisions_inelastic_2to2;
    hdr.form_cum = st.formations_2to1; hdr.decay_cum = st.decays_1to2;
    hdr.count_nuc = obs.counts[PROTON] + obs.counts[NEUTRON];
    hdr.count_d = obs.counts[DEUTERON];
    hdr.count_dstar = obs.counts[D_STAR_NN] + obs.counts[D_STAR_PN] + obs.counts[D_STAR_PP];
    hdr.count_a3 = obs.counts[TRITON] + obs.counts[HELION];
    hdr.count_he4 = obs.counts[ALPHA];
    hdr.count_a4star = n_a4_exc;
    hdr.box_xmin = gcfg.xmin; hdr.box_xmax = gcfg.xmax;
    hdr.box_ymin = gcfg.ymin; hdr.box_ymax = gcfg.ymax;
    hdr.box_zmin = gcfg.zmin; hdr.box_zmax = gcfg.zmax;

    std::ofstream out(fname, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(FrameHeader));
    if (!recs.empty()) {
        out.write(reinterpret_cast<const char*>(recs.data()), static_cast<std::streamsize>(recs.size() * sizeof(FrameParticleRecord)));
    }
}

void dump_cross_section_curves(const std::string& path, const CrossSectionConfig& xs_cfg) {
    std::ofstream f(path);
    f << "p_lab_gev,pp_mb,pn_mb,pd_mb,pdstar_mb,pt_mb,p4He_mb,p4He2021_mb,4He4He_mb\n";
    auto eval_pair = [&](int id_proj, int id_targ, double p_lab) {
        const double m1 = get_species_info(id_proj).pole_mass_gev, m2 = get_species_info(id_targ).pole_mass_gev;
        const PairKinematics kin = compute_pair_kinematics(FourVector{std::sqrt(m1 * m1 + p_lab * p_lab), 0.0, 0.0, p_lab}, m1,
                                                           FourVector{m2, 0.0, 0.0, 0.0}, m2);
        return elastic_cross_section_fm2(id_proj, id_targ, kin, xs_cfg) * phys::FM2_TO_MB;
    };
    constexpr int N_PTS = 200;
    for (int i = 0; i < N_PTS; ++i) {
        const double p_lab = 0.04 * std::pow(75.0, static_cast<double>(i) / (N_PTS - 1));
        f << p_lab << "," << eval_pair(PROTON, PROTON, p_lab) << "," << eval_pair(PROTON, NEUTRON, p_lab) << ","
          << eval_pair(PROTON, DEUTERON, p_lab) << "," << eval_pair(PROTON, D_STAR_PN, p_lab) << ","
          << eval_pair(PROTON, TRITON, p_lab) << "," << eval_pair(PROTON, ALPHA, p_lab) << ","
          << eval_pair(PROTON, HE4_2021, p_lab) << "," << eval_pair(ALPHA, ALPHA, 4.0 * p_lab) << "\n";
    }
}

void dump_breit_wigner_curves(const std::string& path) {
    const SpectralNormTable norms = compute_spectral_norm_table();
    std::ofstream f(path);
    f << "species_id,name,m_gev,dm_above_th_mev,A_gev_inv,gamma_tot_mev\n";
    for (int id : {D_STAR_PN, HE4_2021, HE4_2184, HE4_2425, HE4_2595, HE4_2742, H4_RES, DELTA_PLUS}) {
        const SpeciesInfo sp = get_species_info(id);
        const double m_min = resonance_min_mass(id);
        const double m_hi = sp.pole_mass_gev + std::max<double>(3.0 * sp.width_gev, 0.045);
        constexpr int N_PTS = 300;
        for (int k = 0; k < N_PTS; ++k) {
            const double m = m_min + (m_hi - m_min) * (k + 0.5) / N_PTS;
            f << id << "," << get_species_name(id) << "," << m << "," << (m - m_min) * 1.0e3 << ","
              << spectral_function(id, m, norms) << "," << total_width_gev(id, m) * 1.0e3 << "\n";
        }
    }
}

void dump_eos_curves(const std::string& path) {
    const MeanFieldConfig sk_soft = make_mean_field_config(EOSPreset::SkyrmeSoft);
    const MeanFieldConfig md_soft = make_mean_field_config(EOSPreset::MDSoft);
    const MeanFieldConfig chieft  = make_mean_field_config(EOSPreset::ChiEFT);
    const MeanFieldConfig md_stiff = make_mean_field_config(EOSPreset::MDStiff);
    std::ofstream f(path);
    f << "u_rho_over_rho0,ea_skyrme_soft_mev,ea_md_soft_mev,ea_chieft_mev,ea_md_stiff_mev,"
         "p_gev,uopt_skyrme_soft_mev,uopt_md_soft_mev,uopt_chieft_mev,uopt_md_stiff_mev\n";
    double alpha1 = 1.0, da = 0.0, d2a = 0.0;
    cold_fermi_md_factors(1.0, md_soft.rho0_fm3, md_soft.Lambda_md_gev, alpha1, da, d2a);
    auto u_opt_rho0 = [&](const MeanFieldConfig& c, double p_gev) {
        const double u_md = 0.5 * c.C_md_gev * (alpha1 + 1.0 / (1.0 + (p_gev * p_gev) / (c.Lambda_md_gev * c.Lambda_md_gev)));
        return (c.A_sk_gev + c.B_sk_gev + c.C_sk_gev + c.D_sk_gev + u_md) * 1.0e3;
    };
    constexpr int N_PTS = 200;
    for (int i = 0; i < N_PTS; ++i) {
        const double u = 0.02 + 3.48 * static_cast<double>(i) / (N_PTS - 1);
        const double p_gev = 1.20 * static_cast<double>(i) / (N_PTS - 1);
        f << u << "," << cold_eos_energy_per_nucleon_gev(u, sk_soft) * 1.0e3 << ","
          << cold_eos_energy_per_nucleon_gev(u, md_soft) * 1.0e3 << ","
          << cold_eos_energy_per_nucleon_gev(u, chieft) * 1.0e3 << ","
          << cold_eos_energy_per_nucleon_gev(u, md_stiff) * 1.0e3 << ","
          << p_gev << "," << u_opt_rho0(sk_soft, p_gev) << ","
          << u_opt_rho0(md_soft, p_gev) << "," << u_opt_rho0(chieft, p_gev) << ","
          << u_opt_rho0(md_stiff, p_gev) << "\n";
    }
}

void print_species_catalog(const CrossSectionConfig& xs_cfg) {
    const SpectralNormTable norms = compute_spectral_norm_table();
    std::printf("\n=== Hadron & Light-Cluster Species Catalog (58 Species, A <= 6) ===\n");
    std::printf("%-3s %-13s %2s %2s %5s %2s %10s %10s %8s %7s %9s\n",
                "ID", "Name", "A", "Z", "J^P", "g", "Pole[GeV]", "m_th[GeV]", "Gam[MeV]", "N_raw", "sig_pX[mb]");
    std::printf("---------------------------------------------------------------------------------------\n");

    const double mp = phys::MASS_PROTON, p_beam = 0.50;
    const FourVector p_proj{std::sqrt(mp * mp + p_beam * p_beam), 0.0, 0.0, p_beam};
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        const PairKinematics kin = compute_pair_kinematics(p_proj, mp, FourVector{sp.pole_mass_gev, 0.0, 0.0, 0.0}, sp.pole_mass_gev);
        const double sig_mb = elastic_cross_section_fm2(PROTON, id, kin, xs_cfg) * phys::FM2_TO_MB;
        char jp_buf[16];
        if (sp.two_J % 2 == 0) std::snprintf(jp_buf, sizeof(jp_buf), "%d%c", sp.two_J / 2, (sp.parity > 0) ? '+' : '-');
        else                   std::snprintf(jp_buf, sizeof(jp_buf), "%d/2%c", sp.two_J, (sp.parity > 0) ? '+' : '-');
        std::printf("%-3d %-13s %2d %2d %5s %2d %10.6f %10.6f %8.2f %7.4f %9.2f\n",
                    sp.id, get_species_name(id), sp.baryon_num, sp.charge, jp_buf,
                    sp.degeneracy, sp.pole_mass_gev, resonance_min_mass(id),
                    sp.width_gev * 1.0e3, norms.norm[id], sig_mb);
    }
    std::printf("\n");
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [config.toml] [options]\n"
        "  --config, --input, -c <path.toml>  Load TOML/INI input deck (CLI flags after override file keys)\n"
        "  --init-particles <path.ctrp|.csv>  Start from external initial particle file (binary CTRP or CSV)\n"
        "  --out <dir>                        Write unified run output dir (particles_final.ctrp, timeseries.csv, manifest)\n"
        "  --out-particles <path.ctrp>        Write 64B-aligned columnar binary particle table (Polars/Pandas zero-copy)\n"
        "  --out-particles-iso <path.ctrp>    Write paired Anisotropy=OFF Cooper-Frye CTRP table from identical surface\n"
        "  --frames-every <int>               Save columnar CTRP trajectory frames every N steps in <out>/frames/ (0=off)\n"
        "  --tmunu-every <int>                Save binary 24-field HCGF T^munu grids every N steps in <out>/tmunu/ (0=off)\n"
        "  --decay-final <auto|on|off>        Decay unstable resonances before saving final CTRP table (default: auto)\n"
        "  --mode <qmd|hic|aniso|box|fireball|slabs|nucleosynthesis>\n"
        "  --transport <buu|qmd>              Transport engine (default: qmd for --mode qmd, else buu)\n"
        "  --nevents <int>                    Parallel QMD ensemble size M_ev (alias for --ntest)\n"
        "  --qmd-sigma <float>                QMD Gaussian spatial RMS width sigma_r [fm] (default: 0.85 -> L=0.7225 fm^2)\n"
        "  --qmd-L <float>                    QMD Gaussian wavepacket variance L = sigma_r^2 [fm^2] (default: 0.7225)\n"
        "  --fo-surface <cooper-frye|cell>    Freeze-out surface (default: cooper-frye in qmd, cell in buu)\n"
        "  --cf-mode <signed|positive|integrate|integrate-outward>  Cooper-Frye particlization mode (default: signed)\n"
        "  --A-nuc <int>                      HIC mass number A (default: 197)\n"
        "  --Z-nuc <int>                      HIC proton number Z (default: 79)\n"
        "  --elab-amev <float>                HIC lab kinetic energy [A MeV] (default: 250.0)\n"
        "  --impact-b <float>                 HIC impact parameter b [fm] (default: 5.5)\n"
        "  --flow-csv <path>                  Write FOPI dN/dy, v1, v2 table to CSV\n"
        "  --dump-hydro-dir <dir>             Write binary 3D CHYD density grids\n"
        "  --dump-hydro-every <int>           Steps between CHYD dumps (default: 5)\n"
        "  --dump-tmunu-dir <dir>             Write binary 24-field HCGF T^munu grids\n"
        "  --dump-tmunu-every <int>           Steps between HCGF dumps (default: 5)\n"
        "  --cluster-mode <microscopic|none|freezeout>\n"
        "  --backflow <remelt|outward|ghost>  Back-emitted freeze-out handling (default: remelt)\n"
        "  --sampling <parcel|gc>             Freeze-out sampler (default: parcel)\n"
        "  --fo-oversample <int>              Grand-canonical oversample factor M>=1 (default: 1)\n"
        "  --max-cluster-A <int>              Max nuclear mass A <= 9 (default: 6)\n"
        "  --nfr <float>                      Freeze-out baryon density n_fr [fm^-3] (default: 0.04)\n"
        "  --min-T-fr <float>                 Floor freeze-out temperature T_min [MeV] (default: 3.0)\n"
        "  --forbid-alpha-cond <on|off>       Forbid Bose-Einstein 4He condensation on freeze-out surface (default: on)\n"
        "  --freezeout-every <int>            Steps between freeze-out checks (default: 2)\n"
        "  --freezeout-tmin <float>           Min time before freeze-out check [fm/c] (<0: auto)\n"
        "  --freezeout-cells-csv <path>       Write freeze-out hypersurface cells/elements to CSV\n"
        "  --reactions <all|elastic>          Enable full inelastic+BW network or elastic only\n"
        "  --eos <none|sm|chieft|hm|sm-nomd|hm-nomd|skyrme-soft|skyrme-stiff|md-soft|md-stiff>\n"
        "  --k0-mev <float>                   Override nuclear incompressibility K_0 [MeV] at rho_0\n"
        "  --q0-mev <float>                   Enable 4-term Extended Skyrme calibrated to skewness Q_0 [MeV] at rho_0\n"
        "  --cmd-mev <float>                  Override isoscalar MDI coupling C_md [MeV] (controls m_0^*/m_N)\n"
        "  --lam-md-gev <float>               Override MDI Lorentzian momentum scale Lambda_md [GeV/c]\n"
        "  --g-sur-mev <float>                QMD surface-gradient coupling g_sur [MeV fm^2]\n"
        "  --pauli <on|off>                   6D Pauli blocking (default: auto ON in hic/qmd)\n"
        "  --antisym <on|off>                 Antisymmetrized spin-resolved Slater-Gram + CoMD QMD state\n"
        "  --lorentz-qmd <on|off>             Lorentz-contracted covariant QMD wavepackets + canonical dp velocity\n"
        "  --pauli-pot <on|off>               Antisymmetrized phase-space Pauli exchange potential V_Pauli in QMD\n"
        "  --cf-pions <auto|on|off>           Cooper-Frye non-equilibrium mu_pi quasi-pion emission (default: auto ON in QMD)\n"
        "  --subcell-deconv <on|off>          Sub-cell CIC Hubble velocity-gradient thermal/shear deconvolution (default: on)\n"
        "  --sym-gamma <float>                Symmetry-energy density power gamma_sym in S_pot*(rho/rho0)^gamma_sym (default: 1.0)\n"
        "  --md-iso-mev <float>               Isovector Lane MDI strength C_md,iso [MeV] (<0: m_n*<m_p*, >0: m_n*>m_p*, default: 0)\n"
        "  --esym-mev <float>                 Target symmetry energy E_sym(rho0) [MeV] when recalibrating S_pot (<0: preset default)\n"
        "  --lsym-mev <float>                 Target symmetry-energy slope L [MeV] at rho_0\n"
        "  --ksym-mev <float>                 Enable 3-term extended symmetry potential matching curvature K_sym [MeV] at rho_0\n"
        "  --coulomb <on|off>                 Coulomb interaction (default: auto ON in hic/qmd)\n"
        "  --anisotropy <on|off>              Pratt-Torrieri momentum anisotropy (default: on)\n"
        "  --in-medium-ec <off|on|exact>      In-medium energy conservation\n"
        "  --in-medium-xs <on|off>            In-medium m* cross-section & angular Jacobian scaling (default: auto)\n"
        "  --gmat-p0-gev <float>              Brueckner G-matrix medium-screening momentum scale p_0 [GeV/c]\n"
        "  --xs-screen-nu <float>             In-medium geometric density screening exponent nu (default: 0.0)\n"
        "  --inel-model <huber-aichelin|tmep-ono|parametric>  NN<->NDelta cross-section model (default: huber-aichelin)\n"
        "  --inelastic-scale <float>          Scale factor on 2<->2 couplings (default: 1.0)\n"
        "  --npart <int>                      Initial test particles (default: 32000)\n"
        "  --ntest <int>                      BUU oversampling N_test or QMD ensemble size (default: 20)\n"
        "  --steps <int>                      Number of time steps (default: 100)\n"
        "  --dt <float>                       Time step [fm/c] (default: 0.20)\n"
        "  --substeps <int>                   Collision substeps per dt (default: 2)\n"
        "  --box <float>                      Box length L [fm] (default: 20.0)\n"
        "  --grid <int>                       Grid cells per axis Nx=Ny=Nz (default: 10)\n"
        "  --temp <float>                     Temperature T [MeV] (default: 55.0)\n"
        "  --muB-mev <float>                  Effective baryon chemical potential [MeV] (default: 780.0)\n"
        "  --proton-frac <float>              Fixed box proton fraction Y_p in [0,1] (TMEP nucleon box)\n"
        "  --fermi-box                        Initialize TMEP Fermi-Dirac nucleon box (Zhang et al. 2018)\n"
        "  --amd-box                          Initialize antisymmetrized Slater-determinant nucleon box\n"
        "  --standing-wave <float>            Sinusoidal Vlasov wave amplitude A in rho0*(1+A*sin(kz)) (Colonna et al. 2021)\n"
        "  --gc-box                           Initialize exact grand-canonical / MD-canonical box counts\n"
        "  --include-pions                    Include thermal pi & Delta in initial box/fireball\n"
        "  --cluster-boost <float>            Initial cluster boost (default: 1.0)\n"
        "  --excited-boost <float>            Initial excited boost (default: 1.0)\n"
        "  --xs <glauber|const>               Elastic cross-section model (default: glauber)\n"
        "  --sigma-mb <float>                 Constant elastic cross section [mb] (default: 40.0)\n"
        "  --ang <forward|iso>                Elastic angular distribution (default: forward)\n"
        "  --scheme <disjoint|allpairs>       Cell collision kernel (default: disjoint)\n"
        "  --csv <path>                       Write time-series observables to CSV\n"
        "  --dump-dir <dir>                   Write binary particle trajectory frames\n"
        "  --dump-every <int>                 Steps between trajectory frames (default: 1)\n"
        "  --dump-limit <int>                 Max particles saved per frame (default: 4000)\n"
        "  --dump-xs / --dump-bw / --dump-eos <csv_path>\n"
        "  --seed <uint64>                    Philox PRNG master seed (default: 20261124)\n"
        "  --print-species                    Print 58-species catalog and exit\n"
        "  --help                             Show this help message\n",
        prog);
}

bool parse_on(const std::string& v) { return v == "on" || v == "1" || v == "true" || v == "pt"; }

}  // namespace

int main(int argc, char** argv) {
    using namespace transport;

    std::string mode = "nucleosynthesis", transport_str = "auto", fo_surface_str = "auto", cf_mode_str = "signed";
    std::string rxn_mode = "all", eos_name = "none", inel_model_str = "huber-aichelin";
    std::string cluster_mode_str = "freezeout", backflow_str = "ghost", sampling_str = "parcel", hcgf_split_str = "off";
    std::string flow_csv_path, dump_hydro_dir, dump_tmunu_dir, freezeout_cells_csv, out_surface_path, in_surface_path, out_cf_grid_path, csv_path, dump_dir;
    std::string out_cf_grid_part_path, out_cf_grid_spec_path, out_cf_grid_summed_path;
    std::string dump_xs_path, dump_bw_path, dump_eos_path;
    std::string out_dir, out_particles_path, out_particles_iso_path, init_particles_path;

    double inelastic_scale = 1.0, dt_fm = 0.20, box_L = 20.0, temp_mev = 55.0, muB_mev = 780.0, qmd_L_fm2 = 0.7225;
    double cluster_boost = 1.0, excited_boost = 1.0, elab_amev = 250.0, impact_b = 5.5;
    double nfr_fm3 = 0.040, min_T_fr_mev = 3.0, freezeout_tmin = -1.0, proton_frac = -1.0, standing_wave_amp = 0.0;
    double sym_gamma = 1.0, md_iso_mev = 0.0, esym_mev = -1.0, lsym_mev = 59.80, ksym_mev = -110.0, k0_override_mev = -1.0, q0_override_mev = 0.0;
    bool sym_gamma_explicit = false, md_iso_explicit = false, lsym_explicit = false, ksym_explicit = false, q0_explicit = false;
    bool md_ddep_explicit = false;
    double cmd_override_mev = 1.0e9, lam_md_override_gev = -1.0, g_sur_override_mev = -1.0;
    double md_sat_kappa = 0.0, md_lam_beta = 0.0, wigner_sigma_fm = 0.85;
    int n_particles = 32000, n_test = 20, n_steps = 100, substeps = 2, grid_n = 10;
    int A_nuc = 197, Z_nuc = 79, dump_hydro_every = 5, dump_tmunu_every = 5;
    int fo_oversample = 1, pauli_override = -1, pauli_pot_override = -1, coulomb_override = -1, med_xs_override = -1, max_cluster_A = 6;
    int freezeout_every = 2, dump_every = 1, dump_limit = 4000, frames_every = 0, out_tmunu_every = 0, decay_final_override = -1;
    int cf_pions_override = -1, wigner_samples = 12;
    bool init_thermal_pions = false, gc_box_init = false, fermi_box_init = false, amd_box_init = false, local_anisotropy = true, only_print_species = false;
    bool ntest_explicit = false, antisym_qmd = false, lorentz_qmd = false, forbid_alpha_cond = true, subcell_deconv = true, wigner_hcgf = false;
    bool fo_potential_on = true, test_single_cf_elem = false, cf_grid_halo = false;
    double eos_step_mev = 0.0, eos_step_ut = 1.85, eos_step_wt = 0.20, eos_c5_mev = 0.0, eos_conformal_uc = 0.0;
    bool eos_cs2_peak_explicit = false;
    double eos_cs2_peak_amp = 0.0, eos_cs2_peak_up = 3.0, eos_cs2_peak_wp = 0.60;

    CrossSectionConfig xs_cfg{};
    StepperConfig step_cfg{};

    // Pre-expand any TOML/INI input config files (positional `run.toml` or `--config/--input/-c <file>`)
    // in-place so CLI flags appearing after a config file cleanly override its settings.
    auto has_config_ext = [](const std::string& s) {
        for (const char* ext : {".toml", ".ini", ".cfg", ".conf"}) {
            const std::size_t elen = std::strlen(ext);
            if (s.size() > elen && s.compare(s.size() - elen, elen, ext) == 0) return true;
        }
        return false;
    };
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        std::string cfg_file;
        if (a == "--config" || a == "--input" || a == "-c") {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing file path after %s\n", a.c_str()); return 1; }
            cfg_file = argv[++i];
        } else if (!a.empty() && a[0] != '-' && has_config_ext(a)) {
            cfg_file = a;
        }
        if (!cfg_file.empty()) {
            std::string err;
            if (!ConfigInputDeck::parse_file_to_cli_args(cfg_file, args, &err)) {
                std::fprintf(stderr, "Config error: %s\n", err.c_str());
                return 1;
            }
        } else {
            args.push_back(a);
        }
    }

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        auto next_str = [&]() -> std::string {
            if (i + 1 >= args.size()) { std::fprintf(stderr, "Missing value for %s\n", arg.c_str()); std::exit(1); }
            return args[++i];
        };
        if (arg == "--mode") mode = next_str();
        else if (arg == "--out" || arg == "--output-dir") out_dir = next_str();
        else if (arg == "--out-particles") out_particles_path = next_str();
        else if (arg == "--out-particles-iso") out_particles_iso_path = next_str();
        else if (arg == "--init-particles") init_particles_path = next_str();
        else if (arg == "--frames-every") frames_every = std::max(0, std::stoi(next_str()));
        else if (arg == "--tmunu-every") out_tmunu_every = std::max(0, std::stoi(next_str()));
        else if (arg == "--decay-final") {
            const std::string v = next_str();
            decay_final_override = (v == "auto") ? -1 : (parse_on(v) ? 1 : 0);
        }
        else if (arg == "--transport") transport_str = next_str();
        else if (arg == "--fo-surface") fo_surface_str = next_str();
        else if (arg == "--cf-mode") cf_mode_str = next_str();
        else if (arg == "--qmd-L") qmd_L_fm2 = std::stod(next_str());
        else if (arg == "--qmd-sigma" || arg == "--qmd-sigma-fm") {
            const double s = std::stod(next_str());
            qmd_L_fm2 = s * s;
        }
        else if (arg == "--A-nuc") A_nuc = std::stoi(next_str());
        else if (arg == "--Z-nuc") Z_nuc = std::stoi(next_str());
        else if (arg == "--elab-amev") elab_amev = std::stod(next_str());
        else if (arg == "--impact-b") impact_b = std::stod(next_str());
        else if (arg == "--flow-csv") flow_csv_path = next_str();
        else if (arg == "--dump-hydro-dir") dump_hydro_dir = next_str();
        else if (arg == "--dump-hydro-every") dump_hydro_every = std::stoi(next_str());
        else if (arg == "--dump-tmunu-dir") dump_tmunu_dir = next_str();
        else if (arg == "--dump-tmunu-every") dump_tmunu_every = std::stoi(next_str());
        else if (arg == "--cluster-mode") cluster_mode_str = next_str();
        else if (arg == "--backflow") backflow_str = next_str();
        else if (arg == "--sampling" || arg == "--fo-sampling") sampling_str = next_str();
        else if (arg == "--fo-oversample" || arg == "--oversample") fo_oversample = std::max(1, std::stoi(next_str()));
        else if (arg == "--anisotropy" || arg == "--local-anisotropy") local_anisotropy = parse_on(next_str());
        else if (arg == "--pauli" || arg == "--pauli-blocking") pauli_override = parse_on(next_str()) ? 1 : 0;
        else if (arg == "--antisym" || arg == "--antisymmetrized") antisym_qmd = parse_on(next_str());
        else if (arg == "--lorentz-qmd" || arg == "--lorentz-wavepackets") lorentz_qmd = parse_on(next_str());
        else if (arg == "--pauli-pot" || arg == "--pauli-potential") {
            const std::string v = next_str();
            pauli_pot_override = (v == "auto") ? -1 : (parse_on(v) ? 1 : 0);
        }
        else if (arg == "--cf-pions" || arg == "--mu-pi") {
            const std::string v = next_str();
            cf_pions_override = (v == "auto") ? -1 : (parse_on(v) ? 1 : 0);
        }
        else if (arg == "--subcell-deconv") subcell_deconv = parse_on(next_str());
        else if (arg == "--wigner-hcgf" || arg == "--wigner") wigner_hcgf = parse_on(next_str());
        else if (arg == "--wigner-samples") wigner_samples = std::max(6, std::stoi(next_str()));
        else if (arg == "--wigner-sigma") wigner_sigma_fm = std::stod(next_str());
        else if (arg == "--out-surface") out_surface_path = next_str();
        else if (arg == "--sym-gamma" || arg == "--gamma-sym") { sym_gamma = std::max(0.1, std::stod(next_str())); sym_gamma_explicit = true; }
        else if (arg == "--md-iso-mev" || arg == "--cmd-iso-mev") { md_iso_mev = std::stod(next_str()); md_iso_explicit = true; }
        else if (arg == "--esym-mev") esym_mev = std::stod(next_str());
        else if (arg == "--lsym-mev") { lsym_mev = std::stod(next_str()); lsym_explicit = true; }
        else if (arg == "--ksym-mev") { ksym_mev = std::stod(next_str()); ksym_explicit = true; }
        else if (arg == "--k0-mev") k0_override_mev = std::max(80.0, std::stod(next_str()));
        else if (arg == "--q0-mev") { q0_override_mev = std::stod(next_str()); q0_explicit = true; }
        else if (arg == "--cmd-mev") cmd_override_mev = std::stod(next_str());
        else if (arg == "--lam-md-gev") lam_md_override_gev = std::stod(next_str());
        else if (arg == "--md-sat-kappa") { md_sat_kappa = std::max(0.0, std::stod(next_str())); md_ddep_explicit = true; }
        else if (arg == "--md-lam-beta") { md_lam_beta = std::stod(next_str()); md_ddep_explicit = true; }
        else if (arg == "--g-sur-mev") g_sur_override_mev = std::max(0.0, std::stod(next_str()));
        else if (arg == "--gmat-p0-gev") xs_cfg.gmat_p0_gev = std::max(0.0, std::stod(next_str()));
        else if (arg == "--coulomb") coulomb_override = parse_on(next_str()) ? 1 : 0;
        else if (arg == "--max-cluster-A") max_cluster_A = std::stoi(next_str());
        else if (arg == "--nfr") nfr_fm3 = std::stod(next_str());
        else if (arg == "--min-T-fr" || arg == "--min-T-mev") min_T_fr_mev = std::max(0.5, std::stod(next_str()));
        else if (arg == "--forbid-alpha-cond") forbid_alpha_cond = parse_on(next_str());
        else if (arg == "--alpha-bshift-mev") fo_detail::alpha_bshift_gev_ref() = std::stod(next_str()) * 1.0e-3;
        else if (arg == "--eos-step-mev") eos_step_mev = std::stod(next_str());
        else if (arg == "--eos-step-ut") eos_step_ut = std::stod(next_str());
        else if (arg == "--eos-step-wt") eos_step_wt = std::max(0.02, std::stod(next_str()));
        else if (arg == "--eos-c5-mev") eos_c5_mev = std::stod(next_str());
        else if (arg == "--eos-conformal-uc") eos_conformal_uc = std::stod(next_str());
        else if (arg == "--eos-cs2-peak-amp") { eos_cs2_peak_amp = std::stod(next_str()); eos_cs2_peak_explicit = true; }
        else if (arg == "--eos-cs2-peak-up")  { eos_cs2_peak_up  = std::stod(next_str()); eos_cs2_peak_explicit = true; }
        else if (arg == "--eos-cs2-peak-wp")  { eos_cs2_peak_wp  = std::max(0.08, std::stod(next_str())); eos_cs2_peak_explicit = true; }
        else if (arg == "--freezeout-every") freezeout_every = std::stoi(next_str());
        else if (arg == "--freezeout-tmin") freezeout_tmin = std::stod(next_str());
        else if (arg == "--freezeout-cells-csv") freezeout_cells_csv = next_str();
        else if (arg == "--in-surface") in_surface_path = next_str();
        else if (arg == "--out-cf-grid") out_cf_grid_path = next_str();
        else if (arg == "--out-cf-grid-part") out_cf_grid_part_path = next_str();
        else if (arg == "--out-cf-grid-spec") out_cf_grid_spec_path = next_str();
        else if (arg == "--out-cf-grid-summed") out_cf_grid_summed_path = next_str();
        else if (arg == "--hcgf-split") hcgf_split_str = next_str();
        else if (arg == "--cf-grid-halo") cf_grid_halo = parse_on(next_str());
        else if (arg == "--fo-potential" || arg == "--cf-potential") fo_potential_on = parse_on(next_str());
        else if (arg == "--test-single-cf-element") test_single_cf_elem = true;
        else if (arg == "--reactions") rxn_mode = next_str();
        else if (arg == "--eos") eos_name = next_str();
        else if (arg == "--in-medium-ec" || arg == "--md-ec") {
            const std::string v = next_str();
            step_cfg.in_medium_energy_conservation = (parse_on(v) || v == "exact");
            step_cfg.exact_hamiltonian_projection = (v == "exact");
        } else if (arg == "--in-medium-xs" || arg == "--med-xs") {
            med_xs_override = parse_on(next_str()) ? 1 : 0;
        } else if (arg == "--inel-model") {
            inel_model_str = next_str();
        } else if (arg == "--inelastic-scale") inelastic_scale = std::stod(next_str());
        else if (arg == "--npart") n_particles = std::stoi(next_str());
        else if (arg == "--ntest" || arg == "--nevents") { n_test = std::stoi(next_str()); ntest_explicit = true; }
        else if (arg == "--steps") n_steps = std::stoi(next_str());
        else if (arg == "--dt") dt_fm = std::stod(next_str());
        else if (arg == "--substeps") substeps = std::stoi(next_str());
        else if (arg == "--box") box_L = std::stod(next_str());
        else if (arg == "--grid") grid_n = std::stoi(next_str());
        else if (arg == "--temp") temp_mev = std::stod(next_str());
        else if (arg == "--muB-mev") muB_mev = std::stod(next_str());
        else if (arg == "--proton-frac") proton_frac = std::clamp(std::stod(next_str()), 0.0, 1.0);
        else if (arg == "--fermi-box") fermi_box_init = true;
        else if (arg == "--amd-box") amd_box_init = true;
        else if (arg == "--standing-wave") standing_wave_amp = std::stod(next_str());
        else if (arg == "--gc-box") gc_box_init = true;
        else if (arg == "--include-pions") init_thermal_pions = true;
        else if (arg == "--cluster-boost") cluster_boost = std::stod(next_str());
        else if (arg == "--excited-boost") excited_boost = std::stod(next_str());
        else if (arg == "--xs") xs_cfg.model = (next_str() == "const") ? CrossSectionModel::ConstantIsotropic : CrossSectionModel::ParametricGlauber;
        else if (arg == "--sigma-mb") xs_cfg.sigma_const_mb = std::stod(next_str());
        else if (arg == "--xs-screen-nu") xs_cfg.density_screen_nu = std::max(0.0, std::stod(next_str()));
        else if (arg == "--xs-screen-nu-hi") xs_cfg.density_screen_nu_hi = std::max(0.0, std::stod(next_str()));
        else if (arg == "--xs-screen-p0-gev") xs_cfg.density_screen_p0_gev = std::max(0.05, std::stod(next_str()));
        else if (arg == "--xs-urqmd-hi") {
            const std::string vs = next_str();
            if (vs == "on" || vs == "true") xs_cfg.urqmd_hi_uc = 1.35;
            else if (vs == "off" || vs == "false") xs_cfg.urqmd_hi_uc = 0.0;
            else xs_cfg.urqmd_hi_uc = std::max(0.0, std::stod(vs));
        }
        else if (arg == "--xs-urqmd-pow") xs_cfg.urqmd_hi_power = std::max(1.0, std::stod(next_str()));
        else if (arg == "--xs-urqmd-cap-mb") xs_cfg.urqmd_hi_max_mb = std::max(10.0, std::stod(next_str()));
        else if (arg == "--ang") xs_cfg.angular_mode = (next_str() == "iso") ? AngularMode::Isotropic : AngularMode::ForwardDiffractive;
        else if (arg == "--scheme") step_cfg.scheme = (next_str() == "allpairs") ? CollisionScheme::AllPairs : CollisionScheme::DisjointPairs;
        else if (arg == "--seed") step_cfg.seed = std::stoull(next_str());
        else if (arg == "--csv") csv_path = next_str();
        else if (arg == "--dump-dir") dump_dir = next_str();
        else if (arg == "--dump-every") dump_every = std::stoi(next_str());
        else if (arg == "--dump-limit") dump_limit = std::stoi(next_str());
        else if (arg == "--dump-xs") dump_xs_path = next_str();
        else if (arg == "--dump-bw") dump_bw_path = next_str();
        else if (arg == "--dump-eos") dump_eos_path = next_str();
        else if (arg == "--print-species") only_print_species = true;
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", arg.c_str()); print_usage(argv[0]); return 1; }
    }

    if (only_print_species) { print_species_catalog(xs_cfg); return 0; }
    if (!dump_xs_path.empty()) { dump_cross_section_curves(dump_xs_path, xs_cfg); return 0; }
    if (!dump_bw_path.empty()) { dump_breit_wigner_curves(dump_bw_path); return 0; }
    if (!dump_eos_path.empty()) { dump_eos_curves(dump_eos_path); return 0; }

    const bool use_qmd = (mode == "qmd" || mode == "hic-qmd" || transport_str == "qmd");
    const bool is_hic_scenario = (mode == "hic" || mode == "qmd" || mode == "hic-qmd");
    const bool use_cf_hypersurface = (fo_surface_str == "cooper-frye" || fo_surface_str == "cf") ||
                                     (fo_surface_str == "auto" && use_qmd);

    EOSPreset eos_preset = EOSPreset::None;
    if (eos_name == "skyrme-soft" || eos_name == "sm-nomd" || eos_name == "s-eos") eos_preset = EOSPreset::SkyrmeSoft;
    else if (eos_name == "skyrme-stiff" || eos_name == "hm-nomd" || eos_name == "h-eos") eos_preset = EOSPreset::SkyrmeStiff;
    else if (eos_name == "md-soft" || eos_name == "sm" || eos_name == "SM") eos_preset = EOSPreset::MDSoft;
    else if (eos_name == "md-stiff" || eos_name == "hm" || eos_name == "HM") eos_preset = EOSPreset::MDStiff;
    else if (eos_name == "chieft" || eos_name == "chi-eft" || eos_name == "chiEFT") eos_preset = EOSPreset::ChiEFT;

    MeanFieldConfig mf_cfg = make_mean_field_config(eos_preset);
    mf_cfg.coulomb_enabled = (coulomb_override >= 0) ? (coulomb_override == 1) : is_hic_scenario;
    mf_cfg.md_sat_kappa = md_sat_kappa;
    mf_cfg.md_lam_beta  = md_lam_beta;
    const bool pauli_pot_qmd = (pauli_pot_override >= 0) ? (pauli_pot_override == 1) : false;

    // Calibrate both BUU MeanFieldConfig and QMD QmdEosParams upfront so box initialization,
    // config_resolved.toml, startup diagnostics, and run_manifest.json reflect exact active EOS parameters.
    if (mf_cfg.enabled && (k0_override_mev > 0.0 || q0_explicit || cmd_override_mev < 1.0e8 || lam_md_override_gev > 0.0 || md_ddep_explicit)) {
        if (k0_override_mev > 0.0) mf_cfg.K0_mev = k0_override_mev;
        if (cmd_override_mev < 1.0e8) mf_cfg.C_md_gev = cmd_override_mev * 1.0e-3;
        if (lam_md_override_gev > 0.0) mf_cfg.Lambda_md_gev = lam_md_override_gev;
        if (q0_explicit) calibrate_mean_field_extended_skyrme(mf_cfg, mf_cfg.K0_mev, q0_override_mev);
        else             recalibrate_mean_field_skyrme_from_md(mf_cfg);
        if (eos_preset == EOSPreset::ChiEFT) calibrate_mean_field_chieft_symmetry_eos(mf_cfg);
    }
    if (mf_cfg.enabled && (ksym_explicit || lsym_explicit || sym_gamma_explicit || md_iso_explicit || esym_mev > 0.0 || (md_ddep_explicit && eos_preset != EOSPreset::ChiEFT))) {
        if (md_iso_explicit) mf_cfg.C_md_iso_gev = md_iso_mev * 1.0e-3;
        const double s0_gev = (esym_mev > 0.0) ? (esym_mev * 1.0e-3) : mean_field_symmetry_energy_gev(1.0, mf_cfg);
        if (ksym_explicit) {
            const double l_gev = lsym_explicit ? (lsym_mev * 1.0e-3) : 0.05980;
            calibrate_mean_field_extended_symmetry_eos(mf_cfg, s0_gev, l_gev, ksym_mev * 1.0e-3);
        } else if (lsym_explicit && !sym_gamma_explicit) {
            calibrate_mean_field_chieft_symmetry_eos(mf_cfg, s0_gev, lsym_mev * 1.0e-3);
        } else {
            if (sym_gamma_explicit) mf_cfg.gamma_sym = sym_gamma;
            if (esym_mev > 0.0) {
                mf_cfg.extended_sym = false;
                mf_cfg.S_pot_gev = 0.0;
                const double ek_sym = mean_field_symmetry_energy_gev(1.0, mf_cfg);
                mf_cfg.S_pot_gev = std::max(1.0e-4, esym_mev * 1.0e-3 - ek_sym);
            }
        }
    }

    QmdEosParams qeos = make_qmd_eos_params(eos_preset, mf_cfg.coulomb_enabled, true, pauli_pot_qmd);
    qeos.lorentz_wavepackets = lorentz_qmd;
    mf_cfg.md_sat_kappa = qeos.md_sat_kappa = md_sat_kappa;
    mf_cfg.md_lam_beta  = qeos.md_lam_beta  = md_lam_beta;
    qeos.step_A_gev = eos_step_mev * 1.0e-3;
    qeos.step_ut = eos_step_ut;
    qeos.step_wt = eos_step_wt;
    qeos.c5_sk_gev = eos_c5_mev * 1.0e-3;
    qeos.conformal_uc = eos_conformal_uc;
    const bool eos_extra_explicit = (eos_step_mev != 0.0 || eos_c5_mev != 0.0 || eos_conformal_uc > 1.05 || eos_cs2_peak_explicit);
    if (qeos.enabled && (k0_override_mev > 0.0 || q0_explicit || cmd_override_mev < 1.0e8 || lam_md_override_gev > 0.0 || md_ddep_explicit || eos_extra_explicit)) {
        if (k0_override_mev > 0.0) qeos.K0_mev = k0_override_mev;
        if (cmd_override_mev < 1.0e8) qeos.C_md_gev = cmd_override_mev * 1.0e-3;
        if (lam_md_override_gev > 0.0) qeos.Lambda_md_gev = lam_md_override_gev;
        if (eos_cs2_peak_explicit) calibrate_qmd_cs2_peak_eos(qeos, qeos.K0_mev, q0_explicit ? q0_override_mev : qeos.Q0_mev,
                                                              eos_cs2_peak_amp, eos_cs2_peak_up, eos_cs2_peak_wp);
        else if (q0_explicit) calibrate_qmd_extended_skyrme(qeos, qeos.K0_mev, q0_override_mev);
        else                  recalibrate_qmd_skyrme_from_md(qeos);
        if (eos_preset == EOSPreset::ChiEFT) calibrate_qmd_chieft_symmetry_eos(qeos);
    }
    if (qeos.enabled && (ksym_explicit || lsym_explicit || sym_gamma_explicit || md_iso_explicit || esym_mev > 0.0 || (md_ddep_explicit && eos_preset != EOSPreset::ChiEFT))) {
        const double c_iso_use = md_iso_explicit ? (md_iso_mev * 1.0e-3) : qeos.C_md_iso_gev;
        const double s0_gev = (esym_mev > 0.0) ? (esym_mev * 1.0e-3) : qmd_symmetry_energy_gev(1.0, qeos);
        if (ksym_explicit) {
            const double l_gev = lsym_explicit ? (lsym_mev * 1.0e-3) : 0.05980;
            calibrate_qmd_extended_symmetry_eos(qeos, s0_gev, l_gev, ksym_mev * 1.0e-3, c_iso_use);
        } else if (lsym_explicit && !sym_gamma_explicit) {
            calibrate_qmd_chieft_symmetry_eos(qeos, s0_gev, lsym_mev * 1.0e-3, c_iso_use);
        } else {
            const double g_use = sym_gamma_explicit ? sym_gamma : qeos.gamma_sym;
            configure_qmd_symmetry_eos(qeos, g_use, c_iso_use, (esym_mev > 0.0) ? (esym_mev * 1.0e-3) : -1.0);
        }
    }
    if (g_sur_override_mev >= 0.0 && qeos.enabled) qeos.g_sur_gev_fm2 = g_sur_override_mev * 1.0e-3;
    else if (is_hic_scenario && qeos.enabled && qeos.g_sur_gev_fm2 == 0.0) qeos.g_sur_gev_fm2 = 0.0045;

    const bool eos_active = use_qmd ? qeos.enabled : mf_cfg.enabled;
    double act_k0_mev = 0.0, act_q0_mev = 0.0, act_esym_mev = 0.0, act_L_mev = 0.0, act_Ksym_mev = 0.0;
    if (eos_active) {
        constexpr double h_u = 1.0e-3;
        act_k0_mev = use_qmd ? qeos.K0_mev : mf_cfg.K0_mev;
        auto eval_ea = [&](double u) {
            return use_qmd ? qmd_cold_eos_energy_per_nucleon_gev(u, qeos)
                           : cold_eos_energy_per_nucleon_gev(u, mf_cfg);
        };
        act_q0_mev = 27.0 * ((eval_ea(1.0 + 2.0 * h_u) - 2.0 * eval_ea(1.0 + h_u)
                            + 2.0 * eval_ea(1.0 - h_u) - eval_ea(1.0 - 2.0 * h_u)) / (2.0 * h_u * h_u * h_u)) * 1.0e3;
        auto eval_es = [&](double u) {
            return use_qmd ? qmd_symmetry_energy_gev(u, qeos)
                           : mean_field_symmetry_energy_gev(u, mf_cfg);
        };
        act_esym_mev = eval_es(1.0) * 1.0e3;
        act_L_mev = 3.0 * ((eval_es(1.0 + h_u) - eval_es(1.0 - h_u)) / (2.0 * h_u)) * 1.0e3;
        act_Ksym_mev = 9.0 * ((eval_es(1.0 + h_u) - 2.0 * eval_es(1.0) + eval_es(1.0 - h_u)) / (h_u * h_u)) * 1.0e3;
    }

    step_cfg.dt_fm = dt_fm;
    step_cfg.n_test = n_test;
    step_cfg.collision_substeps = substeps;
    step_cfg.pauli_blocking = (pauli_override >= 0) ? (pauli_override == 1) : is_hic_scenario;
    step_cfg.in_medium_cross_sections = (med_xs_override >= 0) ? (med_xs_override == 1)
                                                                : step_cfg.in_medium_energy_conservation;

    ClusterMode cluster_mode = ClusterMode::FreezeoutThermal;
    if (cluster_mode_str == "microscopic" || cluster_mode_str == "micro") cluster_mode = ClusterMode::Microscopic;
    else if (cluster_mode_str == "none" || cluster_mode_str == "hcgf") cluster_mode = ClusterMode::None;

    ReactionConfig rxn_cfg{};
    rxn_cfg.enable_elastic = true;
    rxn_cfg.enable_inelastic_2to2 = (rxn_mode != "elastic");
    rxn_cfg.enable_resonance_2to1_and_decays = (rxn_mode != "elastic");
    rxn_cfg.enable_nuclear_clusters = (cluster_mode == ClusterMode::Microscopic);
    rxn_cfg.inel_model = (inel_model_str == "tmep-ono" || inel_model_str == "tmep") ? InelasticModel::TmepOno2019
                       : ((inel_model_str == "parametric" || inel_model_str == "legacy") ? InelasticModel::ParametricFormFactor
                                                                                          : InelasticModel::HuberAichelin);
    rxn_cfg.inelastic_scale = inelastic_scale;

    GridConfig gcfg{};
    gcfg.nx = gcfg.ny = gcfg.nz = grid_n;
    gcfg.xmin = gcfg.ymin = gcfg.zmin = 0.0;
    gcfg.xmax = gcfg.ymax = gcfg.zmax = box_L;

    MixtureConfig mix{};
    mix.include_pions = init_thermal_pions;
    mix.include_deltas = init_thermal_pions;
    if (cluster_mode != ClusterMode::Microscopic) {
        mix.include_ground_clusters = false;
        mix.include_excited_dstar = false;
        mix.include_excited_he4 = false;
    }
    mix.use_breit_wigner = (rxn_mode != "elastic");
    mix.cluster_yield_boost = cluster_boost;
    mix.excited_yield_boost = excited_boost;

    const double T_gev = temp_mev * phys::MEV_TO_GEV;
    const double mu_B_gev = muB_mev * phys::MEV_TO_GEV, mu_Q_gev = -0.006;
    double y_cm_beam = 0.3464;
    std::vector<HostParticle> host_init;

    auto make_box_sample = [&](int np_tot, int nt_eff, std::uint64_t s_seed) -> std::vector<HostParticle> {
        const double yp_use = (proton_frac >= 0.0) ? proton_frac : 0.5;
        const int zp = static_cast<int>(std::llround(yp_use * np_tot)), nn = np_tot - zp;
        if (std::fabs(standing_wave_amp) > 1.0e-9) {
            return init_vlasov_standing_wave_box(zp, nn, gcfg, standing_wave_amp, T_gev, nt_eff, s_seed);
        }
        if (amd_box_init) {
            return init_amd_slater_nucleon_box(zp / std::max(1, nt_eff), nn / std::max(1, nt_eff), gcfg, qmd_L_fm2, s_seed);
        }
        if (fermi_box_init) {
            return init_fermi_dirac_nucleon_box(zp, nn, gcfg, T_gev, nt_eff, s_seed);
        }
        if (proton_frac >= 0.0) {
            return init_fixed_nucleon_mj_box(zp, nn, gcfg, T_gev, s_seed);
        }
        return init_box_ensemble(np_tot, gcfg, T_gev, T_gev, mu_B_gev, mu_Q_gev, mix, s_seed);
    };

    if (is_hic_scenario || mode == "fireball") {
        gcfg.boundary = BoundaryMode::OpenExpanding;
        const double half_L = (mode == "fireball") ? (1.5 * box_L) : (0.5 * box_L);
        gcfg.xmin = gcfg.ymin = gcfg.zmin = -half_L;
        gcfg.xmax = gcfg.ymax = gcfg.zmax = half_L;
    }

    int loaded_file_events = 0;
    if (!init_particles_path.empty()) {
        std::string err;
        if (!load_initial_particles_file(init_particles_path, host_init, loaded_file_events, &err)) {
            std::fprintf(stderr, "Initial particle load error: %s\n", err.c_str());
            return 1;
        }
        if (!ntest_explicit && loaded_file_events > 0) n_test = loaded_file_events;
        step_cfg.n_test = n_test;
        n_particles = static_cast<int>(host_init.size());
        if (is_hic_scenario) {
            const double E_lab = phys::MASS_NUCLEON_AVG + elab_amev * phys::MEV_TO_GEV;
            const double p_lab = std::sqrt(E_lab * E_lab - phys::MASS_NUCLEON_AVG * phys::MASS_NUCLEON_AVG);
            y_cm_beam = 0.25 * std::log((E_lab + p_lab) / (E_lab - p_lab));
        }
    } else if (is_hic_scenario) {
        if (!use_qmd) {
            host_init = init_heavy_ion_collision(A_nuc, Z_nuc, n_test, elab_amev, impact_b, step_cfg.seed, y_cm_beam);
            n_particles = static_cast<int>(host_init.size());
        } else {
            n_particles = 2 * A_nuc * n_test;
            const double E_lab = phys::MASS_NUCLEON_AVG + elab_amev * phys::MEV_TO_GEV;
            const double p_lab = std::sqrt(E_lab * E_lab - phys::MASS_NUCLEON_AVG * phys::MASS_NUCLEON_AVG);
            y_cm_beam = 0.25 * std::log((E_lab + p_lab) / (E_lab - p_lab));
        }
    } else if (mode == "nucleosynthesis") {
        mix.include_ground_clusters = mix.include_excited_dstar = mix.include_excited_he4 = false;
        host_init = init_box_ensemble(n_particles, gcfg, T_gev, T_gev, mu_B_gev, mu_Q_gev, mix, step_cfg.seed);
    } else if (mode == "fireball") {
        host_init = init_expanding_fireball(n_particles, 5.0, 0.38, T_gev, mu_B_gev, mu_Q_gev, mix, step_cfg.seed);
    } else if (mode == "slabs") {
        if (!use_qmd) host_init = init_colliding_slabs(n_particles, gcfg, 0.48, 0.35 * T_gev, mu_B_gev, mu_Q_gev, mix, step_cfg.seed);
    } else if (mode == "box") {
        if (gc_box_init && !use_qmd) {
            double u_dual_init = 0.0;
            host_init = init_canonical_md_box_ensemble(
                gcfg, n_test, T_gev, mu_B_gev, 0.0, mix,
                mf_cfg.enabled ? mf_cfg.C_md_gev : 0.0, mf_cfg.Lambda_md_gev, mf_cfg.rho0_fm3,
                step_cfg.seed, &u_dual_init);
            n_particles = static_cast<int>(host_init.size());
            std::printf(" Canonical Box  : T = %.2f MeV, mu_B_eff = %.2f MeV, u_md_dual = %.6f GeV (N_part = %d)\n",
                        temp_mev, muB_mev, u_dual_init, n_particles);
        } else if (!use_qmd) {
            host_init = make_box_sample(n_particles, n_test, step_cfg.seed);
        }
    } else {
        host_init = init_box_ensemble(n_particles, gcfg, 0.55 * T_gev, 1.85 * T_gev, mu_B_gev, mu_Q_gev, mix, step_cfg.seed);
    }

    std::string frames_ctrp_dir;
    if (!out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        if (out_particles_path.empty()) out_particles_path = out_dir + "/particles_final.ctrp";
        if (csv_path.empty()) csv_path = out_dir + "/timeseries.csv";
        if (flow_csv_path.empty() && is_hic_scenario) flow_csv_path = out_dir + "/flow_fopi.csv";
        if (frames_every > 0) frames_ctrp_dir = out_dir + "/frames";
        if (out_tmunu_every > 0 && dump_tmunu_dir.empty()) {
            dump_tmunu_dir = out_dir + "/tmunu";
            dump_tmunu_every = out_tmunu_every;
        }

        std::ofstream rcfg(out_dir + "/config_resolved.toml");
        rcfg << "# Resolved configuration written by cuda-cluster-transport\n"
             << "[run]\n"
             << "mode = \"" << mode << "\"\n"
             << "transport = \"" << (use_qmd ? "qmd" : "buu") << "\"\n"
             << "nevents = " << n_test << "\n"
             << "steps = " << n_steps << "\n"
             << "dt_fm = " << dt_fm << "\n"
             << "substeps = " << substeps << "\n"
             << "box_fm = " << box_L << "\n"
             << "grid = " << grid_n << "\n"
             << "qmd_sigma_fm = " << std::sqrt(qmd_L_fm2) << "\n"
             << "qmd_L_fm2 = " << qmd_L_fm2 << "\n"
             << "seed = " << step_cfg.seed << "\n";
        if (!init_particles_path.empty()) rcfg << "init_particles = \"" << init_particles_path << "\"\n";
        rcfg << "\n[system]\n"
             << "A_nuc = " << A_nuc << "\n"
             << "Z_nuc = " << Z_nuc << "\n"
             << "elab_amev = " << elab_amev << "\n"
             << "impact_b_fm = " << impact_b << "\n"
             << "temp_mev = " << temp_mev << "\n"
             << "muB_mev = " << muB_mev << "\n";
        if (proton_frac >= 0.0) rcfg << "proton_frac = " << proton_frac << "\n";
        rcfg << "\n[physics]\n"
             << "eos = \"" << eos_name << "\"\n";
        if (eos_active) {
            rcfg << "k0_mev = " << act_k0_mev << "\n";
            if (q0_explicit) rcfg << "q0_mev = " << q0_override_mev << "\n";
            rcfg << "cmd_mev = " << ((use_qmd ? qeos.C_md_gev : mf_cfg.C_md_gev) * 1.0e3) << "\n"
                 << "lam_md_gev = " << (use_qmd ? qeos.Lambda_md_gev : mf_cfg.Lambda_md_gev) << "\n"
                 << "sym_gamma = " << (use_qmd ? qeos.gamma_sym : mf_cfg.gamma_sym) << "\n"
                 << "md_iso_mev = " << ((use_qmd ? qeos.C_md_iso_gev : mf_cfg.C_md_iso_gev) * 1.0e3) << "\n"
                 << "esym_mev = " << act_esym_mev << "\n"
                 << "lsym_mev = " << act_L_mev << "\n";
            if (ksym_explicit) rcfg << "ksym_mev = " << act_Ksym_mev << "\n";
            if (use_qmd) rcfg << "g_sur_mev = " << (qeos.g_sur_gev_fm2 * 1.0e3) << "\n";
        }
        rcfg << "coulomb = " << (mf_cfg.coulomb_enabled ? "true" : "false") << "\n"
             << "pauli = " << (step_cfg.pauli_blocking ? "true" : "false") << "\n"
             << "antisym = " << (antisym_qmd ? "true" : "false") << "\n"
             << "lorentz_qmd = " << (lorentz_qmd ? "true" : "false") << "\n"
             << "pauli_pot = " << (pauli_pot_qmd ? "true" : "false") << "\n"
             << "reactions = \"" << rxn_mode << "\"\n"
             << "inel_model = \"" << inel_model_str << "\"\n"
             << "in_medium_xs = " << ((step_cfg.in_medium_cross_sections && mf_cfg.is_active()) ? "true" : "false") << "\n"
             << "\n[freezeout]\n"
             << "cluster_mode = \"" << cluster_mode_str << "\"\n"
             << "fo_surface = \"" << (use_cf_hypersurface ? "cooper-frye" : "cell") << "\"\n"
             << "cf_mode = \"" << cf_mode_str << "\"\n"
             << "n_fr_fm3 = " << nfr_fm3 << "\n"
             << "min_T_fr = " << min_T_fr_mev << "\n"
             << "forbid_alpha_cond = " << (forbid_alpha_cond ? "true" : "false") << "\n"
             << "anisotropy = " << (local_anisotropy ? "true" : "false") << "\n"
             << "subcell_deconv = " << (subcell_deconv ? "true" : "false") << "\n"
             << "fo_oversample = " << fo_oversample << "\n";
        if (!out_particles_iso_path.empty()) {
            rcfg << "\n[output]\n"
                 << "out_particles_iso = \"" << out_particles_iso_path << "\"\n";
        }
    }
    const bool decay_final_ctrp = (decay_final_override >= 0) ? (decay_final_override == 1)
                                                              : (gcfg.boundary != BoundaryMode::PeriodicBox);
    const bool is_cf_outward_int = (cf_mode_str == "integrate-outward" || cf_mode_str == "outward-integrate" || cf_mode_str == "direct-outward");
    const bool is_cf_direct_int = is_cf_outward_int || (cf_mode_str == "integrate" || cf_mode_str == "direct" || cf_mode_str == "quadrature");

    FreezeoutConfig fo_cfg{};
    fo_cfg.mode = cluster_mode;
    fo_cfg.cf_mode = is_cf_outward_int ? CooperFryeMode::DirectOutwardIntegration
                   : (is_cf_direct_int ? CooperFryeMode::DirectIntegration
                   : ((cf_mode_str == "positive" || cf_mode_str == "clamped") ? CooperFryeMode::PositiveClamped
                                                                              : CooperFryeMode::SignedSampling));
    fo_cfg.backflow = (backflow_str == "outward") ? BackflowMode::OutwardOnly
                    : ((backflow_str == "ghost") ? BackflowMode::GhostFreeStream : BackflowMode::RemeltInDense);
    fo_cfg.sampling = (use_cf_hypersurface || sampling_str == "gc" || sampling_str == "grand-canonical" || sampling_str == "grand" || fo_oversample > 1)
                        ? FreezeoutSampling::GrandCanonical
                        : FreezeoutSampling::MicrocanonicalParcel;
    fo_cfg.oversample_factor = fo_oversample;
    fo_cfg.n_fr_fm3 = nfr_fm3;
    fo_cfg.min_T_mev = min_T_fr_mev;
    fo_cfg.forbid_alpha_condensation = forbid_alpha_cond;
    fo_cfg.freezeout_pions_mu_pi = (cf_pions_override >= 0) ? (cf_pions_override == 1) : (use_qmd && use_cf_hypersurface);
    fo_cfg.max_cluster_A = max_cluster_A;
    fo_cfg.local_anisotropy = local_anisotropy;
    fo_cfg.include_freezeout_potential = fo_potential_on;
    const FreezeoutEosParams fo_eos_active = (use_qmd || !in_surface_path.empty())
        ? make_freezeout_eos_from_qmd(qeos)
        : make_freezeout_eos_from_mf(mf_cfg);
    fo_cfg.cells_csv_path = freezeout_cells_csv;
    if (out_surface_path.empty() && !out_dir.empty() && use_cf_hypersurface && cluster_mode == ClusterMode::FreezeoutThermal) {
        out_surface_path = out_dir + "/freezeout_surface.cfsf";
    }
    fo_cfg.surface_bin_path = out_surface_path;

    if (freezeout_tmin >= 0.0) {
        fo_cfg.min_time_fm = freezeout_tmin;
        fo_cfg.peak_track_time_fm = std::max(0.0, 0.75 * freezeout_tmin);
    } else if (is_hic_scenario) {
        const double R_ws = 1.12 * std::cbrt(static_cast<double>(A_nuc));
        const double beta_cm = std::max(0.05, std::tanh(y_cm_beam));
        const double gamma_cm = std::cosh(y_cm_beam);
        const double t_overlap = (R_ws + 2.5) / beta_cm;
        fo_cfg.peak_track_time_fm = 0.55 * t_overlap;
        if (use_qmd && use_cf_hypersurface) {
            const double t_pass = t_overlap + (0.20 * R_ws) / (gamma_cm * gamma_cm * beta_cm);
            fo_cfg.min_time_fm = std::min(0.60 * (n_steps * dt_fm), t_pass);
        } else {
            fo_cfg.min_time_fm = use_cf_hypersurface ? (0.90 * t_overlap) : (t_overlap + 1.0);
        }
    }

    if (is_hic_scenario) {
        step_cfg.pauli_p_half_gev = std::max(0.72, phys::MASS_NUCLEON_AVG * std::sinh(y_cm_beam) + 0.42);
    }

    std::printf("=======================================================================================\n");
    std::printf(" CUDA Relativistic Hadron & Cluster Transport [%s]\n", use_qmd ? "Batched Ensemble QMD" : "Grid Vlasov-BUU");
    std::printf(" Backend        : %s\n", backend_description().c_str());
    std::printf(" Scenario       : %s (%s) | EOS: %s | Coulomb: %s | Med-XS: %s | Freeze-Out: %s/%s (n_fr=%.3f fm^-3)\n",
                mode.c_str(), (gcfg.boundary == BoundaryMode::PeriodicBox) ? "Periodic" : "Open",
                eos_name.c_str(), mf_cfg.coulomb_enabled ? "ON" : "OFF",
                (step_cfg.in_medium_cross_sections && mf_cfg.is_active()) ? "ON" : "OFF",
                cluster_mode_str.c_str(), use_cf_hypersurface ? "4D-Cooper-Frye" : "3D-Cell", fo_cfg.n_fr_fm3);
    if (eos_active) {
        std::printf(" Nuclear EOS    : K0 = %.1f MeV, Q0 = %.1f MeV [%s] | E_sym(rho0) = %.2f MeV, L = %.2f MeV, K_sym = %.1f MeV (C_md = %.1f MeV, sat_kap=%.2f, lam_beta=%.2f)\n",
                    act_k0_mev, act_q0_mev, (use_qmd ? qeos.extended_skyrme : mf_cfg.extended_skyrme) ? "4-term ExtSkyrme" : "2-term Skyrme",
                    act_esym_mev, act_L_mev, act_Ksym_mev,
                    (use_qmd ? qeos.C_md_gev : mf_cfg.C_md_gev) * 1.0e3, md_sat_kappa, md_lam_beta);
    }
    std::printf(" Initial N_part : %d %s (%s = %d) | Grid: %dx%dx%d, dV = %.3f fm^3\n",
                n_particles, use_qmd ? "wavepackets" : "test particles",
                use_qmd ? "M_events" : "N_test", n_test, gcfg.nx, gcfg.ny, gcfg.nz, gcfg.cell_volume_fm3());
    if (use_qmd) {
        std::printf(" QMD Wavepacket : sigma_r = %.3f fm (L = %.4f fm^2) | Wigner-HCGF=%s(%d) | Antisym=%s | Lorentz=%s | V_Pauli=%s\n",
                    std::sqrt(qmd_L_fm2), qmd_L_fm2,
                    wigner_hcgf ? "ON" : "OFF", 6 * std::max(1, (wigner_samples + 5) / 6),
                    antisym_qmd ? "ON" : "OFF", lorentz_qmd ? "ON" : "OFF", pauli_pot_qmd ? "ON" : "OFF");
    }
    std::printf(" Time Stepping  : %d steps, dt = %.3f fm/c (%d substeps/step)\n", n_steps, dt_fm, substeps);
    std::printf("-----------------------------------------------------------------------------------------------------\n");
    std::printf("%5s %7s %7s %6s %6s %6s %5s %6s %6s %6s %9s %8s %8s %8s\n",
                "Step", "t[fm/c]", "N(p,n)", "d", "d*", "t+3He", "4He", "4He*", "Delta", "pi",
                "Elast", "Inel22", "Form21", "Decay12");
    std::printf("-----------------------------------------------------------------------------------------------------\n");

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << std::setprecision(12);
        csv << "step,t_fm,n_active,E_kin_gev,E_pot_gev,H_tot_gev,rho_contrast,Pz_over_Pperp,R_rms_fm,"
               "n_nuc,n_d,n_dstar,n_a3,n_he4,n_a4star,n_delta,n_pi,"
               "el_cum,inel22_cum,form21_cum,decay12_cum,max_P,"
               "n_pim,n_pi0,n_pip,rho_kz_sin\n";
    }

    const int report_every = (n_steps >= 10) ? (n_steps / 10) : 1;
    int frame_idx = 0, hydro_idx = 0, tmunu_idx = 0;

    auto compute_rho_kz_sin = [&](const std::vector<HostParticle>& p_vec) -> double {
        const double kz = phys::TWO_PI / gcfg.lz();
        double num = 0.0, den = 0.0;
        for (const auto& hp : p_vec) {
            const int b = get_species_info(hp.species).baryon_num;
            if (b <= 0) continue;
            num += b * std::sin(kz * (hp.z - gcfg.zmin));
            den += b;
        }
        return (den > 0.0) ? (2.0 * num / den) : 0.0;
    };

    auto print_step_row = [&](int step, double t_now, const GlobalObservables& obs, const StepStats& st,
                              double epot, double contrast, double rho_kz_sin, bool print_stdout = true) {
        const int n_nuc = obs.counts[PROTON] + obs.counts[NEUTRON];
        const int n_d = obs.counts[DEUTERON];
        const int n_dstar = obs.counts[D_STAR_NN] + obs.counts[D_STAR_PN] + obs.counts[D_STAR_PP];
        const int n_a3 = obs.counts[TRITON] + obs.counts[HELION];
        const int n_he4 = obs.counts[ALPHA];
        int n_a4_exc = 0;
        for (int id = 0; id < NUM_SPECIES; ++id) if (is_a4_excited(id)) n_a4_exc += obs.counts[id];
        const int n_delta = obs.counts[DELTA_MINUS] + obs.counts[DELTA_ZERO] + obs.counts[DELTA_PLUS] + obs.counts[DELTA_PLUSPLUS];
        const int n_pi = obs.counts[PION_MINUS] + obs.counts[PION_ZERO] + obs.counts[PION_PLUS];

        if (print_stdout) {
            std::printf("%5d %7.2f %7d %6d %6d %6d %5d %6d %6d %6d %9llu %8llu %8llu %8llu\n",
                        step, t_now, n_nuc, n_d, n_dstar, n_a3, n_he4, n_a4_exc, n_delta, n_pi,
                        st.collisions_elastic, st.collisions_inelastic_2to2, st.formations_2to1, st.decays_1to2);
        }
        if (csv.is_open()) {
            csv << step << "," << t_now << "," << obs.n_active << ","
                << obs.E_tot << "," << epot << "," << (obs.E_tot + epot) << ","
                << contrast << "," << obs.pressure_anisotropy() << "," << obs.rms_radius() << ","
                << n_nuc << "," << n_d << "," << n_dstar << "," << n_a3 << "," << n_he4 << "," << n_a4_exc << ","
                << n_delta << "," << n_pi << ","
                << st.collisions_elastic << "," << st.collisions_inelastic_2to2 << ","
                << st.formations_2to1 << "," << st.decays_1to2 << "," << st.max_prob_seen << ","
                << obs.counts[PION_MINUS] << "," << obs.counts[PION_ZERO] << "," << obs.counts[PION_PLUS] << ","
                << rho_kz_sin << "\n";
        }
    };

    int ctrp_frame_idx = 0;
    auto make_ctrp_meta = [&](int step_i, double t_i, double ekin, double epot, bool decayed) {
        CtrpMetadata m{};
        m.n_events = std::max(1, n_test);
        m.oversample = std::max(1, fo_cfg.oversample_factor);
        m.step = step_i;
        m.decayed_to_stable = decayed;
        m.periodic_box = (gcfg.boundary == BoundaryMode::PeriodicBox);
        m.qmd_engine = use_qmd;
        m.t_fm = t_i;
        m.elab_amev = is_hic_scenario ? elab_amev : 0.0;
        m.impact_b_fm = is_hic_scenario ? impact_b : 0.0;
        m.y_cm_beam = is_hic_scenario ? y_cm_beam : 0.0;
        m.E_kin_gev = ekin;
        m.E_pot_gev = epot;
        m.box_L_fm = box_L;
        m.n_fr_fm3 = fo_cfg.n_fr_fm3;
        return m;
    };

    auto write_ctrp_frame_if_needed = [&](int step_i, double t_i, double ekin, double epot,
                                          const std::vector<HostParticle>& snap) {
        if (frames_ctrp_dir.empty() || frames_every <= 0 || (step_i % frames_every != 0)) return;
        char fpath[512];
        std::snprintf(fpath, sizeof(fpath), "%s/frame_%04d.ctrp", frames_ctrp_dir.c_str(), ctrp_frame_idx++);
        write_ctrp_particles(fpath, snap, make_ctrp_meta(step_i, t_i, ekin, epot, false));
    };

    auto save_final_ctrp_and_manifest = [&](const std::vector<HostParticle>& raw_final,
                                            double ekin_f, double epot_f, double rel_dH, double dP_mag,
                                            long long dB, long long dQ, double elapsed_s) {
        std::size_t n_written = 0;
        if (!out_particles_path.empty()) {
            const std::vector<HostParticle> out_p = decay_final_ctrp
                ? (is_cf_direct_int ? decay_all_unstable_deterministic(raw_final)
                                    : decay_all_unstable_for_detection(raw_final, step_cfg.seed))
                : raw_final;
            if (write_ctrp_particles(out_particles_path, out_p,
                                     make_ctrp_meta(n_steps, n_steps * dt_fm, ekin_f, epot_f, decay_final_ctrp))) {
                n_written = out_p.size();
                const auto fsz = std::filesystem::exists(out_particles_path)
                    ? std::filesystem::file_size(out_particles_path) : 0ULL;
                std::printf(" Output CTRP    : %s (%zu rows, %.2f MB, 64B-aligned Polars/Pandas binary)\n",
                            out_particles_path.c_str(), n_written, static_cast<double>(fsz) / (1024.0 * 1024.0));
            }
        }
        if (!out_dir.empty()) {
            std::ofstream mf(out_dir + "/run_manifest.json");
            mf << "{\n"
               << "  \"mode\": \"" << mode << "\",\n"
               << "  \"transport\": \"" << (use_qmd ? "qmd" : "buu") << "\",\n"
               << "  \"eos\": \"" << eos_name << "\",\n"
               << "  \"k0_mev\": " << act_k0_mev << ",\n"
               << "  \"q0_mev\": " << act_q0_mev << ",\n"
               << "  \"esym_mev\": " << act_esym_mev << ",\n"
               << "  \"L_sym_mev\": " << act_L_mev << ",\n"
               << "  \"extended_skyrme\": " << ((eos_active && (use_qmd ? qeos.extended_skyrme : mf_cfg.extended_skyrme)) ? "true" : "false") << ",\n"
               << "  \"inel_model\": \"" << inel_model_str << "\",\n"
               << "  \"n_events\": " << std::max(1, n_test) << ",\n"
               << "  \"fo_oversample\": " << std::max(1, fo_cfg.oversample_factor) << ",\n"
               << "  \"steps\": " << n_steps << ",\n"
               << "  \"dt_fm\": " << dt_fm << ",\n"
               << "  \"t_max_fm\": " << (n_steps * dt_fm) << ",\n"
               << "  \"elab_amev\": " << (is_hic_scenario ? elab_amev : 0.0) << ",\n"
               << "  \"impact_b_fm\": " << (is_hic_scenario ? impact_b : 0.0) << ",\n"
               << "  \"y_cm_beam\": " << (is_hic_scenario ? y_cm_beam : 0.0) << ",\n"
               << "  \"n_fr_fm3\": " << fo_cfg.n_fr_fm3 << ",\n"
               << "  \"n_final_particles\": " << n_written << ",\n"
               << "  \"decayed_to_stable\": " << (decay_final_ctrp ? "true" : "false") << ",\n"
               << "  \"rel_dH\": " << rel_dH << ",\n"
               << "  \"dP_gev\": " << dP_mag << ",\n"
               << "  \"dB\": " << dB << ",\n"
               << "  \"dQ\": " << dQ << ",\n"
               << "  \"wall_time_s\": " << elapsed_s << ",\n"
               << "  \"files\": {\n"
               << "    \"config_resolved\": \"config_resolved.toml\",\n"
               << "    \"particles_final\": \"" << std::filesystem::path(out_particles_path).filename().string() << "\","
               << (out_particles_iso_path.empty() ? "\n" : ("\n    \"particles_final_iso\": \"" + std::filesystem::path(out_particles_iso_path).filename().string() + "\",\n"))
               << "    \"timeseries_csv\": \"" << std::filesystem::path(csv_path).filename().string() << "\""
               << (flow_csv_path.empty() ? "\n" : (",\n    \"flow_fopi_csv\": \"" + std::filesystem::path(flow_csv_path).filename().string() + "\"\n"))
               << "  }\n"
               << "}\n";
        }
    };

    struct CfGridResult {
        std::vector<double> tot;
        double surf_bqe[3] = {0.0, 0.0, 0.0};
        double cf_cons[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double b_halo = 0.0;
        double mean_t_mev = 0.0;
        int n_elems = 0;
    };

    auto eval_cf_surf_to_grid = [&](CooperFryeHypersurface& surf_ref,
                                    const std::vector<HostParticle>& halo_vec,
                                    bool include_halo_in_grid,
                                    int nev_use) -> CfGridResult {
        constexpr int NSP = 6, NY = 120, NPT = 200;
        constexpr int SIDS[NSP] = {0, 1, 2, 6, 7, 8};
        constexpr double YMIN = -1.2, YMAX = 1.2, DY = (YMAX - YMIN) / NY;
        constexpr double PMIN = 0.0, PMAX = 4.0, DPT = (PMAX - PMIN) / NPT;
        CfGridResult res{};
        res.tot.assign(NSP * NY * NPT * 3, 0.0);
        res.n_elems = surf_ref.num_elements();

        if (is_cf_direct_int) {
            cf_gpu::integrate_surface_to_grid_unbinned(
                surf_ref, fo_cfg, fo_eos_active, is_cf_outward_int, res.surf_bqe, res.cf_cons, res.tot, &res.mean_t_mev);
        } else {
            for (const auto& e : surf_ref.elements()) {
                res.surf_bqe[0] += e.dB_hydro; res.surf_bqe[1] += e.dQ_hydro; res.surf_bqe[2] += e.dP_hydro[0];
            }
            const std::vector<HostParticle> raw_mc = surf_ref.sample_particles(nev_use, step_cfg.seed, true);
            res.mean_t_mev = surf_ref.mean_T_mev();
            const double inv_nev = 1.0 / static_cast<double>(std::max(1, nev_use));
            for (const auto& hp : raw_mc) {
                const SpeciesInfo sp_p = get_species_info(hp.species);
                if (sp_p.baryon_num < 1) continue;
                const double we = hp.weight * inv_nev;
                res.cf_cons[0] += we * sp_p.baryon_num; res.cf_cons[1] += we * sp_p.charge;
                res.cf_cons[2] += we * hp.E; res.cf_cons[3] += we * hp.px; res.cf_cons[4] += we * hp.py; res.cf_cons[5] += we * hp.pz;
            }
            for_each_decayed_particle(raw_mc, false, step_cfg.seed, [&](const HostParticle& d) {
                int s_i = -1;
                for (int k = 0; k < NSP; ++k) if (d.species == SIDS[k]) { s_i = k; break; }
                if (s_i < 0) return;
                const double pt = std::hypot(d.px, d.py);
                const double ycm = 0.5 * std::log(std::max(1e-12, d.E + d.pz) / std::max(1e-12, d.E - d.pz));
                const int iy = static_cast<int>(std::floor((ycm - YMIN) / DY));
                const int ip = static_cast<int>(std::floor((pt - PMIN) / DPT));
                if (iy < 0 || iy >= NY || ip < 0 || ip >= NPT) return;
                const double inv_pt = 1.0 / std::max(1e-12, pt);
                const double cx = d.px * inv_pt, sy = d.py * inv_pt;
                const double we = d.weight * inv_nev;
                double* cell = res.tot.data() + (((s_i * NY + iy) * NPT + ip) * 3);
                cell[0] += we; cell[1] += we * cx; cell[2] += we * (cx * cx - sy * sy);
            });
        }

        const double inv_nev = 1.0 / static_cast<double>(std::max(1, nev_use));
        for (const auto& hp : halo_vec) {
            const SpeciesInfo sp_h = get_species_info(hp.species);
            if (sp_h.baryon_num < 1) continue;
            const double we = host_particle_weight(hp) * inv_nev;
            res.b_halo += we * sp_h.baryon_num;
            if (!include_halo_in_grid) continue;
            int s_i = -1;
            for (int k = 0; k < NSP; ++k) if (hp.species == SIDS[k]) { s_i = k; break; }
            if (s_i < 0) continue;
            const double pt = std::hypot(hp.px, hp.py);
            const double ycm = 0.5 * std::log(std::max(1e-12, hp.E + hp.pz) / std::max(1e-12, hp.E - hp.pz));
            const int iy = static_cast<int>(std::floor((ycm - YMIN) / DY));
            const int ip = static_cast<int>(std::floor((pt - PMIN) / DPT));
            if (iy < 0 || iy >= NY || ip < 0 || ip >= NPT) continue;
            const double inv_pt = 1.0 / std::max(1e-12, pt);
            const double cx = hp.px * inv_pt, sy = hp.py * inv_pt;
            double* cell = res.tot.data() + (((s_i * NY + iy) * NPT + ip) * 3);
            cell[0] += we; cell[1] += we * cx; cell[2] += we * (cx * cx - sy * sy);
        }
        return res;
    };

    auto combine_cf_grid_results = [](std::initializer_list<const CfGridResult*> parts) -> CfGridResult {
        CfGridResult out{};
        double w_t = 0.0, wt_sum = 0.0;
        for (const CfGridResult* p : parts) {
            if (!p) continue;
            if (out.tot.empty()) out.tot.assign(p->tot.size(), 0.0);
            for (std::size_t m = 0; m < p->tot.size(); ++m) out.tot[m] += p->tot[m];
            for (int k = 0; k < 3; ++k) out.surf_bqe[k] += p->surf_bqe[k];
            for (int k = 0; k < 6; ++k) out.cf_cons[k] += p->cf_cons[k];
            out.b_halo += p->b_halo;
            out.n_elems += p->n_elems;
            const double wb = std::fabs(p->surf_bqe[0]);
            wt_sum += wb * p->mean_t_mev;
            w_t += wb;
        }
        if (w_t > 1.0e-12) out.mean_t_mev = wt_sum / w_t;
        return out;
    };

    auto write_cf_grid_json = [&](const std::string& out_path, const CfGridResult& res,
                                  int nev_use, const char* src_tag, double dt_s) {
        if (out_path.empty()) return;
        constexpr int NSP = 6, NY = 120, NPT = 200;
        const char* SNAMES[NSP] = {"p", "n", "d", "t", "3He", "4He"};
        constexpr double YMIN = -1.2, YMAX = 1.2;
        constexpr double PMIN = 0.0, PMAX = 4.0;
        std::ofstream jf(out_path);
        jf << std::setprecision(8) << "{\"n_events\":" << nev_use << ",\"n_elems\":" << res.n_elems
           << ",\"mean_T_fr_mev\":" << res.mean_t_mev << ",\"B_halo\":" << res.b_halo
           << ",\"halo_in_grid\":" << (cf_grid_halo ? "true" : "false")
           << ",\"B_surf\":" << res.surf_bqe[0] << ",\"Q_surf\":" << res.surf_bqe[1] << ",\"E_surf_gev\":" << res.surf_bqe[2]
           << ",\"B_cf\":" << res.cf_cons[0] << ",\"Q_cf\":" << res.cf_cons[1] << ",\"E_cf_gev\":" << res.cf_cons[2]
           << ",\"Pmag_cf_gev\":" << std::sqrt(res.cf_cons[3]*res.cf_cons[3] + res.cf_cons[4]*res.cf_cons[4] + res.cf_cons[5]*res.cf_cons[5])
           << ",\"ymin\":" << YMIN << ",\"ymax\":" << YMAX << ",\"ny\":" << NY
           << ",\"pmin\":" << PMIN << ",\"pmax\":" << PMAX << ",\"npt\":" << NPT << ",\"species\":{";
        for (int s = 0; s < NSP; ++s) {
            if (s > 0) jf << ",";
            jf << "\"" << SNAMES[s] << "\":[";
            bool first = true;
            for (int iy = 0; iy < NY; ++iy) {
                for (int ip = 0; ip < NPT; ++ip) {
                    const double* c = res.tot.data() + (((s * NY + iy) * NPT + ip) * 3);
                    if (std::fabs(c[0]) <= 1e-10) continue;
                    if (!first) jf << ",";
                    first = false;
                    jf << "[" << iy << "," << ip << "," << c[0] << "," << c[1] << "," << c[2] << "]";
                }
            }
            jf << "]";
        }
        jf << "}}\n";
        std::printf(" Streamed CFSF  : %-18s | elems=%7d | <T_fr>=%5.2f MeV | B_cf=%7.3f/%7.3f (+halo=%6.3f -> %7.3f) | E_cf=%7.3f/%7.3f GeV | %.2f s\n",
                    src_tag, res.n_elems, res.mean_t_mev,
                    res.cf_cons[0], res.surf_bqe[0], res.b_halo, res.cf_cons[0] + res.b_halo,
                    res.cf_cons[2], res.surf_bqe[2], dt_s);
    };

    auto stream_write_cf_grid = [&](CooperFryeHypersurface& surf_ref,
                                    const std::vector<HostParticle>& halo_vec,
                                    int nev_use, const char* src_tag,
                                    const std::string& target_path) {
        const auto t_g0 = std::chrono::high_resolution_clock::now();
        const CfGridResult res = eval_cf_surf_to_grid(surf_ref, halo_vec, cf_grid_halo, nev_use);
        const double dt_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_g0).count();
        write_cf_grid_json(target_path, res, nev_use, src_tag, dt_s);
    };

    if (!in_surface_path.empty()) {
        const auto t_s0 = std::chrono::high_resolution_clock::now();
        fo_cfg.mode = ClusterMode::FreezeoutThermal;
        CooperFryeHypersurface cf_surf_in(fo_cfg, gcfg);
        CooperFryeHypersurface::CfsfHeader shdr{};
        if (!cf_surf_in.read_elements_binary(in_surface_path, shdr)) {
            std::fprintf(stderr, "Failed to read binary freeze-out hypersurface: %s\n", in_surface_path.c_str());
            return 1;
        }
        n_test = std::max(1, shdr.n_events);
        elab_amev = shdr.elab_amev;
        impact_b = shdr.impact_b_fm;
        if (elab_amev > 0.0) {
            const double e_tot_lab = phys::MASS_NUCLEON_AVG + elab_amev * 1.0e-3;
            const double p_lab = std::sqrt(std::max(0.0, e_tot_lab * e_tot_lab - phys::MASS_NUCLEON_AVG * phys::MASS_NUCLEON_AVG));
            y_cm_beam = 0.5 * std::atanh(p_lab / (e_tot_lab + phys::MASS_NUCLEON_AVG));
        }
        if (test_single_cf_elem) {
            const auto& els = cf_surf_in.elements();
            const double b_tot = cf_surf_in.total_baryon_flux(), q_tot = cf_surf_in.total_charge_flux();
            const double yp_s = (std::fabs(b_tot) > 1e-9) ? std::clamp(q_tot / b_tot, 0.02, 0.98) : 0.40;
            std::vector<std::size_t> picks;
            for (std::size_t i = 0; i < els.size() && picks.size() < 4; ++i) {
                if (els[i].dB_hydro > 5.0e-4 && els[i].dSigma0_star > 3.0e-3 && els[i].e_th_gev > 0.015) {
                    picks.push_back(i);
                    i += els.size() / 6;
                }
            }
            for (std::size_t i = 0; i < els.size(); ++i) {
                if (els[i].dB_hydro > 2.0e-4 && std::fabs(els[i].dSigma0_star) < 0.20 * std::hypot(els[i].dSigma_vec_star[0], els[i].dSigma_vec_star[1])) {
                    picks.push_back(i); break;
                }
            }
            for (std::size_t i = 0; i < els.size(); ++i) {
                if (els[i].dB_hydro < -2.0e-4 && els[i].dP_hydro[0] < -2.0e-4) {
                    picks.push_back(i); break;
                }
            }
            FreezeoutConfig cfg_off = fo_cfg; cfg_off.include_freezeout_potential = false;
            std::printf("=== Single-Element Exact (dB, dQ, dE) Conservation Unit Test (%s, eos.enabled=%d) ===\n",
                        in_surface_path.c_str(), fo_eos_active.enabled ? 1 : 0);
            for (std::size_t idx : picks) {
                const auto& e = els[idx];
                const auto d_off = cf_gpu::evaluate_single_element_exact(e, idx, cfg_off, fo_eos_active, is_cf_outward_int, yp_s);
                const auto d_on  = cf_gpu::evaluate_single_element_exact(e, idx, fo_cfg,  fo_eos_active, is_cf_outward_int, yp_s);
                std::printf("  el[%7zu] t=%5.1f nB=%.4f Yp=%.3f ds0*=%+.4f eth_st=%+6.2f->%+6.2f MeV T=%5.2f MeV beta=%.4f\n",
                            idx, e.t_fm, e.nB_fm3, e.Yp, e.dSigma0_star, e.e_th_gev * 1e3, d_on.e_th_used_mev, d_on.T_mev, d_on.beta_p);
                std::printf("    Hydro      : dB=%+.7f | dQ=%+.7f | dE=%+.7f GeV\n", e.dB_hydro, e.dQ_hydro, e.dP_hydro[0]);
                std::printf("    Free CF    : dB=%+.7f | dQ=%+.7f | dE=%+.7f GeV (dE=%+.3f%%)\n",
                            d_off.B_cf, d_off.Q_cf, d_off.E_cf_gev, 100.0 * (d_off.E_cf_gev - e.dP_hydro[0]) / e.dP_hydro[0]);
                std::printf("    U(rho,p)CF : dB=%+.7f | dQ=%+.7f | dE=%+.7f GeV (dE=%+.5f%%)\n",
                            d_on.B_cf, d_on.Q_cf, d_on.E_cf_gev, 100.0 * (d_on.E_cf_gev - e.dP_hydro[0]) / e.dP_hydro[0]);
            }
            return 0;
        }
        if (!out_cf_grid_path.empty()) {
            const std::vector<HostParticle> empty_halo;
            stream_write_cf_grid(cf_surf_in, empty_halo, n_test, in_surface_path.c_str(), out_cf_grid_path);
            return 0;
        }

        const std::vector<HostParticle> raw_surf = cf_surf_in.sample_particles(n_test, step_cfg.seed, true);
        const double dt_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_s0).count();
        std::printf(" Loaded CFSF    : %s (%llu elements, n_events=%d, mode=%s) -> %zu quad nodes in %.2f s\n",
                    in_surface_path.c_str(), static_cast<unsigned long long>(shdr.n_elements), n_test,
                    is_cf_outward_int ? "direct-outward-integrate" : (is_cf_direct_int ? "direct-integrate" : cf_mode_str.c_str()),
                    raw_surf.size(), dt_s);
        if (!out_particles_path.empty()) save_final_ctrp_and_manifest(raw_surf, 0.0, 0.0, 0.0, 0.0, 0, 0, dt_s);
        return 0;
    }

    if (use_qmd) {
        QmdConfig qcfg{};
        qcfg.n_events = std::max(1, n_test);
        qcfg.width_L_fm2 = qmd_L_fm2;
        qcfg.dt_fm = dt_fm;
        qcfg.collision_substeps = substeps;
        qcfg.pauli_blocking = step_cfg.pauli_blocking || antisym_qmd;
        qcfg.antisymmetrized = antisym_qmd;
        qcfg.in_medium_energy_conservation = step_cfg.in_medium_energy_conservation;
        qcfg.in_medium_cross_sections = step_cfg.in_medium_cross_sections;
        qcfg.subcell_grad_deconv = subcell_deconv;
        qcfg.wigner_hcgf = wigner_hcgf;
        qcfg.wigner_samples = wigner_samples;
        qcfg.wigner_sigma_r_fm = wigner_sigma_fm;
        qcfg.seed = step_cfg.seed;

        QmdEnsemble qmd(qcfg, qeos, xs_cfg, rxn_cfg, gcfg);
        if (!init_particles_path.empty()) {
            std::vector<std::vector<HostParticle>> evs(qcfg.n_events);
            if (loaded_file_events <= 1 && qcfg.n_events > 1) {
                for (int e = 0; e < qcfg.n_events; ++e) {
                    evs[e] = host_init;
                    for (auto& hp : evs[e]) hp.event_id = e;
                }
            } else {
                for (const auto& hp : host_init) {
                    evs[std::clamp(hp.event_id, 0, qcfg.n_events - 1)].push_back(hp);
                }
            }
            qmd.upload_event_lists(evs);
        } else if (is_hic_scenario) {
            qmd.init_heavy_ion(A_nuc, Z_nuc, elab_amev, impact_b, y_cm_beam);
        } else {
            const int per_ev = std::max(2, n_particles / qcfg.n_events);
            std::vector<std::vector<HostParticle>> evs(qcfg.n_events);
            for (int e = 0; e < qcfg.n_events; ++e) {
                evs[e] = (mode == "slabs")
                    ? init_colliding_slabs(per_ev, gcfg, 0.48, 0.35 * T_gev, mu_B_gev, mu_Q_gev, mix, step_cfg.seed + 97ULL * e)
                    : make_box_sample(per_ev, 1, step_cfg.seed + 97ULL * e);
            }
            qmd.upload_event_lists(evs);
        }

        const bool split_sep = (hcgf_split_str == "separate" || hcgf_split_str == "on" || hcgf_split_str == "compare");
        const bool split_cmp = (hcgf_split_str == "compare");
        const bool need_sum_surf = (!split_sep) || split_cmp || !out_particles_path.empty() || !out_particles_iso_path.empty() || !flow_csv_path.empty();
        CooperFryeHypersurface cf_surf(fo_cfg, gcfg);
        CooperFryeHypersurface cf_surf_part(fo_cfg, gcfg), cf_surf_spec_p(fo_cfg, gcfg), cf_surf_spec_t(fo_cfg, gcfg);
        std::vector<HostParticle> halo_part, halo_spec_p, halo_spec_t;
        bool sep_halos_captured = false;
        double epot0 = 0.0;
        const GlobalObservables obs0 = qmd.compute_observables(epot0);
        const double H_tot0 = obs0.E_tot + epot0;
        const auto t_wall_start = std::chrono::high_resolution_clock::now();

        for (int step = 0; step <= n_steps; ++step) {
            const double t_now = step * dt_fm;
            const bool do_tmunu = (!dump_tmunu_dir.empty() && (step % dump_tmunu_every == 0));
            const bool do_cf_slice = (gcfg.boundary != BoundaryMode::PeriodicBox) &&
                                     (cluster_mode == ClusterMode::FreezeoutThermal) &&
                                     ((step % freezeout_every == 0 && t_now >= fo_cfg.min_time_fm) || step == n_steps);
            if ((do_cf_slice && need_sum_surf) || do_tmunu) {
                const double mark_nfr = (do_cf_slice && need_sum_surf) ? fo_cfg.n_fr_fm3 : -1.0;
                const HcgfGridSnapshot& snap = qmd.compute_hcgf_snapshot(true, mark_nfr, -1);
                if (do_tmunu) write_hcgf_tmunu_binary(dump_tmunu_dir, tmunu_idx++, step, t_now, gcfg, snap);
                if (do_cf_slice && need_sum_surf) {
                    cf_surf.push_slice(step, t_now, snap, true);
                    if (step == n_steps) cf_surf.finalize_cap(step, t_now, snap);
                }
            }
            if (do_cf_slice && split_sep) {
                qmd.latch_hcgf_subgroups();
                CooperFryeHypersurface* g_surfs[3] = {&cf_surf_part, &cf_surf_spec_p, &cf_surf_spec_t};
                std::vector<HostParticle>* g_halos[3] = {&halo_part, &halo_spec_p, &halo_spec_t};
                for (int g = 0; g < 3; ++g) {
                    const HcgfGridSnapshot& snap_g = qmd.compute_hcgf_snapshot(true, -1.0, g);
                    if (!sep_halos_captured) qmd.extract_halo_for_snapshot(snap_g, fo_cfg.n_fr_fm3, g, *g_halos[g]);
                    g_surfs[g]->push_slice(step, t_now, snap_g, true);
                    if (step == n_steps) g_surfs[g]->finalize_cap(step, t_now, snap_g);
                }
                sep_halos_captured = true;
            }

            const bool do_frame = (!dump_dir.empty() && (step % dump_every == 0));
            const bool do_ctrp_frame = (!frames_ctrp_dir.empty() && frames_every > 0 && (step % frames_every == 0));
            const bool do_hydro = (!dump_hydro_dir.empty() && (step % dump_hydro_every == 0));
            const bool do_print = (step % report_every == 0) || (step == n_steps);
            const bool do_csv = csv.is_open();
            if (do_print || do_csv || do_frame || do_ctrp_frame || do_hydro) {
                double epot = 0.0;
                const GlobalObservables obs = qmd.compute_observables(epot);
                const StepStats st = qmd.read_stats();
                double rkz = 0.0;
                if (do_csv || do_frame || do_ctrp_frame || do_hydro) {
                    const auto host_snap = qmd.download_all();
                    if (do_csv && std::fabs(standing_wave_amp) > 1.0e-9) rkz = compute_rho_kz_sin(host_snap);
                    if (do_frame) write_binary_frame(dump_dir, frame_idx++, step, t_now, gcfg, obs, st, host_snap, dump_limit);
                    if (do_ctrp_frame) write_ctrp_frame_if_needed(step, t_now, obs.E_tot, epot, host_snap);
                    if (do_hydro) write_hydro_grid_binary(dump_hydro_dir, hydro_idx++, step, t_now, qcfg.n_events, gcfg, mf_cfg, host_snap);
                }
                if (do_print || do_csv) print_step_row(step, t_now, obs, st, epot, 0.0, rkz, do_print);
            }
            if (step < n_steps) qmd.step();
        }

        device_synchronize();
        double epot_f = 0.0;
        const GlobalObservables obs_final = qmd.compute_observables(epot_f);
        const double H_tot_final = obs_final.E_tot + epot_f;
        const StepStats final_stats = qmd.read_stats();

        std::vector<HostParticle> final_particles;
        long long halo_b = 0;
        CooperFryeConservationReport cf_rep{};
        const bool ran_cf = (cluster_mode == ClusterMode::FreezeoutThermal && gcfg.boundary != BoundaryMode::PeriodicBox);
        const bool stream_only_cf = (ran_cf && !out_cf_grid_path.empty() && out_particles_path.empty() &&
                                     out_particles_iso_path.empty() && flow_csv_path.empty());
        if (stream_only_cf) {
            if (need_sum_surf) {
                cf_surf.write_elements_csv();
                if (cf_surf.write_elements_binary(qcfg.n_events, is_hic_scenario ? elab_amev : 0.0, is_hic_scenario ? impact_b : 0.0)) {
                    const auto ssz = std::filesystem::exists(fo_cfg.surface_bin_path)
                        ? std::filesystem::file_size(fo_cfg.surface_bin_path) : 0ULL;
                    std::printf(" Output CFSF    : %s (%d elements, %.2f MB, 128B/element binary surface)\n",
                                fo_cfg.surface_bin_path.c_str(), cf_surf.num_elements(), static_cast<double>(ssz) / (1024.0 * 1024.0));
                }
            }
            if (!split_sep) {
                stream_write_cf_grid(cf_surf, qmd.halo_baryons(), qcfg.n_events, "Single-Grid-Sum", out_cf_grid_path);
            } else {
                const auto t_s0 = std::chrono::high_resolution_clock::now();
                const CfGridResult r_part = eval_cf_surf_to_grid(cf_surf_part, halo_part, cf_grid_halo, qcfg.n_events);
                const double dt_p = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_s0).count();
                const auto t_s1 = std::chrono::high_resolution_clock::now();
                const CfGridResult r_sp_p = eval_cf_surf_to_grid(cf_surf_spec_p, halo_spec_p, cf_grid_halo, qcfg.n_events);
                const CfGridResult r_sp_t = eval_cf_surf_to_grid(cf_surf_spec_t, halo_spec_t, cf_grid_halo, qcfg.n_events);
                const double dt_sp = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_s1).count();
                const CfGridResult r_spec = combine_cf_grid_results({&r_sp_p, &r_sp_t});
                const CfGridResult r_sep_all = combine_cf_grid_results({&r_part, &r_sp_p, &r_sp_t});
                std::printf(" HCGF Sub-Fluids: Part elems=%d (<T_fr>=%.2f MeV, B_cf=%.2f + halo=%.2f) | ProjSpec elems=%d (<T_fr>=%.2f MeV, B_cf=%.2f + halo=%.2f) | TargSpec elems=%d (<T_fr>=%.2f MeV, B_cf=%.2f + halo=%.2f)\n",
                            r_part.n_elems, r_part.mean_t_mev, r_part.cf_cons[0], r_part.b_halo,
                            r_sp_p.n_elems, r_sp_p.mean_t_mev, r_sp_p.cf_cons[0], r_sp_p.b_halo,
                            r_sp_t.n_elems, r_sp_t.mean_t_mev, r_sp_t.cf_cons[0], r_sp_t.b_halo);
                write_cf_grid_json(out_cf_grid_part_path, r_part, qcfg.n_events, "Participants-CF", dt_p);
                write_cf_grid_json(out_cf_grid_spec_path, r_spec, qcfg.n_events, "Spectators-CF", dt_sp);
                write_cf_grid_json(out_cf_grid_path, r_sep_all, qcfg.n_events, "Separate-Total", dt_p + dt_sp);
                if (split_cmp && !out_cf_grid_summed_path.empty()) {
                    stream_write_cf_grid(cf_surf, qmd.halo_baryons(), qcfg.n_events, "Single-Grid-Sum", out_cf_grid_summed_path);
                }
            }
        } else if (ran_cf) {
            final_particles = qmd.build_cooper_frye_final_state(cf_surf, halo_b, &cf_rep, is_cf_direct_int);
            cf_surf.write_elements_csv();
            if (cf_surf.write_elements_binary(qcfg.n_events, is_hic_scenario ? elab_amev : 0.0, is_hic_scenario ? impact_b : 0.0)) {
                const auto ssz = std::filesystem::exists(fo_cfg.surface_bin_path)
                    ? std::filesystem::file_size(fo_cfg.surface_bin_path) : 0ULL;
                std::printf(" Output CFSF    : %s (%d elements, %.2f MB, 128B/element binary surface)\n",
                            fo_cfg.surface_bin_path.c_str(), cf_surf.num_elements(), static_cast<double>(ssz) / (1024.0 * 1024.0));
            }
        } else {
            final_particles = qmd.download_all();
        }

        const double elapsed_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_wall_start).count();
        const double rel_dH = std::fabs(H_tot_final - H_tot0) / std::fabs(H_tot0);
        const double dP_mag = std::sqrt(
            (obs_final.Px_tot - obs0.Px_tot) * (obs_final.Px_tot - obs0.Px_tot) +
            (obs_final.Py_tot - obs0.Py_tot) * (obs_final.Py_tot - obs0.Py_tot) +
            (obs_final.Pz_tot - obs0.Pz_tot) * (obs_final.Pz_tot - obs0.Pz_tot));

        std::printf("---------------------------------------------------------------------------------------\n");
        std::printf(" Conservation   : |dH|/H = %.3e | |dP| = %.3e GeV/c | dB = %lld | dQ = %lld\n",
                    rel_dH, dP_mag, obs_final.baryon_tot - obs0.baryon_tot, obs_final.charge_tot - obs0.charge_tot);
        std::printf(" Max Prob Seen  : %.4f (overflows: %llu, Pauli blocked: %llu) | Active: %d -> %d\n",
                    final_stats.max_prob_seen, final_stats.prob_overflows, final_stats.pauli_blocked, obs0.n_active, obs_final.n_active);
        if (ran_cf && !stream_only_cf) {
            const double p_tot_mag = std::sqrt(
                cf_rep.total_asymptotic.Px_gev * cf_rep.total_asymptotic.Px_gev +
                cf_rep.total_asymptotic.Py_gev * cf_rep.total_asymptotic.Py_gev +
                cf_rep.total_asymptotic.Pz_gev * cf_rep.total_asymptotic.Pz_gev);
            std::printf(" Cooper-Frye 4D : %d elements [%s] (n_fr=%.3f fm^-3, <T_fr>=%.2f MeV, neg_flux=%.2f%%, %lld clusters)\n",
                        cf_surf.num_elements(), is_cf_outward_int ? "direct-outward-integrate" : (is_cf_direct_int ? "direct-integrate" : cf_mode_str.c_str()),
                        fo_cfg.n_fr_fm3, cf_surf.mean_T_mev(), 100.0 * cf_rep.neg_flux_baryon_frac, cf_surf.clusters_sampled());
            std::printf(" CF 5D Conserv. : B=%.3f/%.3f (surf %.2f, CF %.2f + halo %.2f) | Q=%.3f/%.3f (surf %.2f, CF %.2f + halo %.2f + pi %.2f) | E=%.3f/%.3f GeV | |P|=%.3e GeV/c\n",
                        cf_rep.total_asymptotic.B, cf_rep.qmd_initial.B, cf_rep.hcgf_surface.B, cf_rep.cf_particlized.B, cf_rep.halo_baryons.B,
                        cf_rep.total_asymptotic.Q, cf_rep.qmd_initial.Q, cf_rep.hcgf_surface.Q, cf_rep.cf_particlized.Q, cf_rep.halo_baryons.Q, cf_rep.free_pions.Q,
                        cf_rep.total_asymptotic.E_gev, cf_rep.qmd_initial.E_gev, p_tot_mag);
        }
        std::printf(" Wall Time      : %.3f s (%.2f ms/step, %.3f ms/event)\n",
                    elapsed_s, 1000.0 * elapsed_s / std::max(1, n_steps), 1000.0 * elapsed_s / qcfg.n_events);
        if (stream_only_cf) {
            std::printf("=======================================================================================\n");
            return 0;
        }
        save_final_ctrp_and_manifest(final_particles, obs_final.E_tot, epot_f, rel_dH, dP_mag,
                                     obs_final.baryon_tot - obs0.baryon_tot, obs_final.charge_tot - obs0.charge_tot, elapsed_s);
        if (!out_particles_iso_path.empty() && ran_cf) {
            const bool prev_aniso = fo_cfg.local_anisotropy;
            cf_surf.set_local_anisotropy(false);
            long long halo_iso = 0;
            CooperFryeConservationReport rep_iso{};
            const std::vector<HostParticle> raw_iso = qmd.build_cooper_frye_final_state(cf_surf, halo_iso, &rep_iso, is_cf_direct_int, false);
            cf_surf.set_local_anisotropy(prev_aniso);
            const std::vector<HostParticle> out_iso = decay_final_ctrp
                ? (is_cf_direct_int ? decay_all_unstable_deterministic(raw_iso)
                                    : decay_all_unstable_for_detection(raw_iso, step_cfg.seed))
                : raw_iso;
            if (write_ctrp_particles(out_particles_iso_path, out_iso,
                                     make_ctrp_meta(n_steps, n_steps * dt_fm, obs_final.E_tot, epot_f, decay_final_ctrp))) {
                std::printf(" Output CTRP ISO: %s (%zu rows, paired Anisotropy=OFF)\n",
                            out_particles_iso_path.c_str(), out_iso.size());
            }
        }
        std::printf("=======================================================================================\n");

        if (is_hic_scenario || !flow_csv_path.empty()) {
            compute_and_write_fopi_flow(final_particles, qcfg.n_events, y_cm_beam, flow_csv_path, step_cfg.seed, is_cf_direct_int);
        }
        return 0;
    }

    ParticleSystem particles;
    particles.upload(host_init);
    SpatialGrid grid(gcfg);
    MeanFieldGrid mean_field(mf_cfg, gcfg);
    mean_field.rebuild_potentials(particles, n_test);
    TransportStepper stepper(step_cfg, xs_cfg, rxn_cfg);
    FreezeoutCellClusterizer fo_clusterizer(fo_cfg, gcfg);
    CooperFryeHypersurface cf_surf_buu(fo_cfg, gcfg);
    HcgfGpuWorkspace hcgf_ws_buu;
    ObservableCalculator obs_calc;

    const GlobalObservables obs0 = obs_calc.compute(particles);
    const double H_tot0 = obs0.E_tot + mean_field.compute_potential_energy_test_gev(n_test);
    const auto t_wall_start = std::chrono::high_resolution_clock::now();

    for (int step = 0; step <= n_steps; ++step) {
        const double t_now = step * dt_fm;
        const bool do_tmunu = (!dump_tmunu_dir.empty() && (step % dump_tmunu_every == 0));
        if (use_cf_hypersurface) {
            const bool do_cf_slice = (cluster_mode == ClusterMode::FreezeoutThermal) &&
                                     ((step % freezeout_every == 0 && t_now >= fo_cfg.min_time_fm) || step == n_steps);
            if (do_cf_slice || do_tmunu) {
                const HcgfGridSnapshot& snap = hcgf_ws_buu.compute(particles, n_test, gcfg, mf_cfg, false, true);
                if (do_tmunu) write_hcgf_tmunu_binary(dump_tmunu_dir, tmunu_idx++, step, t_now, gcfg, snap);
                if (do_cf_slice) {
                    cf_surf_buu.push_slice(step, t_now, snap, true);
                    if (step == n_steps) cf_surf_buu.finalize_cap(step, t_now, snap);
                }
            }
        } else {
            const bool do_fo_check = (gcfg.boundary != BoundaryMode::PeriodicBox) &&
                                     (cluster_mode == ClusterMode::FreezeoutThermal) &&
                                     ((step % freezeout_every == 0 && t_now >= fo_cfg.peak_track_time_fm) || step == n_steps);
            if (do_fo_check || do_tmunu) {
                const HcgfGridSnapshot tmunu_snap = fo_clusterizer.process_step(
                    particles, step, t_now, n_test, mf_cfg, step_cfg.seed, (step == n_steps), do_tmunu);
                if (do_tmunu) write_hcgf_tmunu_binary(dump_tmunu_dir, tmunu_idx++, step, t_now, gcfg, tmunu_snap);
            }
        }

        const bool do_frame = (!dump_dir.empty() && (step % dump_every == 0));
        const bool do_ctrp_frame = (!frames_ctrp_dir.empty() && frames_every > 0 && (step % frames_every == 0));
        const bool do_hydro = (!dump_hydro_dir.empty() && (step % dump_hydro_every == 0));
        const bool do_print = (step % report_every == 0) || (step == n_steps);
        const bool do_csv = csv.is_open();
        if (do_print || do_csv || do_frame || do_ctrp_frame || do_hydro) {
            const GlobalObservables obs = obs_calc.compute(particles);
            const StepStats st = stepper.read_stats();
            std::vector<HostParticle> host_snap;
            if (do_frame || do_ctrp_frame || do_hydro || (do_csv && std::fabs(standing_wave_amp) > 1.0e-9)) host_snap = particles.download();
            double epot = 0.0, contrast = 0.0, rkz = 0.0;
            if (do_csv || do_ctrp_frame) {
                mean_field.rebuild_potentials(particles, n_test);
                epot = mean_field.compute_potential_energy_test_gev(n_test);
                contrast = mean_field.density_contrast_rms();
                if (do_csv && std::fabs(standing_wave_amp) > 1.0e-9) rkz = compute_rho_kz_sin(host_snap);
            }
            if (do_print || do_csv) print_step_row(step, t_now, obs, st, epot, contrast, rkz, do_print);
            if (do_frame) write_binary_frame(dump_dir, frame_idx++, step, t_now, gcfg, obs, st, host_snap, dump_limit);
            if (do_ctrp_frame) write_ctrp_frame_if_needed(step, t_now, obs.E_tot, epot, host_snap);
            if (do_hydro) write_hydro_grid_binary(dump_hydro_dir, hydro_idx++, step, t_now, n_test, gcfg, mf_cfg, host_snap);
        }
        if (step < n_steps) stepper.step(particles, grid, &mean_field);
    }

    device_synchronize();
    const double elapsed_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t_wall_start).count();

    mean_field.rebuild_potentials(particles, n_test);
    const GlobalObservables obs_final = obs_calc.compute(particles);
    const double H_tot_final = obs_final.E_tot + mean_field.compute_potential_energy_test_gev(n_test);
    const StepStats final_stats = stepper.read_stats();
    const double rel_dH = std::fabs(H_tot_final - H_tot0) / std::fabs(H_tot0);
    const double dP_mag = std::sqrt(
        (obs_final.Px_tot - obs0.Px_tot) * (obs_final.Px_tot - obs0.Px_tot) +
        (obs_final.Py_tot - obs0.Py_tot) * (obs_final.Py_tot - obs0.Py_tot) +
        (obs_final.Pz_tot - obs0.Pz_tot) * (obs_final.Pz_tot - obs0.Pz_tot));

    std::printf("---------------------------------------------------------------------------------------\n");
    std::printf(" Conservation   : |dH|/H = %.3e | |dP| = %.3e GeV/c | dB = %lld | dQ = %lld\n",
                rel_dH, dP_mag, obs_final.baryon_tot - obs0.baryon_tot, obs_final.charge_tot - obs0.charge_tot);
    std::printf(" Max Prob Seen  : %.4f (overflows: %llu) | Active Particles: %d -> %d\n",
                final_stats.max_prob_seen, final_stats.prob_overflows, obs0.n_active, obs_final.n_active);

    std::vector<HostParticle> flow_input;
    if (use_cf_hypersurface && cluster_mode == ClusterMode::FreezeoutThermal) {
        flow_input = cf_surf_buu.sample_particles(n_test, step_cfg.seed);
        for (const auto& hp : particles.download()) {
            if (get_species_info(hp.species).baryon_num == 0) flow_input.push_back(hp);
        }
        cf_surf_buu.write_elements_csv();
        cf_surf_buu.write_elements_binary(n_test, is_hic_scenario ? elab_amev : 0.0, is_hic_scenario ? impact_b : 0.0);
        std::printf(" Cooper-Frye 4D : %d surface elements (n_fr=%.3f fm^-3, N_test=%d, M_over=%d) | int J_B.dSigma = %.2f B/ev | <T_fr> = %.2f MeV | %lld clusters\n",
                    cf_surf_buu.num_elements(), fo_cfg.n_fr_fm3, n_test, fo_cfg.oversample_factor,
                    cf_surf_buu.total_baryon_flux(), cf_surf_buu.mean_T_mev(), cf_surf_buu.clusters_sampled());
    } else {
        fo_clusterizer.write_freezeout_cells_csv();
        if (cluster_mode != ClusterMode::Microscopic) {
            std::printf(" Freeze-Out Grid: %d cells (n_B < %.3f fm^-3, M_over=%d) | %lld B -> %lld cl | back-inward: %lld (reabs N: %lld, remelt cl: %lld, thinned: %lld)\n",
                        fo_clusterizer.total_cells_frozen(), fo_cfg.n_fr_fm3, fo_cfg.oversample_factor,
                        fo_clusterizer.total_baryons_converted(), fo_clusterizer.total_clusters_formed(),
                        fo_clusterizer.back_emitted_total(),
                        fo_clusterizer.reabsorbed_nucleons(), fo_clusterizer.remelted_clusters(),
                        fo_clusterizer.thinned_oversamples());
        }
        if (is_hic_scenario || !flow_csv_path.empty() || !out_particles_path.empty()) flow_input = particles.download();
    }
    const double epot_buu_final = H_tot_final - obs_final.E_tot;
    std::printf(" Wall Time      : %.3f s (%.2f ms/step)\n", elapsed_s, 1000.0 * elapsed_s / std::max(1, n_steps));
    save_final_ctrp_and_manifest(flow_input, obs_final.E_tot, epot_buu_final, rel_dH, dP_mag,
                                 obs_final.baryon_tot - obs0.baryon_tot, obs_final.charge_tot - obs0.charge_tot, elapsed_s);
    if (!out_particles_iso_path.empty() && use_cf_hypersurface && cluster_mode == ClusterMode::FreezeoutThermal) {
        const bool prev_aniso = fo_cfg.local_anisotropy;
        cf_surf_buu.set_local_anisotropy(false);
        std::vector<HostParticle> raw_iso = cf_surf_buu.sample_particles(n_test, step_cfg.seed, false);
        cf_surf_buu.set_local_anisotropy(prev_aniso);
        for (const auto& hp : particles.download()) {
            if (get_species_info(hp.species).baryon_num == 0) raw_iso.push_back(hp);
        }
        const std::vector<HostParticle> out_iso = decay_final_ctrp
            ? (is_cf_direct_int ? decay_all_unstable_deterministic(raw_iso)
                                : decay_all_unstable_for_detection(raw_iso, step_cfg.seed))
            : raw_iso;
        if (write_ctrp_particles(out_particles_iso_path, out_iso,
                                 make_ctrp_meta(n_steps, n_steps * dt_fm, obs_final.E_tot, epot_buu_final, decay_final_ctrp))) {
            std::printf(" Output CTRP ISO: %s (%zu rows, paired Anisotropy=OFF)\n",
                        out_particles_iso_path.c_str(), out_iso.size());
        }
    }
    std::printf("=======================================================================================\n");

    if (is_hic_scenario || !flow_csv_path.empty()) {
        compute_and_write_fopi_flow(flow_input, n_test, y_cm_beam, flow_csv_path, step_cfg.seed);
    }
    return 0;
}
