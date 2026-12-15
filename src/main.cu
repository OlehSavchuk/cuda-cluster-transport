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
    const MeanFieldConfig md_stiff = make_mean_field_config(EOSPreset::MDStiff);
    std::ofstream f(path);
    f << "u_rho_over_rho0,ea_skyrme_soft_mev,ea_md_soft_mev,ea_md_stiff_mev,"
         "p_gev,uopt_skyrme_soft_mev,uopt_md_soft_mev,uopt_md_stiff_mev\n";
    double alpha1 = 1.0, da = 0.0, d2a = 0.0;
    cold_fermi_md_factors(1.0, md_soft.rho0_fm3, md_soft.Lambda_md_gev, alpha1, da, d2a);
    auto u_opt_rho0 = [&](const MeanFieldConfig& c, double p_gev) {
        const double u_md = 0.5 * c.C_md_gev * (alpha1 + 1.0 / (1.0 + (p_gev * p_gev) / (c.Lambda_md_gev * c.Lambda_md_gev)));
        return (c.A_sk_gev + c.B_sk_gev + u_md) * 1.0e3;
    };
    constexpr int N_PTS = 200;
    for (int i = 0; i < N_PTS; ++i) {
        const double u = 0.02 + 3.48 * static_cast<double>(i) / (N_PTS - 1);
        const double p_gev = 1.20 * static_cast<double>(i) / (N_PTS - 1);
        f << u << "," << cold_eos_energy_per_nucleon_gev(u, sk_soft) * 1.0e3 << ","
          << cold_eos_energy_per_nucleon_gev(u, md_soft) * 1.0e3 << ","
          << cold_eos_energy_per_nucleon_gev(u, md_stiff) * 1.0e3 << ","
          << p_gev << "," << u_opt_rho0(sk_soft, p_gev) << ","
          << u_opt_rho0(md_soft, p_gev) << "," << u_opt_rho0(md_stiff, p_gev) << "\n";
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
        "  --frames-every <int>               Save columnar CTRP trajectory frames every N steps in <out>/frames/ (0=off)\n"
        "  --decay-final <auto|on|off>        Decay unstable resonances before saving final CTRP table (default: auto)\n"
        "  --mode <qmd|hic|aniso|box|fireball|slabs|nucleosynthesis>\n"
        "  --transport <buu|qmd>              Transport engine (default: qmd for --mode qmd, else buu)\n"
        "  --nevents <int>                    Parallel QMD ensemble size M_ev (alias for --ntest)\n"
        "  --qmd-sigma <float>                QMD Gaussian spatial RMS width sigma_r [fm] (default: 0.85 -> L=0.7225 fm^2)\n"
        "  --qmd-L <float>                    QMD Gaussian wavepacket variance L = sigma_r^2 [fm^2] (default: 0.7225)\n"
        "  --fo-surface <cooper-frye|cell>    Freeze-out surface (default: cooper-frye in qmd, cell in buu)\n"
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
        "  --max-cluster-A <int>              Max nuclear mass A <= 6 (default: 6)\n"
        "  --nfr <float>                      Freeze-out baryon density n_fr [fm^-3] (default: 0.04)\n"
        "  --freezeout-every <int>            Steps between freeze-out checks (default: 2)\n"
        "  --freezeout-tmin <float>           Min time before freeze-out check [fm/c] (<0: auto)\n"
        "  --freezeout-cells-csv <path>       Write freeze-out hypersurface cells/elements to CSV\n"
        "  --reactions <all|elastic>          Enable full inelastic+BW network or elastic only\n"
        "  --eos <none|sm|hm|sm-nomd|hm-nomd|skyrme-soft|skyrme-stiff|md-soft|md-stiff>\n"
        "  --pauli <on|off>                   6D Pauli blocking (default: auto ON in hic/qmd)\n"
        "  --antisym <on|off>                 Antisymmetrized spin-resolved Slater-Gram + CoMD QMD state\n"
        "  --lorentz-qmd <on|off>             Lorentz-contracted covariant QMD wavepackets + canonical dp velocity\n"
        "  --pauli-pot <on|off>               Antisymmetrized phase-space Pauli exchange potential V_Pauli in QMD\n"
        "  --cf-pions <auto|on|off>           Cooper-Frye non-equilibrium mu_pi quasi-pion emission (default: auto ON in QMD)\n"
        "  --subcell-deconv <on|off>          Sub-cell CIC Hubble velocity-gradient thermal/shear deconvolution (default: on)\n"
        "  --sym-gamma <float>                Symmetry-energy density power gamma_sym in S_pot*(rho/rho0)^gamma_sym (default: 1.0)\n"
        "  --md-iso-mev <float>               Isovector Lane MDI strength C_md,iso [MeV] (<0: m_n*<m_p*, >0: m_n*>m_p*, default: 0)\n"
        "  --esym-mev <float>                 Target symmetry energy E_sym(rho0) [MeV] when recalibrating S_pot (<0: preset default)\n"
        "  --coulomb <on|off>                 Coulomb interaction (default: auto ON in hic/qmd)\n"
        "  --anisotropy <on|off>              Pratt-Torrieri momentum anisotropy (default: on)\n"
        "  --in-medium-ec <off|on|exact>      In-medium energy conservation\n"
        "  --in-medium-xs <on|off>            In-medium m* cross-section & angular Jacobian scaling (default: auto)\n"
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
    std::string cluster_mode_str = "freezeout", backflow_str = "ghost", sampling_str = "parcel";
    std::string flow_csv_path, dump_hydro_dir, dump_tmunu_dir, freezeout_cells_csv, csv_path, dump_dir;
    std::string dump_xs_path, dump_bw_path, dump_eos_path;
    std::string out_dir, out_particles_path, init_particles_path;

    double inelastic_scale = 1.0, dt_fm = 0.20, box_L = 20.0, temp_mev = 55.0, muB_mev = 780.0, qmd_L_fm2 = 0.7225;
    double cluster_boost = 1.0, excited_boost = 1.0, elab_amev = 250.0, impact_b = 5.5;
    double nfr_fm3 = 0.040, min_T_fr_mev = 3.0, freezeout_tmin = -1.0, proton_frac = -1.0, standing_wave_amp = 0.0;
    double sym_gamma = 1.0, md_iso_mev = 0.0, esym_mev = -1.0;
    double cmd_override_mev = 1.0e9, lam_md_override_gev = -1.0, g_sur_override_mev = -1.0;
    int n_particles = 32000, n_test = 20, n_steps = 100, substeps = 2, grid_n = 10;
    int A_nuc = 197, Z_nuc = 79, dump_hydro_every = 5, dump_tmunu_every = 5;
    int fo_oversample = 1, pauli_override = -1, pauli_pot_override = -1, coulomb_override = -1, med_xs_override = -1, max_cluster_A = 6;
    int freezeout_every = 2, dump_every = 1, dump_limit = 4000, frames_every = 0, out_tmunu_every = 0, decay_final_override = -1;
    int cf_pions_override = -1;
    bool init_thermal_pions = false, gc_box_init = false, fermi_box_init = false, amd_box_init = false, local_anisotropy = true, only_print_species = false;
    bool ntest_explicit = false, antisym_qmd = false, lorentz_qmd = false, forbid_alpha_cond = true, subcell_deconv = true;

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
        else if (arg == "--sym-gamma" || arg == "--gamma-sym") sym_gamma = std::max(0.1, std::stod(next_str()));
        else if (arg == "--md-iso-mev" || arg == "--cmd-iso-mev") md_iso_mev = std::stod(next_str());
        else if (arg == "--esym-mev") esym_mev = std::stod(next_str());
        else if (arg == "--cmd-mev") cmd_override_mev = std::stod(next_str());
        else if (arg == "--lam-md-gev") lam_md_override_gev = std::stod(next_str());
        else if (arg == "--g-sur-mev") g_sur_override_mev = std::max(0.0, std::stod(next_str()));
        else if (arg == "--gmat-p0-gev") xs_cfg.gmat_p0_gev = std::max(0.0, std::stod(next_str()));
        else if (arg == "--coulomb") coulomb_override = parse_on(next_str()) ? 1 : 0;
        else if (arg == "--max-cluster-A") max_cluster_A = std::stoi(next_str());
        else if (arg == "--nfr") nfr_fm3 = std::stod(next_str());
        else if (arg == "--min-T-fr" || arg == "--min-T-mev") min_T_fr_mev = std::max(0.5, std::stod(next_str()));
        else if (arg == "--forbid-alpha-cond") forbid_alpha_cond = parse_on(next_str());
        else if (arg == "--freezeout-every") freezeout_every = std::stoi(next_str());
        else if (arg == "--freezeout-tmin") freezeout_tmin = std::stod(next_str());
        else if (arg == "--freezeout-cells-csv") freezeout_cells_csv = next_str();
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

    MeanFieldConfig mf_cfg = make_mean_field_config(eos_preset);
    mf_cfg.coulomb_enabled = (coulomb_override >= 0) ? (coulomb_override == 1) : is_hic_scenario;
    const bool pauli_pot_qmd = (pauli_pot_override >= 0) ? (pauli_pot_override == 1) : false;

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
             << "eos = \"" << eos_name << "\"\n"
             << "coulomb = " << (mf_cfg.coulomb_enabled ? "true" : "false") << "\n"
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
             << "fo_oversample = " << fo_oversample << "\n";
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
    fo_cfg.cells_csv_path = freezeout_cells_csv;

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
    std::printf(" Initial N_part : %d %s (%s = %d) | Grid: %dx%dx%d, dV = %.3f fm^3\n",
                n_particles, use_qmd ? "wavepackets" : "test particles",
                use_qmd ? "M_events" : "N_test", n_test, gcfg.nx, gcfg.ny, gcfg.nz, gcfg.cell_volume_fm3());
    if (use_qmd) {
        std::printf(" QMD Wavepacket : sigma_r = %.3f fm (L = %.4f fm^2) | Antisym(Slater+CoMD)=%s | Lorentz=%s | V_Pauli=%s\n",
                    std::sqrt(qmd_L_fm2), qmd_L_fm2,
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
               << "    \"particles_final\": \"" << std::filesystem::path(out_particles_path).filename().string() << "\",\n"
               << "    \"timeseries_csv\": \"" << std::filesystem::path(csv_path).filename().string() << "\""
               << (flow_csv_path.empty() ? "\n" : (",\n    \"flow_fopi_csv\": \"" + std::filesystem::path(flow_csv_path).filename().string() + "\"\n"))
               << "  }\n"
               << "}\n";
        }
    };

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
        qcfg.seed = step_cfg.seed;

        QmdEosParams qeos = make_qmd_eos_params(eos_preset, mf_cfg.coulomb_enabled, true, pauli_pot_qmd);
        qeos.lorentz_wavepackets = lorentz_qmd;
        if (qeos.enabled && qeos.has_md() && (cmd_override_mev < 1.0e8 || lam_md_override_gev > 0.0)) {
            if (cmd_override_mev < 1.0e8) qeos.C_md_gev = cmd_override_mev * 1.0e-3;
            if (lam_md_override_gev > 0.0) qeos.Lambda_md_gev = lam_md_override_gev;
            recalibrate_qmd_skyrme_from_md(qeos);
        }
        if (qeos.enabled && (std::fabs(sym_gamma - 1.0) > 1.0e-9 || std::fabs(md_iso_mev) > 1.0e-9 || esym_mev > 0.0)) {
            configure_qmd_symmetry_eos(qeos, sym_gamma, md_iso_mev * 1.0e-3, (esym_mev > 0.0) ? (esym_mev * 1.0e-3) : -1.0);
        }
        if (g_sur_override_mev >= 0.0 && qeos.enabled) qeos.g_sur_gev_fm2 = g_sur_override_mev * 1.0e-3;
        else if (is_hic_scenario && qeos.enabled && qeos.g_sur_gev_fm2 == 0.0) qeos.g_sur_gev_fm2 = 0.0045;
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

        CooperFryeHypersurface cf_surf(fo_cfg, gcfg);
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
            if (do_cf_slice || do_tmunu) {
                const double mark_nfr = do_cf_slice ? fo_cfg.n_fr_fm3 : -1.0;
                const HcgfGridSnapshot& snap = qmd.compute_hcgf_snapshot(true, mark_nfr);
                if (do_tmunu) write_hcgf_tmunu_binary(dump_tmunu_dir, tmunu_idx++, step, t_now, gcfg, snap);
                if (do_cf_slice) {
                    cf_surf.push_slice(step, t_now, snap, true);
                    if (step == n_steps) cf_surf.finalize_cap(step, t_now, snap);
                }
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
        if (ran_cf) {
            final_particles = qmd.build_cooper_frye_final_state(cf_surf, halo_b, &cf_rep, is_cf_direct_int);
            cf_surf.write_elements_csv();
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
        if (ran_cf) {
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
        save_final_ctrp_and_manifest(final_particles, obs_final.E_tot, epot_f, rel_dH, dP_mag,
                                     obs_final.baryon_tot - obs0.baryon_tot, obs_final.charge_tot - obs0.charge_tot, elapsed_s);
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
    std::printf("=======================================================================================\n");

    if (is_hic_scenario || !flow_csv_path.empty()) {
        compute_and_write_fopi_flow(flow_input, n_test, y_cm_beam, flow_csv_path, step_cfg.seed);
    }
    return 0;
}
