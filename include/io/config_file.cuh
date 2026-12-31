#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace transport {

// Zero-dependency TOML / INI configuration parser for CUDA Cluster Transport.
// Supports sectioned ([run], [system], [physics], [freezeout], [output]) or flat key = value files,
// inline '#' or ';' comments, quoted strings, booleans, integers, floats, and CLI flag conversion
// so CLI arguments specified after a config file cleanly override file values.
class ConfigInputDeck {
public:
    static std::string trim(const std::string& s) {
        std::size_t a = 0, b = s.size();
        while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    }

    static std::string strip_comment(const std::string& line) {
        bool in_squote = false, in_dquote = false;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const char c = line[i];
            if (c == '"' && !in_squote && (i == 0 || line[i - 1] != '\\')) in_dquote = !in_dquote;
            else if (c == '\'' && !in_dquote) in_squote = !in_squote;
            else if (!in_squote && !in_dquote && (c == '#' || c == ';')) return line.substr(0, i);
        }
        return line;
    }

    static std::string unquote(const std::string& raw) {
        const std::string t = trim(raw);
        if (t.size() >= 2 && ((t.front() == '"' && t.back() == '"') || (t.front() == '\'' && t.back() == '\''))) {
            return t.substr(1, t.size() - 2);
        }
        return t;
    }

    static std::string normalize_key(const std::string& k) {
        std::string out;
        out.reserve(k.size());
        for (char c : k) {
            if (c == '-') out.push_back('_');
            else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return out;
    }

    // Parse a TOML/INI file and append translated CLI tokens (`--flag`, `value`) into `out_args`.
    static bool parse_file_to_cli_args(const std::string& path,
                                       std::vector<std::string>& out_args,
                                       std::string* out_err = nullptr) {
        std::ifstream f(path);
        if (!f.is_open()) {
            if (out_err) *out_err = "Cannot open input config file: " + path;
            return false;
        }

        std::string section;
        std::string line;
        int lineno = 0;
        while (std::getline(f, line)) {
            ++lineno;
            const std::string clean = trim(strip_comment(line));
            if (clean.empty()) continue;
            if (clean.front() == '[') {
                if (clean.back() != ']') {
                    if (out_err) *out_err = path + ":" + std::to_string(lineno) + ": malformed [section] header";
                    return false;
                }
                section = normalize_key(trim(clean.substr(1, clean.size() - 2)));
                continue;
            }
            const std::size_t eq = clean.find('=');
            if (eq == std::string::npos) {
                if (out_err) *out_err = path + ":" + std::to_string(lineno) + ": expected 'key = value'";
                return false;
            }
            const std::string raw_k = normalize_key(trim(clean.substr(0, eq)));
            const std::string val = unquote(clean.substr(eq + 1));
            if (!map_kv_to_cli(section, raw_k, val, out_args)) {
                if (out_err) *out_err = path + ":" + std::to_string(lineno) + ": unknown config key '" +
                                        (section.empty() ? raw_k : (section + "." + raw_k)) + "'";
                return false;
            }
        }
        return true;
    }

private:
    static bool is_truthy(const std::string& v) {
        const std::string lv = normalize_key(v);
        return lv == "true" || lv == "on" || lv == "1" || lv == "yes";
    }
    static bool is_falsy(const std::string& v) {
        const std::string lv = normalize_key(v);
        return lv == "false" || lv == "off" || lv == "0" || lv == "no";
    }

    static bool map_kv_to_cli(const std::string& /*sec*/, const std::string& k,
                              const std::string& v, std::vector<std::string>& args) {
        // Boolean switch flags (no value when true, ignored when false)
        if (k == "fermi_box") {
            if (is_truthy(v)) args.push_back("--fermi-box");
            return true;
        }
        if (k == "amd_box") {
            if (is_truthy(v)) args.push_back("--amd-box");
            return true;
        }
        if (k == "gc_box") {
            if (is_truthy(v)) args.push_back("--gc-box");
            return true;
        }
        if (k == "include_pions" || k == "thermal_pions") {
            if (is_truthy(v)) args.push_back("--include-pions");
            return true;
        }

        // Canonical key -> CLI flag mapping table
        static const std::map<std::string, std::string> kFlagMap = {
            // [run]
            {"mode", "--mode"},
            {"scenario", "--mode"},
            {"transport", "--transport"},
            {"engine", "--transport"},
            {"steps", "--steps"},
            {"n_steps", "--steps"},
            {"dt", "--dt"},
            {"dt_fm", "--dt"},
            {"substeps", "--substeps"},
            {"collision_substeps", "--substeps"},
            {"ntest", "--ntest"},
            {"n_test", "--ntest"},
            {"nevents", "--nevents"},
            {"n_events", "--nevents"},
            {"events", "--nevents"},
            {"npart", "--npart"},
            {"n_particles", "--npart"},
            {"seed", "--seed"},
            {"box", "--box"},
            {"box_l", "--box"},
            {"box_fm", "--box"},
            {"grid", "--grid"},
            {"grid_n", "--grid"},
            {"qmd_l", "--qmd-L"},
            {"qmd_l_fm2", "--qmd-L"},
            {"qmd_sigma", "--qmd-sigma"},
            {"qmd_sigma_fm", "--qmd-sigma"},
            {"sigma_r_fm", "--qmd-sigma"},
            {"scheme", "--scheme"},
            {"init_particles", "--init-particles"},
            {"init_file", "--init-particles"},

            // [system] (Heavy-ion & box thermodynamics)
            {"a_nuc", "--A-nuc"},
            {"a", "--A-nuc"},
            {"mass_number", "--A-nuc"},
            {"z_nuc", "--Z-nuc"},
            {"z", "--Z-nuc"},
            {"charge_number", "--Z-nuc"},
            {"elab_amev", "--elab-amev"},
            {"e_lab_amev", "--elab-amev"},
            {"beam_energy_amev", "--elab-amev"},
            {"impact_b", "--impact-b"},
            {"impact_b_fm", "--impact-b"},
            {"b_fm", "--impact-b"},
            {"temp", "--temp"},
            {"temp_mev", "--temp"},
            {"temperature_mev", "--temp"},
            {"mub_mev", "--muB-mev"},
            {"mu_b_mev", "--muB-mev"},
            {"proton_frac", "--proton-frac"},
            {"yp", "--proton-frac"},
            {"standing_wave", "--standing-wave"},
            {"standing_wave_amp", "--standing-wave"},
            {"cluster_boost", "--cluster-boost"},
            {"excited_boost", "--excited-boost"},

            // [physics]
            {"eos", "--eos"},
            {"coulomb", "--coulomb"},
            {"pauli", "--pauli"},
            {"pauli_blocking", "--pauli"},
            {"antisym", "--antisym"},
            {"antisymmetrized", "--antisym"},
            {"lorentz_qmd", "--lorentz-qmd"},
            {"lorentz_wavepackets", "--lorentz-qmd"},
            {"pauli_pot", "--pauli-pot"},
            {"pauli_potential", "--pauli-pot"},
            {"sym_gamma", "--sym-gamma"},
            {"gamma_sym", "--sym-gamma"},
            {"md_iso_mev", "--md-iso-mev"},
            {"cmd_iso_mev", "--md-iso-mev"},
            {"esym_mev", "--esym-mev"},
            {"lsym_mev", "--lsym-mev"},
            {"ksym_mev", "--ksym-mev"},
            {"k0_mev", "--k0-mev"},
            {"k0", "--k0-mev"},
            {"q0_mev", "--q0-mev"},
            {"q0", "--q0-mev"},
            {"cmd_mev", "--cmd-mev"},
            {"lam_md_gev", "--lam-md-gev"},
            {"md_sat_kappa", "--md-sat-kappa"},
            {"md_lam_beta", "--md-lam-beta"},
            {"eos_cs2_peak_amp", "--eos-cs2-peak-amp"},
            {"eos_cs2_peak_up", "--eos-cs2-peak-up"},
            {"eos_cs2_peak_wp", "--eos-cs2-peak-wp"},
            {"eos_step_mev", "--eos-step-mev"},
            {"eos_step_ut", "--eos-step-ut"},
            {"eos_step_wt", "--eos-step-wt"},
            {"eos_conformal_uc", "--eos-conformal-uc"},
            {"g_sur_mev", "--g-sur-mev"},
            {"gmat_p0_gev", "--gmat-p0-gev"},
            {"xs_screen_nu", "--xs-screen-nu"},
            {"xs_screen_nu_hi", "--xs-screen-nu-hi"},
            {"xs_screen_p0_gev", "--xs-screen-p0-gev"},
            {"xs_urqmd_hi", "--xs-urqmd-hi"},
            {"reactions", "--reactions"},
            {"inel_model", "--inel-model"},
            {"inelastic_model", "--inel-model"},
            {"inelastic_scale", "--inelastic-scale"},
            {"in_medium_ec", "--in-medium-ec"},
            {"in_medium_xs", "--in-medium-xs"},
            {"xs", "--xs"},
            {"elastic_model", "--xs"},
            {"sigma_mb", "--sigma-mb"},
            {"ang", "--ang"},
            {"angular_mode", "--ang"},

            // [freezeout]
            {"cluster_mode", "--cluster-mode"},
            {"fo_surface", "--fo-surface"},
            {"freezeout_surface", "--fo-surface"},
            {"cf_mode", "--cf-mode"},
            {"cooper_frye_mode", "--cf-mode"},
            {"cf_pions", "--cf-pions"},
            {"mu_pi", "--cf-pions"},
            {"subcell_deconv", "--subcell-deconv"},
            {"wigner_hcgf", "--wigner-hcgf"},
            {"wigner", "--wigner-hcgf"},
            {"wigner_samples", "--wigner-samples"},
            {"wigner_sigma", "--wigner-sigma"},
            {"fo_potential", "--fo-potential"},
            {"cf_potential", "--fo-potential"},
            {"hcgf_split", "--hcgf-split"},
            {"nfr", "--nfr"},
            {"n_fr", "--nfr"},
            {"n_fr_fm3", "--nfr"},
            {"min_t_fr", "--min-T-fr"},
            {"min_t_mev", "--min-T-fr"},
            {"forbid_alpha_cond", "--forbid-alpha-cond"},
            {"fo_oversample", "--fo-oversample"},
            {"oversample", "--fo-oversample"},
            {"sampling", "--sampling"},
            {"backflow", "--backflow"},
            {"anisotropy", "--anisotropy"},
            {"max_cluster_a", "--max-cluster-A"},
            {"freezeout_every", "--freezeout-every"},
            {"freezeout_tmin", "--freezeout-tmin"},
            {"decay_final", "--decay-final"},

            // [output]
            {"output_dir", "--out"},
            {"out_dir", "--out"},
            {"out", "--out"},
            {"out_particles", "--out-particles"},
            {"particles_file", "--out-particles"},
            {"out_particles_iso", "--out-particles-iso"},
            {"particles_iso_file", "--out-particles-iso"},
            {"frames_every", "--frames-every"},
            {"save_frames_every", "--frames-every"},
            {"tmunu_every", "--tmunu-every"},
            {"save_tmunu_every", "--tmunu-every"},
            {"csv", "--csv"},
            {"timeseries_csv", "--csv"},
            {"flow_csv", "--flow-csv"},
            {"freezeout_cells_csv", "--freezeout-cells-csv"},
            {"out_surface", "--out-surface"},
            {"surface_file", "--out-surface"},
            {"out_cf_grid", "--out-cf-grid"},
            {"cf_grid_json", "--out-cf-grid"},
            {"dump_dir", "--dump-dir"},
            {"dump_every", "--dump-every"},
            {"dump_limit", "--dump-limit"},
            {"dump_hydro_dir", "--dump-hydro-dir"},
            {"dump_hydro_every", "--dump-hydro-every"},
            {"dump_tmunu_dir", "--dump-tmunu-dir"},
            {"dump_tmunu_every", "--dump-tmunu-every"}
        };

        const auto it = kFlagMap.find(k);
        if (it == kFlagMap.end()) return false;
        if (v.empty()) return true;  // Empty string in config leaves default unset
        std::string norm_v = v;
        if (it->second == "--pauli" || it->second == "--coulomb" || it->second == "--anisotropy" ||
            it->second == "--in-medium-xs" || it->second == "--decay-final" ||
            it->second == "--antisym" || it->second == "--lorentz-qmd" || it->second == "--pauli-pot" ||
            it->second == "--cf-pions" || it->second == "--subcell-deconv" || it->second == "--wigner-hcgf" ||
            it->second == "--forbid-alpha-cond" || it->second == "--fo-potential") {
            if (is_truthy(v)) norm_v = "on";
            else if (is_falsy(v)) norm_v = "off";
        }
        args.push_back(it->second);
        args.push_back(norm_v);
        return true;
    }
};

}  // namespace transport
