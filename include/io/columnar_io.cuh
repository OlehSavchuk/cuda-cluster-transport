#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "physics/species.cuh"
#include "sim/particles.cuh"

namespace transport {

// ============================================================================================
// CTRP v1: 64-Byte-Aligned Zero-Copy Columnar Binary Particle Format ("CTRP" = 0x50525443)
// --------------------------------------------------------------------------------------------
// Designed for direct zero-copy `np.memmap` / Arrow buffer ingestion into Polars and Pandas.
// File layout:
//   [0 .. 127] : CtrpFileHeader (128 bytes, 64-byte aligned)
//   Followed by 16 contiguous typed columns, each starting at a 64-byte-aligned byte offset:
//     0: event_id   int32[N]    4: Z          int8[N]     8: x     float32[N]  12: px   float32[N]
//     1: pdg_id     int32[N]    5: origin     int8[N]     9: y     float32[N]  13: py   float32[N]
//     2: species_id int16[N]    6: weight     float32[N] 10: z     float32[N]  14: pz   float32[N]
//     3: A          int8[N]     7: t          float32[N] 11: E     float32[N]  15: mass float32[N]
// ============================================================================================

inline constexpr std::uint32_t CTRP_MAGIC = 0x50525443U;  // 'C','T','R','P' (little-endian)
inline constexpr std::int32_t  CTRP_VERSION = 1;

#pragma pack(push, 1)
struct CtrpFileHeader {
    std::uint32_t magic = CTRP_MAGIC;
    std::int32_t  version = CTRP_VERSION;
    std::uint64_t n_rows = 0;
    std::int32_t  n_events = 1;
    std::int32_t  oversample = 1;
    std::int32_t  step = 0;
    std::int32_t  flags = 0;       // Bit 0: decayed_to_stable, Bit 1: periodic_box, Bit 2: qmd_engine
    double t_fm = 0.0;
    double elab_amev = 0.0;
    double impact_b_fm = 0.0;
    double y_cm_beam = 0.0;
    double E_kin_gev = 0.0;
    double E_pot_gev = 0.0;
    double box_L_fm = 0.0;
    double n_fr_fm3 = 0.0;
    std::uint8_t reserved[32] = {};
};
#pragma pack(pop)
static_assert(sizeof(CtrpFileHeader) == 128, "CtrpFileHeader must be exactly 128 bytes (2 x 64B cache lines)");

struct CtrpMetadata {
    int n_events = 1;
    int oversample = 1;
    int step = 0;
    bool decayed_to_stable = false;
    bool periodic_box = false;
    bool qmd_engine = false;
    double t_fm = 0.0;
    double elab_amev = 0.0;
    double impact_b_fm = 0.0;
    double y_cm_beam = 0.0;
    double E_kin_gev = 0.0;
    double E_pot_gev = 0.0;
    double box_L_fm = 0.0;
    double n_fr_fm3 = 0.0;
};

namespace ctrp_detail {

inline constexpr std::size_t align64(std::size_t bytes) {
    return (bytes + 63ULL) & ~63ULL;
}

template <typename T>
inline bool write_aligned_column(std::ofstream& out, const std::vector<T>& col) {
    const std::size_t raw_bytes = col.size() * sizeof(T);
    if (raw_bytes > 0) {
        out.write(reinterpret_cast<const char*>(col.data()), static_cast<std::streamsize>(raw_bytes));
    }
    const std::size_t pad = align64(raw_bytes) - raw_bytes;
    if (pad > 0) {
        static const char zeros[64] = {};
        out.write(zeros, static_cast<std::streamsize>(pad));
    }
    return static_cast<bool>(out);
}

template <typename T>
inline bool read_aligned_column(std::ifstream& in, std::size_t n_rows, std::vector<T>& col) {
    col.resize(n_rows);
    const std::size_t raw_bytes = n_rows * sizeof(T);
    if (raw_bytes > 0) {
        in.read(reinterpret_cast<char*>(col.data()), static_cast<std::streamsize>(raw_bytes));
    }
    const std::size_t pad = align64(raw_bytes) - raw_bytes;
    if (pad > 0) {
        in.seekg(static_cast<std::streamoff>(pad), std::ios::cur);
    }
    return static_cast<bool>(in);
}

}  // namespace ctrp_detail

inline bool write_ctrp_particles(const std::string& path,
                                 const std::vector<HostParticle>& particles,
                                 const CtrpMetadata& meta,
                                 int max_save = 0) {
    const std::filesystem::path fpath(path);
    if (fpath.has_parent_path()) std::filesystem::create_directories(fpath.parent_path());

    const std::size_t n_tot = particles.size();
    const std::size_t stride = (max_save > 0 && n_tot > static_cast<std::size_t>(max_save))
                                   ? (n_tot / static_cast<std::size_t>(max_save))
                                   : 1ULL;
    const std::size_t cap = (max_save > 0 && static_cast<std::size_t>(max_save) < n_tot)
                                ? static_cast<std::size_t>(max_save)
                                : n_tot;

    std::vector<std::int32_t> c_ev, c_pdg;
    std::vector<std::int16_t> c_sp;
    std::vector<std::int8_t>  c_A, c_Z, c_orig;
    std::vector<float>        c_w, c_t, c_x, c_y, c_z, c_E, c_px, c_py, c_pz, c_m;

    c_ev.reserve(cap); c_pdg.reserve(cap); c_sp.reserve(cap);
    c_A.reserve(cap);  c_Z.reserve(cap);   c_orig.reserve(cap);
    c_w.reserve(cap);  c_t.reserve(cap);   c_x.reserve(cap); c_y.reserve(cap); c_z.reserve(cap);
    c_E.reserve(cap);  c_px.reserve(cap);  c_py.reserve(cap); c_pz.reserve(cap); c_m.reserve(cap);

    const float stride_w = static_cast<float>(stride);
    for (std::size_t i = 0; i < n_tot && c_ev.size() < cap; i += stride) {
        const HostParticle& hp = particles[i];
        const SpeciesInfo sp = get_species_info(hp.species);
        c_ev.push_back(static_cast<std::int32_t>(hp.event_id));
        c_pdg.push_back(get_species_pdg(hp.species));
        c_sp.push_back(static_cast<std::int16_t>(hp.species));
        c_A.push_back(static_cast<std::int8_t>(sp.baryon_num));
        c_Z.push_back(static_cast<std::int8_t>(sp.charge));
        c_orig.push_back(static_cast<std::int8_t>(std::clamp(hp.collided, -120, 120)));
        c_w.push_back(stride_w * static_cast<float>(host_particle_weight(hp)));
        c_t.push_back(static_cast<float>(hp.t > 0.0 ? hp.t : meta.t_fm));
        c_x.push_back(static_cast<float>(hp.x));
        c_y.push_back(static_cast<float>(hp.y));
        c_z.push_back(static_cast<float>(hp.z));
        c_E.push_back(static_cast<float>(hp.E));
        c_px.push_back(static_cast<float>(hp.px));
        c_py.push_back(static_cast<float>(hp.py));
        c_pz.push_back(static_cast<float>(hp.pz));
        c_m.push_back(static_cast<float>(hp.mass));
    }

    CtrpFileHeader hdr{};
    hdr.n_rows = static_cast<std::uint64_t>(c_ev.size());
    hdr.n_events = std::max(1, meta.n_events);
    hdr.oversample = std::max(1, meta.oversample);
    hdr.step = meta.step;
    hdr.flags = (meta.decayed_to_stable ? 1 : 0) | (meta.periodic_box ? 2 : 0) | (meta.qmd_engine ? 4 : 0);
    hdr.t_fm = meta.t_fm;
    hdr.elab_amev = meta.elab_amev;
    hdr.impact_b_fm = meta.impact_b_fm;
    hdr.y_cm_beam = meta.y_cm_beam;
    hdr.E_kin_gev = meta.E_kin_gev;
    hdr.E_pot_gev = meta.E_pot_gev;
    hdr.box_L_fm = meta.box_L_fm;
    hdr.n_fr_fm3 = meta.n_fr_fm3;

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) return false;
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(CtrpFileHeader));

    return ctrp_detail::write_aligned_column(out, c_ev) &&
           ctrp_detail::write_aligned_column(out, c_pdg) &&
           ctrp_detail::write_aligned_column(out, c_sp) &&
           ctrp_detail::write_aligned_column(out, c_A) &&
           ctrp_detail::write_aligned_column(out, c_Z) &&
           ctrp_detail::write_aligned_column(out, c_orig) &&
           ctrp_detail::write_aligned_column(out, c_w) &&
           ctrp_detail::write_aligned_column(out, c_t) &&
           ctrp_detail::write_aligned_column(out, c_x) &&
           ctrp_detail::write_aligned_column(out, c_y) &&
           ctrp_detail::write_aligned_column(out, c_z) &&
           ctrp_detail::write_aligned_column(out, c_E) &&
           ctrp_detail::write_aligned_column(out, c_px) &&
           ctrp_detail::write_aligned_column(out, c_py) &&
           ctrp_detail::write_aligned_column(out, c_pz) &&
           ctrp_detail::write_aligned_column(out, c_m);
}

inline bool read_ctrp_particles(const std::string& path,
                                std::vector<HostParticle>& out_particles,
                                CtrpMetadata* out_meta = nullptr) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;

    CtrpFileHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(CtrpFileHeader));
    if (!in || hdr.magic != CTRP_MAGIC || hdr.version != CTRP_VERSION) return false;

    if (out_meta) {
        out_meta->n_events = hdr.n_events;
        out_meta->oversample = hdr.oversample;
        out_meta->step = hdr.step;
        out_meta->decayed_to_stable = (hdr.flags & 1) != 0;
        out_meta->periodic_box = (hdr.flags & 2) != 0;
        out_meta->qmd_engine = (hdr.flags & 4) != 0;
        out_meta->t_fm = hdr.t_fm;
        out_meta->elab_amev = hdr.elab_amev;
        out_meta->impact_b_fm = hdr.impact_b_fm;
        out_meta->y_cm_beam = hdr.y_cm_beam;
        out_meta->E_kin_gev = hdr.E_kin_gev;
        out_meta->E_pot_gev = hdr.E_pot_gev;
        out_meta->box_L_fm = hdr.box_L_fm;
        out_meta->n_fr_fm3 = hdr.n_fr_fm3;
    }

    const std::size_t N = static_cast<std::size_t>(hdr.n_rows);
    std::vector<std::int32_t> c_ev, c_pdg;
    std::vector<std::int16_t> c_sp;
    std::vector<std::int8_t>  c_A, c_Z, c_orig;
    std::vector<float>        c_w, c_t, c_x, c_y, c_z, c_E, c_px, c_py, c_pz, c_m;

    if (!(ctrp_detail::read_aligned_column(in, N, c_ev) &&
          ctrp_detail::read_aligned_column(in, N, c_pdg) &&
          ctrp_detail::read_aligned_column(in, N, c_sp) &&
          ctrp_detail::read_aligned_column(in, N, c_A) &&
          ctrp_detail::read_aligned_column(in, N, c_Z) &&
          ctrp_detail::read_aligned_column(in, N, c_orig) &&
          ctrp_detail::read_aligned_column(in, N, c_w) &&
          ctrp_detail::read_aligned_column(in, N, c_t) &&
          ctrp_detail::read_aligned_column(in, N, c_x) &&
          ctrp_detail::read_aligned_column(in, N, c_y) &&
          ctrp_detail::read_aligned_column(in, N, c_z) &&
          ctrp_detail::read_aligned_column(in, N, c_E) &&
          ctrp_detail::read_aligned_column(in, N, c_px) &&
          ctrp_detail::read_aligned_column(in, N, c_py) &&
          ctrp_detail::read_aligned_column(in, N, c_pz) &&
          ctrp_detail::read_aligned_column(in, N, c_m))) {
        return false;
    }

    out_particles.resize(N);
    for (std::size_t i = 0; i < N; ++i) {
        HostParticle hp{};
        hp.t = c_t[i];
        hp.x = c_x[i]; hp.y = c_y[i]; hp.z = c_z[i];
        hp.px = c_px[i]; hp.py = c_py[i]; hp.pz = c_pz[i];
        hp.species = (c_sp[i] >= 0 && c_sp[i] < NUM_SPECIES) ? static_cast<int>(c_sp[i]) : PROTON;
        hp.mass = (c_m[i] > 0.0f) ? static_cast<double>(c_m[i]) : get_species_info(hp.species).pole_mass_gev;
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        hp.collided = c_orig[i];
        hp.weight = static_cast<double>(c_w[i]);
        // Reconstruct signed freezeout_tag (+M / -M) from CTRP weight column, including m_over == 1 (w == +-1.0)
        if (c_w[i] > 0.0f && c_w[i] < 0.999f) {
            hp.freezeout_tag = static_cast<int>(std::llround(1.0f / c_w[i]));
        } else if (c_w[i] < 0.0f && c_w[i] > -0.999f) {
            hp.freezeout_tag = static_cast<int>(std::llround(1.0f / c_w[i]));
        } else if (c_w[i] <= -0.999f && c_w[i] >= -1.001f) {
            hp.freezeout_tag = -1;
        } else if (c_orig[i] == 5 && c_w[i] >= 0.999f && c_w[i] <= 1.001f) {
            hp.freezeout_tag = 1;
        } else {
            hp.freezeout_tag = 0;
        }
        hp.event_id = c_ev[i];
        out_particles[i] = hp;
    }
    return true;
}

// Load initial-state particles from either a binary `.ctrp` file or a `.csv` / whitespace table:
// CSV header / columns supported:
//   7+ columns: [event_id,] species (name, ID 0..57, or PDG code), x, y, z, px, py, pz [, mass, t]
inline bool load_initial_particles_file(const std::string& path,
                                        std::vector<HostParticle>& out_particles,
                                        int& out_n_events,
                                        std::string* out_err = nullptr) {
    // 1. Try binary CTRP magic first
    {
        std::ifstream bin_check(path, std::ios::binary);
        if (!bin_check.is_open()) {
            if (out_err) *out_err = "Cannot open initial particle file: " + path;
            return false;
        }
        std::uint32_t magic = 0;
        bin_check.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        if (bin_check && magic == CTRP_MAGIC) {
            CtrpMetadata meta{};
            if (!read_ctrp_particles(path, out_particles, &meta)) {
                if (out_err) *out_err = "Failed reading CTRP binary particle file: " + path;
                return false;
            }
            for (auto& hp : out_particles) hp.freezeout_tag = 0;
            out_n_events = std::max(1, meta.n_events);
            return true;
        }
    }

    // 2. Parse CSV / whitespace text file
    std::ifstream in(path);
    if (!in.is_open()) {
        if (out_err) *out_err = "Cannot open initial particle CSV file: " + path;
        return false;
    }

    out_particles.clear();
    int max_ev = 0;
    bool header_checked = false;
    bool has_event_col = true;
    std::string line;
    int lineno = 0;

    while (std::getline(in, line)) {
        ++lineno;
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        for (char& c : line) if (c == ',') c = ' ';

        std::istringstream iss(line);
        std::vector<std::string> toks;
        std::string w;
        while (iss >> w) toks.push_back(w);
        if (toks.empty()) continue;

        if (!header_checked) {
            header_checked = true;
            // Detect optional header row (starts with non-numeric non-species column name like "event_id" or "species")
            const char c0 = toks[0][0];
            if ((std::isalpha(static_cast<unsigned char>(c0)) && parse_species_token(toks[0].c_str()) < 0) ||
                toks[0] == "species" || toks[0] == "pdg_id") {
                has_event_col = (toks[0].find("ev") != std::string::npos);
                continue;
            }
            has_event_col = (toks.size() >= 8 && parse_species_token(toks[1].c_str()) >= 0);
        }

        const std::size_t sp_col = has_event_col ? 1 : 0;
        if (toks.size() < sp_col + 7) {
            if (out_err) *out_err = path + ":" + std::to_string(lineno) + ": expected [event_id,] species, x, y, z, px, py, pz";
            return false;
        }
        const int ev_id = has_event_col ? std::max(0, std::stoi(toks[0])) : 0;
        const int sp_id = parse_species_token(toks[sp_col].c_str());
        if (sp_id < 0) {
            if (out_err) *out_err = path + ":" + std::to_string(lineno) + ": unknown species/PDG '" + toks[sp_col] + "'";
            return false;
        }
        HostParticle hp{};
        hp.event_id = ev_id;
        hp.species = sp_id;
        hp.x = std::stod(toks[sp_col + 1]);
        hp.y = std::stod(toks[sp_col + 2]);
        hp.z = std::stod(toks[sp_col + 3]);
        hp.px = std::stod(toks[sp_col + 4]);
        hp.py = std::stod(toks[sp_col + 5]);
        hp.pz = std::stod(toks[sp_col + 6]);
        hp.mass = (toks.size() > sp_col + 7) ? std::stod(toks[sp_col + 7]) : get_species_info(sp_id).pole_mass_gev;
        hp.t = (toks.size() > sp_col + 8) ? std::stod(toks[sp_col + 8]) : 0.0;
        hp.E = std::sqrt(hp.mass * hp.mass + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
        out_particles.push_back(hp);
        if (ev_id > max_ev) max_ev = ev_id;
    }

    if (out_particles.empty()) {
        if (out_err) *out_err = "No particles found in initial particle file: " + path;
        return false;
    }
    out_n_events = max_ev + 1;
    return true;
}

}  // namespace transport
