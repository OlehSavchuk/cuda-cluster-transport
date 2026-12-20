#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"
#include "physics/mean_field.cuh"
#include "physics/species.cuh"
#include "sim/grid.cuh"
#include "sim/particles.cuh"

namespace transport {

// Binary 3D density grid header ("CHYD", 88 bytes) followed by 8 float32 arrays of size nx*ny*nz:
// [0] rho_B_lab, [1] rho_B_lrf, [2] rho_Q_lab, [3] e_tot_lab, [4] eps_lrf, [5..7] vx, vy, vz
#pragma pack(push, 1)
struct HydroGridHeader {
    std::uint32_t magic = 0x44594843U;
    std::int32_t version = 1, step = 0, nx = 0, ny = 0, nz = 0, n_fields = 8, reserved = 0;
    double t_fm = 0.0;
    double xmin = 0.0, xmax = 0.0, ymin = 0.0, ymax = 0.0, zmin = 0.0, zmax = 0.0;
};
#pragma pack(pop)

namespace hydro_detail {

inline void smooth_host_field_3d(std::vector<double>& buf, std::vector<double>& tmp, const GridConfig& g) {
    const int nc = g.num_cells();
    for (int axis = 0; axis < 3; ++axis) {
        for (int c = 0; c < nc; ++c) mf_detail::smooth_axis_cell(buf.data(), tmp.data(), c, axis, g);
        buf.swap(tmp);
    }
}

}  // namespace hydro_detail

inline void write_hydro_grid_binary(const std::string& hydro_dir, int hydro_idx, int step, double t_fm,
                                    int n_test, const GridConfig& gcfg, const MeanFieldConfig& mf_cfg,
                                    const std::vector<HostParticle>& host_p) {
    const int nc = gcfg.num_cells();
    if (nc <= 0) return;
    std::filesystem::create_directories(hydro_dir);
    char fname[512];
    std::snprintf(fname, sizeof(fname), "%s/hydro_grid_%04d.bin", hydro_dir.c_str(), hydro_idx);

    const double inv_n_dV = 1.0 / (static_cast<double>(n_test) * gcfg.cell_volume_fm3());
    std::vector<double> f[10], tmp(nc, 0.0);
    for (auto& v : f) v.assign(nc, 0.0);

    for (const auto& hp : host_p) {
        int i0, j0, k0;
        double fx, fy, fz;
        if (!mf_detail::cic_weights(hp.x, hp.y, hp.z, gcfg, i0, j0, k0, fx, fy, fz)) continue;

        const SpeciesInfo sp = get_species_info(hp.species);
        const double A = static_cast<double>(sp.baryon_num), Q = static_cast<double>(sp.charge);
        double wp = 0.0, wn = 0.0;
        get_effective_pn_weights(hp.species, wp, wn);
        const double inv_E = 1.0 / hp.E;
        const double w_hp = host_particle_weight(hp) * inv_n_dV;

        for (int dz = 0; dz <= 1; ++dz) {
            const int iz = mf_detail::wrap_or_clamp_idx(k0 + dz, gcfg.nz, gcfg.boundary);
            const double wz = (dz == 0) ? (1.0 - fz) : fz;
            for (int dy = 0; dy <= 1; ++dy) {
                const int iy = mf_detail::wrap_or_clamp_idx(j0 + dy, gcfg.ny, gcfg.boundary);
                const double wy = (dy == 0) ? (1.0 - fy) : fy;
                for (int dx = 0; dx <= 1; ++dx) {
                    const int ix = mf_detail::wrap_or_clamp_idx(i0 + dx, gcfg.nx, gcfg.boundary);
                    const double w = (((dx == 0) ? (1.0 - fx) : fx) * wy * wz) * w_hp;
                    const int c = mf_detail::cell_flat(ix, iy, iz, gcfg);
                    f[0][c] += w * wp;            f[1][c] += w * wn;            f[2][c] += w * Q;
                    f[3][c] += w * A * hp.px * inv_E;
                    f[4][c] += w * A * hp.py * inv_E;
                    f[5][c] += w * A * hp.pz * inv_E;
                    f[6][c] += w * hp.E;          f[7][c] += w * hp.px;
                    f[8][c] += w * hp.py;         f[9][c] += w * hp.pz;
                }
            }
        }
    }
    for (auto& v : f) hydro_detail::smooth_host_field_3d(v, tmp, gcfg);

    std::vector<float> out_f[8];
    for (auto& v : out_f) v.assign(nc, 0.0f);

    for (int c = 0; c < nc; ++c) {
        const double rb = f[0][c] + f[1][c];
        const double jb2 = f[3][c] * f[3][c] + f[4][c] * f[4][c] + f[5][c] * f[5][c];
        const double rb_lrf = (rb * rb > jb2) ? std::sqrt(rb * rb - jb2) : 0.0;
        double epot = 0.0;
        if (mf_cfg.enabled && rb_lrf > 1.0e-12) {
            const double u = rb_lrf / mf_cfg.rho0_fm3;
            const double delta = (rb > 1.0e-12) ? ((f[1][c] - f[0][c]) / rb) : 0.0;
            double alpha_md = 0.80, da = 0.0, d2a = 0.0;
            if (std::fabs(mf_cfg.C_md_gev) > 1.0e-12) {
                cold_fermi_md_factors(u, mf_cfg.rho0_fm3, mf_cfg.Lambda_md_gev, alpha_md, da, d2a);
            }
            epot = 0.5 * mf_cfg.A_sk_gev * mf_cfg.rho0_fm3 * u * u +
                   (mf_cfg.B_sk_gev / (mf_cfg.sigma_exp + 1.0)) * mf_cfg.rho0_fm3 * std::pow(u, mf_cfg.sigma_exp + 1.0) +
                   (mf_cfg.C_sk_gev / 3.0) * mf_cfg.rho0_fm3 * (u * u * u) +
                   0.25 * mf_cfg.D_sk_gev * mf_cfg.rho0_fm3 * (u * u * u * u) +
                   mf_cfg.rho0_fm3 * u * eval_mf_sym_pot_per_baryon(u, mf_cfg) * delta * delta +
                   0.5 * mf_cfg.C_md_gev * mf_cfg.rho0_fm3 * u * u * alpha_md;
        }
        const double e_kin = f[6][c];
        const double p_fl2 = f[7][c] * f[7][c] + f[8][c] * f[8][c] + f[9][c] * f[9][c];
        const double eps_kin_lrf = (e_kin * e_kin > p_fl2) ? std::sqrt(e_kin * e_kin - p_fl2) : 0.0;

        out_f[0][c] = static_cast<float>(rb);
        out_f[1][c] = static_cast<float>((rb * rb > jb2) ? std::sqrt(rb * rb - jb2) : 0.0);
        out_f[2][c] = static_cast<float>(f[2][c]);
        out_f[3][c] = static_cast<float>(e_kin + epot);
        out_f[4][c] = static_cast<float>(eps_kin_lrf + epot);
        if (e_kin > 1.0e-12) {
            out_f[5][c] = static_cast<float>(f[7][c] / e_kin);
            out_f[6][c] = static_cast<float>(f[8][c] / e_kin);
            out_f[7][c] = static_cast<float>(f[9][c] / e_kin);
        }
    }

    HydroGridHeader hdr{0x44594843U, 1, step, gcfg.nx, gcfg.ny, gcfg.nz, 8, 0,
                        t_fm, gcfg.xmin, gcfg.xmax, gcfg.ymin, gcfg.ymax, gcfg.zmin, gcfg.zmax};
    std::ofstream out(fname, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(HydroGridHeader));
    for (const auto& v : out_f) {
        out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(nc * sizeof(float)));
    }
}

}  // namespace transport
