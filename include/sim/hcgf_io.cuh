#pragma once

#include <algorithm>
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
#include "sim/hydro_io.cuh"
#include "sim/particles.cuh"

namespace transport {

// Binary 24-field baryon stress-energy & Eckart-frame grid header ("HCGF", 88 bytes)
// Fields [0..9] T_B^munu, [10..13] J_B^mu, [14..17] J_{Q,B}^mu, [18..23] eps_E, P_E, nB_E, v_E
#pragma pack(push, 1)
struct HcgfTmunuHeader {
    std::uint32_t magic = 0x46474348U;
    std::int32_t version = 1, step = 0, nx = 0, ny = 0, nz = 0, n_fields = 24, reserved = 0;
    double t_fm = 0.0;
    double xmin = 0.0, xmax = 0.0, ymin = 0.0, ymax = 0.0, zmin = 0.0, zmax = 0.0;
};
#pragma pack(pop)

struct HcgfGridSnapshot {
    std::vector<float> fields[24];
    std::vector<float> pkin_eckart[6];
    std::vector<float> qpi_j[4];   // Conserved quasi-pion number 4-current J_{pi+Delta}^mu [fm^-3]
    std::vector<float> qpi_jq[4];  // Quasi-pion electric charge 4-current J_{Q,pi+Delta}^mu [fm^-3]
    bool has_frozen_particles = false;
    bool has_backflow_candidates = false;
};

namespace hcgf_detail {

template <typename T>
HD_INLINE void boost_tensor_to_rest_frame(T vx, T vy, T vz,
                                          T T00, T T0x, T T0y, T T0z,
                                          T Txx, T Txy, T Txz, T Tyy, T Tyz, T Tzz,
                                          T& T00_star, T Pstar[6]) {
    const T v2_raw = vx * vx + vy * vy + vz * vz;
    const T v2 = (v2_raw < T(0.9990)) ? v2_raw : T(0.9990);
    const T u0 = T(1) / std::sqrt(T(1) - v2);
    const T ux = u0 * vx, uy = u0 * vy, uz = u0 * vz;
    const T ig = T(1) / (u0 + T(1));
    const T L[4][4] = {
        { u0,                -ux,                -uy,                -uz},
        {-ux, T(1) + ux * ux * ig,       ux * uy * ig,       ux * uz * ig},
        {-uy,       uy * ux * ig, T(1) + uy * uy * ig,       uy * uz * ig},
        {-uz,       uz * ux * ig,       uz * uy * ig, T(1) + uz * uz * ig}
    };
    const T Tm[4][4] = {
        {T00, T0x, T0y, T0z},
        {T0x, Txx, Txy, Txz},
        {T0y, Txy, Tyy, Tyz},
        {T0z, Txz, Tyz, Tzz}
    };
    T s00 = T(0);
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) s00 += L[0][a] * L[0][b] * Tm[a][b];
    T00_star = (s00 > T(0)) ? s00 : T(0);
    int idx = 0;
    for (int i = 1; i < 4; ++i) {
        for (int j = i; j < 4; ++j) {
            T s = T(0);
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) s += L[i][a] * L[j][b] * Tm[a][b];
            Pstar[idx++] = s;
        }
    }
}

template <typename T>
HD_INLINE void project_stress_to_rest_frame(T vx, T vy, T vz,
                                            T T00, T T0x, T T0y, T T0z,
                                            T Txx, T Txy, T Txz, T Tyy, T Tyz, T Tzz,
                                            T Pstar[6]) {
    T t00_star = T(0);
    boost_tensor_to_rest_frame(vx, vy, vz, T00, T0x, T0y, T0z, Txx, Txy, Txz, Tyy, Tyz, Tzz, t00_star, Pstar);
}

template <typename T>
HD_INLINE void eval_eckart_frame(T JB0, T JBx, T JBy, T JBz,
                                 T T00, T T0x, T T0y, T T0z,
                                 T Txx, T Txy, T Txz, T Tyy, T Tyz, T Tzz,
                                 T& nB_e, T& eps_e, T& P_e, T& vx_e, T& vy_e, T& vz_e) {
    if (JB0 <= T(1.0e-12) || T00 <= T(1.0e-12)) {
        nB_e = eps_e = P_e = vx_e = vy_e = vz_e = T(0);
        return;
    }
    vx_e = JBx / JB0; vy_e = JBy / JB0; vz_e = JBz / JB0;
    const T v2 = vx_e * vx_e + vy_e * vy_e + vz_e * vz_e;
    if (v2 > T(0.9990)) {
        const T sc = T(0.9995) / std::sqrt(v2);
        vx_e *= sc; vy_e *= sc; vz_e *= sc;
    }
    const T u0 = T(1) / std::sqrt(T(1) - (vx_e * vx_e + vy_e * vy_e + vz_e * vz_e));
    nB_e = JB0 / u0;
    T pstar[6] = {};
    boost_tensor_to_rest_frame(vx_e, vy_e, vz_e, T00, T0x, T0y, T0z, Txx, Txy, Txz, Tyy, Tyz, Tzz, eps_e, pstar);
    P_e = (pstar[0] + pstar[3] + pstar[5]) / T(3);
}

// Pratt-Torrieri symmetric transformation p*_i = Lambda_ij q_j with det(Lambda) == 1
inline void compute_pratt_torrieri_lambda(const double Pstar[6], double Lambda[9], double alpha_out[3]) {
    Lambda[0] = Lambda[4] = Lambda[8] = 1.0;
    Lambda[1] = Lambda[2] = Lambda[3] = Lambda[5] = Lambda[6] = Lambda[7] = 0.0;
    alpha_out[0] = alpha_out[1] = alpha_out[2] = 1.0;

    const double p_mean = (Pstar[0] + Pstar[3] + Pstar[5]) / 3.0;
    if (p_mean <= 1.0e-14) return;

    double A[3][3] = {{Pstar[0], Pstar[1], Pstar[2]}, {Pstar[1], Pstar[3], Pstar[4]}, {Pstar[2], Pstar[4], Pstar[5]}};
    double R[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int sw = 0; sw < 12; ++sw) {
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                const double apq = A[p][q];
                if (std::fabs(apq) <= 1.0e-15 * p_mean) continue;
                const double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                A[p][p] -= t * apq; A[q][q] += t * apq; A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < 3; ++r) {
                    if (r != p && r != q) {
                        const double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                    const double rrp = R[r][p], rrq = R[r][q];
                    R[r][p] = c * rrp - s * rrq;
                    R[r][q] = s * rrp + c * rrq;
                }
            }
        }
    }
    double a[3];
    for (int m = 0; m < 3; ++m) a[m] = std::sqrt(std::max(A[m][m], 0.09 * p_mean));
    const double g1 = std::cbrt(a[0] * a[1] * a[2]);
    for (int m = 0; m < 3; ++m) a[m] = std::clamp(a[m] / g1, 0.50, 2.00);
    const double g2 = std::cbrt(a[0] * a[1] * a[2]);
    for (int m = 0; m < 3; ++m) alpha_out[m] = a[m] / g2;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            Lambda[3 * i + j] = alpha_out[0] * R[i][0] * R[j][0] +
                                alpha_out[1] * R[i][1] * R[j][1] +
                                alpha_out[2] * R[i][2] * R[j][2];
}

// Landau Fermi-liquid degeneracy filter on kinetic shear tensor: suppresses cold zero-point Fermi-pressure
// anisotropy at T_fr << E_F(n_B) while preserving full viscous squeeze-out shear at relativistic T_fr >> E_F(n_B).
inline void filter_pkin_fermi_degeneracy(const double Pkin_in[6], double T_gev, double min_T_gev,
                                         double nB_fm3, double Pkin_out[6]) {
    const double p_iso = (Pkin_in[0] + Pkin_in[3] + Pkin_in[5]) / 3.0;
    const double nb_use = std::clamp(nB_fm3, 0.005, 0.32);
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * nb_use);
    const double eF_gev = std::max(0.008, (pF * pF) / (2.0 * phys::MASS_NUCLEON_AVG));
    const double dT = std::max(0.0, T_gev - min_T_gev);
    const double chi = (dT * dT) / (dT * dT + eF_gev * eF_gev);
    Pkin_out[0] = (1.0 - chi) * p_iso + chi * Pkin_in[0];
    Pkin_out[1] = chi * Pkin_in[1];
    Pkin_out[2] = chi * Pkin_in[2];
    Pkin_out[3] = (1.0 - chi) * p_iso + chi * Pkin_in[3];
    Pkin_out[4] = chi * Pkin_in[4];
    Pkin_out[5] = (1.0 - chi) * p_iso + chi * Pkin_in[5];
}

// Exact 2nd-order CIC tent (sigma_CIC^2 = dx^2 / 6) sub-cell velocity-gradient dispersion deconvolution:
// removes artificial O(dx^2) Hubble/shear grid-broadening heat & stress while guarding vacuum boundaries.
HD_INLINE void eval_subcell_grad_deconv_cell(int c, int nx, int ny, int nz, bool periodic,
                                             float dx, float dy, float dz,
                                             const float* nb_f, const float* vx_f,
                                             const float* vy_f, const float* vz_f,
                                             const float pkin_in[6],
                                             float& out_deps, float& out_dP, float out_dpkin[6]) {
    out_deps = 0.0f; out_dP = 0.0f;
    for (int s = 0; s < 6; ++s) out_dpkin[s] = 0.0f;
    const float nb_c = nb_f[c];
    if (nb_c <= 1.0e-5f) return;

    const int ix = c % nx, iy = (c / nx) % ny, iz = c / (nx * ny);
    auto u4_at = [&](int idx, float u4[4]) {
        const float vx = vx_f[idx], vy = vy_f[idx], vz = vz_f[idx];
        const float v2 = fminf(0.9990f, vx * vx + vy * vy + vz * vz);
        const float u0 = 1.0f / std::sqrt(1.0f - v2);
        u4[0] = u0; u4[1] = u0 * vx; u4[2] = u0 * vy; u4[3] = u0 * vz;
    };
    float uc[4];
    u4_at(c, uc);
    const float ig = 1.0f / (uc[0] + 1.0f);
    const float L_lrf[3][4] = {
        {-uc[1], 1.0f + uc[1] * uc[1] * ig,        uc[1] * uc[2] * ig,        uc[1] * uc[3] * ig},
        {-uc[2],        uc[2] * uc[1] * ig, 1.0f + uc[2] * uc[2] * ig,        uc[2] * uc[3] * ig},
        {-uc[3],        uc[3] * uc[1] * ig,        uc[3] * uc[2] * ig, 1.0f + uc[3] * uc[3] * ig}
    };

    const int coords[3] = {ix, iy, iz};
    const int dims[3] = {nx, ny, nz};
    const int strides[3] = {1, nx, nx * ny};
    const float hs[3] = {dx, dy, dz};
    const float nb_min = 0.25f * nb_c;

    float dp_raw[6] = {};
    for (int k = 0; k < 3; ++k) {
        if (dims[k] < 2 || hs[k] <= 1.0e-6f) continue;
        int cm = -1, cp = -1;
        if (coords[k] > 0) cm = c - strides[k];
        else if (periodic) cm = c + (dims[k] - 1) * strides[k];
        if (coords[k] + 1 < dims[k]) cp = c + strides[k];
        else if (periodic) cp = c - (dims[k] - 1) * strides[k];

        const bool ok_m = (cm >= 0 && nb_f[cm] >= nb_min);
        const bool ok_p = (cp >= 0 && nb_f[cp] >= nb_min);
        if (!ok_m && !ok_p) continue;

        float du4[4] = {};
        if (ok_m && ok_p) {
            float um[4], up[4];
            u4_at(cm, um); u4_at(cp, up);
            const float inv_2h = 0.5f / hs[k];
            for (int m = 0; m < 4; ++m) du4[m] = (up[m] - um[m]) * inv_2h;
        } else if (ok_p) {
            float up[4];
            u4_at(cp, up);
            const float inv_h = 1.0f / hs[k];
            for (int m = 0; m < 4; ++m) du4[m] = (up[m] - uc[m]) * inv_h;
        } else {
            float um[4];
            u4_at(cm, um);
            const float inv_h = 1.0f / hs[k];
            for (int m = 0; m < 4; ++m) du4[m] = (uc[m] - um[m]) * inv_h;
        }

        float du_star[3] = {};
        for (int i = 0; i < 3; ++i) {
            du_star[i] = L_lrf[i][0] * du4[0] + L_lrf[i][1] * du4[1] + L_lrf[i][2] * du4[2] + L_lrf[i][3] * du4[3];
        }
        const float var_k = (hs[k] * hs[k]) * (1.0f / 6.0f) * static_cast<float>(phys::MASS_NUCLEON_AVG) * nb_c;
        dp_raw[0] += var_k * du_star[0] * du_star[0];
        dp_raw[1] += var_k * du_star[0] * du_star[1];
        dp_raw[2] += var_k * du_star[0] * du_star[2];
        dp_raw[3] += var_k * du_star[1] * du_star[1];
        dp_raw[4] += var_k * du_star[1] * du_star[2];
        dp_raw[5] += var_k * du_star[2] * du_star[2];
    }

    const float tr_dp = dp_raw[0] + dp_raw[3] + dp_raw[5];
    if (tr_dp <= 1.0e-12f) return;
    float sc = 1.0f;
    const float tr_pk = pkin_in[0] + pkin_in[3] + pkin_in[5];
    if (tr_pk <= 1.0e-12f) return;
    if (tr_dp > 0.45f * tr_pk) sc = fminf(sc, (0.45f * tr_pk) / tr_dp);
    for (int d : {0, 3, 5}) {
        if (dp_raw[d] > 1.0e-12f) {
            const float lim = 0.45f * fmaxf(0.0f, pkin_in[d]);
            if (sc * dp_raw[d] > lim) sc = lim / dp_raw[d];
        }
    }
    if (sc <= 0.0f) return;
    for (int s = 0; s < 6; ++s) out_dpkin[s] = sc * dp_raw[s];
    const float tr_use = out_dpkin[0] + out_dpkin[3] + out_dpkin[5];
    out_deps = 0.5f * tr_use;
    out_dP = (1.0f / 3.0f) * tr_use;
}

HD_INLINE void eval_subcell_grad_deconv_cell(int c, const GridConfig& gcfg,
                                             const float* nb_f, const float* vx_f,
                                             const float* vy_f, const float* vz_f,
                                             float inout_pkin[6], float& inout_eps, float& inout_P) {
    float deps = 0.0f, dP = 0.0f, dpkin[6] = {};
    eval_subcell_grad_deconv_cell(
        c, gcfg.nx, gcfg.ny, gcfg.nz, gcfg.boundary == BoundaryMode::PeriodicBox,
        static_cast<float>(gcfg.dx()), static_cast<float>(gcfg.dy()), static_cast<float>(gcfg.dz()),
        nb_f, vx_f, vy_f, vz_f, inout_pkin, deps, dP, dpkin);
    if (deps <= 0.0f) return;
    inout_eps -= deps;
    inout_P -= dP;
    for (int s = 0; s < 6; ++s) inout_pkin[s] -= dpkin[s];
}

template <typename T>
HD_INLINE T eval_skyrme_md_t00_pot_density(T rho_b_lab, T delta, T psi_md_val, const MeanFieldConfig& mf_cfg) {
    if (!mf_cfg.enabled || rho_b_lab <= T(1.0e-12)) return T(0);
    const T rho0 = static_cast<T>(mf_cfg.rho0_fm3);
    const T u = rho_b_lab / rho0;
    const T sig_p1 = static_cast<T>(mf_cfg.sigma_exp + 1.0);
    const T gam_p1 = static_cast<T>(mf_cfg.gamma_sym + 1.0);
    return T(0.5) * static_cast<T>(mf_cfg.A_sk_gev) * rho0 * u * u +
           (static_cast<T>(mf_cfg.B_sk_gev) / sig_p1) * rho0 * std::pow(u, sig_p1) +
           static_cast<T>(mf_cfg.S_pot_gev) * rho0 * std::pow(u, gam_p1) * delta * delta +
           T(0.5) * static_cast<T>(mf_cfg.C_md_gev) * rho_b_lab * psi_md_val;
}

#if TRANSPORT_HAS_CUDA
template <int = 0>
__global__ void deposit_hcgf_cic_kernel(ParticleSoAView p, GridConfig gcfg, int nc,
                                        float inv_n_dV, bool exclude_frozen,
                                        float* d_raw, int* d_has_frozen) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n || !p.active[i]) return;
    if (p.freezeout_tag[i] != 0) {
        if (d_has_frozen && *d_has_frozen == 0) *d_has_frozen = 1;
        if (exclude_frozen) return;
    }
    const int sp_id = p.species[i];
    const SpeciesInfo sp = get_species_info(sp_id);
    if (sp.baryon_num <= 0) return;

    int c8[8]; float w8[8];
    if (!mf_detail::cic_stencil_8(static_cast<float>(p.x[i]), static_cast<float>(p.y[i]),
                                  static_cast<float>(p.z[i]), gcfg, c8, w8)) return;

    const float inv_fo = (p.freezeout_tag[i] > 1) ? (1.0f / static_cast<float>(p.freezeout_tag[i])) : 1.0f;
    const float w_scale = inv_n_dV * inv_fo;
    const float E = static_cast<float>(p.E[i]);
    const float px = static_cast<float>(p.px[i]), py = static_cast<float>(p.py[i]), pz = static_cast<float>(p.pz[i]);
    const float inv_E = 1.0f / E;
    const float vx = px * inv_E, vy = py * inv_E, vz = pz * inv_E;
    const float B = static_cast<float>(sp.baryon_num), Q = static_cast<float>(sp.charge);
    float wp_f = 0.0f, wn_f = 0.0f;
    get_effective_pn_weights(sp_id, wp_f, wn_f);

    const float vals[20] = {
        E, px, py, pz, px * vx, px * vy, px * vz, py * vy, py * vz, pz * vz,
        wp_f, wn_f, B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
    };
    for (int m = 0; m < 8; ++m) {
        const float w = w8[m] * w_scale;
        const int c = c8[m];
        for (int f = 0; f < 20; ++f) atomicAdd(&d_raw[f * nc + c], w * vals[f]);
    }
}

template <int = 0>
__global__ void smooth_hcgf_batch_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                         int nc, int n_fields, int axis, GridConfig gcfg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc * n_fields) return;
    const int f = idx / nc;
    mf_detail::smooth_axis_cell(src + f * nc, dst + f * nc, idx - f * nc, axis, gcfg);
}

template <int = 0>
__global__ void deposit_hcgf_psi_kernel(ParticleSoAView p, GridConfig gcfg, int nc,
                                        float inv_n_dV_rho0, float inv_lam2, bool exclude_frozen,
                                        const float* __restrict__ d_raw, float* d_psi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n || !p.active[i] || (exclude_frozen && p.freezeout_tag[i] != 0)) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    if (sp.baryon_num <= 0) return;

    int c8[8]; float w8[8];
    if (!mf_detail::cic_stencil_8(static_cast<float>(p.x[i]), static_cast<float>(p.y[i]),
                                  static_cast<float>(p.z[i]), gcfg, c8, w8)) return;

    float r_tot = 0.0f, pfx = 0.0f, pfy = 0.0f, pfz = 0.0f;
    for (int m = 0; m < 8; ++m) {
        const int c = c8[m];
        const float w = w8[m];
        r_tot += w * (d_raw[10 * nc + c] + d_raw[11 * nc + c]);
        pfx += w * d_raw[1 * nc + c];
        pfy += w * d_raw[2 * nc + c];
        pfz += w * d_raw[3 * nc + c];
    }
    if (r_tot > 1.0e-10f) { const float ir = 1.0f / r_tot; pfx *= ir; pfy *= ir; pfz *= ir; }
    const float inv_fo = (p.freezeout_tag[i] > 1) ? (1.0f / static_cast<float>(p.freezeout_tag[i])) : 1.0f;
    const float inv_A = 1.0f / static_cast<float>(sp.baryon_num);
    const float qx = static_cast<float>(p.px[i]) * inv_A - pfx;
    const float qy = static_cast<float>(p.py[i]) * inv_A - pfy;
    const float qz = static_cast<float>(p.pz[i]) * inv_A - pfz;
    const float contrib = (static_cast<float>(sp.baryon_num) * inv_n_dV_rho0 * inv_fo) /
                          (1.0f + (qx * qx + qy * qy + qz * qz) * inv_lam2);
    for (int m = 0; m < 8; ++m) atomicAdd(&d_psi[c8[m]], w8[m] * contrib);
}

template <int = 0>
__global__ void finalize_hcgf_eckart_kernel(const float* __restrict__ d_raw,
                                            const float* __restrict__ d_psi,
                                            float* __restrict__ d_out,
                                            int nc, MeanFieldConfig mf_cfg) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;

    const float t00 = d_raw[0 * nc + c], t0x = d_raw[1 * nc + c], t0y = d_raw[2 * nc + c], t0z = d_raw[3 * nc + c];
    const float txx = d_raw[4 * nc + c], txy = d_raw[5 * nc + c], txz = d_raw[6 * nc + c];
    const float tyy = d_raw[7 * nc + c], tyz = d_raw[8 * nc + c], tzz = d_raw[9 * nc + c];
    const float rp  = d_raw[10 * nc + c], rn = d_raw[11 * nc + c];
    const float jb0 = d_raw[12 * nc + c], jbx = d_raw[13 * nc + c], jby = d_raw[14 * nc + c], jbz = d_raw[15 * nc + c];
    const float jq0 = d_raw[16 * nc + c], jqx = d_raw[17 * nc + c], jqy = d_raw[18 * nc + c], jqz = d_raw[19 * nc + c];

    float T00 = t00;
    const float rb_eff = rp + rn;
    if (mf_cfg.enabled && rb_eff > 1.0e-12f) {
        const float v_pot = eval_skyrme_md_t00_pot_density(rb_eff, (rn - rp) / rb_eff, d_psi ? d_psi[c] : 0.0f, mf_cfg);
        T00 = (T00 + v_pot > 1.0e-12f) ? (T00 + v_pot) : 1.0e-12f;
    }

    float nb_e = 0.0f, eps_e = 0.0f, P_e = 0.0f, vx_e = 0.0f, vy_e = 0.0f, vz_e = 0.0f;
    eval_eckart_frame(jb0, jbx, jby, jbz, T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
                      nb_e, eps_e, P_e, vx_e, vy_e, vz_e);

    float pkin_star[6] = {};
    if (nb_e > 1.0e-12f) {
        project_stress_to_rest_frame(vx_e, vy_e, vz_e, t00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz, pkin_star);
    }

    const float vals[24] = {
        T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
        jb0, jbx, jby, jbz, jq0, jqx, jqy, jqz,
        eps_e, P_e, nb_e, vx_e, vy_e, vz_e
    };
    for (int f = 0; f < 24; ++f) d_out[f * nc + c] = vals[f];
    for (int s = 0; s < 6; ++s)  d_out[(24 + s) * nc + c] = pkin_star[s];
}

template <int = 0>
__global__ void check_frozen_backflow_kernel(ParticleSoAView p, GridConfig gcfg, int nc,
                                             const float* __restrict__ d_nb, float n_melt,
                                             int* d_has_backflow) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n || !p.active[i] || p.freezeout_tag[i] == 0 || *d_has_backflow != 0) return;
    if (get_species_info(p.species[i]).baryon_num <= 0) return;
    GridConfig open_g = gcfg;
    open_g.boundary = BoundaryMode::OpenExpanding;
    const int c = detail::compute_cell_id(p.x[i], p.y[i], p.z[i], open_g);
    if (c >= 0 && c < nc && d_nb[c] > n_melt) *d_has_backflow = 1;
}
#endif

}  // namespace hcgf_detail

inline HcgfGridSnapshot compute_hcgf_tmunu_snapshot(int n_test, const GridConfig& gcfg,
                                                    const MeanFieldConfig& mf_cfg,
                                                    const std::vector<HostParticle>& host_p,
                                                    bool exclude_frozen = false) {
    HcgfGridSnapshot snap{};
    const int nc = gcfg.num_cells();
    if (nc <= 0) return snap;
    for (auto& v : snap.fields) v.assign(nc, 0.0f);
    for (auto& v : snap.pkin_eckart) v.assign(nc, 0.0f);

    const double inv_n_dV = 1.0 / (static_cast<double>(n_test) * gcfg.cell_volume_fm3());
    std::vector<double> raw[20], tmp(nc, 0.0);
    for (auto& v : raw) v.assign(nc, 0.0);

    for (const auto& hp : host_p) {
        if (hp.freezeout_tag != 0) {
            snap.has_frozen_particles = true;
            if (exclude_frozen) continue;
        }
        const SpeciesInfo sp = get_species_info(hp.species);
        if (sp.baryon_num <= 0) continue;

        int c8[8]; double w8[8];
        if (!mf_detail::cic_stencil_8(hp.x, hp.y, hp.z, gcfg, c8, w8)) continue;

        const double inv_fo = (hp.freezeout_tag > 1) ? (1.0 / static_cast<double>(hp.freezeout_tag)) : 1.0;
        const double w_scale = inv_n_dV * inv_fo;
        const double B = static_cast<double>(sp.baryon_num), Q = static_cast<double>(sp.charge);
        double wp = 0.0, wn = 0.0;
        get_effective_pn_weights(hp.species, wp, wn);
        const double inv_E = 1.0 / hp.E;
        const double vx = hp.px * inv_E, vy = hp.py * inv_E, vz = hp.pz * inv_E;
        const double vals[20] = {
            hp.E, hp.px, hp.py, hp.pz,
            hp.px * vx, hp.px * vy, hp.px * vz, hp.py * vy, hp.py * vz, hp.pz * vz,
            wp, wn, B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
        };
        for (int m = 0; m < 8; ++m) {
            const double w = w8[m] * w_scale;
            const int c = c8[m];
            for (int f = 0; f < 20; ++f) raw[f][c] += w * vals[f];
        }
    }

    for (auto& v : raw) hydro_detail::smooth_host_field_3d(v, tmp, gcfg);

    std::vector<double> psi_md(nc, 0.0);
    if (mf_cfg.enabled && std::fabs(mf_cfg.C_md_gev) > 1.0e-12) {
        const double inv_n_dV_rho0 = inv_n_dV / mf_cfg.rho0_fm3;
        const double inv_lam2 = 1.0 / (mf_cfg.Lambda_md_gev * mf_cfg.Lambda_md_gev);
        for (const auto& hp : host_p) {
            if (exclude_frozen && hp.freezeout_tag != 0) continue;
            const SpeciesInfo sp = get_species_info(hp.species);
            if (sp.baryon_num <= 0) continue;
            int c8[8]; double w8[8];
            if (!mf_detail::cic_stencil_8(hp.x, hp.y, hp.z, gcfg, c8, w8)) continue;

            double r_tot = 0.0, pfx = 0.0, pfy = 0.0, pfz = 0.0;
            for (int m = 0; m < 8; ++m) {
                const int c = c8[m];
                const double w = w8[m];
                r_tot += w * (raw[10][c] + raw[11][c]);
                pfx += w * raw[1][c]; pfy += w * raw[2][c]; pfz += w * raw[3][c];
            }
            if (r_tot > 1.0e-10) { pfx /= r_tot; pfy /= r_tot; pfz /= r_tot; }
            const double inv_fo = (hp.freezeout_tag > 1) ? (1.0 / static_cast<double>(hp.freezeout_tag)) : 1.0;
            const double inv_A = 1.0 / static_cast<double>(sp.baryon_num);
            const double qx = hp.px * inv_A - pfx, qy = hp.py * inv_A - pfy, qz = hp.pz * inv_A - pfz;
            const double contrib = (sp.baryon_num * inv_n_dV_rho0 * inv_fo) /
                                   (1.0 + (qx * qx + qy * qy + qz * qz) * inv_lam2);
            for (int m = 0; m < 8; ++m) psi_md[c8[m]] += w8[m] * contrib;
        }
        hydro_detail::smooth_host_field_3d(psi_md, tmp, gcfg);
    }

    for (int c = 0; c < nc; ++c) {
        double T00 = raw[0][c];
        const double rb_eff = raw[10][c] + raw[11][c];
        if (mf_cfg.enabled && rb_eff > 1.0e-12) {
            const double v_pot = hcgf_detail::eval_skyrme_md_t00_pot_density(
                rb_eff, (raw[11][c] - raw[10][c]) / rb_eff, psi_md[c], mf_cfg);
            T00 = std::max(1.0e-12, T00 + v_pot);
        }

        double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vx_e = 0.0, vy_e = 0.0, vz_e = 0.0;
        hcgf_detail::eval_eckart_frame(
            raw[12][c], raw[13][c], raw[14][c], raw[15][c],
            T00, raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
            nb_e, eps_e, P_e, vx_e, vy_e, vz_e);

        double pkin_star[6] = {};
        if (nb_e > 1.0e-12) {
            hcgf_detail::project_stress_to_rest_frame(
                vx_e, vy_e, vz_e, raw[0][c], raw[1][c], raw[2][c], raw[3][c],
                raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c], pkin_star);
        }
        for (int s = 0; s < 6; ++s) snap.pkin_eckart[s][c] = static_cast<float>(pkin_star[s]);

        const double vals[24] = {
            T00, raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
            raw[12][c], raw[13][c], raw[14][c], raw[15][c], raw[16][c], raw[17][c], raw[18][c], raw[19][c],
            eps_e, P_e, nb_e, vx_e, vy_e, vz_e
        };
        for (int f = 0; f < 24; ++f) snap.fields[f][c] = static_cast<float>(vals[f]);
    }
    return snap;
}

inline void write_hcgf_tmunu_binary(const std::string& tmunu_dir, int idx, int step, double t_fm,
                                    const GridConfig& gcfg, const HcgfGridSnapshot& snap) {
    std::filesystem::create_directories(tmunu_dir);
    char fname[512];
    std::snprintf(fname, sizeof(fname), "%s/tmunu_grid_%04d.bin", tmunu_dir.c_str(), idx);
    const int nc = gcfg.num_cells();
    HcgfTmunuHeader hdr{0x46474348U, 1, step, gcfg.nx, gcfg.ny, gcfg.nz, 24, 0,
                        t_fm, gcfg.xmin, gcfg.xmax, gcfg.ymin, gcfg.ymax, gcfg.zmin, gcfg.zmax};
    std::ofstream out(fname, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(HcgfTmunuHeader));
    for (int f = 0; f < 24; ++f) {
        out.write(reinterpret_cast<const char*>(snap.fields[f].data()), static_cast<std::streamsize>(nc * sizeof(float)));
    }
}

class HcgfGpuWorkspace {
public:
    const HcgfGridSnapshot& compute(ParticleSystem& particles, int n_test, const GridConfig& gcfg,
                                    const MeanFieldConfig& mf_cfg, bool exclude_frozen,
                                    bool full_24_fields, float n_melt_check = -1.0f) {
#if TRANSPORT_HAS_CUDA
        const int nc = gcfg.num_cells();
        if (nc <= 0) return snap_;
        if (d_raw_.size() != static_cast<std::size_t>(20 * nc)) {
            d_raw_.resize(static_cast<std::size_t>(20 * nc));
            d_tmp_.resize(static_cast<std::size_t>(20 * nc));
            d_psi_.resize(static_cast<std::size_t>(nc));
            d_out_.resize(static_cast<std::size_t>(30 * nc));
            d_has_frozen_.resize(2);
        }
        for (int f = 0; f < 24; ++f) {
            if (full_24_fields || f == 10 || f == 14 || f == 18 || f >= 20) snap_.fields[f].resize(static_cast<std::size_t>(nc));
        }
        for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s].resize(static_cast<std::size_t>(nc));

        d_raw_.zero();
        d_has_frozen_.zero();
        snap_.has_frozen_particles = false;
        snap_.has_backflow_candidates = false;
        const int np = particles.slot_size();
        constexpr int TPB = 256;
        const float inv_n_dV = static_cast<float>(1.0 / (static_cast<double>(n_test) * gcfg.cell_volume_fm3()));

        if (np > 0) {
            const ParticleSoAView pv = particles.view();
            const int p_blocks = (np + TPB - 1) / TPB, b20 = (20 * nc + TPB - 1) / TPB;
            hcgf_detail::deposit_hcgf_cic_kernel<<<p_blocks, TPB>>>(pv, gcfg, nc, inv_n_dV, exclude_frozen, d_raw_.data(), d_has_frozen_.data());
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_raw_.data(), d_tmp_.data(), nc, 20, 0, gcfg);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_tmp_.data(), d_raw_.data(), nc, 20, 1, gcfg);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_raw_.data(), d_tmp_.data(), nc, 20, 2, gcfg);

            const bool use_md = mf_cfg.enabled && (std::fabs(mf_cfg.C_md_gev) > 1.0e-12);
            if (use_md) {
                d_psi_.zero();
                const float inv_n_dV_rho0 = inv_n_dV / static_cast<float>(mf_cfg.rho0_fm3);
                const float inv_lam2 = static_cast<float>(1.0 / (mf_cfg.Lambda_md_gev * mf_cfg.Lambda_md_gev));
                hcgf_detail::deposit_hcgf_psi_kernel<<<p_blocks, TPB>>>(pv, gcfg, nc, inv_n_dV_rho0, inv_lam2, exclude_frozen, d_tmp_.data(), d_psi_.data());
                const int b1 = (nc + TPB - 1) / TPB;
                hcgf_detail::smooth_hcgf_batch_kernel<<<b1, TPB>>>(d_psi_.data(), d_raw_.data(), nc, 1, 0, gcfg);
                hcgf_detail::smooth_hcgf_batch_kernel<<<b1, TPB>>>(d_raw_.data(), d_psi_.data(), nc, 1, 1, gcfg);
                hcgf_detail::smooth_hcgf_batch_kernel<<<b1, TPB>>>(d_psi_.data(), d_raw_.data(), nc, 1, 2, gcfg);
            }

            hcgf_detail::finalize_hcgf_eckart_kernel<<<(nc + TPB - 1) / TPB, TPB>>>(
                d_tmp_.data(), use_md ? d_raw_.data() : nullptr, d_out_.data(), nc, mf_cfg);
            if (n_melt_check >= 0.0f) {
                hcgf_detail::check_frozen_backflow_kernel<<<p_blocks, TPB>>>(
                    pv, gcfg, nc, d_out_.data() + 20 * nc, n_melt_check, d_has_frozen_.data() + 1);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            d_out_.zero();
        }

        const std::size_t bytes = static_cast<std::size_t>(nc) * sizeof(float);
        if (full_24_fields) {
            for (int f = 0; f < 24; ++f) CUDA_CHECK(cudaMemcpy(snap_.fields[f].data(), d_out_.data() + f * nc, bytes, cudaMemcpyDeviceToHost));
        } else {
            for (int f : {10, 14, 18, 20, 21, 22, 23}) CUDA_CHECK(cudaMemcpy(snap_.fields[f].data(), d_out_.data() + f * nc, bytes, cudaMemcpyDeviceToHost));
        }
        for (int s = 0; s < 6; ++s) CUDA_CHECK(cudaMemcpy(snap_.pkin_eckart[s].data(), d_out_.data() + (24 + s) * nc, bytes, cudaMemcpyDeviceToHost));
        int h_fr[2] = {0, 0};
        d_has_frozen_.copy_to_host(h_fr, 2);
        snap_.has_frozen_particles = (h_fr[0] != 0);
        snap_.has_backflow_candidates = (n_melt_check >= 0.0f) ? (h_fr[1] != 0) : (h_fr[0] != 0);
        return snap_;
#else
        (void)full_24_fields; (void)n_melt_check;
        snap_ = compute_hcgf_tmunu_snapshot(n_test, gcfg, mf_cfg, particles.download(), exclude_frozen);
        snap_.has_backflow_candidates = snap_.has_frozen_particles;
        return snap_;
#endif
    }

private:
    HcgfGridSnapshot snap_;
#if TRANSPORT_HAS_CUDA
    DeviceBuffer<float> d_raw_, d_tmp_, d_psi_, d_out_;
    DeviceBuffer<int> d_has_frozen_;
#endif
};

}  // namespace transport
