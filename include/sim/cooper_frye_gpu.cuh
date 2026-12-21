// =================================================================================================
// cooper_frye_gpu.cuh — Un-Binned Fine-Grid CUDA GPU Deterministic Cooper-Frye & U(rho, p*) Engine
//
// Physics & Numerical Architecture:
//   1. Zero Macro-Cell Aggregation: integrates all ~1M-2M fine (100^3 x fine-time) 4D Cornelius
//      hypersurface elements individually on the CUDA GPU in streaming chunks (< 64 MB VRAM).
//   2. Deduplicated 58-Species Quantum Cluster-HRG Table + Full T_tot^{nu mu} Skyrme Energy:
//      Includes the full (kinetic + Skyrme + Symmetry + MDI) stress-energy tensor flux dE_hydro
//      when solving for T_e, deduplicating quantized (n_B, Y_p, e_th) states across 16 CPU threads
//      before launching zero-spill native-FP32 CUDA GPU kernels with FP64 conservation reduction.
//   3. Active 5D EoS Freeze-Out Potential U_s(rho_e, delta_e, p*, T_e) & Exact Per-Element (B,Q,E):
//      Applies MDI dispersion Delta U_{MD,s}(p*), quasiparticle group velocity v*_{qp,s}, smooth
//      potential-barrier deceleration K_asymp = K_med^2 / (K_med + V_{bar,s}), and sign-agnostic
//      per-element momentum scale beta_e + 2x2 (lam_lo_e, lam_hi_e) so (dB, dQ, dE)_CF == (dB, dQ, dE)_hydro.
// =================================================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/cooper_frye_hypersurface.cuh"
#include "sim/freezeout_clusters.cuh"
#include "sim/hcgf_io.cuh"

namespace transport {
namespace cf_gpu {

inline constexpr int CF_GRID_NSP = 6;
inline constexpr int CF_GRID_NY  = 120;
inline constexpr int CF_GRID_NPT = 200;
inline constexpr double CF_GRID_YMIN = -1.2, CF_GRID_YMAX = 1.2;
inline constexpr double CF_GRID_DY   = (CF_GRID_YMAX - CF_GRID_YMIN) / CF_GRID_NY;
inline constexpr double CF_GRID_PMIN = 0.0,  CF_GRID_PMAX = 4.0;
inline constexpr double CF_GRID_DPT  = (CF_GRID_PMAX - CF_GRID_PMIN) / CF_GRID_NPT;

struct CfDeviceOpts {
    bool quantum_statistics = true;
    int max_cluster_A = 6;
    bool include_excited_clusters = true;
    bool local_anisotropy = true;
    bool include_freezeout_potential = true;
    float min_T_mev = 3.0f;
    bool forbid_alpha_condensation = true;
};

inline CfDeviceOpts make_cf_device_opts(const FreezeoutConfig& c) {
    return CfDeviceOpts{c.quantum_statistics, c.max_cluster_A, c.include_excited_clusters,
                        c.local_anisotropy, c.include_freezeout_potential,
                        static_cast<float>(c.min_T_mev), c.forbid_alpha_condensation};
}

struct CfEosFp32 {
    bool enabled = false;
    bool extended_sym = false;
    float rho0_fm3 = 0.16f;
    float A_sk = 0.0f, B_sk = 0.0f, sig = 1.26f, C_sk = 0.0f, D_sk = 0.0f;
    float S_pot = 0.0185f, gamma_sym = 1.0f, a1_sym = 1.0f, a32_sym = 0.0f, a2_sym = 0.0f;
    float C_md = 0.0f, C_md_iso = 0.0f, inv_lam2 = 0.0f;
    float md_sat_kappa = 0.0f, md_lam_beta = 0.0f;
};

inline CfEosFp32 make_cf_eos_fp32(const FreezeoutEosParams& e) {
    CfEosFp32 f{};
    f.enabled = e.enabled && (e.rho0_fm3 > 1.0e-9);
    f.extended_sym = e.extended_sym;
    f.rho0_fm3 = static_cast<float>(e.rho0_fm3);
    f.A_sk = static_cast<float>(e.A_sk_gev); f.B_sk = static_cast<float>(e.B_sk_gev);
    f.sig  = static_cast<float>(e.sigma_exp);
    f.C_sk = static_cast<float>(e.C_sk_gev); f.D_sk = static_cast<float>(e.D_sk_gev);
    f.S_pot = static_cast<float>(e.S_pot_gev); f.gamma_sym = static_cast<float>(e.gamma_sym);
    f.a1_sym = static_cast<float>(e.a1_sym); f.a32_sym = static_cast<float>(e.a32_sym); f.a2_sym = static_cast<float>(e.a2_sym);
    f.C_md = static_cast<float>(e.C_md_gev); f.C_md_iso = static_cast<float>(e.C_md_iso_gev);
    f.inv_lam2 = (e.Lambda_md_gev > 1.0e-6) ? static_cast<float>(1.0 / (e.Lambda_md_gev * e.Lambda_md_gev)) : 0.0f;
    f.md_sat_kappa = static_cast<float>(e.md_sat_kappa);
    f.md_lam_beta  = static_cast<float>(e.md_lam_beta);
    return f;
}

struct CfHrgState {
    float T_gev = 0.010f;
    int n_act = 0;
    std::uint8_t act_ids[NUM_SPECIES] = {};
    float n_eq[NUM_SPECIES] = {};
};

struct CfElemGpuIn {
    std::uint32_t elem_idx = 0U;
    std::int32_t hrg_id = -1;
    float vx = 0.0f, vy = 0.0f, vz = 0.0f, u0 = 1.0f;
    float ds0s = 0.0f, dsv[3] = {0.0f, 0.0f, 0.0f}, v_env = 0.0f;
    float nB_eos = 0.02f, Yp = 0.40f;
    float dB_hydro = 0.0f, dQ_hydro = 0.0f, dE_hydro = 0.0f;
    float est0 = 1.0f;
    float Lambda[9] = {1,0,0, 0,1,0, 0,0,1};
};

struct CfElemGpuPrep {
    std::int32_t hrg_id = -1;
    std::uint32_t elem_idx = 0U;
    float vx = 0.0f, vy = 0.0f, vz = 0.0f, u0 = 1.0f;
    float ds0s = 0.0f, dsv[3] = {0.0f, 0.0f, 0.0f}, v_env = 0.0f;
    float nB_eos = 0.02f, Yp = 0.40f;
    float beta_p = 1.0f, e_stretch = 1.0f;
    float lam_lo = 0.0f, lam_hi = 0.0f;
    float Lambda[9] = {1,0,0, 0,1,0, 0,0,1};
};

struct CfSingleElemDiag {
    double T_mev = 0.0, e_th_used_mev = 0.0, beta_p = 1.0, lam_lo = 0.0, lam_hi = 0.0;
    double B_cf = 0.0, Q_cf = 0.0, E_cf_gev = 0.0;
    double Px_cf_gev = 0.0, Py_cf_gev = 0.0, Pz_cf_gev = 0.0;
};

HD_INLINE float cf_fmax(float a, float b) { return (a > b) ? a : b; }
HD_INLINE float cf_fmin(float a, float b) { return (a < b) ? a : b; }
HD_INLINE float cf_fclamp(float v, float lo, float hi) { return (v < lo) ? lo : ((v > hi) ? hi : v); }

HD_INLINE int cf_obs_slot(int sp_id) {
    if (sp_id == PROTON)   return 0;
    if (sp_id == NEUTRON)  return 1;
    if (sp_id == DEUTERON) return 2;
    if (sp_id == TRITON)   return 3;
    if (sp_id == HELION)   return 4;
    if (sp_id == ALPHA)    return 5;
    return -1;
}

// Fast native-FP32 single-nucleon freeze-out potential U_N(u, delta, t3, p_N^2, T), MD dispersion shift, and dU/dp_N^2
HD_INLINE void eval_nucleon_pot_fp32(const CfEosFp32& eos, float nB_fm3, float Yp, float t3_per_A,
                                     float pN2_gev2, float T_gev,
                                     float& out_U_tot, float& out_dU_md, float& out_dU_dpN2) {
    out_U_tot = out_dU_md = out_dU_dpN2 = 0.0f;
    if (!eos.enabled || nB_fm3 <= 1.0e-12f) return;
    const float u = nB_fm3 / eos.rho0_fm3;
    const float delta = 1.0f - 2.0f * Yp;
    const float u_sk = eos.A_sk * u + eos.B_sk * powf(u, eos.sig) + eos.C_sk * (u * u) + eos.D_sk * (u * u * u);
    float phi_s = 1.0f, dphi_du = 0.0f;
    constexpr float eps2 = 2.5e-5f;
    if (eos.extended_sym) {
        const float r2 = u * u + eps2;
        const float r025 = sqrtf(sqrtf(r2));
        phi_s = eos.a1_sym + eos.a32_sym * r025 + eos.a2_sym * u;
        dphi_du = 0.5f * eos.a32_sym * u * (r025 / r2) + eos.a2_sym;
    } else if (fabsf(eos.gamma_sym - 1.0f) > 1.0e-6f) {
        const float r2 = u * u + eps2;
        phi_s = powf(r2, 0.5f * (eos.gamma_sym - 1.0f));
        dphi_du = (eos.gamma_sym - 1.0f) * u * (phi_s / r2);
    }
    const float u_sym = eos.S_pot * (u * u) * dphi_du * (delta * delta) +
                        2.0f * t3_per_A * eos.S_pot * u * phi_s * delta;
    float u_md = 0.0f, u_md0 = 0.0f;
    if (eos.inv_lam2 > 0.0f && (fabsf(eos.C_md) > 1.0e-9f || fabsf(eos.C_md_iso) > 1.0e-9f)) {
        const float kap = eos.md_sat_kappa, bet = eos.md_lam_beta;
        const float den_k = 1.0f + kap * u;
        const float psi_u = (1.0f + kap) / den_k;
        const float dpsi_du = -(kap * psi_u) / den_k;
        const float r2_l = u * u + 1.0e-3f;
        const float r16 = cbrtf(sqrtf(r2_l));
        const float chi_raw = 1.0f + bet * (r16 - 1.00016660f);
        const float chi_l = (chi_raw > 0.25f) ? chi_raw : 0.25f;
        const float dchi_du = (chi_raw > 0.25f) ? (bet * (u * r16 / (3.0f * r2_l))) : 0.0f;
        const float inv_l2_u = eos.inv_lam2 / (chi_l * chi_l);
        const float dinv_l2_du = -2.0f * inv_l2_u * (dchi_du / chi_l);
        const float c_eff = (eos.C_md + t3_per_A * delta * eos.C_md_iso) * u * psi_u;
        const float q2_th = 3.0f * static_cast<float>(phys::MASS_NUCLEON_AVG) * cf_fmax(0.0f, T_gev);
        const float D0 = 1.0f + q2_th * inv_l2_u;
        const float D  = D0 + cf_fmax(0.0f, pN2_gev2) * inv_l2_u;
        const float u_rearr = 0.5f * (eos.C_md + eos.C_md_iso * (delta * delta)) * (u * u) *
                              (dpsi_du / D0 - psi_u * q2_th * dinv_l2_du / (D0 * D0));
        u_md0 = c_eff / D0 + u_rearr;
        u_md  = c_eff / D  + u_rearr;
        out_dU_dpN2 = -(c_eff * inv_l2_u) / (D * D);
    }
    out_U_tot = u_sk + u_sym + u_md;
    out_dU_md = u_md - u_md0;
}

HD_INLINE float cf_u32_frac(std::uint32_t x, std::uint32_t mult) {
    return static_cast<float>(x * mult) * 2.3283064365386963e-10f;  // exact mod-1 Weyl step in 2 cycles
}

HD_INLINE void elem_so3_angles_fp32(std::uint32_t elem_idx, float& jr, float& phi0,
                                    float& ca_q, float& sa_q, float& cb_q, float& sb_q) {
    const std::uint32_t s = elem_idx + 1U;
    jr   = cf_u32_frac(s, 2654435769U) - 0.5f;
    phi0 = static_cast<float>(phys::TWO_PI) * cf_u32_frac(s, 1640531527U);
    const float ca = 1.0f - 2.0f * cf_u32_frac(s, 3242174889U);
    ca_q = ca;
    sa_q = sqrtf(cf_fmax(0.0f, 1.0f - ca * ca));
    const float ba_q = static_cast<float>(phys::TWO_PI) * cf_u32_frac(s, 2447445413U);
    sincosf(ba_q, &sb_q, &cb_q);
}

HD_INLINE void eval_elem_group_moments_fp32(const CfElemGpuIn& in, const CfHrgState& hrg,
                                            const float Lambda[9], float e_stretch0,
                                            const CfDeviceOpts& cfg, const CfEosFp32& eos,
                                            bool outward_only, float yp_surf_global, float beta_p,
                                            float B_g[2], float Q_g[2], float E_g[2], float& B_abs_out,
                                            bool coarse_probe = false) {
    static constexpr float GL4_X[4] = {-0.86113631f, -0.33998104f, 0.33998104f, 0.86113631f};
    static constexpr float GL4_W[4] = { 0.17392742f,  0.32607258f, 0.32607258f, 0.17392742f};
    static constexpr float GL2_X[2] = {-0.57735027f,  0.57735027f};
    static constexpr float GL2_W[2] = { 0.5f,         0.5f};

    B_g[0] = B_g[1] = 0.0f;
    Q_g[0] = Q_g[1] = 0.0f;
    E_g[0] = E_g[1] = 0.0f;
    B_abs_out = 0.0f;

    float jr = 0.0f, phi0 = 0.0f, ca_q = 1.0f, sa_q = 0.0f, cb_q = 1.0f, sb_q = 0.0f;
    elem_so3_angles_fp32(in.elem_idx, jr, phi0, ca_q, sa_q, cb_q, sb_q);
    const float est = beta_p * e_stretch0;
    const float T_gev = hrg.T_gev;
    const float ts = cf_fmax(1.0e-4f, T_gev);
    const bool use_pot = cfg.include_freezeout_potential && eos.enabled;
    const float min_flux = coarse_probe ? 5.0e-6f : 1.0e-8f;

    for (int k_sp = 0; k_sp < hrg.n_act; ++k_sp) {
        const int id = static_cast<int>(hrg.act_ids[k_sp]);
        const SpeciesInfo sp = get_species_info(id);
        const float neq = hrg.n_eq[id];
        if (neq <= 0.0f || fabsf(neq * in.v_env) <= min_flux) continue;

        const int A = sp.baryon_num, Z = sp.charge;
        const float Af = static_cast<float>(A), Zf = static_cast<float>(Z);
        const int grp = (Zf > yp_surf_global * Af) ? 1 : 0;
        const float t3_n = static_cast<float>((A - Z) - Z) / Af;
        const float mk = static_cast<float>(sp.pole_mass_gev);
        const float p_th = sqrtf(cf_fmax(1.0e-8f, mk * T_gev + 1.5f * T_gev * T_gev));
        const bool fine = !coarse_probe && ((!sp.is_excited && A <= 4) || (fabsf(neq * in.v_env) * Af >= 5.0e-4f));
        const int nr = fine ? 4 : 2, nth = fine ? 4 : 2, nphi = fine ? 6 : 4;
        const float dxi = fine ? 0.92f : 1.35f;

        float q_n[4], u_r[4], u_s = 0.0f, cph[6], sph[6];
        for (int r = 0; r < nr; ++r) {
            q_n[r] = cf_fmax(0.08f, (static_cast<float>(r) + 0.5f + 0.65f * jr) * dxi) * p_th;
            float dU_md = 0.0f;
            if (use_pot) {
                float ut_d = 0.0f, du_d = 0.0f;
                const float pN_est = (est * q_n[r]) / Af;
                eval_nucleon_pot_fp32(eos, in.nB_eos, in.Yp, t3_n, pN_est * pN_est, T_gev, ut_d, dU_md, du_d);
            }
            const float disp = (sqrtf(mk * mk + q_n[r] * q_n[r]) - mk) + Af * dU_md;
            u_r[r] = q_n[r] * q_n[r] * expf(-cf_fclamp(disp / ts, 0.0f, 75.0f)) * dxi;
            u_s += u_r[r];
        }
        if (u_s <= 1.0e-30f) continue;
        const float two_pi_nphi = static_cast<float>(phys::TWO_PI) / static_cast<float>(nphi);
        for (int m = 0; m < nphi; ++m) {
            sincosf(phi0 + two_pi_nphi * static_cast<float>(m), &sph[m], &cph[m]);
        }

        float sp_w = 0.0f, sp_wa = 0.0f, sp_we = 0.0f;
        const float inv_AA = 1.0f / (Af * Af);
        const float two_inv_A = 2.0f / Af;
        for (int r = 0; r < nr; ++r) {
            const float ur = neq * (u_r[r] / u_s);
            for (int j = 0; j < nth; ++j) {
                const float cth = fine ? GL4_X[j] : GL2_X[j];
                const float w_a = (fine ? GL4_W[j] : GL2_W[j]) / static_cast<float>(nphi);
                const float sth = sqrtf(cf_fmax(0.0f, 1.0f - cth * cth));
                const float ur_wa = ur * w_a;
                for (int m = 0; m < nphi; ++m) {
                    const float ux0 = sth * cph[m], uy0 = sth * sph[m];
                    const float x1 = ca_q * ux0 + sa_q * cth, z1 = -sa_q * ux0 + ca_q * cth;
                    const float qx = q_n[r] * (cb_q * x1 - sb_q * uy0);
                    const float qy = q_n[r] * (sb_q * x1 + cb_q * uy0);
                    const float qz = q_n[r] * z1;
                    const float pxs = est * (Lambda[0] * qx + Lambda[1] * qy + Lambda[2] * qz);
                    const float pys = est * (Lambda[3] * qx + Lambda[4] * qy + Lambda[5] * qz);
                    const float pzs = est * (Lambda[6] * qx + Lambda[7] * qy + Lambda[8] * qz);
                    const float p2s = pxs * pxs + pys * pys + pzs * pzs;
                    const float es = sqrtf(mk * mk + p2s);
                    float u_tot = 0.0f, vfac = 1.0f / es;
                    if (use_pot) {
                        float dU_d = 0.0f, du_dpN2 = 0.0f;
                        eval_nucleon_pot_fp32(eos, in.nB_eos, in.Yp, t3_n, p2s * inv_AA, T_gev, u_tot, dU_d, du_dpN2);
                        vfac += two_inv_A * du_dpN2;
                    }
                    const float fn = in.ds0s + vfac * (pxs * in.dsv[0] + pys * in.dsv[1] + pzs * in.dsv[2]);
                    if (outward_only && fn <= 0.0f) continue;
                    const float w_ev = ur_wa * fn;
                    const float Em = in.u0 * (es + (in.vx * pxs + in.vy * pys + in.vz * pzs));
                    float Ef = Em;
                    if (use_pot && u_tot < 0.0f) {
                        const float ekin = cf_fmax(0.0f, Em - mk);
                        const float vbar = -0.5f * Af * u_tot;
                        Ef = mk + (ekin * ekin) / cf_fmax(1.0e-12f, ekin + vbar);
                    }
                    sp_w  += w_ev;
                    sp_wa += fabsf(w_ev);
                    sp_we += w_ev * Ef;
                }
            }
        }
        B_g[grp] += Af * sp_w;
        Q_g[grp] += Zf * sp_w;
        E_g[grp] += sp_we;
        B_abs_out += Af * sp_wa;
    }
}

HD_INLINE void solve_elem_lam_2x2(float dB_tgt, float dQ_tgt,
                                  const float B_g[2], const float Q_g[2], float B_abs,
                                  float& out_lam_lo, float& out_lam_hi, bool& out_pos_valid) {
    out_lam_lo = out_lam_hi = 0.0f;
    out_pos_valid = false;
    const float B_tot = B_g[0] + B_g[1];
    if (B_abs <= 1.0e-16f || fabsf(dB_tgt) <= 1.0e-15f) return;

    const float denom_safe = (fabsf(B_tot) >= 0.08f * B_abs)
        ? B_tot
        : ((B_tot >= 0.0f ? 1.0f : -1.0f) * (0.08f * B_abs));
    const float lam_com = cf_fclamp(dB_tgt / denom_safe, -6.0f, 6.0f);
    out_lam_lo = out_lam_hi = lam_com;
    out_pos_valid = (fabsf(B_tot) >= 0.08f * B_abs) && (lam_com > 0.05f) && (lam_com < 6.0f);

    const float det = B_g[1] * Q_g[0] - B_g[0] * Q_g[1];
    if (fabsf(det) > 1.0e-14f * B_abs * B_abs && dB_tgt * B_tot > 0.0f) {
        const float lh = (dB_tgt * Q_g[0] - B_g[0] * dQ_tgt) / det;
        const float ll = (B_g[1] * dQ_tgt - dB_tgt * Q_g[1]) / det;
        if (lh >= 0.08f && lh <= 6.0f && ll >= 0.08f && ll <= 6.0f) {
            out_lam_lo = ll;
            out_lam_hi = lh;
            out_pos_valid = true;
        }
    }
}

HD_INLINE void prepare_cf_elem_fp32(const CfElemGpuIn& in, const CfHrgState* hrg_table,
                                    const CfDeviceOpts& cfg, const CfEosFp32& eos,
                                    bool outward_only, float yp_surf_global,
                                    CfElemGpuPrep& out) {
    out = CfElemGpuPrep{};
    out.hrg_id = -1;
    out.elem_idx = in.elem_idx;
    if (in.hrg_id < 0 || in.v_env <= 1.0e-14f || fabsf(in.dB_hydro) <= 1.0e-13f) return;
    const CfHrgState& hrg = hrg_table[in.hrg_id];

    for (int m = 0; m < 9; ++m) out.Lambda[m] = in.Lambda[m];
    const float est0 = in.est0;

    const float dB_f = in.dB_hydro;
    const float dQ_f = in.dQ_hydro;
    const float dE_f = in.dE_hydro;
    float Bg[2], Qg[2], Eg[2], B_abs = 0.0f, ll = 0.0f, lh = 0.0f;
    bool pos_ok = false;

    float beta_best = 1.0f;
    if (cfg.include_freezeout_potential && (dB_f * dE_f) > 0.0f && fabsf(dE_f) > 1.0e-14f) {
        const float inv_dE = 1.0f / dE_f;
        // Stage 1: Fast 16-node pure-FP32 root-find for beta_p
        eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, 1.0f, Bg, Qg, Eg, B_abs, true);
        solve_elem_lam_2x2(dB_f, dQ_f, Bg, Qg, B_abs, ll, lh, pos_ok);
        if (B_abs <= 1.0e-16f) return;
        if (pos_ok) {
            const float f1 = ((ll * Eg[0] + lh * Eg[1]) * inv_dE) - 1.0f;
            float best_abs = fabsf(f1);
            if (best_abs > 2.0e-4f) {
                float B0[2], Q0[2], E0[2], Ba0 = 0.0f, ll0 = 0.0f, lh0 = 0.0f; bool ok0 = false;
                eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, 0.15f, B0, Q0, E0, Ba0, true);
                solve_elem_lam_2x2(dB_f, dQ_f, B0, Q0, Ba0, ll0, lh0, ok0);
                const float f0 = ok0 ? (((ll0 * E0[0] + lh0 * E0[1]) * inv_dE) - 1.0f) : f1;
                if (ok0 && fabsf(f0) < best_abs) { best_abs = fabsf(f0); beta_best = 0.15f; }

                float b_lo = 1.0f, b_hi = 1.0f;
                float f_lo = f1, f_hi = f1;
                if (ok0 && (f0 * f1 <= 0.0f)) {
                    b_lo = 0.15f; b_hi = 1.0f; f_lo = f0; f_hi = f1;
                } else {
                    float B2[2], Q2[2], E2[2], Ba2 = 0.0f, ll2 = 0.0f, lh2 = 0.0f; bool ok2 = false;
                    eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, 2.60f, B2, Q2, E2, Ba2, true);
                    solve_elem_lam_2x2(dB_f, dQ_f, B2, Q2, Ba2, ll2, lh2, ok2);
                    const float f2 = ok2 ? (((ll2 * E2[0] + lh2 * E2[1]) * inv_dE) - 1.0f) : f1;
                    if (ok2 && fabsf(f2) < best_abs) { best_abs = fabsf(f2); beta_best = 2.60f; }
                    if (ok2 && (f1 * f2 <= 0.0f)) {
                        b_lo = 1.0f; b_hi = 2.60f; f_lo = f1; f_hi = f2;
                    } else if (ok0 && ok2 && (f0 * f2 <= 0.0f)) {
                        b_lo = 0.15f; b_hi = 2.60f; f_lo = f0; f_hi = f2;
                    }
                }
                for (int it = 0; it < 6 && (b_hi - b_lo) > 1.0e-3f; ++it) {
                    float b_cur = 0.5f * (b_lo + b_hi);
                    if (it % 3 != 2 && fabsf(f_hi - f_lo) > 1.0e-10f) {
                        const float pad = 0.08f * (b_hi - b_lo);
                        const float b_sec = b_lo - f_lo * (b_hi - b_lo) / (f_hi - f_lo);
                        if (b_sec > b_lo + pad && b_sec < b_hi - pad) b_cur = b_sec;
                    }
                    float Bm[2], Qm[2], Em[2], Bam = 0.0f, llm = 0.0f, lhm = 0.0f; bool okm = false;
                    eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, b_cur, Bm, Qm, Em, Bam, true);
                    solve_elem_lam_2x2(dB_f, dQ_f, Bm, Qm, Bam, llm, lhm, okm);
                    if (!okm) { b_hi = 0.5f * (b_cur + b_hi); continue; }
                    const float fm = ((llm * Em[0] + lhm * Em[1]) * inv_dE) - 1.0f;
                    if (fabsf(fm) < best_abs) { best_abs = fabsf(fm); beta_best = b_cur; }
                    if (fabsf(fm) < 2.0e-4f) break;
                    if (fm * f_lo <= 0.0f) { b_hi = b_cur; f_hi = fm; }
                    else                   { b_lo = b_cur; f_lo = fm; }
                }
            }
        }
    }

    // Stage 2: Exact polish on the full 4x4x6 emission quadrature nodes
    eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, beta_best, Bg, Qg, Eg, B_abs, false);
    solve_elem_lam_2x2(dB_f, dQ_f, Bg, Qg, B_abs, ll, lh, pos_ok);
    if (B_abs <= 1.0e-16f) return;
    if (cfg.include_freezeout_potential && pos_ok && (dB_f * dE_f) > 0.0f && fabsf(dE_f) > 1.0e-14f &&
        beta_best > 0.155f && beta_best < 2.59f) {
        const float inv_dE = 1.0f / dE_f;
        float fa = ((ll * Eg[0] + lh * Eg[1]) * inv_dE) - 1.0f;
        if (fabsf(fa) > 2.5e-5f) {
            float ba = beta_best;
            float bb = cf_fclamp(ba * (1.0f - 0.85f * cf_fclamp(fa, -0.15f, 0.15f)), 0.15f, 2.60f);
            if (fabsf(bb - ba) < 5.0e-4f) bb = cf_fclamp(ba + ((ba < 1.3f) ? 2.0e-3f : -2.0e-3f), 0.15f, 2.60f);
            for (int p_it = 0; p_it < 2; ++p_it) {
                float Bb[2], Qb[2], Eb[2], Bab = 0.0f, llb = 0.0f, lhb = 0.0f; bool okb = false;
                eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, bb, Bb, Qb, Eb, Bab, false);
                solve_elem_lam_2x2(dB_f, dQ_f, Bb, Qb, Bab, llb, lhb, okb);
                if (!okb) break;
                const float fb = ((llb * Eb[0] + lhb * Eb[1]) * inv_dE) - 1.0f;
                if (fabsf(fb) < fabsf(fa)) {
                    beta_best = bb; ll = llb; lh = lhb;
                    Bg[0] = Bb[0]; Bg[1] = Bb[1]; Qg[0] = Qb[0]; Qg[1] = Qb[1]; Eg[0] = Eb[0]; Eg[1] = Eb[1];
                }
                if (fabsf(fb) < 2.5e-5f || fabsf(fb - fa) < 1.0e-10f) break;
                const float b_next = cf_fclamp(bb - fb * (bb - ba) / (fb - fa), 0.15f, 2.60f);
                ba = bb; fa = fb; bb = b_next;
            }
            if (beta_best != ba) {
                eval_elem_group_moments_fp32(in, hrg, out.Lambda, est0, cfg, eos, outward_only, yp_surf_global, beta_best, Bg, Qg, Eg, B_abs, false);
                solve_elem_lam_2x2(dB_f, dQ_f, Bg, Qg, B_abs, ll, lh, pos_ok);
            }
        }
    }

    out.hrg_id = in.hrg_id;
    out.vx = in.vx; out.vy = in.vy; out.vz = in.vz; out.u0 = in.u0;
    out.ds0s = in.ds0s; out.dsv[0] = in.dsv[0]; out.dsv[1] = in.dsv[1]; out.dsv[2] = in.dsv[2];
    out.v_env = in.v_env;
    out.nB_eos = in.nB_eos; out.Yp = in.Yp;
    out.beta_p = beta_best; out.e_stretch = beta_best * est0;
    out.lam_lo = ll; out.lam_hi = lh;
}

HD_INLINE void cf_add_f32(float* dst, float val, bool use_atomic) {
#if defined(__CUDA_ARCH__)
    if (use_atomic) { atomicAdd(dst, val); return; }
#else
    (void)use_atomic;
#endif
    *dst += val;
}

HD_INLINE void bin_stable_daughter_fp32(int sp_id, float wf, float E, float px, float py, float pz,
                                        float* grid_grp, bool use_atomic) {
    if (grid_grp == nullptr) return;
    const int s_i = cf_obs_slot(sp_id);
    if (s_i < 0) return;
    const float pt = sqrtf(px * px + py * py);
    const float num = cf_fmax(1.0e-12f, E + pz);
    const float den = cf_fmax(1.0e-12f, E - pz);
    const float ycm = 0.5f * logf(num / den);
    const int iy = static_cast<int>(floorf((ycm - static_cast<float>(CF_GRID_YMIN)) / static_cast<float>(CF_GRID_DY)));
    const int ip = static_cast<int>(floorf((pt  - static_cast<float>(CF_GRID_PMIN)) / static_cast<float>(CF_GRID_DPT)));
    if (iy < 0 || iy >= CF_GRID_NY || ip < 0 || ip >= CF_GRID_NPT) return;
    const float inv_pt = 1.0f / cf_fmax(1.0e-12f, pt);
    const float cx = px * inv_pt;
    const float sy = py * inv_pt;
    float* cell = grid_grp + (((s_i * CF_GRID_NY + iy) * CF_GRID_NPT + ip) * 3);
    cf_add_f32(&cell[0], wf, use_atomic);
    cf_add_f32(&cell[1], wf * cx, use_atomic);
    cf_add_f32(&cell[2], wf * (cx * cx - sy * sy), use_atomic);
}

struct CfDecayItemFp32 {
    int sp_id;
    int depth;
    float w, mass, E, px, py, pz;
};

#if defined(__CUDA_ARCH__)
__device__ __noinline__
#else
inline
#endif
void decay_excited_node_fp32(int root_sp, float root_m, float root_w,
                             float root_E, float root_px, float root_py, float root_pz,
                             std::uint32_t node_uid, float* grid_grp, bool use_atomic) {
    CfDecayItemFp32 stk[12];
    int top = 0;
    stk[top++] = {root_sp, 0, root_w, root_m, root_E, root_px, root_py, root_pz};
    std::uint32_t vtx = 0U;
    while (top > 0) {
        const CfDecayItemFp32 cur = stk[--top];
        const SpeciesInfo sp = get_species_info(cur.sp_id);
        if (!sp.is_excited || cur.depth >= 6) {
            bin_stable_daughter_fp32(cur.sp_id, cur.w, cur.E, cur.px, cur.py, cur.pz, grid_grp, use_atomic);
            continue;
        }
        const ResonanceDecaySpec dspec = get_decay_spec(cur.sp_id);
        float br_w[3] = {0.0f, 0.0f, 0.0f}, br_sum = 0.0f;
        for (int b = 0; b < dspec.n_branches; ++b) {
            br_w[b] = static_cast<float>(branch_partial_width_gev(cur.sp_id, b, static_cast<Real>(cur.mass)));
            br_sum += br_w[b];
        }
        if (br_sum <= 0.0f) {
            for (int b = 0; b < dspec.n_branches; ++b) {
                br_w[b] = static_cast<float>(dspec.branches[b].br_pole);
                br_sum += br_w[b];
            }
        }
        if (br_sum <= 0.0f) continue;

        const std::uint32_t s_u = node_uid * 17U + (++vtx);
        const float cth0 = 1.0f - 2.0f * cf_u32_frac(s_u, 2654435769U);
        const float phi0 = static_cast<float>(phys::TWO_PI) * cf_u32_frac(s_u, 1640531527U);
        for (int b = 0; b < dspec.n_branches; ++b) {
            if (br_w[b] <= 0.0f) continue;
            const float wb = 0.5f * cur.w * (br_w[b] / br_sum);
            if (fabsf(wb) <= 1.0e-12f) continue;
            const int d1 = dspec.branches[b].d1, d2 = dspec.branches[b].d2;
            const SpeciesInfo s1 = get_species_info(d1), s2 = get_species_info(d2);
            const float ma = static_cast<float>(s1.pole_mass_gev), mb = static_cast<float>(s2.pole_mass_gev);
            const float m_eff = (cur.mass > ma + mb + 1.0e-6f) ? cur.mass : (ma + mb + 1.0e-4f);
            const float E_eff = sqrtf(m_eff * m_eff + cur.px * cur.px + cur.py * cur.py + cur.pz * cur.pz);
            const FourVector P_par{static_cast<Real>(E_eff), static_cast<Real>(cur.px),
                                   static_cast<Real>(cur.py), static_cast<Real>(cur.pz)};
            for (int dir = 0; dir < 2; ++dir) {
                const float cth = (dir == 0) ? cth0 : -cth0;
                const float phi = (dir == 0) ? phi0 : (phi0 + static_cast<float>(phys::PI));
                FourVector pa{}, pb{};
                decay_isotropic_1to2(P_par, static_cast<Real>(m_eff), static_cast<Real>(ma), static_cast<Real>(mb),
                                     static_cast<Real>(cth), static_cast<Real>(phi), pa, pb);
                if (!s1.is_excited) {
                    bin_stable_daughter_fp32(d1, wb, static_cast<float>(pa.t), static_cast<float>(pa.x),
                                             static_cast<float>(pa.y), static_cast<float>(pa.z), grid_grp, use_atomic);
                } else if (top < 12) {
                    stk[top++] = {d1, cur.depth + 1, wb, ma, static_cast<float>(pa.t),
                                  static_cast<float>(pa.x), static_cast<float>(pa.y), static_cast<float>(pa.z)};
                }
                if (!s2.is_excited) {
                    bin_stable_daughter_fp32(d2, wb, static_cast<float>(pb.t), static_cast<float>(pb.x),
                                             static_cast<float>(pb.y), static_cast<float>(pb.z), grid_grp, use_atomic);
                } else if (top < 12) {
                    stk[top++] = {d2, cur.depth + 1, wb, mb, static_cast<float>(pb.t),
                                  static_cast<float>(pb.x), static_cast<float>(pb.y), static_cast<float>(pb.z)};
                }
            }
        }
    }
}

HD_INLINE void decay_and_bin_node_fp32(int root_sp, float root_m, float root_w,
                                       float root_E, float root_px, float root_py, float root_pz,
                                       std::uint32_t node_uid, float* grid_grp, bool use_atomic) {
    if (grid_grp == nullptr || fabsf(root_w) <= 1.0e-11f) return;
    const SpeciesInfo sp0 = get_species_info(root_sp);
    if (!sp0.is_excited) {
        bin_stable_daughter_fp32(root_sp, root_w, root_E, root_px, root_py, root_pz, grid_grp, use_atomic);
        return;
    }
    decay_excited_node_fp32(root_sp, root_m, root_w, root_E, root_px, root_py, root_pz, node_uid, grid_grp, use_atomic);
}

HD_INLINE void emit_prepared_elem_lane_fp32(const CfElemGpuPrep& el, const CfHrgState* hrg_table,
                                            int lane, int stride,
                                            const CfDeviceOpts& cfg, const CfEosFp32& eos,
                                            bool outward_only, float yp_surf_global,
                                            float* grid_lo, float* grid_hi,
                                            float cons12_lane[12], bool use_atomic) {
    static constexpr float GL4_X[4] = {-0.86113631f, -0.33998104f, 0.33998104f, 0.86113631f};
    static constexpr float GL4_W[4] = { 0.17392742f,  0.32607258f, 0.32607258f, 0.17392742f};
    static constexpr float GL2_X[2] = {-0.57735027f,  0.57735027f};
    static constexpr float GL2_W[2] = { 0.5f,         0.5f};

    for (int k = 0; k < 12; ++k) cons12_lane[k] = 0.0f;
    if (el.hrg_id < 0) return;
    const CfHrgState& hrg = hrg_table[el.hrg_id];

    float jr = 0.0f, phi0 = 0.0f, ca_q = 1.0f, sa_q = 0.0f, cb_q = 1.0f, sb_q = 0.0f;
    elem_so3_angles_fp32(el.elem_idx, jr, phi0, ca_q, sa_q, cb_q, sb_q);
    const float est = el.e_stretch;
    const float T_gev = hrg.T_gev;
    const float ts = cf_fmax(1.0e-4f, T_gev);
    const bool use_pot = cfg.include_freezeout_potential && eos.enabled;
    const float ig = el.u0 / (el.u0 + 1.0f);

    for (int k_sp = 0; k_sp < hrg.n_act; ++k_sp) {
        const int id = static_cast<int>(hrg.act_ids[k_sp]);
        const SpeciesInfo sp = get_species_info(id);
        const float neq = hrg.n_eq[id];
        if (neq <= 0.0f || fabsf(neq * el.v_env) <= 1.0e-8f) continue;

        const int A = sp.baryon_num, Z = sp.charge;
        const float Af = static_cast<float>(A), Zf = static_cast<float>(Z);
        const int grp = (Zf > yp_surf_global * Af) ? 1 : 0;
        const float lam_e = (grp == 1) ? el.lam_hi : el.lam_lo;
        if (fabsf(lam_e) <= 1.0e-15f) continue;

        const float t3_n = static_cast<float>((A - Z) - Z) / Af;
        const float mk = static_cast<float>(sp.pole_mass_gev);
        const float p_th = sqrtf(cf_fmax(1.0e-8f, mk * T_gev + 1.5f * T_gev * T_gev));
        const bool fine = (!sp.is_excited && A <= 4) || (fabsf(neq * el.v_env) * Af >= 5.0e-4f);
        const int nr = fine ? 4 : 2, nth = fine ? 4 : 2, nphi = fine ? 6 : 4;
        const float dxi = fine ? 0.92f : 1.35f;

        float q_n[4], u_r[4], u_s = 0.0f, cph[6], sph[6];
        for (int r = 0; r < nr; ++r) {
            q_n[r] = cf_fmax(0.08f, (static_cast<float>(r) + 0.5f + 0.65f * jr) * dxi) * p_th;
            float dU_md = 0.0f;
            if (use_pot) {
                float ut_d = 0.0f, du_d = 0.0f;
                const float pN_est = (est * q_n[r]) / Af;
                eval_nucleon_pot_fp32(eos, el.nB_eos, el.Yp, t3_n, pN_est * pN_est, T_gev, ut_d, dU_md, du_d);
            }
            const float disp = (sqrtf(mk * mk + q_n[r] * q_n[r]) - mk) + Af * dU_md;
            u_r[r] = q_n[r] * q_n[r] * expf(-cf_fclamp(disp / ts, 0.0f, 75.0f)) * dxi;
            u_s += u_r[r];
        }
        if (u_s <= 1.0e-30f) continue;
        const float two_pi_nphi = static_cast<float>(phys::TWO_PI) / static_cast<float>(nphi);
        for (int m = 0; m < nphi; ++m) {
            sincosf(phi0 + two_pi_nphi * static_cast<float>(m), &sph[m], &cph[m]);
        }

        const int n_nodes = nr * nth * nphi;
        float* g_dst = (grp == 1) ? grid_hi : grid_lo;
        float* c_dst = cons12_lane + (grp * 6);
        const float inv_AA = 1.0f / (Af * Af);
        const float two_inv_A = 2.0f / Af;
        for (int nid = lane; nid < n_nodes; nid += stride) {
            const int r = nid / (nth * nphi);
            const int rem = nid - r * (nth * nphi);
            const int j = rem / nphi, m = rem - j * nphi;
            const float ur = neq * (u_r[r] / u_s);
            const float cth = fine ? GL4_X[j] : GL2_X[j];
            const float w_a = (fine ? GL4_W[j] : GL2_W[j]) / static_cast<float>(nphi);
            const float sth = sqrtf(cf_fmax(0.0f, 1.0f - cth * cth));
            const float ux0 = sth * cph[m], uy0 = sth * sph[m];
            const float x1 = ca_q * ux0 + sa_q * cth, z1 = -sa_q * ux0 + ca_q * cth;
            const float qx = q_n[r] * (cb_q * x1 - sb_q * uy0);
            const float qy = q_n[r] * (sb_q * x1 + cb_q * uy0);
            const float qz = q_n[r] * z1;
            const float pxs = est * (el.Lambda[0] * qx + el.Lambda[1] * qy + el.Lambda[2] * qz);
            const float pys = est * (el.Lambda[3] * qx + el.Lambda[4] * qy + el.Lambda[5] * qz);
            const float pzs = est * (el.Lambda[6] * qx + el.Lambda[7] * qy + el.Lambda[8] * qz);
            const float p2s = pxs * pxs + pys * pys + pzs * pzs;
            const float es = sqrtf(mk * mk + p2s);
            float u_tot = 0.0f, vfac = 1.0f / es;
            if (use_pot) {
                float dU_d = 0.0f, du_dpN2 = 0.0f;
                eval_nucleon_pot_fp32(eos, el.nB_eos, el.Yp, t3_n, p2s * inv_AA, T_gev, u_tot, dU_d, du_dpN2);
                vfac += two_inv_A * du_dpN2;
            }
            const float fn = el.ds0s + vfac * (pxs * el.dsv[0] + pys * el.dsv[1] + pzs * el.dsv[2]);
            if (outward_only && fn <= 0.0f) continue;
            const float w_ev = lam_e * (ur * w_a) * fn;
            if (fabsf(w_ev) <= 1.0e-11f) continue;

            const float vp = el.vx * pxs + el.vy * pys + el.vz * pzs;
            const float Em = el.u0 * (es + vp);
            const float pxm = pxs + el.vx * el.u0 * (es + ig * vp);
            const float pym = pys + el.vy * el.u0 * (es + ig * vp);
            const float pzm = pzs + el.vz * el.u0 * (es + ig * vp);
            float Ef = Em, pxf = pxm, pyf = pym, pzf = pzm;
            if (use_pot && u_tot < 0.0f) {
                const float ekin = cf_fmax(0.0f, Em - mk);
                const float vbar = -0.5f * Af * u_tot;
                Ef = mk + (ekin * ekin) / cf_fmax(1.0e-12f, ekin + vbar);
                const float pm2 = cf_fmax(1.0e-18f, pxm * pxm + pym * pym + pzm * pzm);
                const float sc = sqrtf(cf_fmax(0.0f, (Ef - mk) * (Ef + mk)) / pm2);
                pxf = sc * pxm; pyf = sc * pym; pzf = sc * pzm;
            }
            c_dst[0] += w_ev * Af;
            c_dst[1] += w_ev * Zf;
            c_dst[2] += w_ev * Ef;
            c_dst[3] += w_ev * pxf;
            c_dst[4] += w_ev * pyf;
            c_dst[5] += w_ev * pzf;

            const std::uint32_t node_uid = (el.elem_idx * 8192U) + static_cast<std::uint32_t>(id * 128 + nid);
            decay_and_bin_node_fp32(id, mk, w_ev, Ef, pxf, pyf, pzf, node_uid, g_dst, use_atomic);
        }
    }
}

inline bool compute_elem_thermo_target(const CooperFryeElement& e, const CfDeviceOpts& cfg,
                                       const FreezeoutEosParams& eos, bool outward_only,
                                       double yp_surf_global, double& out_v_env,
                                       double& out_nB_eos, double& out_yp_s, double& out_eth_use) {
    const bool signed_cf = !outward_only;
    const double dsv_mag = std::sqrt(e.dSigma_vec_star[0] * e.dSigma_vec_star[0] +
                                     e.dSigma_vec_star[1] * e.dSigma_vec_star[1] +
                                     e.dSigma_vec_star[2] * e.dSigma_vec_star[2]);
    out_v_env = (signed_cf ? std::fabs(e.dSigma0_star) : e.dSigma0_star) + dsv_mag;
    if (out_v_env <= 1.0e-14 || std::fabs(e.dB_hydro) <= 1.0e-13) return false;
    if (outward_only && (e.dSigma0_star <= -dsv_mag || e.dB_hydro <= 0.0)) return false;

    out_nB_eos = fo_detail::fo_dclamp(e.nB_fm3, 0.002, 0.45);
    out_yp_s = (signed_cf && yp_surf_global > 0.0 &&
                (e.dB_hydro / fo_detail::fo_dmax(1.0e-14, std::fabs(e.dSigma0_star)) < 0.0 ||
                 e.Yp <= 0.041 || e.Yp >= 0.959))
                   ? yp_surf_global
                   : fo_detail::fo_dclamp(e.Yp, 0.03, 0.97);

    out_eth_use = e.e_th_gev;
    if (cfg.include_freezeout_potential) {
        double v_mf_c = 0.0, P_int_c = 0.0;
        fo_detail::eval_freezeout_int_pressure(eos, out_nB_eos, out_yp_s, fo_detail::fo_dmax(0.0, e.e_th_gev), v_mf_c, P_int_c);
        double eth_base = e.e_th_gev;
        if (std::fabs(e.dSigma0_star) > 0.25 * out_v_env && (e.dB_hydro * e.dP_hydro[0]) > 0.0) {
            const double P_tot = (e.Pkin_star[0] + e.Pkin_star[3] + e.Pkin_star[5]) / 3.0 + P_int_c;
            const double v_dot_dsv = e.vx_e * e.dSigma_vec_star[0] + e.vy_e * e.dSigma_vec_star[1] + e.vz_e * e.dSigma_vec_star[2];
            const double pdv_per_b = (P_tot / out_nB_eos) * (v_dot_dsv / e.dSigma0_star);
            const double m_rest = out_yp_s * phys::MASS_PROTON + (1.0 - out_yp_s) * phys::MASS_NEUTRON;
            const double e_th_tmunu = (e.dP_hydro[0] / (e.u0 * e.dB_hydro)) - pdv_per_b - m_rest;
            eth_base = fo_detail::fo_dmin(e.e_th_gev, e_th_tmunu);
        }
        // Remove the mean exit-potential energy (~0.5 * v_mf_c, matching the rationalized exit
        // potential shift ekin*vbar/(ekin+vbar) in prepare_cf_elements_fp32_kernel) before
        // inverting the potential-free HRG EoS so T_hrg and T_eff remain self-consistent (beta_p ~ 1).
        out_eth_use = fo_detail::fo_dclamp(eth_base - 0.5 * v_mf_c, -0.0070, 0.350);
    }
    return true;
}

inline void solve_single_hrg_state(double nB_eos, double yp_s, double e_th_use,
                                   const CfDeviceOpts& cfg, CfHrgState& out_st) {
    out_st = CfHrgState{};
    double T_gev = 0.010, muB = 0.93, muQ = 0.0, n_eq[NUM_SPECIES] = {};
    fo_detail::invert_local_cluster_eos(
        nB_eos, yp_s, e_th_use, cfg.include_excited_clusters, cfg.max_cluster_A,
        T_gev, muB, muQ, n_eq, cfg.quantum_statistics,
        !cfg.forbid_alpha_condensation, static_cast<double>(cfg.min_T_mev) * 1.0e-3, cfg.forbid_alpha_condensation);
    double nB_h = 0.0, nQ_h = 0.0;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (sp.baryon_num >= 1 && sp.baryon_num <= cfg.max_cluster_A && !is_delta(id) &&
            (!sp.is_excited || cfg.include_excited_clusters)) {
            nB_h += sp.baryon_num * n_eq[id];
        }
    }
    if (nB_h > 1.0e-15) {
        const double ren = nB_eos / nB_h;
        for (int id = 0; id < NUM_SPECIES; ++id) {
            n_eq[id] *= ren;
            const SpeciesInfo sp = get_species_info(id);
            if (sp.baryon_num >= 1 && sp.baryon_num <= cfg.max_cluster_A && !is_delta(id) &&
                (!sp.is_excited || cfg.include_excited_clusters)) {
                nQ_h += sp.charge * n_eq[id];
            }
        }
        const double mdq = fo_detail::fo_dmin(n_eq[PROTON], n_eq[NEUTRON]);
        const double dqf = fo_detail::fo_dclamp(yp_s * nB_eos - nQ_h, -mdq, mdq);
        n_eq[PROTON]  += dqf;
        n_eq[NEUTRON] -= dqf;
    }
    out_st.T_gev = static_cast<float>(T_gev);
    out_st.n_act = 0;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const float v = static_cast<float>(n_eq[id]);
        out_st.n_eq[id] = v;
        const SpeciesInfo sp = get_species_info(id);
        if (v > 1.0e-10f && sp.baryon_num >= 1 && sp.baryon_num <= cfg.max_cluster_A && !is_delta(id) &&
            (!sp.is_excited || cfg.include_excited_clusters)) {
            out_st.act_ids[out_st.n_act++] = static_cast<std::uint8_t>(id);
        }
    }
}

inline void populate_elem_aniso_cpu(const CooperFryeElement& e, float T_gev, const CfDeviceOpts& cfg, CfElemGpuIn& in) {
    (void)T_gev;
    double Lam_d[9] = {1,0,0, 0,1,0, 0,0,1}, alphas[3] = {1.0, 1.0, 1.0};
    if (cfg.local_anisotropy) {
        hcgf_detail::compute_pratt_torrieri_lambda(e.Pkin_star, Lam_d, alphas);
    }
    for (int m = 0; m < 9; ++m) in.Lambda[m] = static_cast<float>(Lam_d[m]);
    in.est0 = static_cast<float>(1.0 / std::sqrt(fo_detail::fo_dmax(0.25, (alphas[0]*alphas[0] + alphas[1]*alphas[1] + alphas[2]*alphas[2]) / 3.0)));
}

inline CfElemGpuIn make_elem_gpu_in(const CooperFryeElement& e, std::uint32_t idx, std::int32_t hrg_id,
                                    double v_env, double nB_eos, double yp_s) {
    CfElemGpuIn in{};
    in.elem_idx = idx;
    in.hrg_id = hrg_id;
    in.vx = static_cast<float>(e.vx_e); in.vy = static_cast<float>(e.vy_e);
    in.vz = static_cast<float>(e.vz_e); in.u0 = static_cast<float>(e.u0);
    in.ds0s = static_cast<float>(e.dSigma0_star);
    in.dsv[0] = static_cast<float>(e.dSigma_vec_star[0]);
    in.dsv[1] = static_cast<float>(e.dSigma_vec_star[1]);
    in.dsv[2] = static_cast<float>(e.dSigma_vec_star[2]);
    in.v_env = static_cast<float>(v_env);
    in.nB_eos = static_cast<float>(nB_eos);
    in.Yp = static_cast<float>(yp_s);
    in.dB_hydro = static_cast<float>(e.dB_hydro);
    in.dQ_hydro = static_cast<float>(e.dQ_hydro);
    in.dE_hydro = static_cast<float>(e.dP_hydro[0]);
    return in;
}

inline CfSingleElemDiag evaluate_single_element_exact(const CooperFryeElement& e, std::uint64_t idx,
                                                      const FreezeoutConfig& cfg, const FreezeoutEosParams& eos,
                                                      bool outward_only, double yp_surf_global) {
    CfSingleElemDiag d{};
    const CfDeviceOpts dopts = make_cf_device_opts(cfg);
    const CfEosFp32 feos = make_cf_eos_fp32(eos);
    double v_env = 0.0, nB_eos = 0.02, yp_s = 0.40, eth_u = e.e_th_gev;
    if (!compute_elem_thermo_target(e, dopts, eos, outward_only, yp_surf_global, v_env, nB_eos, yp_s, eth_u)) return d;
    CfHrgState hrg{};
    solve_single_hrg_state(nB_eos, yp_s, eth_u, dopts, hrg);
    CfElemGpuIn in = make_elem_gpu_in(e, static_cast<std::uint32_t>(idx), 0, v_env, nB_eos, yp_s);
    populate_elem_aniso_cpu(e, hrg.T_gev, dopts, in);
    CfElemGpuPrep prep{};
    prepare_cf_elem_fp32(in, &hrg, dopts, feos, outward_only, static_cast<float>(yp_surf_global), prep);
    d.e_th_used_mev = eth_u * 1.0e3;
    d.T_mev = static_cast<double>(hrg.T_gev) * 1.0e3;
    d.beta_p = prep.beta_p;
    d.lam_lo = prep.lam_lo;
    d.lam_hi = prep.lam_hi;
    if (prep.hrg_id < 0) return d;
    float cons12[12] = {};
    emit_prepared_elem_lane_fp32(prep, &hrg, 0, 1, dopts, feos, outward_only, static_cast<float>(yp_surf_global),
                                 nullptr, nullptr, cons12, false);
    d.B_cf  = static_cast<double>(cons12[0]) + static_cast<double>(cons12[6]);
    d.Q_cf  = static_cast<double>(cons12[1]) + static_cast<double>(cons12[7]);
    d.E_cf_gev  = static_cast<double>(cons12[2]) + static_cast<double>(cons12[8]);
    d.Px_cf_gev = static_cast<double>(cons12[3]) + static_cast<double>(cons12[9]);
    d.Py_cf_gev = static_cast<double>(cons12[4]) + static_cast<double>(cons12[10]);
    d.Pz_cf_gev = static_cast<double>(cons12[5]) + static_cast<double>(cons12[11]);
    return d;
}

#if TRANSPORT_HAS_CUDA
__global__ __launch_bounds__(128, 4)
void prepare_cf_elements_fp32_kernel(const CfElemGpuIn* __restrict__ d_in,
                                     const CfHrgState* __restrict__ d_hrg,
                                     CfElemGpuPrep* __restrict__ d_out,
                                     int n_chunk,
                                     CfDeviceOpts cfg, CfEosFp32 eos,
                                     bool outward_only, float yp_surf_global) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_chunk) return;
    prepare_cf_elem_fp32(d_in[tid], d_hrg, cfg, eos, outward_only, yp_surf_global, d_out[tid]);
}

__global__ __launch_bounds__(128, 4)
void emit_cf_elements_1thread_fp32_kernel(const CfElemGpuPrep* __restrict__ d_prep,
                                          const CfHrgState* __restrict__ d_hrg,
                                          int n_chunk,
                                          CfDeviceOpts cfg, CfEosFp32 eos,
                                          bool outward_only, float yp_surf_global,
                                          float* __restrict__ d_grid_lo_rep,
                                          float* __restrict__ d_grid_hi_rep,
                                          int n_rep, std::size_t grid_len,
                                          double* __restrict__ d_cons12) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    float c_lane[12] = {};
    if (tid < n_chunk && d_prep[tid].hrg_id >= 0) {
        const std::size_t rep_off = static_cast<std::size_t>((tid >> 5) & (n_rep - 1)) * grid_len;
        emit_prepared_elem_lane_fp32(d_prep[tid], d_hrg, 0, 1, cfg, eos, outward_only, yp_surf_global,
                                     d_grid_lo_rep + rep_off, d_grid_hi_rep + rep_off, c_lane, true);
    }
    for (int k = 0; k < 12; ++k) {
        double v = static_cast<double>(c_lane[k]);
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFU, v, off);
        if (lane == 0 && v != 0.0) atomicAdd(&d_cons12[k], v);
    }
}
#endif

inline void integrate_surface_to_grid_unbinned(const CooperFryeHypersurface& surf,
                                               const FreezeoutConfig& cfg,
                                               const FreezeoutEosParams& eos,
                                               bool outward_only,
                                               double surf_bqe_out[3],
                                               double cf_cons_out[6],
                                               std::vector<double>& tot_grid_out,
                                               double* mean_T_mev_out = nullptr) {
    constexpr std::size_t GRID_LEN = static_cast<std::size_t>(CF_GRID_NSP * CF_GRID_NY * CF_GRID_NPT * 3);
    tot_grid_out.assign(GRID_LEN, 0.0);
    surf_bqe_out[0] = surf_bqe_out[1] = surf_bqe_out[2] = 0.0;
    for (int k = 0; k < 6; ++k) cf_cons_out[k] = 0.0;
    if (mean_T_mev_out) *mean_T_mev_out = 0.0;

    const auto& els = surf.elements();
    for (const auto& e : els) {
        surf_bqe_out[0] += e.dB_hydro;
        surf_bqe_out[1] += e.dQ_hydro;
        surf_bqe_out[2] += e.dP_hydro[0];
    }
    if (els.empty()) return;
    const double yp_surf = (std::fabs(surf_bqe_out[0]) > 1.0e-9)
        ? fo_detail::fo_dclamp(surf_bqe_out[1] / surf_bqe_out[0], 0.02, 0.98) : 0.40;
    const CfDeviceOpts cfg_dev = make_cf_device_opts(cfg);
    const CfEosFp32 feos = make_cf_eos_fp32(eos);

    // 1. Direct O(1) bounded 3D LUT indexing (48 log-nB x 40 Yp x 96 sqrt-e_th = 184,320 slots, zero hash loops!)
    constexpr int N_NB = 48, N_YP = 40, N_ET = 96;
    constexpr double NB_LO = 0.002, LOG_NB_SPAN = 5.41610040220442;  // ln(0.45 / 0.002)
    constexpr double YP_LO = 0.03,  YP_HI = 0.97;
    constexpr double ET_LO = -0.0070, SQRT_ET_SPAN = 0.5974947698515862; // sqrt(0.357)
    std::vector<std::int32_t> lut_id(static_cast<std::size_t>(N_NB * N_YP * N_ET), -1);
    struct UniqKey { double nb, yp, et; };
    std::vector<UniqKey> uniq_inputs;
    uniq_inputs.reserve(16384);
    std::vector<CfElemGpuIn> all_in(els.size());

    for (std::size_t idx = 0; idx < els.size(); ++idx) {
        double v_env = 0.0, nb = 0.02, yp = 0.40, et = 0.0;
        if (!compute_elem_thermo_target(els[idx], cfg_dev, eos, outward_only, yp_surf, v_env, nb, yp, et)) {
            all_in[idx].elem_idx = static_cast<std::uint32_t>(idx);
            all_in[idx].hrg_id = -1;
            continue;
        }
        const double f_nb = fo_detail::fo_dclamp(std::log(nb / NB_LO) / LOG_NB_SPAN, 0.0, 1.0);
        const double f_yp = fo_detail::fo_dclamp((yp - YP_LO) / (YP_HI - YP_LO), 0.0, 1.0);
        const double f_et = fo_detail::fo_dclamp(std::sqrt(fo_detail::fo_dmax(0.0, et - ET_LO)) / SQRT_ET_SPAN, 0.0, 1.0);
        const int i_nb = std::clamp(static_cast<int>(std::llround(f_nb * (N_NB - 1))), 0, N_NB - 1);
        const int i_yp = std::clamp(static_cast<int>(std::llround(f_yp * (N_YP - 1))), 0, N_YP - 1);
        const int i_et = std::clamp(static_cast<int>(std::llround(f_et * (N_ET - 1))), 0, N_ET - 1);
        const std::size_t flat = static_cast<std::size_t>((i_nb * N_YP + i_yp) * N_ET + i_et);
        std::int32_t hid = lut_id[flat];
        if (hid < 0) {
            hid = static_cast<std::int32_t>(uniq_inputs.size());
            lut_id[flat] = hid;
            const double nb_g = NB_LO * std::exp((static_cast<double>(i_nb) / (N_NB - 1)) * LOG_NB_SPAN);
            const double yp_g = YP_LO + (static_cast<double>(i_yp) / (N_YP - 1)) * (YP_HI - YP_LO);
            const double s_et = (static_cast<double>(i_et) / (N_ET - 1)) * SQRT_ET_SPAN;
            const double et_g = ET_LO + s_et * s_et;
            uniq_inputs.push_back({nb_g, yp_g, et_g});
        }
        all_in[idx] = make_elem_gpu_in(els[idx], static_cast<std::uint32_t>(idx), hid, v_env, nb, yp);
    }
    std::vector<std::int32_t>().swap(lut_id);
    if (uniq_inputs.empty()) return;

    // 2. Parallel 16-thread CPU inversion of unique occupied HRG grid points (~5,000-12,000 points -> < 0.1 s!)
    const std::size_t n_u = uniq_inputs.size();
    std::vector<CfHrgState> h_hrg(n_u);
    const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    const std::size_t nw = (n_u >= 64 && hw > 1) ? std::min<std::size_t>(hw, n_u / 16) : 1;
    auto solve_range = [&](std::size_t i0, std::size_t i1) {
        for (std::size_t u = i0; u < i1; ++u) {
            solve_single_hrg_state(uniq_inputs[u].nb, uniq_inputs[u].yp, uniq_inputs[u].et, cfg_dev, h_hrg[u]);
        }
    };
    if (nw > 1) {
        std::vector<std::thread> pool;
        for (std::size_t w = 0; w < nw; ++w) pool.emplace_back(solve_range, (w * n_u) / nw, ((w + 1) * n_u) / nw);
        for (auto& th : pool) th.join();
    } else {
        solve_range(0, n_u);
    }
    std::vector<UniqKey>().swap(uniq_inputs);

    // 2b. Parallel 16-thread CPU Pratt-Torrieri 3x3 anisotropy matrix (~15 ms, keeps GPU kernels 100% pure FP32!)
    const std::size_t n_el = all_in.size();
    const std::size_t nw_el = (n_el >= 1024 && hw > 1) ? hw : 1;
    auto aniso_range = [&](std::size_t i0, std::size_t i1) {
        for (std::size_t idx = i0; idx < i1; ++idx) {
            if (all_in[idx].hrg_id >= 0) {
                populate_elem_aniso_cpu(els[idx], h_hrg[all_in[idx].hrg_id].T_gev, cfg_dev, all_in[idx]);
            }
        }
    };
    if (nw_el > 1) {
        std::vector<std::thread> pool;
        for (std::size_t w = 0; w < nw_el; ++w) pool.emplace_back(aniso_range, (w * n_el) / nw_el, ((w + 1) * n_el) / nw_el);
        for (auto& th : pool) th.join();
    } else {
        aniso_range(0, n_el);
    }

    std::vector<double> h_grid_lo(GRID_LEN, 0.0), h_grid_hi(GRID_LEN, 0.0);
    double h_cons12[12] = {};

#if TRANSPORT_HAS_CUDA
    constexpr int NREP = 16;  // 16-way replicated FP32 sub-grids eliminate global atomic contention (< 28 MB VRAM)
    constexpr std::size_t REP_LEN = static_cast<std::size_t>(NREP) * GRID_LEN;
    constexpr std::size_t CHUNK = 262144;
    const std::size_t n_alloc = std::min<std::size_t>(CHUNK, all_in.size());
    CfHrgState* d_hrg = nullptr;
    CfElemGpuIn* d_in = nullptr;
    CfElemGpuPrep* d_prep = nullptr;
    float *d_glo = nullptr, *d_ghi = nullptr;
    double* d_c12 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hrg,  n_u * sizeof(CfHrgState)));
    CUDA_CHECK(cudaMalloc(&d_in,   n_alloc * sizeof(CfElemGpuIn)));
    CUDA_CHECK(cudaMalloc(&d_prep, n_alloc * sizeof(CfElemGpuPrep)));
    CUDA_CHECK(cudaMalloc(&d_glo,  REP_LEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ghi,  REP_LEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c12,  12 * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_hrg, h_hrg.data(), n_u * sizeof(CfHrgState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_glo, 0, REP_LEN * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ghi, 0, REP_LEN * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_c12, 0, 12 * sizeof(double)));

    double sum_wT_mev = 0.0, sum_wB = 0.0;
    std::vector<CfElemGpuPrep> h_prep_chunk;
    if (mean_T_mev_out) h_prep_chunk.resize(n_alloc);
    const float yp_f = static_cast<float>(yp_surf);
    for (std::size_t p = 0; p < all_in.size(); p += CHUNK) {
        const int nc = static_cast<int>(std::min<std::size_t>(all_in.size() - p, CHUNK));
        CUDA_CHECK(cudaMemcpy(d_in, all_in.data() + p, static_cast<std::size_t>(nc) * sizeof(CfElemGpuIn), cudaMemcpyHostToDevice));
        prepare_cf_elements_fp32_kernel<<<(nc + 127) / 128, 128>>>(d_in, d_hrg, d_prep, nc, cfg_dev, feos, outward_only, yp_f);
        CUDA_CHECK(cudaGetLastError());
        if (mean_T_mev_out) {
            CUDA_CHECK(cudaMemcpy(h_prep_chunk.data(), d_prep, static_cast<std::size_t>(nc) * sizeof(CfElemGpuPrep), cudaMemcpyDeviceToHost));
            for (int j = 0; j < nc; ++j) {
                const auto& pr = h_prep_chunk[j];
                if (pr.hrg_id < 0) continue;
                const double wb = std::fabs(static_cast<double>(all_in[p + j].dB_hydro));
                const double t_eff_mev = 1.0e3 * static_cast<double>(h_hrg[pr.hrg_id].T_gev) *
                                         static_cast<double>(pr.beta_p * pr.beta_p);
                sum_wT_mev += wb * t_eff_mev;
                sum_wB += wb;
            }
        }
        emit_cf_elements_1thread_fp32_kernel<<<(nc + 127) / 128, 128>>>(
            d_prep, d_hrg, nc, cfg_dev, feos, outward_only, yp_f, d_glo, d_ghi, NREP, GRID_LEN, d_c12);
        CUDA_CHECK(cudaGetLastError());
    }
    if (mean_T_mev_out && sum_wB > 1.0e-12) *mean_T_mev_out = sum_wT_mev / sum_wB;
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_rep_lo(REP_LEN), h_rep_hi(REP_LEN);
    CUDA_CHECK(cudaMemcpy(h_rep_lo.data(), d_glo, REP_LEN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rep_hi.data(), d_ghi, REP_LEN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_cons12,        d_c12, 12 * sizeof(double),     cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_hrg));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_prep));
    CUDA_CHECK(cudaFree(d_glo));
    CUDA_CHECK(cudaFree(d_ghi));
    CUDA_CHECK(cudaFree(d_c12));
    for (int r = 0; r < NREP; ++r) {
        const float* rlo = h_rep_lo.data() + static_cast<std::size_t>(r) * GRID_LEN;
        const float* rhi = h_rep_hi.data() + static_cast<std::size_t>(r) * GRID_LEN;
        for (std::size_t m = 0; m < GRID_LEN; ++m) {
            h_grid_lo[m] += static_cast<double>(rlo[m]);
            h_grid_hi[m] += static_cast<double>(rhi[m]);
        }
    }
#else
    std::vector<float> f_glo(GRID_LEN, 0.0f), f_ghi(GRID_LEN, 0.0f);
    const float yp_f = static_cast<float>(yp_surf);
    for (std::size_t idx = 0; idx < all_in.size(); ++idx) {
        if (all_in[idx].hrg_id < 0) continue;
        CfElemGpuPrep prep{};
        prepare_cf_elem_fp32(all_in[idx], h_hrg.data(), cfg_dev, feos, outward_only, yp_f, prep);
        if (prep.hrg_id < 0) continue;
        float cl[12];
        emit_prepared_elem_lane_fp32(prep, h_hrg.data(), 0, 1, cfg_dev, feos, outward_only, yp_f,
                                     f_glo.data(), f_ghi.data(), cl, false);
        for (int k = 0; k < 12; ++k) h_cons12[k] += static_cast<double>(cl[k]);
    }
    for (std::size_t m = 0; m < GRID_LEN; ++m) {
        h_grid_lo[m] = static_cast<double>(f_glo[m]);
        h_grid_hi[m] = static_cast<double>(f_ghi[m]);
    }
#endif

    double g_lo = 1.0, g_hi = 1.0;
    const double det = h_cons12[6] * h_cons12[1] - h_cons12[0] * h_cons12[7];
    if (std::fabs(det) > 1.0e-12 && surf_bqe_out[0] > 1.0e-9 && surf_bqe_out[1] > 1.0e-9) {
        const double lh = (surf_bqe_out[0] * h_cons12[1] - h_cons12[0] * surf_bqe_out[1]) / det;
        const double ll = (h_cons12[6] * surf_bqe_out[1] - surf_bqe_out[0] * h_cons12[7]) / det;
        if (lh > 0.20 && lh < 5.0 && ll > 0.20 && ll < 5.0) { g_hi = lh; g_lo = ll; }
    } else if (h_cons12[6] + h_cons12[0] > 1.0e-12 && surf_bqe_out[0] > 1.0e-9) {
        g_hi = g_lo = surf_bqe_out[0] / (h_cons12[6] + h_cons12[0]);
    }
    for (int k = 0; k < 6; ++k) cf_cons_out[k] = g_lo * h_cons12[k] + g_hi * h_cons12[6 + k];
    for (std::size_t m = 0; m < GRID_LEN; ++m) tot_grid_out[m] = g_lo * h_grid_lo[m] + g_hi * h_grid_hi[m];
}

}  // namespace cf_gpu
}  // namespace transport
