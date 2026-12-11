#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/cross_sections.cuh"
#include "physics/inelastic_channels.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/cooper_frye_hypersurface.cuh"
#include "sim/grid.cuh"
#include "sim/hcgf_io.cuh"
#include "sim/observables.cuh"
#include "sim/particles.cuh"
#include "sim/stepper.cuh"

namespace transport {

struct QmdConfig {
    int n_events = 100;
    int slot_stride = 640;          // Max live particles per QMD event
    double width_L_fm2 = 0.7225;    // QMD wavepacket spatial variance L = sigma_r^2 [fm^2] (sigma_r = 0.85 fm)
    double coll_L_fm2 = 0.45;       // Localized CM-frame binary-collision overlap variance L_c [fm^2]
    double min_init_dist_fm = 1.45; // Minimum initial intra-nuclear nucleon separation [fm]
    double dt_fm = 0.25;
    int collision_substeps = 2;
    bool pauli_blocking = true;
    bool antisymmetrized = false;   // Spin-resolved Slater-determinant Gram blocking + CoMD det(B)-ascending exchange
    double comd_f_max = 0.85;       // Slater exchange-hole ceiling (~1 - 2^-3) for sum_{k!=i} |<phi_k|phi_i>|^2
    bool in_medium_energy_conservation = true;
    bool in_medium_cross_sections = true;
    int cg_smooth_passes = 0;       // Eulerian coarse-graining passes (0 = CIC only, preserves flow gradients)
    std::uint64_t seed = 20261124ULL;
};

struct QmdEosParams {
    bool enabled = false;
    bool coulomb_enabled = false;
    bool lorentz_wavepackets = false;      // RQMD/Maruyama Lorentz-contracted pair-CM Gaussians + canonical d(rho_LC)/dp_i
    bool pauli_potential_enabled = false;  // Antisymmetrized PQMD/Dorso-Randrup 6D Gaussian exchange potential V_Pauli
    EOSPreset preset = EOSPreset::None;
    double rho0_fm3 = 0.16;
    double A_sk_gev = 0.0;
    double B_sk_gev = 0.0;
    double sigma_exp = 1.26;
    double S_pot_gev = 0.0185;
    double C_md_gev = 0.0;
    double Lambda_md_gev = 0.550;
    double K0_mev = 215.0;
    double V_pauli_gev = 0.085;            // Repulsive antisymmetrized Pauli exchange strength [GeV]
    double q0_pauli_fm = 1.644;            // Spatial exchange scale q_0 [fm] (q_0 * p_0 = hbar*c)
    double p0_pauli_gev = 0.120;           // Momentum exchange scale p_0 [GeV/c]
    HD_INLINE bool is_active() const { return enabled || coulomb_enabled || pauli_potential_enabled; }
    HD_INLINE bool has_p_dep_velocity() const {
        return (enabled && std::fabs(C_md_gev) > 1.0e-12) ||
               (lorentz_wavepackets && is_active()) ||
               pauli_potential_enabled;
    }
};

inline double qmd_cold_pair_md_factor(double u, double rho0_fm3, double Lambda_gev) {
    if (u <= 1.0e-12) return 1.0;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    const double two_pF_lam = (2.0 * pF) / Lambda_gev;
    constexpr int N_Q = 48;
    const double ds = 1.0 / N_Q;
    double acc = 0.0;
    for (int k = 0; k < N_Q; ++k) {
        const double s = (k + 0.5) * ds;
        const double w_overlap = 24.0 * s * s * (1.0 - 1.5 * s + 0.5 * s * s * s);
        const double q_lam = two_pF_lam * s;
        acc += (w_overlap / (1.0 + q_lam * q_lam)) * ds;
    }
    return acc;
}

inline double qmd_cold_kin_plus_md_gev(double u, double rho0_fm3, double C_md_gev, double Lambda_gev) {
    if (u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    constexpr int N_Q = 32;
    const double dp = pF / N_Q;
    double kin = 0.0;
    for (int k = 0; k < N_Q; ++k) {
        const double p = (k + 0.5) * dp;
        kin += p * p * (std::sqrt(mN * mN + p * p) - mN) * dp;
    }
    return 3.0 * kin / (pF * pF * pF) + 0.5 * C_md_gev * u * qmd_cold_pair_md_factor(u, rho0_fm3, Lambda_gev);
}

inline QmdEosParams make_qmd_eos_params(EOSPreset preset, bool coulomb_enabled = false) {
    QmdEosParams p{};
    p.preset = preset;
    p.coulomb_enabled = coulomb_enabled;
    if (preset == EOSPreset::None) return p;

    p.enabled = true;
    p.rho0_fm3 = 0.16;
    p.S_pot_gev = 0.0185;
    p.Lambda_md_gev = 0.550;

    if (preset == EOSPreset::SkyrmeSoft)       { p.C_md_gev = 0.0;    p.K0_mev = 200.0; }
    else if (preset == EOSPreset::SkyrmeStiff) { p.C_md_gev = 0.0;    p.K0_mev = 380.0; }
    else if (preset == EOSPreset::MDSoft)      { p.C_md_gev = -0.150; p.K0_mev = 215.0; }
    else                                       { p.C_md_gev = -0.150; p.K0_mev = 380.0; }

    constexpr double E_BIND_GEV = -0.0160, h = 1.0e-4;
    const double e0 = qmd_cold_kin_plus_md_gev(1.0,     p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev);
    const double ep = qmd_cold_kin_plus_md_gev(1.0 + h, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev);
    const double em = qmd_cold_kin_plus_md_gev(1.0 - h, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev);
    const double de = (ep - em) / (2.0 * h);
    const double d2e = (ep - 2.0 * e0 + em) / (h * h);
    const double denom = e0 - E_BIND_GEV - de;

    p.sigma_exp = (p.K0_mev * 1.0e-3 / 9.0 - d2e) / denom;
    p.B_sk_gev = ((p.sigma_exp + 1.0) / (p.sigma_exp - 1.0)) * denom;
    p.A_sk_gev = -2.0 * (de + (p.sigma_exp / (p.sigma_exp + 1.0)) * p.B_sk_gev);
    return p;
}

inline double qmd_cold_eos_energy_per_nucleon_gev(double u, const QmdEosParams& p) {
    if (u <= 1.0e-12) return 0.0;
    return qmd_cold_kin_plus_md_gev(u, p.rho0_fm3, p.C_md_gev, p.Lambda_md_gev) +
           0.5 * p.A_sk_gev * u + (p.B_sk_gev / (p.sigma_exp + 1.0)) * std::pow(u, p.sigma_exp);
}

struct QmdEnsembleView {
    int n_events = 0;
    int stride = 0;
    int* event_cnt = nullptr;
    int* active = nullptr;
    Real* x = nullptr;
    Real* y = nullptr;
    Real* z = nullptr;
    Real* E = nullptr;
    Real* px = nullptr;
    Real* py = nullptr;
    Real* pz = nullptr;
    Real* mass = nullptr;
    int* species = nullptr;
    int* collided = nullptr;
    std::uint8_t* ever_dense = nullptr;
    Real* vx = nullptr;
    Real* vy = nullptr;
    Real* vz = nullptr;
    Real* fx = nullptr;
    Real* fy = nullptr;
    Real* fz = nullptr;
    Real* v_nuc = nullptr;
    Real* v_coul = nullptr;
    Real* rho_tilde = nullptr;
    std::int8_t* spin = nullptr;
};

namespace qmd_detail {

constexpr int QMD_SHMEM_MAX = 1376;
constexpr int QMD_CLOSE_MAX = 2 * QMD_SHMEM_MAX;
constexpr int QMD_HIT_MAX = 64;

// Compact shared-memory packing of species (0..57 in bits 0..7) + fermion spin projection (bit 8: 0=down, 1=up)
HD_INLINE constexpr std::int16_t pack_ssp(int sp_id, int spin_sgn) {
    return (sp_id < 0) ? std::int16_t(-1)
                       : static_cast<std::int16_t>((sp_id & 0xFF) | (((spin_sgn >= 0) ? 1 : 0) << 8));
}
HD_INLINE constexpr int unpack_sp(std::int16_t s) {
    return (s < 0) ? -1 : (static_cast<int>(s) & 0xFF);
}
HD_INLINE constexpr int unpack_spin_sgn(std::int16_t s) {
    return ((static_cast<int>(s) >> 8) & 1) ? +1 : -1;
}

template <typename T>
struct LorentzPairGeom {
    T r2_eff = T(0), gam = T(1), gam2 = T(1), b_dot_r = T(0), inv_esum = T(0);
    T bx = T(0), by = T(0), bz = T(0);
    T deff_x = T(0), deff_y = T(0), deff_z = T(0);
};

template <typename T>
HD_INLINE LorentzPairGeom<T> eval_lorentz_pair_geom(T dx, T dy, T dz,
                                                    T Ei, T pxi, T pyi, T pzi,
                                                    T Ej, T pxj, T pyj, T pzj,
                                                    bool lorentz_on) {
    LorentzPairGeom<T> g{};
    const T r2_lab = dx * dx + dy * dy + dz * dz;
    g.r2_eff = r2_lab;
    g.deff_x = dx; g.deff_y = dy; g.deff_z = dz;
    if (!lorentz_on) return g;
    const T esum = Ei + Ej;
    if (esum <= T(1.0e-9)) return g;
    g.inv_esum = T(1) / esum;
    g.bx = (pxi + pxj) * g.inv_esum;
    g.by = (pyi + pyj) * g.inv_esum;
    g.bz = (pzi + pzj) * g.inv_esum;
    const T b2 = g.bx * g.bx + g.by * g.by + g.bz * g.bz;
    const T one_m_b2 = (b2 < T(0.995)) ? (T(1) - b2) : T(0.005);
    g.gam2 = T(1) / one_m_b2;
    g.gam = std::sqrt(g.gam2);
    g.b_dot_r = g.bx * dx + g.by * dy + g.bz * dz;
    const T g2_br = g.gam2 * g.b_dot_r;
    g.r2_eff = r2_lab + g2_br * g.b_dot_r;
    g.deff_x = dx + g2_br * g.bx;
    g.deff_y = dy + g2_br * g.by;
    g.deff_z = dz + g2_br * g.bz;
    return g;
}

// Exact canonical momentum-derivative velocity contribution from Lorentz-contracted wavepackets:
//   accumulates coeff_ln_rho * d(ln rho_LC)/dp_i + coeff_r2 * d(r2_cm)/dp_i into (vxi, vyi, vzi)
template <typename T>
HD_INLINE void accum_lorentz_canonical_vel(const LorentzPairGeom<T>& g, T v0x, T v0y, T v0z,
                                           T inv_2L, T coeff_ln_rho, T coeff_r2,
                                           T& vxi, T& vyi, T& vzi) {
    if (g.inv_esum <= T(0)) return;
    const T c_deff = (coeff_r2 * T(2) - coeff_ln_rho * inv_2L) * g.gam2 * g.b_dot_r;
    const T c_beta = coeff_ln_rho * g.gam2;
    const T Gx = c_beta * g.bx + c_deff * g.deff_x;
    const T Gy = c_beta * g.by + c_deff * g.deff_y;
    const T Gz = c_beta * g.bz + c_deff * g.deff_z;
    const T bG = g.bx * Gx + g.by * Gy + g.bz * Gz;
    vxi += g.inv_esum * (Gx - bG * v0x);
    vyi += g.inv_esum * (Gy - bG * v0y);
    vzi += g.inv_esum * (Gz - bG * v0z);
}

HD_INLINE Real min_image_delta(Real d, Real L, BoundaryMode bmode) {
    if (bmode != BoundaryMode::PeriodicBox) return d;
    const Real half = Real(0.5) * L;
    if (d >  half) d -= L;
    if (d < -half) d += L;
    return d;
}

HD_INLINE Real baryon_t3_iso(int sp_id) {
    Real wp = Real(0), wn = Real(0);
    get_effective_pn_weights(sp_id, wp, wn);
    return wn - wp;
}

HD_INLINE Real eval_gprime_skyrme(Real rho_t, const QmdEosParams& eos) {
    if (!eos.enabled) return Real(0);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real u = (rho_t > Real(1.0e-10)) ? (rho_t * inv_rho0) : Real(1.0e-10);
    const Real sig = static_cast<Real>(eos.sigma_exp);
    return inv_rho0 * (Real(0.5) * static_cast<Real>(eos.A_sk_gev) +
                       static_cast<Real>(eos.B_sk_gev) * (sig / (sig + Real(1))) * std::pow(u, sig - Real(1)));
}

// Lorentz-invariant pair-CM Gaussian overlap density (normalized to int d^3r rho_coll == 1 in any frame)
HD_INLINE Real eval_qmd_pair_cm_overlap(Real dx, Real dy, Real dz,
                                        const FourVector& p1, const FourVector& p2,
                                        Real inv_4Lc, Real norm_Lc) {
    const Real r2_lab = dx * dx + dy * dy + dz * dz;
    const Real esum = p1.t + p2.t;
    if (esum <= Real(1.0e-9)) return norm_Lc * std::exp(-r2_lab * inv_4Lc);
    const Real inv_e = Real(1) / esum;
    const Real bx = (p1.x + p2.x) * inv_e, by = (p1.y + p2.y) * inv_e, bz = (p1.z + p2.z) * inv_e;
    const Real b2 = bx * bx + by * by + bz * bz;
    const Real one_m_b2 = (b2 < Real(0.9990)) ? (Real(1) - b2) : Real(0.0010);
    const Real gam12 = Real(1) / std::sqrt(one_m_b2);
    const Real b_dot_r = bx * dx + by * dy + bz * dz;
    const Real r2_cm = r2_lab + (gam12 * gam12) * (b_dot_r * b_dot_r);
    if (r2_cm * inv_4Lc > Real(16)) return Real(0);
    return gam12 * norm_Lc * std::exp(-r2_cm * inv_4Lc);
}

// Gaussian wavepacket pair Coulomb potential & force coefficient
template <typename T>
HD_INLINE T qmd_coulomb_pot(T qij, T r2, T kappa) {
    constexpr T two_inv_sqrt_pi = T(1.1283791670955125739);
    if (r2 > T(1.0e-6)) {
        const T r = std::sqrt(r2);
        return qij * std::erf(kappa * r) / r;
    }
    return qij * (two_inv_sqrt_pi * kappa);
}

HD_INLINE void qmd_coulomb_pot_and_force(Real qij, Real r2, Real kappa, Real& out_vcoul_half, Real& out_fc) {
    constexpr Real two_inv_sqrt_pi = static_cast<Real>(1.1283791670955125739);
    if (r2 > Real(1.0e-6)) {
        const Real r = std::sqrt(r2), s = kappa * r, erfs = std::erf(s);
        out_vcoul_half = Real(0.5) * qij * erfs / r;
        out_fc = qij * (erfs - two_inv_sqrt_pi * s * std::exp(-s * s)) / (r2 * r);
    } else {
        out_vcoul_half = Real(0.5) * qij * (two_inv_sqrt_pi * kappa);
        out_fc = qij * (Real(2.0 / 3.0) * two_inv_sqrt_pi * kappa * kappa * kappa);
    }
}

HD_FUNC Real qmd_single_formation_majorant_fm2(int id1, int id2, const FourVector& p1, const FourVector& p2,
                                               Real sqrt_s, const ReactionKernelFlags& rxn_cfg,
                                               const SpectralNormTable& norms, bool use_med_xs, int& out_res) {
    out_res = -1;
    if (!rxn_cfg.enable_resonance_2to1_and_decays) return Real(0);
    const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
    if (sp1.is_excited || sp2.is_excited) return Real(0);
    const int B_tot = sp1.baryon_num + sp2.baryon_num, Z_tot = sp1.charge + sp2.charge;
    if (B_tot == 1 && Z_tot >= -1 && Z_tot <= 2) {
        out_res = DELTA_MINUS + (Z_tot + 1);
    } else if (rxn_cfg.enable_nuclear_clusters && B_tot == 2 && Z_tot >= 0 && Z_tot <= 2) {
        out_res = D_STAR_NN + Z_tot;
    } else {
        return Real(0);
    }
    return use_med_xs ? formation_in_medium_majorant_fm2(id1, id2, p1, p2, sqrt_s, out_res, norms)
                      : formation_vmoller_sigma_fm2(id1, id2, p1, p2, sqrt_s, out_res, norms);
}

// Exact 6D Gaussian Wigner / Slater-projector occupancy f_a in [0, 1] inside event e (host/device fallback)
HD_INLINE Real eval_wigner_pauli_host_or_dev(const QmdEnsembleView& v, int base, int n_e,
                                             int excl1, int excl2, int sp_id,
                                             Real rx, Real ry, Real rz, Real px, Real py, Real pz,
                                             Real width_L, const GridConfig& gcfg,
                                             int spin_sgn = +1, bool lorentz_on = false, bool antisym_on = false) {
    if (sp_id != PROTON && sp_id != NEUTRON) return Real(0);
    const Real pauli_L = (width_L > Real(2.15)) ? width_L : Real(2.15);
    const Real inv_2L = Real(1) / (Real(2) * pauli_L);
    const Real inv_hbar = Real(1) / static_cast<Real>(phys::HBARC);
    const Real two_L_hbar2 = (Real(2) * pauli_L) * inv_hbar * inv_hbar;
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const Real mN = static_cast<Real>(get_species_info(sp_id).pole_mass_gev);
    const Real E0 = std::sqrt(mN * mN + px * px + py * py + pz * pz);

    constexpr int K_MAX = 12;
    int top_k[K_MAX] = {};
    Real top_ov2[K_MAX] = {};
    int n_top = 0;

    Real f_sum = Real(0), tot_ov2 = Real(0);
    for (int k = 0; k < n_e; ++k) {
        if (k == excl1 || k == excl2) continue;
        const int idx = base + k;
        if (!v.active[idx] || v.species[idx] != sp_id) continue;
        if (antisym_on && v.spin != nullptr && ((v.spin[idx] >= 0 ? +1 : -1) != (spin_sgn >= 0 ? +1 : -1))) continue;
        const Real dx = min_image_delta(rx - v.x[idx], lx, gcfg.boundary);
        const Real dy = min_image_delta(ry - v.y[idx], ly, gcfg.boundary);
        const Real dz = min_image_delta(rz - v.z[idx], lz, gcfg.boundary);
        Real r2 = dx * dx + dy * dy + dz * dz;
        const Real dpx = px - v.px[idx], dpy = py - v.py[idx], dpz = pz - v.pz[idx];
        Real p2 = dpx * dpx + dpy * dpy + dpz * dpz;
        if (lorentz_on) {
            const Real Ek = std::sqrt(mN * mN + v.px[idx] * v.px[idx] + v.py[idx] * v.py[idx] + v.pz[idx] * v.pz[idx]);
            const Real inv_es = Real(1) / (E0 + Ek);
            const Real bx = (px + v.px[idx]) * inv_es, by = (py + v.py[idx]) * inv_es, bz = (pz + v.pz[idx]) * inv_es;
            const Real b2 = bx * bx + by * by + bz * bz;
            const Real gam2 = Real(1) / ((b2 < Real(0.995)) ? (Real(1) - b2) : Real(0.005));
            const Real br = bx * dx + by * dy + bz * dz;
            r2 += gam2 * br * br;
            const Real dE = E0 - Ek;
            const Real p4 = p2 - dE * dE;
            if (p4 > Real(0)) p2 = p4;
        }
        if (r2 * inv_2L > Real(12)) continue;
        const Real arg = r2 * inv_2L + p2 * two_L_hbar2;
        if (arg < Real(16)) {
            if (!antisym_on) {
                f_sum += Real(4) * std::exp(-arg);
            } else {
                const Real ov2 = std::exp(Real(-0.5) * arg);
                tot_ov2 += ov2;
                int pos = n_top;
                if (n_top < K_MAX) ++n_top;
                else if (ov2 > top_ov2[K_MAX - 1]) pos = K_MAX - 1;
                else pos = -1;
                if (pos >= 0) {
                    while (pos > 0 && ov2 > top_ov2[pos - 1]) {
                        top_ov2[pos] = top_ov2[pos - 1];
                        top_k[pos] = top_k[pos - 1];
                        --pos;
                    }
                    top_ov2[pos] = ov2;
                    top_k[pos] = k;
                }
            }
        }
    }
    if (!antisym_on) return (f_sum < Real(1)) ? f_sum : Real(1);
    if (n_top == 0) return Real(0);

    Real rk_x[K_MAX], rk_y[K_MAX], rk_z[K_MAX], br[K_MAX], bi[K_MAX];
    const Real inv_8L = Real(1) / (Real(8) * pauli_L);
    const Real half_L_hbar2 = Real(0.5) * pauli_L * inv_hbar * inv_hbar;
    Real core_ov2_sum = Real(0);
    for (int m = 0; m < n_top; ++m) {
        const int idxm = base + top_k[m];
        const Real dx = min_image_delta(v.x[idxm] - rx, lx, gcfg.boundary);
        const Real dy = min_image_delta(v.y[idxm] - ry, ly, gcfg.boundary);
        const Real dz = min_image_delta(v.z[idxm] - rz, lz, gcfg.boundary);
        rk_x[m] = dx; rk_y[m] = dy; rk_z[m] = dz;
        core_ov2_sum += top_ov2[m];
        const Real amp = std::sqrt(top_ov2[m]);
        const Real ph = Real(0.5) * inv_hbar * ((v.px[idxm] + px) * dx + (v.py[idxm] + py) * dy + (v.pz[idxm] + pz) * dz);
        br[m] = amp * std::cos(ph);
        bi[m] = amp * std::sin(ph);
    }
    Real Lr[K_MAX][K_MAX] = {}, Li[K_MAX][K_MAX] = {}, yr[K_MAX] = {}, yi[K_MAX] = {};
    Real f_core = Real(0);
    for (int m = 0; m < n_top; ++m) {
        const int idxm = base + top_k[m];
        for (int j = 0; j < m; ++j) {
            const int idxj = base + top_k[j];
            const Real drx = rk_x[m] - rk_x[j], dry = rk_y[m] - rk_y[j], drz = rk_z[m] - rk_z[j];
            const Real dpx = v.px[idxm] - v.px[idxj], dpy = v.py[idxm] - v.py[idxj], dpz = v.pz[idxm] - v.pz[idxj];
            Real r2_mj = drx * drx + dry * dry + drz * drz;
            Real p2_mj = dpx * dpx + dpy * dpy + dpz * dpz;
            if (lorentz_on) {
                const Real Em = std::sqrt(mN * mN + v.px[idxm] * v.px[idxm] + v.py[idxm] * v.py[idxm] + v.pz[idxm] * v.pz[idxm]);
                const Real Ej = std::sqrt(mN * mN + v.px[idxj] * v.px[idxj] + v.py[idxj] * v.py[idxj] + v.pz[idxj] * v.pz[idxj]);
                const Real inv_es = Real(1) / (Em + Ej);
                const Real bx = (v.px[idxm] + v.px[idxj]) * inv_es, by = (v.py[idxm] + v.py[idxj]) * inv_es, bz = (v.pz[idxm] + v.pz[idxj]) * inv_es;
                const Real b2 = bx * bx + by * by + bz * bz;
                const Real gam2 = Real(1) / ((b2 < Real(0.995)) ? (Real(1) - b2) : Real(0.005));
                const Real br_d = bx * drx + by * dry + bz * drz;
                r2_mj += gam2 * br_d * br_d;
                const Real dE = Em - Ej;
                const Real p4 = p2_mj - dE * dE;
                if (p4 > Real(0)) p2_mj = p4;
            }
            const Real amp = std::exp(-r2_mj * inv_8L - p2_mj * half_L_hbar2);
            const Real ph = Real(0.5) * inv_hbar * ((v.px[idxm] + v.px[idxj]) * drx + (v.py[idxm] + v.py[idxj]) * dry + (v.pz[idxm] + v.pz[idxj]) * drz);
            Real sr = amp * std::cos(ph), si = amp * std::sin(ph);
            for (int p = 0; p < j; ++p) {
                sr -= (Lr[m][p] * Lr[j][p] + Li[m][p] * Li[j][p]);
                si -= (Li[m][p] * Lr[j][p] - Lr[m][p] * Li[j][p]);
            }
            Lr[m][j] = sr / Lr[j][j];
            Li[m][j] = si / Lr[j][j];
        }
        Real diag = Real(1.0005);
        for (int p = 0; p < m; ++p) diag -= (Lr[m][p] * Lr[m][p] + Li[m][p] * Li[m][p]);
        Lr[m][m] = std::sqrt((diag > Real(1.0e-5)) ? diag : Real(1.0e-5));
        Real sr = br[m], si = bi[m];
        for (int p = 0; p < m; ++p) {
            sr -= (Lr[m][p] * yr[p] - Li[m][p] * yi[p]);
            si -= (Lr[m][p] * yi[p] + Li[m][p] * yr[p]);
        }
        yr[m] = sr / Lr[m][m];
        yi[m] = si / Lr[m][m];
        f_core += yr[m] * yr[m] + yi[m] * yi[m];
    }
    const Real tail_ov2 = (tot_ov2 > core_ov2_sum) ? (tot_ov2 - core_ov2_sum) : Real(0);
    const Real f_tot = f_core + tail_ov2;
    return (f_tot < Real(1)) ? f_tot : Real(1);
}

// Evaluate MDI + symmetry + Coulomb pair-plus-environment potential for candidate (sp_a, r_a, p_a) and (sp_b, r_b, p_b)
HD_INLINE Real eval_pair_env_potential_gev(const QmdEnsembleView& v, int base, int n_e,
                                           int excl1, int excl2,
                                           int sp_a, Real xa, Real ya, Real za, Real pxa, Real pya, Real pza,
                                           int sp_b, Real xb, Real yb, Real zb, Real pxb, Real pyb, Real pzb,
                                           Real width_L, const QmdEosParams& eos, const GridConfig& gcfg) {
    if (!eos.is_active()) return Real(0);
    const SpeciesInfo ia = get_species_info(sp_a), ib = get_species_info(sp_b);
    const Real Ba = static_cast<Real>(ia.baryon_num), Bb = static_cast<Real>(ib.baryon_num);
    const Real Za = static_cast<Real>(ia.charge), Zb = static_cast<Real>(ib.charge);
    const Real t3a = baryon_t3_iso(sp_a), t3b = baryon_t3_iso(sp_b);

    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real kappa = std::sqrt(inv_4L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real s_sym_r0 = static_cast<Real>(2.0 * eos.S_pot_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);

    auto pair_v = [&](Real B1, Real t1, Real Z1, Real x1, Real y1, Real z1, Real px1, Real py1, Real pz1,
                      Real B2, Real t2, Real Z2, Real x2, Real y2, Real z2, Real px2, Real py2, Real pz2) -> Real {
        const Real dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const Real dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const Real dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        const Real r2 = dx * dx + dy * dy + dz * dz;
        Real u_tot = Real(0);
        if (eos.enabled && B1 > Real(0) && B2 > Real(0) && r2 * inv_4L < Real(10)) {
            const Real rij = norm_L * std::exp(-r2 * inv_4L);
            u_tot += s_sym_r0 * t1 * t2 * rij;
            if (use_md) {
                const Real ux = px1 / B1 - px2 / B2, uy = py1 / B1 - py2 / B2, uz = pz1 / B1 - pz2 / B2;
                u_tot += c_md_r0 * (B1 * B2 * rij) / (Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2);
            }
        }
        if (eos.coulomb_enabled && Z1 != Real(0) && Z2 != Real(0)) {
            u_tot += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
        return u_tot;
    };

    Real pot = Real(0);
    if (sp_b >= 0) {
        pot += pair_v(Ba, t3a, Za, xa, ya, za, pxa, pya, pza,
                      Bb, t3b, Zb, xb, yb, zb, pxb, pyb, pzb);
    }
    for (int k = 0; k < n_e; ++k) {
        if (k == excl1 || k == excl2) continue;
        const int idx = base + k;
        if (!v.active[idx]) continue;
        const int spk = v.species[idx];
        const SpeciesInfo ik = get_species_info(spk);
        const Real Bk = static_cast<Real>(ik.baryon_num), Zk = static_cast<Real>(ik.charge);
        if (Bk == Real(0) && Zk == Real(0)) continue;
        const Real t3k = baryon_t3_iso(spk);
        pot += pair_v(Ba, t3a, Za, xa, ya, za, pxa, pya, pza,
                      Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx]);
        if (sp_b >= 0) {
            pot += pair_v(Bb, t3b, Zb, xb, yb, zb, pxb, pyb, pzb,
                          Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], v.px[idx], v.py[idx], v.pz[idx]);
        }
    }
    return pot;
}

// Solve 1D CM momentum q_out so E_a(q) + E_b(q) + V_env(q) == omega_target inside event e
HD_INLINE bool solve_qmd_2body_momenta(const QmdEnsembleView& v, int base, int n_e, int excl1, int excl2,
                                       int sp_a, Real ma, Real xa, Real ya, Real za,
                                       int sp_b, Real mb, Real xb, Real yb, Real zb,
                                       Real Pxt, Real Pyt, Real Pzt,
                                       Real nx, Real ny, Real nz, Real q_vac, Real omega_target,
                                       Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                       FourVector& pa_out, FourVector& pb_out,
                                       Real* out_q_med = nullptr, Real* out_jac_ratio = nullptr) {
    const Real P2 = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);
    const SpeciesInfo ia = get_species_info(sp_a), ib = get_species_info(sp_b);
    const Real Ba = static_cast<Real>(ia.baryon_num), Bb = static_cast<Real>(ib.baryon_num);
    const Real Za = static_cast<Real>(ia.charge), Zb = static_cast<Real>(ib.charge);
    const Real t3a = baryon_t3_iso(sp_a), t3b = baryon_t3_iso(sp_b);

    // Precompute q-independent Coulomb + symmetry energy ONCE, and cache close MDI neighbors (<= 48)
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real kappa = std::sqrt(inv_4L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real s_sym_r0 = static_cast<Real>(2.0 * eos.S_pot_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());

    Real v_const = Real(0), w_ab_md = Real(0);

    auto accum_static = [&](Real B1, Real t1, Real Z1, Real x1, Real y1, Real z1,
                            Real B2, Real t2, Real Z2, Real x2, Real y2, Real z2, Real& rij_out) {
        rij_out = Real(0);
        const Real dx = min_image_delta(x1 - x2, lx, gcfg.boundary);
        const Real dy = min_image_delta(y1 - y2, ly, gcfg.boundary);
        const Real dz = min_image_delta(z1 - z2, lz, gcfg.boundary);
        const Real r2 = dx * dx + dy * dy + dz * dz;
        if (eos.enabled && B1 > Real(0) && B2 > Real(0) && r2 * inv_4L < Real(10)) {
            rij_out = norm_L * std::exp(-r2 * inv_4L);
            v_const += s_sym_r0 * t1 * t2 * rij_out;
        }
        if (eos.coulomb_enabled && Z1 != Real(0) && Z2 != Real(0)) {
            v_const += qmd_coulomb_pot(Z1 * Z2 * e2, r2, kappa);
        }
    };

    if (eos.is_active()) {
        Real rij_ab = Real(0);
        accum_static(Ba, t3a, Za, xa, ya, za, Bb, t3b, Zb, xb, yb, zb, rij_ab);
        if (use_md && Ba > Real(0) && Bb > Real(0)) w_ab_md = c_md_r0 * Ba * Bb * rij_ab;

        for (int k = 0; k < n_e; ++k) {
            if (k == excl1 || k == excl2) continue;
            const int idx = base + k;
            if (!v.active[idx]) continue;
            const int spk = v.species[idx];
            const SpeciesInfo ik = get_species_info(spk);
            const Real Bk = static_cast<Real>(ik.baryon_num), Zk = static_cast<Real>(ik.charge);
            if (Bk == Real(0) && Zk == Real(0)) continue;
            const Real t3k = baryon_t3_iso(spk);
            Real r_ak = Real(0), r_bk = Real(0);
            accum_static(Ba, t3a, Za, xa, ya, za, Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], r_ak);
            accum_static(Bb, t3b, Zb, xb, yb, zb, Bk, t3k, Zk, v.x[idx], v.y[idx], v.z[idx], r_bk);
        }
    }

    auto eval_q = [&](Real q, FourVector& pa, FourVector& pb) -> Real {
        const Real ea_cm = std::sqrt(ma * ma + q * q), eb_cm = std::sqrt(mb * mb + q * q);
        const Real m_inv = ea_cm + eb_cm, Et = std::sqrt(m_inv * m_inv + P2);
        const Real gam = Et / m_inv;
        const Real bx = (Et > Real(0)) ? (Pxt / Et) : Real(0);
        const Real by = (Et > Real(0)) ? (Pyt / Et) : Real(0);
        const Real bz = (Et > Real(0)) ? (Pzt / Et) : Real(0);
        pa = lorentz_boost_from_cm(ma, ea_cm,  q * nx,  q * ny,  q * nz, bx, by, bz, gam);
        pb = lorentz_boost_from_cm(mb, eb_cm, -q * nx, -q * ny, -q * nz, bx, by, bz, gam);
        Real e_tot = pa.t + pb.t + v_const;
        if (use_md) {
            const Real inv_Ba = (Ba > Real(0)) ? (Real(1) / Ba) : Real(0);
            const Real inv_Bb = (Bb > Real(0)) ? (Real(1) / Bb) : Real(0);
            const Real uax = pa.x * inv_Ba, uay = pa.y * inv_Ba, uaz = pa.z * inv_Ba;
            const Real ubx = pb.x * inv_Bb, uby = pb.y * inv_Bb, ubz = pb.z * inv_Bb;
            if (w_ab_md != Real(0)) {
                const Real dx = uax - ubx, dy = uay - uby, dz = uaz - ubz;
                e_tot += w_ab_md / (Real(1) + (dx * dx + dy * dy + dz * dz) * inv_lam2);
            }
            for (int k = 0; k < n_e; ++k) {
                if (k == excl1 || k == excl2) continue;
                const int idx = base + k;
                if (!v.active[idx]) continue;
                const Real Bk = static_cast<Real>(get_species_info(v.species[idx]).baryon_num);
                if (Bk <= Real(0)) continue;
                const Real ukx = v.px[idx] / Bk, uky = v.py[idx] / Bk, ukz = v.pz[idx] / Bk;
                if (Ba > Real(0)) {
                    const Real dx = min_image_delta(xa - v.x[idx], lx, gcfg.boundary);
                    const Real dy = min_image_delta(ya - v.y[idx], ly, gcfg.boundary);
                    const Real dz = min_image_delta(za - v.z[idx], lz, gcfg.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 * inv_4L < Real(10)) {
                        const Real ux = uax - ukx, uy = uay - uky, uz = uaz - ukz;
                        e_tot += (c_md_r0 * Ba * Bk * norm_L * std::exp(-r2 * inv_4L)) /
                                 (Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2);
                    }
                }
                if (Bb > Real(0)) {
                    const Real dx = min_image_delta(xb - v.x[idx], lx, gcfg.boundary);
                    const Real dy = min_image_delta(yb - v.y[idx], ly, gcfg.boundary);
                    const Real dz = min_image_delta(zb - v.z[idx], lz, gcfg.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 * inv_4L < Real(10)) {
                        const Real ux = ubx - ukx, uy = uby - uky, uz = ubz - ukz;
                        e_tot += (c_md_r0 * Bb * Bk * norm_L * std::exp(-r2 * inv_4L)) /
                                 (Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2);
                    }
                }
            }
        }
        return e_tot;
    };

    if (!use_md) {
        // Closed-form exact solution when potential is momentum-independent!
        const Real E_kin_target = omega_target - v_const;
        const Real s_eff = E_kin_target * E_kin_target - P2;
        if (E_kin_target <= Real(0) || s_eff <= (ma + mb) * (ma + mb) + Real(1.0e-8)) return false;
        const Real q_exact = two_body_p_cm(std::sqrt(s_eff), ma, mb);
        if (q_exact <= Real(0)) return false;
        eval_q(q_exact, pa_out, pb_out);
        if (out_q_med != nullptr) *out_q_med = q_exact;
        if (out_jac_ratio != nullptr) *out_jac_ratio = Real(1);
        return true;
    }

    Real q_fin = Real(0);
    if (!mf_detail::illinois_solve_q_1d([&](Real q) { return eval_q(q, pa_out, pb_out) - omega_target; }, q_vac, q_fin)) {
        return false;
    }
    if (out_q_med != nullptr) *out_q_med = q_fin;
    if (out_jac_ratio != nullptr) {
        Real Mab = Real(0), dEkin_dq = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
        mf_detail::two_body_dp_dq(ma, mb, Pxt, Pyt, Pzt, nx, ny, nz, q_fin, Mab, dEkin_dq, gx, gy, gz);
        const Real inv_Ba = (Ba > Real(0)) ? (Real(1) / Ba) : Real(0);
        const Real inv_Bb = (Bb > Real(0)) ? (Real(1) / Bb) : Real(0);
        const Real uax = pa_out.x * inv_Ba, uay = pa_out.y * inv_Ba, uaz = pa_out.z * inv_Ba;
        const Real ubx = pb_out.x * inv_Bb, uby = pb_out.y * inv_Bb, ubz = pb_out.z * inv_Bb;
        Real dUmd_dq = Real(0);
        if (w_ab_md != Real(0)) {
            const Real dx = uax - ubx, dy = uay - uby, dz = uaz - ubz;
            const Real D = Real(1) + (dx * dx + dy * dy + dz * dz) * inv_lam2;
            dUmd_dq += -(Real(2) * w_ab_md * (inv_Ba + inv_Bb) * inv_lam2 / (D * D)) * (dx * gx + dy * gy + dz * gz);
        }
        for (int k = 0; k < n_e; ++k) {
            if (k == excl1 || k == excl2) continue;
            const int idx = base + k;
            if (!v.active[idx]) continue;
            const Real Bk = static_cast<Real>(get_species_info(v.species[idx]).baryon_num);
            if (Bk <= Real(0)) continue;
            const Real ukx = v.px[idx] / Bk, uky = v.py[idx] / Bk, ukz = v.pz[idx] / Bk;
            if (Ba > Real(0)) {
                const Real dx = min_image_delta(xa - v.x[idx], lx, gcfg.boundary);
                const Real dy = min_image_delta(ya - v.y[idx], ly, gcfg.boundary);
                const Real dz = min_image_delta(za - v.z[idx], lz, gcfg.boundary);
                const Real r2 = dx * dx + dy * dy + dz * dz;
                if (r2 * inv_4L < Real(10)) {
                    const Real wa = c_md_r0 * Ba * Bk * norm_L * std::exp(-r2 * inv_4L);
                    const Real ux = uax - ukx, uy = uay - uky, uz = uaz - ukz;
                    const Real D = Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2;
                    dUmd_dq += -(Real(2) * wa * inv_Ba * inv_lam2 / (D * D)) * (ux * gx + uy * gy + uz * gz);
                }
            }
            if (Bb > Real(0)) {
                const Real dx = min_image_delta(xb - v.x[idx], lx, gcfg.boundary);
                const Real dy = min_image_delta(yb - v.y[idx], ly, gcfg.boundary);
                const Real dz = min_image_delta(zb - v.z[idx], lz, gcfg.boundary);
                const Real r2 = dx * dx + dy * dy + dz * dz;
                if (r2 * inv_4L < Real(10)) {
                    const Real wb = c_md_r0 * Bb * Bk * norm_L * std::exp(-r2 * inv_4L);
                    const Real ux = ubx - ukx, uy = uby - uky, uz = ubz - ukz;
                    const Real D = Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2;
                    dUmd_dq += +(Real(2) * wb * inv_Bb * inv_lam2 / (D * D)) * (ux * gx + uy * gy + uz * gz);
                }
            }
        }
        *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, dUmd_dq);
    }
    return true;
}

// Compute pair total rate w_tot = v_moller * sigma_tot [fm^2] for QMD wavepacket pair
HD_FUNC Real compute_pair_wtot_fm2(int id1, Real m1, const FourVector& p1,
                                   int id2, Real m2, const FourVector& p2,
                                   const CrossSectionConfig& xs_cfg,
                                   const ReactionKernelFlags& rxn_cfg,
                                   const SpectralNormTable& norms,
                                   bool use_med_xs,
                                   PairKinematics& kin_out) {
    kin_out = compute_pair_kinematics(p1, m1, p2, m2);
    constexpr Real pcm_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-12);
    if (kin_out.p_cm <= pcm_eps || kin_out.v_moller <= pcm_eps) return Real(0);
    if (!rxn_cfg.enable_nuclear_clusters &&
        (get_species_info(id1).baryon_num >= 2 || get_species_info(id2).baryon_num >= 2)) {
        return Real(0);
    }

    constexpr Real EL_MED_MAJ = Real(1.25);
    const Real w_el_vac = rxn_cfg.enable_elastic ? (kin_out.v_moller * elastic_cross_section_fm2(id1, id2, kin_out, xs_cfg)) : Real(0);
    Real w_tot = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;
    if (rxn_cfg.enable_inelastic_2to2) {
        w_tot += scan_inelastic_2to2_majorants(id1, id2, p1, p2, kin_out.sqrt_s,
                                               rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                               rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms);
    }
    int dummy_res = -1;
    w_tot += qmd_single_formation_majorant_fm2(id1, id2, p1, p2, kin_out.sqrt_s, rxn_cfg, norms, use_med_xs, dummy_res);
    return w_tot;
}

// Execute an already-selected QMD pair reaction inside event e (slots k1, k2 relative to base)
HD_FUNC int commit_qmd_pair_reaction(QmdEnsembleView& v, int base, int n_e, int k1, int k2,
                                     Real w_tot_expected, const GridConfig& gcfg,
                                     const CrossSectionConfig& xs_cfg, const ReactionKernelFlags& rxn_cfg,
                                     const SpectralNormTable& norms, const QmdEosParams& eos,
                                     Real width_L, bool conserve_med_ec, bool pauli_on, bool antisym_on,
                                     PhiloxRng& rng, unsigned long long* d_pauli_blk) {
    const int idx1 = base + k1, idx2 = base + k2;
    if (!v.active[idx1] || !v.active[idx2]) return 0;

    const int id1 = v.species[idx1], id2 = v.species[idx2];
    const int spin1 = (v.spin && v.spin[idx1] < 0) ? -1 : +1;
    const int spin2 = (v.spin && v.spin[idx2] < 0) ? -1 : +1;
    const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
    const FourVector p1_in{v.E[idx1], v.px[idx1], v.py[idx1], v.pz[idx1]};
    const FourVector p2_in{v.E[idx2], v.px[idx2], v.py[idx2], v.pz[idx2]};
    const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
    if (kin.p_cm <= Real(1.0e-7) || kin.v_moller <= Real(1.0e-7)) return 0;

    const bool use_med_ec = conserve_med_ec && eos.is_active();
    const bool use_med_xs = rxn_cfg.in_medium_xs && use_med_ec;
    constexpr Real EL_MED_MAJ = Real(1.25);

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

    int form_res = -1;
    const Real w_form = qmd_single_formation_majorant_fm2(id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, norms, use_med_xs, form_res);

    const Real w_tot = w_el + w_inel_sum + w_form;
    if (w_tot <= Real(0)) return 0;
    (void)w_tot_expected;
    const Real sel = rng.uniform_real() * w_tot;

    const Real x1 = v.x[idx1], y1 = v.y[idx1], z1 = v.z[idx1];
    const Real x2 = v.x[idx2], y2 = v.y[idx2], z2 = v.z[idx2];
    const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
    const Real P2t = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const Real omega_in = use_med_ec
        ? (p1_in.t + p2_in.t + eval_pair_env_potential_gev(
              v, base, n_e, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
              id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg))
        : (p1_in.t + p2_in.t);

    auto check_pauli = [&](int s3, Real rx3, Real ry3, Real rz3, const FourVector& p3,
                           int s4, Real rx4, Real ry4, Real rz4, const FourVector& p4) -> bool {
        if (!pauli_on) return true;
        const Real f3 = eval_wigner_pauli_host_or_dev(v, base, n_e, k1, k2, s3, rx3, ry3, rz3, p3.x, p3.y, p3.z,
                                                      width_L, gcfg, spin1, eos.lorentz_wavepackets, antisym_on);
        const Real f4 = eval_wigner_pauli_host_or_dev(v, base, n_e, k1, k2, s4, rx4, ry4, rz4, p4.x, p4.y, p4.z,
                                                      width_L, gcfg, spin2, eos.lorentz_wavepackets, antisym_on);
        if (rng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) {
            if (d_pauli_blk) *d_pauli_blk += 1ULL;
            return false;
        }
        return true;
    };

    if (sel < w_el) {
        Real cos_theta = Real(0), phi = Real(0);
        sample_elastic_angles(id1, id2, kin, xs_cfg, rng, cos_theta, phi);
        FourVector p1_out{}, p2_out{};
        if (use_med_ec) {
            Real nx = Real(0), ny = Real(0), nz = Real(1);
            cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
            Real q_med = kin.p_cm, jac_ratio = Real(1);
            if (!solve_qmd_2body_momenta(
                    v, base, n_e, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                    Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in, width_L, eos, gcfg, p1_out, p2_out,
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
        if (!check_pauli(id1, x1, y1, z1, p1_out, id2, x2, y2, z2, p2_out)) return 0;
        v.E[idx1] = p1_out.t; v.px[idx1] = p1_out.x; v.py[idx1] = p1_out.y; v.pz[idx1] = p1_out.z;
        v.E[idx2] = p2_out.t; v.px[idx2] = p2_out.x; v.py[idx2] = p2_out.y; v.pz[idx2] = p2_out.z;
        v.collided[idx1] = v.collided[idx2] = 1;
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
        Real m3 = static_cast<Real>(sp3.pole_mass_gev), m4 = static_cast<Real>(sp4.pole_mass_gev);

        Real sigma_sym_med = Real(0), s_sym_sqrt = kin.sqrt_s;
        if (use_med_xs) {
            const BinaryInelasticChannel bch = get_inelastic_2to2_channel(chosen_ch);
            const Real ma0 = static_cast<Real>(get_species_info(bch.a).pole_mass_gev);
            const Real mb0 = static_cast<Real>(get_species_info(bch.b).pole_mass_gev);
            const Real mc0 = static_cast<Real>(get_species_info(bch.c).pole_mass_gev);
            const Real md0 = static_cast<Real>(get_species_info(bch.d).pole_mass_gev);
            const Real fa = ma0 / (ma0 + mb0), fb = Real(1) - fa;
            const Real fc = mc0 / (mc0 + md0), fd = Real(1) - fc;
            const Real u_ab0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, bch.a, x1, y1, z1, fa * Pxt, fa * Pyt, fa * Pzt,
                bch.b, x2, y2, z2, fb * Pxt, fb * Pyt, fb * Pzt, width_L, eos, gcfg);
            const Real u_cd0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, bch.c, x1, y1, z1, fc * Pxt, fc * Pyt, fc * Pzt,
                bch.d, x2, y2, z2, fd * Pxt, fd * Pyt, fd * Pzt, width_L, eos, gcfg);
            const Real e_sym = omega_in - Real(0.5) * (u_ab0 + u_cd0);
            const Real s_sym2 = e_sym * e_sym - P2t;
            if (e_sym <= Real(0) || s_sym2 <= Real(0)) return 0;
            s_sym_sqrt = std::sqrt(s_sym2);
            sigma_sym_med = inelastic_2to2_sigma_sym_fm2(chosen_ch, s_sym_sqrt, rxn_cfg.inelastic_scale, rxn_cfg.inel_model, norms);
            if (sigma_sym_med <= Real(0)) return 0;
        }

        Real s_avail_sqrt = kin.sqrt_s;
        if (use_med_ec && (sp3.is_excited || sp4.is_excited)) {
            const Real f3 = m3 / (m3 + m4), f4 = Real(1) - f3;
            const Real u0 = eval_pair_env_potential_gev(
                v, base, n_e, k1, k2, out3, x1, y1, z1, f3 * Pxt, f3 * Pyt, f3 * Pzt,
                out4, x2, y2, z2, f4 * Pxt, f4 * Pyt, f4 * Pzt, width_L, eos, gcfg);
            const Real ek = omega_in - u0 + (use_med_xs ? Real(0.008) : Real(0));
            const Real s_eff = ek * ek - P2t;
            if (ek <= Real(0) || s_eff <= Real(0)) return 0;
            s_avail_sqrt = std::sqrt(s_eff);
        }
        if (sp3.is_excited && !sp4.is_excited) {
            if (s_avail_sqrt <= resonance_min_mass(out3) + m4 + Real(1.0e-5)) return 0;
            m3 = sample_breit_wigner_2to2_mass(out3, s_avail_sqrt, m4, rng);
        } else if (!sp3.is_excited && sp4.is_excited) {
            if (s_avail_sqrt <= m3 + resonance_min_mass(out4) + Real(1.0e-5)) return 0;
            m4 = sample_breit_wigner_2to2_mass(out4, s_avail_sqrt, m3, rng);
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
            if (!solve_qmd_2body_momenta(
                    v, base, n_e, k1, k2, out3, m3, x1, y1, z1, out4, m4, x2, y2, z2,
                    Pxt, Pyt, Pzt, nx, ny, nz, p_cm_out, omega_in, width_L, eos, gcfg, p3_out, p4_out,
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
        if (!check_pauli(out3, x1, y1, z1, p3_out, out4, x2, y2, z2, p4_out)) return 0;

        v.species[idx1] = out3; v.mass[idx1] = m3;
        v.E[idx1] = p3_out.t; v.px[idx1] = p3_out.x; v.py[idx1] = p3_out.y; v.pz[idx1] = p3_out.z;
        v.species[idx2] = out4; v.mass[idx2] = m4;
        v.E[idx2] = p4_out.t; v.px[idx2] = p4_out.x; v.py[idx2] = p4_out.y; v.pz[idx2] = p4_out.z;
        v.collided[idx1] = v.collided[idx2] = 2;
        return 2;
    }

    if (form_res >= 0 && w_form > Real(0)) {
        const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
        // Place baryon+meson resonance at the baryon coordinate so Skyrme overlap densities stay exact
        Real rx = x1, ry = y1, rz = z1;
        if (sp1.baryon_num == 0 && sp2.baryon_num > 0) {
            rx = x2; ry = y2; rz = z2;
        } else if (sp1.baryon_num > 0 && sp2.baryon_num > 0) {
            const Real es = p1_in.t + p2_in.t;
            rx = (p1_in.t * x1 + p2_in.t * x2) / es;
            ry = (p1_in.t * y1 + p2_in.t * y2) / es;
            rz = (p1_in.t * z1 + p2_in.t * z2) / es;
        }
        const Real E_R = use_med_ec
            ? (omega_in - eval_pair_env_potential_gev(
                  v, base, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                  -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), width_L, eos, gcfg))
            : (p1_in.t + p2_in.t);
        const Real m_R_sq = E_R * E_R - P2t;
        const Real m_th = resonance_min_mass(form_res) + Real(1.0e-5);
        if (E_R <= Real(0) || m_R_sq <= m_th * m_th) return 0;
        const Real m_R_formed = std::sqrt(m_R_sq);
        if (use_med_xs) {
            const Real w_form_med = formation_in_medium_vmoller_sigma_fm2(
                id1, id2, p1_in, p2_in, kin.sqrt_s, m_R_formed, form_res, norms);
            if (rng.uniform_real() * w_form >= w_form_med) return 0;
        }

        v.species[idx1] = form_res;
        v.mass[idx1] = m_R_formed;
        v.E[idx1] = E_R; v.px[idx1] = Pxt; v.py[idx1] = Pyt; v.pz[idx1] = Pzt;
        v.x[idx1] = rx; v.y[idx1] = ry; v.z[idx1] = rz;
        v.collided[idx1] = 3;
        v.active[idx2] = 0;
        return 3;
    }
    return 0;
}

// Evaluate QMD forces, velocities, and potentials for a single event on CPU or fallback
HD_FUNC void eval_event_forces_host(QmdEnsembleView& v, int e, Real width_L,
                                    const QmdEosParams& eos, const GridConfig& gcfg) {
    const int base = e * v.stride, n_e = v.event_cnt[e];
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real kappa = std::sqrt(inv_4L);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real s_sym_r0 = static_cast<Real>(2.0 * eos.S_pot_gev) * inv_rho0;
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);
    const Real vp0 = static_cast<Real>(eos.V_pauli_gev);
    const Real alpha_r = Real(1) / (Real(2) * static_cast<Real>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const Real alpha_p = Real(1) / (Real(2) * static_cast<Real>(eos.p0_pauli_gev * eos.p0_pauli_gev));

    for (int i = 0; i < n_e; ++i) {
        const int idx = base + i;
        if (!v.active[idx]) { v.rho_tilde[idx] = Real(0); continue; }
        const SpeciesInfo si = get_species_info(v.species[idx]);
        if (!eos.enabled || si.baryon_num <= 0) { v.rho_tilde[idx] = Real(0); continue; }
        Real rt = Real(0);
        for (int j = 0; j < n_e; ++j) {
            const int jdx = base + j;
            if (j == i || !v.active[jdx]) continue;
            const int bj = get_species_info(v.species[jdx]).baryon_num;
            if (bj <= 0) continue;
            const Real dx = min_image_delta(v.x[idx] - v.x[jdx], lx, gcfg.boundary);
            const Real dy = min_image_delta(v.y[idx] - v.y[jdx], ly, gcfg.boundary);
            const Real dz = min_image_delta(v.z[idx] - v.z[jdx], lz, gcfg.boundary);
            const auto lg = eval_lorentz_pair_geom(
                dx, dy, dz, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx], eos.lorentz_wavepackets);
            if (lg.r2_eff * inv_4L < Real(12)) rt += static_cast<Real>(bj) * lg.gam * norm_L * std::exp(-lg.r2_eff * inv_4L);
        }
        v.rho_tilde[idx] = rt;
    }

    for (int i = 0; i < n_e; ++i) {
        const int idx = base + i;
        if (!v.active[idx]) continue;
        const Real inv_E = Real(1) / v.E[idx];
        const Real v0x = v.px[idx] * inv_E, v0y = v.py[idx] * inv_E, v0z = v.pz[idx] * inv_E;
        Real vxi = v0x, vyi = v0y, vzi = v0z;
        Real fxi = Real(0), fyi = Real(0), fzi = Real(0), vnuc = Real(0), vcoul = Real(0);

        if (eos.is_active()) {
            const int spi = v.species[idx];
            const int spini = v.spin ? static_cast<int>(v.spin[idx]) : +1;
            const SpeciesInfo si = get_species_info(spi);
            const Real Bi = static_cast<Real>(si.baryon_num), Zi = static_cast<Real>(si.charge);
            const Real t3i = baryon_t3_iso(spi);
            const Real ui = v.rho_tilde[idx] * inv_rho0;
            const Real gpi = (eos.enabled && Bi > Real(0)) ? eval_gprime_skyrme(v.rho_tilde[idx], eos) : Real(0);
            if (eos.enabled && Bi > Real(0) && ui > Real(0)) {
                const Real sig = static_cast<Real>(eos.sigma_exp);
                vnuc += Bi * (Real(0.5) * static_cast<Real>(eos.A_sk_gev) * ui +
                              (static_cast<Real>(eos.B_sk_gev) / (sig + Real(1))) * std::pow(ui, sig));
            }

            for (int j = 0; j < n_e; ++j) {
                if (j == i) continue;
                const int jdx = base + j;
                if (!v.active[jdx]) continue;
                const int spj = v.species[jdx];
                const int spinj = v.spin ? static_cast<int>(v.spin[jdx]) : +1;
                const SpeciesInfo sj = get_species_info(spj);
                const Real Bj = static_cast<Real>(sj.baryon_num), Zj = static_cast<Real>(sj.charge);
                if (Bj == Real(0) && Zj == Real(0)) continue;

                const Real dx = min_image_delta(v.x[idx] - v.x[jdx], lx, gcfg.boundary);
                const Real dy = min_image_delta(v.y[idx] - v.y[jdx], ly, gcfg.boundary);
                const Real dz = min_image_delta(v.z[idx] - v.z[jdx], lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, v.E[idx], v.px[idx], v.py[idx], v.pz[idx],
                    v.E[jdx], v.px[jdx], v.py[jdx], v.pz[jdx], eos.lorentz_wavepackets);
                Real coeff_ln_rho = Real(0), coeff_r2 = Real(0);

                if (eos.enabled && Bi > Real(0) && Bj > Real(0) && lg.r2_eff * inv_4L < Real(12)) {
                    const Real rij = lg.gam * norm_L * std::exp(-lg.r2_eff * inv_4L);
                    const Real gpj = eval_gprime_skyrme(v.rho_tilde[jdx], eos);
                    const Real t3j = baryon_t3_iso(spj);
                    Real f_pair = Bi * Bj * (gpi + gpj) + s_sym_r0 * t3i * t3j;
                    vnuc += Real(0.5) * s_sym_r0 * t3i * t3j * rij;
                    if (use_md) {
                        const Real ux = v.px[idx] / Bi - v.px[jdx] / Bj;
                        const Real uy = v.py[idx] / Bi - v.py[jdx] / Bj;
                        const Real uz = v.pz[idx] / Bi - v.pz[jdx] / Bj;
                        const Real D = Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2;
                        f_pair += c_md_r0 * (Bi * Bj) / D;
                        vnuc += Real(0.5) * c_md_r0 * (Bi * Bj * rij) / D;
                        const Real v_fac = (Real(2) * c_md_r0 * inv_lam2 * Bj * rij) / (D * D);
                        vxi -= v_fac * ux; vyi -= v_fac * uy; vzi -= v_fac * uz;
                    }
                    const Real fac = f_pair * rij * inv_2L;
                    fxi += fac * lg.deff_x; fyi += fac * lg.deff_y; fzi += fac * lg.deff_z;
                    coeff_ln_rho += f_pair * rij;
                }
                if (eos.pauli_potential_enabled && (spi == PROTON || spi == NEUTRON) && spi == spj && ((spini >= 0) == (spinj >= 0))) {
                    const Real dpx = v.px[idx] - v.px[jdx], dpy = v.py[idx] - v.py[jdx], dpz = v.pz[idx] - v.pz[jdx];
                    const Real arg_p = lg.r2_eff * alpha_r + (dpx * dpx + dpy * dpy + dpz * dpz) * alpha_p;
                    if (arg_p < Real(14)) {
                        const Real vp = vp0 * std::exp(-arg_p);
                        vnuc += Real(0.5) * vp;
                        const Real fp_r = Real(2) * alpha_r * vp, fp_p = Real(2) * alpha_p * vp;
                        fxi += fp_r * lg.deff_x; fyi += fp_r * lg.deff_y; fzi += fp_r * lg.deff_z;
                        vxi -= fp_p * dpx; vyi -= fp_p * dpy; vzi -= fp_p * dpz;
                        coeff_r2 -= alpha_r * vp;
                    }
                }
                if (eos.coulomb_enabled && Zi != Real(0) && Zj != Real(0)) {
                    Real vc_add = Real(0), fc = Real(0);
                    qmd_coulomb_pot_and_force(Zi * Zj * e2, lg.r2_eff, kappa, vc_add, fc);
                    vcoul += vc_add;
                    fxi += fc * lg.deff_x; fyi += fc * lg.deff_y; fzi += fc * lg.deff_z;
                    coeff_r2 -= Real(0.5) * fc;
                }
                if (eos.lorentz_wavepackets && (coeff_ln_rho != Real(0) || coeff_r2 != Real(0))) {
                    accum_lorentz_canonical_vel(lg, v0x, v0y, v0z, inv_2L, coeff_ln_rho, coeff_r2, vxi, vyi, vzi);
                }
            }
        }
        v.vx[idx] = vxi; v.vy[idx] = vyi; v.vz[idx] = vzi;
        v.fx[idx] = fxi; v.fy[idx] = fyi; v.fz[idx] = fzi;
        v.v_nuc[idx] = vnuc; v.v_coul[idx] = vcoul;
    }
}

#if TRANSPORT_HAS_CUDA
// Shared-memory batched QMD force & velocity kernel: 1 CUDA block = 1 QMD event
template <int TPB = 256>
__global__ void qmd_forces_batched_kernel(QmdEnsembleView v, Real width_L,
                                          QmdEosParams eos, GridConfig gcfg) {
    const int e = blockIdx.x;
    if (e >= v.n_events) return;
    const int base = e * v.stride;
    const int n_e = v.event_cnt[e];
    if (n_e <= 0) return;

    __shared__ float sx[QMD_SHMEM_MAX], sy[QMD_SHMEM_MAX], sz[QMD_SHMEM_MAX];
    __shared__ float spx[QMD_SHMEM_MAX], spy[QMD_SHMEM_MAX], spz[QMD_SHMEM_MAX];
    __shared__ float sE[QMD_SHMEM_MAX], sgp[QMD_SHMEM_MAX];
    __shared__ std::int16_t ssp[QMD_SHMEM_MAX];

    const bool use_shmem = (n_e <= QMD_SHMEM_MAX);
    const Real inv_4L = Real(1) / (Real(4) * width_L);
    const Real inv_2L = Real(1) / (Real(2) * width_L);
    const Real norm_L = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const Real kappa = std::sqrt(inv_4L);
    const Real inv_rho0 = Real(1) / static_cast<Real>(eos.rho0_fm3);
    const Real s_sym_r0 = static_cast<Real>(2.0 * eos.S_pot_gev) * inv_rho0;
    const Real c_md_r0 = static_cast<Real>(eos.C_md_gev) * inv_rho0;
    const Real inv_lam2 = Real(1) / static_cast<Real>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const Real e2 = static_cast<Real>(phys::E2_COULOMB_GEV_FM);
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);
    const Real vp0 = static_cast<Real>(eos.V_pauli_gev);
    const Real alpha_r = Real(1) / (Real(2) * static_cast<Real>(eos.q0_pauli_fm * eos.q0_pauli_fm));
    const Real alpha_p = Real(1) / (Real(2) * static_cast<Real>(eos.p0_pauli_gev * eos.p0_pauli_gev));

    if (!use_shmem) {
        if (threadIdx.x == 0) eval_event_forces_host(v, e, width_L, eos, gcfg);
        return;
    }

    for (int i = threadIdx.x; i < n_e; i += TPB) {
        const int idx = base + i;
        if (!v.active[idx]) {
            ssp[i] = -1; sE[i] = 1.0f; sgp[i] = 0.0f;
            sx[i] = sy[i] = sz[i] = spx[i] = spy[i] = spz[i] = 0.0f;
        } else {
            sx[i] = static_cast<float>(v.x[idx]); sy[i] = static_cast<float>(v.y[idx]); sz[i] = static_cast<float>(v.z[idx]);
            spx[i] = static_cast<float>(v.px[idx]); spy[i] = static_cast<float>(v.py[idx]); spz[i] = static_cast<float>(v.pz[idx]);
            sE[i] = static_cast<float>(v.E[idx]);
            ssp[i] = pack_ssp(v.species[idx], v.spin ? static_cast<int>(v.spin[idx]) : +1);
            sgp[i] = 0.0f;
        }
    }
    __syncthreads();

    // Pass 1: overlap density rho_tilde (with optional Lorentz-contracted pair-CM Gaussians) and g'(rho_tilde)
    if (eos.enabled) {
        for (int i = threadIdx.x; i < n_e; i += TPB) {
            const int spi = unpack_sp(ssp[i]);
            if (spi < 0 || get_species_info(spi).baryon_num <= 0) { v.rho_tilde[base + i] = Real(0); sgp[i] = 0.0f; continue; }
            const Real xi = sx[i], yi = sy[i], zi = sz[i];
            const Real Ei = sE[i], pxi = spx[i], pyi = spy[i], pzi = spz[i];
            Real rt = Real(0);
            for (int j = 0; j < n_e; ++j) {
                const int spj = unpack_sp(ssp[j]);
                if (j == i || spj < 0) continue;
                const int bj = get_species_info(spj).baryon_num;
                if (bj <= 0) continue;
                const Real dx = min_image_delta(xi - static_cast<Real>(sx[j]), lx, gcfg.boundary);
                const Real dy = min_image_delta(yi - static_cast<Real>(sy[j]), ly, gcfg.boundary);
                const Real dz = min_image_delta(zi - static_cast<Real>(sz[j]), lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, Ei, pxi, pyi, pzi,
                    static_cast<Real>(sE[j]), static_cast<Real>(spx[j]), static_cast<Real>(spy[j]), static_cast<Real>(spz[j]),
                    eos.lorentz_wavepackets);
                if (lg.r2_eff * inv_4L < Real(12)) rt += static_cast<Real>(bj) * lg.gam * norm_L * std::exp(-lg.r2_eff * inv_4L);
            }
            v.rho_tilde[base + i] = rt;
            sgp[i] = static_cast<float>(eval_gprime_skyrme(rt, eos));
        }
        __syncthreads();
    }

    // Pass 2: forces, MDI/Lorentz/Pauli canonical velocity renormalization, and exact potentials
    for (int i = threadIdx.x; i < n_e; i += TPB) {
        const int idx = base + i;
        const std::int16_t sspi_raw = ssp[i];
        if (sspi_raw < 0) continue;
        const Real Ei = v.E[idx];
        const Real inv_E = Real(1) / Ei;
        const Real v0x = v.px[idx] * inv_E, v0y = v.py[idx] * inv_E, v0z = v.pz[idx] * inv_E;
        Real vxi = v0x, vyi = v0y, vzi = v0z;
        Real fxi = Real(0), fyi = Real(0), fzi = Real(0), vnuc = Real(0), vcoul = Real(0);

        if (eos.is_active()) {
            const int spi = unpack_sp(sspi_raw);
            const SpeciesInfo si = get_species_info(spi);
            const Real Bi = static_cast<Real>(si.baryon_num), Zi = static_cast<Real>(si.charge);
            const Real t3i = baryon_t3_iso(spi), gpi = sgp[i];
            const Real xi = sx[i], yi = sy[i], zi = sz[i];
            const Real pxi = spx[i], pyi = spy[i], pzi = spz[i];
            if (eos.enabled && Bi > Real(0)) {
                const Real ui = v.rho_tilde[idx] * inv_rho0;
                if (ui > Real(0)) {
                    const Real sig = static_cast<Real>(eos.sigma_exp);
                    vnuc += Bi * (Real(0.5) * static_cast<Real>(eos.A_sk_gev) * ui +
                                  (static_cast<Real>(eos.B_sk_gev) / (sig + Real(1))) * std::pow(ui, sig));
                }
            }

            for (int j = 0; j < n_e; ++j) {
                const std::int16_t sspj_raw = ssp[j];
                if (j == i || sspj_raw < 0) continue;
                const int spj = unpack_sp(sspj_raw);
                const SpeciesInfo sj = get_species_info(spj);
                const Real Bj = static_cast<Real>(sj.baryon_num), Zj = static_cast<Real>(sj.charge);
                if (Bj == Real(0) && Zj == Real(0)) continue;

                const Real dx = min_image_delta(xi - static_cast<Real>(sx[j]), lx, gcfg.boundary);
                const Real dy = min_image_delta(yi - static_cast<Real>(sy[j]), ly, gcfg.boundary);
                const Real dz = min_image_delta(zi - static_cast<Real>(sz[j]), lz, gcfg.boundary);
                const auto lg = eval_lorentz_pair_geom(
                    dx, dy, dz, Ei, pxi, pyi, pzi,
                    static_cast<Real>(sE[j]), static_cast<Real>(spx[j]), static_cast<Real>(spy[j]), static_cast<Real>(spz[j]),
                    eos.lorentz_wavepackets);
                Real coeff_ln_rho = Real(0), coeff_r2 = Real(0);

                if (eos.enabled && Bi > Real(0) && Bj > Real(0) && lg.r2_eff * inv_4L < Real(12)) {
                    const Real rij = lg.gam * norm_L * std::exp(-lg.r2_eff * inv_4L);
                    const Real t3j = baryon_t3_iso(spj);
                    Real f_pair = Bi * Bj * (gpi + static_cast<Real>(sgp[j])) + s_sym_r0 * t3i * t3j;
                    vnuc += Real(0.5) * s_sym_r0 * t3i * t3j * rij;
                    if (use_md) {
                        const Real ux = pxi / Bi - static_cast<Real>(spx[j]) / Bj;
                        const Real uy = pyi / Bi - static_cast<Real>(spy[j]) / Bj;
                        const Real uz = pzi / Bi - static_cast<Real>(spz[j]) / Bj;
                        const Real D = Real(1) + (ux * ux + uy * uy + uz * uz) * inv_lam2;
                        f_pair += c_md_r0 * (Bi * Bj) / D;
                        vnuc += Real(0.5) * c_md_r0 * (Bi * Bj * rij) / D;
                        const Real v_fac = (Real(2) * c_md_r0 * inv_lam2 * Bj * rij) / (D * D);
                        vxi -= v_fac * ux; vyi -= v_fac * uy; vzi -= v_fac * uz;
                    }
                    const Real fac = f_pair * rij * inv_2L;
                    fxi += fac * lg.deff_x; fyi += fac * lg.deff_y; fzi += fac * lg.deff_z;
                    coeff_ln_rho += f_pair * rij;
                }
                if (eos.pauli_potential_enabled && (spi == PROTON || spi == NEUTRON) && sspi_raw == sspj_raw) {
                    const Real dpx = pxi - static_cast<Real>(spx[j]);
                    const Real dpy = pyi - static_cast<Real>(spy[j]);
                    const Real dpz = pzi - static_cast<Real>(spz[j]);
                    const Real arg_p = lg.r2_eff * alpha_r + (dpx * dpx + dpy * dpy + dpz * dpz) * alpha_p;
                    if (arg_p < Real(14)) {
                        const Real vp = vp0 * std::exp(-arg_p);
                        vnuc += Real(0.5) * vp;
                        const Real fp_r = Real(2) * alpha_r * vp, fp_p = Real(2) * alpha_p * vp;
                        fxi += fp_r * lg.deff_x; fyi += fp_r * lg.deff_y; fzi += fp_r * lg.deff_z;
                        vxi -= fp_p * dpx; vyi -= fp_p * dpy; vzi -= fp_p * dpz;
                        coeff_r2 -= alpha_r * vp;
                    }
                }
                if (eos.coulomb_enabled && Zi != Real(0) && Zj != Real(0)) {
                    Real vc_add = Real(0), fc = Real(0);
                    qmd_coulomb_pot_and_force(Zi * Zj * e2, lg.r2_eff, kappa, vc_add, fc);
                    vcoul += vc_add;
                    fxi += fc * lg.deff_x; fyi += fc * lg.deff_y; fzi += fc * lg.deff_z;
                    coeff_r2 -= Real(0.5) * fc;
                }
                if (eos.lorentz_wavepackets && (coeff_ln_rho != Real(0) || coeff_r2 != Real(0))) {
                    accum_lorentz_canonical_vel(lg, v0x, v0y, v0z, inv_2L, coeff_ln_rho, coeff_r2, vxi, vyi, vzi);
                }
            }
        }
        v.vx[idx] = vxi; v.vy[idx] = vyi; v.vz[idx] = vzi;
        v.fx[idx] = fxi; v.fy[idx] = fyi; v.fz[idx] = fzi;
        v.v_nuc[idx] = vnuc; v.v_coul[idx] = vcoul;
    }
}

__global__ void qmd_advance_from_base_kernel(QmdEnsembleView v, const Real* x0, const Real* y0, const Real* z0,
                                             const Real* px0, const Real* py0, const Real* pz0,
                                             Real dt, GridConfig gcfg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;

    Real nx = x0[idx] + dt * v.vx[idx];
    Real ny = y0[idx] + dt * v.vy[idx];
    Real nz = z0[idx] + dt * v.vz[idx];
    if (gcfg.boundary == BoundaryMode::PeriodicBox) {
        nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
        ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
        nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
    }
    const Real npx = px0[idx] + dt * v.fx[idx];
    const Real npy = py0[idx] + dt * v.fy[idx];
    const Real npz = pz0[idx] + dt * v.fz[idx];
    const Real m = v.mass[idx];
    v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
    v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
    v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
}

__global__ void qmd_kick_or_drift_kernel(QmdEnsembleView v, Real dt_kick, Real dt_drift, GridConfig gcfg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;

    if (dt_kick != Real(0)) {
        const Real npx = v.px[idx] + dt_kick * v.fx[idx];
        const Real npy = v.py[idx] + dt_kick * v.fy[idx];
        const Real npz = v.pz[idx] + dt_kick * v.fz[idx];
        const Real m = v.mass[idx];
        v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
        v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
    }
    if (dt_drift != Real(0)) {
        const Real inv_E = Real(1) / v.E[idx];
        Real nx = v.x[idx] + dt_drift * (v.px[idx] * inv_E);
        Real ny = v.y[idx] + dt_drift * (v.py[idx] * inv_E);
        Real nz = v.z[idx] + dt_drift * (v.pz[idx] * inv_E);
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg.xmin), static_cast<Real>(gcfg.lx()));
            ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg.ymin), static_cast<Real>(gcfg.ly()));
            nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg.zmin), static_cast<Real>(gcfg.lz()));
        }
        v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
    }
}

__device__ __forceinline__ float warp_allreduce_sum_f(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
    }
    return __shfl_sync(0xFFFFFFFFU, val, 0);
}

// Warp-0 cooperative 6D Pauli occupancy:
//  - Standard mode (`antisym_on == false`): spin-averaged 6D Gaussian Wigner overlap (with optional Lorentz pair-CM contraction).
//  - Antisymmetrized mode (`antisym_on == true`): spin-resolved (`ssp[k] == ssp_trial`) Lorentz-covariant Wigner density
//    combined with exact K x K (K <= 8) complex Hermitian Slater-determinant Gram-matrix Cholesky subspace projection
//    f_Slater = ||L^{-1} b||^2 = b^H (B + eps I)^{-1} b in [0, 1].
__device__ __noinline__ Real eval_wigner_pauli_warp(int lane, int n_e, int excl1, int excl2,
                                                       std::int16_t ssp_trial,
                                                       Real rx, Real ry, Real rz, Real px, Real py, Real pz,
                                                       Real width_L, const GridConfig& gcfg,
                                                       const float* sx, const float* sy, const float* sz,
                                                       const float* spx, const float* spy, const float* spz,
                                                       const std::int16_t* ssp,
                                                       bool lorentz_on = false, bool antisym_on = false,
                                                       float* out_raw_wig = nullptr) {
    const int sp_id = unpack_sp(ssp_trial);
    if (sp_id != PROTON && sp_id != NEUTRON) {
        if (out_raw_wig) *out_raw_wig = 0.0f;
        return Real(0);
    }
    const float pauli_L = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
    const float inv_2L = 1.0f / (2.0f * pauli_L);
    const float two_L_hbar2 = (2.0f * pauli_L) / static_cast<float>(phys::HBARC * phys::HBARC);
    const float inv_hbar = 1.0f / static_cast<float>(phys::HBARC);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float rxf = static_cast<float>(rx), ryf = static_cast<float>(ry), rzf = static_cast<float>(rz);
    const float pxf = static_cast<float>(px), pyf = static_cast<float>(py), pzf = static_cast<float>(pz);
    const float mN = static_cast<float>(get_species_info(sp_id).pole_mass_gev);
    const float E0 = sqrtf(mN * mN + pxf * pxf + pyf * pyf + pzf * pzf);
    const float wig_pref = antisym_on ? 8.0f : 4.0f;

    auto pair_r2_p2 = [&](float dx, float dy, float dz, float pkx, float pky, float pkz,
                          float& r2_out, float& p2_out) {
        r2_out = dx * dx + dy * dy + dz * dz;
        const float dpx = pxf - pkx, dpy = pyf - pky, dpz = pzf - pkz;
        p2_out = dpx * dpx + dpy * dpy + dpz * dpz;
        if (lorentz_on) {
            const float Ek = sqrtf(mN * mN + pkx * pkx + pky * pky + pkz * pkz);
            const float inv_es = 1.0f / (E0 + Ek);
            const float bx = (pxf + pkx) * inv_es, by = (pyf + pky) * inv_es, bz = (pzf + pkz) * inv_es;
            const float b2 = bx * bx + by * by + bz * bz;
            const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            const float br = bx * dx + by * dy + bz * dz;
            r2_out += gam2 * br * br;
            const float dE = E0 - Ek;
            const float p4_sq = p2_out - dE * dE;
            p2_out = (p4_sq > 0.0f) ? p4_sq : p2_out;
        }
    };

    float loc = 0.0f;
    float loc_ov2 = 0.0f;
    float best_ov1 = 0.0f, best_ov2 = 0.0f;
    int best_k1 = -1, best_k2 = -1;
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        if (antisym_on ? (ssp[k] != ssp_trial) : (unpack_sp(ssp[k]) != sp_id)) continue;
        float dx = rxf - sx[k], dy = ryf - sy[k], dz = rzf - sz[k];
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        float r2_eff = 0.0f, p2_eff = 0.0f;
        pair_r2_p2(dx, dy, dz, spx[k], spy[k], spz[k], r2_eff, p2_eff);
        if (r2_eff * inv_2L > 12.0f) continue;
        const float arg = r2_eff * inv_2L + p2_eff * two_L_hbar2;
        if (!antisym_on) {
            if (arg < 12.0f) loc += wig_pref * expf(-arg);
        } else if (arg < 16.0f) {
            const float ov2 = expf(-0.5f * arg);
            loc_ov2 += ov2;
            if (ov2 > best_ov1) {
                best_ov2 = best_ov1; best_k2 = best_k1;
                best_ov1 = ov2;     best_k1 = k;
            } else if (ov2 > best_ov2) {
                best_ov2 = ov2;     best_k2 = k;
            }
        }
    }
    if (!antisym_on) {
        const float raw_wig = warp_allreduce_sum_f(loc);
        if (out_raw_wig) *out_raw_wig = raw_wig;
        return static_cast<Real>((raw_wig < 1.0f) ? raw_wig : 1.0f);
    }

    const float tot_ov2 = warp_allreduce_sum_f(loc_ov2);
    if (out_raw_wig) *out_raw_wig = tot_ov2;

    // Gather up to K <= 12 strongest identical-(spin,isospin) wavepackets across Warp 0 and evaluate
    // exact complex Hermitian Slater-determinant subspace projection f_Slater = ||L^{-1} b||^2 + tail
    constexpr int K_MAX = 12;
    int top_k[K_MAX] = {};
    float top_ov2[K_MAX] = {};
    int n_top = 0;
    auto push_cand = [&](float w_c, int k_c) {
        if (k_c < 0 || w_c < 1.0e-4f || lane != 0) return;
        int pos = n_top;
        if (n_top < K_MAX) ++n_top;
        else if (w_c > top_ov2[K_MAX - 1]) pos = K_MAX - 1;
        else pos = -1;
        if (pos >= 0) {
            while (pos > 0 && w_c > top_ov2[pos - 1]) {
                top_ov2[pos] = top_ov2[pos - 1];
                top_k[pos] = top_k[pos - 1];
                --pos;
            }
            top_ov2[pos] = w_c;
            top_k[pos] = k_c;
        }
    };
    for (int src = 0; src < 32; ++src) {
        push_cand(__shfl_sync(0xFFFFFFFFU, best_ov1, src), __shfl_sync(0xFFFFFFFFU, best_k1, src));
        push_cand(__shfl_sync(0xFFFFFFFFU, best_ov2, src), __shfl_sync(0xFFFFFFFFU, best_k2, src));
    }

    float f_slater = 0.0f;
    if (lane == 0 && n_top > 0) {
        float rk_x[K_MAX], rk_y[K_MAX], rk_z[K_MAX];
        float br[K_MAX], bi[K_MAX];
        const float inv_8L = 1.0f / (8.0f * pauli_L);
        const float half_L_hbar2 = (0.5f * pauli_L) * inv_hbar * inv_hbar;
        float core_ov2_sum = 0.0f;
        for (int m = 0; m < n_top; ++m) {
            const int km = top_k[m];
            // Local minimum-image chart centered at trial r0 = (0,0,0): r_tilde_m = min_img(r_km - r0)
            float dx = sx[km] - rxf, dy = sy[km] - ryf, dz = sz[km] - rzf;
            if (gcfg.boundary == BoundaryMode::PeriodicBox) {
                if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
                if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
                if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
            }
            rk_x[m] = dx; rk_y[m] = dy; rk_z[m] = dz;
            core_ov2_sum += top_ov2[m];
            const float amp = sqrtf(top_ov2[m]);
            const float ph = 0.5f * inv_hbar * ((spx[km] + pxf) * dx + (spy[km] + pyf) * dy + (spz[km] + pzf) * dz);
            br[m] = amp * cosf(ph);
            bi[m] = amp * sinf(ph);
        }

        float Lr[K_MAX][K_MAX] = {}, Li[K_MAX][K_MAX] = {};
        float yr[K_MAX] = {}, yi[K_MAX] = {};
        float f_core = 0.0f;
        for (int m = 0; m < n_top; ++m) {
            const int km = top_k[m];
            for (int j = 0; j < m; ++j) {
                const int kj = top_k[j];
                const float drx = rk_x[m] - rk_x[j], dry = rk_y[m] - rk_y[j], drz = rk_z[m] - rk_z[j];
                const float dpx = spx[km] - spx[kj], dpy = spy[km] - spy[kj], dpz = spz[km] - spz[kj];
                float r2_mj = drx * drx + dry * dry + drz * drz;
                float p2_mj = dpx * dpx + dpy * dpy + dpz * dpz;
                if (lorentz_on) {
                    const float Em = sqrtf(mN * mN + spx[km] * spx[km] + spy[km] * spy[km] + spz[km] * spz[km]);
                    const float Ej = sqrtf(mN * mN + spx[kj] * spx[kj] + spy[kj] * spy[kj] + spz[kj] * spz[kj]);
                    const float inv_es = 1.0f / (Em + Ej);
                    const float bx = (spx[km] + spx[kj]) * inv_es, by = (spy[km] + spy[kj]) * inv_es, bz = (spz[km] + spz[kj]) * inv_es;
                    const float b2 = bx * bx + by * by + bz * bz;
                    const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
                    const float br_d = bx * drx + by * dry + bz * drz;
                    r2_mj += gam2 * br_d * br_d;
                    const float dE = Em - Ej;
                    const float p4 = p2_mj - dE * dE;
                    p2_mj = (p4 > 0.0f) ? p4 : p2_mj;
                }
                const float amp = expf(-r2_mj * inv_8L - p2_mj * half_L_hbar2);
                const float ph = 0.5f * inv_hbar * ((spx[km] + spx[kj]) * drx + (spy[km] + spy[kj]) * dry + (spz[km] + spz[kj]) * drz);
                float sr = amp * cosf(ph), si = amp * sinf(ph);
                for (int p = 0; p < j; ++p) {
                    sr -= (Lr[m][p] * Lr[j][p] + Li[m][p] * Li[j][p]);
                    si -= (Li[m][p] * Lr[j][p] - Lr[m][p] * Li[j][p]);
                }
                Lr[m][j] = sr / Lr[j][j];
                Li[m][j] = si / Lr[j][j];
            }
            float diag = 1.0005f;
            for (int p = 0; p < m; ++p) diag -= (Lr[m][p] * Lr[m][p] + Li[m][p] * Li[m][p]);
            Lr[m][m] = sqrtf((diag > 1.0e-5f) ? diag : 1.0e-5f);

            float sum_r = br[m], sum_i = bi[m];
            for (int p = 0; p < m; ++p) {
                sum_r -= (Lr[m][p] * yr[p] - Li[m][p] * yi[p]);
                sum_i -= (Lr[m][p] * yi[p] + Li[m][p] * yr[p]);
            }
            yr[m] = sum_r / Lr[m][m];
            yi[m] = sum_i / Lr[m][m];
            f_core += yr[m] * yr[m] + yi[m] * yi[m];
        }
        const float tail_ov2 = (tot_ov2 > core_ov2_sum) ? (tot_ov2 - core_ov2_sum) : 0.0f;
        f_slater = f_core + tail_ov2;
        if (f_slater > 1.0f) f_slater = 1.0f;
    }
    f_slater = __shfl_sync(0xFFFFFFFFU, f_slater, 0);
    return static_cast<Real>((f_slater < 1.0f) ? f_slater : 1.0f);
}

// Fast Warp-0 spin-resolved coherent-state overlap sum sum_k |<phi_k | phi_i>|^2 for CoMD det(B)-ascent
__device__ __noinline__ float eval_comd_overlap_warp(
    int lane, int n_e, int excl1, int excl2, std::int16_t ssp_i,
    float rxf, float ryf, float rzf, float pxf, float pyf, float pzf,
    Real width_L, const GridConfig& gcfg,
    const float* sx, const float* sy, const float* sz,
    const float* spx, const float* spy, const float* spz,
    const std::int16_t* ssp, const std::uint8_t* s_busy,
    const int* v_collided, int base, int col_i,
    bool lorentz_on, int* out_best_k = nullptr) {
    const float pauli_L = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
    const float L_eff = 2.0f * pauli_L;  // Minimum-uncertainty CoMD packet: wide r (4.15 fm), sharp p (95 MeV/c), int d6z/h^3 = 1
    const float inv_4L_sp = 1.0f / (4.0f * pauli_L);
    const float inv_4L = 1.0f / (4.0f * L_eff);
    const float L_hbar2 = L_eff / static_cast<float>(phys::HBARC * phys::HBARC);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float mN = static_cast<float>(get_species_info(unpack_sp(ssp_i)).pole_mass_gev);
    const float E0 = sqrtf(mN * mN + pxf * pxf + pyf * pyf + pzf * pzf);

    float loc_ov2 = 0.0f;
    float best_sc = 0.0f;
    int best_k = -1;
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        const int idk = unpack_sp(ssp[k]);
        if (idk != PROTON && idk != NEUTRON) continue;
        float dx = rxf - sx[k], dy = ryf - sy[k], dz = rzf - sz[k];
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        const float dpx = pxf - spx[k], dpy = pyf - spy[k], dpz = pzf - spz[k];
        float p2 = dpx * dpx + dpy * dpy + dpz * dpz;
        if (out_best_k && r2 * inv_4L_sp < 6.0f && !s_busy[k] && !(col_i < 0 && v_collided[base + k] == col_i)) {
            const float sc = expf(-r2 * inv_4L_sp) * (p2 + 0.01f);
            if (sc > best_sc) { best_sc = sc; best_k = k; }
        }
        if (ssp[k] != ssp_i) continue;
        if (lorentz_on) {
            const float Ek = sqrtf(mN * mN + spx[k] * spx[k] + spy[k] * spy[k] + spz[k] * spz[k]);
            const float inv_es = 1.0f / (E0 + Ek);
            const float bx = (pxf + spx[k]) * inv_es, by = (pyf + spy[k]) * inv_es, bz = (pzf + spz[k]) * inv_es;
            const float b2 = bx * bx + by * by + bz * bz;
            const float gam2 = 1.0f / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            const float br = bx * dx + by * dy + bz * dz;
            r2 += gam2 * br * br;
            const float dE = E0 - Ek;
            const float p4 = p2 - dE * dE;
            if (p4 > 0.0f) p2 = p4;
        }
        const float u2 = r2 * inv_4L + p2 * L_hbar2;
        if (u2 < 9.0f) loc_ov2 += expf(-u2);
    }
    if (out_best_k) {
        float g_sc = best_sc;
        int g_k = best_k;
        for (int off = 16; off > 0; off >>= 1) {
            const float o_sc = __shfl_down_sync(0xFFFFFFFFU, g_sc, off);
            const int o_k = __shfl_down_sync(0xFFFFFFFFU, g_k, off);
            if (o_sc > g_sc) { g_sc = o_sc; g_k = o_k; }
        }
        *out_best_k = __shfl_sync(0xFFFFFFFFU, g_k, 0);
    }
    return warp_allreduce_sum_f(loc_ov2);
}

// Warp-0 cooperative pair+environment potential & 1D CM momentum root solver in shared memory
__device__ __forceinline__ Real eval_pair_env_pot_warp(int lane, int n_e, int excl1, int excl2,
                                                       int sp_a, Real xa, Real ya, Real za, Real pxa, Real pya, Real pza,
                                                       int sp_b, Real xb, Real yb, Real zb, Real pxb, Real pyb, Real pzb,
                                                       Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                                       const float* sx, const float* sy, const float* sz,
                                                       const float* spx, const float* spy, const float* spz,
                                                       const std::int16_t* ssp) {
    if (!eos.is_active()) return Real(0);
    const SpeciesInfo ia = get_species_info(sp_a);
    const SpeciesInfo ib = (sp_b >= 0) ? get_species_info(sp_b) : SpeciesInfo{};
    const float Ba = static_cast<float>(ia.baryon_num), Bb = (sp_b >= 0) ? static_cast<float>(ib.baryon_num) : 0.0f;
    const float Za = static_cast<float>(ia.charge), Zb = (sp_b >= 0) ? static_cast<float>(ib.charge) : 0.0f;
    const float t3a = static_cast<float>(baryon_t3_iso(sp_a));
    const float t3b = (sp_b >= 0) ? static_cast<float>(baryon_t3_iso(sp_b)) : 0.0f;

    const float inv_4L = 1.0f / (4.0f * static_cast<float>(width_L));
    const float kappa = sqrtf(inv_4L);
    const float norm_L = static_cast<float>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const float inv_rho0 = 1.0f / static_cast<float>(eos.rho0_fm3);
    const float a_sk_r0 = static_cast<float>(eos.A_sk_gev) * inv_rho0;
    const float c_md_r0 = static_cast<float>(eos.C_md_gev) * inv_rho0;
    const float s_sym_r0 = static_cast<float>(2.0 * eos.S_pot_gev) * inv_rho0;
    const float inv_lam2 = 1.0f / static_cast<float>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const float e2 = static_cast<float>(phys::E2_COULOMB_GEV_FM);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);
    const float ma_f = static_cast<float>(ia.pole_mass_gev);
    const float mb_f = (sp_b >= 0) ? static_cast<float>(ib.pole_mass_gev) : 0.0f;

    auto pair_vf = [&](float m1, float B1, float t1, float Z1, float x1, float y1, float z1, float p1x, float p1y, float p1z,
                       float m2, float B2, float t2, float Z2, float x2, float y2, float z2, float p2x, float p2y, float p2z) {
        float dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        float gam_ij = 1.0f;
        if (eos.lorentz_wavepackets) {
            const float E1 = sqrtf(m1 * m1 + p1x * p1x + p1y * p1y + p1z * p1z);
            const float E2 = sqrtf(m2 * m2 + p2x * p2x + p2y * p2y + p2z * p2z);
            const auto gm = eval_lorentz_pair_geom(dx, dy, dz, E1, p1x, p1y, p1z, E2, p2x, p2y, p2z, true);
            r2 = gm.r2_eff;
            gam_ij = gm.gam;
        }
        float u = 0.0f;
        if (eos.enabled && B1 > 0.0f && B2 > 0.0f && r2 * inv_4L < 10.0f) {
            const float rij = gam_ij * norm_L * expf(-r2 * inv_4L);
            if (eos.lorentz_wavepackets) u += a_sk_r0 * B1 * B2 * rij;
            u += s_sym_r0 * t1 * t2 * rij;
            if (use_md) {
                const float ux = p1x / B1 - p2x / B2, uy = p1y / B1 - p2y / B2, uz = p1z / B1 - p2z / B2;
                u += c_md_r0 * (B1 * B2 * rij) / (1.0f + (ux * ux + uy * uy + uz * uz) * inv_lam2);
            }
        }
        if (eos.coulomb_enabled && Z1 != 0.0f && Z2 != 0.0f) {
            if (r2 > 1.0e-6f) {
                const float r = sqrtf(r2);
                u += (Z1 * Z2 * e2) * erff(kappa * r) / r;
            } else {
                u += (Z1 * Z2 * e2) * (2.0f * kappa * 0.56418958f);
            }
        }
        return u;
    };

    float loc = 0.0f;
    if (lane == 0 && sp_b >= 0) {
        loc += pair_vf(ma_f, Ba, t3a, Za, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za),
                       static_cast<float>(pxa), static_cast<float>(pya), static_cast<float>(pza),
                       mb_f, Bb, t3b, Zb, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb),
                       static_cast<float>(pxb), static_cast<float>(pyb), static_cast<float>(pzb));
    }
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        const int spk = unpack_sp(ssp[k]);
        const SpeciesInfo ik = get_species_info(spk);
        const float Bk = static_cast<float>(ik.baryon_num), Zk = static_cast<float>(ik.charge);
        if (Bk == 0.0f && Zk == 0.0f) continue;
        const float t3k = static_cast<float>(baryon_t3_iso(spk));
        const float mk_f = static_cast<float>(ik.pole_mass_gev);
        loc += pair_vf(ma_f, Ba, t3a, Za, static_cast<float>(xa), static_cast<float>(ya), static_cast<float>(za),
                       static_cast<float>(pxa), static_cast<float>(pya), static_cast<float>(pza),
                       mk_f, Bk, t3k, Zk, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k]);
        if (sp_b >= 0) {
            loc += pair_vf(mb_f, Bb, t3b, Zb, static_cast<float>(xb), static_cast<float>(yb), static_cast<float>(zb),
                           static_cast<float>(pxb), static_cast<float>(pyb), static_cast<float>(pzb),
                           mk_f, Bk, t3k, Zk, sx[k], sy[k], sz[k], spx[k], spy[k], spz[k]);
        }
    }
    return static_cast<Real>(warp_allreduce_sum_f(loc));
}

__device__ __forceinline__ bool solve_qmd_2body_warp(int lane, int n_e, int excl1, int excl2,
                                                     int sp_a, Real ma, Real xa, Real ya, Real za,
                                                     int sp_b, Real mb, Real xb, Real yb, Real zb,
                                                     Real Pxt, Real Pyt, Real Pzt,
                                                     Real nx, Real ny, Real nz, Real q_vac, Real omega_target,
                                                     Real width_L, const QmdEosParams& eos, const GridConfig& gcfg,
                                                     const float* sx, const float* sy, const float* sz,
                                                     const float* spx, const float* spy, const float* spz,
                                                     const std::int16_t* ssp,
                                                     float* s_wa, float* s_wb,
                                                     FourVector& pa_out, FourVector& pb_out,
                                                     Real* out_q_med = nullptr, Real* out_jac_ratio = nullptr) {
    const Real P2 = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
    const bool use_md = eos.enabled && (std::fabs(eos.C_md_gev) > 1.0e-12);
    const SpeciesInfo ia = get_species_info(sp_a), ib = get_species_info(sp_b);
    const float Ba = static_cast<float>(ia.baryon_num), Bb = static_cast<float>(ib.baryon_num);
    const float Za = static_cast<float>(ia.charge), Zb = static_cast<float>(ib.charge);
    const float t3a = static_cast<float>(baryon_t3_iso(sp_a)), t3b = static_cast<float>(baryon_t3_iso(sp_b));

    const float inv_4L = 1.0f / (4.0f * static_cast<float>(width_L));
    const float kappa = sqrtf(inv_4L);
    const float norm_L = static_cast<float>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(width_L), 1.5));
    const float inv_rho0 = 1.0f / static_cast<float>(eos.rho0_fm3);
    const float c_md_r0 = static_cast<float>(eos.C_md_gev) * inv_rho0;
    const float s_sym_r0 = static_cast<float>(2.0 * eos.S_pot_gev) * inv_rho0;
    const float inv_lam2 = 1.0f / static_cast<float>(eos.Lambda_md_gev * eos.Lambda_md_gev);
    const float e2 = static_cast<float>(phys::E2_COULOMB_GEV_FM);
    const float lx = static_cast<float>(gcfg.lx()), ly = static_cast<float>(gcfg.ly()), lz = static_cast<float>(gcfg.lz());
    const float xaf = static_cast<float>(xa), yaf = static_cast<float>(ya), zaf = static_cast<float>(za);
    const float xbf = static_cast<float>(xb), ybf = static_cast<float>(yb), zbf = static_cast<float>(zb);

    auto stat_pair = [&](float B1, float t1, float Z1, float x1, float y1, float z1,
                         float B2, float t2, float Z2, float x2, float y2, float z2, float& rij_out) {
        rij_out = 0.0f;
        float dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
        if (gcfg.boundary == BoundaryMode::PeriodicBox) {
            if (dx > 0.5f * lx) dx -= lx; else if (dx < -0.5f * lx) dx += lx;
            if (dy > 0.5f * ly) dy -= ly; else if (dy < -0.5f * ly) dy += ly;
            if (dz > 0.5f * lz) dz -= lz; else if (dz < -0.5f * lz) dz += lz;
        }
        const float r2 = dx * dx + dy * dy + dz * dz;
        float vc = 0.0f;
        if (eos.enabled && B1 > 0.0f && B2 > 0.0f && r2 * inv_4L < 10.0f) {
            rij_out = norm_L * expf(-r2 * inv_4L);
            vc += s_sym_r0 * t1 * t2 * rij_out;
        }
        if (eos.coulomb_enabled && Z1 != 0.0f && Z2 != 0.0f) {
            if (r2 > 1.0e-6f) {
                const float r = sqrtf(r2);
                vc += (Z1 * Z2 * e2) * erff(kappa * r) / r;
            } else {
                vc += (Z1 * Z2 * e2) * (2.0f * kappa * 0.56418958f);
            }
        }
        return vc;
    };

    float v_const_loc = 0.0f, w_ab_md = 0.0f;
    float r_ab = 0.0f;
    const float vc_ab = stat_pair(Ba, t3a, Za, xaf, yaf, zaf, Bb, t3b, Zb, xbf, ybf, zbf, r_ab);
    if (lane == 0) v_const_loc += vc_ab;
    if (use_md && Ba > 0.0f && Bb > 0.0f) w_ab_md = c_md_r0 * Ba * Bb * r_ab;

    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    for (int k = lane; k < n_lim; k += 32) {
        s_wa[k] = 0.0f; s_wb[k] = 0.0f;
        if (k == excl1 || k == excl2 || ssp[k] < 0) continue;
        const int spk = unpack_sp(ssp[k]);
        const SpeciesInfo ik = get_species_info(spk);
        const float Bk = static_cast<float>(ik.baryon_num), Zk = static_cast<float>(ik.charge);
        if (Bk == 0.0f && Zk == 0.0f) continue;
        const float t3k = static_cast<float>(baryon_t3_iso(spk));
        float r_ak = 0.0f, r_bk = 0.0f;
        v_const_loc += stat_pair(Ba, t3a, Za, xaf, yaf, zaf, Bk, t3k, Zk, sx[k], sy[k], sz[k], r_ak);
        v_const_loc += stat_pair(Bb, t3b, Zb, xbf, ybf, zbf, Bk, t3k, Zk, sx[k], sy[k], sz[k], r_bk);
        if (use_md && Bk > 0.0f) {
            s_wa[k] = (Ba > 0.0f) ? (c_md_r0 * Ba * Bk * r_ak) : 0.0f;
            s_wb[k] = (Bb > 0.0f) ? (c_md_r0 * Bb * Bk * r_bk) : 0.0f;
        }
    }
    const Real v_const = static_cast<Real>(warp_allreduce_sum_f(v_const_loc));

    const bool use_lc_pot = eos.lorentz_wavepackets && (eos.enabled || eos.coulomb_enabled);
    auto eval_q = [&](Real q, FourVector& pa, FourVector& pb) -> Real {
        const Real ea_cm = std::sqrt(ma * ma + q * q), eb_cm = std::sqrt(mb * mb + q * q);
        const Real m_inv = ea_cm + eb_cm, Et = std::sqrt(m_inv * m_inv + P2);
        const Real gam = Et / m_inv;
        const Real bx = (Et > Real(0)) ? (Pxt / Et) : Real(0);
        const Real by = (Et > Real(0)) ? (Pyt / Et) : Real(0);
        const Real bz = (Et > Real(0)) ? (Pzt / Et) : Real(0);
        pa = lorentz_boost_from_cm(ma, ea_cm,  q * nx,  q * ny,  q * nz, bx, by, bz, gam);
        pb = lorentz_boost_from_cm(mb, eb_cm, -q * nx, -q * ny, -q * nz, bx, by, bz, gam);
        if (use_lc_pot) {
            return pa.t + pb.t + eval_pair_env_pot_warp(
                lane, n_e, excl1, excl2, sp_a, xa, ya, za, pa.x, pa.y, pa.z,
                sp_b, xb, yb, zb, pb.x, pb.y, pb.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp);
        }
        if (!use_md) return pa.t + pb.t + v_const;

        const float uax = (Ba > 0.0f) ? (static_cast<float>(pa.x) / Ba) : 0.0f;
        const float uay = (Ba > 0.0f) ? (static_cast<float>(pa.y) / Ba) : 0.0f;
        const float uaz = (Ba > 0.0f) ? (static_cast<float>(pa.z) / Ba) : 0.0f;
        const float ubx = (Bb > 0.0f) ? (static_cast<float>(pb.x) / Bb) : 0.0f;
        const float uby = (Bb > 0.0f) ? (static_cast<float>(pb.y) / Bb) : 0.0f;
        const float ubz = (Bb > 0.0f) ? (static_cast<float>(pb.z) / Bb) : 0.0f;

        float md_loc = 0.0f;
        if (lane == 0 && w_ab_md != 0.0f) {
            const float dx = uax - ubx, dy = uay - uby, dz = uaz - ubz;
            md_loc += w_ab_md / (1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2);
        }
        for (int k = lane; k < n_lim; k += 32) {
            const float wa = s_wa[k], wb = s_wb[k];
            if (wa == 0.0f && wb == 0.0f) continue;
            const float inv_Bk = 1.0f / static_cast<float>(get_species_info(unpack_sp(ssp[k])).baryon_num);
            const float ukx = spx[k] * inv_Bk, uky = spy[k] * inv_Bk, ukz = spz[k] * inv_Bk;
            if (wa != 0.0f) {
                const float dx = uax - ukx, dy = uay - uky, dz = uaz - ukz;
                md_loc += wa / (1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2);
            }
            if (wb != 0.0f) {
                const float dx = ubx - ukx, dy = uby - uky, dz = ubz - ukz;
                md_loc += wb / (1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2);
            }
        }
        return pa.t + pb.t + v_const + static_cast<Real>(warp_allreduce_sum_f(md_loc));
    };

    if (!use_md && !use_lc_pot) {
        const Real E_kin_target = omega_target - v_const;
        const Real s_eff = E_kin_target * E_kin_target - P2;
        if (E_kin_target <= Real(0) || s_eff <= (ma + mb) * (ma + mb) + Real(1.0e-8)) return false;
        const Real q_exact = two_body_p_cm(std::sqrt(s_eff), ma, mb);
        if (q_exact <= Real(0)) return false;
        eval_q(q_exact, pa_out, pb_out);
        if (out_q_med != nullptr) *out_q_med = q_exact;
        if (out_jac_ratio != nullptr) *out_jac_ratio = Real(1);
        return true;
    }

    Real q_fin = Real(0);
    if (!mf_detail::illinois_solve_q_1d([&](Real q) { return eval_q(q, pa_out, pb_out) - omega_target; }, q_vac, q_fin)) {
        return false;
    }
    if (out_q_med != nullptr) *out_q_med = q_fin;
    if (out_jac_ratio != nullptr) {
        Real Mab = Real(0), dEkin_dq = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
        mf_detail::two_body_dp_dq(ma, mb, Pxt, Pyt, Pzt, nx, ny, nz, q_fin, Mab, dEkin_dq, gx, gy, gz);
        const float gxf = static_cast<float>(gx), gyf = static_cast<float>(gy), gzf = static_cast<float>(gz);
        const float inv_Ba = (Ba > 0.0f) ? (1.0f / Ba) : 0.0f;
        const float inv_Bb = (Bb > 0.0f) ? (1.0f / Bb) : 0.0f;
        const float uax = static_cast<float>(pa_out.x) * inv_Ba, uay = static_cast<float>(pa_out.y) * inv_Ba, uaz = static_cast<float>(pa_out.z) * inv_Ba;
        const float ubx = static_cast<float>(pb_out.x) * inv_Bb, uby = static_cast<float>(pb_out.y) * inv_Bb, ubz = static_cast<float>(pb_out.z) * inv_Bb;

        float dmd_loc = 0.0f;
        if (lane == 0 && w_ab_md != 0.0f) {
            const float dx = uax - ubx, dy = uay - uby, dz = uaz - ubz;
            const float D = 1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2;
            dmd_loc += -(2.0f * w_ab_md * (inv_Ba + inv_Bb) * inv_lam2 / (D * D)) * (dx * gxf + dy * gyf + dz * gzf);
        }
        for (int k = lane; k < n_lim; k += 32) {
            const float wa = s_wa[k], wb = s_wb[k];
            if (wa == 0.0f && wb == 0.0f) continue;
            const float inv_Bk = 1.0f / static_cast<float>(get_species_info(unpack_sp(ssp[k])).baryon_num);
            const float ukx = spx[k] * inv_Bk, uky = spy[k] * inv_Bk, ukz = spz[k] * inv_Bk;
            if (wa != 0.0f) {
                const float dx = uax - ukx, dy = uay - uky, dz = uaz - ukz;
                const float D = 1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2;
                dmd_loc += -(2.0f * wa * inv_Ba * inv_lam2 / (D * D)) * (dx * gxf + dy * gyf + dz * gzf);
            }
            if (wb != 0.0f) {
                const float dx = ubx - ukx, dy = uby - uky, dz = ubz - ukz;
                const float D = 1.0f + (dx * dx + dy * dy + dz * dz) * inv_lam2;
                dmd_loc += +(2.0f * wb * inv_Bb * inv_lam2 / (D * D)) * (dx * gxf + dy * gyf + dz * gzf);
            }
        }
        *out_jac_ratio = mf_detail::clamp_jacobian_ratio(dEkin_dq, static_cast<Real>(warp_allreduce_sum_f(dmd_loc)));
    }
    return true;
}

// Per-event slot compaction + Warp-0 cooperative 1->2 decays & 2-body collisions + Slater/CoMD Pauli
template <int TPB = 256>
__global__ void qmd_collisions_and_decays_kernel(QmdEnsembleView v, Real dt_sub,
                                                 Real width_L, Real coll_L,
                                                 GridConfig gcfg, CrossSectionConfig xs_cfg,
                                                 ReactionKernelFlags rxn_cfg,
                                                 const SpectralNormTable* d_norms,
                                                 QmdEosParams eos, bool conserve_med_ec, bool pauli_on,
                                                 bool antisym_on, Real comd_f_max,
                                                 std::uint64_t seed, std::uint64_t step_tag,
                                                 unsigned long long* d_stats, double* d_max_prob) {
    const int e = blockIdx.x;
    if (e >= v.n_events) return;
    const int base = e * v.stride;

    __shared__ int s_n_live;
    __shared__ int s_n_close;
    __shared__ int s_n_hits;
    __shared__ std::uint32_t s_close[QMD_CLOSE_MAX];
    __shared__ std::uint32_t s_hits[QMD_HIT_MAX];
    __shared__ float s_hit_w[QMD_HIT_MAX];
    __shared__ std::uint8_t s_busy[QMD_SHMEM_MAX];
    __shared__ std::int16_t ssp[QMD_SHMEM_MAX];
    __shared__ float sx[QMD_SHMEM_MAX], sy[QMD_SHMEM_MAX], sz[QMD_SHMEM_MAX];
    __shared__ float spx[QMD_SHMEM_MAX], spy[QMD_SHMEM_MAX], spz[QMD_SHMEM_MAX];
    // Alias Warp-0 MDI work arrays onto s_close (non-overlapping phases: Step 1b & Step 4 vs Step 2 & Step 3)
    float* s_wa = reinterpret_cast<float*>(s_close);
    float* s_wb = s_wa + QMD_SHMEM_MAX;

    // Step 1a: Compact dead slots inside event e
    if (threadIdx.x == 0) {
        const int n_old = v.event_cnt[e];
        int w = 0;
        for (int r = 0; r < n_old; ++r) {
            if (!v.active[base + r]) continue;
            if (w != r) {
                const int src = base + r, dst = base + w;
                v.active[dst] = 1; v.active[src] = 0;
                v.x[dst] = v.x[src]; v.y[dst] = v.y[src]; v.z[dst] = v.z[src];
                v.E[dst] = v.E[src]; v.px[dst] = v.px[src]; v.py[dst] = v.py[src]; v.pz[dst] = v.pz[src];
                v.mass[dst] = v.mass[src]; v.species[dst] = v.species[src];
                v.collided[dst] = v.collided[src]; v.ever_dense[dst] = v.ever_dense[src];
                if (v.spin) v.spin[dst] = v.spin[src];
            }
            ++w;
        }
        v.event_cnt[e] = w;
        s_n_live = w;
        s_n_close = 0;
        s_n_hits = 0;
    }
    __syncthreads();

    int n_w = s_n_live;
    for (int k = threadIdx.x; k < n_w && k < QMD_SHMEM_MAX; k += TPB) {
        const int idx = base + k;
        sx[k] = static_cast<float>(v.x[idx]); sy[k] = static_cast<float>(v.y[idx]); sz[k] = static_cast<float>(v.z[idx]);
        spx[k] = static_cast<float>(v.px[idx]); spy[k] = static_cast<float>(v.py[idx]); spz[k] = static_cast<float>(v.pz[idx]);
        ssp[k] = pack_ssp(v.species[idx], (v.spin && v.spin[idx] < 0) ? -1 : +1);
        s_busy[k] = 0;
    }
    __syncthreads();

    const bool use_med_ec_global = conserve_med_ec && eos.is_active();
    const bool use_med_xs_global = rxn_cfg.in_medium_xs && use_med_ec_global;

    // Step 1b: Warp-0 cooperative 1->2 resonance decays in shared memory
    if (rxn_cfg.enable_resonance_2to1_and_decays && threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int n_cur = n_w;
        unsigned long long n_dec = 0, n_pblk = 0;
        for (int k = 0; k < n_w && n_cur < v.stride && n_cur < QMD_SHMEM_MAX; ++k) {
            if (ssp[k] < 0) continue;
            const int res_id = unpack_sp(ssp[k]);
            const int res_spin = unpack_spin_sgn(ssp[k]);
            if (res_id < 0 || !get_species_info(res_id).is_excited) continue;
            const int idx = base + k;
            const Real m_R = v.mass[idx], E_R = v.E[idx];
            const ResonanceDecaySpec dspec = get_decay_spec(res_id);
            Real br_w[3] = {};
            const Real br_sum = eval_1to2_decay_branch_weights(res_id, m_R, use_med_xs_global, dspec, br_w);
            if (br_sum <= Real(0)) continue;
            PhiloxRng drng(seed ^ 0xDEC41ULL, step_tag, static_cast<std::uint64_t>(idx));
            const Real p_dec = -std::expm1(-(br_sum / static_cast<Real>(phys::HBARC)) * (m_R / E_R) * dt_sub);
            if (drng.uniform_real() >= p_dec) continue;

            const Real tgt = drng.uniform_real() * br_sum;
            Real acc = Real(0); int ch = 0;
            for (int b = 0; b < dspec.n_branches; ++b) { acc += br_w[b]; if (tgt <= acc) { ch = b; break; } }
            const int d1 = dspec.branches[ch].d1, d2 = dspec.branches[ch].d2;
            const Real ma = static_cast<Real>(get_species_info(d1).pole_mass_gev);
            const Real mb = static_cast<Real>(get_species_info(d2).pole_mass_gev);
            if (!use_med_xs_global && m_R <= ma + mb + Real(1.0e-5)) continue;

            const Real rx = sx[k], ry = sy[k], rz = sz[k];
            const FourVector p_res{E_R, static_cast<Real>(spx[k]), static_cast<Real>(spy[k]), static_cast<Real>(spz[k])};
            const Real cth = Real(1) - Real(2) * drng.uniform_real();
            const Real phi = static_cast<Real>(phys::TWO_PI) * drng.uniform_real();
            FourVector pa{}, pb{};
            if (use_med_ec_global) {
                const Real omega_in = E_R + eval_pair_env_pot_warp(
                    lane, n_cur, k, -1, res_id, rx, ry, rz, p_res.x, p_res.y, p_res.z,
                    -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                    width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp);
                const Real sth = std::sqrt(std::max(Real(0), Real(1) - cth * cth));
                Real q_med = Real(0), jac_ratio = Real(1);
                if (!solve_qmd_2body_warp(
                        lane, n_cur, k, -1, d1, ma, rx, ry, rz, d2, mb, rx, ry, rz,
                        p_res.x, p_res.y, p_res.z, sth * std::cos(phi), sth * std::sin(phi), cth,
                        two_body_p_cm(m_R, ma, mb), omega_in, width_L, eos, gcfg,
                        sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, pa, pb,
                        use_med_xs_global ? &q_med : nullptr, use_med_xs_global ? &jac_ratio : nullptr)) {
                    continue;
                }
                if (use_med_xs_global && drng.uniform_real() * br_w[ch] >=
                        eval_1to2_decay_med_weight(res_id, ch, m_R, ma, mb, q_med, jac_ratio)) {
                    continue;
                }
            } else {
                decay_isotropic_1to2(p_res, m_R, ma, mb, cth, phi, pa, pb);
            }
            const std::int16_t ssp_d1 = pack_ssp(d1, res_spin);
            const std::int16_t ssp_d2 = pack_ssp(d2, -res_spin);
            if (pauli_on) {
                const Real fa = eval_wigner_pauli_warp(lane, n_cur, k, -1, ssp_d1, rx, ry, rz, pa.x, pa.y, pa.z,
                                                       width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                const Real fb = eval_wigner_pauli_warp(lane, n_cur, k, -1, ssp_d2, rx, ry, rz, pb.x, pb.y, pb.z,
                                                       width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                if (drng.uniform_real() >= (Real(1) - fa) * (Real(1) - fb)) { if (lane == 0) ++n_pblk; continue; }
            }
            const int k_out2 = n_cur++;
            if (lane == 0) {
                v.species[idx] = d1; v.mass[idx] = ma;
                v.E[idx] = pa.t; v.px[idx] = pa.x; v.py[idx] = pa.y; v.pz[idx] = pa.z;
                v.collided[idx] = 4;
                if (v.spin) v.spin[idx] = static_cast<std::int8_t>(res_spin);
                spx[k] = static_cast<float>(pa.x); spy[k] = static_cast<float>(pa.y); spz[k] = static_cast<float>(pa.z);
                ssp[k] = ssp_d1;

                const int out2 = base + k_out2;
                v.active[out2] = 1;
                v.x[out2] = rx; v.y[out2] = ry; v.z[out2] = rz;
                v.E[out2] = pb.t; v.px[out2] = pb.x; v.py[out2] = pb.y; v.pz[out2] = pb.z;
                v.mass[out2] = mb; v.species[out2] = d2;
                v.collided[out2] = 4; v.ever_dense[out2] = v.ever_dense[idx];
                if (v.spin) v.spin[out2] = static_cast<std::int8_t>(-res_spin);
                sx[k_out2] = static_cast<float>(rx); sy[k_out2] = static_cast<float>(ry); sz[k_out2] = static_cast<float>(rz);
                spx[k_out2] = static_cast<float>(pb.x); spy[k_out2] = static_cast<float>(pb.y); spz[k_out2] = static_cast<float>(pb.z);
                ssp[k_out2] = ssp_d2;
                s_busy[k_out2] = 0;
                ++n_dec;
            }
            __syncwarp(0xFFFFFFFFU);
        }
        if (lane == 0) {
            v.event_cnt[e] = n_cur;
            s_n_live = n_cur;
            if (n_dec > 0) atomicAdd(&d_stats[4], n_dec);
            if (n_pblk > 0) atomicAdd(&d_stats[6], n_pblk);
        }
    }
    __syncthreads();

    const int n_e = s_n_live;
    if (n_e < 2) return;
    const Real inv_4Lc = Real(1) / (Real(4) * coll_L);
    const Real norm_Lc = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * static_cast<double>(coll_L), 1.5));
    const Real r2_cut = Real(32) * coll_L;
    const Real lx = static_cast<Real>(gcfg.lx()), ly = static_cast<Real>(gcfg.ly()), lz = static_cast<Real>(gcfg.lz());

    // Step 2: Unbiased randomized parallel spatial filter of close intra-event pairs
    const int n_lim = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
    const int total_pairs = (n_lim * (n_lim - 1)) / 2;
    __shared__ int s_pair_off, s_pair_stride;
    if (threadIdx.x == 0) {
        if (total_pairs > 1) {
            PhiloxRng prng_perm(seed ^ 0x51A7E2ULL, step_tag, static_cast<std::uint64_t>(e));
            s_pair_off = static_cast<int>(prng_perm.uniform_int(static_cast<std::uint32_t>(total_pairs)));
            int pst = static_cast<int>(prng_perm.uniform_int(static_cast<std::uint32_t>(total_pairs - 1))) + 1;
            for (int tr = 0; tr < total_pairs; ++tr) {
                int a = pst, b = total_pairs;
                while (b != 0) { const int t = a % b; a = b; b = t; }
                if (a == 1) break;
                pst = (pst % (total_pairs - 1)) + 1;
            }
            s_pair_stride = pst;
        } else {
            s_pair_off = 0;
            s_pair_stride = 1;
        }
    }
    __syncthreads();

    for (int m_idx = threadIdx.x; m_idx < total_pairs; m_idx += TPB) {
        const int p_idx = static_cast<int>(
            (static_cast<std::uint64_t>(s_pair_off) + static_cast<std::uint64_t>(m_idx) * static_cast<std::uint64_t>(s_pair_stride)) %
            static_cast<std::uint64_t>(total_pairs));
        const int i = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * static_cast<float>(p_idx))) * 0.5f);
        const int i_adj = (i * (i - 1) / 2 > p_idx) ? (i - 1) : ((i + 1) * i / 2 <= p_idx ? (i + 1) : i);
        const int j = p_idx - (i_adj * (i_adj - 1)) / 2;
        if (pauli_on && v.collided[base + j] < 0 && v.collided[base + j] == v.collided[base + i_adj]) continue;
        const Real dx = min_image_delta(static_cast<Real>(sx[j] - sx[i_adj]), lx, gcfg.boundary);
        const Real dy = min_image_delta(static_cast<Real>(sy[j] - sy[i_adj]), ly, gcfg.boundary);
        const Real dz = min_image_delta(static_cast<Real>(sz[j] - sz[i_adj]), lz, gcfg.boundary);
        if (dx * dx + dy * dy + dz * dz < r2_cut) {
            const int slot = atomicAdd(&s_n_close, 1);
            if (slot < QMD_CLOSE_MAX) {
                s_close[slot] = static_cast<std::uint32_t>(j) | (static_cast<std::uint32_t>(i_adj) << 16);
            }
        }
    }
    __syncthreads();

    const int n_close_tot = s_n_close;
    if (n_close_tot == 0) return;
    const int n_pool = (n_close_tot < QMD_CLOSE_MAX) ? n_close_tot : QMD_CLOSE_MAX;
    constexpr int MAX_PAIR_EVAL = 4 * TPB;
    const int n_eval = (n_pool < MAX_PAIR_EVAL) ? n_pool : MAX_PAIR_EVAL;
    const Real sub_mult = static_cast<Real>(n_close_tot) / static_cast<Real>(n_eval);

    __shared__ int s_sub_off, s_sub_stride;
    if (threadIdx.x == 0) {
        atomicAdd(&d_stats[0], static_cast<unsigned long long>(n_eval));
        if (n_pool > MAX_PAIR_EVAL) {
            PhiloxRng brng(seed ^ 0x77AA33ULL, step_tag, static_cast<std::uint64_t>(e));
            s_sub_off = static_cast<int>(brng.uniform_int(static_cast<std::uint32_t>(n_pool)));
            int st = static_cast<int>(brng.uniform_int(static_cast<std::uint32_t>(n_pool - 1))) + 1;
            for (int tr = 0; tr < n_pool; ++tr) {
                int a = st, b = n_pool;
                while (b != 0) { const int t = a % b; a = b; b = t; }
                if (a == 1) break;
                st = (st % (n_pool - 1)) + 1;
            }
            s_sub_stride = st;
        } else {
            s_sub_off = 0;
            s_sub_stride = 1;
        }
    }
    __syncthreads();

    // Step 3: Up to 2 pairs per thread parallel cross-section + wavepacket-overlap probability test
    Real l_max_p = Real(0);
    unsigned long long l_ovf = 0;
    for (int t_eval = threadIdx.x; t_eval < n_eval; t_eval += TPB) {
        const int c = (s_sub_off + t_eval * s_sub_stride) % n_pool;
        const std::uint32_t pk = s_close[c];
        const int k1 = static_cast<int>(pk & 0xFFFFU), k2 = static_cast<int>(pk >> 16);
        const int idx1 = base + k1, idx2 = base + k2;
        const Real dx = min_image_delta(static_cast<Real>(sx[k1] - sx[k2]), lx, gcfg.boundary);
        const Real dy = min_image_delta(static_cast<Real>(sy[k1] - sy[k2]), ly, gcfg.boundary);
        const Real dz = min_image_delta(static_cast<Real>(sz[k1] - sz[k2]), lz, gcfg.boundary);
        const FourVector p1_ev{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
        const FourVector p2_ev{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
        const Real rho_ij = eval_qmd_pair_cm_overlap(dx, dy, dz, p1_ev, p2_ev, inv_4Lc, norm_Lc);
        if (rho_ij <= Real(0)) continue;

        PairKinematics kin{};
        const Real w_tot = compute_pair_wtot_fm2(
            unpack_sp(ssp[k1]), v.mass[idx1], p1_ev,
            unpack_sp(ssp[k2]), v.mass[idx2], p2_ev,
            xs_cfg, rxn_cfg, *d_norms, use_med_xs_global, kin);
        const Real prob = w_tot * dt_sub * rho_ij * sub_mult;
        if (prob > l_max_p) l_max_p = prob;
        if (prob > Real(1)) ++l_ovf;

        PhiloxRng prng(seed, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
        if (prng.uniform_real() < prob) {
            const int h = atomicAdd(&s_n_hits, 1);
            if (h < QMD_HIT_MAX) { s_hits[h] = pk; s_hit_w[h] = static_cast<float>(w_tot); }
        }
    }
    if (l_ovf > 0) atomicAdd(&d_stats[5], l_ovf);
    if (l_max_p > Real(0)) portable_atomic_max_double(d_max_prob, static_cast<double>(l_max_p));
    __syncthreads();

    // Step 4: Warp-0 cooperative reaction commits in shared memory (~1-8 hits/substep, 32-wide reduction)
    if (threadIdx.x < 32 && s_n_hits > 0) {
        const int lane = threadIdx.x;
        const int nh = (s_n_hits < QMD_HIT_MAX) ? s_n_hits : QMD_HIT_MAX;
        if (lane == 0) {
            PhiloxRng srng(seed ^ 0x511FFULL, step_tag, static_cast<std::uint64_t>(e));
            for (int k = nh - 1; k > 0; --k) {
                const int j = static_cast<int>(srng.uniform_int(static_cast<std::uint32_t>(k + 1)));
                const std::uint32_t tp = s_hits[k]; s_hits[k] = s_hits[j]; s_hits[j] = tp;
                const float tw = s_hit_w[k]; s_hit_w[k] = s_hit_w[j]; s_hit_w[j] = tw;
            }
        }
        __syncwarp(0xFFFFFFFFU);

        unsigned long long c_el = 0, c_in = 0, c_fm = 0, c_pb = 0;
        const bool use_med_ec = use_med_ec_global;
        const bool use_med_xs = use_med_xs_global;
        constexpr Real EL_MED_MAJ = Real(1.25);

        for (int h = 0; h < nh; ++h) {
            const std::uint32_t pk = s_hits[h];
            const int k1 = static_cast<int>(pk & 0xFFFFU), k2 = static_cast<int>(pk >> 16);
            if (s_busy[k1] || s_busy[k2] || ssp[k1] < 0 || ssp[k2] < 0) continue;

            const int idx1 = base + k1, idx2 = base + k2;
            const std::int16_t ssp1 = ssp[k1], ssp2 = ssp[k2];
            const int id1 = unpack_sp(ssp1), id2 = unpack_sp(ssp2);
            const int spin1 = unpack_spin_sgn(ssp1), spin2 = unpack_spin_sgn(ssp2);
            const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
            const FourVector p1_in{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
            const FourVector p2_in{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
            const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
            if (kin.p_cm <= Real(1.0e-7) || kin.v_moller <= Real(1.0e-7)) continue;

            const Real w_el_vac = rxn_cfg.enable_elastic ? (kin.v_moller * elastic_cross_section_fm2(id1, id2, kin, xs_cfg)) : Real(0);
            const Real w_el = use_med_xs ? (EL_MED_MAJ * w_el_vac) : w_el_vac;
            int inel_ch[24], inel_out3[24], inel_out4[24], n_inel = 0;
            Real inel_w[24];
            const Real w_inel_sum = rxn_cfg.enable_inelastic_2to2
                ? scan_inelastic_2to2_majorants(id1, id2, p1_in, p2_in, kin.sqrt_s,
                                                rxn_cfg.enable_nuclear_clusters, use_med_xs,
                                                rxn_cfg.inelastic_scale, rxn_cfg.inel_model, *d_norms,
                                                inel_ch, inel_out3, inel_out4, inel_w, &n_inel, 24)
                : Real(0);
            int form_res = -1;
            const Real w_form = qmd_single_formation_majorant_fm2(id1, id2, p1_in, p2_in, kin.sqrt_s, rxn_cfg, *d_norms, use_med_xs, form_res);
            const Real w_tot = w_el + w_inel_sum + w_form;
            if (w_tot <= Real(0)) continue;

            PhiloxRng crng(seed ^ 0xA1B2C3ULL, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
            const Real sel = crng.uniform_real() * w_tot;
            const Real x1 = sx[k1], y1 = sy[k1], z1 = sz[k1];
            const Real x2 = sx[k2], y2 = sy[k2], z2 = sz[k2];
            const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
            const Real P2t = Pxt * Pxt + Pyt * Pyt + Pzt * Pzt;
            const Real omega_in = use_med_ec
                ? (p1_in.t + p2_in.t + eval_pair_env_pot_warp(
                      lane, n_e, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
                      id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp))
                : (p1_in.t + p2_in.t);

            int rc = 0;
            if (sel < w_el) {
                Real cos_theta = Real(0), phi = Real(0);
                sample_elastic_angles(id1, id2, kin, xs_cfg, crng, cos_theta, phi);
                FourVector p1_out{}, p2_out{};
                bool ok = true;
                if (use_med_ec) {
                    Real nx = Real(0), ny = Real(0), nz = Real(1);
                    cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
                    Real q_med = kin.p_cm, jac_ratio = Real(1);
                    ok = solve_qmd_2body_warp(
                        lane, n_e, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                        Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in,
                        width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p1_out, p2_out,
                        use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr);
                    if (ok && use_med_xs && crng.uniform_real() * w_el >=
                            eval_2to2_elastic_med_weight(w_el_vac, m1, m2, kin.p_cm, kin.sqrt_s, q_med, jac_ratio)) {
                        ok = false;
                    }
                } else {
                    scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cos_theta, phi, p1_out, p2_out);
                }
                if (ok && pauli_on) {
                    const Real f3 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp1, x1, y1, z1, p1_out.x, p1_out.y, p1_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    const Real f4 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp2, x2, y2, z2, p2_out.x, p2_out.y, p2_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    if (crng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) { if (lane == 0) ++c_pb; ok = false; }
                }
                if (ok) {
                    if (lane == 0) {
                        v.E[idx1] = p1_out.t; v.px[idx1] = p1_out.x; v.py[idx1] = p1_out.y; v.pz[idx1] = p1_out.z;
                        v.E[idx2] = p2_out.t; v.px[idx2] = p2_out.x; v.py[idx2] = p2_out.y; v.pz[idx2] = p2_out.z;
                        v.collided[idx1] = v.collided[idx2] = 1;
                        spx[k1] = static_cast<float>(p1_out.x); spy[k1] = static_cast<float>(p1_out.y); spz[k1] = static_cast<float>(p1_out.z);
                        spx[k2] = static_cast<float>(p2_out.x); spy[k2] = static_cast<float>(p2_out.y); spz[k2] = static_cast<float>(p2_out.z);
                    }
                    rc = 1;
                }
            } else if (sel < w_el + w_inel_sum && n_inel > 0) {
                const Real target = sel - w_el;
                Real acc = Real(0); int chosen = n_inel - 1;
                for (int k = 0; k < n_inel; ++k) { acc += inel_w[k]; if (target <= acc) { chosen = k; break; } }
                const int chosen_ch = inel_ch[chosen];
                const int out3 = inel_out3[chosen], out4 = inel_out4[chosen];
                const SpeciesInfo sp3 = get_species_info(out3), sp4 = get_species_info(out4);
                Real m3 = static_cast<Real>(sp3.pole_mass_gev), m4 = static_cast<Real>(sp4.pole_mass_gev);
                Real s_avail_sqrt = kin.sqrt_s, s_sym_sqrt = kin.sqrt_s;
                bool ok = true;
                Real sigma_sym_med = Real(0);
                if (use_med_xs) {
                    const BinaryInelasticChannel bch = get_inelastic_2to2_channel(chosen_ch);
                    const Real ma0 = static_cast<Real>(get_species_info(bch.a).pole_mass_gev);
                    const Real mb0 = static_cast<Real>(get_species_info(bch.b).pole_mass_gev);
                    const Real mc0 = static_cast<Real>(get_species_info(bch.c).pole_mass_gev);
                    const Real md0 = static_cast<Real>(get_species_info(bch.d).pole_mass_gev);
                    const Real fa = ma0 / (ma0 + mb0), fb = Real(1) - fa;
                    const Real fc = mc0 / (mc0 + md0), fd = Real(1) - fc;
                    const Real u_ab0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, bch.a, x1, y1, z1, fa * Pxt, fa * Pyt, fa * Pzt,
                        bch.b, x2, y2, z2, fb * Pxt, fb * Pyt, fb * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp);
                    const Real u_cd0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, bch.c, x1, y1, z1, fc * Pxt, fc * Pyt, fc * Pzt,
                        bch.d, x2, y2, z2, fd * Pxt, fd * Pyt, fd * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp);
                    const Real e_sym = omega_in - Real(0.5) * (u_ab0 + u_cd0);
                    const Real s_sym2 = e_sym * e_sym - P2t;
                    if (e_sym <= Real(0) || s_sym2 <= Real(0)) ok = false;
                    else {
                        s_sym_sqrt = std::sqrt(s_sym2);
                        sigma_sym_med = inelastic_2to2_sigma_sym_fm2(chosen_ch, s_sym_sqrt, rxn_cfg.inelastic_scale, rxn_cfg.inel_model, *d_norms);
                        if (sigma_sym_med <= Real(0)) ok = false;
                    }
                }
                if (ok && use_med_ec && (sp3.is_excited || sp4.is_excited)) {
                    const Real f3 = m3 / (m3 + m4), f4 = Real(1) - f3;
                    const Real u0 = eval_pair_env_pot_warp(
                        lane, n_e, k1, k2, out3, x1, y1, z1, f3 * Pxt, f3 * Pyt, f3 * Pzt,
                        out4, x2, y2, z2, f4 * Pxt, f4 * Pyt, f4 * Pzt, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp);
                    const Real ek = omega_in - u0 + (use_med_xs ? Real(0.008) : Real(0));
                    const Real s_eff = ek * ek - P2t;
                    if (ek <= Real(0) || s_eff <= Real(0)) ok = false;
                    else s_avail_sqrt = std::sqrt(s_eff);
                }
                if (ok && sp3.is_excited && !sp4.is_excited) {
                    if (s_avail_sqrt <= resonance_min_mass(out3) + m4 + Real(1.0e-5)) ok = false;
                    else m3 = sample_breit_wigner_2to2_mass(out3, s_avail_sqrt, m4, crng);
                } else if (ok && !sp3.is_excited && sp4.is_excited) {
                    if (s_avail_sqrt <= m3 + resonance_min_mass(out4) + Real(1.0e-5)) ok = false;
                    else m4 = sample_breit_wigner_2to2_mass(out4, s_avail_sqrt, m3, crng);
                }
                const Real p_cm_out = ok ? two_body_p_cm(s_avail_sqrt, m3, m4) : Real(0);
                if (ok && !use_med_ec && p_cm_out <= Real(0)) ok = false;
                FourVector p3_out{}, p4_out{};
                if (ok) {
                    Real cos_theta = Real(0), phi = Real(0);
                    sample_inelastic_angles(chosen_ch, s_sym_sqrt, rxn_cfg.inel_model, xs_cfg.angular_mode, crng, cos_theta, phi);
                    if (use_med_ec) {
                        Real nx = Real(0), ny = Real(0), nz = Real(1);
                        cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cos_theta, phi, nx, ny, nz);
                        Real q_med = p_cm_out, jac_ratio = Real(1);
                        ok = solve_qmd_2body_warp(
                            lane, n_e, k1, k2, out3, m3, x1, y1, z1, out4, m4, x2, y2, z2,
                            Pxt, Pyt, Pzt, nx, ny, nz,
                            p_cm_out, omega_in, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p3_out, p4_out,
                            use_med_xs ? &q_med : nullptr, use_med_xs ? &jac_ratio : nullptr);
                        if (ok && use_med_xs && crng.uniform_real() * inel_w[chosen] >=
                                eval_2to2_inel_med_weight(out3, out4, m3, m4, p1_in.t, p2_in.t, s_avail_sqrt,
                                                          p_cm_out, q_med, jac_ratio, sigma_sym_med, *d_norms)) {
                            ok = false;
                        }
                    } else {
                        scatter_general_2to2(p1_in, p2_in, kin.sqrt_s, m3, m4, p_cm_out, cos_theta, phi, p3_out, p4_out);
                    }
                }
                const std::int16_t ssp_out3 = pack_ssp(out3, spin1), ssp_out4 = pack_ssp(out4, spin2);
                if (ok && pauli_on) {
                    const Real f3 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp_out3, x1, y1, z1, p3_out.x, p3_out.y, p3_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    const Real f4 = eval_wigner_pauli_warp(lane, n_e, k1, k2, ssp_out4, x2, y2, z2, p4_out.x, p4_out.y, p4_out.z,
                                                           width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, eos.lorentz_wavepackets, antisym_on);
                    if (crng.uniform_real() >= (Real(1) - f3) * (Real(1) - f4)) { if (lane == 0) ++c_pb; ok = false; }
                }
                if (ok) {
                    if (lane == 0) {
                        v.species[idx1] = out3; v.mass[idx1] = m3;
                        v.E[idx1] = p3_out.t; v.px[idx1] = p3_out.x; v.py[idx1] = p3_out.y; v.pz[idx1] = p3_out.z;
                        v.species[idx2] = out4; v.mass[idx2] = m4;
                        v.E[idx2] = p4_out.t; v.px[idx2] = p4_out.x; v.py[idx2] = p4_out.y; v.pz[idx2] = p4_out.z;
                        v.collided[idx1] = v.collided[idx2] = 2;
                        ssp[k1] = ssp_out3; ssp[k2] = ssp_out4;
                        spx[k1] = static_cast<float>(p3_out.x); spy[k1] = static_cast<float>(p3_out.y); spz[k1] = static_cast<float>(p3_out.z);
                        spx[k2] = static_cast<float>(p4_out.x); spy[k2] = static_cast<float>(p4_out.y); spz[k2] = static_cast<float>(p4_out.z);
                    }
                    rc = 2;
                }
            } else if (form_res >= 0 && w_form > Real(0)) {
                const SpeciesInfo sp1 = get_species_info(id1), sp2 = get_species_info(id2);
                Real rx = x1, ry = y1, rz = z1;
                if (sp1.baryon_num == 0 && sp2.baryon_num > 0) { rx = x2; ry = y2; rz = z2; }
                else if (sp1.baryon_num > 0 && sp2.baryon_num > 0) {
                    const Real es = p1_in.t + p2_in.t;
                    rx = (p1_in.t * x1 + p2_in.t * x2) / es; ry = (p1_in.t * y1 + p2_in.t * y2) / es; rz = (p1_in.t * z1 + p2_in.t * z2) / es;
                }
                const Real E_R = use_med_ec
                    ? (omega_in - eval_pair_env_pot_warp(
                          lane, n_e, k1, k2, form_res, rx, ry, rz, Pxt, Pyt, Pzt,
                          -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0),
                          width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp))
                    : (p1_in.t + p2_in.t);
                const Real m_R_sq = E_R * E_R - P2t;
                const Real m_th = resonance_min_mass(form_res) + Real(1.0e-5);
                if (E_R > Real(0) && m_R_sq > m_th * m_th) {
                    const Real m_R_formed = std::sqrt(m_R_sq);
                    bool ok_fm = true;
                    if (use_med_xs) {
                        const Real w_form_med = formation_in_medium_vmoller_sigma_fm2(
                            id1, id2, p1_in, p2_in, kin.sqrt_s, m_R_formed, form_res, *d_norms);
                        if (crng.uniform_real() * w_form >= w_form_med) ok_fm = false;
                    }
                    if (ok_fm) {
                        if (lane == 0) {
                            v.species[idx1] = form_res; v.mass[idx1] = m_R_formed;
                            v.E[idx1] = E_R; v.px[idx1] = Pxt; v.py[idx1] = Pyt; v.pz[idx1] = Pzt;
                            v.x[idx1] = rx; v.y[idx1] = ry; v.z[idx1] = rz;
                            v.collided[idx1] = 3;
                            v.ever_dense[idx1] = (v.ever_dense[idx1] || v.ever_dense[idx2]) ? 1 : 0;
                            v.active[idx2] = 0;
                            ssp[k1] = pack_ssp(form_res, spin1); ssp[k2] = -1;
                            sx[k1] = static_cast<float>(rx); sy[k1] = static_cast<float>(ry); sz[k1] = static_cast<float>(rz);
                            spx[k1] = static_cast<float>(Pxt); spy[k1] = static_cast<float>(Pyt); spz[k1] = static_cast<float>(Pzt);
                        }
                        rc = 3;
                    }
                }
            }
            if (rc > 0 && lane == 0) {
                s_busy[k1] = s_busy[k2] = 1;
                if (rc == 1) ++c_el; else if (rc == 2) ++c_in; else if (rc == 3) ++c_fm;
            }
            __syncwarp(0xFFFFFFFFU);
        }
        if (lane == 0) {
            if (c_el > 0) atomicAdd(&d_stats[1], c_el);
            if (c_in > 0) atomicAdd(&d_stats[2], c_in);
            if (c_fm > 0) atomicAdd(&d_stats[3], c_fm);
            if (c_pb > 0) atomicAdd(&d_stats[6], c_pb);
        }
    }

    // Step 5: 8-Warp parallel CoMD screening + Warp-0 det(B)-ascending fermion exchange pass (Papa et al., PRC 64, 024612)
    if (antisym_on && pauli_on && rxn_cfg.enable_elastic && ((step_tag & 15ULL) == 0ULL) && n_e >= 2) {
        __syncthreads();
        const int n_co = (n_e < QMD_SHMEM_MAX) ? n_e : QMD_SHMEM_MAX;
        if (threadIdx.x == 0) {
            s_n_hits = 0;
            int co_off0 = 0, co_st0 = 1;
            if (n_co > 1) {
                PhiloxRng cr(seed ^ 0xC04D55ULL, step_tag, static_cast<std::uint64_t>(e));
                co_off0 = static_cast<int>(cr.uniform_int(static_cast<std::uint32_t>(n_co)));
                co_st0 = static_cast<int>(cr.uniform_int(static_cast<std::uint32_t>(n_co - 1))) + 1;
                for (int tr = 0; tr < n_co; ++tr) {
                    int a = co_st0, b = n_co;
                    while (b != 0) { const int t = a % b; a = b; b = t; }
                    if (a == 1) break;
                    co_st0 = (co_st0 % (n_co - 1)) + 1;
                }
            }
            s_n_live = co_off0;
            s_n_close = co_st0;
        }
        __syncthreads();

        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int co_off = s_n_live, co_st = s_n_close;
        const int max_chk = (n_co < 96) ? n_co : 96;
        const float fmax_co = static_cast<float>(comd_f_max);
        const float pauli_Lf = (static_cast<float>(width_L) > 2.15f) ? static_cast<float>(width_L) : 2.15f;
        const float L_efff = 2.0f * pauli_Lf;
        const float inv_4Lp = 1.0f / (4.0f * L_efff);
        const float L_hb2 = L_efff / static_cast<float>(phys::HBARC * phys::HBARC);

        // Phase 5a: All 8 warps screen candidate nucleons in parallel for Pauli overlap violations
        for (int it = warp_id; it < max_chk; it += (TPB / 32)) {
            const int k1 = static_cast<int>((static_cast<std::uint64_t>(co_off) +
                           static_cast<std::uint64_t>(it) * static_cast<std::uint64_t>(co_st)) % static_cast<std::uint64_t>(n_co));
            if (s_busy[k1] || ssp[k1] < 0) continue;
            const std::int16_t ssp1 = ssp[k1];
            const int id1 = unpack_sp(ssp1);
            if (id1 != PROTON && id1 != NEUTRON) continue;
            int k2 = -1;
            const float f1_pre = eval_comd_overlap_warp(
                lane, n_co, k1, -1, ssp1, sx[k1], sy[k1], sz[k1], spx[k1], spy[k1], spz[k1],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[base + k1],
                eos.lorentz_wavepackets, &k2);
            if (lane == 0 && f1_pre > fmax_co && k2 >= 0 && !s_busy[k2] && ssp[k2] >= 0) {
                const int slot = atomicAdd(&s_n_hits, 1);
                if (slot < 24) {
                    s_hits[slot] = static_cast<std::uint32_t>(k1) | (static_cast<std::uint32_t>(k2) << 16);
                }
            }
        }
        __syncthreads();

        // Phase 5b: Warp 0 commits conflict-free energy-conserving rotations on screened violators
        const int n_viol = (s_n_hits < 24) ? s_n_hits : 24;
        for (int it = 0; threadIdx.x < 32 && it < n_viol; ++it) {
            const int k1 = static_cast<int>(s_hits[it] & 0xFFFFU);
            const int k2 = static_cast<int>(s_hits[it] >> 16);
            if (s_busy[k1] || s_busy[k2] || ssp[k1] < 0 || ssp[k2] < 0) continue;
            const std::int16_t ssp1 = ssp[k1];
            const int id1 = unpack_sp(ssp1);
            if (id1 != PROTON && id1 != NEUTRON) continue;
            const int idx1 = base + k1;
            const float f1_old = eval_comd_overlap_warp(
                lane, n_co, k1, -1, ssp1, sx[k1], sy[k1], sz[k1], spx[k1], spy[k1], spz[k1],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[idx1],
                eos.lorentz_wavepackets, nullptr);
            if (f1_old <= fmax_co) continue;

            const std::int16_t ssp2 = ssp[k2];
            const int id2 = unpack_sp(ssp2);
            if (id2 != PROTON && id2 != NEUTRON) continue;
            const int idx2 = base + k2;
            const float f2_old = eval_comd_overlap_warp(
                lane, n_co, k2, -1, ssp2, sx[k2], sy[k2], sz[k2], spx[k2], spy[k2], spz[k2],
                width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, v.collided[idx2],
                eos.lorentz_wavepackets, nullptr);
            const Real m1 = v.mass[idx1], m2 = v.mass[idx2];
            const FourVector p1_in{v.E[idx1], static_cast<Real>(spx[k1]), static_cast<Real>(spy[k1]), static_cast<Real>(spz[k1])};
            const FourVector p2_in{v.E[idx2], static_cast<Real>(spx[k2]), static_cast<Real>(spy[k2]), static_cast<Real>(spz[k2])};
            const PairKinematics kin = compute_pair_kinematics(p1_in, m1, p2_in, m2);
            if (kin.p_cm <= Real(1.0e-6)) continue;

            const Real x1 = sx[k1], y1 = sy[k1], z1 = sz[k1], x2 = sx[k2], y2 = sy[k2], z2 = sz[k2];
            const Real Pxt = p1_in.x + p2_in.x, Pyt = p1_in.y + p2_in.y, Pzt = p1_in.z + p2_in.z;
            const Real omega_in = use_med_ec_global
                ? (p1_in.t + p2_in.t + eval_pair_env_pot_warp(
                      lane, n_co, k1, k2, id1, x1, y1, z1, p1_in.x, p1_in.y, p1_in.z,
                      id2, x2, y2, z2, p2_in.x, p2_in.y, p2_in.z, width_L, eos, gcfg, sx, sy, sz, spx, spy, spz, ssp))
                : (p1_in.t + p2_in.t);
            const float dx12 = static_cast<float>(min_image_delta(x1 - x2, lx, gcfg.boundary));
            const float dy12 = static_cast<float>(min_image_delta(y1 - y2, ly, gcfg.boundary));
            const float dz12 = static_cast<float>(min_image_delta(z1 - z2, lz, gcfg.boundary));
            float r2_12 = dx12 * dx12 + dy12 * dy12 + dz12 * dz12;
            if (eos.lorentz_wavepackets) {
                const float inv_es = 1.0f / static_cast<float>(p1_in.t + p2_in.t);
                const float bx = static_cast<float>(Pxt) * inv_es, by = static_cast<float>(Pyt) * inv_es, bz = static_cast<float>(Pzt) * inv_es;
                const float b2 = bx * bx + by * by + bz * bz;
                const float br = bx * dx12 + by * dy12 + bz * dz12;
                r2_12 += (br * br) / ((b2 < 0.995f) ? (1.0f - b2) : 0.005f);
            }

            PhiloxRng erng(seed ^ 0xE7C4A9ULL, step_tag,
                           (static_cast<std::uint64_t>(e) << 32) | static_cast<std::uint32_t>((k1 << 16) | k2));
            for (int tr = 0; tr < 4; ++tr) {
                const Real cth = Real(1) - Real(2) * erng.uniform_real();
                const Real phi = static_cast<Real>(phys::TWO_PI) * erng.uniform_real();
                FourVector p1_try{}, p2_try{};
                bool ok = true;
                if (use_med_ec_global) {
                    Real nx = Real(0), ny = Real(0), nz = Real(1);
                    cm_rotated_unit_dir(p1_in, p2_in, kin.sqrt_s, cth, phi, nx, ny, nz);
                    ok = solve_qmd_2body_warp(lane, n_co, k1, k2, id1, m1, x1, y1, z1, id2, m2, x2, y2, z2,
                                              Pxt, Pyt, Pzt, nx, ny, nz, kin.p_cm, omega_in, width_L, eos, gcfg,
                                              sx, sy, sz, spx, spy, spz, ssp, s_wa, s_wb, p1_try, p2_try);
                } else {
                    scatter_elastic_2to2(p1_in, m1, p2_in, m2, kin, cth, phi, p1_try, p2_try);
                }
                if (!ok) continue;
                const float dpx = static_cast<float>(p1_try.x - p2_try.x);
                const float dpy = static_cast<float>(p1_try.y - p2_try.y);
                const float dpz = static_cast<float>(p1_try.z - p2_try.z);
                float p2_12 = dpx * dpx + dpy * dpy + dpz * dpz;
                if (eos.lorentz_wavepackets) {
                    const float dE = static_cast<float>(p1_try.t - p2_try.t);
                    if (p2_12 > dE * dE) p2_12 -= dE * dE;
                }
                const float ov12 = (ssp2 == ssp1) ? expf(-r2_12 * inv_4Lp - p2_12 * L_hb2) : 0.0f;
                const float f1_new = ov12 + eval_comd_overlap_warp(
                    lane, n_co, k1, k2, ssp1, sx[k1], sy[k1], sz[k1],
                    static_cast<float>(p1_try.x), static_cast<float>(p1_try.y), static_cast<float>(p1_try.z),
                    width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, 0, eos.lorentz_wavepackets, nullptr);
                const float f2_new = ov12 + eval_comd_overlap_warp(
                    lane, n_co, k1, k2, ssp2, sx[k2], sy[k2], sz[k2],
                    static_cast<float>(p2_try.x), static_cast<float>(p2_try.y), static_cast<float>(p2_try.z),
                    width_L, gcfg, sx, sy, sz, spx, spy, spz, ssp, s_busy, v.collided, base, 0, eos.lorentz_wavepackets, nullptr);
                if (f1_new + f2_new < f1_old + f2_old - 1.0e-4f && fmaxf(f1_new, f2_new) <= fmaxf(f1_old, f2_old)) {
                    if (lane == 0) {
                        v.E[idx1] = p1_try.t; v.px[idx1] = p1_try.x; v.py[idx1] = p1_try.y; v.pz[idx1] = p1_try.z;
                        v.E[idx2] = p2_try.t; v.px[idx2] = p2_try.x; v.py[idx2] = p2_try.y; v.pz[idx2] = p2_try.z;
                        spx[k1] = static_cast<float>(p1_try.x); spy[k1] = static_cast<float>(p1_try.y); spz[k1] = static_cast<float>(p1_try.z);
                        spx[k2] = static_cast<float>(p2_try.x); spy[k2] = static_cast<float>(p2_try.y); spz[k2] = static_cast<float>(p2_try.z);
                        s_busy[k1] = s_busy[k2] = 1;
                    }
                    __syncwarp(0xFFFFFFFFU);
                    break;
                }
            }
        }
    }
}

// Deposit QMD ensemble baryons with canonical effective-mass velocity onto symmetric quasiparticle HCGF grid
__global__ void deposit_qmd_hcgf_cic_kernel(QmdEnsembleView v, GridConfig gcfg, int nc, float inv_ev_dV,
                                            bool use_p_vel, float* d_raw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx]) return;

    const int sp_id = v.species[idx];
    const SpeciesInfo sp = get_species_info(sp_id);
    if (sp.baryon_num <= 0) return;

    int c8[8]; float w8[8];
    if (!mf_detail::cic_stencil_8(static_cast<float>(v.x[idx]), static_cast<float>(v.y[idx]),
                                  static_cast<float>(v.z[idx]), gcfg, c8, w8)) return;

    const float px = static_cast<float>(v.px[idx]), py = static_cast<float>(v.py[idx]), pz = static_cast<float>(v.pz[idx]);
    const float m_gs = is_delta(sp_id) ? static_cast<float>(phys::MASS_NUCLEON_AVG)
                                       : static_cast<float>(v.mass[idx]);
    const float E_gs = sqrtf(m_gs * m_gs + px * px + py * py + pz * pz);
    const float inv_E_gs = 1.0f / E_gs;
    float vx = px * inv_E_gs, vy = py * inv_E_gs, vz = pz * inv_E_gs;
    if (use_p_vel) {
        const float inv_E_adv = 1.0f / static_cast<float>(v.E[idx]);
        vx += static_cast<float>(v.vx[idx]) - px * inv_E_adv;
        vy += static_cast<float>(v.vy[idx]) - py * inv_E_adv;
        vz += static_cast<float>(v.vz[idx]) - pz * inv_E_adv;
        const float v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > 0.9980f) {
            const float sc = 0.9990f / sqrtf(v2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    const float B = static_cast<float>(sp.baryon_num);
    const float Q = is_delta(sp_id) ? ((1.0f + static_cast<float>(sp.charge)) / 3.0f) : static_cast<float>(sp.charge);
    const float t0x = 0.5f * (px + E_gs * vx), t0y = 0.5f * (py + E_gs * vy), t0z = 0.5f * (pz + E_gs * vz);
    const float txy = 0.5f * (px * vy + vx * py), txz = 0.5f * (px * vz + vx * pz), tyz = 0.5f * (py * vz + vy * pz);

    const float v_nuc = static_cast<float>(v.v_nuc[idx]);
    const float vals[20] = {
        E_gs, t0x, t0y, t0z, px * vx, txy, txz, py * vy, tyz, pz * vz,
        E_gs, B * v_nuc, B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
    };
    for (int m = 0; m < 8; ++m) {
        const float w = w8[m] * inv_ev_dV;
        const int c = c8[m];
        for (int f = 0; f < 20; ++f) atomicAdd(&d_raw[f * nc + c], w * vals[f]);
    }
}

__global__ void finalize_qmd_hcgf_kernel(const float* __restrict__ d_raw, float* d_out, int nc, QmdEosParams eos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    float T00 = d_raw[0 * nc + c], t0x = d_raw[1 * nc + c], t0y = d_raw[2 * nc + c], t0z = d_raw[3 * nc + c];
    float txx = d_raw[4 * nc + c], txy = d_raw[5 * nc + c], txz = d_raw[6 * nc + c];
    float tyy = d_raw[7 * nc + c], tyz = d_raw[8 * nc + c], tzz = d_raw[9 * nc + c];
    const float T00_kin = d_raw[10 * nc + c], jv0 = d_raw[11 * nc + c];
    const float jb0 = d_raw[12 * nc + c], jbx = d_raw[13 * nc + c], jby = d_raw[14 * nc + c], jbz = d_raw[15 * nc + c];
    const float jq0 = d_raw[16 * nc + c], jqx = d_raw[17 * nc + c], jqy = d_raw[18 * nc + c], jqz = d_raw[19 * nc + c];

    float nb_e = 0.0f, eps_e = 0.0f, P_e = 0.0f, vx_e = 0.0f, vy_e = 0.0f, vz_e = 0.0f;
    hcgf_detail::eval_eckart_frame(jb0, jbx, jby, jbz, T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
                                   nb_e, eps_e, P_e, vx_e, vy_e, vz_e);
    float pkin_star[6] = {};
    if (nb_e > 1.0e-12f) {
        hcgf_detail::project_stress_to_rest_frame(vx_e, vy_e, vz_e, T00_kin, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz, pkin_star);
        if (eos.enabled) {
            // Exact covariant MD+Skyrme interaction tensor: T_int^{mu nu} = (V_int* + P_int*) u_E^mu u_E^nu - P_int* eta^{mu nu}
            const float v_bar = jv0 / fmaxf(jb0, 1.0e-12f);
            const float v_int = fmaxf(0.50f * nb_e * static_cast<float>(phys::MASS_NUCLEON_AVG) - eps_e, nb_e * v_bar);
            const float sig = static_cast<float>(eos.sigma_exp);
            const float rho0 = static_cast<float>(eos.rho0_fm3);
            const float p_sk_corr = ((sig - 1.0f) / (sig + 1.0f)) * static_cast<float>(eos.B_sk_gev) * rho0 *
                                    powf(nb_e / rho0, sig + 1.0f);
            const float p_int = (nb_e * v_bar) + p_sk_corr;
            const float w_int = v_int + p_int;
            const float u0 = 1.0f / sqrtf(fmaxf(1.0e-3f, 1.0f - (vx_e * vx_e + vy_e * vy_e + vz_e * vz_e)));
            const float ux = u0 * vx_e, uy = u0 * vy_e, uz = u0 * vz_e;
            T00 += w_int * u0 * u0 - p_int;
            t0x += w_int * u0 * ux; t0y += w_int * u0 * uy; t0z += w_int * u0 * uz;
            txx += w_int * ux * ux + p_int; txy += w_int * ux * uy; txz += w_int * ux * uz;
            tyy += w_int * uy * uy + p_int; tyz += w_int * uy * uz; tzz += w_int * uz * uz + p_int;
            eps_e += v_int;
            P_e += p_int;
        }
    }
    const float vals[24] = {
        T00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
        jb0, jbx, jby, jbz, jq0, jqx, jqy, jqz,
        eps_e, P_e, nb_e, vx_e, vy_e, vz_e
    };
    for (int f = 0; f < 24; ++f) d_out[f * nc + c] = vals[f];
    for (int s = 0; s < 6; ++s)  d_out[(24 + s) * nc + c] = pkin_star[s];
}

__global__ void mark_qmd_ever_dense_kernel(QmdEnsembleView v, GridConfig gcfg, int nc,
                                           const float* __restrict__ d_nb, float n_fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = v.n_events * v.stride;
    if (idx >= tot) return;
    const int e = idx / v.stride, k = idx % v.stride;
    if (k >= v.event_cnt[e] || !v.active[idx] || v.ever_dense[idx]) return;
    if (get_species_info(v.species[idx]).baryon_num <= 0) return;

    const int c = fo_detail::open_grid_cell(v.x[idx], v.y[idx], v.z[idx], gcfg);
    if (c >= 0 && c < nc && d_nb[c] >= n_fr) v.ever_dense[idx] = 1;
}
#endif

}  // namespace qmd_detail

class QmdEnsemble {
public:
    QmdEnsemble(const QmdConfig& cfg, const QmdEosParams& eos,
                const CrossSectionConfig& xs_cfg, const ReactionConfig& rxn_cfg,
                const GridConfig& gcfg)
        : cfg_(cfg), eos_(eos), xs_cfg_(xs_cfg), rxn_cfg_(rxn_cfg), gcfg_(gcfg) {
        rxn_cfg_.norms = compute_spectral_norm_table();
        d_norms_.resize(1);
        d_norms_.copy_from_host(&rxn_cfg_.norms, 1);
        d_stats_.resize(7);
        d_stats_.zero();
        d_max_prob_.resize(1);
        d_max_prob_.zero();
        allocate(cfg_.n_events, cfg_.slot_stride);
    }

    // Initialize M_ev independent QMD heavy-ion collision events (aligned Psi_RP = 0)
    void init_heavy_ion(int A_nuc, int Z_nuc, double elab_kin_amev, double impact_b_fm, double& out_y_cm_beam) {
        using namespace phys;
        const double E_lab = MASS_NUCLEON_AVG + elab_kin_amev * MEV_TO_GEV;
        const double p_lab = std::sqrt(E_lab * E_lab - MASS_NUCLEON_AVG * MASS_NUCLEON_AVG);
        out_y_cm_beam = 0.25 * std::log((E_lab + p_lab) / (E_lab - p_lab));

        const double beta_cm = std::tanh(out_y_cm_beam), gamma_cm = std::cosh(out_y_cm_beam);
        const double R_0 = 1.12 * std::cbrt(static_cast<double>(A_nuc));
        const double R_ws = std::max(1.2, std::sqrt(std::max(1.44, R_0 * R_0 - 7.5 * cfg_.width_L_fm2)));
        const double a_ws = 0.48, r_max = R_ws + 6.0 * a_ws;
        const double z0 = R_0 + 2.5;
        const double d_min_eff = std::min(cfg_.min_init_dist_fm, 1.38 * std::sqrt(std::max(0.10, cfg_.width_L_fm2)));
        const double dmin2 = d_min_eff * d_min_eff;
        const double inv_4L = 1.0 / (4.0 * cfg_.width_L_fm2);
        const double norm_L = 1.0 / std::pow(4.0 * PI * cfg_.width_L_fm2, 1.5);

        const int n_ev = cfg_.n_events, stride = cfg_.slot_stride;
        std::vector<int> h_cnt(n_ev, 2 * A_nuc);
        std::vector<HostParticle> staged(static_cast<std::size_t>(n_ev * stride));

        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int nw = (n_ev >= 16 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, n_ev)) : 1;

        auto build_events = [&](int e0, int e1) {
            std::vector<HostParticle> nuc(A_nuc);
            for (int e = e0; e < e1; ++e) {
                HostParticle* ev_out = staged.data() + static_cast<std::size_t>(e * stride);
                for (int side = 0; side < 2; ++side) {
                    PhiloxRng rng(cfg_.seed, 7000ULL + static_cast<std::uint64_t>(e), static_cast<std::uint64_t>(side));
                    double sx = 0.0, sy = 0.0, sz = 0.0;
                    for (int i = 0; i < A_nuc; ++i) {
                        const bool is_p = (i < Z_nuc);
                        double x = 0.0, y = 0.0, z = 0.0;
                        for (int tr = 0; tr < 200; ++tr) {
                            const double r = r_max * rng.uniform();
                            const double ws = 1.0 / (1.0 + std::exp((r - R_ws) / a_ws));
                            if (rng.uniform() >= (r * r / (r_max * r_max)) * ws * 2.4) continue;
                            const double cth = 1.0 - 2.0 * rng.uniform();
                            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                            const double phi = TWO_PI * rng.uniform();
                            x = r * sth * std::cos(phi); y = r * sth * std::sin(phi); z = r * cth;
                            bool ok = (tr > 160);
                            if (!ok) {
                                ok = true;
                                for (int j = 0; j < i; ++j) {
                                    const double dx = x - nuc[j].x, dy = y - nuc[j].y, dz = z - nuc[j].z;
                                    if (dx * dx + dy * dy + dz * dz < dmin2) { ok = false; break; }
                                }
                            }
                            if (ok) break;
                        }
                        nuc[i] = HostParticle{};
                        nuc[i].x = x; nuc[i].y = y; nuc[i].z = z;
                        nuc[i].species = is_p ? PROTON : NEUTRON;
                        nuc[i].mass = get_species_info(nuc[i].species).pole_mass_gev;
                        sx += x; sy += y; sz += z;
                    }
                    const double inv_A = 1.0 / A_nuc;
                    for (int i = 0; i < A_nuc; ++i) {
                        nuc[i].x -= sx * inv_A; nuc[i].y -= sy * inv_A; nuc[i].z -= sz * inv_A;
                    }

                    // Local Thomas-Fermi momentum from each nucleon's actual QMD Gaussian overlap density
                    double spx = 0.0, spy = 0.0, spz = 0.0;
                    for (int i = 0; i < A_nuc; ++i) {
                        double rho_iso = 0.0;
                        for (int j = 0; j < A_nuc; ++j) {
                            if (j == i || nuc[j].species != nuc[i].species) continue;
                            const double dx = nuc[i].x - nuc[j].x, dy = nuc[i].y - nuc[j].y, dz = nuc[i].z - nuc[j].z;
                            rho_iso += norm_L * std::exp(-(dx * dx + dy * dy + dz * dz) * inv_4L);
                        }
                        const double pF = HBARC * std::cbrt(3.0 * PI * PI * std::min(0.10, rho_iso));
                        const double pmag = pF * std::cbrt(rng.uniform());
                        const double cth = 1.0 - 2.0 * rng.uniform();
                        const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                        const double phi = TWO_PI * rng.uniform();
                        nuc[i].px = pmag * sth * std::cos(phi);
                        nuc[i].py = pmag * sth * std::sin(phi);
                        nuc[i].pz = pmag * cth;
                        spx += nuc[i].px; spy += nuc[i].py; spz += nuc[i].pz;
                    }

                    const double x_sh = (side == 0) ? (+0.5 * impact_b_fm) : (-0.5 * impact_b_fm);
                    const double z_sh = (side == 0) ? (-z0) : (+z0);
                    const double bz = (side == 0) ? (+beta_cm) : (-beta_cm);
                    for (int i = 0; i < A_nuc; ++i) {
                        HostParticle hp = nuc[i];
                        hp.x += x_sh;
                        hp.z = hp.z / gamma_cm + z_sh;
                        const double px0 = hp.px - spx * inv_A, py0 = hp.py - spy * inv_A, pz0 = hp.pz - spz * inv_A;
                        const double E0 = std::sqrt(hp.mass * hp.mass + px0 * px0 + py0 * py0 + pz0 * pz0);
                        const FourVector pl = lorentz_boost_from_cm(hp.mass, E0, px0, py0, pz0, 0.0, 0.0, bz, gamma_cm);
                        hp.E = pl.t; hp.px = pl.x; hp.py = pl.y; hp.pz = pl.z;
                        hp.collided = (side == 0) ? -1 : -2;
                        ev_out[side * A_nuc + i] = hp;
                    }
                }
                // Enforce exact zero CM 3-momentum in every individual QMD event
                double tpx = 0.0, tpy = 0.0, tpz = 0.0;
                for (int i = 0; i < 2 * A_nuc; ++i) { tpx += ev_out[i].px; tpy += ev_out[i].py; tpz += ev_out[i].pz; }
                const double inv_tot = 1.0 / (2 * A_nuc);
                for (int i = 0; i < 2 * A_nuc; ++i) {
                    ev_out[i].px -= tpx * inv_tot; ev_out[i].py -= tpy * inv_tot; ev_out[i].pz -= tpz * inv_tot;
                    ev_out[i].E = std::sqrt(ev_out[i].mass * ev_out[i].mass +
                                            ev_out[i].px * ev_out[i].px + ev_out[i].py * ev_out[i].py + ev_out[i].pz * ev_out[i].pz);
                }
            }
        };

        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) pool.emplace_back(build_events, (w * n_ev) / nw, ((w + 1) * n_ev) / nw);
            for (auto& th : pool) th.join();
        } else {
            build_events(0, n_ev);
        }
        upload_events(h_cnt, staged);
        refresh_potentials();
        reset_conservation_baseline();
    }

    // Upload custom per-event particle lists (for box, spinodal, or analytical unit tests)
    void upload_event_lists(const std::vector<std::vector<HostParticle>>& events) {
        const int n_ev = static_cast<int>(events.size());
        cfg_.n_events = n_ev;
        int max_n = 16;
        for (const auto& ev : events) max_n = std::max(max_n, static_cast<int>(ev.size()));
        if (max_n + 64 > cfg_.slot_stride) cfg_.slot_stride = std::min(qmd_detail::QMD_SHMEM_MAX, max_n + 128);
        allocate(cfg_.n_events, cfg_.slot_stride);

        std::vector<int> h_cnt(n_ev, 0);
        std::vector<HostParticle> staged(static_cast<std::size_t>(n_ev * cfg_.slot_stride));
        for (int e = 0; e < n_ev; ++e) {
            h_cnt[e] = std::min(cfg_.slot_stride, static_cast<int>(events[e].size()));
            for (int k = 0; k < h_cnt[e]; ++k) staged[e * cfg_.slot_stride + k] = events[e][k];
        }
        upload_events(h_cnt, staged);
        refresh_potentials();
        reset_conservation_baseline();
    }

    void refresh_potentials() {
        QmdEnsembleView v = view();
#if TRANSPORT_HAS_CUDA
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(
            v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        CUDA_CHECK(cudaGetLastError());
#else
        parallel_events([&](int e) { qmd_detail::eval_event_forces_host(v, e, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_); });
#endif
    }

    // Symplectic Strang-split QMD step: half-propagate -> substeps (decays + collisions) -> half-propagate
    void step() {
        const Real half_dt = static_cast<Real>(0.5 * cfg_.dt_fm);
        const int n_sub = std::max(1, cfg_.collision_substeps);
        const Real dt_sub = static_cast<Real>(cfg_.dt_fm / n_sub);

        propagate_hamiltonian(half_dt);
        for (int sub = 0; sub < n_sub; ++sub) {
            run_collisions_and_decays(dt_sub, step_counter_ * 16ULL + static_cast<std::uint64_t>(sub));
        }
        if (n_sub > 0 && eos_.is_active()) refresh_potentials();
        propagate_hamiltonian(half_dt);
        ++step_counter_;
    }

    // Coarse-grain the entire M_ev QMD ensemble onto a 24-field Eulerian HCGF T^munu snapshot
    const HcgfGridSnapshot& compute_hcgf_snapshot(bool full_24_fields, double mark_dense_nfr = -1.0) {
        const int nc = gcfg_.num_cells();
        if (nc <= 0) return snap_;
#if TRANSPORT_HAS_CUDA
        if (d_cg_raw_.size() != static_cast<std::size_t>(20 * nc)) {
            d_cg_raw_.resize(static_cast<std::size_t>(20 * nc));
            d_cg_tmp_.resize(static_cast<std::size_t>(20 * nc));
            d_cg_out_.resize(static_cast<std::size_t>(30 * nc));
        }
        for (int f = 0; f < 24; ++f) {
            if (full_24_fields || f == 10 || f == 14 || f >= 18) snap_.fields[f].resize(static_cast<std::size_t>(nc));
        }
        for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s].resize(static_cast<std::size_t>(nc));

        d_cg_raw_.zero();
        constexpr int TPB = 256;
        const int tot = cfg_.n_events * cfg_.slot_stride;
        const float inv_ev_dV = static_cast<float>(1.0 / (static_cast<double>(cfg_.n_events) * gcfg_.cell_volume_fm3()));
        QmdEnsembleView v = view();

        qmd_detail::deposit_qmd_hcgf_cic_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(
            v, gcfg_, nc, inv_ev_dV, eos_.has_p_dep_velocity(), d_cg_raw_.data());
        const int b20 = (20 * nc + TPB - 1) / TPB;
        const float* cur_raw = d_cg_raw_.data();
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_cg_raw_.data(), d_cg_tmp_.data(), nc, 20, 0, gcfg_);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_cg_tmp_.data(), d_cg_raw_.data(), nc, 20, 1, gcfg_);
            hcgf_detail::smooth_hcgf_batch_kernel<<<b20, TPB>>>(d_cg_raw_.data(), d_cg_tmp_.data(), nc, 20, 2, gcfg_);
            d_cg_raw_.swap(d_cg_tmp_);
            cur_raw = d_cg_raw_.data();
        }
        qmd_detail::finalize_qmd_hcgf_kernel<<<(nc + TPB - 1) / TPB, TPB>>>(cur_raw, d_cg_out_.data(), nc, eos_);
        if (mark_dense_nfr > 0.0) {
            qmd_detail::mark_qmd_ever_dense_kernel<<<(tot + TPB - 1) / TPB, TPB>>>(
                v, gcfg_, nc, d_cg_out_.data() + 20 * nc, static_cast<float>(mark_dense_nfr));
        }
        CUDA_CHECK(cudaGetLastError());

        const std::size_t bytes = static_cast<std::size_t>(nc) * sizeof(float);
        for (int f = 0; f < 24; ++f) {
            if (!snap_.fields[f].empty())
                CUDA_CHECK(cudaMemcpy(snap_.fields[f].data(), d_cg_out_.data() + f * nc, bytes, cudaMemcpyDeviceToHost));
        }
        for (int s = 0; s < 6; ++s) {
            CUDA_CHECK(cudaMemcpy(snap_.pkin_eckart[s].data(), d_cg_out_.data() + (24 + s) * nc, bytes, cudaMemcpyDeviceToHost));
        }
        if (mark_dense_nfr > 0.0 && !has_halo_snapshot_) capture_halo_complement(snap_, mark_dense_nfr);
        return snap_;
#else
        (void)full_24_fields;
        for (auto& f : snap_.fields) f.assign(nc, 0.0f);
        for (auto& s : snap_.pkin_eckart) s.assign(nc, 0.0f);
        std::vector<double> raw[20], tmp(nc, 0.0);
        for (auto& r : raw) r.assign(nc, 0.0);
        const double inv_ev_dV = 1.0 / (static_cast<double>(cfg_.n_events) * gcfg_.cell_volume_fm3());
        QmdEnsembleView v = view();

        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            for (int k = 0; k < v.event_cnt[e]; ++k) {
                const int idx = base + k;
                if (!v.active[idx]) continue;
                const int sp_id = v.species[idx];
                const SpeciesInfo sp = get_species_info(sp_id);
                if (sp.baryon_num <= 0) continue;
                int c8[8]; double w8[8];
                if (!mf_detail::cic_stencil_8(static_cast<double>(v.x[idx]), static_cast<double>(v.y[idx]),
                                              static_cast<double>(v.z[idx]), gcfg_, c8, w8)) continue;
                const double px = v.px[idx], py = v.py[idx], pz = v.pz[idx];
                const double m_gs = is_delta(sp_id) ? phys::MASS_NUCLEON_AVG : static_cast<double>(v.mass[idx]);
                const double E_gs = std::sqrt(m_gs * m_gs + px * px + py * py + pz * pz);
                const double inv_E_gs = 1.0 / E_gs;
                double vx = px * inv_E_gs, vy = py * inv_E_gs, vz = pz * inv_E_gs;
                if (eos_.has_p_dep_velocity()) {
                    const double inv_E_adv = 1.0 / static_cast<double>(v.E[idx]);
                    vx += static_cast<double>(v.vx[idx]) - px * inv_E_adv;
                    vy += static_cast<double>(v.vy[idx]) - py * inv_E_adv;
                    vz += static_cast<double>(v.vz[idx]) - pz * inv_E_adv;
                    const double v2 = vx * vx + vy * vy + vz * vz;
                    if (v2 > 0.9980) { const double sc = 0.9990 / std::sqrt(v2); vx *= sc; vy *= sc; vz *= sc; }
                }
                const double B = sp.baryon_num;
                const double Q = is_delta(sp_id) ? ((1.0 + sp.charge) / 3.0) : static_cast<double>(sp.charge);
                const double vals[20] = {
                    E_gs, 0.5 * (px + E_gs * vx), 0.5 * (py + E_gs * vy), 0.5 * (pz + E_gs * vz),
                    px * vx, 0.5 * (px * vy + vx * py), 0.5 * (px * vz + vx * pz),
                    py * vy, 0.5 * (py * vz + vy * pz), pz * vz,
                    E_gs, B * static_cast<double>(v.v_nuc[idx]), B, B * vx, B * vy, B * vz, Q, Q * vx, Q * vy, Q * vz
                };
                for (int m = 0; m < 8; ++m)
                    for (int f = 0; f < 20; ++f) raw[f][c8[m]] += w8[m] * inv_ev_dV * vals[f];
            }
        }
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            for (auto& r : raw) hydro_detail::smooth_host_field_3d(r, tmp, gcfg_);
        }
        for (int c = 0; c < nc; ++c) {
            double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vx_e = 0.0, vy_e = 0.0, vz_e = 0.0, pk[6] = {};
            hcgf_detail::eval_eckart_frame(
                raw[12][c], raw[13][c], raw[14][c], raw[15][c],
                raw[0][c], raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
                nb_e, eps_e, P_e, vx_e, vy_e, vz_e);
            if (nb_e > 1.0e-12) {
                hcgf_detail::project_stress_to_rest_frame(
                    vx_e, vy_e, vz_e, raw[10][c], raw[1][c], raw[2][c], raw[3][c],
                    raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c], pk);
                if (eos_.enabled) {
                    const double v_bar = raw[11][c] / std::max(raw[12][c], 1.0e-12);
                    const double v_int = std::max(0.50 * nb_e * phys::MASS_NUCLEON_AVG - eps_e, nb_e * v_bar);
                    const double sig = eos_.sigma_exp, rho0 = eos_.rho0_fm3;
                    const double p_int = (nb_e * v_bar) + ((sig - 1.0) / (sig + 1.0)) * eos_.B_sk_gev * rho0 * std::pow(nb_e / rho0, sig + 1.0);
                    const double w_int = v_int + p_int;
                    const double u0 = 1.0 / std::sqrt(std::max(1.0e-3, 1.0 - (vx_e * vx_e + vy_e * vy_e + vz_e * vz_e)));
                    const double ux = u0 * vx_e, uy = u0 * vy_e, uz = u0 * vz_e;
                    raw[0][c] += w_int * u0 * u0 - p_int;
                    raw[1][c] += w_int * u0 * ux; raw[2][c] += w_int * u0 * uy; raw[3][c] += w_int * u0 * uz;
                    raw[4][c] += w_int * ux * ux + p_int; raw[5][c] += w_int * ux * uy; raw[6][c] += w_int * ux * uz;
                    raw[7][c] += w_int * uy * uy + p_int; raw[8][c] += w_int * uy * uz; raw[9][c] += w_int * uz * uz + p_int;
                    eps_e += v_int;
                    P_e += p_int;
                }
            }
            for (int s = 0; s < 6; ++s) snap_.pkin_eckart[s][c] = static_cast<float>(pk[s]);
            const double vals[24] = {
                raw[0][c], raw[1][c], raw[2][c], raw[3][c], raw[4][c], raw[5][c], raw[6][c], raw[7][c], raw[8][c], raw[9][c],
                raw[12][c], raw[13][c], raw[14][c], raw[15][c], raw[16][c], raw[17][c], raw[18][c], raw[19][c],
                eps_e, P_e, nb_e, vx_e, vy_e, vz_e
            };
            for (int f = 0; f < 24; ++f) snap_.fields[f][c] = static_cast<float>(vals[f]);
        }
        if (mark_dense_nfr > 0.0) {
            for (int e = 0; e < cfg_.n_events; ++e) {
                const int base = e * cfg_.slot_stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx] || v.ever_dense[idx] || get_species_info(v.species[idx]).baryon_num <= 0) continue;
                    const int c = fo_detail::open_grid_cell(v.x[idx], v.y[idx], v.z[idx], gcfg_);
                    if (c >= 0 && c < nc && snap_.fields[20][c] >= mark_dense_nfr) v.ever_dense[idx] = 1;
                }
            }
            if (!has_halo_snapshot_) capture_halo_complement(snap_, mark_dense_nfr);
        }
        return snap_;
#endif
    }

    void reset_conservation_baseline() {
        has_halo_snapshot_ = false;
        halo_snapshot_.clear();
        halo_q_target_ = halo_n_target_ = 0.0;
        double ep0 = 0.0;
        const GlobalObservables o0 = compute_observables(ep0);
        const double inv_ev = 1.0 / static_cast<double>(std::max(1, cfg_.n_events));
        init_cons_.B = static_cast<double>(o0.baryon_tot) * inv_ev;
        init_cons_.Q = static_cast<double>(o0.charge_tot) * inv_ev;
        init_cons_.E_gev = (o0.E_tot + ep0) * inv_ev;
        init_cons_.Px_gev = o0.Px_tot * inv_ev;
        init_cons_.Py_gev = o0.Py_tot * inv_ev;
        init_cons_.Pz_gev = o0.Pz_tot * inv_ev;
    }

    // Self-adjoint smoothed-CIC Cauchy exterior halo complement at the initial freeze-out slice t_start:
    // guarantees B_dense(t_start) + B_halo == B_tot and Q_dense(t_start) + Q_halo + Q_pi == Q_tot to 1e-14.
    void capture_halo_complement(const HcgfGridSnapshot& snap, double n_fr) {
        const int nc = gcfg_.num_cells();
        if (nc <= 0 || snap.fields[20].size() != static_cast<std::size_t>(nc)) return;
        std::vector<double> mask(nc, 0.0), tmp(nc, 0.0);
        for (int c = 0; c < nc; ++c) mask[c] = (snap.fields[20][c] >= n_fr) ? 1.0 : 0.0;
        for (int pass = 0; pass < std::max(0, cfg_.cg_smooth_passes); ++pass) {
            hydro_detail::smooth_host_field_3d(mask, tmp, gcfg_);
        }
        halo_snapshot_.clear();
        const auto cur_p = download_all();
        for (const auto& hp : cur_p) {
            const SpeciesInfo sp = get_species_info(hp.species);
            if (sp.baryon_num <= 0) continue;
            int c8[8]; double w8[8];
            double f_dense = 0.0;
            if (mf_detail::cic_stencil_8(hp.x, hp.y, hp.z, gcfg_, c8, w8)) {
                for (int m = 0; m < 8; ++m) f_dense += w8[m] * mask[c8[m]];
            }
            const double w_halo = 1.0 - std::clamp(f_dense, 0.0, 1.0);
            if (w_halo <= 1.0e-7) continue;
            if (!is_delta(hp.species)) {
                HostParticle h = hp; h.collided = 6; h.weight = w_halo;
                halo_snapshot_.push_back(h);
            } else {
                const double q_n = (1.0 + sp.charge) / 3.0;
                const double p2 = hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz;
                if (q_n > 1.0e-7) {
                    HostParticle hp_p = hp;
                    hp_p.species = PROTON; hp_p.mass = phys::MASS_PROTON;
                    hp_p.E = std::sqrt(hp_p.mass * hp_p.mass + p2);
                    hp_p.collided = 6; hp_p.weight = w_halo * q_n;
                    halo_snapshot_.push_back(hp_p);
                }
                if (1.0 - q_n > 1.0e-7) {
                    HostParticle hp_n = hp;
                    hp_n.species = NEUTRON; hp_n.mass = phys::MASS_NEUTRON;
                    hp_n.E = std::sqrt(hp_n.mass * hp_n.mass + p2);
                    hp_n.collided = 6; hp_n.weight = w_halo * (1.0 - q_n);
                    halo_snapshot_.push_back(hp_n);
                }
            }
        }
        halo_q_target_ = halo_n_target_ = 0.0;
        for (const auto& h : halo_snapshot_) {
            if (h.species == PROTON) halo_q_target_ += h.weight;
            else if (h.species == NEUTRON) halo_n_target_ += h.weight;
        }
        has_halo_snapshot_ = true;
    }

    // Download all live QMD particles across all events (plus total E_pot)
    std::vector<HostParticle> download_all(double* out_epot_tot_gev = nullptr,
                                           std::vector<std::uint8_t>* out_ever_dense = nullptr) const {
        const std::size_t tot = static_cast<std::size_t>(cfg_.n_events * cfg_.slot_stride);
        std::vector<int> h_cnt(cfg_.n_events), h_act(tot), h_sp(tot), h_col(tot);
        std::vector<Real> hx(tot), hy(tot), hz(tot), hE(tot), hpx(tot), hpy(tot), hpz(tot), hm(tot), hvn(tot), hvc(tot);
        std::vector<std::uint8_t> hed(tot);
        std::vector<std::int8_t> hspin(tot, 1);

        d_event_cnt_.copy_to_host(h_cnt.data(), cfg_.n_events);
        d_active_.copy_to_host(h_act.data(), tot);
        d_x_.copy_to_host(hx.data(), tot); d_y_.copy_to_host(hy.data(), tot); d_z_.copy_to_host(hz.data(), tot);
        d_E_.copy_to_host(hE.data(), tot); d_px_.copy_to_host(hpx.data(), tot); d_py_.copy_to_host(hpy.data(), tot); d_pz_.copy_to_host(hpz.data(), tot);
        d_mass_.copy_to_host(hm.data(), tot);
        d_species_.copy_to_host(h_sp.data(), tot);
        d_collided_.copy_to_host(h_col.data(), tot);
        d_ever_dense_.copy_to_host(hed.data(), tot);
        d_spin_.copy_to_host(hspin.data(), tot);
        if (out_epot_tot_gev) {
            d_v_nuc_.copy_to_host(hvn.data(), tot);
            d_v_coul_.copy_to_host(hvc.data(), tot);
        }

        std::vector<HostParticle> out;
        out.reserve(static_cast<std::size_t>(cfg_.n_events * 420));
        if (out_ever_dense) out_ever_dense->clear();
        double epot = 0.0;
        const double t_now = step_counter_ * cfg_.dt_fm;

        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            for (int k = 0; k < h_cnt[e]; ++k) {
                const std::size_t idx = static_cast<std::size_t>(base + k);
                if (!h_act[idx]) continue;
                out.push_back(HostParticle{
                    t_now,
                    static_cast<double>(hx[idx]), static_cast<double>(hy[idx]), static_cast<double>(hz[idx]),
                    static_cast<double>(hE[idx]), static_cast<double>(hpx[idx]), static_cast<double>(hpy[idx]), static_cast<double>(hpz[idx]),
                    static_cast<double>(hm[idx]), h_sp[idx], h_col[idx], 0, e, static_cast<int>(hspin[idx])
                });
                if (out_ever_dense) out_ever_dense->push_back(hed[idx]);
                if (out_epot_tot_gev) epot += static_cast<double>(hvn[idx]) + static_cast<double>(hvc[idx]);
            }
        }
        if (out_epot_tot_gev) *out_epot_tot_gev = epot;
        return out;
    }

    // Combine 3+1D Cooper-Frye hypersurface particles with QMD pions + Cauchy exterior dilute halo complement
    std::vector<HostParticle> build_cooper_frye_final_state(CooperFryeHypersurface& cf_surf,
                                                            long long& out_halo_baryons,
                                                            CooperFryeConservationReport* out_rep = nullptr,
                                                            bool deterministic_decay = false) const {
        double ep_fin = 0.0;
        std::vector<std::uint8_t> ever_dense;
        const auto qmd_raw = download_all(out_rep ? &ep_fin : nullptr, &ever_dense);
        auto cf_raw = cf_surf.sample_particles(cfg_.n_events, cfg_.seed);

        std::vector<HostParticle> pions_out, halo_out, ext_late;
        double late_q = 0.0, late_n = 0.0;

        for (std::size_t i = 0; i < qmd_raw.size(); ++i) {
            const HostParticle& hp = qmd_raw[i];
            const SpeciesInfo sp = get_species_info(hp.species);
            if (sp.baryon_num == 0) {
                pions_out.push_back(hp);
                continue;
            }
            if (!ever_dense[i]) {
                if (!is_delta(hp.species)) {
                    HostParticle h = hp; h.collided = 6; h.weight = 1.0;
                    ext_late.push_back(h);
                    if (h.species == PROTON) late_q += 1.0;
                    else if (h.species == NEUTRON) late_n += 1.0;
                } else {
                    const double q_n = (1.0 + sp.charge) / 3.0;
                    const double p2 = hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz;
                    if (q_n > 1.0e-7) {
                        HostParticle hp_p = hp; hp_p.species = PROTON; hp_p.mass = phys::MASS_PROTON;
                        hp_p.E = std::sqrt(hp_p.mass * hp_p.mass + p2);
                        hp_p.collided = 6; hp_p.weight = q_n;
                        ext_late.push_back(hp_p); late_q += q_n;
                    }
                    if (1.0 - q_n > 1.0e-7) {
                        HostParticle hp_n = hp; hp_n.species = NEUTRON; hp_n.mass = phys::MASS_NEUTRON;
                        hp_n.E = std::sqrt(hp_n.mass * hp_n.mass + p2);
                        hp_n.collided = 6; hp_n.weight = 1.0 - q_n;
                        ext_late.push_back(hp_n); late_n += (1.0 - q_n);
                    }
                }
            }
            if (is_delta(hp.species) && (has_halo_snapshot_ || ever_dense[i])) {
                if (deterministic_decay) {
                    for (const auto& d : decay_all_unstable_deterministic({hp})) {
                        if (get_species_info(d.species).baryon_num == 0) pions_out.push_back(d);
                    }
                } else {
                    PhiloxRng drng(cfg_.seed ^ 0xD317AULL, 888ULL, static_cast<std::uint64_t>(i));
                    HostParticle hnuc = hp, hpi{};
                    fo_detail::force_decay_delta_to_nucleon_pion(hnuc, hpi, drng);
                    if (get_species_info(hpi.species).baryon_num == 0) pions_out.push_back(hpi);
                }
            }
        }
        if (has_halo_snapshot_) {
            if (late_q > 0.5 && late_n > 0.5) {
                const double wq = halo_q_target_ / late_q, wn = halo_n_target_ / late_n;
                halo_out.reserve(ext_late.size());
                for (HostParticle h : ext_late) {
                    h.weight *= (h.species == PROTON) ? wq : wn;
                    if (h.weight > 1.0e-8) halo_out.push_back(h);
                }
            } else {
                halo_out = halo_snapshot_;
            }
        } else {
            halo_out = std::move(ext_late);
        }
        double halo_b_sum = 0.0;
        for (const auto& h : halo_out) halo_b_sum += host_particle_weight(h) * get_species_info(h.species).baryon_num;
        out_halo_baryons = static_cast<long long>(std::llround(halo_b_sum));

        if (out_rep) {
            out_rep->qmd_initial = init_cons_;
            out_rep->qmd_final = sum_particles_conservation(qmd_raw, cfg_.n_events);
            out_rep->qmd_final.E_gev += ep_fin / std::max(1, cfg_.n_events);
            out_rep->hcgf_surface = cf_surf.total_hydro_conservation();
            const auto cf_dec = deterministic_decay ? decay_all_unstable_deterministic(cf_raw)
                                                    : decay_all_unstable_for_detection(cf_raw, cfg_.seed);
            out_rep->cf_particlized = sum_particles_conservation(cf_dec, cfg_.n_events);
            out_rep->halo_baryons   = sum_particles_conservation(halo_out, cfg_.n_events);
            out_rep->free_pions     = sum_particles_conservation(pions_out, cfg_.n_events);
            auto& tot = out_rep->total_asymptotic;
            tot.B = out_rep->cf_particlized.B + out_rep->halo_baryons.B + out_rep->free_pions.B;
            tot.Q = out_rep->cf_particlized.Q + out_rep->halo_baryons.Q + out_rep->free_pions.Q;
            tot.E_gev  = out_rep->cf_particlized.E_gev  + out_rep->halo_baryons.E_gev  + out_rep->free_pions.E_gev;
            tot.Px_gev = out_rep->cf_particlized.Px_gev + out_rep->halo_baryons.Px_gev + out_rep->free_pions.Px_gev;
            tot.Py_gev = out_rep->cf_particlized.Py_gev + out_rep->halo_baryons.Py_gev + out_rep->free_pions.Py_gev;
            tot.Pz_gev = out_rep->cf_particlized.Pz_gev + out_rep->halo_baryons.Pz_gev + out_rep->free_pions.Pz_gev;
            out_rep->neg_flux_baryon_frac = cf_surf.neg_flux_baryon_frac();
        }

        std::vector<HostParticle> out;
        out.reserve(cf_raw.size() + halo_out.size() + pions_out.size());
        out.insert(out.end(), cf_raw.begin(), cf_raw.end());
        out.insert(out.end(), halo_out.begin(), halo_out.end());
        out.insert(out.end(), pions_out.begin(), pions_out.end());
        return out;
    }

    GlobalObservables compute_observables(double& out_epot_gev) const {
        const auto hp_vec = download_all(&out_epot_gev);
        GlobalObservables obs{};
        obs.n_active = static_cast<int>(hp_vec.size());
        for (const auto& hp : hp_vec) {
            const SpeciesInfo sp = get_species_info(hp.species);
            obs.E_tot += hp.E;
            obs.Px_tot += hp.px; obs.Py_tot += hp.py; obs.Pz_tot += hp.pz;
            obs.baryon_tot += sp.baryon_num;
            obs.charge_tot += sp.charge;
            const double inv_e = 1.0 / hp.E;
            obs.Txx_sum += (hp.px * hp.px) * inv_e; obs.Tyy_sum += (hp.py * hp.py) * inv_e; obs.Tzz_sum += (hp.pz * hp.pz) * inv_e;
            obs.r_sq_sum += hp.x * hp.x + hp.y * hp.y + hp.z * hp.z;
            obs.counts[hp.species] += 1;
            obs.kinetic_energy_sum[hp.species] += (hp.E - hp.mass);
            obs.mass_sum[hp.species] += hp.mass;
        }
        return obs;
    }

    StepStats read_stats() const {
        unsigned long long h[7] = {};
        double mp = 0.0;
        d_stats_.copy_to_host(h, 7);
        d_max_prob_.copy_to_host(&mp, 1);
        return StepStats{h[0], h[1], h[2], h[3], h[4], h[5], h[6], mp};
    }

    // Exact Periodic-Torus Bloch Slater-determinant occupation P_{n,n} = [C (C^H C + eps I)^{-1} C^H]_{n,n} in [0, 1]
    // (sum_n P_{n,n} == N_f identically on the 3-torus [0, L_box)^3 without open-cube boundary leakage),
    // binned into spherical momentum shells around `p_grid_gev`.
    void eval_periodic_torus_slater_distribution(const std::vector<double>& p_grid_gev,
                                                 std::vector<double>& out_f_antisym,
                                                 std::vector<double>& out_f_hartree,
                                                 int max_events = 4) const {
        const auto all_p = download_all();
        const int n_ev_use = std::min(cfg_.n_events, std::max(1, max_events));
        const double L_wp = std::max(2.15, cfg_.width_L_fm2);
        const double L_hb2 = L_wp / (phys::HBARC * phys::HBARC);
        const double inv_hb = 1.0 / phys::HBARC;
        const double dpx_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.lx());
        const double dpy_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.ly());
        const double dpz_m = phys::TWO_PI * phys::HBARC / std::max(1.0, gcfg_.lz());

        constexpr int N_HALF = 6;
        std::vector<double> mx, my, mz, mmag;
        for (int ix = -N_HALF; ix <= N_HALF; ++ix)
            for (int iy = -N_HALF; iy <= N_HALF; ++iy)
                for (int iz = -N_HALF; iz <= N_HALF; ++iz) {
                    const double px = ix * dpx_m, py = iy * dpy_m, pz = iz * dpz_m;
                    mx.push_back(px); my.push_back(py); mz.push_back(pz);
                    mmag.push_back(std::sqrt(px * px + py * py + pz * pz));
                }
        const int n_modes = static_cast<int>(mmag.size());
        std::vector<double> f_as_m(n_modes, 0.0), f_ht_m(n_modes, 0.0);
        int n_sec = 0;

        for (int e = 0; e < n_ev_use; ++e) {
            for (int sp_id : {PROTON, NEUTRON}) {
                for (int sp_sgn : {+1, -1}) {
                    std::vector<const HostParticle*> grp;
                    for (const auto& hp : all_p)
                        if (hp.event_id == e && hp.species == sp_id && ((hp.spin >= 0 ? +1 : -1) == sp_sgn)) grp.push_back(&hp);
                    const int nf = static_cast<int>(grp.size());
                    if (nf == 0) continue;
                    ++n_sec;

                    std::vector<double> Cr(static_cast<std::size_t>(n_modes * nf)), Ci(static_cast<std::size_t>(n_modes * nf));
                    for (int m = 0; m < nf; ++m) {
                        double norm2 = 0.0;
                        for (int q = 0; q < n_modes; ++q) {
                            const double dxp = mx[q] - grp[m]->px, dyp = my[q] - grp[m]->py, dzp = mz[q] - grp[m]->pz;
                            const double a = std::exp(-L_hb2 * (dxp * dxp + dyp * dyp + dzp * dzp));
                            Cr[q * nf + m] = a;
                            norm2 += a * a;
                        }
                        const double inv_nm = 1.0 / std::sqrt(std::max(1.0e-15, norm2));
                        for (int q = 0; q < n_modes; ++q) {
                            const double a = Cr[q * nf + m] * inv_nm;
                            f_ht_m[q] += a * a;
                            const double ph = -inv_hb * (mx[q] * grp[m]->x + my[q] * grp[m]->y + mz[q] * grp[m]->z);
                            Cr[q * nf + m] = a * std::cos(ph);
                            Ci[q * nf + m] = a * std::sin(ph);
                        }
                    }

                    std::vector<double> Lr(static_cast<std::size_t>(nf * nf), 0.0), Li(static_cast<std::size_t>(nf * nf), 0.0);
                    for (int m = 0; m < nf; ++m) {
                        for (int j = 0; j <= m; ++j) {
                            double sr = (m == j) ? 1.0e-6 : 0.0, si = 0.0;
                            for (int q = 0; q < n_modes; ++q) {
                                const double crm = Cr[q * nf + m], cim = Ci[q * nf + m];
                                const double crj = Cr[q * nf + j], cij = Ci[q * nf + j];
                                // B_{mj} = (C^H C)_{mj} = sum_q conj(C_{q,m}) C_{q,j}
                                sr += crm * crj + cim * cij;
                                si += crm * cij - cim * crj;
                            }
                            for (int p = 0; p < j; ++p) {
                                sr -= (Lr[m * nf + p] * Lr[j * nf + p] + Li[m * nf + p] * Li[j * nf + p]);
                                si -= (Li[m * nf + p] * Lr[j * nf + p] - Lr[m * nf + p] * Li[j * nf + p]);
                            }
                            if (m == j) Lr[m * nf + m] = std::sqrt(std::max(1.0e-9, sr));
                            else { Lr[m * nf + j] = sr / Lr[j * nf + j]; Li[m * nf + j] = si / Lr[j * nf + j]; }
                        }
                    }

                    std::vector<double> yr(nf), yi(nf);
                    for (int q = 0; q < n_modes; ++q) {
                        double p_diag = 0.0;
                        for (int m = 0; m < nf; ++m) {
                            // (C^H)_{m,q} = conj(C_{q,m}) = Cr - i Ci
                            double sr = Cr[q * nf + m], si = -Ci[q * nf + m];
                            for (int p = 0; p < m; ++p) {
                                sr -= (Lr[m * nf + p] * yr[p] - Li[m * nf + p] * yi[p]);
                                si -= (Lr[m * nf + p] * yi[p] + Li[m * nf + p] * yr[p]);
                            }
                            yr[m] = sr / Lr[m * nf + m];
                            yi[m] = si / Lr[m * nf + m];
                            p_diag += yr[m] * yr[m] + yi[m] * yi[m];
                        }
                        f_as_m[q] += p_diag;
                    }
                }
            }
        }

        out_f_antisym.assign(p_grid_gev.size(), 0.0);
        out_f_hartree.assign(p_grid_gev.size(), 0.0);
        if (n_sec <= 0 || p_grid_gev.empty()) return;
        const double sig_b = 0.55 * dpx_m;
        for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
            double ws = 0.0, as_s = 0.0, ht_s = 0.0;
            for (int q = 0; q < n_modes; ++q) {
                const double d = (mmag[q] - p_grid_gev[ip]) / sig_b;
                if (std::fabs(d) > 3.5) continue;
                const double w = std::exp(-0.5 * d * d);
                ws += w;
                as_s += w * (f_as_m[q] / n_sec);
                ht_s += w * (f_ht_m[q] / n_sec);
            }
            if (ws > 1.0e-12) { out_f_antisym[ip] = as_s / ws; out_f_hartree[ip] = ht_s / ws; }
        }
    }

    int num_events() const { return cfg_.n_events; }
    int slot_stride() const { return cfg_.slot_stride; }

    // Quantum Slater-determinant one-body momentum occupation f_AS(|p|) = ((2 pi hbar)^3 / V_box) ||L^{-1} c(p)||^2
    // averaged over spherical momentum shells and spin-isospin sectors (p+, p-, n+, n-).
    void eval_slater_momentum_distribution(const std::vector<double>& p_grid_gev,
                                           std::vector<double>& out_f_antisym,
                                           std::vector<double>& out_f_hartree,
                                           int max_events = 8) const {
        const auto all_p = download_all();
        const int n_ev_use = std::min(cfg_.n_events, std::max(1, max_events));
        const double L_use = std::max(2.15, cfg_.width_L_fm2);
        const double inv_8L = 1.0 / (8.0 * L_use);
        const double half_L_hb2 = (0.5 * L_use) / (phys::HBARC * phys::HBARC);
        const double L_hb2 = L_use / (phys::HBARC * phys::HBARC);
        const double inv_hb = 1.0 / phys::HBARC;
        const double c_norm2 = std::pow(2.0 * L_use / (phys::PI * phys::HBARC * phys::HBARC), 1.5);
        const double two_pi_hc = phys::TWO_PI * phys::HBARC;
        const double h3_over_V = (two_pi_hc * two_pi_hc * two_pi_hc) / std::max(1.0, gcfg_.lx() * gcfg_.ly() * gcfg_.lz());

        // 12-point icosahedral-like spherical shell quadrature on S^2
        constexpr int N_ANG = 12;
        double dirs[N_ANG][3];
        for (int a = 0; a < N_ANG; ++a) {
            const double z = 1.0 - 2.0 * (a + 0.5) / N_ANG;
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = 2.399963229728653 * a;
            dirs[a][0] = r * std::cos(phi); dirs[a][1] = r * std::sin(phi); dirs[a][2] = z;
        }

        out_f_antisym.assign(p_grid_gev.size(), 0.0);
        out_f_hartree.assign(p_grid_gev.size(), 0.0);
        int n_sectors = 0;

        for (int e = 0; e < n_ev_use; ++e) {
            for (int sp_id : {PROTON, NEUTRON}) {
                for (int sp_sgn : {+1, -1}) {
                    std::vector<const HostParticle*> grp;
                    for (const auto& hp : all_p) {
                        if (hp.event_id == e && hp.species == sp_id && ((hp.spin >= 0 ? +1 : -1) == sp_sgn)) grp.push_back(&hp);
                    }
                    const int nf = static_cast<int>(grp.size());
                    if (nf == 0) continue;
                    ++n_sectors;

                    std::vector<double> Lr(static_cast<std::size_t>(nf * nf), 0.0), Li(static_cast<std::size_t>(nf * nf), 0.0);
                    for (int m = 0; m < nf; ++m) {
                        for (int j = 0; j < m; ++j) {
                            const double dx = grp[m]->x - grp[j]->x, dy = grp[m]->y - grp[j]->y, dz = grp[m]->z - grp[j]->z;
                            const double dpx = grp[m]->px - grp[j]->px, dpy = grp[m]->py - grp[j]->py, dpz = grp[m]->pz - grp[j]->pz;
                            const double amp = std::exp(-(dx * dx + dy * dy + dz * dz) * inv_8L -
                                                        (dpx * dpx + dpy * dpy + dpz * dpz) * half_L_hb2);
                            const double ph = 0.5 * inv_hb * ((grp[m]->px + grp[j]->px) * dx +
                                                              (grp[m]->py + grp[j]->py) * dy +
                                                              (grp[m]->pz + grp[j]->pz) * dz);
                            double sr = amp * std::cos(ph), si = amp * std::sin(ph);
                            for (int q = 0; q < j; ++q) {
                                sr -= (Lr[m * nf + q] * Lr[j * nf + q] + Li[m * nf + q] * Li[j * nf + q]);
                                si -= (Li[m * nf + q] * Lr[j * nf + q] - Lr[m * nf + q] * Li[j * nf + q]);
                            }
                            Lr[m * nf + j] = sr / Lr[j * nf + j];
                            Li[m * nf + j] = si / Lr[j * nf + j];
                        }
                        double diag = 1.0002;
                        for (int q = 0; q < m; ++q) diag -= (Lr[m * nf + q] * Lr[m * nf + q] + Li[m * nf + q] * Li[m * nf + q]);
                        Lr[m * nf + m] = std::sqrt(std::max(1.0e-6, diag));
                    }

                    std::vector<double> cr(nf), ci(nf), yr(nf), yi(nf);
                    for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
                        const double pmag = p_grid_gev[ip];
                        double acc_as = 0.0, acc_ht = 0.0;
                        for (int a = 0; a < N_ANG; ++a) {
                            const double px = pmag * dirs[a][0], py = pmag * dirs[a][1], pz = pmag * dirs[a][2];
                            double ht = 0.0, as_v = 0.0;
                            for (int m = 0; m < nf; ++m) {
                                const double dpx = px - grp[m]->px, dpy = py - grp[m]->py, dpz = pz - grp[m]->pz;
                                const double w2 = c_norm2 * std::exp(-2.0 * L_hb2 * (dpx * dpx + dpy * dpy + dpz * dpz));
                                ht += w2;
                                const double amp = std::sqrt(w2);
                                const double ph = inv_hb * (px * grp[m]->x + py * grp[m]->y + pz * grp[m]->z);
                                cr[m] = amp * std::cos(ph);
                                ci[m] = amp * std::sin(ph);
                                double sr = cr[m], si = ci[m];
                                for (int q = 0; q < m; ++q) {
                                    sr -= (Lr[m * nf + q] * yr[q] - Li[m * nf + q] * yi[q]);
                                    si -= (Lr[m * nf + q] * yi[q] + Li[m * nf + q] * yr[q]);
                                }
                                yr[m] = sr / Lr[m * nf + m];
                                yi[m] = si / Lr[m * nf + m];
                                as_v += yr[m] * yr[m] + yi[m] * yi[m];
                            }
                            acc_ht += ht;
                            acc_as += as_v;
                        }
                        out_f_hartree[ip] += h3_over_V * (acc_ht / N_ANG);
                        out_f_antisym[ip] += h3_over_V * (acc_as / N_ANG);
                    }
                }
            }
        }
        if (n_sectors > 0) {
            for (std::size_t ip = 0; ip < p_grid_gev.size(); ++ip) {
                out_f_hartree[ip] /= n_sectors;
                out_f_antisym[ip] /= n_sectors;
            }
        }
    }

    QmdEnsembleView view() {
        return QmdEnsembleView{
            cfg_.n_events, cfg_.slot_stride,
            d_event_cnt_.data(), d_active_.data(),
            d_x_.data(), d_y_.data(), d_z_.data(),
            d_E_.data(), d_px_.data(), d_py_.data(), d_pz_.data(),
            d_mass_.data(), d_species_.data(), d_collided_.data(), d_ever_dense_.data(),
            d_vx_.data(), d_vy_.data(), d_vz_.data(),
            d_fx_.data(), d_fy_.data(), d_fz_.data(),
            d_v_nuc_.data(), d_v_coul_.data(), d_rho_tilde_.data(), d_spin_.data()
        };
    }
    QmdEnsembleView view() const {
        return const_cast<QmdEnsemble*>(this)->view();
    }

private:
    template <typename Fn>
    void parallel_events(Fn&& fn) {
        const int n_ev = cfg_.n_events;
        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int nw = (n_ev >= 8 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, n_ev)) : 1;
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 0; w < nw; ++w) {
                const int e0 = (w * n_ev) / nw, e1 = ((w + 1) * n_ev) / nw;
                pool.emplace_back([&, e0, e1]() { for (int e = e0; e < e1; ++e) fn(e); });
            }
            for (auto& th : pool) th.join();
        } else {
            for (int e = 0; e < n_ev; ++e) fn(e);
        }
    }

    void allocate(int n_ev, int stride) {
        const std::size_t tot = static_cast<std::size_t>(n_ev * stride);
        d_event_cnt_.resize(n_ev);
        for (auto* b : {&d_active_, &d_species_, &d_collided_}) b->resize(tot);
        d_ever_dense_.resize(tot);
        d_spin_.resize(tot);
        for (auto* b : {&d_x_, &d_y_, &d_z_, &d_E_, &d_px_, &d_py_, &d_pz_, &d_mass_,
                        &d_vx_, &d_vy_, &d_vz_, &d_fx_, &d_fy_, &d_fz_,
                        &d_v_nuc_, &d_v_coul_, &d_rho_tilde_,
                        &d_x0_, &d_y0_, &d_z0_, &d_px0_, &d_py0_, &d_pz0_}) {
            b->resize(tot);
        }
    }

    void upload_events(const std::vector<int>& h_cnt, const std::vector<HostParticle>& staged) {
        const std::size_t tot = staged.size();
        std::vector<int> h_act(tot, 0), h_sp(tot, PROTON), h_col(tot, 0);
        std::vector<std::uint8_t> hed(tot, 0);
        std::vector<std::int8_t> hspin(tot, 1);
        std::vector<Real> hx(tot, Real(0)), hy(tot, Real(0)), hz(tot, Real(0));
        std::vector<Real> hE(tot, Real(1)), hpx(tot, Real(0)), hpy(tot, Real(0)), hpz(tot, Real(0)), hm(tot, Real(1));

        for (int e = 0; e < cfg_.n_events; ++e) {
            const int base = e * cfg_.slot_stride;
            int spin_bal[2] = {0, 0};
            for (int k = 0; k < h_cnt[e]; ++k) {
                const std::size_t idx = static_cast<std::size_t>(base + k);
                const HostParticle& hp = staged[idx];
                h_act[idx] = 1;
                hx[idx] = static_cast<Real>(hp.x); hy[idx] = static_cast<Real>(hp.y); hz[idx] = static_cast<Real>(hp.z);
                hE[idx] = static_cast<Real>(hp.E); hpx[idx] = static_cast<Real>(hp.px); hpy[idx] = static_cast<Real>(hp.py); hpz[idx] = static_cast<Real>(hp.pz);
                hm[idx] = static_cast<Real>(hp.mass);
                h_sp[idx] = hp.species; h_col[idx] = hp.collided;
                int sp_sgn = hp.spin;
                if (sp_sgn == 0) {
                    const int iso_slot = (hp.species == NEUTRON) ? 1 : 0;
                    sp_sgn = ((spin_bal[iso_slot]++ & 1) == 0) ? +1 : -1;
                }
                hspin[idx] = static_cast<std::int8_t>((sp_sgn >= 0) ? +1 : -1);
            }
        }
        d_event_cnt_.copy_from_host(h_cnt.data(), cfg_.n_events);
        d_active_.copy_from_host(h_act.data(), tot);
        d_ever_dense_.copy_from_host(hed.data(), tot);
        d_spin_.copy_from_host(hspin.data(), tot);
        d_x_.copy_from_host(hx.data(), tot); d_y_.copy_from_host(hy.data(), tot); d_z_.copy_from_host(hz.data(), tot);
        d_E_.copy_from_host(hE.data(), tot); d_px_.copy_from_host(hpx.data(), tot); d_py_.copy_from_host(hpy.data(), tot); d_pz_.copy_from_host(hpz.data(), tot);
        d_mass_.copy_from_host(hm.data(), tot);
        d_species_.copy_from_host(h_sp.data(), tot);
        d_collided_.copy_from_host(h_col.data(), tot);
    }

    void propagate_hamiltonian(Real dt) {
        QmdEnsembleView v = view();
        const bool use_p_vel = eos_.has_p_dep_velocity();
        const int tot = cfg_.n_events * cfg_.slot_stride;
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        const int blocks = (tot + TPB - 1) / TPB;
        if (!eos_.is_active()) {
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0), dt, gcfg_);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (!use_p_vel) {
            // Symplectic Kick-Drift-Kick Velocity-Verlet
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0.5) * dt, dt, gcfg_);
            qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
            qmd_detail::qmd_kick_or_drift_kernel<<<blocks, TPB>>>(v, Real(0.5) * dt, Real(0), gcfg_);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // 2nd-order Midpoint Predictor-Corrector for momentum-dependent QMD
        const std::size_t bytes = static_cast<std::size_t>(tot) * sizeof(Real);
        CUDA_CHECK(cudaMemcpy(d_x0_.data(), v.x, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_y0_.data(), v.y, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_z0_.data(), v.z, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_px0_.data(), v.px, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_py0_.data(), v.py, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_pz0_.data(), v.pz, bytes, cudaMemcpyDeviceToDevice));

        qmd_detail::qmd_advance_from_base_kernel<<<blocks, TPB>>>(
            v, d_x0_.data(), d_y0_.data(), d_z0_.data(), d_px0_.data(), d_py0_.data(), d_pz0_.data(), Real(0.5) * dt, gcfg_);
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        qmd_detail::qmd_advance_from_base_kernel<<<blocks, TPB>>>(
            v, d_x0_.data(), d_y0_.data(), d_z0_.data(), d_px0_.data(), d_py0_.data(), d_pz0_.data(), dt, gcfg_);
        qmd_detail::qmd_forces_batched_kernel<256><<<cfg_.n_events, 256>>>(v, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
        CUDA_CHECK(cudaGetLastError());
#else
        auto kick_drift_host = [&](Real dk, Real dd) {
            parallel_events([&](int e) {
                const int base = e * v.stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx]) continue;
                    if (dk != Real(0)) {
                        v.px[idx] += dk * v.fx[idx]; v.py[idx] += dk * v.fy[idx]; v.pz[idx] += dk * v.fz[idx];
                        const Real m = v.mass[idx];
                        v.E[idx] = std::sqrt(m * m + v.px[idx] * v.px[idx] + v.py[idx] * v.py[idx] + v.pz[idx] * v.pz[idx]);
                    }
                    if (dd != Real(0)) {
                        const Real inv_E = Real(1) / v.E[idx];
                        Real nx = v.x[idx] + dd * (v.px[idx] * inv_E);
                        Real ny = v.y[idx] + dd * (v.py[idx] * inv_E);
                        Real nz = v.z[idx] + dd * (v.pz[idx] * inv_E);
                        if (gcfg_.boundary == BoundaryMode::PeriodicBox) {
                            nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg_.xmin), static_cast<Real>(gcfg_.lx()));
                            ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg_.ymin), static_cast<Real>(gcfg_.ly()));
                            nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg_.zmin), static_cast<Real>(gcfg_.lz()));
                        }
                        v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
                    }
                }
            });
        };
        if (!eos_.is_active()) { kick_drift_host(Real(0), dt); return; }
        if (!use_p_vel) {
            kick_drift_host(Real(0.5) * dt, dt);
            refresh_potentials();
            kick_drift_host(Real(0.5) * dt, Real(0));
            return;
        }
        for (int i = 0; i < tot; ++i) {
            d_x0_.data()[i] = v.x[i]; d_y0_.data()[i] = v.y[i]; d_z0_.data()[i] = v.z[i];
            d_px0_.data()[i] = v.px[i]; d_py0_.data()[i] = v.py[i]; d_pz0_.data()[i] = v.pz[i];
        }
        auto adv_host = [&](Real hdt) {
            parallel_events([&](int e) {
                const int base = e * v.stride;
                for (int k = 0; k < v.event_cnt[e]; ++k) {
                    const int idx = base + k;
                    if (!v.active[idx]) continue;
                    Real nx = d_x0_.data()[idx] + hdt * v.vx[idx];
                    Real ny = d_y0_.data()[idx] + hdt * v.vy[idx];
                    Real nz = d_z0_.data()[idx] + hdt * v.vz[idx];
                    if (gcfg_.boundary == BoundaryMode::PeriodicBox) {
                        nx = detail::wrap_periodic(nx, static_cast<Real>(gcfg_.xmin), static_cast<Real>(gcfg_.lx()));
                        ny = detail::wrap_periodic(ny, static_cast<Real>(gcfg_.ymin), static_cast<Real>(gcfg_.ly()));
                        nz = detail::wrap_periodic(nz, static_cast<Real>(gcfg_.zmin), static_cast<Real>(gcfg_.lz()));
                    }
                    const Real npx = d_px0_.data()[idx] + hdt * v.fx[idx];
                    const Real npy = d_py0_.data()[idx] + hdt * v.fy[idx];
                    const Real npz = d_pz0_.data()[idx] + hdt * v.fz[idx];
                    const Real m = v.mass[idx];
                    v.x[idx] = nx; v.y[idx] = ny; v.z[idx] = nz;
                    v.px[idx] = npx; v.py[idx] = npy; v.pz[idx] = npz;
                    v.E[idx] = std::sqrt(m * m + npx * npx + npy * npy + npz * npz);
                }
            });
        };
        adv_host(Real(0.5) * dt);
        refresh_potentials();
        adv_host(dt);
        refresh_potentials();
#endif
    }

    void run_collisions_and_decays(Real dt_sub, std::uint64_t step_tag) {
        if (!rxn_cfg_.enable_elastic && !rxn_cfg_.enable_inelastic_2to2 && !rxn_cfg_.enable_resonance_2to1_and_decays) return;
        QmdEnsembleView v = view();
        ReactionKernelFlags kflags{
            rxn_cfg_.enable_elastic, rxn_cfg_.enable_inelastic_2to2,
            rxn_cfg_.enable_resonance_2to1_and_decays, rxn_cfg_.enable_nuclear_clusters,
            cfg_.in_medium_cross_sections, rxn_cfg_.inel_model,
            static_cast<Real>(rxn_cfg_.inelastic_scale)
        };
#if TRANSPORT_HAS_CUDA
        qmd_detail::qmd_collisions_and_decays_kernel<256><<<cfg_.n_events, 256>>>(
            v, dt_sub, static_cast<Real>(cfg_.width_L_fm2), static_cast<Real>(cfg_.coll_L_fm2),
            gcfg_, xs_cfg_, kflags, d_norms_.data(), eos_, cfg_.in_medium_energy_conservation,
            cfg_.pauli_blocking, cfg_.antisymmetrized, static_cast<Real>(cfg_.comd_f_max),
            cfg_.seed, step_tag, d_stats_.data(), d_max_prob_.data());
        CUDA_CHECK(cudaGetLastError());
#else
        const Real inv_4Lc = static_cast<Real>(1.0 / (4.0 * cfg_.coll_L_fm2));
        const Real norm_Lc = static_cast<Real>(1.0 / std::pow(4.0 * phys::PI * cfg_.coll_L_fm2, 1.5));
        const Real r2_cut = static_cast<Real>(32.0 * cfg_.coll_L_fm2);
        const Real lx = static_cast<Real>(gcfg_.lx()), ly = static_cast<Real>(gcfg_.ly()), lz = static_cast<Real>(gcfg_.lz());
        const bool use_med_ec_host = cfg_.in_medium_energy_conservation && eos_.is_active();
        const bool use_med_xs_host = cfg_.in_medium_cross_sections && use_med_ec_host;

        parallel_events([&](int e) {
            const int base = e * v.stride;
            int w = 0;
            for (int r = 0; r < v.event_cnt[e]; ++r) {
                if (!v.active[base + r]) continue;
                if (w != r) {
                    const int src = base + r, dst = base + w;
                    v.active[dst] = 1; v.active[src] = 0;
                    v.x[dst] = v.x[src]; v.y[dst] = v.y[src]; v.z[dst] = v.z[src];
                    v.E[dst] = v.E[src]; v.px[dst] = v.px[src]; v.py[dst] = v.py[src]; v.pz[dst] = v.pz[src];
                    v.mass[dst] = v.mass[src]; v.species[dst] = v.species[src];
                    v.collided[dst] = v.collided[src]; v.ever_dense[dst] = v.ever_dense[src];
                    if (v.spin) v.spin[dst] = v.spin[src];
                }
                ++w;
            }
            int n_cur = w;
            unsigned long long n_dec = 0, n_pblk = 0, n_el = 0, n_in = 0, n_fm = 0, n_tested = 0, n_ovf = 0;
            Real l_max_p = Real(0);

            if (kflags.enable_resonance_2to1_and_decays) {
                for (int k = 0; k < w && n_cur < v.stride; ++k) {
                    const int idx = base + k, res_id = v.species[idx];
                    if (!get_species_info(res_id).is_excited) continue;
                    const Real m_R = v.mass[idx], E_R = v.E[idx];
                    const ResonanceDecaySpec dspec = get_decay_spec(res_id);
                    Real br_w[3] = {};
                    const Real br_sum = eval_1to2_decay_branch_weights(res_id, m_R, use_med_xs_host, dspec, br_w);
                    if (br_sum <= Real(0)) continue;
                    PhiloxRng drng(cfg_.seed ^ 0xDEC41ULL, step_tag, static_cast<std::uint64_t>(idx));
                    if (drng.uniform_real() >= -std::expm1(-(br_sum / static_cast<Real>(phys::HBARC)) * (m_R / E_R) * dt_sub)) continue;

                    const Real tgt = drng.uniform_real() * br_sum;
                    Real acc = Real(0); int ch = 0;
                    for (int b = 0; b < dspec.n_branches; ++b) { acc += br_w[b]; if (tgt <= acc) { ch = b; break; } }
                    const int d1 = dspec.branches[ch].d1, d2 = dspec.branches[ch].d2;
                    const Real ma = static_cast<Real>(get_species_info(d1).pole_mass_gev);
                    const Real mb = static_cast<Real>(get_species_info(d2).pole_mass_gev);
                    if (!use_med_xs_host && m_R <= ma + mb + Real(1.0e-5)) continue;

                    const Real rx = v.x[idx], ry = v.y[idx], rz = v.z[idx];
                    const FourVector p_res{E_R, v.px[idx], v.py[idx], v.pz[idx]};
                    const Real cth = Real(1) - Real(2) * drng.uniform_real();
                    const Real phi = static_cast<Real>(phys::TWO_PI) * drng.uniform_real();
                    FourVector pa{}, pb{};
                    if (use_med_ec_host) {
                        const Real omega_in = E_R + qmd_detail::eval_pair_env_potential_gev(
                            v, base, n_cur, k, -1, res_id, rx, ry, rz, p_res.x, p_res.y, p_res.z,
                            -1, Real(0), Real(0), Real(0), Real(0), Real(0), Real(0), static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_);
                        const Real sth = std::sqrt(std::max(Real(0), Real(1) - cth * cth));
                        Real q_med = Real(0), jac_ratio = Real(1);
                        if (!qmd_detail::solve_qmd_2body_momenta(
                                v, base, n_cur, k, -1, d1, ma, rx, ry, rz, d2, mb, rx, ry, rz,
                                p_res.x, p_res.y, p_res.z, sth * std::cos(phi), sth * std::sin(phi), cth,
                                two_body_p_cm(m_R, ma, mb), omega_in, static_cast<Real>(cfg_.width_L_fm2), eos_, gcfg_, pa, pb,
                                use_med_xs_host ? &q_med : nullptr, use_med_xs_host ? &jac_ratio : nullptr)) continue;
                        if (use_med_xs_host && drng.uniform_real() * br_w[ch] >=
                                eval_1to2_decay_med_weight(res_id, ch, m_R, ma, mb, q_med, jac_ratio)) continue;
                    } else {
                        decay_isotropic_1to2(p_res, m_R, ma, mb, cth, phi, pa, pb);
                    }
                    if (cfg_.pauli_blocking) {
                        const int sp_sgn = (v.spin && v.spin[idx] < 0) ? -1 : +1;
                        const Real fa = qmd_detail::eval_wigner_pauli_host_or_dev(
                            v, base, n_cur, k, -1, d1, rx, ry, rz, pa.x, pa.y, pa.z,
                            static_cast<Real>(cfg_.width_L_fm2), gcfg_, sp_sgn, eos_.lorentz_wavepackets, cfg_.antisymmetrized);
                        const Real fb = qmd_detail::eval_wigner_pauli_host_or_dev(
                            v, base, n_cur, k, -1, d2, rx, ry, rz, pb.x, pb.y, pb.z,
                            static_cast<Real>(cfg_.width_L_fm2), gcfg_, -sp_sgn, eos_.lorentz_wavepackets, cfg_.antisymmetrized);
                        if (drng.uniform_real() >= (Real(1) - fa) * (Real(1) - fb)) { ++n_pblk; continue; }
                    }
                    v.species[idx] = d1; v.mass[idx] = ma;
                    v.E[idx] = pa.t; v.px[idx] = pa.x; v.py[idx] = pa.y; v.pz[idx] = pa.z;
                    v.collided[idx] = 4;
                    const int out2 = base + n_cur++;
                    v.active[out2] = 1; v.x[out2] = rx; v.y[out2] = ry; v.z[out2] = rz;
                    v.E[out2] = pb.t; v.px[out2] = pb.x; v.py[out2] = pb.y; v.pz[out2] = pb.z;
                    v.mass[out2] = mb; v.species[out2] = d2; v.collided[out2] = 4; v.ever_dense[out2] = v.ever_dense[idx];
                    ++n_dec;
                }
            }
            v.event_cnt[e] = n_cur;

            std::vector<std::uint32_t> hits;
            std::vector<Real> hit_w;
            for (int i = 1; i < n_cur; ++i) {
                for (int j = 0; j < i; ++j) {
                    if (cfg_.pauli_blocking && v.collided[base + j] < 0 && v.collided[base + j] == v.collided[base + i]) continue;
                    const Real dx = qmd_detail::min_image_delta(v.x[base + j] - v.x[base + i], lx, gcfg_.boundary);
                    const Real dy = qmd_detail::min_image_delta(v.y[base + j] - v.y[base + i], ly, gcfg_.boundary);
                    const Real dz = qmd_detail::min_image_delta(v.z[base + j] - v.z[base + i], lz, gcfg_.boundary);
                    const Real r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= r2_cut) continue;
                    const FourVector p1_ev{v.E[base + j], v.px[base + j], v.py[base + j], v.pz[base + j]};
                    const FourVector p2_ev{v.E[base + i], v.px[base + i], v.py[base + i], v.pz[base + i]};
                    const Real rho_ij = qmd_detail::eval_qmd_pair_cm_overlap(dx, dy, dz, p1_ev, p2_ev, inv_4Lc, norm_Lc);
                    if (rho_ij <= Real(0)) continue;
                    ++n_tested;
                    PairKinematics kin{};
                    const Real wt = qmd_detail::compute_pair_wtot_fm2(
                        v.species[base + j], v.mass[base + j], p1_ev,
                        v.species[base + i], v.mass[base + i], p2_ev,
                        xs_cfg_, kflags, rxn_cfg_.norms, use_med_xs_host, kin);
                    const Real prob = wt * dt_sub * rho_ij;
                    if (prob > l_max_p) l_max_p = prob;
                    if (prob > Real(1)) ++n_ovf;
                    const std::uint32_t pk = static_cast<std::uint32_t>(j) | (static_cast<std::uint32_t>(i) << 16);
                    PhiloxRng prng(cfg_.seed, step_tag, (static_cast<std::uint64_t>(e) << 32) | pk);
                    if (prng.uniform_real() < prob) { hits.push_back(pk); hit_w.push_back(wt); }
                }
            }
            if (!hits.empty()) {
                PhiloxRng srng(cfg_.seed ^ 0x511FFULL, step_tag, static_cast<std::uint64_t>(e));
                for (int k = static_cast<int>(hits.size()) - 1; k > 0; --k) {
                    const int j = static_cast<int>(srng.uniform_int(static_cast<std::uint32_t>(k + 1)));
                    std::swap(hits[k], hits[j]); std::swap(hit_w[k], hit_w[j]);
                }
                std::vector<std::uint8_t> busy(n_cur, 0);
                for (std::size_t h = 0; h < hits.size(); ++h) {
                    const int k1 = static_cast<int>(hits[h] & 0xFFFFU), k2 = static_cast<int>(hits[h] >> 16);
                    if (busy[k1] || busy[k2]) continue;
                    PhiloxRng crng(cfg_.seed ^ 0xA1B2C3ULL, step_tag, (static_cast<std::uint64_t>(e) << 32) | hits[h]);
                    const int rc = qmd_detail::commit_qmd_pair_reaction(
                        v, base, n_cur, k1, k2, hit_w[h], gcfg_, xs_cfg_, kflags, rxn_cfg_.norms,
                        eos_, static_cast<Real>(cfg_.width_L_fm2), cfg_.in_medium_energy_conservation,
                        cfg_.pauli_blocking, cfg_.antisymmetrized, crng, &n_pblk);
                    if (rc > 0) {
                        busy[k1] = busy[k2] = 1;
                        if (rc == 1) ++n_el; else if (rc == 2) ++n_in; else if (rc == 3) ++n_fm;
                    }
                }
            }
            portable_atomic_add_ull(&d_stats_.data()[0], n_tested);
            portable_atomic_add_ull(&d_stats_.data()[1], n_el);
            portable_atomic_add_ull(&d_stats_.data()[2], n_in);
            portable_atomic_add_ull(&d_stats_.data()[3], n_fm);
            portable_atomic_add_ull(&d_stats_.data()[4], n_dec);
            portable_atomic_add_ull(&d_stats_.data()[5], n_ovf);
            portable_atomic_add_ull(&d_stats_.data()[6], n_pblk);
            if (l_max_p > Real(0)) portable_atomic_max_double(d_max_prob_.data(), static_cast<double>(l_max_p));
        });
#endif
    }

    QmdConfig cfg_{};
    QmdEosParams eos_{};
    CrossSectionConfig xs_cfg_{};
    ReactionConfig rxn_cfg_{};
    GridConfig gcfg_{};
    std::uint64_t step_counter_ = 0;

    DeviceBuffer<int> d_event_cnt_, d_active_, d_species_, d_collided_;
    DeviceBuffer<std::uint8_t> d_ever_dense_;
    DeviceBuffer<std::int8_t> d_spin_;
    DeviceBuffer<Real> d_x_, d_y_, d_z_, d_E_, d_px_, d_py_, d_pz_, d_mass_;
    DeviceBuffer<Real> d_vx_, d_vy_, d_vz_, d_fx_, d_fy_, d_fz_, d_v_nuc_, d_v_coul_, d_rho_tilde_;
    DeviceBuffer<Real> d_x0_, d_y0_, d_z0_, d_px0_, d_py0_, d_pz0_;
    DeviceBuffer<SpectralNormTable> d_norms_;
    DeviceBuffer<unsigned long long> d_stats_;
    DeviceBuffer<double> d_max_prob_;

    HcgfGridSnapshot snap_;
    bool has_halo_snapshot_ = false;
    double halo_q_target_ = 0.0, halo_n_target_ = 0.0;
    std::vector<HostParticle> halo_snapshot_;
    ConservationQuantities init_cons_{};
#if TRANSPORT_HAS_CUDA
    DeviceBuffer<float> d_cg_raw_, d_cg_tmp_, d_cg_out_;
#endif
};

}  // namespace transport
