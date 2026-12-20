#pragma once

#include <cmath>
#include <cstdint>
#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"
#include "physics/coulomb_poisson.cuh"
#include "physics/species.cuh"
#include "sim/grid.cuh"
#include "sim/particles.cuh"

namespace transport {

enum class EOSPreset : int {
    None = 0,
    SkyrmeSoft = 1,   // Local Skyrme: K_0 = 200 MeV, C_md = 0
    MDSoft = 2,       // Momentum-dependent Skyrme: K_0 = 215 MeV, m*(p_F)/m = 0.70
    MDStiff = 3,      // Momentum-dependent Skyrme: K_0 = 380 MeV, m*(p_F)/m = 0.70
    SkyrmeStiff = 4,  // Local Skyrme: K_0 = 380 MeV, C_md = 0
    ChiEFT = 5        // N3LO Chiral EFT: K_0 = 240 MeV, E_sym = 31.7 MeV, L = 59.8 MeV, m_n* > m_p*
};

struct MeanFieldConfig {
    bool enabled = false;
    bool coulomb_enabled = false;
    EOSPreset preset = EOSPreset::None;
    HD_INLINE bool is_active() const { return enabled || coulomb_enabled; }
    double rho0_fm3 = 0.16;
    double A_sk_gev = -0.2096;
    double B_sk_gev = 0.1564;
    double sigma_exp = 1.26;
    double C_sk_gev = 0.0;                 // Extended 3-body Skyrme u^2 potential coeff (e_loc += (1/3) C_sk u^2)
    double D_sk_gev = 0.0;                 // Extended 4-body Skyrme u^3 potential coeff (e_loc += (1/4) D_sk u^3)
    bool extended_skyrme = false;
    double Q0_mev = -350.0;                // Saturation skewness Q_0 = 27 rho_0^3 d^3(E/A)/drho^3|_{rho_0} [MeV]
    double S_pot_gev = 0.0185;
    double gamma_sym = 0.75;
    bool extended_sym = false;             // 3-term extended symmetry potential S_pot * u * (a1 + a32*u^(1/2) + a2*u)
    double a1_sym = 1.0;
    double a32_sym = 0.0;
    double a2_sym = 0.0;
    double Ksym_mev = -110.0;              // Symmetry curvature K_sym = 9 rho_0^2 d^2 E_sym/drho^2|_{rho_0} [MeV]
    double C_md_gev = -0.2160;
    double C_md_iso_gev = 0.0;
    double Lambda_md_gev = 0.550;
    double md_sat_kappa = 0.0;             // Saturating MDI density factor psi(u) = (1 + kappa)/(1 + kappa*u)
    double md_lam_beta = 0.0;              // Density-dependent Lorentzian width Lambda(u) = Lambda_0 * [1 + beta*((u^2+1e-3)^(1/6) - 1.001^(1/6))]
    double K0_mev = 215.0;
    int gaussian_smooth_passes = 1;
};

inline void cold_fermi_md_factors(double u, double rho0_fm3, double Lambda_gev,
                                  double& alpha, double& u_dalpha, double& u2_d2alpha) {
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    const double x = pF / Lambda_gev;
    if (x < 1.0e-5) {
        alpha = 1.0 - 0.6 * x * x;
        u_dalpha = -0.4 * x * x;
        u2_d2alpha = -0.4 * x * x * (-1.0 / 3.0);
        return;
    }
    const double x2 = x * x, x3 = x2 * x;
    alpha = 3.0 * (x - std::atan(x)) / x3;
    const double x_da_dx = 3.0 / (x2 * (1.0 + x2)) - 3.0 * alpha;
    const double x2_d2a_dx2 = -6.0 * (1.0 + 2.0 * x2) / (x2 * (1.0 + x2) * (1.0 + x2)) - 4.0 * x_da_dx + 6.0 * alpha;
    u_dalpha = x_da_dx / 3.0;
    u2_d2alpha = (x2_d2a_dx2 - 2.0 * x_da_dx) / 9.0;
}

inline double cold_kin_plus_md_per_nucleon_gev(double u, double rho0_fm3,
                                               double C_md_gev, double Lambda_md_gev) {
    if (u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * rho0_fm3 * u);
    constexpr int N_Q = 32;
    const double dp = pF / N_Q;
    double kin_int = 0.0;
    for (int k = 0; k < N_Q; ++k) {
        const double p = (k + 0.5) * dp;
        kin_int += p * p * (std::sqrt(mN * mN + p * p) - mN) * dp;
    }
    double alpha = 1.0, da = 0.0, d2a = 0.0;
    cold_fermi_md_factors(u, rho0_fm3, Lambda_md_gev, alpha, da, d2a);
    return 3.0 * kin_int / (pF * pF * pF) + 0.5 * C_md_gev * u * alpha;
}

// Recalibrate minimal 2-term Skyrme (A_sk, B_sk, sigma_exp) from active (K0_mev, C_md_gev, Lambda_md_gev).
inline void recalibrate_mean_field_skyrme_from_md(MeanFieldConfig& cfg) {
    if (!cfg.enabled) return;
    constexpr double E_BIND_GEV = -0.0160, h = 1.0e-4;
    const double e0 = cold_kin_plus_md_per_nucleon_gev(1.0,     cfg.rho0_fm3, cfg.C_md_gev, cfg.Lambda_md_gev);
    const double ep = cold_kin_plus_md_per_nucleon_gev(1.0 + h, cfg.rho0_fm3, cfg.C_md_gev, cfg.Lambda_md_gev);
    const double em = cold_kin_plus_md_per_nucleon_gev(1.0 - h, cfg.rho0_fm3, cfg.C_md_gev, cfg.Lambda_md_gev);
    const double de = (ep - em) / (2.0 * h);
    const double d2e = (ep - 2.0 * e0 + em) / (h * h);
    const double denom = e0 - E_BIND_GEV - de;

    cfg.sigma_exp = (cfg.K0_mev * 1.0e-3 / 9.0 - d2e) / denom;
    cfg.B_sk_gev = ((cfg.sigma_exp + 1.0) / (cfg.sigma_exp - 1.0)) * denom;
    cfg.A_sk_gev = -2.0 * (de + (cfg.sigma_exp / (cfg.sigma_exp + 1.0)) * cfg.B_sk_gev);
    cfg.C_sk_gev = 0.0;
    cfg.D_sk_gev = 0.0;
    cfg.extended_skyrme = false;
}

// Calibrate 4-term Extended Skyrme U_loc(u) = A_sk*u + B_sk*u^(4/3) + C_sk*u^2 + D_sk*u^3 for BUU MeanFieldConfig.
inline void calibrate_mean_field_extended_skyrme(MeanFieldConfig& cfg, double K0_mev, double Q0_mev) {
    if (!cfg.enabled) return;
    constexpr double E_BIND_GEV = -0.0160, h = 2.0e-3;
    auto ek = [&](double u_v) { return cold_kin_plus_md_per_nucleon_gev(u_v, cfg.rho0_fm3, cfg.C_md_gev, cfg.Lambda_md_gev); };
    const double em2 = ek(1.0 - 2.0 * h), em1 = ek(1.0 - h), e0 = ek(1.0), ep1 = ek(1.0 + h), ep2 = ek(1.0 + 2.0 * h);
    const double d1 = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h);
    const double d2 = (-ep2 + 16.0 * ep1 - 30.0 * e0 + 16.0 * em1 - em2) / (12.0 * h * h);
    const double d3 = (ep2 - 2.0 * ep1 + 2.0 * em1 - em2) / (2.0 * h * h * h);
    const double r0 = E_BIND_GEV - e0, r1 = -d1, r2 = (K0_mev * 1.0e-3) / 9.0 - d2, r3 = (Q0_mev * 1.0e-3) / 27.0 - d3;
    const double c2 = (-81.0 / 10.0) * (r2 - 2.0 * (r1 - r0) - r3 / 3.0);
    const double c4 = (r3 + (8.0 / 27.0) * c2) / 6.0;
    const double c3 = (r1 - r0) - c2 / 3.0 - 2.0 * c4;
    const double c1 = r0 - c2 - c3 - c4;
    cfg.K0_mev = K0_mev; cfg.Q0_mev = Q0_mev; cfg.sigma_exp = 4.0 / 3.0;
    cfg.A_sk_gev = 2.0 * c1; cfg.B_sk_gev = (7.0 / 3.0) * c2; cfg.C_sk_gev = 3.0 * c3; cfg.D_sk_gev = 4.0 * c4;
    cfg.extended_skyrme = true;
}

template <typename T>
HD_INLINE T eval_mf_sym_pot_per_baryon(T u, const MeanFieldConfig& cfg) {
    if (u <= T(0)) return T(0);
    if (cfg.extended_sym) {
        return static_cast<T>(cfg.S_pot_gev) * u *
               (static_cast<T>(cfg.a1_sym) + static_cast<T>(cfg.a32_sym) * std::sqrt(u) + static_cast<T>(cfg.a2_sym) * u);
    }
    return static_cast<T>(cfg.S_pot_gev) * std::pow(u, static_cast<T>(cfg.gamma_sym));
}

template <typename T>
HD_INLINE T eval_mf_sym_pot_u2_dphi(T u, const MeanFieldConfig& cfg) {
    if (u <= T(0)) return T(0);
    if (cfg.extended_sym) {
        return static_cast<T>(cfg.S_pot_gev) * u *
               (T(0.5) * static_cast<T>(cfg.a32_sym) * std::sqrt(u) + static_cast<T>(cfg.a2_sym) * u);
    }
    return static_cast<T>(cfg.gamma_sym - 1.0) * static_cast<T>(cfg.S_pot_gev) * std::pow(u, static_cast<T>(cfg.gamma_sym));
}

// Cold BUU symmetry energy E_sym(u = rho/rho_0) [GeV] for flow-relative MD functional + local symmetry potential.
inline double mean_field_symmetry_energy_gev(double u, const MeanFieldConfig& cfg) {
    if (!cfg.enabled || u <= 1.0e-12) return 0.0;
    const double mN = phys::MASS_NUCLEON_AVG;
    const double pF = phys::HBARC * std::cbrt(1.5 * phys::PI * phys::PI * cfg.rho0_fm3 * u);
    const double e_kin_sym = (pF * pF) / (6.0 * std::sqrt(mN * mN + pF * pF));
    const double x = (cfg.Lambda_md_gev > 1.0e-9) ? (pF / cfg.Lambda_md_gev) : 0.0;
    const double e_md_sym = (std::fabs(cfg.C_md_gev) > 1.0e-12)
        ? (-cfg.C_md_gev * u * (x * x) / (6.0 * (1.0 + x * x) * (1.0 + x * x))) : 0.0;
    return e_kin_sym + e_md_sym + eval_mf_sym_pot_per_baryon(u, cfg);
}

inline void calibrate_mean_field_chieft_symmetry_eos(MeanFieldConfig& cfg,
                                                     double target_esym_gev = 0.03170,
                                                     double target_L_gev = 0.05980) {
    if (!cfg.enabled) return;
    cfg.extended_sym = false;
    cfg.S_pot_gev = 0.0; cfg.gamma_sym = 1.0;
    constexpr double h = 1.0e-3;
    const double ek0 = mean_field_symmetry_energy_gev(1.0, cfg);
    const double Lk = 3.0 * (mean_field_symmetry_energy_gev(1.0 + h, cfg) - mean_field_symmetry_energy_gev(1.0 - h, cfg)) / (2.0 * h);
    cfg.S_pot_gev = std::max(1.0e-4, target_esym_gev - ek0);
    cfg.gamma_sym = std::clamp((target_L_gev - Lk) / (3.0 * cfg.S_pot_gev), 0.10, 2.50);
}

inline void calibrate_mean_field_extended_symmetry_eos(MeanFieldConfig& cfg,
                                                       double target_esym_gev,
                                                       double target_L_gev,
                                                       double target_Ksym_gev) {
    if (!cfg.enabled) return;
    cfg.extended_sym = false; cfg.S_pot_gev = 0.0; cfg.gamma_sym = 1.0;
    constexpr double h = 2.0e-3;
    const double e0 = mean_field_symmetry_energy_gev(1.0, cfg);
    const double ep = mean_field_symmetry_energy_gev(1.0 + h, cfg), em = mean_field_symmetry_energy_gev(1.0 - h, cfg);
    const double Lk = 3.0 * (ep - em) / (2.0 * h), Kk = 9.0 * (ep - 2.0 * e0 + em) / (h * h);
    const double r0 = std::max(1.0e-4, target_esym_gev - e0), r1 = (target_L_gev - Lk) / 3.0, r2 = (target_Ksym_gev - Kk) / 9.0;
    const double s32 = 8.0 * (r1 - r0) - 4.0 * r2, s2 = 2.0 * r2 - 3.0 * (r1 - r0), s1 = r0 - s32 - s2;
    cfg.S_pot_gev = r0; cfg.a1_sym = s1 / r0; cfg.a32_sym = s32 / r0; cfg.a2_sym = s2 / r0;
    cfg.Ksym_mev = target_Ksym_gev * 1.0e3; cfg.extended_sym = true;
}

inline MeanFieldConfig make_mean_field_config(EOSPreset preset) {
    MeanFieldConfig cfg{};
    cfg.preset = preset;
    if (preset == EOSPreset::None) return cfg;
    cfg.enabled = true;
    cfg.rho0_fm3 = 0.16;
    cfg.S_pot_gev = 0.0185;
    cfg.gamma_sym = 0.75;
    cfg.Lambda_md_gev = 0.550;

    if (preset == EOSPreset::SkyrmeSoft)       { cfg.C_md_gev = 0.0;    cfg.K0_mev = 200.0; }
    else if (preset == EOSPreset::SkyrmeStiff) { cfg.C_md_gev = 0.0;    cfg.K0_mev = 380.0; }
    else if (preset == EOSPreset::MDSoft)      { cfg.C_md_gev = -0.216; cfg.K0_mev = 215.0; }
    else if (preset == EOSPreset::ChiEFT)      { cfg.C_md_gev = -0.216; cfg.K0_mev = 240.0; }
    else                                       { cfg.C_md_gev = -0.216; cfg.K0_mev = 380.0; }

    recalibrate_mean_field_skyrme_from_md(cfg);
    if (preset == EOSPreset::ChiEFT) calibrate_mean_field_chieft_symmetry_eos(cfg);
    return cfg;
}

inline double cold_eos_energy_per_nucleon_gev(double u, const MeanFieldConfig& cfg) {
    if (u <= 1.0e-12) return 0.0;
    return cold_kin_plus_md_per_nucleon_gev(u, cfg.rho0_fm3, cfg.C_md_gev, cfg.Lambda_md_gev) +
           0.5 * cfg.A_sk_gev * u + (cfg.B_sk_gev / (cfg.sigma_exp + 1.0)) * std::pow(u, cfg.sigma_exp) +
           (cfg.C_sk_gev / 3.0) * u * u + 0.25 * cfg.D_sk_gev * u * u * u;
}

struct MeanFieldView {
    MeanFieldConfig cfg;
    GridConfig gcfg;
    Real *rho_p = nullptr, *rho_n = nullptr;
    Real *px_sum = nullptr, *py_sum = nullptr, *pz_sum = nullptr;
    Real *psi_md = nullptr, *u_loc_p = nullptr, *u_loc_n = nullptr, *u_md_dual = nullptr;
    Real *rho_q = nullptr, *phi_coul = nullptr, *tmp_buf = nullptr;
};

namespace mf_detail {

HD_INLINE int wrap_or_clamp_idx(int idx, int n, BoundaryMode bmode) {
    if (bmode == BoundaryMode::PeriodicBox) {
        int r = idx % n;
        return (r < 0) ? (r + n) : r;
    }
    return (idx < 0) ? 0 : ((idx >= n) ? (n - 1) : idx);
}

HD_INLINE int cell_flat(int ix, int iy, int iz, const GridConfig& g) {
    return ix + g.nx * (iy + g.ny * iz);
}

template <typename T>
HD_INLINE bool cic_weights(T x, T y, T z, const GridConfig& g,
                           int& i0, int& j0, int& k0, T& fx, T& fy, T& fz) {
    const T xmin = static_cast<T>(g.xmin), xmax = static_cast<T>(g.xmax);
    const T ymin = static_cast<T>(g.ymin), ymax = static_cast<T>(g.ymax);
    const T zmin = static_cast<T>(g.zmin), zmax = static_cast<T>(g.zmax);
    if (g.boundary == BoundaryMode::OpenExpanding &&
        (x < xmin || x >= xmax || y < ymin || y >= ymax || z < zmin || z >= zmax)) {
        return false;
    }
    const T gx = (x - xmin) * (static_cast<T>(g.nx) / (xmax - xmin)) - T(0.5);
    const T gy = (y - ymin) * (static_cast<T>(g.ny) / (ymax - ymin)) - T(0.5);
    const T gz = (z - zmin) * (static_cast<T>(g.nz) / (zmax - zmin)) - T(0.5);
    const T flx = std::floor(gx), fly = std::floor(gy), flz = std::floor(gz);
    i0 = static_cast<int>(flx); j0 = static_cast<int>(fly); k0 = static_cast<int>(flz);
    fx = gx - flx; fy = gy - fly; fz = gz - flz;
    return true;
}

template <typename T>
HD_INLINE bool cic_stencil_8(T x, T y, T z, const GridConfig& g, int c8[8], T w8[8]) {
    int i0, j0, k0;
    T fx, fy, fz;
    if (!cic_weights(x, y, z, g, i0, j0, k0, fx, fy, fz)) return false;
    const int ix[2] = {wrap_or_clamp_idx(i0, g.nx, g.boundary), wrap_or_clamp_idx(i0 + 1, g.nx, g.boundary)};
    const int iy[2] = {wrap_or_clamp_idx(j0, g.ny, g.boundary), wrap_or_clamp_idx(j0 + 1, g.ny, g.boundary)};
    const int iz[2] = {wrap_or_clamp_idx(k0, g.nz, g.boundary), wrap_or_clamp_idx(k0 + 1, g.nz, g.boundary)};
    const T wx[2] = {T(1) - fx, fx}, wy[2] = {T(1) - fy, fy}, wz[2] = {T(1) - fz, fz};
    int m = 0;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx, ++m) {
                c8[m] = cell_flat(ix[dx], iy[dy], iz[dz], g);
                w8[m] = wx[dx] * wy[dy] * wz[dz];
            }
    return true;
}

HD_INLINE Real sample_cic_scalar(const Real* field, Real x, Real y, Real z, const GridConfig& g) {
    int c8[8]; Real w8[8];
    if (!cic_stencil_8(x, y, z, g, c8, w8)) return Real(0);
    Real val = Real(0);
    for (int m = 0; m < 8; ++m) val += w8[m] * field[c8[m]];
    return val;
}

template <typename FieldT>
HD_INLINE void cell_centered_grad(const FieldT* field, int ix, int iy, int iz,
                                  const GridConfig& g, double& gx, double& gy, double& gz) {
    const int ixp = wrap_or_clamp_idx(ix + 1, g.nx, g.boundary), ixm = wrap_or_clamp_idx(ix - 1, g.nx, g.boundary);
    const int iyp = wrap_or_clamp_idx(iy + 1, g.ny, g.boundary), iym = wrap_or_clamp_idx(iy - 1, g.ny, g.boundary);
    const int izp = wrap_or_clamp_idx(iz + 1, g.nz, g.boundary), izm = wrap_or_clamp_idx(iz - 1, g.nz, g.boundary);
    gx = (field[cell_flat(ixp, iy, iz, g)] - field[cell_flat(ixm, iy, iz, g)]) / (2.0 * g.dx());
    gy = (field[cell_flat(ix, iyp, iz, g)] - field[cell_flat(ix, iym, iz, g)]) / (2.0 * g.dy());
    gz = (field[cell_flat(ix, iy, izp, g)] - field[cell_flat(ix, iy, izm, g)]) / (2.0 * g.dz());
}

HD_INLINE void deposit_particle_baryon_cic(const ParticleSoAView& p, int i,
                                           Real norm_inv_n_dV, MeanFieldView& mf) {
    if (!p.active[i]) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    const bool do_nuc = mf.cfg.enabled && (p.freezeout_tag[i] == 0) && (sp.baryon_num > 0);
    const bool do_coul = mf.cfg.coulomb_enabled && (sp.charge != 0);
    if (!do_nuc && !do_coul) return;

    int c8[8]; Real w8[8];
    if (!cic_stencil_8(p.x[i], p.y[i], p.z[i], mf.gcfg, c8, w8)) return;

    Real zp = Real(0), zn = Real(0), pxw = Real(0), pyw = Real(0), pzw = Real(0);
    if (do_nuc) {
        Real wp = Real(0), wn = Real(0);
        get_effective_pn_weights(p.species[i], wp, wn);
        zp = wp * norm_inv_n_dV; zn = wn * norm_inv_n_dV;
        pxw = p.px[i] * norm_inv_n_dV; pyw = p.py[i] * norm_inv_n_dV; pzw = p.pz[i] * norm_inv_n_dV;
    }
    const Real inv_fo = (p.freezeout_tag[i] > 1) ? (Real(1) / static_cast<Real>(p.freezeout_tag[i])) : Real(1);
    const Real zq = do_coul ? (static_cast<Real>(sp.charge) * norm_inv_n_dV * inv_fo) : Real(0);

    for (int m = 0; m < 8; ++m) {
        const int c = c8[m];
        const Real w = w8[m];
        if (do_nuc) {
            if (zp > Real(0)) portable_atomic_add_real(&mf.rho_p[c], w * zp);
            if (zn > Real(0)) portable_atomic_add_real(&mf.rho_n[c], w * zn);
            portable_atomic_add_real(&mf.px_sum[c], w * pxw);
            portable_atomic_add_real(&mf.py_sum[c], w * pyw);
            portable_atomic_add_real(&mf.pz_sum[c], w * pzw);
        }
        if (do_coul) portable_atomic_add_real(&mf.rho_q[c], w * zq);
    }
}

HD_INLINE void sample_cic_flow_and_u(const MeanFieldView& mf, Real x, Real y, Real z,
                                     Real& u_out, Real& pfx, Real& pfy, Real& pfz) {
    u_out = Real(0); pfx = Real(0); pfy = Real(0); pfz = Real(0);
    int c8[8]; Real w8[8];
    if (!cic_stencil_8(x, y, z, mf.gcfg, c8, w8)) return;

    Real rho_tot = Real(0), pi_x = Real(0), pi_y = Real(0), pi_z = Real(0);
    for (int m = 0; m < 8; ++m) {
        const int c = c8[m];
        const Real w = w8[m];
        rho_tot += w * (mf.rho_p[c] + mf.rho_n[c]);
        pi_x += w * mf.px_sum[c]; pi_y += w * mf.py_sum[c]; pi_z += w * mf.pz_sum[c];
    }
    u_out = rho_tot / static_cast<Real>(mf.cfg.rho0_fm3);
    if (rho_tot > Real(1.0e-10)) {
        const Real inv_r = Real(1) / rho_tot;
        pfx = pi_x * inv_r; pfy = pi_y * inv_r; pfz = pi_z * inv_r;
    }
}

HD_INLINE void deposit_particle_md_psi_cic(const ParticleSoAView& p, int i,
                                           Real norm_inv_n_dV_rho0, MeanFieldView& mf) {
    if (!p.active[i] || p.freezeout_tag[i] != 0) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    if (sp.baryon_num == 0) return;

    int c8[8]; Real w8[8];
    if (!cic_stencil_8(p.x[i], p.y[i], p.z[i], mf.gcfg, c8, w8)) return;

    Real u_loc, pfx, pfy, pfz;
    sample_cic_flow_and_u(mf, p.x[i], p.y[i], p.z[i], u_loc, pfx, pfy, pfz);

    const Real inv_A = Real(1) / static_cast<Real>(sp.baryon_num);
    const Real qx = p.px[i] * inv_A - pfx, qy = p.py[i] * inv_A - pfy, qz = p.pz[i] * inv_A - pfz;
    const Real lam = static_cast<Real>(mf.cfg.Lambda_md_gev);
    const Real contrib = static_cast<Real>(sp.baryon_num) * norm_inv_n_dV_rho0 /
                         (Real(1) + (qx * qx + qy * qy + qz * qz) / (lam * lam));
    for (int m = 0; m < 8; ++m) portable_atomic_add_real(&mf.psi_md[c8[m]], w8[m] * contrib);
}

template <typename FieldT>
HD_INLINE void smooth_axis_cell(const FieldT* src, FieldT* dst, int cid, int axis, const GridConfig& g) {
    const int nx = g.nx, ny = g.ny, nz = g.nz;
    const int ix = cid % nx, iy = (cid / nx) % ny, iz = cid / (nx * ny);
    int ip_x = ix, ip_y = iy, ip_z = iz, im_x = ix, im_y = iy, im_z = iz;
    if (axis == 0)      { ip_x = wrap_or_clamp_idx(ix + 1, nx, g.boundary); im_x = wrap_or_clamp_idx(ix - 1, nx, g.boundary); }
    else if (axis == 1) { ip_y = wrap_or_clamp_idx(iy + 1, ny, g.boundary); im_y = wrap_or_clamp_idx(iy - 1, ny, g.boundary); }
    else                { ip_z = wrap_or_clamp_idx(iz + 1, nz, g.boundary); im_z = wrap_or_clamp_idx(iz - 1, nz, g.boundary); }

    dst[cid] = FieldT(0.50) * src[cid] +
               FieldT(0.25) * src[cell_flat(ip_x, ip_y, ip_z, g)] +
               FieldT(0.25) * src[cell_flat(im_x, im_y, im_z, g)];
}

HD_INLINE void eval_node_potentials(MeanFieldView& mf, int c) {
    const Real rp = mf.rho_p[c], rn = mf.rho_n[c], rb = rp + rn;
    if (rb <= Real(1.0e-12)) {
        mf.u_loc_p[c] = Real(0); mf.u_loc_n[c] = Real(0); mf.u_md_dual[c] = Real(0);
        return;
    }
    const Real u = rb / static_cast<Real>(mf.cfg.rho0_fm3);
    const Real delta = (rn - rp) / rb;
    const Real u_sk = static_cast<Real>(mf.cfg.A_sk_gev) * u +
                      static_cast<Real>(mf.cfg.B_sk_gev) * std::pow(u, static_cast<Real>(mf.cfg.sigma_exp)) +
                      static_cast<Real>(mf.cfg.C_sk_gev) * (u * u) +
                      static_cast<Real>(mf.cfg.D_sk_gev) * (u * u * u);
    const Real u_sym_iso = eval_mf_sym_pot_u2_dphi(u, mf.cfg) * (delta * delta);
    const Real u_sym = Real(2) * eval_mf_sym_pot_per_baryon(u, mf.cfg) * delta;
    const Real u_md_bg = Real(0.5) * static_cast<Real>(mf.cfg.C_md_gev) * mf.psi_md[c];

    mf.u_loc_p[c] = u_sk + u_sym_iso - u_sym + u_md_bg;
    mf.u_loc_n[c] = u_sk + u_sym_iso + u_sym + u_md_bg;
    mf.u_md_dual[c] = Real(0.5) * static_cast<Real>(mf.cfg.C_md_gev) * u;
}

HD_INLINE void kick_particle_vlasov(ParticleSoAView& p, int i, Real dt, const MeanFieldView& mf, double loc_cm[4]) {
    loc_cm[0] = loc_cm[1] = loc_cm[2] = loc_cm[3] = 0.0;
    if (!p.active[i]) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    const bool do_nuc = mf.cfg.enabled && (p.freezeout_tag[i] == 0) && (sp.baryon_num > 0);
    const bool do_coul = mf.cfg.coulomb_enabled && (sp.charge != 0);
    if (!do_nuc && !do_coul) return;

    int i0, j0, k0;
    Real wx, wy, wz;
    if (!cic_weights(p.x[i], p.y[i], p.z[i], mf.gcfg, i0, j0, k0, wx, wy, wz)) return;

    const int ix0 = wrap_or_clamp_idx(i0, mf.gcfg.nx, mf.gcfg.boundary), ix1 = wrap_or_clamp_idx(i0 + 1, mf.gcfg.nx, mf.gcfg.boundary);
    const int iy0 = wrap_or_clamp_idx(j0, mf.gcfg.ny, mf.gcfg.boundary), iy1 = wrap_or_clamp_idx(j0 + 1, mf.gcfg.ny, mf.gcfg.boundary);
    const int iz0 = wrap_or_clamp_idx(k0, mf.gcfg.nz, mf.gcfg.boundary), iz1 = wrap_or_clamp_idx(k0 + 1, mf.gcfg.nz, mf.gcfg.boundary);

    const int c000 = cell_flat(ix0, iy0, iz0, mf.gcfg), c100 = cell_flat(ix1, iy0, iz0, mf.gcfg);
    const int c010 = cell_flat(ix0, iy1, iz0, mf.gcfg), c110 = cell_flat(ix1, iy1, iz0, mf.gcfg);
    const int c001 = cell_flat(ix0, iy0, iz1, mf.gcfg), c101 = cell_flat(ix1, iy0, iz1, mf.gcfg);
    const int c011 = cell_flat(ix0, iy1, iz1, mf.gcfg), c111 = cell_flat(ix1, iy1, iz1, mf.gcfg);

    const Real mx = Real(1) - wx, my = Real(1) - wy, mz = Real(1) - wz;
    const Real w000 = mx * my * mz, w100 = wx * my * mz, w010 = mx * wy * mz, w110 = wx * wy * mz;
    const Real w001 = mx * my * wz, w101 = wx * my * wz, w011 = mx * wy * wz, w111 = wx * wy * wz;
    const Real inv_dx = static_cast<Real>(mf.gcfg.nx) / static_cast<Real>(mf.gcfg.xmax - mf.gcfg.xmin);
    const Real inv_dy = static_cast<Real>(mf.gcfg.ny) / static_cast<Real>(mf.gcfg.ymax - mf.gcfg.ymin);
    const Real inv_dz = static_cast<Real>(mf.gcfg.nz) / static_cast<Real>(mf.gcfg.zmax - mf.gcfg.zmin);

    auto sc_at = [&](const Real* f) -> Real {
        return w000 * f[c000] + w100 * f[c100] + w010 * f[c010] + w110 * f[c110] +
               w001 * f[c001] + w101 * f[c101] + w011 * f[c011] + w111 * f[c111];
    };
    auto gr_at = [&](const Real* f, Real& gx, Real& gy, Real& gz) {
        const Real v000 = f[c000], v100 = f[c100], v010 = f[c010], v110 = f[c110];
        const Real v001 = f[c001], v101 = f[c101], v011 = f[c011], v111 = f[c111];
        gx = (my * mz * (v100 - v000) + wy * mz * (v110 - v010) + my * wz * (v101 - v001) + wy * wz * (v111 - v011)) * inv_dx;
        gy = (mx * mz * (v010 - v000) + wx * mz * (v110 - v100) + mx * wz * (v011 - v001) + wx * wz * (v111 - v101)) * inv_dy;
        gz = (mx * my * (v001 - v000) + wx * my * (v101 - v100) + mx * wy * (v011 - v010) + wx * wy * (v111 - v110)) * inv_dz;
    };

    Real fx = Real(0), fy = Real(0), fz = Real(0);
    if (do_coul) {
        Real gcx, gcy, gcz;
        gr_at(mf.phi_coul, gcx, gcy, gcz);
        const Real Q = static_cast<Real>(sp.charge);
        fx -= Q * gcx; fy -= Q * gcy; fz -= Q * gcz;
    }

    if (do_nuc) {
        Real Z = Real(0), N = Real(0);
        get_effective_pn_weights(p.species[i], Z, N);
        const Real A = static_cast<Real>(sp.baryon_num);
        Real gpx, gpy, gpz, gnx, gny, gnz;
        gr_at(mf.u_loc_p, gpx, gpy, gpz);
        gr_at(mf.u_loc_n, gnx, gny, gnz);
        fx += -Z * gpx - N * gnx;
        fy += -Z * gpy - N * gny;
        fz += -Z * gpz - N * gnz;

        if (std::fabs(static_cast<Real>(mf.cfg.C_md_gev)) > Real(1.0e-12)) {
            const Real rho_tot = sc_at(mf.rho_p) + sc_at(mf.rho_n);
            Real pfx = Real(0), pfy = Real(0), pfz = Real(0);
            if (rho_tot > Real(1.0e-10)) {
                const Real inv_r = Real(1) / rho_tot;
                pfx = sc_at(mf.px_sum) * inv_r; pfy = sc_at(mf.py_sum) * inv_r; pfz = sc_at(mf.pz_sum) * inv_r;
            }
            Real gmdx, gmdy, gmdz;
            gr_at(mf.u_md_dual, gmdx, gmdy, gmdz);

            const Real inv_A = Real(1) / A;
            const Real qx = p.px[i] * inv_A - pfx, qy = p.py[i] * inv_A - pfy, qz = p.pz[i] * inv_A - pfz;
            const Real lam = static_cast<Real>(mf.cfg.Lambda_md_gev);
            const Real inv_lam2 = Real(1) / (lam * lam);
            const Real denom = Real(1) + (qx * qx + qy * qy + qz * qz) * inv_lam2;
            const Real md_coef = -A / denom;
            fx += md_coef * gmdx; fy += md_coef * gmdy; fz += md_coef * gmdz;

            if (rho_tot > Real(1.0e-4)) {
                const Real u_dual = sc_at(mf.u_md_dual);
                Real grpx, grpy, grpz, grnx, grny, grnz;
                gr_at(mf.rho_p, grpx, grpy, grpz);
                gr_at(mf.rho_n, grnx, grny, grnz);
                const Real grx = grpx + grnx, gry = grpy + grny, grz = grpz + grnz;

                Real gpix_x, gpix_y, gpix_z, gpiy_x, gpiy_y, gpiy_z, gpiz_x, gpiz_y, gpiz_z;
                gr_at(mf.px_sum, gpix_x, gpix_y, gpix_z);
                gr_at(mf.py_sum, gpiy_x, gpiy_y, gpiy_z);
                gr_at(mf.pz_sum, gpiz_x, gpiz_y, gpiz_z);

                const Real inv_rho = Real(1) / rho_tot;
                const Real pf_coef = -(Real(2) * A * u_dual * inv_lam2) / (denom * denom);
                fx += pf_coef * ((qx * (gpix_x - pfx * grx) + qy * (gpiy_x - pfy * grx) + qz * (gpiz_x - pfz * grx)) * inv_rho);
                fy += pf_coef * ((qx * (gpix_y - pfx * gry) + qy * (gpiy_y - pfy * gry) + qz * (gpiz_y - pfz * gry)) * inv_rho);
                fz += pf_coef * ((qx * (gpix_z - pfx * grz) + qy * (gpiy_z - pfy * grz) + qz * (gpiz_z - pfz * grz)) * inv_rho);
            }
        }
    }

    const Real dpx = fx * dt, dpy = fy * dt, dpz = fz * dt;
    const Real inv_fo = (p.freezeout_tag[i] > 1) ? (Real(1) / static_cast<Real>(p.freezeout_tag[i])) : Real(1);
    p.px[i] += dpx; p.py[i] += dpy; p.pz[i] += dpz;
    loc_cm[0] = static_cast<double>(dpx * inv_fo);
    loc_cm[1] = static_cast<double>(dpy * inv_fo);
    loc_cm[2] = static_cast<double>(dpz * inv_fo);
    loc_cm[3] = static_cast<double>(p.mass[i] * inv_fo);
}

HD_INLINE void remove_lattice_cm_impulse(ParticleSoAView& p, int i, const MeanFieldConfig& cfg,
                                         Real corr_x, Real corr_y, Real corr_z) {
    if (!p.active[i]) return;
    const SpeciesInfo sp = get_species_info(p.species[i]);
    const bool do_nuc = cfg.enabled && (p.freezeout_tag[i] == 0) && (sp.baryon_num > 0);
    const bool do_coul = cfg.coulomb_enabled && (sp.charge != 0);
    if (!do_nuc && !do_coul) return;
    const Real m = p.mass[i];
    p.px[i] -= m * corr_x; p.py[i] -= m * corr_y; p.pz[i] -= m * corr_z;
    p.E[i] = std::sqrt(m * m + p.px[i] * p.px[i] + p.py[i] * p.py[i] + p.pz[i] * p.pz[i]);
}

HD_INLINE void drift_particle_vlasov(ParticleSoAView& p, int i, Real dt, const MeanFieldView& mf) {
    if (!p.active[i]) return;
    const Real inv_E = Real(1) / p.E[i];
    Real vx = p.px[i] * inv_E, vy = p.py[i] * inv_E, vz = p.pz[i] * inv_E;

    const int bnum = get_species_info(p.species[i]).baryon_num;
    if (bnum > 0 && p.freezeout_tag[i] == 0 && mf.cfg.enabled &&
        std::fabs(static_cast<Real>(mf.cfg.C_md_gev)) > Real(1.0e-12)) {
        Real u_loc, pfx, pfy, pfz;
        sample_cic_flow_and_u(mf, p.x[i], p.y[i], p.z[i], u_loc, pfx, pfy, pfz);
        const Real inv_A = Real(1) / static_cast<Real>(bnum);
        const Real qx = p.px[i] * inv_A - pfx, qy = p.py[i] * inv_A - pfy, qz = p.pz[i] * inv_A - pfz;
        const Real lam = static_cast<Real>(mf.cfg.Lambda_md_gev);
        const Real inv_lam2 = Real(1) / (lam * lam);
        const Real denom = Real(1) + (qx * qx + qy * qy + qz * qz) * inv_lam2;
        const Real u_dual = sample_cic_scalar(mf.u_md_dual, p.x[i], p.y[i], p.z[i], mf.gcfg);
        const Real dv_coef = -(Real(2) * u_dual * inv_lam2) / (denom * denom);
        vx += dv_coef * qx; vy += dv_coef * qy; vz += dv_coef * qz;
        const Real v2 = vx * vx + vy * vy + vz * vz;
        if (v2 > Real(0.9990)) {
            const Real sc = Real(0.9995) / std::sqrt(v2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    Real nx = p.x[i] + vx * dt, ny = p.y[i] + vy * dt, nz = p.z[i] + vz * dt;
    if (mf.gcfg.boundary == BoundaryMode::PeriodicBox) {
        nx = detail::wrap_periodic(nx, static_cast<Real>(mf.gcfg.xmin), static_cast<Real>(mf.gcfg.lx()));
        ny = detail::wrap_periodic(ny, static_cast<Real>(mf.gcfg.ymin), static_cast<Real>(mf.gcfg.ly()));
        nz = detail::wrap_periodic(nz, static_cast<Real>(mf.gcfg.zmin), static_cast<Real>(mf.gcfg.lz()));
    }
    p.x[i] = nx; p.y[i] = ny; p.z[i] = nz; p.t[i] += dt;
}

HD_INLINE Real eval_particle_potential_gev(const MeanFieldView& mf, int species_id,
                                           Real x, Real y, Real z, Real px, Real py, Real pz) {
    const SpeciesInfo sp = get_species_info(species_id);
    Real u_tot = Real(0);
    if (mf.cfg.coulomb_enabled && sp.charge != 0 && mf.phi_coul != nullptr) {
        u_tot += static_cast<Real>(sp.charge) * sample_cic_scalar(mf.phi_coul, x, y, z, mf.gcfg);
    }
    if (!mf.cfg.enabled || sp.baryon_num == 0) return u_tot;

    Real Z = Real(0), N = Real(0);
    get_effective_pn_weights(species_id, Z, N);
    const Real A = static_cast<Real>(sp.baryon_num);
    u_tot += Z * sample_cic_scalar(mf.u_loc_p, x, y, z, mf.gcfg) +
             N * sample_cic_scalar(mf.u_loc_n, x, y, z, mf.gcfg);
    if (std::fabs(static_cast<Real>(mf.cfg.C_md_gev)) > Real(1.0e-12)) {
        Real u_loc, pfx, pfy, pfz;
        sample_cic_flow_and_u(mf, x, y, z, u_loc, pfx, pfy, pfz);
        const Real u_dual = sample_cic_scalar(mf.u_md_dual, x, y, z, mf.gcfg);
        const Real inv_A = Real(1) / A;
        const Real qx = px * inv_A - pfx, qy = py * inv_A - pfy, qz = pz * inv_A - pfz;
        const Real lam = static_cast<Real>(mf.cfg.Lambda_md_gev);
        u_tot += (A * u_dual) / (Real(1) + (qx * qx + qy * qy + qz * qz) / (lam * lam));
    }
    return u_tot;
}

// Exact analytical derivatives at fixed lab pair momentum P = (Px, Py, Pz) and CM unit vector n = (nx, ny, nz):
//   M34 = sqrt(m3^2 + q^2) + sqrt(m4^2 + q^2)
//   dEkin_dq = d(E3 + E4)/dq = q * M34^2 / (E_kin * e3s * e4s)
//   g = dp3/dq = -dp4/dq = n + c3_prime * P
HD_INLINE void two_body_dp_dq(Real m3, Real m4,
                              Real Px, Real Py, Real Pz,
                              Real nx, Real ny, Real nz, Real q,
                              Real& out_M34, Real& out_dEkin_dq,
                              Real& out_gx, Real& out_gy, Real& out_gz) {
    const Real P2 = Px * Px + Py * Py + Pz * Pz;
    const Real q2 = q * q;
    const Real e3s = std::sqrt(m3 * m3 + q2);
    const Real e4s = std::sqrt(m4 * m4 + q2);
    const Real M34 = e3s + e4s;
    out_M34 = M34;
    constexpr Real q_eps = (sizeof(Real) == 4) ? Real(1.0e-7) : static_cast<Real>(1.0e-14);
    if (e3s <= q_eps || e4s <= q_eps || M34 <= q_eps) {
        out_dEkin_dq = Real(0);
        out_gx = nx; out_gy = ny; out_gz = nz;
        return;
    }
    const Real E_kin = std::sqrt(M34 * M34 + P2);
    const Real e34 = e3s * e4s;
    out_dEkin_dq = (q * M34 * M34) / (E_kin * e34);
    const Real Pn = Px * nx + Py * ny + Pz * nz;
    const Real term_mass = (q * (m4 * m4 - m3 * m3)) / (e34 * M34 * M34);
    const Real E_plus_M = E_kin + M34;
    const Real term_boost = (Pn / (M34 * E_plus_M)) * (Real(1) - (q2 * E_plus_M) / (E_kin * e34));
    const Real c3p = term_mass + term_boost;
    out_gx = nx + c3p * Px;
    out_gy = ny + c3p * Py;
    out_gz = nz + c3p * Pz;
}

HD_INLINE Real clamp_jacobian_ratio(Real dEkin_dq, Real dUmd_dq) {
    if (dEkin_dq <= Real(1.0e-12)) return Real(1);
    const Real dmin = Real(0.20) * dEkin_dq;
    const Real den = (dEkin_dq + dUmd_dq > dmin) ? (dEkin_dq + dUmd_dq) : dmin;
    const Real ratio = dEkin_dq / den;
    return (ratio < Real(1.25)) ? ratio : Real(1.25);
}

template <typename EvalFn>
HD_INLINE bool illinois_solve_q_1d(EvalFn&& eval_fn, Real q_vac_guess, Real& q_fin) {
    Real q_lo = Real(0), f_lo = eval_fn(Real(0));
    if (f_lo >= Real(-1.0e-6)) return false;
    Real q_hi = (q_vac_guess > Real(0.05)) ? (Real(1.25) * q_vac_guess + Real(0.10)) : Real(0.25);
    Real f_hi = eval_fn(q_hi);
    for (int ex = 0; ex < 6 && f_hi < Real(0); ++ex) {
        q_lo = q_hi; f_lo = f_hi;
        q_hi *= Real(1.85);
        f_hi = eval_fn(q_hi);
    }
    if (f_hi < Real(0)) return false;

    q_fin = Real(0.5) * (q_lo + q_hi);
    bool converged = false;
    int prev_side = 0;
    constexpr Real f_tol = (sizeof(Real) == 4) ? Real(1.0e-6) : static_cast<Real>(1.0e-12);
    for (int it = 0; it < 14; ++it) {
        const Real df = f_hi - f_lo;
        Real q_mid = (std::fabs(df) > Real(1.0e-15)) ? (q_lo - f_lo * (q_hi - q_lo) / df) : Real(0.5) * (q_lo + q_hi);
        const Real pad = Real(1.0e-7) * (q_hi - q_lo);
        if (q_mid <= q_lo + pad || q_mid >= q_hi - pad) q_mid = Real(0.5) * (q_lo + q_hi);
        const Real f_mid = eval_fn(q_mid);
        if (std::fabs(f_mid) < f_tol || (q_hi - q_lo) < f_tol) {
            q_fin = q_mid;
            converged = true;
            break;
        }
        if (f_mid < Real(0)) {
            q_lo = q_mid; f_lo = f_mid;
            if (prev_side < 0) f_hi *= Real(0.5);
            prev_side = -1;
        } else {
            q_hi = q_mid; f_hi = f_mid;
            if (prev_side > 0) f_lo *= Real(0.5);
            prev_side = +1;
        }
    }
    if (!converged) {
        q_fin = Real(0.5) * (q_lo + q_hi);
        (void)eval_fn(q_fin);
    }
    return true;
}

HD_FUNC bool solve_in_medium_2body_momenta(const MeanFieldView& mf,
                                           int id3, Real m3, Real x3, Real y3, Real z3,
                                           int id4, Real m4, Real x4, Real y4, Real z4,
                                           Real Px, Real Py, Real Pz,
                                           Real nx, Real ny, Real nz,
                                           Real q_vac_guess, Real omega_target,
                                           Real& E3, Real& p3x, Real& p3y, Real& p3z,
                                           Real& E4, Real& p4x, Real& p4y, Real& p4z,
                                           Real* out_q_med = nullptr,
                                           Real* out_jac_ratio = nullptr) {
    const Real P2 = Px * Px + Py * Py + Pz * Pz;
    const bool has_md = mf.cfg.enabled && (std::fabs(static_cast<Real>(mf.cfg.C_md_gev)) > Real(1.0e-12));
    const Real lam = static_cast<Real>(mf.cfg.Lambda_md_gev);
    const Real inv_lam2 = has_md ? (Real(1) / (lam * lam)) : Real(0);

    auto prep_site = [&](int id, Real x, Real y, Real z,
                         Real& u_base, Real& a_udual, Real& inv_A, Real& pfx, Real& pfy, Real& pfz) {
        const SpeciesInfo sp = get_species_info(id);
        u_base = a_udual = inv_A = pfx = pfy = pfz = Real(0);
        if (mf.cfg.coulomb_enabled && sp.charge != 0 && mf.phi_coul != nullptr) {
            u_base += static_cast<Real>(sp.charge) * sample_cic_scalar(mf.phi_coul, x, y, z, mf.gcfg);
        }
        if (!mf.cfg.enabled || sp.baryon_num == 0) return;
        Real Z = Real(0), N = Real(0);
        get_effective_pn_weights(id, Z, N);
        const Real A = static_cast<Real>(sp.baryon_num);
        u_base += Z * sample_cic_scalar(mf.u_loc_p, x, y, z, mf.gcfg) +
                  N * sample_cic_scalar(mf.u_loc_n, x, y, z, mf.gcfg);
        if (has_md) {
            Real u_loc = Real(0);
            sample_cic_flow_and_u(mf, x, y, z, u_loc, pfx, pfy, pfz);
            a_udual = A * sample_cic_scalar(mf.u_md_dual, x, y, z, mf.gcfg);
            inv_A = Real(1) / A;
        }
    };

    Real ub3, aud3, invA3, pfx3, pfy3, pfz3, ub4, aud4, invA4, pfx4, pfy4, pfz4;
    prep_site(id3, x3, y3, z3, ub3, aud3, invA3, pfx3, pfy3, pfz3);
    prep_site(id4, x4, y4, z4, ub4, aud4, invA4, pfx4, pfy4, pfz4);
    const Real u_const = ub3 + ub4 - omega_target;

    auto eval_q = [&](Real q) -> Real {
        const Real e3s = std::sqrt(m3 * m3 + q * q), e4s = std::sqrt(m4 * m4 + q * q);
        const Real inv_W = Real(1) / (e3s + e4s);
        const Real ux = Px * inv_W, uy = Py * inv_W, uz = Pz * inv_W;
        const Real gam = std::sqrt(Real(1) + P2 * inv_W * inv_W);
        const Real qnx = q * nx, qny = q * ny, qnz = q * nz;
        const Real alpha = (ux * qnx + uy * qny + uz * qnz) / (Real(1) + gam);
        const Real d3x = qnx + (alpha + e3s) * ux, d3y = qny + (alpha + e3s) * uy, d3z = qnz + (alpha + e3s) * uz;
        const Real d4x = -qnx + (-alpha + e4s) * ux, d4y = -qny + (-alpha + e4s) * uy, d4z = -qnz + (-alpha + e4s) * uz;
        E3 = std::sqrt(m3 * m3 + d3x * d3x + d3y * d3y + d3z * d3z);
        E4 = std::sqrt(m4 * m4 + d4x * d4x + d4y * d4y + d4z * d4z);
        p3x = d3x; p3y = d3y; p3z = d3z;
        p4x = d4x; p4y = d4y; p4z = d4z;
        Real u_md = Real(0);
        if (aud3 != Real(0)) {
            const Real q3x = d3x * invA3 - pfx3, q3y = d3y * invA3 - pfy3, q3z = d3z * invA3 - pfz3;
            u_md += aud3 / (Real(1) + (q3x * q3x + q3y * q3y + q3z * q3z) * inv_lam2);
        }
        if (aud4 != Real(0)) {
            const Real q4x = d4x * invA4 - pfx4, q4y = d4y * invA4 - pfy4, q4z = d4z * invA4 - pfz4;
            u_md += aud4 / (Real(1) + (q4x * q4x + q4y * q4y + q4z * q4z) * inv_lam2);
        }
        return E3 + E4 + u_const + u_md;
    };

    Real q_fin = Real(0);
    if (!illinois_solve_q_1d(eval_q, q_vac_guess, q_fin)) return false;
    if (out_q_med != nullptr) *out_q_med = q_fin;
    if (out_jac_ratio != nullptr) {
        if (!has_md || (aud3 == Real(0) && aud4 == Real(0))) {
            *out_jac_ratio = Real(1);
        } else {
            Real M34 = Real(0), dEkin_dq = Real(0), gx = Real(0), gy = Real(0), gz = Real(0);
            two_body_dp_dq(m3, m4, Px, Py, Pz, nx, ny, nz, q_fin, M34, dEkin_dq, gx, gy, gz);
            Real dUmd_dq = Real(0);
            if (aud3 != Real(0)) {
                const Real q3x = p3x * invA3 - pfx3, q3y = p3y * invA3 - pfy3, q3z = p3z * invA3 - pfz3;
                const Real D3 = Real(1) + (q3x * q3x + q3y * q3y + q3z * q3z) * inv_lam2;
                dUmd_dq += -(Real(2) * aud3 * invA3 * inv_lam2 / (D3 * D3)) * (q3x * gx + q3y * gy + q3z * gz);
            }
            if (aud4 != Real(0)) {
                const Real q4x = p4x * invA4 - pfx4, q4y = p4y * invA4 - pfy4, q4z = p4z * invA4 - pfz4;
                const Real D4 = Real(1) + (q4x * q4x + q4y * q4y + q4z * q4z) * inv_lam2;
                dUmd_dq += +(Real(2) * aud4 * invA4 * inv_lam2 / (D4 * D4)) * (q4x * gx + q4y * gy + q4z * gz);
            }
            *out_jac_ratio = clamp_jacobian_ratio(dEkin_dq, dUmd_dq);
        }
    }
    return true;
}

HD_INLINE void accum_kin_cm_particle(const ParticleSoAView& p, int i, double* acc5) {
    if (!p.active[i]) return;
    const int bnum = get_species_info(p.species[i]).baryon_num;
    portable_atomic_add_double(&acc5[0], p.E[i]);
    portable_atomic_add_double(&acc5[1], p.px[i]);
    portable_atomic_add_double(&acc5[2], p.py[i]);
    portable_atomic_add_double(&acc5[3], p.pz[i]);
    portable_atomic_add_double(&acc5[4], (bnum > 0) ? static_cast<double>(bnum) : 1.0);
}

HD_INLINE void accum_peculiar_virial_particle(const ParticleSoAView& p, int i,
                                              double cx, double cy, double cz, double* virial_acc) {
    if (!p.active[i]) return;
    const int bnum = get_species_info(p.species[i]).baryon_num;
    const double W = (bnum > 0) ? static_cast<double>(bnum) : 1.0;
    const double dpx = p.px[i] - W * cx, dpy = p.py[i] - W * cy, dpz = p.pz[i] - W * cz;
    portable_atomic_add_double(virial_acc, (p.px[i] * dpx + p.py[i] * dpy + p.pz[i] * dpz) / p.E[i]);
}

HD_INLINE void scale_peculiar_momentum_particle(ParticleSoAView& p, int i,
                                                double cx, double cy, double cz, double lam) {
    if (!p.active[i]) return;
    const int bnum = get_species_info(p.species[i]).baryon_num;
    const double W = (bnum > 0) ? static_cast<double>(bnum) : 1.0;
    const double mx = W * cx, my = W * cy, mz = W * cz, m = p.mass[i];
    p.px[i] = mx + lam * (p.px[i] - mx);
    p.py[i] = my + lam * (p.py[i] - my);
    p.pz[i] = mz + lam * (p.pz[i] - mz);
    p.E[i] = ::sqrt(m * m + p.px[i] * p.px[i] + p.py[i] * p.py[i] + p.pz[i] * p.pz[i]);
}

#if TRANSPORT_HAS_CUDA
__global__ void deposit_baryon_cic_kernel(ParticleSoAView p, Real norm_inv, MeanFieldView mf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) deposit_particle_baryon_cic(p, i, norm_inv, mf);
}
__global__ void deposit_md_psi_cic_kernel(ParticleSoAView p, Real norm_inv, MeanFieldView mf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) deposit_particle_md_psi_cic(p, i, norm_inv, mf);
}
__global__ void smooth_axis_kernel(const Real* src, Real* dst, int n_cells, int axis, GridConfig g) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n_cells) smooth_axis_cell(src, dst, c, axis, g);
}
__global__ void eval_potentials_kernel(MeanFieldView mf, int n_cells) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n_cells) eval_node_potentials(mf, c);
}
__global__ void kick_vlasov_kernel(ParticleSoAView p, Real dt, MeanFieldView mf, double* cm_accum) {
    __shared__ double s_cm[4][256];
    const int tid = threadIdx.x, i = blockIdx.x * blockDim.x + tid;
    double loc_cm[4] = {};
    if (i < p.n) kick_particle_vlasov(p, i, dt, mf, loc_cm);
    for (int k = 0; k < 4; ++k) s_cm[k][tid] = loc_cm[k];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { for (int k = 0; k < 4; ++k) s_cm[k][tid] += s_cm[k][tid + stride]; }
        __syncthreads();
    }
    if (tid == 0 && s_cm[3][0] > 0.0) {
        for (int k = 0; k < 4; ++k) portable_atomic_add_double(&cm_accum[k], s_cm[k][0]);
    }
}
__global__ void remove_cm_impulse_kernel(ParticleSoAView p, MeanFieldConfig cfg, Real cx, Real cy, Real cz) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) remove_lattice_cm_impulse(p, i, cfg, cx, cy, cz);
}
__global__ void drift_vlasov_kernel(ParticleSoAView p, Real dt, MeanFieldView mf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) drift_particle_vlasov(p, i, dt, mf);
}
__global__ void accum_kin_cm_kernel(ParticleSoAView p, double* acc5) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) accum_kin_cm_particle(p, i, acc5);
}
__global__ void accum_virial_kernel(ParticleSoAView p, double cx, double cy, double cz, double* vir) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) accum_peculiar_virial_particle(p, i, cx, cy, cz, vir);
}
__global__ void scale_peculiar_kernel(ParticleSoAView p, double cx, double cy, double cz, double lam) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) scale_peculiar_momentum_particle(p, i, cx, cy, cz, lam);
}
#endif

}  // namespace mf_detail

class MeanFieldGrid {
public:
    MeanFieldGrid() = default;
    MeanFieldGrid(const MeanFieldConfig& cfg, const GridConfig& gcfg) { configure(cfg, gcfg); }

    void configure(const MeanFieldConfig& cfg, const GridConfig& gcfg) {
        cfg_ = cfg;
        gcfg_ = gcfg;
        const int nc = gcfg_.num_cells();
        for (auto* b : {&rho_p_, &rho_n_, &px_sum_, &py_sum_, &pz_sum_, &psi_md_}) b->resize(nc);
        for (auto* b : {&u_loc_p_, &u_loc_n_, &u_md_dual_, &rho_q_, &phi_coul_raw_, &phi_coul_, &tmp_buf_}) {
            b->resize(nc); b->zero();
        }
        cm_accum_.resize(6); cm_accum_.zero();
        if (cfg_.coulomb_enabled && nc > 0) poisson_solver_.configure(gcfg_);
    }

    void rebuild_potentials(ParticleSystem& particles, int n_test, bool update_coulomb = true) {
        if (!cfg_.is_active()) return;
        const bool do_coul = cfg_.coulomb_enabled && update_coulomb;
        if (!cfg_.enabled && !do_coul) return;
        const int np = particles.slot_size(), nc = gcfg_.num_cells();
        if (nc == 0) return;

        if (cfg_.enabled) {
            for (auto* b : {&rho_p_, &rho_n_, &px_sum_, &py_sum_, &pz_sum_, &psi_md_}) b->zero();
        }
        if (do_coul) rho_q_.zero();
        if (np == 0) {
            if (cfg_.enabled) { u_loc_p_.zero(); u_loc_n_.zero(); u_md_dual_.zero(); }
            if (do_coul) { phi_coul_raw_.zero(); phi_coul_.zero(); }
            return;
        }

        ParticleSoAView pv = particles.view();
        MeanFieldView mfv = view();
        mfv.cfg.coulomb_enabled = do_coul;
        const Real inv_n_dV = static_cast<Real>(1.0 / (static_cast<double>(n_test) * gcfg_.cell_volume_fm3()));

#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        const int p_blocks = (np + TPB - 1) / TPB, c_blocks = (nc + TPB - 1) / TPB;
        mf_detail::deposit_baryon_cic_kernel<<<p_blocks, TPB>>>(pv, inv_n_dV, mfv);
        CUDA_CHECK(cudaGetLastError());
#else
        for (int i = 0; i < np; ++i) mf_detail::deposit_particle_baryon_cic(pv, i, inv_n_dV, mfv);
#endif

        if (cfg_.enabled) {
            for (int pass = 0; pass < cfg_.gaussian_smooth_passes; ++pass) {
                for (auto* b : {&rho_p_, &rho_n_, &px_sum_, &py_sum_, &pz_sum_}) smooth_field_3d(*b);
            }
            if (std::fabs(cfg_.C_md_gev) > 1.0e-12) {
                mfv = view();
                const Real inv_md = inv_n_dV / static_cast<Real>(cfg_.rho0_fm3);
#if TRANSPORT_HAS_CUDA
                mf_detail::deposit_md_psi_cic_kernel<<<p_blocks, TPB>>>(pv, inv_md, mfv);
                CUDA_CHECK(cudaGetLastError());
#else
                for (int i = 0; i < np; ++i) mf_detail::deposit_particle_md_psi_cic(pv, i, inv_md, mfv);
#endif
                for (int pass = 0; pass < cfg_.gaussian_smooth_passes; ++pass) smooth_field_3d(psi_md_);
            }
            mfv = view();
#if TRANSPORT_HAS_CUDA
            mf_detail::eval_potentials_kernel<<<c_blocks, TPB>>>(mfv, nc);
            CUDA_CHECK(cudaGetLastError());
#else
            for (int c = 0; c < nc; ++c) mf_detail::eval_node_potentials(mfv, c);
#endif
            for (int pass = 0; pass < cfg_.gaussian_smooth_passes; ++pass) {
                smooth_field_3d(u_loc_p_);
                smooth_field_3d(u_loc_n_);
                if (std::fabs(cfg_.C_md_gev) > 1.0e-12) smooth_field_3d(u_md_dual_);
            }
        }

        if (do_coul) {
            for (int pass = 0; pass < cfg_.gaussian_smooth_passes; ++pass) smooth_field_3d(rho_q_);
            poisson_solver_.solve(rho_q_, phi_coul_raw_);
#if TRANSPORT_HAS_CUDA
            CUDA_CHECK(cudaMemcpyAsync(phi_coul_.data(), phi_coul_raw_.data(), nc * sizeof(Real), cudaMemcpyDeviceToDevice));
#else
            std::memcpy(phi_coul_.data(), phi_coul_raw_.data(), nc * sizeof(Real));
#endif
            for (int pass = 0; pass < cfg_.gaussian_smooth_passes; ++pass) smooth_field_3d(phi_coul_);
        }
    }

    void kick(ParticleSystem& particles, double dt) {
        if (!cfg_.is_active()) return;
        const int np = particles.slot_size();
        if (np == 0) return;
        ParticleSoAView pv = particles.view();
        MeanFieldView mfv = view();
        const Real dt_r = static_cast<Real>(dt);
        cm_accum_.zero();
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        const int p_blocks = (np + TPB - 1) / TPB;
        mf_detail::kick_vlasov_kernel<<<p_blocks, TPB>>>(pv, dt_r, mfv, cm_accum_.data());
        CUDA_CHECK(cudaGetLastError());
        double h_cm[4] = {};
        cm_accum_.copy_to_host(h_cm, 4);
        const double inv_W = (h_cm[3] > 0.0) ? (1.0 / h_cm[3]) : 0.0;
        mf_detail::remove_cm_impulse_kernel<<<p_blocks, TPB>>>(
            pv, cfg_, static_cast<Real>(h_cm[0] * inv_W), static_cast<Real>(h_cm[1] * inv_W), static_cast<Real>(h_cm[2] * inv_W));
        CUDA_CHECK(cudaGetLastError());
#else
        double* cm = cm_accum_.data();
        for (int i = 0; i < np; ++i) {
            double loc_cm[4];
            mf_detail::kick_particle_vlasov(pv, i, dt_r, mfv, loc_cm);
            for (int k = 0; k < 4; ++k) cm[k] += loc_cm[k];
        }
        const double inv_W = (cm[3] > 0.0) ? (1.0 / cm[3]) : 0.0;
        for (int i = 0; i < np; ++i) {
            mf_detail::remove_lattice_cm_impulse(
                pv, i, cfg_, static_cast<Real>(cm[0] * inv_W), static_cast<Real>(cm[1] * inv_W), static_cast<Real>(cm[2] * inv_W));
        }
#endif
    }

    void drift(ParticleSystem& particles, double dt) {
        const int np = particles.slot_size();
        if (np == 0) return;
        ParticleSoAView pv = particles.view();
        MeanFieldView mfv = view();
        const Real dt_r = static_cast<Real>(dt);
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        mf_detail::drift_vlasov_kernel<<<(np + TPB - 1) / TPB, TPB>>>(pv, dt_r, mfv);
        CUDA_CHECK(cudaGetLastError());
#else
        for (int i = 0; i < np; ++i) mf_detail::drift_particle_vlasov(pv, i, dt_r, mfv);
#endif
    }

    double compute_coulomb_energy_test_gev(int n_test) const {
        if (!cfg_.coulomb_enabled) return 0.0;
        const auto hrq = rho_q_.to_vector(), hphi = phi_coul_raw_.to_vector();
        const double dV = gcfg_.cell_volume_fm3();
        double e_coul = 0.0;
        for (std::size_t c = 0; c < hrq.size(); ++c) e_coul += 0.5 * static_cast<double>(hrq[c]) * static_cast<double>(hphi[c]) * dV;
        return static_cast<double>(n_test) * e_coul;
    }

    double compute_potential_energy_test_gev(int n_test) const {
        double e_tot = compute_coulomb_energy_test_gev(n_test);
        if (!cfg_.enabled) return e_tot;
        const auto hrp = rho_p_.to_vector(), hrn = rho_n_.to_vector(), hpsi = psi_md_.to_vector();
        const double dV = gcfg_.cell_volume_fm3();
        double e_phys = 0.0;
        for (std::size_t c = 0; c < hrp.size(); ++c) {
            const double rb = hrp[c] + hrn[c];
            if (rb <= 1.0e-12) continue;
            const double u = rb / cfg_.rho0_fm3, delta = (hrn[c] - hrp[c]) / rb;
            e_phys += (0.5 * cfg_.A_sk_gev * cfg_.rho0_fm3 * u * u +
                       (cfg_.B_sk_gev / (cfg_.sigma_exp + 1.0)) * cfg_.rho0_fm3 * std::pow(u, cfg_.sigma_exp + 1.0) +
                       (cfg_.C_sk_gev / 3.0) * cfg_.rho0_fm3 * (u * u * u) +
                       0.25 * cfg_.D_sk_gev * cfg_.rho0_fm3 * (u * u * u * u) +
                       cfg_.rho0_fm3 * u * eval_mf_sym_pot_per_baryon(u, cfg_) * delta * delta +
                       0.5 * cfg_.C_md_gev * rb * hpsi[c]) * dV;
        }
        return e_tot + static_cast<double>(n_test) * e_phys;
    }

    void project_exact_hamiltonian(ParticleSystem& particles, int n_test, double H_target_test_gev) {
        if (!cfg_.is_active()) return;
        const int np = particles.slot_size();
        if (np == 0) return;
        ParticleSoAView pv = particles.view();

        double prev_dH = 0.0, prev_step = 0.0;
        for (int it = 0; it < 6; ++it) {
            rebuild_potentials(particles, n_test);
            cm_accum_.zero();
#if TRANSPORT_HAS_CUDA
            constexpr int TPB = 256;
            const int blocks = (np + TPB - 1) / TPB;
            mf_detail::accum_kin_cm_kernel<<<blocks, TPB>>>(pv, cm_accum_.data());
            CUDA_CHECK(cudaGetLastError());
            double h5[6] = {};
            cm_accum_.copy_to_host(h5, 5);
#else
            double* h5 = cm_accum_.data();
            for (int i = 0; i < np; ++i) mf_detail::accum_kin_cm_particle(pv, i, h5);
#endif
            if (h5[4] <= 0.0) return;
            const double dH = (h5[0] + compute_potential_energy_test_gev(n_test)) - H_target_test_gev;
            constexpr double rel_tol = (sizeof(Real) == 4) ? 5.0e-7 : 1.0e-13;
            if (std::fabs(dH) <= rel_tol * std::fabs(H_target_test_gev)) return;

            const double cx = h5[1] / h5[4], cy = h5[2] / h5[4], cz = h5[3] / h5[4];
            double slope = 0.0;
            if (it > 0 && std::fabs(dH - prev_dH) > 1.0e-15 && std::fabs(prev_step) > 1.0e-15) {
                slope = (dH - prev_dH) / prev_step;
            } else {
#if TRANSPORT_HAS_CUDA
                mf_detail::accum_virial_kernel<<<blocks, TPB>>>(pv, cx, cy, cz, cm_accum_.data() + 5);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(&slope, cm_accum_.data() + 5, sizeof(double), cudaMemcpyDeviceToHost));
#else
                for (int i = 0; i < np; ++i) mf_detail::accum_peculiar_virial_particle(pv, i, cx, cy, cz, &slope);
#endif
                slope *= 1.35;
            }
            if (std::fabs(slope) <= 1.0e-9) return;
            const double dlam = std::clamp(-dH / slope, -0.02, 0.02);
            prev_dH = dH; prev_step = dlam;
            const double lam = 1.0 + dlam;
#if TRANSPORT_HAS_CUDA
            mf_detail::scale_peculiar_kernel<<<blocks, TPB>>>(pv, cx, cy, cz, lam);
            CUDA_CHECK(cudaGetLastError());
#else
            for (int i = 0; i < np; ++i) mf_detail::scale_peculiar_momentum_particle(pv, i, cx, cy, cz, lam);
#endif
        }
    }

    double density_contrast_rms() const {
        if (!cfg_.enabled) return 0.0;
        const auto hrp = rho_p_.to_vector(), hrn = rho_n_.to_vector();
        if (hrp.empty()) return 0.0;
        double mean = 0.0, mean_sq = 0.0;
        for (std::size_t c = 0; c < hrp.size(); ++c) {
            const double rb = hrp[c] + hrn[c];
            mean += rb; mean_sq += rb * rb;
        }
        mean /= static_cast<double>(hrp.size());
        mean_sq /= static_cast<double>(hrp.size());
        if (mean <= 1.0e-12) return 0.0;
        return std::sqrt((mean_sq > mean * mean) ? (mean_sq - mean * mean) : 0.0) / mean;
    }

    std::vector<Real> download_phi_coul() const { return phi_coul_.to_vector(); }

    MeanFieldView view() {
        return MeanFieldView{cfg_, gcfg_, rho_p_.data(), rho_n_.data(),
                             px_sum_.data(), py_sum_.data(), pz_sum_.data(),
                             psi_md_.data(), u_loc_p_.data(), u_loc_n_.data(),
                             u_md_dual_.data(), rho_q_.data(), phi_coul_.data(), tmp_buf_.data()};
    }

    const MeanFieldConfig& config() const { return cfg_; }

private:
    void smooth_field_3d(DeviceBuffer<Real>& buf) {
        const int nc = gcfg_.num_cells();
        for (int axis = 0; axis < 3; ++axis) {
#if TRANSPORT_HAS_CUDA
            constexpr int TPB = 256;
            mf_detail::smooth_axis_kernel<<<(nc + TPB - 1) / TPB, TPB>>>(buf.data(), tmp_buf_.data(), nc, axis, gcfg_);
            CUDA_CHECK(cudaGetLastError());
#else
            for (int c = 0; c < nc; ++c) mf_detail::smooth_axis_cell(buf.data(), tmp_buf_.data(), c, axis, gcfg_);
#endif
            buf.swap(tmp_buf_);
        }
    }

    MeanFieldConfig cfg_;
    GridConfig gcfg_;
    DeviceBuffer<Real> rho_p_, rho_n_, px_sum_, py_sum_, pz_sum_;
    DeviceBuffer<Real> psi_md_, u_loc_p_, u_loc_n_, u_md_dual_;
    DeviceBuffer<Real> rho_q_, phi_coul_raw_, phi_coul_, tmp_buf_;
    DeviceBuffer<double> cm_accum_;
    CoulombPoissonSolver poisson_solver_;
};

}  // namespace transport
