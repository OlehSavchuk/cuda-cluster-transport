#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"
#include "physics/species.cuh"
#include "sim/particles.cuh"

namespace transport {

struct PauliGridConfig {
    bool enabled = false;
    bool periodic_r = false;
    int nr = 20;
    int np = 12;
    double r_min_fm[3] = {-18.0, -18.0, -18.0};
    double r_len_fm[3] = {36.0, 36.0, 36.0};
    double r_half_fm = 18.0;
    double p_half_gev = 0.72;

    HD_INLINE int num_r_cells() const { return nr * nr * nr; }
    HD_INLINE int num_p_cells() const { return np * np * np; }
    HD_INLINE int total_bins() const { return num_r_cells() * num_p_cells(); }
    HD_INLINE double dr_axis(int a) const { return (periodic_r ? r_len_fm[a] : (2.0 * r_half_fm)) / nr; }
    HD_INLINE double r0_axis(int a) const { return periodic_r ? r_min_fm[a] : (-r_half_fm); }
    HD_INLINE double dr() const { return dr_axis(0); }
    HD_INLINE double dp() const { return (2.0 * p_half_gev) / np; }
};

struct PauliPhaseSpaceView {
    PauliGridConfig cfg;
    const float* f_p = nullptr;
    const float* f_n = nullptr;
    float self_sub = 0.0f;
};

HD_INLINE int wrap_pauli_r(int idx, int nr, bool periodic_r) {
    if (!periodic_r) return idx;
    int m = idx % nr;
    return (m < 0) ? (m + nr) : m;
}

#if defined(__CUDACC__)
#define PAULI_NOINLINE __host__ __device__ __noinline__
#else
#define PAULI_NOINLINE inline
#endif

// 64-corner 6D trilinear Cloud-in-Cell (CIC) phase-space readout (dual to deposit_nucleon_6d_cic)
// with pBUU-grade exact [0, 1] clamping and zero caller register spill via __noinline__.
PAULI_NOINLINE Real eval_pauli_f_slow(const PauliPhaseSpaceView& pv, const float* tbl,
                                      Real x, Real y, Real z, Real px, Real py, Real pz) {
    const int nr = pv.cfg.nr, np = pv.cfg.np;
    const float p_half = static_cast<float>(pv.cfg.p_half_gev);
    const float inv_dp = static_cast<float>(np) / (2.0f * p_half);
    const float qx = (static_cast<float>(px) + p_half) * inv_dp - 0.5f;
    const float qy = (static_cast<float>(py) + p_half) * inv_dp - 0.5f;
    const float qz = (static_cast<float>(pz) + p_half) * inv_dp - 0.5f;
    const int ip0 = static_cast<int>(std::floor(qx));
    const int jp0 = static_cast<int>(std::floor(qy));
    const int kp0 = static_cast<int>(std::floor(qz));
    if (ip0 < -1 || ip0 >= np || jp0 < -1 || jp0 >= np || kp0 < -1 || kp0 >= np) return Real(0);

    const float rx = (static_cast<float>(x) - static_cast<float>(pv.cfg.r0_axis(0))) / static_cast<float>(pv.cfg.dr_axis(0)) - 0.5f;
    const float ry = (static_cast<float>(y) - static_cast<float>(pv.cfg.r0_axis(1))) / static_cast<float>(pv.cfg.dr_axis(1)) - 0.5f;
    const float rz = (static_cast<float>(z) - static_cast<float>(pv.cfg.r0_axis(2))) / static_cast<float>(pv.cfg.dr_axis(2)) - 0.5f;
    const int ir0 = static_cast<int>(std::floor(rx));
    const int jr0 = static_cast<int>(std::floor(ry));
    const int kr0 = static_cast<int>(std::floor(rz));
    if (!pv.cfg.periodic_r && (ir0 < -1 || ir0 >= nr || jr0 < -1 || jr0 >= nr || kr0 < -1 || kr0 >= nr)) {
        return Real(0);
    }

    const float fx1 = rx - ir0, fy1 = ry - jr0, fz1 = rz - kr0;
    const float gx1 = qx - ip0, gy1 = qy - jp0, gz1 = qz - kp0;
    const int np3 = np * np * np;

    float f_acc = 0.0f;
    for (int cr = 0; cr < 8; ++cr) {
        const int dx = cr & 1, dy = (cr >> 1) & 1, dz = (cr >> 2) & 1;
        int ix = ir0 + dx, jy = jr0 + dy, kz = kr0 + dz;
        if (pv.cfg.periodic_r) {
            ix = wrap_pauli_r(ix, nr, true);
            jy = wrap_pauli_r(jy, nr, true);
            kz = wrap_pauli_r(kz, nr, true);
        } else if (ix < 0 || ix >= nr || jy < 0 || jy >= nr || kz < 0 || kz >= nr) {
            continue;
        }
        const float wr = (dx ? fx1 : (1.0f - fx1)) * (dy ? fy1 : (1.0f - fy1)) * (dz ? fz1 : (1.0f - fz1));
        const float* p_blk = tbl + ((kz * nr + jy) * nr + ix) * np3;
        for (int cp = 0; cp < 8; ++cp) {
            const int dpx = cp & 1, dpy = (cp >> 1) & 1, dpz = (cp >> 2) & 1;
            const int ip = std::clamp(ip0 + dpx, 0, np - 1);
            const int jp = std::clamp(jp0 + dpy, 0, np - 1);
            const int kp = std::clamp(kp0 + dpz, 0, np - 1);
            const float wp = (dpx ? gx1 : (1.0f - gx1)) * (dpy ? gy1 : (1.0f - gy1)) * (dpz ? gz1 : (1.0f - gz1));
            f_acc += wr * wp * p_blk[(kp * np + jp) * np + ip];
        }
    }
    const Real f = static_cast<Real>(f_acc - pv.self_sub);
    return (f < Real(0)) ? Real(0) : ((f > Real(1)) ? Real(1) : f);
}

HD_INLINE Real eval_pauli_f(const PauliPhaseSpaceView& pv, int sp_id,
                            Real x, Real y, Real z, Real px, Real py, Real pz) {
    if (!pv.cfg.enabled) return Real(0);
    const float* tbl = (sp_id == PROTON) ? pv.f_p : ((sp_id == NEUTRON) ? pv.f_n : nullptr);
    if (tbl == nullptr) return Real(0);
    return eval_pauli_f_slow(pv, tbl, x, y, z, px, py, pz);
}

namespace pauli_detail {

HD_INLINE void deposit_nucleon_6d_cic(float* tbl, const PauliGridConfig& cfg,
                                      float x, float y, float z, float px, float py, float pz, float weight_norm) {
    const int nr = cfg.nr, np = cfg.np;
    const float p_half = static_cast<float>(cfg.p_half_gev);
    const float inv_dp = static_cast<float>(np) / (2.0f * p_half);
    const float rx = (x - static_cast<float>(cfg.r0_axis(0))) / static_cast<float>(cfg.dr_axis(0)) - 0.5f;
    const float ry = (y - static_cast<float>(cfg.r0_axis(1))) / static_cast<float>(cfg.dr_axis(1)) - 0.5f;
    const float rz = (z - static_cast<float>(cfg.r0_axis(2))) / static_cast<float>(cfg.dr_axis(2)) - 0.5f;
    const float qx = (px + p_half) * inv_dp - 0.5f, qy = (py + p_half) * inv_dp - 0.5f, qz = (pz + p_half) * inv_dp - 0.5f;

    const int ir0 = static_cast<int>(std::floor(rx)), jr0 = static_cast<int>(std::floor(ry)), kr0 = static_cast<int>(std::floor(rz));
    const int ip0 = static_cast<int>(std::floor(qx)), jp0 = static_cast<int>(std::floor(qy)), kp0 = static_cast<int>(std::floor(qz));
    if (ip0 < -1 || ip0 >= np || jp0 < -1 || jp0 >= np || kp0 < -1 || kp0 >= np) return;
    if (!cfg.periodic_r && (ir0 < -1 || ir0 >= nr || jr0 < -1 || jr0 >= nr || kr0 < -1 || kr0 >= nr)) return;

    const float frx[2] = {1.0f - (rx - ir0), rx - ir0}, fry[2] = {1.0f - (ry - jr0), ry - jr0}, frz[2] = {1.0f - (rz - kr0), rz - kr0};
    const float fpx[2] = {1.0f - (qx - ip0), qx - ip0}, fpy[2] = {1.0f - (qy - jp0), qy - jp0}, fpz[2] = {1.0f - (qz - kp0), qz - kp0};
    const int np3 = np * np * np;

    for (int dz = 0; dz < 2; ++dz) {
        const int kz = wrap_pauli_r(kr0 + dz, nr, cfg.periodic_r); if (kz < 0 || kz >= nr) continue;
        for (int dy = 0; dy < 2; ++dy) {
            const int jy = wrap_pauli_r(jr0 + dy, nr, cfg.periodic_r); if (jy < 0 || jy >= nr) continue;
            for (int dx = 0; dx < 2; ++dx) {
                const int ix = wrap_pauli_r(ir0 + dx, nr, cfg.periodic_r); if (ix < 0 || ix >= nr) continue;
                const float wr = weight_norm * frx[dx] * fry[dy] * frz[dz];
                float* p_blk = tbl + ((kz * nr + jy) * nr + ix) * np3;
                for (int dpz = 0; dpz < 2; ++dpz) {
                    const int kp = kp0 + dpz; if (kp < 0 || kp >= np) continue;
                    for (int dpy = 0; dpy < 2; ++dpy) {
                        const int jp = jp0 + dpy; if (jp < 0 || jp >= np) continue;
                        const float wr_yz = wr * fpz[dpz] * fpy[dpy];
                        const int base_p = (kp * np + jp) * np;
                        for (int dpx = 0; dpx < 2; ++dpx) {
                            const int ip = ip0 + dpx;
                            if (ip >= 0 && ip < np) portable_atomic_add_float(&p_blk[base_p + ip], wr_yz * fpx[dpx]);
                        }
                    }
                }
            }
        }
    }
}

#if TRANSPORT_HAS_CUDA
template <int = 0>
__global__ void deposit_pauli_6d_kernel(ParticleSoAView p, int n_slots, PauliGridConfig cfg,
                                        float norm, float* d_fp, float* d_fn) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_slots || !p.active[i] || p.freezeout_tag[i] != 0) return;
    const int id = p.species[i];
    if (id == PROTON || id == NEUTRON) {
        deposit_nucleon_6d_cic((id == PROTON) ? d_fp : d_fn, cfg,
                               static_cast<float>(p.x[i]), static_cast<float>(p.y[i]), static_cast<float>(p.z[i]),
                               static_cast<float>(p.px[i]), static_cast<float>(p.py[i]), static_cast<float>(p.pz[i]), norm);
    }
}
#endif

}  // namespace pauli_detail

class PauliPhaseSpaceGrid {
public:
    explicit PauliPhaseSpaceGrid(const PauliGridConfig& cfg = PauliGridConfig{}) { configure(cfg); }

    void configure(const PauliGridConfig& cfg) {
        cfg_ = cfg;
        if (cfg_.enabled && static_cast<int>(d_fp_.size()) != cfg_.total_bins()) {
            d_fp_.resize(cfg_.total_bins()); d_fp_.zero();
            d_fn_.resize(cfg_.total_bins()); d_fn_.zero();
        }
    }

    void sync_grid_bounds(const GridConfig& gcfg) {
        if (!cfg_.enabled) return;
        const bool want_per = (gcfg.boundary == BoundaryMode::PeriodicBox);
        if (want_per) {
            const int nr_new = 3;   // Low-variance spatial cloud for periodic boxes (dr ~ 4.8-6.7 fm)
            const int np_new = 16;  // Fine momentum mesh across Fermi surface (dp = 60 MeV/c at p_half=0.48)
            const double ph_new = (cfg_.p_half_gev <= 0.725) ? 0.48 : cfg_.p_half_gev;
            const bool changed = (!cfg_.periodic_r || cfg_.nr != nr_new || cfg_.np != np_new ||
                                  std::fabs(cfg_.p_half_gev - ph_new) > 1.0e-9 ||
                                  cfg_.r_min_fm[0] != gcfg.xmin || cfg_.r_len_fm[0] != gcfg.lx() ||
                                  cfg_.r_min_fm[1] != gcfg.ymin || cfg_.r_len_fm[1] != gcfg.ly() ||
                                  cfg_.r_min_fm[2] != gcfg.zmin || cfg_.r_len_fm[2] != gcfg.lz());
            if (changed) {
                cfg_.periodic_r = true;
                cfg_.nr = nr_new;
                cfg_.np = np_new;
                cfg_.p_half_gev = ph_new;
                cfg_.r_min_fm[0] = gcfg.xmin; cfg_.r_min_fm[1] = gcfg.ymin; cfg_.r_min_fm[2] = gcfg.zmin;
                cfg_.r_len_fm[0] = gcfg.lx(); cfg_.r_len_fm[1] = gcfg.ly(); cfg_.r_len_fm[2] = gcfg.lz();
                configure(cfg_);
            }
        } else if (cfg_.periodic_r) {
            cfg_.periodic_r = false;
            cfg_.nr = 20;
            cfg_.np = 12;
            configure(cfg_);
        }
    }

    void rebuild(ParticleSystem& particles, int n_test) {
        if (!cfg_.enabled) return;
        const int n_slots = particles.slot_size();
        const double two_pi_hc = phys::TWO_PI * phys::HBARC;
        const double h3 = two_pi_hc * two_pi_hc * two_pi_hc;
        const double d3r = cfg_.dr_axis(0) * cfg_.dr_axis(1) * cfg_.dr_axis(2);
        const double d3p = cfg_.dp() * cfg_.dp() * cfg_.dp();
        const float norm = static_cast<float>(h3 / (2.0 * std::max(1, n_test) * d3r * d3p));
        self_sub_ = 0.0f;

        d_fp_.zero(); d_fn_.zero();
        if (n_slots <= 0) return;
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        pauli_detail::deposit_pauli_6d_kernel<<<(n_slots + TPB - 1) / TPB, TPB>>>(
            particles.view(), n_slots, cfg_, norm, d_fp_.data(), d_fn_.data());
        CUDA_CHECK(cudaGetLastError());
#else
        float* fp = d_fp_.data();
        float* fn = d_fn_.data();
        const ParticleSoAView p = particles.view();
        for (int i = 0; i < n_slots; ++i) {
            if (!p.active[i] || p.freezeout_tag[i] != 0) continue;
            const int id = p.species[i];
            if (id != PROTON && id != NEUTRON) continue;
            pauli_detail::deposit_nucleon_6d_cic(
                (id == PROTON) ? fp : fn, cfg_,
                static_cast<float>(p.x[i]), static_cast<float>(p.y[i]), static_cast<float>(p.z[i]),
                static_cast<float>(p.px[i]), static_cast<float>(p.py[i]), static_cast<float>(p.pz[i]), norm);
        }
#endif
    }

    PauliPhaseSpaceView view() const { return PauliPhaseSpaceView{cfg_, d_fp_.data(), d_fn_.data(), self_sub_}; }
    std::vector<float> download_fp() const { return d_fp_.to_vector(); }
    std::vector<float> download_fn() const { return d_fn_.to_vector(); }
    const PauliGridConfig& config() const { return cfg_; }

private:
    PauliGridConfig cfg_;
    float self_sub_ = 0.0f;
    DeviceBuffer<float> d_fp_, d_fn_;
};

}  // namespace transport
