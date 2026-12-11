#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>
#include "backend/cuda_compat.cuh"
#include "physics/species.cuh"

namespace transport {

struct HostParticle {
    double t = 0.0, x = 0.0, y = 0.0, z = 0.0;
    double E = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    double mass = 0.0;
    int species = PROTON;
    int collided = 0;       // <0: cold nucleus, 0: none, 1..5: reaction/freezeout tag
    int freezeout_tag = 0;  // 0: active transport, !=0: frozen out (+M or -M signed oversample factor)
    int event_id = 0;       // 0 .. n_events - 1 ensemble event index
    int spin = 0;           // Fermion spin projection sign (+1: up, -1: down, 0: auto-balanced)
    double weight = 0.0;    // !=0: explicit signed statistical/quadrature weight; 0: derive from freezeout_tag
};

inline double host_particle_weight(const HostParticle& hp) {
    if (hp.weight != 0.0) return hp.weight;
    if (hp.freezeout_tag != 0) return 1.0 / static_cast<double>(hp.freezeout_tag);
    return 1.0;
}

struct ParticleSoAView {
    int n = 0;
    int capacity = 0;
    int* d_n_slots = nullptr;
    int* active = nullptr;
    Real* t = nullptr;
    Real* x = nullptr;
    Real* y = nullptr;
    Real* z = nullptr;
    Real* E = nullptr;
    Real* px = nullptr;
    Real* py = nullptr;
    Real* pz = nullptr;
    Real* mass = nullptr;
    int* species = nullptr;
    int* cell_id = nullptr;
    int* collided = nullptr;
    int* freezeout_tag = nullptr;
};

#if TRANSPORT_HAS_CUDA
namespace detail {
__global__ void count_active_slots_kernel(const int* __restrict__ active, int n, int* d_count) {
    int local = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (active[i]) ++local;
    }
    if (local > 0) atomicAdd(d_count, local);
}

__global__ void compact_particles_kernel(ParticleSoAView src, ParticleSoAView dst, int* d_write_idx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= src.n || !src.active[i]) return;
    const int out = atomicAdd(d_write_idx, 1);
    dst.active[out] = 1;
    dst.t[out] = src.t[i]; dst.x[out] = src.x[i]; dst.y[out] = src.y[i]; dst.z[out] = src.z[i];
    dst.E[out] = src.E[i]; dst.px[out] = src.px[i]; dst.py[out] = src.py[i]; dst.pz[out] = src.pz[i];
    dst.mass[out] = src.mass[i];
    dst.species[out] = src.species[i];
    dst.cell_id[out] = src.cell_id[i];
    dst.collided[out] = src.collided[i];
    dst.freezeout_tag[out] = src.freezeout_tag[i];
}
}  // namespace detail
#endif

class ParticleSystem {
public:
    ParticleSystem() { d_n_slots_.resize(1); d_compact_count_.resize(1); }
    explicit ParticleSystem(std::size_t n) : ParticleSystem() { resize_with_headroom(n); }

    void resize_with_headroom(std::size_t n_live) {
        allocate_capacity( std::max(capacity_, n_live * 3 / 2 + 16384) );
        n_slots_ = static_cast<int>(n_live);
        ++mutation_epoch_;
        sync_slot_counter_to_device();
    }

    void ensure_headroom(int extra_needed) {
        sync_slot_counter_from_device();
        if (n_slots_ + extra_needed <= static_cast<int>(capacity_)) return;
#if TRANSPORT_HAS_CUDA
        const int live = count_active();
        const std::size_t new_cap = std::max(static_cast<std::size_t>(live + extra_needed) * 3 / 2 + 16384,
                                             capacity_ * 3 / 2 + 16384);
        compact_on_device_to_capacity(new_cap);
#else
        auto live = download();
        allocate_capacity(static_cast<std::size_t>(live.size() + extra_needed) * 3 / 2 + 16384);
        upload(live);
#endif
    }

    void bump_mutation_epoch() { ++mutation_epoch_; }

    void append_host(const std::vector<HostParticle>& add) {
        ++mutation_epoch_;
        if (add.empty()) return;
        ensure_headroom(static_cast<int>(add.size()) + 64);
        sync_slot_counter_from_device();
        stage_and_copy_to_offset(add, static_cast<std::size_t>(n_slots_));
        n_slots_ += static_cast<int>(add.size());
        sync_slot_counter_to_device();
    }

    void sync_slot_counter_from_device() {
        if (d_n_slots_.size() > 0) d_n_slots_.copy_to_host(&n_slots_, 1);
    }

    void sync_slot_counter_to_device() { d_n_slots_.copy_from_host(&n_slots_, 1); }

    void upload(const std::vector<HostParticle>& host_p) {
        const std::size_t n = host_p.size();
        if (n * 2 + 8192 > capacity_) allocate_capacity(n * 2 + 8192);
        n_slots_ = static_cast<int>(n);
        ++mutation_epoch_;
        sync_slot_counter_to_device();
        if (n > 0) stage_and_copy_to_offset(host_p, 0);
    }

    std::vector<HostParticle> download() {
        sync_slot_counter_from_device();
        const std::size_t n = static_cast<std::size_t>(n_slots_);
        std::vector<HostParticle> out;
        if (n == 0) return out;

        for (auto& v : stage_i_) v.resize(n);
        for (auto& v : stage_r_) v.resize(n);
        active_.copy_to_host(stage_i_[0].data(), n);
        species_.copy_to_host(stage_i_[1].data(), n);
        collided_.copy_to_host(stage_i_[3].data(), n);
        freezeout_tag_.copy_to_host(stage_i_[4].data(), n);
        DeviceBuffer<Real>* rbufs[9] = {&t_, &x_, &y_, &z_, &E_, &px_, &py_, &pz_, &mass_};
        for (int k = 0; k < 9; ++k) rbufs[k]->copy_to_host(stage_r_[k].data(), n);

        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (!stage_i_[0][i]) continue;
            out.push_back(HostParticle{
                stage_r_[0][i], stage_r_[1][i], stage_r_[2][i], stage_r_[3][i],
                stage_r_[4][i], stage_r_[5][i], stage_r_[6][i], stage_r_[7][i],
                stage_r_[8][i], stage_i_[1][i], stage_i_[3][i], stage_i_[4][i]
            });
        }
        return out;
    }

    int count_active() {
        sync_slot_counter_from_device();
        if (n_slots_ == 0) return 0;
#if TRANSPORT_HAS_CUDA
        d_compact_count_.zero();
        constexpr int TPB = 256;
        const int blocks = std::min(512, (n_slots_ + TPB - 1) / TPB);
        detail::count_active_slots_kernel<<<blocks, TPB>>>(active_.data(), n_slots_, d_compact_count_.data());
        CUDA_CHECK(cudaGetLastError());
        int h_cnt = 0;
        d_compact_count_.copy_to_host(&h_cnt, 1);
        return h_cnt;
#else
        int cnt = 0;
        const int* act = active_.data();
        for (int i = 0; i < n_slots_; ++i) cnt += (act[i] != 0);
        return cnt;
#endif
    }

    void compact_if_fragmented() {
        sync_slot_counter_from_device();
        if (n_slots_ < 256) return;
        const int live = count_active();
        if (live >= static_cast<int>(0.85 * n_slots_) && n_slots_ + live + 1024 < static_cast<int>(capacity_)) return;
#if TRANSPORT_HAS_CUDA
        compact_on_device_to_capacity(std::max(capacity_, static_cast<std::size_t>(live) * 3 / 2 + 16384));
#else
        if (static_cast<std::size_t>(live) * 2 + 8192 > capacity_) {
            upload(download());
            return;
        }
        int dst = 0;
        int* act = active_.data();
        DeviceBuffer<Real>* rbufs[9] = {&t_, &x_, &y_, &z_, &E_, &px_, &py_, &pz_, &mass_};
        DeviceBuffer<int>* ibufs[4] = {&species_, &cell_id_, &collided_, &freezeout_tag_};
        for (int src = 0; src < n_slots_; ++src) {
            if (!act[src]) continue;
            if (dst != src) {
                act[dst] = 1;
                for (auto* b : rbufs) b->data()[dst] = b->data()[src];
                for (auto* b : ibufs) b->data()[dst] = b->data()[src];
            }
            ++dst;
        }
        n_slots_ = dst;
        sync_slot_counter_to_device();
#endif
    }

    ParticleSoAView view() {
        sync_slot_counter_from_device();
        return ParticleSoAView{
            n_slots_, static_cast<int>(capacity_), d_n_slots_.data(), active_.data(),
            t_.data(), x_.data(), y_.data(), z_.data(), E_.data(), px_.data(), py_.data(), pz_.data(), mass_.data(),
            species_.data(), cell_id_.data(), collided_.data(), freezeout_tag_.data()
        };
    }

    int slot_size() { sync_slot_counter_from_device(); return n_slots_; }
    std::uint64_t mutation_epoch() const { return mutation_epoch_; }
    std::size_t capacity() const { return capacity_; }

private:
    void allocate_capacity(std::size_t cap) {
        capacity_ = cap;
        active_.resize(cap); active_.zero();
        for (auto* b : {&t_, &x_, &y_, &z_, &E_, &px_, &py_, &pz_, &mass_}) b->resize(cap);
        for (auto* b : {&species_, &cell_id_, &collided_}) b->resize(cap);
        freezeout_tag_.resize(cap); freezeout_tag_.zero();
    }

    template <typename T>
    static void copy_offset_to_device(DeviceBuffer<T>& dst, const std::vector<T>& src, std::size_t off, std::size_t n) {
        if (n == 0) return;
#if TRANSPORT_HAS_CUDA
        CUDA_CHECK(cudaMemcpy(dst.data() + off, src.data(), n * sizeof(T), cudaMemcpyHostToDevice));
#else
        std::memcpy(dst.data() + off, src.data(), n * sizeof(T));
#endif
    }

    void stage_and_copy_to_offset(const std::vector<HostParticle>& src, std::size_t off) {
        const std::size_t m = src.size();
        for (auto& v : stage_i_) v.resize(m);
        for (auto& v : stage_r_) v.resize(m);
        std::fill_n(stage_i_[0].data(), m, 1);
        std::fill_n(stage_i_[2].data(), m, -1);
        for (std::size_t i = 0; i < m; ++i) {
            stage_r_[0][i] = static_cast<Real>(src[i].t);
            stage_r_[1][i] = static_cast<Real>(src[i].x);
            stage_r_[2][i] = static_cast<Real>(src[i].y);
            stage_r_[3][i] = static_cast<Real>(src[i].z);
            stage_r_[4][i] = static_cast<Real>(src[i].E);
            stage_r_[5][i] = static_cast<Real>(src[i].px);
            stage_r_[6][i] = static_cast<Real>(src[i].py);
            stage_r_[7][i] = static_cast<Real>(src[i].pz);
            stage_r_[8][i] = static_cast<Real>(src[i].mass);
            stage_i_[1][i] = src[i].species;
            stage_i_[3][i] = src[i].collided;
            stage_i_[4][i] = src[i].freezeout_tag;
        }
        DeviceBuffer<int>* ibufs[5] = {&active_, &species_, &cell_id_, &collided_, &freezeout_tag_};
        DeviceBuffer<Real>* rbufs[9] = {&t_, &x_, &y_, &z_, &E_, &px_, &py_, &pz_, &mass_};
        for (int k = 0; k < 5; ++k) copy_offset_to_device(*ibufs[k], stage_i_[k], off, m);
        for (int k = 0; k < 9; ++k) copy_offset_to_device(*rbufs[k], stage_r_[k], off, m);
    }

#if TRANSPORT_HAS_CUDA
    void compact_on_device_to_capacity(std::size_t new_cap) {
        DeviceBuffer<int> n_act(new_cap), n_sp(new_cap), n_cid(new_cap), n_col(new_cap), n_fr(new_cap);
        n_act.zero(); n_fr.zero();
        DeviceBuffer<Real> n_t(new_cap), n_x(new_cap), n_y(new_cap), n_z(new_cap);
        DeviceBuffer<Real> n_E(new_cap), n_px(new_cap), n_py(new_cap), n_pz(new_cap), n_m(new_cap);

        if (n_slots_ > 0) {
            ParticleSoAView dst{
                0, static_cast<int>(new_cap), nullptr, n_act.data(),
                n_t.data(), n_x.data(), n_y.data(), n_z.data(),
                n_E.data(), n_px.data(), n_py.data(), n_pz.data(), n_m.data(),
                n_sp.data(), n_cid.data(), n_col.data(), n_fr.data()
            };
            d_compact_count_.zero();
            constexpr int TPB = 256;
            detail::compact_particles_kernel<<<(n_slots_ + TPB - 1) / TPB, TPB>>>(view(), dst, d_compact_count_.data());
            CUDA_CHECK(cudaGetLastError());
            d_compact_count_.copy_to_host(&n_slots_, 1);
        } else {
            n_slots_ = 0;
        }

        ++mutation_epoch_;
        sync_slot_counter_to_device();
        capacity_ = new_cap;
        active_ = std::move(n_act);
        t_ = std::move(n_t); x_ = std::move(n_x); y_ = std::move(n_y); z_ = std::move(n_z);
        E_ = std::move(n_E); px_ = std::move(n_px); py_ = std::move(n_py); pz_ = std::move(n_pz);
        mass_ = std::move(n_m); species_ = std::move(n_sp);
        cell_id_ = std::move(n_cid); collided_ = std::move(n_col); freezeout_tag_ = std::move(n_fr);
    }
#endif

    int n_slots_ = 0;
    std::size_t capacity_ = 0;
    std::uint64_t mutation_epoch_ = 1;
    DeviceBuffer<int> d_n_slots_, d_compact_count_, active_;
    DeviceBuffer<Real> t_, x_, y_, z_, E_, px_, py_, pz_, mass_;
    DeviceBuffer<int> species_, cell_id_, collided_, freezeout_tag_;
    std::vector<int> stage_i_[5];
    std::vector<Real> stage_r_[9];
};

}  // namespace transport
