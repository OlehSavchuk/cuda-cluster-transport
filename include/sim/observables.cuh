#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include "backend/cuda_compat.cuh"
#include "physics/species.cuh"
#include "sim/particles.cuh"

namespace transport {

struct GlobalObservables {
    int n_active = 0;
    double E_tot = 0.0, Px_tot = 0.0, Py_tot = 0.0, Pz_tot = 0.0;
    long long baryon_tot = 0, charge_tot = 0;
    double Txx_sum = 0.0, Tyy_sum = 0.0, Tzz_sum = 0.0, r_sq_sum = 0.0;

    std::array<int, NUM_SPECIES> counts{};
    std::array<double, NUM_SPECIES> kinetic_energy_sum{};
    std::array<double, NUM_SPECIES> mass_sum{};

    double pressure_anisotropy() const {
        const double p_perp = 0.5 * (Txx_sum + Tyy_sum);
        return (p_perp > 1.0e-15) ? (Tzz_sum / p_perp) : 0.0;
    }

    double rms_radius() const {
        return (n_active > 0) ? std::sqrt(r_sq_sum / static_cast<double>(n_active)) : 0.0;
    }

    double mean_mass(int sp_id) const {
        return (counts[sp_id] > 0) ? (mass_sum[sp_id] / static_cast<double>(counts[sp_id]))
                                   : get_species_info(sp_id).pole_mass_gev;
    }
};

namespace detail {
#if TRANSPORT_HAS_CUDA
__global__ void reduce_observables_kernel(ParticleSoAView p, double* d_scalars, int* d_active,
                                          int* d_counts, double* d_ke_sum, double* d_mass_sum) {
    __shared__ double sh_sc[10];
    if (threadIdx.x < 10) sh_sc[threadIdx.x] = 0.0;
    __syncthreads();

    double loc[10] = {};
    int l_act = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += blockDim.x * gridDim.x) {
        if (!p.active[i]) continue;
        // Support signed (+M / -M) freeze-out oversampling tags cleanly on GPU
        const Real w_fo = (p.freezeout_tag[i] != 0) ? (Real(1) / static_cast<Real>(p.freezeout_tag[i])) : Real(1);
        const Real E = p.E[i], px = p.px[i], py = p.py[i], pz = p.pz[i], m = p.mass[i];
        const Real inv_E = Real(1) / E;
        const int sp_id = p.species[i];
        const SpeciesInfo sp = get_species_info(sp_id);

        loc[0] += static_cast<double>(w_fo * E);
        loc[1] += static_cast<double>(w_fo * px);
        loc[2] += static_cast<double>(w_fo * py);
        loc[3] += static_cast<double>(w_fo * pz);
        loc[4] += static_cast<double>(w_fo * px * px * inv_E);
        loc[5] += static_cast<double>(w_fo * py * py * inv_E);
        loc[6] += static_cast<double>(w_fo * pz * pz * inv_E);
        loc[7] += static_cast<double>(w_fo * (p.x[i] * p.x[i] + p.y[i] * p.y[i] + p.z[i] * p.z[i]));
        loc[8] += static_cast<double>(w_fo * static_cast<Real>(sp.baryon_num));
        loc[9] += static_cast<double>(w_fo * static_cast<Real>(sp.charge));
        ++l_act;

        atomicAdd(&d_counts[sp_id], 1);
        portable_atomic_add_double(&d_ke_sum[sp_id], static_cast<double>(w_fo * (E - m)));
        portable_atomic_add_double(&d_mass_sum[sp_id], static_cast<double>(m));
    }
    for (int k = 0; k < 10; ++k) portable_atomic_add_double(&sh_sc[k], loc[k]);
    if (l_act > 0) atomicAdd(d_active, l_act);
    __syncthreads();
    if (threadIdx.x < 10) portable_atomic_add_double(&d_scalars[threadIdx.x], sh_sc[threadIdx.x]);
}
#endif
}  // namespace detail

class ObservableCalculator {
public:
    ObservableCalculator() {
        d_scalars_.resize(10);
        d_active_.resize(1);
        d_counts_.resize(NUM_SPECIES);
        d_ke_sum_.resize(NUM_SPECIES);
        d_mass_sum_.resize(NUM_SPECIES);
    }

    GlobalObservables compute(ParticleSystem& particles) {
        GlobalObservables obs{};
        const int np = particles.slot_size();
        if (np == 0) return obs;
        ParticleSoAView pview = particles.view();

#if TRANSPORT_HAS_CUDA
        d_scalars_.zero(); d_active_.zero();
        d_counts_.zero(); d_ke_sum_.zero(); d_mass_sum_.zero();

        constexpr int TPB = 256;
        const int blocks = std::min(512, (np + TPB - 1) / TPB);
        detail::reduce_observables_kernel<<<blocks, TPB>>>(
            pview, d_scalars_.data(), d_active_.data(),
            d_counts_.data(), d_ke_sum_.data(), d_mass_sum_.data());
        CUDA_CHECK(cudaGetLastError());

        double h_sc[10] = {};
        d_scalars_.copy_to_host(h_sc, 10);
        d_active_.copy_to_host(&obs.n_active, 1);
        d_counts_.copy_to_host(obs.counts.data(), NUM_SPECIES);
        d_ke_sum_.copy_to_host(obs.kinetic_energy_sum.data(), NUM_SPECIES);
        d_mass_sum_.copy_to_host(obs.mass_sum.data(), NUM_SPECIES);

        obs.E_tot = h_sc[0]; obs.Px_tot = h_sc[1]; obs.Py_tot = h_sc[2]; obs.Pz_tot = h_sc[3];
        obs.Txx_sum = h_sc[4]; obs.Tyy_sum = h_sc[5]; obs.Tzz_sum = h_sc[6]; obs.r_sq_sum = h_sc[7];
        obs.baryon_tot = std::llround(h_sc[8]);
        obs.charge_tot = std::llround(h_sc[9]);
#else
        double b_acc = 0.0, q_acc = 0.0;
        for (int i = 0; i < np; ++i) {
            if (!pview.active[i]) continue;
            const double w_fo = (pview.freezeout_tag[i] != 0) ? (1.0 / static_cast<double>(pview.freezeout_tag[i])) : 1.0;
            const double E = pview.E[i], px = pview.px[i], py = pview.py[i], pz = pview.pz[i], m = pview.mass[i];
            const double inv_E = 1.0 / E;
            const int sp_id = pview.species[i];
            const SpeciesInfo sp = get_species_info(sp_id);

            obs.n_active += 1;
            obs.E_tot += w_fo * E;
            obs.Px_tot += w_fo * px; obs.Py_tot += w_fo * py; obs.Pz_tot += w_fo * pz;
            obs.Txx_sum += w_fo * px * px * inv_E;
            obs.Tyy_sum += w_fo * py * py * inv_E;
            obs.Tzz_sum += w_fo * pz * pz * inv_E;
            obs.r_sq_sum += w_fo * (pview.x[i] * pview.x[i] + pview.y[i] * pview.y[i] + pview.z[i] * pview.z[i]);
            b_acc += w_fo * sp.baryon_num;
            q_acc += w_fo * sp.charge;
            obs.counts[sp_id] += 1;
            obs.kinetic_energy_sum[sp_id] += w_fo * (E - m);
            obs.mass_sum[sp_id] += m;
        }
        obs.baryon_tot = std::llround(b_acc);
        obs.charge_tot = std::llround(q_acc);
#endif
        return obs;
    }

private:
    DeviceBuffer<double> d_scalars_, d_ke_sum_, d_mass_sum_;
    DeviceBuffer<int> d_active_, d_counts_;
};

}  // namespace transport
