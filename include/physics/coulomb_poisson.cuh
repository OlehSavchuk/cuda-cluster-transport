#pragma once

#include <cmath>
#include <cstring>
#include <vector>

#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"
#include "sim/grid.cuh"

namespace transport {
namespace coulomb_detail {

inline void build_1d_laplacian_eigenbasis(int N, double dx, BoundaryMode bmode,
                                          std::vector<double>& Q_out, std::vector<double>& lam_out) {
    Q_out.assign(static_cast<std::size_t>(N * N), 0.0);
    lam_out.assign(static_cast<std::size_t>(N), 0.0);
    if (N <= 0) return;

    const double inv_dx2 = 1.0 / (dx * dx);
    if (bmode == BoundaryMode::OpenExpanding) {
        const double norm = std::sqrt(2.0 / static_cast<double>(N + 1));
        for (int m = 0; m < N; ++m) {
            const double s = std::sin(0.5 * phys::PI * static_cast<double>(m + 1) / static_cast<double>(N + 1));
            lam_out[m] = 4.0 * inv_dx2 * s * s;
            for (int i = 0; i < N; ++i) {
                Q_out[m * N + i] = norm * std::sin(phys::PI * static_cast<double>((m + 1) * (i + 1)) / static_cast<double>(N + 1));
            }
        }
    } else {
        const double inv_sqrtN = 1.0 / std::sqrt(static_cast<double>(N));
        for (int i = 0; i < N; ++i) Q_out[i] = inv_sqrtN;
        lam_out[0] = 0.0;
        int m = 1;
        const int k_max = (N - 1) / 2;
        const double norm2 = std::sqrt(2.0 / static_cast<double>(N));
        for (int k = 1; k <= k_max; ++k, m += 2) {
            const double s = std::sin(phys::PI * static_cast<double>(k) / static_cast<double>(N));
            lam_out[m] = lam_out[m + 1] = 4.0 * inv_dx2 * s * s;
            for (int i = 0; i < N; ++i) {
                const double ang = phys::TWO_PI * static_cast<double>(k * i) / static_cast<double>(N);
                Q_out[m * N + i]       = norm2 * std::cos(ang);
                Q_out[(m + 1) * N + i] = norm2 * std::sin(ang);
            }
        }
        if (N % 2 == 0 && m < N) {
            lam_out[m] = 4.0 * inv_dx2;
            for (int i = 0; i < N; ++i) Q_out[m * N + i] = ((i % 2 == 0) ? 1.0 : -1.0) * inv_sqrtN;
        }
    }
}

template <typename T>
HD_INLINE T eval_multipole_potential_gev(T rx, T ry, T rz, const T* m) {
    const T r2 = rx * rx + ry * ry + rz * rz;
    if (r2 <= T(1.0e-12)) return T(0);
    const T inv_r = T(1) / std::sqrt(r2);
    const T inv_r2 = inv_r * inv_r;
    const T inv_r3 = inv_r2 * inv_r;
    const T inv_r5 = inv_r3 * inv_r2;
    const T mono = m[0] * inv_r;
    const T dip = (m[1] * rx + m[2] * ry + m[3] * rz) * inv_r3;
    const T quad = m[4] * rx * rx + m[7] * ry * ry + m[9] * rz * rz +
                   T(2) * (m[5] * rx * ry + m[6] * rx * rz + m[8] * ry * rz);
    return static_cast<T>(phys::E2_COULOMB_GEV_FM) * (mono + dip + T(0.5) * quad * inv_r5);
}

HD_INLINE bool eval_cell_multipoles(const Real* rho_q, int c, const GridConfig& g, double out_mp[10]) {
    const Real rq = rho_q[c];
    constexpr Real rq_eps = (sizeof(Real) == 4) ? Real(1.0e-12) : static_cast<Real>(1.0e-15);
    if (std::fabs(rq) <= rq_eps) return false;
    const int ix = c % g.nx, iy = (c / g.nx) % g.ny, iz = c / (g.nx * g.ny);
    const Real dx = static_cast<Real>(g.dx()), dy = static_cast<Real>(g.dy()), dz = static_cast<Real>(g.dz());
    const Real rx = (static_cast<Real>(g.xmin) + (static_cast<Real>(ix) + Real(0.5)) * dx) - Real(0.5) * static_cast<Real>(g.xmin + g.xmax);
    const Real ry = (static_cast<Real>(g.ymin) + (static_cast<Real>(iy) + Real(0.5)) * dy) - Real(0.5) * static_cast<Real>(g.ymin + g.ymax);
    const Real rz = (static_cast<Real>(g.zmin) + (static_cast<Real>(iz) + Real(0.5)) * dz) - Real(0.5) * static_cast<Real>(g.zmin + g.zmax);
    const Real r2 = rx * rx + ry * ry + rz * rz;
    const Real q = rq * dx * dy * dz;

    out_mp[0] = static_cast<double>(q);
    out_mp[1] = static_cast<double>(q * rx);
    out_mp[2] = static_cast<double>(q * ry);
    out_mp[3] = static_cast<double>(q * rz);
    out_mp[4] = static_cast<double>(q * (Real(3) * rx * rx - r2));
    out_mp[5] = static_cast<double>(q * (Real(3) * rx * ry));
    out_mp[6] = static_cast<double>(q * (Real(3) * rx * rz));
    out_mp[7] = static_cast<double>(q * (Real(3) * ry * ry - r2));
    out_mp[8] = static_cast<double>(q * (Real(3) * ry * rz));
    out_mp[9] = static_cast<double>(q * (Real(3) * rz * rz - r2));
    return true;
}

HD_INLINE void build_poisson_rhs_cell(const Real* rho_q, Real* rhs, int c, const GridConfig& g, const double* mp10) {
    constexpr Real pref = static_cast<Real>(4.0 * phys::PI * phys::E2_COULOMB_GEV_FM);
    Real val = pref * rho_q[c];
    if (g.boundary == BoundaryMode::OpenExpanding) {
        const int ix = c % g.nx, iy = (c / g.nx) % g.ny, iz = c / (g.nx * g.ny);
        if (ix == 0 || ix == g.nx - 1 || iy == 0 || iy == g.ny - 1 || iz == 0 || iz == g.nz - 1) {
            Real m_r[10];
            for (int k = 0; k < 10; ++k) m_r[k] = static_cast<Real>(mp10[k]);
            const Real dx = static_cast<Real>(g.dx()), dy = static_cast<Real>(g.dy()), dz = static_cast<Real>(g.dz());
            const Real inv_dx2 = Real(1) / (dx * dx), inv_dy2 = Real(1) / (dy * dy), inv_dz2 = Real(1) / (dz * dz);
            const Real rx = (static_cast<Real>(g.xmin) + (static_cast<Real>(ix) + Real(0.5)) * dx) - Real(0.5) * static_cast<Real>(g.xmin + g.xmax);
            const Real ry = (static_cast<Real>(g.ymin) + (static_cast<Real>(iy) + Real(0.5)) * dy) - Real(0.5) * static_cast<Real>(g.ymin + g.ymax);
            const Real rz = (static_cast<Real>(g.zmin) + (static_cast<Real>(iz) + Real(0.5)) * dz) - Real(0.5) * static_cast<Real>(g.zmin + g.zmax);
            if (ix == 0)        val += eval_multipole_potential_gev(rx - dx, ry, rz, m_r) * inv_dx2;
            if (ix == g.nx - 1) val += eval_multipole_potential_gev(rx + dx, ry, rz, m_r) * inv_dx2;
            if (iy == 0)        val += eval_multipole_potential_gev(rx, ry - dy, rz, m_r) * inv_dy2;
            if (iy == g.ny - 1) val += eval_multipole_potential_gev(rx, ry + dy, rz, m_r) * inv_dy2;
            if (iz == 0)        val += eval_multipole_potential_gev(rx, ry, rz - dz, m_r) * inv_dz2;
            if (iz == g.nz - 1) val += eval_multipole_potential_gev(rx, ry, rz + dz, m_r) * inv_dz2;
        }
    }
    rhs[c] = val;
}

HD_INLINE void transform_axis_1d_cell(const Real* __restrict__ src, Real* __restrict__ dst,
                                      const Real* __restrict__ Q,
                                      int cid, int nx, int ny, int nz, int axis, bool forward) {
    const int ix = cid % nx, iy = (cid / nx) % ny, iz = cid / (nx * ny);
    Real sum = Real(0);
    if (axis == 0) {
        const int base = nx * (iy + ny * iz);
        for (int k = 0; k < nx; ++k) sum += (forward ? Q[ix * nx + k] : Q[k * nx + ix]) * src[base + k];
    } else if (axis == 1) {
        for (int k = 0; k < ny; ++k) sum += (forward ? Q[iy * ny + k] : Q[k * ny + iy]) * src[ix + nx * (k + ny * iz)];
    } else {
        const int stride_z = nx * ny, base = ix + nx * iy;
        for (int k = 0; k < nz; ++k) sum += (forward ? Q[iz * nz + k] : Q[k * nz + iz]) * src[base + k * stride_z];
    }
    dst[cid] = sum;
}

HD_INLINE void spectral_poisson_div_cell(Real* spec, Real* phi_raw_out, int cid,
                                         int nx, int ny, const Real* lx, const Real* ly, const Real* lz, bool write_out) {
    if (!write_out) {
        const int ix = cid % nx, iy = (cid / nx) % ny, iz = cid / (nx * ny);
        const Real denom = lx[ix] + ly[iy] + lz[iz];
        spec[cid] = (denom > Real(1.0e-12)) ? (spec[cid] / denom) : Real(0);
    } else {
        phi_raw_out[cid] = spec[cid];
    }
}

#if TRANSPORT_HAS_CUDA
__global__ void accum_multipoles_kernel(const Real* rho_q, int nc, GridConfig g, double* mp10) {
    __shared__ double s_mp[10][256];
    const int tid = threadIdx.x, c = blockIdx.x * blockDim.x + tid;
    double loc[10] = {};
    if (c < nc) eval_cell_multipoles(rho_q, c, g, loc);
    for (int k = 0; k < 10; ++k) s_mp[k][tid] = loc[k];
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { for (int k = 0; k < 10; ++k) s_mp[k][tid] += s_mp[k][tid + stride]; }
        __syncthreads();
    }
    if (tid == 0) {
        for (int k = 0; k < 10; ++k) if (s_mp[k][0] != 0.0) portable_atomic_add_double(&mp10[k], s_mp[k][0]);
    }
}
__global__ void build_rhs_kernel(const Real* rho_q, Real* rhs, int nc, GridConfig g, const double* mp10) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nc) build_poisson_rhs_cell(rho_q, rhs, c, g, mp10);
}
__global__ void transform_axis_kernel(const Real* __restrict__ src, Real* __restrict__ dst, const Real* __restrict__ Q,
                                      int nc, int nx, int ny, int nz, int axis, bool forward) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nc) transform_axis_1d_cell(src, dst, Q, c, nx, ny, nz, axis, forward);
}
__global__ void spectral_div_or_cast_kernel(Real* spec, Real* phi_out, int nc, int nx, int ny,
                                            const Real* lx, const Real* ly, const Real* lz, bool write_out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < nc) spectral_poisson_div_cell(spec, phi_out, c, nx, ny, lx, ly, lz, write_out);
}
#endif

}  // namespace coulomb_detail

class CoulombPoissonSolver {
public:
    void configure(const GridConfig& gcfg) {
        gcfg_ = gcfg;
        const int nc = gcfg_.num_cells();
        if (nc <= 0) return;
        std::vector<double> hQx, hQy, hQz, hlx, hly, hlz;
        coulomb_detail::build_1d_laplacian_eigenbasis(gcfg_.nx, gcfg_.dx(), gcfg_.boundary, hQx, hlx);
        coulomb_detail::build_1d_laplacian_eigenbasis(gcfg_.ny, gcfg_.dy(), gcfg_.boundary, hQy, hly);
        coulomb_detail::build_1d_laplacian_eigenbasis(gcfg_.nz, gcfg_.dz(), gcfg_.boundary, hQz, hlz);
        auto to_real = [](const std::vector<double>& v) {
            std::vector<Real> out(v.size());
            for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<Real>(v[i]);
            return out;
        };
        Qx_.copy_from_host(to_real(hQx)); Qy_.copy_from_host(to_real(hQy)); Qz_.copy_from_host(to_real(hQz));
        lx_.copy_from_host(to_real(hlx)); ly_.copy_from_host(to_real(hly)); lz_.copy_from_host(to_real(hlz));
        buf_a_.resize(nc); buf_b_.resize(nc); mp10_.resize(10);
    }

    void solve(const DeviceBuffer<Real>& rho_q, DeviceBuffer<Real>& phi_raw_out) {
        const int nc = gcfg_.num_cells();
        if (nc <= 0) return;
        const int nx = gcfg_.nx, ny = gcfg_.ny, nz = gcfg_.nz;
        mp10_.zero();
#if TRANSPORT_HAS_CUDA
        constexpr int TPB = 256;
        const int blocks = (nc + TPB - 1) / TPB;
        if (gcfg_.boundary == BoundaryMode::OpenExpanding) {
            coulomb_detail::accum_multipoles_kernel<<<blocks, TPB>>>(rho_q.data(), nc, gcfg_, mp10_.data());
        }
        coulomb_detail::build_rhs_kernel<<<blocks, TPB>>>(rho_q.data(), buf_a_.data(), nc, gcfg_, mp10_.data());
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_a_.data(), buf_b_.data(), Qx_.data(), nc, nx, ny, nz, 0, true);
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_b_.data(), buf_a_.data(), Qy_.data(), nc, nx, ny, nz, 1, true);
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_a_.data(), buf_b_.data(), Qz_.data(), nc, nx, ny, nz, 2, true);
        coulomb_detail::spectral_div_or_cast_kernel<<<blocks, TPB>>>(buf_b_.data(), nullptr, nc, nx, ny, lx_.data(), ly_.data(), lz_.data(), false);
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_b_.data(), buf_a_.data(), Qz_.data(), nc, nx, ny, nz, 2, false);
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_a_.data(), buf_b_.data(), Qy_.data(), nc, nx, ny, nz, 1, false);
        coulomb_detail::transform_axis_kernel<<<blocks, TPB>>>(buf_b_.data(), buf_a_.data(), Qx_.data(), nc, nx, ny, nz, 0, false);
        coulomb_detail::spectral_div_or_cast_kernel<<<blocks, TPB>>>(buf_a_.data(), phi_raw_out.data(), nc, nx, ny, nullptr, nullptr, nullptr, true);
        CUDA_CHECK(cudaGetLastError());
#else
        if (gcfg_.boundary == BoundaryMode::OpenExpanding) {
            double loc[10];
            for (int c = 0; c < nc; ++c) {
                if (coulomb_detail::eval_cell_multipoles(rho_q.data(), c, gcfg_, loc)) {
                    for (int k = 0; k < 10; ++k) mp10_.data()[k] += loc[k];
                }
            }
        }
        for (int c = 0; c < nc; ++c) coulomb_detail::build_poisson_rhs_cell(rho_q.data(), buf_a_.data(), c, gcfg_, mp10_.data());
        host_transform_axis(buf_a_.data(), buf_b_.data(), Qx_.data(), nx, ny, nz, 0, true);
        host_transform_axis(buf_b_.data(), buf_a_.data(), Qy_.data(), nx, ny, nz, 1, true);
        host_transform_axis(buf_a_.data(), buf_b_.data(), Qz_.data(), nx, ny, nz, 2, true);
        for (int c = 0; c < nc; ++c) coulomb_detail::spectral_poisson_div_cell(buf_b_.data(), nullptr, c, nx, ny, lx_.data(), ly_.data(), lz_.data(), false);
        host_transform_axis(buf_b_.data(), buf_a_.data(), Qz_.data(), nx, ny, nz, 2, false);
        host_transform_axis(buf_a_.data(), buf_b_.data(), Qy_.data(), nx, ny, nz, 1, false);
        host_transform_axis(buf_b_.data(), buf_a_.data(), Qx_.data(), nx, ny, nz, 0, false);
        for (int c = 0; c < nc; ++c) coulomb_detail::spectral_poisson_div_cell(buf_a_.data(), phi_raw_out.data(), c, nx, ny, nullptr, nullptr, nullptr, true);
#endif
    }

private:
    static void host_transform_axis(const Real* src, Real* dst, const Real* Q,
                                    int nx, int ny, int nz, int axis, bool forward) {
        std::memset(dst, 0, static_cast<std::size_t>(nx * ny * nz) * sizeof(Real));
        if (axis == 0) {
            for (int yz = 0; yz < ny * nz; ++yz) {
                const Real* s = src + yz * nx;
                Real* d = dst + yz * nx;
                for (int i = 0; i < nx; ++i) {
                    Real acc = Real(0);
                    for (int k = 0; k < nx; ++k) acc += (forward ? Q[i * nx + k] : Q[k * nx + i]) * s[k];
                    d[i] = acc;
                }
            }
        } else if (axis == 1) {
            for (int iz = 0; iz < nz; ++iz) {
                for (int j = 0; j < ny; ++j) {
                    Real* d = dst + nx * (j + ny * iz);
                    for (int k = 0; k < ny; ++k) {
                        const Real q = forward ? Q[j * ny + k] : Q[k * ny + j];
                        const Real* s = src + nx * (k + ny * iz);
                        for (int ix = 0; ix < nx; ++ix) d[ix] += q * s[ix];
                    }
                }
            }
        } else {
            const int nxy = nx * ny;
            for (int out_k = 0; out_k < nz; ++out_k) {
                Real* d = dst + out_k * nxy;
                for (int k = 0; k < nz; ++k) {
                    const Real q = forward ? Q[out_k * nz + k] : Q[k * nz + out_k];
                    const Real* s = src + k * nxy;
                    for (int ixy = 0; ixy < nxy; ++ixy) d[ixy] += q * s[ixy];
                }
            }
        }
    }

    GridConfig gcfg_;
    DeviceBuffer<Real> Qx_, Qy_, Qz_, lx_, ly_, lz_, buf_a_, buf_b_;
    DeviceBuffer<double> mp10_;
};

}  // namespace transport
