// =================================================================================================
// cooper_frye_hypersurface.cuh — 4D Cornelius Hypersurface Extraction & Cluster-HRG Cooper-Frye
//
// Physics & Numerical Architecture:
//   1. 4D Cornelius Isosurface Triangulation (Huovinen & Petersen, Eur. Phys. J. A 48 (2012) 171):
//      Slices each 4D spacetime hypercube [t_0, t_1] x [x_i, x_{i+1}]^3 along n_B(t, x) = n_fr,
//      assembling disconnected ambiguity-resolved 2-faces into oriented 3-polyhedra whose exact
//      4D divergence-theorem normal dSigma_mu points outward (toward n_B < n_fr).
//   2. Eckart Rest-Frame Covariant Flux Decomposition:
//      Boosts lab dSigma_mu to the local Eckart baryon rest frame u^mu = gamma (1, v_E), where
//        p^mu dSigma_mu = E^* dSigma_0^* + p^* . dSigma_vec^*,   dSigma_0^* = u^mu dSigma_mu.
//   3. Quantum 58-Species Cluster-HRG EoS Inversion & Two-Stage Conservation Projection:
//      Inverts (n_B, Y_p, e_th) -> (T, mu_B, mu_Q) including Fermi-Dirac / Bose-Einstein quantum
//      statistics, Pauli-Ropke-Mott in-medium cluster shifts, and optional chemical-nonequilibrium
//      quasi-pions (mu_pi, mu_{Q,pi}), followed by a global 2x2 high/low-(Z/A) fugacity solve
//      (lam_hi, lam_lo) enforcing exact E[B_CF] = int J_B^mu dSigma_mu and E[Q_CF] = int J_Q^mu dSigma_mu.
//   4. Pratt-Torrieri Affine Shear-Stress Deformation (Phys. Rev. C 82 (2010) 044903):
//      Deforms thermal LRF momentum q -> p^* = e_stretch * Lambda * q with symmetric unimodular
//      Lambda (det Lambda = 1) matching the Fermi-degeneracy-filtered LRF kinetic pressure tensor
//      P_kin^{*,ij} while e_stretch = (Tr(alpha^2)/3)^{-1/2} preserves mean thermal kinetic energy.
// =================================================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/mean_field.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/freezeout_clusters.cuh"
#include "sim/grid.cuh"
#include "sim/hcgf_io.cuh"
#include "sim/particles.cuh"

namespace transport {

struct CooperFryeElement {
    int step = 0, cell_id = 0, sub_id = 0;
    bool is_cap = false;
    bool is_box_wall = false;
    double t_fm = 0.0, x_fm = 0.0, y_fm = 0.0, z_fm = 0.0;
    double dSigma[4] = {};           // Covariant 3-surface normal (dSigma_0, dSigma_x, dSigma_y, dSigma_z) [fm^3]
    double vx_e = 0.0, vy_e = 0.0, vz_e = 0.0, u0 = 1.0;
    double dSigma0_star = 0.0;       // u^mu dSigma_mu [fm^3] (signed comoving outflow volume)
    double dSigma_vec_star[3] = {};  // Rest-frame spatial normal [fm^3]
    double nB_fm3 = 0.0, Yp = 0.40, e_th_gev = 0.0;
    double dB_hydro = 0.0;           // Exact signed J_B^mu dSigma_mu across element
    double dQ_hydro = 0.0;           // Exact signed J_{Q,B}^mu dSigma_mu across element
    double dN_qpi_hydro = 0.0;       // Exact signed quasi-pion flux J_{pi+Delta}^mu dSigma_mu across element
    double dQ_qpi_hydro = 0.0;       // Exact signed quasi-pion charge flux J_{Q,pi+Delta}^mu dSigma_mu across element
    double dP_hydro[4] = {};         // Exact signed T_B^{nu mu} dSigma_mu across element [GeV]
    double Pkin_star[6] = {};
    double T_gev = 0.0, muB_gev = 0.0, muQ_gev = 0.0, mu_pi_gev = 0.0, mu_qpi_gev = 0.0;
};

struct ConservationQuantities {
    double B = 0.0;
    double Q = 0.0;
    double E_gev = 0.0;
    double Px_gev = 0.0, Py_gev = 0.0, Pz_gev = 0.0;
};

struct CooperFryeConservationReport {
    ConservationQuantities qmd_initial;      // Initial QMD ensemble at t = 0 (per event)
    ConservationQuantities qmd_final;        // Pre-particlization QMD ensemble at t = t_max (per event)
    ConservationQuantities hcgf_surface;     // 4D Cornelius surface integral int_Sigma (J_B, J_Q, T_B) . dSigma
    ConservationQuantities cf_particlized;   // Emitted Cooper-Frye particles on Sigma (after decays, per event)
    ConservationQuantities halo_baryons;     // Exterior dilute halo complement (per event)
    ConservationQuantities free_pions;       // Asymptotic QMD pions (per event)
    ConservationQuantities total_asymptotic; // cf_particlized + halo_baryons + free_pions (per event)
    double neg_flux_baryon_frac = 0.0;       // |B(p.dSigma < 0)| / B(p.dSigma > 0) measuring negative-flux cancellation
};

inline ConservationQuantities sum_particles_conservation(const std::vector<HostParticle>& pvec, int n_events) {
    ConservationQuantities cq{};
    const double inv_ev = 1.0 / static_cast<double>(std::max(1, n_events));
    for (const auto& hp : pvec) {
        const double w = host_particle_weight(hp) * inv_ev;
        const SpeciesInfo sp = get_species_info(hp.species);
        cq.B += w * sp.baryon_num;
        cq.Q += w * sp.charge;
        cq.E_gev  += w * hp.E;
        cq.Px_gev += w * hp.px;
        cq.Py_gev += w * hp.py;
        cq.Pz_gev += w * hp.pz;
    }
    return cq;
}

namespace cf_detail {

inline double det3(double a0, double a1, double a2,
                   double b0, double b1, double b2,
                   double c0, double c1, double c2) {
    return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0);
}

inline void vertex_coords_unit(int mask, double X[4]) {
    X[0] = (mask & 1) ? 1.0 : 0.0;
    X[1] = (mask & 2) ? 1.0 : 0.0;
    X[2] = (mask & 4) ? 1.0 : 0.0;
    X[3] = (mask & 8) ? 1.0 : 0.0;
}

inline int perm4_parity_sign(int a, int b, int c, int d) {
    int p[4] = {a, b, c, d};
    int inv = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            if (p[i] > p[j]) ++inv;
    return (inv & 1) ? -1 : +1;
}

// Precomputed hypercube topology for the 4D Cornelius algorithm (Huovinen & Petersen, EPJA 48 (2012) 171)
struct CorneliusTopology4D {
    struct Edge { int v0, v1, axis; };
    struct Square {
        int d1, d2, o1, s1, o2, s2;
        int c00, c10, c01, c11;
        int e_bot, e_right, e_top, e_left;
    };
    struct Cube {
        int d_fix, s_fix;
        int a1, a2, a3;
        int corners[8];
        int sq_ids[6];
        int sq_orient_sign[6]; // nu_sign * mu_sign * eps(d_fix, d_sq_in_cube, sq.d1, sq.d2)
    };

    Edge edges[32] = {};
    int edge_lookup[16][16] = {};
    Square squares[24] = {};
    Cube cubes[8] = {};

    CorneliusTopology4D() {
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) edge_lookup[i][j] = -1;

        int e_cnt = 0;
        for (int ax = 0; ax < 4; ++ax) {
            for (int m = 0; m < 16; ++m) {
                if (m & (1 << ax)) continue;
                const int m1 = m | (1 << ax);
                edges[e_cnt] = {m, m1, ax};
                edge_lookup[m][m1] = edge_lookup[m1][m] = e_cnt;
                ++e_cnt;
            }
        }

        int sq_cnt = 0;
        for (int d1 = 0; d1 < 4; ++d1) {
            for (int d2 = d1 + 1; d2 < 4; ++d2) {
                int oth[2], oc = 0;
                for (int d = 0; d < 4; ++d) if (d != d1 && d != d2) oth[oc++] = d;
                for (int s1 = 0; s1 < 2; ++s1) {
                    for (int s2 = 0; s2 < 2; ++s2) {
                        const int base = (s1 << oth[0]) | (s2 << oth[1]);
                        const int c00 = base;
                        const int c10 = base | (1 << d1);
                        const int c01 = base | (1 << d2);
                        const int c11 = base | (1 << d1) | (1 << d2);
                        squares[sq_cnt++] = {
                            d1, d2, oth[0], s1, oth[1], s2,
                            c00, c10, c01, c11,
                            edge_lookup[c00][c10], edge_lookup[c10][c11],
                            edge_lookup[c01][c11], edge_lookup[c00][c01]
                        };
                    }
                }
            }
        }

        for (int df = 0; df < 4; ++df) {
            for (int sf = 0; sf < 2; ++sf) {
                Cube& cb = cubes[2 * df + sf];
                cb.d_fix = df;
                cb.s_fix = sf;
                int ax[3], ac = 0;
                for (int d = 0; d < 4; ++d) if (d != df) ax[ac++] = d;
                cb.a1 = ax[0]; cb.a2 = ax[1]; cb.a3 = ax[2];

                int cc = 0;
                for (int m = 0; m < 16; ++m) {
                    if (((m >> df) & 1) == sf) cb.corners[cc++] = m;
                }

                int sc = 0;
                const int nu_sign = sf ? +1 : -1;
                for (int q = 0; q < 24; ++q) {
                    const Square& sq = squares[q];
                    int d_q = -1, s_q = 0;
                    if (sq.o1 == df && sq.s1 == sf)      { d_q = sq.o2; s_q = sq.s2; }
                    else if (sq.o2 == df && sq.s2 == sf) { d_q = sq.o1; s_q = sq.s1; }
                    if (d_q < 0) continue;
                    const int mu_sign = s_q ? +1 : -1;
                    cb.sq_ids[sc] = q;
                    cb.sq_orient_sign[sc] = nu_sign * mu_sign * perm4_parity_sign(df, d_q, sq.d1, sq.d2);
                    ++sc;
                }
            }
        }
    }
};

inline const CorneliusTopology4D& get_cornelius_topology_4d() {
    static const CorneliusTopology4D topo{};
    return topo;
}

struct CorneliusPatch4D {
    double dsig_unit[4] = {};
    double xbar[4] = {};
};

// Exact 4D Cornelius hypersurface finder (Line -> Square -> Cube -> Hypercube; Huovinen & Petersen 2012)
// Returns number of disconnected 3-surface elements (0..8) inside unit hypercube [0, 1]^4
inline int cornelius_find_surface_4d(const double f16[16], CorneliusPatch4D out_patches[8]) {
    int n_pos_4d = 0;
    for (int b = 0; b < 16; ++b) {
        if (f16[b] >= 0.0) ++n_pos_4d;
    }
    if (n_pos_4d == 0 || n_pos_4d == 16) return 0;

    const CorneliusTopology4D& topo = get_cornelius_topology_4d();

    // 1. 1D Edge crossings (32 edges)
    bool e_active[32] = {};
    double e_pos[32][4] = {};
    for (int e = 0; e < 32; ++e) {
        const int v0 = topo.edges[e].v0, v1 = topo.edges[e].v1;
        const double f0 = f16[v0], f1 = f16[v1];
        if ((f0 >= 0.0) == (f1 >= 0.0)) continue;
        e_active[e] = true;
        vertex_coords_unit(v0, e_pos[e]);
        const double denom = f0 - f1;
        e_pos[e][topo.edges[e].axis] = (std::fabs(denom) > 1.0e-30) ? std::clamp(f0 / denom, 0.0, 1.0) : 0.5;
    }

    // 2. 2D Square segments (24 squares -> at most 48 segments) with exact 2D center saddle disambiguation
    struct Seg2D { int ea, eb, sq_id, v_dil; bool enclose_dense; };
    Seg2D segs[48];
    int sq_seg_start[24] = {}, sq_seg_cnt[24] = {};
    int n_segs = 0;

    for (int q = 0; q < 24; ++q) {
        const auto& sq = topo.squares[q];
        sq_seg_start[q] = n_segs;
        const int e4[4] = {sq.e_bot, sq.e_right, sq.e_top, sq.e_left};
        int act[4], na = 0;
        for (int k = 0; k < 4; ++k) if (e_active[e4[k]]) act[na++] = e4[k];
        if (na == 2) {
            int vd = sq.c00;
            if (f16[sq.c00] < 0.0) vd = sq.c00;
            else if (f16[sq.c10] < 0.0) vd = sq.c10;
            else if (f16[sq.c01] < 0.0) vd = sq.c01;
            else vd = sq.c11;
            const int n_p_sq = (f16[sq.c00] >= 0.0) + (f16[sq.c10] >= 0.0) + (f16[sq.c01] >= 0.0) + (f16[sq.c11] >= 0.0);
            segs[n_segs++] = {act[0], act[1], q, vd, (n_p_sq <= 2)};
        } else if (na == 4) {
            const double f_mid = 0.25 * (f16[sq.c00] + f16[sq.c10] + f16[sq.c01] + f16[sq.c11]);
            const bool c00_pos = (f16[sq.c00] >= 0.0);
            if ((f_mid >= 0.0) == c00_pos) {
                // (0,0) and (1,1) connected across center -> separate (1,0) and (0,1)
                segs[n_segs++] = {sq.e_bot, sq.e_right, q, (f16[sq.c10] < 0.0) ? sq.c10 : sq.c00, !c00_pos};
                segs[n_segs++] = {sq.e_left, sq.e_top,  q, (f16[sq.c01] < 0.0) ? sq.c01 : sq.c11, !c00_pos};
            } else {
                // (1,0) and (0,1) connected across center -> separate (0,0) and (1,1)
                segs[n_segs++] = {sq.e_bot, sq.e_left,  q, c00_pos ? sq.c10 : sq.c00, c00_pos};
                segs[n_segs++] = {sq.e_right, sq.e_top, q, (f16[sq.c11] < 0.0) ? sq.c11 : sq.c01, c00_pos};
            }
        }
        sq_seg_cnt[q] = n_segs - sq_seg_start[q];
    }
    if (n_segs == 0) return 0;

    // 3. 3D Cube polygons (8 boundary cubes -> closed oriented segment loops + Cornelius 3D center check)
    struct OrientedSeg { int seg_id, e_start, e_end; };
    struct Poly3D {
        int cube_id = 0;
        int n_os = 0;
        OrientedSeg os[12];
        double cent[4] = {};
    };
    Poly3D polys[32];
    int n_polys = 0;

    for (int c = 0; c < 8; ++c) {
        const auto& cb = topo.cubes[c];
        OrientedSeg loc[12];
        bool enc_dense_flag = true;
        int n_loc = 0;

        for (int k = 0; k < 6; ++k) {
            const int q = cb.sq_ids[k];
            const auto& sq = topo.squares[q];
            const int osign = cb.sq_orient_sign[k];
            for (int s = 0; s < sq_seg_cnt[q]; ++s) {
                const int sid = sq_seg_start[q] + s;
                int ea = segs[sid].ea, eb = segs[sid].eb;
                double x_dil[4];
                vertex_coords_unit(segs[sid].v_dil, x_dil);
                const double dp1 = e_pos[eb][sq.d1] - e_pos[ea][sq.d1];
                const double dp2 = e_pos[eb][sq.d2] - e_pos[ea][sq.d2];
                const double wd1 = x_dil[sq.d1]     - e_pos[ea][sq.d1];
                const double wd2 = x_dil[sq.d2]     - e_pos[ea][sq.d2];
                if (osign * (dp1 * wd2 - dp2 * wd1) > 0.0) std::swap(ea, eb);
                loc[n_loc++] = {sid, ea, eb};
                enc_dense_flag = segs[sid].enclose_dense;
            }
        }
        if (n_loc < 3) continue;

        bool used[12] = {};
        int loop_start[6] = {}, loop_cnt[6] = {};
        OrientedSeg ordered[12];
        int n_ord = 0, n_loops = 0;

        for (int i = 0; i < n_loc; ++i) {
            if (used[i]) continue;
            loop_start[n_loops] = n_ord;
            used[i] = true;
            ordered[n_ord++] = loc[i];
            int cur_end = loc[i].e_end;
            const int first_start = loc[i].e_start;
            while (cur_end != first_start) {
                int nxt = -1;
                for (int j = 0; j < n_loc; ++j) {
                    if (!used[j] && (loc[j].e_start == cur_end || loc[j].e_end == cur_end)) { nxt = j; break; }
                }
                if (nxt < 0) break;
                used[nxt] = true;
                OrientedSeg o = loc[nxt];
                if (o.e_start != cur_end) std::swap(o.e_start, o.e_end);
                ordered[n_ord++] = o;
                cur_end = o.e_end;
            }
            loop_cnt[n_loops] = n_ord - loop_start[n_loops];
            ++n_loops;
        }

        bool merge_cube_loops = false;
        if (n_loops >= 2) {
            double f_cube = 0.0;
            int np_c = 0;
            for (int m = 0; m < 8; ++m) {
                const double fv = f16[cb.corners[m]];
                f_cube += 0.125 * fv;
                if (fv >= 0.0) ++np_c;
            }
            if ((np_c < 4 && f_cube >= 0.0) || (np_c > 4 && f_cube < 0.0) ||
                (np_c == 4 && ((enc_dense_flag && f_cube >= 0.0) || (!enc_dense_flag && f_cube < 0.0)))) {
                merge_cube_loops = true;
            }
        }

        auto emit_poly = [&](int i0, int cnt) {
            if (cnt < 3 || n_polys >= 32) return;
            Poly3D& P = polys[n_polys++];
            P.cube_id = c;
            P.n_os = cnt;
            double c0[4] = {};
            for (int k = 0; k < cnt; ++k) {
                P.os[k] = ordered[i0 + k];
                for (int m = 0; m < 4; ++m)
                    c0[m] += 0.5 * (e_pos[P.os[k].e_start][m] + e_pos[P.os[k].e_end][m]) / cnt;
            }
            double area_sum = 0.0, cw[4] = {};
            for (int k = 0; k < cnt; ++k) {
                const double* pA = e_pos[P.os[k].e_start];
                const double* pB = e_pos[P.os[k].e_end];
                const double u1 = pA[cb.a1] - c0[cb.a1], u2 = pA[cb.a2] - c0[cb.a2], u3 = pA[cb.a3] - c0[cb.a3];
                const double v1 = pB[cb.a1] - c0[cb.a1], v2 = pB[cb.a2] - c0[cb.a2], v3 = pB[cb.a3] - c0[cb.a3];
                const double cx = u2 * v3 - u3 * v2, cy = u3 * v1 - u1 * v3, cz = u1 * v2 - u2 * v1;
                const double ar = 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
                area_sum += ar;
                for (int m = 0; m < 4; ++m) cw[m] += ar * (c0[m] + pA[m] + pB[m]) / 3.0;
            }
            for (int m = 0; m < 4; ++m) P.cent[m] = (area_sum > 1.0e-18) ? (cw[m] / area_sum) : c0[m];
        };

        if (merge_cube_loops) {
            emit_poly(0, n_ord);
        } else {
            for (int l = 0; l < n_loops; ++l) emit_poly(loop_start[l], loop_cnt[l]);
        }
    }
    if (n_polys == 0) return 0;

    // 4. 4D Hypercube polyhedra: group connected 3D polygons sharing 2D segments + Cornelius 4D center check
    int seg_owner[48];
    for (int s = 0; s < n_segs; ++s) seg_owner[s] = -1;
    int parent[32];
    for (int p = 0; p < n_polys; ++p) parent[p] = p;
    auto uf_find = [&](int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (int p = 0; p < n_polys; ++p) {
        for (int k = 0; k < polys[p].n_os; ++k) {
            const int sid = polys[p].os[k].seg_id;
            if (seg_owner[sid] < 0) {
                seg_owner[sid] = p;
            } else {
                const int r1 = uf_find(seg_owner[sid]), r2 = uf_find(p);
                if (r1 != r2) parent[r2] = r1;
            }
        }
    }

    int comp_roots[32], n_comp = 0;
    for (int p = 0; p < n_polys; ++p) {
        if (uf_find(p) == p) comp_roots[n_comp++] = p;
    }
    if (n_comp >= 2) {
        double f_4d = 0.0;
        for (int b = 0; b < 16; ++b) f_4d += 0.0625 * f16[b];
        if ((n_pos_4d < 8 && f_4d >= 0.0) || (n_pos_4d > 8 && f_4d < 0.0)) {
            for (int p = 0; p < n_polys; ++p) parent[p] = comp_roots[0];
            n_comp = 1;
        }
    }

    int n_out = 0;
    for (int c_idx = 0; c_idx < n_comp && n_out < 8; ++c_idx) {
        const int root = comp_roots[c_idx];
        double c4_init[4] = {};
        int p_cnt = 0;
        for (int p = 0; p < n_polys; ++p) {
            if (uf_find(p) != root) continue;
            for (int m = 0; m < 4; ++m) c4_init[m] += polys[p].cent[m];
            ++p_cnt;
        }
        if (p_cnt == 0) continue;
        for (int m = 0; m < 4; ++m) c4_init[m] /= p_cnt;

        auto eval_pyramid = [&](const double C[4], double dsig_sum[4], double xw_sum[4], double& vol_sum) {
            dsig_sum[0] = dsig_sum[1] = dsig_sum[2] = dsig_sum[3] = 0.0;
            xw_sum[0] = xw_sum[1] = xw_sum[2] = xw_sum[3] = 0.0;
            vol_sum = 0.0;
            for (int p = 0; p < n_polys; ++p) {
                if (uf_find(p) != root) continue;
                const double* P0 = polys[p].cent;
                const double A[4] = {P0[0] - C[0], P0[1] - C[1], P0[2] - C[2], P0[3] - C[3]};
                for (int k = 0; k < polys[p].n_os; ++k) {
                    const double* P1 = e_pos[polys[p].os[k].e_start];
                    const double* P2 = e_pos[polys[p].os[k].e_end];
                    const double B[4]  = {P1[0] - C[0], P1[1] - C[1], P1[2] - C[2], P1[3] - C[3]};
                    const double Cv[4] = {P2[0] - C[0], P2[1] - C[1], P2[2] - C[2], P2[3] - C[3]};
                    const double V[4] = {
                        +det3(A[1], A[2], A[3], B[1], B[2], B[3], Cv[1], Cv[2], Cv[3]) / 6.0,
                        -det3(A[0], A[2], A[3], B[0], B[2], B[3], Cv[0], Cv[2], Cv[3]) / 6.0,
                        +det3(A[0], A[1], A[3], B[0], B[1], B[3], Cv[0], Cv[1], Cv[3]) / 6.0,
                        -det3(A[0], A[1], A[2], B[0], B[1], B[2], Cv[0], Cv[1], Cv[2]) / 6.0
                    };
                    const double vol = std::sqrt(V[0] * V[0] + V[1] * V[1] + V[2] * V[2] + V[3] * V[3]);
                    for (int m = 0; m < 4; ++m) {
                        dsig_sum[m] += V[m];
                        xw_sum[m] += vol * 0.25 * (C[m] + P0[m] + P1[m] + P2[m]);
                    }
                    vol_sum += vol;
                }
            }
        };

        double ds_tmp[4], xw_tmp[4], v_tmp = 0.0;
        eval_pyramid(c4_init, ds_tmp, xw_tmp, v_tmp);
        if (v_tmp <= 1.0e-18) continue;

        double c4_ref[4];
        for (int m = 0; m < 4; ++m) c4_ref[m] = std::clamp(xw_tmp[m] / v_tmp, 0.0, 1.0);
        double ds_fin[4], xw_fin[4], v_fin = 0.0;
        eval_pyramid(c4_ref, ds_fin, xw_fin, v_fin);
        if (v_fin <= 1.0e-18) continue;

        CorneliusPatch4D& patch = out_patches[n_out++];
        for (int m = 0; m < 4; ++m) {
            patch.dsig_unit[m] = ds_fin[m];
            patch.xbar[m] = std::clamp(xw_fin[m] / v_fin, 0.0, 1.0);
        }
    }
    return n_out;
}

inline void quadrilinear_weights(const double x[4], double w16[16]) {
    for (int b = 0; b < 16; ++b) {
        const double wt = (b & 1) ? x[0] : (1.0 - x[0]);
        const double wx = (b & 2) ? x[1] : (1.0 - x[1]);
        const double wy = (b & 4) ? x[2] : (1.0 - x[2]);
        const double wz = (b & 8) ? x[3] : (1.0 - x[3]);
        w16[b] = wt * wx * wy * wz;
    }
}

// Transform covariant lab dSigma_mu to Eckart local rest frame (where p^mu dSigma_mu == E* dSigma0* + p* . dSigma_vec*)
inline void boost_covariant_dsigma_to_lrf(const double dSigma[4], double vx, double vy, double vz,
                                          double& u0_out, double& dSigma0_star, double dSigma_vec_star[3]) {
    const double v2 = std::min(0.9990, vx * vx + vy * vy + vz * vz);
    const double u0 = 1.0 / std::sqrt(1.0 - v2);
    const double v_dot_s = vx * dSigma[1] + vy * dSigma[2] + vz * dSigma[3];
    u0_out = u0;
    dSigma0_star = u0 * (dSigma[0] + v_dot_s);
    const double pref = u0 * (dSigma[0] + (u0 / (u0 + 1.0)) * v_dot_s);
    dSigma_vec_star[0] = dSigma[1] + vx * pref;
    dSigma_vec_star[1] = dSigma[2] + vy * pref;
    dSigma_vec_star[2] = dSigma[3] + vz * pref;
}

}  // namespace cf_detail

class CooperFryeHypersurface {
public:
    CooperFryeHypersurface(const FreezeoutConfig& cfg, const GridConfig& gcfg)
        : cfg_(cfg), gcfg_(gcfg) {}

    void set_local_anisotropy(bool on) { cfg_.local_anisotropy = on; }

    void reset() {
        has_prev_ = false;
        prev_t_fm_ = 0.0;
        emitted_quasi_pions_ = false;
        eos_cache_valid_ = false;
        mean_T_mev_ = 0.0;
        neg_flux_baryon_frac_ = 0.0;
        clusters_sampled_ = 0;
        baryons_sampled_ = 0;
        prev_snap_ = HcgfGridSnapshot{};
        elements_.clear();
        cached_el_neq_.clear();
        cached_el_venv_.clear();
    }

    // Record 3D coarse-grained HCGF snapshot and extract 3+1D n_B(t,x) == n_fr elements over [prev_t, t_fm]
    void push_slice(int step, double t_fm, const HcgfGridSnapshot& snap, bool allow_extract = true) {
        if (snap.fields[20].empty()) return;
        if (has_prev_ && allow_extract && t_fm > prev_t_fm_ + 1.0e-9) {
            eos_cache_valid_ = false;
            extract_slab_elements(step, prev_t_fm_, t_fm, prev_snap_, snap);
        }
        prev_snap_ = snap;
        prev_t_fm_ = t_fm;
        has_prev_ = true;
    }

    // Close any remaining dense matter n_B(t_max, x) >= n_fr at the final time step with spacelike dSigma = (dV, 0, 0, 0)
    void finalize_cap(int step, double t_fm, const HcgfGridSnapshot& snap) {
        if (snap.fields[20].empty()) return;
        eos_cache_valid_ = false;
        const int nx = gcfg_.nx, ny = gcfg_.ny, nz = gcfg_.nz;
        const double dV = gcfg_.cell_volume_fm3();

        for (int iz = 0; iz < nz; ++iz) {
            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    const int c = ix + nx * (iy + ny * iz);
                    const double nb = snap.fields[20][c];
                    if (nb < cfg_.n_fr_fm3) continue;

                    CooperFryeElement el{};
                    el.step = step;
                    el.cell_id = c;
                    el.is_cap = true;
                    el.t_fm = t_fm;
                    el.x_fm = gcfg_.xmin + (ix + 0.5) * gcfg_.dx();
                    el.y_fm = gcfg_.ymin + (iy + 0.5) * gcfg_.dy();
                    el.z_fm = gcfg_.zmin + (iz + 0.5) * gcfg_.dz();
                    el.dSigma[0] = dV;
                    populate_element_fluid_state(
                        el, nb,
                        snap.fields[10][c], snap.fields[11][c], snap.fields[12][c], snap.fields[13][c],
                        snap.fields[14][c], snap.fields[15][c], snap.fields[16][c], snap.fields[17][c],
                        snap.fields[0][c],  snap.fields[1][c],  snap.fields[2][c],  snap.fields[3][c],
                        snap.fields[4][c],  snap.fields[5][c],  snap.fields[6][c],  snap.fields[7][c],
                        snap.fields[8][c],  snap.fields[9][c],
                        snap.pkin_eckart[0][c], snap.pkin_eckart[1][c], snap.pkin_eckart[2][c],
                        snap.pkin_eckart[3][c], snap.pkin_eckart[4][c], snap.pkin_eckart[5][c],
                        snap.fields[18].empty() ? 0.0 : static_cast<double>(snap.fields[18][c]),
                        nb);
                    if (!snap.qpi_j[0].empty()) {
                        el.dN_qpi_hydro = static_cast<double>(snap.qpi_j[0][c]) * dV;
                        el.dQ_qpi_hydro = static_cast<double>(snap.qpi_jq[0][c]) * dV;
                    }
                    if (el.dSigma0_star > 0.0) elements_.push_back(el);
                }
            }
        }
    }

    // Invert interacting cluster-gas EoS and particlize via either DirectIntegration or SignedSampling Cooper-Frye.
    // Set update_summary_stats = false on secondary paired calls (e.g. --out-particles-iso) to preserve primary run stats
    // while reusing the cached 58-species quantum HRG EoS inversion across anisotropy toggles.
    std::vector<HostParticle> sample_particles(int n_events, std::uint64_t seed, bool update_summary_stats = true) {
        if (elements_.empty() || cfg_.mode == ClusterMode::None) return {};
        if (cfg_.cf_mode == CooperFryeMode::DirectIntegration)
            return integrate_particles(n_events, false, update_summary_stats);
        if (cfg_.cf_mode == CooperFryeMode::DirectOutwardIntegration)
            return integrate_particles(n_events, true, update_summary_stats);
        const bool signed_cf = (cfg_.cf_mode == CooperFryeMode::SignedSampling);
        const int m_over = std::max(1, cfg_.oversample_factor);
        const double event_scale = static_cast<double>(std::max(1, n_events)) * static_cast<double>(m_over);

        const std::size_t n_el = elements_.size();
        const unsigned int hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const std::size_t n_workers = (n_el >= 64 && hw_threads > 1) ? std::min<std::size_t>(hw_threads, n_el / 16) : 1;

        std::vector<std::vector<HostParticle>> worker_out(n_workers);
        std::vector<double> worker_cl(n_workers, 0.0), worker_b(n_workers, 0.0);
        std::vector<double> worker_b_pos(n_workers, 0.0), worker_b_neg(n_workers, 0.0);

        if (!eos_cache_valid_ || cached_signed_cf_ != signed_cf || cached_el_neq_.size() != n_el) {
            std::vector<double> worker_t_wsum(n_workers, 0.0);
            double b_hydro_sum = 0.0, q_hydro_sum = 0.0, nqpi_hydro_sum = 0.0, qqpi_hydro_sum = 0.0;
            for (const auto& e : elements_) {
                b_hydro_sum += e.dB_hydro;
                q_hydro_sum += e.dQ_hydro;
                nqpi_hydro_sum += e.dN_qpi_hydro;
                qqpi_hydro_sum += e.dQ_qpi_hydro;
            }
            const bool emit_qpi = cfg_.freezeout_pions_mu_pi && (nqpi_hydro_sum > 1.0e-5);
            const double yp_surf_global = (std::fabs(b_hydro_sum) > 1.0e-9)
                ? std::clamp(q_hydro_sum / b_hydro_sum, 0.02, 0.98) : -1.0;

            cached_el_neq_.resize(n_el);
            cached_el_venv_.assign(n_el, 0.0);
            struct HrgMemoSlot {
                std::uint64_t key = 0ULL;
                double T_gev = 0.0, muB_gev = 0.0, muQ_gev = 0.0;
                std::array<double, NUM_SPECIES> neq{};
            };
            auto solve_range = [&](std::size_t w, std::size_t e0, std::size_t e1) {
                constexpr std::size_t MEMO_MASK = 8191;
                std::vector<HrgMemoSlot> memo(MEMO_MASK + 1);
                for (std::size_t idx = e0; idx < e1; ++idx) {
                    CooperFryeElement& el = elements_[idx];
                    cached_el_neq_[idx].fill(0.0);
                    el.mu_pi_gev = 0.0;
                    el.mu_qpi_gev = 0.0;
                    const double ds_vec_norm = std::sqrt(
                        el.dSigma_vec_star[0] * el.dSigma_vec_star[0] +
                        el.dSigma_vec_star[1] * el.dSigma_vec_star[1] +
                        el.dSigma_vec_star[2] * el.dSigma_vec_star[2]);
                    // Exact rejection-sampling envelope: |p^mu dSigma_mu| / E^* <= |dSigma_0^*| + |dSigma_vec^*|
                    const double v_env = (signed_cf ? std::fabs(el.dSigma0_star) : el.dSigma0_star) + ds_vec_norm;
                    cached_el_venv_[idx] = v_env;
                    if (v_env <= 1.0e-14) continue;

                    const double nB_eos = std::clamp(el.nB_fm3, 0.002, 0.45);
                    const double yp_solve = (signed_cf && yp_surf_global > 0.0 &&
                                             (el.dB_hydro / std::max(1.0e-14, std::fabs(el.dSigma0_star)) < 0.0 ||
                                              el.Yp <= 0.041 || el.Yp >= 0.959))
                                                ? yp_surf_global : el.Yp;
                    double* n_eq = cached_el_neq_[idx].data();
                    const std::uint64_t q_nb  = static_cast<std::uint64_t>(std::llround(nB_eos * 2000.0));
                    const std::uint64_t q_yp  = static_cast<std::uint64_t>(std::llround(yp_solve * 500.0));
                    const std::uint64_t q_eth = static_cast<std::uint64_t>(std::llround((el.e_th_gev + 0.050) * 10000.0));
                    const std::uint64_t mkey  = ((q_nb << 36) | ((q_yp & 0xFFFFULL) << 20) | (q_eth & 0xFFFFFULL)) | (1ULL << 62);
                    const std::size_t mslot   = static_cast<std::size_t>((mkey * 11400714819323198485ULL) >> 51) & MEMO_MASK;
                    HrgMemoSlot& ms = memo[mslot];
                    if (ms.key == mkey) {
                        el.T_gev = ms.T_gev;
                        el.muB_gev = ms.muB_gev;
                        el.muQ_gev = ms.muQ_gev;
                        cached_el_neq_[idx] = ms.neq;
                    } else {
                        fo_detail::invert_local_cluster_eos(q_nb / 2000.0, q_yp / 500.0, (static_cast<double>(q_eth) / 10000.0) - 0.050,
                                                            cfg_.include_excited_clusters, cfg_.max_cluster_A,
                                                            el.T_gev, el.muB_gev, el.muQ_gev,
                                                            n_eq, cfg_.quantum_statistics, !cfg_.forbid_alpha_condensation,
                                                            cfg_.min_T_mev * 1.0e-3, cfg_.forbid_alpha_condensation);
                        ms.key = mkey;
                        ms.T_gev = el.T_gev;
                        ms.muB_gev = el.muB_gev;
                        ms.muQ_gev = el.muQ_gev;
                        ms.neq = cached_el_neq_[idx];
                    }
                    double nB_hrg = 0.0;
                    for (int id = 0; id < NUM_SPECIES; ++id) {
                        const SpeciesInfo sp = get_species_info(id);
                        if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) &&
                            (!sp.is_excited || cfg_.include_excited_clusters)) {
                            nB_hrg += sp.baryon_num * n_eq[id];
                        }
                    }
                    // Stage 1 (local): renormalize HRG densities to local baryon flux n_B,flux and shift free p <-> n for Q_loc
                    if (nB_hrg > 1.0e-14) {
                        const bool well_posed_ds0 = (std::fabs(el.dSigma0_star) > std::max(1.0e-6, 0.10 * v_env));
                        const double nB_flux = (signed_cf && well_posed_ds0)
                            ? std::clamp(el.dB_hydro / el.dSigma0_star, 0.0, std::max(0.50, 4.0 * el.nB_fm3))
                            : el.nB_fm3;
                        const double renorm = nB_flux / nB_hrg;
                        double nQ_hrg = 0.0;
                        for (int id = 0; id < NUM_SPECIES; ++id) {
                            n_eq[id] *= renorm;
                            const SpeciesInfo sp = get_species_info(id);
                            if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) &&
                                (!sp.is_excited || cfg_.include_excited_clusters)) {
                                nQ_hrg += sp.charge * n_eq[id];
                            }
                        }
                        if (well_posed_ds0) {
                            const double nQ_tgt = signed_cf ? (el.dQ_hydro / el.dSigma0_star)
                                                            : std::fabs(el.dQ_hydro / el.dSigma0_star);
                            const double max_dq = std::min(n_eq[PROTON], n_eq[NEUTRON]);
                            const double dq_fix = std::clamp(nQ_tgt - nQ_hrg, -max_dq, max_dq);
                            n_eq[PROTON]  += dq_fix;
                            n_eq[NEUTRON] -= dq_fix;
                        }
                    }
                    if (emit_qpi && el.dSigma0_star > std::max(1.0e-6, 0.12 * v_env)) {
                        const double n_qpi_loc = std::clamp(el.dN_qpi_hydro / el.dSigma0_star, 0.0, 0.25);
                        const double q_qpi_loc = std::clamp(el.dQ_qpi_hydro / el.dSigma0_star, -n_qpi_loc, n_qpi_loc);
                        if (n_qpi_loc > 1.0e-10) {
                            fo_detail::solve_pion_chemical_potentials(
                                el.T_gev, n_qpi_loc, q_qpi_loc, cfg_.quantum_statistics,
                                el.mu_pi_gev, el.mu_qpi_gev,
                                n_eq[PION_MINUS], n_eq[PION_ZERO], n_eq[PION_PLUS]);
                        }
                    }
                    if (el.dSigma0_star > 0.0) worker_t_wsum[w] += (el.T_gev * 1.0e3) * (el.nB_fm3 * el.dSigma0_star);
                }
            };
            if (n_workers > 1) {
                std::vector<std::thread> pool;
                pool.reserve(n_workers);
                for (std::size_t w = 0; w < n_workers; ++w)
                    pool.emplace_back(solve_range, w, (w * n_el) / n_workers, ((w + 1) * n_el) / n_workers);
                for (auto& th : pool) th.join();
            } else {
                solve_range(0, 0, n_el);
            }

            // Stage 2 (global): 2x2 high-(Z/A > Yp_surf) vs low-(Z/A <= Yp_surf) fugacity solve
            // enforcing E[B_CF] == B_surf and E[Q_CF] == Q_surf when local free-nucleon shifts saturate at low T_fr.
            double lam_hi = 1.0, lam_lo = 1.0;
            if (signed_cf && b_hydro_sum > 1.0e-6 && q_hydro_sum > 1.0e-6 && yp_surf_global > 0.0) {
                double b_hi = 0.0, q_hi = 0.0, b_lo = 0.0, q_lo = 0.0;
                for (std::size_t idx = 0; idx < n_el; ++idx) {
                    const double ds0 = elements_[idx].dSigma0_star;
                    if (std::fabs(ds0) <= 1.0e-14 || cached_el_venv_[idx] <= 1.0e-14) continue;
                    const auto& n_eq = cached_el_neq_[idx];
                    for (int id = 0; id < NUM_SPECIES; ++id) {
                        const SpeciesInfo sp = get_species_info(id);
                        if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) || n_eq[id] <= 0.0) continue;
                        if (sp.is_excited && !cfg_.include_excited_clusters) continue;
                        if (static_cast<double>(sp.charge) > yp_surf_global * static_cast<double>(sp.baryon_num)) {
                            b_hi += ds0 * sp.baryon_num * n_eq[id];
                            q_hi += ds0 * sp.charge     * n_eq[id];
                        } else {
                            b_lo += ds0 * sp.baryon_num * n_eq[id];
                            q_lo += ds0 * sp.charge     * n_eq[id];
                        }
                    }
                }
                const double det = b_hi * q_lo - b_lo * q_hi;
                if (std::fabs(det) > 1.0e-12) {
                    const double lh = (b_hydro_sum * q_lo - b_lo * q_hydro_sum) / det;
                    const double ll = (b_hi * q_hydro_sum - b_hydro_sum * q_hi) / det;
                    if (lh > 0.15 && lh < 6.0 && ll > 0.15 && ll < 6.0) { lam_hi = lh; lam_lo = ll; }
                }
            }

            double lam_pim = 1.0, lam_pi0 = 1.0, lam_pip = 1.0;
            if (emit_qpi) {
                double s_pim = 0.0, s_pi0 = 0.0, s_pip = 0.0;
                for (std::size_t idx = 0; idx < n_el; ++idx) {
                    const double ds0 = elements_[idx].dSigma0_star;
                    if (std::fabs(ds0) <= 1.0e-14 || cached_el_venv_[idx] <= 1.0e-14) continue;
                    s_pim += ds0 * cached_el_neq_[idx][PION_MINUS];
                    s_pi0 += ds0 * cached_el_neq_[idx][PION_ZERO];
                    s_pip += ds0 * cached_el_neq_[idx][PION_PLUS];
                }
                const double s_tot = s_pim + s_pi0 + s_pip;
                if (s_tot > 1.0e-9 && nqpi_hydro_sum > 1.0e-6) {
                    const double q_tgt = std::clamp(qqpi_hydro_sum, -0.95 * nqpi_hydro_sum, 0.95 * nqpi_hydro_sum);
                    double f0 = std::clamp(s_pi0 / s_tot, 0.10, 0.65);
                    if (std::fabs(q_tgt) > (1.0 - f0) * nqpi_hydro_sum) {
                        f0 = std::max(0.02, 1.0 - std::fabs(q_tgt) / nqpi_hydro_sum - 0.02);
                    }
                    const double n0_t = f0 * nqpi_hydro_sum;
                    const double np_t = 0.5 * ((1.0 - f0) * nqpi_hydro_sum + q_tgt);
                    const double nm_t = 0.5 * ((1.0 - f0) * nqpi_hydro_sum - q_tgt);
                    if (s_pim > 1.0e-12) lam_pim = std::clamp(nm_t / s_pim, 0.05, 8.0);
                    if (s_pi0 > 1.0e-12) lam_pi0 = std::clamp(n0_t / s_pi0, 0.05, 8.0);
                    if (s_pip > 1.0e-12) lam_pip = std::clamp(np_t / s_pip, 0.05, 8.0);
                }
            }

            cached_t_wsum_ = 0.0;
            for (std::size_t w = 0; w < n_workers; ++w) cached_t_wsum_ += worker_t_wsum[w];
            cached_emit_qpi_ = emit_qpi;
            cached_yp_surf_ = yp_surf_global;
            cached_lam_hi_ = lam_hi;
            cached_lam_lo_ = lam_lo;
            cached_lam_pim_ = lam_pim;
            cached_lam_pi0_ = lam_pi0;
            cached_lam_pip_ = lam_pip;
            cached_signed_cf_ = signed_cf;
            eos_cache_valid_ = true;
        }

        const bool emit_qpi = cached_emit_qpi_;
        if (update_summary_stats) emitted_quasi_pions_ = emit_qpi;
        const double yp_surf_global = cached_yp_surf_;
        const double lam_hi = cached_lam_hi_, lam_lo = cached_lam_lo_;
        const double lam_pim = cached_lam_pim_, lam_pi0 = cached_lam_pi0_, lam_pip = cached_lam_pip_;

        auto run_range = [&](std::size_t w, std::size_t e0, std::size_t e1) {
            auto& out = worker_out[w];
            for (std::size_t idx = e0; idx < e1; ++idx) {
                CooperFryeElement& el = elements_[idx];
                const double v_env = cached_el_venv_[idx];
                if (v_env <= 1.0e-14) continue;
                const auto& n_eq = cached_el_neq_[idx];

                // Pratt-Torrieri unimodular shear deformation Lambda (det Lambda = 1) + kinetic energy invariant e_stretch
                double Lambda[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                double alphas[3] = {1.0, 1.0, 1.0};
                if (cfg_.local_anisotropy) {
                    hcgf_detail::compute_pratt_torrieri_lambda(el.Pkin_star, Lambda, alphas);
                }
                const double e_stretch = 1.0 / std::sqrt(std::max(0.25, (alphas[0] * alphas[0] + alphas[1] * alphas[1] + alphas[2] * alphas[2]) / 3.0));

                const std::uint64_t el_key = (static_cast<std::uint64_t>(el.cell_id) << 4) +
                                             static_cast<std::uint64_t>(el.sub_id) +
                                             (el.is_cap ? 0x40000000ULL : 0ULL) +
                                             (el.is_box_wall ? 0x20000000ULL : 0ULL);
                PhiloxRng rng(seed ^ 0xC009E2F2ULL, static_cast<std::uint64_t>(el.step), el_key);
                PhiloxRng ev_rng(seed ^ 0xE7E11701ULL, static_cast<std::uint64_t>(el.step), el_key);
                const std::uint32_t n_ev_u = static_cast<std::uint32_t>(std::max(1, n_events));

                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    const bool is_pi = is_pion(id);
                    if (is_pi) {
                        if (!emit_qpi || n_eq[id] <= 0.0) continue;
                    } else {
                        if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) || n_eq[id] <= 0.0) continue;
                        if (sp.is_excited && !cfg_.include_excited_clusters) continue;
                    }
                    const double lam_sp = is_pi
                        ? ((id == PION_MINUS) ? lam_pim : ((id == PION_PLUS) ? lam_pip : lam_pi0))
                        : ((static_cast<double>(sp.charge) > yp_surf_global * static_cast<double>(sp.baryon_num)) ? lam_hi : lam_lo);

                    const int n_cand = fo_detail::sample_poisson(event_scale * v_env * (lam_sp * n_eq[id]), rng);
                    for (int k = 0; k < n_cand; ++k) {
                        const double mk = sp.is_excited ? sample_thermal_breit_wigner_mass(id, el.T_gev, rng) : sp.pole_mass_gev;
                        const FourVector q = sample_maxwell_juttner(mk, el.T_gev, rng);
                        const double pxs = e_stretch * (Lambda[0] * q.x + Lambda[1] * q.y + Lambda[2] * q.z);
                        const double pys = e_stretch * (Lambda[3] * q.x + Lambda[4] * q.y + Lambda[5] * q.z);
                        const double pzs = e_stretch * (Lambda[6] * q.x + Lambda[7] * q.y + Lambda[8] * q.z);
                        const double es = std::sqrt(mk * mk + pxs * pxs + pys * pys + pzs * pzs);

                        // Signed Cooper-Frye flux weight: (p^mu dSigma_mu) / (E* V_env) in [-1, +1]
                        const double flux_num = el.dSigma0_star +
                            (pxs * el.dSigma_vec_star[0] + pys * el.dSigma_vec_star[1] + pzs * el.dSigma_vec_star[2]) / es;
                        if (!signed_cf) {
                            if (flux_num <= 0.0 || rng.uniform() * v_env > flux_num) continue;
                        } else {
                            if (rng.uniform() * v_env > std::fabs(flux_num)) continue;
                        }
                        const double sgn = (flux_num >= 0.0) ? 1.0 : -1.0;

                        const FourVector plab = lorentz_boost_from_cm(mk, es, pxs, pys, pzs, el.vx_e, el.vy_e, el.vz_e, el.u0);
                        HostParticle hp{};
                        hp.t = el.t_fm;
                        hp.x = el.x_fm; hp.y = el.y_fm; hp.z = el.z_fm;
                        hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
                        hp.mass = mk;
                        hp.species = id;
                        hp.collided = 5;
                        hp.freezeout_tag = (flux_num >= 0.0) ? m_over : -m_over;
                        hp.weight = sgn / static_cast<double>(m_over);
                        hp.event_id = static_cast<int>(ev_rng.uniform_int(n_ev_u));
                        out.push_back(hp);
                        worker_b[w] += sgn * sp.baryon_num;
                        if (sgn > 0.0) worker_b_pos[w] += sp.baryon_num;
                        else           worker_b_neg[w] += sp.baryon_num;
                        if (sp.baryon_num >= 2) worker_cl[w] += sgn;
                    }
                }
            }
        };

        if (n_workers > 1) {
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (std::size_t w = 0; w < n_workers; ++w) {
                pool.emplace_back(run_range, w, (w * n_el) / n_workers, ((w + 1) * n_el) / n_workers);
            }
            for (auto& th : pool) th.join();
        } else {
            run_range(0, 0, n_el);
        }

        std::size_t tot_p = 0;
        double tot_cl_raw = 0.0, tot_b_raw = 0.0, tot_b_pos = 0.0, tot_b_neg = 0.0;
        for (std::size_t w = 0; w < n_workers; ++w) {
            tot_p += worker_out[w].size();
            tot_cl_raw += worker_cl[w];
            tot_b_raw  += worker_b[w];
            tot_b_pos  += worker_b_pos[w];
            tot_b_neg  += worker_b_neg[w];
        }
        if (update_summary_stats) {
            double pos_b_flux = 0.0;
            for (const auto& e : elements_) {
                if (e.dSigma0_star > 0.0) pos_b_flux += e.nB_fm3 * e.dSigma0_star;
            }
            mean_T_mev_ = (pos_b_flux > 1.0e-12) ? (cached_t_wsum_ / pos_b_flux) : 0.0;
            neg_flux_baryon_frac_ = (tot_b_pos > 1.0e-9) ? (tot_b_neg / tot_b_pos) : 0.0;
            clusters_sampled_ = static_cast<long long>(std::llround(tot_cl_raw / m_over));
            baryons_sampled_  = static_cast<long long>(std::llround(tot_b_raw  / m_over));
        }

        std::vector<HostParticle> result;
        if (!worker_out.empty()) {
            result = std::move(worker_out[0]);
            result.reserve(tot_p);
            for (std::size_t w = 1; w < worker_out.size(); ++w) {
                result.insert(result.end(), worker_out[w].begin(), worker_out[w].end());
                std::vector<HostParticle>().swap(worker_out[w]);
            }
        }
        return result;
    }

    // Deterministic direct phase-space integration across the 4D Cornelius hypersurface (signed or outward-only p^mu dSigma_mu > 0)
    std::vector<HostParticle> integrate_particles(int n_events, bool outward_only = false, bool update_summary_stats = true) {
        if (elements_.empty() || cfg_.mode == ClusterMode::None) return {};
        const double ev_scale = static_cast<double>(std::max(1, n_events));
        double b_surf_tot = 0.0, q_surf_tot = 0.0, nqpi_surf_tot = 0.0, qqpi_surf_tot = 0.0;
        for (const auto& e : elements_) {
            b_surf_tot += e.dB_hydro;
            q_surf_tot += e.dQ_hydro;
            nqpi_surf_tot += e.dN_qpi_hydro;
            qqpi_surf_tot += e.dQ_qpi_hydro;
        }
        const bool emit_qpi = cfg_.freezeout_pions_mu_pi && (nqpi_surf_tot > 1.0e-6);
        if (update_summary_stats) emitted_quasi_pions_ = emit_qpi;
        const double yp_surf_global = (std::fabs(b_surf_tot) > 1.0e-9)
            ? std::clamp(q_surf_tot / b_surf_tot, 0.02, 0.98) : 0.40;

        std::vector<CooperFryeElement> work_els;
        std::vector<int> el_to_work(elements_.size(), -1);
        if (elements_.size() <= 1024) {
            work_els = elements_;
            for (std::size_t i = 0; i < elements_.size(); ++i) el_to_work[i] = static_cast<int>(i);
        } else {
            double t0 = elements_[0].t_fm, t1 = t0;
            double x0 = elements_[0].x_fm, x1 = x0, y0 = elements_[0].y_fm, y1 = y0, z0 = elements_[0].z_fm, z1 = z0;
            for (const auto& e : elements_) {
                t0 = std::min(t0, e.t_fm); t1 = std::max(t1, e.t_fm);
                x0 = std::min(x0, e.x_fm); x1 = std::max(x1, e.x_fm);
                y0 = std::min(y0, e.y_fm); y1 = std::max(y1, e.y_fm);
                z0 = std::min(z0, e.z_fm); z1 = std::max(z1, e.z_fm);
            }
            const double dt_s = std::max(1.0e-3, t1 - t0), dx_s = std::max(0.5, x1 - x0);
            const double dy_s = std::max(0.5, y1 - y0),    dz_s = std::max(0.5, z1 - z0);
            constexpr int NT = 10, NX = 20, NY = 20, NZ = 20, NBINS = 2 * 2 * NT * NX * NY * NZ;
            std::vector<CooperFryeElement> bins(NBINS);
            std::vector<double> bw(NBINS, 0.0);
            std::vector<std::array<double, 6>> bvv(NBINS, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
            std::vector<int> raw_bin(elements_.size(), -1);
            for (std::size_t ei = 0; ei < elements_.size(); ++ei) {
                const auto& e = elements_[ei];
                const int ic = e.is_cap ? 1 : 0, isg = (e.dB_hydro >= 0.0) ? 1 : 0;
                const int it = std::clamp(static_cast<int>(NT * (e.t_fm - t0) / dt_s), 0, NT - 1);
                const int ix = std::clamp(static_cast<int>(NX * (e.x_fm - x0) / dx_s), 0, NX - 1);
                const int iy = std::clamp(static_cast<int>(NY * (e.y_fm - y0) / dy_s), 0, NY - 1);
                const int iz = std::clamp(static_cast<int>(NZ * (e.z_fm - z0) / dz_s), 0, NZ - 1);
                const int b = (((((ic * 2 + isg) * NT + it) * NX + ix) * NY + iy) * NZ + iz);
                raw_bin[ei] = b;
                const double w = std::max(1.0e-12, std::fabs(e.dB_hydro));
                CooperFryeElement& acc = bins[b];
                if (bw[b] == 0.0) acc.Yp = 0.0;
                acc.is_cap = e.is_cap; acc.step = e.step; acc.cell_id = b;
                for (int m = 0; m < 4; ++m) { acc.dSigma[m] += e.dSigma[m]; acc.dP_hydro[m] += e.dP_hydro[m]; }
                acc.dB_hydro += e.dB_hydro; acc.dQ_hydro += e.dQ_hydro;
                acc.dN_qpi_hydro += e.dN_qpi_hydro; acc.dQ_qpi_hydro += e.dQ_qpi_hydro;
                acc.t_fm += w * e.t_fm; acc.x_fm += w * e.x_fm; acc.y_fm += w * e.y_fm; acc.z_fm += w * e.z_fm;
                acc.vx_e += w * e.vx_e; acc.vy_e += w * e.vy_e; acc.vz_e += w * e.vz_e;
                bvv[b][0] += w * e.vx_e * e.vx_e; bvv[b][1] += w * e.vx_e * e.vy_e; bvv[b][2] += w * e.vx_e * e.vz_e;
                bvv[b][3] += w * e.vy_e * e.vy_e; bvv[b][4] += w * e.vy_e * e.vz_e; bvv[b][5] += w * e.vz_e * e.vz_e;
                acc.nB_fm3 += w * e.nB_fm3; acc.e_th_gev += w * e.e_th_gev; acc.Yp += w * e.Yp;
                for (int s = 0; s < 6; ++s) acc.Pkin_star[s] += w * e.Pkin_star[s];
                bw[b] += w;
            }
            std::vector<int> bin_to_work(NBINS, -1);
            for (int b = 0; b < NBINS; ++b) {
                if (bw[b] <= 0.0) continue;
                CooperFryeElement& acc = bins[b];
                const double inv = 1.0 / bw[b];
                acc.t_fm *= inv; acc.x_fm *= inv; acc.y_fm *= inv; acc.z_fm *= inv;
                acc.vx_e *= inv; acc.vy_e *= inv; acc.vz_e *= inv;
                acc.nB_fm3 *= inv; acc.e_th_gev *= inv; acc.Yp = std::clamp(acc.Yp * inv, 0.03, 0.97);
                for (int s = 0; s < 6; ++s) acc.Pkin_star[s] *= inv;
                // Sub-bin collective-velocity Reynolds stress correction:
                // When aggregating micro-elements into a 4D macro-element, variance of Eckart velocity v_E
                // across the bin contributes n_B * m_N * gamma^2 * Cov(v_E^i, v_E^j) to macro-element P_kin^*.
                const double g2_bin = 1.0 / std::max(1.0e-3, 1.0 - (acc.vx_e * acc.vx_e + acc.vy_e * acc.vy_e + acc.vz_e * acc.vz_e));
                const double rey_fac = acc.nB_fm3 * phys::MASS_NUCLEON_AVG * g2_bin;
                acc.Pkin_star[0] += rey_fac * std::max(0.0, bvv[b][0] * inv - acc.vx_e * acc.vx_e);
                acc.Pkin_star[1] += rey_fac * (bvv[b][1] * inv - acc.vx_e * acc.vy_e);
                acc.Pkin_star[2] += rey_fac * (bvv[b][2] * inv - acc.vx_e * acc.vz_e);
                acc.Pkin_star[3] += rey_fac * std::max(0.0, bvv[b][3] * inv - acc.vy_e * acc.vy_e);
                acc.Pkin_star[4] += rey_fac * (bvv[b][4] * inv - acc.vy_e * acc.vz_e);
                acc.Pkin_star[5] += rey_fac * std::max(0.0, bvv[b][5] * inv - acc.vz_e * acc.vz_e);
                cf_detail::boost_covariant_dsigma_to_lrf(acc.dSigma, acc.vx_e, acc.vy_e, acc.vz_e,
                                                         acc.u0, acc.dSigma0_star, acc.dSigma_vec_star);
                if (std::fabs(acc.dB_hydro) > 1.0e-10) {
                    const double max_dev = std::min({0.30, acc.Yp - 0.03, 0.97 - acc.Yp});
                    if (max_dev > 0.0) acc.Yp = std::clamp(acc.dQ_hydro / acc.dB_hydro, acc.Yp - max_dev, acc.Yp + max_dev);
                }
                bin_to_work[b] = static_cast<int>(work_els.size());
                work_els.push_back(acc);
            }
            for (std::size_t ei = 0; ei < elements_.size(); ++ei) {
                if (raw_bin[ei] >= 0) el_to_work[ei] = bin_to_work[raw_bin[ei]];
            }
        }

        const std::size_t n_w = work_els.size();
        std::vector<std::array<double, NUM_SPECIES>> w_neq(n_w);
        double t_wsum = 0.0, pos_b_flux = 0.0;
        for (std::size_t idx = 0; idx < n_w; ++idx) {
            CooperFryeElement& el = work_els[idx];
            w_neq[idx].fill(0.0);
            el.mu_pi_gev = 0.0;
            el.mu_qpi_gev = 0.0;
            if (std::fabs(el.dSigma0_star) <= 1.0e-13 || std::fabs(el.dB_hydro) <= 1.0e-13) continue;
            if (outward_only && (el.dSigma0_star <= 0.0 || el.dB_hydro <= 0.0)) continue;

            const double nB_eos = std::clamp(std::fabs(el.dB_hydro / el.dSigma0_star), 0.002, 0.45);
            double* n_eq = w_neq[idx].data();
            fo_detail::invert_local_cluster_eos(nB_eos, el.Yp, el.e_th_gev, cfg_.include_excited_clusters,
                                                cfg_.max_cluster_A, el.T_gev, el.muB_gev, el.muQ_gev,
                                                n_eq, cfg_.quantum_statistics, !cfg_.forbid_alpha_condensation,
                                                cfg_.min_T_mev * 1.0e-3, cfg_.forbid_alpha_condensation);
            double nB_hrg = 0.0;
            for (int id = 0; id < NUM_SPECIES; ++id) {
                const SpeciesInfo sp = get_species_info(id);
                if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) &&
                    (!sp.is_excited || cfg_.include_excited_clusters)) {
                    nB_hrg += sp.baryon_num * n_eq[id];
                }
            }
            if (nB_hrg <= 1.0e-15) continue;
            const double renorm = (el.dB_hydro / el.dSigma0_star) / nB_hrg;
            double nQ_hrg = 0.0;
            for (int id = 0; id < NUM_SPECIES; ++id) {
                n_eq[id] *= renorm;
                const SpeciesInfo sp = get_species_info(id);
                if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) &&
                    (!sp.is_excited || cfg_.include_excited_clusters)) {
                    nQ_hrg += sp.charge * n_eq[id];
                }
            }
            const double max_dq = std::min(std::fabs(n_eq[PROTON]), std::fabs(n_eq[NEUTRON]));
            const double dq_fix = std::clamp((el.dQ_hydro / el.dSigma0_star) - nQ_hrg, -max_dq, max_dq);
            n_eq[PROTON]  += dq_fix;
            n_eq[NEUTRON] -= dq_fix;
            if (emit_qpi && (!outward_only || el.dN_qpi_hydro > 0.0)) {
                const double nqpi_loc = el.dN_qpi_hydro / el.dSigma0_star;
                if (nqpi_loc > 1.0e-12) {
                    fo_detail::solve_pion_chemical_potentials(
                        el.T_gev, nqpi_loc, el.dQ_qpi_hydro / el.dSigma0_star, cfg_.quantum_statistics,
                        el.mu_pi_gev, el.mu_qpi_gev, n_eq[PION_MINUS], n_eq[PION_ZERO], n_eq[PION_PLUS]);
                } else if (nqpi_loc < -1.0e-12 && !outward_only) {
                    double nm = 0.0, n0 = 0.0, np = 0.0;
                    fo_detail::solve_pion_chemical_potentials(
                        el.T_gev, -nqpi_loc, -(el.dQ_qpi_hydro / el.dSigma0_star), cfg_.quantum_statistics,
                        el.mu_pi_gev, el.mu_qpi_gev, nm, n0, np);
                    n_eq[PION_MINUS] = -nm; n_eq[PION_ZERO] = -n0; n_eq[PION_PLUS] = -np;
                }
            }
            if (el.dB_hydro > 0.0) { t_wsum += (el.T_gev * 1.0e3) * el.dB_hydro; pos_b_flux += el.dB_hydro; }
        }
        for (std::size_t ei = 0; ei < elements_.size(); ++ei) {
            const int wi = el_to_work[ei];
            if (wi >= 0 && wi < static_cast<int>(n_w)) {
                elements_[ei].T_gev = work_els[wi].T_gev;
                elements_[ei].muB_gev = work_els[wi].muB_gev;
                elements_[ei].muQ_gev = work_els[wi].muQ_gev;
                elements_[ei].mu_pi_gev = work_els[wi].mu_pi_gev;
                elements_[ei].mu_qpi_gev = work_els[wi].mu_qpi_gev;
            }
        }

        static constexpr double GL6_X[6] = {
            -0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
             0.2386191860831969,  0.6612093864662645,  0.9324695142031521
        };
        static constexpr double GL6_W[6] = {
             0.0856622461895852,  0.1803807865240693,  0.2339569672863455,
             0.2339569672863455,  0.1803807865240693,  0.0856622461895852
        };
        static constexpr double GL2_X[2] = {-0.5773502691896257, 0.5773502691896257};
        static constexpr double GL2_W[2] = {0.5, 0.5};

        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const std::size_t n_workers = (n_w >= 32 && hw > 1) ? std::min<std::size_t>(hw, n_w / 8) : 1;
        std::vector<std::vector<HostParticle>> w_out(n_workers);

        auto quad_range = [&](std::size_t w, std::size_t i0, std::size_t i1) {
            auto& loc = w_out[w];
            for (std::size_t idx = i0; idx < i1; ++idx) {
                const CooperFryeElement& el = work_els[idx];
                if (std::fabs(el.dSigma0_star) <= 1.0e-13 || std::fabs(el.dB_hydro) <= 1.0e-13) continue;
                if (outward_only && (el.dSigma0_star <= 0.0 || el.dB_hydro <= 0.0)) continue;
                const auto& n_eq = w_neq[idx];

                double Lambda[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, alphas[3] = {1.0, 1.0, 1.0};
                if (cfg_.local_anisotropy) {
                    hcgf_detail::compute_pratt_torrieri_lambda(el.Pkin_star, Lambda, alphas);
                }
                const double tr_a2 = (alphas[0] * alphas[0] + alphas[1] * alphas[1] + alphas[2] * alphas[2]) / 3.0;
                const double e_stretch = 1.0 / std::sqrt(std::max(0.25, tr_a2));

                const int ev_id = static_cast<int>(idx % static_cast<std::size_t>(std::max(1, n_events)));
                // Deterministic golden-ratio radial shift + SO(3) sphere rotation per macro-element:
                // eliminates polar/azimuthal y0 & u_t0 histogram comb aliasing while preserving exact
                // antipodal symmetry (-q_hat) and exact spherical-harmonic polynomial orthogonality.
                const double seq_q = static_cast<double>(idx + 1);
                const double jr = std::fmod(seq_q * 0.6180339887498949, 1.0) - 0.5;
                const double phi0 = phys::TWO_PI * std::fmod(seq_q * 0.3819660112501051, 1.0);
                const double ca_q = 1.0 - 2.0 * std::fmod(seq_q * 0.7548776662466927, 1.0);
                const double sa_q = std::sqrt(std::max(0.0, 1.0 - ca_q * ca_q));
                const double ba_q = phys::TWO_PI * std::fmod(seq_q * 0.5698402909980532, 1.0);
                const double cb_q = std::cos(ba_q), sb_q = std::sin(ba_q);

                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    const bool is_pi = is_pion(id);
                    if (is_pi) {
                        if (!emit_qpi || std::fabs(n_eq[id] * el.dSigma0_star) <= 1.0e-7) continue;
                    } else {
                        if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) ||
                            std::fabs(n_eq[id] * el.dSigma0_star) <= 1.0e-7) continue;
                        if (sp.is_excited && !cfg_.include_excited_clusters) continue;
                    }

                    const double mk = sp.pole_mass_gev;
                    const double p_th = std::sqrt(std::max(1.0e-8, mk * el.T_gev + 1.5 * el.T_gev * el.T_gev));
                    const bool fine = (std::fabs(n_eq[id] * el.dSigma0_star) * std::max(1, sp.baryon_num) >= 1.5e-3);
                    const int nr = fine ? 8 : 3, nth = fine ? 6 : 2, nphi = fine ? 12 : 4;
                    double q_nodes[8], u_raw[8], u_sum = 0.0;
                    const double dxi = fine ? 0.64 : 1.15;
                    const double t_safe = std::max(1.0e-4, el.T_gev);
                    const double mu_pi_eff = is_pi ? std::min(el.mu_pi_gev + sp.charge * el.mu_qpi_gev, 0.985 * mk) : 0.0;
                    for (int r = 0; r < nr; ++r) {
                        const double xi = std::max(0.08, (r + 0.5 + 0.65 * jr) * dxi);
                        q_nodes[r] = xi * p_th;
                        const double eq = std::sqrt(mk * mk + q_nodes[r] * q_nodes[r]);
                        if (is_pi && cfg_.quantum_statistics) {
                            const double arg = std::clamp((eq - mu_pi_eff) / t_safe, 1.0e-3, 80.0);
                            u_raw[r] = q_nodes[r] * q_nodes[r] * (dxi / std::expm1(arg));
                        } else {
                            u_raw[r] = q_nodes[r] * q_nodes[r] * std::exp(-std::clamp((eq - mk) / t_safe, 0.0, 80.0)) * dxi;
                        }
                        u_sum += u_raw[r];
                    }
                    if (u_sum <= 1.0e-30) continue;

                    double cphi[12], sphi[12];
                    for (int m = 0; m < nphi; ++m) {
                        const double ph = phi0 + (phys::TWO_PI * m) / static_cast<double>(nphi);
                        cphi[m] = std::cos(ph); sphi[m] = std::sin(ph);
                    }
                    const double stretch_sp = e_stretch;
                    for (int r = 0; r < nr; ++r) {
                        const double ur = n_eq[id] * (u_raw[r] / u_sum);
                        for (int j = 0; j < nth; ++j) {
                            const double cth = fine ? GL6_X[j] : GL2_X[j];
                            const double w_ang = (fine ? GL6_W[j] : GL2_W[j]) / static_cast<double>(nphi);
                            const double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));
                            for (int m = 0; m < nphi; ++m) {
                                const double ux0 = sth * cphi[m];
                                const double uy0 = sth * sphi[m];
                                const double uz0 = cth;
                                // SO(3) rotation R_z(ba_q) * R_y(acos(ca_q)) applied to unit quadrature node
                                const double x1 = ca_q * ux0 + sa_q * uz0;
                                const double z1 = -sa_q * ux0 + ca_q * uz0;
                                const double qx = q_nodes[r] * (cb_q * x1 - sb_q * uy0);
                                const double qy = q_nodes[r] * (sb_q * x1 + cb_q * uy0);
                                const double qz = q_nodes[r] * z1;
                                const double pxs = stretch_sp * (Lambda[0] * qx + Lambda[1] * qy + Lambda[2] * qz);
                                const double pys = stretch_sp * (Lambda[3] * qx + Lambda[4] * qy + Lambda[5] * qz);
                                const double pzs = stretch_sp * (Lambda[6] * qx + Lambda[7] * qy + Lambda[8] * qz);
                                const double es = std::sqrt(mk * mk + pxs * pxs + pys * pys + pzs * pzs);
                                const double flux_num = el.dSigma0_star +
                                    (pxs * el.dSigma_vec_star[0] + pys * el.dSigma_vec_star[1] + pzs * el.dSigma_vec_star[2]) / es;
                                if (outward_only && flux_num <= 0.0) continue;
                                const double w_ev = ur * w_ang * flux_num;
                                if (std::fabs(w_ev) <= 1.0e-9) continue;

                                const FourVector plab = lorentz_boost_from_cm(mk, es, pxs, pys, pzs, el.vx_e, el.vy_e, el.vz_e, el.u0);
                                HostParticle hp{};
                                hp.t = el.t_fm; hp.x = el.x_fm; hp.y = el.y_fm; hp.z = el.z_fm;
                                hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
                                hp.mass = mk; hp.species = id; hp.collided = 5;
                                hp.freezeout_tag = (w_ev >= 0.0) ? 1 : -1;
                                hp.event_id = ev_id;
                                hp.weight = w_ev * ev_scale;
                                loc.push_back(hp);
                            }
                        }
                    }
                }
            }
        };
        if (n_workers > 1) {
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (std::size_t w = 0; w < n_workers; ++w)
                pool.emplace_back(quad_range, w, (w * n_w) / n_workers, ((w + 1) * n_w) / n_workers);
            for (auto& th : pool) th.join();
        } else {
            quad_range(0, 0, n_w);
        }

        std::size_t tot_n = 0;
        for (const auto& v : w_out) tot_n += v.size();
        std::vector<HostParticle> out;
        if (!w_out.empty()) {
            out = std::move(w_out[0]);
            out.reserve(tot_n);
            for (std::size_t w = 1; w < w_out.size(); ++w) {
                out.insert(out.end(), w_out[w].begin(), w_out[w].end());
                std::vector<HostParticle>().swap(w_out[w]);
            }
        }

        // Exact 2x2 global (B_surf, Q_surf) + quasi-pion (N_qpi, Q_qpi) conservation projection
        double b_hi = 0.0, q_hi = 0.0, b_lo = 0.0, q_lo = 0.0;
        double s_pim = 0.0, s_pi0 = 0.0, s_pip = 0.0;
        for (const auto& hp : out) {
            const SpeciesInfo sp = get_species_info(hp.species);
            const double w_ev = hp.weight / ev_scale;
            if (is_pion(hp.species)) {
                if (hp.species == PION_MINUS) s_pim += w_ev;
                else if (hp.species == PION_PLUS) s_pip += w_ev;
                else s_pi0 += w_ev;
                continue;
            }
            if (sp.baryon_num < 1) continue;
            if (static_cast<double>(sp.charge) > yp_surf_global * static_cast<double>(sp.baryon_num)) {
                b_hi += w_ev * sp.baryon_num; q_hi += w_ev * sp.charge;
            } else {
                b_lo += w_ev * sp.baryon_num; q_lo += w_ev * sp.charge;
            }
        }
        double lam_hi = 1.0, lam_lo = 1.0;
        const double det = b_hi * q_lo - b_lo * q_hi;
        if (std::fabs(det) > 1.0e-12 && b_surf_tot > 1.0e-9 && q_surf_tot > 1.0e-9) {
            const double lh = (b_surf_tot * q_lo - b_lo * q_surf_tot) / det;
            const double ll = (b_hi * q_surf_tot - b_surf_tot * q_hi) / det;
            if (lh > 0.05 && lh < 8.0 && ll > 0.05 && ll < 8.0) { lam_hi = lh; lam_lo = ll; }
        } else if (b_hi + b_lo > 1.0e-12 && b_surf_tot > 1.0e-9) {
            lam_hi = lam_lo = b_surf_tot / (b_hi + b_lo);
        }

        double lam_pim = 1.0, lam_pi0 = 1.0, lam_pip = 1.0;
        const double s_pi_tot = s_pim + s_pi0 + s_pip;
        if (emit_qpi && s_pi_tot > 1.0e-9 && nqpi_surf_tot > 1.0e-6) {
            const double q_tgt = std::clamp(qqpi_surf_tot, -0.96 * nqpi_surf_tot, 0.96 * nqpi_surf_tot);
            double f0 = std::clamp(s_pi0 / s_pi_tot, 0.08, 0.70);
            if (std::fabs(q_tgt) > (1.0 - f0) * nqpi_surf_tot) {
                f0 = std::max(0.02, 1.0 - std::fabs(q_tgt) / nqpi_surf_tot - 0.01);
            }
            const double n0_t = f0 * nqpi_surf_tot;
            const double np_t = 0.5 * ((1.0 - f0) * nqpi_surf_tot + q_tgt);
            const double nm_t = 0.5 * ((1.0 - f0) * nqpi_surf_tot - q_tgt);
            if (s_pim > 1.0e-12) lam_pim = std::clamp(nm_t / s_pim, 0.01, 20.0);
            if (s_pi0 > 1.0e-12) lam_pi0 = std::clamp(n0_t / s_pi0, 0.01, 20.0);
            if (s_pip > 1.0e-12) lam_pip = std::clamp(np_t / s_pip, 0.01, 20.0);
        }

        double tot_b = 0.0, tot_cl = 0.0, b_pos = 0.0, b_neg = 0.0;
        for (auto& hp : out) {
            const SpeciesInfo sp = get_species_info(hp.species);
            double lam = 1.0;
            if (is_pion(hp.species)) {
                lam = (hp.species == PION_MINUS) ? lam_pim : ((hp.species == PION_PLUS) ? lam_pip : lam_pi0);
            } else if (sp.baryon_num >= 1) {
                lam = (static_cast<double>(sp.charge) > yp_surf_global * static_cast<double>(sp.baryon_num))
                    ? lam_hi : lam_lo;
            }
            hp.weight *= lam;
            const double w_ev = hp.weight / ev_scale;
            tot_b += w_ev * sp.baryon_num;
            if (w_ev >= 0.0) b_pos += w_ev * sp.baryon_num;
            else             b_neg += (-w_ev) * sp.baryon_num;
            if (sp.baryon_num >= 2) tot_cl += w_ev;
        }
        if (update_summary_stats) {
            mean_T_mev_ = (pos_b_flux > 1.0e-12) ? (t_wsum / pos_b_flux) : 0.0;
            neg_flux_baryon_frac_ = (b_pos > 1.0e-9) ? (b_neg / b_pos) : 0.0;
            baryons_sampled_  = static_cast<long long>(std::llround(tot_b));
            clusters_sampled_ = static_cast<long long>(std::llround(tot_cl));
        }
        return out;
    }

    // Zero-allocation O(1)-memory streaming deterministic Cooper-Frye quadrature over the 4D hypersurface.
    // Invokes cb(worker_id, node_idx, hp_per_ev, group_tag) where group_tag: 1 = hi-Y_p baryon, 0 = lo-Y_p baryon.
    template <typename Fn>
    void stream_integrate_baryons(bool outward_only, std::size_t& n_workers_out, double& yp_surf_out,
                                  double surf_bqe[3], Fn&& cb) {
        surf_bqe[0] = 0.0; surf_bqe[1] = 0.0; surf_bqe[2] = 0.0;
        for (const auto& e : elements_) {
            surf_bqe[0] += e.dB_hydro;
            surf_bqe[1] += e.dQ_hydro;
            surf_bqe[2] += e.dP_hydro[0];
        }
        yp_surf_out = (std::fabs(surf_bqe[0]) > 1.0e-9) ? std::clamp(surf_bqe[1] / surf_bqe[0], 0.02, 0.98) : 0.40;
        if (elements_.empty()) { n_workers_out = 1; return; }

        std::vector<CooperFryeElement> work_els;
        if (elements_.size() <= 1024) {
            work_els = elements_;
        } else {
            double t0 = elements_[0].t_fm, t1 = t0, x0 = elements_[0].x_fm, x1 = x0;
            double y0 = elements_[0].y_fm, y1 = y0, z0 = elements_[0].z_fm, z1 = z0;
            for (const auto& e : elements_) {
                t0 = std::min(t0, e.t_fm); t1 = std::max(t1, e.t_fm);
                x0 = std::min(x0, e.x_fm); x1 = std::max(x1, e.x_fm);
                y0 = std::min(y0, e.y_fm); y1 = std::max(y1, e.y_fm);
                z0 = std::min(z0, e.z_fm); z1 = std::max(z1, e.z_fm);
            }
            const double dt_s = std::max(1e-3, t1 - t0), dx_s = std::max(0.5, x1 - x0);
            const double dy_s = std::max(0.5, y1 - y0),  dz_s = std::max(0.5, z1 - z0);
            constexpr std::uint64_t NT = 14, NX = 24, NY = 24, NZ = 24;
            std::vector<std::pair<std::uint64_t, std::uint32_t>> keys(elements_.size());
            for (std::size_t ei = 0; ei < elements_.size(); ++ei) {
                const auto& e = elements_[ei];
                const std::uint64_t flags = (e.is_cap ? 4ULL : 0ULL) | (e.is_box_wall ? 2ULL : 0ULL) | (e.dSigma0_star >= 0.0 ? 1ULL : 0ULL);
                const std::uint64_t it = static_cast<std::uint64_t>(std::clamp<int>(static_cast<int>(NT * (e.t_fm - t0) / dt_s), 0, NT - 1));
                const std::uint64_t ix = static_cast<std::uint64_t>(std::clamp<int>(static_cast<int>(NX * (e.x_fm - x0) / dx_s), 0, NX - 1));
                const std::uint64_t iy = static_cast<std::uint64_t>(std::clamp<int>(static_cast<int>(NY * (e.y_fm - y0) / dy_s), 0, NY - 1));
                const std::uint64_t iz = static_cast<std::uint64_t>(std::clamp<int>(static_cast<int>(NZ * (e.z_fm - z0) / dz_s), 0, NZ - 1));
                keys[ei] = {((((flags * NT + it) * NX + ix) * NY + iy) * NZ + iz), static_cast<std::uint32_t>(ei)};
            }
            std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            work_els.reserve(65536);
            for (std::size_t p = 0; p < keys.size(); ) {
                std::size_t q = p + 1;
                while (q < keys.size() && keys[q].first == keys[p].first) ++q;
                CooperFryeElement acc{};
                acc.Yp = 0.0;
                double bw_s = 0.0, bvv[6] = {0, 0, 0, 0, 0, 0};
                for (std::size_t k = p; k < q; ++k) {
                    const auto& e = elements_[keys[k].second];
                    const double w = std::max(1e-12, std::fabs(e.dSigma0_star) * std::max(1e-4, e.nB_fm3));
                    acc.is_cap = e.is_cap; acc.is_box_wall = e.is_box_wall; acc.step = e.step;
                    for (int m = 0; m < 4; ++m) { acc.dSigma[m] += e.dSigma[m]; acc.dP_hydro[m] += e.dP_hydro[m]; }
                    acc.dB_hydro += e.dB_hydro; acc.dQ_hydro += e.dQ_hydro;
                    acc.t_fm += w * e.t_fm; acc.x_fm += w * e.x_fm; acc.y_fm += w * e.y_fm; acc.z_fm += w * e.z_fm;
                    acc.vx_e += w * e.vx_e; acc.vy_e += w * e.vy_e; acc.vz_e += w * e.vz_e;
                    bvv[0] += w * e.vx_e * e.vx_e; bvv[1] += w * e.vx_e * e.vy_e; bvv[2] += w * e.vx_e * e.vz_e;
                    bvv[3] += w * e.vy_e * e.vy_e; bvv[4] += w * e.vy_e * e.vz_e; bvv[5] += w * e.vz_e * e.vz_e;
                    acc.nB_fm3 += w * e.nB_fm3; acc.e_th_gev += w * e.e_th_gev; acc.Yp += w * e.Yp;
                    for (int s = 0; s < 6; ++s) acc.Pkin_star[s] += w * e.Pkin_star[s];
                    bw_s += w;
                }
                if (bw_s > 0.0) {
                    const double inv = 1.0 / bw_s;
                    acc.t_fm *= inv; acc.x_fm *= inv; acc.y_fm *= inv; acc.z_fm *= inv;
                    acc.vx_e *= inv; acc.vy_e *= inv; acc.vz_e *= inv;
                    acc.nB_fm3 *= inv; acc.e_th_gev *= inv; acc.Yp = std::clamp(acc.Yp * inv, 0.03, 0.97);
                    for (int s = 0; s < 6; ++s) acc.Pkin_star[s] *= inv;
                    const double g2 = 1.0 / std::max(1e-3, 1.0 - (acc.vx_e * acc.vx_e + acc.vy_e * acc.vy_e + acc.vz_e * acc.vz_e));
                    const double rf = acc.nB_fm3 * phys::MASS_NUCLEON_AVG * g2;
                    acc.Pkin_star[0] += rf * std::max(0.0, bvv[0] * inv - acc.vx_e * acc.vx_e);
                    acc.Pkin_star[1] += rf * (bvv[1] * inv - acc.vx_e * acc.vy_e);
                    acc.Pkin_star[2] += rf * (bvv[2] * inv - acc.vx_e * acc.vz_e);
                    acc.Pkin_star[3] += rf * std::max(0.0, bvv[3] * inv - acc.vy_e * acc.vy_e);
                    acc.Pkin_star[4] += rf * (bvv[4] * inv - acc.vy_e * acc.vz_e);
                    acc.Pkin_star[5] += rf * std::max(0.0, bvv[5] * inv - acc.vz_e * acc.vz_e);
                    cf_detail::boost_covariant_dsigma_to_lrf(acc.dSigma, acc.vx_e, acc.vy_e, acc.vz_e, acc.u0, acc.dSigma0_star, acc.dSigma_vec_star);
                    work_els.push_back(acc);
                }
                p = q;
            }
        }

        const std::size_t n_w = work_els.size();
        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const std::size_t nw = (n_w >= 32 && hw > 1) ? std::min<std::size_t>(hw, n_w / 8) : 1;
        n_workers_out = nw;
        static constexpr double GL6_X[6] = {-0.9324695142031521, -0.6612093864662645, -0.2386191860831969, 0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
        static constexpr double GL6_W[6] = {0.0856622461895852, 0.1803807865240693, 0.2339569672863455, 0.2339569672863455, 0.1803807865240693, 0.0856622461895852};
        static constexpr double GL2_X[2] = {-0.5773502691896257, 0.5773502691896257}, GL2_W[2] = {0.5, 0.5};

        struct HrgMemo { std::uint64_t key = 0ULL; double T = 0.0, muB = 0.0, muQ = 0.0; std::array<double, NUM_SPECIES> neq{}; };
        auto run_w = [&](std::size_t w, std::size_t i0, std::size_t i1) {
            constexpr std::size_t MMASK = 8191;
            std::vector<HrgMemo> memo(MMASK + 1);
            std::array<double, NUM_SPECIES> n_eq{};
            const bool signed_cf = !outward_only;
            for (std::size_t idx = i0; idx < i1; ++idx) {
                CooperFryeElement el = work_els[idx];
                const double dsv = std::sqrt(el.dSigma_vec_star[0]*el.dSigma_vec_star[0] + el.dSigma_vec_star[1]*el.dSigma_vec_star[1] + el.dSigma_vec_star[2]*el.dSigma_vec_star[2]);
                const double v_env = (signed_cf ? std::fabs(el.dSigma0_star) : el.dSigma0_star) + dsv;
                if (v_env <= 1e-14) continue;
                if (outward_only && el.dSigma0_star <= -dsv) continue;

                const double nB_eos = std::clamp(el.nB_fm3, 0.002, 0.45);
                const double yp_s = (signed_cf && yp_surf_out > 0.0 &&
                                     (el.dB_hydro / std::max(1e-14, std::fabs(el.dSigma0_star)) < 0.0 || el.Yp <= 0.041 || el.Yp >= 0.959))
                                        ? yp_surf_out : el.Yp;
                const std::uint64_t q_nb = static_cast<std::uint64_t>(std::llround(nB_eos * 2000.0));
                const std::uint64_t q_yp = static_cast<std::uint64_t>(std::llround(yp_s * 500.0));
                const std::uint64_t q_et = static_cast<std::uint64_t>(std::llround((el.e_th_gev + 0.050) * 10000.0));
                const std::uint64_t mkey = ((q_nb << 36) | ((q_yp & 0xFFFFULL) << 20) | (q_et & 0xFFFFFULL)) | (1ULL << 62);
                HrgMemo& ms = memo[static_cast<std::size_t>((mkey * 11400714819323198485ULL) >> 51) & MMASK];
                if (ms.key == mkey) {
                    el.T_gev = ms.T; el.muB_gev = ms.muB; el.muQ_gev = ms.muQ; n_eq = ms.neq;
                } else {
                    n_eq.fill(0.0);
                    fo_detail::invert_local_cluster_eos(q_nb / 2000.0, q_yp / 500.0, (static_cast<double>(q_et) / 10000.0) - 0.050,
                                                        cfg_.include_excited_clusters, cfg_.max_cluster_A,
                                                        el.T_gev, el.muB_gev, el.muQ_gev, n_eq.data(), cfg_.quantum_statistics,
                                                        !cfg_.forbid_alpha_condensation, cfg_.min_T_mev * 1e-3, cfg_.forbid_alpha_condensation);
                    ms.key = mkey; ms.T = el.T_gev; ms.muB = el.muB_gev; ms.muQ = el.muQ_gev; ms.neq = n_eq;
                }
                double nB_h = 0.0, nQ_h = 0.0;
                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) && (!sp.is_excited || cfg_.include_excited_clusters))
                        nB_h += sp.baryon_num * n_eq[id];
                }
                if (nB_h <= 1e-14) continue;
                const bool well_ds0 = (std::fabs(el.dSigma0_star) > std::max(1e-6, 0.10 * v_env));
                const double nB_fl = (signed_cf && well_ds0)
                    ? std::clamp(el.dB_hydro / el.dSigma0_star, 0.0, std::max(0.50, 4.0 * el.nB_fm3))
                    : el.nB_fm3;
                const double ren = nB_fl / nB_h;
                for (int id = 0; id < NUM_SPECIES; ++id) {
                    n_eq[id] *= ren;
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) && (!sp.is_excited || cfg_.include_excited_clusters))
                        nQ_h += sp.charge * n_eq[id];
                }
                if (well_ds0) {
                    const double nQ_t = signed_cf ? (el.dQ_hydro / el.dSigma0_star) : std::fabs(el.dQ_hydro / el.dSigma0_star);
                    const double mdq = std::min(n_eq[PROTON], n_eq[NEUTRON]);
                    const double dqf = std::clamp(nQ_t - nQ_h, -mdq, mdq);
                    n_eq[PROTON] += dqf; n_eq[NEUTRON] -= dqf;
                }

                double Lambda[9] = {1,0,0, 0,1,0, 0,0,1}, alphas[3] = {1,1,1};
                if (cfg_.local_anisotropy) {
                    hcgf_detail::compute_pratt_torrieri_lambda(el.Pkin_star, Lambda, alphas);
                }
                const double est = 1.0 / std::sqrt(std::max(0.25, (alphas[0]*alphas[0] + alphas[1]*alphas[1] + alphas[2]*alphas[2]) / 3.0));
                const double seq_q = static_cast<double>(idx + 1);
                const double jr = std::fmod(seq_q * 0.6180339887498949, 1.0) - 0.5;
                const double phi0 = phys::TWO_PI * std::fmod(seq_q * 0.3819660112501051, 1.0);
                const double ca_q = 1.0 - 2.0 * std::fmod(seq_q * 0.7548776662466927, 1.0), sa_q = std::sqrt(std::max(0.0, 1.0 - ca_q * ca_q));
                const double ba_q = phys::TWO_PI * std::fmod(seq_q * 0.5698402909980532, 1.0), cb_q = std::cos(ba_q), sb_q = std::sin(ba_q);
                std::size_t n_loc = idx * 4096ULL;
                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) || n_eq[id] <= 0.0 || std::fabs(n_eq[id] * v_env) <= 1e-7) continue;
                    if (sp.is_excited && !cfg_.include_excited_clusters) continue;
                    const int grp = (static_cast<double>(sp.charge) > yp_surf_out * static_cast<double>(sp.baryon_num)) ? 1 : 0;
                    const double mk = sp.pole_mass_gev, p_th = std::sqrt(std::max(1e-8, mk * el.T_gev + 1.5 * el.T_gev * el.T_gev));
                    const bool fine = (std::fabs(n_eq[id] * v_env) * sp.baryon_num >= 1.5e-3);
                    const int nr = fine ? 6 : 2, nth = fine ? 6 : 2, nphi = fine ? 8 : 4;
                    const double dxi = fine ? 0.80 : 1.35, ts = std::max(1e-4, el.T_gev);
                    double q_n[8], u_r[8], u_s = 0.0, cph[12], sph[12];
                    for (int r = 0; r < nr; ++r) {
                        q_n[r] = std::max(0.08, (r + 0.5 + 0.65 * jr) * dxi) * p_th;
                        u_r[r] = q_n[r] * q_n[r] * std::exp(-std::clamp((std::sqrt(mk*mk + q_n[r]*q_n[r]) - mk) / ts, 0.0, 80.0)) * dxi;
                        u_s += u_r[r];
                    }
                    if (u_s <= 1e-30) continue;
                    for (int m = 0; m < nphi; ++m) { const double ph = phi0 + (phys::TWO_PI * m) / nphi; cph[m] = std::cos(ph); sph[m] = std::sin(ph); }
                    for (int r = 0; r < nr; ++r) {
                        const double ur = n_eq[id] * (u_r[r] / u_s);
                        for (int j = 0; j < nth; ++j) {
                            const double cth = fine ? GL6_X[j] : GL2_X[j], w_a = (fine ? GL6_W[j] : GL2_W[j]) / nphi, sth = std::sqrt(std::max(0.0, 1.0 - cth*cth));
                            for (int m = 0; m < nphi; ++m) {
                                const double x1 = ca_q * (sth * cph[m]) + sa_q * cth, z1 = -sa_q * (sth * cph[m]) + ca_q * cth;
                                const double qx = q_n[r] * (cb_q * x1 - sb_q * (sth * sph[m])), qy = q_n[r] * (sb_q * x1 + cb_q * (sth * sph[m])), qz = q_n[r] * z1;
                                const double pxs = est * (Lambda[0]*qx + Lambda[1]*qy + Lambda[2]*qz);
                                const double pys = est * (Lambda[3]*qx + Lambda[4]*qy + Lambda[5]*qz);
                                const double pzs = est * (Lambda[6]*qx + Lambda[7]*qy + Lambda[8]*qz);
                                const double es = std::sqrt(mk*mk + pxs*pxs + pys*pys + pzs*pzs);
                                const double fn = el.dSigma0_star + (pxs*el.dSigma_vec_star[0] + pys*el.dSigma_vec_star[1] + pzs*el.dSigma_vec_star[2]) / es;
                                if (outward_only && fn <= 0.0) continue;
                                const double w_ev = ur * w_a * fn;
                                if (std::fabs(w_ev) <= 1e-9) continue;
                                const FourVector pl = lorentz_boost_from_cm(mk, es, pxs, pys, pzs, el.vx_e, el.vy_e, el.vz_e, el.u0);
                                HostParticle hp{};
                                hp.E = pl.t; hp.px = pl.x; hp.py = pl.y; hp.pz = pl.z; hp.mass = mk; hp.species = id; hp.weight = w_ev;
                                cb(w, n_loc++, hp, grp);
                            }
                        }
                    }
                }
            }
        };
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (std::size_t w = 0; w < nw; ++w) pool.emplace_back(run_w, w, (w * n_w) / nw, ((w + 1) * n_w) / nw);
            for (auto& th : pool) th.join();
        } else {
            run_w(0, 0, n_w);
        }
    }

    struct CfsfHeader {
        std::uint32_t magic = 0x46534643U;  // "CFSF"
        std::uint32_t version = 1U;
        std::uint64_t n_elements = 0ULL;
        std::int32_t n_events = 1;
        std::int32_t grid_nx = 0;
        std::int32_t grid_ny = 0;
        std::int32_t grid_nz = 0;
        double box_L_fm = 0.0;
        double n_fr_fm3 = 0.0;
        double elab_amev = 0.0;
        double impact_b_fm = 0.0;
        double mean_T_mev = 0.0;
        double total_B_flux = 0.0;
        double total_Q_flux = 0.0;
        double neg_flux_frac = 0.0;
    };
    static_assert(sizeof(CfsfHeader) == 96, "CfsfHeader must be 96 bytes");

    struct CfsfRecord {
        std::int32_t step = 0;
        std::int32_t cell_id = 0;
        std::int32_t flags = 0;  // bit0: is_cap, bit1: is_box_wall, bits 8..15: sub_id
        float t_fm = 0.0f, x_fm = 0.0f, y_fm = 0.0f, z_fm = 0.0f;
        float dSigma0 = 0.0f, dSigmax = 0.0f, dSigmay = 0.0f, dSigmaz = 0.0f;
        float dSigma0_star = 0.0f;
        float vx_e = 0.0f, vy_e = 0.0f, vz_e = 0.0f;
        float nB_fm3 = 0.0f, Yp = 0.0f, e_th_mev = 0.0f;
        float T_mev = 0.0f, muB_mev = 0.0f, muQ_mev = 0.0f, mu_pi_mev = 0.0f, mu_qpi_mev = 0.0f;
        float dB_hydro = 0.0f, dQ_hydro = 0.0f, dE_hydro_gev = 0.0f;
        float Pxx_star = 0.0f, Pxy_star = 0.0f, Pxz_star = 0.0f;
        float Pyy_star = 0.0f, Pyz_star = 0.0f, Pzz_star = 0.0f;
    };
    static_assert(sizeof(CfsfRecord) == 128, "CfsfRecord must be 128 bytes");

    bool write_elements_binary(int n_events = 1, double elab_amev = 0.0, double impact_b_fm = 0.0,
                               const std::string& override_path = "") const {
        const std::string& path = override_path.empty() ? cfg_.surface_bin_path : override_path;
        if (path.empty()) return false;
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;

        CfsfHeader hdr{};
        hdr.n_elements = static_cast<std::uint64_t>(elements_.size());
        hdr.n_events = std::max(1, n_events);
        hdr.grid_nx = gcfg_.nx;
        hdr.grid_ny = gcfg_.ny;
        hdr.grid_nz = gcfg_.nz;
        hdr.box_L_fm = gcfg_.lx();
        hdr.n_fr_fm3 = cfg_.n_fr_fm3;
        hdr.elab_amev = elab_amev;
        hdr.impact_b_fm = impact_b_fm;
        hdr.mean_T_mev = mean_T_mev_;
        hdr.total_B_flux = total_baryon_flux();
        hdr.total_Q_flux = total_charge_flux();
        hdr.neg_flux_frac = neg_flux_baryon_frac_;
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(CfsfHeader));

        std::vector<CfsfRecord> recs(elements_.size());
        for (std::size_t i = 0; i < elements_.size(); ++i) {
            const auto& el = elements_[i];
            CfsfRecord r{};
            r.step = el.step;
            r.cell_id = el.cell_id;
            r.flags = (el.is_cap ? 1 : 0) | (el.is_box_wall ? 2 : 0) | ((el.sub_id & 0xFF) << 8);
            r.t_fm = static_cast<float>(el.t_fm);
            r.x_fm = static_cast<float>(el.x_fm);
            r.y_fm = static_cast<float>(el.y_fm);
            r.z_fm = static_cast<float>(el.z_fm);
            r.dSigma0 = static_cast<float>(el.dSigma[0]);
            r.dSigmax = static_cast<float>(el.dSigma[1]);
            r.dSigmay = static_cast<float>(el.dSigma[2]);
            r.dSigmaz = static_cast<float>(el.dSigma[3]);
            r.dSigma0_star = static_cast<float>(el.dSigma0_star);
            r.vx_e = static_cast<float>(el.vx_e);
            r.vy_e = static_cast<float>(el.vy_e);
            r.vz_e = static_cast<float>(el.vz_e);
            r.nB_fm3 = static_cast<float>(el.nB_fm3);
            r.Yp = static_cast<float>(el.Yp);
            r.e_th_mev = static_cast<float>(el.e_th_gev * 1.0e3);
            r.T_mev = static_cast<float>(el.T_gev * 1.0e3);
            r.muB_mev = static_cast<float>(el.muB_gev * 1.0e3);
            r.muQ_mev = static_cast<float>(el.muQ_gev * 1.0e3);
            r.mu_pi_mev = static_cast<float>(el.mu_pi_gev * 1.0e3);
            r.mu_qpi_mev = static_cast<float>(el.mu_qpi_gev * 1.0e3);
            r.dB_hydro = static_cast<float>(el.dB_hydro);
            r.dQ_hydro = static_cast<float>(el.dQ_hydro);
            r.dE_hydro_gev = static_cast<float>(el.dP_hydro[0]);
            r.Pxx_star = static_cast<float>(el.Pkin_star[0]);
            r.Pxy_star = static_cast<float>(el.Pkin_star[1]);
            r.Pxz_star = static_cast<float>(el.Pkin_star[2]);
            r.Pyy_star = static_cast<float>(el.Pkin_star[3]);
            r.Pyz_star = static_cast<float>(el.Pkin_star[4]);
            r.Pzz_star = static_cast<float>(el.Pkin_star[5]);
            recs[i] = r;
        }
        if (!recs.empty()) {
            f.write(reinterpret_cast<const char*>(recs.data()),
                    static_cast<std::streamsize>(recs.size() * sizeof(CfsfRecord)));
        }
        return f.good();
    }

    bool read_elements_binary(const std::string& path, CfsfHeader& hdr_out) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        f.read(reinterpret_cast<char*>(&hdr_out), sizeof(CfsfHeader));
        if (!f.good() || hdr_out.magic != 0x46534643U || hdr_out.version != 1) return false;
        reset();
        cfg_.n_fr_fm3 = hdr_out.n_fr_fm3;
        mean_T_mev_ = hdr_out.mean_T_mev;
        neg_flux_baryon_frac_ = hdr_out.neg_flux_frac;
        std::vector<CfsfRecord> recs(static_cast<std::size_t>(hdr_out.n_elements));
        if (!recs.empty()) {
            f.read(reinterpret_cast<char*>(recs.data()),
                   static_cast<std::streamsize>(recs.size() * sizeof(CfsfRecord)));
            if (!f.good()) return false;
        }
        elements_.resize(recs.size());
        for (std::size_t i = 0; i < recs.size(); ++i) {
            const CfsfRecord& r = recs[i];
            CooperFryeElement el{};
            el.step = r.step;
            el.cell_id = r.cell_id;
            el.is_cap = (r.flags & 1) != 0;
            el.is_box_wall = (r.flags & 2) != 0;
            el.sub_id = (r.flags >> 8) & 0xFF;
            el.t_fm = r.t_fm; el.x_fm = r.x_fm; el.y_fm = r.y_fm; el.z_fm = r.z_fm;
            el.dSigma[0] = r.dSigma0; el.dSigma[1] = r.dSigmax;
            el.dSigma[2] = r.dSigmay; el.dSigma[3] = r.dSigmaz;
            el.vx_e = r.vx_e; el.vy_e = r.vy_e; el.vz_e = r.vz_e;
            cf_detail::boost_covariant_dsigma_to_lrf(el.dSigma, el.vx_e, el.vy_e, el.vz_e,
                                                     el.u0, el.dSigma0_star, el.dSigma_vec_star);
            el.nB_fm3 = r.nB_fm3; el.Yp = r.Yp;
            el.e_th_gev = static_cast<double>(r.e_th_mev) * 1.0e-3;
            el.T_gev = static_cast<double>(r.T_mev) * 1.0e-3;
            el.muB_gev = static_cast<double>(r.muB_mev) * 1.0e-3;
            el.muQ_gev = static_cast<double>(r.muQ_mev) * 1.0e-3;
            el.mu_pi_gev = static_cast<double>(r.mu_pi_mev) * 1.0e-3;
            el.mu_qpi_gev = static_cast<double>(r.mu_qpi_mev) * 1.0e-3;
            el.dB_hydro = r.dB_hydro; el.dQ_hydro = r.dQ_hydro;
            el.dP_hydro[0] = r.dE_hydro_gev;
            el.Pkin_star[0] = r.Pxx_star; el.Pkin_star[1] = r.Pxy_star; el.Pkin_star[2] = r.Pxz_star;
            el.Pkin_star[3] = r.Pyy_star; el.Pkin_star[4] = r.Pyz_star; el.Pkin_star[5] = r.Pzz_star;
            elements_[i] = el;
        }
        return true;
    }

    void write_elements_csv() const {
        if (cfg_.cells_csv_path.empty()) return;
        std::ofstream f(cfg_.cells_csv_path);
        f << "step,cell_id,is_cap,t_fm,x_fm,y_fm,z_fm,dSigma0,dSigmax,dSigmay,dSigmaz,"
             "dSigma0_star,nB_fm3,Yp,e_th_mev,T_mev,muB_mev,muQ_mev,mu_pi_mev,mu_qpi_mev,vx_e,vy_e,vz_e,"
             "Pxx_star,Pxy_star,Pxz_star,Pyy_star,Pyz_star,Pzz_star\n";
        for (const auto& el : elements_) {
            f << el.step << "," << el.cell_id << "," << (el.is_cap ? 1 : 0) << ","
              << el.t_fm << "," << el.x_fm << "," << el.y_fm << "," << el.z_fm << ","
              << el.dSigma[0] << "," << el.dSigma[1] << "," << el.dSigma[2] << "," << el.dSigma[3] << ","
              << el.dSigma0_star << "," << el.nB_fm3 << "," << el.Yp << ","
              << el.e_th_gev * 1.0e3 << "," << el.T_gev * 1.0e3 << ","
              << el.muB_gev * 1.0e3 << "," << el.muQ_gev * 1.0e3 << ","
              << el.mu_pi_gev * 1.0e3 << "," << el.mu_qpi_gev * 1.0e3 << ","
              << el.vx_e << "," << el.vy_e << "," << el.vz_e << ","
              << el.Pkin_star[0] << "," << el.Pkin_star[1] << "," << el.Pkin_star[2] << ","
              << el.Pkin_star[3] << "," << el.Pkin_star[4] << "," << el.Pkin_star[5] << "\n";
        }
    }

    const std::vector<CooperFryeElement>& elements() const { return elements_; }
    int num_elements() const { return static_cast<int>(elements_.size()); }
    bool emits_quasi_pions() const { return emitted_quasi_pions_; }
    double total_comoving_volume_fm3() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dSigma0_star;
        return s;
    }
    double total_baryon_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dB_hydro;
        return s;
    }
    double total_charge_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dQ_hydro;
        return s;
    }
    double total_quasi_pion_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dN_qpi_hydro;
        return s;
    }
    double total_quasi_pion_charge_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dQ_qpi_hydro;
        return s;
    }
    ConservationQuantities total_hydro_conservation() const {
        ConservationQuantities cq{};
        for (const auto& e : elements_) {
            cq.B += e.dB_hydro;
            cq.Q += e.dQ_hydro;
            cq.E_gev  += e.dP_hydro[0];
            cq.Px_gev += e.dP_hydro[1];
            cq.Py_gev += e.dP_hydro[2];
            cq.Pz_gev += e.dP_hydro[3];
        }
        return cq;
    }
    double mean_T_mev() const { return mean_T_mev_; }
    double neg_flux_baryon_frac() const { return neg_flux_baryon_frac_; }
    long long clusters_sampled() const { return clusters_sampled_; }
    long long baryons_sampled() const { return baryons_sampled_; }

private:
    void populate_element_fluid_state(CooperFryeElement& el, double nb_hint,
                                      double jb0, double jbx, double jby, double jbz,
                                      double jq0, double jqx, double jqy, double jqz,
                                      double t00, double t0x, double t0y, double t0z,
                                      double txx, double txy, double txz, double tyy, double tyz, double tzz,
                                      double pk0, double pk1, double pk2, double pk3, double pk4, double pk5,
                                      double eps_lrf_interp, double nb_lrf_interp) {
        double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
        hcgf_detail::eval_eckart_frame(jb0, jbx, jby, jbz, t00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
                                       nb_e, eps_e, P_e, vx, vy, vz);
        el.vx_e = vx; el.vy_e = vy; el.vz_e = vz;
        cf_detail::boost_covariant_dsigma_to_lrf(el.dSigma, vx, vy, vz, el.u0, el.dSigma0_star, el.dSigma_vec_star);

        el.dB_hydro = jb0 * el.dSigma[0] + jbx * el.dSigma[1] + jby * el.dSigma[2] + jbz * el.dSigma[3];
        el.dQ_hydro = jq0 * el.dSigma[0] + jqx * el.dSigma[1] + jqy * el.dSigma[2] + jqz * el.dSigma[3];
        el.dP_hydro[0] = t00 * el.dSigma[0] + t0x * el.dSigma[1] + t0y * el.dSigma[2] + t0z * el.dSigma[3];
        el.dP_hydro[1] = t0x * el.dSigma[0] + txx * el.dSigma[1] + txy * el.dSigma[2] + txz * el.dSigma[3];
        el.dP_hydro[2] = t0y * el.dSigma[0] + txy * el.dSigma[1] + tyy * el.dSigma[2] + tyz * el.dSigma[3];
        el.dP_hydro[3] = t0z * el.dSigma[0] + txz * el.dSigma[1] + tyz * el.dSigma[2] + tzz * el.dSigma[3];

        const double nb_eff = std::max(1.0e-6, (nb_e > 1.0e-6) ? nb_e : nb_hint);
        el.nB_fm3 = nb_eff;
        const double nq_lrf = el.u0 * (jq0 - (vx * jqx + vy * jqy + vz * jqz));
        const double yp_lrf = std::clamp(nq_lrf / nb_eff, 0.02, 0.98);
        const double max_dev = std::min({0.30, yp_lrf - 0.04, 0.96 - yp_lrf});
        double yp_val = yp_lrf;
        if (max_dev > 0.0 && std::fabs(el.dB_hydro) > 1.0e-9) {
            yp_val = std::clamp(el.dQ_hydro / el.dB_hydro, yp_lrf - max_dev, yp_lrf + max_dev);
        }
        el.Yp = yp_val;

        const double m_rest = el.Yp * phys::MASS_PROTON + (1.0 - el.Yp) * phys::MASS_NEUTRON;
        el.Pkin_star[0] = pk0; el.Pkin_star[1] = pk1; el.Pkin_star[2] = pk2;
        el.Pkin_star[3] = pk3; el.Pkin_star[4] = pk4; el.Pkin_star[5] = pk5;
        const double e_per_b = (eps_lrf_interp > 1.0e-12 && nb_lrf_interp > 1.0e-9)
            ? (eps_lrf_interp / nb_lrf_interp)
            : (eps_e / nb_eff);
        el.e_th_gev = std::clamp(e_per_b - m_rest, -0.0065, 0.350);
    }

    void extract_slab_elements(int step, double t0, double t1,
                               const HcgfGridSnapshot& s0, const HcgfGridSnapshot& s1) {
        const int nx = gcfg_.nx, ny = gcfg_.ny, nz = gcfg_.nz;
        const bool periodic = (gcfg_.boundary == BoundaryMode::PeriodicBox);
        const int mx = periodic ? nx : (nx - 1);
        const int my = periodic ? ny : (ny - 1);
        const int mz = periodic ? nz : (nz - 1);
        if (mx <= 0 || my <= 0 || mz <= 0) return;

        const double dt = t1 - t0, dx = gcfg_.dx(), dy = gcfg_.dy(), dz = gcfg_.dz();
        const double s_t = dx * dy * dz, s_x = dt * dy * dz, s_y = dt * dx * dz, s_z = dt * dx * dy;

        const unsigned int hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const int n_workers = (mz >= 8 && hw > 1) ? static_cast<int>(std::min<unsigned int>(hw, mz)) : 1;
        std::vector<std::vector<CooperFryeElement>> local_els(n_workers);

        auto scan_z = [&](int w, int z_lo, int z_hi) {
            auto& out = local_els[w];
            for (int iz = z_lo; iz < z_hi; ++iz) {
                const int iz1 = periodic ? ((iz + 1) % nz) : (iz + 1);
                for (int iy = 0; iy < my; ++iy) {
                    const int iy1 = periodic ? ((iy + 1) % ny) : (iy + 1);
                    for (int ix = 0; ix < mx; ++ix) {
                        const int ix1 = periodic ? ((ix + 1) % nx) : (ix + 1);

                        int c8[8] = {
                            ix  + nx * (iy  + ny * iz),  ix1 + nx * (iy  + ny * iz),
                            ix  + nx * (iy1 + ny * iz),  ix1 + nx * (iy1 + ny * iz),
                            ix  + nx * (iy  + ny * iz1), ix1 + nx * (iy  + ny * iz1),
                            ix  + nx * (iy1 + ny * iz1), ix1 + nx * (iy1 + ny * iz1)
                        };
                        double f16[16];
                        for (int m = 0; m < 8; ++m) {
                            f16[2 * m + 0] = static_cast<double>(s0.fields[20][c8[m]]) - cfg_.n_fr_fm3;
                            f16[2 * m + 1] = static_cast<double>(s1.fields[20][c8[m]]) - cfg_.n_fr_fm3;
                        }

                        cf_detail::CorneliusPatch4D patches[8];
                        const int n_patches = cf_detail::cornelius_find_surface_4d(f16, patches);
                        if (n_patches <= 0) continue;

                        for (int p_idx = 0; p_idx < n_patches; ++p_idx) {
                            const double* dsig_u = patches[p_idx].dsig_unit;
                            const double* xbar   = patches[p_idx].xbar;

                            double w16[16];
                            cf_detail::quadrilinear_weights(xbar, w16);
                            auto q_interp = [&](const std::vector<float>& a0, const std::vector<float>& a1) {
                                double val = 0.0;
                                for (int m = 0; m < 8; ++m) {
                                    val += w16[2 * m + 0] * a0[c8[m]] + w16[2 * m + 1] * a1[c8[m]];
                                }
                                return val;
                            };

                            CooperFryeElement el{};
                            el.step = step;
                            el.cell_id = c8[0];
                            el.sub_id = p_idx;
                            el.is_cap = false;
                            el.t_fm = t0 + xbar[0] * dt;
                            el.x_fm = gcfg_.xmin + (ix + 0.5 + xbar[1]) * dx;
                            el.y_fm = gcfg_.ymin + (iy + 0.5 + xbar[2]) * dy;
                            el.z_fm = gcfg_.zmin + (iz + 0.5 + xbar[3]) * dz;
                            if (periodic) {
                                el.x_fm = detail::wrap_periodic(el.x_fm, gcfg_.xmin, gcfg_.lx());
                                el.y_fm = detail::wrap_periodic(el.y_fm, gcfg_.ymin, gcfg_.ly());
                                el.z_fm = detail::wrap_periodic(el.z_fm, gcfg_.zmin, gcfg_.lz());
                            }
                            el.dSigma[0] = dsig_u[0] * s_t;
                            el.dSigma[1] = dsig_u[1] * s_x;
                            el.dSigma[2] = dsig_u[2] * s_y;
                            el.dSigma[3] = dsig_u[3] * s_z;

                            populate_element_fluid_state(
                                el, cfg_.n_fr_fm3,
                                q_interp(s0.fields[10], s1.fields[10]), q_interp(s0.fields[11], s1.fields[11]),
                                q_interp(s0.fields[12], s1.fields[12]), q_interp(s0.fields[13], s1.fields[13]),
                                q_interp(s0.fields[14], s1.fields[14]), q_interp(s0.fields[15], s1.fields[15]),
                                q_interp(s0.fields[16], s1.fields[16]), q_interp(s0.fields[17], s1.fields[17]),
                                q_interp(s0.fields[0],  s1.fields[0]),  q_interp(s0.fields[1],  s1.fields[1]),
                                q_interp(s0.fields[2],  s1.fields[2]),  q_interp(s0.fields[3],  s1.fields[3]),
                                q_interp(s0.fields[4],  s1.fields[4]),  q_interp(s0.fields[5],  s1.fields[5]),
                                q_interp(s0.fields[6],  s1.fields[6]),  q_interp(s0.fields[7],  s1.fields[7]),
                                q_interp(s0.fields[8],  s1.fields[8]),  q_interp(s0.fields[9],  s1.fields[9]),
                                q_interp(s0.pkin_eckart[0], s1.pkin_eckart[0]), q_interp(s0.pkin_eckart[1], s1.pkin_eckart[1]),
                                q_interp(s0.pkin_eckart[2], s1.pkin_eckart[2]), q_interp(s0.pkin_eckart[3], s1.pkin_eckart[3]),
                                q_interp(s0.pkin_eckart[4], s1.pkin_eckart[4]), q_interp(s0.pkin_eckart[5], s1.pkin_eckart[5]),
                                (!s0.fields[18].empty() && !s1.fields[18].empty()) ? q_interp(s0.fields[18], s1.fields[18]) : 0.0,
                                q_interp(s0.fields[20], s1.fields[20]));
                            if (!s0.qpi_j[0].empty() && !s1.qpi_j[0].empty()) {
                                el.dN_qpi_hydro = q_interp(s0.qpi_j[0], s1.qpi_j[0]) * el.dSigma[0] +
                                                  q_interp(s0.qpi_j[1], s1.qpi_j[1]) * el.dSigma[1] +
                                                  q_interp(s0.qpi_j[2], s1.qpi_j[2]) * el.dSigma[2] +
                                                  q_interp(s0.qpi_j[3], s1.qpi_j[3]) * el.dSigma[3];
                                el.dQ_qpi_hydro = q_interp(s0.qpi_jq[0], s1.qpi_jq[0]) * el.dSigma[0] +
                                                  q_interp(s0.qpi_jq[1], s1.qpi_jq[1]) * el.dSigma[1] +
                                                  q_interp(s0.qpi_jq[2], s1.qpi_jq[2]) * el.dSigma[2] +
                                                  q_interp(s0.qpi_jq[3], s1.qpi_jq[3]) * el.dSigma[3];
                            }

                            out.push_back(el);
                        }
                    }
                }
            }
        };

        if (n_workers > 1) {
            std::vector<std::thread> pool;
            pool.reserve(n_workers);
            for (int w = 0; w < n_workers; ++w)
                pool.emplace_back(scan_z, w, (w * mz) / n_workers, ((w + 1) * mz) / n_workers);
            for (auto& th : pool) th.join();
        } else {
            scan_z(0, 0, mz);
        }
        for (auto& v : local_els) elements_.insert(elements_.end(), v.begin(), v.end());

        // Topological 4D Gauss-theorem closure on open expanding boxes: capture dense matter (e.g. bound
        // spectator droplets at n_B >= n_fr) exiting across the 6 spatial boundary walls of the HCGF box.
        if (!periodic) {
            auto emit_wall_cell = [&](int ix, int iy, int iz, int axis, double sgn_out, int face_id) {
                const int c = ix + nx * (iy + ny * iz);
                const double n0 = static_cast<double>(s0.fields[20][c]);
                const double n1 = static_cast<double>(s1.fields[20][c]);
                const double nfr = cfg_.n_fr_fm3;
                if (n0 < nfr && n1 < nfr) return;

                double f_dense = 1.0, w0 = 0.5, w1 = 0.5, tau_bar = 0.5;
                if (n0 >= nfr && n1 < nfr) {
                    f_dense = (n0 - nfr) / std::max(1.0e-12, n0 - n1);
                    tau_bar = 0.5 * f_dense;
                    w1 = tau_bar; w0 = 1.0 - w1;
                } else if (n1 >= nfr && n0 < nfr) {
                    f_dense = (n1 - nfr) / std::max(1.0e-12, n1 - n0);
                    tau_bar = 1.0 - 0.5 * f_dense;
                    w1 = tau_bar; w0 = 1.0 - w1;
                }
                if (f_dense <= 1.0e-7) return;

                const double wx = (axis == 1) ? 1.0 : ((ix == 0 || ix == nx - 1) ? 0.5 : 1.0);
                const double wy = (axis == 2) ? 1.0 : ((iy == 0 || iy == ny - 1) ? 0.5 : 1.0);
                const double wz = (axis == 3) ? 1.0 : ((iz == 0 || iz == nz - 1) ? 0.5 : 1.0);
                const double s_base = (axis == 1) ? s_x : ((axis == 2) ? s_y : s_z);
                const double dsig_val = sgn_out * f_dense * (wx * wy * wz) * s_base;
                auto m_interp = [&](const std::vector<float>& a0, const std::vector<float>& a1) {
                    return w0 * static_cast<double>(a0[c]) + w1 * static_cast<double>(a1[c]);
                };

                CooperFryeElement el{};
                el.step = step;
                el.cell_id = c;
                el.sub_id = face_id;
                el.is_cap = false;
                el.is_box_wall = true;
                el.t_fm = t0 + tau_bar * dt;
                el.x_fm = gcfg_.xmin + (ix + 0.5) * dx;
                el.y_fm = gcfg_.ymin + (iy + 0.5) * dy;
                el.z_fm = gcfg_.zmin + (iz + 0.5) * dz;
                el.dSigma[axis] = dsig_val;

                const double nb_mid = m_interp(s0.fields[20], s1.fields[20]);
                populate_element_fluid_state(
                    el, std::max(nfr, nb_mid),
                    m_interp(s0.fields[10], s1.fields[10]), m_interp(s0.fields[11], s1.fields[11]),
                    m_interp(s0.fields[12], s1.fields[12]), m_interp(s0.fields[13], s1.fields[13]),
                    m_interp(s0.fields[14], s1.fields[14]), m_interp(s0.fields[15], s1.fields[15]),
                    m_interp(s0.fields[16], s1.fields[16]), m_interp(s0.fields[17], s1.fields[17]),
                    m_interp(s0.fields[0],  s1.fields[0]),  m_interp(s0.fields[1],  s1.fields[1]),
                    m_interp(s0.fields[2],  s1.fields[2]),  m_interp(s0.fields[3],  s1.fields[3]),
                    m_interp(s0.fields[4],  s1.fields[4]),  m_interp(s0.fields[5],  s1.fields[5]),
                    m_interp(s0.fields[6],  s1.fields[6]),  m_interp(s0.fields[7],  s1.fields[7]),
                    m_interp(s0.fields[8],  s1.fields[8]),  m_interp(s0.fields[9],  s1.fields[9]),
                    m_interp(s0.pkin_eckart[0], s1.pkin_eckart[0]), m_interp(s0.pkin_eckart[1], s1.pkin_eckart[1]),
                    m_interp(s0.pkin_eckart[2], s1.pkin_eckart[2]), m_interp(s0.pkin_eckart[3], s1.pkin_eckart[3]),
                    m_interp(s0.pkin_eckart[4], s1.pkin_eckart[4]), m_interp(s0.pkin_eckart[5], s1.pkin_eckart[5]),
                    (!s0.fields[18].empty() && !s1.fields[18].empty()) ? m_interp(s0.fields[18], s1.fields[18]) : 0.0,
                    nb_mid);
                if (!s0.qpi_j[0].empty() && !s1.qpi_j[0].empty()) {
                    el.dN_qpi_hydro = m_interp(s0.qpi_j[axis],  s1.qpi_j[axis])  * dsig_val;
                    el.dQ_qpi_hydro = m_interp(s0.qpi_jq[axis], s1.qpi_jq[axis]) * dsig_val;
                }
                if (el.dB_hydro > 1.0e-12 && el.dSigma0_star > 1.0e-12) elements_.push_back(el);
            };
            for (int iz = 0; iz < nz; ++iz)
                for (int iy = 0; iy < ny; ++iy) {
                    emit_wall_cell(0,      iy, iz, 1, -1.0, 0);
                    emit_wall_cell(nx - 1, iy, iz, 1, +1.0, 1);
                }
            for (int iz = 0; iz < nz; ++iz)
                for (int ix = 0; ix < nx; ++ix) {
                    emit_wall_cell(ix, 0,      iz, 2, -1.0, 2);
                    emit_wall_cell(ix, ny - 1, iz, 2, +1.0, 3);
                }
            for (int iy = 0; iy < ny; ++iy)
                for (int ix = 0; ix < nx; ++ix) {
                    emit_wall_cell(ix, iy, 0,      3, -1.0, 4);
                    emit_wall_cell(ix, iy, nz - 1, 3, +1.0, 5);
                }
        }
    }

    FreezeoutConfig cfg_{};
    GridConfig gcfg_{};
    bool has_prev_ = false;
    bool emitted_quasi_pions_ = false;
    double prev_t_fm_ = 0.0;
    HcgfGridSnapshot prev_snap_;
    std::vector<CooperFryeElement> elements_;
    double mean_T_mev_ = 0.0;
    double neg_flux_baryon_frac_ = 0.0;
    long long clusters_sampled_ = 0, baryons_sampled_ = 0;

    // Cached 58-species quantum HRG EoS solution & global conservation fugacities across anisotropy toggles
    bool eos_cache_valid_ = false;
    bool cached_signed_cf_ = true;
    bool cached_emit_qpi_ = false;
    double cached_yp_surf_ = -1.0;
    double cached_t_wsum_ = 0.0;
    double cached_lam_hi_ = 1.0, cached_lam_lo_ = 1.0;
    double cached_lam_pim_ = 1.0, cached_lam_pi0_ = 1.0, cached_lam_pip_ = 1.0;
    std::vector<std::array<double, NUM_SPECIES>> cached_el_neq_;
    std::vector<double> cached_el_venv_;
};

}  // namespace transport
