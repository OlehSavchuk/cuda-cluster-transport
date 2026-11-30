#pragma once

#include <algorithm>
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
    double t_fm = 0.0, x_fm = 0.0, y_fm = 0.0, z_fm = 0.0;
    double dSigma[4] = {};           // Covariant 3-surface normal (dSigma_0, dSigma_x, dSigma_y, dSigma_z) [fm^3]
    double vx_e = 0.0, vy_e = 0.0, vz_e = 0.0, u0 = 1.0;
    double dSigma0_star = 0.0;       // u^mu dSigma_mu [fm^3] (comoving outflow volume)
    double dSigma_vec_star[3] = {};  // Rest-frame spatial normal [fm^3]
    double nB_fm3 = 0.0, Yp = 0.40, e_th_gev = 0.0;
    double Pkin_star[6] = {};
    double T_gev = 0.0, muB_gev = 0.0, muQ_gev = 0.0;
};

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

inline double solve_cf_fugacities(double T_gev, double nB_fm3, double Yp, bool inc_exc, int max_A,
                                  double n_out[NUM_SPECIES], double& out_up, double& out_un, bool quantum_stats) {
    const double np_tgt = std::max(1.0e-9, Yp * nB_fm3);
    const double nn_tgt = std::max(1.0e-9, (1.0 - Yp) * nB_fm3);
    const fo_detail::ThermalBaseLut& lut = fo_detail::get_thermal_base_lut();

    double phi0[NUM_SPECIES] = {}, kmean[NUM_SPECIES] = {}, bshift[NUM_SPECIES] = {};
    int active_ids[NUM_SPECIES], n_act_sp = 0;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        const SpeciesInfo sp = get_species_info(id);
        if (is_pion(id) || is_delta(id) || sp.baryon_num <= 0 || sp.baryon_num > max_A) continue;
        if (sp.is_excited && !inc_exc) continue;
        lut.eval(id, T_gev, phi0[id], kmean[id], bshift[id]);
        if (phi0[id] > 0.0) active_ids[n_act_sp++] = id;
    }

    double up = std::log(np_tgt / std::max(phi0[PROTON], 1.0e-30));
    double un = std::log(nn_tgt / std::max(phi0[NEUTRON], 1.0e-30));
    const int n_qterms = quantum_stats ? 6 : 1;
    static constexpr double INV_Q15[7] = {0.0, 1.0, 0.35355339059327379, 0.19245008972987526, 0.125, 0.089442719099991588, 0.068041381743977170};
    static constexpr double INV_Q05[7] = {0.0, 1.0, 0.70710678118654752, 0.57735026918962576, 0.5, 0.44721359549995794, 0.40824829046386302};
    static constexpr double INV_Q25[7] = {0.0, 1.0, 0.17677669529663689, 0.064150029909958421, 0.03125, 0.017888543819998318, 0.011340230290662862};
    const double inv_T = 1.0 / T_gev;

    if (quantum_stats) {
        for (int k = 0; k < n_act_sp; ++k) {
            const int id = active_ids[k];
            const SpeciesInfo sp = get_species_info(id);
            if (sp.baryon_num < 2 || (sp.baryon_num % 2 != 0)) continue;
            const double Z = sp.charge, N = sp.baryon_num - sp.charge;
            const double excess = (Z * up + N * un - bshift[id] * inv_T) - (-0.08);
            if (excess > 0.0) {
                const double shift = excess / sp.baryon_num;
                up -= shift;
                un -= shift;
            }
        }
    }

    auto eval_species = [&](int id, double u_p, double u_n, double& na, double& dna_deta, double& e_tot_a) {
        const SpeciesInfo sp = get_species_info(id);
        const double Z = sp.charge, N = sp.baryon_num - sp.charge;
        const bool is_boson = (sp.baryon_num % 2 == 0);
        const double eta_raw = Z * u_p + N * u_n - bshift[id] * inv_T;
        if (quantum_stats && !is_boson && (id == PROTON || id == NEUTRON || eta_raw > -0.25)) {
            double e_kin = 0.0;
            fo_detail::nucleon_fermi_dirac_moments(sp.pole_mass_gev, sp.degeneracy, T_gev, eta_raw, na, dna_deta, e_kin);
            e_tot_a = na * bshift[id] + e_kin;
            return;
        }
        const double eta = std::clamp(eta_raw, -200.0, is_boson ? -1.0e-6 : 60.0);
        const double z1 = std::exp(eta);
        if (n_qterms == 1 || z1 < 1.0e-5) {
            na = dna_deta = phi0[id] * z1;
            e_tot_a = na * (bshift[id] + kmean[id]);
            return;
        }
        double s_n = 0.0, s_dn = 0.0, s_k = 0.0, zq = z1;
        for (int q = 1; q <= n_qterms; ++q) {
            const double ez = ((!is_boson && (q % 2 == 0)) ? -1.0 : 1.0) * zq;
            s_n += ez * INV_Q15[q]; s_dn += ez * INV_Q05[q]; s_k += ez * INV_Q25[q];
            zq *= z1;
        }
        double n0_bec = 0.0, dn0_bec = 0.0;
        if (quantum_stats && is_boson && eta > -1.0) {
            const double denom = std::expm1(-eta);
            n0_bec = (sp.degeneracy * 2.0e-5) / denom;
            dn0_bec = n0_bec * std::exp(-eta) / denom;
        }
        na = std::max(0.0, phi0[id] * s_n + n0_bec);
        dna_deta = std::max(0.0, phi0[id] * s_dn + dn0_bec);
        e_tot_a = na * bshift[id] + phi0[id] * kmean[id] * s_k;
    };

    for (int it = 0; it < 40; ++it) {
        double fp = -np_tgt, fn = -nn_tgt, jpp = 1.0e-30, jpn = 0.0, jnn = 1.0e-30;
        for (int k = 0; k < n_act_sp; ++k) {
            const int id = active_ids[k];
            const SpeciesInfo sp = get_species_info(id);
            const double Z = sp.charge, N = sp.baryon_num - sp.charge;
            double na = 0.0, dnd = 0.0, ea = 0.0;
            eval_species(id, up, un, na, dnd, ea);
            fp += Z * na; fn += N * na;
            jpp += Z * Z * dnd; jpn += Z * N * dnd; jnn += N * N * dnd;
        }
        if (std::fabs(fp) + std::fabs(fn) < 1.0e-11 * nB_fm3) break;
        const double det = jpp * jnn - jpn * jpn;
        if (det <= 1.0e-60) break;
        double dup = std::clamp(( jnn * fp - jpn * fn) / det, -2.5, 2.5);
        double dun = std::clamp((-jpn * fp + jpp * fn) / det, -2.5, 2.5);
        if (quantum_stats) {
            double alpha = 1.0;
            for (int k = 0; k < n_act_sp; ++k) {
                const int id = active_ids[k];
                const SpeciesInfo sp = get_species_info(id);
                if (sp.baryon_num < 2 || (sp.baryon_num % 2 != 0)) continue;
                const double Z = sp.charge, N = sp.baryon_num - sp.charge;
                const double eta_cur = Z * up + N * un - bshift[id] * inv_T;
                const double d_eta = -(Z * dup + N * dun);
                if (d_eta > 0.0 && eta_cur + alpha * d_eta >= -2.0e-6) {
                    alpha = std::min(alpha, 0.85 * std::max(0.0, (-2.0e-6 - eta_cur) / d_eta));
                }
            }
            dup *= alpha;
            dun *= alpha;
        }
        up -= dup;
        un -= dun;
    }
    out_up = up; out_un = un;
    for (int id = 0; id < NUM_SPECIES; ++id) n_out[id] = 0.0;
    double e_sum = 0.0;
    for (int k = 0; k < n_act_sp; ++k) {
        double dnd = 0.0, ea = 0.0;
        eval_species(active_ids[k], up, un, n_out[active_ids[k]], dnd, ea);
        e_sum += ea;
    }
    return e_sum / std::max(nB_fm3, 1.0e-12);
}

inline void invert_cf_cluster_eos(double nB_fm3, double Yp, double e_th_gev, bool inc_exc, int max_A,
                                  double& T_gev, double& muB_gev, double& muQ_gev,
                                  double n_eq[NUM_SPECIES], bool quantum_stats) {
    double T_lo = 0.0015, T_hi = 0.165, up = 0.0, un = 0.0;
    double f_lo = solve_cf_fugacities(T_lo, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats) - e_th_gev;
    if (f_lo >= 0.0) {
        T_gev = T_lo;
    } else {
        double up_hi = up, un_hi = un;
        double f_hi = solve_cf_fugacities(T_hi, nB_fm3, Yp, inc_exc, max_A, n_eq, up_hi, un_hi, quantum_stats) - e_th_gev;
        if (f_hi <= 0.0) {
            T_gev = T_hi; up = up_hi; un = un_hi;
        } else {
            double T_cur = std::clamp(0.67 * std::max(0.003, e_th_gev + 0.012), T_lo + 1.0e-4, T_hi - 1.0e-4);
            int prev_side = 0;
            for (int b = 0; b < 24 && (T_hi - T_lo >= 5.0e-7); ++b) {
                const double f_cur = solve_cf_fugacities(T_cur, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats) - e_th_gev;
                if (std::fabs(f_cur) < 5.0e-8) { T_lo = T_hi = T_cur; break; }
                if (f_cur < 0.0) { T_lo = T_cur; f_lo = f_cur; if (prev_side == -1) f_hi *= 0.5; prev_side = -1; }
                else             { T_hi = T_cur; f_hi = f_cur; if (prev_side == +1) f_lo *= 0.5; prev_side = +1; }
                if (b % 4 == 3) T_cur = 0.5 * (T_lo + T_hi);
                else {
                    const double pad = 0.05 * (T_hi - T_lo), denom = f_hi - f_lo;
                    const double T_sec = (std::fabs(denom) > 1.0e-18) ? (T_lo - f_lo * (T_hi - T_lo) / denom) : (0.5 * (T_lo + T_hi));
                    T_cur = (T_sec > T_lo + pad && T_sec < T_hi - pad) ? T_sec : (0.5 * (T_lo + T_hi));
                }
            }
            T_gev = 0.5 * (T_lo + T_hi);
            solve_cf_fugacities(T_gev, nB_fm3, Yp, inc_exc, max_A, n_eq, up, un, quantum_stats);
        }
    }
    muB_gev = phys::MASS_NEUTRON + T_gev * un;
    muQ_gev = (phys::MASS_PROTON + T_gev * up) - muB_gev;
}

}  // namespace cf_detail

class CooperFryeHypersurface {
public:
    CooperFryeHypersurface(const FreezeoutConfig& cfg, const GridConfig& gcfg)
        : cfg_(cfg), gcfg_(gcfg) {}

    void reset() {
        has_prev_ = false;
        prev_t_fm_ = 0.0;
        elements_.clear();
    }

    // Record 3D coarse-grained HCGF snapshot and extract 3+1D n_B(t,x) == n_fr elements over [prev_t, t_fm]
    void push_slice(int step, double t_fm, const HcgfGridSnapshot& snap, bool allow_extract = true) {
        if (snap.fields[20].empty()) return;
        if (has_prev_ && allow_extract && t_fm > prev_t_fm_ + 1.0e-9) {
            extract_slab_elements(step, prev_t_fm_, t_fm, prev_snap_, snap);
        }
        prev_snap_ = snap;
        prev_t_fm_ = t_fm;
        has_prev_ = true;
    }

    // Close any remaining dense matter n_B(t_max, x) >= n_fr at the final time step with spacelike dSigma = (dV, 0, 0, 0)
    void finalize_cap(int step, double t_fm, const HcgfGridSnapshot& snap) {
        if (snap.fields[20].empty()) return;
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
                        snap.pkin_eckart[3][c], snap.pkin_eckart[4][c], snap.pkin_eckart[5][c]);
                    if (el.dSigma0_star > 0.0) elements_.push_back(el);
                }
            }
        }
    }

    // Invert interacting cluster-gas EoS and sample hadrons + A<=6 clusters via exact Poisson-thinning Cooper-Frye
    std::vector<HostParticle> sample_particles(int n_events, std::uint64_t seed) {
        if (elements_.empty() || cfg_.mode == ClusterMode::None) return {};
        const int m_over = std::max(1, cfg_.oversample_factor);
        const double event_scale = static_cast<double>(std::max(1, n_events)) * static_cast<double>(m_over);

        const std::size_t n_el = elements_.size();
        const unsigned int hw_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const std::size_t n_workers = (n_el >= 64 && hw_threads > 1) ? std::min<std::size_t>(hw_threads, n_el / 16) : 1;

        std::vector<std::vector<HostParticle>> worker_out(n_workers);
        std::vector<long long> worker_cl(n_workers, 0), worker_b(n_workers, 0);
        std::vector<double> worker_t_wsum(n_workers, 0.0);

        auto run_range = [&](std::size_t w, std::size_t e0, std::size_t e1) {
            auto& out = worker_out[w];
            for (std::size_t idx = e0; idx < e1; ++idx) {
                CooperFryeElement& el = elements_[idx];
                const double ds_vec_norm = std::sqrt(
                    el.dSigma_vec_star[0] * el.dSigma_vec_star[0] +
                    el.dSigma_vec_star[1] * el.dSigma_vec_star[1] +
                    el.dSigma_vec_star[2] * el.dSigma_vec_star[2]);
                const double v_env = el.dSigma0_star + ds_vec_norm;
                if (v_env <= 1.0e-14) continue;

                const double nB_eos = el.is_cap ? std::clamp(el.nB_fm3, 0.005, 0.25) : cfg_.n_fr_fm3;
                double n_eq[NUM_SPECIES] = {};
                cf_detail::invert_cf_cluster_eos(nB_eos, el.Yp, el.e_th_gev, cfg_.include_excited_clusters,
                                                 cfg_.max_cluster_A, el.T_gev, el.muB_gev, el.muQ_gev,
                                                 n_eq, cfg_.quantum_statistics);
                double nB_hrg = 0.0;
                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num >= 1 && sp.baryon_num <= cfg_.max_cluster_A && !is_delta(id) &&
                        (!sp.is_excited || cfg_.include_excited_clusters)) {
                        nB_hrg += sp.baryon_num * n_eq[id];
                    }
                }
                if (nB_hrg > 1.0e-14) {
                    const double renorm = nB_eos / nB_hrg;
                    for (int id = 0; id < NUM_SPECIES; ++id) n_eq[id] *= renorm;
                }

                double Lambda[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                double alphas[3] = {1.0, 1.0, 1.0};
                if (cfg_.local_anisotropy) hcgf_detail::compute_pratt_torrieri_lambda(el.Pkin_star, Lambda, alphas);

                if (el.dSigma0_star > 0.0) worker_t_wsum[w] += (el.T_gev * 1.0e3) * (nB_eos * el.dSigma0_star);
                PhiloxRng rng(seed ^ 0xC009E2F2ULL, static_cast<std::uint64_t>(el.step),
                              (static_cast<std::uint64_t>(el.cell_id) << 4) +
                              static_cast<std::uint64_t>(el.sub_id) + (el.is_cap ? 0x40000000ULL : 0ULL));

                for (int id = 0; id < NUM_SPECIES; ++id) {
                    const SpeciesInfo sp = get_species_info(id);
                    if (sp.baryon_num < 1 || sp.baryon_num > cfg_.max_cluster_A || is_delta(id) || n_eq[id] <= 0.0) continue;
                    if (sp.is_excited && !cfg_.include_excited_clusters) continue;

                    const int n_cand = fo_detail::sample_poisson(event_scale * v_env * n_eq[id], rng);
                    for (int k = 0; k < n_cand; ++k) {
                        const double mk = sp.is_excited ? sample_thermal_breit_wigner_mass(id, el.T_gev, rng) : sp.pole_mass_gev;
                        const FourVector q = sample_maxwell_juttner(mk, el.T_gev, rng);
                        const double pxs = Lambda[0] * q.x + Lambda[1] * q.y + Lambda[2] * q.z;
                        const double pys = Lambda[3] * q.x + Lambda[4] * q.y + Lambda[5] * q.z;
                        const double pzs = Lambda[6] * q.x + Lambda[7] * q.y + Lambda[8] * q.z;
                        const double es = std::sqrt(mk * mk + pxs * pxs + pys * pys + pzs * pzs);

                        // Exact Cooper-Frye flux weight: (p^mu dSigma_mu) / (E* V_env) in [0, 1]
                        const double flux_num = el.dSigma0_star +
                            (pxs * el.dSigma_vec_star[0] + pys * el.dSigma_vec_star[1] + pzs * el.dSigma_vec_star[2]) / es;
                        if (flux_num <= 0.0 || rng.uniform() * v_env > flux_num) continue;

                        const FourVector plab = lorentz_boost_from_cm(mk, es, pxs, pys, pzs, el.vx_e, el.vy_e, el.vz_e, el.u0);
                        HostParticle hp{};
                        hp.t = el.t_fm;
                        hp.x = el.x_fm; hp.y = el.y_fm; hp.z = el.z_fm;
                        hp.E = plab.t; hp.px = plab.x; hp.py = plab.y; hp.pz = plab.z;
                        hp.mass = mk;
                        hp.species = id;
                        hp.collided = 5;
                        hp.freezeout_tag = m_over;
                        out.push_back(hp);
                        worker_b[w] += sp.baryon_num;
                        if (sp.baryon_num >= 2) ++worker_cl[w];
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
        long long tot_cl_raw = 0, tot_b_raw = 0;
        double t_wsum = 0.0;
        for (std::size_t w = 0; w < n_workers; ++w) {
            tot_p += worker_out[w].size();
            tot_cl_raw += worker_cl[w];
            tot_b_raw += worker_b[w];
            t_wsum += worker_t_wsum[w];
        }
        double pos_b_flux = 0.0;
        for (const auto& e : elements_) {
            if (e.dSigma0_star > 0.0 && (e.dSigma0_star + std::sqrt(
                    e.dSigma_vec_star[0] * e.dSigma_vec_star[0] +
                    e.dSigma_vec_star[1] * e.dSigma_vec_star[1] +
                    e.dSigma_vec_star[2] * e.dSigma_vec_star[2])) > 1.0e-14) {
                pos_b_flux += (e.is_cap ? std::clamp(e.nB_fm3, 0.005, 0.25) : cfg_.n_fr_fm3) * e.dSigma0_star;
            }
        }
        mean_T_mev_ = (pos_b_flux > 1.0e-12) ? (t_wsum / pos_b_flux) : 0.0;
        clusters_sampled_ = static_cast<long long>(std::llround(static_cast<double>(tot_cl_raw) / m_over));
        baryons_sampled_  = static_cast<long long>(std::llround(static_cast<double>(tot_b_raw)  / m_over));

        std::vector<HostParticle> result;
        result.reserve(tot_p);
        for (auto& v : worker_out) result.insert(result.end(), v.begin(), v.end());
        return result;
    }

    void write_elements_csv() const {
        if (cfg_.cells_csv_path.empty()) return;
        std::ofstream f(cfg_.cells_csv_path);
        f << "step,cell_id,is_cap,t_fm,x_fm,y_fm,z_fm,dSigma0,dSigmax,dSigmay,dSigmaz,"
             "dSigma0_star,nB_fm3,Yp,e_th_mev,T_mev,muB_mev,muQ_mev,vx_e,vy_e,vz_e\n";
        for (const auto& el : elements_) {
            f << el.step << "," << el.cell_id << "," << (el.is_cap ? 1 : 0) << ","
              << el.t_fm << "," << el.x_fm << "," << el.y_fm << "," << el.z_fm << ","
              << el.dSigma[0] << "," << el.dSigma[1] << "," << el.dSigma[2] << "," << el.dSigma[3] << ","
              << el.dSigma0_star << "," << el.nB_fm3 << "," << el.Yp << ","
              << el.e_th_gev * 1.0e3 << "," << el.T_gev * 1.0e3 << ","
              << el.muB_gev * 1.0e3 << "," << el.muQ_gev * 1.0e3 << ","
              << el.vx_e << "," << el.vy_e << "," << el.vz_e << "\n";
        }
    }

    const std::vector<CooperFryeElement>& elements() const { return elements_; }
    int num_elements() const { return static_cast<int>(elements_.size()); }
    double total_comoving_volume_fm3() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.dSigma0_star;
        return s;
    }
    double total_baryon_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += (e.is_cap ? e.nB_fm3 : cfg_.n_fr_fm3) * e.dSigma0_star;
        return s;
    }
    double total_charge_flux() const {
        double s = 0.0;
        for (const auto& e : elements_) s += e.Yp * (e.is_cap ? e.nB_fm3 : cfg_.n_fr_fm3) * e.dSigma0_star;
        return s;
    }
    double mean_T_mev() const { return mean_T_mev_; }
    long long clusters_sampled() const { return clusters_sampled_; }
    long long baryons_sampled() const { return baryons_sampled_; }

private:
    void populate_element_fluid_state(CooperFryeElement& el, double nb_hint,
                                      double jb0, double jbx, double jby, double jbz,
                                      double jq0, double jqx, double jqy, double jqz,
                                      double t00, double t0x, double t0y, double t0z,
                                      double txx, double txy, double txz, double tyy, double tyz, double tzz,
                                      double pk0, double pk1, double pk2, double pk3, double pk4, double pk5) {
        double nb_e = 0.0, eps_e = 0.0, P_e = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
        hcgf_detail::eval_eckart_frame(jb0, jbx, jby, jbz, t00, t0x, t0y, t0z, txx, txy, txz, tyy, tyz, tzz,
                                       nb_e, eps_e, P_e, vx, vy, vz);
        el.vx_e = vx; el.vy_e = vy; el.vz_e = vz;
        cf_detail::boost_covariant_dsigma_to_lrf(el.dSigma, vx, vy, vz, el.u0, el.dSigma0_star, el.dSigma_vec_star);

        const double nb_eff = std::max(1.0e-6, (nb_e > 1.0e-6) ? nb_e : nb_hint);
        el.nB_fm3 = nb_eff;
        const double nq_lrf = el.u0 * (jq0 - (vx * jqx + vy * jqy + vz * jqz));
        el.Yp = std::clamp(nq_lrf / nb_eff, 0.01, 0.99);

        const double m_rest = el.Yp * phys::MASS_PROTON + (1.0 - el.Yp) * phys::MASS_NEUTRON;
        el.e_th_gev = std::clamp((eps_e / nb_eff) - m_rest, -0.0065, 0.350);
        el.Pkin_star[0] = pk0; el.Pkin_star[1] = pk1; el.Pkin_star[2] = pk2;
        el.Pkin_star[3] = pk3; el.Pkin_star[4] = pk4; el.Pkin_star[5] = pk5;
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
                                q_interp(s0.pkin_eckart[4], s1.pkin_eckart[4]), q_interp(s0.pkin_eckart[5], s1.pkin_eckart[5]));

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
    }

    FreezeoutConfig cfg_{};
    GridConfig gcfg_{};
    bool has_prev_ = false;
    double prev_t_fm_ = 0.0;
    HcgfGridSnapshot prev_snap_;
    std::vector<CooperFryeElement> elements_;
    double mean_T_mev_ = 0.0;
    long long clusters_sampled_ = 0, baryons_sampled_ = 0;
};

}  // namespace transport
