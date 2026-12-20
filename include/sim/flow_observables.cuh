#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "backend/philox_rng.cuh"
#include "physics/constants.cuh"
#include "physics/kinematics.cuh"
#include "physics/resonances.cuh"
#include "physics/species.cuh"
#include "sim/particles.cuh"

namespace transport {

inline std::vector<HostParticle> decay_all_unstable_for_detection(
    const std::vector<HostParticle>& in_particles, std::uint64_t seed) {
    std::vector<HostParticle> cur = in_particles;
    for (int pass = 0; pass < 6; ++pass) {
        bool any_excited = false;
        std::vector<HostParticle> next;
        next.reserve(cur.size() + 2048);
        for (std::size_t i = 0; i < cur.size(); ++i) {
            const HostParticle& hp = cur[i];
            const SpeciesInfo sp = get_species_info(hp.species);
            if (!sp.is_excited) { next.push_back(hp); continue; }
            any_excited = true;

            PhiloxRng rng(seed ^ 0xFACE1234ULL, 999ULL + pass, static_cast<std::uint64_t>(i));
            const ResonanceDecaySpec dspec = get_decay_spec(hp.species);
            double br_w[3] = {}, br_sum = 0.0;
            for (int b = 0; b < dspec.n_branches; ++b) {
                br_w[b] = branch_partial_width_gev(hp.species, b, hp.mass);
                br_sum += br_w[b];
            }
            int chosen = 0;
            if (br_sum > 0.0) {
                const double tgt = rng.uniform() * br_sum;
                double acc = 0.0;
                for (int b = 0; b < dspec.n_branches; ++b) {
                    acc += br_w[b];
                    if (tgt <= acc) { chosen = b; break; }
                }
            } else {
                for (int b = 0; b < dspec.n_branches; ++b) {
                    if (dspec.branches[b].br_pole > dspec.branches[chosen].br_pole) chosen = b;
                }
            }
            const int d1 = dspec.branches[chosen].d1, d2 = dspec.branches[chosen].d2;
            const double ma = get_species_info(d1).pole_mass_gev;
            const double mb = get_species_info(d2).pole_mass_gev;

            const double cth = 1.0 - 2.0 * rng.uniform();
            const double phi = phys::TWO_PI * rng.uniform();
            const double m_eff = (hp.mass > ma + mb + 1.0e-6) ? hp.mass : (ma + mb + 1.0e-4);
            const double E_eff = std::sqrt(m_eff * m_eff + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
            FourVector pa{}, pb{};
            decay_isotropic_1to2(FourVector{E_eff, hp.px, hp.py, hp.pz}, m_eff, ma, mb, cth, phi, pa, pb);

            HostParticle ha = hp, hb = hp;
            ha.species = d1; ha.mass = ma; ha.E = pa.t; ha.px = pa.x; ha.py = pa.y; ha.pz = pa.z;
            hb.species = d2; hb.mass = mb; hb.E = pb.t; hb.px = pb.x; hb.py = pb.y; hb.pz = pb.z;
            next.push_back(ha);
            next.push_back(hb);
        }
        cur.swap(next);
        if (!any_excited) break;
    }
    return cur;
}

// Deterministic resonance cascade integration over 6 octahedral antipodal CM directions (exact B, Q, P^mu conservation, zero RNG)
inline void decay_single_particle_into(const HostParticle& root,
                                       bool deterministic_decay,
                                       std::uint64_t seed,
                                       std::size_t root_idx,
                                       std::vector<HostParticle>& cur,
                                       std::vector<HostParticle>& next) {
    static constexpr double OCT_CTH[6] = {1.0, -1.0, 0.0, 0.0, 0.0, 0.0};
    static constexpr double OCT_PHI[6] = {0.0,  0.0, 0.0, phys::PI, 0.5 * phys::PI, 1.5 * phys::PI};
    cur.clear();
    cur.push_back(root);
    for (int pass = 0; pass < 6; ++pass) {
        bool any_excited = false;
        next.clear();
        for (std::size_t i = 0; i < cur.size(); ++i) {
            const HostParticle& hp = cur[i];
            const SpeciesInfo sp = get_species_info(hp.species);
            if (!sp.is_excited) { next.push_back(hp); continue; }
            any_excited = true;
            const double w_parent = host_particle_weight(hp);
            if (std::fabs(w_parent) <= 1.0e-9) continue;

            const ResonanceDecaySpec dspec = get_decay_spec(hp.species);
            double br_w[3] = {}, br_sum = 0.0;
            for (int b = 0; b < dspec.n_branches; ++b) {
                br_w[b] = branch_partial_width_gev(hp.species, b, hp.mass);
                br_sum += br_w[b];
            }
            if (!deterministic_decay) {
                PhiloxRng rng(seed ^ 0xFACE1234ULL, 999ULL + pass,
                              static_cast<std::uint64_t>((pass == 0) ? root_idx : (root_idx * 31ULL + i)));
                int chosen = 0;
                if (br_sum > 0.0) {
                    const double tgt = rng.uniform() * br_sum;
                    double acc = 0.0;
                    for (int b = 0; b < dspec.n_branches; ++b) {
                        acc += br_w[b];
                        if (tgt <= acc) { chosen = b; break; }
                    }
                } else {
                    for (int b = 0; b < dspec.n_branches; ++b) {
                        if (dspec.branches[b].br_pole > dspec.branches[chosen].br_pole) chosen = b;
                    }
                }
                const int d1 = dspec.branches[chosen].d1, d2 = dspec.branches[chosen].d2;
                const double ma = get_species_info(d1).pole_mass_gev;
                const double mb = get_species_info(d2).pole_mass_gev;
                const double cth = 1.0 - 2.0 * rng.uniform();
                const double phi = phys::TWO_PI * rng.uniform();
                const double m_eff = (hp.mass > ma + mb + 1.0e-6) ? hp.mass : (ma + mb + 1.0e-4);
                const double E_eff = std::sqrt(m_eff * m_eff + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
                FourVector pa{}, pb{};
                decay_isotropic_1to2(FourVector{E_eff, hp.px, hp.py, hp.pz}, m_eff, ma, mb, cth, phi, pa, pb);
                HostParticle ha = hp, hb = hp;
                ha.species = d1; ha.mass = ma; ha.E = pa.t; ha.px = pa.x; ha.py = pa.y; ha.pz = pa.z;
                hb.species = d2; hb.mass = mb; hb.E = pb.t; hb.px = pb.x; hb.py = pb.y; hb.pz = pb.z;
                next.push_back(ha);
                next.push_back(hb);
                continue;
            }

            if (br_sum <= 0.0) {
                for (int b = 0; b < dspec.n_branches; ++b) { br_w[b] = dspec.branches[b].br_pole; br_sum += br_w[b]; }
            }
            const bool full_oct = (pass == 0 && std::fabs(w_parent) >= 0.05);
            const int d_start = full_oct ? 0 : (2 * static_cast<int>((root_idx + pass + i) % 3ULL));
            const int d_end   = full_oct ? 6 : (d_start + 2);
            const double inv_nd = 1.0 / static_cast<double>(d_end - d_start);
            // Deterministic golden-ratio SO(3) rotation per decay vertex: preserves exact antipodal pair
            // cancellation (-n_hat for d^1) and exact 4-momentum conservation while eliminating x/y axis alignment.
            const double seq = static_cast<double>(root_idx * 17ULL + pass * 5ULL + i + 1ULL);
            const double ca = 1.0 - 2.0 * std::fmod(seq * 0.6180339887498949, 1.0);
            const double sa = std::sqrt(std::max(0.0, 1.0 - ca * ca));
            const double ba = phys::TWO_PI * std::fmod(seq * 0.3819660112501051, 1.0);
            const double ga = phys::TWO_PI * std::fmod(seq * 0.7548776662466927, 1.0);
            const double cb = std::cos(ba), sb = std::sin(ba), cg = std::cos(ga), sg = std::sin(ga);
            auto rot_oct_dir = [&](int d_idx, double& out_cth, double& out_phi) {
                const double c0 = OCT_CTH[d_idx], s0 = std::sqrt(std::max(0.0, 1.0 - c0 * c0));
                const double ux = s0 * std::cos(OCT_PHI[d_idx]);
                const double uy = s0 * std::sin(OCT_PHI[d_idx]);
                const double uz = c0;
                // R = R_z(ba) R_y(acos(ca)) R_z(ga)
                const double x1 = cg * ux - sg * uy;
                const double y1 = sg * ux + cg * uy;
                const double x2 = ca * x1 + sa * uz;
                const double z2 = -sa * x1 + ca * uz;
                const double xf = cb * x2 - sb * y1;
                const double yf = sb * x2 + cb * y1;
                out_cth = std::clamp(z2, -1.0, 1.0);
                out_phi = std::atan2(yf, xf);
                if (out_phi < 0.0) out_phi += phys::TWO_PI;
            };
            for (int b = 0; b < dspec.n_branches; ++b) {
                if (br_w[b] <= 0.0) continue;
                const double w_sub = w_parent * (br_w[b] / br_sum) * inv_nd;
                const int d1 = dspec.branches[b].d1, d2 = dspec.branches[b].d2;
                const double ma = get_species_info(d1).pole_mass_gev, mb = get_species_info(d2).pole_mass_gev;
                const double m_eff = (hp.mass > ma + mb + 1.0e-6) ? hp.mass : (ma + mb + 1.0e-4);
                const double E_eff = std::sqrt(m_eff * m_eff + hp.px * hp.px + hp.py * hp.py + hp.pz * hp.pz);
                for (int d = d_start; d < d_end; ++d) {
                    double r_cth = 0.0, r_phi = 0.0;
                    rot_oct_dir(d, r_cth, r_phi);
                    FourVector pa{}, pb{};
                    decay_isotropic_1to2(FourVector{E_eff, hp.px, hp.py, hp.pz}, m_eff, ma, mb, r_cth, r_phi, pa, pb);
                    HostParticle ha = hp, hb = hp;
                    ha.species = d1; ha.mass = ma; ha.E = pa.t; ha.px = pa.x; ha.py = pa.y; ha.pz = pa.z; ha.weight = w_sub;
                    hb.species = d2; hb.mass = mb; hb.E = pb.t; hb.px = pb.x; hb.py = pb.y; hb.pz = pb.z; hb.weight = w_sub;
                    next.push_back(ha); next.push_back(hb);
                }
            }
        }
        cur.swap(next);
        if (!any_excited) break;
    }
}

template <typename Fn>
inline void for_each_decayed_particle(const std::vector<HostParticle>& in_particles,
                                      bool deterministic_decay,
                                      std::uint64_t seed,
                                      Fn&& fn) {
    std::vector<HostParticle> cur, next;
    cur.reserve(64);
    next.reserve(64);
    for (std::size_t idx = 0; idx < in_particles.size(); ++idx) {
        const HostParticle& hp = in_particles[idx];
        if (!get_species_info(hp.species).is_excited) {
            fn(hp);
            continue;
        }
        decay_single_particle_into(hp, deterministic_decay, seed, idx, cur, next);
        for (const HostParticle& d : cur) fn(d);
    }
}

inline std::vector<HostParticle> decay_all_unstable_deterministic(const std::vector<HostParticle>& in_particles) {
    std::vector<HostParticle> out;
    out.reserve(in_particles.size());
    for_each_decayed_particle(in_particles, true, 0ULL, [&](const HostParticle& hp) { out.push_back(hp); });
    return out;
}

inline void compute_and_write_fopi_flow(const std::vector<HostParticle>& raw_particles,
                                        int n_test,
                                        double y_cm_beam,
                                        const std::string& flow_csv_path,
                                        std::uint64_t seed,
                                        bool deterministic_decay = false) {
    const double y0_norm = (y_cm_beam > 1.0e-6) ? y_cm_beam : 0.35723;
    const double u_proj = std::sinh(y0_norm);

    constexpr int N_CAT = 12, N_YBINS = 18, N_UBINS = 21;
    const char* cat_names[N_CAT] = {"p", "n", "d", "t", "3He", "A3", "4He", "pi-", "pi0", "pi+", "6He", "6Li"};
    constexpr double Y0_MIN = -1.44, Y0_MAX = 1.44, UT0_MIN = 0.0, UT0_MAX = 2.10;
    const double dy0 = (Y0_MAX - Y0_MIN) / N_YBINS;
    const double dy_phys = dy0 * y0_norm;
    const double dut0 = (UT0_MAX - UT0_MIN) / N_UBINS;

    // Exact one-pass Horvitz-Thompson ratio estimator for signed Cooper-Frye & heteroscedastic halo weights:
    //   hat_mu = (sum_i w_i c_i) / (sum_i w_i),
    //   SE(hat_mu)^2 = [ sum_i w_i^2 (c_i - hat_mu)^2 ] / (sum_i w_i)^2
    //                = [ sum_i w_i^2 c_i^2 - 2 hat_mu sum_i w_i^2 c_i + hat_mu^2 sum_i w_i^2 ] / w^2 >= 0.
    struct RapAcc {
        double v1 = 0.0, v2 = 0.0, w = 0.0, w2 = 0.0;
        double w2_c1 = 0.0, w2_c1_sq = 0.0, w2_c2 = 0.0, w2_c2_sq = 0.0;
        void add(double c1, double c2, double wf) {
            const double wf2 = wf * wf;
            v1 += wf * c1;
            v2 += wf * c2;
            w  += wf;
            w2 += wf2;
            w2_c1    += wf2 * c1;
            w2_c1_sq += wf2 * c1 * c1;
            w2_c2    += wf2 * c2;
            w2_c2_sq += wf2 * c2 * c2;
        }
    };

    std::vector<double> cnt(N_CAT * N_YBINS, 0.0);
    std::vector<RapAcc> acc_all(N_CAT * N_YBINS), acc_u8(N_CAT * N_YBINS), acc_u4(N_CAT * N_YBINS);
    std::vector<RapAcc> acc_ut(N_CAT * N_UBINS), acc_ut_v1(N_CAT * N_UBINS);
    double mid_v2_sum[N_CAT] = {}, mid_v2_cnt[N_CAT] = {}, mid_v2_w2[N_CAT] = {}, tot_yield[N_CAT] = {};

    auto add_to_cat = [&](int cat, int yb, double y0, double pt, double ut0, double px, double py, double w_fo) {
        tot_yield[cat] += w_fo / n_test;
        const double c1 = (pt > 1.0e-5) ? (px / pt) : 0.0;
        const double c2 = (pt > 1.0e-5) ? ((px * px - py * py) / (pt * pt)) : 0.0;
        if (yb >= 0 && yb < N_YBINS) {
            const int k = cat * N_YBINS + yb;
            cnt[k] += w_fo;
            if (pt > 1.0e-5) {
                acc_all[k].add(c1, c2, w_fo);
                if (ut0 > 0.8) acc_u8[k].add(c1, c2, w_fo);
                if (ut0 > 0.4) acc_u4[k].add(c1, c2, w_fo);
            }
        }
        if (pt > 1.0e-5) {
            const int ub = static_cast<int>(std::floor((ut0 - UT0_MIN) / dut0));
            const double ay0 = std::fabs(y0);
            if (ay0 < 0.4) {
                if (ub >= 0 && ub < N_UBINS) acc_ut[cat * N_UBINS + ub].add(0.0, c2, w_fo);
                if (ut0 > 0.8) { mid_v2_sum[cat] += w_fo * c2; mid_v2_cnt[cat] += w_fo; mid_v2_w2[cat] += w_fo * w_fo; }
            } else if (ay0 < 0.8 && ub >= 0 && ub < N_UBINS) {
                acc_ut_v1[cat * N_UBINS + ub].add((y0 >= 0.0) ? c1 : -c1, 0.0, w_fo);
            }
        }
    };

    for_each_decayed_particle(raw_particles, deterministic_decay, seed, [&](const HostParticle& hp) {
        if (hp.E <= std::fabs(hp.pz) + 1.0e-9) return;
        const double w_fo = host_particle_weight(hp);
        const double y0 = (0.5 * std::log((hp.E + hp.pz) / (hp.E - hp.pz))) / y0_norm;
        const int yb = static_cast<int>(std::floor((y0 - Y0_MIN) / dy0));
        const double pt = std::sqrt(hp.px * hp.px + hp.py * hp.py);
        const double ut0 = (hp.mass > 1.0e-6 && u_proj > 1.0e-6) ? ((pt / hp.mass) / u_proj) : 0.0;

        if (hp.species == PROTON)        add_to_cat(0, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == NEUTRON)  add_to_cat(1, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == DEUTERON) add_to_cat(2, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == TRITON)   { add_to_cat(3, yb, y0, pt, ut0, hp.px, hp.py, w_fo); add_to_cat(5, yb, y0, pt, ut0, hp.px, hp.py, w_fo); }
        else if (hp.species == HELION)   { add_to_cat(4, yb, y0, pt, ut0, hp.px, hp.py, w_fo); add_to_cat(5, yb, y0, pt, ut0, hp.px, hp.py, w_fo); }
        else if (hp.species == ALPHA)      add_to_cat(6, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == PION_MINUS) add_to_cat(7, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == PION_ZERO)  add_to_cat(8, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == PION_PLUS)  add_to_cat(9, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == HE6_GS)     add_to_cat(10, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
        else if (hp.species == LI6_GS)     add_to_cat(11, yb, y0, pt, ut0, hp.px, hp.py, w_fo);
    });

    std::printf("\n=== FOPI Freeze-Out Yields & Midrapidity Squeeze-Out v2 (|y0|<0.4, u_t0>0.8) ===\n");
    for (int c = 0; c < N_CAT; ++c) {
        const double w_mid = mid_v2_cnt[c];
        const double n_eff = (mid_v2_w2[c] > 0.0) ? ((w_mid * w_mid) / mid_v2_w2[c]) : 0.0;
        const double mv2 = (std::fabs(w_mid) > 1.0e-6) ? (mid_v2_sum[c] / w_mid) : 0.0;
        const double ev2 = (n_eff > 1.0) ? std::sqrt(0.5 / n_eff) : 0.0;
        std::printf("  %-4s : Yield/ev = %7.2f | v2(|y0|<0.4, ut0>0.8) = %+7.4f +- %.4f (N_eff = %.0f)\n",
                    cat_names[c], tot_yield[c], mv2, ev2, n_eff);
    }

    if (flow_csv_path.empty()) return;
    auto eval_stat = [](const RapAcc& a, double& m1, double& e1, double& m2, double& e2, double& neff) {
        if (std::fabs(a.w) <= 1.0e-3 || a.w2 <= 0.0) {
            m1 = e1 = m2 = e2 = neff = 0.0;
            return;
        }
        neff = (a.w * a.w) / a.w2;
        const double mu1_raw = a.v1 / a.w;
        const double mu2_raw = a.v2 / a.w;
        m1 = std::clamp(mu1_raw, -1.0, 1.0);
        m2 = std::clamp(mu2_raw, -1.0, 1.0);
        const double num1 = std::max(0.0, a.w2_c1_sq - 2.0 * mu1_raw * a.w2_c1 + mu1_raw * mu1_raw * a.w2);
        const double num2 = std::max(0.0, a.w2_c2_sq - 2.0 * mu2_raw * a.w2_c2 + mu2_raw * mu2_raw * a.w2);
        e1 = (neff > 1.0) ? (std::sqrt(num1) / std::fabs(a.w)) : 0.0;
        e2 = (neff > 1.0) ? (std::sqrt(num2) / std::fabs(a.w)) : 0.0;
    };

    std::ofstream f(flow_csv_path);
    f << "species,bin,y,y0,dN_dy,dN_dy0,v1,v1_err,v2,v2_err,n_stat,"
         "v1_ut08,v1_ut08_err,v2_ut08,v2_ut08_err,n_ut08,"
         "v1_ut04,v1_ut04_err,v2_ut04,v2_ut04_err,n_ut04\n";
    for (int c = 0; c < N_CAT; ++c) {
        for (int b = 0; b < N_YBINS; ++b) {
            const int k = c * N_YBINS + b;
            const double y0_c = Y0_MIN + (b + 0.5) * dy0;
            double m1, e1, m2, e2, n_st, u8_1, eu8_1, u8_2, eu8_2, n_u8, u4_1, eu4_1, u4_2, eu4_2, n_u4;
            eval_stat(acc_all[k], m1, e1, m2, e2, n_st);
            eval_stat(acc_u8[k], u8_1, eu8_1, u8_2, eu8_2, n_u8);
            eval_stat(acc_u4[k], u4_1, eu4_1, u4_2, eu4_2, n_u4);
            f << cat_names[c] << "," << b << "," << y0_c * y0_norm << "," << y0_c << ","
              << (cnt[k] / n_test) / dy_phys << "," << (cnt[k] / n_test) / dy0 << ","
              << m1 << "," << e1 << "," << m2 << "," << e2 << "," << n_st << ","
              << u8_1 << "," << eu8_1 << "," << u8_2 << "," << eu8_2 << "," << n_u8 << ","
              << u4_1 << "," << eu4_1 << "," << u4_2 << "," << eu4_2 << "," << n_u4 << "\n";
        }
    }

    std::ofstream fu(flow_csv_path + ".ut0.csv");
    fu << "species,bin,ut0,v1,v1_err,n_v1,v2,v2_err,n_stat\n";
    for (int c = 0; c < N_CAT; ++c) {
        for (int b = 0; b < N_UBINS; ++b) {
            double m1, e1, d3, d4, n_u1;
            double d1, d2, mv, ev, n_u;
            eval_stat(acc_ut_v1[c * N_UBINS + b], m1, e1, d3, d4, n_u1);
            eval_stat(acc_ut[c * N_UBINS + b], d1, d2, mv, ev, n_u);
            fu << cat_names[c] << "," << b << "," << UT0_MIN + (b + 0.5) * dut0 << ","
               << m1 << "," << e1 << "," << n_u1 << ","
               << mv << "," << ev << "," << n_u << "\n";
        }
    }

    std::ofstream fy(flow_csv_path + ".yields.csv");
    fy << "species,yield_per_event\n";
    for (int c = 0; c < N_CAT; ++c) fy << cat_names[c] << "," << tot_yield[c] << "\n";
}

}  // namespace transport
