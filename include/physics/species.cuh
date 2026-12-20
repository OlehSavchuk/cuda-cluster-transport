#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "backend/cuda_compat.cuh"
#include "physics/constants.cuh"

namespace transport {

// 58-species hadron and light-cluster (A <= 6) catalog
enum SpeciesId : int {
    PROTON = 0, NEUTRON = 1,
    DEUTERON = 2, D_STAR_NN = 3, D_STAR_PN = 4, D_STAR_PP = 5,
    TRITON = 6, HELION = 7,
    ALPHA = 8,
    HE4_2021 = 9,  HE4_2101 = 10, HE4_2184 = 11, HE4_2333 = 12, HE4_2364 = 13,
    HE4_2425 = 14, HE4_2528 = 15, HE4_2595 = 16, HE4_2640 = 17, HE4_2742 = 18,
    HE4_2797 = 19, HE4_2831 = 20, HE4_2837 = 21, HE4_2839 = 22, HE4_2864 = 23,
    HE4_2867 = 24, HE4_2989 = 25,
    H4_RES = 26, LI4_RES = 27,
    PION_MINUS = 28, PION_ZERO = 29, PION_PLUS = 30,
    DELTA_MINUS = 31, DELTA_ZERO = 32, DELTA_PLUS = 33, DELTA_PLUSPLUS = 34,
    H4_1M_350 = 35, H4_0M_527 = 36, H4_1M_602 = 37,
    LI4_1M_439 = 38, LI4_0M_615 = 39, LI4_1M_692 = 40,
    H5_GS = 41, HE5_GS = 42, HE5_127 = 43, HE5_1684 = 44,
    LI5_GS = 45, LI5_149 = 46, LI5_1687 = 47,
    H6_GS = 48, HE6_GS = 49, HE6_180 = 50,
    LI6_GS = 51, LI6_219 = 52, LI6_431 = 53, LI6_537 = 54, LI6_565 = 55,
    BE6_GS = 56, BE6_167 = 57,
    NUM_SPECIES = 58
};

HD_INLINE constexpr bool is_pion(int id) { return id >= PION_MINUS && id <= PION_PLUS; }
HD_INLINE constexpr bool is_delta(int id) { return id >= DELTA_MINUS && id <= DELTA_PLUSPLUS; }
HD_INLINE constexpr bool is_a4_excited(int id) {
    return (id >= HE4_2021 && id <= LI4_RES) || (id >= H4_1M_350 && id <= LI4_1M_692);
}
HD_INLINE constexpr bool is_a56_excited(int id) {
    return (id >= H5_GS && id <= H6_GS) || id == HE6_180 || (id >= LI6_219 && id <= BE6_167);
}

struct SpeciesInfo {
    int id, baryon_num, charge, two_J, parity, two_I, degeneracy;
    Real pole_mass_gev, excitation_mev, width_gev, rms_radius_fm;
    bool is_excited;
};

#define TR_SP_ROW(ID, A, Z, J2, P, I2, G, M, EX, W, R, EXC) \
    {ID, A, Z, J2, P, I2, G, static_cast<Real>(M), static_cast<Real>(EX), static_cast<Real>(W), static_cast<Real>(R), EXC}

#define TR_SPECIES_TABLE_INIT { \
    TR_SP_ROW(PROTON,    1, 1, 1, +1, 1, 2, phys::MASS_PROTON,                          0.00,  0.0,      0.84, false), \
    TR_SP_ROW(NEUTRON,   1, 0, 1, +1, 1, 2, phys::MASS_NEUTRON,                         0.00,  0.0,      0.84, false), \
    TR_SP_ROW(DEUTERON,  2, 1, 2, +1, 0, 3, phys::MASS_DEUTERON,                        0.00,  0.0,      2.14, false), \
    TR_SP_ROW(D_STAR_NN, 2, 0, 0, +1, 2, 1, 2.0 * phys::MASS_NEUTRON + 0.0010,          3.22,  0.0100,   3.80, true),  \
    TR_SP_ROW(D_STAR_PN, 2, 1, 0, +1, 2, 1, phys::MASS_PROTON + phys::MASS_NEUTRON + 0.0010, 3.22, 0.0100, 3.80, true),\
    TR_SP_ROW(D_STAR_PP, 2, 2, 0, +1, 2, 1, 2.0 * phys::MASS_PROTON + 0.0010,           3.22,  0.0100,   3.80, true),  \
    TR_SP_ROW(TRITON,    3, 1, 1, +1, 1, 2, phys::MASS_TRITON,                          0.00,  0.0,      1.76, false), \
    TR_SP_ROW(HELION,    3, 2, 1, +1, 1, 2, phys::MASS_HELION,                          0.00,  0.0,      1.97, false), \
    TR_SP_ROW(ALPHA,     4, 2, 0, +1, 0, 1, phys::MASS_ALPHA,                           0.00,  0.0,      1.68, false), \
    TR_SP_ROW(HE4_2021,  4, 2, 0, +1, 0, 1, phys::MASS_ALPHA + 0.02021,                20.21,  0.00050,  2.52, true),  \
    TR_SP_ROW(HE4_2101,  4, 2, 0, -1, 0, 1, phys::MASS_ALPHA + 0.02101,                21.01,  0.00084,  2.35, true),  \
    TR_SP_ROW(HE4_2184,  4, 2, 4, -1, 0, 5, phys::MASS_ALPHA + 0.02184,                21.84,  0.00201,  2.35, true),  \
    TR_SP_ROW(HE4_2333,  4, 2, 4, -1, 2, 5, phys::MASS_ALPHA + 0.02333,                23.33,  0.00501,  2.40, true),  \
    TR_SP_ROW(HE4_2364,  4, 2, 2, -1, 2, 3, phys::MASS_ALPHA + 0.02364,                23.64,  0.00620,  2.40, true),  \
    TR_SP_ROW(HE4_2425,  4, 2, 2, -1, 0, 3, phys::MASS_ALPHA + 0.02425,                24.25,  0.00610,  2.42, true),  \
    TR_SP_ROW(HE4_2528,  4, 2, 0, -1, 0, 1, phys::MASS_ALPHA + 0.02528,                25.28,  0.00797,  2.45, true),  \
    TR_SP_ROW(HE4_2595,  4, 2, 2, -1, 0, 3, phys::MASS_ALPHA + 0.02595,                25.95,  0.01266,  2.48, true),  \
    TR_SP_ROW(HE4_2640,  4, 2, 4, -1, 2, 5, phys::MASS_ALPHA + 0.02640,                26.40,  0.01070,  2.48, true),  \
    TR_SP_ROW(HE4_2742,  4, 2, 4, +1, 0, 5, phys::MASS_ALPHA + 0.02742,                27.42,  0.00869,  2.50, true),  \
    TR_SP_ROW(HE4_2797,  4, 2, 2, -1, 2, 3, phys::MASS_ALPHA + 0.02797,                27.97,  0.00900,  2.50, true),  \
    TR_SP_ROW(HE4_2831,  4, 2, 2, +1, 0, 3, phys::MASS_ALPHA + 0.02831,                28.31,  0.00989,  2.52, true),  \
    TR_SP_ROW(HE4_2837,  4, 2, 2, -1, 0, 3, phys::MASS_ALPHA + 0.02837,                28.37,  0.00392,  2.52, true),  \
    TR_SP_ROW(HE4_2839,  4, 2, 4, -1, 0, 5, phys::MASS_ALPHA + 0.02839,                28.39,  0.00875,  2.52, true),  \
    TR_SP_ROW(HE4_2864,  4, 2, 0, -1, 0, 1, phys::MASS_ALPHA + 0.02864,                28.64,  0.00489,  2.54, true),  \
    TR_SP_ROW(HE4_2867,  4, 2, 4, +1, 0, 5, phys::MASS_ALPHA + 0.02867,                28.67,  0.00378,  2.54, true),  \
    TR_SP_ROW(HE4_2989,  4, 2, 4, +1, 0, 5, phys::MASS_ALPHA + 0.02989,                29.89,  0.00972,  2.58, true),  \
    TR_SP_ROW(H4_RES,    4, 1, 4, -1, 2, 5, phys::MASS_TRITON + phys::MASS_NEUTRON + 0.00319,  3.19, 0.00542, 2.42, true), \
    TR_SP_ROW(LI4_RES,   4, 3, 4, -1, 2, 5, phys::MASS_HELION + phys::MASS_PROTON  + 0.00407,  4.07, 0.00603, 2.45, true), \
    TR_SP_ROW(PION_MINUS,     0, -1, 0, -1, 2, 1, phys::MASS_PION_CHARGED,  0.00,   0.0,     0.66, false), \
    TR_SP_ROW(PION_ZERO,      0,  0, 0, -1, 2, 1, phys::MASS_PION_NEUTRAL,  0.00,   0.0,     0.66, false), \
    TR_SP_ROW(PION_PLUS,      0, +1, 0, -1, 2, 1, phys::MASS_PION_CHARGED,  0.00,   0.0,     0.66, false), \
    TR_SP_ROW(DELTA_MINUS,    1, -1, 3, +1, 3, 4, phys::MASS_DELTA_1232,  293.00,   0.11800, 0.95, true),  \
    TR_SP_ROW(DELTA_ZERO,     1,  0, 3, +1, 3, 4, phys::MASS_DELTA_1232,  293.00,   0.11800, 0.95, true),  \
    TR_SP_ROW(DELTA_PLUS,     1, +1, 3, +1, 3, 4, phys::MASS_DELTA_1232,  293.00,   0.11800, 0.95, true),  \
    TR_SP_ROW(DELTA_PLUSPLUS, 1, +2, 3, +1, 3, 4, phys::MASS_DELTA_1232,  293.00,   0.11800, 0.95, true),  \
    TR_SP_ROW(H4_1M_350,      4, 1, 2, -1, 2, 3, phys::MASS_TRITON + phys::MASS_NEUTRON + 0.00350,   3.50, 0.00673, 2.44, true), \
    TR_SP_ROW(H4_0M_527,      4, 1, 0, -1, 2, 1, phys::MASS_TRITON + phys::MASS_NEUTRON + 0.00527,   5.27, 0.00892, 2.46, true), \
    TR_SP_ROW(H4_1M_602,      4, 1, 2, -1, 2, 3, phys::MASS_TRITON + phys::MASS_NEUTRON + 0.00602,   6.02, 0.01299, 2.48, true), \
    TR_SP_ROW(LI4_1M_439,     4, 3, 2, -1, 2, 3, phys::MASS_HELION + phys::MASS_PROTON  + 0.00439,   4.39, 0.00735, 2.46, true), \
    TR_SP_ROW(LI4_0M_615,     4, 3, 0, -1, 2, 1, phys::MASS_HELION + phys::MASS_PROTON  + 0.00615,   6.15, 0.00935, 2.48, true), \
    TR_SP_ROW(LI4_1M_692,     4, 3, 2, -1, 2, 3, phys::MASS_HELION + phys::MASS_PROTON  + 0.00692,   6.92, 0.01351, 2.50, true), \
    TR_SP_ROW(H5_GS,          5, 1, 1, +1, 3, 2, phys::MASS_TRITON + 2.0 * phys::MASS_NEUTRON + 0.00180, 1.80, 0.00190,  2.60, true), \
    TR_SP_ROW(HE5_GS,         5, 2, 3, -1, 1, 4, phys::MASS_ALPHA  + phys::MASS_NEUTRON + 0.000798,      0.80, 0.000648, 2.45, true), \
    TR_SP_ROW(HE5_127,        5, 2, 1, -1, 1, 2, phys::MASS_ALPHA  + phys::MASS_NEUTRON + 0.002068,      2.07, 0.00557,  2.52, true), \
    TR_SP_ROW(HE5_1684,       5, 2, 3, +1, 1, 4, phys::MASS_DEUTERON + phys::MASS_TRITON + 0.000060,    17.65, 0.000075, 2.65, true), \
    TR_SP_ROW(LI5_GS,         5, 3, 3, -1, 1, 4, phys::MASS_ALPHA  + phys::MASS_PROTON  + 0.001965,      1.97, 0.00123,  2.48, true), \
    TR_SP_ROW(LI5_149,        5, 3, 1, -1, 1, 2, phys::MASS_ALPHA  + phys::MASS_PROTON  + 0.003455,      3.46, 0.00660,  2.55, true), \
    TR_SP_ROW(LI5_1687,       5, 3, 3, +1, 1, 4, phys::MASS_DEUTERON + phys::MASS_HELION + 0.000480,    18.83, 0.000267, 2.68, true), \
    TR_SP_ROW(H6_GS,          6, 1, 4, -1, 4, 5, phys::MASS_TRITON + 3.0 * phys::MASS_NEUTRON + 0.00270, 2.70, 0.00160,  2.75, true), \
    TR_SP_ROW(HE6_GS,         6, 2, 0, +1, 2, 1, phys::MASS_HE6,                                   0.00, 0.0,      2.54, false),\
    /* HE6_180 (2+_1, Ex=1.80 MeV, Gamma=113 keV): pole set ~50 keV above sequential 5He_gs + n / alpha + 2n threshold */ \
    TR_SP_ROW(HE6_180,        6, 2, 4, +1, 2, 5, phys::MASS_HE6 + 0.001850,                        1.80, 0.000113, 2.65, true), \
    TR_SP_ROW(LI6_GS,         6, 3, 2, +1, 0, 3, phys::MASS_LI6,                                   0.00, 0.0,      2.55, false),\
    TR_SP_ROW(LI6_219,        6, 3, 6, +1, 0, 7, phys::MASS_LI6 + 0.002186,                        2.19, 0.000024, 2.62, true), \
    TR_SP_ROW(LI6_431,        6, 3, 4, +1, 0, 5, phys::MASS_LI6 + 0.004312,                        4.31, 0.00130,  2.66, true), \
    TR_SP_ROW(LI6_537,        6, 3, 4, +1, 2, 5, phys::MASS_LI6 + 0.005366,                        5.37, 0.00054,  2.68, true), \
    TR_SP_ROW(LI6_565,        6, 3, 2, +1, 0, 3, phys::MASS_LI6 + 0.005650,                        5.65, 0.00150,  2.70, true), \
    TR_SP_ROW(BE6_GS,         6, 4, 0, +1, 2, 1, phys::MASS_ALPHA + 2.0 * phys::MASS_PROTON + 0.001371,  1.37, 0.000092, 2.65, true), \
    TR_SP_ROW(BE6_167,        6, 4, 4, +1, 2, 5, phys::MASS_ALPHA + 2.0 * phys::MASS_PROTON + 0.003041,  3.04, 0.00116,  2.72, true)  \
}

inline constexpr SpeciesInfo kHostSpeciesTable[NUM_SPECIES] = TR_SPECIES_TABLE_INIT;
#if TRANSPORT_HAS_CUDA
static __device__ __constant__ const SpeciesInfo kDevSpeciesTable[NUM_SPECIES] = TR_SPECIES_TABLE_INIT;
#endif
#undef TR_SP_ROW
#undef TR_SPECIES_TABLE_INIT

// Bounds-safe host/device lookup into the 58-species hadron & light-cluster (A <= 6) catalog.
// Returns a sentinel zeroed record (id = -1) when `id` is out of range (e.g. sp_b = -1 in 2->1 formation).
HD_INLINE constexpr SpeciesInfo get_species_info(int id) {
    if (id < 0 || id >= NUM_SPECIES) {
        return SpeciesInfo{-1, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, false};
    }
#if defined(__CUDA_ARCH__)
    return kDevSpeciesTable[id];
#else
    return kHostSpeciesTable[id];
#endif
}

// Effective proton (wp) and neutron (wn) constituent weights for mean-field & isovector Lane potentials.
// For Delta(1232) quartet states, weights follow SU(2) I=3/2 <-> pi(I=1) + N(I=1/2) Clebsch-Gordan projections
// so that baryon_t3_iso = wn - wp = (-1, -1/3, +1/3, +1) for (Delta++, Delta+, Delta0, Delta-).
template <typename T>
HD_INLINE constexpr void get_effective_pn_weights(int id, T& wp, T& wn) {
    if (id < 0 || id >= NUM_SPECIES || is_pion(id)) { wp = T(0); wn = T(0); }
    else if (id == DELTA_PLUSPLUS) { wp = T(1); wn = T(0); }
    else if (id == DELTA_PLUS)     { wp = T(2) / T(3); wn = T(1) / T(3); }
    else if (id == DELTA_ZERO)     { wp = T(1) / T(3); wn = T(2) / T(3); }
    else if (id == DELTA_MINUS)    { wp = T(0); wn = T(1); }
    else {
        const SpeciesInfo sp = get_species_info(id);
        wp = static_cast<T>(sp.charge);
        wn = static_cast<T>(sp.baryon_num - sp.charge);
    }
}

inline const char* get_species_name(int id) {
    static const char* const names[NUM_SPECIES] = {
        "p", "n", "d", "nn*(0+)", "d*(0+)", "pp*(0+)", "t", "3He", "4He",
        "4He*(20.21)", "4He*(21.01)", "4He*(21.84)", "4He*(23.33)", "4He*(23.64)",
        "4He*(24.25)", "4He*(25.28)", "4He*(25.95)", "4He*(26.40)", "4He*(27.42)",
        "4He*(27.97)", "4He*(28.31)", "4He*(28.37)", "4He*(28.39)", "4He*(28.64)",
        "4He*(28.67)", "4He*(29.89)", "4H*(2-)", "4Li*(2-)",
        "pi-", "pi0", "pi+", "Delta-", "Delta0", "Delta+", "Delta++",
        "4H*(1-_1)", "4H*(0-)", "4H*(1-_2)", "4Li*(1-_1)", "4Li*(0-)", "4Li*(1-_2)",
        "5H(1/2+)", "5He(3/2-)", "5He*(1/2-)", "5He*(16.84)",
        "5Li(3/2-)", "5Li*(1/2-)", "5Li*(16.87)",
        "6H(2-)", "6He", "6He*(2+)", "6Li", "6Li*(3+)", "6Li*(2+_0)", "6Li*(2+_1)", "6Li*(1+)",
        "6Be(0+)", "6Be*(2+)"
    };
    return (id >= 0 && id < NUM_SPECIES) ? names[id] : "unknown";
}

// Standard Monte Carlo PDG nuclear/hadron codes (1000ZZAAAI for composite nuclei, I>0 for excited resonances)
HD_INLINE constexpr std::int32_t get_species_pdg(int id) {
    if (id < 0 || id >= NUM_SPECIES) return 0;
    if (id == PROTON) return 2212;
    if (id == NEUTRON) return 2112;
    if (id == PION_MINUS) return -211;
    if (id == PION_ZERO) return 111;
    if (id == PION_PLUS) return 211;
    if (id == DELTA_MINUS) return 1114;
    if (id == DELTA_ZERO) return 2114;
    if (id == DELTA_PLUS) return 2214;
    if (id == DELTA_PLUSPLUS) return 2224;
    const SpeciesInfo sp = get_species_info(id);
    int iso_lvl = 0;
    if (sp.is_excited) {
        int rank = 1;
        for (int k = 0; k < id; ++k) {
            const SpeciesInfo sk = get_species_info(k);
            if (sk.baryon_num == sp.baryon_num && sk.charge == sp.charge && sk.is_excited) ++rank;
        }
        iso_lvl = (rank < 9) ? rank : 9;
    }
    return 1000000000 + sp.charge * 10000 + sp.baryon_num * 10 + iso_lvl;
}

inline int parse_species_token(const char* tok) {
    if (!tok || !*tok) return -1;
    for (int id = 0; id < NUM_SPECIES; ++id) {
        if (std::strcmp(tok, get_species_name(id)) == 0) return id;
    }
    if (std::strcmp(tok, "alpha") == 0 || std::strcmp(tok, "He4") == 0) return ALPHA;
    if (std::strcmp(tok, "He3") == 0 || std::strcmp(tok, "helion") == 0) return HELION;
    if (std::strcmp(tok, "triton") == 0 || std::strcmp(tok, "3H") == 0) return TRITON;
    if (std::strcmp(tok, "deuteron") == 0 || std::strcmp(tok, "2H") == 0) return DEUTERON;
    char* endp = nullptr;
    const long val = std::strtol(tok, &endp, 10);
    if (endp != tok && *endp == '\0') {
        if (val >= 0 && val < NUM_SPECIES) return static_cast<int>(val);
        for (int id = 0; id < NUM_SPECIES; ++id) {
            if (get_species_pdg(id) == static_cast<std::int32_t>(val)) return id;
        }
    }
    return -1;
}

}  // namespace transport
