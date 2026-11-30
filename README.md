# CUDA Relativistic Hadron & Light-Cluster ($A \le 6$) Transport

[![Build & Physics Verification Suite](https://img.shields.io/badge/tests-25%2F25%20passing-brightgreen)](#build--verification)
[![CUDA C++17](https://img.shields.io/badge/CUDA-C%2B%2B17-76B900?logo=nvidia&logoColor=white)](#build--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> **Disclaimer:** This codebase is a **Gemini 4 Carbon** product (thanks Google!) and **requires independent testing and physics validation** before production or publication use. What it *does* demonstrate is that **hundreds-fold GPU speed-ups** over single-core CPU heavy-ion transport — scaling cleanly on a single consumer **12 GB RTX 3060** from **`394 × 1,000 = 394,000` test particles (`10.6 s`, `~208×` vs. equivalent `N_test = 80` single-core CPU ensemble runs / `28.2×` vs. a single-process $O(N_{\text{test}})$ CPU run)** to **`394 × 5,000 = 1.97M` particles (`28.7 s`, `~328×` / `31.2×`)** and all the way up to **`394 × 100,000 = 39.4M` test particles (`6.5 min` vs. `~52 hours` ensemble / `~4.4 hours` single-process on 1 CPU core, `~486×` / `~41×`)** with full Skyrme+MD potentials, 3D Poisson Coulomb, 6D Pauli blocking, $\Delta/\pi$ reactions, and $A \le 6$ Grand-Canonical HCGF freeze-out — are readily achievable.

## GPU vs. Single-Core CPU Performance Scaling (`RTX 3060 12 GB`, Native `FP32`)

220-step central $\text{Au}+\text{Au}$ @ $1.2\,A\;\text{GeV}$ ($68^3$ lattice, `SM` Skyrme + Momentum-Dependent mean field, 3D Poisson Coulomb, 6D Pauli blocking, $\Delta/\pi$ reactions, and $A \le 6$ Grand-Canonical HCGF freeze-out):

| $N_{\text{test}}$ / Baryon | Initial Test Baryons ($394 \times N_{\text{test}}$) | Freeze-Out $M_{\text{over}}$ | **RTX 3060 GPU (`FP32`)** | **1 CPU Core** (Equiv. $N_{\text{test}}=80$ Runs) | **Speed-Up** (vs. Ensemble) | **1 CPU Core** (Single-Process $O(N_{\text{test}})$) | **Speed-Up** (Same Process) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `80` | `31,520` | `1` (`10`) | **`4.58 s`** (`4.41 s`) | `150.6 s` (`176.7 s`) | **`32.9×` (`40.1×`)** | `150.6 s` (`176.7 s`) | **`32.9×` (`40.1×`)** |
| `1,000` | `394,000` | `10` (`1`) | **`10.62 s`** (`9.40 s`) | `~2,209 s` (`~1,883 s`) | **`~208×` (`~200×`)** | `299.9 s` (`266.2 s`) | **`28.2×` (`28.3×`)** |
| `5,000` | `1,970,000` | `1` (`2`) | **`28.68 s`** (`29.53 s`) | `~9,413 s` (`2.6 h`) | **`~328×`** | `896.1 s` (`14.9 min`) | **`31.2×`** |
| `10,000` | `3,940,000` | `1` | **`50.00 s`** | `~18,825 s` (`5.2 h`) | **`~377×`** | `~1,715 s` (`28.6 min`) | **`~34.3×`** |
| `20,000` | `7,880,000` | `1` | **`89.89 s`** | `~37,650 s` (`10.5 h`) | **`~419×`** | `~3,290 s` (`54.8 min`) | **`~36.6×`** |
| `50,000` | `19,700,000` | `1` | **`203.38 s`** (`3.4 min`) | `~94,125 s` (`26.1 h`) | **`~463×`** | `~8,015 s` (`2.2 h`) | **`~39.4×`** |
| `75,000` | `29,550,000` | `1` | **`291.14 s`** (`4.9 min`) | `~141,188 s` (`39.2 h`) | **`~485×`** | `~11,950 s` (`3.3 h`) | **`~41.0×`** |
| **`100,000`** | **`39,400,000`** | `1` | **`387.71 s`** (`6.5 min`) | `~188,250 s` (`52.3 h`) | **`~486×`** | `~15,890 s` (`4.4 h`) | **`~41.0×`** |

*Note: Single-core CPU baselines up to $N_{\text{test}} = 5{,}000$ were measured directly with `taskset -c 0` (`FP32` host build). In a single-process Bird/BAMPS `DisjointPairs` CPU run, the $68^3$ 3D Poisson/Skyrme grid cost (`~140.5 s`) is amortized once across all $N_{\text{test}}$ particles plus an out-of-L3-cache particle slope of `~0.158 s` per $N_{\text{test}}$; against standard $O(N_{\text{test}}^2)$ full-ensemble `AllPairs` BUU, the GPU speed-up exceeds $1{,}000\times$ above $N_{\text{test}} = 5{,}000$.*

---

## Overview

GPU-native relativistic Vlasov–Boltzmann (BUU) heavy-ion transport and Eckart-frame hadron/cluster gas freeze-out (`HCGF`) in **CUDA C++17**, covering **58 species ($A \le 6$)**: nucleons ($p, n$), pions ($\pi^{\pm,0}$), $\Delta(1232)$ resonances, bound light nuclei ($d, t, {}^3\text{He}, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$), and 43 discrete TUNL nuclear resonances across $A = 2, 4, 5, 6$.

When `nvcc` is available, Cloud-in-Cell (CIC) Vlasov propagation, 3D separable spectral Poisson Coulomb solves, 6D phase-space Pauli blocking, cell sorting, counter-based Philox RNG, and stochastic reactions run natively on the GPU (`FP64` and `FP32` targets). Without `nvcc`, CMake compiles the same kernels through a zero-dependency C++17 host backend.

---

## FOPI $\text{Au}+\text{Au}$ Benchmark ($0.09\text{–}1.50\,A\;\text{GeV}$)

Ten-energy excitation benchmark (`90–1500 A MeV`, `scripts/run_fopi_all_energies_gc_oversample.py`, $N_{\text{test}} = 20{,}000$ in `FP32` at cross-section-weighted $b_{\text{eff}}$ for central $b_0 < 0.15$ yields and semi-central $0.25 < b_0 < 0.45$ $v_1, v_2$) comparing **`SM-MD`** (`md-soft`, $K_0 = 215\;\text{MeV}, m^*/m=0.70$), **`HM-MD`** (`md-stiff`, $K_0 = 380\;\text{MeV}, m^*/m=0.70$), **`SM no-MD`** (`skyrme-soft`, $K_0 = 200\;\text{MeV}$), **`HM no-MD`** (`skyrme-stiff`, $K_0 = 380\;\text{MeV}$), and **`Cascade`** ($U = 0$) against FOPI data:

<p align="center">
  <img src="assets/fopi_gc_oversample_all_energies_summary.png" alt="FOPI Au+Au 0.09-1.50 A GeV Excitation Functions Summary" width="100%">
</p>

<details>
<summary><b>Per-Energy 6-Panel FOPI Comparisons — BUU + Discrete HCGF (90 – 1500 A MeV)</b></summary>
<p align="center">
  <img src="assets/fopi_gc_oversample_auau0090.png" alt="FOPI Au+Au 90 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0120.png" alt="FOPI Au+Au 120 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0150.png" alt="FOPI Au+Au 150 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0250.png" alt="FOPI Au+Au 250 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0400.png" alt="FOPI Au+Au 400 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0600.png" alt="FOPI Au+Au 600 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau0800.png" alt="FOPI Au+Au 800 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau1000.png" alt="FOPI Au+Au 1000 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau1200.png" alt="FOPI Au+Au 1200 A MeV" width="100%">
  <img src="assets/fopi_gc_oversample_auau1500.png" alt="FOPI Au+Au 1500 A MeV" width="100%">
</p>
</details>

### Batched GPU Ensemble QMD + 4D Cornelius Cooper–Frye (`0.09–1.50 A GeV`, $M_{\text{ev}} = 5{,}000$, $10\times$ Oversampling)

<p align="center">
  <img src="assets/fopi_qmd_all_energies_summary.png" alt="FOPI Au+Au Batched QMD + 4D Cornelius Cooper-Frye Summary" width="100%">
</p>

<details>
<summary><b>10 Energies × 6 Species Flow Grids (v1, v2 vs. u_t0 &lt; 1 and y0) &amp; Per-Energy QMD + Cooper–Frye Comparisons</b></summary>
<p align="center">
  <img src="assets/fopi_qmd_grid_v2_vs_ut0.png" alt="QMD + 4D Cooper-Frye v2 vs ut0 Grid" width="100%">
  <img src="assets/fopi_qmd_grid_v1_vs_y0.png" alt="QMD + 4D Cooper-Frye v1 vs y0 Grid" width="100%">
  <img src="assets/fopi_qmd_grid_v1_vs_ut0.png" alt="QMD + 4D Cooper-Frye v1 vs ut0 Grid" width="100%">
  <img src="assets/fopi_qmd_grid_v2_vs_y0.png" alt="QMD + 4D Cooper-Frye v2 vs y0 Grid" width="100%">
  <img src="assets/fopi_qmd_auau0090.png" alt="QMD Au+Au 90 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0120.png" alt="QMD Au+Au 120 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0150.png" alt="QMD Au+Au 150 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0250.png" alt="QMD Au+Au 250 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0400.png" alt="QMD Au+Au 400 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0600.png" alt="QMD Au+Au 600 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau0800.png" alt="QMD Au+Au 800 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau1000.png" alt="QMD Au+Au 1000 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau1200.png" alt="QMD Au+Au 1200 A MeV" width="100%">
  <img src="assets/fopi_qmd_auau1500.png" alt="QMD Au+Au 1500 A MeV" width="100%">
</p>
</details>

<details>
<summary><b>Additional Physics Demonstrations (Collision Dynamics, EoS, Pions/Deltas, FP32 vs. FP64, Spinodal)</b></summary>
<p align="center">
  <img src="assets/auau_250amev_collision.gif" alt="Au+Au 250 A MeV Collision" width="100%">
  <img src="assets/eos_and_optical_potential.png" alt="Nuclear Matter EoS and Optical Potential" width="100%">
  <img src="assets/pion_delta_physics.png" alt="Pion and Delta(1232) Transport" width="100%">
  <img src="assets/fp64_vs_fp32_comparison.png" alt="FP64 vs FP32 Precision Comparison" width="100%">
  <img src="assets/spinodal_meanfield_vs_free.gif" alt="Spinodal Instability" width="100%">
  <img src="assets/nucleation_n0_over_8_T20MeV.gif" alt="Sub-saturation Cluster Nucleation" width="100%">
</p>
</details>

---

## Physics Summary

- **Species & Resonances (`species.cuh`, `resonances.cuh`)**: 11 stable/ground species ($p, n, \pi^{\pm,0}, d, t, {}^3\text{He}, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$) + 4 $\Delta(1232)$ states + 43 TUNL $A=2,4,5,6$ resonances with unit-normalized Blatt–Weisskopf Breit–Wigner spectral functions and sequential multi-step cascade decays.
- **Mean Field & Coulomb (`mean_field.cuh`, `coulomb_poisson.cuh`)**: Density-dependent Skyrme (`skyrme-soft` $K_0=200$, `skyrme-stiff` $K_0=380\;\text{MeV}$) and Lorentzian momentum-dependent (`md-soft` $K_0=215$, `md-stiff` $K_0=380\;\text{MeV}$, $m^*/m \approx 0.70$) potentials with symplectic CIC forces, in-medium collision energy conservation (`--in-medium-ec <off|on|exact>`), and a 3D spectral Poisson Coulomb solver with $\ell \le 2$ multipole open boundaries.
- **Collisions & Pauli Blocking (`stepper.cuh`, `cross_sections.cuh`, `inelastic_channels.cuh`, `pauli_blocking.cuh`)**: Cancellation-free relativistic kinematics ($Q^2 = |E_2\vec{p}_1 - E_1\vec{p}_2|^2 - |\vec{p}_1 \times \vec{p}_2|^2$), ERE/Kikuchi–Kawai/Cugnon $NN$ + Gaussian Glauber cluster elastic cross sections, $2 \leftrightarrow 1$ resonance formation/decay, 62 reversible $2 \leftrightarrow 2$ inelastic channels, lock-free per-cell `DisjointPairs` sampling, and 6D $(1 - f_3)(1 - f_4)$ Pauli blocking.
- **Batched GPU Ensemble QMD (`qmd_ensemble.cuh`, `--mode qmd`)**: Evolves $M_{\text{ev}}$ independent Quantum Molecular Dynamics events simultaneously in GPU shared memory (`1 CUDA block = 1 event`) with pairwise Gaussian Skyrme + symmetry + Lorentzian MDI + exact $\text{erf}(r/\sqrt{4L})/r$ Coulomb forces, Warp-0 cooperative in-medium pair root-finding, 6D Wigner-overlap Pauli blocking, and on-GPU ensemble-averaged `HCGF` $T_B^{\mu\nu}$ coarse-graining.
- **Eckart HCGF & 3+1D Cornelius Cooper–Frye Freeze-Out (`hcgf_io.cuh`, `cooper_frye_hypersurface.cuh`, `freezeout_clusters.cuh`)**: Supports both 4D Cornelius hypercube hypersurface construction (`--fo-surface cooper-frye`, Huovinen & Petersen `Line -> Square -> Cube -> Hypercube` algorithm with multi-element hypercubes, exact covariant $d\Sigma_\mu$, and $(p^\mu d\Sigma_\mu)\Theta(p^\mu d\Sigma_\mu)$ Cooper–Frye sampling) and discrete cell freeze-out (`--fo-surface cell`), inverting the interacting quantum Fermi/Bose $A \le 6$ cluster-gas EoS with Pratt–Torrieri shear anisotropy ($p_i^* = \Lambda_{ij} q_j, \det\Lambda = 1$).

---

## Repository Layout & Binary Formats

```text
├── CMakeLists.txt                  # Builds FP64, FP32, and test targets (CUDA GPU or C++17 host)
├── include/
│   ├── backend/                    # cuda_compat.cuh (DeviceBuffer, atomics), philox_rng.cuh
│   ├── physics/                    # constants, species, kinematics, cross_sections, resonances,
│   │                               # inelastic_channels, pauli_blocking, coulomb_poisson, mean_field
│   └── sim/                        # particles, grid, stepper, qmd_ensemble, cooper_frye_hypersurface,
│                                   # init_conditions, hydro_io, hcgf_io, freezeout_clusters, observables, flow_observables
├── src/
│   ├── main.cu                     # CLI driver (BUU + Batched QMD), CSV logger, binary HCGF/CHYD/CTR2 writers
│   └── tests.cu                    # 25-test automated physics & conservation verification suite
└── scripts/                        # Benchmark runners and plotting utilities
```

- **`HCGF` (`--dump-tmunu-dir <dir>`)**: 88-byte header (`magic = "HCGF"`, `n_fields = 24`) + 24 `float32` `(nz, ny, nx)` grids over baryons ($B > 0$): `[0..9]` $T_B^{\mu\nu}$ (with $V_{\text{pot}}$ in $T_B^{00}$), `[10..13]` $J_B^\mu$, `[14..17]` $J_{Q,B}^\mu$, `[18..23]` Eckart $\varepsilon, P, n_B, \vec{v}_E$.
- **`CHYD` (`--dump-hydro-dir <dir>`)**: 88-byte header (`magic = "CHYD"`, `n_fields = 8`) + 8 `float32` `(nz, ny, nx)` grids (`rho_B_lab`, `rho_B_lrf`, `rho_Q_lab`, `e_tot_lab`, `eps_lrf`, `vx, vy, vz`).

---

## Build & Verification

```bash
# Configure and build (auto-detects nvcc; pass -DUSE_CUDA=OFF to force CPU host build)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run all 25 physics & numerical conservation tests
ctest --test-dir build --output-on-failure -V

# Inspect the 58-species table and cross sections
./build/cluster_transport_fp32 --print-species

# Batched GPU Ensemble QMD (1,000 events) + 3+1D Cooper-Frye hypersurface freeze-out (Au+Au @ 400 A MeV)
./build/cluster_transport_fp32 --mode qmd --A-nuc 197 --Z-nuc 79 --elab-amev 400 --impact-b 4.55 \
  --eos md-soft --coulomb on --pauli on --fo-surface cooper-frye --anisotropy on --max-cluster-A 6 \
  --nfr 0.02 --nevents 1000 --fo-oversample 10 --box 68 --grid 68 --steps 200 --dt 0.25 \
  --flow-csv output/qmd_auau400_flow.csv

# FOPI Au+Au @ 400 A MeV (b = 5.5 fm) BUU in FP32 with MD-Soft EoS, Coulomb, Pauli, and GC HCGF freeze-out
./build/cluster_transport_fp32 --mode hic --A-nuc 197 --Z-nuc 79 --elab-amev 400 --impact-b 5.5 \
  --eos md-soft --coulomb on --pauli on --cluster-mode freezeout --sampling gc --backflow remelt \
  --anisotropy on --max-cluster-A 6 --nfr 0.02 --ntest 1000 --box 68 --grid 68 --steps 200 --dt 0.25 \
  --flow-csv output/auau400_flow.csv
```
