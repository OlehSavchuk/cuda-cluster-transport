# `cuda-cluster-transport`: Complete Technical Architecture, Mathematical Physics Derivations, Design Rationale, and Critical Model Evaluation

This document provides an exhaustive, completely transparent reference to **every** mathematical derivation, physical parameterization, numerical algorithm, CUDA kernel optimization, architectural design choice, and known physical or numerical limitation in `cuda-cluster-transport`. Nothing is glossed over or hidden.

---

## Table of Contents

1. [Architectural Philosophy & End-to-End Pipeline](#1-architectural-philosophy--end-to-end-pipeline)
2. [GPU Parallel Architecture, Shared-Memory Layout & Precision Design](#2-gpu-parallel-architecture-shared-memory-layout--precision-design)
3. [58-Species Hadron & Continuum Light-Cluster Catalog and Reaction Network](#3-58-species-hadron--continuum-light-cluster-catalog-and-reaction-network)
4. [Relativistic QMD Hamiltonian, Wavepacket Width Choice & Lorentz Contraction](#4-relativistic-qmd-hamiltonian-wavepacket-width-choice--lorentz-contraction)
5. [Quantum Fermionic Antisymmetrization: Slater-Determinant Cholesky Projector & CoMD Exchange](#5-quantum-fermionic-antisymmetrization-slater-determinant-cholesky-projector--comd-exchange)
6. [In-Medium Canonical Energy Solver & Analytical Landau-$m^*$ Detailed-Balance Jacobians](#6-in-medium-canonical-energy-solver--analytical-landau-m-detailed-balance-jacobians)
7. [First-Principles Derivation of the Covariant Momentum-Dependent Stress–Energy Tensor & $4\times 4$ Eckart Boost](#7-first-principles-derivation-of-the-covariant-momentum-dependent-stressenergy-tensor--4times-4-eckart-boost)
8. [4D Cornelius Marching-Hypercube, Low-Energy Outward Quadrature vs. Signed Sampling & Pratt–Torrieri Shear](#8-4d-cornelius-marching-hypercube-low-energy-outward-quadrature-vs-signed-sampling--pratttorrieri-shear)
9. [Self-Adjoint Cauchy Exterior Halo Complement & 5-Invariant Conservation Audit](#9-self-adjoint-cauchy-exterior-halo-complement--5-invariant-conservation-audit)
10. [Zero-Copy 64-Byte-Aligned `CTRP` Binary Format, TOML Decks & 35-Test Verification Suite](#10-zero-copy-64-byte-aligned-ctrp-binary-format-toml-decks--35-test-verification-suite)
11. [Brutally Honest Critical Evaluation: Approximations, Trade-Offs & Physical Limitations](#11-brutally-honest-critical-evaluation-approximations-trade-offs--physical-limitations)

---

## 1. Architectural Philosophy & End-to-End Pipeline

`cuda-cluster-transport` is a zero-external-dependency CUDA C++17 codebase (requiring only a C++17 compiler and the NVIDIA CUDA Runtime `cudart >= 11.4`, with an automatic OpenMP-free `std::thread` CPU fallback when compiled with `-DTRANSPORT_ENABLE_CUDA=OFF`) designed for relativistic heavy-ion collisions from Fermi to SIS18/FRIB/FAIR-CBM/RHIC-FXT beam energies ($E_{\text{lab}} = 0.05\text{--}2.0\,A\;\text{GeV}$).

```mermaid
flowchart TD
    A["TOML Deck + CLI Overrides<br/>(include/io/config_file.cuh)"] --> B["20-Step Surface+Skyrme+Coulomb Relaxed Woods-Saxon + CoMD Fermi Init<br/>(QmdEnsemble::init_heavy_ion, sigma_r = 0.85 fm)"]
    B --> C["Symplectic Strang-Split Batched GPU QMD Loop<br/>1 CUDA Block (256 threads, 41.3 KB shmem) = 1 Complete Event"]
    C --> C1["Half-Step Midpoint Hamiltonian Propagation<br/>Skyrme + gamma_sym Symmetry + Isoscalar/Isovector MDI + (grad rho)^2 + erf-Coulomb + Lorentz dV_LC/dp"]
    C1 --> C2["Collision & Decay Substeps (dt_sub)<br/>Danielewicz Screening + Huber-Aichelin/Migdal OBE + Illinois 1D Solver + m_n* != m_p* Jacobian + 12x12 Slater + 8-Warp CoMD"]
    C2 --> C3["Half-Step Midpoint Hamiltonian Propagation"]
    C3 --> D["GPU 28-Channel Raw HCGF Coarse-Graining + v_mf^coarse Floor + Sub-Cell Deconvolution<br/>v_g -> J_B^mu, J_Q,B^mu, J_qpi^mu, J_Q,qpi^mu, T_B^munu -> Vertex 4x4 Eckart Boost -> CIC dx^2/6 Deconv"]
    D --> E["4D Cornelius Marching-Hypercube Surface Finder<br/>f(t,x) = n_B,E(t,x) - n_fr = 0 (32 edges -> 24 faces -> 8 cubes -> 4D polyhedra + t_max cap)"]
    E --> F["Non-Condensing A <= 6 Quantum HRG + Bose-Einstein Quasi-Pion (mu_pi, mu_Q,pi)<br/>+ Fermi-Degeneracy-Filtered Pratt-Torrieri Shear (det Lambda = 1) + Continuum Cascades"]
    F --> G1["Low Energies (E_lab <= 250 A MeV):<br/>SO(3)-Rotated 10x20^3 Outward 8 x GL6 x Chebyshev-12 Quadrature (--cf-mode integrate-outward)"]
    F --> G2["Relativistic Energies (E_lab >= 400 A MeV):<br/>Unbiased Signed Negative-Flux Sampling (--cf-mode signed, M_over = 20)"]
    G1 --> H["Asymptotic Final State = Cooper-Frye Clusters/Nucleons/Pions + Deflected Cauchy Baryon & Exterior Pion Halo<br/>-> 5-Invariant (B, Q, E, P) Audit + 64B-Aligned CTRP Binary + FOPI Flow CSVs"]
    G2 --> H
```

### Core Design Choices & Why They Were Made

| Subsystem | Design Choice in `cuda-cluster-transport` | Why Alternatives Were Rejected |
| :--- | :--- | :--- |
| **GPU Parallel Decomposition** | **1 CUDA block (`256` threads) = 1 full QMD event** cached in `41.3 KB` shared memory across $M_{\text{ev}} = 10^3\text{--}10^4$ simultaneous events | Parallelizing a single $N \approx 400$ event across multiple SMs under-occupies modern GPUs (`3,584+` cores) and forces global barriers twice per substep. |
| **Cluster Formation Mechanism** | **24-field `HCGF` + 4D Cornelius Cooper–Frye** with 47 continuum resonances ($A \le 6$), $T_{\min} = 3.0\;\text{MeV}$, and non-condensing composite bosons | Minimum-spanning-tree (MST) and Wigner phase-space coalescence require tuneable $(R_0, P_0)$ per species, violate local energy/entropy conservation, and miss $>50\%$ $\alpha$ feed-down from excited ${}^4\text{He}^*/{}^5\text{He}/{}^5\text{Li}$ states. |
| **Pauli Mass Shifts vs. Quantum Statistics** | **Zero ad-hoc Pauli–Mott mass shifts (`f_pauli = 0`)**; pure empirical vacuum masses + Fermi–Dirac nucleons + non-condensing composite bosons (`--forbid-alpha-cond on`) | Artificial linear mass shifts $\Delta B_a \propto n_B/T$ have arbitrary prefactors; at $n_{\text{fr}} = \rho_0/8 = 0.02\;\text{fm}^{-3}$ clusters are already decoupling into vacuum asymptotic states, while forbidding macroscopic $\alpha$ BEC prevents unphysical cold spectator condensation cleanly. |
| **Rest-Frame Hydrodynamic Projection** | **Full $4\times 4$ Lorentz boost $\Lambda^\alpha{}_\mu(-\mathbf{v}_E)$ into the Eckart rest frame** at every 4D grid vertex before patch interpolation | The quadratic invariant $\sqrt{u_\mu T^{\mu\alpha}T_{\alpha\nu}u^\nu}$ is valid **only** in the Landau frame ($T'^{0k}_L = 0$); in the baryon Eckart frame ($\mathbf{v}_E = \mathbf{J}_B/J_B^0$), $T'^{0k}_E \neq 0$ whenever $m^* \neq m$. Boosting at vertices also eliminates 16-corner Jensen velocity-variance heating. |
| **Low- vs. High-Energy Surface Evaluation** | **Deterministic outward quadrature (`integrate-outward`)** at $E_{\text{lab}} \le 250\,A\;\text{MeV}$; **signed oversampling (`signed`, $M_{\text{over}}=15$)** at $E_{\text{lab}} \ge 400\,A\;\text{MeV}$ | At low energies ($T_{\text{fr}} \approx 3.8\text{--}7\;\text{MeV}$), long $120\;\text{fm}/c$ expansion produces `130k–240k` surface patches where Monte Carlo sampling suffers signed-weight cancellation noise; deterministic outward quadrature eliminates both re-entering negative weights and sampling variance while conserving $(B_{\text{surf}}, Q_{\text{surf}})$ to $10^{-14}$. |
| **Random Number Generation** | **Stateless counter-based Philox-4x32-10** keyed by `(seed, step_tag, event_pair_id)` | Stateful per-thread RNG (`curandState`) consumes $48\;\text{B/thread}$ of register/global memory and makes results depend on warp scheduling order. |

---

## 2. GPU Parallel Architecture, Shared-Memory Layout & Precision Design

### 2.1 Structure-of-Arrays (`QmdEnsembleView`) & Dual Precision (`FP64` / `FP32`)

All $M_{\text{ev}} \times S$ wavepacket slots ($S = \texttt{slot\_stride} = 1376$ by default for $\text{Au}+\text{Au}$, accommodating $394$ initial nucleons plus all dynamically produced pions and $\Delta$ decay daughters) are stored in contiguous Structure-of-Arrays (SoA) device buffers (`include/sim/qmd_ensemble.cuh`):

- **Primary Kinematic & State Arrays:** `x, y, z, E, px, py, pz, mass` (`Real`), `species, active, collided` (`int32`), `ever_dense` (`uint8_t`), `spin` (`int8_t`), and `event_cnt[M_ev]` (`int32`).
- **Canonical Velocity, Force & Potential Scratch Arrays:** `vx, vy, vz, fx, fy, fz, v_nuc, v_coul, rho_tilde` (`Real`), plus midpoint predictor backup buffers `x0, y0, z0, px0, py0, pz0` (`Real`).
- **Compile-Time Precision Traits (`include/backend/cuda_compat.cuh`):** CMake compiles the exact same headers twice:
  1. `cluster_transport` (`Real = double`, strict IEEE-754 `FP64` throughout, used for ppm symplectic Hamiltonian audits and the 32-test verification suite `cluster_transport_tests`),
  2. `cluster_transport_fp32` (`Real = float`, `TRANSPORT_USE_FP32 = 1`), which executes GPU $O(N^2)$ pair forces and collisions at full Ampere FP32 throughput (`32:1` FP32:FP64 core ratio on consumer GPUs such as RTX 3060) while keeping **all** thermodynamic HRG fugacity inversions, 4D Cornelius geometry, $4\times 4$ Eckart Lorentz boosts, and conservation reductions in `double`.

### 2.2 Exact On-Chip Shared-Memory Budget (`41,280 B < 48 KB`)

Every CUDA block (`TPB = 256` threads = 8 warps) processes one event $e = \texttt{blockIdx.x}$ with active particle count $N_e \le \texttt{QMD\_SHMEM\_MAX} = 1376$ (automatically falling back to global-memory device paths without crashing if $N_e > 1376$).

1. **Force & Canonical-Velocity Kernel (`qmd_forces_batched_kernel<256>`):**
   Caches `sx, sy, sz, spx, spy, spz, s_ut` (`7 * 1376 * 4 B = 38,528 B` in `FP32`) plus `int16_t ssp[1376]` (`2,752 B`) = **`41,280 B`** (`< 49,152 B` standard per-block shared-memory limit, allowing full SM residency without `cudaFuncAttributeMaxDynamicSharedMemorySize` elevation).
   - **Pass 1:** Thread $k$ loops over $j \in [0, N_e)$ in shared memory, accumulating normalized overlap density $\tilde{u}_k = \rho_0^{-1}\sum_{j\neq k} B_j \rho_{kj}$ into `s_ut[k]`, followed by `__syncthreads()`.
   - **Pass 2:** Thread $k$ evaluates exact two-body + three-body Skyrme forces $(\tilde{u}_k^{\sigma-1} + \tilde{u}_j^{\sigma-1})$, isospin symmetry forces, Hama Lorentzian MDI forces and momentum derivatives $\partial U_{\text{MDI}}/\partial\mathbf{p}_k$, Maruyama Lorentz-contracted pair-CM forces and canonical momentum-derivative velocities $\partial V_{\text{LC}}/\partial\mathbf{p}_k$, optional $V_{\text{Pauli}}$, and $\text{erf}$ Coulomb forces entirely from shared memory, writing global `(vx, vy, vz, fx, fy, fz, v_nuc, v_coul, rho_tilde)` once at exit.

2. **Phase-Aliased Collision, Slater+CoMD & Decay Kernel (`qmd_collisions_and_decays_kernel<256>`):**
   Allocates `sx, sy, sz, spx, spy, spz` (`6 * 1376 * 4 B = 33,024 B`), `int16_t ssp[1376]` (`2,752 B`), and `uint32_t s_close[2752]` (`11,008 B`) = **`46,784 B < 48 KB`**:
   - **Zero-Byte Bit-Packed Spin (`pack_sp_spin`):** Rather than allocating a separate `1,376 B` spin array, nucleon spin $\sigma_k \in \{-1, +1\}$ is packed into bit 8 (`0x100`) of `int16_t ssp[k]` alongside the 8-bit species ID (`0..57`).
   - **Temporal Buffer Aliasing:** Because close-pair scanning (Step 2) completes before Warp-0 in-medium collision commits (Step 4) and CoMD fermion exchange (Step 5), Warp 0 reinterprets `reinterpret_cast<Real*>(s_close)` as `(w_ut[1376], w_m[1376])` in `FP32` without allocating a single extra byte of shared memory!
   - **Unbiased Coprime-Stride Pair Scanning:** All 256 threads scan all $M = N_e(N_e - 1)/2$ pairs using a deterministic coprime linear congruential stride `(start + m * stride) % M` (`gcd(stride, M) = 1`), filtering pairs within $r_{ij}^2 < 32 L_c$ ($\exp(-8) = 3.35\times 10^{-4}$, capturing $99.89\%$ of the 3D Gaussian overlap) into `s_close` (`MAX_CLOSE = 2752`). Even if `s_close` saturates in extreme central compression, the coprime permutation guarantees uniform, index-unbiased sampling across projectile, target, and produced resonances.
   - **Conflict-Free Sequential Warp-0 Commit + 32-Lane Cooperating Solvers:** All 256 threads evaluate pair collision probabilities in parallel and push accepted hits `(k1 | (k2 << 16))` into `s_hits[384]`. Lane 0 of Warp 0 Fisher–Yates shuffles `s_hits` using Philox RNG, tracks `busy[k]` bitmasks so no particle scatters twice in one substep $\Delta t_{\text{sub}}$, and broadcasts each active collision across **all 32 lanes of Warp 0** via `__shfl_sync` so all 32 lanes cooperate in parallel on $O(N_e)$ environment potentials, Illinois root-finding, and $12\times 12$ complex Cholesky Slater Pauli projection.
   - **`__noinline__` Register-Spill Isolation:** `eval_wigner_pauli_warp` and `eval_comd_overlap_warp` allocate complex $12\times 12$ Cholesky triangles; marking them `__noinline__` keeps the main kernel body at `< 64` registers/thread with zero local-memory spilling.

---

## 3. 58-Species Hadron & Continuum Light-Cluster Catalog and Reaction Network

### 3.1 Complete 58-Species Table (`include/physics/species.cuh`)

The catalog resides in device `__constant__` memory (`kDevSpeciesTable[58]`) and host `constexpr` memory (`kHostSpeciesTable[58]`):

- **Ground-State Baryons & Pions (5):** $p$ (`0`), $n$ (`1`), $\pi^-$ (`28`), $\pi^0$ (`29`), $\pi^+$ (`30`).
- **$\Delta(1232)$ Isobar Multiplet (4):** $\Delta^-, \Delta^0, \Delta^+, \Delta^{++}$ (`31..34`, $J^\pi = 3/2^+, g = 4, m_0 = 1.232\;\text{GeV}, \Gamma_0 = 118\;\text{MeV}$).
- **Bound Ground-State Light Nuclei (6):**
  - $d$ (`2`, $1^+, g=3, B=2.2246\;\text{MeV}$),
  - $t$ (`6`, $1/2^+, g=2, B=8.4818\;\text{MeV}$), ${}^3\text{He}$ (`7`, $1/2^+, g=2, B=7.7180\;\text{MeV}$),
  - ${}^4\text{He}$ (`8`, $0^+, g=1, B=28.2957\;\text{MeV}$),
  - ${}^6\text{He}$ (`49`, $0^+, g=1, B=29.27\;\text{MeV}$), ${}^6\text{Li}$ (`51`, $1^+, g=3, B=31.99\;\text{MeV}$).
- **43 Unstable Continuum Light-Cluster Levels ($A = 2, 4, 5, 6$, `include/physics/resonances.cuh`):**
  - **3 Virtual/Threshold Singlet Dibaryons ($0^+, I=1$):** $nn^*, pn^* (d^*), pp^*$ (`3..5`, $m_0 = m_1 + m_2 + 1.0\;\text{MeV}, \Gamma_0 = 10\;\text{MeV}$).
  - **17 Excited ${}^4\text{He}^*$ Levels (`9..25`, Tilley, Weller & Hale 1992 evaluation):** $20.21\;(0^+)$, $21.01\;(0^-)$, $21.84\;(2^-)$, $23.33\;(2^-)$, $23.64\;(1^-)$, $24.25\;(1^-)$, $25.28\;(0^-)$, $25.95\;(1^-)$, $26.40\;(2^-)$, $27.42\;(2^+)$, $27.97\;(1^-)$, $28.31\;(1^+)$, $28.37\;(1^-)$, $28.39\;(2^-)$, $28.64\;(0^-)$, $28.67\;(2^+)$, and $29.89\;(2^+)\;\text{MeV}$, decaying into $p+t$, $n+{}^3\text{He}$, and $d+d$ with empirical $L \in \{0, 1, 2\}$.
  - **8 Isobaric Analog $A=4$ Levels:** ${}^4\text{H}^*$ ($2^-, 1^-_1, 0^-, 1^-_2 \to n + t$, `26, 35..37`) and ${}^4\text{Li}^*$ ($2^-, 1^-_1, 0^-, 1^-_2 \to p + {}^3\text{He}$, `27, 38..40`).
  - **7 Unbound $A=5$ Resonances (`41..47`):** ${}^5\text{H}(1/2^+ \to t + nn^*)$, ${}^5\text{He}(\text{g.s.}\;3/2^-, 1.27\;\text{MeV}\;1/2^- \to \alpha + n;\;16.84\;\text{MeV}\;3/2^+ \to \alpha+n / d+t)$, ${}^5\text{Li}(\text{g.s.}\;3/2^-, 1.49\;\text{MeV}\;1/2^- \to \alpha + p;\;16.87\;\text{MeV}\;3/2^+ \to \alpha+p / d+{}^3\text{He})$.
  - **8 Unstable $A=6$ Levels (`48, 50, 52..57`):** ${}^6\text{H}(2^- \to {}^5\text{H}+n)$, ${}^6\text{He}^*(1.80\;\text{MeV}\;2^+ \to {}^5\text{He}+n)$, ${}^6\text{Li}^*(2.19\;3^+, 4.31\;2^+, 5.65\;1^+ \to \alpha+d;\;5.37\;2^+ \to {}^5\text{He}+p)$, ${}^6\text{Be}(\text{g.s.}\;0^+, 1.67\;\text{MeV}\;2^+ \to \alpha+pp^* / {}^5\text{Li}+p)$.

> [!IMPORTANT]
> Including the continuum $A = 4, 5, 6$ resonance spectrum is physically essential: at $T_{\text{fr}} = 10\text{--}25\;\text{MeV}$, sequential decay feed-down from ${}^5\text{He}, {}^5\text{Li}, {}^6\text{Li}^*, {}^6\text{Be}$ increases asymptotic ${}^4\text{He}$ yields by a factor of $\approx 2.5\times$ compared to ground-state-only $A \le 4$ statistical freeze-out (verified directly in Unit Test #19: `4He_tot(A<=6)/4He(A<=4) = 2.52`).

### 3.2 Cancellation-Free Relativistic Kinematics & Breit–Wigner Spectral Normalization

Near two-body threshold ($v_{\text{rel}} \to 0$), naive $(p_1 \cdot p_2)^2 - m_1^2 m_2^2$ loses 6–7 mantissa digits in `FP32`. `compute_pair_kinematics` (`include/physics/kinematics.cuh`) instead uses Lagrange's algebraic identity:

$$
Q^2 = |E_2 \mathbf{p}_1 - E_1 \mathbf{p}_2|^2 - |\mathbf{p}_1 \times \mathbf{p}_2|^2 \equiv (p_1 \cdot p_2)^2 - m_1^2 m_2^2 \ge 0, \qquad p_{\text{cm}} = \frac{Q}{\sqrt{s}}, \qquad v_{\text{M\o ller}} = \frac{Q}{E_1 E_2},
$$

retaining full `FP32` precision down to $p_{\text{cm}} = 0$. At initialization, `compute_spectral_norm_table()` integrates every unstable species' relativistic Blatt–Weisskopf Breit–Wigner spectral function $A_R(m)$ (`N_INT = 2048` midpoint nodes) so $\int_{m_{\min}}^{m_{\max}} A_R(m)\,dm \equiv 1$, tabulates a 96-point lookup table `delta_ps_lut[8][96]` for the single-$\Delta(1232)$ spectral phase-space integral $\mathcal{I}_{N\Delta}(\sqrt{s}) = \int dm_\Delta\,A_\Delta(m_\Delta)\,p_{\text{cm}}(\sqrt{s}, m_N, m_\Delta)$ across $\sqrt{s} \in [2.010, 3.650]\;\text{GeV}$, and tabulates a desingularized 256-point lookup table `delta_dd_root_lut[10][256]` storing $\bigl[\mathcal{I}_{\Delta_c\Delta_d}(\sqrt{s})\bigr]^{2/11}$ (linear in $x = \sqrt{s} - m_{\min,c} - m_{\min,d}$ down to threshold, since $\mathcal{I}_{\Delta\Delta} \propto x^{11/2}$) across $\sqrt{s} \in [2.145, 4.250]\;\text{GeV}$ for all 10 unordered $(\Delta_c, \Delta_d)$ pairs:
$$
\mathcal{I}_{\Delta_c\Delta_d}(\sqrt{s}) = \iint_{m_3 + m_4 < \sqrt{s}} dm_3\,dm_4\,A_{\Delta_c}(m_3)\,A_{\Delta_d}(m_4)\,p_{\text{cm}}(\sqrt{s}, m_3, m_4).
$$

### 3.3 Elastic, Danielewicz Geometric Screening, Optical Glauber & Huber–Aichelin/Migdal OBE Cross Sections

1. **Elementary $NN$, Danielewicz + Dirac–Brueckner $G$-Matrix Screening, Cugnon/OPE Elastic $t$-Slope & Optical Glauber Cluster Cross Sections (`include/physics/cross_sections.cuh`):**
   $\sigma_{pp,nn}^{\text{el}}$ and $\sigma_{pn}^{\text{el}}$ join low-energy S-wave effective-range theory ($k_{\text{cm}} < 0.25\;\text{fm}^{-1}$), intermediate Kikuchi–Kawai curves, and Cugnon/PDG high-energy plateaus. When `--in-medium-xs on` is enabled, elementary $NN$ elastic cross sections at local baryon overlap density $\tilde{\rho}$ undergo Danielewicz geometric inter-particle spacing screening combined with Dirac–Brueckner $G$-matrix intermediate-state Pauli suppression for overlapping Fermi spheres ($p_{\text{cm}} \approx \frac{1}{2}|\mathbf{p}_1 - \mathbf{p}_2| \lesssim 1.25\,p_F \approx 0.335\;\text{GeV}/c$, `--xs-screen-nu 1.40`, `--gmat-p0-gev 0.335`, Danielewicz, *Nucl. Phys. A* **673** (2000) 375):
   $$
   \sigma_{NN}^{\text{med}}(\sqrt{s}, \tilde{\rho}) = \sigma_0(p_{\text{cm}}, \tilde{\rho})\,\tanh\!\left(\frac{\sigma_{NN}^{\text{free}}(\sqrt{s})}{\sigma_0(p_{\text{cm}}, \tilde{\rho})}\right), \qquad \sigma_0(p_{\text{cm}}, \tilde{\rho}) = \nu\,g_{\text{mat}}(p_{\text{cm}})\,\tilde{\rho}^{-2/3}, \qquad g_{\text{mat}}(p_{\text{cm}}) = \frac{0.14 + (p_{\text{cm}} / 0.335)^6}{1 + (p_{\text{cm}} / 0.335)^6},
   $$
   ($\nu = 1.40$, $p_{\text{cm}}$ in $\text{GeV}/c$), preventing unphysical $>50\;\text{mb}$ over-scattering in overlapping Fermi spheres at $90\text{--}150\,A\;\text{MeV}$ so attractive mean-field orbital rotation ($v_2 > 0$) survives at $90\,A\;\text{MeV}$, while releasing full $NN$ stopping once Fermi spheres separate at $250\,A\;\text{MeV}$ ($p_{\text{cm}} \approx 0.34\;\text{GeV}/c$) and leaving relativistic $\sigma_{NN}^{\text{free}} \ll \sigma_0$ ($g_{\text{mat}} \to 1$) unchanged. Baryon–baryon ($A_1, A_2 \ge 1$) elastic CM scattering angles follow $d\sigma/dt \propto \exp(B(p_{\text{cm}}) t)$ (`a = 2 B p_cm^2 -> 0` S-wave isotropy at threshold) with the Cugnon/SAID one-pion-exchange elastic slope $B_{NN}(p_{\text{cm}}) = 5.6 + 10.5 / [1 + (p_{\text{cm}} / 0.35)^4]\;(\text{GeV}/c)^{-2}$ (while meson–baryon $\pi N$ and meson–meson $\pi\pi$ background elastic channels remain S/P-wave isotropic), avoiding artificial $90^\circ$ transverse over-deflection of low-energy $NN$ scatterings. Composite $A > 1$ collisions apply optical Glauber eikonal screening $\sigma_{12}^{\text{el}} = \mathcal{A}_{12}\ln(1 + \Sigma_{12}/\mathcal{A}_{12})$ with $\mathcal{A}_{12} = \frac{2\pi}{3}(R_{\text{rms},1}^2 + R_{\text{rms},2}^2)$ (correctly giving $\sigma_{p\alpha} < 2\sigma_{pp} + 2\sigma_{pn}$ due to nuclear shadowing, verified in Unit Test #3).
2. **Huber–Aichelin One-Boson-Exchange (OBE) $NN \leftrightarrow N\Delta(1232)$, $NN \leftrightarrow \Delta\Delta$, and $N\Delta \leftrightarrow \Delta\Delta$ Network & Channel-Symmetric Migdal Vertex Dressing (`include/physics/inelastic_channels.cuh`, 82 Reversible Channels):**
   With `--inel-model huber-aichelin` (default), single- and double-isobar OBE excitation follows Huber & Aichelin, *Nucl. Phys. A* **573** (1994) 587 across 26 reversible baryon–isobar channels (`46..51` for $NN \leftrightarrow N\Delta$, `62..67` for $NN \leftrightarrow \Delta\Delta$, and `68..81` for $N\Delta \leftrightarrow \Delta\Delta$, while `--inel-model tmep-ono` restricts strictly to $NN \leftrightarrow N\Delta$ for standardized Ono et al. 2019 TMEP box benchmarks):
   - **$NN \leftrightarrow N\Delta$ (6 channels, `46..51`):**
     $$
     \sigma_{NN\to N\Delta}^{\text{HA}}(\text{ch}, \sqrt{s}) = \frac{4}{3}\,c_{\text{CG}}(\text{ch})\,\frac{27.0\,x^2}{0.0135 + x^2 + 0.55\,x^{3.5}}\,\frac{x}{\sqrt{x^2 + (0.024)^2}}\;\text{mb}, \qquad x = \sqrt{s} - m_{\text{th}} > 0,
     $$
     peaking at $21.8\;\text{mb}$ for $pp \to n\Delta^{++}$ ($c_{\text{CG}} = 3/4$) and $7.3\;\text{mb}$ for $c_{\text{CG}} = 1/4$ channels.
   - **$NN \leftrightarrow \Delta\Delta$ (6 channels, `62..67`) & $N\Delta \leftrightarrow \Delta\Delta$ (14 channels, `68..81`):**
     $$
     \sigma_{NN\to\Delta\Delta}^{\text{HA}}(\text{ch}, \sqrt{s}) = w_{\text{CG}}^{NN}(\text{ch})\,\frac{10.5\,x^2\,[x^2 / (x^2 + 0.26^2)]^{7/4}}{0.12 + x^2 + 0.22\,x^{3.5}}\;\text{mb}, \quad
     \sigma_{N\Delta\to\Delta\Delta}^{\text{HA}}(\text{ch}, \sqrt{s}) = w_{\text{CG}}^{N\Delta}(\text{ch})\,\frac{24.0\,x^2\,[x^2 / (x^2 + 0.22^2)]^{7/4}}{0.075 + x^2 + 0.35\,x^{3.5}}\;\text{mb},
     $$
     where $x = \sqrt{s} - (m_{\min,c} + m_{\min,d})$ carries the double P-wave threshold scaling $x^{11/2}$ matching $\mathcal{I}_{\Delta_c\Delta_d}(\sqrt{s})$, with exact $SU(2)$ OBE isovector ($\mathbf{T}_1\cdot\mathbf{T}_2$) Clebsch–Gordan weights $w_{\text{CG}}^{NN} \in \{3/5, 2/5, 9/10, 1/2, 3/5, 2/5\}$ ($\sigma_{pp\to\Delta\Delta}^{\text{tot}} \approx 7.1\;\text{mb}$ peak, $\sigma_{pn\to\Delta\Delta}^{\text{tot}} = 1.4\,\sigma_{pp\to\Delta\Delta}^{\text{tot}}$) and $w_{\text{CG}}^{N\Delta} = N_{\text{ch}}/18$ ($N_{\text{ch}} \in \{18, 15, 1, 9, 5, 9, 3, 9, 3, 9, 5, 15, 1, 18\}$, peaking at $\approx 15.5\;\text{mb}$ for $p\Delta^{++} \to \Delta^+\Delta^{++}$ and $n\Delta^- \to \Delta^-\Delta^0$). Outgoing CM angles follow $P_{\text{HA}}(\cos\theta) \propto \cosh(b(\sqrt{s})\cos\theta)$ inverted analytically via $\cos\theta = b^{-1}\operatorname{arsinh}[(2u - 1)\sinh b]$, and off-shell $(m_3, m_4)$ pairs in $\Delta\Delta$ production are drawn without truncation bias via a 16-bin unimodal piecewise upper-bound sampler (`sample_double_breit_wigner_2to2_masses`, $70\text{--}85\%$ first-draw acceptance down to threshold). In compressed nuclear matter (`--in-medium-xs on`), short-range spin–isospin collectivity dresses all OBE $\Delta$ channels symmetrically by $\mathcal{M}_{\text{Mig}}(\tilde{\rho}) = 1 + 0.45\min(2.5, \tilde{\rho}/\rho_0) \le 2.125$ (bounded by strict majorant `2.15`).
3. **Exact Single- and Double-Spectral Off-Shell Wolf / Liouville Detailed Balance:**
   All 82 reversible $2 \leftrightarrow 2$ channels evaluate forward and reverse Møller rates from a **single** channel-symmetric kernel $\mathcal{M}_{\text{Mig}}(\tilde{\rho})\,\sigma_{\text{sym}}(\text{ch}, \sqrt{s})$ with $p_{\text{out,eff}}(\sqrt{s}) \in \{p_{\text{cm}}, \mathcal{I}_{N\Delta}(\sqrt{s}), \mathcal{I}_{\Delta_c\Delta_d}(\sqrt{s})\}$ and outgoing symmetry factor $S_{34} \in \{1, 2\}$, guaranteeing exact off-shell Wolf / Liouville detailed balance for $NN \leftrightarrow N\Delta$, $NN \leftrightarrow \Delta\Delta$, and $N\Delta(m_2) \leftrightarrow \Delta_c(m_3)\Delta_d(m_4)$ simultaneously:
   $$
   \sigma_{N_3\Delta_4(m_\Delta)\to N_1 N_2}(\sqrt{s}, m_\Delta) = \frac{1}{2 S_{12}}\,\frac{p_{NN}^2(\sqrt{s})}{p_{N\Delta}(\sqrt{s}, m_\Delta)\,\mathcal{I}_{N\Delta}(\sqrt{s})}\,\sigma_{N_1 N_2\to N_3\Delta_4}^{\text{HA}}(\sqrt{s}), \quad
   \sigma_{\Delta_c(m_3)\Delta_d(m_4)\to N_1 N_2}(\sqrt{s}, m_3, m_4) = \frac{S_{cd}}{4 S_{12}}\,\frac{p_{NN}^2(\sqrt{s})}{p_{\Delta\Delta}(\sqrt{s}, m_3, m_4)\,\mathcal{I}_{\Delta_c\Delta_d}(\sqrt{s})}\,\sigma_{N_1 N_2\to \Delta_c\Delta_d}^{\text{HA}}(\sqrt{s}),
   $$
   verified to $< 10^{-14}$ machine precision alongside canonical multi-species periodic-box equilibration (Unit Tests #28 and #35).

---

## 4. Relativistic QMD Hamiltonian, Wavepacket Width Choice & Lorentz Contraction

### 4.1 Choice of Wavepacket Width $\sigma_r = 0.85\;\text{fm}$ ($L = 0.7225\;\text{fm}^2$) and Dual Phase-Space Scale $L_P$

Each QMD baryon $i$ is a Gaussian coherent state of single-axis spatial RMS width $\sigma_r = \sqrt{L}$ (`--qmd-sigma 0.85`, so $L = \sigma_r^2 = 0.7225\;\text{fm}^2$, matching the proton charge radius $0.84\;\text{fm}$ and compact QMD/IQMD conventions):

$$
\langle\mathbf{x}|\varphi_i\rangle = \frac{1}{(2\pi L)^{3/4}}\exp\!\left[-\frac{(\mathbf{x} - \mathbf{r}_i)^2}{4L} + \frac{i}{\hbar}\mathbf{p}_i\cdot\mathbf{x}\right], \qquad \rho_{ij} = \frac{1}{(4\pi L)^{3/2}}\exp\!\left[-\frac{(\mathbf{r}_i - \mathbf{r}_j)^2}{4L}\right].
$$

Two critical subtleties arise when decreasing $\sigma_r$ from $1.04\;\text{fm}$ ($L = 1.08\;\text{fm}^2$) to $0.85\;\text{fm}$ ($L = 0.7225\;\text{fm}^2$):
1. **Relaxed, Zero-Point-Deconvolved Bound-State Initialization (`QmdEnsemble::init_heavy_ion`):** Convolving a Woods–Saxon centroid distribution of half-density radius $R_{\text{ws}}$ with a 3D Gaussian of variance $3L$ adds $+3L$ to $\langle r^2\rangle$ ($\frac{5}{3}\langle r^2\rangle = R_0^2 \implies \Delta R^2 = 5 \times \frac{3}{2} L = 7.5\,L$ for the folded density). To eliminate unphysical pre-collision surface proton evaporation at compact $\sigma_r = 0.85\;\text{fm}$, `init_heavy_ion` interleaves proton and neutron placement inside $R_{\text{ws}}(L) = \sqrt{\max(1.44, R_0^2 - 7.5\,L)}$ ($R_0 = 1.14\,A^{1/3}$, $a_{\text{ws}} = 0.45\;\text{fm}$), executes an 8-step overdamped rest-frame Skyrme + Thomas–Fermi + Coulomb centroid relaxation to smooth Poisson density spikes, enforces a strict single-particle bound-state ceiling $E_{\text{kin},i} + U_i(\mathbf{r}_i,\mathbf{p}_i) \le -E_{\text{sep,min}}$ ($-8.5\;\text{MeV}$), and calibrates the global centroid Fermi-momentum scale $\alpha_F$ to the Bethe–Weizsäcker binding energy $e_{\text{BW}}(A, Z)$ after subtracting wavepacket zero-point kinetic energy $T_{\text{ZPE}}(L_P) = 3(\hbar c)^2 / (8 m_N L_P) = +7.23\;\text{MeV}$ ($\langle E_{\text{kin,cent}}\rangle/A + T_{\text{ZPE}} + \langle V\rangle/A = e_{\text{BW}}(A, Z)$, cutting spontaneous isolated ${}^{197}\text{Au}$ proton evaporation over $60\;\text{fm}/c$ by $> 2.1\times$ from `9.84 p` down to `4.63 p` while reproducing the empirical ${}^{197}\text{Au}$ matter RMS radius $R_{\text{rms}} = 5.41\;\text{fm}$).
2. **Minimum-Uncertainty Coherent-State Pauli Width $L_P = \max(2.15\;\text{fm}^2, L)$:** By Heisenberg uncertainty, a spatial Gaussian of width $\sigma_r = 0.85\;\text{fm}$ has intrinsic single-axis momentum dispersion $\sigma_p = \hbar c / (2\sigma_r) = 116\;\text{MeV}/c \approx 0.44\,p_F$, which is too broad in momentum space to resolve a sharp $T = 5\;\text{MeV}$ Fermi surface ($p_F = 263\;\text{MeV}/c$). Therefore, the coherent-state Slater/Wigner Pauli projector (`eval_wigner_pauli_warp`) uses $L_P = \max(2.15\;\text{fm}^2, L)$ ($\sigma_{p,P} = 67\;\text{MeV}/c$), cleanly separating dynamical short-range interaction resolution ($L = 0.7225\;\text{fm}^2$) from Fermi-sea phase-space resolution ($L_P = 2.15\;\text{fm}^2$).

### 4.2 Self-Consistent Calibration of `SM` (`md-soft`), `HM` (`md-stiff`), Density-Power Symmetry ($\gamma_{\text{sym}}$) & Lane Isovector MDI ($C_{\text{md,iso}}$, $m_n^* \neq m_p^*$)

The $N$-body QMD Hamiltonian (`include/sim/qmd_ensemble.cuh`) combines relativistic kinetic energy, two- and three-body Skyrme density functionals evaluated on the Lorentz-invariant pair-CM overlap density $\rho_{ij,\text{inv}}$, density-power isospin-symmetry energy (`--sym-gamma`, `--esym-mev`, defaulting to $\gamma_{\text{sym}} = 1.0, S_{\text{pot}} = 18.5\;\text{MeV}$), Poincaré-covariant Hama/EDAD1 isoscalar ($C_{\text{md}}$) and Lane isovector ($C_{\text{md,iso}}$, `--md-iso-mev`) Lorentzian momentum-dependent interactions, normal-ordered ImQMD $(\nabla\rho_B)^2$ surface stabilization ($g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$, `--g-sur-mev 4.5`), and exact two-Gaussian folded error-function Coulomb energy:

$$
\begin{aligned}
H_{\text{QMD}} &= \sum_i \sqrt{m_i^2 + \mathbf{p}_i^2} + \sum_i B_i\!\left[\frac{A_{\text{sk}}}{2}\tilde{u}_i + \frac{B_{\text{sk}}}{\sigma + 1}\tilde{u}_i^\sigma\right] + \frac{S_{\text{pot}}}{\rho_0}\sum_i t_{3i}\,\phi(\tilde{u}_i)\,\tilde{\rho}_{3,i} \\
&\quad + \frac{1}{2}\sum_{i\neq j}\frac{\bigl(C_{\text{md}} B_i B_j + C_{\text{md,iso}} t_{3i} t_{3j}\bigr)/\rho_0}{1 + q_{T,ij}^2 / \Lambda_{\text{md}}^2}\,\rho_{ij,\text{inv}} + \frac{g_{\text{sur}}}{2\rho_0}\sum_{i\neq j} B_i B_j\!\left(\frac{3}{2L} - \frac{r_{ij,\text{cm}}^2}{4L^2}\right)\rho_{ij,\text{inv}} \\
&\quad + \frac{1}{2}\sum_{i\neq j} Z_i Z_j e^2\,\frac{\operatorname{erf}(r_{ij,\text{cm}}/\sqrt{4L})}{r_{ij,\text{cm}}},
\end{aligned}
$$

where $\tilde{u}_i = \rho_0^{-1}\sum_{j\neq i} B_j \rho_{ij,\text{inv}}$, $t_{3i} = w_{n,i} - w_{p,i}$ ($+1$ for $n$, $-1$ for $p$), $\tilde{\rho}_{3,i} = \sum_{j\neq i} t_{3j}\rho_{ij,\text{inv}}$, and $\phi(u) = (u^2 + \epsilon_u^2)^{(\gamma_{\text{sym}}-1)/2}$ ($\epsilon_u = 5\times 10^{-3}$) is a $C^\infty$-smooth density-power symmetry factor contributing the exact three-body density-gradient force $g_i' \leftarrow g_{\text{sk}}'(\tilde{\rho}_i) + \frac{S_{\text{pot}}}{\rho_0^2}\frac{t_{3i}}{B_i}\phi'(\tilde{u}_i)\tilde{\rho}_{3,i}$ (`eval_sym_dphi_du`, verified against finite differences to $|\Delta F| = 9.24\times 10^{-12}$, $|\Delta v_g| = 1.63\times 10^{-11}$, and GPU $|\Delta H|/H = 2.01\times 10^{-7}$ in Unit Test #34). When `configure_qmd_symmetry_eos` is invoked via `--sym-gamma`, `--md-iso-mev`, or `--esym-mev`, $S_{\text{pot}}$ is solved self-consistently so the full cold symmetry energy $E_{\text{sym}}(\rho) = E_{\text{sym}}^{\text{kin+MDI}}(\rho; C_{\text{md}}, C_{\text{md,iso}}) + S_{\text{pot}}(\rho/\rho_0)^{\gamma_{\text{sym}}}$ hits $E_{\text{sym}}(\rho_0)$ while splitting neutron and proton Landau effective masses ($m_n^* < m_p^*$ for $C_{\text{md,iso}} < 0$; $m_n^* > m_p^*$ for $C_{\text{md,iso}} > 0$) in neutron-rich matter ($\delta > 0$). In terms of per-baryon four-momenta $u_i^\mu = p_i^\mu / B_i = (e_i, \mathbf{u}_i)$ ($s_u = (u_i + u_j)^2 > 0$, $\Delta m_{ij}^2 = \bar{m}_i^2 - \bar{m}_j^2$), $q_{T,ij}^2$ is the exact Lorentz-invariant transverse relative four-momentum squared (`eval_qmd_md_q2_and_grad`), evaluated without `FP32` near-threshold cancellation as:

$$
q_{T,ij}^2 \equiv -(u_i - u_j)^2 + \frac{\bigl[(u_i - u_j)\cdot(u_i + u_j)\bigr]^2}{(u_i + u_j)^2} = (\Delta\mathbf{u}_{ij})^2 - \frac{(\Delta\mathbf{u}_{ij}\cdot\Sigma\mathbf{u}_{ij})\bigl(\Delta\mathbf{u}_{ij}\cdot\Sigma\mathbf{u}_{ij} + 2\Delta m_{ij}^2\bigr)}{(e_i + e_j)^2} + \frac{(\Delta m_{ij}^2)^2(\Sigma\mathbf{u}_{ij})^2}{(e_i + e_j)^2 s_u} \ge 0.
$$

For two uniform Fermi spheres of radius $p_F(u) = \hbar c (3\pi^2 \rho_0 u / 2)^{1/3}$ ($u = \rho_B/\rho_0$, equal nucleon masses $\Delta m^2 = 0 \implies q_{T,12}^2 = p_1^2 + p_2^2 - 2 p_1 p_2\mu - (E_1 - E_2)^2$), 3D quadrature over $(p_1, p_2, \mu)$ (`qmd_cold_pair_md_factor`) yields the cold kinetic + covariant MDI energy per nucleon:

$$
e_{\text{km}}(u) = \frac{3}{p_F^3}\int_0^{p_F} p^2\Bigl(\sqrt{m_N^2 + p^2} - m_N\Bigr)dp + \frac{1}{2}C_{\text{md}}\,u\,\mathcal{F}_{\text{MD}}^{\text{cov}}(u).
$$

Fixing $\rho_0 = 0.160\;\text{fm}^{-3}$, $E/A(\rho_0) - m_N = -16.000\;\text{MeV}$, $P(\rho_0) = 0$, $C_{\text{md}} = -102.0\;\text{MeV}$, and $\Lambda_{\text{md}} = 0.560\;\text{GeV}/c$ (`recalibrate_qmd_skyrme_from_md`) matches the empirical Hama/EDAD1 single-nucleon Dirac optical potential $U_N(\rho_0, p) = A_{\text{sk}} + B_{\text{sk}} + C_{\text{md}}\langle(1 + q_T^2/\Lambda_{\text{md}}^2)^{-1}\rangle$ ($-65.5\;\text{MeV}$ at $p=0 \to 0\;\text{MeV}$ near $E_{\text{kin}} \approx 495\;\text{MeV} \to +10.4\;\text{MeV}$ at $E_{\text{kin}} = 1.0\;\text{GeV}$, $+24.9\;\text{MeV}$ asymptotically), gives relativistic Landau effective mass $m^*(p_F)/E_F = 0.758$ ($m_{\text{NR}}^*(p_F)/m_N = 0.788$), and uniquely determines $(\sigma, B_{\text{sk}}, A_{\text{sk}})$ from $K_0$:

- **`SM` (`md-soft`, $K_0 = 215.0\;\text{MeV}$):** $\sigma = 1.2027,\; A_{\text{sk}} = -176.33\;\text{MeV},\; B_{\text{sk}} = +201.27\;\text{MeV},\; C_{\text{md}} = -102.0\;\text{MeV}$.
- **`HM` (`md-stiff`, $K_0 = 380.0\;\text{MeV}$):** $\sigma = 2.1925,\; A_{\text{sk}} = -24.64\;\text{MeV},\; B_{\text{sk}} = +49.58\;\text{MeV},\; C_{\text{md}} = -102.0\;\text{MeV}$.

### 4.3 Lorentz-Invariant Pair-CM Overlap Density $\rho_{ij,\text{inv}}$ vs. Lab Collision Overlap $\rho_{ij,\text{coll}}$ & Canonical Velocity $\partial V_{\text{LC}}/\partial\mathbf{p}_i$

When `--lorentz-qmd on` is active, each pair distance $\Delta\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$ on an equal-time slice is projected into the two-body center-of-momentum frame ($\boldsymbol{\beta}_{ij} = (\mathbf{p}_i + \mathbf{p}_j)/(E_i + E_j)$, $\gamma_{ij} = (1 - \boldsymbol{\beta}_{ij}^2)^{-1/2}$, clamped at $\beta_{\max}^2 = 0.995$ for numerical safety), carefully distinguishing the **Lorentz-scalar proper overlap density** $\rho_{ij,\text{inv}}$ entering the QMD potential from the **lab-volume-normalized overlap** $\rho_{ij,\text{coll}}$ entering stochastic binary collision probabilities (`eval_qmd_pair_cm_overlap`):

$$
r_{ij,\text{cm}}^2 = \Delta\mathbf{r}_{ij}^2 + \gamma_{ij}^2\bigl(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij}\bigr)^2, \qquad \rho_{ij,\text{inv}} = \frac{1}{(4\pi L)^{3/2}}\exp\!\left(-\frac{r_{ij,\text{cm}}^2}{4L}\right), \qquad \rho_{ij,\text{coll}} = \gamma_{ij}\,\rho_{ij,\text{inv}}.
$$

Because neighbor separations in a moving fluid element are already Lorentz-contracted along $\boldsymbol{\beta}$ ($\Delta r_\parallel = \Delta r_\parallel^*/\gamma$), $r_{ij,\text{cm}}^2 \equiv \Delta\mathbf{r}_{ij}^{*2}$ is exact and $\sum_{j\neq i} B_j \rho_{ij,\text{inv}} = \rho_B^*$ directly recovers the Lorentz-invariant rest-frame baryon density without spurious $\gamma$-inflation, whereas integrating $|\varphi_i|^2|\varphi_j|^2$ over $d^3 x_{\text{lab}} = d^3 x_{\text{cm}}/\gamma_{ij}$ requires $\rho_{ij,\text{coll}} = \gamma_{ij}\rho_{ij,\text{inv}}$ so $\int \rho_{ij,\text{coll}}\,d^3\Delta r_{\text{lab}} \equiv 1$. Because $r_{ij,\text{cm}}^2$ depends explicitly on $\mathbf{p}_i$, Hamilton's equation $\dot{\mathbf{r}}_i = \partial H/\partial\mathbf{p}_i$ acquires an exact canonical velocity shift (`accum_lorentz_canonical_vel`):

$$
\frac{\partial\boldsymbol{\beta}_{ij}}{\partial p_{i,a}} = \frac{\hat{\mathbf{e}}_a - \boldsymbol{\beta}_{ij}\,v_{i,a}^{\text{kin}}}{E_i + E_j}, \qquad
\frac{\partial r_{ij,\text{cm}}^2}{\partial\mathbf{p}_i} = 2\gamma_{ij}^2(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij})\!\left[\gamma_{ij}^2(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij})\!\left(\frac{\partial\boldsymbol{\beta}_{ij}}{\partial\mathbf{p}_i}\right)^{\!\mathsf{T}}\boldsymbol{\beta}_{ij} + \left(\frac{\partial\boldsymbol{\beta}_{ij}}{\partial\mathbf{p}_i}\right)^{\!\mathsf{T}}\Delta\mathbf{r}_{ij}\right],
$$

yielding $\Delta\mathbf{v}_i^{\text{LC}} = -(4L)^{-1}\sum_{j\neq i}(\partial V_{ij}^{\text{LC}}/\partial\rho_{ij,\text{inv}})\rho_{ij,\text{inv}}\partial r_{ij,\text{cm}}^2/\partial\mathbf{p}_i + \partial V_{\text{Coul,LC}}/\partial\mathbf{p}_i$ (verified against 4th-order central finite differences together with $\partial q_{T,ij}^2/\partial\mathbf{p}_i$ to $4.80\times 10^{-11}$). Together with the 2nd-order Strang-split midpoint integrator (`propagate_hamiltonian(dt/2) -> substeps -> propagate_hamiltonian(dt/2)`), this preserves $|\Delta H|/H = 1.06\times 10^{-6}$ in `FP64` (`< 10^{-4}` in `FP32` across full 300-step collisions with reactions).

---

## 5. Quantum Fermionic Antisymmetrization: Slater-Determinant Cholesky Projector & CoMD Exchange

### 5.1 Non-Orthogonal Coherent-State Slater Determinant & Regularized $12\times 12$ Cholesky Subspace Solve

In classical QMD, incoherent Wigner overlap sums $f_i^W = \sum_j W_{ij}$ are not bounded by unity ($f_i^W > 1$) and fail to enforce orthogonality of identical fermions, causing classical Rayleigh–Jeans drift toward $\mathbf{p} \to \mathbf{0}$ ($f(0) \approx 1.4 > 1$) in degenerate Fermi matter.

With `--antisym on`, nucleons carry explicit spin $\sigma_i \in \{-1, +1\}$, partitioning fermions into 4 decoupled spin-isospin sectors $(p\uparrow, p\downarrow, n\uparrow, n\downarrow)$. Within each sector, the antisymmetrized many-body state $|\Psi\rangle = \mathcal{A}\prod_{a=1}^{N_f}|\varphi_a\rangle$ has complex Hermitian coherent-state overlap (Gram) matrix:

$$
B_{ab} = \langle\varphi_a|\varphi_b\rangle = \exp\!\left[-\frac{(\mathbf{r}_a - \mathbf{r}_b)^2}{8 L_P} - \frac{L_P(\mathbf{p}_a - \mathbf{p}_b)^2}{2\hbar^2} + \frac{i}{2\hbar}(\mathbf{r}_a + \mathbf{r}_b)\cdot(\mathbf{p}_b - \mathbf{p}_a)\right].
$$

Note the essential quantum Peierls–Berry phase $\frac{i}{2\hbar}(\mathbf{r}_a + \mathbf{r}_b)\cdot(\mathbf{p}_b - \mathbf{p}_a)$: it encodes the non-commutativity $[\hat{x}, \hat{p}] = i\hbar$ of phase-space translations and makes $B$ strictly positive-definite whenever centroids are distinct. The exact one-body projector onto the occupied fermion subspace is $\hat{\rho}_1 = \sum_{a,b} |\varphi_a\rangle (B^{-1})_{ab}\langle\varphi_b|$ ($\hat{\rho}_1^2 = \hat{\rho}_1$, $\operatorname{Tr}\hat{\rho}_1 = N_f$). For any candidate post-collision state $|\varphi'\rangle$, `eval_wigner_pauli_warp` gathers up to $K \le 12$ nearest identical-$(s, \sigma)$ neighbors in phase-space metric $d^2 = \Delta r^2 / (2 L_P) + 2 L_P \Delta p^2 / \hbar^2 < 9.0$, performs a regularized complex Cholesky factorization $(B + \epsilon I) = \mathbf{L}\mathbf{L}^\dagger$ ($\epsilon = 1.5\times 10^{-4}$), solves $\mathbf{L}\mathbf{y} = \mathbf{b}$ ($b_a = \langle\varphi_a|\varphi'\rangle$) by forward substitution, and returns:

$$
f_{\text{Slater}}(\mathbf{r}', \mathbf{p}'; s, \sigma) = \|\mathbf{y}\|^2 = \mathbf{b}^\dagger(B + \epsilon I)^{-1}\mathbf{b} \in [0, 1].
$$

### 5.2 Dynamical CoMD Fermi-Sea Ground State (Default `--pauli-pot off`) vs. Optional Static Pauli-Potential QMD (`--pauli-pot on`)

At compact $\sigma_r = 0.85\;\text{fm}$, classical QMD trajectories without fermionic restoration suffer Rayleigh–Jeans phase-space clustering. `cuda-cluster-transport` supports two complementary stabilization modes, defaulting in heavy-ion collisions to **dynamical Fermi-sea propagation (`--pauli-pot off`, `g_sur = 4.5 MeV fm^2`)**:

1. **Default Dynamical Fermi-Sea Mode (`--pauli-pot off --antisym on`):**
   - **Why `V_Pauli = OFF` and Calibrated `g_sur = 4.5 MeV fm^2` Are Essential for `90–400 A MeV` Flow:** While a static repulsive Gaussian Pauli potential $V_{\text{Pauli}}$ (or an oversized $g_{\text{sur}} = 18\;\text{MeV}\cdot\text{fm}^2$, which creates a $+37.4\;\text{MeV}$ short-range barrier at $r < 2.69\;\text{fm}$) freezes isolated nuclei, during `90–400 A MeV` semi-central nuclear passage it blasts the thin out-of-plane $y$-axis of the compressed participant almond (`2.5–3x` overly negative $v_2 < 0$). Using $g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$ provides physically calibrated liquid-drop surface tension without unphysical short-range repulsion.
   - **20-Step Relaxed Woods–Saxon + 12-Trial CoMD-Excluded Fermi Sampling + Deconvolved Spin-Resolved Open-Boundary Pauli Blocking:** `QmdEnsemble::init_heavy_ion` relaxes Woods–Saxon nucleon centroids over 20 overdamped steps under Skyrme + normal-ordered $(\nabla\rho_B)^2$ surface ($g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$) + Coulomb forces and samples local Fermi momenta via 12-trial minimum-overlap CoMD rejection (`L_eff = 2 L_P`) subject to per-nucleon binding $E_{\text{kin},i} + U_i \le -E_{\text{sep,min}}$. In open heavy-ion collisions, `eval_wigner_pauli_warp` supplements the $12\times 12$ Slater Cholesky occupation $\|\mathbf{L}^{-1}\mathbf{b}\|^2$ with the deconvolved spin-resolved Wigner occupancy ($n_{\text{top}} \ge 3$) to compensate finite-nucleus Husimi surface smearing, while restricting Step-5 isotropic $4\pi$ CoMD stochastic rotations strictly to identical-$(s,\sigma)$ fermions inside `BoundaryMode::PeriodicBox` so opposite-beam nucleons in open heavy-ion collisions are never isotropically randomized by artificial CoMD rotations.
2. **Optional Covariant Pauli-Potential QMD (`--pauli-pot on`):** Supplements $H_{\text{QMD}}$ with a Wigner-overlap-matched Lorentz-covariant 6D Pauli exchange potential $V_{\text{Pauli}}$ ($V_P^0 = 32.0\;\text{MeV},\; q_0 = \sqrt{2L} = 1.2021\;\text{fm},\; p_0 = \hbar c/q_0 = 0.1642\;\text{GeV}/c$, jointly calibrated with $C_{\text{md}} = -115.0\;\text{MeV},\; \Lambda_{\text{md}} = 0.580\;\text{GeV}/c$) plus the normal-ordered surface-gradient functional:

$$
V_{\text{Pauli}} + V_{\text{surf}} = \frac{V_P^0}{2}\sum_{i \neq j}\delta_{s_i s_j}\delta_{\sigma_i\sigma_j}\exp\!\left(-\frac{r_{ij,\text{cm}}^2}{2 q_0^2} - \frac{q_{T,ij}^2}{2 p_0^2}\right) + \frac{g_{\text{sur}}}{2\rho_0}\sum_{i\neq j} B_i B_j\!\left(\frac{3}{2L} - \frac{r_{ij,\text{cm}}^2}{4L^2}\right)\!\rho_{ij,\text{inv}},
$$

cooled over 80 frictional phase-space steps (`qmd_pqmd_stationary_kmp_gev`, yielding isolated ${}^{197}\text{Au}$ evaporation `0.00 p` over $60\;\text{fm}/c$, Unit Test #30).

### 5.3 Parallel 8-Warp Identical-Fermion CoMD $\det B$-Ascending Exchange Pass (`BoundaryMode::PeriodicBox`, `--pauli-pot off`)

In degenerate periodic Fermi-box simulations (`BoundaryMode::PeriodicBox` with `--pauli-pot off`, e.g. TMEP Zhang $T = 5\;\text{MeV}$ over $t = 120\;\text{fm}/c$), Step 5 of `qmd_collisions_and_decays_kernel` runs an 8-warp parallel Constrained Molecular Dynamics (CoMD, Papa, Maruyama & Bonasera, *Phys. Rev. C* **64** (2001) 024612) fermionic exchange pass strictly restricted to identical `(spin, isospin)` fermions (`ssp[k2] == ssp[k1]`):
1. Whenever an active nucleon $k_1$ exceeds $f_1 > f_{\max} = 0.85$ (the coherent-state nearest-neighbor exchange-hole saturation ceiling $1 - 2^{-3} = 0.875$), its warp selects a spatially close identical-$(s, \sigma)$ partner $k_2$ weighted by $\exp(-r_{12}^2/(4 L_P))\cdot (p_2^2 + 0.01\;\text{GeV}^2)$.
2. A random elastic CM rotation $\hat{\mathbf{n}}'$ is proposed, solved for exact in-medium canonical energy conservation (`solve_qmd_2body_warp`) when MDI is active, and accepted **if and only if** both post-rotation overlaps drop ($f_1' < f_1$, $f_2' < f_2$), ascending $\det B$ (`f0 = 1.093` in Unit Test #22.4) while conserving $(B, Q, E, \mathbf{P})$ to $10^{-15}$. In open heavy-ion collisions (`BoundaryMode::Open`), Step-5 isotropic $4\pi$ rotations are disabled so counter-streaming projectile and target nucleons retain coherent mean-field orbital rotation at low beam energies.

---

## 6. In-Medium Canonical Energy Solver & Analytical Landau-$m^*$ Detailed-Balance Jacobians

### 6.1 Exact Canonical Energy Root-Finding (`solve_qmd_2body_warp`)

In a momentum-dependent potential $V_{\text{int}}(\{\mathbf{r}_k, \mathbf{p}_k\})$, changing a colliding pair's momenta $(\mathbf{p}_1, \mathbf{p}_2) \to (\mathbf{p}_3, \mathbf{p}_4)$ at fixed total momentum $\mathbf{P} = \mathbf{p}_1 + \mathbf{p}_2$ and fixed positions $\{\mathbf{r}_k\}$ changes **all** pairwise MDI (and Maruyama Lorentz-contracted) interactions between $(3, 4)$ and the $N_e - 2$ spectator wavepackets! Let $\Omega_{\text{in}} = E_1 + E_2 + U_{\text{pair+env}}^{\text{in}}$ denote the subset of $H_{\text{QMD}}$ touching the active slots $(k_1, k_2)$. For a given outgoing CM unit direction $\hat{\mathbf{n}}$ and trial CM momentum magnitude $q_f \ge 0$, let $e_3 = \sqrt{m_3^2 + q_f^2}$, $e_4 = \sqrt{m_4^2 + q_f^2}$, $M(q_f) = e_3 + e_4$, $\tilde{E}(q_f) = \sqrt{M(q_f)^2 + \mathbf{P}^2}$, $\boldsymbol{\beta}(q_f) = \mathbf{P}/\tilde{E}(q_f)$, and $\gamma(q_f) = \tilde{E}(q_f)/M(q_f)$. Boosting $(e_3, +q_f\hat{\mathbf{n}})$ and $(e_4, -q_f\hat{\mathbf{n}})$ by $\boldsymbol{\beta}(q_f)$ yields lab momenta:

$$
\mathbf{p}_3(q_f, \hat{\mathbf{n}}) = q_f\hat{\mathbf{n}} + \left[\frac{\gamma - 1}{\beta^2}(\boldsymbol{\beta}\cdot\hat{\mathbf{n}})q_f + \gamma\beta e_3\right]\!\boldsymbol{\beta}, \qquad
\mathbf{p}_4(q_f, \hat{\mathbf{n}}) = \mathbf{P} - \mathbf{p}_3(q_f, \hat{\mathbf{n}}),
$$

guaranteeing $\mathbf{p}_3 + \mathbf{p}_4 \equiv \mathbf{P}$ identically for every trial $q_f$. Warp 0 brackets $f(q_f) \equiv E_3(q_f) + E_4(q_f) + U_{\text{pair+env}}^{\text{out}}(q_f, \hat{\mathbf{n}}) - \Omega_{\text{in}} = 0$ on $[0, q_{\text{hi}}]$ (returning kinematically forbidden `false` if $f(0) > 0$) and converges in $\le 14$ superlinear **Illinois modified regula falsi** iterations to $|f(q_f)| < 10^{-12}\;\text{GeV}$ (`FP64`) / $10^{-6}\;\text{GeV}$ (`FP32`).

### 6.2 Analytical Boost-Anisotropic Phase-Space Jacobian $\mathcal{R}_{\text{jac}}(q_f, \hat{\mathbf{n}})$

Integrating the relativistic Liouville two-body final-state measure against $\delta^{(3)}(\mathbf{P} - \mathbf{p}_3 - \mathbf{p}_4)\,\delta(\Omega_{\text{in}} - \Omega_{\text{out}})$ transforms as:

$$
\int \frac{d^3 p_3}{2 E_3}\frac{d^3 p_4}{2 E_4}\,\delta^{(3)}(\mathbf{P} - \mathbf{p}_3 - \mathbf{p}_4)\,\delta(\Omega_{\text{in}} - \Omega_{\text{out}}) = \frac{1}{4}\int d\Omega_{\hat{\mathbf{n}}}\,\frac{q_f}{M(q_f)}\,\mathcal{R}_{\text{jac}}(q_f, \hat{\mathbf{n}}),
$$

where differentiating the Lorentz boost transformation with respect to $q_f$ at fixed $(\mathbf{P}, \hat{\mathbf{n}})$ gives the exact analytical vector derivative $\mathbf{g}(q_f, \hat{\mathbf{n}}) \equiv \partial\mathbf{p}_3/\partial q_f = -\partial\mathbf{p}_4/\partial q_f$:

$$
\mathbf{g}(q_f, \hat{\mathbf{n}}) = \hat{\mathbf{n}} + \left[\frac{(\gamma - 1)(\hat{\mathbf{n}}\cdot\mathbf{P})}{P^2} - \frac{q_f M'(q_f)(\hat{\mathbf{n}}\cdot\mathbf{P})}{\tilde{E} M(\tilde{E} + M)} + \frac{q_f(e_4 - e_3)}{2 e_3 e_4 M}\right]\mathbf{P}, \qquad M'(q_f) = q_f\!\left(\frac{1}{e_3} + \frac{1}{e_4}\right),
$$

and therefore:

$$
\frac{\partial(E_3 + E_4)}{\partial q_f} = \left(\frac{\mathbf{p}_3}{E_3} - \frac{\mathbf{p}_4}{E_4}\right)\cdot\mathbf{g}, \qquad
\mathcal{R}_{\text{jac}}(q_f, \hat{\mathbf{n}}) = \frac{\partial(E_3 + E_4)/\partial q_f}{\partial(E_3 + E_4)/\partial q_f + \bigl(\nabla_{\mathbf{p}_3} U_{\text{out}} - \nabla_{\mathbf{p}_4} U_{\text{out}}\bigr)\cdot\mathbf{g}}.
$$

- **Pair Rest Frame ($\mathbf{P} = \mathbf{0}$) in Symmetric & Asymmetric Matter ($m_n^* \neq m_p^*$):** $\mathbf{g} = \hat{\mathbf{n}}$, $\partial(E_3+E_4)/\partial q_f = 2 q_f / E$, $\partial(E_3+E_4+U_{\text{out}})/\partial q_f = q_f(1/m_3^* + 1/m_4^*)$, so $(q_f/q_{\text{vac}})\,\mathcal{R}_{\text{jac}} \to (\mu_{34}^*/\mu_{34})^2 \approx 0.49\text{--}0.73$. When Lane isovector MDI (`--md-iso-mev`, $C_{\text{md,iso}} \neq 0$) is active in neutron-rich matter ($\delta > 0$), `solve_qmd_2body_momenta` and `solve_qmd_2body_warp` automatically split $\mathcal{R}_{\text{jac}}(nn)$ vs. $\mathcal{R}_{\text{jac}}(pp)$ (`dJac_np = 0.085`, matching finite differences to $< 10^{-9}$ in Unit Test #34), transmitting $m_n^* \neq m_p^*$ directly into $NN \leftrightarrow N\Delta$ threshold phase space and $\pi^-/\pi^+$ ratios!
- **Boosted Pair ($\mathbf{P} \neq \mathbf{0}$):** $\mathcal{R}_{\text{jac}}(q_f, \hat{\mathbf{n}})$ carries genuine directional anisotropy between $\hat{\mathbf{n}} \parallel \mathbf{P}$ and $\hat{\mathbf{n}} \perp \mathbf{P}$ because $U_{\text{MDI}}(|\mathbf{p}_3 - \mathbf{p}_k|)$ depends on each particle's momentum relative to the surrounding nuclear medium rather than on a Lorentz scalar. Unit Test #27 verifies this analytical expression against 4th-order central finite differences to $1.27\times 10^{-11}$.
- **Two-Stage Majorant + von Neumann Thinning:** Stage A proposes candidate collisions using a channel-symmetric strict upper-bound majorant $w^{\text{maj}}(\sqrt{s_{\text{sym}}})$ ($c_{\text{jac,max}} = 1.45$); Stage B solves $(q_f, \hat{\mathbf{n}})$ and accepts with probability $w^{\text{med}}(q_f, \hat{\mathbf{n}}) / w^{\text{maj}} \le 1$, enforcing exact microscopic reversibility across $2\to 2$ elastic, 62 $2\leftrightarrow 2$ inelastic, $2\to 1$ resonance formation, and $1\to 2$ resonance decay channels.

---

## 7. Hybrid Coarse-Grained Hydrodynamic Freeze-Out (`HCGF`): Complete Theoretical Formulation & GPU Layout

### 7.0 Why `HCGF` Is a Distinct Theoretical Paradigm Compared to Existing Cluster Models

| Physical / Algorithmic Property | Phase-Space / Wigner Coalescence | MST / SACA Fragment Recognition | Few-Body Catalysis Transport | Standard Fluid Hydro + Cooper–Frye | **QMD + 24+6-Field `HCGF` (This Work)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Compression & expansion evolution** | Microscopic transport | Microscopic QMD | Microscopic transport | Local-equilibrium fluid PDE | **Non-equilibrium $N$-body AS-QMD (zero fluid PDE)** |
| **Free cluster-size parameters** | Coalescence radii $(r_0, p_0)$ per $A$ | Cutoffs $(R_{\text{clus}}, P_{\text{clus}}, t_{\text{cut}})$ | Multi-body catalysis cross sections | $T_{\text{fr}}$ or $\varepsilon_{\text{fr}}$ | **Single proper density $n_{\text{fr}}$ (zero per-$A$ tuning)** |
| **Quantum spin, binding & excited levels** | Static ground-state Wigner wavefunctions | Classical $N$-body binding only | Typically $A \le 3, 4$ ground states | Thermal HRG pole masses | **Quantum FD/BE HRG + 43 continuum $A \le 6$ levels** |
| **3+1D causal freeze-out geometry** | Global $t_{\text{cut}}$ or last collision | Isochronous asymptotic $t_{\text{cut}}$ | Continuous kinetic decoupling | 4D isosurface (Landau frame) | **4D Cornelius $n_{B,E}(t,\mathbf{x}) = n_{\text{fr}}$ (baryon Eckart frame)** |
| **Non-equilibrium viscous shear on $A \ge 2$** | Inherited from nucleon coordinates | Inherited from centroids | Microscopic scattering | Linear Grad / Chapman–Enskog $\delta f$ | **Jacobi-orthogonal $\det\mathbf{\Lambda}=1$ Pratt–Torrieri** |
| **Global $(B, Q, E, \mathbf{P})$ conservation** | Violated without ad-hoc depletion | Exact on centroids | Exact per collision | Surface flux only (no corona) | **4D Gauss + $2\times 2$ $(\lambda_\pm)$ + self-adjoint CIC halo** |

In `HCGF`, all $M_{\text{ev}}$ collision events evolve strictly microscopically under the $N$-body momentum-dependent QMD Hamiltonian from $t = 0$ to $t = t_{\max}$. At intervals $\Delta t_{\text{CG}} = k_{\text{fo}}\Delta t$, the GPU coarse-grains the ensemble onto an open 3D Cartesian grid (`N_cells = N_x N_y N_z`, cell volume $\Delta V = \Delta x\,\Delta y\,\Delta z$) via the 8-node trilinear Cloud-in-Cell (CIC) operator $W_{\text{CIC}}(\mathbf{x}_c - \mathbf{r}_i) = \prod_{a\in\{x,y,z\}}\max(0, 1 - |x_{c,a}-r_{i,a}|/\Delta x_a)$ ($\sum_{m=0}^7 W_{\text{CIC}}(\mathbf{x}_{c_{8,i}[m]} - \mathbf{r}_i) \equiv 1$), optionally filtered by $N_{\text{sm}}$ separable 3-axis binomial passes $\mathcal{S} = \mathcal{S}_z\mathcal{S}_y\mathcal{S}_x$ (`[1/4, 1/2, 1/4]` with column-stochastic Neumann boundaries preserving $\sum_c (\mathcal{S}\phi)_c \equiv \sum_c \phi_c$).

#### Complete 24+14-Channel `HCGF` Memory Layout (`HcgfGridSnapshot` & 88-Byte `HcgfTmunuHeader`, `magic = 0x46474348` `"HCGF"`)

| Channel Index | Symbol / C++ Field | Units | Exact Definition in `deposit_qmd_hcgf_cic_kernel` & `finalize_qmd_hcgf_kernel` |
| :--- | :--- | :--- | :--- |
| **`0`** | $T_B^{00}$ (`fields[0]`) | $\text{GeV/fm}^3$ | $T_{\text{qp}}^{00} + (\mathcal{V}_{\text{int}}^* + P_{\text{int}}^*)u_E^0 u_E^0 - P_{\text{int}}^*$ |
| **`1..3`** | $T_B^{0x}, T_B^{0y}, T_B^{0z}$ (`fields[1..3]`) | $\text{GeV/fm}^3$ | $T_{\text{qp}}^{0i} + (\mathcal{V}_{\text{int}}^* + P_{\text{int}}^*)u_E^0 u_E^i$ |
| **`4..9`** | $T_B^{xx,xy,xz,yy,yz,zz}$ (`fields[4..9]`) | $\text{GeV/fm}^3$ | $T_{\text{qp}}^{ij} + (\mathcal{V}_{\text{int}}^* + P_{\text{int}}^*)u_E^i u_E^j + P_{\text{int}}^*\delta^{ij}$ |
| **`10..13`** | $J_B^0, J_B^x, J_B^y, J_B^z$ (`fields[10..13]`) | $\text{fm}^{-3}$ | $(M_{\text{ev}}\Delta V)^{-1}\sum_{e,i\in B_e} B_i(1, \mathbf{v}_{g,i})W_{\text{CIC}}$ |
| **`14..17`** | $J_{Q,B}^0, J_{Q,B}^x, J_{Q,B}^y, J_{Q,B}^z$ (`fields[14..17]`) | $\text{fm}^{-3}$ | $(M_{\text{ev}}\Delta V)^{-1}\sum_{e,i\in B_e} Q_{\text{eff},i}(1, \mathbf{v}_{g,i})W_{\text{CIC}}$ |
| **`18..20`** | $\varepsilon_E, P_E, n_{B,E}$ (`fields[18..20]`) | $\text{GeV/fm}^3, \text{fm}^{-3}$ | Sub-cell-deconvolved vertex Eckart $T'^{00}_B$, $\frac{1}{3}\operatorname{Tr}(T'^{kl}_B)$, proper density $J_B^0/\gamma_E$ |
| **`21..23`** | $v_E^x, v_E^y, v_E^z$ (`fields[21..23]`) | $c$ | Local baryon Eckart 3-velocity $\mathbf{J}_B / J_B^0$ ($|\mathbf{v}_E| \le 0.9995\,c$) |
| **`24..29`** | $P_{\text{qp}}^{*xx,xy,xz,yy,yz,zz}$ (`pkin_eckart[0..5]`) | $\text{GeV/fm}^3$ | Sub-cell-deconvolved vertex Eckart rest-frame kinetic+MDI shear tensor $T'^{kl}_{\text{qp}} - \Delta P_{\text{grad}}^{*kl}$ |
| **`30..33`** | $J_{q\pi}^0, J_{q\pi}^x, J_{q\pi}^y, J_{q\pi}^z$ (`qpi_j[0..3]`) | $\text{fm}^{-3}$ | Conserved quasi-pion ($\pi^{\pm,0} + \Delta$) number 4-current $(M_{\text{ev}}\Delta V)^{-1}\sum_{e,i\in \pi_e\cup\Delta_e}(1,\mathbf{v}_i)W_{\text{CIC}}$ |
| **`34..37`** | $J_{Q,q\pi}^0, J_{Q,q\pi}^x, J_{Q,q\pi}^y, J_{Q,q\pi}^z$ (`qpi_jq[0..3]`) | $\text{fm}^{-3}$ | Quasi-pion Clebsch–Gordan electric-charge 4-current $(M_{\text{ev}}\Delta V)^{-1}\sum_{e,i\in \pi_e\cup\Delta_e}Q_{q\pi,i}(1,\mathbf{v}_i)W_{\text{CIC}}$ |

- **Exact Baryon-Core vs. Quasi-Pion Charge Partitioning ($\partial_\mu(J_{Q,B}^\mu + J_{Q,q\pi}^\mu) \equiv 0$ Closure):**
  Any un-decayed $\Delta(1232)$ resonance present inside dense matter deposits its conserved ground-state nucleon core energy $E_{\text{gs},i} = \sqrt{m_N^2 + \mathbf{p}_i^2}$ and exact isospin-$\frac{3}{2} \to \frac{1}{2}\otimes 1$ Clebsch–Gordan nucleon electric charge into the baryonic `HCGF` currents, while simultaneously depositing $N_{q\pi} = 1$ and its complementary Clebsch–Gordan pion charge into $(J_{q\pi}^\mu, J_{Q,q\pi}^\mu)$ alongside free pions ($Q_{q\pi,\pi} = Q_\pi$):
  $$
  Q_{\text{eff},\Delta} = \frac{1 + Q_\Delta}{3} \in \left\{0\;(\Delta^-),\; \frac{1}{3}\;(\Delta^0),\; \frac{2}{3}\;(\Delta^+),\; 1\;(\Delta^{++})\right\}, \qquad Q_{q\pi,\Delta} = Q_\Delta - Q_{\text{eff},\Delta} = \frac{2 Q_\Delta - 1}{3},
  $$
  matching $\Delta^{++}\to p\pi^+$, $\Delta^+\to \frac{2}{3}p\pi^0 + \frac{1}{3}n\pi^+$, $\Delta^0\to \frac{1}{3}p\pi^- + \frac{2}{3}n\pi^0$, and $\Delta^-\to n\pi^-$. Because $Q_{\text{eff},\Delta} + Q_{q\pi,\Delta} \equiv Q_\Delta$, total electric charge $J_{Q,B}^\mu + J_{Q,q\pi}^\mu$ is strictly conserved across every $NN \leftrightarrow N\Delta$ and $\pi N \leftrightarrow \Delta$ reaction and across the 4D Cooper–Frye hypersurface (`--cf-pions on`).

### 7.1 Continuity Equation & Why Effective-Mass Group Velocity $\mathbf{v}_{g,i}$ Must Enter All Currents

Consider the $M_{\text{ev}}$-event QMD baryon ensemble coarse-grained onto a 3D Eulerian grid of cell volume $\Delta V = \Delta x\,\Delta y\,\Delta z$ via 8-corner trilinear Cloud-in-Cell weights $W_{\text{CIC}}(\mathbf{x} - \mathbf{r}_i(t))$. Differentiating the lab baryon density $J_B^0(t,\mathbf{x}) = (M_{\text{ev}}\Delta V)^{-1}\sum_{e, i\in B_e} B_i W_{\text{CIC}}(\mathbf{x} - \mathbf{r}_i(t))$ with respect to time using $\dot{\mathbf{r}}_i = \mathbf{v}_{g,i} = \partial H_{\text{QMD}}/\partial\mathbf{p}_i = \mathbf{p}_i/E_i + \partial V_{\text{int}}/\partial\mathbf{p}_i$:

$$
\frac{\partial J_B^0}{\partial t} = -\nabla_{\mathbf{x}}\cdot\!\left[\frac{1}{M_{\text{ev}}\Delta V}\sum_{e, i\in B_e} B_i\,\mathbf{v}_{g,i}\,W_{\text{CIC}}(\mathbf{x} - \mathbf{r}_i(t))\right] \equiv -\nabla_{\mathbf{x}}\cdot\mathbf{J}_B!
$$

> [!IMPORTANT]
> If one constructed $\mathbf{J}_B$ or $T^{\mu\nu}$ from the bare free velocity $\mathbf{p}_i / E_i$ instead of the canonical effective-mass group velocity $\mathbf{v}_{g,i} = \mathbf{p}_i/E_i + \partial V_{\text{int}}/\partial\mathbf{p}_i$ (`m*/m = 0.70` $\implies v_g \approx 1.43\,p/E$ near $p_F$!), **both** the baryon continuity equation $\partial_\mu J_B^\mu = 0$ (and hence 4D Gauss conservation across the Cornelius freeze-out surface!) **and** the momentum-flux pressure/shear tensor would be underestimated by $\sim 30\text{--}35\%$! Therefore `deposit_qmd_hcgf_cic_kernel` (`include/sim/qmd_ensemble.cuh`) deposits $\mathbf{v}_{g,i}$ for **all** baryons ($p, n, \Delta$, and any composite baryons).

### 7.2 Symmetric Quasiparticle Tensor $T_{\text{qp}}^{\mu\nu}$ and Covariant Virial Interaction Tensor $T_{\text{int}}^{\mu\nu}$

Integrating the symmetrized worldline momentum flux $\frac{1}{2}(p_i^\mu u_{g,i}^\nu + u_{g,i}^\mu p_i^\nu)$ yields the symmetric 10-component quasiparticle tensor:

$$
T_{\text{qp}}^{\mu\nu}(\mathbf{x}) = \frac{1}{M_{\text{ev}}\Delta V}\sum_{e, i\in B_e} W_{\text{CIC}}(\mathbf{x} - \mathbf{r}_i)
\begin{pmatrix}
E_{\text{gs},i} & \tfrac{1}{2}(\mathbf{p}_i + E_{\text{gs},i}\mathbf{v}_{g,i})^{\mathsf{T}} \\[4pt]
\tfrac{1}{2}(\mathbf{p}_i + E_{\text{gs},i}\mathbf{v}_{g,i}) & \tfrac{1}{2}(\mathbf{p}_i\otimes\mathbf{v}_{g,i} + \mathbf{v}_{g,i}\otimes\mathbf{p}_i)
\end{pmatrix}.
$$

Now differentiate the canonical momentum density $\Pi^k(\mathbf{x}) = (M_{\text{ev}}\Delta V)^{-1}\sum_{e,i} p_i^k W_{\text{CIC}}(\mathbf{x} - \mathbf{r}_i(t))$:

$$
\frac{\partial \Pi^k}{\partial t} = -\nabla_l\!\left[\frac{1}{M_{\text{ev}}\Delta V}\sum_{e,i} p_i^k v_{g,i}^l W_{\text{CIC}}\right] - \frac{1}{M_{\text{ev}}\Delta V}\sum_{e,i} \frac{\partial V_{\text{int}}}{\partial r_i^k} W_{\text{CIC}}.
$$

Notice how clean the thermodynamic separation is in the local Eckart rest frame:
1. Under an adiabatic isotropic volume scaling $V \to (1 + \lambda)V$ ($\mathbf{r}_i^* \to (1 + \lambda)^{1/3}\mathbf{r}_i^*$, $\mathbf{p}_i^* \to (1 + \lambda)^{-1/3}\mathbf{p}_i^*$, $n_{B,E} \to (1 - \lambda)n_{B,E}$), the total thermodynamic pressure is $P_E = -\partial E_{\text{tot}}^*/\partial V = n_{B,E}^2\,\partial(E^*/B)/\partial n_{B,E}$.
2. The momentum-scaling variation $-\frac{1}{3 V}\sum_i \mathbf{p}_i^*\cdot\bigl(\mathbf{p}_i^*/E_i^* + \partial V_{\text{int}}/\partial\mathbf{p}_i^*\bigr) = \frac{1}{3}\sum_i \mathbf{p}_i^*\cdot\mathbf{v}_{g,i}^*$ **is ALREADY equal to $\frac{1}{3}\operatorname{Tr}(T_{\text{qp}}^{*kl})$** (including the effective-mass enhancement $P_{\text{qp}}^*/P_{\text{free}}^* = 1.515$ at $\rho_0$!).
3. The remaining coordinate-scaling variation at fixed momenta $-\frac{1}{3 V}\sum_i \mathbf{r}_i^*\cdot\partial V_{\text{int}}/\partial\mathbf{r}_i^*$ equals $n_{B,E}^2 (\partial \bar{v}_{\text{nuc}}^*/\partial n_{B,E})|_{\mathbf{p}^*}$:
   - Two-body density terms ($\propto \rho_{ij}$: two-body Skyrme $A_{\text{sk}}$, symmetry $S_{\text{pot}}$, and the spatial $\rho_{ij}$ factor of Hama MDI!) are homogeneous of degree $1$ in $n_{B,E}$ at fixed $\mathbf{p}^*$, contributing $+1 \cdot n_{B,E}\,\bar{v}_{2\text{-body}}^*$;
   - The three-body/density-dependent Skyrme term $\frac{B_{\text{sk}}}{\sigma + 1} u^\sigma$ is homogeneous of degree $\sigma$ in $n_{B,E}$, contributing $+\sigma \cdot n_{B,E}\frac{B_{\text{sk}}}{\sigma + 1} u^\sigma = n_{B,E}\bar{v}_\sigma^* + \frac{\sigma - 1}{\sigma + 1} B_{\text{sk}}\rho_0 u^{\sigma + 1}$.
   Summing both pieces gives the exact closed-form rest-frame interaction energy density $\mathcal{V}_{\text{int}}^*$ and virial interaction pressure $P_{\text{int}}^*$:

$$
\mathcal{V}_{\text{int}}^* = n_{B,E}\,\bar{v}_{\text{nuc}}^*, \qquad
P_{\text{int}}^* = n_{B,E}\,\bar{v}_{\text{nuc}}^* + \frac{\sigma - 1}{\sigma + 1}\,B_{\text{sk}}\rho_0\!\left(\frac{n_{B,E}}{\rho_0}\right)^{\!\sigma + 1} + (\gamma_{\text{sym}} - 1)\,S_{\text{pot}}\rho_0\!\left(\frac{n_{B,E}}{\rho_0}\right)^{\!\gamma_{\text{sym}}+1}(1 - 2 Y_p)^2, \qquad
T_{\text{int}}^{\mu\nu} = \bigl(\mathcal{V}_{\text{int}}^* + P_{\text{int}}^*\bigr)u_E^\mu u_E^\nu - P_{\text{int}}^*\,\eta^{\mu\nu}.
$$

At cold nuclear saturation ($n_{B,E} = \rho_0, T = 0$), Unit Test #32 confirms $P_{\text{qp}}^* = +0.0035\;\text{GeV/fm}^3$, $P_{\text{int}}^* = -0.0034\;\text{GeV/fm}^3$, and total pressure $P_E = P_{\text{qp}}^* + P_{\text{int}}^* = 0.0001\;\text{GeV/fm}^3 \approx 0$!

### 7.3 Why the Landau Formula Fails in the Eckart Frame — and Why Vertex Boosting Prevents Jensen Heating

- **Eckart vs. Landau Frame:** The Eckart four-velocity $u_E^\mu = \gamma_E(1, \mathbf{v}_E)$ is defined by zero baryon drift $\mathbf{v}_E = \mathbf{J}_B / J_B^0$ ($n_{B,E} = J_B^0 / \gamma_E$). Because $\mathbf{p}_i \neq E_{\text{gs},i}\mathbf{v}_{g,i}$ in an MDI medium, the Eckart rest-frame energy-momentum flux $T'^{0k}_B = q^k \neq 0$ does **not** vanish. Evaluating the quadratic contraction $\sqrt{u_{E,\mu} T_B^{\mu\alpha} T_{B,\alpha\nu} u_E^\nu} = \sqrt{(T'^{00}_B)^2 - |\mathbf{q}|^2}$ (which equals $\varepsilon$ **only** in the Landau frame where $\mathbf{q} = \mathbf{0}$) mixes heat flux into $\varepsilon_E$. Instead, `hcgf_detail::boost_tensor_to_rest_frame` (`include/sim/hcgf_io.cuh`) performs the explicit $4\times 4$ Lorentz transformation $\Lambda^\alpha{}_\mu(-\mathbf{v}_E)$ on $T_B^{\mu\nu}$:
  $$
  T'^{\alpha\beta}_B = \Lambda^\alpha{}_\mu(-\mathbf{v}_E)\,\Lambda^\beta{}_\nu(-\mathbf{v}_E)\,T_B^{\mu\nu}, \qquad
  \varepsilon_E \equiv T'^{00}_B, \qquad
  P_{\text{qp}}^{*kl} \equiv T'^{kl}_{\text{qp}}, \qquad
  P_E \equiv \tfrac{1}{3}\operatorname{Tr}(T'^{kl}_B).
  $$
- **Eliminating 16-Corner Jensen Discretization Heating on 4D Cornelius Patches:** Across the 16 spacetime vertices of a 4D hypercube $\Delta t \times \Delta x^3$ straddling a sheared blast wave, $\mathbf{v}_E$ varies across corners. Because lab-frame $T_B^{\mu\nu} \approx w u_E^\mu u_E^\nu - P\eta^{\mu\nu}$ is **quadratic** in $u_E^\mu$, linearly interpolating lab $T_B^{\mu\nu}$ to a patch centroid $\bar{x}^\mu$ and boosting *afterward* injects a spurious positive-semidefinite velocity-covariance tensor $+w\,\operatorname{Cov}_{16}(u_E^\alpha, u_E^\beta)$ (Jensen's inequality), artificially heating patches by $\sim +1.9\;\text{MeV}$ and double-counting velocity-gradient shear in $P_{\text{qp}}^{*kl}$! Boosting $T_B^{\mu\nu} \to (\varepsilon_E, P_{\text{qp}}^{*kl})$ at **every 4D grid vertex first** (`finalize_qmd_hcgf_kernel`) and interpolating vertex-frame $\varepsilon_E / n_{B,E}$ and $P_{\text{qp}}^{*kl}$ onto Cornelius patches eliminates this discretization artifact completely.
- **Coarse-Grained Homogeneous Mean-Field Potential Floor $v_{\text{mf}}^{\text{coarse}}(n_{B,E}, \delta, e_{\text{kin}}^*)$ Avoiding Intra-Event Cluster Binding Double-Counting (`finalize_qmd_hcgf_kernel`):** At low beam energies ($90\text{--}250\,A\;\text{MeV}$), individual QMD events fragment into compact sub-grid droplets whose intra-event microscopic pair density $\tilde{\rho}_i \sim (0.5\text{--}1.0)\rho_0$ remains deep ($v_{\text{nuc},i} \approx -25\text{ to }-40\;\text{MeV}/A$) even when the $M_{\text{ev}}$-ensemble-averaged Eulerian density reaches the freeze-out surface $n_{B,E} = n_{\text{fr}} = 0.020\;\text{fm}^{-3} = \rho_0/8$ (where the homogeneous nuclear mean field at $n_{\text{fr}}$ is only $v_{\text{mf}}^{\text{coarse}}(n_{\text{fr}}) \approx -3\;\text{MeV}/A$). Feeding raw intra-droplet $v_{\text{nuc},i}$ into $e_{\text{th}} = \varepsilon_E/n_{B,E} - \bar{m}_N$ would **double-count** cluster internal binding already represented explicitly by the vacuum cluster mass defects $b_a$ ($B_\alpha = 28.3\;\text{MeV}$) inside `invert_local_cluster_eos`, driving $T_{\text{fr}} \to T_{\min}$ and artificially condensing baryons into ${}^4\text{He}$. Therefore, `finalize_qmd_hcgf_kernel` keeps the exact microscopic $\bar{v}_{\text{nuc}}^*$ in the conserved lab tensor $T_B^{\mu\nu}$ (`fields[0..9]`, preserving $\int T_B^{00}\,d^3x \equiv H_{\text{QMD}}$), while bounding the thermodynamic potential entering $\varepsilon_E$ (`fields[18]`) from below by the homogeneous nuclear-matter potential $v_{\text{mf}}^{\text{coarse}}(n_{B,E}, \delta, e_{\text{kin}}^*)$ at the coarse-grained density $u = n_{B,E}/\rho_0$ ($\bar{v}_{\text{eff}}^* = \max(\bar{v}_{\text{nuc}}^*, v_{\text{mf}}^{\text{coarse}})$), cleanly separating sub-grid cluster binding from the thermal excitation energy $e_{\text{th}}$!
- **Exact 2nd-Order CIC Tent ($\sigma_{\text{CIC}}^2 = \Delta x^2 / 6$) Sub-Cell Hubble Velocity-Gradient Deconvolution (`--subcell-deconv on`, `deconvolve_qmd_hcgf_subcell_grad_kernel`):** Even at a single grid vertex $\mathbf{x}_c$, trilinear CIC deposition integrates wavepackets over the 1D tent profile $\Lambda(\xi_a/\Delta x_a) = \max(0, 1 - |\xi_a|/\Delta x_a)$, whose spatial variance is $\sigma_{\text{CIC},a}^2 = \int_{-\Delta x_a}^{\Delta x_a} \xi_a^2\Lambda(\xi_a/\Delta x_a)\,d\xi_a / \Delta x_a = \Delta x_a^2 / 6$. In an expanding Hubble/blast-wave flow $u_E^\mu(\mathbf{x})$, boosting the spatial four-velocity gradient into the local Eckart rest frame gives $D_{ia}^* = \Lambda^i{}_\mu(-\mathbf{v}_E)\,\partial_a u_E^\mu$, which injects artificial $\mathcal{O}(\Delta x^2)$ sub-cell velocity dispersion into the coarse-grained kinetic tensor:
  $$
  \Delta P_{\text{grad}}^{*ij} = n_{B,E}\bar{m}_N\sum_{a\in\{x,y,z\}}\frac{\Delta x_a^2}{6}\,D_{ia}^* D_{ja}^*, \qquad
  \Delta\varepsilon_{\text{grad}}^* = \frac{1}{2}\operatorname{Tr}\!\bigl(\Delta\mathbf{P}_{\text{grad}}^*\bigr), \qquad
  \Delta P_{\text{grad}}^* = \frac{1}{3}\operatorname{Tr}\!\bigl(\Delta\mathbf{P}_{\text{grad}}^*\bigr).
  $$
  `eval_subcell_grad_deconv_cell` (`include/sim/hcgf_io.cuh`) evaluates centered finite differences of $u_E^\mu$ across interior neighbors satisfying $n_{B,E}(\text{nbr}) \ge 0.25\,n_{B,E}(c)$ (guarding vacuum cliffs so surface density cutoffs never inject spurious boundary derivatives) and subtracts $(\Delta\varepsilon_{\text{grad}}^*, \Delta P_{\text{grad}}^*, \Delta\mathbf{P}_{\text{grad}}^*)$ (capped at $45\%$ of $\operatorname{Tr}\mathbf{P}_{\text{qp}}^*$), removing artificial grid-broadening heat in rapid relativistic expansions (Unit Test #34).

---

## 8. 4D Cornelius Marching-Hypercube, Low-Energy Outward Quadrature vs. Signed Sampling & Pratt–Torrieri Shear

### 8.1 Exact 4D Cornelius Marching-Hypercube Topology (`include/sim/cooper_frye_hypersurface.cuh`)

Between consecutive `HCGF` snapshots $s_0(t_n)$ and $s_1(t_{n+1})$ for $t \ge t_{\text{start}}$, `cornelius_find_surface_4d` (`CorneliusTopology4D`) extracts the exact piecewise-multilinear 3-manifold $f(t,\mathbf{x}) \equiv n_{B,E}(t,\mathbf{x}) - n_{\text{fr}} = 0$ ($n_{\text{fr}} = \rho_0/8 = 0.020\;\text{fm}^{-3}$) inside every 4D hypercube $[t_n, t_{n+1}] \times [x_i, x_{i+1}] \times [y_j, y_{j+1}] \times [z_k, z_{k+1}]$:
1. **Stage 1 — 32 1D Hypercube Edges:** Linear root crossings $\xi_e^a = \operatorname{clamp}[f_{v_0} / (f_{v_0} - f_{v_1}), 0, 1]$ along axis $a \in \{0,1,2,3\}$ whenever $\operatorname{sgn}(f_{v_0}) \neq \operatorname{sgn}(f_{v_1})$ (early-exiting if all 16 corners are $\ge 0$ or all $< 0$).
2. **Stage 2 — 24 2D Square Faces + Hyperbolic Saddle Disambiguation:** Connects 2 crossings into 1 oriented segment, or resolves 4-crossing ambiguous saddles via the 4-corner mean $\bar{f}_{\text{sq}} = \frac{1}{4}(f_{00}+f_{10}+f_{01}+f_{11})$ (`(f_mid >= 0) == (f_00 >= 0)` connects $(0,0)\leftrightarrow(1,1)$, else $(1,0)\leftrightarrow(0,1)$), orienting every segment relative to a dilute vertex ($f_{v_{\text{dil}}} < 0$) via the 4D permutation parity sign $\epsilon(d_{\text{fix}}, d_q, d_1, d_2)$.
3. **Stage 3 — 8 3D Boundary Cubes:** Chains oriented 2D segments head-to-tail into closed 3D polygon loops; when $\ge 2$ loops appear on one cube, tests the 8-corner mean $\bar{f}_{\text{cube}} = \frac{1}{8}\sum_{m=0}^7 f_{c_m}$ to distinguish a connected 3D neck from two separate sheets, computing each polygon's exact area-weighted triangle-fan 4D centroid $P_{0,p}^\mu$.
4. **Stage 4 — 4D Polyhedra, Hodge-Dual Normal $d\Sigma_\mu$, Spacelike $t_{\max}$ Cap & Eckart Rest-Frame Normal Boost:** Groups connected 3D polygons sharing 2D segments via union-find (disambiguated by $\bar{f}_{4\text{D}} = \frac{1}{16}\sum_{b=0}^{15} f_b$ into up to 8 disconnected patches per hypercube) and sums two-pass refined 4-simplices $(C, P_{0,p}, P_{1,pk}, P_{2,pk})$ via the 4D Levi-Civita Hodge dual:
   $$
   d\Sigma_\mu = \Delta V_{\text{4D},\mu}\sum_{p,k}\frac{(-1)^\mu}{6}\,\epsilon_{\mu\alpha\beta\gamma}\,(P_{0,p} - C)^\alpha (P_{1,pk} - C)^\beta (P_{2,pk} - C)^\gamma.
   $$
   At $t = t_{\max}$, any remaining dense cells $n_{B,E}(t_{\max},\mathbf{x}) \ge n_{\text{fr}}$ are closed by spacelike cap elements $d\Sigma_\mu = (\Delta V, \mathbf{0})$ (`finalize_cap`). For each patch, `boost_covariant_dsigma_to_lrf` boosts $d\Sigma_\mu$ into the local Eckart rest frame:
   $$
   d\Sigma_0^* = u_E^\mu d\Sigma_\mu = \gamma_E(d\Sigma_0 + \mathbf{v}_E\cdot d\boldsymbol{\Sigma}), \qquad
   d\boldsymbol{\Sigma}^* = d\boldsymbol{\Sigma} + \mathbf{v}_E\gamma_E\!\left[d\Sigma_0 + \frac{\gamma_E}{\gamma_E + 1}(\mathbf{v}_E\cdot d\boldsymbol{\Sigma})\right],
   $$
   so that $p^\mu d\Sigma_\mu \equiv E^* d\Sigma_0^* + \mathbf{p}^*\cdot d\boldsymbol{\Sigma}^*$ holds identically, while clamping $Y_p$ inside a symmetric window around $Y_{p,\text{LRF}} = (u_{E,\mu}J_{Q,B}^\mu)/n_{B,E}$ so diffusive Coulomb charge currents never bias net surface charge.

### 8.2 Nested $2\times 2$ Damped Newton–Raphson / Illinois $A \le 6$ Quantum HRG Inverter (`ThermalBaseLut`)

On each patch, `invert_local_cluster_eos` (`include/sim/freezeout_clusters.cuh`) maps $(n_{B,E}, Y_p, e_{\text{th}} = \varepsilon_E/n_{B,E} - [Y_p m_p + (1-Y_p)m_n])$ onto grand-canonical equilibrium $\{n_a^{\text{eq}}(T_{\text{fr}}, \mu_B, \mu_Q)\}$ across all 51 baryonic species ($A = 1\dots 6$, 8 ground states + 43 unstable Breit–Wigner continuum states):
- **1,024-Point Thermal Base LUT (`ThermalBaseLut`, $T \in [1.4, 166.0]\;\text{MeV}$):** Pre-integrates the relativistic Maxwell–Jüttner base density $\phi_{0,a}(T) = \frac{g_a}{2\pi^2(\hbar c)^3}\int_0^\infty p^2 \exp[-(\sqrt{\bar{m}_a^2+p^2}-\bar{m}_a)/T]\,dp = \frac{g_a}{2\pi^2(\hbar c)^3}\bar{m}_a^2 T K_2(\bar{m}_a/T)e^{\bar{m}_a/T}$, mean thermal kinetic energy $\langle E_{\text{kin}}\rangle_a(T)$, and empirical vacuum binding shift $b_a = \bar{m}_a - [Z_a m_p + (A_a-Z_a)m_n]$ (`f_pauli = 0`), while continuous off-shell resonance masses $P_a(m) \propto A_a(m)m^2 T K_2(m/T)$ are sampled during Monte Carlo emission.
- **Quantum Statistics & Non-Condensing Composite Bosons:** Nucleons ($p, n$) use exact 28-point relativistic Fermi–Dirac quadrature (`nucleon_fermi_dirac_moments`); odd-$A$ composite fermions ($t, {}^3\text{He}$, etc.) use a 6-term quantum fugacity series $\sum_{q=1}^6 (-1)^{q-1}e^{q\eta_a}/q^{3/2}$ ($\eta_a = Z_a u_p + N_a u_n - b_a/T$); and even-$A$ composite bosons ($d, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$, etc.) operate with `--forbid-alpha-cond on` ($n_a = \phi_{0,a}(T)e^{\eta_a}$, eliminating unphysical macroscopic $\mathbf{p}=\mathbf{0}$ Bose–Einstein $\alpha$ condensation in cold spectators) and temperature floor $T_{\min} = 3.0\;\text{MeV}$ (`--min-T-fr 3.0`).
- **Inner $2\times 2$ Damped Newton–Raphson + Outer 24-Step Illinois Solver:** For each trial $T$, `solve_hrg_fugacities` solves $F_p(u_p, u_n) = \sum_a Z_a n_a - Y_p n_{B,E} = 0$ and $F_n(u_p, u_n) = \sum_a N_a n_a - (1-Y_p)n_{B,E} = 0$ via damped Newton steps ($|\Delta u_{p,n}| \le 1.8$) using the exact SPD Jacobian $J_{ab} = \sum_s \nu_{s,a}\nu_{s,b}(\partial n_s/\partial\eta_s)$ to $< 10^{-11}n_{B,E}$ in $\le 20$ steps, nested inside a 24-iteration Illinois-secant bracket solver matching $e_{\text{HRG}}(T) = e_{\text{th}}$ to $5\times 10^{-8}\;\text{GeV}$.
- **Non-Equilibrium Quantum Bose–Einstein Quasi-Pion Solver (`--cf-pions on`, `solve_pion_chemical_potentials`):** Because pion number ($N_\pi + N_\Delta$) freezes out chemically during high-density compression above equilibrium $\mu_\pi = 0$ at $T_{\text{fr}}$, `extract_slab_elements` and `finalize_cap` integrate $dN_{q\pi} = J_{q\pi}^\mu d\Sigma_\mu$ and $dQ_{q\pi} = J_{Q,q\pi}^\mu d\Sigma_\mu$ on every patch. Setting $n_{q\pi}^* = dN_{q\pi}/d\Sigma_0^*$ and $n_{Q,q\pi}^* = dQ_{q\pi}/d\Sigma_0^*$, a $2\times 2$ damped Newton–Raphson solver determines the non-equilibrium pion chemical potential $\mu_\pi$ and isovector pion potential $\mu_{Q,\pi}$ from the 6-term quantum Bose–Einstein expansion ($c \in \{\pi^-, \pi^0, \pi^+\}$, $\eta_c = (\mu_\pi + q_c\mu_{Q,\pi} - m_c)/T_{\text{fr}} \le -0.02$):
  $$
  n_c(T_{\text{fr}}, \mu_\pi, \mu_{Q,\pi}) = \sum_{q=1}^6 \phi_{0,c}\!\left(\frac{T_{\text{fr}}}{q}\right)\exp(q\eta_c), \qquad
  n_{\pi^-} + n_{\pi^0} + n_{\pi^+} = n_{q\pi}^*, \qquad
  n_{\pi^+} - n_{\pi^-} = n_{Q,q\pi}^*,
  $$
  emitting quantum Bose–Einstein Cooper–Frye pions $f_c(E^*) = [\exp((E^* - \mu_\pi - q_c\mu_{Q,\pi})/T_{\text{fr}}) - 1]^{-1}$ normalized via $(\lambda_{\pi^-}, \lambda_{\pi^0}, \lambda_{\pi^+})$ to exact global surface $(N_{q\pi,\Sigma}, Q_{q\pi,\Sigma})$ conservation.

### 8.3 Fermi-Degeneracy-Filtered Pratt–Torrieri Viscous Anisotropy & Jacobi Cluster Coalescence Proof

Let $P_{\text{qp}}^{*kl}$ be the $3\times 3$ symmetric sub-cell-deconvolved Eckart rest-frame quasiparticle pressure tensor (`pkin_eckart[0..5]`, including off-diagonal directed-flow shear $P_{\text{qp}}^{*xz}$). Prior to Jacobi diagonalization, `filter_pkin_fermi_degeneracy` (`include/sim/hcgf_io.cuh`) applies a Landau Fermi-liquid degeneracy filter $\mathbf{P}_{\text{qp},\text{visc}}^* = (1 - \chi_{\text{visc}})P_{\text{iso}}^*\mathbf{I} + \chi_{\text{visc}}\mathbf{P}_{\text{qp}}^*$ with $\chi_{\text{visc}} = (T_{\text{fr}} - T_{\min})_+^2 / [(T_{\text{fr}} - T_{\min})_+^2 + \varepsilon_F^2(n_{B,E})]$ ($\varepsilon_F = \max(8\;\text{MeV}, p_F^2/(2 m_N))$), preventing cold zero-point Fermi-ellipsoid anisotropy at $T_{\text{fr}} \ll \varepsilon_F$ from distorting low-energy cluster $v_2$ while retaining full viscous shear ($\chi_{\text{visc}} \to 1$) at relativistic temperatures. Diagonalizing $P_{\text{qp},\text{visc}}^* = \mathbf{R}\,\operatorname{diag}(\lambda_1, \lambda_2, \lambda_3)\,\mathbf{R}^{\mathsf{T}}$ via exact analytical Jacobi rotations (`compute_pratt_torrieri_lambda`), we construct the symmetric unit-determinant Pratt–Torrieri linear momentum deformation matrix (Pratt & Torrieri, *Phys. Rev. C* **82** (2010) 044901):

$$
\mathbf{\Lambda} = \mathbf{R}\,\operatorname{diag}(\alpha_1, \alpha_2, \alpha_3)\,\mathbf{R}^{\mathsf{T}}, \qquad
\alpha_k = \operatorname{clamp}\!\left(\frac{\sqrt{\lambda_k}}{(\lambda_1\lambda_2\lambda_3)^{1/6}},\, 0.50,\, 2.00\right), \qquad
\det\mathbf{\Lambda} \equiv 1,
$$

renormalized to $\det\mathbf{\Lambda} = 1$ after clamping, and transform each thermal rest-frame momentum $\mathbf{q}$ via $\mathbf{p}^* = \kappa_E\,\mathbf{\Lambda}\,\mathbf{q}$ with energy-preserving scalar $\kappa_E = [(\alpha_1^2 + \alpha_2^2 + \alpha_3^2)/3]^{-1/2}$.

- **Why $\mathbf{\Lambda}$ Applies Uniformly Across Clusters ($A = 1\dots 6$) — Jacobi Orthogonality Proof:**
  Suppose $A$ constituent nucleons in a sheared fluid element have single-nucleon momentum covariance $\mathbf{\Sigma}_N = m_N T\,\mathbf{\Lambda}^2$, $\prod_{m=1}^A \exp(-\mathbf{p}_m^{*\mathsf{T}}\mathbf{\Lambda}^{-2}\mathbf{p}_m^*/(2 m_N T))$, and coalesce via an internal cluster wavefunction depending on the $A - 1$ translation-invariant Jacobi relative momenta $\boldsymbol{\xi}_1, \dots, \boldsymbol{\xi}_{A-1}$. Under the orthogonal mass-weighted Jacobi transformation $(\mathbf{p}_1^*, \dots, \mathbf{p}_A^*) \mapsto (\mathbf{P}_A^* = \sum_{m=1}^A \mathbf{p}_m^*,\; \boldsymbol{\xi}_1, \dots, \boldsymbol{\xi}_{A-1})$, the quadratic form decomposes exactly without cross terms between $\mathbf{P}_A^*$ and $\{\boldsymbol{\xi}_\alpha\}$:
  $$
  \sum_{m=1}^A \mathbf{p}_m^{*\mathsf{T}}\mathbf{\Lambda}^{-2}\mathbf{p}_m^* = \frac{1}{A}\,\mathbf{P}_A^{*\mathsf{T}}\mathbf{\Lambda}^{-2}\mathbf{P}_A^* + \sum_{\alpha=1}^{A-1} \frac{1}{\mu_\alpha}\,\boldsymbol{\xi}_\alpha^{\mathsf{T}}\mathbf{\Lambda}^{-2}\boldsymbol{\xi}_\alpha.
  $$
  Integrating out the $A - 1$ internal relative coordinates $\{\boldsymbol{\xi}_\alpha\}$ yields the exact cluster center-of-mass momentum distribution $\propto \exp\bigl(-\mathbf{P}_A^{*\mathsf{T}}\mathbf{\Lambda}^{-2}\mathbf{P}_A^* / (2 A m_N T)\bigr)$ with **the identical deformation tensor $\mathbf{\Lambda}$** and $\det\mathbf{\Lambda} = 1$ (preserving thermal chemical yields while transmitting both elliptic squeeze-out shear $P_{yy}^* - P_{xx}^*$ and off-diagonal directed-flow shear $P_{xz}^*$ to $d, t, {}^3\text{He}, {}^4\text{He}$!).

### 8.4 Low-Energy Direct Outward Quadrature (`integrate-outward`) vs. Relativistic Signed Sampling (`signed`)

The Cooper–Frye phase-space distribution across $\Sigma$ is:

$$
E\frac{d^3 N_a}{d^3 p} = \frac{g_a}{(2\pi\hbar)^3}\int_\Sigma E^*\!\left(d\Sigma_0^* + \frac{\mathbf{p}^*\cdot d\boldsymbol{\Sigma}^*}{E^*}\right) f_a(x, \mathbf{p}^*).
$$

`CooperFryeHypersurface` provides three exact conservation-projected modes (`--cf-mode`):
1. **Low-Energy Outward Deterministic Quadrature (`--cf-mode integrate-outward`, used automatically at $E_{\text{lab}} \le 250\,A\;\text{MeV}$):**
   At low beam energies ($90\text{--}250\,A\;\text{MeV}$, $T_{\text{fr}} \approx 9.9\text{--}12.5\;\text{MeV}$), slow expansion over $84\text{--}120\;\text{fm}/c$ produces $1.4\times 10^5\text{--}1.85\times 10^5$ Cornelius patches. Rather than Monte Carlo sampling over the surface or emitting negative re-entering particle weights, `integrate_particles(n_events, /*outward_only=*/true)`:
   - Groups raw patches into tight active-bounding-box $10 \times 20 \times 20 \times 20$ spacetime macro-elements ($\Delta x_{\text{bin}} \approx 1.2\;\text{fm}$) while preserving sub-macro-bin collective velocity covariance into `Pkin_star` via the Reynolds parallel-axis stress term $n_B \bar{m}_N \gamma_E^2 \Delta v_a \Delta v_b$,
   - Evaluates a multi-threaded product quadrature of `N_R = 8` thermal radial shells $\times$ `N_TH = 6` symmetric Gauss–Legendre polar nodes $\times$ `N_PHI = 12` Chebyshev azimuthal rings ($\sum_{m=0}^{11} e^{i k \phi_m} \equiv 0$ for all $1 \le |k| \le 11$, giving **zero** $v_1, v_2$ quadrature anisotropy bias!) rotated per macro-element by a deterministic golden-ratio $SO(3)$ rotation matrix so even strict high-$p_T$ cuts ($u_{t0} > 0.8$) populate all $(y_0, u_{t0})$ histogram bins smoothly without polar comb aliasing,
   - Retains strictly outward-moving phase-space contributions $d\Sigma_0^* + \mathbf{p}^*\cdot d\boldsymbol{\Sigma}^*/E^* > 0$ (`neg_flux == 0.00%`, zero re-entering particles!), decays all 43 excited cluster states deterministically over 6 $SO(3)$-rotated octahedral antipodal CM directions (`decay_all_unstable_deterministic`, eliminating reaction-plane axis bias while preserving exact 4-momentum conservation per antipodal pair), and applies a global $2\times 2$ positive isospin projection $(\lambda_+, \lambda_-)$ partitioning proton-rich ($Z_a > Y_{p,\Sigma} A_a$) vs. neutron-rich ($Z_a \le Y_{p,\Sigma} A_a$) species so **$\sum_p w_p B_p \equiv B_{\text{surf}}$ and $\sum_p w_p Z_p \equiv Q_{\text{surf}}$ hold to $10^{-14}$ machine precision**!
2. **Signed Deterministic Quadrature (`--cf-mode integrate`):** Identical antipodal $SO(3)$-rotated `8 x GL6 x Chebyshev-12` quadrature retaining negative $p^\mu d\Sigma_\mu < 0$ weights (`surf dB = 3.32e-13, surf dQ = 4.42e-14` in Unit Test #31).
3. **Unbiased Signed Negative-Flux Oversampling (`--cf-mode signed`, used at $E_{\text{lab}} \ge 400\,A\;\text{MeV}$ with $M_{\text{over}} = 20$):** Draws Poisson candidates from the strict envelope $V_{\text{env}} = |d\Sigma_0^*| + |d\boldsymbol{\Sigma}^*|$, samples continuous thermal Breit–Wigner resonance masses $P(m) \propto A_R(m) m^2 T K_2(m/T)$, accepts with probability $|\Phi|/V_{\text{env}} \le 1$, assigns weight $\operatorname{sgn}(\Phi)/M_{\text{over}}$, and applies the same two-pass $2\times 2$ $(\lambda_+, \lambda_-)$ surface $(B_{\text{surf}}, Q_{\text{surf}})$ projection.

---

## 9. Self-Adjoint Cauchy Exterior Halo Complement & 5-Invariant Conservation Audit

At the initial freeze-out slice $t = t_{\text{start}}$, part of the baryon ensemble already lies in the dilute exterior $n_{B,E}(t_{\text{start}}, \mathbf{x}) < n_{\text{fr}}$ outside the 4D dense worldtube $\mathcal{V} = \{(t,\mathbf{x}) \in [t_{\text{start}}, t_{\max}]\times V : n_{B,E}(t,\mathbf{x}) \ge n_{\text{fr}}\}$. Because CIC deposition is a linear operator $\rho_c = (M_{\text{ev}}\Delta V)^{-1}\sum_p W_{p\to c}$, `capture_halo_complement` (`include/sim/qmd_ensemble.cuh`) constructs its exact self-adjoint exterior indicator $w_{\text{halo},p} = 1 - \sum_{m=0}^7 w_{8,p}[m]\,M_{c_{8,p}[m]} \in [0, 1]$ ($M_c = \mathbb{I}[n_{B,E}(t_{\text{start}}, c) \ge n_{\text{fr}}]$), satisfying:

$$
B_{\text{halo}}(t_{\text{start}}) + \Delta V\sum_{c:\,M_c=1} J_B^0(t_{\text{start}}, c) \equiv B_{\text{tot}}, \qquad
Q_{\text{halo}}(t_{\text{start}}) + Q_\pi + \Delta V\sum_{c:\,M_c=1} J_{Q,B}^0(t_{\text{start}}, c) \equiv Q_{\text{tot}}
$$

**identically to $10^{-14}$** (with the same self-adjoint exterior partition applied to `pion_halo_snapshot_` + `ever_dense == 0` exterior pions when `--cf-pions on` emits interior quasi-pions across $\Sigma$, closing $\partial_\mu(J_{Q,B}^\mu + J_{Q,q\pi}^\mu) \equiv 0$ without double-counting)! By 4D Gauss's theorem on $\partial\mathcal{V}$, $\int_{\Sigma_{\text{lat}}\cup\Sigma_{\text{cap}}} J^\mu\,d\Sigma_\mu = \Delta V\sum_{M_c=1} J^0(t_{\text{start}}, c)$ in the continuum/high-$M_{\text{ev}}$ limit. Meanwhile, exterior wavepackets that never enter the dense region (`ever_dense == 0`) continue propagating under long-range Coulomb and MDI tail forces until $t = t_{\max}$, and `build_cooper_frye_final_state` assigns them their asymptotic $t = t_{\max}$ deflected momenta normalized to the exact Cauchy exterior proton and neutron budgets $(Q_{\text{halo}}, N_{\text{halo}})$. Every run prints and logs `CooperFryeConservationReport` (`B, Q, E, |P|` across `qmd_initial`, `hcgf_surface`, `cf_particlized`, `halo_baryons`, `free_pions`, and `total_asymptotic`).

---

## 10. Zero-Copy 64-Byte-Aligned `CTRP` Binary Format, TOML Decks & 35-Test Verification Suite

1. **Declarative TOML Input Decks (`include/io/config_file.cuh`):** Zero-dependency parser supporting `[run]`, `[system]`, `[physics]`, `[freezeout]`, and `[output]` sections with deterministic CLI override precedence (`./build/cluster_transport_fp32 deck.toml --eos md-stiff`) and automatic `config_resolved.toml` + `run_manifest.json` provenance logging.
2. **64-Byte-Aligned `CTRP` v1 Columnar Binary (`include/io/columnar_io.cuh` & `python/cluster_transport_io.py`):** 128-byte header (`magic = "CTRP"`, `0x50525443`) followed by 16 typed SoA columns (`event_id, pdg_id, species_id, A, Z, origin, weight, t, x, y, z, E, px, py, pz, mass`), each padded to a 64-byte SIMD/Arrow cache-line boundary (`(offset + 63) & ~63`, $\sim 52\;\text{B/row}$). `ctio.load_particles("particles_final.ctrp", backend="polars")` memory-maps all 16 columns zero-copy into Polars/Pandas DataFrames in milliseconds and provides `audit_conservation()` and `trace_flow_streamlines()` over `HCGF` snapshots.
3. **35-Test Automated GPU Verification Suite (`src/tests.cu`, `./build/cluster_transport_tests`):** Verifies all 58 species & PDG codes, threshold kinematics to $10^{-13}$, 47 Breit–Wigner norms & 82 inelastic channels, Boltzmann collision rates to $0.17\%$, $2\leftrightarrow 1$ and full chemical network detailed balance, dynamic cluster nucleosynthesis, EoS saturation & $m^*/m = 0.692$, Vlasov spinodal growth, Illinois in-medium collision conservation to $8.5\times 10^{-15}$, Huber–Aichelin single-$\Delta$ & double-$\Delta$ ($NN \leftrightarrow \Delta\Delta$, $N\Delta \leftrightarrow \Delta\Delta$) Wolf/Liouville detailed balance to $< 10^{-14}$ & live GPU periodic-box equilibration (Tests #28 and #35), TMEP Zhang/Ono/Colonna box & slab benchmarks, Slater+CoMD antisymmetrization & Lorentz wavepacket $\partial V_{\text{LC}}/\partial\mathbf{p}_i$ to $3.2\times 10^{-11}$, 4D Cornelius direct/outward/signed $(B, Q)$ conservation to $10^{-13}$, covariant MD $T_B^{\mu\nu}$ + $4\times 4$ Eckart boost invariance (Test #33), and Danielewicz $NN$ screening + quantum Bose–Einstein $(\mu_\pi, \mu_{Q,\pi})$ quasi-pion Cooper–Frye + 2nd-order CIC sub-cell Hubble deconvolution + density-power $\gamma_{\text{sym}}$ & Lane isovector MDI $m_n^* \neq m_p^*$ forces/velocities/Jacobians (`|dF| = 9.24e-12, |dV| = 1.63e-11, GPU |dH|/H = 2.01e-7`, Test #34).

---

## 11. Brutally Honest Critical Evaluation: Quantitative FOPI Yield Anatomy, Trade-Offs & Physical Limitations

In the interest of complete scientific transparency, below is an unflinching quantitative audit of **every** physical approximation, yield discrepancy, and numerical trade-off present in the current model.

### 11.1 Side-by-Side Central FOPI Yield & Freeze-Out Budget Audit (`90 – 1500 A MeV`, `72,000`-Event Scan: $M_{\text{ev}} = 1{,}200$ Central + $2{,}400$ Semi-Central $\times 20\times$ CF)

| $E_{\text{lab}}$ [$A\;\text{MeV}$] | Species / Budget | FOPI Exp. ($b_0 < 0.15$) | Previous `SM` (before `v_mf_coarse` & Hama EDAD1) | Final Hama-EDAD1 + `v_mf_coarse` (`SM`, $K_0=215\;\text{MeV}$) | Final Hama-EDAD1 + `v_mf_coarse` (`HM`, $K_0=380\;\text{MeV}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`90`** | `p` / `d` / `t` / `4He` | `17.0±0.9` / `13.3±1.0` / `9.7±1.0` / `--` | `12.34` / `5.91` / `7.51` / `61.23` | `53.77` / `24.56` / `25.85` / **`14.32`** | `65.17` / `26.92` / `24.37` / `8.82` |
| *(90 budget)* | $\langle T_{\text{fr}}\rangle$, $B_{\text{surf}} + B_{\text{halo}}$ ($Q_{\text{halo}}$) | -- | $3.75\;\text{MeV}$, $378.1 + 21.1$ (`6.69 p`) | **$9.90\;\text{MeV}$, $366.7 + 28.3$ (`9.68 p`)** | $12.02\;\text{MeV}$, $362.8 + 35.1$ (`12.50 p`) |
| **`150`** | `p` / `d` / `t` / `3He` / `4He` | `20.9` / `18.3` / `14.5` / `6.4` / `16.6` | `13.50` / `7.32` / `9.50` / `1.53` / `57.23` | `51.99` / **`24.87`** / `26.31` / `12.10` / **`14.72`** | `62.13` / `27.10` / `24.77` / `12.39` / `9.00` |
| **`250`** | `p` / `d` / `t` / `3He` / `4He` / `pi-` | `33.7` / **`26.7±1.9`** / `19.5` / `8.8` / **`16.0±1.6`** / `--` | `21.54` / `12.11` / `13.93` / `3.89` / `47.39` / `0.74` | `53.15` / **`25.89`** / `26.07` / `12.29` / **`13.54`** / **`0.81`** | `62.30` / **`27.85`** / `24.70` / `12.48` / `8.54` / `0.49` |
| **`400`** | `p` / `d` / `t` / `3He` / `4He` / `pi-` | `52.9` / `34.2` / `19.4` / `9.4` / **`11.9±1.2`** / **`2.83±0.14`** | `41.75` / `20.67` / `20.70` / `8.43` / `27.72` / `2.92` | **`61.09` / `28.18` / `24.59` / `12.39` / `10.12` / `3.08`** | `66.96` / `29.40` / `23.38` / `12.22` / `6.99` / **`2.21`** |
| **`600`** | `p` / `d` / `t` / `3He` / `4He` / `pi-` | `68.5` / `36.6` / `16.8` / `9.1` / `7.40` / **`7.31±0.37`** | `66.33` / `28.28` / `22.54` / `11.80` / `10.35` / `7.55` | **`75.79` / `30.90` / `21.09` / `11.80` / `5.46` / `7.87`** | `77.34` / `31.12` / `20.39` / `11.48` / `4.64` / **`6.15`** |
| **`800`** | `p` / `d` / `t` / `3He` / `4He` / `pi-` | `79.4` / `37.7` / `15.4` / `8.2` / `5.20` / **`12.40±0.62`** | `84.10` / `31.26` / `18.85` / `11.24` / `4.44` / `13.25` | **`89.71` / `32.23` / `17.06` / `10.56` / `3.00` / `13.75`** | **`88.74` / `32.17` / `17.02` / `10.31` / `2.88` / `11.08`** |
| **`1000`** | `p` / `d` / `t` / `3He` / `4He` / `pi-` | `91.5` / `38.8` / **`13.9`** / `7.3` / `3.70` / **`18.21±0.91`** | `97.06` / `32.07` / `15.17` / `9.74` / `2.43` / `19.50` | **`100.99` / `32.36` / `13.75` / `9.04` / `1.80` / `20.15`** | **`99.14` / `32.39` / `14.04` / `9.07` / `1.85` / `16.86`** |
| **`1200`** | `p` / `d` / `t` / `3He` / `4He` | `99.3` / `36.8` / **`12.1`** / `6.1` / `2.60` | `106.97` / `31.81` / `12.31` / `8.42` / `1.53` | **`110.59` / `31.98` / `11.24` / `7.77` / `1.18`** | **`108.43` / `32.02` / `11.68` / `7.93` / `1.26`** |
| **`1200`** | `pi-` / `pi+` | **`24.37±1.22` / `14.13±1.13`** | `25.68` / `12.09` | **`26.67` / `12.41`** | **`22.89` / `9.81`** |
| *(1200 budget)* | $\langle T_{\text{fr}}\rangle$, $B_{\text{surf}} + B_{\text{halo}}$ ($Q_{\text{halo}}$) | -- | $26.40\;\text{MeV}$, $383.9 + 11.6$ (`4.24 p`) | **$28.06\;\text{MeV}$, $387.7 + 7.6$ (`3.17 p`)** | $27.30\;\text{MeV}$, $386.8 + 8.4$ (`3.65 p`) |
| **`1500`** | `p` / `d` / `t` / `3He` / `4He` | `111.3` / `36.0` / `11.0` / `5.1` / `1.70` | `118.87` / `30.88` / `9.42` / `6.81` / `0.88` | **`121.20` / `30.80` / `8.64` / `6.27` / `0.72`** | **`118.83` / `31.02` / `9.06` / `6.48` / `0.78`** |
| **`1500`** | `pi-` / `pi+` | **`33.34±1.67` / `21.16±1.70`** | `35.06` / `18.40` | **`36.31` / `19.63`** | **`31.87` / `15.95`** |

### 11.2 Exact Root-Cause Anatomy of FOPI Yields, Flow Validation & Remaining Structural Sensitivities

1. **Hama/EDAD1 Optical Potential ($C_{\text{md}} = -102\;\text{MeV}, \Lambda_{\text{md}} = 0.560\;\text{GeV}/c$), $G$-Matrix Fermi-Sphere Screening ($p_0 = 0.335\;\text{GeV}/c, \nu = 1.40$), & $SO(3)$-Rotated `10×20³` Outward Quadrature (`90–1500 A MeV` Flow):**
   - Calibrating $U_N(\rho_0, p)$ to the empirical Hama/EDAD1 proton–nucleus optical potential (`-65.5 MeV` at $p=0 \to +10.4\;\text{MeV}$ at $E_{\text{kin}}=1\;\text{GeV}$), setting the $G$-matrix Fermi-sphere overlap cutoff to the single-nucleon CM momentum $p_0 = 0.335\;\text{GeV}/c \approx 1.25\,p_F$ ($\nu = 1.40$) alongside $g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$, and evaluating `integrate-outward` on Reynolds-preserving $10\times 20^3$ macro-elements with per-element $SO(3)$-rotated `8×6×12` quadrature reproduces **both** $v_1(y_0)$ and $v_2(u_{t0})$ across the full FOPI beam-energy scan (`90–1500 A MeV`, `2,400` semi-central QMD events $\times 20\times$ Cooper–Frye oversampling per point):
     - **`90 A MeV`:** Positive in-plane rotational elliptic flow $v_2(u_{t0} = 0.85) > 0$ across all light species (`SM` $p: +0.012,\; d: +0.015,\; t: +0.029$) and FOPI-matched directed-flow slopes $dv_1/dy_0$.
     - **`120–150 A MeV`:** Clean zero-crossing of $v_2(u_{t0})$ near $E_{\text{tr}} \approx 120\,A\;\text{MeV}$ (`150 A MeV` `SM` $t$ $v_2(0.85) = -0.102$ vs. FOPI $-0.078 \pm 0.018$) and smooth $p, d, A=3, {}^4\text{He}$ $v_1(y_0)$.
     - **`250 A MeV`:** Completely smooth, alias-free $v_1(y_0)$ ($u_{t0} > 0.8$) with `SM`/`HM` bracketing FOPI protons (`dv1/dy0 = 0.241 / 0.440` vs. FOPI `0.371`) and matching `d, A=3, 4He` (`SM` $y_0 = 0.88$: $d = +0.488,\; A=3 = +0.596,\; {}^4\text{He} = +0.669$ vs. FOPI $+0.489, +0.573, +0.689$), while `SM` reproduces FOPI $d$ and $t$ elliptic squeeze-out (`v2(0.75..0.85): d = -0.062..-0.086, t = -0.109..-0.148` vs. FOPI `d = -0.059..-0.069, t = -0.121..-0.140`) and separates cleanly from `HM` (`d = -0.144, t = -0.241`).
     - **`400–1500 A MeV`:** `SM` ($K_0 = 215\;\text{MeV}$) tracks **every** FOPI $v_2(u_{t0})$ curve across $p, d, t$ (`400–1500 A MeV` `SM` $v_2(0.85)$: $p = -0.039\text{ to }-0.064,\; d = -0.086\text{ to }-0.091,\; t = -0.129\text{ to }-0.147$) and all mid-rapidity slopes $dv_1/dy_0$ ($p = 0.381\text{--}0.403$ vs. FOPI $0.37\text{--}0.42$; $d = 0.591\text{--}0.607$ vs. $0.59\text{--}0.68$; $A=3 = 0.732\text{--}0.864$ vs. $0.78\text{--}0.84$; ${}^4\text{He} = 0.997\text{--}1.118$ vs. $1.04\text{--}1.17$), demonstrating a clear preference for the soft momentum-dependent EoS (`SM`, $K_0 = 215\;\text{MeV}$) over `HM` ($K_0 = 380\;\text{MeV}$).
2. **Coarse-Grained Homogeneous Mean-Field Floor $v_{\text{mf}}^{\text{coarse}}$ Eliminating Low-Energy ${}^4\text{He}$ Over-Condensation & Truncation at $A_{\max} = 6$ Below `250 A MeV`:**
   - Bounding the thermodynamic interaction potential in $\varepsilon_E$ by $v_{\text{mf}}^{\text{coarse}}(n_{B,E}, \delta, e_{\text{kin}}^*)$ eliminates double-counting of sub-grid intra-event droplet binding with HRG vacuum mass defects $b_a$, bringing `150–400 A MeV` central ${}^4\text{He}$ (`14.72, 13.54, 10.12`) and `250 A MeV` deuteron (`25.89`) multiplicities directly onto FOPI measurements (`16.6, 16.0, 11.9` and `26.7±1.9`)!
   - Below `250 A MeV` (`90–150 A MeV`), $31\text{--}50\%$ of $Z_{\text{tot}} = 158$ in experiment remains locked inside cold $Z \ge 3$ intermediate-mass fragments and heavy spectator evaporation residues ($A > 6$). Because our pure $A \le 6$ Cooper–Frye catalog enforces $Q = 158$ over $A \le 6$ species alone at $\langle T_{\text{fr}}\rangle \approx 9.9\;\text{MeV}$, the unmodeled $Z \ge 3$ residue charge appears as extra spectator-rapidity $p, d, t$ (`90 A MeV` central `p = 53.8` vs. FOPI `17.0`).
3. **Conserved Quasi-Pion 4-Currents $(J_{q\pi}^\mu, J_{Q,q\pi}^\mu)$ + Quantum Bose–Einstein $(\mu_\pi, \mu_{Q,\pi})$ Cooper–Frye Emission + Symmetric Migdal Vertex Dressing:**
   - Coarse-graining $(J_{q\pi}^\mu, J_{Q,q\pi}^\mu)$ with the exact Clebsch–Gordan split $Q_{q\pi,\Delta} = (2Q_\Delta - 1)/3$, solving quantum Bose–Einstein $(\mu_\pi, \mu_{Q,\pi})$ on 4D Cornelius patches, and dressing $NN \leftrightarrow N\Delta$ symmetrically via $\mathcal{M}_{\text{Mig}}(\tilde{\rho})$ brackets **every single FOPI $\pi^-$ data point across `400–1500 A MeV` (`3.08/2.21, 7.87/6.15, 13.75/11.08, 20.15/16.86, 26.67/22.89, 36.31/31.87` for `SM/HM` vs. FOPI `2.83, 7.31, 12.40, 18.21, 24.37, 33.34`)** and `1200–1500 A MeV` $\pi^+$ (`12.41, 19.63` vs. FOPI `14.13, 21.16`), while closing `1500 A MeV` total electric charge to **`157.964 / 158.000` (`-0.02%`)**!
4. **Density-Power Symmetry Energy ($\gamma_{\text{sym}}$) & Lane Isovector MDI ($C_{\text{md,iso}}$, $m_n^* \neq m_p^*$) Sensitivity:**
   - `--sym-gamma`, `--md-iso-mev`, and `--esym-mev` enable systematic Bayesian exploration of supra-saturation symmetry energy and neutron–proton effective-mass splitting ($m_n^* \neq m_p^*$, verified in Unit Test #34).
5. **Equal-Time Hamiltonian Foliation ($E_i + V_i$), Ensemble Shot-Noise Criterion $M_{\text{ev}}\Delta V n_{\text{fr}} \gg 1$, & Direct Vacuum Mass-Shell Particlization:**
   - Lorentz-invariant $\rho_{ij,\text{inv}}$ and covariant $q_{T,ij}^2$ hold the $y = 0.80$ boost binding shift to $0.63\;\text{MeV}$ (Unit Test #33), leaving equal-time foliation $E_i + V_i$ as the sole residual approximation relative to $8N$-dimensional RQMD constraints.
   - At $M_{\text{ev}} = 1{,}200$ ($M_{\text{ev}}\Delta V n_{\text{fr}} = 43.0 \gg 1$), negative Cooper–Frye flux in central relativistic runs is only $0.48\text{--}0.95\%$ (`0.00%` in outward quadrature at $\le 250\,A\;\text{MeV}$), closing 5D $(B, Q, E)$ conservation within $0.02\text{--}1.7\%$ without a post-freeze-out hadronic afterburner.
