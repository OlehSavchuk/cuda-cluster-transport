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
10. [Zero-Copy 64-Byte-Aligned `CTRP` Binary Format, TOML Decks & 32-Test Verification Suite](#10-zero-copy-64-byte-aligned-ctrp-binary-format-toml-decks--32-test-verification-suite)
11. [Brutally Honest Critical Evaluation: Approximations, Trade-Offs & Physical Limitations](#11-brutally-honest-critical-evaluation-approximations-trade-offs--physical-limitations)

---

## 1. Architectural Philosophy & End-to-End Pipeline

`cuda-cluster-transport` is a zero-external-dependency CUDA C++17 codebase (requiring only a C++17 compiler and the NVIDIA CUDA Runtime `cudart >= 11.4`, with an automatic OpenMP-free `std::thread` CPU fallback when compiled with `-DTRANSPORT_ENABLE_CUDA=OFF`) designed for relativistic heavy-ion collisions from Fermi to SIS18/FRIB/FAIR-CBM/RHIC-FXT beam energies ($E_{\text{lab}} = 0.05\text{--}2.0\,A\;\text{GeV}$).

```mermaid
flowchart TD
    A["TOML Deck + CLI Overrides<br/>(include/io/config_file.cuh)"] --> B["Gaussian-Deconvolved Woods-Saxon + Local Thomas-Fermi Init<br/>(QmdEnsemble::init_heavy_ion, sigma_r = 0.85 fm)"]
    B --> C["Symplectic Strang-Split Batched GPU QMD Loop<br/>1 CUDA Block (256 threads, 41.3 KB shmem) = 1 Complete Event"]
    C --> C1["Half-Step Midpoint Hamiltonian Propagation<br/>Skyrme + Symmetry + Hama MDI + erf-Coulomb + Maruyama Lorentz dV_LC/dp"]
    C1 --> C2["Collision & Decay Substeps (dt_sub)<br/>Huber-Aichelin OBE + Illinois 1D Solver + Landau-m* Jacobian + 12x12 Slater Cholesky + CoMD Exchange"]
    C2 --> C3["Half-Step Midpoint Hamiltonian Propagation"]
    C3 --> D["GPU 24-Field HCGF Coarse-Graining<br/>Effective-Mass Group Velocity v_g -> J_B^mu, J_Q^mu, T_qp^munu + T_int^munu -> Vertex 4x4 Eckart Boost"]
    D --> E["4D Cornelius Marching-Hypercube Surface Finder<br/>f(t,x) = n_B,E(t,x) - n_fr = 0 (32 edges -> 24 faces -> 8 cubes -> 4D polyhedra + t_max cap)"]
    E --> F["Non-Condensing A <= 6 Quantum HRG Inversion (T_min = 3 MeV)<br/>+ Pratt-Torrieri Shear Lambda (det Lambda = 1) + Continuum Cascade Decays"]
    F --> G1["Low Energies (E_lab <= 250 A MeV):<br/>Deterministic Outward GL6 x Chebyshev-8 Quadrature (--cf-mode integrate-outward)"]
    F --> G2["Relativistic Energies (E_lab >= 400 A MeV):<br/>Unbiased Signed Negative-Flux Sampling (--cf-mode signed, M_over = 15)"]
    G1 --> H["Asymptotic Final State = Cooper-Frye Clusters/Nucleons + Late-Time Deflected Cauchy Exterior Halo + Free Pions<br/>-> 5-Invariant (B, Q, E, P) Audit + 64B-Aligned CTRP Binary + FOPI Flow CSVs"]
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

retaining full `FP32` precision down to $p_{\text{cm}} = 0$. At initialization, `compute_spectral_norm_table()` integrates every unstable species' relativistic Blatt–Weisskopf Breit–Wigner spectral function $A_R(m)$ (`N_INT = 2048` midpoint nodes) so $\int_{m_{\min}}^{m_{\max}} A_R(m)\,dm \equiv 1$, and tabulates a 96-point lookup table `delta_ps_lut[8][96]` for the $\Delta(1232)$ spectral phase-space integral $\mathcal{I}_{N\Delta}(\sqrt{s}) = \int dm_\Delta\,A_\Delta(m_\Delta)\,p_{\text{cm}}(\sqrt{s}, m_N, m_\Delta)$ across $\sqrt{s} \in [2.010, 3.650]\;\text{GeV}$.

### 3.3 Elastic, Optical Glauber & Huber–Aichelin OBE Cross Sections

1. **Elementary $NN$ & Optical Glauber Cluster Elastic Cross Sections (`include/physics/cross_sections.cuh`):**
   $\sigma_{pp,nn}^{\text{el}}$ and $\sigma_{pn}^{\text{el}}$ join low-energy S-wave effective-range theory ($k_{\text{cm}} < 0.25\;\text{fm}^{-1}$), intermediate Kikuchi–Kawai curves, and Cugnon/PDG high-energy plateaus, while composite $A > 1$ collisions apply optical Glauber eikonal screening $\sigma_{12}^{\text{el}} = \mathcal{A}_{12}\ln(1 + \Sigma_{12}/\mathcal{A}_{12})$ with $\mathcal{A}_{12} = \frac{2\pi}{3}(R_{\text{rms},1}^2 + R_{\text{rms},2}^2)$ (correctly giving $\sigma_{p\alpha} < 2\sigma_{pp} + 2\sigma_{pn}$ due to nuclear shadowing, verified in Unit Test #3).
2. **Huber–Aichelin One-Boson-Exchange (OBE) $NN \leftrightarrow N\Delta(1232)$ (`include/physics/inelastic_channels.cuh`):**
   With `--inel-model huber-aichelin` (default), $I=1$ $NN \to N\Delta$ production follows Huber & Aichelin, *Nucl. Phys. A* **573** (1994) 587:
   $$
   \sigma_{\text{ch}}^{\text{HA}}(\sqrt{s}) = \frac{4}{3}\,c_{\text{CG}}(\text{ch})\,\frac{27.0\,x^2}{0.0135 + x^2 + 0.55\,x^{3.5}}\,\frac{x}{\sqrt{x^2 + (0.024)^2}}\;\text{mb}, \qquad x = \sqrt{s} - m_{\text{th}} > 0,
   $$
   peaking at $21.8\;\text{mb}$ for $pp \to n\Delta^{++}$ ($c_{\text{CG}} = 3/4$) with OBE forward–backward peaking $P_{\text{HA}}(\cos\theta) \propto \cosh(b(\sqrt{s})\cos\theta)$ inverted analytically via $\cos\theta = b^{-1}\operatorname{arsinh}[(2u - 1)\sinh b]$.
3. **Exact Off-Shell Wolf / Danielewicz–Bertsch Detailed Balance:**
   Both forward $NN \to N\Delta$ and reverse $N\Delta(m_\Delta) \to NN$ rates are generated from a **single** channel-symmetric kernel $\sigma_{\text{sym}}(\text{ch}, \sqrt{s})$, guaranteeing the exact off-shell Wolf detailed-balance relation:
   $$
   \sigma_{N_3\Delta_4(m_\Delta)\to N_1 N_2}(\sqrt{s}, m_\Delta) = \frac{1}{2 S_{12}}\,\frac{p_{NN}^2(\sqrt{s})}{p_{N\Delta}(\sqrt{s}, m_\Delta)\,\mathcal{I}_{N\Delta}(\sqrt{s})}\,\sigma_{N_1 N_2\to N_3\Delta_4}^{\text{HA}}(\sqrt{s})
   $$
   to $1.61\times 10^{-16}$ machine precision (Unit Test #28).

---

## 4. Relativistic QMD Hamiltonian, Wavepacket Width Choice & Lorentz Contraction

### 4.1 Choice of Wavepacket Width $\sigma_r = 0.85\;\text{fm}$ ($L = 0.7225\;\text{fm}^2$) and Dual Phase-Space Scale $L_P$

Each QMD baryon $i$ is a Gaussian coherent state of single-axis spatial RMS width $\sigma_r = \sqrt{L}$ (`--qmd-sigma 0.85`, so $L = \sigma_r^2 = 0.7225\;\text{fm}^2$, matching the proton charge radius $0.84\;\text{fm}$ and compact QMD/IQMD conventions):

$$
\langle\mathbf{x}|\varphi_i\rangle = \frac{1}{(2\pi L)^{3/4}}\exp\!\left[-\frac{(\mathbf{x} - \mathbf{r}_i)^2}{4L} + \frac{i}{\hbar}\mathbf{p}_i\cdot\mathbf{x}\right], \qquad \rho_{ij} = \frac{1}{(4\pi L)^{3/2}}\exp\!\left[-\frac{(\mathbf{r}_i - \mathbf{r}_j)^2}{4L}\right].
$$

Two critical subtleties arise when decreasing $\sigma_r$ from $1.04\;\text{fm}$ ($L = 1.08\;\text{fm}^2$) to $0.85\;\text{fm}$ ($L = 0.7225\;\text{fm}^2$):
1. **Woods–Saxon Centroid Deconvolution (`QmdEnsemble::init_heavy_ion`):** Convolving a Woods–Saxon centroid distribution of half-density radius $R_{\text{ws}}$ with a 3D Gaussian of variance $3L$ adds $+3L$ to $\langle r^2\rangle$ ($\frac{5}{3}\langle r^2\rangle = R_0^2 \implies \Delta R^2 = 5 \times \frac{3}{2} L = 7.5\,L$ for the folded density). Setting $R_{\text{ws}}(L) = \sqrt{\max(1.44, R_0^2 - 7.5\,L)}$ with $R_0 = 1.12\,A^{1/3}$ preserves the true physical nuclear charge/matter radius across $\sigma_r \in [0.75, 1.35]\;\text{fm}$, while scaling minimum inter-centroid separation $d_{\min} = \min(1.50, 1.38\sqrt{L})\;\text{fm}$ prevents initial repulsive spikes.
2. **Minimum-Uncertainty Coherent-State Pauli Width $L_P = \max(2.15\;\text{fm}^2, L)$:** By Heisenberg uncertainty, a spatial Gaussian of width $\sigma_r = 0.85\;\text{fm}$ has intrinsic single-axis momentum dispersion $\sigma_p = \hbar c / (2\sigma_r) = 116\;\text{MeV}/c \approx 0.44\,p_F$, which is too broad in momentum space to resolve a sharp $T = 5\;\text{MeV}$ Fermi surface ($p_F = 263\;\text{MeV}/c$). Therefore, the coherent-state Slater/Wigner Pauli projector (`eval_wigner_pauli_warp`) uses $L_P = \max(2.15\;\text{fm}^2, L)$ ($\sigma_{p,P} = 67\;\text{MeV}/c$), cleanly separating dynamical short-range interaction resolution ($L = 0.7225\;\text{fm}^2$) from Fermi-sea phase-space resolution ($L_P = 2.15\;\text{fm}^2$).

### 4.2 Self-Consistent Calibration of `SM` (`md-soft`) and `HM` (`md-stiff`) Momentum-Dependent EoS

The $N$-body QMD Hamiltonian (`include/sim/qmd_ensemble.cuh`) combines relativistic kinetic energy, two- and three-body Skyrme density functionals, linear isospin-asymmetry energy ($S_{\text{pot}} = 18.5\;\text{MeV}$), Hama Lorentzian momentum-dependent exchange, and exact two-Gaussian folded error-function Coulomb energy:

$$
\begin{aligned}
H_{\text{QMD}} &= \sum_i \sqrt{m_i^2 + \mathbf{p}_i^2} + \sum_i B_i\!\left[\frac{A_{\text{sk}}}{2}\tilde{u}_i + \frac{B_{\text{sk}}}{\sigma + 1}\tilde{u}_i^\sigma\right] \\
&\quad + \frac{1}{2}\sum_{i\neq j}\!\left[\frac{2 S_{\text{pot}}}{\rho_0} t_{3i} t_{3j} + \frac{C_{\text{md}}}{\rho_0}\,\frac{B_i B_j}{1 + (\mathbf{p}_i/B_i - \mathbf{p}_j/B_j)^2 / \Lambda_{\text{md}}^2}\right]\rho_{ij} + \frac{1}{2}\sum_{i\neq j} Z_i Z_j e^2\,\frac{\operatorname{erf}(|\mathbf{r}_{ij}|/\sqrt{4L})}{|\mathbf{r}_{ij}|},
\end{aligned}
$$

where $\tilde{u}_i = \rho_0^{-1}\sum_{j\neq i} B_j \rho_{ij}$. For two uniform Fermi spheres of radius $p_F(u) = \hbar c (3\pi^2 \rho_0 u / 2)^{1/3}$ ($u = \rho_B/\rho_0$), the exact geometric probability density of $s = |\mathbf{p}_1 - \mathbf{p}_2|/(2 p_F) \in [0, 1]$ is $w(s) = 24 s^2 (1 - \frac{3}{2}s + \frac{1}{2}s^3)$ ($\int_0^1 w(s)\,ds = 1$), yielding the cold kinetic + MDI energy per nucleon:

$$
e_{\text{km}}(u) = \frac{3}{p_F^3}\int_0^{p_F} p^2\Bigl(\sqrt{m_N^2 + p^2} - m_N\Bigr)dp + \frac{1}{2}C_{\text{md}}\,u\int_0^1 \frac{w(s)\,ds}{1 + (2 p_F(u) s / \Lambda_{\text{md}})^2}.
$$

Fixing $\rho_0 = 0.160\;\text{fm}^{-3}$, $E/A(\rho_0) - m_N = -16.000\;\text{MeV}$, $P(\rho_0) = 0$, $C_{\text{md}} = -150.0\;\text{MeV}$, and $\Lambda_{\text{md}} = 0.550\;\text{GeV}/c$ gives Landau effective mass $m^*(p_F)/m_N = [1 + (m_N/p_F)\partial U_{\text{MDI}}/\partial p|_{p_F}]^{-1} = 0.700$ and uniquely determines $(\sigma, B_{\text{sk}}, A_{\text{sk}})$ from $K_0$:

- **`SM` (`md-soft`, $K_0 = 215.0\;\text{MeV}$):** $\sigma = 1.1829,\; A_{\text{sk}} = -130.74\;\text{MeV},\; B_{\text{sk}} = +191.10\;\text{MeV},\; C_{\text{md}} = -150.0\;\text{MeV}$.
- **`HM` (`md-stiff`, $K_0 = 380.0\;\text{MeV}$):** $\sigma = 2.3279,\; A_{\text{sk}} = +20.23\;\text{MeV},\; B_{\text{sk}} = +40.13\;\text{MeV},\; C_{\text{md}} = -150.0\;\text{MeV}$ (note that $A_{\text{sk}} > 0$ is physically required at $\sigma = 2.33$ because the attractive MDI term $\frac{1}{2}C_{\text{md}}\mathcal{F}_{\text{MD}}(1) \approx -55\;\text{MeV}$ already exceeds the needed linear attraction!).

### 4.3 Maruyama Pair-CM Lorentz Wavepacket Contraction & Canonical Velocity $\partial V_{\text{LC}}/\partial\mathbf{p}_i$

When `--lorentz-qmd on` is active, each pair distance $\Delta\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$ is evaluated in the two-body center-of-momentum frame ($\boldsymbol{\beta}_{ij} = (\mathbf{p}_i + \mathbf{p}_j)/(E_i + E_j)$, $\gamma_{ij} = (1 - \boldsymbol{\beta}_{ij}^2)^{-1/2}$, clamped at $\beta_{\max}^2 = 0.995$ for numerical safety):

$$
r_{ij,\text{cm}}^2 = \Delta\mathbf{r}_{ij}^2 + \gamma_{ij}^2\bigl(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij}\bigr)^2, \qquad \rho_{ij}^{\text{LC}} = \frac{\gamma_{ij}}{(4\pi L)^{3/2}}\exp\!\left(-\frac{r_{ij,\text{cm}}^2}{4L}\right).
$$

Because $r_{ij,\text{cm}}^2$ and $\gamma_{ij}$ depend explicitly on $\mathbf{p}_i$, Hamilton's equation $\dot{\mathbf{r}}_i = \partial H/\partial\mathbf{p}_i$ acquires an additional canonical velocity shift (`accum_lorentz_canonical_vel`):

$$
\frac{\partial\boldsymbol{\beta}_{ij}}{\partial p_{i,a}} = \frac{\hat{\mathbf{e}}_a - \boldsymbol{\beta}_{ij}\,v_{i,a}^{\text{kin}}}{E_i + E_j}, \qquad
\frac{\partial\gamma_{ij}}{\partial\mathbf{p}_i} = \gamma_{ij}^3\!\left(\frac{\partial\boldsymbol{\beta}_{ij}}{\partial\mathbf{p}_i}\right)^{\!\mathsf{T}}\boldsymbol{\beta}_{ij}, \qquad
\frac{\partial r_{ij,\text{cm}}^2}{\partial\mathbf{p}_i} = 2\gamma_{ij}^2(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij})\!\left[\gamma_{ij}^2(\boldsymbol{\beta}_{ij}\cdot\Delta\mathbf{r}_{ij})\!\left(\frac{\partial\boldsymbol{\beta}_{ij}}{\partial\mathbf{p}_i}\right)^{\!\mathsf{T}}\boldsymbol{\beta}_{ij} + \left(\frac{\partial\boldsymbol{\beta}_{ij}}{\partial\mathbf{p}_i}\right)^{\!\mathsf{T}}\Delta\mathbf{r}_{ij}\right],
$$

yielding $\Delta\mathbf{v}_i^{\text{LC}} = \sum_{j\neq i}(\partial V_{ij}^{\text{LC}}/\partial\rho_{ij}^{\text{LC}})\rho_{ij}^{\text{LC}}[\gamma_{ij}^{-1}\partial\gamma_{ij}/\partial\mathbf{p}_i - (4L)^{-1}\partial r_{ij,\text{cm}}^2/\partial\mathbf{p}_i] + \partial V_{\text{Coul,LC}}/\partial\mathbf{p}_i$. Together with the 2nd-order Strang-split midpoint integrator (`propagate_hamiltonian(dt/2) -> substeps -> propagate_hamiltonian(dt/2)`), this preserves $|\Delta H|/H = 7.42\times 10^{-7}$ in `FP64` (`< 10^{-4}` in `FP32` across full 300-step collisions with reactions).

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

### 5.2 Parallel 8-Warp CoMD $\det B$-Ascending Fermionic Exchange Pass

Collision blocking alone cannot prevent classical Hamiltonian trajectories from drifting into over-occupied phase space between collisions. Following Constrained Molecular Dynamics (CoMD, Papa, Maruyama & Bonasera, *Phys. Rev. C* **64** (2001) 024612), Step 5 of `qmd_collisions_and_decays_kernel` runs an 8-warp parallel fermionic exchange pass (`N_EX_TRIES = 48`, 6 trials per warp using atomic `s_ex_busy[k]` locks):
1. Whenever an active nucleon $k_1$ exceeds $f_1 > f_{\max} = 0.85$ (the coherent-state nearest-neighbor exchange-hole saturation ceiling $1 - 2^{-3} = 0.875$), its warp selects a spatially close identical-$(s, \sigma)$ partner $k_2$ weighted by $\exp(-r_{12}^2/(6 L_P))\cdot \Delta p_{12}^2 / (\Delta p_{12}^2 + 0.015\;\text{GeV}^2)$ (since rotating identical momenta $\Delta\mathbf{p}_{12} = \mathbf{0}$ is an identity operation).
2. A random elastic CM rotation $\hat{\mathbf{n}}'$ is proposed, solved for exact in-medium canonical energy conservation (`solve_qmd_2body_warp`) when MDI is active, and accepted **if and only if** both post-rotation overlaps drop ($f_1' < f_1$, $f_2' < f_2$, and $\max(f_1', f_2') \le \max(f_1, f_2) - 0.005$), ascending $\det B$ while conserving $(B, Q, E, \mathbf{P})$ to $10^{-15}$.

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

- **Pair Rest Frame ($\mathbf{P} = \mathbf{0}$) in Symmetric Matter:** $\mathbf{g} = \hat{\mathbf{n}}$, $\partial(E_3+E_4)/\partial q_f = 2 q_f / E$, $\partial(E_3+E_4+U_{\text{out}})/\partial q_f = 2 q_f / m^*$, so $(q_f/q_{\text{vac}})\,\mathcal{R}_{\text{jac}} \to (m^*/m)^2 \approx 0.49\text{--}0.73$, recovering the standard isotropic Landau effective-mass suppression of in-medium $NN$ cross sections!
- **Boosted Pair ($\mathbf{P} \neq \mathbf{0}$):** $\mathcal{R}_{\text{jac}}(q_f, \hat{\mathbf{n}})$ carries genuine directional anisotropy between $\hat{\mathbf{n}} \parallel \mathbf{P}$ and $\hat{\mathbf{n}} \perp \mathbf{P}$ because $U_{\text{MDI}}(|\mathbf{p}_3 - \mathbf{p}_k|)$ depends on each particle's momentum relative to the surrounding nuclear medium rather than on a Lorentz scalar. Unit Test #27 verifies this analytical expression against 4th-order central finite differences to $1.27\times 10^{-11}$.
- **Two-Stage Majorant + von Neumann Thinning:** Stage A proposes candidate collisions using a channel-symmetric strict upper-bound majorant $w^{\text{maj}}(\sqrt{s_{\text{sym}}})$ ($c_{\text{jac,max}} = 1.45$); Stage B solves $(q_f, \hat{\mathbf{n}})$ and accepts with probability $w^{\text{med}}(q_f, \hat{\mathbf{n}}) / w^{\text{maj}} \le 1$, enforcing exact microscopic reversibility across $2\to 2$ elastic, 62 $2\leftrightarrow 2$ inelastic, $2\to 1$ resonance formation, and $1\to 2$ resonance decay channels.

---

## 7. First-Principles Derivation of the Covariant Momentum-Dependent Stress–Energy Tensor & $4\times 4$ Eckart Boost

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
P_{\text{int}}^* = n_{B,E}\,\bar{v}_{\text{nuc}}^* + \frac{\sigma - 1}{\sigma + 1}\,B_{\text{sk}}\rho_0\!\left(\frac{n_{B,E}}{\rho_0}\right)^{\!\sigma + 1}, \qquad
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

---

## 8. 4D Cornelius Marching-Hypercube, Low-Energy Outward Quadrature vs. Signed Sampling & Pratt–Torrieri Shear

### 8.1 Exact 4D Cornelius Marching-Hypercube Topology (`include/sim/cooper_frye_hypersurface.cuh`)

Between consecutive `HCGF` snapshots $s_0(t_n)$ and $s_1(t_{n+1})$ for $t \ge t_{\text{start}}$, `cornelius_find_surface_4d` extracts the exact piecewise-multilinear 3-manifold $f(t,\mathbf{x}) \equiv n_{B,E}(t,\mathbf{x}) - n_{\text{fr}} = 0$ ($n_{\text{fr}} = \rho_0/8 = 0.020\;\text{fm}^{-3}$) inside every 4D hypercube $[t_n, t_{n+1}] \times [x_i, x_{i+1}] \times [y_j, y_{j+1}] \times [z_k, z_{k+1}]$:
1. **32 1D Edges:** Linear root crossings $X_e = f_0 / (f_0 - f_1) \in [0, 1]$ whenever $f_0 f_1 < 0$.
2. **24 2D Square Faces:** Connects 2 crossings into 1 segment, or resolves 4-crossing ambiguous saddles via the face-center average $\bar{f}_{\text{sq}} = \frac{1}{4}(f_{00}+f_{10}+f_{01}+f_{11})$ to preserve topological manifold connectivity.
3. **8 3D Boundary Cubes:** Links oriented boundary segments into closed 3D polygons; if multiple disconnected loops appear, tests the cube-center average $\bar{f}_{\text{cube}} = \frac{1}{8}\sum_{m=0}^7 f_m$ to distinguish a connected neck from two separate sheets, triangulating each polygon around its centroid into oriented 2D triangles.
4. **4D Hypercube Volume Elements:** Groups boundary triangles into connected 3D polyhedra (disambiguated by $\bar{f}_{4\text{D}} = \frac{1}{16}\sum_{m=0}^{15} f_m$) and sums tetrahedralized 3-simplices via the 4D Hodge dual $d\Sigma_\mu = -\frac{1}{6}\epsilon_{\mu\alpha\beta\gamma}\,\delta_1^\alpha\delta_2^\beta\delta_3^\gamma$ oriented outward toward $n_{B,E} < n_{\text{fr}}$. At $t = t_{\max}$, any remaining dense cells $n_{B,E}(t_{\max},\mathbf{x}) \ge n_{\text{fr}}$ are closed by spacelike cap elements $d\Sigma_\mu = (\Delta V, \mathbf{0})$.

### 8.2 Non-Condensing $A \le 6$ Quantum HRG Inversion with $T_{\min} = 3.0\;\text{MeV}$

On each patch, `invert_local_cluster_eos` (`include/sim/freezeout_clusters.cuh`) solves for $(T_{\text{fr}}, \mu_B, \mu_Q)$ matching $(n_{B,E}, Y_p, e_{\text{th}} = \varepsilon_E/n_{B,E} - m_{\text{rest}}(Y_p))$ across all 51 non-pion/non-$\Delta$ species ($A = 1\dots 6$):
- **Protons & Neutrons ($A = 1$):** Exact 28-point relativistic Gauss-midpoint Fermi–Dirac quadrature (`nucleon_fermi_dirac_moments`), capturing degenerate cold Fermi pressure and blocking down to $T_{\min}$.
- **Composite Light Nuclei & Continuum Resonances ($2 \le A \le 6$):** Vacuum pole masses (`f_pauli = 0`, zero ad-hoc mass shifts) with non-condensing statistics (`--forbid-alpha-cond on`, `bec_pole = false`), preventing macroscopic $\alpha$ Bose–Einstein condensation in cold spectator matter, floored at $T_{\min} = 3.0\;\text{MeV}$ (`--min-T-fr 3.0`) so peripheral spectator patches never underflow thermal kinetic slopes into an artificial $\alpha$ crystal.

### 8.3 Pratt–Torrieri Volume-Preserving Viscous Anisotropy & Jacobi Cluster Coalescence Proof

Let $P_{\text{qp}}^{*kl}$ be the $3\times 3$ symmetric Eckart rest-frame quasiparticle pressure tensor (`pkin_eckart[0..5]`, including off-diagonal directed-flow shear $P_{\text{qp}}^{*xz}$). Diagonalizing $P_{\text{qp}}^* = \mathbf{R}\,\operatorname{diag}(\lambda_1, \lambda_2, \lambda_3)\,\mathbf{R}^{\mathsf{T}}$ via exact analytical Jacobi rotations (`compute_pratt_torrieri_lambda`), we construct the symmetric unit-determinant Pratt–Torrieri linear momentum deformation matrix (Pratt & Torrieri, *Phys. Rev. C* **82** (2010) 044901):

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
   At low beam energies ($90\text{--}250\,A\;\text{MeV}$, $T_{\text{fr}} \approx 3.8\text{--}8\;\text{MeV}$), slow expansion over $84\text{--}120\;\text{fm}/c$ produces $1.3\times 10^5\text{--}2.4\times 10^5$ Cornelius patches. Rather than Monte Carlo sampling over the surface or emitting negative re-entering particle weights, `integrate_particles(n_events, /*outward_only=*/true)`:
   - Groups raw patches into tight active-bounding-box $8 \times 14 \times 14 \times 14$ spacetime macro-elements ($\Delta x_{\text{bin}} \approx 1.7\;\text{fm}$, preserving full radial/directed/elliptic velocity fields),
   - Evaluates a multi-threaded product quadrature of `N_R = 6` thermal radial shells $\times$ `N_TH = 6` symmetric Gauss–Legendre polar nodes $\times$ `N_PHI = 8` Chebyshev azimuthal rings ($\sum_{m=0}^7 e^{i k \phi_m} \equiv 0$ for all $1 \le |k| \le 7$, giving **zero** $v_1, v_2$ quadrature anisotropy bias!) rotated per macro-element by golden-ratio Cranley–Patterson lattice shifts so all $(y_0, u_{t0})$ histogram bins fill continuously without discrete comb aliasing,
   - Retains strictly outward-moving phase-space contributions $d\Sigma_0^* + \mathbf{p}^*\cdot d\boldsymbol{\Sigma}^*/E^* > 0$ (`neg_flux == 0.00%`, zero re-entering particles!), decays all 43 excited cluster states deterministically over 6 octahedral antipodal CM directions (`decay_all_unstable_deterministic`), and applies a global $2\times 2$ positive isospin projection $(\lambda_+, \lambda_-)$ partitioning proton-rich ($Z_a > Y_{p,\Sigma} A_a$) vs. neutron-rich ($Z_a \le Y_{p,\Sigma} A_a$) species so **$\sum_p w_p B_p \equiv B_{\text{surf}}$ and $\sum_p w_p Z_p \equiv Q_{\text{surf}}$ hold to $10^{-14}$ machine precision**!
2. **Signed Deterministic Quadrature (`--cf-mode integrate`):** Identical antipodal `GL6 x Chebyshev-8` quadrature retaining negative $p^\mu d\Sigma_\mu < 0$ weights (`surf dB = 3.73e-13, surf dQ = 1.23e-13` in Unit Test #31).
3. **Unbiased Signed Negative-Flux Oversampling (`--cf-mode signed`, used at $E_{\text{lab}} \ge 400\,A\;\text{MeV}$ with $M_{\text{over}} = 15$):** Draws Poisson candidates from the strict envelope $V_{\text{env}} = |d\Sigma_0^*| + |d\boldsymbol{\Sigma}^*|$, samples continuous thermal Breit–Wigner resonance masses $P(m) \propto A_R(m) m^2 T K_2(m/T)$, accepts with probability $|\Phi|/V_{\text{env}} \le 1$, assigns weight $\operatorname{sgn}(\Phi)/M_{\text{over}}$, and applies the same two-pass $2\times 2$ $(\lambda_+, \lambda_-)$ surface $(B_{\text{surf}}, Q_{\text{surf}})$ projection.

---

## 9. Self-Adjoint Cauchy Exterior Halo Complement & 5-Invariant Conservation Audit

At the initial freeze-out slice $t = t_{\text{start}}$, part of the baryon ensemble already lies in the dilute exterior $n_{B,E}(t_{\text{start}}, \mathbf{x}) < n_{\text{fr}}$ outside the 4D dense worldtube $\mathcal{V} = \{(t,\mathbf{x}) \in [t_{\text{start}}, t_{\max}]\times V : n_{B,E}(t,\mathbf{x}) \ge n_{\text{fr}}\}$. Because CIC deposition is a linear operator $\rho_c = (M_{\text{ev}}\Delta V)^{-1}\sum_p W_{p\to c}$, `capture_halo_complement` (`include/sim/qmd_ensemble.cuh`) constructs its exact self-adjoint exterior indicator $w_{\text{halo},p} = 1 - \sum_{m=0}^7 w_{8,p}[m]\,M_{c_{8,p}[m]} \in [0, 1]$ ($M_c = \mathbb{I}[n_{B,E}(t_{\text{start}}, c) \ge n_{\text{fr}}]$), satisfying:

$$
B_{\text{halo}}(t_{\text{start}}) + \Delta V\sum_{c:\,M_c=1} J_B^0(t_{\text{start}}, c) \equiv B_{\text{tot}}, \qquad
Q_{\text{halo}}(t_{\text{start}}) + Q_\pi + \Delta V\sum_{c:\,M_c=1} J_{Q,B}^0(t_{\text{start}}, c) \equiv Q_{\text{tot}}
$$

**identically to $10^{-14}$**! By 4D Gauss's theorem on $\partial\mathcal{V}$, $\int_{\Sigma_{\text{lat}}\cup\Sigma_{\text{cap}}} J^\mu\,d\Sigma_\mu = \Delta V\sum_{M_c=1} J^0(t_{\text{start}}, c)$ in the continuum/high-$M_{\text{ev}}$ limit. Meanwhile, exterior wavepackets that never enter the dense region (`ever_dense == 0`) continue propagating under long-range Coulomb and MDI tail forces until $t = t_{\max}$, and `build_cooper_frye_final_state` assigns them their asymptotic $t = t_{\max}$ deflected momenta normalized to the exact Cauchy exterior proton and neutron budgets $(Q_{\text{halo}}, N_{\text{halo}})$. Every run prints and logs `CooperFryeConservationReport` (`B, Q, E, |P|` across `qmd_initial`, `hcgf_surface`, `cf_particlized`, `halo_baryons`, `free_pions`, and `total_asymptotic`).

---

## 10. Zero-Copy 64-Byte-Aligned `CTRP` Binary Format, TOML Decks & 32-Test Verification Suite

1. **Declarative TOML Input Decks (`include/io/config_file.cuh`):** Zero-dependency parser supporting `[run]`, `[system]`, `[physics]`, `[freezeout]`, and `[output]` sections with deterministic CLI override precedence (`./build/cluster_transport_fp32 deck.toml --eos md-stiff`) and automatic `config_resolved.toml` + `run_manifest.json` provenance logging.
2. **64-Byte-Aligned `CTRP` v1 Columnar Binary (`include/io/columnar_io.cuh` & `python/cluster_transport_io.py`):** 128-byte header (`magic = "CTRP"`, `0x50525443`) followed by 16 typed SoA columns (`event_id, pdg_id, species_id, A, Z, origin, weight, t, x, y, z, E, px, py, pz, mass`), each padded to a 64-byte SIMD/Arrow cache-line boundary (`(offset + 63) & ~63`, $\sim 52\;\text{B/row}$). `ctio.load_particles("particles_final.ctrp", backend="polars")` memory-maps all 16 columns zero-copy into Polars/Pandas DataFrames in milliseconds and provides `audit_conservation()` and `trace_flow_streamlines()` over 24-field `HCGF` snapshots.
3. **32-Test Automated GPU Verification Suite (`src/tests.cu`, `./build/cluster_transport_tests`):** Verifies all 58 species & PDG codes, threshold kinematics to $10^{-13}$, 47 Breit–Wigner norms & 62 inelastic channels, Boltzmann collision rates to $0.05\%$, $2\leftrightarrow 1$ and full chemical network detailed balance, dynamic cluster nucleosynthesis, EoS saturation & $m^*/m = 0.700$, Vlasov spinodal growth, Illinois in-medium collision conservation to $8.1\times 10^{-15}$, Huber–Aichelin Wolf detailed balance to $1.6\times 10^{-16}$, TMEP Zhang/Ono/Colonna box & slab benchmarks, Slater+CoMD antisymmetrization & Lorentz wavepacket $\partial V_{\text{LC}}/\partial\mathbf{p}_i$ to $7.4\times 10^{-11}$, 4D Cornelius direct/outward/signed $(B, Q)$ conservation to $10^{-13}$, and covariant MD $T_B^{\mu\nu}$ + $4\times 4$ Eckart boost invariance (Test #32).

---

## 11. Brutally Honest Critical Evaluation: Approximations, Trade-Offs & Physical Limitations

In the interest of complete scientific transparency, below is an unflinching audit of **every** physical approximation, regime limitation, and numerical trade-off present in the current model:

1. **Truncation of the Freeze-Out HRG at $A_{\max} = 6$ (Low-Energy `90–250 A MeV` & Spectator ${}^4\text{He}$ Surrogate Effect):**
   - **What happens:** The species catalog stops at $A = 6$ (${}^6\text{He}, {}^6\text{Li}$, $Z \le 3$) and contains **no** intermediate-mass fragments (IMFs, $Z = 3\text{--}20$) or heavy spectator evaporation residues ($A \sim 10\text{--}150$). In cold, low-entropy nuclear matter ($E_{\text{lab}} = 90\text{--}250\,A\;\text{MeV}$ or peripheral spectator rapidities $|y_0| \approx 0.9\text{--}1.1$, where $T_{\text{fr}} \approx 3\text{--}6\;\text{MeV}$ and $\mu_B \approx 930\;\text{MeV}$), real nuclear matter partitions a large fraction of its baryon number into heavy fragments ($B/A \approx 8.0\text{--}8.5\;\text{MeV}$). Because ${}^4\text{He}$ is the **most tightly bound species in the $A \le 6$ table** ($B/A = 7.074\;\text{MeV}$, far deeper than $d$ at $1.11\;\text{MeV}/A$, $t$ at $2.83\;\text{MeV}/A$, or ${}^6\text{Li}$ at $5.33\;\text{MeV}/A$), thermodynamic $(n_B, e_{\text{th}})$ matching is forced to channel heavy-fragment baryon weight into ${}^4\text{He}$ as an energetically bound surrogate!
   - **Observable consequence:** Below $E_{\text{lab}} \lesssim 250\,A\;\text{MeV}$, ${}^4\text{He}$ yields are systematically overpredicted ($\sim 35\text{--}48$ vs. FOPI $Z=2$ $\sim 12\text{--}18$) while loosely bound deuterons $d$ are correspondingly underpredicted at $90\text{--}150\,A\;\text{MeV}$, and $dN({}^4\text{He})/dy_0$ exhibits spectator-rapidity $|y_0| \approx 1$ horns where real spectators form $Z \ge 3$ residues. Above $E_{\text{lab}} \ge 400\,A\;\text{MeV}$ (where central participant matter vaporizes into $A \le 6$ clusters and nucleons at $T_{\text{fr}} \simeq 12\text{--}33\;\text{MeV}$), $p, d, t, {}^3\text{He}, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$ yields agree closely with FOPI across 4 orders of magnitude.
   - **How to remove in future work:** Couple cold $T_{\text{fr}} < 6\;\text{MeV}$ patches to a Statistical Multifragmentation Model (SMM / GEMINI++ evaporation afterburner) or include an effective heavy-droplet liquid-drop ensemble ($A > 6$).

2. **Low-Energy (`90–150 A MeV`) Elliptic Flow $v_2$ Sign Transition in Finite-Width AS-QMD vs. Mean-Field Vlasov-BUU:**
   - **What happens:** In FOPI data, mid-rapidity $v_2$ transitions from positive in-plane rotational flow ($v_2 \approx +0.02\text{ to }+0.045$ at $90\text{--}120\,A\;\text{MeV}$, driven by attractive mean-field orbital deflection) through $v_2 \approx 0$ around $150\text{--}200\,A\;\text{MeV}$ to negative out-of-plane squeeze-out ($v_2 \approx -0.06$ for $p$, $-0.11$ for $d$) at $400\text{--}1500\,A\;\text{MeV}$. While our Vlasov-BUU mode (`N_test = 20,000`) reproduces positive $v_2 \approx +0.015\text{ to }+0.035$ at $90\,A\;\text{MeV}$, compact-wavepacket AS-QMD ($\sigma_r = 0.85\;\text{fm}$ + Step-5 CoMD pairwise repulsive fermion-exchange kicks) yields near-zero proton $v_2 \approx -0.02$ and negative cluster $v_2(u_{t0} \approx 0.85) \approx -0.14$ at $90\text{--}150\,A\;\text{MeV}$ (confirmed unchanged even with `--anisotropy off`, proving it originates in the QMD Eckart velocity field rather than Pratt–Torrieri shear).
   - **Why:** Short-range $N$-body Gaussian density fluctuations at $\sigma_r = 0.85\;\text{fm}$ ($N = 1$ wavepacket per physical nucleon) plus stochastic CoMD exchange rotations damp coherent attractive orbital rotation at $E_{\text{lab}} \lesssim 150\,A\;\text{MeV}$, whereas across $250\text{--}1500\,A\;\text{MeV}$ QMD + `HCGF` + Pratt–Torrieri matches FOPI $v_1(y_0)$ and $v_2(u_{t0})$ quantitatively (`v_2(p) = -0.059` vs. FOPI `-0.058`, `v_2(d) = -0.122` vs. FOPI `-0.103` at $1.2\,A\;\text{GeV}$).

3. **Semi-Relativistic Euclidean Momentum Difference $(\Delta\mathbf{p})^2$ in Hama $U_{\text{MDI}}$:**
   - **What happens:** Standard QMD Hama MDI uses Euclidean 3-momentum difference $(\mathbf{p}_i/B_i - \mathbf{p}_j/B_j)^2$ rather than the Poincaré-invariant transverse four-momentum difference $-q_{T,ij}^2 = -(p_i - p_j)^2 + [(p_i - p_j)\cdot u_{ij}]^2$ of covariant RQMD/RBUU scalar-vector mean fields.
   - **Measured magnitude:** Directly benchmarked in Unit Test #32 at boost rapidity $y = 0.80$ ($\gamma = 1.337$): whereas our $4\times 4$ Eckart boost is exact to $< 0.2\;\text{MeV}$ for a relativistic ideal gas, the non-invariant $(\Delta p_z)^2$ contraction in $U_{\text{MDI}}$ shifts rest-frame $e^*$ by $2.4\;\text{MeV}$ (`-15.21 MeV -> -17.62 MeV`, compared to a catastrophic $62\;\text{MeV}$ error prior to the $4\times 4$ Eckart boost). Replacing $(\Delta\mathbf{p})^2$ by pair-CM $(\Delta\mathbf{p}_{ij}^*)^2$ with its corresponding canonical $\partial(\Delta\mathbf{p}_{ij}^*)^2/\partial\mathbf{p}_i$ velocity derivative is a clean future extension above $2\,A\;\text{GeV}$.

4. **Coarse-Graining Ensemble Shot-Noise Criterion $M_{\text{ev}}\,\Delta V\,n_{\text{fr}} \gg 1$:**
   - **What happens:** By default, `cg_smooth_passes = 0` (raw trilinear CIC without 3D spatial smoothing) is used so directed and elliptic flow velocity gradients $\nabla\mathbf{v}_E$ and shear $P_{\text{qp}}^{*xz}$ are not diffusively smeared. On a $56^3$ grid over $68^3\;\text{fm}^3$ ($\Delta V = 1.790\;\text{fm}^3$), a **single nucleon** in one event deposits peak CIC density $(M_{\text{ev}}\Delta V)^{-1}$.
   - **Quantitative threshold:** If $M_{\text{ev}} = 20$, $(20 \times 1.79)^{-1} = 0.0279\;\text{fm}^{-3} > n_{\text{fr}} = 0.020\;\text{fm}^{-3}$, so individual free nucleons blink grid cells across $n_{\text{fr}}$ (`neg_flux ~ 40%`, causing $+5\text{--}13\%$ Gauss discretization drift). At production statistics $M_{\text{ev}} \ge 1{,}000$, $(M_{\text{ev}}\Delta V)^{-1} = 5.6\times 10^{-4}\;\text{fm}^{-3} = 0.028\,n_{\text{fr}}$ ($M_{\text{ev}}\Delta V n_{\text{fr}} = 35.8 \gg 1$), reducing negative flux to $0.17\text{--}0.43\%$ and closing 4D Gauss baryon and charge conservation to **$< 0.3\%$**! Users running small exploratory ensembles ($M_{\text{ev}} < 200$) at low $n_{\text{fr}}$ should enable `cg_smooth_passes = 1` or increase $n_{\text{fr}}$.

5. **Direct Vacuum Mass-Shell Particlization at $n_{\text{fr}} = \rho_0/8$ Without Hadronic Afterburner (`GhostFreeStream`):**
   - **What happens:** Emitted Cooper–Frye clusters and nucleons materialize directly onto asymptotic vacuum pole masses (`GhostFreeStream`, zero remelting back into QMD and zero post-freeze-out hadronic rescattering or post-freeze-out Coulomb acceleration for CF particles, whereas `ever_dense == 0` exterior halo nucleons *do* propagate through the full Coulomb + MDI tail to $t_{\max}$). Because nuclear + Coulomb interaction energy at $n_{\text{fr}} = 0.020\;\text{fm}^{-3}$ is still $\approx -2\text{ to }-3\;\text{MeV}/A$ (and macro-element kinetic calibration `e_stretch` adjusts rest-frame thermal kinetic energy, not lab-boosted kinetic energy uniformly), total asymptotic energy $E_{\text{final}}$ typically differs from $E_{\text{initial}}$ by $0.2\text{--}1.5\%$.

6. **CoMD Stochastic Exchange vs. Exact Antisymmetrized Equations of Motion (FMD/AMD) & Peak Collision Overflows:**
   - **What happens:** True FMD/AMD evolves centroids under $\dot{r}_\alpha = \{r_\alpha, \langle\Psi|\hat{H}|\Psi\rangle / \langle\Psi|\Psi\rangle\}$ using the inverse overlap matrix $B^{-1}$ at $O(N^4)$ cost per event. Our CoMD approach (`--antisym on`) instead combines $O(N^2)$ Hartree-like Gaussian equations of motion with a local $12\times 12$ Cholesky Slater collision projector and Step-5 stochastic pairwise $\det B$-ascending rotations ($f_{\max} = 0.85$), maintaining the quantum Fermi plateau at $O(N^2)$ GPU speed without full AMD coherent cluster-breakup matrix forces.
   - **Collision Probability Overflows ($P_{\text{coll}} > 1$):** At $\sigma_r = 0.85\;\text{fm}$, peak two-Gaussian overlap at $r_{ij} \to 0$ is $(4\pi L)^{-3/2} = 0.0365\;\text{fm}^{-3}$ (or $\gamma_{ij}\times 0.0365\;\text{fm}^{-3}$ with Lorentz contraction). For large $\sigma_{\text{tot}} \sim 60\;\text{mb} = 6.0\;\text{fm}^2$ and $\Delta t_{\text{sub}} = 0.10\text{--}0.20\;\text{fm}/c$, head-on $r_{ij} \approx 0$ pairs can reach $P_{\text{coll}} = v_{\text{rel}}\sigma_{\text{tot}}\rho_{ij}^{\text{LC}}\Delta t_{\text{sub}} > 1$, which is logged transparently in `prob_overflows` (`Max Prob Seen`) and removable by increasing `--substeps` (`4` or `8`).

7. **High-$u_{t0}$ Cluster $v_2$ Tail Steepness Under Exponential Pratt–Torrieri Stretching:**
   - Because Pratt–Torrieri maps $\mathbf{p}_A^* = \kappa_E\mathbf{\Lambda}\mathbf{q}_A$ inside the thermal Boltzmann/Jüttner exponential $\exp(-E_A^*(\mathbf{\Lambda}^{-1}\mathbf{p}_A^*)/T)$, at fixed scaled transverse four-velocity $u_{t0} = p_T / (A m_N u_{\text{proj}})$ the exponent scales proportionally to cluster mass number $A$: $p_T^2 / (2 A m_N T) = \frac{1}{2} A (m_N u_{\text{proj}}^2 / T) u_{t0}^2$. For $u_{t0} \lesssim 0.85$, this produces realistic mass-ordered $v_2(p) < v_2(d) < v_2(t)$ matching FOPI; in the extreme tail $u_{t0} > 0.9\text{--}1.1$ for $A = 3, 4$, exponential anisotropy can become slightly steeper than linear Grad 14-moment $\delta f$, which is why FOPI comparisons evaluate $v_2(u_{t0})$ over the controlled thermal-flow window $u_{t0} < 1.0$.
