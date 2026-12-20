# CUDA Relativistic Hadron & Light-Cluster ($A \le 6$) Transport

[![Build & Physics Verification Suite](https://img.shields.io/badge/tests-35%2F35%20passing-brightgreen)](#build--verification)
[![CUDA C++17](https://img.shields.io/badge/CUDA-C%2B%2B17-76B900?logo=nvidia&logoColor=white)](#build--verification)
[![Technical & Physics Guide](https://img.shields.io/badge/docs-TECHNICAL__AND__PHYSICS__GUIDE-0969da)](docs/TECHNICAL_AND_PHYSICS_GUIDE.md)
[![8D EoS & Neutron Stars](https://img.shields.io/badge/paper-8D%20EoS%20%26%20Neutron%20Stars-991b1b)](paper/fopi_8d_eos_and_neutron_stars.pdf)
[![CPC Manuscript](https://img.shields.io/badge/paper-CPC%20Manuscript-b31b1b)](paper/cpc_manuscript.tex)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!IMPORTANT]
> **Disclaimer & AI-Built Physics Playground:** This codebase is a **Gemini 4 Carbon** product (thanks Google!) and **requires independent testing and physics validation** before production or publication use. At the same time, it is remarkable that with AI we can interactively build, debug, and play with such an advanced, self-contained CUDA C++17 heavy-ion laboratory on a single desktop GPU — uniting **both Grid Vlasov–BUU and Batched Ensemble QMD**, momentum-dependent Skyrme + Coulomb interactions, 6D Pauli blocking, 58 hadronic & nuclear species ($A \le 6$), and an exact **4D Cornelius Cooper–Frye** hypersurface particlizer, turning multi-day single-core CPU campaigns into two-minute interactive experiments.

## GPU vs. Single-Core CPU Performance Scaling (`RTX 3060 12 GB` vs. `Ryzen 5 5600X 1-Core`, Native `FP32`)

### 1. Grid Vlasov–BUU + Discrete Eckart HCGF Freeze-Out (`--mode hic`)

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

### 2. Batched GPU Ensemble QMD + 4D Cornelius Cooper–Frye (`--mode qmd --fo-surface cooper-frye`)

220-step central $\text{Au}+\text{Au}$ @ $1.2\,A\;\text{GeV}$ (`1 CUDA block = 1 QMD event` in shared memory, `SM` Skyrme + Lorentzian MDI + exact $\text{erf}(r/\sqrt{4L})/r$ Gaussian Coulomb, Warp-0 in-medium pair root-finding, 6D Wigner Pauli blocking, $\Delta/\pi$ reactions, on-GPU 24-field $68^3$ `HCGF` $T_B^{\mu\nu}$ coarse-graining, and $10\times$-oversampled 4D Cornelius Cooper–Frye $A \le 6$ particlization):

| QMD Events $M_{\text{ev}}$ | Initial Wavepackets ($394 \times M_{\text{ev}}$) | **RTX 3060 GPU** (Pure QMD) | **1 CPU Core** (Pure QMD, `4.00 s/ev`) | **QMD Kernel Speed-Up** | **RTX 3060 GPU** (QMD + 4D CF $10\times$) | **1 CPU Core** (Single-Process / `25`-ev Jobs) | **End-to-End Speed-Up** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `3,940` | **`1.11 s`** (`111 ms/ev`) | `40.3 s` | **`36.3×`** | **`19.0 s`** | `152.6 s` | **`8.0×`** |
| `100` | `39,400` | **`2.80 s`** (`28.0 ms/ev`) | `~400 s` (`6.7 min`) | **`~143×`** | **`15.3 s`** | `~672 s` / `~954 s` | **`~44×` / `~62×`** |
| `500` | `197,000` | **`12.17 s`** (`24.3 ms/ev`) | `~2,000 s` (`33.3 min`) | **`~164×`** | **`17.8 s`** | `~2,980 s` / `~4,771 s` | **`~168×` / `~269×`** |
| `1,000` | `394,000` | **`23.44 s`** (`23.4 ms/ev`) | `~4,000 s` (`1.11 h`) | **`~171×`** | **`27.9 s`** | `~5,865 s` / `~9,543 s` | **`~210×` / `~342×`** |
| `5,000` | `1,970,000` | **`111.44 s`** (`22.3 ms/ev`) | `~20,000 s` (`5.56 h`) | **`~179×`** | **`121.6 s`** (`2.0 min`) | `~28,945 s` (`8.0 h`) / `13.3 h` | **`~238×` / `~392×`** |
| **`10,000`** | **`3,940,000`** | **`224.79 s`** (`22.5 ms/ev`) | `~40,000 s` (`11.1 h`) | **`~178×`** | **`240.0 s`** (`4.0 min`) | `~57,795 s` (`16.1 h`) / `26.5 h` | **`~241×` / `~398×`** |

*Note: Single-core CPU QMD baselines (`taskset -c 0`, `AMD Ryzen 5 5600X`, `g++ -O3 FP32`) were measured directly at $M_{\text{ev}} = 2, 10, 25$ (`8.03 s`, `40.26 s`, `99.52 s` pure QMD = exact `4.00 s/event`; `43.5 s`, `152.6 s`, `238.6 s` with 4D Cornelius Cooper–Frye). Because each QMD event has $O(A^2)$ pairwise Skyrme + Lorentzian MDI + $\text{erf}$ Coulomb interactions that fit entirely inside per-SM shared memory on the GPU (`22.3 ms/event`), while GPU `HCGF` $T_B^{\mu\nu}$ deposition over `2M–4M` wavepackets adds only `~10–15 s` total, a `5,000`-event FOPI centrality point finishes in **`2.0 minutes`** on one consumer GPU instead of **`8–13 hours`** on a single CPU core.*

### 3. What "End-to-End Speed-Up" Means & Real Wall-Clock Time Saved

- **Pure QMD Kernel (`~179×` vs. 1 core):** Only stepping nucleons, $\Delta(1232)$, and pions (pairwise Skyrme + MDI + Coulomb forces, collisions, and Pauli blocking) with freeze-out disabled.
- **End-to-End (`~238×`–`392×` vs. 1 core):** Total wall-clock wait time from pressing `Enter` until final cluster & flow `.csv` files hit the disk — QMD evolution **+** depositing millions of wavepackets onto the 24-field $68^3$ $T_B^{\mu\nu}$ grid every 2 steps **+** 4D Cornelius hypersurface extraction **+** quantum $A \le 6$ EoS inversion and $10\times$ Cooper–Frye sampling (`8.0 h` in one single-core process sharing one Cornelius pass, or `13.3 h` split into `25`-event batch jobs).

| Practical Workflow | **1 CPU Core** (`Ryzen 5 5600X`) | **All 6 Cores / 12 Threads** (`Ryzen 5 5600X` @ 100%) | **Single `RTX 3060` GPU** | **Real Wall-Clock Time Won** |
| :--- | :---: | :---: | :---: | :--- |
| **Quick physics check** (`500` events + $10\times$ CF) | `~50 min` | `~7 min` | **`18 sec`** | Interactive (tweak & re-run on the spot) |
| **1 production point** (`5,000` events + $10\times$ CF) | `~8.0 hours` | `~65–75 min` | **`2.0 min`** | **2 min** instead of **> 1 hour** (or overnight on 1 core) |
| **Full 10-energy × 5-EoS × 2-$b$ FOPI scan** (`100` runs = `500,000` QMD events) | **`~33 days`** (`~800 h`) | **`~4–4.5 days`** (`~105 h`) | **`~2.5 hours`** *(measured)* | **One evening** instead of **half a week** on all CPU cores (or **a month** on 1 core) |

---

## Overview

GPU-native relativistic Vlasov–Boltzmann (BUU) heavy-ion transport and Eckart-frame hadron/cluster gas freeze-out (`HCGF`) in **CUDA C++17**, covering **58 species ($A \le 6$)**: nucleons ($p, n$), pions ($\pi^{\pm,0}$), $\Delta(1232)$ resonances, bound light nuclei ($d, t, {}^3\text{He}, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$), and 43 discrete TUNL nuclear resonances across $A = 2, 4, 5, 6$.

When `nvcc` is available, Cloud-in-Cell (CIC) Vlasov propagation, 3D separable spectral Poisson Coulomb solves, 6D phase-space Pauli blocking, cell sorting, counter-based Philox RNG, and stochastic reactions run natively on the GPU (`FP64` and `FP32` targets). Without `nvcc`, CMake compiles the same kernels through a zero-dependency C++17 host backend.

### 8D Bayesian FOPI (`0.4–1.5 A GeV`) Nuclear EoS, Saturating MDI & Neutron-Star Structure

- **Preprint Draft ([`paper/fopi_8d_eos_and_neutron_stars.pdf`](paper/fopi_8d_eos_and_neutron_stars.pdf), [`paper/fopi_8d_eos_and_neutron_stars.tex`](paper/fopi_8d_eos_and_neutron_stars.tex)):** Joint 8D Bayesian inference over $(K_0, Q_0, m^*_0/m_N, \Lambda_0, \kappa_{\mathrm{md}}, \beta_\Lambda, L, K_{\mathrm{sym}})$ across $67{,}200$ GPU QMD + signed 4D Cornelius Cooper–Frye events (`28` design points $\times$ `6` FOPI $\mathrm{Au}+\mathrm{Au}$ beam energies, $187$ midrapidity directed- and elliptic-flow targets for $p, d, t, A=3, {}^4\mathrm{He}$).
- **Key Findings:** $>99\%$ posterior evidence for sub-linear suprasaturation saturation of the momentum-dependent exchange potential ($\kappa_{\mathrm{md}} = 0.50^{+0.04}_{-0.08}$, stabilizing $m^*(n_B, p_F)/m_N \approx 0.79$ up to $3\,n_0$), proton-omission-invariant symmetric pressure $P_{\mathrm{SNM}}(2\,n_0) = 13.5^{+1.8}_{-1.6}\;\mathrm{MeV\,fm^{-3}}$ ($13.6^{+1.8}_{-1.6}$ clusters-only; $14.3^{+2.2}_{-1.9}$ with $13\text{--}16\%$ correlated $v_1$ systematics), conformal sound-speed crossing $c_s^2/c^2 = 1/3$ at $n_B \approx 2.54\,n_0$, and out-of-sample neutron-star predictions $R_{1.4} = 12.11^{+0.46}_{-0.61}\;\mathrm{km}$ and $\Lambda_{1.4} = 355^{+92}_{-101}$ (with high-density conformal softening $c_s^2/c^2 \to 1/3$ above $2.5\,n_0$ favoring a crossover-like peak $c_{s,\max}^2/c^2 \approx 0.53$ near $3.8\,n_0$ yielding $M_{\mathrm{TOV}} \approx 2.06\,M_\odot$).

<p align="center">
  <img src="assets/aps_fig4_eos_and_mdi.png" alt="8D Bayesian Extracted Nuclear EoS, Symmetry Energy, Optical Potential, and Effective Mass" width="76%">
  <img src="assets/aps_conformal_softening_cs2_and_mr.png" alt="High-Density Conformal Softening Speed of Sound and Canonical Neutron-Star Mass-Radius Diagram" width="88%">
</p>

---

## FOPI $\text{Au}+\text{Au}$ Benchmark ($0.09\text{–}1.50\,A\;\text{GeV}$, `SM` vs. `HM` with MDI)

60-run high-statistics FOPI $\text{Au}+\text{Au}$ momentum-dependent EoS benchmark (`90–1500 A MeV`, `scripts/run_fopi_qmd_all_energies.py` & `scripts/make_cpc_fopi_panel_figures.py`, $72{,}000$ full QMD collisions — $1{,}200$ central events and $2{,}400$ semi-central events $\times 20\times$ Cooper–Frye oversampling per energy per EoS in $4.17\;\text{h}$ on a single RTX 3060 GPU, $\sigma_r = 0.85\;\text{fm}$, centroid-relaxed Fermi-sea ground states with normal-ordered $(\nabla\rho_B)^2$ surface stabilization ($g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$) and deconvolved spin-resolved Slater/Wigner Pauli blocking, Lorentz-invariant pair-CM overlap $\rho_{ij,\text{inv}}$ & Poincaré-covariant $q_{T,ij}^2$ Hama/EDAD1 MDI ($C_{\text{md}} = -102.0\;\text{MeV}, \Lambda_{\text{md}} = 0.560\;\text{GeV}/c$), Danielewicz geometric + Dirac–Brueckner $G$-matrix overlapping-Fermi-sphere ($p_{\text{cm}} < 1.25\,p_F \approx 0.335\;\text{GeV}/c$, $\nu = 1.40$) in-medium $NN$ cross-section screening with Cugnon/SAID OPE elastic $t$-slope $B_{NN}(p_{\text{cm}})$, Huber–Aichelin OBE $NN \leftrightarrow N\Delta$, $NN \leftrightarrow \Delta\Delta$, and $N\Delta \leftrightarrow \Delta\Delta$ cross sections with channel-symmetric Migdal vertex dressing, covariant MD $T_B^{\mu\nu}$ with vertex $4\times 4$ Eckart boost, coarse-grained homogeneous mean-field floor $v_{\text{mf}}^{\text{coarse}}(n_{B,E}, \delta, e_{\text{kin}}^*)$ eliminating sub-grid cluster binding double-counting in $\varepsilon_E$, 2nd-order CIC ($\sigma_{\text{CIC}}^2 = \Delta x^2/6$) sub-cell Hubble velocity-gradient deconvolution, conserved quasi-pion 4-currents $(J_{q\pi}^\mu, J_{Q,q\pi}^\mu)$ with quantum Bose–Einstein $(\mu_\pi, \mu_{Q,\pi})$ 4D Cooper–Frye pion emission, Fermi-degeneracy-filtered Pratt–Torrieri viscous shear $\det\mathbf{\Lambda}=1$, non-condensing $A \le 6$ quantum HRG with $T_{\min}=3.0\;\text{MeV}$, Reynolds-preserving $10\times 20^3$ macro-element $SO(3)$-rotated `8×6×12` outward quadrature at $E_{\text{lab}} \le 250\,A\;\text{MeV}$, and $20\times$ signed Cooper–Frye oversampling at $E_{\text{lab}} \ge 400\,A\;\text{MeV}$) comparing **`SM`** (`md-soft`, $K_0 = 215\;\text{MeV}, m^*(p_F)/E_F = 0.758$) and **`HM`** (`md-stiff`, $K_0 = 380\;\text{MeV}, m^*(p_F)/E_F = 0.758$):

<p align="center">
  <img src="assets/fopi_qmd_yields_by_energy.png" alt="FOPI Central Au+Au Log-Scale Multiplicities Across Species and 10 Energies" width="100%">
  <img src="assets/fopi_qmd_v1_vs_y0_by_energy.png" alt="FOPI Semi-Central Au+Au Directed Flow v1(y0) Across Species and 10 Energies" width="100%">
  <img src="assets/fopi_qmd_v2_vs_ut0_by_energy.png" alt="FOPI Semi-Central Au+Au Elliptic Flow v2(u_t0) Across Species and 10 Energies" width="100%">
  <img src="assets/fopi_qmd_v2_vs_y0_by_energy.png" alt="FOPI Semi-Central Au+Au Elliptic Flow v2(y0) Across Species and 10 Energies" width="100%">
</p>

### TMEP Periodic-Box & Colliding-Slab Verification Suite (Batched QMD + Huber–Aichelin OBE)

Four-panel Transport Model Evaluation Project (TMEP) verification (`scripts/make_cpc_qmd_hcgf_figures.py`) covering Zhang et al. (*Phys. Rev. C* **97**, 034918, 2018) degenerate Fermi–Dirac Pauli blocking, Ono et al. (*Phys. Rev. C* **100**, 044617, 2019) $NN \leftrightarrow N\Delta \leftrightarrow N\pi$ chemical & isospin equilibration with Huber–Aichelin (*Nucl. Phys. A* **573**, 587, 1994) OBE cross sections, Colonna et al. (*Phys. Rev. C* **104**, 024603, 2021) zero-sound standing waves, and 1D colliding nuclear slabs:

<p align="center">
  <img src="assets/qmd_tmep_verification.png" alt="Batched-QMD TMEP Box and Colliding-Slab Verification Suite" width="100%">
</p>

### Antisymmetrized Fermionic QMD (`--antisym on`), Lorentz-Contracted Wavepackets (`--lorentz-qmd on`), & 24-Field `HCGF` 4D Cooper–Frye

Spin-resolved complex Hermitian **Slater-determinant Cholesky Gram-matrix projector** ($\|\mathbf{L}^{-1}\mathbf{b}\|^2$) + **CoMD $\det B$-ascending two-body fermion exchange** (Papa, Maruyama, & Bonasera, *Phys. Rev. C* **64**, 024612, 2001) + periodic 3-torus Bloch Slater occupation, **Maruyama Lorentz-contracted wavepackets** ($\rho_{ij,\text{coll}} = \gamma_{ij}(4\pi L)^{-3/2}e^{-r_{ij,\text{cm}}^2/(4L)}$) with exact canonical momentum-derivative velocities $\Delta\mathbf{v}_i^{\text{LC}} = \partial V_{\text{LC}}/\partial\mathbf{p}_i$, reaction-plane 24-field `HCGF` Eckart streamlines, and 4D Cornelius Cooper–Frye light-cluster $p_T$ spectra:

<p align="center">
  <img src="assets/qmd_hcgf_quantum_and_streamlines.png" alt="Antisymmetrized Lorentz-QMD, HCGF Streamlines, and 4D Cooper-Frye Spectra" width="100%">
</p>

### Microscopic Detailed Balance Verification (In-Medium `MDSoft` Jacobian & Bidirectional Chemical Relaxation)

<p align="center">
  <img src="assets/detailed_balance_md_meanfield.gif" alt="In-Medium Detailed Balance in Momentum-Dependent Mean Field" width="100%">
  <img src="assets/detailed_balance_chemical_relaxation.gif" alt="Bidirectional Chemical Relaxation to Detailed-Balance Equilibrium" width="100%">
</p>

---

## Physics Summary

Full derivations, cross-section formulas, detailed-balance Jacobians, covariant momentum-dependent stress–energy tensor & vertex $4\times 4$ Eckart boost, GPU shared-memory kernel layouts, binary file specifications, and a complete critical evaluation of model approximations are documented in **[`docs/TECHNICAL_AND_PHYSICS_GUIDE.md`](docs/TECHNICAL_AND_PHYSICS_GUIDE.md)**, **[`docs/PHYSICS_MANUAL.md`](docs/PHYSICS_MANUAL.md)**, and the companion **Computer Physics Communications** manuscript **[`paper/cpc_manuscript.tex`](paper/cpc_manuscript.tex)**.

- **Species & Resonances (`species.cuh`, `resonances.cuh`)**: 11 stable/ground species ($p, n, \pi^{\pm,0}, d, t, {}^3\text{He}, {}^4\text{He}, {}^6\text{He}, {}^6\text{Li}$) + 4 $\Delta(1232)$ states + 43 TUNL $A=2,4,5,6$ resonances with unit-normalized Blatt–Weisskopf Breit–Wigner spectral functions and sequential multi-step cascade decays.
- **Mean Field, Isovector MDI & Coulomb (`mean_field.cuh`, `qmd_ensemble.cuh`, `coulomb_poisson.cuh`)**: Density-dependent Skyrme (`skyrme-soft` $K_0=200$, `skyrme-stiff` $K_0=380\;\text{MeV}$), Hama/EDAD1-calibrated Lorentzian momentum-dependent (`md-soft` $K_0=215$, `md-stiff` $K_0=380\;\text{MeV}$, $C_{\text{md}} = -102\;\text{MeV}, \Lambda_{\text{md}} = 0.56\;\text{GeV}/c, m^*(p_F)/E_F \approx 0.758$), density-power symmetry energy $S_{\text{pot}}(\rho/\rho_0)^{\gamma_{\text{sym}}}$ (`--sym-gamma`, `--esym-mev`), and Lane isovector MDI $C_{\text{md,iso}}$ with neutron–proton effective-mass splitting $m_n^* \neq m_p^*$ (`--md-iso-mev`), paired with in-medium collision energy conservation (`--in-medium-ec <off|on|exact>`), normal-ordered $(\nabla\rho_B)^2$ surface stabilization ($g_{\text{sur}} = 4.5\;\text{MeV}\cdot\text{fm}^2$), and 3D spectral Poisson / Gaussian $\text{erf}$ Coulomb solvers.
- **Collisions, Geometric Screening, Huber–Aichelin OBE Cross Sections & Pauli Blocking (`stepper.cuh`, `cross_sections.cuh`, `inelastic_channels.cuh`, `pauli_blocking.cuh`)**: Cancellation-free relativistic kinematics ($Q^2 = |E_2\vec{p}_1 - E_1\vec{p}_2|^2 - |\vec{p}_1 \times \vec{p}_2|^2$), ERE/Kikuchi–Kawai/Cugnon $NN$ + Gaussian Glauber cluster elastic cross sections with Danielewicz geometric + Dirac–Brueckner $G$-matrix Fermi-sphere overlap ($p_0 = 0.335\;\text{GeV}/c$) in-medium $NN$ screening $\sigma_{\text{med}} = \sigma_0\tanh(\sigma_{\text{free}}/\sigma_0)$ ($\sigma_0 = \nu g_{\text{mat}}(p_{\text{cm}})\tilde{\rho}^{-2/3}$, `--xs-screen-nu 1.40`, `--gmat-p0-gev 0.335`) and Cugnon/SAID OPE $NN$ elastic $t$-slope $B_{NN}(p_{\text{cm}})$, **Huber–Aichelin (1994)** OBE $NN \leftrightarrow N\Delta(1232)$, $NN \leftrightarrow \Delta\Delta$, and $N\Delta \leftrightarrow \Delta\Delta$ cross sections and $\cosh(b(\sqrt{s})\cos\theta)$ angular distributions (`--inel-model <huber-aichelin|tmep-ono|parametric>`) with channel-symmetric Migdal spin–isospin vertex dressing and exact single- and double-spectral-integral Wolf/Liouville detailed balance, $2 \leftrightarrow 1$ resonance formation/decay, 82 reversible $2 \leftrightarrow 2$ inelastic channels, analytical isoscalar + isovector Landau effective-mass $(m_{n,p}^*/m)^2$ cross-section & angle-dependent Jacobian scaling (`--in-medium-xs <on|off>`), and 6D $(1 - f_3)(1 - f_4)$ Slater/Wigner Pauli blocking.
- **Batched GPU Ensemble QMD (`qmd_ensemble.cuh`, `--mode qmd`)**: Evolves $M_{\text{ev}}$ independent Quantum Molecular Dynamics events simultaneously in GPU shared memory (`1 CUDA block = 1 event`) with pairwise Gaussian Skyrme + density-power symmetry + isoscalar/isovector Lorentzian MDI + $(\nabla\rho_B)^2$ surface + exact $\text{erf}(r/\sqrt{4L})/r$ Coulomb forces, Warp-0 cooperative in-medium pair root-finding, $12\times 12$ complex Cholesky Slater Pauli blocking + 8-warp intra-/inter-nuclear CoMD fermion exchange, and on-GPU ensemble-averaged 28-channel `HCGF` $(T_B^{\mu\nu}, J_B^\mu, J_{Q,B}^\mu, J_{q\pi}^\mu, J_{Q,q\pi}^\mu)$ coarse-graining.
- **Eckart HCGF, Sub-Cell Deconvolution, Quasi-Pion $\mu_\pi$ & 3+1D Cornelius Cooper–Frye (`hcgf_io.cuh`, `cooper_frye_hypersurface.cuh`, `freezeout_clusters.cuh`)**: Combines vertex-frame $4\times 4$ Eckart boosts, exact 2nd-order CIC tent ($\sigma_{\text{CIC}}^2 = \Delta x^2/6$) sub-cell Hubble velocity-gradient deconvolution (`--subcell-deconv <on|off>`), 4D Cornelius hypercube hypersurface extraction (`--fo-surface cooper-frye`), interacting quantum Fermi/Bose $A \le 6$ cluster-gas EoS inversion, non-equilibrium quantum Bose–Einstein $(\mu_\pi, \mu_{Q,\pi})$ Cooper–Frye pion emission (`--cf-pions <on|off>`) closing $\partial_\mu(J_{Q,B}^\mu + J_{Q,q\pi}^\mu) \equiv 0$, and Fermi-degeneracy-filtered Pratt–Torrieri shear anisotropy ($p_i^* = \Lambda_{ij} q_j, \det\Lambda = 1$).

---

## Input Decks (`.toml`), Zero-Copy Columnar Binary (`CTRP`), & Polars / Pandas Analysis

Start any run directly from a human-readable `.toml` input file (with optional CLI overrides) and write a self-describing output directory (`--out <dir>`) containing 64-byte-aligned **`CTRP` columnar binary** tables (`magic = "CTRP"`) that memory-map **zero-copy** into **Polars** or **Pandas** in `< 1 ms`:

```bash
# 1. Start directly from a TOML input deck (any CLI flags passed afterward override deck keys!)
./build/cluster_transport_fp32 configs/auau_1200_qmd.toml --nevents 500 --out runs/auau_1200

# 2. Or inject your own external initial particle distribution (.ctrp binary or .csv)
./build/cluster_transport_fp32 configs/tmep_ono_pion_box.toml --init-particles my_init.ctrp

# 3. Quick CLI summary of yields, <pT>, and mid-rapidity v2 via Polars/Pandas
python3 python/cluster_transport_io.py runs/auau_1200
```

```python
import sys; sys.path.insert(0, "python")
import cluster_transport_io as ctio

# Auto-selects Polars if installed, else Pandas (or pass backend="polars" | "pandas")
run = ctio.load_run("runs/auau_1200")
df  = run.particles()          # Zero-copy 64B-aligned memmap -> DataFrame + y0, ut0, pt, v1, v2
ts  = run.timeseries()         # Step-by-step E_kin, E_pot, H_tot, reaction counters
sl  = run.streamlines(idx=-1)  # RK2 reaction-plane (x-z) Eckart fluid velocity streamlines DataFrame
print(run.yield_summary())     # Per-species dN/N_ev, <pT>, <E_kin>, and mid-rapidity v2

# Export directly to Parquet or HDF5, or write a custom initial state back to .ctrp
run.to_hdf5("runs/auau_1200/particles.h5")
```

---

## Repository Layout & Binary Formats

```text
├── CMakeLists.txt                  # Builds FP64, FP32, and test targets (CUDA GPU or C++17 host)
├── configs/                        # Ready-to-run TOML input decks (Au+Au QMD, Au+Au BUU+HCGF, TMEP box)
├── include/
│   ├── backend/                    # cuda_compat.cuh (DeviceBuffer, atomics), philox_rng.cuh
│   ├── io/                         # config_file.cuh (TOML/INI parser), columnar_io.cuh (64B CTRP binary)
│   ├── physics/                    # constants, species (PDG IDs), kinematics, cross_sections, resonances,
│   │                               # inelastic_channels, pauli_blocking, coulomb_poisson, mean_field
│   └── sim/                        # particles, grid, stepper, qmd_ensemble, cooper_frye_hypersurface,
│                                   # init_conditions, hydro_io, hcgf_io, freezeout_clusters, observables, flow_observables
├── python/
│   └── cluster_transport_io.py     # Zero-copy Polars / Pandas / NumPy / HDF5 reader, writer & streamlines
├── docs/
│   ├── TECHNICAL_AND_PHYSICS_GUIDE.md  # Complete derivations, GPU layout, design choices & critical audit
│   └── PHYSICS_MANUAL.md               # Companion equations and numerical algorithms reference
├── paper/
│   ├── cpc_manuscript.tex          # Elsevier Computer Physics Communications (elsarticle) manuscript
│   └── references.bib              # BibTeX bibliography
├── src/
│   ├── main.cu                     # Unified driver (TOML input + CLI), CTRP/HCGF/CHYD/CTR2 binary writers
│   └── tests.cu                    # 35-test automated physics, TMEP box/slab, I/O & conservation suite
└── scripts/                        # TMEP & FOPI benchmark runners and plotting utilities
```

- **`CTRP` (`--out <dir>` / `--out-particles <file.ctrp>`)**: 128-byte header (`magic = "CTRP"`, 64-byte aligned) + 16 contiguous 64-byte-aligned columns (`event_id: i32`, `pdg_id: i32`, `species_id: i16`, `A: i8`, `Z: i8`, `origin: i8`, `weight: f32`, `t, x, y, z, E, px, py, pz, mass: f32`) for zero-copy `np.memmap` ingestion into Polars and Pandas.
- **`HCGF` (`--tmunu-every <N>` / `--dump-tmunu-dir <dir>`)**: 88-byte header (`magic = "HCGF"`, `n_fields = 24`) + 24 `float32` `(nz, ny, nx)` grids over baryons ($B > 0$): `[0..9]` $T_B^{\mu\nu}$ (with $V_{\text{pot}}$ in $T_B^{00}$), `[10..13]` $J_B^\mu$, `[14..17]` $J_{Q,B}^\mu$, `[18..23]` Eckart $\varepsilon, P, n_B, \vec{v}_E$.
- **`CHYD` (`--dump-hydro-dir <dir>`)**: 88-byte header (`magic = "CHYD"`, `n_fields = 8`) + 8 `float32` `(nz, ny, nx)` grids (`rho_B_lab`, `rho_B_lrf`, `rho_Q_lab`, `e_tot_lab`, `eps_lrf`, `vx, vy, vz`).

---

## Build & Verification

```bash
# Configure and build (auto-detects nvcc; pass -DUSE_CUDA=OFF to force CPU host build)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run all 35 physics, TMEP box/slab & numerical conservation tests
ctest --test-dir build --output-on-failure -V

# Generate the 4-panel TMEP Box & Colliding-Slab verification figure
python3 scripts/run_tmep_benchmarks.py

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
