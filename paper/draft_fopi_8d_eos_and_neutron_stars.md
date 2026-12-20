# Dense Nuclear Equation of State, Saturating Momentum-Dependent Mean Field, and Neutron-Star Structure from Heavy-Ion Flow at $0.4\text{--}1.5\;A\,\mathrm{GeV}$

**Oleh Savchuk$^{1}$, Pawel Danielewicz$^{2}$, William Lynch$^{2}$, and Jérôme Margueron$^{1}$**

*$^{1}$International Research Laboratory on Nuclear Physics and Astrophysics, Michigan State University and CNRS, East Lansing, MI 48824, USA*  
*$^{2}$Department of Physics and Astronomy and the Facility for Rare Isotope Beams, Michigan State University, East Lansing, MI 48824, USA*

## Abstract

We extract the equation of state (EoS) and single-particle momentum-dependent mean field of compressed nuclear matter via an eight-dimensional (8D) Bayesian analysis of proton and light-cluster ($d$, $t$, ${}^3\mathrm{He}$, ${}^4\mathrm{He}$) directed and elliptic flow in semi-central $\mathrm{Au}+\mathrm{Au}$ collisions at $E_{\mathrm{lab}} = 0.4\text{--}1.5\;A\,\mathrm{GeV}$ measured by the FOPI Collaboration. Using GPU-accelerated relativistic quantum molecular dynamics (QMD) with 6D Wigner phase-space coarse-graining, Pratt--Torrieri momentum-anisotropic signed Cooper--Frye freeze-out, and sub-percent surface energy conservation, we simultaneously infer $(K_0, Q_0, m^*_0/m_N, \Lambda_0, \kappa_{\mathrm{md}}, \beta_\Lambda, L, K_{\mathrm{sym}})$ across $28$ design points ($67{,}200$ simulated heavy-ion events). We find strong evidence ($>99\%$ posterior probability) that the repulsive momentum-dependent potential saturates sub-linearly above nuclear saturation density ($\kappa_{\mathrm{md}} = 0.50^{+0.04}_{-0.08}$, stabilizing the Landau effective mass near $m^*/m_N \approx 0.79$ up to $3\,n_0$). Cold symmetric-matter pressure at twice saturation density is constrained to $P_{\mathrm{SNM}}(2\,n_0) = 13.5^{+1.8}_{-1.6}\;\mathrm{MeV\,fm^{-3}}$ ($14.3^{+2.2}_{-1.9}\;\mathrm{MeV\,fm^{-3}}$ with $13\text{--}16\%$ correlated $v_1$ systematic uncertainties), remaining invariant to within $0.1\;\mathrm{MeV\,fm^{-3}}$ when free protons are excluded from the likelihood. Propagating the inferred EoS to $\beta$-equilibrated neutron-star matter matched to a BPS + Douchin--Haensel SLy4 crust yields an adiabatic speed of sound crossing the conformal value $c_s^2/c^2 = 1/3$ at $n_B \approx 2.54\,n_0$, a canonical radius $R_{1.4} = 12.11^{+0.46}_{-0.61}\;\mathrm{km}$, dimensionless tidal deformability $\Lambda_{1.4} = 355^{+92}_{-101}$, and maximum mass $M_{\mathrm{TOV}} = 2.30^{+0.13}_{-0.34}\,M_\odot$, in quantitative agreement with NICER and LIGO/Virgo GW170817 observations.

---

## I. Introduction

Heavy-ion collisions at beam kinetic energies $E_{\mathrm{lab}} = 0.4\text{--}1.5\;A\,\mathrm{GeV}$ compress nuclear matter to baryon densities $n_B \approx 1.5\text{--}2.8\,n_0$ ($n_0 = 0.16\;\mathrm{fm^{-3}}$), bridging the density regime constrained by chiral effective field theory ($\chi\mathrm{EFT}$, $n_B \lesssim 1.5\text{--}2.0\,n_0$) and the interiors of canonical $1.4\,M_\odot$ neutron stars ($n_c \approx 2.5\text{--}3.0\,n_0$). Extracting the cold symmetric nuclear matter pressure $P_{\mathrm{SNM}}(n_B)$ and symmetry energy $E_{\mathrm{sym}}(n_B)$ from collective flow observables ($v_1$ and $v_2$) requires resolving two tightly coupled effects in microscopic transport theory:

1. **Momentum-dependent mean-field degeneracy:** Transverse squeeze-out ($v_2 < 0$) responds jointly to the static density-dependent pressure and to the momentum-dependent optical potential $U(n_B, p)$. Standard Gale--Bertsch--Das Gupta (GBD) parameterizations assume linear density scaling of the Fock exchange term, driving the effective mass $m^*(n_B, p_F)/m_N$ monotonically downward at suprasaturation densities.
2. **Light-cluster formation and energy conservation:** At SIS18 energies, a large fraction of midrapidity baryons emerge bound in light nuclei ($d$, $t$, ${}^3\mathrm{He}$, ${}^4\mathrm{He}$), making proton-only flow sensitive to cluster formation and requiring strict four-momentum and mean-field energy conservation across the freeze-out hypersurface.

In this work, we address both challenges simultaneously within a unified GPU-accelerated relativistic QMD + signed Cooper--Frye framework and confront the resulting nuclear EoS directly with multi-messenger neutron-star observations.

---

## II. Transport Model and 8D Mean-Field Parameterization

Nucleons and resonances propagate as Lorentz-contracted Gaussian wavepackets ($L = 0.7225\;\mathrm{fm^2}$, $\sigma_r = 0.85\;\mathrm{fm}$) on a $100^3$ spatial lattice ($\Delta x = 0.50\;\mathrm{fm}$, box size $50\;\mathrm{fm}$) integrated until full spectator exit ($t_{\max} = 61\text{--}91\;\mathrm{fm}/c$). Coarse-grained conserved currents and stress-energy tensors are evaluated via persistent $12$-point 6D Wigner sampling per nucleon. Hadronization into $58$ nuclear and hadronic species occurs across the $n_{\mathrm{fr}} = 0.020\;\mathrm{fm^{-3}}$ isodensity hypersurface via deterministic signed Cooper--Frye integration including the full mean-field potential work ($|\Delta E_{\mathrm{CF}}|/E_{\mathrm{surf}} < 0.05\%$ at $1.0\text{--}1.5\;A\,\mathrm{GeV}$ and $< 0.9\%$ at $0.4\;A\,\mathrm{GeV}$) and the $3\times 3$ Pratt--Torrieri local momentum-anisotropy deformation matrix $\boldsymbol{\Lambda}$, which preserves cell-by-cell longitudinal and transverse effective temperature differences ($T_\parallel \neq T_\perp$, $T_x \neq T_y$).

To allow high-density saturation of the momentum-dependent exchange interaction without sacrificing exact saturation properties, the cold energy per baryon in symmetric nuclear matter ($u \equiv n_B / n_0$) is parameterized as

$$
\frac{E_{\mathrm{SNM}}}{A}(u) - m_N = E_{\mathrm{kin}}(u) + c_1 u + c_2 u^{4/3} + c_3 u^2 + c_4 u^3 + \frac{1}{2}\,C_{\mathrm{md}}\,u\,\psi(u)\,F_{\mathrm{md}}\!\bigl(p_F(u); \Lambda(u)\bigr),
$$

with high-density exchange saturation factor and density-dependent Lorentzian momentum range

$$
\psi(u) = \frac{1 + \kappa_{\mathrm{md}}}{1 + \kappa_{\mathrm{md}}\,u}, \qquad \Lambda(u) = \Lambda_0 \left[1 + \beta_\Lambda\bigl(u^{1/3} - 1\bigr)\right].
$$

At every point in the 8D parameter space $\boldsymbol{\theta}_{8\mathrm{D}} = (K_0, Q_0, m^*_0/m_N, \Lambda_0, \kappa_{\mathrm{md}}, \beta_\Lambda, L, K_{\mathrm{sym}})$, $(c_1, c_2, c_3, c_4)$ are solved analytically to fix $E_{\mathrm{SNM}}/A(n_0) - m_N = -16.0\;\mathrm{MeV}$, $P_{\mathrm{SNM}}(n_0) = 0$, $K_0$, and $Q_0$, while the isovector potential coefficients match $(E_{\mathrm{sym}}(n_0), L, K_{\mathrm{sym}})$ subject to $dP_{\mathrm{SNM}}/dn_B > 0$ up to $3\,n_0$.

---

## III. 8D Bayesian Inference from FOPI Flow ($0.4\text{--}1.5\;A\,\mathrm{GeV}$)

We train heteroscedastic Mat\'ern-$5/2$ Gaussian Process emulators across $28$ design points simulated at six FOPI $\mathrm{Au}+\mathrm{Au}$ beam energies ($0.4, 0.6, 0.8, 1.0, 1.2, 1.5\;A\,\mathrm{GeV}$; $0.25 < b_0 < 0.45$, $400$ events per energy) over $187$ thermal midrapidity targets: $dv_1/dy_0|_{y_0=0}$ ($p, d, A=3, {}^4\mathrm{He}$) and $v_2(u_{t0})$ ($p, d, t$; $|y_0| < 0.4,\; 0.24 \le u_{t0} < 1.0$).

![FOPI Flow Excitation Functions](../assets/aps_fig1_fopi_excitation.png)

![FOPI 6-Energy Elliptic Flow Profiles](../assets/aps_fig2_fopi_v2_profiles.png)

![8D Bayesian Posterior Corner Plot](../assets/aps_fig3_8d_corner.png)

![Extracted EoS, Symmetry Energy, Optical Potential, and Effective Mass](../assets/aps_fig4_eos_and_mdi.png)

| Parameter / Quantity | Baseline 8D Full ($4\%$ $v_1$ sys.) | Clusters-Only (No Protons) | Realistic $13\text{--}16\%$ $v_1$ Sys. |
| :--- | :---: | :---: | :---: |
| $K_0\;[\mathrm{MeV}]$ | $228.8^{+18.2}_{-18.5}$ | $232.1^{+17.8}_{-18.1}$ | $219.5^{+16.2}_{-15.7}$ |
| $Q_0\;[\mathrm{MeV}]$ | $-396^{+106}_{-81}$ | $-391^{+108}_{-84}$ | $-339^{+122}_{-101}$ |
| $m^*_0 / m_N$ | $0.789^{+0.064}_{-0.038}$ | $0.779^{+0.056}_{-0.036}$ | $0.846^{+0.023}_{-0.057}$ |
| $\Lambda_0\;[\mathrm{GeV}]$ | $0.578^{+0.193}_{-0.126}$ | $0.585^{+0.181}_{-0.128}$ | $0.745^{+0.059}_{-0.139}$ |
| $\kappa_{\mathrm{md}}$ | $0.498^{+0.038}_{-0.084}$ | $0.491^{+0.043}_{-0.095}$ | $0.461^{+0.062}_{-0.116}$ |
| $\beta_\Lambda$ | $+0.057^{+0.096}_{-0.070}$ | $+0.089^{+0.104}_{-0.082}$ | $+0.039^{+0.110}_{-0.063}$ |
| $L\;[\mathrm{MeV}]$ | $53.8^{+9.2}_{-7.7}$ | $53.1^{+9.4}_{-7.6}$ | $54.0^{+7.9}_{-7.2}$ |
| $K_{\mathrm{sym}}\;[\mathrm{MeV}]$ | $-131^{+61}_{-55}$ | $-116^{+64}_{-56}$ | $-128^{+61}_{-55}$ |
| **$P_{\mathrm{SNM}}(2\,n_0)\;[\mathrm{MeV\,fm^{-3}}]$** | **$13.5^{+1.8}_{-1.6}$** | **$13.6^{+1.8}_{-1.6}$** | **$14.3^{+2.2}_{-1.9}$** |

---

## IV. Speed of Sound and Neutron-Star Structure

![Speed of Sound and Pressure in SNM and PNM](../assets/aps_fig5_speed_of_sound.png)

![Neutron Star Mass-Radius Diagram](../assets/aps_fig6_neutron_star_mr.png)

Propagating the 8D posterior into $\beta$-equilibrated ($n, p, e, \mu$) neutron-star matter matched thermodynamically to a BPS + Douchin--Haensel SLy4 crust yields $c_s^2/c^2 = 1/3$ crossing at $n_B \approx 2.54\,n_0$, $P_{\mathrm{PNM}}(2\,n_0) = 20.7^{+6.3}_{-5.9}\;\mathrm{MeV\,fm^{-3}}$, canonical radius $R_{1.4} = 12.11^{+0.46}_{-0.61}\;\mathrm{km}$ ($n_c = 2.95\,n_0$), tidal deformability $\Lambda_{1.4} = 355^{+92}_{-101}$, $R_{2.0} = 11.85^{+0.42}_{-0.63}\;\mathrm{km}$, and $M_{\mathrm{TOV}} = 2.30^{+0.13}_{-0.34}\,M_\odot$ ($84.0\%$ of draws satisfy $M_{\mathrm{TOV}} \ge 1.95\,M_\odot$).

![High-Density Conformal Softening and Neutron Star M-R](../assets/aps_conformal_softening_cs2_and_mr.png)

Keeping the exact FOPI 8D $\beta$-equilibrated EoS up to $n_B = 2.5\,n_0$ and enforcing an asymptotic return to the conformal limit $c_s^2/c^2 \to 1/3$ above $2.5\,n_0$ leaves $R_{1.4}$ virtually invariant ($\Delta R_{1.4} \le 0.05\;\mathrm{km}$), rules out direct conformal clamping at $2.5\,n_0$ ($M_{\mathrm{TOV}} = 1.82^{+0.10}_{-0.12}\,M_\odot < 2.01\,M_\odot$), and shows that a $C^1$-matched supraconformal peak ($c_{s,\max}^2/c^2 \approx 0.53$ near $3.8\,n_0$ softening back to $1/3$ by $6\,n_0$) yields $M_{\mathrm{TOV}} = 2.06\,M_\odot$ ($2.03^{+0.18}_{-0.31}\,M_\odot$ across draws), reconciling SIS18 heavy-ion flow with PSR J0740+6620 ($2.08 \pm 0.07\,M_\odot$).
