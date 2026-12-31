# Simulation Input Decks (`configs/`)

Every simulation in `cuda-cluster-transport` can be launched directly from a declarative `.toml` (or `.ini`) input file, with optional command-line overrides placed **after** the filename:

```bash
# Run a deck directly
./build/cluster_transport_fp32 configs/auau_1000_cs2peak_best.toml

# Override any key on the CLI (e.g., higher statistics or different energy/output folder)
./build/cluster_transport_fp32 configs/auau_1000_cs2peak_best.toml \
  --elab-amev 600 --nevents 500 --out runs/auau_600_custom
```

## Available Input Decks

| File | System & Energy | Physics Model | Output Mode |
| :--- | :--- | :--- | :--- |
| [`auau_400_sm_md.toml`](auau_400_sm_md.toml) | $\text{Au}+\text{Au}$ @ `0.4 A GeV` | Simple 2-term Soft Skyrme + Hama MDI (`SM-MD`, $K_0 = 215\;\text{MeV}$) | 4D Cooper–Frye `CTRP` particles + `HCGF` grids |
| [`auau_1000_cs2peak_best.toml`](auau_1000_cs2peak_best.toml) | $\text{Au}+\text{Au}$ @ `1.0 A GeV` | Direct analytic $c_s^2 \to 1/3$ + Gaussian peak + 4D MDI + extended $E_{\text{sym}}$ (11D MAP) | 4D Cooper–Frye `CTRP` particles + `HCGF` grids |
| [`auau_1200_qmd.toml`](auau_1200_qmd.toml) | $\text{Au}+\text{Au}$ @ `1.2 A GeV` | Direct analytic $c_s^2$-peak + 4D MDI + extended $E_{\text{sym}}$ | 4D Cooper–Frye `CTRP` particles + `HCGF` grids |
| [`auau_1500_cs2peak_best.toml`](auau_1500_cs2peak_best.toml) | $\text{Au}+\text{Au}$ @ `1.5 A GeV` | Direct analytic $c_s^2$-peak + 4D MDI + extended $E_{\text{sym}}$ | Deterministic GPU `integrate` $(y, p_T)$ grid JSON |
| [`auau_1200_antisym_lorentz_qmd.toml`](auau_1200_antisym_lorentz_qmd.toml) | $\text{Au}+\text{Au}$ @ `1.2 A GeV` | Antisymmetrized Slater+CoMD + Lorentz-contracted QMD (CPC test run) | 4D Cooper–Frye `CTRP` particles |
| [`auau_400_buu_hydro.toml`](auau_400_buu_hydro.toml) | $\text{Au}+\text{Au}$ @ `0.4 A GeV` | Grid Vlasov–BUU (`--mode hic`) + HCGF freeze-out | `CTRP` particles + `CHYD`/`HCGF` grids |
| [`tmep_ono_pion_box.toml`](tmep_ono_pion_box.toml) | Periodic box ($T = 60\;\text{MeV}$) | TMEP Ono et al. (2019) $NN \leftrightarrow N\Delta \leftrightarrow N\pi$ chemical benchmark | Time-series CSV + `CTRP` |

---

## TOML Key Reference

All keys are case-insensitive; hyphens (`-`) and underscores (`_`) are interchangeable.

### `[run]`
- `mode`: `"qmd"` (batched GPU QMD), `"hic"` (grid Vlasov–BUU), or `"box"` (periodic box)
- `nevents`: number of parallel QMD events on GPU (`100`–`10000`)
- `steps`, `dt_fm`, `substeps`: number of time steps, step size $[\text{fm}/c]$, collision substeps per step
- `box_fm`, `grid`: cubic `HCGF` box side length $[\text{fm}]$ and grid cells per axis (`56` or `68`)
- `qmd_sigma_fm`: Gaussian wavepacket width $\sigma_r\;[\text{fm}]$ ($L = \sigma_r^2$, default `0.85`)
- `seed`: Philox-4x32-10 PRNG seed (exact reproducible runs)

### `[system]`
- `A_nuc`, `Z_nuc`: projectile/target mass and charge numbers (e.g., `197`, `79` for $^{197}\text{Au}$)
- `elab_amev`: laboratory beam kinetic energy per nucleon $[\text{MeV}]$
- `impact_b_fm`: impact parameter $b\;[\text{fm}]$ (e.g. `4.70` for FOPI $0.25 < b_0 < 0.45$)

### `[physics]`
- `eos`: `"md-soft"` (`SM-MD`), `"md-stiff"` (`HM-MD`), `"skyrme-soft"`, `"skyrme-stiff"`, or `"chieft"` (customizable via `k0_mev`, `q0_mev`, `eos_cs2_peak_*`)
- `k0_mev`, `q0_mev`: saturation incompressibility $K_0$ and skewness $Q_0\;[\text{MeV}]$
- `eos_cs2_peak_amp`, `eos_cs2_peak_up`, `eos_cs2_peak_wp`: direct analytic $c_s^2(u) \to 1/3$ + Gaussian peak height, peak density $u_{\text{peak}} = n_{\text{peak}}/n_0$, and width $w_{\text{peak}}$
- `cmd_mev`, `lam_md_gev`, `md_sat_kappa`, `md_lam_beta`: 4-parameter saturating Lorentzian MDI
- `esym_mev`, `lsym_mev`, `ksym_mev`, `md_iso_mev`: symmetry energy $E_{\text{sym}}(\rho_0), L, K_{\text{sym}}$ and isovector MDI $C_{\text{md,iso}}$
- `coulomb`, `pauli`, `antisym`, `lorentz_qmd`: boolean toggles (`true`/`false`)
- `inel_model`: `"huber-aichelin"`, `"tmep-ono"`, or `"parametric"`
- `in_medium_ec`, `in_medium_xs`, `xs_screen_nu`, `xs_screen_nu_hi`, `xs_screen_p0_gev`, `gmat_p0_gev`: in-medium cross-section screening and $G$-matrix Pauli-overlap scale

### `[freezeout]`
- `fo_surface`: `"cooper-frye"` (4D Cornelius hypersurface) or `"discrete"`
- `cf_mode`: `"sample"` (Monte Carlo `CTRP` particles) or `"integrate"` (deterministic $(y, p_T)$ Fourier grid JSON)
- `wigner_hcgf`, `wigner_sigma`, `wigner_samples`: persistent Wigner phase-space `HCGF` deposition
- `n_fr_fm3`, `min_t_fr`, `fo_oversample`, `anisotropy`, `forbid_alpha_cond`, `max_cluster_a`, `decay_final`: freeze-out hypersurface and quantum HRG parameters

### `[output]`
- `output_dir`: output directory for `particles.ctrp`, `run_config.toml`, `timeseries.csv`, `frames/`, and `tmunu/`
- `out_cf_grid`: output JSON path when `cf_mode = "integrate"`
- `frames_every`, `tmunu_every`: step cadence for intermediate `CTRP` snapshots and 24-field `HCGF` $T^{\mu\nu}$ grids
