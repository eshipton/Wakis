# Model Context Protocol (MCP) Server (`wakis.mcp_server`)

The Model Context Protocol (MCP) is an open JSON-RPC 2.0 protocol (`modelcontextprotocol.io`) that lets AI coding and engineering assistants (such as Claude Code, Claude Desktop, or any MCP client) call structured tools, read read-only resources, and load domain prompts from a local server over standard input/output (`stdio`). `wakis.mcp_server` exposes Wakis electromagnetic simulations **through the 20 allowlisted templates of `wakis.templates` only** (the six core design templates plus 14 tutorial textbook templates spanning Chapters 01–10): the assistant selects a template, inspects its physical parameters and analytical design values, renders the computational mesh, runs a memory and wall-time preflight check (`wakis.estimate`), launches the time-domain FIT simulation in an isolated worker subprocess under hard resource caps (or exports the job folder for a remote machine), reads S-parameters and engineering metrics, and renders publication-styled plots (`wakis.figstyle`). The assistant never writes or executes arbitrary code through this server; all physical numbers come from the Wakis solver.

## Installation

Install Wakis with the `mcp` extra (requires Python $\ge 3.10$ for the `mcp>=2.3,<3` SDK):

```bash
pip install "wakis[mcp]"
```

Verify the CLI entry point and print the effective default configuration:

```bash
wakis-mcp --version
wakis-mcp --print-config
```

## Registering with Claude Code

Register `wakis-mcp` with Claude Code from the command line:

```bash
claude mcp add wakis -- wakis-mcp --workspace ./wakis-mcp-workspace
```

Or commit a project-scoped `.mcp.json` configuration (shipped at `docs/mcp/claude_code.mcp.json`):

```json
{
  "mcpServers": {
    "wakis": {
      "type": "stdio",
      "command": "wakis-mcp",
      "args": [
        "--workspace",
        "wakis-mcp-workspace",
        "--config",
        "wakis-mcp.config.json"
      ]
    }
  }
}
```

A reusable Claude Code skill file encoding the R1-R8 engineering design loop is shipped at `docs/mcp/skills/wakis-design-loop/SKILL.md`.

## Architecture

```mermaid
flowchart LR
    Client["MCP Client / Assistant"] <-->|"JSON-RPC 2.0 (stdio)"| Server["wakis-mcp (server.py / core.py)"]
    Server -->|"resolve_inside (no symlinks)"| Workspace["Workspace (models/<id>/, jobs/<id>/)"]
    Server -->|"subprocess.Popen argv list"| Worker["Worker (python -m wakis.mcp_server.worker)"]
    Worker -->|"reads model.json + job.json"| Workspace
    Worker -->|"writes status.json, results.json, results.npz, .s1p"| Workspace
```

## Registered Tools, Resources, and Prompts

### Tools

The table below lists all 11 tools registered by `wakis.mcp_server.server.create_server` (verified against `list_tools` in `tests/test_154_mcp_server.py::test_c15_docs_consistency`):

| Tool | Arguments | Returns | Read-Only |
| :--- | :--- | :--- | :--- |
| `list_templates` | *(none)* | `[{name, category, summary}]` for all 20 allowlisted templates | Yes |
| `describe_template` | `name` | `{name, summary, parameters, allowed_extra, results, run_defaults, validated_in}` | Yes |
| `build_model` | `template, parameters={}, name=None` | `{model_id, template, parameters, design, band_hz, n_freqs, mesh, structures, warnings}` (computes axes and CFL $\Delta t$ without calling `sim.build()`) | No |
| `preflight` | `model_id, where="local"` | `{n_cells, max_steps, host_bytes, gpu_bytes, seconds_upper_bound, budget, verdict, reasons, export_command}` via `wakis.estimate.estimate` | Yes |
| `run` | `model_id, where="local"\|"export"\|"remote", energy_decay=None, wait_s=0` | `{job_id, state, preflight, command?}` (always re-preflights; polls asynchronously via `anyio.sleep` when `wait_s > 0`) | No |
| `job_status` | `job_id` | `{job_id, state, elapsed_s, n_steps?, stopped_by?, peak_rss_bytes?, error?, log_tail}` | Yes |
| `list_jobs` | *(none)* | List of `job_status` dicts for all jobs in the workspace | Yes |
| `list_models` | *(none)* | `[{model_id, template, n_cells, band_hz}]` for all built models | Yes |
| `cancel_job` | `job_id` | Sends `SIGTERM` then `SIGKILL` to the verified worker PID and returns updated `job_status` | No |
| `get_results` | `job_id, max_points=101` | `{job_id, template, metrics, spectra, stopped_by, warnings, files}` with spectra decimated to `max_points` ($\le 1001$) | Yes |
| `render_plot` | `id, kind` | MCP `Image` content (`image/png`) + `{"path": "<workspace-relative PNG path>"}` for `kind` in `{"mesh", "s_parameters", "impedance", "spectra"}` | No |

### Allowlisted Templates (v1)

1. `rectangular_waveguide` (`wakis.templates.waveguides.rectangular_waveguide`) — analyzed with `waveguide_s_parameters` (`S11`, `S21`, power balance $|S_{11}|^2 + |S_{21}|^2$).
2. `slab_waveguide` (`wakis.templates.waveguides.slab_waveguide`) — analyzed with `slab_results` (`transmission`, `neff`, `neff_modes`).
3. `patch_antenna` (`wakis.templates.antennas.patch_antenna`) — analyzed with `patch_results`, `S11`, `Zin`, and 1-port Touchstone `port1.s1p`.
4. `dipole_antenna` (`wakis.templates.antennas.dipole_antenna`) — analyzed with `dipole_results`, `S11`, `Zin`, and 1-port Touchstone `port1.s1p`.
5. `dielectric_slab_cell` (`wakis.templates.periodic.dielectric_slab_cell`) — run with `reference=True` (`tests/test_027_templates.py:107`), analyzed with `reflection_transmission` (`R`, `T`, `R_plus_T`).
6. `patch_array_cell` (`wakis.templates.periodic.patch_array_cell`) — run with `reference=True, energy_decay=1e-5` (`tests/test_027_templates.py:124`), analyzed with `reflection_transmission` (`R`, `T`, `R_plus_T`).

### Tutorial Textbook Templates: Chapters 01–05 (`wakis.templates.tutorial_cases_a`)

Registered in `wakis/mcp_server/registry_tutorial_a.py` (`EXTRA_TEMPLATES`) and validated in `tests/test_156_mcp_templates_ch01_05.py`:

#### Ch01 `oblique_dielectric_slab`

- **Tutorial source:** [`tutorials/01_fields_on_a_grid/01-02_slab_rt`](../tutorials/01_fields_on_a_grid/01-02_slab_rt) (Chapter 01: *Fields on a Grid — Dielectric Slab Reflection and Transmission*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.oblique_dielectric_slab`, `oblique_slab_results`.
- **Parameters & defaults:**
  - `eps_r`: `4.0` `[-]` — Slab relative permittivity ($\ge 1$ or dispersive material key).
  - `thickness`: `0.625e-6` `[m]` — Slab physical thickness $d$ along $z$.
  - `f_min`: `1.798754748e14` `[Hz]`, `f_max`: `4.197094412e14` `[Hz]` — Frequency band spanning quarter-wave and half-wave Fabry–Pérot resonances around $\lambda_0 = 1\,\mu\mathrm{m}$.
  - `theta_inc_rad`: `0.0` `[rad]` — Incidence angle $\theta_{\mathrm{inc}} \in [0, \pi/2)$ in vacuum (uses complex Bloch periodic boundary conditions $\mathbf{k}_{\mathrm{Bloch}} = (-k_x, 0, 0)$ along $+x$ under $\exp(+j\omega t)$ when $\theta_{\mathrm{inc}} > 0$).
  - `polarization`: `"s"` `[-]` — Wave polarization (`"s"`/`"te"` for $E_y$ or `"p"`/`"tm"` for $H_y$).
  - `cpw`: `28` `[cells]` — Cells per wavelength inside the dielectric slab (with Kottke harmonic/arithmetic subpixel interface smoothing).
- **Outputs:**
  - Scalar `metrics`: `min_R`, `max_R`, `min_T`, `max_T`, `R_center`, `T_center`, `power_balance_min`, `power_balance_max`, `rms_error_R`, `rms_error_T`.
  - Frequency `spectra` & `results.npz`: `f_hz`, `R`, `T`, `R_plus_T`, `R_analytic`, `T_analytic`.
- **Physics check:** Validated against the exact Fresnel/Airy transfer matrix (`wakis.templates.formulas.slab_reflection_transmission` and `slab_rt_oblique`, including complex dispersive $\varepsilon(f)$) and lossless energy conservation $R(f) + T(f) = 1$. At default normal incidence (`1 x 1 x 160` cells), `rms_error_R = 0.00539`, `min_R = 3.84e-5` (half-wave Fabry–Pérot resonance zero), `max_R = 0.3587` (quarter-wave reflectance peak, analytic `0.3600`), and $\max|R + T - 1| = 2.52 \times 10^{-7}$. At oblique Bloch incidence $\theta_{\mathrm{inc}} = 0.5\,\mathrm{rad}$ (`s`-polarization), `rms_error_R = 0.00547`, $\max|R + T - 1| = 8.02 \times 10^{-4}$, and transverse-to-longitudinal Poynting flux $S_x / S_z = +0.5451$ vs $\tan(0.5) = +0.5463$; at Brewster's angle $\theta_B = \arctan(2) \approx 1.1071\,\mathrm{rad}$ (`p`-polarization), $|R_p(f_0)| = 5.33 \times 10^{-4}$ and $T_p(f_0) = 0.9992$.

#### Ch02 `emi_shielding_slab`

- **Tutorial source:** [`tutorials/02_materials/02-04_emi_shielding_materials`](../tutorials/02_materials/02-04_emi_shielding_materials) (Chapter 02: *Materials and Dispersion — EMI Shielding Materials*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.emi_shielding_slab`, `emi_shielding_results`.
- **Parameters & defaults:**
  - `material_name`: `"magnetic particle silicone"` `[-]` — Commercial EMI material key in `wakis.dispersive.dispersive_lib` (`"magnetic particle silicone"`, `"sendust flake sheet"`, `"tio2 ceramic"`, `"cnt silicone"`, `"ni-graphite silicone"`, `"copper foil"`).
  - `thickness`: `1.0e-3` `[m]` — Slab or conductive sheet thickness $d$.
  - `f_min`: `0.4e9` `[Hz]`, `f_max`: `2.2e9` `[Hz]` — Monitored frequency range.
  - `use_thin_sheet`: `False` `[-]` — When `True`, models subcell conductive films ($d \le \delta(f_{\max})$) via `solver.add_sheet(..., mode="thin")`; refuses thick foils ($d > \delta(f_{\max})$) where skin-depth attenuation dominates.
  - `cpw_target`: `20.0` `[cells]` — Target cells per wavelength / skin depth inside the shield on a locally graded $z$-grid with exact interface alignment.
- **Outputs:**
  - Scalar `metrics`: `min_R`, `max_R`, `min_T`, `max_T`, `mean_A`, `mean_SE_db`, `max_SE_db`, `SE_R_center_db`, `SE_A_center_db`, `rms_error_R`, `rms_error_T`.
  - Frequency `spectra` & `results.npz`: `f_hz`, `R`, `T`, `R_plus_T`, `A`, `SE_db`, `R_analytic`, `T_analytic`, `SE_analytic_db`.
- **Physics check:** Validated against the exact magnetodielectric/conductive transfer matrix (`exact_emi_slab_rt`), Schelkunoff's shielding decomposition $\mathrm{SE}(f) = \mathrm{SE}_R(f) + \mathrm{SE}_A(f) + \mathrm{SE}_M(f)$ (`schelkunoff_shielding_decomposition`), and thin-sheet impedance theory (`wakis.subcell.sheet_transmission_reflection`) without artificial clipping of $R(f)$ or $T(f)$. At default parameters (`2 x 2 x 68 = 272` cells), `rms_error_R = 0.00413`, `rms_error_T = 0.00417`, `mean_A = 0.2603`, and `mean_SE_db = 4.597 dB` (`rms_SE_db = 0.0378 dB`).

#### Ch03 `temporal_interface_1d`

- **Tutorial source:** [`tutorials/03_nonlinear_and_time_varying_materials/03-04_time_varying_media`](../tutorials/03_nonlinear_and_time_varying_materials/03-04_time_varying_media) (Chapter 03: *Nonlinear and Time-Varying Materials — Time-Varying Media*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.temporal_interface_1d`, `temporal_interface_results`.
- **Parameters & defaults:**
  - `eps1`: `2.25` `[-]` — Initial relative permittivity before the temporal step ($n_1 = 1.5$).
  - `eps2`: `6.25` `[-]` — Final relative permittivity after the temporal step ($n_2 = 2.5$).
  - `nz`: `160` `[cells]` — Number of 1D periodic grid cells along $z$.
  - `lz`: `4.0` `[m]` — Periodic domain length $L_z$.
  - `mode_m`: `4` `[-]` — Spatial harmonic mode index $m$ ($k_z = 2\pi m / L_z$).
  - `cfln`: `0.20` `[-]` — Courant stability factor.
  - `n_switch`: `40` `[steps]`, `n_post`: `200` `[steps]` — Pre-switch and post-switch step counts around `StepProfile(eps1, eps2, t_switch)`.
- **Outputs:**
  - Scalar `metrics`: `tau_E`, `rho_E`, `tau_D`, `rho_D`, `omega_ratio`, `energy_ratio`, `action_ratio`, `d_continuity_rel_err`, `tau_E_analytic`, `rho_E_analytic`, `omega_ratio_analytic`.
  - Time-series `spectra` & `results.npz`: `t_s`, `e_probe`, `d_probe`, `b_probe`.
- **Physics check:** Validated against the Morgenthaler (1958) / Galiffi et al. (2022) temporal Fresnel formulas (`wakis.time_varying.temporal_fresnel_coefficients`), with $\omega_1, \omega_2$ measured directly from the pre- and post-switch field traces, $\tau_D, \rho_D$ measured from `solver.get_D()`, signed reflection coefficients $\rho_E, \rho_D < 0$ for $\varepsilon_2 > \varepsilon_1$, and `d_continuity_rel_err` measuring the single-step discrete Ampère curl-$\mathbf{H}$ jump residual (`1 x 1 x 160` cells): `tau_E = 0.479994` vs `0.480000` (rel. err. `1.17e-5`), `rho_E = -0.120006` vs `-0.120000` (rel. err. `4.67e-5`), `tau_D = 1.333318` vs `1.333333`, `rho_D = -0.333349` vs `-0.333333`, `omega_ratio = 0.599994` vs `0.600000` (rel. err. `1.04e-5`), `action_ratio = 0.999979`, and `d_continuity_rel_err = 2.67e-16`.

#### Ch04 `mie_cylinder_2d`

- **Tutorial source:** [`tutorials/04_diffraction_and_scattering/04-04_mie_cylinder`](../tutorials/04_diffraction_and_scattering/04-04_mie_cylinder) (Chapter 04: *Diffraction and Scattering — 2D Cylinder Mie Scattering*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.mie_cylinder_2d`, `mie_cylinder_results`.
- **Parameters & defaults:**
  - `radius`: `1.0e-6` `[m]` — Cylinder radius $a$.
  - `n_cyl`: `2.0` `[-]` — Cylinder refractive index ($\ge 1.0$) or `"pec"`.
  - `x_min`: `1.5` `[-]`, `x_max`: `5.0` `[-]` — Size parameter band $x = k a \in [x_{\min}, x_{\max}]$.
  - `polarization`: `"TM"` `[-]` — Incident plane-wave polarization (`"TM"` for $\mathbf{E} \parallel \hat{z}$ or `"TE"` for $\mathbf{E} \perp \hat{z}$).
  - `resolution_per_um`: `20.0` `[cells/um]` — Transverse mesh resolution in cells per micrometre ($\Delta x = 1\,\mu\mathrm{m} / \mathrm{resolution\_per\_um}$).
  - `conformal`: `"all"` `[-]` — Subcell boundary treatment (`"staircase"`, `"all"`, `"tensor"`, or `"pec"`).
- **Outputs:**
  - Scalar `metrics`: `mean_Q_sca`, `max_Q_sca`, `mean_Q_ext`, `max_C_sca_m`, `max_abs_Q_abs`, `rel_rms_error_Q_sca`, `rel_rms_error_Q_ext`.
  - Frequency `spectra` & `results.npz`: `f_hz`, `x_size`, `Q_sca`, `Q_ext`, `Q_abs`, `Q_sca_mie`, `Q_ext_mie`, `Q_sca_rayleigh`, `C_sca_m`, `C_ext_m`.
- **Physics check:** Validated against the exact 2D Bessel/Hankel Mie series (`wakis.analytic.mie_cylinder.cylinder_efficiencies` for dielectrics and `pec_cylinder_efficiencies` with exact $b_n = J_n(x)/H_n^{(1)}(x)$, $a_n = J_n'(x)/H_n^{(1)\prime}(x)$ for PEC) and optical theorem $Q_{\mathrm{abs}} = Q_{\mathrm{ext}} - Q_{\mathrm{sca}} = 0$ for a lossless cylinder (`87 x 87 x 1 = 7,569` cells): `rel_rms_error_Q_sca = 0.0263` (`2.63%`), `rel_rms_error_Q_ext = 0.0276` (`2.76%`), and `max_abs_Q_abs = 0.0390`.

#### Ch04 `single_slit_diffraction_2d`

- **Tutorial source:** [`tutorials/04_diffraction_and_scattering/04-01_single_slit`](../tutorials/04_diffraction_and_scattering/04-01_single_slit) (Chapter 04: *Diffraction and Scattering — Single-Slit Diffraction*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.single_slit_diffraction_2d`, `single_slit_results`.
- **Parameters & defaults:**
  - `slit_width`: `1.2e-6` `[m]` — Aperture width $a$ along $x$.
  - `wavelength`: `0.6e-6` `[m]` — Free-space wavelength $\lambda$ ($a/\lambda = 2.0$).
  - `screen_thickness`: `0.09e-6` `[m]` — PEC screen thickness $t$ along $y$ (`0.0` for conformal zero-thickness knife-edge PEC sheet).
  - `polarization`: `"Ez"` `[-]` — Wave polarization (`"Ez"` or `"Hz"`).
  - `cpw`: `20` `[cells]` — Background cells per wavelength on a slit-snapped graded mesh.
  - `n_cycles`: `12.0` `[-]` — Optical cycles evolved after pulse injection.
- **Outputs:**
  - Scalar `metrics`: `transmission_efficiency`, `transmitted_power_per_z`, `parseval_ratio`, `first_null_deg`, `first_null_analytic_deg`, `first_null_error_deg`, `l2_error_rayleigh_sommerfeld`, `l2_error_fraunhofer`.
  - Angular `spectra` & `results.npz`: `theta_deg`, `I_farfield`, `I_fraunhofer`, `I_rayleigh_sommerfeld` (sampled across the full forward half-space $[-90^\circ, +90^\circ]$).
- **Physics check:** Validated against the Fraunhofer single-slit first diffraction null $\theta_1 = \arcsin(\lambda/a) = 30.0^\circ$, 2D Rayleigh–Sommerfeld (`rayleigh_sommerfeld_single_slit_pattern`) and Fraunhofer (`fraunhofer_single_slit_pattern`) angular intensity profiles, and 2D Parseval energy conservation over $[-\pi/2, +\pi/2]$ between near-field aperture flux and integrated `Near2FarMonitor` angular intensity (`213 x 87 x 1 = 18,531` cells): `transmission_efficiency = 0.9553`, `parseval_ratio = 0.99969`, `first_null_deg = 32.0 deg` vs `30.0 deg` (`first_null_error_deg = 2.0 deg`), `l2_error_fraunhofer = 0.0617`, and `l2_error_rayleigh_sommerfeld = 0.0991`.

#### Ch05 `dipole_near_mirror_2d`

- **Tutorial source:** [`tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror`](../tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror) (Chapter 05: *Radiation and Antennas — Dipole Near a Mirror*).
- **Builder & analyzer:** `wakis.templates.tutorial_cases_a.dipole_near_mirror_2d`, `dipole_near_mirror_results`.
- **Parameters & defaults:**
  - `wavelength`: `1.0e-6` `[m]` — Center free-space wavelength $\lambda_0$.
  - `height`: `0.25e-6` `[m]` — Dipole height $h$ above the mirror plane $z = 0$ ($h/\lambda_0 = 0.25$).
  - `mirror_type`: `"pec"` `[-]` — Mirror model (`"pec"` or `"drude_ag"`).
  - `polarization`: `"y"` `[-]` — Line-dipole current orientation (`"y"` for $\mathrm{TE}_\parallel$, `"x"` for $\mathrm{TM}_\parallel$, `"z"` for $\mathrm{TM}_\perp$).
  - `cpw`: `20` `[cells]` — Mesh resolution in cells per wavelength at $\lambda_0$.
- **Outputs:**
  - Scalar `metrics`: `purcell_center`, `purcell_flux_center`, `purcell_analytic_center`, `min_purcell`, `max_purcell`, `h_over_lambda_center`, `rms_error_purcell`, `rel_error_center`.
  - Frequency `spectra` & `results.npz`: `f_hz`, `h_over_lambda`, `kh`, `purcell_factor`, `purcell_flux`, `purcell_analytic`.
- **Physics check:** Validated against exact 2D Bessel image-dipole theory (`pec_mirror_purcell_2d`, where $F_P(kh) = 1 - J_0(2kh)$ for `"y"` polarization) and Chance–Prock–Silbey (1978) Sommerfeld integrals (`_drude_ag_cps_purcell_2d` for `"drude_ag"`), and Poynting's theorem equivalence between local dipole work $-\mathrm{Re}\{E_p(\mathbf{r}_0) I^*(\omega)\}$ and enclosing flux (`Near2FarMonitor` / `FluxMonitor`, with `flux_box` strictly restricted to $z > 0$ above the metal). At default PEC `"y"` parameters (`49 x 3 x 43 = 6,321` cells), `purcell_center = 1.2413` vs `purcell_analytic_center = 1.2265` (`rel_error_center = 0.0120`), `purcell_flux_center = 1.2415` (flux-vs-work relative difference `1.76e-4`), and full-band `rms_error_purcell = 0.0155`; for `"drude_ag"` (`"y"` polarization), `purcell_center = 1.3753` vs `purcell_flux_center = 1.3753` (`4.6e-7` relative difference) and CPS analytic `1.3618` (`rel_error_center = 0.0099`).

### Tutorial Textbook Templates (Chapters 06–08)

`wakis.mcp_server.registry_tutorial_b` registers five additional templates from Chapters 06–08 of the Wakis tutorial textbook (`wakis.templates.tutorial_cases_b`, validated in `tests/test_157_mcp_templates_ch06_08.py`):

#### `soi_euler_bend`

- **Chapter / Tutorial:** Chapter 06 · [`tutorials/06_guided_waves/06-02_euler_bend`](../tutorials/06_guided_waves/06-02_euler_bend/euler_bend.py)
- **Builder / Analyzer:** `wakis.templates.tutorial_cases_b.soi_euler_bend` / `soi_euler_bend_results`
- **Parameters (defaults & units):**
  - `r_eff = 4.0e-6` [m]: Effective $90^\circ$ bend footprint radius $R_{\mathrm{eff}}$.
  - `width = 0.40e-6` [m]: Silicon strip waveguide core width $w_{\mathrm{wg}}$.
  - `h_si = 210e-9` [m]: Silicon slab thickness $h_{\mathrm{Si}}$ for 2D effective-index (EIM) reduction ($n_{\mathrm{eff,slab}} = 2.8134$, $n_{\mathrm{eff,channel}} = 2.2845$ at $1550\;\text{nm}$).
  - `p = 0.4108` *(dimensionless)*: Euler clothoid angle fraction in $[0, 1]$ (`0.0` for a constant-radius circular $90^\circ$ arc; `0.4108` for the Fujisawa *et al.* 2017 $C^2$-continuous hybrid Euler bend with $A = 0.6\,R_{\mathrm{eff}}$).
  - `wavelength_min = 1.50e-6` [m], `wavelength_max = 1.60e-6` [m]: Vacuum wavelength band.
  - `cells_per_wavelength = 12.0` *(dimensionless)*: Mesh resolution inside the 2D EIM slab core on the mirror-symmetric graded Cartesian mesh (`148 x 148 x 1 = 21,904` cells at default).
- **Outputs:**
  - Spectral curves: `S11`, `S21`, `transmission` ($|S_{21}|^2$), `power_balance` ($|S_{11}|^2 + |S_{21}|^2$).
  - Scalar metrics: `max_abs_s11`, `min_abs_s21`, `max_abs_s21`, `mean_transmission`, `bend_loss_db`, `circular_loss_ref_db`, `power_balance_min`, `power_balance_max`, `n_eff_slab`, `n_eff_channel`.
- **Physics check:** Power balance $|S_{11}|^2 + |S_{21}|^2 \approx 1$ (`[0.9881, 1.0159]` at `cpw = 12`, $\langle |S_{21}|^2 \rangle = 0.99925$, `bend_loss_db = 0.00324 dB`, `max_abs_s11 = 0.0149`), and at $R_{\mathrm{eff}} = 4.0\;\mu\text{m}$ the hybrid Euler bend (`p = 0.4108`) reduces insertion loss by $9.3\times$ relative to the circular arc (`p = 0.0`, `bend_loss_db = 0.03027 dB`, ratio `0.107 < 0.12`) while the circular arc agrees with the analytical conformal-mapping mode-mismatch reference (`analytical_circular_bend_loss_db(4.0e-6) = 0.05540 dB` evaluated with `n_eff_channel = 2.284535`) within `0.026 dB`.

#### `soi_y_junction`

- **Chapter / Tutorial:** Chapter 06 · [`tutorials/06_guided_waves/06-01_y_junction`](../tutorials/06_guided_waves/06-01_y_junction/y_junction.py)
- **Builder / Analyzer:** `wakis.templates.tutorial_cases_b.soi_y_junction` / `soi_y_junction_results`
- **Parameters (defaults & units):**
  - `wavelength_min = 1.50e-6` [m], `wavelength_max = 1.60e-6` [m]: Vacuum wavelength band.
  - `w_wg = 0.50e-6` [m]: Input and output strip waveguide width.
  - `h_si = 220e-9` [m]: Silicon slab thickness ($n_{\mathrm{eff,slab}} = 2.8478$ at $1550\;\text{nm}$).
  - `l_junction = 2.00e-6` [m]: Length of the 13-knot cubic-spline multimode taper (Zhang *et al.* 2013).
  - `l_sbend = 2.00e-6` [m]: Axial length of the cosine S-bend output arms.
  - `tip_gap = 200e-9` [m]: Bifurcation tip gap between the two output arms at $x = l_{\mathrm{junction}}$.
  - `dy_arm = 0.55e-6` [m]: Lateral S-bend offset of each output arm ($y_{\mathrm{out}} = \pm 0.90\;\mu\text{m}$).
  - `cells_per_wavelength = 12.0` *(dimensionless)*: Mesh resolution on the mirror-symmetric graded Cartesian mesh (`137 x 81 x 1 = 11,097` cells at default).
- **Outputs:**
  - Spectral curves: `S11`, `S21`, `S31`, `transmission` ($|S_{21}|^2 + |S_{31}|^2$), `power_balance` ($|S_{11}|^2 + |S_{21}|^2 + |S_{31}|^2$).
  - Scalar metrics: `max_abs_s11`, `min_abs_s21`, `max_abs_s21`, `min_abs_s31`, `max_abs_s31`, `mean_t21`, `mean_t31`, `splitting_ratio`, `max_symmetry_error`, `excess_loss_db`, `power_balance_min`, `power_balance_max`, `n_eff_slab`.
- **Physics check:** Exact 50/50 mirror symmetry $S_{21}(\omega) = S_{31}(\omega)$ (`splitting_ratio = 0.500000`, `max_symmetry_error = 6.39e-7 < 1e-6` on the reflected $y \leftrightarrow -y$ mesh), low return loss `max_abs_s11 = 0.0261 < 0.04` ($|S_{11}|^2 = -31.7\;\text{dB}$), passive power balance $|S_{11}|^2 + |S_{21}|^2 + |S_{31}|^2 \in [0.9079, 0.9308]$ ($\langle T_{21} \rangle = \langle T_{31} \rangle = 0.45755$, `excess_loss_db = 0.3853 dB`), and mesh convergence against `cpw = 16` ($\langle T_{21} \rangle = 0.45854$, `excess_loss_db = 0.3760 dB`, $|\Delta T_{21}| = 9.82\times 10^{-4} < 3\times 10^{-3}$).

#### `quasi_bic_metasurface`

- **Chapter / Tutorial:** Chapter 07 · [`tutorials/07_periodic_structures/07-03_quasi_bic_metasurface`](../tutorials/07_periodic_structures/07-03_quasi_bic_metasurface/quasi_bic_metasurface.py)
- **Builder / Analyzer:** `wakis.templates.tutorial_cases_b.quasi_bic_metasurface` / `quasi_bic_metasurface_results`
- **Parameters (defaults & units):**
  - `alpha = 0.10` *(dimensionless)*: Bar-width asymmetry parameter $(w_1 - w_2) / w_0$.
  - `p = 0.680e-6` [m]: Unit-cell period along $x$.
  - `d = 0.255e-6` [m]: Center-to-center bar-pair spacing ($\frac{3}{8}p$).
  - `w0 = 0.170e-6` [m]: Nominal bar width at $\alpha = 0$ ($\frac{1}{4}p$).
  - `h = 0.190e-6` [m]: Silicon bar thickness along $z$.
  - `eps_r = 12.1104` *(dimensionless)*: Relative permittivity of the silicon bars ($n_{\mathrm{Si}}^2 = 3.48^2$).
  - `theta_inc_deg = 0.0` [deg]: Incidence polar angle from normal.
  - `nx = 32` *(int)*: Grid cells across the period $p$ (`32 x 1 x 75 = 2,400` cells at default).
  - `ring_cycles = 38.0` *(dimensionless)*: Post-pulse optical cycles recorded for `ResonanceMonitor.harminv`.
- **Outputs:**
  - Spectral curves: `spectrum` (normalized FIT ring-down amplitude spectrum), `R_rcwa`, `T_rcwa`.
  - Scalar metrics: `resonance_f_hz`, `resonance_wavelength_nm`, `Q`, `q_alpha2`, `decay_rate_s_inv`, `c2_parity_correlation`, `f0_rcwa_hz`, `wavelength_rcwa_nm`, `Q_fano_rcwa`, `q_fano_rcwa`, `min_R_rcwa`, `max_R_rcwa`, `min_T_rcwa`, `max_T_rcwa`.
- **Physics check:** FIT `harminv` resonance frequency and radiative quality factor validated against independent 1D Fourier-modal RCWA (`rcwa_qbic_fano_reference`): at $\alpha_1 = 0.05$, FIT $f_0 = 190.488\;\text{THz}$ ($\lambda_0 = 1573.81\;\text{nm}$) vs RCWA $190.290\;\text{THz}$ ($0.10\%$ error) and FIT $Q = 18{,}822.5$ vs RCWA $Q_{\mathrm{Fano}} = 18{,}656.2$ ($0.89\%$ error); at $\alpha_2 = 0.10$, FIT $f_0 = 190.516\;\text{THz}$ ($\lambda_0 = 1573.58\;\text{nm}$) vs RCWA $190.403\;\text{THz}$ ($0.06\%$ error) and FIT $Q = 4{,}710.7$ vs RCWA $Q_{\mathrm{Fano}} = 4{,}657.1$ ($1.15\%$ error), antisymmetric odd-$C_2$ parity `c2_parity_correlation = -0.9998 < -0.98`, and Koshelev *et al.* (*Phys. Rev. Lett.* 121, 193903, 2018) universal scaling ratio $Q(0.05) / Q(0.10) = 3.9957$ vs $(0.10 / 0.05)^2 = 4.0000$ ($0.11\%$ error, log-log slope $-1.9985$).

#### `slanted_grating_coupler`

- **Chapter / Tutorial:** Chapter 07 · [`tutorials/07_periodic_structures/07-05_slanted_grating_coupler`](../tutorials/07_periodic_structures/07-05_slanted_grating_coupler/slanted_grating_coupler.py)
- **Builder / Analyzer:** `wakis.templates.tutorial_cases_b.slanted_grating_coupler` / `slanted_grating_coupler_results`
- **Parameters (defaults & units):**
  - `wavelength = 525.0e-9` [m]: Design vacuum wavelength $\lambda_0$.
  - `period = 400.0e-9` [m]: Grating period $\Lambda$ along $x$.
  - `height = 320.0e-9` [m]: Grating groove depth $d$ along $z$.
  - `slant_deg = 25.0` [deg]: Ridge slant angle $\alpha$ from the $z$-axis (`0.0` for symmetric binary grating; `25.0` deg near the Bragg blaze condition $\alpha_{\mathrm{Bragg}} = 24.48^\circ$).
  - `fill_factor = 0.55` *(dimensionless)*: Ridge duty cycle $f \in (0, 1)$.
  - `eps_ridge = 5.5225` *(dimensionless)*: Relative permittivity of the $\text{TiO}_2$ ridge ($n_{\mathrm{ridge}}^2 = 2.35^2$).
  - `eps_substrate = 3.0276` *(dimensionless)*: Relative permittivity of the N-LAF2 glass waveguide substrate ($n_{\mathrm{substrate}}^2 = 1.74^2$).
  - `theta_inc_deg = 0.0` [deg]: Incidence polar angle in air.
  - `cells_per_wavelength = 24.0` *(dimensionless)*: Mesh resolution (`43 x 1 x 170 = 7,310` cells at default).
- **Outputs:**
  - Spectral curves: `R`, `T`, `R_plus_T`, `T_m1`, `T_0`, `T_p1`, `R_0`.
  - Scalar metrics: `R_0`, `T_m2`, `T_m1`, `T_0`, `T_p1`, `T_p2`, `directionality_m1_over_p1`, `R_total`, `T_total`, `energy_total`, `min_R`, `max_R`, `min_T`, `max_T`, `power_balance_min`, `power_balance_max`, `bragg_slant_angle_deg`, `theta_tran_m1_deg`, `theta_tran_0_deg`, `theta_tran_p1_deg`.
- **Physics check:** Validated against a 28-layer staircase-free Fourier-modal RCWA solver (`rcwa_multilayer_1d`): at $\alpha = 25^\circ$, FIT $(R_0, T_{-1}, T_0, T_{+1}) = (0.08592, 0.81934, 0.04538, 0.04983)$ vs RCWA $(0.08759, 0.81892, 0.04333, 0.05016)$ ($< 0.002$ difference on $R_0, T_{-1}, T_{+1}$, `directionality_m1_over_p1 = 16.44`); at $\alpha = 0^\circ$ (symmetric binary grating), FIT $(R_0, T_{-1}, T_{+1}) = (0.12489, 0.05405, 0.05405)$ vs RCWA $(0.12677, 0.05522, 0.05522)$ with $|T_{-1} - T_{+1}| < 10^{-12}$; and multi-order energy conservation $\sum_m (R_m + T_m) = 1.00047$ (`|energy_total - 1| < 0.002`, with $m = \pm 2$ evanescent).

#### `dfb_laser_1d`

- **Chapter / Tutorial:** Chapter 08 · [`tutorials/08_light_sources/08-07_dfb_laser`](../tutorials/08_light_sources/08-07_dfb_laser/dfb_laser.py)
- **Builder / Analyzer:** `wakis.templates.tutorial_cases_b.dfb_laser_1d` / `dfb_laser_1d_results`
- **Parameters (defaults & units):**
  - `lam0 = 1.50e-6` [m]: Bragg vacuum wavelength $\lambda_0$ ($f_B = 199.862\;\text{THz}$).
  - `n0 = 3.0` *(dimensionless)*: Background waveguide effective refractive index.
  - `n_periods = 40` *(int)*: Number of Bragg periods $\Lambda = \lambda_0 / (2 n_0) = 250\;\text{nm}$ ($L = 10.0\;\mu\text{m}$).
  - `kappa_l = 2.0` *(dimensionless)*: Normalized index-coupling strength $\kappa L$.
  - `phase_shift = 1.5707963267948966` [rad]: Central grating one-way phase shift $\Phi$ ($\pi/2$ for quarter-wave shifted $\lambda/4$ DFB; `0.0` for uniform DFB).
  - `cpp = 24` *(int)*: Grid cells per Bragg period (`1 x 1 x 993 = 993` cells at default).
  - `gain_g0 = 0.0` [1/m]: Small-signal modal power gain coefficient $g_0$ inside the grating.
  - `i_sat = 1.0e7` [W/m^2]: Saturation intensity $I_{\mathrm{sat}}$ for `SaturableGain`.
  - `n_cycles = 160` *(int)*: Number of optical cycles evolved for `harminv` resonance extraction.
- **Outputs:**
  - Spectral curves: `spectrum` (normalized cavity ring-down spectral density).
  - Scalar metrics: `lasing_mode_f_hz`, `lasing_mode_q`, `alpha_th_l`, `delta_th_l`, `stopband_low_f_hz`, `stopband_high_f_hz`, `stopband_width_hz`, `stopband_delta_l`, `stopband_alpha_th_l`, `cwt_alpha_th_l`, `cwt_delta_th_l`, `cwt_stopband_low_f_hz`, `cwt_stopband_high_f_hz`, `cwt_stopband_delta_l`.
- **Physics check:** Agreement with Kogelnik & Shank (1972) and Haus & Shank (1976) coupled-wave theory (CWT): for the quarter-wave-shifted grating ($\Phi = \pi/2, \kappa L = 2.0$), the fundamental defect mode lies at the stopband center ($f_0 = 199.844\;\text{THz}, \delta_{\mathrm{th},0} L = -0.0111\;\text{rad}$ vs CWT $0$, $\alpha_{\mathrm{th},0} L = 0.69670$ vs CWT $0.69713$, $0.06\%$ error) with side-mode stopband edges at $f_{-1} = 191.612\;\text{THz}$ and $f_{+1} = 208.001\;\text{THz}$ ($\delta_{\pm 1} L = 5.1523\;\text{rad}$ vs CWT $5.1577\;\text{rad}$, $0.10\%$ error; $\alpha_{\mathrm{th},\pm 1} L = 1.4286$ vs CWT $1.4298$, $0.08\%$ error); for the uniform grating ($\Phi = 0, \kappa L = 2.0$), the stopband-edge doublet is at $\delta_{\pm 1} L = 3.3759\;\text{rad}$ vs CWT $3.3797\;\text{rad}$ ($0.11\%$ error) and $\alpha_{\mathrm{th},1} L = 0.9837$ vs CWT $0.9847$ ($0.10\%$ error).

### Tutorial Textbook Templates (Chapters 09 and 10)

Templates registered in `wakis/mcp_server/registry_tutorial_c.py` (`wakis/templates/tutorial_cases_c.py`) extend the worker with three specialized runners (`runner="linearized_beam"`, `"wake"`, and `"adjoint"`):

#### `space_charge_wave_bloch_2d`

- **Tutorial link:** [`tutorials/09_vacuum_electronics/09-01_space_charge_waves`](../tutorials/09_vacuum_electronics/09-01_space_charge_waves/09-01_space_charge_waves.md)
- **Runner:** `linearized_beam` (`wakis.beam_fluid.LinearizedBeam` coupled to complex-Bloch `SolverFIT3D`)
- **Parameters and defaults:**
  - `b_half = 0.5e-3` `[m]` — sheet-beam half-thickness along $y$
  - `a_half = 2.0e-3` `[m]` — parallel-plate PEC drift-tunnel half-height along $y$
  - `f0 = 5.0e9` `[Hz]` — synchronous carrier modulation frequency ($\beta = 2\pi f_0 / u_0$)
  - `u0 = 0.16 * c` (`47966793.368`) `[m/s]` — DC axial beam drift velocity ($V_0 \approx 6.70\text{ kV}$, $\gamma_0 \approx 1.0131$)
  - `fp = 1.35e9` `[Hz]` — non-relativistic electron plasma frequency ($\omega_p = 2\pi f_p$)
  - `nx = 24` `[cells]` — cells per electronic wavelength $\lambda_e = u_0 / f_0$ along $x$
  - `ny = 40` `[cells]` — cells across the tunnel height $2 a_{\text{half}}$ along $y$
  - `n_beat_periods = 3` `[periods]` — number of space-charge beat periods simulated
- **Outputs:**
  - Metrics: `f_fast_hz`, `f_slow_hz`, `f_q_hz`, `omega_fast`, `omega_slow`, `omega_q`, `R_fit`, `R_analytic`, `f_fast_analytic_hz`, `f_slow_analytic_hz`, `f_q_analytic_hz`, `omega_fast_analytic`, `omega_slow_analytic`, `omega_q_analytic`, `rel_error_R`, `rel_error_omega_q`
  - Spectra (`kind="spectra"`): `f_hz`, `spectrum` (normalized Hanning-windowed FFT magnitude around $f_0$)
- **Physics check:** The extracted reduced plasma frequency $\omega_q = (\omega_{\text{fast}} - \omega_{\text{slow}})/2$ and plasma-frequency reduction factor $R_{\text{fit}} = \omega_q \gamma_0^{3/2} / \omega_p$ match the analytical Branch & Mihran (1955) planar sheet-beam dispersion (`wakis.beam_fluid.reduction_factor_planar` and `space_charge_wave_dispersion`, $R_{\text{analytic}} = 0.46622$ at default parameters) within the second-order spatial / FFT discretization tolerance ($0.36\%$ on `16 x 32`, $0.11\%$ on `24 x 40`, and $< 0.1\%$ on `32 x 64`).

#### `sws_beam_wake_2d`

- **Tutorial link:** [`tutorials/09_vacuum_electronics/09-05_bunch_through_sws`](../tutorials/09_vacuum_electronics/09-05_bunch_through_sws/09-05_bunch_through_sws.md)
- **Runner:** `wake` (20 kV `Beam` + smooth-wall reference subtraction + `WakeSolver`)
- **Parameters and defaults:**
  - `period_m = 0.50e-3` `[m]` — grating axial period $L$
  - `vane_thickness_m = 0.10e-3` `[m]` — PEC vane axial thickness $t$
  - `vane_height_m = 0.30e-3` `[m]` — PEC vane height $h$
  - `half_tunnel_m = 0.10e-3` `[m]` — beam-tunnel half-height $a$
  - `sigmaz_m = 0.22e-3` `[m]` — Gaussian bunch RMS length $\sigma_z$
  - `q_coulomb = 1.0e-12` `[C]` — bunch charge $q$ ($1\text{ pC}$)
  - `n_periods = 6` `[periods]` — number of uniform active SWS periods (flanked by 2-period tapers)
  - `n_feat = 4` `[cells]` — grid cells across the vane thickness ($\Delta y = \Delta z = t / n_{\text{feat}}$)
  - `wakelength_m = 4.0e-3` `[m]` — wake distance integrated behind the bunch
- **Outputs:**
  - Metrics: `loss_factor_v_per_pc`, `loss_factor_integral_v_per_pc`, `loss_factor_rel_error`, `max_re_z_ohm`, `f_peak_hz`, `pierce_k_ohm`, `max_abs_wp_v_per_pc`, `causality_ahead_ratio`, `causality_ahead_5sigma_ratio`
  - Spectra (`kind="impedance"`): `f_hz`, `Zin` (`{re, im}`), `Z` (`{re, im}`), `s_m`, `WP`, `lambdas`, `lambdaf_abs`
- **Physics check:** A $20\text{ kV}$ electron bunch ($\beta = 0.2719$) excites the $n = -1$ backward space harmonic of the staggered double-vane grating (`ez_scat = ez_sws - ez_ref`) with impedance band capped to $f_{\max} \le 200\text{ GHz}$ ($|\tilde{\lambda}(f)| \ge 3.19 \times 10^{-3}$): (1) synchronous peak frequency `f_peak_hz` ($114.21\text{ GHz}$ at $N = 6$, $113.41\text{ GHz}$ at $N = 4$) and extracted on-axis Pierce impedance `pierce_k_ohm` ($2.66\text{ }\Omega$ at $N = 6$, $2.85\text{ }\Omega$ at $N = 4$) agree with the independent McVey field-matching / cold-test dispersion ($f_{\text{sync}} = 114.09\text{ GHz}$ cold-test, $114.12\text{ GHz}$ McVey, $K_{-1} = 2.90\text{ }\Omega$, $\operatorname{Re} Z_\parallel^{\text{sync}} = \frac{1}{4}\beta_{-1}^2 K_{-1} L^2$); (2) Parseval loss-factor integral identity $k_\parallel = -\int W_\parallel(s)\lambda(s)\,\mathrm{d}s = 2\int_0^{f_{\max}} \operatorname{Re}[Z_\parallel(f)]|\tilde{\lambda}(f)|^2\,\mathrm{d}f$ holds to relative error $< 10^{-4}$; (3) relativistic light-cone causality ahead of the earliest vane scattering event ($\max_{s < s_{\text{lc}}(4\sigma_z)}|W_\parallel(s)| / \max|W_\parallel| < 10^{-3}$).

#### `adjoint_bend_gradient_2d`

- **Tutorial link:** [`tutorials/10_inverse_design/10-01_adjoint_gradients`](../tutorials/10_inverse_design/10-01_adjoint_gradients/10-01_adjoint_gradients.md)
- **Runner:** `adjoint` (`wakis.inverse.AdjointSimulation` + `MaterialGrid`)
- **Parameters and defaults:**
  - `n_grid = 44` `[cells]` — 2D grid cells per side along $x$ and $y$
  - `n_design = 16` `[cells]` — design-region `MaterialGrid` nodes per side along $x$ and $y$
  - `nt = 420` `[steps]` — leapfrog time steps
  - `cpl = 28` `[cells]` — cells per vacuum wavelength at $f_0 = 3.0\text{ GHz}$
  - `eps_wg = 6.0` `[-]` — relative permittivity of the waveguide arms and upper design bound
  - `rho_init = 0.5` `[-]` — initial uniform design density $\rho \in [0, 1]$
  - `fd_step = 1.0e-5` `[-]` — central finite-difference step size $h$
- **Outputs:**
  - Metrics: `objective`, `grad_norm`, `grad_max_abs`, `grad_mean`, `grad_min`, `grad_max`, `fd_step`, `grad_adj_px0`, `grad_fd_px0`, `fd_rel_error_px0`, `grad_adj_px1`, `grad_fd_px1`, `fd_rel_error_px1`, `fd_max_rel_error`
  - Spectra (`kind="spectra"`): `f_hz`, `spectrum` (normalized output probe $|E_z(f)|$), `gradient_flat`
- **Physics check:** The discrete-time reverse-mode adjoint gradient $\partial J / \partial \rho_k$ (`AdjointSimulation.vjp`) matches central finite differences $(J(\rho + h e_k) - J(\rho - h e_k)) / (2h)$ on two asymmetric off-diagonal interior design pixels (`(3, 12)` and `(12, 3)` at default) to within the $\mathcal{O}(h^2)$ truncation and floating-point roundoff tolerance ($< 10^{-7}$ at $h = 10^{-5}$, measured $\le 2.4 \times 10^{-9}$).

### Resources and Prompt

- `wakis://guide/design-loop` — the R1-R8 engineering design-loop guide.
- `wakis://templates/{name}` — builder docstring and validation notes from `docs/templates.md`.
- `wakis://config` — effective read-only budget configuration JSON.
- `wakis://jobs/{job_id}/log` — workspace-relative sanitized worker log.
- Prompt `design_loop(goal: str)` — combines rules R1-R8 with the user's design goal.

## Design-Loop Rules (R1-R8)

- **R1** Start from `list_templates` / `describe_template`; state the goal as numbers with units (band, target $|S_{11}|$, ...).
- **R2** `build_model`, then `render_plot(kind="mesh")` and read the design values before any run.
- **R3** `preflight` before every run; report memory and time to the user; never try to evade a refusal by shrinking the mesh below the template's documented accuracy (see `wakis://templates/{name}`): say what the user would need (more memory, export) instead.
- **R4** Check convergence before trusting a number: repeat the final design with `cells_per_wavelength` $\times 1.5$ and report the change.
- **R5** Check invariants: passive structures have $|S_{11}| \le 1$ and power balance $\le 1$ (lossless: $= 1$ within the template's documented tolerance); a `stopped_by: step_budget` result is not converged.
- **R6** Separate what the solver computed from what you infer; quote the template's validation notes and limits.
- **R7** Change one or two parameters per step; keep a table of `(parameters, key metrics, job_id)` for the user.
- **R8** Export or remote runs cost the user money or time: give the estimate and ask before `run(where="remote")`.

## Worked Example (`examples/mcp_design_loop_demo.py`)

`examples/mcp_design_loop_demo.py` runs a scripted, conversation-free design loop over a symmetric inductive iris in a WR-90 rectangular waveguide (`a = 22.86 mm`, `b = 10.16 mm`). For each iris opening (`12.00 mm` and `16.00 mm` with `--quick`, or `8.00 mm`, `12.00 mm`, `16.00 mm` in full mode), the script calls `build_model`, renders the `x-z` and `y-z` mesh plot (`wr90_iris_mesh.png`), checks `preflight`, runs the worker to `-40 dB` energy decay (`energy_decay=1e-4`), reads `get_results`, and renders the S-parameter plot (`wr90_iris_s_parameters.png`).

Running:

```bash
python examples/mcp_design_loop_demo.py --quick --out /tmp/wakis_mcp_demo_out
```

produces:

```text
iris_width [mm] |   max|S11| |   power_balance [min, max] |   stopped_by | job_id         | wall [s]
----------------------------------------------------------------------------------------------------
          12.00 |     0.7986 |           [0.9993, 1.0152] | energy_decay | rwg-fb8d774e   |    10.22
          16.00 |     0.3848 |           [0.9992, 1.0196] | energy_decay | rwg-91d6ae7f   |    13.26
```

On the empty WR-90 guide (`tests/test_154_mcp_server.py::test_c10_end_to_end`, `test_c11_direct_api_equality`, `test_c12_preflight_honesty`), the mesh has `21 x 10 x 87 = 18,270` cells (`dt_s = 1.094627e-12 s`), `preflight` estimates `host_bytes = 556,764,138 B` (`261.642 s` upper bound at the step budget), and the worker completes in `19.44 s` wall time with `peak_rss_bytes = 248,090,624 B` (ratio `peak_rss_bytes / host_bytes = 0.4456`), `stopped_by = "energy_decay"`, `max|S11| = 2.6832e-03 < 5e-3`, `max||S21| - 1| = 1.1089e-02 < 0.015` (matching the thresholds in `tests/test_027_templates.py:136-150`), and relative differences `6.521e-13` (`S11`) and `4.691e-16` (`S21`) against direct `waveguide_s_parameters(rectangular_waveguide().run())`.

## Budgets and Configuration

Budgets are loaded at server startup from `--config PATH` and cannot be modified by any MCP tool. The example configuration file `docs/mcp/wakis-mcp.config.example.json` lists all supported keys and their default configuration values (note: these default limits are server configuration defaults, not benchmark measurements):

```json
{
  "local_memory_bytes": 2000000000,
  "local_max_steps": 200000,
  "local_max_wall_s": 900,
  "max_concurrent_jobs": 1,
  "threads": 1,
  "allow_gpu": false,
  "remote_machine": null,
  "allow_remote_submit": false,
  "remote_submit_argv": null
}
```

- **Memory and wall-time refusal (`D6`):** Every `run` call re-executes `preflight`. If estimated `host_bytes > local_memory_bytes` or `seconds_upper_bound > local_max_wall_s` (for `where="local"`), `run` refuses before creating a job directory or starting a worker process.
- **Step budget by truncation (`D7`):** The worker passes `max_time = min(default_max_time, local_max_steps * dt)` to `Simulation.run`. If the simulation stops at the step cap before reaching `energy_decay`, `stopped_by` is set to `"step_budget"` and `get_results` prepends a non-convergence warning (`"spectra not converged: energy did not decay to ..."`).
- **Worker enforcement (`worker.py`):** Before importing Wakis, the worker lowers its scheduling priority (`os.nice(10)`), sets `resource.RLIMIT_CPU` to `ceil(local_max_wall_s * threads) + 5` seconds (a 5 s margin above `local_max_wall_s * threads`), and starts a daemon watchdog thread that samples `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` (converted from KiB to bytes on Linux) and elapsed wall time every `0.2 s`, writing `memory_limit` or `time_limit` to `status.json` and exiting immediately (`os._exit(3)`) on breach.
- **Export and remote submission (`D8`):** `run(where="export")` writes a self-contained `jobs/<job_id>/` directory (`job.json` + `model.json`) and returns the portable command `python -m wakis.mcp_server.worker jobs/<job_id>`. `run(where="remote")` executes `remote_submit_argv` (with `{job_id}` and `{job_dir}` substituted as whole arguments only, `cwd` set to the workspace root, and a `120 s` timeout) only when `allow_remote_submit` is `true`.

## Security Model and Privacy

- **What the server guarantees for its own tools:**
  - Only the 20 allowlisted template builders in `wakis/mcp_server/registry.py` (and `registry_tutorial_{a,b,c}.py`) can be instantiated; unknown parameters, container values, `NaN`/`inf`, unknown material strings, and low-level solver overrides (`dtype`, `domain`, `boundaries`, `structures`, `mesh_overrides`) are rejected.
  - Every file access in the server goes through `resolve_inside(root, *parts)` (`wakis/mcp_server/workspace.py`), which validates identifiers against `^[a-z0-9][a-z0-9_-]{0,63}$` (or a fixed filename allowlist), checks every path segment with `os.lstat` to refuse symlinks, and verifies that the resolved path stays inside the workspace root.
  - The worker rebuilds the simulation from `model.json` and `job.json` via the registry (`no object deserialization`), and subprocesses are launched exclusively with an `argv` list (`shell=False`).
  - No network calls are made by `wakis/mcp_server/`. All stored JSON files record only workspace-relative paths, UTC ISO-8601 timestamps, the Wakis version, and the package git SHA — never usernames, hostnames, home paths, or absolute paths.
- **What the server cannot guarantee:**
  - If the MCP client (such as an AI coding assistant) also has its own shell execution or filesystem tools enabled, those tools are governed by the client's own permissions, not by `wakis-mcp`.

## Limits & Failure Modes

1. **Templates only:** The server exposes only the 20 allowlisted parameterized templates in `wakis/mcp_server/registry.py` (the six core templates `rectangular_waveguide`, `slab_waveguide`, `patch_antenna`, `dipole_antenna`, `dielectric_slab_cell`, `patch_array_cell`, plus the 14 tutorial templates in `registry_tutorial_{a,b,c}.py`). Free-form geometry lists (`Box`, `Cylinder`, `Sheet`), `PhotonicCircuit`, `unit_cell`, and `sweeps.optimize` are not exposed.
2. **Watchdog sampling interval:** The worker's memory watchdog thread polls `ru_maxrss` every `0.2 s` between Python bytecodes; a single large C/Fortran allocation inside NumPy/SciPy can overshoot `local_memory_bytes` before the next sample (pair with OS-level `memguard` when strict kernel-level enforcement is required).
3. **`cancel_job` process verification is Linux-only:** On Linux, `cancel_job` verifies that `/proc/<pid>/cmdline` contains both `wakis.mcp_server.worker` and the target `job_id` before sending `SIGTERM`/`SIGKILL`. On macOS and other non-Linux platforms where `/proc` is absent, that command-line check is skipped (`pid > 1` only).
4. **Estimator calibration and upper-bound wall times:** `wakis.estimate` coefficients (`wakis/estimate.py:9-24`) were calibrated on one VM type (`g2-standard-16`, 8-core Xeon @ 2.2 GHz, NVIDIA L4). Wall-time estimates in `preflight` are evaluated at the full step budget (`min(default Nt, local_max_steps)`), so they represent an upper bound when energy decays earlier.
5. **No full S-matrix for one-sided waveguide excitations:** `rectangular_waveguide` excites `port1` only, yielding $S_{11}$ and $S_{21}$ without $S_{12}$ or $S_{22}$; therefore no `.s2p` file is written. Touchstone `.s1p` files are written only for the 1-port lumped-port antenna templates (`patch_antenna`, `dipole_antenna`).
6. **No GPU by default:** `allow_gpu` defaults to `false`; passing `use_gpu=True` is refused unless enabled in the server config.
7. **No 2D/3D field maps yet:** `render_plot` supports `mesh`, `s_parameters`, `impedance`, and `spectra` only.
8. **Local filesystem trust:** The server prevents path traversal and symlinks within its workspace but trusts the underlying local filesystem permissions.
9. **Version coupling of exported jobs:** Job folders exported with `run(where="export")` must be executed with a Wakis installation of the same version (`0.8.0`).
10. **MCP Python SDK 2.x API churn:** The adapter targets `mcp>=2.3,<3` (`mcp.server.mcpserver.MCPServer`); v1 (`mcp.server.fastmcp`) is incompatible.

## Acknowledgement and References

- **References:**
  - Model Context Protocol specification, [modelcontextprotocol.io](https://modelcontextprotocol.io) (JSON-RPC 2.0 stdio transport).
  - MCP Python SDK (`mcp>=2.3,<3`), [github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) (MIT License).
  - Wakis design templates and validation benchmarks: [`docs/templates.md`](templates.md) and `tests/test_027_templates.py`.
