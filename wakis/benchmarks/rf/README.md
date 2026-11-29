# `wakis.benchmarks.rf`: Cross-Solver RF Benchmark Suite (Milestone 1)

`wakis.benchmarks.rf` defines a suite of standard radio-frequency (RF) and
microwave benchmark problems (`SUITE_VERSION = "0.1"`) with solver-independent
analytic and semi-analytic references, pre-registered accuracy gates, and a
single geometric-mean time-to-accuracy score per `(solver arm, machine)`.

## Conventions

* **Time dependence**: `exp(+j w t)` (matching the Wakis DFT kernel
  `exp(-2 pi j f t)` and `wakis.sparameters`); forward wave `exp(-j beta z)`.
* **Waveguide S-parameters**: TE10 unit-power mode S-parameters with port 1 at
  `z = -l_ref_m`, port 2 at `z = +l_ref_m`, and the obstacle centred at
  `z = 0`.
* **Radar cross section (RCS)**: monostatic co-polarised backscatter
  `sigma = lim_{R -> inf} 4 pi R^2 |E_sca|^2 / |E_inc|^2` [m^2].

## Registered Cases (`wakis.benchmarks.rf.cases.RF_CASES`)

The table below lists the case configuration (`wakis/benchmarks/rf/cases.py`):

| Name | Status | Geometry (SI configuration) | Band & points (configuration) | Quantity & metric | Gate (targets) | Resolution ladder |
|---|---|---|---|---|---|---|
| `sphere-rcs` | `active` | PEC sphere, `radius_m = 0.05`, vacuum; plane wave along `+z`, `E` along `x` | `x = k a = 0.5 ... 3.0`, 26 points (step `0.1`), `f = x c0 / (2 pi a)` | Monostatic co-pol RCS, `rcs_max_abs_db` | `0.5` dB (`0.5, 0.2, 0.1`) | `cells_per_radius`: `6, 8, 11, 15, 21` |
| `wr90-empty` | `control` | PEC rectangular guide `a_m = 22.86e-3`, `b_m = 10.16e-3`, `l_ref_m = 0.020` | `8.2 ... 12.4` GHz, 43 points (step `0.1` GHz) | TE10 `S11, S21`, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `wr90-slab` | `active` | Same WR-90 guide; lossless dielectric slab `eps_r = 2.5`, `mu_r = 1.0`, `thickness_m = 0.012` (`z = +-0.006`) | Same (`8.2 ... 12.4` GHz, 43 points) | TE10 `S11, S21`, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `wr90-post` | `active` | Same WR-90 guide; full-height circular PEC post `radius_m = 1.5e-3` along `y`, centred at `x = a/2, z = 0` | Same (`8.2 ... 12.4` GHz, 43 points) | TE10 `S11, S21`, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `microstrip-line`, `hairpin-filter`, `patch-antenna`, `patch-thin-substrate` | `staged` | `geometry = None` | — | `s_max_abs` | — | — |

The three scored cases are `SCORED = ("sphere-rcs", "wr90-slab", "wr90-post")`.
`wr90-empty` is a control case that measures the port/dispersion floor of an
arm and is not included in the suite score. Staged cases raise
`ValueError("staged")` in `RFCase.evaluate`, `run_task`, and `batch-plan`.

## Modules and Public API

* `wakis.analytic.pec_sphere`: `pec_sphere_coefficients`,
  `pec_sphere_efficiencies`, `pec_sphere_rcs_m2`.
* `wakis.analytic.rect_waveguide`: `te10_slab_s_params`,
  `parallel_plate_green`, `inductive_post_s_params`,
  `inductive_post_uncertainty`.
* `wakis.benchmarks.rf.cases`: `SUITE_VERSION`, `SCORED`, `PREDICTIONS`,
  `RFCase`, `RF_CASES`, `get_rf_case`, `list_rf_cases`.
* `wakis.benchmarks.rf.metrics`: `rcs_error_db`, `s_error_abs`,
  `rcs_from_farfield`, `deembed_s`.
* `wakis.benchmarks.rf.score`: `total_time_s`, `rung_times`,
  `time_to_accuracy`, `certified_rung`, `suite_score`, `compare_scores`,
  `make_reference`, `pinned_times`, `score_records`, `dumps`.
* `wakis.benchmarks.rf.external`: `ExternalArm`.
* `wakis.benchmarks.rf.arms`: `SphereCartesianArm`, `WaveguideCartesianArm`.
* `wakis.benchmarks.rf.runner`: `RF_ARMS`, `build_rf_arm`, `machine_info`,
  `preflight_task`, `run_task`.

## References

* C. F. Bohren, D. R. Huffman, Absorption and Scattering of Light by Small
  Particles, Wiley (1983), 10.1002/9783527618156 (ch. 4; PEC limit taken in
  this brief).
* W. J. Wiscombe, Improved Mie scattering algorithms, Appl. Opt. 19(9), 1505
  (1980), 10.1364/AO.19.001505.
* Y. Leviatan, P. G. Li, A. T. Adams, J. Perini, Single-post inductive obstacle
  in rectangular waveguide, IEEE Trans. Microwave Theory Tech. 31(10), 806-812
  (1983), 10.1109/TMTT.1983.1131610 (filament solution of the post problem).
* D. I. Kaklamani, H. T. Anastassiu, Aspects of the method of auxiliary sources
  (MAS) in computational electromagnetics, IEEE Antennas Propag. Mag. 44(3),
  48-64 (2002), 10.1109/MAP.2002.1028734.
* N. Marcuvitz, Waveguide Handbook, MIT Radiation Laboratory Series vol. 10,
  McGraw-Hill (1951); IEE reprint (1986), 10.1049/PBEW021E.
* P. J. Fleming, J. J. Wallace, How not to lie with statistics: the correct way
  to summarize benchmark results, Commun. ACM 29(3), 218-221 (1986),
  10.1145/5666.5673.
* E. Hammerstad, O. Jensen, Accurate models for microstrip computer-aided
  design, IEEE MTT-S Int. Microwave Symp. Dig., 407-409 (1980),
  10.1109/MWSYM.1980.1124303 (staged microstrip case, sanity bound only).
