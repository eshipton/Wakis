<img src="https://github.com/ImpedanCEI/wakis/blob/main/docs/img/wakis-logo-pink.png" alt="wakis-logo-light-background" width="240">

> Open-source **Wak**e and **I**mpedance **S**olver

[![Documentation Status](https://readthedocs.org/projects/wakis/badge/?version=latest)](https://wakis.readthedocs.io/en/latest/?badge=latest)
[![nightly_tests_CPU_py3.14](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml)
[![codecov](https://codecov.io/github/elenafuengar/wakis/graph/badge.svg?token=7QPYJC23A0)](https://codecov.io/github/elenafuengar/wakis)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![LoC](https://raw.githubusercontent.com/ImpedanCEI/wakis/gh-pages/badge.svg)

![PyPI - Version](https://img.shields.io/pypi/v/wakis?style=flat-square&color=fuchsia)
![PyPI - Downloads](https://img.shields.io/pypi/dm/wakis)
![PyPI - License](https://img.shields.io/pypi/l/wakis?style=flat-square&color=orange)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.14988676.svg)](https://doi.org/10.5281/zenodo.14988676)


`wakis` is a **3D Time-domain Electromagnetic solver** that solves the Integral form of Maxwell's equations using the Finite Integration Technique (FIT) numerical method. It computes the longitudinal and transverse **wake potential and beam-coupling impedance** from the simulated electric and magnetic fields. It is also a multi-purpose solver, capable of simulating planewaves interaction with nano-structures, optical diffraction, and much more!

**Contents:** [About this fork](#about-this-fork) · [What this fork adds](#what-this-fork-adds-to-wakis) · [Tutorial textbook](#the-tutorial-textbook) · [Roadmap](#feature-checklist-and-roadmap) · [Installation](#installation) · [Upstream Wakis](#about)

## About this fork

This is a fork of [CERN's Wakis](https://github.com/ImpedanCEI/wakis), the open-source wake and impedance solver, grown into a
general-purpose electromagnetic and optical design tool. It covers RF and antennas, photonic integrated circuits, LEDs and
microLEDs, metasurfaces, plasmonics and accelerator structures, and its whole pipeline is differentiable for gradient-based
inverse design.

The [examples library (EXAMPLES.md)](EXAMPLES.md) lists every tutorial, study and upstream example with a thumbnail.

How the work is done: every feature is validated against analytic results, conservation laws or independent solvers (exact
series, RCWA, FDFD, method of moments, Meep-inspired tests) with tests that can fail, and documented in the
[physics guide](docs/physicsguide.md) with equations, references and its limits. Every speed or accuracy claim names its
baseline and is measured at equal accuracy; studies run on cloud batch machines and are reproducible from the scripts in
[studies/](studies). Corrections are stated in the text where they happen. Bug fixes and broadly useful features go back to
upstream Wakis as small, focused pull requests (see the roadmap). The
[User Manual & FIT Theory Guide](user_manual.md) has quickstarts, the FIT theory, the API reference and benchmarks.

## What this fork adds to Wakis

Everything added to the Wakis FIT solver in this fork, grouped by area. Each feature ships with validation tests
against analytic results, independent solvers or published data, and most have a section in the
[physics guide](docs/physicsguide.md) with equations, references, limits and failure modes. The benchmark
studies behind each speed or accuracy claim, with their baselines, are in [studies/](studies).

### 1 · Meshes and discretizations

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat1_meshes.jpg" width="300" alt="Voronoi polygonal mesh of a dielectric cylinder, finer cells inside the cylinder"></td>
<td valign="top">

- **Unstructured FIT on triangles and tetrahedra** (`wakis.unstructured`): Body-fitted meshes with circumcentric (Voronoi) dual. Graded triangle meshes and a radial CFS-PML (reflection 2–8×10⁻⁴). Exact discrete adjoint.
- **Local time stepping** (`UnstructuredFIT2D(lts=2)`): Two-level, energy-conserving subcycling in fine-mesh regions: about 2× fewer steps at unchanged error, exact adjoint.
- **Polygonal FIT** (`PolygonFIT2D`): Hybrid square/triangle and Voronoi meshes.
- **Quadtree squares + triangle band** (`wakis.unstructured.subtri`): Cartesian cells away from interfaces, a thin conforming triangle band at curved boundaries, two-level LTS. 5–7× less work than the best Cartesian baseline on the dielectric Mie benchmark.
- **Extruded prism 3D FIT** (`PrismFIT3D`): Triangles × z layers with GPU support: 15× fewer unknowns on a silicon micro-ring, 3–6× less work on a 3D cavity.
- **Cartesian subgridding** (`wakis.subgrid`): Nested 2:1 / 3:1 patches with a symmetric hanging-node interface: energy-conserving, second order, exact transposed step; works with subpixel averaging, PML, plane waves, Drude/Lorentz media and LTS.
- **Curvilinear O-grid FIT** (`wakis.curvilinear`): Body-fitted nonorthogonal 2D FIT with radial PML and dispersive media; fewest unknowns on round dielectric and plasmonic scatterers.
- **High-order DGTD on curved triangles** (`wakis.highorder`): 0.1 % accuracy with about 100× fewer unknowns than low-order FIT on smooth scatterers.
- **Conformal and subpixel averaging** (`conformal='tensor' / 'all'`): Cut-cell PEC, full-tensor subpixel averaging for curved dielectrics, and dispersive subpixel averaging for metals and dispersive dielectrics (passive network, exact adjoint).
- **Graded meshes and mesh overrides** (`PhotonicCircuit(mesh_overrides=…)`, `SubgridPhotonicCircuit`): Local refinement boxes on graded meshes and a photonic integrated circuit simulation kit (shapes, mode ports, monitors, LTS) on top of the subgrid solver.

</td></tr></table>

### 2 · Materials

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat2_materials.jpg" width="300" alt="Dielectric dispersion hierarchy (Debye, Lorentz phonon, electronic Lorentz, Drude) mapped to Wakis poles"></td>
<td valign="top">

- **Dispersive permittivity** (`DispersiveMaterial`): Drude, Lorentz and Debye media through auxiliary differential equations, with pole fitting to measured data and a stability check.
- **Dispersive permeability μ(ω)** (`mu_poles`): Magnetic Lorentz/Debye poles (ferrites, magneto-dielectrics), the exact dual of the permittivity update, with its exact adjoint. Validated on slabs, the Snoek limit and a magnon–photon cavity.
- **Materials library** (`wakis.material_library`): Metals, semiconductors, dielectrics and tissues fitted from the original literature and CC0 refractive-index data, each entry with its source citation; ferrite models for NFC shielding.
- **Thin sheets and thin wires** (`wakis.subcell`): Resistive and PEC sheets and wires thinner than a cell (graphene, resistive films, thin traces, wire antennas). Salisbury screen and wire resonance within 1 %, exact adjoint.
- **Linear plasma wakefields** (`wakis.plasma`): Wakefields in a plasma-filled pipe.

</td></tr></table>

### 3 · Nonlinear and time-varying optics

<table><tr>
<td width="300" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb"><img src="docs/img/readme/tut_03-03.jpg" width="300" alt="Raman soliton self-frequency shift in diamond: full Maxwell FIT against GNLSE and forward models (Tutorial 3.3)"></a><br><a href="tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb"><img src="docs/img/readme/tut_03-04.jpg" width="300" alt="Kerr microring and FIT-informed Lugiato-Lefever soliton microcomb (Tutorial 3.4)"></a><br><a href="tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb"><img src="docs/img/readme/tut_03-05.jpg" width="300" alt="Second-harmonic growth in periodically poled lithium niobate: phase matched, QPM orders, unpoled (Tutorial 3.5)"></a></td>
<td valign="top">

All of these live in [Chapter 3](tutorials/03_nonlinear_and_time_varying_materials/README.md) of the tutorial textbook.

- **Kerr χ⁽³⁾ media** (`KerrMaterial`, `wakis.nonlinear`): Instantaneous sub-cycle Kerr term solved per edge or per cell in the time step (Newton, fixed-point or explicit ADE), with n₂ ↔ χ⁽³⁾ conversion and self-phase-modulation, cavity-shift and THG reference formulas; pulse self-phase modulation against the analytic SPM spectrum ([Tutorial 3.1](tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/kerr_spm.ipynb); also [Tutorial 3.4](tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb), [`examples/013`](examples/013_kerr_nonlinear_optics.py)).
- **Delayed Raman response** (`KerrMaterial(f_R=…, tau_1=…, tau_2=…)`): Blow–Wood damped-oscillator response driven by |E|², as an auxiliary differential equation; Raman solitons in diamond against the GNLSE ([Tutorial 3.3](tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb), [studies/nonlinear-periodic-soliton](studies/nonlinear-periodic-soliton), [studies/diamond-effective-host](studies/diamond-effective-host)).
- **Third-harmonic generation in the full field**: the update acts on the real field, so THG comes out of the time step with no extra model; validated against the undepleted-pump efficiency and the sinc² Maker oscillation ([`tests/test_073_nonlinear_kerr.py`](tests/test_073_nonlinear_kerr.py), [Tutorial 3.3](tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb)).
- **Full χ⁽²⁾ tensor** (`Chi2Material`, `wakis.chi2`): d ↔ χ⁽²⁾ and Voigt conversions, point-group tensors (`point_group_d`: 3m, -43m, mm2, 4mm, 6mm), crystal-to-grid rotation, Kleinman-symmetry check or symmetrization, d_eff for given polarizations, birefringent crystals and an optional χ⁽³⁾ term in the same material ([`tests/test_140_chi2_helpers.py`](tests/test_140_chi2_helpers.py)).
- **Octant coupling** (`Chi2Material(stencil='octant')`, `wakis.chi2_octant`): Every tensor element couples the field components through cell-octant averages; its nonlinear field energy matches an independent cell-corner quadrature to 10⁻¹²; a per-edge diagonal stencil (`'edge'`) is the cheap alternative ([`tests/test_142_chi2_octant.py`](tests/test_142_chi2_octant.py)).
- **Quasi-phase matching** (`PeriodicPoling`): Exact cell-averaged domain poling, QPM period and Fourier coefficient helpers; linear SHG growth across alternating domains, the (2/π)² penalty, tuning curves and the duty law ([Tutorial 3.5](tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb)).
- **Lattice-exact SHG references** (`shg_discrete_couplings_per_V`, `shg_lattice_green_sum_m`): Maker fringes match the discrete lattice Green-function sum to 1.1×10⁻⁴, while the slowly-varying-envelope formula differs by 2 % at every resolution (a model error, not a grid error) ([studies/chi2-maker](studies/chi2-maker), [Tutorial 3.2](tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/shg_maker_fringes.ipynb)).
- **Pockels effect** (`Chi2Material(bias_field_V_per_m=…)`, `pockels_delta_n`, `pockels_r_m_per_V`): A prescribed, optionally time-modulated bias field; the standing-wave frequency shift flips sign with the bias ([`tests/test_141_chi2_edge.py`](tests/test_141_chi2_edge.py)).
- **CPML taper of nonlinear weights** (`cpml_taper_cells`): A raised-cosine taper switches the χ⁽²⁾/χ⁽³⁾ weights off inside the absorbing layer, only on the faces the material reaches ([`tests/test_143_chi2_cpml_taper.py`](tests/test_143_chi2_cpml_taper.py)).
- **CuPy and MPI** (`NonlinearModule`): χ⁽²⁾ and Kerr groups run on GPU (equal to NumPy within 10⁻¹³) and on 2 or 3 MPI ranks (equal to serial within 10⁻¹²); memory and step time are calibrated for `wakis.estimate` ([`tests/test_143_chi2_backends.py`](tests/test_143_chi2_backends.py), [studies/chi2-backends](studies/chi2-backends)).
- **Soliton microcombs** (`solve_lle`): A Lugiato–Lefever solver driven by ring dispersion and coupling extracted from FIT ([Tutorial 3.4](tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb)).
- **Saturable gain and laser media** (`FourLevelGain`, `SaturableGain`, `wakis.gain`): Four-level atomic system coupled to the fields: lasing threshold, gain saturation and mode competition (a Fabry–Pérot laser is the first example); spontaneous-emission Langevin noise so lasers start from noise, and lifetime acceleration for slow upper-state lifetimes. Lasers in [Chapter 8](tutorials/08_light_sources/README.md).
- **Semiconductor gain** (`wakis.gain_semiconductor`): Carrier-density gain with linewidth enhancement factor (chirp), validated on a Fabry–Pérot diode laser (relaxation-oscillation frequency against rate equations with a measured cold-cavity photon lifetime).
- **Time-varying materials** (`wakis.time_varying`): ε(t), σ(t), μ(t), σ_m(t) and time-varying Drude plasmas ω_p(t), with temporal Fresnel, temporal-slab and photonic-time-crystal (Floquet/Mathieu) references; time interfaces and photonic time crystals in [Tutorial 3.6](tutorials/03_nonlinear_and_time_varying_materials/03-06_time_varying_media/time_varying_media.ipynb).

</td></tr></table>

### 4 · Sources and boundaries

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat3_sources.jpg" width="300" alt="Plane wave diffracted by a slanted grating with Bloch-periodic boundaries"></td>
<td valign="top">

- **Soft and magnetic current sources** (`CurrentSource`): Gaussian (zero-DC), continuous and custom profiles; magnetic currents and one-directional Huygens sources.
- **Total-field / scattered-field plane waves** (`TFSFSource`): Incident field from a 1D FIT line, leakage at round-off (10⁻¹⁵), 2D and 3D, CPU and GPU; a scattered-field variant for unstructured meshes.
- **Bloch-periodic boundaries** (`wakis.bloch`): Complex fields in unit cells, oblique plane waves at fixed transverse wavevector.
- **Triangular and honeycomb lattices** (`wakis.lattices`): Hexagonal crystals on Cartesian supercells, band unfolding, plane-wave reference bands and gauge-invariant Berry curvature (Tutorial 7.6).
- **Broadband oblique incidence and Floquet ports** (`wakis.floquet`): Constant-angle spectra from (k∥, f) sampling, Floquet-mode ports and S-matrices, and a built-in 1D RCWA reference; validated against Fresnel, Brewster, total internal reflection and fmmax.
- **Dispersion-free wake computation** (`scheme='tete'`): Explicit TE/TM stepping along the beam axis removes numerical Cherenkov radiation: smooth-pipe wake at round-off and 19× less work for a 1 % loss-factor error.
- **Incoherent emitters and reciprocity** (`wakis.subgrid.emitters`): Incoherent dipole ensembles, analytic dipole-above-mirror and slab references, and emission computed as absorption via Helmholtz reciprocity (LEDs, microLEDs).
- **Linearized electron beams** (`wakis.beam_fluid`): Cold-fluid beam coupled to the fields, space-charge reduction factors (planar, cylindrical, rectangular) and ballistic bunching for slow-wave-structure and TWT work. A driven inflow boundary (`inflow_rho1`, `inflow_v1`) and gap modulation excite space-charge waves at the beam entrance ([derivation](docs/linear_beam.md)). Correction (2026-10-31): the inflow test's amplitude check, as first released, also accepted an uncorrected amplitude; it now sits halfway between the predicted 1/cos(ωΔt/2) factor and no correction, and rejects the latter.
- **Self-consistent particles** (`wakis.particles`): Electromagnetic particle-in-cell on the FIT grid: charge-conserving Esirkepov deposit (discrete Gauss law to 10⁻¹³), Boris, Vay and Higuera–Cary pushers, absorbing, PEC and collector boundaries, on CPU and GPU (CuPy kernels with no host synchronisation in the step), and on several GPUs or CPU ranks with MPI slab decomposition (GPU-to-GPU NCCL or pinned-host MPI transfers).

</td></tr></table>

### 5 · Ports, monitors and post-processing

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat4_monitors.jpg" width="300" alt="Far-field patterns of a dielectric sphere from the near-to-far transform against Lorenz-Mie theory"></td>
<td valign="top">

- **Lumped elements and S-parameters** (`wakis.lumped, wakis.sparameters`): R/L/C elements, discrete ports, S-parameters, Touchstone export, energy-decay stopping.
- **Mode solver and mode ports** (`wakis.mode_solver`): 2D eigenmodes, mode sources and mode decomposition.
- **DFT, flux and diffraction monitors**: Frequency-domain fields, Poynting flux, and diffraction-order efficiencies (TE/TM/circular).
- **Near-to-far transform** (`wakis.near2far`): Far-field patterns and antenna metrics: directivity, gain, efficiency, axial ratio.
- **Resonances and Q** (`harminv, ResonanceMonitor`): Harmonic inversion for resonance frequencies and quality factors.
- **Benchmark suite** (`wakis.benchmarks`): Shared references B1–B5: dielectric Mie cylinder, Au/Ag nanocylinders, Au dimer gaps, multi-cylinder T-matrix, Hallén thin-wire dipole.

</td></tr></table>

### 6 · Inverse design

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat5_inverse.jpg" width="300" alt="invrs-gym designs optimized with the exact Wakis adjoint and their fields"></td>
<td valign="top">

- **Exact discrete adjoint** (`wakis.inverse`): Gradients through the discrete time stepper to round-off (dot-product tests ~10⁻¹⁵), with a JAX wrapper, on CPU, GPU and MPI, for all features above.
- **Adjoint memory options** (`AdjointSimulation(memory=…)`): Binomial checkpointing (bitwise-equal gradients), time reversal with recorded boundary layers, optional Nyquist storage (after Park, Miller & Chung, [arXiv:2607.08159](https://arxiv.org/abs/2607.08159)): exact gradients in 30–60× less memory.
- **Material grids, filters and projections**: Density parameterization, conic filters, tanh projection and differentiable subpixel smoothing (MaterialGrid(smoothing='tensor')).
- **Subpixel-smoothed projection** (`wakis.inverse.smoothed_projection`): Binary designs that stay differentiable at β = ∞, evaluated per edge.
- **invrs-gym bridge** (`github.com/eshipton/invrs-wakis`): Runs the invrs-gym photonic design challenges with Wakis and scores them with the official evaluators. Our waveguide-bend and power-splitter designs score above the published leaderboard best at the required feature size.

This work builds on the adjoint inverse-design literature, and in particular on the work of Owen Miller's group at Yale ([millergroup.yale.edu](https://millergroup.yale.edu)): computational inverse design from fundamental physics ([Miller 2012](https://arxiv.org/abs/1308.0212)), adjoint shape optimization ([Lalau-Keraly et al. 2013](https://doi.org/10.1364/OE.21.021693)), inverse-designed high-NA achromatic metalenses ([Chung & Miller 2020](https://doi.org/10.1364/OE.385440)), computational bounds on what any design can reach ([Kuang & Miller 2020](https://doi.org/10.1103/PhysRevLett.125.263607)), the photonics inverse-design benchmarks that the invrs-gym metalens and metagrating challenges come from ([Chen et al. 2024](https://doi.org/10.1364/JOSAB.506412)), and memory-efficient Nyquist-sampled time-domain adjoints ([Park, Miller & Chung 2026](https://arxiv.org/abs/2607.08159)).

</td></tr></table>

### 7 · Performance and tooling

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat6_performance.jpg" width="300" alt="Fused GPU time step against the standard step on an NVIDIA L4"></td>
<td valign="top">

- **Fused GPU time stepping** (`SolverFIT3D(use_gpu=True, fused=True)`): Step, CPML, sources, monitors, subpixel averaging, dispersive media and the adjoint in a few kernels replayed as CUDA graphs: 45× faster inverse-design iterations on an L4.
- **Faster core step**: Forward step about 2× faster on CPU and GPU; periodic setup 59 s → 0.02 s.
- **Memory and run-time estimator** (`wakis.estimate`): Predicts memory and time before a run, with a preflight check against the machine.
- **Design templates** (`wakis.templates`): Patch and dipole antennas, waveguides, metasurface cells, silicon photonics, with sweeps and optimizers.
- **Correctness fixes**: Second-order boundaries on non-uniform meshes, mixed PEC/PMC masks, tensor-update initialization, MPI fixes (CPML deadlock, rank-boundary sources and monitors).
- **Figure and schematic tools** (`wakis.figstyle`, `wakis.schematic`): A shared publication figure style and labelled simulation-setup schematics (geometry, sources, monitors, boundaries, mesh, excitation) drawn from the solver objects.

</td></tr></table>

### 8 · Next up

<table><tr>
<td width="300" valign="top"><img src="docs/img/readme/cat7_development.jpg" width="300" alt="Fabry-Perot laser built with the gain-media feature: schematic and light-current curve, the starting point for the laser tutorials"></td>
<td valign="top">

- **Vacuum electronics**: folded-waveguide, helix, metamaterial and FSS slow-wave structures; traveling-wave-tube gain; backward-wave oscillators; a beam over a slow-wave structure.
- **Magnetic antennas**: magnetic antennas in cavities.
- **Particles at scale**: multi-node GPU runs, beam injection and emission, and large-signal tutorials: space-charge-limited diode, TWT saturation, metamaterial backward-wave oscillator, klystron, nonlinear plasma wakefields.

</td></tr></table>

**Upstream contributions.** Four fixes merged into CERN's Wakis (PR #109, mixed PEC/PMC masks; PR #110, a CPML + MPI deadlock; PR #112, the 3D wake-potential accumulator; PR #113, plane-wave gradient), one under review (PR #111, tensor-update initialization; reply posted) and four open (PRs #118, #119, #120, #121), plus analysis and tests offered on PR #105 and issue #62.

## The tutorial textbook

73 tutorials in ten chapters, from fields on a grid and nonlinear materials to antennas, silicon photonics, light sources, vacuum
electronics and inverse design. Each one is a single-source script that generates its notebook and figures,
reproduces a publication or an exact result, and includes a resolution study. Open any of them in Colab with the
badge. Full chapter guides: [`tutorials/README.md`](tutorials/README.md); every tutorial, study and planned
example: [`EXAMPLES.md`](EXAMPLES.md).

### Chapter 1 · Fields on a Grid

[Chapter guide](tutorials/01_fields_on_a_grid/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/01_fields_on_a_grid/01-01_plane_wave/plane_wave.ipynb"><img src="docs/img/readme/tut_01-01.jpg" width="170" alt="Tutorial 1.1"></a></td><td width="300" valign="top"><b><a href="tutorials/01_fields_on_a_grid/01-01_plane_wave/plane_wave.ipynb">1.1 · Plane wave in a box</a></b><br><sub>Exact discrete Yee dispersion, Courant limit, TF/SF round-off leakage, CPML reflection</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/01_fields_on_a_grid/01-01_plane_wave/plane_wave.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/01_fields_on_a_grid/01-02_slab_rt/slab_rt.ipynb"><img src="docs/img/readme/tut_01-02.jpg" width="170" alt="Tutorial 1.2"></a></td><td width="300" valign="top"><b><a href="tutorials/01_fields_on_a_grid/01-02_slab_rt/slab_rt.ipynb">1.2 · Reflection and transmission at a slab</a></b><br><sub>Fresnel equations and the Fabry–Pérot transfer matrix; subpixel averaging</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/01_fields_on_a_grid/01-02_slab_rt/slab_rt.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

### Chapter 2 · Materials

[Chapter guide](tutorials/02_materials/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/02_materials/02-01_dispersion_physics/dispersion_physics.ipynb"><img src="docs/img/readme/tut_02-01.jpg" width="170" alt="Tutorial 2.1"></a></td><td width="300" valign="top"><b><a href="tutorials/02_materials/02-01_dispersion_physics/dispersion_physics.ipynb">2.1 · Where dispersion comes from</a></b><br><sub>Lorentz, Drude and Debye media; Kramers–Kronig, f-sum rule, ADE stability</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/02_materials/02-01_dispersion_physics/dispersion_physics.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/02_materials/02-02_fitting_measured_data/fitting_measured_data.ipynb"><img src="docs/img/readme/tut_02-02.jpg" width="170" alt="Tutorial 2.2"></a></td><td width="300" valign="top"><b><a href="tutorials/02_materials/02-02_fitting_measured_data/fitting_measured_data.ipynb">2.2 · Fitting measured material data</a></b><br><sub>Multi-pole fits to Johnson &amp; Christy Au/Ag, Malitson SiO₂ and Gabriel tissues</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/02_materials/02-02_fitting_measured_data/fitting_measured_data.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/02_materials/02-03_magnetic_materials/magnetic_materials.ipynb"><img src="docs/img/readme/tut_02-03.jpg" width="170" alt="Tutorial 2.3"></a></td><td width="300" valign="top"><b><a href="tutorials/02_materials/02-03_magnetic_materials/magnetic_materials.ipynb">2.3 · Magnetic materials</a></b><br><sub>Dispersive μ(ω): Snoek limit, impedance-matched slabs, magnon–photon avoided crossing</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/02_materials/02-03_magnetic_materials/magnetic_materials.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/02_materials/02-04_emi_shielding_materials/emi_shielding_materials.ipynb"><img src="docs/img/readme/tut_02-04.jpg" width="170" alt="Tutorial 2.4"></a></td><td width="300" valign="top"><b><a href="tutorials/02_materials/02-04_emi_shielding_materials/emi_shielding_materials.ipynb">2.4 · EMI shielding and absorbing materials</a></b><br><sub>Commercially available absorbers fitted from datasheet curves, Schelkunoff shielding, Rozanov limit</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/02_materials/02-04_emi_shielding_materials/emi_shielding_materials.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

### Chapter 3 · Nonlinear and Time-Varying Materials

[Chapter guide](tutorials/03_nonlinear_and_time_varying_materials/README.md) · every χ⁽²⁾, χ⁽³⁾ (Kerr), Raman and
time-varying tutorial is in this chapter. Planned: diamond-waveguide Raman soliton
(catalogue in [EXAMPLES.md](EXAMPLES.md)). Lasers with saturable gain are in Chapter 8.

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/kerr_spm.ipynb"><img src="docs/img/readme/tut_03-01.jpg" width="170" alt="Tutorial 3.1"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/kerr_spm.ipynb">3.1 · Kerr self-phase modulation</a></b><br><sub>n₂ from χ⁽³⁾ (the 3/4); SPM spectra vs theory; cascaded third harmonic lowers the phase by r_b</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/kerr_spm.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/shg_maker_fringes.ipynb"><img src="docs/img/readme/tut_03-02.jpg" width="170" alt="Tutorial 3.2"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/shg_maker_fringes.ipynb">3.2 · Second-harmonic generation and Maker fringes</a></b><br><sub>χ⁽²⁾ tensor and d_eff; Maker fringes vs the exact lattice sum; continuum L_c off 28 % at 20 cpw</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/shg_maker_fringes.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb"><img src="docs/img/readme/tut_03-03.jpg" width="170" alt="Tutorial 3.3"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb">3.3 · Raman solitons in diamond: Maxwell vs GNLSE</a></b><br><sub>Fission, dispersive wave and Raman shift; forward-model gap closed by the BFME</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb"><img src="docs/img/readme/tut_03-04.jpg" width="170" alt="Tutorial 3.4"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb">3.4 · Kerr nonlinear media and soliton microcombs</a></b><br><sub>χ⁽³⁾ in FIT; Bessel WGM dispersion; FIT-informed LLE</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/kerr_microcomb.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb"><img src="docs/img/readme/tut_03-05.jpg" width="170" alt="Tutorial 3.5"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb">3.5 · Quasi-phase-matched SHG with periodic poling</a></b><br><sub>PPLN domains on the grid; (2/π)² penalty, tuning curves, duty law; grid dispersion detunes the grating</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-06_time_varying_media/time_varying_media.ipynb"><img src="docs/img/readme/tut_03-06.jpg" width="170" alt="Tutorial 3.6"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-06_time_varying_media/time_varying_media.ipynb">3.6 · Time interfaces and photonic time crystals</a></b><br><sub>Temporal Fresnel laws, momentum gaps and growth rate m/8</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-06_time_varying_media/time_varying_media.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/tfln_shg.ipynb"><img src="docs/img/readme/tut_03-08.jpg" width="170" alt="Tutorial 3.8"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/tfln_shg.ipynb">3.8 · Second-harmonic generation in thin-film LiNbO₃</a></b><br><sub>PPLN ridge from FIT modes + full-tensor CMT; Λ = 4.138 µm; 3D FIT check; QPM beats modal phase matching</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/tfln_shg.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/qbic_metasurface_shg.ipynb"><img src="docs/img/readme/tut_03-09.jpg" width="170" alt="Tutorial 3.9"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/qbic_metasurface_shg.ipynb">3.9 · Quasi-BIC metasurface SHG</a></b><br><sub>Slanted TiO₂ wires on x-cut LN; Q ∝ 1/sin²α (2.2×10⁵ at 5°); χ⁽²⁾ FIT SHG η ∝ Q²; reciprocity check 0.5 %; vs measured 1.5×10⁻³ cm²/GW</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/qbic_metasurface_shg.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-10_supercontinuum/supercontinuum.ipynb"><img src="docs/img/readme/tut_03-10.jpg" width="170" alt="Tutorial 3.10"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-10_supercontinuum/supercontinuum.ipynb">3.10 · Supercontinuum generation</a></b><br><sub>Dudley–Genty–Coen PCF benchmark; FIT vs GNLSE on the grid dispersion over 3 cm: fission 37.3 vs 37.6 kW, dispersive wave 663.05 vs 663.22 nm, 0.34 dB median; coherence |g12|</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-10_supercontinuum/supercontinuum.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/kerr_sidebands.ipynb"><img src="docs/img/readme/tut_03-11.jpg" width="170" alt="Tutorial 3.11"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/kerr_sidebands.ipynb">3.11 · Kerr sidebands (FWM and THG)</a></b><br><sub>Two tones in fused silica; FWM idler, 3100 nm line and THG; FIT vs exact grid reference 1e-7–1e-4; grid flips the FWM mismatch at 20 cpw</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/kerr_sidebands.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/si_tpa_fca.ipynb"><img src="docs/img/readme/tut_03-12.jpg" width="170" alt="Tutorial 3.12"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/si_tpa_fca.ipynb">3.12 · Two-photon and free-carrier absorption in Si</a></b><br><sub>Passive cubic TPA current + carrier rate equation; energy balance 3e-16; β recovered to 1.1 %; free-carrier blue shift vs spectral reference 0.4 %</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/si_tpa_fca.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/phc_bistability.ipynb"><img src="docs/img/readme/tut_03-13.jpg" width="170" alt="Tutorial 3.13"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/phc_bistability.ipynb">3.13 · Kerr bistability in a photonic-crystal cavity</a></b><br><sub>Si-rod point-defect cavity (Q ≈ 1000) under a triangular power sweep; FIT hysteresis loop vs no-fit coupled-mode theory 3.6 % rms; Kerr coefficient from ring-down within 1 %</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/phc_bistability.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/tfln_eo_modulator.ipynb"><img src="docs/img/readme/tut_03-14.jpg" width="170" alt="Tutorial 3.14"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/tfln_eo_modulator.ipynb">3.14 · Thin-film LiNbO₃ electro-optic modulator</a></b><br><sub>FIT electrostatics + Pockels overlap; V_πL = 2.07 V·cm at 5 µm gap; gold loss; 3D FIT phase shift</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/tfln_eo_modulator.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/soh_slot_modulator.ipynb"><img src="docs/img/readme/tut_03-15.jpg" width="170" alt="Tutorial 3.15"></a></td><td width="300" valign="top"><b><a href="tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/soh_slot_modulator.ipynb">3.15 · Silicon-organic hybrid slot modulator</a></b><br><sub>Doped-Si rails + poled polymer slot; Γ = 0.215 vs Kieninger's 0.208 with their overlap definition; Elmore RC limit; 3D FIT phase check</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/soh_slot_modulator.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

### Chapter 4 · Diffraction and Scattering

[Chapter guide](tutorials/04_diffraction_and_scattering/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-01_single_slit/single_slit.ipynb"><img src="docs/img/readme/tut_04-01.jpg" width="170" alt="Tutorial 4.1"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-01_single_slit/single_slit.ipynb">4.1 · Diffraction by a single slit</a></b><br><sub>Fresnel near field, Fraunhofer far field, vectorial polarization effects</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-01_single_slit/single_slit.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-02_double_slit/double_slit.ipynb"><img src="docs/img/readme/tut_04-02.jpg" width="170" alt="Tutorial 4.2"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-02_double_slit/double_slit.ipynb">4.2 · Young&#x27;s double slit</a></b><br><sub>Interference × envelope, missing orders, inter-slit coupling</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-02_double_slit/double_slit.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-03_n_slits/n_slits.ipynb"><img src="docs/img/readme/tut_04-03.jpg" width="170" alt="Tutorial 4.3"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-03_n_slits/n_slits.ipynb">4.3 · N-slit diffraction gratings</a></b><br><sub>Principal maxima, N−2 sidelobes, resolving power, periodic vs finite N</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-03_n_slits/n_slits.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-04_mie_cylinder/mie_cylinder.ipynb"><img src="docs/img/readme/tut_04-04.jpg" width="170" alt="Tutorial 4.4"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-04_mie_cylinder/mie_cylinder.ipynb">4.4 · Mie scattering by a dielectric cylinder (2D)</a></b><br><sub>Exact Mie series: staircase vs conformal vs triangle meshes</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-04_mie_cylinder/mie_cylinder.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-05_mie_sphere/mie_sphere.ipynb"><img src="docs/img/readme/tut_04-05.jpg" width="170" alt="Tutorial 4.5"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-05_mie_sphere/mie_sphere.ipynb">4.5 · Mie scattering by a sphere (3D)</a></b><br><sub>Lorenz–Mie S₁/S₂ and Q_sca with the near-to-far-field transform</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-05_mie_sphere/mie_sphere.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/04_diffraction_and_scattering/04-06_plasmonic_cylinder/plasmonic_cylinder.ipynb"><img src="docs/img/readme/tut_04-06.jpg" width="170" alt="Tutorial 4.6"></a></td><td width="300" valign="top"><b><a href="tutorials/04_diffraction_and_scattering/04-06_plasmonic_cylinder/plasmonic_cylinder.ipynb">4.6 · Localized surface plasmons of a metal cylinder</a></b><br><sub>Mie series for Drude–Lorentz Ag/Au; body-fitted triangles</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/04_diffraction_and_scattering/04-06_plasmonic_cylinder/plasmonic_cylinder.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

### Chapter 5 · Radiation and Antennas

[Chapter guide](tutorials/05_radiation_and_antennas/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-01_point_dipole/point_dipole.ipynb"><img src="docs/img/readme/tut_05-01.jpg" width="170" alt="Tutorial 5.1"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-01_point_dipole/point_dipole.ipynb">5.1 · Point (Hertzian) dipole in 3D</a></b><br><sub>Near, intermediate and far zones; radiation resistance; directivity 1.5</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-01_point_dipole/point_dipole.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-02_wire_dipoles/wire_dipoles.ipynb"><img src="docs/img/readme/tut_05-02.jpg" width="170" alt="Tutorial 5.2"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-02_wire_dipoles/wire_dipoles.ipynb">5.2 · Half-wave dipole and quarter-wave monopole</a></b><br><sub>Balanis impedance and pattern, image theory, thin-wire subcell model</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-02_wire_dipoles/wire_dipoles.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror/dipole_near_mirror.ipynb"><img src="docs/img/readme/tut_05-03.jpg" width="170" alt="Tutorial 5.3"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror/dipole_near_mirror.ipynb">5.3 · Dipole near a mirror</a></b><br><sub>Drexhage oscillation, Purcell factor, exact Sommerfeld integral for silver</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror/dipole_near_mirror.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-04_pcb_ifa_2g4/pcb_ifa_2g4.ipynb"><img src="docs/img/readme/tut_05-04.jpg" width="170" alt="Tutorial 5.4"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-04_pcb_ifa_2g4/pcb_ifa_2g4.ipynb">5.4 · 2.4 GHz printed inverted-F antenna</a></b><br><sub>Texas Instruments DN007: S₁₁, impedance, 3D gain, Wheeler–Chu limit</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-04_pcb_ifa_2g4/pcb_ifa_2g4.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-05_radar_patch_array_77g/radar_patch_array_77g.ipynb"><img src="docs/img/readme/tut_05-05.jpg" width="170" alt="Tutorial 5.5"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-05_radar_patch_array_77g/radar_patch_array_77g.ipynb">5.5 · 77 GHz series-fed patch array</a></b><br><sub>Yang et al. 2020 automotive radar array: gain and sidelobes</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-05_radar_patch_array_77g/radar_patch_array_77g.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-06_nfc_coils/nfc_coils.ipynb"><img src="docs/img/readme/tut_05-06.jpg" width="170" alt="Tutorial 5.6"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-06_nfc_coils/nfc_coils.ipynb">5.6 · NFC reader and tag coils at 13.56 MHz</a></b><br><sub>Wheeler/Grover inductance, Neumann mutual inductance, ferrite shielding</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-06_nfc_coils/nfc_coils.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-07_magnetic_toroid/magnetic_toroid.ipynb"><img src="docs/img/readme/tut_05-07.jpg" width="170" alt="Tutorial 5.7"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-07_magnetic_toroid/magnetic_toroid.ipynb">5.7 · The magnetic toroid</a></b><br><sub>A closed magnetization loop radiates as an axial electric dipole; Marinov compensation, octupole correction</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-07_magnetic_toroid/magnetic_toroid.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-08_magnetic_antenna_ground/magnetic_antenna_ground.ipynb"><img src="docs/img/readme/tut_05-08.jpg" width="170" alt="Tutorial 5.8"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-08_magnetic_antenna_ground/magnetic_antenna_ground.ipynb">5.8 · Magnetic antennas on and near a ground plane</a></b><br><sub>Image theory, +3 dB over PEC, efficiency below the magneto-dielectric bound</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-08_magnetic_antenna_ground/magnetic_antenna_ground.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/05_radiation_and_antennas/05-09_implant_antennas_tissue/implant_antennas_tissue.ipynb"><img src="docs/img/readme/tut_05-09.jpg" width="170" alt="Tutorial 5.9"></a></td><td width="300" valign="top"><b><a href="tutorials/05_radiation_and_antennas/05-09_implant_antennas_tissue/implant_antennas_tissue.ipynb">5.9 · Electric vs magnetic implant antennas in tissue</a></b><br><sub>Near-zone loss, Li et al. efficiency bounds, ferrite cores</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/05_radiation_and_antennas/05-09_implant_antennas_tissue/implant_antennas_tissue.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

### Chapter 6 · Guided Waves

[Chapter guide](tutorials/06_guided_waves/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-01_y_junction/y_junction.ipynb"><img src="docs/img/readme/tut_06-01.jpg" width="170" alt="Tutorial 6.1"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-01_y_junction/y_junction.ipynb">6.1 · Y-junction power splitter</a></b><br><sub>Zhang et al. 2013; independent 56-cells-per-wavelength reference</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-01_y_junction/y_junction.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-02_euler_bend/euler_bend.ipynb"><img src="docs/img/readme/tut_06-02.jpg" width="170" alt="Tutorial 6.2"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-02_euler_bend/euler_bend.ipynb">6.2 · Euler waveguide bend</a></b><br><sub>Bend loss vs radius, Euler vs circular</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-02_euler_bend/euler_bend.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-03_size_converter/size_converter.ipynb"><img src="docs/img/readme/tut_06-03.jpg" width="170" alt="Tutorial 6.3"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-03_size_converter/size_converter.ipynb">6.3 · Mode size converters</a></b><br><sub>Tapers, Luneburg lens and semi-lens; TE₀ transmission vs 3D FDTD</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-03_size_converter/size_converter.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-04_strip_to_slot/strip_to_slot.ipynb"><img src="docs/img/readme/tut_06-04.jpg" width="170" alt="Tutorial 6.4"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-04_strip_to_slot/strip_to_slot.ipynb">6.4 · Strip-to-slot mode converters</a></b><br><sub>Subpixel averaging vs staircase on a 100 nm slot</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-04_strip_to_slot/strip_to_slot.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-05_crossing/crossing.ipynb"><img src="docs/img/readme/tut_06-05.jpg" width="170" alt="Tutorial 6.5"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-05_crossing/crossing.ipynb">6.5 · Waveguide crossing</a></b><br><sub>Cosine tapers: 0.19 dB insertion loss, −44 dB crosstalk</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-05_crossing/crossing.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-06_mmi_1x4/mmi_1x4.ipynb"><img src="docs/img/readme/tut_06-06.jpg" width="170" alt="Tutorial 6.6"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-06_mmi_1x4/mmi_1x4.ipynb">6.6 · 1×4 MMI power splitter</a></b><br><sub>Self-imaging; 0.47 dB excess loss; width × length sweep</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-06_mmi_1x4/mmi_1x4.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-07_mmi_2x2/mmi_2x2.ipynb"><img src="docs/img/readme/tut_06-07.jpg" width="170" alt="Tutorial 6.7"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-07_mmi_2x2/mmi_2x2.ipynb">6.7 · 2×2 MMI coupler</a></b><br><sub>Splitting ratio and 90° phase</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-07_mmi_2x2/mmi_2x2.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-08_directional_coupler/directional_coupler.ipynb"><img src="docs/img/readme/tut_06-08.jpg" width="170" alt="Tutorial 6.8"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-08_directional_coupler/directional_coupler.ipynb">6.8 · Directional coupler</a></b><br><sub>Supermode beating vs coupled-mode theory; sidewall-angle sensitivity</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-08_directional_coupler/directional_coupler.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-09_ring_coupling/ring_coupling.ipynb"><img src="docs/img/readme/tut_06-09.jpg" width="170" alt="Tutorial 6.9"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-09_ring_coupling/ring_coupling.ipynb">6.9 · Waveguide-to-ring point coupler</a></b><br><sub>Coupling vs gap against coupled-mode theory</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-09_ring_coupling/ring_coupling.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/06_guided_waves/06-10_ring_add_drop/ring_add_drop.ipynb"><img src="docs/img/readme/tut_06-10.jpg" width="170" alt="Tutorial 6.10"></a></td><td width="300" valign="top"><b><a href="tutorials/06_guided_waves/06-10_ring_add_drop/ring_add_drop.ipynb">6.10 · Microring add-drop filter</a></b><br><sub>FSR, loaded Q and gap sweep vs coupled-mode theory</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/06_guided_waves/06-10_ring_add_drop/ring_add_drop.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

*Planned:* Grating couplers, polarization devices, (de)multiplexers and more splitters and couplers (catalogue in [EXAMPLES.md](EXAMPLES.md)).

### Chapter 7 · Periodic Structures

[Chapter guide](tutorials/07_periodic_structures/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-01_bragg_grating/bragg_grating.ipynb"><img src="docs/img/readme/tut_07-01.jpg" width="170" alt="Tutorial 7.1"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-01_bragg_grating/bragg_grating.ipynb">7.1 · Waveguide Bragg grating</a></b><br><sub>Bragg wavelength convergence, coupled-mode theory, apodization</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-01_bragg_grating/bragg_grating.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-02_sws_cold_test/sws_cold_test.ipynb"><img src="docs/img/readme/tut_07-02.jpg" width="170" alt="Tutorial 7.2"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-02_sws_cold_test/sws_cold_test.ipynb">7.2 · Slow-wave structure cold test</a></b><br><sub>Corrugated and glide-symmetric waveguides: dispersion, Pierce impedance</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-02_sws_cold_test/sws_cold_test.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-03_quasi_bic_metasurface/quasi_bic_metasurface.ipynb"><img src="docs/img/readme/tut_07-03.jpg" width="170" alt="Tutorial 7.3"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-03_quasi_bic_metasurface/quasi_bic_metasurface.ipynb">7.3 · Quasi-bound states in the continuum</a></b><br><sub>Metasurface Q ∝ α⁻², Fano spectra, absorption-limited Q</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-03_quasi_bic_metasurface/quasi_bic_metasurface.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-04_ar_waveguide_combiner/ar_waveguide_combiner.ipynb"><img src="docs/img/readme/tut_07-04.jpg" width="170" alt="Tutorial 7.4"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-04_ar_waveguide_combiner/ar_waveguide_combiner.ipynb">7.4 · AR waveguide combiner</a></b><br><sub>k-space map, field-of-view limits, RGB in-coupler efficiencies</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-04_ar_waveguide_combiner/ar_waveguide_combiner.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-05_slanted_grating_coupler/slanted_grating_coupler.ipynb"><img src="docs/img/readme/tut_07-05.jpg" width="170" alt="Tutorial 7.5"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-05_slanted_grating_coupler/slanted_grating_coupler.ipynb">7.5 · Slanted and blazed in-coupler gratings</a></b><br><sub>Unidirectional coupling; conformal subpixel meshing vs staircase</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-05_slanted_grating_coupler/slanted_grating_coupler.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/07_periodic_structures/07-06_valley_hall_edge_states/valley_hall_edge_states.ipynb"><img src="docs/img/readme/tut_07-06.jpg" width="170" alt="Tutorial 7.6"></a></td><td width="300" valign="top"><b><a href="tutorials/07_periodic_structures/07-06_valley_hall_edge_states/valley_hall_edge_states.ipynb">7.6 · Valley-Hall photonic crystal and edge states</a></b><br><sub>Valley Chern number from FIT fields vs PWE; Z-bend</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/07_periodic_structures/07-06_valley_hall_edge_states/valley_hall_edge_states.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

*Planned:* Diffraction gratings with periodic boundaries, photonic crystals, metasurfaces.

### Chapter 8 · Light Sources

[Chapter guide](tutorials/08_light_sources/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-01_planar_led/planar_led.ipynb"><img src="docs/img/readme/tut_08-01.jpg" width="170" alt="Tutorial 8.1"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-01_planar_led/planar_led.ipynb">8.1 · Planar deep-UV LED</a></b><br><sub>Ryu et al. 2014; analytic escape cone; TE vs TM dipoles</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-01_planar_led/planar_led.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-02_sled_tilted_facet/sled_tilted_facet.ipynb"><img src="docs/img/readme/tut_08-02.jpg" width="170" alt="Tutorial 8.2"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-02_sled_tilted_facet/sled_tilted_facet.ipynb">8.2 · Superluminescent diode tilted facet</a></b><br><sub>Marcuse 1989 residual reflectivity; exact slab overlap</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-02_sled_tilted_facet/sled_tilted_facet.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-03_microled_horn/microled_horn.ipynb"><img src="docs/img/readme/tut_08-03.jpg" width="170" alt="Tutorial 8.3"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-03_microled_horn/microled_horn.ipynb">8.3 · MicroLED with a graded-index micro-horn</a></b><br><sub>Luce et al. 2026 collimation and far field</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-03_microled_horn/microled_horn.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-04_rgb_microled_array/rgb_microled_array.ipynb"><img src="docs/img/readme/tut_08-04.jpg" width="170" alt="Tutorial 8.4"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-04_rgb_microled_array/rgb_microled_array.ipynb">8.4 · RGB microLED array</a></b><br><sub>Chen et al. 2025: incoherent averaging, collimation and crosstalk</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-04_rgb_microled_array/rgb_microled_array.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-05_partial_coherence_double_slit/partial_coherence_double_slit.ipynb"><img src="docs/img/readme/tut_08-05.jpg" width="170" alt="Tutorial 8.5"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-05_partial_coherence_double_slit/partial_coherence_double_slit.ipynb">8.5 · Partially coherent light through a double slit</a></b><br><sub>van Cittert–Zernike, Gaussian Schell model, temporal coherence</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-05_partial_coherence_double_slit/partial_coherence_double_slit.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-06_led_reciprocity/led_reciprocity.ipynb"><img src="docs/img/readme/tut_08-06.jpg" width="170" alt="Tutorial 8.6"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-06_led_reciprocity/led_reciprocity.ipynb">8.6 · Thin-film LED emission by Helmholtz reciprocity</a></b><br><sub>Direct dipole sum (0.07 %), transfer matrix, Janssen et al.</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-06_led_reciprocity/led_reciprocity.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-07_dfb_laser/dfb_laser.ipynb"><img src="docs/img/readme/tut_08-07.jpg" width="170" alt="Tutorial 8.7"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-07_dfb_laser/dfb_laser.ipynb">8.7 · DFB laser with a quarter-wave phase shift</a></b><br><sub>Kogelnik–Shank coupled-wave thresholds; lasing from noise</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-07_dfb_laser/dfb_laser.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-08_microdisk_laser/microdisk_laser.ipynb"><img src="docs/img/readme/tut_08-08.jpg" width="170" alt="Tutorial 8.8"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-08_microdisk_laser/microdisk_laser.ipynb">8.8 · Microdisk whispering-gallery laser</a></b><br><sub>Bessel/Hankel WGM roots; clamping and hole burning</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-08_microdisk_laser/microdisk_laser.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-09_bic_laser/bic_laser.ipynb"><img src="docs/img/readme/tut_08-09.jpg" width="170" alt="Tutorial 8.9"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-09_bic_laser/bic_laser.ipynb">8.9 · Lasing from a bound state in the continuum</a></b><br><sub>Q ∝ k⁻² near Γ; polarization vortex; doughnut beam</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-09_bic_laser/bic_laser.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/08_light_sources/08-10_pcsel/pcsel.ipynb"><img src="docs/img/readme/tut_08-10.jpg" width="170" alt="Tutorial 8.10"></a></td><td width="300" valign="top"><b><a href="tutorials/08_light_sources/08-10_pcsel/pcsel.ipynb">8.10 · Photonic-crystal surface-emitting laser</a></b><br><sub>3D FIT band-edge modes vs coupled-wave theory</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/08_light_sources/08-10_pcsel/pcsel.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>


### Chapter 9 · Vacuum Electronics

[Chapter guide](tutorials/09_vacuum_electronics/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-01_space_charge_waves/space_charge_waves.ipynb"><img src="docs/img/readme/tut_09-01.jpg" width="170" alt="Tutorial 9.1"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-01_space_charge_waves/space_charge_waves.ipynb">9.1 · Space-charge waves on an electron beam</a></b><br><sub>Fast/slow waves, plasma-frequency reduction, Chu kinetic power</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-01_space_charge_waves/space_charge_waves.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-02_cherenkov_radiation/cherenkov_radiation.ipynb"><img src="docs/img/readme/tut_09-02.jpg" width="170" alt="Tutorial 9.2"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-02_cherenkov_radiation/cherenkov_radiation.ipynb">9.2 · Cherenkov radiation from a moving charge</a></b><br><sub>Cone angle cos θ = 1/βn, Frank–Tamm spectrum, numerical Cherenkov</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-02_cherenkov_radiation/cherenkov_radiation.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-03_vacuum_laser_acceleration/vacuum_laser_acceleration.ipynb"><img src="docs/img/readme/tut_09-03.jpg" width="170" alt="Tutorial 9.3"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-03_vacuum_laser_acceleration/vacuum_laser_acceleration.ipynb">9.3 · Laser acceleration of electrons in vacuum</a></b><br><sub>Lawson–Woodward theorem, Huang–Stupakov–Zolotorev screen, attosecond bunches</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-03_vacuum_laser_acceleration/vacuum_laser_acceleration.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-04_smith_purcell_dla/smith_purcell_dla.ipynb"><img src="docs/img/readme/tut_09-04.jpg" width="170" alt="Tutorial 9.4"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-04_smith_purcell_dla/smith_purcell_dla.ipynb">9.4 · Smith–Purcell radiation and the DLA grating</a></b><br><sub>Smith–Purcell dispersion; Peralta et al. 2013 dielectric laser accelerator</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-04_smith_purcell_dla/smith_purcell_dla.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-05_bunch_through_sws/bunch_through_sws.ipynb"><img src="docs/img/readme/tut_09-05.jpg" width="170" alt="Tutorial 9.5"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-05_bunch_through_sws/bunch_through_sws.ipynb">9.5 · Electron bunch through a slow-wave structure</a></b><br><sub>Beam–wave impedance vs Pierce K; L² scaling</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-05_bunch_through_sws/bunch_through_sws.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-06_twt_small_signal_gain/twt_small_signal_gain.ipynb"><img src="docs/img/readme/tut_09-06.jpg" width="170" alt="Tutorial 9.6"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-06_twt_small_signal_gain/twt_small_signal_gain.ipynb">9.6 · Traveling-wave-tube small-signal gain</a></b><br><sub>Pierce theory vs FIT hot tests with a linearized beam</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-06_twt_small_signal_gain/twt_small_signal_gain.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-07_metamaterial_sws_reversed_cherenkov/metamaterial_sws_reversed_cherenkov.ipynb"><img src="docs/img/readme/tut_09-07.jpg" width="170" alt="Tutorial 9.7"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-07_metamaterial_sws_reversed_cherenkov/metamaterial_sws_reversed_cherenkov.ipynb">9.7 · Metamaterial slow-wave structure: reversed Cherenkov radiation</a></b><br><sub>CeSRR backward band (v<sub>g</sub> &lt; 0), upstream energy flow, BWO start current (Duan et al. 2017)</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-07_metamaterial_sws_reversed_cherenkov/metamaterial_sws_reversed_cherenkov.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/09_vacuum_electronics/09-08_mtm_wakefield_wagon_wheel/mtm_wakefield_wagon_wheel.ipynb"><img src="docs/img/readme/tut_09-08.jpg" width="170" alt="Tutorial 9.8"></a></td><td width="300" valign="top"><b><a href="tutorials/09_vacuum_electronics/09-08_mtm_wakefield_wagon_wheel/mtm_wakefield_wagon_wheel.ipynb">9.8 · Reversed-Cherenkov wakefields in a wagon-wheel metamaterial</a></b><br><sub>Backward-wave wakefield of a 65 MeV, 45 nC bunch; upstream RF power vs the measured 25 MW (Lu et al. 2019)</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/09_vacuum_electronics/09-08_mtm_wakefield_wagon_wheel/mtm_wakefield_wagon_wheel.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

*Planned:* Folded-waveguide and helix slow-wave structures, FSS slow-wave structures, backward-wave oscillator, klystron cavities.

### Chapter 10 · Inverse Design

[Chapter guide](tutorials/10_inverse_design/README.md)

<table>
<tr>
<td width="170" valign="top"><a href="tutorials/10_inverse_design/10-01_adjoint_gradients/adjoint_gradients.ipynb"><img src="docs/img/readme/tut_10-01.jpg" width="170" alt="Tutorial 10.1"></a></td><td width="300" valign="top"><b><a href="tutorials/10_inverse_design/10-01_adjoint_gradients/adjoint_gradients.ipynb">10.1 · Adjoint gradients for time-domain Maxwell</a></b><br><sub>Dot-product test (1e-15), finite differences, memory ladder</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/10_inverse_design/10-01_adjoint_gradients/adjoint_gradients.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/10_inverse_design/10-02_waveguide_bend/waveguide_bend.ipynb"><img src="docs/img/readme/tut_10-02.jpg" width="170" alt="Tutorial 10.2"></a></td><td width="300" valign="top"><b><a href="tutorials/10_inverse_design/10-02_waveguide_bend/waveguide_bend.ipynb">10.2 · Inverse design of a 90° waveguide bend</a></b><br><sub>invrs-gym ceviche bend: +0.643 vs leaderboard best −1.250</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/10_inverse_design/10-02_waveguide_bend/waveguide_bend.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
<tr>
<td width="170" valign="top"><a href="tutorials/10_inverse_design/10-03_splitter_and_mode_converter/splitter_and_mode_converter.ipynb"><img src="docs/img/readme/tut_10-03.jpg" width="170" alt="Tutorial 10.3"></a></td><td width="300" valign="top"><b><a href="tutorials/10_inverse_design/10-03_splitter_and_mode_converter/splitter_and_mode_converter.ipynb">10.3 · Power splitter and mode converter</a></b><br><sub>invrs-gym: splitter +0.068 vs +0.009; mode converter +0.312 vs 0.854</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/10_inverse_design/10-03_splitter_and_mode_converter/splitter_and_mode_converter.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
<td width="170" valign="top"><a href="tutorials/10_inverse_design/10-04_metalens/metalens.ipynb"><img src="docs/img/readme/tut_10-04.jpg" width="170" alt="Tutorial 10.4"></a></td><td width="300" valign="top"><b><a href="tutorials/10_inverse_design/10-04_metalens/metalens.ipynb">10.4 · RGB achromatic metalens</a></b><br><sub>Wakis vs fmmax on the reference lens; length-scale-feasible design</sub><br><a href="https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/10_inverse_design/10-04_metalens/metalens.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a></td>
</tr>
</table>

## Feature checklist and roadmap

**Sources, monitors and post-processing**
- [x] Dispersion-free (Cherenkov-free) wake computation: explicit TE/TM time stepping along the beam axis (`SolverFIT3D(scheme='tete')`, Dohlus & Zagorodnov 2009) with z-CPML/TFSF beam, conformal PEC, GPU, MPI and exact adjoint; smooth-pipe wake at round-off (Yee: 1–660 V/pC), 19x less work for 1 % loss-factor error at sigma_z = 0.8 mm ([studies/dispersion-free-wake](studies/dispersion-free-wake))
- [x] Soft current sources (`CurrentSource`) with Gaussian (zero-DC), continuous and custom time profiles
- [x] Magnetic current sources and one-directional (Huygens) sources
- [x] Plane-wave total-field/scattered-field box source (`TFSFSource`): incident field from a 1D FIT line, leakage at round-off (1e-15), 2D and 3D, CPU/GPU; compared with continuum and Meep-style Huygens sheets ([studies/tfsf](studies/tfsf))
- [x] Scattered-field plane-wave source for unstructured meshes with a tabulated separable delay (one sparse mat-vec per step)
- [x] DFT and flux monitors; near-to-far transform and antenna metrics (directivity, gain, efficiency, axial ratio)
- [x] Diffraction-order monitor (Floquet orders, TE/TM/circular polarization)
- [x] Harmonic inversion for resonance frequencies and Q (`harminv`, `ResonanceMonitor`)
- [x] Broadband constant-angle oblique incidence and Floquet-mode ports with S-matrices (`wakis.floquet`), validated against Fresnel, Brewster, total internal reflection and fmmax
- [x] Incoherent dipole ensembles and emission computed as absorption by reciprocity (`wakis.subgrid.emitters`)
- [x] Publication figure style and labelled simulation-setup schematics drawn from the solver objects (`wakis.figstyle`, `wakis.schematic`)
- [x] Adaptive stopping of time-domain S-parameter runs by ring-down extrapolation (`wakis.ringdown`): validated pole fit, analytic tail, energy guard; 1.8–13.9× less wall time than plain truncation at equal accuracy on a loaded cavity, saving ∝ Q ([guide](docs/physicsguide_sections/td_extrapolation.md))
- [x] Passive rational macromodels by relaxed vector fitting with Hamiltonian passivity enforcement and Touchstone export (`wakis.vectorfit`, [guide](docs/physicsguide_sections/vectorfit_macromodel.md))

**Ports, materials and boundaries**
- [x] Lumped R/L/C elements, discrete ports, S-parameters, Touchstone export, energy-decay stopping
- [x] 2D mode solver, mode ports and mode decomposition
- [x] Dispersive materials (Drude/Lorentz/Debye), materials library and pole fitting
- [x] Bloch-periodic boundaries with complex fields; oblique plane waves in unit cells
- [x] Conformal FIT: cut-cell PEC, averaged dielectrics, thin metal sheets
- [x] Full-tensor subpixel averaging for curved dielectrics (`conformal='tensor'`)
- [x] Dispersive subpixel averaging for metals and dispersive dielectrics (passive network, exact adjoint; first order for metals)
- [x] Dispersive permeability μ(ω) for ferrites and magneto-dielectrics (`mu_poles`), exact adjoint
- [x] Materials library fitted from the original literature with source citations (`wakis.material_library`)
- [x] Thin sheets and thin wires below the cell size (`wakis.subcell`): graphene, resistive films, traces, wire antennas
- [x] Gain media: four-level atomic system coupled to the fields (`wakis.gain`), with spontaneous-emission noise and lifetime acceleration
- [x] Semiconductor gain with linewidth enhancement factor (`wakis.gain_semiconductor`)
- [x] Kerr (χ⁽³⁾) and Raman nonlinear media with a FIT-informed LLE microcomb solver (`wakis.nonlinear`)
- [x] Second-order χ⁽²⁾ media: full tensor with point-group helpers, octant coupling, periodic poling (QPM), Pockels bias, CPML taper, CuPy and MPI (`wakis.chi2`)
- [x] Triangular/honeycomb lattices, band unfolding and Berry curvature (`wakis.lattices`)
- [x] Time-varying materials: ε(t), σ(t), μ(t), σ_m(t), time-varying Drude media (`wakis.time_varying`)
- [ ] Gerber/Excellon PCB import with stackup → 3D model
- [ ] Circuit schematic ↔ 3D layout (lumped parts, transmission lines, S-parameter blocks of solved 3D designs)

**Meshes and time stepping**
- [x] Unstructured triangular/tetrahedral FIT, phase 1 (`wakis.unstructured`)
- [x] Graded triangle meshes (`graded_disk_mesh`, `cluster_mesh`) and a radial CFS-PML for unstructured FIT (reflection 2–8e-4)
- [x] Two-level local time stepping for unstructured FIT: energy-conserving, exact adjoint (`lts=2`)
- [x] Polygonal FIT: hybrid square/triangle and Voronoi meshes (`PolygonFIT2D`)
- [x] Cartesian subgridding with nested 2:1/3:1 patches (`wakis.subgrid`): symmetric hanging-node interface (energy-conserving, second order, exact transposed step), sub-pixel averaging, PML, scattered-field plane waves, Drude/Lorentz ADE, LTS; benchmark arm `subgrid-2to1` ([studies/mie-cylinder-subgrid](studies/mie-cylinder-subgrid), [studies/subgrid-benchmarks](studies/subgrid-benchmarks))
- [x] Mesh-override boxes on graded tensor-product meshes (`PhotonicCircuit(mesh_overrides=...)`)
- [x] Subgridding backend for the photonics kit (shapes, mode ports, monitors, LTS) and a graded-vs-subgrid cost study ([studies/subgrid-vs-graded-bragg](studies/subgrid-vs-graded-bragg))
- [x] Cartesian subgridding in 3D, core (`wakis.subgrid3d`): nested 2:1/3:1 refined blocks with a hanging-edge Nédélec trace, energy-conserving with an exact transpose, second-order cavity and interface-reflection convergence; 1.4–2.2× less work than a uniform grid at equal accuracy ([studies/subgrid3d](studies/subgrid3d))
- [x] 3D subgrid local time stepping per level (stability enforced; no wall-time gain shown; [guide](docs/physicsguide_sections/subgrid3d.md))
- [x] 3D subgridding: Drude/Lorentz dispersive media and subpixel (conformal) permittivity inside patches ([guide](docs/physicsguide_sections/subgrid3d_media.md))
- [x] 3D subgridding on MPI (`wakis.subgrid3d.mpi`): bitwise equal to the serial solver in the correctness tests (`max_field_diff=0.0`); 3.25× over serial `SubgridLTSFIT3D(kernels="csr")` at 16 ranks on the large-patch case ([guide](docs/physicsguide_sections/subgrid3d_mpi.md), [studies/subgrid3d/mpi](studies/subgrid3d/mpi))
- [x] 3D subgridding, fused GPU kernels (`wakis/subgrid3d/gpu_fused.py`): bitwise (0 ULP) equal to the NumPy block kernels over 500 steps; parity with fused `SolverFIT3D` (0.92–1.10× where the working set fits or overflows L2 for both; 0.26× at H = 0.0125 m, a cache-capacity effect at one size, not a speedup claim) ([guide](docs/physicsguide_sections/subgrid3d_gpu.md), [studies/subgrid3d/gpu](studies/subgrid3d/gpu))
- [ ] 3D subgridding: CFS-CPML through patches (still refused by default, `allow_patches=False`; residual growth 1.883e-4–4.111e-4 σ_max in the diagnosed configurations; [guide](docs/physicsguide_sections/subgrid3d_cpml_patches.md), [studies/subgrid3d/cpml_patches](studies/subgrid3d/cpml_patches))
- [x] Curvilinear (body-fitted O-grid, nonorthogonal) time-domain FIT in 2D with radial PML, dispersive media and multi-block O-grid/Cartesian meshes (`wakis.curvilinear`): 1.2–1.6× fewer unknowns than graded triangles on the Mie cylinder at 1 %, 4.5× fewer than uniform triangles on a plasmonic Au cylinder at 0.1 %, 3–8× worse than graded triangles on dimer gaps ([studies/mie-cylinder-nfit](studies/mie-cylinder-nfit))
- [x] Curvilinear FIT in 3D (`wakis.curvilinear`): curvilinear hexahedra on conforming hex meshes (butterfly O-grid disk, cubed-sphere ball), PEC wall reconstruction, second-order cavity modes; slower than conformal Cartesian at equal accuracy in the study ([guide](docs/physicsguide_sections/curvilinear3d.md), [studies/curvilinear3d](studies/curvilinear3d))
- [x] High-order DGTD on curved triangles (`wakis.highorder`, [studies/highorder-mie](studies/highorder-mie))
- [ ] High-order Cartesian (2,4) scheme
- [x] Extruded prism 3D FIT (`PrismFIT3D`: triangles × z layers, diagonal Voronoi Hodge, z PML, GPU; `tests/test_050_prism_fit.py`; studies `prism-cavity` (2.9–5.6× less work than graded conformal Cartesian at 0.1–0.05 %), `prism-ring` (Si micro-ring vs a BOR reference), `prism-dipole` (B4, negative result))
- [x] Quadtree squares + conforming triangle band (`wakis.unstructured.subtri`, two-level LTS; `tests/test_subtri*.py`; [studies/subtri-hybrid](studies/subtri-hybrid): B1 5–7× less work, B3 wins vs FIT/FDTD arms, B2 negative result)
- [x] Unstructured FIT phase 2: spherical CFS-PML for tetrahedra (layer reflection 3.0e-4 / 7.0e-5 / 1.7e-5 at 10/16/24 layers normal, ≤ 2.0e-3 at 48–61° for 10 layers, 300–500× below first-order Silver–Müller for the layer alone; tet → prism transition 2.34e-2 / 1.26e-2 / 6.99e-3 at 8 / 16 / 24 cells/λ; order not established; [guide](docs/physicsguide_sections/unstructured_pml3d.md), [studies/unstructured-pml3d](studies/unstructured-pml3d)), GPU path for 2D/3D (52–206× a 1-core SciPy run; [guide](docs/physicsguide_sections/unstructured_gpu.md), [studies/unstructured-gpu](studies/unstructured-gpu)), exact adjoint with per-cell permittivity design and JAX ([guide](docs/physicsguide_sections/unstructured_adjoint.md), [studies/unstructured-adjoint](studies/unstructured-adjoint)).
- [x] Unstructured FIT phase 2, wave 2: tetrahedral lumped and waveguide ports ([guide](docs/physicsguide_sections/unstructured_ports3d.md), [study](studies/unstructured-ports3d)); CAD → tet meshing and time-step tooling (`mesh_cad`, `mesh_stl`, `read_mesh`, `stability_report`, `improve_dt`: 1.47–1.73× larger stable Δt on meshes that are already Delaunay, and it reduces the non-Delaunay faces of gmsh output, which cannot run at any Δt (updated 2026-11-15: node relocation alone can leave some; the wave-3 flip repair removes them, see Corrections); [guide](docs/physicsguide_sections/unstructured_cadmesh.md), [study](studies/unstructured-cadmesh)); MPI domain decomposition (`DistributedFIT`, bitwise equal to the serial step, 9.2× at 32 ranks over the fused serial step on 1.76M tets, one 16-core node; [guide](docs/physicsguide_sections/unstructured_mpi.md), [study](studies/unstructured-mpi)); tetrahedral PML in the adjoint ([study](studies/unstructured-pml3d-adjoint)) and on the GPU (30–35× a 1-thread SciPy step on an L4; [study](studies/unstructured-pml3d-gpu)); hybrid Cartesian/tet box patch (`wakis.hybrid`; frequency domain: PEC sphere 2.4 % vs 29 % staircase at 16 cells/λ; time domain not yet practical; wave 3: see below; [guide](docs/physicsguide_sections/hybrid_cart_tet.md), [study](studies/hybrid-cart-tet))
- [x] Unstructured FIT phase 2, wave 3: tet ports in the adjoint ([guide](docs/physicsguide_sections/unstructured_ports3d_adjoint.md)), on GPU ([guide](docs/physicsguide_sections/unstructured_ports3d_gpu.md)), on MPI ([guide](docs/physicsguide_sections/unstructured_ports3d_mpi.md)), and on general meshes ([guide](docs/physicsguide_sections/unstructured_ports3d_general_mesh.md)); topological flip repair (`flip_to_delaunay`, `improve_dt(repair=True)`; removes all solver-refused faces in the study, can lower dt_max: 0.945-1.054×; [guide](docs/physicsguide_sections/unstructured_cadmesh.md)); hybrid time domain with mixed lumped/consistent mass and patch smoothing (no speed claim; [guide](docs/physicsguide_sections/hybrid_cart_tet.md))
- [x] Adaptive refinement for tetrahedral FIT eigenmodes (`wakis.unstructured` adapt: Rivara longest-edge bisection, residual and Zienkiewicz–Zhu indicators, Dörfler marking): adaptive energy-error slope −0.6629 vs the optimal −2/3 on the L-prism; the pre-registered adaptive-vs-uniform slope-gap test misses its −0.1000 margin (−0.0997 on the energy error) and is kept as a strict xfail ([guide](docs/physicsguide_sections/unstructured_adapt.md), [studies/unstructured-adapt](studies/unstructured-adapt))
- [x] CAD-projected Steiner repair of non-Delaunay faces next to locked CAD curves (`flip_to_delaunay`, `split_projector`): with a CAD projector the layered pillbox reaches 0 negative faces; without a projector 2 faces stay stuck ([guide](docs/physicsguide_sections/unstructured_cadmesh.md), [study](studies/unstructured-cadmesh))
- [x] Curvilinear-hex 3D diagnostics: wall-normal residual and perturbed-box error decomposition ([guide](docs/physicsguide_sections/curvilinear3d.md), [studies/curvilinear3d](studies/curvilinear3d))
- [x] Local time stepping on tetrahedral meshes in 3D (`wakis.unstructured.lts3d`): 1.53–4.05× faster stepping than global leapfrog at equal error, but the stability certificate makes setup dominate runs under ~1 µs simulated, so the automatic mode is 5–12× slower end to end; a fixed 1.5–2× step gains 1.15–1.19× on a graded box. Faster certification is next; [guide](docs/physicsguide_sections/unstructured_lts3d.md), [studies/unstructured-lts3d](studies/unstructured-lts3d))
- [x] S-parameter-driven adaptive refinement for driven tetrahedral FIT (`wakis.unstructured.adapt_driven`, frequency-domain Whitney solve `wakis.unstructured.freqdomain`): 3.1× lower S error than uniform refinement at 2.3e5 DOFs on a WR-90 iris; the remeshing-noise hypothesis is still unresolved ([guide](docs/physicsguide_sections/unstructured_adapt_driven.md))
- [ ] Adaptive refinement for time-domain runs (error-driven `subgrid3d` patch placement)

**Inverse design**
- [x] Exact discrete adjoint with a JAX wrapper (`wakis.inverse`) for all features above, on CPU, GPU and MPI
- [x] Material grids, filters and projections
- [x] Exact-gradient memory ladder (`AdjointSimulation(memory=...)`): binomial checkpointing (bitwise-equal gradients), time reversal with recorded CPML interface layers (lossless problems), opt-in approximate Nyquist storage ([study](studies/adjoint-memory/README.md))
- [x] Differentiable subpixel smoothing for density designs (`MaterialGrid(smoothing='tensor')`)
- [x] Subpixel-smoothed projection (Hammond et al. 2025): differentiable at β = ∞, evaluated per E edge (`MaterialGrid(projection_beta=...)`, `smoothed_projection`) ([studies/ssp](studies/ssp))
- [ ] Differentiable layer thickness
- [x] Shape derivatives by mesh morphing and live derivative tuning on tetrahedral FIT (`wakis.unstructured.shape`, `.tuning`): exact adjoint/direct agreement, reduced model tracks a resonance over ±2 linewidths, ~500× faster than re-solving ([guide](docs/physicsguide_sections/unstructured_shape_tuning.md))
- [x] MCP server for AI assistants (`pip install wakis[mcp]`, `wakis-mcp`): build, preflight, run and plot template designs with hard budgets ([docs](docs/mcp.md))

**Core fixes and performance**
- [x] High-side boundaries on the domain edge and node-centred dual lengths (2nd order on non-uniform meshes)
- [x] PEC/PMC masking, `update_tensors` initialization, MPI (CPML deadlock, grid edge, rank-boundary sources/monitors)
- [x] Forward step ~2x faster on CPU and GPU; periodic setup 59 s → 0.02 s
- [x] Memory and run-time estimator with preflight check (`wakis.estimate`)
- [x] Fused GPU time stepping (`SolverFIT3D(use_gpu=True, fused=True)`): step, CPML, sources, DFT/flux/mode monitors, TF/SF, tensor averaging, ADE and the exact adjoint in a few kernels, replayed as CUDA graphs; invrs bend forward + adjoint 753 s → 15–17 s on an L4, 10–19× on CPML/monitor-heavy runs ([studies/gpu-perf](studies/gpu-perf/README.md)); opt-in until validated as default

**Physics and applications**
- [x] Design templates: patch and dipole antennas, waveguides, metasurface cells, silicon photonics; sweeps and optimizers
- [x] Linear plasma wakefields in a plasma-filled pipe (`wakis.plasma`)
- [x] invrs-gym bridge and round-1 results ([invrs-wakis](https://github.com/eshipton/invrs-wakis))
- [x] invrs-gym round-2 pilot on the lightweight ceviche challenges (all designs meet the length scale)
- [x] invrs-gym round 2 with the official evaluators: waveguide bend +0.643 (leaderboard best −1.250), power splitter +0.068 (+0.009), mode converter +0.312 (0.854, behind), metalens with a guaranteed length scale (Tutorials 10.2–10.4)
- [ ] invrs-gym 3D challenges (metagrating, splitter, meta-atom library, Bayer sorter, photon extractor)
- [x] Self-consistent electromagnetic particles (`wakis.particles`), core and GPU: Esirkepov deposit with Gauss's law at round-off (≤ 9e-14 vs 0.58 for a naive deposit), Boris/Vay/Higuera–Cary pushers, cold-plasma frequency within 2.3e-7 of the discrete dispersion relation; GPU = CPU to a derived round-off bound, 23–387× per coupled step on one L4 vs a 1-thread NumPy reference (examples 017, 018)
- [x] Particles on MPI and multiple GPUs: slab decomposition with particle migration and guard-current reduction, NCCL or pinned-host MPI; multi-rank runs match the serial CPU reference to a derived round-off envelope; 1.8× on 2 L4 at 10⁷ particles with cell sorting, 87–88 % efficiency against an equal-work one-GPU control (example 019)
- [x] Particles: beam self-fields in a PEC pipe (c·B = β·E, 1/γ² force) and numerical Cherenkov radiation at the predicted resonance, including aliased harmonics and the binomial filter (example 021); two-stream instability validated against the discrete dispersion relation (example 022); GPU-resident phase-space, energy, current, emittance and track monitors (example 025); checkpoint and restart of coupled field + particle runs, bitwise on CPU and to a derived round-off bound on GPU
- [x] Particles: hardened beam injection (emitter-plane checks, step-seeded deterministic injection, rise shapes, velocity modulation) and the exact discrete energy balance of the coupled step (example 020); space-charge-limited, thermionic and Fowler–Nordheim emission, with the Child–Langmuir current reproduced to 0.007 % after extrapolation (example 023). Correction (2026-10-31): the release text first said 0.002 %, a figure from before emitted particles received the half-step back-push; the released data give 0.007 %. The Forbes (2006) error bounds quoted for the Fowler–Nordheim emitter have since been checked against the paper: the 0.33 % (v) and 0.4 % (t) relative bounds are confirmed, but the quoted absolute bound |Δv| ≤ 0.0024 is not in the paper (its Table I tabulates at most 0.00237) and was removed, and the absolute bound on t is our derivation, now labelled as such. Correction (2026-10-31): `BeamInjector` now rejects `radius < 0` at construction (`ValueError`) and validates transverse emitter footprints in `_bind`, rejecting footprints that leave a non-periodic transverse domain or enter a transverse CPML layer (`n_pml` cells), footprints wider than one period (`2*radius > L_axis`) on periodic axes, and planar sheet profiles (`"sheet"`, `"sheet_lattice"`) with `y0` on a non-periodic `y` boundary (PEC, PMC or CPML). Correction (2026-10): injected particles now receive a half-step back-push so their velocity sits at the leapfrog level n−½; earlier releases started them at the wrong half step, an O(Δt) error in the injected energy
- [x] Particles: space-charge waves cross-validated against `LinearizedBeam` (example 024): each code's fitted plasma wave number β_q matches its own discrete prediction within a derived slack on the fine grid (particles 5.3e-5 vs the D20 multistream model, `LinearizedBeam` 6.5e-5 vs the cos-form model in the example); in the slow tests `LinearizedBeam` is checked against the exact discrete first-pass phasor of its own scheme (D21) to 3.5e-7 coarse and 6.2e-7 fine; seed-averaged particle check within its noise-inclusive bound on both grids; DC depression within a derived first-cell entrance bound, and with the opt-in image-charge wall stencil (`wall_stencil="image"`, D22) within a second-order bound that again separates charge- from flux-weighted depression ([studies/p5b-dcdep](studies/p5b-dcdep), [studies/lb-modal-prediction](studies/lb-modal-prediction))
- [ ] Particles: multi-node GPU runs, secondary emission, large-signal tutorials
- [ ] Nonlinear plasma wakefields (blowout regime, `wakis.particles`)

**Tutorials** ([tutorials/](tutorials/), Colab notebooks generated from runnable scripts)
- [x] Tutorial textbook, Chapters 1–10: 73 tutorials, each reproducing a publication or an exact result with a resolution study (see [The tutorial textbook](#the-tutorial-textbook))
- [x] Visual examples library ([EXAMPLES.md](EXAMPLES.md)): built tutorials, studies and 153 planned examples with literature references
- [x] Setup schematics, labelled overlays and graded/non-square meshes in Chapters 2 and 4–8 and Tutorials 9.1, 9.2 and 9.4–9.8 (Chapter 1 and Tutorial 9.3 in progress)
- [ ] Tutorial 4.5: 3D resolution study (staircase vs conformal vs tensor)
- [ ] Illustrated user manual: one figure per concept, starting with Section 4 (FIT theory and method comparison); figures will live in `user_manual_figures/`
- [x] Laser tutorials: DFB (7.7), microdisk (7.8), BIC laser (7.9) and PCSEL (7.10)
- [x] Coupled-wave theory for photonic-crystal surface-emitting lasers (`wakis.pcsel_cwt`)
- [x] Vacuum electronics, linear: bunch through a slow-wave structure (8.5), traveling-wave-tube small-signal gain (8.6), metamaterial slow-wave structure with reversed Cherenkov radiation and backward-wave-oscillator start current (8.7), reversed-Cherenkov wakefields in a wagon-wheel metamaterial (8.8)
- [ ] Vacuum electronics, remaining: folded-waveguide, helix and FSS slow-wave structures; klystron cavities; large-signal tutorials on `wakis.particles`
- [x] Magnetic antennas on and near ground planes (4.8) and implant antennas in tissue (4.9), on the dispersive-μ feature
- [x] Toroidal magnetic antennas (4.7): a closed magnetization loop radiating as an axial electric dipole, Marinov compensation, finite-r/R octupole
- [ ] Grating couplers, polarization devices and (de)multiplexers (Chapter 6 catalogue)

**Validation and studies**
- [x] ~30 Meep-inspired validation tests (Purcell factor, Fresnel, Bragg mirror, Poynting balance, CPML convergence, line source, ...)
- [x] Mesh-comparison study: Cartesian, conformal, nonorthogonal, triangular and tensor-averaged FIT ([studies/mesh-comparison](studies/mesh-comparison))
- [x] Shared benchmark suite B1–B5 (`wakis.benchmarks`, [studies/benchmarks](studies/benchmarks)): multi-cylinder T-matrix reference, dispersive scattered-field source for triangles, and Hallén thin-wire reference; run windows checked (B1 at 3000 fs, B2/B3 changes < 1e-5)
- [x] Cross-solver RF benchmark suite, milestone 1 (`wakis.benchmarks.rf`, [studies/rf-bench](studies/rf-bench)): PEC sphere RCS vs Mie, WR-90 slab and post vs exact references, one score per machine; conformal FIT passes all gates, staircase fails the sphere ([guide](docs/physicsguide_sections/rf_bench.md))

**Contributions to upstream Wakis**
- [x] Merged: [PR #109](https://github.com/ImpedanCEI/Wakis/pull/109): combine PEC/PMC face masks for mixed boundary types
- [x] Merged: [PR #110](https://github.com/ImpedanCEI/Wakis/pull/110): fix a CPML + MPI deadlock
- [ ] [PR #111](https://github.com/ImpedanCEI/Wakis/pull/111): fix `update_tensors` initialization (open, under review; dedicated test removed at the maintainer's request, reply posted)
- [x] Merged: [PR #112](https://github.com/ImpedanCEI/Wakis/pull/112): fix the accumulator in the 3D wake-potential integration (`calc_long_WP_3d`)
- [x] Merged: [PR #113](https://github.com/ImpedanCEI/Wakis/pull/113): second-order plane-wave gradient (Panofsky–Wenzel) on graded meshes
- [ ] Open: [PR #118](https://github.com/ImpedanCEI/Wakis/pull/118): float32 NumPy 1/2 fix (issue #114)
- [ ] Open: [PR #119](https://github.com/ImpedanCEI/Wakis/pull/119): `get_abs` collocation fix (issue #116); reworked to use the `Field` coordinates the maintainer added in #117, at their request
- [ ] Open: [PR #120](https://github.com/ImpedanCEI/Wakis/pull/120): physics-guide wake definitions (issue #16)
- [ ] Open: [PR #121](https://github.com/ImpedanCEI/Wakis/pull/121): PML matched to the background material (issue #33)
- [x] Analysis and tests offered on [PR #105](https://github.com/ImpedanCEI/Wakis/pull/105) (high-side PEC and dual-grid metrics) and [issue #62](https://github.com/ImpedanCEI/Wakis/issues/62) (wake integration)
- [ ] Further fixes: periodic-setup and time-step performance, quiet `verbose=0`, plane-wave gradient on non-uniform meshes
- [ ] Feature proposals via issues (harmonic inversion, conformal PEC, dispersion-free wake, soft sources, monitors, ports, estimator, dispersive materials)

### Corrections

- **2026-11-29 (staircase baselines after the upstream sync):** This fork now uses upstream Wakis's grid layout (PR #115) and per-component material masks (PR #117). Non-conformal ("staircase") geometry is now marked by sampling each edge midpoint instead of the old rule that zeroed every edge of a cell with any corner inside a solid. Staircase runs are therefore more accurate than the staircase baselines published earlier (examples: plasma-wake staircase error at r = 3a/4 0.23 → 0.084; dispersive-rod and Debye-slab staircase errors 3-10× smaller). Conformal results are unchanged. The test references were re-measured; the staircase column of the plasma-wake table in the physics guide and the 24-cell staircase probe in `tests/test_037_plasma_wake.py` (which now reads a dead node) are still from the old masks and are being re-measured.

- **2026-11-15 (tetrahedral `improve_dt`):** The released README said `improve_dt` "repairs non-Delaunay gmsh output". Node relocation alone does not always do so: at 10 cells/λ it leaves 4 solver-refused faces on the layered pillbox and 1 on the muon cavity (of 17315 and 3992 faces; [`repair.json`](studies/unstructured-cadmesh/results/repair.json)). The topological flip repair (`improve_dt(repair=True)`, wave 3) removes them on these meshes, with a stable Δt 0.945–1.054× that of relocation alone. On the layered-pillbox test mesh 2 faces next to locked CAD curves remain ([guide](docs/physicsguide_sections/unstructured_cadmesh.md)).
- **2026-11-14 (tetrahedral spherical CFS-PML):** The released README and physics guide stated that the 10-layer tetrahedral PML reflects $4.5\times 10^{-4}$ and is "300–500× better than first-order Silver–Müller". The $4.5\times 10^{-4}$ floor was the vacuum reference shell (fixed: $3.0\times 10^{-4}$ / $7.0\times 10^{-5}$ / $1.7\times 10^{-5}$ at 10/16/24 layers), and the tetrahedra → prism-shell transition reflects $1.3\text{–}2.3\times 10^{-2}$ (16/8 cells/$\lambda$), so the whole open boundary is $\sim 1.7\times$ better than Silver–Müller at study resolution; the 300–500× factor applies to the layer alone ([`docs/physicsguide_sections/unstructured_pml3d.md`](docs/physicsguide_sections/unstructured_pml3d.md)).

## Installation

### Install this fork

The `develop` and `main` branches are kept identical.
```bash
pip install "wakis @ git+https://github.com/eshipton/Wakis.git@main"            # solver
pip install "wakis[inverse] @ git+https://github.com/eshipton/Wakis.git@main"   # + JAX for inverse design
```

### Install upstream Wakis
Wakis supports `Python 3.9 - 3.14` and can be installed in any `conda` or `venv` environment.

📖 **For a detailed installation guide (GPU, MPI setup, FAQs), check our [documentation](https://wakis.readthedocs.io/en/latest/installation.html).**

#### Install via PyPI
For basic usage, simply run:
```bash
pip install wakis
```
For additional features, including **interactive 3D plots in Jupyter notebooks** and Wakis' satellite packages, use:
```bash
pip install wakis['all']
```

GPU execution also requires a CuPy build compatible with your CUDA or ROCm installation, and MPI execution requires `mpi4py` plus an MPI runtime. See the [GPU and MPI installation instructions](https://wakis.readthedocs.io/en/latest/installation.html) before running those examples.

To install Wakis from the source, clone the repository and install it in *editable* mode:
```bash
git clone https://github.com/ImpedanCEI/wakis.git
cd wakis
pip install -e .
```

#### Install via Docker
A pre-built [Docker image of Wakis](https://hub.docker.com/r/edelafue/wakis) is available for easy setup and reproducibility.

```bash
sudo docker pull docker.io/edelafue/wakis:latest
sudo docker run --rm -it docker.io/edelafue/wakis:latest /bin/bash
```

💡 **Have a bug, feature request, or suggestion?** Open a [GitHub Issue](https://github.com/ImpedanCEI/wakis/issues) so the community can track it.

🛠️ **Want to contribute?**  To merge your changes into `main`, create a **Pull Request (PR)** following our [PR template](https://github.com/ImpedanCEI/wakis/blob/main/.github/pull_request_template.md).

## About
🚀 Some of `wakis` features:
* Wake potential and impedance calculations for particle beams with different relativistic $\beta$
* Material tensors: permittivity $\varepsilon$, permeability $\mu$, conductivity $\sigma$. Possibility of anisotropy.
* CAD geometry importer (`STL` & `STEP` format) for definition of embedded boundaries and material regions, based on [`pyvista`](https://github.com/pyvista/pyvista), with sub-cell smoothing added in [v0.8.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.8.0).
* Snappy Smart mesh added in [v0.6.2](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.2)
* Boundary conditions: PEC, PMC, periodic, first-order Mur absorbing boundaries (`abc`), PML and CPML, added in [v0.8.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.8.0)
* Different time-domain sources: particle beam, planewave, gaussian wavepacket
* 100% Python, fully exposed API (material tensors and fields $E$, $H$, $J$), with matrix operations based on `numpy` and `scipy.sparse`. Routines ensure multithreaded calculations using Intel's `mkl-service`.
* 1d, 2d, 3d built-in plotting on-the-fly
* Optimized memory consumption & GPU acceleration using `cupy/cupyx` on double and *single* precision: added in [v0.6.1](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.1)
* CUDA-aware MPI parallelization with `mpi4py` and `ipyparallel`: added in [v0.6.0](https://github.com/ImpedanCEI/wakis/releases/tag/v0.6.0)


🧩 Other complementary tools in the ecosystem:
* Wakefield extrapolation via broadband resonator fitting with PIML [`iddefix`](https://github.com/ImpedanCEI/IDDEFIX) evolutionary algorithms
* Non-equidistant Filon Fourier integration with [`neffint`](https://github.com/ImpedanCEI/neffint)
* Beam-induced heating estimation due to impedance with [`bihc`](https://github.com/ImpedanCEI/BIHC)

📣 Tag and version changes are described in each Wakis [GitHub release](https://github.com/ImpedanCEI/wakis/releases).

* For specific needs, please contact the developer 👩‍💻👋: elena.de.la.fuente.garcia@cern.ch

## How to use
📖 Documentation, powered by `sphinx`, is available at [wakis.readthedocs.io](https://wakis.readthedocs.io)

Check 📁 [`examples/`](https://github.com/ImpedanCEI/wakis/tree/main/examples) and [`notebooks/`](https://github.com/ImpedanCEI/wakis/tree/main/notebooks) for different physical applications:
* Planewave interacting with a PEC or dielectric sphere
* Gaussian wavepacket travelling through vacuum / dielectric
* Custom perturbation interacting with PEC geometry
* And of course, **full Wakefield simulation** of different accelerator components on CPU, GPU and with MPI.

Check 🌐📁 [`SWAN_tutorial/`](https://github.com/ImpedanCEI/SWAN_tutorial) for hands-on notebook examples ready to run on CERN's SWAN service's GPUs (A100, Tesla T4):

[<img class="open_in_swan" data-path="your_submodule_name" alt="Open this Gallery in SWAN" src="https://swanserver.web.cern.ch/swanserver/images/badge_swan_white_150.png">][gallery_url]

[gallery_url]:https://cern.ch/swanserver/cgi-bin/go?projurl=https://github.com/ImpedanCEI/SWAN_tutorial.git

Check 🌐📁 [`BE-Seminar-demo/`](https://github.com/ImpedanCEI/BE-Seminar-demo) for a complete live demonstration of Wakis usage.

## Motivation
🎯 The determination of electromagnetic wakefields and their impact on accelerator performance is a significant issue in current accelerator components. These wakefields, which are generated within the accelerator vacuum chamber as a result of the interaction between the structure and a passing beam, can have significant effects on the machine.
These effects can be characterized through the beam coupling impedance in the frequency domain and wake potential in the time domain. Accurate evaluation of these properties is essential for predicting dissipated power and maintaining beam stability.
`wakis` is an open-source tool that can compute wake potential and impedance for both longitudinal and transverse planes for general 3D structures.

* 🌱 `wakis` was firstly presented at the **International Particle Accelerator Conference in 2023** (IPAC23) as a post-processing tool: https://doi.org/10.18429/JACoW-IPAC2023-WEPL170

* 🌳 It has now evolved from a post-processing tool to a full 3D electromagnetic, time domain solver; and has been presented at the **ICAP24: The 14th International Computational Accelerator Physics Conference in 2024**: https://indico.gsi.de/event/19249/contributions/82636/

* 🌸 A dedicated contribution was presented at **IPAC'25: The 16th International Particle Accelerator Conference**: https://inspirehep.net/literature/3101186

## Citing `Wakis`
🔖 Each Wakis release is archived on [Zenodo](https://zenodo.org/records/14988676) with a version-specific DOI. For a citation that points to the latest archived version, use the [concept DOI](https://doi.org/10.5281/zenodo.14988676):

> E. de la Fuente Garcia et al., “Wakis”. Zenodo. https://doi.org/10.5281/zenodo.14988676

---
### Tests badges
[![nightly_tests_CPU_py3.10](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.10.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.10.yml)
[![nightly_tests_CPU_py3.11](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.11.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.11.yml)
[![nightly_tests_CPU_py3.12](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.12.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.12.yml)
[![nightly_tests_CPU_py3.13](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.13.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.13.yml)
[![nightly_tests_CPU_py3.14](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/Wakis/actions/workflows/nightly_tests_CPU_p3.14.yml)
