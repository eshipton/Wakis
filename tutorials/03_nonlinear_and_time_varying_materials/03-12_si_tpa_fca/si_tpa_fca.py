# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

# %% [markdown]
# # Tutorial 3.12 · Two-photon and free-carrier absorption in a silicon waveguide
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/si_tpa_fca.ipynb)
#
# **Abstract.** At 1550 nm a photon (0.80 eV) cannot bridge the 1.12 eV indirect gap of silicon, but two photons can:
# silicon absorbs light in proportion to the *square* of the intensity, $\mathrm dI/\mathrm dz = -\beta I^2$, with
# $\beta \approx 0.5$ cm/GW (Lin, Painter & Agrawal 2007 [1]). Every absorbed photon pair leaves an electron-hole pair
# behind, and these free carriers absorb more light (free-carrier absorption, FCA) and lower the refractive index
# (free-carrier dispersion, FCD), with the empirical Soref-Bennett coefficients [2]. Together they set the power
# ceiling of every silicon nonlinear device: Kerr switches, wavelength converters, Raman lasers, microcombs.
#
# Two-photon absorption is the imaginary part of $\chi^{(3)}$. A phasor-domain code writes it as a complex
# susceptibility; a time-domain code works with the *real* field and has to find a real-valued model that dissipates
# exactly $\beta I^2$ on average. This tutorial derives that model, adds it to Wakis
# (`KerrMaterial(beta_tpa=..., carrier_lifetime=..., **SOREF_BENNETT_1550NM)`), and validates it three ways:
# the exact discrete energy balance, the closed form $1/I(L) = 1/I(0) + \beta L$, and an independent
# coupled-amplitude solver with TPA, FCA, FCD and Kerr. It ends at device scale with the TE0 mode of a
# $450\times220$ nm silicon wire from the FIT mode solver and the continuous-wave power ceiling of a 1 cm wire.
#
# **Prerequisites:** Tutorial 3.1 (Kerr self-phase modulation in FIT, the $3/4$ factor, analytic signals) and
# Chapter 6 (`solve_modes`); see the [chapter README](../README.md).

# %% [markdown]
# ## Learning goals
#
# * Derive why a real-field solver represents TPA as the cubic current $J = \kappa E^3$ with
#   $\kappa = \tfrac23\beta(\varepsilon_0 c n_0)^2$, and why the $\tfrac23$ (not $\tfrac12$) follows from $\langle\cos^4\rangle = 3/8$.
# * Time-centre a nonlinear loss so the update is passive and the discrete energy balance closes to round-off.
# * Drive a carrier rate equation by the *discrete* dissipated power, so photon-pair counting is exact.
# * Validate against closed forms and an independent solver, measure the convergence order, and show that each
#   coefficient matters by mutating it.
#
# ## Contents
#
# 1. Physics from first principles · 2. Setup and assumptions · 3. Discretisation and energy · 4. Pure TPA: the
# inverse-intensity law · 5. Free carriers: pulse, carrier density, blue shift · 6. Convergence and mutations ·
# 7. Device scale: TE0 mode and CW power ceiling · 8. Limits & failure modes · 9. Reproduce · 10. References

# %%
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
if not (HERE / "tpa_sim.py").exists():  # Colab: fetch the tutorial folder
    import subprocess

    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/eshipton/Wakis.git", "/content/Wakis"],
                   check=False)
    HERE = Path("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca")
    sys.path.insert(0, "/content/Wakis")
sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

try:
    from IPython.display import Image, display
except ImportError:  # plain python

    def display(*_a, **_k):
        """No-op outside a notebook."""

    def Image(*_a, **_k):
        """Placeholder outside a notebook."""


import tpa_sim as sim  # noqa: E402


def show(name):
    """Display a committed figure if it exists."""
    p = FIG_DIR / name
    if p.exists():
        display(Image(filename=str(p)))
        print(f"FIG: figures/{name}")
    else:
        print(f"SKIP: figures/{name} missing (run make_figures.py)")


S = json.loads((DATA_DIR / "summary.json").read_text())
A = S["analyses"]
FN = json.loads((DATA_DIR / "figure_numbers.json").read_text())

# %% [markdown]
# ## 1. Physics from first principles
#
# **TPA as Im χ⁽³⁾.** For a monochromatic field $E = \mathrm{Re}[\tilde E e^{+i\omega t}]$ (Wakis convention) the
# cubic polarisation has the fundamental phasor $\tilde P = \tfrac34\varepsilon_0\chi^{(3)}|\tilde E|^2\tilde E$
# (Tutorial 3.1). With $\chi^{(3)} = \chi' - i\chi''$ the imaginary part gives a current
# $\tilde J = i\omega\tilde P$ in phase with $\tilde E$, i.e. a loss. Lin *et al.* [1, Eq. 8] relate it to the
# measured coefficient: $\beta = 3\omega\chi''/(2\varepsilon_0 c^2 n_0^2)$.
#
# **A real-field model.** A time-domain solver cannot multiply by $i$. The simplest real current with the same
# fundamental phasor is the *cubic conduction current*
#
# $$J_\mathrm{TPA}(t) = \kappa\,E(t)^3,\qquad \tilde J_\omega = \tfrac34\kappa|\tilde E|^2\tilde E
# \;\Rightarrow\; \kappa = \varepsilon_0\omega\chi'' = \tfrac23\,\beta\,(\varepsilon_0 c n_0)^2 .$$
#
# Check by power: the instantaneous dissipation is $J E = \kappa E^4 \ge 0$ (passive at every instant, not only on
# average) and $\langle\kappa E_0^4\cos^4\omega t\rangle = \tfrac38\kappa E_0^4 = \beta I^2$ with
# $I = \tfrac12 c\varepsilon_0 n_0E_0^2$. (Using $\langle\cos^2\rangle^2 = \tfrac14$ instead of
# $\langle\cos^4\rangle = \tfrac38$ would give $\kappa = \beta(\varepsilon_0cn_0)^2$, 50 % too strong; this is one of
# the mutations of Section 6.) Note that $\kappa$ does not depend on $\omega$: the model is a frequency-independent
# $\beta$, valid while the pulse bandwidth is small compared with the dispersion of $\beta$ [1].
#
# **Carriers.** Each absorbed photon pair creates one electron-hole pair, so the pair density obeys
#
# $$\frac{\mathrm dN}{\mathrm dt} = \frac{p_\mathrm{TPA}}{2\hbar\omega} - \frac{N}{\tau_c},\qquad
# p_\mathrm{TPA}=\kappa E^4,\qquad \langle p_\mathrm{TPA}\rangle = \beta I^2,$$
#
# the rate equation of [1, Eqs. 36, 48] driven here by the *instantaneous* dissipated power instead of its envelope.
# At 1550 nm the Soref-Bennett fits [2, quoted as Eqs. 18-19 of 1] give, for $N_e=N_h=N$ in cm$^{-3}$,
#
# $$\Delta n = -\left(8.8\times10^{-22}N + 8.5\times10^{-18}N^{0.8}\right),\qquad
# \Delta\alpha = (8.5+6.0)\times10^{-18}N\ \mathrm{cm^{-1}} .$$
#
# FCA is a linear conductivity $\sigma_\mathrm{fc} = \Delta\alpha\,c\varepsilon_0 n_0$ (the conductivity whose
# plane-wave power decay rate is $\Delta\alpha$), FCD a permittivity change
# $\Delta\varepsilon = (n_0+\Delta n)^2-n_0^2$. Because $\Delta n<0$ grows during the pulse, the phase
# $-k_0\Delta n z$ increases in time: the instantaneous frequency rises and the spectrum shifts to the **blue** [1].
#
# **Relative size.** For a Gaussian $I = I_0e^{-t^2/T_0^2}$ the carriers left behind are
# $N_m = \sqrt{\pi}\beta I_0^2T_0/(2\sqrt2\hbar\omega)$ [1, Eq. 51]; FCA competes with TPA when
# $\sigma_aN_m \sim \beta I_0$, i.e. $I_0 \sim 2\sqrt2\hbar\omega/(\sqrt\pi\sigma_aT_0)$ = 280 GW/cm$^2$ for
# $T_0 = 50$ fs ($\sigma_a = 1.45\times10^{-17}$ cm$^2$). That is why the 1D runs below use 50-400 GW/cm$^2$ over
# 40 µm: the TPA-FCA competition of long pulses in cm-long wires (Section 7), compressed into a domain that FIT
# resolves at 20 cells per wavelength.

# %%
c = S["constants"]
print(f"beta = {c['beta_tpa_m_w']:.3e} m/W ({c['beta_tpa_m_w'] * 1e11:.2f} cm/GW), "
      f"n2 = NFOM*lambda*beta = {c['n2_m2_w']:.3e} m^2/W, tau_c = {c['carrier_lifetime_s']:.1e} s, "
      f"hbar*w = {c['photon_energy_j']:.4e} J")
show("01_setup_schematic.png")

# %% [markdown]
# ## 2. Setup and assumptions
#
# | Quantity | Symbol | Value | Source |
# |---|---|---|---|
# | Si dispersion | $n(\lambda)$, $n_0 = n(1550\,\mathrm{nm}) = 3.478$ | Sellmeier as 3 Lorentz ADE poles | Salzberg & Villa 1957 [4] (`dispersive_lib["silicon"]`) |
# | TPA coefficient | $\beta$ | 0.5 cm/GW | Lin et al. 2007 [1], Sec. 3.2 (measured values: Bristow et al. [3]) |
# | Kerr index | $n_2$ | $0.3\,\lambda\beta = 2.3\times10^{-18}$ m²/W | nonlinear figure of merit $\approx 0.3$ [1, Sec. 2.2] (derived) |
# | Carrier lifetime | $\tau_c$ | 1 ns ("typically ~1 ns") | [1, Sec. 5]; 50 fs in one run to exercise recombination |
# | Free-carrier coefficients | $\Delta n,\Delta\alpha$ | Soref-Bennett at 1550 nm | [2] via [1, Eqs. 18-19] |
# | Pulse | $T_0$, $I_0$ | 50 fs; 50-400 GW/cm² | chosen (Section 1) |
# | Grid | $N_\lambda$ | 20 cells per $\lambda/n_0$ ($\Delta z$ = 22.3 nm), $c\Delta t/\Delta z = 0.4$; 10-40 in the convergence study | |
#
# **Host dispersion.** The silicon host carries the Sellmeier dispersion of [4] as Lorentz poles (the pump-index
# $n_0$ in $\kappa$, $\sigma_\mathrm{fc}$ and $\Delta\varepsilon$ is $n(\lambda)$, so `KerrMaterial` requires `wavelength`
# with poles). Its UV pole with $\varepsilon_\infty = 1$ limits the time step to $c\Delta t/\Delta z = 0.4$. Section 8
# explains why a dispersionless host is not an option.
#
# **Geometry.** A periodic $1\times1\times N_z$ FIT column of bulk silicon carries a plane wave $(E_x, H_y)$.
# A forward Gaussian pulse is launched with the exact discrete wavenumber and impedance of the grid (as in
# Tutorial 3.1); the column is longer than the travel, so the pulse never re-enters carrier-filled silicon. Two
# probes 40 µm apart record $E_x(t)$.
#
# **Reference.** The probe-1 trace (its analytic signal $a_1(t)$ over $0<f<2f_0$) is propagated to probe 2 by
# two coupled-amplitude models. The *envelope model* is Lin et al. [1, Eq. 47 with Eqs. 36, 48] in intensity units,
#
# $$\partial_z a = \left[-ik_0\left(n_2I + \Delta n(N)\right) - \tfrac12\left(\beta I + \Delta\alpha(N)\right)\right]a,
# \quad N(t)=\int^t\frac{\beta I^2}{2\hbar\omega}e^{-(t-t')/\tau_c}\mathrm dt' .$$
#
# The *spectral model* (the reference used for all error numbers) keeps the same physics but couples each frequency
# with its own strength, as a unidirectional propagation equation does (Kolesik & Moloney [6]):
#
# $$\partial_z\tilde a(\omega) = -iK(\omega)\,\mathcal F[\Delta\varepsilon\, a] - \frac{K(\omega)}{\varepsilon_0\omega}\,\mathcal F[\sigma a],
# \quad \Delta\varepsilon = 2n_0n_2I + (n_0+\Delta n)^2-n_0^2,\quad \sigma = \varepsilon_0cn_0(\beta I+\Delta\alpha),$$
#
# with $K = \mathrm dk_d/\mathrm d\varepsilon$ of the grid ($\approx\omega/2nc$). Polarisations (Kerr, free-carrier
# dispersion) couple $\propto\omega$, currents (TPA, FCA) $\propto\omega^0$; at $\omega_0$ both models agree, and their
# difference is the self-steepening of the Kerr term and the $\Delta\omega/\omega$ energy change of a blue-shifted
# pulse, both of order $1/(\omega_0T_0) = 1.6\,\%$ here. Both are split-step with RK4 for the nonlinear part and the
# *exact* wavenumber $k_d(\omega)$ of the 1D Yee grid with the discrete Sellmeier poles for the linear part. The
# reference therefore shares the FIT grid's linear dispersion but none of its nonlinear discretisation, and it is a
# different algorithm (z-stepping, cycle-averaged generation) from FIT (real field, time-stepping, instantaneous $E^4$
# generation).
#
# **Assumptions (and their counter-cases).** Bulk, isotropic TPA (silicon's TPA tensor is anisotropic [1]; a
# waveguide along [011] sees a different effective $\beta$). Carriers do not diffuse within 40 µm and 1 ps
# (true; diffusion acts over ns in a wire cross-section). Material dispersion of silicon is neglected in the 1D
# runs ($\beta_2$ of bulk Si changes a 50 fs pulse over mm, not 40 µm). The intensities exceed silicon's damage
# threshold for long exposures; they are a numerical device to make FCA visible in 40 µm, and Section 7 returns to
# realistic powers.

# %%
show("02_grid_and_mode_mesh.png")

# %% [markdown]
# ## 3. Discretisation and the exact energy balance
#
# On the leapfrog grid $E^n$ lives at integer and $H^{n+1/2}$ at half-integer times. Ampère's law on an edge, with
# the TPA current centred at $t^{n+1/2}$ by the trapezoidal rule, reads
#
# $$\varepsilon_0\varepsilon\,(E^{n+1}-E^n) + \frac{\Delta t\,\kappa}{2}\left(E^{n+1\,3}+E^{n\,3}\right)
#  + \frac{\Delta t\,\sigma_\mathrm{fc}}{2}\left(E^{n+1}+E^n\right) = \Delta t\,(\nabla\times H)^{n+1/2},$$
#
# a monotone cubic in $E^{n+1}$, solved by the existing per-edge Newton iteration of the Kerr update (the Kerr and
# free-carrier permittivity terms enter in D-form). Multiplying by $(E^{n+1}+E^n)/2$ and summing over the grid
# with the discrete curl identity gives
#
# $$W_{n+1} - W_n = -\Delta t\sum_e \left[\frac{\kappa}{4}(E^{n+1\,3}+E^{n\,3})(E^{n+1}+E^n)
#   + \frac{\sigma_\mathrm{fc}}{4}(E^{n+1}+E^n)^2\right]\Delta V_e,\quad
#   W_n = \tfrac12\varepsilon E^n\!\cdot\!E^n + \tfrac12\mu H^{n-1/2}\!\cdot\!H^{n+1/2}.$$
#
# Both brackets are non-negative, since $(a^3+b^3)(a+b) = (a+b)^2(a^2-ab+b^2)$: the step is **passive for any
# $\Delta t$**, and being implicit it adds no stability limit. Wakis records exactly these sums
# (`solver.get_nonlinear_absorbed_energy()`), and the carrier rate equation is driven by the same discrete TPA
# work divided by $2\hbar\omega$, so the photon-pair count is exact as well. The bookkeeping is done at the start of
# the following step, on the fields *after* the boundary update, so periodic copies and MPI ghost layers are counted
# with the values the field update actually used.

# %%
e = A["energy_fca"]["energy"]
print(f"energy run (TPA + FCA, Delta n = 0): W0 = {e['initial_J']:.6e} J, W_N = {e['final_J']:.6e} J, "
      f"W_TPA = {e['tpa_J']:.6e} J, W_FCA = {e['fca_J']:.6e} J")
print(f"imbalance (W0 - W_N - W_TPA - W_FCA) / W0 = {e['imbalance_rel']:.2e}")

# %% [markdown]
# The balance closes to round-off ($3\times10^{-16}$) while 43 % of the pulse energy is absorbed (31 % by TPA, 12 % by
# free carriers). (This run uses a constant
# $n_\mathrm{Si}$: the leapfrog energy written above has no Lorentz-pole terms.) (With $\Delta n\neq0$ it
# does not, and should not: a time-varying permittivity does parametric work on the field. The unit test
# `test_exact_discrete_energy_balance_tpa_fca` uses that as its failing partner.)
#
# ## 4. Pure TPA: the inverse-intensity law
#
# Without carriers and Kerr, each time slice of the pulse obeys $\mathrm dI/\mathrm dz = -\beta I^2$, so
# $1/I_2 = 1/I_1 + \beta\Delta L$ at every instant, and the peak transmission satisfies $I_1/I_2 = 1+\beta\Delta L I_1$:
# a straight line whose slope *measures* $\beta$, the classic nonlinear-transmission experiment.

# %%
show("03_tpa_inverse_intensity_law.png")
print(f"beta from the slope of I1/I2 vs I1: {FN['beta_fit_from_peaks_m_w'] * 1e11:.4f} cm/GW (input 0.5000)")
for I in c["i_sweep_w_m2"]:
    a = A[f"tpa_I{I:.1e}"]
    print(f"I0 = {I / 1e13:5.0f} GW/cm^2: T_fluence FIT = {a['fluence_T_fit']:.5f}, closed form = "
          f"{a['fluence_T_closed']:.5f}, rel. diff = {a['fluence_T_fit'] / a['fluence_T_closed'] - 1:+.2e}")

# %% [markdown]
# ## 5. Free carriers: pulse shape, carrier density and blue shift
#
# Adding Kerr and carriers ($\tau_c = 1$ ns) changes the pulse in the way [1] describes: the leading edge sees only
# TPA, the trailing edge also sees the carriers created by the leading edge, so the pulse is eaten from behind and
# its peak moves earlier. The carrier density at probe 2 rises as the running integral of $\beta I^2/(2\hbar\omega)$
# and stays (1 ns ≫ 1 ps); with $\tau_c$ = 50 fs it decays behind the pulse.

# %%
show("04_free_carrier_pulse_and_density.png")
for nm in ("fc_I2.0e+15", "fc_tau50fs"):
    a = A[nm]
    print(f"{nm}: N(probe 2) FIT = {a['N2_fit_end_m3'] * 1e-6:.4e} cm^-3, rate equation = "
          f"{a['N2_ref_end_m3'] * 1e-6:.4e} cm^-3 (rel {a['N2_rel_err_end']:+.2e}); "
          f"fluence T FIT {a['fluence_T_fit']:.4f} vs reference {a['fluence_T_ref']:.4f}; "
          f"envelope L2 error {a['envelope_rel_l2']:.2e}")

# %%
print("probe-2 envelope error of FIT against the spectral reference and against the envelope model of [1]:")
for nm in ("tpa_I2.0e+15", "kerr_only", "tpa_kerr", "fc_I2.0e+15", "fc_tau50fs"):
    a = A[nm]
    print(f"{nm:12s}: spectral {a['envelope_rel_l2']:.2e}   envelope model {a['envelope_model_rel_l2']:.2e}")

# %%
show("05_spectra_blue_shift.png")
for nm in ("kerr_only", "tpa_kerr", "fc_I2.0e+15", "mut_dn_sign"):
    a = A[nm]
    print(f"{nm:12s}: spectral centroid shift FIT {a['centroid_shift_fit_hz'] / 1e12:+.3f} THz, "
          f"reference {a['centroid_shift_ref_hz'] / 1e12:+.3f} THz")

# %% [markdown]
# Kerr self-phase modulation alone broadens the spectrum almost symmetrically (its small centroid shift is
# self-steepening, which only the spectral reference reproduces). Free-carrier
# dispersion adds a phase that grows monotonically through the pulse, so the whole spectrum moves to the blue;
# flipping the sign of $\Delta n$ moves it to the red, which no reference with the Soref-Bennett sign reproduces.
#
# ## 6. Convergence and mutations
#
# Two different questions. (a) Against the *continuum* closed form $1/I_2 = 1/I_1+\beta\Delta L$, the TPA-only
# fluence transmission converges at second order (left panel), as expected of leapfrog plus trapezoidal currents;
# at 20 cells per wavelength the error is 0.2 %, almost all of it the grid's linear dispersion acting on the
# 50 fs pulse. (b) Against the spectral reference, which shares that linear dispersion, the error is flat in the
# grid (right panel): about $10^{-4}$ for TPA only (the launch and analytic-signal floor) and 0.5-0.6 % with Kerr
# and carriers. The nonlinear update error is below both floors. The 0.5 % floor with carriers does not depend on
# the grid, appears only when $\Delta n \neq 0$ (the TPA + FCA run with $\Delta n = 0$ agrees to $10^{-4}$), and
# grows with intensity like $\Delta n$: it is a model-level difference of order $|\Delta n|/n_0$ between Maxwell's
# equations and the first-order unidirectional reference (for instance the local impedance change of the
# carrier-filled silicon, which the reference ignores). It is listed as an open question.

# %%
show("06_convergence.png")
print(f"order vs the continuum closed form: {FN['convergence']['order_vs_closed_form']:.2f}")
for c_ in S["constants"]["cpw_conv"]:
    nt = "tpa_I2.0e+15" if c_ == 20 else f"tpa_cpw{c_}"
    nf = "fc_I2.0e+15" if c_ == 20 else f"fc_cpw{c_}"
    print(f"cpw {c_:3d}: TPA {A[nt]['intensity_rel_l2']:.3e}, TPA+Kerr+carriers {A[nf]['intensity_rel_l2']:.3e}")

# %% [markdown]
# **A test that passes is only evidence if it could have failed.** Each mutation below changes one ingredient of
# the FIT material and is compared with the *physical* reference. Each one moves the error far above the
# discretisation error of the physical run.

# %%
show("07_mutations.png")
for nm in ("fc_I2.0e+15", "mut_beta0", "mut_tau0", "mut_hw_x0.5", "mut_dn_sign"):
    print(f"{nm:12s}: envelope L2 error {A[nm]['envelope_rel_l2']:.3e}, fluence rel err {A[nm]['rel_err_fluence']:+.3e}")

# %% [markdown]
# ## 7. Device scale: TE0 mode and the CW power ceiling
#
# In a wire, the plane-wave $\beta I^2$ becomes $(\beta/A_\mathrm{TPA})P^2$. The FIT mode solver gives the TE0
# mode of a $450\times220$ nm silicon strip in SiO$_2$ (normalised to 1 W), from which
# $A_\mathrm{TPA} = 1/\int_\mathrm{Si} I_\mathrm{loc}^2\,\mathrm dA$ with $I_\mathrm{loc} = \tfrac12c\varepsilon_0n_0|E_t|^2$.
# The CW output of a 1 cm wire then follows from the coupled-amplitude model with core-averaged carriers
# $N = \tau_c\beta P^2/(2\hbar\omega A_\mathrm{TPA}^2)$ [1, Sec. 3]. This step is the coupled-amplitude model only;
# FIT validated its material terms in Sections 3-6.

# %%
D = S["device"]
for m in D["modes"]:
    print(f"mesh {m['h_m'] * 1e9:.0f} nm: n_eff = {m['neff']:.4f}, A_TPA = {m['a_tpa_m2'] * 1e12:.4f} um^2, "
          f"TE fraction {m['te_fraction']:.3f}")
p_in, p_t, p_f = (np.array(D[k]) for k in ("p_in_w", "p_out_tpa_w", "p_out_tpa_fca_w"))
print(f"max |P_out/closed form - 1| (TPA only) = {D['max_rel_err_tpa_vs_closed']:.1e}")
print(f"P_out at P_in = 1 W: TPA only {np.interp(1.0, p_in, p_t):.3f} W, TPA + FCA {np.interp(1.0, p_in, p_f):.3f} W; "
      f"maximum output with carriers {p_f.max():.3f} W")
show("08_device_cw_transmission.png")

# %% [markdown]
# With TPA alone the output keeps growing (towards $A_\mathrm{TPA}/(\beta L)$ = 2.1 W); with 1 ns carriers it clamps at
# 0.134 W: the loss rate grows as $P^4$ through $N\propto P^2$, so past ~0.5 W more input only makes more carriers. This is why silicon CW nonlinear devices
# use reverse-biased p-i-n junctions to sweep carriers out (shorter $\tau_c$), and why the same physics is
# negligible for fs pulses at low repetition rate [1].

# %% [markdown]
# ## 8. Limits & failure modes
#
# * **Third harmonic of the loss current.** $\kappa E^3$ also has a $3\omega$ part, $\tfrac14\kappa E_0^3\cos3\omega t$,
#   that real degenerate TPA does not have. It is phase mismatched and weak (it radiates like the Kerr third harmonic
#   of Tutorial 3.1), and it is removed from all comparisons by the $0<f<2f_0$ band; broadband or harmonic studies must
#   keep it in mind. The envelope alternative (a running cycle average of $E^2$) avoids it but needs a period-long
#   memory, lags by half a period and is ill-defined for few-cycle pulses (decision in the report).
# * **Isotropic, frequency-independent β.** No TPA anisotropy of the cubic lattice, no cross-polarisation terms, no
#   dispersion of β or of the Soref-Bennett fits; broadband pulses near the half-gap need a dispersive model.
# * **Carriers per edge, no diffusion or drift.** Fine for plane waves and fs pulses; in wires the effective lifetime
#   is set by diffusion to surfaces and by junction sweep-out [1], which must be put into $\tau_c$ by hand.
# * **Generation from the instantaneous $E^4$.** Its $2\omega,4\omega$ ripple averages out only when
#   $\tau_c \gg 1/\omega$ (true for any physical lifetime; the 50 fs run is 10 optical cycles).
# * **Free-carrier permittivity is lagged by one step** (first order in the slow variable $N$) and does parametric
#   work on the field; the energy balance closes only for $\Delta n = 0$.
# * **Supported configurations.** `coupling="edge"`, `method="newton"`; no χ⁽²⁾ materials, no octant coupling, no
#   fused GPU step. CPML clips TPA and carriers inside the layer like the Kerr term.
# * **Device section.** $A_\mathrm{TPA}$ uses the transverse field only (the FIT mode solver output) and a staircase
#   core; the longitudinal $E_z$ of a high-contrast wire is neglected, linear propagation loss is set to zero, and the
#   CW curve is the coupled-amplitude model, not a 3D FIT run (open question).
# * **Intensities.** The 1D runs use 50-400 GW/cm² to compress cm-scale physics into 40 µm; they are not a statement
#   about silicon's damage threshold.
# * **A dispersionless host is a trap.** With a constant $n_\mathrm{Si}$ the third harmonic of the Kerr and TPA
#   currents is phase matched and grows as the grid resolves it, so the first version of this tutorial did *not*
#   converge (the fluence error grew from 0.1 % at 10 to 2.4 % at 56 cells per wavelength). Real silicon has
#   $n(517\,\mathrm{nm}) \approx 4.1$ (and absorbs there); the Sellmeier poles restore the mismatch. The two
#   `fc_nodisp` runs keep the symptom on record. Silicon's linear absorption at $3\omega$ is still not modelled.
# * **Envelope models drop $O(1/\omega_0T_0)$ terms.** For 50 fs pulses the envelope model of [1] differs from FIT by
#   about 1-2 % (self-steepening, free-carrier frequency shift); the spectral reference removes most of it.

# %% [markdown]
# ## 9. Reproduce
#
# ```bash
# # FIT runs + reference + mode solve (Cloud Batch, ~10 min on 16 cores)
# bin/batch-run tut312-main <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/data \
#     --machine n2-standard-16 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca && python run_batch.py'
# python make_figures.py      # figures and data/figure_numbers.json from data/
# pytest tests/test_164_tpa_free_carriers.py tests/test_tut_03_12_si_tpa_fca.py
# ```
#
# ## 10. References
#
# 1. Q. Lin, O. J. Painter, G. P. Agrawal, "Nonlinear optical phenomena in silicon waveguides: modeling and
#    applications," *Opt. Express* **15**, 16604-16644 (2007), doi:10.1364/OE.15.016604 (open access).
# 2. R. A. Soref, B. R. Bennett, "Electrooptical effects in silicon," *IEEE J. Quantum Electron.* **23**, 123-129 (1987),
#    doi:10.1109/JQE.1987.1073206.
# 3. A. D. Bristow, N. Rotenberg, H. M. van Driel, "Two-photon absorption and Kerr coefficients of silicon for
#    850-2200 nm," *Appl. Phys. Lett.* **90**, 191104 (2007), doi:10.1063/1.2737359.
# 4. C. D. Salzberg, J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass,"
#    *J. Opt. Soc. Am.* **47**, 244-246 (1957), doi:10.1364/JOSA.47.000244 (Sellmeier fitted over 1.36-11 µm; its
#    value at 517 nm is an extrapolation).
# 5. N. Suzuki, "FDTD analysis of two-photon absorption and free-carrier absorption in Si high-index-contrast
#    waveguides," *J. Lightwave Technol.* **25**, 2495-2501 (2007), doi:10.1109/JLT.2007.903298 (prior FDTD treatment).
# 6. M. Kolesik, J. V. Moloney, "Nonlinear optical pulse propagation simulation: From Maxwell's to unidirectional
#    equations," *Phys. Rev. E* **70**, 036604 (2004), doi:10.1103/PhysRevE.70.036604.
# 7. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.* **55**,
#    1205-1209 (1965), doi:10.1364/JOSA.55.001205 (SiO$_2$ cladding of Section 7).
