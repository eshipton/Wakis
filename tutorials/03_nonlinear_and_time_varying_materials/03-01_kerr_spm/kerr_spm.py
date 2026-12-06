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
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/kerr_spm.ipynb)
#
# # Tutorial 3.1 · Kerr self-phase modulation
#
# **Abstract.** In a Kerr medium the refractive index grows with the light intensity, $n = n_0 + n_2 I$. A
# pulse therefore writes its own intensity profile into its phase, $\phi_{NL}(t) = k_0 n_2 I(t) L$, and the
# time-dependent phase becomes new frequencies: **self-phase modulation (SPM)**, first measured in silica
# fibres by Stolen & Lin (1978) [3]. This tutorial derives $n_2$ from the cubic polarization
# $P_{NL} = \varepsilon_0\chi^{(3)}E^3$ (including the $3/4$ that a real field brings), propagates a
# $200\;\mathrm{fs}$ pulse at $1550\;\mathrm{nm}$ through $0.9\;\mathrm{mm}$ of a dispersive Kerr glass with the
# full-field FIT solver (`wakis.nonlinear.KerrMaterial`), and checks the result against three references:
# the textbook dispersionless SPM solution, an envelope equation with the grid's exact dispersion, and the
# coupled-mode third harmonic. The measured nonlinear phase follows $k_0 n_2 I L$ within a computed error
# budget, the spectra show $M \approx \phi_{max}/\pi + 1/2$ peaks (Agrawal [1]), and the two things the
# envelope picture leaves out—a phase-mismatched **third harmonic** and the small **cascaded** reduction of
# the nonlinear phase it causes—are measured rather than assumed.
#
# **Prerequisites:** [Chapter 1](../../01_fields_on_a_grid/README.md) (the FIT leapfrog, plane waves in 1D, the
# numerical dispersion of the Yee grid) and [Tutorial 2.1](../../02_materials/02-01_dispersion_physics/dispersion_physics.ipynb)
# (Lorentz poles and their auxiliary differential equation). Nothing else from Chapter 3 is needed; this is
# the chapter's first tutorial.
#
# ## Learning goals
#
# 1. **Derive** the intensity-dependent index from $P_{NL} = \varepsilon_0\chi^{(3)}E^3$: the $3/4$ of
#    $\cos^3$, $\Delta n = 3\chi^{(3)}|E|^2/(8n_0)$, $I = \tfrac12 c\varepsilon_0 n_0|E|^2$ and
#    $n_2 = 3\chi^{(3)}/(4c\varepsilon_0 n_0^2)$ (`chi3_to_n2`, `n2_to_chi3`, `optical_intensity`).
# 2. **Explain** SPM: the chirp $\delta\omega = -\partial_t\phi_{NL}$, why the spectrum has
#    $M \approx \phi_{max}/\pi + 1/2$ peaks, and why the power spectrum alone cannot tell the sign of $n_2$.
# 3. **Choose** a regime of pure SPM: not only $L \ll L_D$ but $\phi_{max}L/L_D \ll 1$, and a host whose
#    dispersion keeps the third harmonic phase-mismatched.
# 4. **Run** a pulse through a Kerr host with `KerrMaterial`, launch an exact forward wave, and measure the
#    nonlinear phase and the spectrum from a probe trace.
# 5. **Measure** what the full-field update contains beyond the envelope picture: the bound third harmonic
#    and the cascaded correction $-r_b$ to the nonlinear phase, and self-steepening.
# 6. **Verify** with tests that can fail: phase vs intensity, peak counts and positions, second-order
#    convergence, and mutations (drop the $3/4$, flip the sign of $\chi^{(3)}$).
#
# ## Contents
#
# 1. [The intensity-dependent refractive index](#1.-The-intensity-dependent-refractive-index)
# 2. [Self-phase modulation in the envelope picture](#2.-Self-phase-modulation-in-the-envelope-picture)
# 3. [Choosing a regime of pure SPM](#3.-Choosing-a-regime-of-pure-SPM)
# 4. [The FIT setup and a live run](#4.-The-FIT-setup-and-a-live-run)
# 5. [Results: nonlinear phase and spectra](#5.-Results:-nonlinear-phase-and-spectra)
# 6. [What the full field adds: third harmonic, cascading and self-steepening](#6.-What-the-full-field-adds:-third-harmonic,-cascading-and-self-steepening)
# 7. [Convergence](#7.-Convergence)
# 8. [The dispersive case](#8.-The-dispersive-case)
# 9. [Limits & failure modes](#9.-Limits-&-failure-modes)
# 10. [Reproduce](#10.-Reproduce)
# 11. [References](#11.-References)

# %%
import json
from pathlib import Path
import sys
import time
import urllib.request
import warnings

warnings.filterwarnings("ignore", message="IProgress not found")
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    import subprocess

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "wakis @ git+https://github.com/eshipton/Wakis.git@main"],
        check=True,
    )

import matplotlib

if not hasattr(sys, "ps1") and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from IPython.display import Image, Markdown, display
except ImportError:  # plain python

    def display(*_a, **_k):
        """No-op outside a notebook."""

    def Image(*_a, **_k):
        """Placeholder outside a notebook."""

    def Markdown(*_a, **_k):
        """Placeholder outside a notebook."""


HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
RAW = "https://raw.githubusercontent.com/eshipton/Wakis/main/tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/"
for rel in ("spm_sim.py", "make_figures.py", "data/summary.json"):
    if not (HERE / rel).exists():  # Colab: fetch the tutorial's helper module and the Batch summary
        (HERE / rel).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RAW + rel, HERE / rel)
sys.path.insert(0, str(HERE))
import spm_sim as sim  # noqa: E402

from wakis.nonlinear import chi3_to_n2, field_from_intensity, n2_to_chi3, optical_intensity  # noqa: E402

FIG_DIR = HERE / "figures"
S = json.loads((HERE / "data" / "summary.json").read_text())


def show_fig(fig):
    """Display a matplotlib figure as PNG under any backend (Agg on Batch, inline in Jupyter/Colab)."""
    import io

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))


def show(name, width=900):
    p = FIG_DIR / name
    if p.exists():
        display(Image(filename=str(p), width=width))
    else:
        print(f"(figure {name} not present; run make_figures.py)")


# %% [markdown]
# ## 1. The intensity-dependent refractive index
#
# ### 1.1 From $\chi^{(3)}$ to $n_2$: where the $3/4$ comes from
#
# In an isotropic, centrosymmetric medium the lowest nonlinearity is cubic. For an instantaneous electronic
# response and a linearly polarized field (Boyd [2], Ch. 4),
#
# $$
# D = \varepsilon_0\varepsilon_{lin}E + \varepsilon_0\chi^{(3)}E^3 .
# $$
#
# This is exactly what `KerrMaterial` puts on every primary edge of the FIT grid: the real field, cubed, at
# every time step. Now insert a monochromatic wave, $E = |E_0|\cos(\omega t+\varphi)$, and use
#
# $$
# \cos^3\theta = \tfrac34\cos\theta + \tfrac14\cos3\theta .
# $$
#
# The part of $P_{NL}$ that oscillates at $\omega$ is $\tfrac34\varepsilon_0\chi^{(3)}|E_0|^2E$: the wave sees
# a permittivity $\varepsilon_{lin} + \tfrac34\chi^{(3)}|E_0|^2$. The rest, $\tfrac14\chi^{(3)}|E_0|^3\cos 3\theta$,
# drives the third harmonic (Section 6). With $n = \sqrt{\varepsilon}$ and $\Delta\varepsilon \ll n_0^2$,
#
# $$
# \Delta n = \frac{\Delta\varepsilon}{2n_0} = \frac{3\chi^{(3)}}{8n_0}|E_0|^2 .
# $$
#
# The cycle-averaged intensity (Poynting flux) of the wave is $I = \tfrac12 c\varepsilon_0 n_0|E_0|^2$, so
# $\Delta n = n_2 I$ with
#
# $$
# \boxed{\,n_2 = \frac{3\chi^{(3)}}{4c\varepsilon_0 n_0^2}\,}
# \qquad\Longleftrightarrow\qquad
# \chi^{(3)} = \frac43 c\varepsilon_0 n_0^2 n_2 .
# $$
#
# Here $n_0 = n(\omega_0)$ is the *linear phase index at the pump*, poles included. This is the convention of
# `wakis.nonlinear` (`chi3_to_n2`, `n2_to_chi3`, `optical_intensity`) and of Agrawal [1] and Boyd [2]. Two
# common slips, both checked by the tests: writing the field as a complex phasor and cubing it
# ($|E|^2E$ without the $3/4$, a $4/3$ overestimate of $n_2$), and using $\varepsilon_\infty$ instead of
# $n(\omega_0)^2$ in a dispersive host.

# %%
h = S["host"]
c = S["constants"]
n0 = h["n0"]
chi3 = c["chi3_m2_v2"]
n2 = chi3_to_n2(chi3, n0=n0)
print(f"host index at 1550 nm   n0 = {n0:.5f}")
print(f"chi3 = {chi3:.2e} m^2/V^2  ->  n2 = {n2:.4e} m^2/W   (back: {n2_to_chi3(n2, n0=n0):.3e} m^2/V^2)")
print(f"without the 3/4 the same chi3 would give n2 = {chi3_to_n2(chi3, n0=n0, factor=1.0):.4e} m^2/W (x4/3)")
E0 = 2.0e8
I0 = optical_intensity(E0, n0=n0)
print(f"E0 = {E0:.1e} V/m  ->  I = {I0:.3e} W/m^2 = {I0 * 1e-13:.2f} GW/cm^2, dn = n2 I = {n2 * I0:.3e}")
print(f"field back from intensity: {field_from_intensity(I0, n0=n0):.4e} V/m")

# %% [markdown]
# For scale: fused silica has $n_2 \approx 2.6\times10^{-20}\;\mathrm{m^2/W}$ (Agrawal [1]); the toy glass
# here has a $\sim 10^3$ times larger $n_2$. Only $\phi_{NL} = k_0n_2IL$ enters SPM, so a large $n_2 I$
# lets a sub-millimetre box show what a fibre shows over metres. The price is that $\Delta n = n_2 I$
# reaches a few $10^{-3}$, and effects of relative size $\Delta n/\Delta n_{disp}$ (the cascaded third
# harmonic of Section 6) are $\sim10^6$ times stronger than in a fibre. They stay at the per-cent level
# and we measure them.

# %% [markdown]
# ## 2. Self-phase modulation in the envelope picture
#
# Write the pulse as a slowly varying envelope on a carrier, in Wakis's $e^{+i\omega t}$ convention:
# $E_x(z,t) = \mathrm{Re}\{A(z,t)\,e^{i(\omega_0t - k_0n_0z)}\}$ with $|A(0,t)| = A_0e^{-t^2/2T_0^2}$
# (Agrawal's $T_0$; FWHM $=1.665\,T_0$). If dispersion is negligible, each slice of the pulse just picks up
# the extra phase of its own index, $-k_0\,\Delta n\,L$:
#
# $$
# A(L,t) = A(0,t)\,e^{-i\phi_{NL}(t)},\qquad \phi_{NL}(t) = k_0 n_2 I(t)L = \phi_{max}\frac{|A(0,t)|^2}{A_0^2},
# \qquad \phi_{max} = k_0n_2I_0L .
# $$
#
# (Agrawal [1] writes $e^{+i\phi_{NL}}$ in the $e^{-i\omega t}$ convention; it is the same physics.) The
# intensity profile is unchanged, but the phase of the analytic signal is $\omega_0t - \phi_{NL}(t)$, so the
# instantaneous frequency is
#
# $$
# \omega(t) = \omega_0 + \delta\omega(t),\qquad \delta\omega(t) = -\frac{\partial\phi_{NL}}{\partial t}.
# $$
#
# For $n_2>0$ the leading edge ($\partial_t I>0$) is red-shifted and the trailing edge blue-shifted. For a
# Gaussian, $|\partial_t e^{-t^2/T_0^2}|$ peaks at $t = \pm T_0/\sqrt2$ with value $\sqrt{2/e}/T_0$, so the
# maximum chirp is $\delta\omega_{max} = 0.86\,\phi_{max}/T_0$.
#
# **Why peaks?** Every frequency $\delta\omega$ inside $\pm\delta\omega_{max}$ is produced at *two* instants,
# one on each side of the inflection point of the same edge. The two contributions have the same frequency
# and different phases, and they interfere. Going from the centre of the band to its edge, their phase
# difference sweeps from about $\phi_{max}$ to zero; each time it passes a multiple of $2\pi$ the spectrum
# has a maximum. This gives Agrawal's estimate ([1], Sec. 4.1)
#
# $$
# \phi_{max} \approx \left(M - \tfrac12\right)\pi ,
# $$
#
# with $M$ the number of peaks, the outermost the strongest. Below we compute the exact spectrum of
# $A\,e^{-i\phi_{NL}}$ and count peaks (the tests do the same).

# %%
t0 = c["t0_main_s"]
dt_a = 2e-15
t_a = (np.arange(8192) - 4096) * dt_a
a_in = np.exp(-0.5 * (t_a / t0) ** 2) * np.exp(1j * sim.OMEGA0_RAD_S * t_a)
fig, axs = plt.subplots(1, 5, figsize=(13.5, 2.8), sharey=True)
print(" phi_max     peaks  Agrawal M  outer peak / (0.86 phi/T0)")
for ax, p in zip(axs, c["phi_sweep_pi"]):
    phi = p * np.pi
    f, P = sim.envelope_spectrum(sim.analytic_spm_signal(a_in, phi), dt_a, n_pad=2**17)
    half = sim.spm_half_band_hz(phi, t0)
    pk, hh = sim.spectral_peaks(f, P, sim.F0_HZ, half)
    m = np.abs(f - sim.F0_HZ) < half
    ax.plot((f[m] - sim.F0_HZ) * 1e-12, P[m] / P[m].max(), "k")
    ax.plot((pk - sim.F0_HZ) * 1e-12, hh, "v", color="#D55E00")
    ax.set_title(f"$\\phi_{{max}}$ = {p}π", fontsize=9)
    ax.set_xlabel("f − f₀ [THz]")
    outer = np.max(np.abs(pk - sim.F0_HZ)) / (0.86 * phi / (2 * np.pi * t0))
    print(f" {p:3.1f} pi     {len(pk):2d}       {sim.agrawal_peak_count(phi):2d}        {outer:.3f}")
axs[0].set_ylabel("PSD [norm.]")
fig.tight_layout()
show_fig(fig)

# %% [markdown]
# The count matches $M = \lfloor\phi_{max}/\pi + \tfrac12\rceil$ at all five phases. The outermost peaks lie
# inside the maximum chirp and approach it as $\phi_{max}$ grows (0.48 of $0.86\,\phi_{max}/T_0$ at $1.5\pi$,
# 0.76 at $4.5\pi$); the spectrum itself extends a little beyond them. Note also what the power spectrum *cannot* tell: replacing
# $\phi_{NL}\to-\phi_{NL}$ (a self-defocusing medium, $n_2<0$) mirrors the chirp in time but leaves
# $|\tilde A(\omega)|^2$ of a symmetric pulse unchanged. The sign of $n_2$ is in the phase and the chirp,
# so that is what the tests check.

# %% [markdown]
# ## 3. Choosing a regime of pure SPM
#
# Three length scales and one more ratio decide what we see:
#
# | scale | definition | meaning |
# |---|---|---|
# | nonlinear length | $L_{NL} = 1/(k_0 n_2 I_0)$, so $\phi_{max} = L/L_{NL}$ | distance for 1 rad of nonlinear phase |
# | dispersion length | $L_D = T_0^2/|\beta_2|$, $\beta_2 = d^2k/d\omega^2$ | distance over which GVD broadens an unchirped Gaussian by $\sqrt2$ |
# | coherence length of THG | $L_c = \pi/|3k(\omega_0) - k(3\omega_0)|$ | distance after which the third harmonic dephases |
#
# **$L\ll L_D$ is not enough.** SPM widens the spectrum by $\sim\phi_{max}$, and GVD acts on the *new*
# bandwidth. The chirp grows linearly along $z$, so after $L$ the extra group-delay spread across the pulse
# is $\sim\beta_2\,(\phi_{max}/T_0)\,L/2$; compared with $T_0$ this is $\phi_{max}L/(2L_D)$. Pure SPM needs
#
# $$
# \phi_{max}\,\frac{L}{L_D} \ll 1 ,
# $$
#
# which is $L \ll \sqrt{L_DL_{NL}}$. With normal dispersion the effect lowers the peak intensity and the
# measured phase (Section 5 shows it at the per-cent level, with the envelope model as the reference).
#
# **The host.** A medium without dispersion would be the "purest" SPM medium, but then $n(3\omega_0) =
# n(\omega_0)$: the third harmonic is phase-matched, grows without bound, and the instantaneous cubic wave
# equation steepens into a carrier shock. A real glass avoids this through its ultraviolet resonances. We
# use one lossless Lorentz pole (Tutorial 2.1),
#
# $$
# \varepsilon(\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon\,\omega_r^2}{\omega_r^2-\omega^2},
# \qquad \varepsilon_\infty = 1.5,\ \Delta\varepsilon = 0.6,\ \lambda_r = 300\;\mathrm{nm},
# $$
#
# a silica-like toy glass: normal dispersion at $1550\;\mathrm{nm}$, a coherence length of a few
# micrometres for the third harmonic, and a dispersion length of tens of centimetres for $T_0 = 200\;\mathrm{fs}$.

# %%
hp = sim.host_continuous_parameters(c["t0_main_s"])
run_top = S["runs"]["spm_phi4.5pi_cpw40"]
L = run_top["distance_m"]
phi_top = S["pairs"]["spm_phi4.5pi_cpw40"]["phi_theory_rad"]
Lc = np.pi / abs(3 * 2 * np.pi * sim.F0_HZ * hp["n0"] / sim.C0 - 2 * np.pi * 3 * sim.F0_HZ * hp["n_3w0"] / sim.C0)
rows = [
    ("n0, n_g at 1550 nm", f"{hp['n0']:.4f}, {hp['n_g']:.4f}"),
    ("n(3 w0) - n(w0)", f"{hp['delta_n_disp']:.4f}"),
    ("beta2", f"{hp['beta2_s2_m'] * 1e27:.1f} fs^2/mm"),
    ("L_D (T0 = 200 fs)", f"{hp['dispersion_length_m'] * 1e3:.0f} mm"),
    ("L", f"{L * 1e3:.4f} mm"),
    ("L_NL at phi_max = 4.5 pi", f"{L / phi_top * 1e6:.1f} um"),
    ("phi_max L / L_D at 4.5 pi", f"{phi_top * L / hp['dispersion_length_m']:.3f}"),
    ("THG coherence length L_c", f"{Lc * 1e6:.2f} um"),
    ("1D shock factor 2 - n_g/n0", f"{hp['shock_factor']:.4f}"),
]
for a_, b_ in rows:
    print(f"{a_:30s} {b_}")

# %% [markdown]
# ## 4. The FIT setup and a live run
#
# ### 4.1 Geometry, launch and probe
#
# The problem is a plane wave, so the grid is $1\times1\times N_z$ cells with periodic $x, y$ boundaries and
# only $E_x$, $H_y$ non-zero. Along $z$ the box is also periodic, ten pulse lengths long ($10\,v_gT_0$),
# and filled with the Kerr host: instead of an input face, a source and absorbing layers, we *launch* a
# forward pulse as an initial condition and let it run around the ring. This removes source transients and
# interface reflections, and the box only has to hold the pulse, not the propagation length.
#
# The launch must be a pure forward wave in the discrete medium. For the carrier we use the exact 1D Yee
# dispersion relation of the host with its time-discrete Lorentz ADE (Tutorial 2.1),
#
# $$
# \sin\frac{k_d\Delta z}{2} = \sqrt{\varepsilon_d(\omega)}\,\frac{\Delta z}{c\Delta t}\sin\frac{\omega\Delta t}{2},
# \qquad Z_d = \mu_0\frac{\sin(\omega\Delta t/2)/\Delta t}{\sin(k_d\Delta z/2)/\Delta z},
# $$
#
# and set $E_x^0$ at $t=0$, $H_y^{-1/2}$ at $t=-\Delta t/2$ (positions $z+\Delta z/2$) and the pole state
# $p^0, p^{-1}$ from $\chi_d(\omega_0)E$ (`spm_sim.launch_forward_pulse`). The probe records $E_x(t)$ over
# one box period around the arrival after distance $L$. A linear run ($E_0 = 1\;\mathrm{V/m}$) on the same
# grid is the reference: its probe trace already contains all linear propagation, including the grid's
# numerical dispersion, so dividing by it isolates the nonlinear part.

# %%
show("01_setup_schematic.png", 960)
show("02_grid_and_discrete_dispersion.png", 960)
display(Markdown((FIG_DIR / "00_setup_table.md").read_text()) if (FIG_DIR / "00_setup_table.md").exists() else "")

# %% [markdown]
# ### 4.2 Measuring the nonlinear phase and the spectrum
#
# From a real probe trace $E_x(t)$ we form the analytic signal of the fundamental band ($0<f<2f_0$),
# $a(t)\approx A(t)e^{i\omega_0t}$. The nonlinear phase is $\phi(t) = \arg[a_{lin}(t)/a_{nl}(t)]$, unwrapped
# from the leading edge where it vanishes; we report its maximum over the pulse (self-steepening moves the
# intensity peak, Section 6, and the peak carries its phase with it). Spectra are $|\tilde a(f)|^2$ with
# zero padding; peaks are local maxima with a prominence above $2\,\%$ of the band maximum.
#
# ### 4.3 A live run (a few seconds)
#
# The production runs (40 cells per wavelength, $T_0 = 200\;\mathrm{fs}$, $L = 0.9\;\mathrm{mm}$, $10^9$
# cell-steps each, 23–31 min with eight runs packed on one Batch VM) ran on Cloud Batch. Here is a small version that runs in about a minute in Colab: 20 cells per
# wavelength, $T_0 = 100\;\mathrm{fs}$, $L = 0.3\;\mathrm{mm}$, $\phi_{max} = 2.5\pi$.

# %%
cfg_lin = sim.RunConfig(0.0, length_m=0.3e-3, t0_s=100e-15, cells_per_wavelength=20, name="live_lin")
cfg_nl = sim.RunConfig(2.5 * np.pi, length_m=0.3e-3, t0_s=100e-15, cells_per_wavelength=20, name="live_nl")
d = sim.derived(cfg_nl)
print(f"Nz = {d['nz']} cells, {d['n_steps']} steps, dz = {d['dz_m'] * 1e9:.1f} nm, dt = {d['dt_s'] * 1e18:.0f} as, "
      f"E0 = {d['e0_v_m']:.3e} V/m, dn = {d['delta_n_peak']:.2e}")
t_start = time.perf_counter()
live_lin = sim.run_fit(cfg_lin)
live_nl = sim.run_fit(cfg_nl)
print(f"two FIT runs: {time.perf_counter() - t_start:.1f} s")
live = sim.analyze_pair(live_lin, live_nl, gnlse_steps=300, store_arrays=False)
print(f"phi theory k0 n2 I0 L = {live['phi_theory_rad']:.4f} rad")
for k in ("fit", "full_envelope", "analytic"):
    print(f"  {k:14s} phi = {live['phase_rad'][k]:.4f} rad  ({100 * (live['phase_over_theory'][k] - 1):+.2f} %)  "
          f"peaks: {live['spectra'][k]['n_peaks']}")

# %%
dt_l = live_nl["derived"]["dt_s"]
an = sim.fundamental_envelope(live_nl["ex_v_m"], dt_l)
al = sim.fundamental_envelope(live_lin["ex_v_m"], dt_l) * live_nl["derived"]["e0_v_m"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
tl = live_nl["t_rel_s"] * 1e15
ax1.plot(tl, live_nl["ex_v_m"] / live_nl["derived"]["e0_v_m"], color="#D55E00", lw=0.3)
ax1.plot(tl, np.abs(an) / live_nl["derived"]["e0_v_m"], "k", lw=1)
ax1.set_xlim(-350, 350)
ax1.set_xlabel("t [fs] (moving frame)")
ax1.set_ylabel(r"$E_x/E_0$ at the probe")
ax1.set_title("live run: probe trace and envelope", loc="left")
for a_, lab, col in ((al, "linear run", "k"), (an, "Kerr run", "#D55E00")):
    f, P = sim.envelope_spectrum(a_, dt_l)
    m = np.abs(f - sim.F0_HZ) < 12e12
    ax2.plot((f[m] - sim.F0_HZ) * 1e-12, P[m] / P[m].max(), color=col, label=lab)
ax2.set_xlabel("f − f₀ [THz]")
ax2.set_ylabel("PSD [norm.]")
ax2.set_title("live run: spectrum after 0.3 mm", loc="left")
ax2.legend()
fig.tight_layout()
show_fig(fig)

# %% [markdown]
# ## 5. Results: nonlinear phase and spectra
#
# The Batch runs (`run_batch.py`, summary in `data/summary.json`) sweep the peak phase over Agrawal's
# values $\phi_{max} = 0.5\pi\dots4.5\pi$ by raising the intensity at fixed $L$, plus two mutated runs at
# $2.5\pi$: $\chi^{(3)}\times4/3$ (the "complex phasor, no $3/4$" mistake) and $-\chi^{(3)}$.

# %%
P = [S["pairs"][f"spm_phi{p:.1f}pi_cpw40"] for p in c["phi_sweep_pi"]]
print(" phi_max  I0 [GW/cm2]  dn       phi_FIT/theory-1  envelope/theory-1  FIT/envelope-1   -r_b    peaks FIT/analytic/M")
for p in P:
    q = p["phase_over_theory"]
    print(f" {p['phi_target_rad'] / np.pi:3.1f} pi   {p['peak_intensity_w_m2'] * 1e-13:8.3f}   {p['delta_n_peak']:.2e}"
          f"   {100 * (q['fit'] - 1):+7.3f} %        {100 * (q['full_envelope'] - 1):+7.3f} %"
          f"       {100 * (q['fit'] / q['full_envelope'] - 1):+7.3f} %   {-100 * p['bound_th_ratio_predicted_discrete']:+6.3f} %"
          f"   {p['spectra']['fit']['n_peaks']}/{p['spectra']['analytic']['n_peaks']}/{p['agrawal_peak_count']}")
for nm in ("mut_drop34_phi2.5pi", "mut_sign_phi2.5pi"):
    m = S["pairs"][nm]
    print(f"mutation {nm:22s}: phi_FIT / theory = {m['phase_over_theory']['fit']:+.4f}, leading-edge shift "
          f"{m['leading_edge_freq_offset_hz'] * 1e-12:+.2f} THz")

# %%
show("04_nonlinear_phase_vs_intensity.png", 960)

# %% [markdown]
# **Reading the phase plot.** (a) The measured peak phase lies on $k_0n_2I_0L$ and clearly off the "no $3/4$"
# line; the $\chi^{(3)}\times4/3$ run lands on that line (+30.8 %), and the $-\chi^{(3)}$ run gives a negative
# phase. (b) splits the small deviation, $-0.02\,\%$ at $0.5\pi$ to $-2.6\,\%$ at $4.5\pi$, into its causes, each
# computed by switching one term on in the envelope model on the *same* grid:
#
# | term | size at $0.5\pi$ → $4.5\pi$ | origin |
# |---|---|---|
# | Kerr coupling of the grid | $+0.27\,\%$ (constant) | $dk_d/d\varepsilon$ vs $k/2\varepsilon$ at 40 cells/λ; $\to0$ as cpw$^{-2}$ (Section 7) |
# | self-steepening | $\le 0.11\,\%$ | second order in $s=1/\omega_0T_0$ |
# | SPM–GVD coupling | $-0.19\,\%$ → $-1.6\,\%$ | $\approx -0.35\,\phi_{max}L/L_D$ (Section 3) |
# | cascaded third harmonic | $-0.14\,\%$ → $-1.19\,\%$ | $-r_b$, absent from the envelope model (Section 6) |
#
# The last row is the full-field part: the ratio FIT / envelope model minus one is $-0.10, -0.40, -0.68, -0.95,
# -1.20\,\%$, against $-r_b = -0.14, -0.41, -0.68, -0.94, -1.19\,\%$ from the bound-wave formula. Nothing is fitted.

# %%
show("05_spm_spectra.png", 1100)
show("08_spm_chirp_time_domain.png", 620)
show("03_field_snapshot.png", 1000)

# %% [markdown]
# **Spectra.** FIT, the analytic SPM spectrum and Agrawal's estimate agree on the number of peaks at all five
# phases (1, 2, 3, 4, 5); the $\times4/3$ mutation turns the 3-peak spectrum at $2.5\pi$ into 4 peaks. The outer
# peak separation is $0.99$–$0.97$ times the dispersionless value and $0.996$–$0.983$ times the envelope model;
# every FIT peak lies within $156\;\mathrm{GHz}$ (1.6 % of the outer half-separation) of its envelope-model
# partner, the size of the cascaded $-r_b$. The blue (trailing-edge) peak is lower than the red one in both the
# FIT and the envelope model: self-steepening delays the peak and steepens the trailing edge (Section 6.3). In
# the time domain (above), the chirp is red on the leading edge and blue on the trailing edge,
# $\delta f = -7.3\;\mathrm{THz}$ at $t=-T_0$ for $4.5\pi$; the $-\chi^{(3)}$ run has the opposite sign
# ($+4.8\;\mathrm{THz}$ at $2.5\pi$) and the same power spectrum shape. The field snapshot shows the
# $4.5\pi$ pulse with its bound third harmonic ($\approx1\,\%$ of the field) and, far behind, the free
# third-harmonic wave created at the launch.

# %% [markdown]
# ## 6. What the full field adds: third harmonic, cascading and self-steepening
#
# ### 6.1 The bound third harmonic
#
# The $\tfrac14\chi^{(3)}E^3$ part of the polarization radiates at $3\omega_0$ with wavenumber $K = 3k(\omega_0)$,
# but a free wave at $3\omega_0$ has $k(3\omega_0) > K$ (normal dispersion). The driven solution of Maxwell's
# equations is a *bound* wave locked to the pump. Inserting $E_3e^{i(3\omega_0t-Kz)}$ into the wave equation
# with source $P_3 = \tfrac14\varepsilon_0\chi^{(3)}E_1^3$ gives, without any slowly-varying approximation,
#
# $$
# E_3\left[\varepsilon(3\omega_0) - \varepsilon_K\right] = -\tfrac14\chi^{(3)}E_1^3,\qquad
# r_b \equiv \frac{|E_3|}{|E_1|} = \frac{\chi^{(3)}|E_1|^2/4}{\varepsilon(3\omega_0)-\varepsilon_K},
# $$
#
# where $\varepsilon_K$ is the permittivity a free wave of wavenumber $K$ at $3\omega_0$ would need
# ($n(\omega_0)^2$ in the continuum; on the grid it follows from the discrete dispersion relation,
# `spm_sim.bound_third_harmonic_exact`). $r_b \approx \Delta n\cdot 2n_0/[3(n_3^2-n_0^2)]$ grows linearly with
# $I$. At the launch a free third-harmonic wave of the opposite sign is also created; it travels at its own
# group velocity and separates from the pump.
#
# ### 6.2 Cascading: the third harmonic talks back
#
# The bound wave beats with the pump in the same $E^3$: the $\omega_0$ component of $(E_1+E_3)^3$ contains
# $\tfrac34\chi^{(3)}E_1^{*2}E_3$, which is phase-matched to the pump. Since $E_3 = -r_bE_1^3/|E_1|^2$, this term
# is $-r_b$ times the SPM term: **the full-field nonlinear phase is smaller than the envelope one by the
# fraction $r_b$**, an effective fifth-order (cascaded $\chi^{(3)}{:}\chi^{(3)}$) defocusing. The envelope
# model keeps only the $\tfrac34$ term and cannot show it.

# %%
show("07_full_field_thg_and_self_steepening.png", 1100)

# %% [markdown]
# **Third harmonic.** The $3\omega_0$ band of the probe trace, read at the pulse peak, is $0.94$–$1.00$ times the
# discrete bound-wave prediction at all five intensities and grows linearly with $I$ (panel b); the
# third-harmonic energy is $1.8\times10^{-6}$ to $1.2\times10^{-4}$ of the pump. The continuum formula is
# $\approx7\,\%$ higher: at 40 cells per pump wavelength the third harmonic has only 12.5 cells per wavelength,
# and its phase index is $0.6\,\%$ too high, which changes the small denominator $\varepsilon(3\omega_0)-\varepsilon_K$.
# **Cascading** is confirmed by the phase table of Section 5: FIT / envelope $-\,1 = -r_b$ within
# $0.05$ percentage points.
#
# **Self-steepening.** The intensity peak lags by $3.7\;\mathrm{fs}$ ($0.5\pi$) to $31\;\mathrm{fs}$ ($4.5\pi$),
# $\approx0.15\,T_0$ at the highest phase. The envelope model agrees with the first-order formula within
# $0$–$4.5\,\%$ (the formula ignores GVD and higher orders). The FIT delay is $5$–$6.5\,\%$ *smaller* than the
# envelope model's at every intensity and at every resolution from 16 to 80 cells per wavelength
# ($17.6\;\mathrm{fs}$ at $2.5\pi$ on all six grids). Because the gap does not grow with $n_2I$, it is not the
# cascaded term; we have not identified its origin (open question).

# %% [markdown]
# ### 6.3 Self-steepening
#
# The nonlinear coupling of a forward wave in 1D is $\omega/(2n(\omega)c)$ per unit $\Delta\varepsilon$, not a
# constant. Expanding about $\omega_0$ gives the self-steepening factor $1 + (2-n_g/n_0)\,\Omega/\omega_0$
# (Tutorial 3.3, Section 4.2; the textbook GNLSE uses $1+\Omega/\omega_0$). For the intensity $U = |A|^2$ the
# envelope equation then reads $\partial_zU + 3(2-n_g/n_0)\,(k_0n_2/\omega_0)\,U\,\partial_tU = 0$: each
# intensity level travels with its own delay, and the peak lags by
#
# $$
# \Delta t_{peak} = 3\left(2-\frac{n_g}{n_0}\right)\frac{\phi_{max}}{\omega_0},
# $$
#
# the start of the optical shock (Agrawal [1], Sec. 4.4). The envelope model of this tutorial
# (`spm_sim.solve_envelope`) includes it exactly through $dk_d/d\varepsilon$ per frequency; panel (c) above
# compares FIT, the envelope model and the formula.

# %% [markdown]
# ## 7. Convergence
#
# The phase at $\phi_{max} = 2.5\pi$ at 16 to 80 cells per wavelength. The FIT error is measured against the
# Richardson limit of the FIT sequence itself (the limit is not $k_0n_2I_0L$: GVD and cascading move it, see
# panel b), and the order is taken from the three finest grids.

# %%
show("06_convergence.png", 960)
import make_figures as mf  # noqa: E402

T = mf.convergence_table(S)
p_obs, y_inf = mf.richardson(T)
print(" cpw   phi_FIT [rad]   phi_envelope [rad]")
for row in T:
    print(f" {row[0]:3.0f}   {row[1]:.6f}        {row[3]:.6f}")
print(f"observed order p = {p_obs:.3f}; extrapolated phi_FIT = {y_inf:.5f} rad")

# %% [markdown]
# The FIT phase converges at order $p = 1.91$ (three finest grids), the second order of the Yee leapfrog and
# of the time-discrete Lorentz ADE. The envelope model with the grid's exact Kerr coupling converges the
# same way, to $k_0n_2I_0L$ times the GVD factor. The Richardson limit of FIT is $0.9843\,k_0n_2I_0L$; the
# envelope model at 80 cells per wavelength is at $0.9918$, and the $0.7\,\%$ between them is again $r_b$. At the
# production resolution (40 cells per wavelength) the discretization error of the phase is $0.2\,\%$, below every
# physical term in the budget.

# %% [markdown]
# ## 8. The dispersive case
#
# Shorten the pulse to $T_0 = 40\;\mathrm{fs}$ at the same $\phi_{max} = 2.5\pi$ and $L$: $L_D$ drops by
# $25\times$ and $\phi_{max}L/L_D$ is of order one. Normal GVD now acts on the SPM chirp while it is being
# generated: the red leading edge runs ahead, the blue trailing edge falls behind, the pulse broadens and
# flattens, its peak intensity drops, and the interference fringes of the SPM spectrum wash out (Agrawal [1],
# Sec. 4.2). The dispersionless formula fails; the envelope model with the host's dispersion still tracks the
# full field.

# %%
show("09_dispersive_case.png", 960)
pd_ = S["pairs"]["spm_disp_t40fs"]
for k in ("fit", "full_envelope", "analytic"):
    print(f"{k:14s} phi/theory = {pd_['phase_over_theory'][k]:.4f}   outer peak separation = "
          f"{pd_['spectra'][k]['outer_separation_hz'] * 1e-12:.2f} THz   peaks = {pd_['spectra'][k]['n_peaks']}")

# %% [markdown]
# With $L_D = 11\;\mathrm{mm}$ and $\phi_{max}L/L_D = 0.63$, the measured phase is $0.849\,k_0n_2I_0L$ and the
# envelope model gives $0.853$ (again FIT / envelope $-1 = -0.45\,\%$ vs $-r_b = -0.46\,\%$). The outer peak
# separation is $0.73\times$ the dispersionless prediction but $0.995\times$ the envelope model's: the analytic
# formula fails here, and the reason is GVD, not the solver. In time the pulse broadens into a flat top with a
# steep trailing edge, the precursor of optical wave breaking in normally dispersive media.

# %% [markdown]
# ## 9. Limits & failure modes
#
# 1. **Exaggerated $n_2I$.** To fit the physics into $0.9\;\mathrm{mm}$ the index change reaches $3.9\times10^{-3}$.
#    The cascaded correction scales as $\Delta n/\Delta n_{disp}$, so it is $\sim1\,\%$ here and negligible in a
#    fibre ($\Delta n\sim10^{-9}$). Results that depend on $n_2I$ itself (cascading, third-harmonic level,
#    hyperbolicity) do not transfer to fibres; results that depend only on $\phi_{max}$ (peak count, chirp) do.
# 2. **No dispersion is not "pure SPM".** In a dispersionless host $n(3\omega_0) = n(\omega_0)$: the third harmonic is
#    phase-matched and the instantaneous cubic wave equation forms a carrier shock. A host with
#    $\Delta n_{disp}\gg\Delta n$ is required; this one has $\Delta n_{disp} = 0.094$.
# 3. **$L\ll L_D$ is not sufficient**; the SPM–GVD coupling scales as $\phi_{max}L/L_D$ (here $-0.35\,\phi_{max}L/L_D$
#    on the phase, $1.6\,\%$ at $4.5\pi$). For $\phi_{max}L/L_D\gtrsim0.3$ the dispersionless formula fails
#    (Section 8).
# 4. **Third-harmonic resolution.** Count cells per wavelength at $3\omega_0$ if the third harmonic matters: at 40
#    cells per pump wavelength it has 12.5, and the discrete bound-wave amplitude differs from the continuum one
#    by $7\,\%$. The pump phase is converged far better than the harmonic.
# 5. **1D plane wave, instantaneous, isotropic.** No self-focusing or effective area (fibre $n_2$ values refer to
#    a mode, and their shock factor differs from the 1D $2-n_g/n_0$); no Raman response ($f_R = 0$; see Tutorial
#    3.3 for $f_R>0$); no loss; the `'edge'` coupling uses $E_x^2$ only, which is exact for this single
#    polarization but omits cross-polarization terms for elliptical light.
# 6. **Periodic box.** The pulse must fit with margin ($10\,v_gT_0$ here); the free third-harmonic wave and any
#    backward wave travel around the ring and can return to the probe window on long runs.
# 7. **Launch.** $E$, $H$ and the pole state use the carrier's discrete impedance; envelope corrections of order
#    $1/(\omega_0T_0)$ and the Kerr change of impedance ($\sim\Delta n/4n_0$) launch tiny backward and free waves.
#    The linear run is reproduced to $10^{-5}$ in peak amplitude.
# 8. **$M\approx\phi_{max}/\pi+\tfrac12$ is an estimate** for unchirped, symmetric, single-humped pulses; peak counting
#    also depends on the prominence threshold (2 % here).
# 9. **Open question.** The self-steepening delay of the full-field pulse is 5–6.5 % below the envelope model's,
#    independently of intensity and resolution. Not yet explained.

# %% [markdown]
# ## 10. Reproduce
#
# ```bash
# # production runs on Cloud Batch (from the repository root), then merge and plot locally
# bin/batch-run tut31-main-1 <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/data/batch/main \
#     --machine n2-standard-8 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm && python run_batch.py --group main'
# bin/batch-run tut31-fine-1 <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/data/batch/fine \
#     --machine n2-standard-8 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm && python run_batch.py --group fine'
# python run_batch.py --merge && python make_figures.py
# pytest tests/test_tut_03_01_kerr_spm.py
# ```
#
# ## 11. References
#
# 1. G. P. Agrawal, *Nonlinear Fiber Optics*, 6th ed., Academic Press (2019), Ch. 4 (self-phase modulation;
#    Sec. 4.1 spectral broadening and $\phi_{max}\approx(M-\tfrac12)\pi$, Sec. 4.2 effect of GVD, Sec. 4.4
#    self-steepening). DOI: [10.1016/C2018-0-01168-8](https://doi.org/10.1016/C2018-0-01168-8).
# 2. R. W. Boyd, *Nonlinear Optics*, 4th ed., Academic Press (2020), Ch. 4 (intensity-dependent refractive
#    index, $n_2$ and $\chi^{(3)}$ conventions). DOI: [10.1016/C2015-0-05510-1](https://doi.org/10.1016/C2015-0-05510-1).
# 3. R. H. Stolen and C. Lin, "Self-phase-modulation in silica optical fibers," *Phys. Rev. A* **17**(4),
#    1448–1453 (1978). DOI: [10.1103/PhysRevA.17.1448](https://doi.org/10.1103/PhysRevA.17.1448).
# 4. C. Finot, F. Chaussard, and S. Boscolo, "Simple guidelines to predict self-phase modulation patterns,"
#    *J. Opt. Soc. Am. B* **35**(12), 3143 (2018). DOI: [10.1364/JOSAB.35.003143](https://doi.org/10.1364/JOSAB.35.003143),
#    arXiv: [1808.04672](https://arxiv.org/abs/1808.04672).
# 5. A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*,
#    3rd ed., Artech House (2005), Ch. 9 (nonlinear dispersive media).
# 6. R. M. Joseph and A. Taflove, "FDTD Maxwell's equations models for nonlinear electrodynamics and optics,"
#    *IEEE Trans. Antennas Propag.* **45**(3), 364–374 (1997). DOI: [10.1109/8.558652](https://doi.org/10.1109/8.558652).
