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
# # Tutorial 3.5 · Quasi-phase-matched second-harmonic generation with periodic poling
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/qpm_shg.ipynb)
#
# **Abstract.** In a dispersive crystal the second harmonic (SH) generated at depth $z$ and the SH generated
# further on drift out of phase, because the driving polarisation travels with $2k_1$ and the free SH wave with
# $k_2 \neq 2k_1$. After one coherence length $L_c = \pi/|k_2 - 2k_1|$ the newly generated SH starts to cancel what
# is already there, and the SH oscillates instead of growing (the Maker fringes of Tutorial 3.2). Armstrong,
# Bloembergen, Ducuing and Pershan (1962) [1] proposed the cure used in almost every visible and near-infrared
# frequency converter today: flip the sign of the nonlinear coefficient every coherence length. The grating vector
# $K_G = 2\pi m/\Lambda$ of the poling closes the momentum gap; the price is a Fourier factor
# $d_\mathrm{eff} = \frac{2}{m\pi}\sin(m\pi D)\,d_{33}$ (Fejer, Magel, Jundt & Byer 1992 [2]). This tutorial builds
# periodically poled lithium niobate (PPLN) for 1064 nm $\to$ 532 nm in the 1D FIT solver, with the exact
# Sellmeier dispersion of Zelmon *et al.* (1997) [4] and $d_{33}$ of Shoji *et al.* (1997) [5], and checks the
# SH against the exact lattice coupled-wave sum, the $(2/\pi)^2$ penalty, the sinc$^2$ tuning curves, the
# $\sin^2(\pi D)$ duty-cycle law, higher orders, and how domain walls that fall inside a cell are represented.
#
# **Prerequisites:** Chapter 1 (FIT leapfrog, Courant limit, the 1D slab), Tutorial 2.1 (Lorentz poles and their
# ADE), and **Tutorial 3.2 · Second-harmonic generation and Maker fringes** (see the
# [chapter README](../README.md)), which derives the coupled-wave equation, the coherence length and the lattice
# Green's-function sum used here. This tutorial does not repeat those derivations.
#
# ---
#
# ## Learning goals
#
# 1. **Explain** from the coupled-wave integral why a phase mismatch caps the SH at $2\kappa_2|a_1|^2/\Delta k$,
#    and why flipping the sign of $d$ every $L_c$ restores growth at a reduced rate $(2/\pi)\kappa_2|a_1|^2 z$.
# 2. **Derive** the QPM Fourier coefficient $g_m = \frac{2}{m\pi}\sin(m\pi D)$, the tuning curve
#    $\mathrm{sinc}^2(\Delta K L/2)$ and its full width $\Delta K_\mathrm{FWHM} L = 4x_h = 5.566$ (with
#    $\mathrm{sinc}^2 x_h = 1/2$), i.e. $\delta\Lambda_\mathrm{FWHM} = 0.886\,\Lambda^2/(mL)$.
# 3. **Use** `wakis.chi2.PeriodicPoling` with `Chi2Material(stencil="octant")` and read back what the solver
#    actually does at a domain wall that falls inside a cell (exact cell averages, half from each cell at an edge).
# 4. **Validate** FIT against the exact lattice sum built from the solver's own edge signs, state the error floor
#    (the backward bound wave the slowly-varying-envelope theory drops), and show which mutations make the tests
#    fail.
# 5. **Quantify** the resolution needed: grid dispersion is amplified by $k/\Delta k$ in the coherence length, so a
#    grating designed with the physical period is detuned on a coarse grid.
#
# ## Contents
#
# 1. [Why phase mismatch stops growth, and how poling restarts it](#1.-Why-phase-mismatch-stops-growth,-and-how-poling-restarts-it)
# 2. [PPLN: dispersion, $d_{33}$, coherence length](#2.-PPLN:-dispersion,-d33,-coherence-length)
# 3. [The grid: cells, edges and domain walls](#3.-The-grid:-cells,-edges-and-domain-walls)
# 4. [A live run: QPM against the lattice sum](#4.-A-live-run:-QPM-against-the-lattice-sum)
# 5. [Growth: unpoled, QPM and ideal phase matching](#5.-Growth:-unpoled,-QPM-and-ideal-phase-matching)
# 6. [Tuning curves and tolerances](#6.-Tuning-curves-and-tolerances)
# 7. [Duty cycle and higher orders](#7.-Duty-cycle-and-higher-orders)
# 8. [Convergence: cells per wavelength and domain-wall resolution](#8.-Convergence:-cells-per-wavelength-and-domain-wall-resolution)
# 9. [Limits & failure modes](#9.-Limits-&-failure-modes)
# 10. [References](#10.-References)
#
# ![Set-up: PPLN crystal with alternating domains, current-sheet source, CPML, lock-in probes; phase-matching vector diagram](figures/01_setup_schematic.png)

# %%
# Colab: install the Wakis fork and fetch this tutorial's folder (data/ holds the Batch summaries).
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

if "google.colab" in sys.modules and importlib.util.find_spec("wakis") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/eshipton/Wakis.git"], check=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/eshipton/Wakis.git", "/content/Wakis"], check=True)
    os.chdir("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg")

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from IPython.display import Image, display
except ImportError:  # plain python

    def display(*_a, **_k):
        """No-op outside a notebook."""

    def Image(*_a, **_k):
        """Placeholder outside a notebook."""


import qpm_model as qm  # noqa: E402
from wakis.chi2 import (  # noqa: E402
    PeriodicPoling,
    coherence_length_m,
    qpm_fourier_coefficient,
    qpm_period_m,
)


def show(name):
    """Display a committed figure if it exists."""
    p = FIG_DIR / name
    if p.exists():
        display(Image(filename=str(p)))
        print(f"FIG: figures/{name}")
    else:
        print(f"SKIP: figures/{name} missing (run make_figures.py)")


def load(group):
    """Load a Batch summary ``data/<group>.json``."""
    return json.loads((DATA_DIR / f"{group}.json").read_text())


# %% [markdown]
# ## 1. Why phase mismatch stops growth, and how poling restarts it
#
# For a CW pump $E_1 = a_1 e^{i(\omega t - k_1 z)}$ polarised along the crystal $c$ axis, the polarisation at
# $2\omega$ is $P_{2\omega} = \varepsilon_0\, s(z)\, \chi^{(2)}_{ccc} a_1^2 e^{-2ik_1 z}/2$ with $\chi^{(2)} = 2d_{33}$
# and the poling sign $s(z) = \pm 1$. In the undepleted-pump, slowly-varying-envelope (SVEA) limit
# (Tutorial 3.2; Boyd [3], Sec. 2.2) every slice $dz'$ radiates forward a SH wave that arrives at $z$ with phase
# $e^{-ik_2(z - z')}$, so
#
# $$ a_2(z)\,e^{-ik_2 z} = -i\kappa_2 a_1^2 \int_0^z s(z')\, e^{-2ik_1 z'} e^{-ik_2 (z - z')}\,dz'
#    \quad\Longrightarrow\quad
#    |a_2(z)| = \kappa_2 |a_1|^2 \left|\int_0^z s(z') e^{i\Delta k z'} dz'\right|,
#    \qquad \kappa_2 = \frac{\omega\,\chi^{(2)}}{2 n_2 c} = \frac{\omega d_{33}}{n_2 c}. $$
#
# * **Phase matched** ($\Delta k = 0$, $s = 1$): $|a_2| = \kappa_2|a_1|^2 z$, quadratic growth of the SH power.
# * **Unpoled** ($s = 1$, $\Delta k \neq 0$): $|a_2| = \kappa_2|a_1|^2\, |2\sin(\Delta k z/2)/\Delta k|$. The phasor
#   $e^{i\Delta k z'}$ turns by $\pi$ every $L_c = \pi/\Delta k$, so the SH is bounded by
#   $2\kappa_2|a_1|^2/\Delta k = (2L_c/\pi)\kappa_2|a_1|^2$: the Maker fringe.
# * **QPM** ($s$ flips every $L_c$): each new domain turns the phasor the other way back to the same half-plane, so
#   it advances by $2L_c/\pi$ per domain and $|a_2(z)| \to (2/\pi)\kappa_2|a_1|^2 z$ at the walls, with a
#   staircase ripple in between (Figure 7 shows this phasor picture, the one of Armstrong *et al.* [1]).
#
# **Fourier view.** Expand the square wave of period $\Lambda$ and duty cycle $D$ (fraction with $s=+1$):
# $s(z) = (2D - 1) + \sum_{m \neq 0} g_m e^{i 2\pi m z/\Lambda}$ with
# $|g_m| = \frac{1}{m\pi}|\sin(m\pi D)|$ for each of $\pm m$. Only the term with $2\pi m/\Lambda \approx \Delta k$
# stays in phase; the others average to zero. Collecting the $\pm m$ pair that a real $s$ contains, the
# effective coefficient is $d_\mathrm{eff} = \frac{2}{m\pi}\sin(m\pi D)\, d_{33}$, implemented as
# `wakis.chi2.qpm_fourier_coefficient(m, D)`. For $D = 1/2$: $2/\pi$ for $m=1$, $0$ for every even $m$,
# $2/(3\pi)$ for $m=3$. With a residual mismatch $\Delta K = \Delta k - 2\pi m/\Lambda$ over a length $L$:
#
# $$ \frac{|a_2(L)|^2}{|a_2(L)|^2_{\Delta K = 0}} = \mathrm{sinc}^2\!\left(\frac{\Delta K L}{2}\right),
#    \qquad \mathrm{sinc}\,x = \frac{\sin x}{x}. $$
#
# **FWHM, derived.** $\mathrm{sinc}^2 x = 1/2$ at $x_h = 1.39156$ (root of $\sin x = x/\sqrt2$, computed below), so
# $\Delta K_\mathrm{FWHM} = 4x_h/L = 5.566/L$, i.e. $\Delta K_\mathrm{FWHM} L/(2\pi) = 0.8859$. Because
# $\partial\Delta K/\partial\Lambda = 2\pi m/\Lambda^2$, the period acceptance is
# $\delta\Lambda_\mathrm{FWHM} = 0.886\,\Lambda^2/(mL) = 0.886\,\Lambda/(mN)$ for $N$ periods; the wavelength
# acceptance follows from $\partial\Delta k/\partial\lambda$ of the material (Fejer *et al.* [2], Table I and
# Eq. 15).

# %%
x_h = qm.sinc2_fwhm_x()
print(f"sinc^2 half-width x_h = {x_h:.6f};  FWHM in dK L/(2 pi) = {2 * x_h / np.pi:.5f}")
for m, D in ((1, 0.5), (2, 0.5), (3, 0.5), (1, 0.3), (3, 1 / 6)):
    print(f"g_m(m={m}, D={D:.3f}) = {qpm_fourier_coefficient(m, D):+.5f}")

# %% [markdown]
# ## 2. PPLN: dispersion, $d_{33}$, coherence length
#
# **Index.** Zelmon, Small & Jundt (1997) [4] give the extraordinary index of congruent LiNbO$_3$ at 21 °C as a
# three-term Sellmeier law $n_e^2 - 1 = \sum_i B_i\lambda^2/(\lambda^2 - C_i)$, valid 0.4-5 µm (refractiveindex.info
# entry `LiNbO3/Zelmon-e`). Each term is *exactly* a lossless Lorentz pole: with $\omega_{0i} = 2\pi c/\sqrt{C_i}$,
# $B_i\lambda^2/(\lambda^2 - C_i) = B_i\omega_{0i}^2/(\omega_{0i}^2 - \omega^2)$. So the solver integrates the
# Sellmeier law itself with three `wakis.dispersive.Lorentz` ADE poles and $\varepsilon_\infty = 1$; no fit is
# involved, and the only difference is the $O(\Delta t^2)$ ADE discretisation (`epsilon_discrete`).
#
# **Nonlinearity.** $d_{33} = 25.2$ pm/V at 1064 nm for congruent LiNbO$_3$, Shoji *et al.* (1997) [5]. With the
# pump and SH both extraordinary (type 0, $e+e\to e$) only $d_{33}$ acts; the crystal $c$ axis is placed along the
# grid $x$ axis, so the grid tensor keeps $\chi^{(2)}_{xxx} = 2d_{33}$ only, which also lets the octant solver use
# its per-edge closed form.
#
# **Drive.** $|a_1| = 10^7$ V/m inside the crystal (intensity $n_1\varepsilon_0 c|a_1|^2/2$, printed below). The SH
# stays below $1.4\times10^{-2}|a_1|$ in the QPM runs and $2.3\times10^{-2}|a_1|$ in the ideal phase-matched one
# (at $10L_c$), so the relative pump depletion $|a_2|^2/(2|a_1|^2)$ is below $3\times10^{-4}$ and the undepleted
# theory applies to that order.

# %%
fit = qm.zelmon_poles()
cc = qm.continuum_coherence()
lam1 = qm.WAVELENGTH_FUND_M
k1 = 2 * np.pi * cc["n1"] / lam1
k2 = 4 * np.pi * cc["n2"] / lam1
print(f"n_e(1064 nm) = {cc['n1']:.5f},  n_e(532 nm) = {cc['n2']:.5f}  (Zelmon 1997, congruent LN, 21 C)")
print(f"group indices: {fit['ng1_sellmeier']:.4f} (1064 nm), {fit['ng2_sellmeier']:.4f} (532 nm)")
print(f"Delta k = {cc['dk'] * 1e-6:.5f} rad/um;  L_c = {coherence_length_m(k1, k2) * 1e6:.4f} um")
print(f"first-order period  Lambda_1 = {qpm_period_m(k1, k2, 1) * 1e6:.4f} um;  third order {qpm_period_m(k1, k2, 3) * 1e6:.3f} um")
for (b, w0), (bb, cc_) in zip(fit["poles"], qm.ZELMON_E_CLN):
    print(f"  pole: delta_eps = {b:.4f}, lambda_0 = {2 * np.pi * 2.99792458e8 / w0 * 1e6:.4f} um  (sqrt(C) = {np.sqrt(cc_):.4f} um)")
lam = np.linspace(0.45e-6, 1.2e-6, 200)
dev = np.max(np.abs(np.sqrt(qm.model_eps(2 * np.pi * 2.99792458e8 / lam, fit)) - qm.n_e_zelmon(lam)))
print(f"max |n_poles - n_Sellmeier| over 0.45-1.2 um: {dev:.1e}")
intensity = cc["n1"] * 8.8541878128e-12 * 2.99792458e8 * 1e7**2 / 2
print(f"pump intensity for |a1| = 1e7 V/m: {intensity:.2e} W/m^2 = {intensity * 1e-10:.1f} MW/cm^2")

# %% [markdown]
# The physical first-order period is $\Lambda_1 = 2L_c \approx 6.8$ µm for congruent LN at 21 °C (MgO doping and
# temperature shift it by a few per cent; use the Sellmeier law of the actual crystal for a real design). Our 1D
# crystal is $10L_c \approx 34$ µm long: short enough for runs of tens of seconds, long enough for well-defined
# tuning curves.
#
# ## 3. The grid: cells, edges and domain walls
#
# The 1D problem lives in a $4\times4\times N_z$ node column with periodic $x$, $y$ and CPML at both $z$ ends.
# Resolution is counted at the shortest wavelength in the highest index, the SH in LN:
# $\Delta z = \lambda_2/(n_2\,\mathrm{cpw})$; 20 cells per SH wavelength is the production setting and 10 the
# fast one. The time step is an integer fraction of the pump period (clean lock-in), shortened until
# `Chi2Material.is_stable` accepts it: with $\varepsilon_\infty = 1$ the far-UV Sellmeier pole, not the CFL
# condition, can set $\Delta t$.
#
# **Where the walls land.** `Chi2Material(poling=PeriodicPoling(Lambda, duty, axis="z"))` with
# `stencil="octant"` does not sample $s(z)$ at points. For every primary cell `wakis.chi2_octant.cell_poling`
# returns the exact mean of the square wave over the cell (`PeriodicPoling.cell_average`, from the closed-form
# antiderivative), and `octant_weights` gives each $E_x$ edge the volume-weighted mean of the cells around it,
# half from the cell below and half from the cell above in $z$. A wall at a fractional position inside a cell
# therefore produces a fractional cell value and two partial edge values (Figure 2, right) instead of a wall
# rounded to the nearest node. Section 8 shows what this buys.

# %%
des20 = qm.grid_design(20, fit=fit)
des10 = qm.grid_design(10, fit=fit)
for d in (des10, des20):
    print(
        f"cpw {d['cpw']:.0f}: dz = {d['dz'] * 1e9:.2f} nm, dt = T0/{d['steps_per_period']}, "
        f"L_c(grid) = {d['Lc'] * 1e6:.4f} um = {d['Lc'] / d['dz']:.2f} dz  "
        f"(Sellmeier {cc['Lc'] * 1e6:.4f} um, error {100 * (d['Lc'] / cc['Lc'] - 1):+.2f} %)"
    )
pp = PeriodicPoling(2 * des10["Lc"], duty=0.5, axis="z")
zw = pp.period_m * pp.duty
k0 = int(zw // des10["dz"])
lo = np.arange(k0 - 2, k0 + 3) * des10["dz"]
print("cell means around the first wall:", np.round(pp.cell_average(lo, lo + des10["dz"]), 4))
show("02_mesh_domain_walls.png")

# %% [markdown]
# Note the coherence length on the grid: it is several per cent shorter than the Sellmeier value at 20 cells per
# wavelength. Section 8 explains why ($\Delta k$ is a small difference of large wavenumbers). For the validation
# runs the period is therefore designed from the **grid** $\Delta k$ (`period_source="grid"`), which makes the
# simulated grating exactly phase-matched on its own grid; the physical design is studied in Section 8.
#
# ## 4. A live run: QPM against the lattice sum
#
# The run below (10 cells per SH wavelength, $4L_c$, about 2 s) launches the CW pump from a current sheet in a
# background index-matched to the SH (so the SH leaves through the entrance without reflection), waits until
# pump and SH have crossed the probe region, and lock-ins $E_x$ at $\omega$ and $2\omega$ on every node with a
# Hann window of 8 pump periods. The crystal is long enough that nothing reflected at its far end returns within
# the window, so the probe region behaves as the first $4L_c$ of a semi-infinite crystal.
#
# **The reference.** Tutorial 3.2 (and `studies/chi2-maker/`) derived the exact undepleted 1D lattice
# Green's-function sum, `wakis.chi2.shg_lattice_green_sum_m`, for a uniform slab. With a poling sign $s_j$ on edge
# $j$ it generalises to
#
# $$ \frac{a_{2,m}}{a_{1,m}^2} = -i\kappa_2^{(d)}\Delta z\Big[\sum_{j\le m} s_j e^{-i\Delta k\Delta z(m-j)}
#    + \sum_{j>m} s_j e^{-i\sigma(j-m)}\Big],\qquad \sigma = (k_2 + 2k_1)\Delta z, $$
#
# with the discrete wavenumbers and couplings of the leapfrog scheme (`fit_axis_wavenumber_rad_per_m`,
# `shg_discrete_couplings_per_V`) and the $s_j$ read back from the solver's octant tables
# (`qpm_model.edge_signs_from_solver`). The second sum is the backward (bound) wave: SH emitted towards $-z$
# by every domain ahead of node $m$. For a uniform crystal it is a constant; for a poled one each wall adds a term
# of relative size $2\Delta z/|1 - e^{-i\sigma}| \approx 2/((k_2 + 2k_1)L)$ against the forward SH
# (`bound_wave_wall_scale`). A wall only radiates once the pump front has reached it, so each wall term is
# weighted by the fraction of the Hann lock-in window during which its backward SH, delayed by
# $z_w/v_{g1} + (z_w - z_m)/v_{g2}$ and switched on with the source ramp, is present at node $m$. Without this
# causal weighting the residual is about one wall term; with it, a few per cent of one.

# %%
live = qm.run_shg(cpw=10, n_lc=4.0, poling="qpm", fit=fit, keep_profiles=True)
s_ = live["summary"]
print(f"wall time {s_['wall_time_s']:.1f} s, {live['n_z']} cells, {live['n_steps']} steps")
print(f"FIT vs lattice: max rel. error {s_['rel_err_lattice']:.2e}  (one-wall bound-wave scale {s_['bound_wave_wall_scale']:.2e})")
print(f"same, every wall counted as fully on (no causal switch-on): {s_['rel_err_lattice_all_walls_on']:.2e}")
print(f"g(4 L_c) = |a2|/(kappa |a1|^2 z) = {s_['g_end']:.5f}   vs 2/pi = {2 / np.pi:.5f}")
print(f"pump ripple inside the crystal {s_['a1_ripple']:.1e} (undepleted, no Fresnel standing wave)")

pr = live["profile"]
z = np.asarray(pr["z"])
a1 = np.asarray(pr["a1_re"]) + 1j * np.asarray(pr["a1_im"])
a2 = np.asarray(pr["a2_re"]) + 1j * np.asarray(pr["a2_im"])
pred = np.asarray(pr["pred_re"]) + 1j * np.asarray(pr["pred_im"])
lc = live["Lc_grid"]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(z / lc, np.abs(a2) / (live["kappa_sh"] * np.abs(a1) ** 2 * lc), label="FIT (lock-in)")
ax.plot(z / lc, np.abs(pred) / (live["kappa_sh"] * np.abs(a1) ** 2 * lc), "--", label="lattice sum")
ax.plot(z / lc, 2 / np.pi * z / lc, ":", color="k", label=r"$(2/\pi)\,z/L_c$")
ax.set_xlabel(r"$z/L_c$")
ax.set_ylabel(r"$|a_2|/(\kappa_2|a_1|^2L_c)$")
ax.legend()
fig.tight_layout()
import io  # noqa: E402

_buf = io.BytesIO()
fig.savefig(_buf, format="png", dpi=120)
plt.close(fig)
display(Image(data=_buf.getvalue()))

# %% [markdown]
# ## 5. Growth: unpoled, QPM and ideal phase matching
#
# The production runs (20 cells per SH wavelength, $10L_c$) come from Cloud Batch (`run_sweeps.py --group growth`).
# The **ideal phase-matched** reference is a hypothetical crystal with LN's $n(\omega)$ but $\Delta k = 0$ on the
# grid. A passive medium cannot have $n(2\omega) < n(\omega)$ from poles above both frequencies, and the leapfrog
# grid itself adds normal dispersion, so the reference uses one lossless pole *between* $\omega$ and $2\omega$
# (at $1.5\omega$), with its strength and $\varepsilon_\infty$ solved so that $k_1$ equals LN's and $k_2 = 2k_1$
# exactly on the grid (`qpm_model.phase_matched_material`).

# %%
show("03_sh_growth_unpoled_qpm_pm.png")
g = {r["name"]: r for r in load("growth")["runs"]}
for name in ("ideal_pm", "qpm_m1", "unpoled", "mutant_period_3Lc", "mutant_period_Lc"):
    r = g[name]["summary"]
    print(
        f"{name:18s} g(10 L_c) = {r['g_end']:.5f}  FIT vs lattice {r['rel_err_lattice']:.1e}"
        f"  (bound-wave scale {r['bound_wave_wall_scale']:.1e}), {r['wall_time_s']:.0f} s"
    )
ratio = (g["qpm_m1"]["summary"]["g_end"] / g["ideal_pm"]["summary"]["g_end"]) ** 2
print(f"QPM / phase-matched SH power at 10 L_c: {ratio:.5f}   (2/pi)^2 = {(2 / np.pi) ** 2:.5f}")
show("07_sh_phasor.png")

# %% [markdown]
# Reading the figure:
#
# * The phase-matched SH grows linearly in amplitude; the QPM SH follows $(2/\pi)z$ at every wall with a
#   staircase ripple in between (it grows fastest in the middle of each domain, where the phasor of the new
#   contribution is parallel to the accumulated SH, and stalls at the walls); the unpoled SH oscillates with
#   period $2L_c$ and never exceeds $2L_c/\pi$ in these units.
# * A period off by one coherence length ($\Lambda = 3L_c$ or $\Lambda = L_c$) leaves the first-order grating
#   mismatched: the SH grows for a few domains, then oscillates. This is one of the mutations the tests use.
# * Figure 7 shows the same runs as phasors $a_2 e^{i\Delta k z}/(a_1^2\kappa_2 L_c)$, the picture of Armstrong
#   *et al.* [1]: the unpoled SH retraces one circle, the QPM SH strings half circles together, the phase-matched SH
#   runs along a straight line. The small epicycles on the QPM curve are the backward bound waves of the walls
#   ahead (period $2\pi/(k_2 + 2k_1)$ in $z$); they are absent from the unpoled curve, where no wall radiates.
# * The residual against the lattice sum (right panel) stays at a few times $10^{-4}$, a few per cent of the
#   one-wall bound-wave scale (dashed): what is left is the approximate switch-on model of the wall terms and the
#   lock-in leakage, independent of resolution (Section 8). The SVEA theory drops the bound wave entirely; that
#   is a model error of order $1/((k_2+2k_1)L)$, not a grid error.
#
# ## 6. Tuning curves and tolerances
#
# **Period.** At fixed wavelength the period is swept over $\pm3$ half widths of the sinc$^2$; the run reads
# $|a_2|$ at $z = L = 10L_c$ (33 runs on Batch). **Wavelength.** The grid, time step and period stay those
# designed for 1064 nm; only the launched wavelength changes (29 runs). The grid's own $\Delta k(\lambda)$ (ADE
# plus leapfrog) sets the theory curve; the continuum Zelmon curve is shown for comparison.

# %%
show("04_tuning_curves.png")
dn_path = FIG_DIR / "derived_numbers.json"
dn = json.loads(dn_path.read_text()) if dn_path.exists() else {}
t = dn.get("tuning", {})
if t:
    print(f"period FWHM: FIT {100 * t['period_fwhm_fit_rel']:.3f} %  theory 0.886 Lambda/N = {100 * t['period_fwhm_theory_rel']:.3f} %")
    print(f"max |FIT - sinc^2| over the period sweep: {t['period_max_dev_from_sinc2']:.3f}; vs lattice grating sum: {t['period_max_dev_from_lattice']:.3f}")
    print(
        f"wavelength FWHM: FIT {t['lambda_fwhm_fit_m'] * 1e9:.2f} nm, grid theory {t['lambda_fwhm_grid_theory_m'] * 1e9:.2f} nm, "
        f"Zelmon continuum {t['lambda_fwhm_zelmon_m'] * 1e9:.2f} nm"
    )
    print(f"Zelmon acceptance-length product: {t['lambda_fwhm_times_L_zelmon_nm_cm']:.3f} nm cm")

# %% [markdown]
# The acceptance-length product $\delta\lambda_\mathrm{FWHM} L$ printed above is a property of the material
# ($\propto 1/|n_{g,2} - n_{g,1}|$, the group-velocity mismatch): divided by 1 cm it gives the acceptance of a
# centimetre-long PPLN crystal for 1064 nm SHG, a fraction of a nanometre, which is why such converters need
# narrow-line pumps and temperature control. Our 34 µm crystal accepts tens of nanometres; the shape, not the
# absolute width, is what transfers. The grid curve and the Zelmon curve differ in width by the grid error of the
# group-velocity mismatch, the same $O(h^2)$ amplification as in Section 8.
#
# ## 7. Duty cycle and higher orders
#
# Nine first-order runs sweep $D$ from 0.1 to 0.9 over $10L_c$; the $m = 2$ and $m = 3$ runs use $12L_c$, a whole
# number of their periods ($\Lambda = 4L_c$ and $6L_c$), so the probe end is not in the middle of a domain.

# %%
show("05_duty_cycle_and_orders.png")
if dn.get("duty_orders"):
    print(f"max |P(D)/P(0.5) - sin^2(pi D)| = {dn['duty_orders']['duty_max_dev_sin2']:.4f}")
    print(f"max |g - |g_m|| for m = 2, 3 runs: {dn['duty_orders']['orders_max_abs_dev']:.4f}")
for r in load("orders")["runs"]:
    m, D = r["inputs"]["order"], r["inputs"]["duty"]
    print(f"m={m} D={D:.3f}: g(L) = {r['summary']['g_end']:.5f}   |g_m| = {abs(qpm_fourier_coefficient(m, D)):.5f}")

# %% [markdown]
# * The duty-cycle law is symmetric about $D = 1/2$ and forgiving there: $\sin^2(\pi D)$ is flat to second order, so
#   a few per cent of duty error costs well under 1 % of efficiency. Real PPLN gratings at sub-5 µm periods
#   struggle with domain broadening, which shifts $D$; the efficiency falls slowly until $D$ is far from $1/2$.
# * Even orders vanish at $D = 1/2$ and are maximal at $D = 1/4$; third order at $D = 1/2$ gives $2/(3\pi)$,
#   a factor 9 lower in power than first order, but with a period three times larger, which is the option when the
#   first-order period is too short to pole reliably. At $D = 1/3$ the third order
#   vanishes exactly; at $D = 1/6$ it equals the $D = 1/2$ value.
#
# ## 8. Convergence: cells per wavelength and domain-wall resolution
#
# **Why QPM is resolution hungry.** The leapfrog wavenumber is $k^{(d)} \approx k(1 + (k\Delta z)^2(1 - S^2)/24)$
# with $S = c\Delta t/(n\Delta z)$: an $O(h^2)$ relative error, larger at $2\omega$ than at $\omega$. The coherence
# length depends on the *difference* $k_2 - 2k_1$, a few per cent of $k_2$, so its relative error is the
# wavenumber error multiplied by $k_2/\Delta k$. A grating designed with the physical (Sellmeier) period is then
# detuned on the grid by $\delta\Delta k$ and its efficiency over a length $L$ is roughly
# $|\mathrm{sinc}(\delta\Delta k\, L/2)|$ (Figure 6b, dotted; the solid curve is the exact SVEA sum over the
# finite domains, which the FIT points follow). The requirement on the resolution grows with crystal length:
# $\delta\Delta k \propto h^2$ must stay below $\approx 2x_h/L = 2.8/L$ for less than a 3 dB loss.

# %%
show("06_convergence.png")
cvd = dn.get("convergence", {})
if cvd:
    print(f"L_c error at 20 cpw: {100 * cvd['lc_err_cpw20']:.2f} %;  amplification over the k_2 error: x{cvd['lc_amplification']:.0f};  order {cvd['lc_order']:.2f}")
    for c_, e, w_, gs_ in zip(cvd["conv_cpw"], cvd["conv_err_lattice"], cvd["conv_wall_scale"], cvd["conv_g_sellmeier_rel"]):
        print(f"cpw {c_:4.0f}: FIT vs lattice {e:.1e} (one-wall bound-wave scale {w_:.1e});  Zelmon-period efficiency g/(2/pi) = {gs_:.4f}")
    print(
        f"domain walls, D = 0.1, worst case over 80-125 cells per period: sub-cell {cvd['walls_sub_err_M100']:.1e}, "
        f"staircase {cvd['walls_st_err_M100']:.1e}"
    )

# %% [markdown]
# Panel (c) is the domain-wall resolution study. With a period of exactly $M$ cells (the natural choice for a
# staircased model) and $D = 0.1$, cell-centre sampling rounds every positive domain to a whole number of cells,
# a systematic duty error up to $\Delta z/(2\Lambda)$ and an efficiency error up to $\pi\cot(\pi D)/(2M)$, first
# order in $1/M$. The exact cell averages of `PeriodicPoling` keep the first moment of every domain, leaving an
# $O(M^{-2})$ sampling error. At $D = 1/2$ the first-order term vanishes ($\cot(\pi/2) = 0$), which is why
# staircased first-order QPM at 50 % duty looks deceptively accurate; for $D \neq 1/2$ and for even orders
# (where $\sin(m\pi D)$ is steep at $D = 1/2$) the wall representation matters.
#
# ## 9. Limits & failure modes
#
# * **Undepleted pump.** All theory curves assume $|a_2| \ll |a_1|$. At high conversion use
#   `shg_depleted_efficiency` ($\tanh^2$) for phase-matched growth; the FIT solver itself is not limited (the
#   octant update is the full $\chi^{(2)}$ law), but the tests here are not.
# * **Bound wave.** Each domain wall radiates a backward SH of relative size $\approx 2/((k_2+2k_1)L)$ (about
#   $2\times10^{-3}$ at $10L_c$), absent from SVEA theory; it does not converge away with resolution. The lattice
#   comparison includes it with a causal switch-on model, trusted to 10 % of one wall term.
# * **1D plane waves.** No diffraction, focusing (Boyd-Kleinman), walk-off or waveguide dispersion; Chapter 6 treats
#   thin-film LN waveguides and Chapter 7 QPM in periodic structures.
# * **Material model.** Zelmon's law is for congruent LN at 21 °C; MgO:LN and other temperatures shift $\Lambda$ by
#   up to several per cent. $d_{33}$ is dispersive (Miller's rule); we use its 1064 nm value. Photorefractive and
#   thermal effects, absorption and domain-wall roughness are not modelled.
# * **Grid dispersion.** Design the period from the grid $\Delta k$ when the aim is to validate the solver; for a
#   physical design use enough cells that $|\delta\Delta k|L \ll 1$ (Figure 6b), or correct the material poles for
#   the grid.
# * **Instantaneous $\chi^{(2)}$.** `Chi2Material` requires Kleinman symmetry (energy conservation of an
#   instantaneous response); dispersion of $d$ is not represented.
#
# **Tests** (`tests/test_tut_03_05_qpm_shg.py`): the Sellmeier-pole identity and the $O(h^2)$ grid $L_c$
# (a first-order scheme fails); the FWHM constant and the sub-cell vs staircase Fourier coefficients (no sign flip
# or $\Lambda = 3L_c$ fails); FIT vs lattice within 10 % of one wall's bound-wave term (counting every wall as
# fully on fails); the $(2/\pi)^2$ ratio (the unpoled and
# $\Lambda = 3L_c$ mutants fail the same gate by more than 30 %); the bounded unpoled SH; and the committed Batch
# summaries (tuning curve within 0.01 of the finite-domain lattice sum and width within 2 % of $0.886\Lambda^2/L$,
# duty and orders within 1 % of the square-wave factor, sub-cell walls below $10^{-3}$ and better than staircased
# ones).
#
# ## 10. References
#
# 1. J. A. Armstrong, N. Bloembergen, J. Ducuing, P. S. Pershan, "Interactions between light waves in a nonlinear
#    dielectric," *Phys. Rev.* **127**, 1918 (1962). [doi:10.1103/PhysRev.127.1918](https://doi.org/10.1103/PhysRev.127.1918)
# 2. M. M. Fejer, G. A. Magel, D. H. Jundt, R. L. Byer, "Quasi-phase-matched second harmonic generation: tuning and
#    tolerances," *IEEE J. Quantum Electron.* **28**, 2631 (1992). [doi:10.1109/3.161322](https://doi.org/10.1109/3.161322)
# 3. R. W. Boyd, *Nonlinear Optics*, 4th ed. (Academic Press, 2020), Sec. 2.2 (coupled-wave equations) and 2.4
#    (quasi-phase-matching). [doi:10.1016/C2015-0-05510-1](https://doi.org/10.1016/C2015-0-05510-1)
# 4. D. E. Zelmon, D. L. Small, D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
#    niobate and 5 mol.% magnesium oxide-doped lithium niobate," *J. Opt. Soc. Am. B* **14**, 3319 (1997).
#    [doi:10.1364/JOSAB.14.003319](https://doi.org/10.1364/JOSAB.14.003319) (data via refractiveindex.info,
#    `LiNbO3/Zelmon-e`, CC0).
# 5. I. Shoji, T. Kondo, A. Kitamoto, M. Shirane, R. Ito, "Absolute scale of second-order nonlinear-optical
#    coefficients," *J. Opt. Soc. Am. B* **14**, 2268 (1997). [doi:10.1364/JOSAB.14.002268](https://doi.org/10.1364/JOSAB.14.002268)
