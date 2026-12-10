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
# # Tutorial 3.9 · Second-harmonic generation at a quasi-BIC metasurface
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/qbic_metasurface_shg.ipynb)
#
# **Abstract.** A film of lithium niobate (LN) 610 nm thick is far too thin for phase-matched second-harmonic
# generation (SHG), but a grating on top of it can trap the pump. Hou *et al.* (2026) [1] imprinted slanted TiO$_2$
# wires on x-cut LN: with vertical walls, one guided resonance of the film, TE$_{10}$, is a *symmetry-protected
# bound state in the continuum* (BIC) that a normally incident wave cannot reach. Slanting the walls by
# $\alpha = 5^\circ$ breaks the mirror symmetry and opens a narrow radiation channel (a quasi-BIC, Q of order
# $10^5$); the field it stores drives $P_Z = 2\varepsilon_0 d_{33}E_Z^2$ through the largest coefficient of LN.
# They measured a normalised efficiency of $1.5\times10^{-3}$ cm$^2$/GW with 7 ps pulses. This tutorial is the
# first user of Wakis' public `add_nonlinear_shape` API: the film is a `PolySlab` with the full $3m$
# $\chi^{(2)}$ tensor, the time-domain FIT run produces the second harmonic directly from Maxwell's equations, and
# every step is checked: the BIC and the $Q \propto \alpha^{-2}$ law of the quasi-BIC (Tutorial 7.3), the
# undepleted $P_{2\omega} \propto P_\omega^2$ law, the $\eta \propto Q^2$ and $|E|^4$ detuning laws of temporal
# coupled-mode theory (TCMT), mutations of the tensor, and an independent reciprocity overlap built from two
# *linear* runs. A TCMT bridge from the CW simulation to the ps experiment closes with an honest comparison.
#
# **Prerequisites:** Tutorial 3.2 (coupled-wave SHG, $\chi^{(2)} = 2d$ conventions), Tutorial 3.8 (x-cut LN, $3m$
# tensor, Miller-scaled $d$, Zelmon indices), Tutorial 7.3 (quasi-BICs, $Q \propto \alpha^{-2}$, ring-down $Q$).
#
# ---
#
# ## Learning goals
#
# 1. **Explain** why a symmetry-protected BIC cannot be pumped at normal incidence, and how a slant angle
#    $\alpha$ (or a tilt $\theta$ of the pump) opens it with $Q_\mathrm{rad} \propto 1/\alpha^2$.
# 2. **Reduce** the $3m$ tensor of x-cut LN to the single element that a TE pump on wires along the optic axis can
#    use, and set up the 2D unit cell with `add_nonlinear_shape`.
# 3. **Derive** from TCMT that the CW SH efficiency of a lossless resonator grows as $Q^2$, follows a squared
#    Lorentzian in detuning, and with a non-radiative channel peaks at critical coupling $Q_\mathrm{rad} = Q_\mathrm{nr}$.
# 4. **Validate** the $\chi^{(2)}$ time-domain run against these laws, against mutations of the tensor and the
#    geometry, and against a reciprocity overlap of linear runs.
# 5. **Compare** with the measured device through the pulse and loss factors, and say what the model cannot know.
#
# ![Set-up: slanted TiO2 wires on x-cut LN, TE pump, SH collected in the substrate](figures/01_setup_schematic.png)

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
    os.chdir("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg")

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

import numpy as np  # noqa: E402

try:
    from IPython.display import Image, display
except ImportError:  # plain python

    def display(*_a, **_k):
        """No-op outside a notebook."""

    def Image(*_a, **_k):
        """Placeholder outside a notebook."""


import qbic_analysis as qa  # noqa: E402
import qbic_model as qm  # noqa: E402


def show(name):
    """Display a committed figure if it exists."""
    p = FIG_DIR / name
    if p.exists():
        display(Image(filename=str(p)))
        print(f"FIG: figures/{name}")
    else:
        print(f"SKIP: figures/{name} missing (run make_figures.py)")


S = json.loads((DATA_DIR / "summary.json").read_text())
L = S["linear"]
SH = S["shg"]
EX = S["experiment"]

# %% [markdown]
# ## Contents
#
# 1. [The device](#1.-The-device)
# 2. [One tensor element: the TE problem in x-cut LN](#2.-One-tensor-element:-the-TE-problem-in-x-cut-LN)
# 3. [The unit cell on the FIT grid](#3.-The-unit-cell-on-the-FIT-grid)
# 4. [Linear physics: the BIC and the quasi-BIC](#4.-Linear-physics:-the-BIC-and-the-quasi-BIC)
# 5. [Temporal coupled-mode theory of resonant SHG](#5.-Temporal-coupled-mode-theory-of-resonant-SHG)
# 6. [SHG in the time domain](#6.-SHG-in-the-time-domain)
# 7. [An independent check: the reciprocity overlap](#7.-An-independent-check:-the-reciprocity-overlap)
# 8. [Against the measured device](#8.-Against-the-measured-device)
# 9. [Limits & failure modes](#9.-Limits-&-failure-modes)
# 10. [Reproduce](#10.-Reproduce)
# 11. [References](#11.-References)
#
# ## 1. The device
#
# Hou *et al.* [1] report (Fig. 1c caption): TiO$_2$ nanoparticle-embedded-resin ("nano-PER") wires of width
# $W = 530$ nm and height 510 nm, period $P = 910$ nm, slant angle $\alpha = 5^\circ$, imprinted on a 610 nm x-cut LN
# film on silica, over a 1 mm $\times$ 1 mm area. The wires run along the optic axis $Z$. A TE pump (field along
# the wires) near 1.765 µm couples, at $k_x = 0$, to two guided resonances of the film: TE$_{20}$, a leaky mode with
# $Q$ of a few hundred, and TE$_{10}$, which for $\alpha = 0$ is odd under the mirror $x \to -x$ while the normally
# incident plane wave is even: it is a symmetry-protected BIC [8, 9]. The slant removes the mirror and gives
# TE$_{10}$ a "theoretical Q-factor of about $10^5$". The paper also reports measured Q factors near $10^3$ for
# small tilts $\theta$ (their Fig. 2j), a ps laser of $Q_\mathrm{laser} = 1400$-$2200$, 7 ps pulses at 50 MHz, and the
# maximum normalised SH efficiency
#
# $$ \eta_{I,\mathrm{norm}} = \frac{\langle P_{2\omega}\rangle}{\langle P_\omega\rangle\,I_\mathrm{peak}} \approx 1.5\times10^{-3}\ \mathrm{cm^2/GW}, $$
#
# reached around $\theta \approx 1^\circ$, where the q-BIC linewidth matches the laser's. Their simulations used
# $d_{33} = -27$ pm/V, $d_{31} = -4.3$ pm/V, $d_{22} = 2.1$ pm/V.
#
# **What the paper does not give** and this model must assume: the nano-PER index (inferred in Section 4), the
# BOX thickness under the film (semi-infinite silica here), and the SI's details of how $I_\mathrm{peak}$ was
# defined (Section 8 brackets the spatial factor).
#
# ## 2. One tensor element: the TE problem in x-cut LN
#
# Grid frame: $x$ across the wires (crystal $-Y$), $y$ the film normal (crystal $X$), $z$ along the wires
# (crystal $Z$). The TE pump has only $E_z$ (with $H_x, H_y$); the unit cell is invariant along $z$. In the $3m$
# tensor ($d_{15} = d_{31}$, $d_{16} = d_{21} = -d_{22}$, $d_{22}$, $d_{31} = d_{32}$, $d_{33}$), $E_Z$ alone gives
# $P_X = d_{15}E_XE_Z\cdot 2 = 0$, $P_Y = 2d_{24}E_YE_Z = 0$ and $P_Z = \varepsilon_0\,2d_{33}E_Z^2$: **only $d_{33}$
# acts, and the second harmonic is TE as well.** The whole problem is scalar at both frequencies, which is why a
# 2D cell is exact (for infinite wires) and why the SH is linearly polarised along the wires, as Hou *et al.*
# measured ($S_3/S_0 \approx 0$ under TE pumping, their Fig. 4c). The test file checks the rotated tensor, and a
# time-domain run with $d_{31} = d_{22} = 0$ must reproduce the full-tensor SH while $d_{33} = 0$ must kill it
# (Section 6).
#
# Materials (as in Tutorial 3.8): Zelmon congruent LN [3], Malitson silica [4], $d_{33}$ from Schiek & Pertsch [5]
# Miller-scaled from 1.52 µm, $d_{31}$ from Shoji *et al.* [6]. The permittivities are evaluated at 1765 nm and
# used at both frequencies (Limits).

# %%
d = qm.d_pm_V()
eps = qm.eps_materials()
print(f"n_e = {np.sqrt(eps['ln_e']):.4f}, n_o = {np.sqrt(eps['ln_o']):.4f}, n_SiO2 = {np.sqrt(eps['sio2']):.4f} at 1765 nm")
print(f"d33 = {d['d33']:.2f} pm/V (Schiek 2012, Miller-moved to 1765 nm); d31 = {d['d31']:.2f}; d22 = {d['d22']:.2f}")
print(f"paper's d33 = {abs(qm.D_PAPER_PM_V['d33']):.0f} pm/V -> eta ratio (27/d33)^2 = {(27 / d['d33']) ** 2:.2f}")
from wakis.chi2 import rotate_chi2  # noqa: E402

chi = rotate_chi2(qm.chi2_crystal(d["d33"], d["d31"], d["d22"]), qm.R_GRID)
print("chi_zzz, chi_xzz, chi_yzz [pm/V]:", np.round(1e12 * chi[[2, 0, 1], 2, 2], 3))

# %% [markdown]
# ## 3. The unit cell on the FIT grid
#
# `qm.build` makes a `SolverFIT3D` one period wide (periodic in $x$), one cell thick along the wires (periodic in
# $z$) and CPML-terminated above and below. Silica and the wires are `PolySlab` polygons in the $x$-$y$ plane
# extruded along $z$ and written with `assign_materials`; the LN film is a `PolySlab` placed with the public API
#
# ```python
# mat = Chi2Material(eps_inf=[n_o**2, n_o**2, n_e**2], chi2_m_per_V=chi2_3m, rotation=R_GRID, stencil="octant")
# solver.add_nonlinear_shape(mat, ln_polyslab)
# ```
#
# which computes each cell's LN fill with the same sub-cell rule as `assign_materials` and hands the cells to the
# octant $\chi^{(2)}$ stencil. Being the first real user of this API turned up four things, all handled here and
# reported:
#
# 1. **A full-period `PolySlab` was half filled at the periodic boundary** (a bug in
#    `wakis.templates.shapes._periodic_fill`, fixed in this tutorial's branch): a solid exactly one period wide
#    dropped its periodic images in $x$ and $y$, so the column of cells straddling the boundary got fill 1/2. Any
#    film or slab in a periodic metasurface cell was affected, in `assign_materials` and `add_nonlinear_shape` alike.
# 2. **Touching solids and interface edges.** `assign_materials` paints each solid over the value already on an
#    edge; an LN/TiO$_2$ interface edge painted LN-after-wire therefore averages LN with an edge that already holds
#    half air, and the octant stencil (`eps_bg=None`) mixes LN with whatever is on the edge. Both are first-order
#    errors at every material-material interface. The fix here: extend the neighbours (silica, the wire) half-way
#    into the film before the film is placed, so each interface edge mixes LN with the *pure* neighbour.
# 3. **Linear and $\chi^{(2)}$ builds must agree.** With nodes on both film interfaces and one $y$ step across
#    them, the linear build (LN painted) and the $\chi^{(2)}$ build (LN placed by the octant stencil) give the same
#    permittivity on every LN edge to round-off (tested), so the resonance found by a cheap linear ring-down is the
#    resonance the expensive $\chi^{(2)}$ run is pumped at. Before these fixes the two disagreed by 9 nm at 10 cpw,
#    about sixty linewidths of a $Q = 10^4$ resonance.
#
# The grid is counted in cells per wavelength in the highest-index material at the pump (LN $n_o$): 20 cpw gives
# a 39.6 nm step, 23 cells per period; the 45 nm horizontal offset of the 5° slant is about one cell and is
# represented through the sub-cell fill (Figure 2). Each $\chi^{(2)}$ run uses a time step lowered to an integer
# fraction of the pump period, so that windowed DFTs over whole periods separate $\omega$ and $2\omega$ exactly: the
# SH field is about $10^{-4}$ of the pump field and any leakage would swamp it.
#
# 4. **The resonance moves with the time step.** FIT's leapfrog has an $O((\omega\Delta t)^2)$ temporal dispersion,
#    so lowering $\Delta t$ by ~1 % to sync it with the pump period moves the q-BIC by $3.3\times10^{-6}$ (relative,
#    20 cpw): 0.7 half-widths at $\alpha = 7^\circ$, 1.4 at $5^\circ$. A first set of $\chi^{(2)}$ runs pumped at the
#    ring-down frequency of the *unsynced* grid came out 40 % low at $\alpha = 7^\circ$ (TCMT: a factor
#    $1/(1+\delta^2)^2$, which would have been 9x at $5^\circ$); the outlier in $\eta/Q^2$ was the bug report;
#    `qm.retune` now repeats the ring-down on the exact operator of each CW run.

# %%
show("02_mesh_permittivity.png")

# %% [markdown]
# ## 4. Linear physics: the BIC and the quasi-BIC
#
# **Ring-down.** `qm.run_ringdown` kicks the film with a short line current placed off every symmetry plane, lets
# the cell ring, and fits the probe signals with harminv (`wakis.resonances`). At $\alpha = 0$ the TE$_{10}$ line
# has a "Q" of order $10^{12}$, set only by the length of the record: it does not radiate at all. The TE$_{20}$
# leaky mode sits a few nanometres to the blue with $Q$ of a few hundred, as in the paper's simulation.
#
# **Inferring $n_{PER}$.** The nano-PER index is not reported. We place the $\alpha = 0$ BIC at the wavelength of
# the paper's own band diagram (Fig. 1d, 1765 nm read from the plot) by a sweep of $n_{PER}$ (Batch job
# `tut39-linear`); the TE$_{20}$ position and $Q$, and the q-BIC $Q$ at 5°, are then predictions, compared with
# the paper's simulation below. Nothing in this step looks at the measured SHG or the measured $Q$.

# %%
cal = L["calib"]
print(" n_PER   lambda_TE10 [nm]   lambda_TE20 [nm]   Q_TE20")
for r in cal["rows"]:
    print(f" {r['n_per']:.2f}   {r['lam_te10_nm']:9.2f}        {r['lam_te20_nm']:9.2f}      {r['q_te20']:6.0f}")
print(f"inferred n_PER = {cal['n_per_star']:.3f} (BIC at {qm.LAM_TE10_BIC_PAPER_NM:.0f} nm)")
qal = L["q_alpha"]
print("\nalpha [deg]  Q(TE10), 20 cpw")
for a, q in zip(qal["alpha_deg"], qal["Q"]):
    print(f"  {a:5.1f}   {q:10.4g}")
print(f"power-law slope d ln Q / d ln alpha (alpha <= 10 deg) = {qal['slope_alpha_le_10']:.3f}; Q0 = Q sin^2(alpha) = {qal['Q0_sin2']:.1f}")
print(f"Q at the fabricated 5 deg: {qal['Q_at_5deg']:.3g}  (paper's simulation: 'about 1e5')")


# %% [markdown]
# The inferred $n_{PER} = 1.57$ is low for a TiO$_2$-loaded resin but within the range of nanoparticle-in-resin
# composites; it should be read as an *effective* parameter of this model, because (i) the BIC wavelength moves
# only ~0.3 nm per 0.01 of $n_{PER}$, so the inference is weak, and (ii) it also absorbs the 20-cpw discretisation
# shift of the band (below) and any difference between the paper's LN index model and Zelmon's. With it, the leaky
# TE$_{20}$ sits 3.6 nm to the blue with $Q \approx 860$ (the paper's band diagram: about 8 nm, simulated $Q$ of a
# few hundred to $10^3$).
#
# **The quasi-BIC law.** Figure 3b: over $\alpha = 2.5$-$28^\circ$ the ring-down $Q$ follows
# $Q = Q_0/\sin^2\alpha$ (the perturbative law of Koshelev *et al.* [2], measured in Tutorial 7.3 for a dimer grating),
# with a free-fit slope close to $-2$. At the fabricated $\alpha = 5^\circ$ the model gives $Q = 2.2\times10^5$; the
# paper's simulation says "about $10^5$" (their Fig. 1e, log scale): the same order of magnitude, with our
# lower-contrast nano-PER and the narrower TE$_{10}$-TE$_{20}$ gap both acting on $Q_0$.
#
# **Convergence** (Figure 3c, $\alpha = 0, 5, 10^\circ$ at 10-40 cpw). The resonance wavelength converges at second
# order (the shifts between successive grids fall by $\approx 3.8$ from 20→40 to 30→40, the $h^2$ ratio is 3.86);
# 20 cpw sits 2.9 nm above the 40-cpw value, which the $n_{PER}$ inference absorbs. $Q$ at 20 cpw is within 0.5 %
# (5°) and 3.3 % (10°) of 40 cpw. At 10 cpw the 45 nm slant offset is half a cell and $Q(5^\circ)$ is wrong by a
# factor 2: the asymmetry that opens the BIC must be resolved, which is the real resolution requirement here.

# %%
cv = L["convergence"]
for key in ("a0", "a5", "a10"):
    print(key, "cpw:", cv[key]["cpw"], "lambda [nm]:", np.round(cv[key]["lam_nm"], 3).tolist())
    if key != "a0":
        print("     Q:", [f"{q:.4g}" for q in cv[key]["Q"]])
show("03_bic_calibration_q_alpha_convergence.png")

# %% [markdown]
# **Oblique incidence.** Tilting the pump by $\theta$ (Bloch $k_x$, complex fields, linear runs) also breaks the
# symmetry. Because TE$_{10}$ and the leaky TE$_{20}$ are only a few nanometres apart, the in-plane wavevector mixes
# them (Figure 4b): the q-BIC's $Q$ falls from $2.2\times10^5$ at normal incidence to $8\times10^3$ at $0.1^\circ$ and
# $\approx 1.9\times10^3$ at $1^\circ$, and the two branches converge to a common $Q$ of order $2\times10^3$ as they
# become equal mixtures. The $V$/$\Lambda$-shaped dispersion of the two branches is the one the paper measured
# (their Figs. 1d, 2a-b). The model's q-BIC $Q$ at $\theta \approx 1^\circ$ falls inside the ps laser's
# $Q = 1400$-$2200$, which is where Hou *et al.* found their SHG maximum: the model reproduces the operating point
# from geometry alone.
#
# **Spectra.** Figure 4a: at $\alpha = 0$ the zero-order transmission shows only the broad TE$_{20}$ dip; the BIC is
# invisible. With $\alpha = 10^\circ$ and $20^\circ$ a narrow line appears at the TE$_{10}$ wavelength, too narrow
# for the 0.09 nm sampling of the broadband run. Re-run with a window of $\pm12$ linewidths (Figure 4b, Batch job
# `tut39-zoom`), each line is a clean Fano profile, and the $Q$ of Tutorial 7.3's Fano fit (Koshelev Eq. 1)
# agrees with the ring-down $Q$ within 0.4 % at $\alpha = 14, 20, 28^\circ$: two independent linear measurements of
# the same quasi-BIC. (At $28^\circ$ the window also contains the TE$_{20}$ dip; the fit is restricted to
# $\pm4$ linewidths.)

# %%
th = L["q_theta_a5"]
print("theta [deg]  lambda_TE10 [nm]   Q_TE10     lambda_TE20 [nm]  Q_TE20")
for t, l1, q1, l2, q2 in zip(th["theta_deg"], th["lam_nm"], th["Q"], th["lam_te20_nm"], th["Q_te20"]):
    print(f"  {t:4.1f}      {l1:9.2f}      {q1:9.4g}     {l2:9.2f}     {q2:7.0f}")
for k, v in L["fano"].items():
    print(f"{k}: Q_Fano = {v['Q_fano']:.5g}, Q_ring-down = {v['Q_ringdown']:.5g} ({100 * v['rel_diff']:+.2f} %)")
show("04_spectra_and_oblique_q.png")

# %% [markdown]
# ## 5. Temporal coupled-mode theory of resonant SHG
#
# Let $a(t)$ be the amplitude of the q-BIC, normalised so that $|a|^2$ is the stored energy per unit cell, with
# resonance $\omega_0$, radiative rate $\gamma_r = \omega_0/(2Q_r)$ and non-radiative rate
# $\gamma_{nr} = \omega_0/(2Q_{nr})$ (absorption, scattering by disorder). A plane wave of power $|s|^2$ per cell
# drives it through a coupling $\kappa$ (Fan, Suh & Joannopoulos [7]):
#
# $$ \frac{da}{dt} = (i\omega_0 - \gamma_r - \gamma_{nr})\,a + \kappa\,s, \qquad |\kappa|^2 = 2\gamma_r\,f_\mathrm{in}, $$
#
# where $f_\mathrm{in}$ is the fraction of the radiation that leaves through the input port (1/2 for a mode that
# radiates equally up and down; energy conservation and time reversal fix $|\kappa|^2$ given $\gamma_r$). For a
# CW pump at $\omega$, with $\delta = \omega - \omega_0$ and $\gamma = \gamma_r + \gamma_{nr}$,
#
# $$ |a|^2 = \frac{2\gamma_r f_\mathrm{in}}{\delta^2 + \gamma^2}\,|s|^2 . $$
#
# The SH is not resonant (no mode of the structure sits at $2\omega_0$ within its linewidth), so the radiated SH
# power is the undepleted overlap of $P_{NL} \propto a^2$ with the outgoing $2\omega$ field: $P_{2\omega} = \beta|a|^4$
# with $\beta$ fixed by the mode shape and $d_{33}$, independent of $Q$. Hence
#
# $$ \eta \equiv \frac{I_{2\omega}}{I_\omega^2} \propto \frac{\gamma_r^2}{(\delta^2+\gamma^2)^2}
#    \;\Rightarrow\; \eta(\delta) = \frac{\eta(0)}{\left(1 + \delta^2/\gamma^2\right)^2}, \qquad
#    \eta(0) = A\,Q_r^2 \left(\frac{Q_{nr}}{Q_r + Q_{nr}}\right)^4 . $$
#
# Three falsifiable consequences, each tested below with the $\chi^{(2)}$ time-domain run:
#
# 1. $P_{2\omega} \propto P_\omega^2$ (slope 2) as long as the pump is not depleted;
# 2. without loss, $\eta(0) = A Q_r^2$: halving $\alpha$ quadruples $Q_r$ and multiplies $\eta$ by 16, the
#    quasi-BIC version of "field enhancement squared, squared";
# 3. the detuning line shape is a *squared* Lorentzian, half maximum at $\delta = \gamma\sqrt{\sqrt2 - 1} = 0.644\,\gamma$.
#
# With loss, $\eta(0)$ as a function of $Q_r$ has $d\ln\eta/d\ln Q_r = 2 - 4Q_r/(Q_r + Q_{nr})$, which vanishes at
# **critical coupling** $Q_r = Q_{nr}$, where $\eta_\mathrm{max} = A\,Q_{nr}^2/16$. A higher-$Q$ quasi-BIC is only
# better while the structure's own losses do not dominate: in the fabricated sample, that loss (and the angular
# spread of the beam) sets the useful Q, not the slant angle. $A$ itself depends weakly on $\alpha$ through the
# mode shape; the FIT sweep below measures how weakly.

# %% [markdown]
# ## 6. SHG in the time domain
#
# `qm.run_cw` drives the cell with a CW sheet current at the q-BIC frequency found by `qm.retune` (a ring-down on
# the CW run's own time step, Section 3), ramps it on smoothly, waits $7\tau$ ($\tau = Q/\omega_0$, the field settles to $e^{-7} \approx 10^{-3}$), and then
# takes windowed DFTs at $\omega$ and $2\omega$ over 40 pump periods: `DiffractionMonitor`s in the air (between
# structure and source) and in the substrate return the zero-order power in each direction, the $\pm1$ orders
# (which propagate at $2\omega$: at about 42° in silica and 76° in air) come from the Fourier series of the stored
# $E_z(x, y)$ rows, and the whole plane is kept for the overlap check. For $\alpha \leq 7^\circ$ ($Q \geq 10^5$)
# seven photon lifetimes are $1.7\times10^7$ steps, too many for the implicit $\chi^{(2)}$ step (0.6-2 ms per step):
# these runs are *warm-started*, linear up to the pump steady state, then $\chi^{(2)}$ is attached with
# `add_nonlinear_shape` for 400 periods (the SH is not resonant and settles quickly; undepleted, the pump does not
# notice). At $\alpha = 10^\circ$ the warm start reproduces the full run within 0.6 % in SH intensity. The pump intensity is $I_\omega \approx 1.3$ kW/cm$^2$
# ($E_\mathrm{inc} = 10^5$ V/m), the order of the experiment's 3.64 kW/cm$^2$ peak. One Batch job per case
# (`tut39-shg3-*`, 19 jobs). The efficiency is
#
# $$ \eta = \frac{I_{2\omega}^{(0)}}{I_\omega^2}\quad[\mathrm{m^2/W}], $$
#
# with $I_{2\omega}^{(0)}$ the zero-order SH intensity transmitted into the substrate: the paper collects the SH on
# the substrate side with a low-NA lens, and at $2\omega$ the $\pm1$ orders leave the substrate at about 42° and
# would miss it.

# %%
runs = SH["runs"]
print("case          alpha   Q        I_inc [kW/cm2]  eta_sub0 [cm2/GW]  eta_air0 [cm2/GW]  eta_sub(all) [cm2/GW]  us/step")
for k in ("a5", "a7", "a10", "a14", "a20", "a0"):
    r = runs[k]
    print(
        f"{k:12s} {r['alpha_deg']:5.1f}  {r['q']:9.3g}  {r['I_inc_W_m2'] * 1e-7:8.3f}     "
        f"{r['eta_sub0_m2_W'] * qa.M2_PER_W_TO_CM2_PER_GW:10.3g}        {r['eta_air0_m2_W'] * qa.M2_PER_W_TO_CM2_PER_GW:10.3g}"
        f"          {r['eta_sub_all_m2_W'] * qa.M2_PER_W_TO_CM2_PER_GW:10.3g}       {r['us_per_step']:.0f}"
    )
ev, pw, det, mu = SH["eta_vs_q"], SH["power_law"], SH["detuning"], SH["mutations"]
print(f"\npower law I_2w ~ I_w^p: p = {pw['slope']:.5f}")
print(f"eta ~ Q^p over alpha = 5..20 deg: p = {ev['slope']:.3f}; A = eta/Q^2 = {ev['A_mean_m2_W']:.3g} m^2/W")
print("A per case [m^2/W]:", [f"{e / q**2:.3g}" for e, q in zip(ev["eta_m2_W"], ev["Q"])])
print(f"warm start vs full chi2 run at 10 deg: {runs['a10_warm']['I_sh_sub0_W_m2'] / runs['a10']['I_sh_sub0_W_m2']:.4f}")
print(f"detuning: max |eta/eta0 - (U/U0)^2| / (U/U0)^2 = {det['eta_over_U2_max_dev']:.3f};"
      f" pump line centre {det['U_lorentz_center_hwhm']:+.4f} HWHM, width {det['U_lorentz_width_hwhm']:.3f} x ring-down;"
      f" vs single-pole TCMT max |dev| = {det['max_abs_dev']:.3f}")
for k, v in mu.items():
    print(f"mutation {k:14s}: I_2w / I_2w(a10) = {v:.3g}")
show("05_pump_and_sh_fields.png")
show("06_shg_laws_and_mutations.png")

# %% [markdown]
# **What the runs show** (Figures 5, 6):
#
# * At $\alpha = 10^\circ$ the pump field in the film reaches 150 times the incident field; the SH field is a
#   standing pattern in the film that radiates into both half spaces and into the $\pm1$ orders. The zero-order
#   substrate SH is 56-71 % of all the SH radiated into the substrate and 29-31 % of the total.
# * $I_{2\omega} \propto I_\omega^{2.0000}$ over two decades of pump: the implicit $\chi^{(2)}$ solve is exact to the
#   undepleted order.
# * $\eta \propto Q^{1.97}$ from $Q = 1.3\times10^4$ ($20^\circ$) to $2.2\times10^5$ ($5^\circ$): every halving of $\alpha$
#   multiplies $\eta$ by ~16. The overlap factor $A = \eta/Q^2 \approx 6\times10^{-23}$ m$^2$/W varies by 11 % over the
#   range (the mode shape changes slightly with the slant).
# * Detuning: the SH follows the square of the pump energy in the film, $(U/U_0)^2$, within 5 % at every detuning:
#   the $|E|^4$ law. The pump line itself is centred on the retuned resonance (0.001 half width) but **11 % broader**
#   than the ring-down linewidth, which is why the single-pole curve with the ring-down $Q$ misses by up to 0.10 near
#   the top. The same broadening (7 %, with a 0.2 half-width offset) appears in linear runs at 10 cpw and $\alpha = 28^\circ$, so it is not a
#   $\chi^{(2)}$ effect; its origin (e.g. the drive coupling through the nearby TE$_{20}$ continuum) is an open
#   question of this tutorial. The ring-down $Q$ agrees with the transmission Fano $Q$ to 0.4 %.
# * Mutations: $d_{31} = d_{22} = 0$ leaves the SH unchanged to round-off; $d_{33} = 0$ or $d = 0$ drops it by
#   $3\times10^{-8}$ (the numerical floor); the true BIC ($\alpha = 0$, pumped at its frequency) gives only the
#   non-resonant film background, $2.5\times10^{-6}$ of the q-BIC value at $10^\circ$.

# %% [markdown]
# ## 7. An independent check: the reciprocity overlap
#
# The time-domain run couples $E_z(\omega)$ to $P_z(2\omega)$ inside the nonlinear stepper (octant stencil, implicit
# solve). The same SH field follows from two *linear* runs and Lorentz reciprocity, without the nonlinear code:
#
# * run **lin**: the linear cell pumped at $\omega$, giving the phasor $E_\omega(x, y)$ on every $E_z$ edge;
# * run **rec**: the linear cell driven at $2\omega$ by a uniform sheet current $K$ lying *on the monitor plane*
#   $y_m$, giving $G(x, y) = E_K(x, y)/K$.
#
# With $E(t) = \mathrm{Re}[E e^{+i\omega t}]$, the SH polarisation is $P_z(2\omega) = \varepsilon_0\chi_{zzz}E_\omega^2/2$ and the
# equivalent current $J_{NL} = 2i\omega P_z$. Reciprocity, $\int J_{NL}E_K\,dV = \int K\,E_{2\omega}\,dV$, with $K$
# uniform over the period gives the zero-order SH field on the plane:
#
# $$ \langle E_{2\omega}\rangle_x(y_m) = \frac{1}{P}\sum_\text{LN edges} J_{NL}\,G\;f_e\,\Delta x\,\Delta y , $$
#
# with $f_e$ the LN fraction of each edge's dual cell (1/2 on the two film interfaces). The source phasor of the
# reciprocal run is taken at the time level at which Wakis injects the current, $t + \Delta t/2$; using $t + \Delta t$
# would put a phase error of $\pi f\Delta t$ on the result (one of the mutations of the test file). The two
# discretisations of the nonlinear source differ at $O(h)$ (octant corner averages of $E^2$ vs edge-local $E^2$),
# so the agreement should improve with resolution.


# %%
ov = SH["overlap"]
print("case   plane     |E_TD|/|E_overlap|   phase diff [rad]   I_TD(row) [W/m2]  I_TD(monitor) [W/m2]")
for case in ("a5", "a7", "a10", "a14", "a20", "a0"):
    if case in ov and "error" not in ov[case]:
        for key in ("y_trans", "y_refl"):
            o = ov[case][key]
            print(f"{case:5s}  {key:8s}  {o['ratio_abs']:12.5f}      {o['phase_diff_rad']:+10.5f}       {o['I_td_row_W_m2']:10.4g}      {o['I_td_monitor_W_m2']:10.4g}")
        print(f"       pump field chi2 run vs linear run: rel. diff {ov[case]['pump_field_rel_diff']:.2e}")
show("07_td_vs_overlap.png")

# %% [markdown]
# At 20 cpw the two routes agree to 0.2-0.5 % in amplitude and better than 7 mrad in phase on both planes, for
# every slant angle including the non-resonant BIC case (Figure 7), against 9 % at 10 cpw (the solver-layer test).
# The $\chi^{(2)}$ pump field equals the linear pump field to $4\times10^{-4}$ or better (undepleted). This is the
# check that the octant $\chi^{(2)}$ stencil, the `add_nonlinear_shape` placement and the time-level bookkeeping of
# the nonlinear stepper implement $P = \varepsilon_0\chi^{(2)}E^2$ with the right factor and phase: a missing 1/2, a
# wrong tensor element or a half-step error in the source would each show up here at the 10-100 % level.

# %% [markdown]
# ## 8. Against the measured device
#
# The simulation gives a CW, lossless, infinite-array efficiency at normal incidence, $\eta = A\,Q_r^2$. The
# experiment reports $\eta_{I,\mathrm{norm}} = \langle P_{2\omega}\rangle/(\langle P_\omega\rangle I_\mathrm{peak})$ with
# 7 ps pulses, maximised over the tilt $\theta$ near 1°, on a finite, imperfect sample. Three factors connect them:
#
# 1. **Pulses.** For a flat-top beam and a pulse much longer than the photon lifetime $Q/\omega_0$,
#    $\langle P_{2\omega}\rangle/\langle P_\omega\rangle = \eta\,\int I^2dt/\int I\,dt = \eta\,I_\mathrm{peak}/\sqrt2$ for a Gaussian
#    pulse. When the lifetime approaches the pulse the mode cannot follow it; `qa.tcmt_pulse_factor` integrates the
#    TCMT equation through a transform-limited 7 ps pulse (a Gaussian beam profile with $I_\mathrm{peak}$ on axis
#    would add another factor 1/2, not included: the paper's beam definition is in its SI).
# 2. **Which Q.** Tilting the pump by $\theta$ opens the BIC the way $\alpha$ does (Figure 4b): at $\theta \approx 1^\circ$
#    the model's radiative Q is of order $10^4$ and the q-BIC is pumped at an operating point we did not simulate in
#    $\chi^{(2)}$ (oblique incidence needs complex fields). We assume the overlap factor $A$ found from the $\alpha$
#    sweep holds when the symmetry is broken by $\theta$; across $\alpha = 5$-$20^\circ$ it is constant to the
#    accuracy shown in Section 6.
# 3. **Loss.** The measured linewidths stay near $Q \approx 10^3$ for $\theta \lesssim 0.4^\circ$, where the model's
#    radiative Q exceeds $10^5$: disorder, finite size, beam divergence and absorption act as a non-radiative channel
#    $Q_{nr}$ of order $10^3$-$10^4$. TCMT then caps $\eta$ at critical coupling.
#
# Figure 8 shows the resulting $\eta_{I,\mathrm{norm}}(Q_r)$ for $Q_{nr} = \infty$, $10^4$ and $3\times10^3$.

# %%
print(f"A = eta/Q^2 = {EX['A_m2_W']:.3g} m^2/W; f0 = {EX['f0_hz']:.5e} Hz")
for k, v in EX["cases"].items():
    print(f"Q_nr = {k:>6s}: max eta_I,norm = {v['max']:.3g} cm^2/GW at Q_rad = {v['Q_rad_at_max']:.3g}")
print(f"measured: {EX['measured_cm2_GW']:.3g} cm^2/GW;  their d33 (27 pm/V) vs ours: factor {EX['d33_ratio_paper_sq']:.2f} in eta")
show("08_vs_experiment.png")

# %% [markdown]
# **Reading Figure 8.** Without any non-radiative loss the model gives $\eta_{I,\mathrm{norm}} = 0.8\times10^{-3}$ cm$^2$/GW
# at its own $\theta = 1^\circ$ operating point ($Q = 1.9\times10^3$, inside the laser's $Q$ range) and at most
# $1.7\times10^{-3}$ cm$^2$/GW (at $Q \approx 7\times10^3$, $\theta \approx 0.1^\circ$); Hou *et al.* measured
# $1.5\times10^{-3}$ cm$^2$/GW near $\theta = 1^\circ$. Factors that move the prediction, none of which is fitted:
#
# | factor | effect on $\eta_{I,\mathrm{norm}}$ |
# |---|---|
# | their $d_{33} = 27$ pm/V instead of our 20.0 pm/V (Schiek, Miller-scaled) | x1.8 |
# | Gaussian beam, $I_\mathrm{peak}$ on axis (vs flat top) | x0.5 |
# | non-radiative $Q_{nr} = 10^4$ / $3\times10^3$ (disorder, finite array, divergence) | x0.57 / x0.19 at $Q_r = 1.9\times10^3$ |
# | overlap factor $A$ at $\theta \neq 0$ (TE$_{10}$/TE$_{20}$ hybrid) instead of the $\alpha$-sweep value | unknown, not simulated |
# | chirped pulses (4 cm$^{-1}$ linewidth vs 2.1 cm$^{-1}$ transform limit) | lowers the pulse factor |
#
# The honest statement is therefore: **the FIT model with cited material data and the paper's geometry predicts the
# measured efficiency to within the factor of ~2-5 that these unknowns span, and places the optimum where the
# experiment found it** ($Q \approx Q_\mathrm{laser}$ at $\theta \approx 1^\circ$). It does not validate $\eta$ to better
# than that, and the measured value lying near the *lossless* curve suggests that either the sample's $Q_{nr}$ is
# high ($\gtrsim 10^4$) or one of the factors above (most likely $d_{33}$) is larger than ours.

# %% [markdown]
# ## 9. Limits & failure modes
#
# * **Unreported inputs.** The TiO$_2$ nano-PER index is not in the paper; $n_{PER}$ was inferred from the band
#   position of the paper's own simulation (Fig. 1d, read to about $\pm3$ nm). Because the BIC wavelength moves only
#   ~0.05 nm per 0.001 of $n_{PER}$, this inference is weak and absorbs any difference between our LN index model
#   (Zelmon congruent) and theirs; the q-BIC $Q$ and $\eta$ depend on $n_{PER}$ through the grating contrast.
#   The BOX thickness under the film is not reported either: the substrate is semi-infinite silica here, so
#   Fabry-Perot fringes of a finite BOX on silicon are absent.
# * **Non-dispersive materials.** Each material has its pump-band permittivity at both $\omega$ and $2\omega$
#   (`Chi2Material` with `eps_inf` only). At the SH, LN's $n_e$ is about 0.04 higher than at the pump; this
#   changes the SH outcoupling (non-resonant) by a few per cent, not the resonant enhancement. Adding Lorentz
#   poles to `Chi2Material` would remove the approximation.
# * **2D cell, CW pump.** The wires are infinite and the array is infinite. The measured device is 1 mm wide, the
#   pump is a ~1 mm beam with a finite angular spread, and the pulses are 7 ps long: finite size and divergence
#   cap the usable $Q$ (the paper's measured Q factors stay near $10^3$ where the simulated ones reach $10^5$).
#   These enter here only through $Q_{nr}$ in TCMT, a parameter we do not know.
# * **Normal incidence only for $\chi^{(2)}$.** The nonlinear stepper needs real fields, so Bloch-periodic
#   (oblique) $\chi^{(2)}$ runs are not available; the oblique $Q(\theta)$ curve is linear, and the experiment's
#   optimum (pumped at $\theta \approx 1^\circ$) is reached through TCMT, assuming the q-BIC's overlap factor $A$
#   is the same whether the symmetry is broken by $\alpha$ or by $\theta$.
# * **Undepleted, instantaneous $\chi^{(2)}$.** At the intensities of the experiment ($\sim$kW/cm$^2$) the SH is
#   $10^{-8}$ of the pump; depletion, cascaded $\chi^{(3)}$, photorefraction and heating (the "nonideal scaling" of
#   CW-pumped LN metasurfaces) are outside the model.
# * **Resolution.** 20 cells per pump wavelength in LN is 10 per SH wavelength. The linear $Q$ and the SH
#   overlap converge as shown in Sections 4 and 7; the absolute $\eta$ carries the remaining few-per-cent error.

# %% [markdown]
# ## 10. Reproduce
#
# All simulations ran on Google Cloud Batch (single-threaded 2D cells, one process per core):
#
# ```bash
# T=tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg
# bin/batch-run tut39-linear WT $T/data --machine n2-standard-16 -- bash -c "cd $T && python run_studies.py --group calib_linear --jobs 16"
# bin/batch-run tut39-shg-a10 WT $T/data/shg --machine n2-standard-4 -- bash -c "cd $T && python run_studies.py --group shg --case a10 --n-per 1.57 --jobs 4"
# # ... one job per case in run_studies.shg_cases; then locally:
# python $T/summarize.py && python $T/make_figures.py
# ```
#
# ## 11. References
#
# 1. Y. Hou, Y. Luan, Y. Fan, A. Nardi, A. Zilli, B. Du, J. Shao, M. Finazzi, C. Wang, L. Zhang, M. Celebrano,
#    "Efficient and tunable narrowband second-harmonic generation by a large-area etchless lithium niobate
#    metasurface," Laser Photonics Rev. 20, e71456 (2026), doi:10.1002/lpor.71456 (open access, CC BY 4.0;
#    arXiv:2602.00830).
# 2. K. Koshelev, S. Lepeshov, M. Liu, A. Bogdanov, Y. Kivshar, "Asymmetric metasurfaces with high-Q resonances
#    governed by bound states in the continuum," Phys. Rev. Lett. 121, 193903 (2018), doi:10.1103/PhysRevLett.121.193903.
# 3. D. E. Zelmon, D. L. Small, D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
#    niobate and 5 mol.% magnesium oxide-doped lithium niobate," J. Opt. Soc. Am. B 14, 3319 (1997),
#    doi:10.1364/JOSAB.14.003319.
# 4. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," J. Opt. Soc. Am. 55, 1205
#    (1965), doi:10.1364/JOSA.55.001205.
# 5. R. Schiek, T. Pertsch, "Absolute measurement of the quadratic nonlinear susceptibility of lithium niobate in
#    waveguides," Opt. Mater. Express 2, 126 (2012), doi:10.1364/OME.2.000126.
# 6. I. Shoji, T. Kondo, A. Kitamoto, M. Shirane, R. Ito, "Absolute scale of second-order nonlinear-optical
#    coefficients," J. Opt. Soc. Am. B 14, 2268 (1997), doi:10.1364/JOSAB.14.002268.
# 7. S. Fan, W. Suh, J. D. Joannopoulos, "Temporal coupled-mode theory for the Fano resonance in optical
#    resonators," J. Opt. Soc. Am. A 20, 569 (2003), doi:10.1364/JOSAA.20.000569.
# 8. C. W. Hsu, B. Zhen, A. D. Stone, J. D. Joannopoulos, M. Soljačić, "Bound states in the continuum," Nat. Rev.
#    Mater. 1, 16048 (2016), doi:10.1038/natrevmats.2016.48.
# 9. B. Zhen, C. W. Hsu, L. Lu, A. D. Stone, M. Soljačić, "Topological nature of optical bound states in the
#    continuum," Phys. Rev. Lett. 113, 257401 (2014), doi:10.1103/PhysRevLett.113.257401.
# 10. C. Kottke, A. Farjadpour, S. G. Johnson, "Perturbation theory for anisotropic dielectric interfaces, and
#     application to subpixel smoothing of discretized numerical methods," Phys. Rev. E 77, 036611 (2008),
#     doi:10.1103/PhysRevE.77.036611.
# 11. M. M. Choy, R. L. Byer, "Accurate second-order susceptibility measurements of visible and infrared nonlinear
#     crystals," Phys. Rev. B 14, 1693 (1976), doi:10.1103/PhysRevB.14.1693 (the $d_{33} = 29.1$ pm/V quoted by [1];
#     not read).
