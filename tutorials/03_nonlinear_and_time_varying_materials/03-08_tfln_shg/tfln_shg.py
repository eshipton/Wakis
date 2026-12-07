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
# # Tutorial 3.8 · Second-harmonic generation in thin-film lithium niobate
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/tfln_shg.ipynb)
#
# **Abstract.** Etching a ridge into a 600 nm film of X-cut lithium niobate (LN) on silica squeezes a 1550 nm
# pump and its 775 nm second harmonic (SH) into less than a square micron, and periodic poling restores the phase
# matching that the strong waveguide dispersion destroys. Wang *et al.* (2018) [1] measured 2600 %/W/cm$^2$ in
# such a device, twenty times the efficiency of diffused PPLN waveguides. This tutorial predicts that number from
# first principles on the FIT grid: the anisotropic cross-section is meshed with component-wise subpixel
# averaging, the pump and SH TE$_{00}$ eigenmodes come from the same discrete operator the time-domain solver
# steps, and undepleted coupled-mode theory (CMT) turns their overlap with the full $3m$ $\chi^{(2)}$ tensor into
# the normalised efficiency $\eta$ and the poling period $\Lambda$. A 3D time-domain FIT run of a poled ridge
# then checks the CMT number, including the transverse tensor terms, against the full Maxwell equations with the
# `wakis.chi2` octant stencil. Material data are cited (Zelmon 1997 for $n_e, n_o$ [2], Malitson 1965 for
# silica [3], Schiek & Pertsch 2012 for $d_{33}$ at 1.52 µm [4], Shoji 1997 for $d_{31}$ [5]); nothing is fitted
# to the device.
#
# **Prerequisites:** Tutorial 3.2 (coupled-wave equation, coherence length) and Tutorial 3.5 (periodic poling,
# octant stencil, grid-dispersion detuning of a grating); Chapter 6 (waveguide eigenmodes, `wakis.mode_solver`).
#
# ---
#
# ## Learning goals
#
# 1. **Choose** between modal phase matching and quasi-phase matching (QPM) for TFLN from the overlap integral,
#    and explain why the device everyone builds is a TE$_{00}\to$TE$_{00}$ PPLN ridge using $d_{33}$.
# 2. **Derive** the normalised efficiency $\eta = (\omega\varepsilon_0|O|/2)^2$ from Lorentz reciprocity with
#    unit-power modes, and check it against the plane-wave formula.
# 3. **Mesh** a birefringent, sloped-wall ridge on a Cartesian FIT grid with component-wise Kottke averaging, and
#    read the convergence order of $n_\mathrm{eff}$, $\Lambda$ and $\eta$.
# 4. **Quantify** how a 0.1 % error in $n_\mathrm{eff}$ becomes a 1 % error in $\Lambda$ (the $k/\Delta k$
#    amplification of Tutorial 3.5), and use Richardson extrapolation for the physical design.
# 5. **Validate** CMT against a 3D time-domain FIT run at matched discretisation, and compare the prediction
#    with the theory and measurement of Wang *et al.* honestly.
#
# ![Set-up: X-cut LN ridge on silica, poled domains, mode source and lock-in probes, momentum balance](figures/01_setup_schematic.png)

# %%
# Colab: install the Wakis fork and fetch this tutorial's folder (data/ holds the Batch summaries).
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

if "google.colab" in sys.modules and importlib.util.find_spec("wakis") is None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "git+https://github.com/eshipton/Wakis.git",
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--depth",
            "1",
            "https://github.com/eshipton/Wakis.git",
            "/content/Wakis",
        ],
        check=True,
    )
    os.chdir(
        "/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg"
    )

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


import tfln_model as tm  # noqa: E402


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


D = load("derived_numbers")

# %% [markdown]
# ## Contents
#
# 1. [The device and the choice of phase matching](#1.-The-device-and-the-choice-of-phase-matching)
# 2. [Materials: two indices and three nonlinear coefficients](#2.-Materials:-two-indices-and-three-nonlinear-coefficients)
# 3. [The cross-section on the FIT grid](#3.-The-cross-section-on-the-FIT-grid)
# 4. [Coupled-mode theory from reciprocity](#4.-Coupled-mode-theory-from-reciprocity)
# 5. [Convergence and the k/Δk amplification](#5.-Convergence-and-the-k/Δk-amplification)
# 6. [Prediction against the measured device](#6.-Prediction-against-the-measured-device)
# 7. [Modal phase matching, for comparison](#7.-Modal-phase-matching,-for-comparison)
# 8. [The 3D time-domain check](#8.-The-3D-time-domain-check)
# 9. [Limits & failure modes](#9.-Limits-&-failure-modes)
# 10. [References](#10.-References)
#
# ## 1. The device and the choice of phase matching
#
# **Geometry.** Wang *et al.* [1] report an X-cut LN film of 600 nm on silica, air above, ridges of 1440 nm and
# 1380 nm top width, a first-order poling period of 4.1 µm with a duty cycle of about 39 % (SEM), a 4 mm poled
# length, 2600 and 2300 %/W/cm$^2$ measured, and 4500 %/W/cm$^2$ for the ideal sinc peak of their theory
# (with $d_{33} = 25$ pm/V). They do **not** report the etch depth or the sidewall angle. This tutorial assumes
# a 300 nm etch (a 300 nm slab remains) and walls at 65° from the horizontal, and Section 6 shows how much each
# assumption moves the answer.
#
# **Frames.** In an X-cut film the crystal $X$ axis is the film normal and the optic axis $Z$ lies in the plane;
# light runs along crystal $Y$. On the grid: $x$ = crystal $Z$ (lateral), $y$ = crystal $X$ (vertical),
# $z$ = crystal $Y$ (propagation), a cyclic permutation `tm.R_XCUT`. A TE mode, whose dominant field is $E_x$,
# therefore sees $n_e$ and couples through $d_{33} = d_{ZZZ}$, the largest coefficient of LN. Its small $E_y$ and
# longitudinal $E_z$ see $n_o$ and couple through $d_{31}$ and $d_{22}$.
#
# **Which phase matching?** The pump TE$_{00}$ mode at 1550 nm has $n_\mathrm{eff} \approx 1.92$ and the SH
# TE$_{00}$ mode at 775 nm $n_\mathrm{eff} \approx 2.10$: material and waveguide dispersion add up to
# $\Delta n \approx 0.19$, so the coherence length $\lambda/(4\Delta n)$ is only about 2 µm. Two cures exist:
#
# * **Modal phase matching**: pick a higher-order SH mode whose $n_\mathrm{eff}$ falls to the pump's. Its field
#   changes sign across the guide, so the overlap with the nodeless pump squared nearly cancels.
# * **Quasi-phase matching**: flip the sign of $d$ every coherence length (Tutorial 3.5), keep TE$_{00}\to$TE$_{00}$
#   with its near-perfect overlap, and pay the Fourier factor $(2/\pi)^2 \approx 0.405$.
#
# The decision is a ratio of overlap integrals, which Section 7 computes: in the rib of Wang *et al.* every SH
# mode that could match the pump lies below the slab-mode index and leaks sideways into the 300 nm slab, and in a
# fully etched ridge the phase-matchable modes have efficiencies tens to hundreds of times below the TE$_{00}$
# pair. QPM is the main device here, modal phase matching the comparison.

# %% [markdown]
# ## 2. Materials: two indices and three nonlinear coefficients
#
# **Indices.** Zelmon, Small & Jundt [2] give three-term Sellmeier laws for $n_e$ and $n_o$ of congruent LN
# (`wakis.material_library` keys `'linbo3 e'`, `'linbo3 o'`); fused silica follows Malitson [3]. The device of
# Wang *et al.* is 5 % MgO-doped LN; the Zelmon MgO coefficients are not in the library and were not verified for
# this tutorial, so congruent indices are used and the difference is listed under Limits.
#
# **Nonlinear coefficients.** $d$ is dispersive. Miller's rule says that
# $d_{ijk}(2\omega;\omega,\omega) = \Delta\,\chi_{ii}(2\omega)\chi_{jj}(\omega)\chi_{kk}(\omega)$ with a nearly
# dispersion-free $\Delta$ and $\chi = n^2 - 1$, so $d_{33} \propto \chi_e(2\omega)\chi_e(\omega)^2$ and
# $d_{31} \propto \chi_e(2\omega)\chi_o(\omega)^2$ (`tm.miller_factor`). We use
#
# * $|d_{33}| = 20.6 \pm 2.1$ pm/V measured at a 1.52 µm fundamental in a congruent Ti:PPLN waveguide by Schiek &
#   Pertsch [4], moved to the pump wavelength with Miller's rule (a < 1 % shift). The sign is a convention of the
#   axes; only $|d|$ enters $\eta$.
# * $d_{31} = 4.6$ pm/V at 1.064 µm (Shoji *et al.* [5]), Miller-scaled. Shoji's 1.313 µm value (3.2 pm/V) is not
#   used: Schiek & Pertsch note that $d_{31}$ near 1.32 µm is disputed. Alford & Smith [6] test Miller scaling for
#   LN; we did not obtain that paper, so the scaling here is the textbook rule, not their measured dispersion.
# * $d_{22} = 2.2$ pm/V, the value Wang *et al.* used (no wavelength scaling).
#
# As a cross-check, Shoji's 25.2 pm/V at 1.064 µm, Miller-scaled to 1.55 µm, lands within Schiek's error bar.
# Wang *et al.* used 25 pm/V, the 1.064 µm value: since $\eta \propto d^2$, that alone makes their theory
# $(25/20.5)^2 \approx 1.49$ times higher than ours.

# %%
d = tm.d_coefficients_pm_V(tm.LAM_PUMP_M)
for lam in (1.55e-6, 0.775e-6):
    e, o = tm.eps_ln(lam)
    print(
        f"lambda = {lam * 1e9:.0f} nm: n_e = {np.sqrt(e):.5f}, n_o = {np.sqrt(o):.5f}, n_SiO2 = {np.sqrt(tm.eps_sio2(lam)):.5f}"
    )
print(f"d33(1550) = {d['d33']:.2f} pm/V (Schiek, Miller-moved from 1.52 um)")
print(
    f"d31(1550) = {d['d31']:.2f} pm/V (Shoji 1.064 um, Miller-scaled); from Shoji 1.313 um it would be {d['d31_shoji1313_miller']:.2f}"
)
print(
    f"cross-check: Shoji d33 Miller-scaled to 1550 nm: {d['d33_shoji1064_miller']:.2f} (from 1.064 um), {d['d33_shoji1313_miller']:.2f} (from 1.313 um)"
)
print(f"Wang et al. d33 = 25 pm/V -> eta ratio (25/d33)^2 = {(25 / d['d33']) ** 2:.3f}")

# %% [markdown]
# ## 3. The cross-section on the FIT grid
#
# `tm.CrossSection` builds a `SolverFIT3D` that is three cells long in $z$ (periodic) and holds the ridge as one
# `PolySlab` polygon (slab and ridge together, so the LN/LN line under the ridge is not averaged as if it were an
# LN/air face). Materials are assigned with the diagonal Kottke rule of `wakis.templates.shapes.assign_materials`
# [7]: on an edge of direction $c$ cut by an interface with normal $\hat n$,
# $1/\varepsilon_c = n_c^2\langle 1/\varepsilon\rangle + (1 - n_c^2)/\langle\varepsilon\rangle$. Because LN is
# birefringent we run it twice, with $n_e^2$ for the $x$ edges and $n_o^2$ for the $y, z$ edges; the background
# (silica, air) is isotropic, so each component gets exactly its own averaged value. Figure 2 shows the result on
# the sloped wall: the averaged $\varepsilon_{xx}$ and $\varepsilon_{yy}$ differ both in the bulk ($n_e$ vs $n_o$)
# and at the wall (the wall normal has $n_x^2 \approx 0.82$, $n_y^2 \approx 0.18$).
#
# `wakis.mode_solver.solve_modes` then solves the transverse eigenproblem $\tilde\beta^2 e = PQe$ on the plane, with
# the same curl operators, material tensors and time step as the 3D solver, so the eigenmodes are exact modes of
# the 3D update equations (the cross-section and a 3D grid give the same $n_\mathrm{eff}$ to $10^{-10}$; tested).
# At 775 nm the two TM-like modes lie *above* the SH TE$_{00}$ mode ($n_o > n_e$), so the TE$_{00}$ mode is picked by
# its field (`tm.is_te00`: $E_x$ carries more than 70 % of $|E|^2$ and does not change sign), not by its rank.

show("02_mesh_permittivity.png")

# %%
xs = tm.CrossSection(
    30e-9
)  # 30 nm cells: about one second; the results below use 7.5-10 nm on Batch
live = tm.solve_pair(xs, tm.LAM_PUMP_M)
print(f"grid {xs.solver.Nx} x {xs.solver.Ny} nodes, h = 30 nm")
print(
    f"n_eff(1550 nm) = {live['neff_w']:.5f}, n_eff(775 nm) = {live['neff_2w']:.5f}, TE fractions {live['te_fraction_w']:.3f} / {live['sh_modes'][0]['te_fraction']:.3f}"
)
print(
    f"QPM period {live['period_m'] * 1e6:.3f} um; eta_PM = {live['eta_pm_full_pct']:.0f} %/W/cm^2 (d33 only: {live['eta_pm_d33_pct']:.0f})"
)

# %% [markdown]
# ## 4. Coupled-mode theory from reciprocity
#
# Write the field as $\mathbf E = \sum_m a_m(z)\,\mathbf e_m(x, y)\,e^{-i\beta_m z}$ with the phasor convention
# $e^{+i\omega t}$ and modes normalised to one watt, $\tfrac12\mathrm{Re}\int \mathbf e_m\times\mathbf h_m^*\cdot\hat z\,dA = 1$,
# so $|a_m|^2$ is the power in watts. A source current $\mathbf J$ at $2\omega$ feeds the forward SH mode at the rate
# given by the Lorentz reciprocity theorem (Snyder & Love [8]):
#
# $$ \frac{da_2}{dz} = -\frac14\,e^{i\beta_2 z}\int \mathbf e_2^*\cdot\mathbf J\,dA. $$
#
# With $\mathbf E(t) = \mathrm{Re}[\mathbf E e^{i\omega t}]$, the $2\omega$ polarisation is
# $P_i = \varepsilon_0\sum_{jk} d_{ijk}E_jE_k$ ($\chi^{(2)} = 2d$, `wakis.chi2` conventions) and $\mathbf J = 2i\omega\mathbf P$,
# so
#
# $$ \frac{da_2}{dz} = -i\,\frac{\omega\varepsilon_0}{2}\,O\,s(z)\,a_1^2\,e^{i\Delta\beta z},\qquad
#    O = \int \sum_{ijk} d_{ijk}\,e^*_{2,i}\,e_{1,j}\,e_{1,k}\,dA,\qquad \Delta\beta = \beta_2 - 2\beta_1, $$
#
# with the poling sign $s(z)$. Phase matched ($\Delta\beta = 0$, $s = 1$), $P_2 = \eta P_1^2L^2$ with
#
# $$ \eta = \left(\frac{\omega\varepsilon_0|O|}{2}\right)^2, $$
#
# and first-order QPM with duty $D$ multiplies $\eta$ by $(2\sin\pi D/\pi)^2$ at $\Lambda = 2\pi/\Delta\beta$. For a
# uniform plane wave in an area $A$ ($|e|^2 = 2Z_0/(nA)$) this is the textbook
# $\eta = 2\omega^2d^2/(\varepsilon_0c^3n_1^2n_2A)$, Eq. (1) of Wang *et al.* with $A$ their effective area; the
# test file checks the grid implementation against it (relative error $3.0\times10^{-2}$ at 20 nm,
# $7.4\times10^{-3}$ at 10 nm, i.e. $O(h^2)$).
#
# **Every tensor element.** `tm.CrossSection.full_vector_cells` returns $(E_x, E_y, E_z)$ on the cell centres;
# $E_z$, which is $\pi/2$ out of phase with the transverse field, follows from Ampère's law on the plane with the
# same discrete curl. The overlap uses the full rotated $3m$ tensor `tm.chi2_grid` weighted by the LN fill fraction
# of each cell. For TE$_{00}\to$TE$_{00}$ the $d_{31}$ and $d_{22}$ terms add only 0.12 % to $\eta$ (Section 8
# checks each one in the time domain).

show("03_modes_overlap.png")

# %% [markdown]
# ## 5. Convergence and the k/Δk amplification
#
# Figure 4 refines the transverse cell from 50 nm to 7.5 nm (Batch group `conv`). Both effective indices converge
# as $h^2$, but the poling period depends on their *difference*: $\Lambda = \lambda/(2\Delta n)$ with
# $\Delta n \approx 0.19$ amplifies a relative index error by $n/\Delta n \approx 11$. At 30 nm (about 12 cells
# per SH wavelength in LN) $n_\mathrm{eff}(2\omega)$ is 1.1 % high and $\Lambda$ 9.5 % short; even at 10 nm the
# period is still 1.2 % short. This is the waveguide version of Tutorial 3.5's grid-dispersion detuning. For the
# physical design we use Richardson extrapolation of each $n_\mathrm{eff}$ from the two finest grids ($p = 2$),
# and the effective indices do not move when the PEC walls are pushed 1 µm further out (squares).

# %%
cv = D["conv"]
print("h [nm]  n_eff(w)   n_eff(2w)  Lambda [um]  eta_PM [%/W/cm^2]")
for h, n1, n2, L, e in zip(
    cv["h_nm"], cv["neff_w"], cv["neff_2w"], cv["period_um"], cv["eta_pm_pct"]
):
    print(f"{h:6.1f}  {n1:.6f}  {n2:.6f}  {L:9.4f}  {e:9.1f}")
print(
    f"Richardson: n_eff(w) = {cv['neff_w_inf']:.6f}, n_eff(2w) = {cv['neff_2w_inf']:.6f}, "
    f"Lambda = {cv['period_inf_um']:.4f} um, eta_PM = {cv['eta_pm_inf_pct']:.0f} %/W/cm^2"
)
dn = np.diff(cv["neff_2w"])
print(
    "successive n_eff(2w) differences / (h_i^2 - h_j^2):",
    np.round(dn / np.diff(np.array(cv["h_nm"]) ** 2) * 1e6, 3),
    "x 1e-6 nm^-2 (constant = O(h^2))",
)
show("04_convergence.png")

# %% [markdown]
# ## 6. Prediction against the measured device
#
# The wavelength sweep (Batch group `spectrum`, 1480-1680 nm) was run at 10 nm and 7.5 nm and Richardson-extrapolated
# point by point. Figure 5a shows the period: at the measured $\Lambda = 4.1$ µm the 1440 nm ridge phase-matches
# near 1498 nm and the 1380 nm ridge near 1553 nm. Wang *et al.* show the 1440 nm device's SHG peak in a
# 1490-1530 nm window (their Fig. 3c) and report that the narrower guide phase-matches at a longer wavelength;
# both agree with the prediction, within what the unreported etch depth and wall angle allow (Figure 6: each
# 10° or 50 nm moves $\Lambda$ by 1-1.5 %, i.e. the QPM wavelength by tens of nanometres). The 10 nm curves
# (dotted) would have put the QPM wavelengths 65-75 nm too long, which is the $k/\Delta k$ amplification of
# Section 5 at work.
#
# Figure 5b compares efficiencies, and the comparison needs care:
#
# * Our ideal-device prediction at the QPM wavelength of the 1440 nm ridge, with 50 % duty, is
#   $\approx 3030$ %/W/cm$^2$. Wang *et al.*'s own ideal theory, 4500 %/W/cm$^2$, used $d_{33} = 25$ pm/V;
#   rescaled to Schiek's 20.5 pm/V it becomes 3026 %/W/cm$^2$. The two independent mode calculations agree
#   once the same $d_{33}$ is used.
# * With the SEM duty cycle of 39 % ($\times 0.885$) our number becomes $\approx 2680$ %/W/cm$^2$, close to
#   the measured 2600. This closeness is partly fortuitous: Wang *et al.* attribute a further factor 1.28 to
#   film-thickness inhomogeneity along 4 mm, which we do not model, and $d_{33}$ itself carries ±21 % in
#   $\eta$ (Schiek's ±2.1 pm/V). The honest statement is that the measurement lies inside the band spanned by
#   the material uncertainty, and that the remaining gap between ideal theory and experiment is device
#   non-uniformity, not missing physics in the cross-section.
# * The narrower 1380 nm guide gives $\approx 2460$ %/W/cm$^2$ (39 % duty) at its QPM wavelength against the
#   measured 2300: the same ratio within 2 %.

# %%
sp = D["spectrum"]
d33 = tm.d_coefficients_pm_V()["d33"]
for w in ("1440", "1380"):
    r = sp[w]
    print(
        f"w = {w} nm: lambda_QPM(Lambda = 4.1 um) = {r['lam_qpm_4p1_nm']:.1f} nm; eta_QPM = {r['eta_qpm_D05_at_lam_qpm_pct']:.0f} (D = 0.5), "
        f"{r['eta_qpm_D039_at_lam_qpm_pct']:.0f} (D = 0.39) %/W/cm^2"
    )
print(
    f"Wang et al.: measured {tm.ETA_WANG_MEASURED:.0f} / {tm.ETA_WANG_MEASURED_ALT:.0f}; ideal theory {tm.ETA_WANG_THEORY_IDEAL:.0f} "
    f"(d33 = 25 pm/V) = {tm.ETA_WANG_THEORY_IDEAL * (d33 / 25) ** 2:.0f} at d33 = {d33:.1f} pm/V"
)
show("05_spectrum_vs_device.png")

# %% [markdown]
# **Sensitivity to the assumed geometry.** Figure 6 sweeps the etch depth (250-400 nm) and the wall angle
# (60-90°) at 1550 nm and 10 nm cells (not extrapolated; add the 1.2 % Richardson offset of Section 5 to
# $\Lambda$). Deeper etches and steeper walls confine the pump more, raise $\eta$ and shorten $\Lambda$; a
# 250 nm etch with 76° walls or a 300 nm etch with 63° walls gives the same 4.1 µm at 10 nm cells. The period
# alone cannot separate etch depth from wall angle, but it pins $\eta$: along that iso-period line the predicted
# efficiency changes by only about 1 %.

show("06_geometry_sensitivity.png")

# %% [markdown]
# ## 7. Modal phase matching, for comparison
#
# Modal phase matching needs an SH mode with $n_\mathrm{eff}(2\omega) = n_\mathrm{eff}(\omega)$. Those modes sit far
# below the SH fundamental, so `solve_modes(..., neff_target=n_eff(w))` (a shift-invert target added for this
# tutorial) returns the ten SH modes nearest to the pump index at each top width (Batch group `modal`, 12 nm
# cells, 1550 nm). Figure 7 colours each by its phase-matched efficiency with the TE$_{00}$ pump.
#
# * **Rib (Wang geometry, 300 nm slab).** Every SH mode near the pump index lies below the TE$_0$ and TM$_0$
#   indices of the 300 nm slab at 775 nm (dashed, dotted; `wakis.templates.photonics.slab_neff`). Such modes are
#   not guided: they leak sideways into the slab. In the PEC-bounded cross-section they appear as discrete
#   box-coupled modes, and even then their efficiencies are only tens of %/W/cm$^2$.
# * **Fully etched ridge.** Guided higher-order modes cross the pump curve. The best crossing has a hybrid
#   (TE/TM-mixed) SH mode near 0.7 µm width with $\eta_\mathrm{PM}$ of about 200 %/W/cm$^2$, an order of magnitude
#   below first-order QPM of the TE$_{00}$ pair (about 2700 %/W/cm$^2$ even after the $(2/\pi)^2$ penalty), and
#   its $\Delta n$ changes by about 0.01 per 50 nm of width, so the crossing moves with every few nanometres of
#   width or thickness error.
#
# That is the quantitative reason the community builds PPLN ridges: the nodeless TE$_{00}$ pair overlaps almost
# perfectly through $d_{33}$, and the poling period, not the waveguide cross-section, absorbs the dispersion.

# %%
mo = D["modal"]
for key, lab in (("rib", "rib (300 nm slab)"), ("full_etch", "fully etched")):
    best = max(mo[key]["best_candidates"], key=lambda t: t[1])
    print(
        f"{lab}: best |dn| < 0.005 candidate eta_PM = {best[1]:.0f} %/W/cm^2 at w = {best[0] * 1e3:.0f} nm (dn = {best[2]:+.4f})"
    )
print(
    f"slab modes at 775 nm (300 nm LN): TE0 {mo['slab_TE_neff_775']:.4f}, TM0 {mo['slab_TM_neff_775']:.4f}"
)
show("07_modal_phase_matching.png")

# %% [markdown]
# ## 8. The 3D time-domain check
#
# CMT rests on two assumptions that only a full Maxwell solution can test: that the polarisation of the pump modes
# radiates into the SH mode exactly as the overlap integral says (including the transverse tensor terms), and that
# nothing else happens (backward waves, mode conversion, coupling into other modes). `tm.run_td` builds a 3D FIT
# model of a poled ridge and measures it.
#
# **The twin.** For an apples-to-apples comparison the time-domain model and the CMT reference must share one
# discrete geometry and one material model. The twin therefore has vertical walls (90°) and every LN face on a grid
# node (60 nm or 30 nm cells divide 1440, 600 and 300 nm), arithmetic averaging (which is what the octant stencil
# of `wakis.chi2` does for the LN cells), and frequency-independent permittivities: $n_e^2, n_o^2$ and $n_\mathrm{SiO_2}^2$
# frozen at 1550 nm. Its phase mismatch comes from waveguide dispersion alone, so its QPM period (3.3-3.9 µm on
# these grids) differs from the device's; the poling period is designed from the twin's **grid** eigenmodes (Tutorial
# 3.5's lesson). Material dispersion enters this tutorial only through the cross-section solves of Sections 5-6.
#
# **The run.** PEC walls 0.84 µm around the film (the same as the twin cross-section), CPML at both ends in $z$, a
# `ModeSource` launching 10 W in the pump TE$_{00}$ mode (continuous wave, 8-period ramp), `Chi2Material` with the full
# rotated $3m$ tensor on every LN cell (`stencil='octant'`) and a poling sign equal to the exact cell mean of the
# square wave inside the poled section and zero outside it, and lock-in planes that project $E$ and $H$ on the pump
# and SH unit-power modes with a Hann window of 20 pump periods (`tm.LockIn`). The CMT prediction uses the same grid
# modes, the overlap $O$ of the twin cross-section, the measured pump amplitude at each plane and the solver's cell
# signs:
#
# $$ A_2(z) = -i\,\frac{\omega\varepsilon_0}{2}\,O\,A_1(z)^2\,e^{-i\Delta\beta z}\int_{z_0}^{z} s(z')\,e^{i\Delta\beta z'}\,dz'. $$
#
# Runs (Cloud Batch, one per job, `run_studies.py --group td`): the matched grating at 60 nm (3 periods, 25 planes),
# the same at 30 nm (1 period), period scales 0.8-1.2 at 60 nm, a linear run ($\chi^{(2)} = 0$), and two tensor
# checks described below.
#
# **Results** (Figure 8, numbers printed below):
#
# * **Source.** The pump carries 10.000 W at every plane to $4\times10^{-4}$: the `ModeSource` launches exactly
#   the unit-power eigenmode of the discrete guide.
# * **Growth.** At 60 nm cells (about 6 cells per SH wavelength in LN, deliberately coarse) the SH grows in the
#   QPM staircase predicted by CMT, and the complex amplitude agrees to 1.5 % at every plane over three periods. The
#   residual is the same at every plane (spread $< 10^{-3}$), so it is a constant discretisation offset of the
#   coupling, not an accumulated phase error, a backward wave or pump depletion. Halving the cell to 30 nm shrinks
#   it from 1.41 % to 0.34 % over the first period, a factor 4.1: the offset is second order in $h$.
# * **Tensor.** Two paths are tested separately. The TE$_{00}\to$TE$_{00}$ run uses the full tensor, dominated by
#   $d_{33}$ ($E_x^2 \to P_x$). A TM$_{00}$ pump with only $d_{31}$ switched on generates the TE$_{00}$ SH through
#   $P_x \propto d_{31}E_y^2$ (crystal $P_Z$ from $E_X^2$), an off-diagonal element of the rotated tensor; it matches
#   CMT as well as the $d_{33}$ path (1.6 % at 60 nm, 0.26 % at 30 nm). With only $d_{22}$, the TE$_{00}\to$TE$_{00}$ coupling is forbidden by the
#   $x\to-x$ mirror symmetry of the guide (the CMT overlap vanishes), and the FIT SH stays at the lock-in floor.
# * **Tuning.** Gratings with 0.8-1.2 times the grid QPM period reproduce the CMT tuning curve (Figure 9): the
#   FIT/CMT power ratio is the same constant for every period.
#
# The d31 contribution to the TE$_{00}\to$TE$_{00}$ process itself is a sum of four terms that nearly cancel
# ($|O_{31}/O_{33}| \approx 7\times10^{-4}$ in the twin at 20 nm, $2.3\times10^{-4}$ at 60 nm); at 60 nm the FIT and
# CMT values of this nearly-cancelling term differ by a factor of about 5 in amplitude (run `td_h60_d31`), so
# it is not resolved there, which is why the $d_{31}$ path is tested with the TM pump instead. It changes the
# physical $\eta$ by about 0.1 %.

# %%
td = D["td"]
m60 = td["td_h60"]
print(f"60 nm, 3 periods: grid {m60['grid']}, {m60['n_steps']} steps, {m60['t_run_s'] / 60:.0f} min on one Batch core")
print(f"  pump power deviation max {m60['P1_dev_max']:.1e}; SH residual max {m60['resid_max']:.4f}, spread {m60['resid_spread']:.1e}")
print(f"  P2(end) FIT {m60['P2_end_W'] * 1e3:.4f} mW vs CMT {m60['P2_cmt_end_W'] * 1e3:.4f} mW")
if "td_h30" in td:
    m30 = td["td_h30"]
    print(f"30 nm, 1 period: residual over the first period {m30['resid_first_period']:.4f} "
          f"(60 nm: {m60['resid_first_period']:.4f}; ratio {m60['resid_first_period'] / m30['resid_first_period']:.2f})")
for name in ("td_h60_tm_d31", "td_h30_tm_d31"):
    if name in td:
        print(f"{name}: P2 FIT/CMT at one period = {td[name]['P2_ratio_1period']:.4f}, residual {td[name]['resid_first_period']:.4f}")
d22 = td["td_h60_d22"]
p2_full = m60["P2_end_W"] * (d22["power_W"] / m60["power_W"]) ** 2
print(f"d22 only (symmetry-forbidden): amplitude relative to the full-tensor SH {np.sqrt(d22['P2_end_W'] / p2_full):.1e}")
print(f"chi2 = 0: max P2 {td['td_h60_lin']['P2_max_W']:.1e} W (matched run: {m60['P2_end_W']:.1e} W)")
for row in td["tuning"]:
    print(f"  Lambda/Lambda_QPM = {row['scale']:.2f}: P2/P2(matched) FIT {row['P2_td_rel']:.4f}, CMT {row['P2_cmt_rel']:.4f}")
show("08_td_check.png")
show("09_td_tuning.png")

# %% [markdown]
# ## 9. Limits & failure modes
#
# * **Unreported geometry.** Etch depth and wall angle are assumptions (300 nm, 65°). Figure 6 shows that each
#   10° of wall angle or 50 nm of etch moves $\Lambda$ by 1-1.5 % and $\eta$ by 2-5 %; the period agreement with
#   the device is therefore a consistency check, not a validation.
# * **Material composition.** The device is 5 % MgO:LN; we use congruent Zelmon indices and congruent $d$ values.
#   Shoji *et al.* [5] measured $d_{33}$ of 5 % MgO:LN equal to the congruent value within their accuracy, but the
#   index change shifts the QPM wavelength; use the Sellmeier law of the actual wafer for a design.
# * **Nonlinear coefficients.** $d_{33}$ carries Schiek's ±10 % (±21 % in $\eta$); $d_{31}$ is Miller-scaled, not
#   measured at 1550 nm (it changes $\eta$ by 0.1 %). Kleinman symmetry ($d_{15} = d_{31}$) is assumed.
# * **Grid.** $\Lambda$ inherits an $n/\Delta n \approx 11$ amplification of index errors; never design a
#   grating from a coarse-grid period. The cross-section results are Richardson-extrapolated from 10 and 7.5 nm
#   (O(h²) confirmed down to 7.5 nm); the correction itself is 1.2 % of $\Lambda$ at 10 nm.
# * **Ideal device.** Lossless, uniform film, perfect 50 % (or 39 %) square-wave poling, undepleted pump. Wang
#   *et al.* attribute their factor 1.7 between ideal theory and measurement to film-thickness inhomogeneity along
#   4 mm (they correct the peak by the transfer-function area ratio 1.28) and the 39 % duty cycle; none of that is
#   modelled here.
# * **Time-domain twin.** The 3D check uses frequency-independent permittivities (the values at 1550 nm) and
#   vertical walls on grid nodes, so that the CMT reference and the FIT run share one discrete geometry; it checks
#   the coupling, the tensor and the QPM growth, not the material dispersion (which enters only through the
#   cross-section solves). `wakis` has no diagonal-anisotropic *dispersive* material yet
#   (`material_library.uniaxial_crystal`), which a dispersive 3D run would need.
# * **Slow-varying envelope.** CMT drops the backward bound SH wave of each domain wall (Tutorial 3.5); with
#   $2/((\beta_2 + 2\beta_1)L)$ of order $10^{-2}$ for a few periods, it is part of the time-domain residual.
#
# **Tests** (`tests/test_tut_03_08_tfln_shg.py`): the X-cut tensor in the grid frame (identity rotation fails);
# Miller scaling against an independent evaluation of Zelmon's coefficients; the CMT efficiency against the
# plane-wave formula with $O(h^2)$ convergence (dropping the 1/2 or using $d = \chi^{(2)}$ fails); TE$_{00}$
# selection; the cross-section and 3D-grid modes identical to $10^{-10}$; the `neff_target` shift; the committed
# convergence data ($h^2$ slope, domain independence, period within 3 % of 4.1 µm); the 3D runs against CMT
# recomputed from the stored raw data (budget 2 %, flat along $z$, falling at 30 nm; d31 path; symmetry-forbidden
# d22 and $\chi^{(2)} = 0$ floors; tuning ratios constant to $2\times10^{-3}$). `mutation_check.py` applies each
# mutation and records that its test fails (`data/mutation_check.json`).
#
# **Reproduce** (Cloud Batch, from the repository root; one job per group or time-domain case):
# `python $TUT/run_studies.py --group conv|geometry --jobs N`, `--group spectrum --h 10e-9` and `--h 7.5e-9 --tag _h7p5`,
# `--group modal --h 12e-9`, and `--group td --h 60e-9 --n-periods 3 [--period-scale s | --d-zero | --d-only 22 |
# --pump-pol TM --d-only 31] --tag _name` (30 nm: `--n-periods 1 --n-window 12`); then
# `bash $TUT/batch_build.sh notebook` and `bash $TUT/batch_build.sh check`.
#
# ## 10. References
#
# 1. C. Wang, C. Langrock, A. Marandi, M. Jankowski, M. Zhang, B. Desiatov, M. M. Fejer, M. Lončar,
#    "Ultrahigh-efficiency wavelength conversion in nanophotonic periodically poled lithium niobate waveguides,"
#    *Optica* **5**, 1438 (2018). [doi:10.1364/OPTICA.5.001438](https://doi.org/10.1364/OPTICA.5.001438)
#    (open access; arXiv:1810.09235)
# 2. D. E. Zelmon, D. L. Small, D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
#    niobate and 5 mol.% magnesium oxide-doped lithium niobate," *J. Opt. Soc. Am. B* **14**, 3319 (1997).
#    [doi:10.1364/JOSAB.14.003319](https://doi.org/10.1364/JOSAB.14.003319)
# 3. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.* **55**,
#    1205 (1965). [doi:10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205)
# 4. R. Schiek, T. Pertsch, "Absolute measurement of the quadratic nonlinear susceptibility of lithium niobate in
#    waveguides," *Opt. Mater. Express* **2**, 126 (2012). [doi:10.1364/OME.2.000126](https://doi.org/10.1364/OME.2.000126)
# 5. I. Shoji, T. Kondo, A. Kitamoto, M. Shirane, R. Ito, "Absolute scale of second-order nonlinear-optical
#    coefficients," *J. Opt. Soc. Am. B* **14**, 2268 (1997). [doi:10.1364/JOSAB.14.002268](https://doi.org/10.1364/JOSAB.14.002268)
# 6. W. J. Alford, A. V. Smith, "Wavelength variation of the second-order nonlinear coefficients of KNbO3, KTiOPO4,
#    KTiOAsO4, LiNbO3, LiIO3, beta-BaB2O4, KH2PO4, and LiB3O5 crystals: a test of Miller wavelength scaling,"
#    *J. Opt. Soc. Am. B* **18**, 524 (2001). [doi:10.1364/JOSAB.18.000524](https://doi.org/10.1364/JOSAB.18.000524)
#    (cited, not read)
# 7. C. Kottke, A. Farjadpour, S. G. Johnson, "Perturbation theory for anisotropic dielectric interfaces, and
#    application to subpixel smoothing of discretized numerical methods," *Phys. Rev. E* **77**, 036611 (2008).
#    [doi:10.1103/PhysRevE.77.036611](https://doi.org/10.1103/PhysRevE.77.036611)
# 8. A. W. Snyder, J. D. Love, *Optical Waveguide Theory* (Springer, 1984).
#    [doi:10.1007/978-1-4613-2813-1](https://doi.org/10.1007/978-1-4613-2813-1)
# 9. R. W. Boyd, *Nonlinear Optics*, 4th ed. (Academic Press, 2020).
#    [doi:10.1016/C2015-0-05510-1](https://doi.org/10.1016/C2015-0-05510-1)
