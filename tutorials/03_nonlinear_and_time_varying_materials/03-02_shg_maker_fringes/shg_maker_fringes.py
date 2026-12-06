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
# # Tutorial 3.2 · Second-harmonic generation and Maker fringes
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/shg_maker_fringes.ipynb)
#
# **Abstract.** In 1961 Franken *et al.* [1] focused a ruby laser into quartz and found light at twice the
# frequency. A year later Maker, Terhune, Nisenoff and Savage [2] rotated a quartz plate in the beam and saw the
# harmonic power rise and fall periodically: the harmonic generated at different depths of the crystal adds up
# in and out of phase, because the fundamental and the harmonic travel at different speeds. These
# **Maker fringes** have period $2L_c$, twice the **coherence length** $L_c = \pi/|k_2 - 2k_1|$. This tutorial
# introduces the second-order susceptibility $\chi^{(2)}$, derives the coupled-wave law of
# Armstrong, Bloembergen, Ducuing and Pershan [3] in the undepleted-pump limit, and simulates second-harmonic
# generation (SHG) of a 1064 nm wave in x-cut lithium niobate (LiNbO$_3$) with `wakis.chi2.Chi2Material`.
# The simulation reproduces the **exact FIT-lattice prediction** to about $10^{-4}$, while the textbook
# continuum formula misses the fringe period by 28 % at 20 cells per wavelength and by 8 % at 40. The reason is
# that the phase mismatch $\Delta k$ is a small difference of two large wavenumbers, so the $O(h^2)$ grid error
# of each wavenumber is amplified by $n/\Delta n \approx 29$. We measure this error, show that it converges as
# $O(h^2)$, and use the lattice formula to separate it from the physics.
#
# **Prerequisites:** [Chapter 1 · Fields on a grid](../../01_fields_on_a_grid/README.md) (the leapfrog update,
# its numerical dispersion and the Courant number) and
# [Tutorial 2.1 · Where dispersion comes from](../../02_materials/02-01_dispersion_physics/dispersion_physics.ipynb)
# (Lorentz poles and the Sellmeier equation). No other nonlinear tutorial is needed: this is the chapter's
# introduction to $\chi^{(2)}$.
#
# The validation machinery comes from the study [`studies/chi2-maker/`](../../../studies/chi2-maker/README.md)
# (lattice Green's-function law, lock-in method, transient and window checks) and the test
# `tests/test_141_chi2_edge.py::test_maker_fringes_dispersive_slab`; this tutorial applies it to a real crystal.
#
# ## Learning goals
#
# 1. Write $P^{(2)}_i = \varepsilon_0\sum_{jk}\chi^{(2)}_{ijk}E_jE_k$, convert between $\chi^{(2)}$ and the
#    contracted $d_{il}$ ($\chi^{(2)} = 2d$), and obtain $d_{\rm eff}$ of a rotated crystal plate.
# 2. Derive the undepleted coupled-wave solution, the coherence length and the Maker fringes.
# 3. Run a $\chi^{(2)}$ FIT simulation, extract the fundamental and harmonic amplitudes by lock-in, and
#    validate them against the exact lattice Green's-function sum.
# 4. Explain why the continuum formula is wrong on a grid, by how much, and how it converges.
# 5. Recognise when the undepleted law fails (pump depletion, $\tanh^2$ efficiency).
#
# ## Contents
#
# 0. Set-up and mesh
# 1. The $\chi^{(2)}$ tensor and the $d$ coefficients
# 2. Coupled-wave SHG, phase mismatch and the coherence length
# 3. Simulation: x-cut LiNbO$_3$ at 1064 nm
# 4. Maker fringes: simulation, lattice theory and continuum theory
# 5. Quadratic scaling with the pump
# 6. Why the continuum formula differs on a grid: convergence
# 7. Pump depletion (optional)
# 8. Limits and failure modes
# 9. References

# %%
import json
import sys
from pathlib import Path

import numpy as np

try:  # Colab: install Wakis and fetch this folder
    import google.colab  # noqa: F401

    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    import subprocess

    subprocess.run("pip -q install git+https://github.com/eshipton/Wakis.git", shell=True, check=True)
    subprocess.run(
        "git clone -q --depth 1 https://github.com/eshipton/Wakis.git /content/Wakis", shell=True, check=True
    )
    HERE = Path("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes")
else:
    HERE = Path.cwd()
    if not (HERE / "shg_maker.py").exists():
        HERE = Path(__file__).resolve().parent if "__file__" in globals() else HERE
sys.path.insert(0, str(HERE))

import shg_maker as sm  # noqa: E402
from wakis.chi2 import (  # noqa: E402
    coherence_length_m,
    d_eff_m_per_V,
    kleinman_defect,
    point_group_d,
    rotate_chi2,
    shg_coupling_per_V,
    shg_depleted_efficiency,
    shg_depletion_length_m,
    shg_undepleted_amplitude_V_per_m,
    voigt_to_chi2,
)

DATA = HERE / "data"
FIG = HERE / "figures"


def show(name):
    """Display a committed figure (works in Jupyter and in plain Python)."""
    try:
        from IPython.display import Image, display

        display(Image(filename=str(FIG / name)))
    except ImportError:
        print(f"[figure] {FIG / name}")


# %% [markdown]
# ## 0. Set-up and mesh
#
# A continuous wave at $\lambda_1 = 1064$ nm is launched by a current sheet and enters a semi-infinite x-cut
# LiNbO$_3$ crystal at $z = 0$. The pump is polarised along the crystal c axis (grid $x$), so pump and harmonic
# are both extraordinary waves and the active coefficient is $d_{33}$. The region in front of the crystal has
# the crystal's (discrete) permittivity at $2\omega$, so the harmonic sees no entry face; this is the
# configuration for which the lattice Green's-function law of the study is exact. The exit face is so far away
# that its reflection cannot reach the analysed region during the lock-in window. The amplitude $|a_2(z)|$ at
# depth $z$ is therefore the harmonic generated by a plate of thickness $z$ (with an index-matched exit), i.e.
# the Maker fringe as a function of thickness.
#
# ![Set-up](figures/01_setup_schematic.png)
#
# The grid is one line of cells along $z$ with $3\times 3$ periodic cells across, i.e. a plane wave. Nodes sit
# at $z_m = (m + \tfrac12)\Delta z$ so that the crystal faces fall mid-cell and every $E_x$ edge in the crystal
# is fully inside it. "cpw" counts cells per *fundamental* wavelength inside LiNbO$_3$; the harmonic has half
# as many. The time step is $\Delta t = T_1/(4\,\mathrm{cpw})$, a 1D Courant number $c\Delta t/\Delta z = n_1/4
# \approx 0.54$ at every resolution (the study's $T_1/(3\,\mathrm{cpw})$ fails the coupled Yee + Lorentz
# stability check of the three-pole LiNbO$_3$ model at 20 cpw).
#
# ![Mesh](figures/02_mesh.png)
#
# | Item | Value |
# | :--- | :--- |
# | Domain | $3\times3$ periodic cells (1 µm) transversally, 1D line along $z$, CPML (12 cells) at both $z$ ends |
# | Crystal | congruent LiNbO$_3$, extraordinary index from the Zelmon (1997) Sellmeier fit [5] (`dispersive_lib["linbo3 e"]`, three lossless Lorentz poles) |
# | Nonlinearity | point group 3m, $d_{33} = 25.2$ pm/V, $d_{31} = 4.6$ pm/V at 1.064 µm (Shoji et al. 1997 [4]); x-cut, c axis along grid $x$ |
# | Source | `CurrentSource` $J_x$ sheet, CW 1064 nm, 4-period ramp, incident amplitude $5\times10^7$ V/m |
# | Monitors | lock-in of $E_x$ at $\omega$ and $2\omega$ on every node, rectangular 6-period window after the light cone |
# | Resolution | 20 to 160 cpw (Batch sweep), live run at 20 cpw |

# %% [markdown]
# ## 1. The $\chi^{(2)}$ tensor and the $d$ coefficients
#
# In a medium without inversion symmetry the polarisation has a term quadratic in the field,
#
# $$P^{(2)}_i(t) = \varepsilon_0 \sum_{j,k}\chi^{(2)}_{ijk}\,E_j(t)\,E_k(t), \qquad [\chi^{(2)}] = \mathrm{m/V}.$$
#
# For a monochromatic field $E = \mathrm{Re}[A e^{i\omega t}]$ the product $E_jE_k$ contains a static part and a
# part at $2\omega$: $E_jE_k \ni \tfrac12\mathrm{Re}[A_jA_k e^{2i\omega t}]$. Crystal tables quote
# $d = \chi^{(2)}/2$, contracted over the symmetric pair $(j,k)$ with the Voigt index
# $l$: $xx\to1$, $yy\to2$, $zz\to3$, $yz\to4$, $xz\to5$, $xy\to6$, so $\chi^{(2)}_{ijk} = 2d_{i,l(jk)}$.
# **Forgetting the factor 2 halves the harmonic field**; we use this as a mutation test below.
#
# Far from resonances $\chi^{(2)}_{ijk}$ is symmetric under all permutations of $(i,j,k)$ (Kleinman symmetry).
# For an instantaneous $\chi^{(2)}$ this symmetry is also what makes the medium lossless, and `Chi2Material`
# rejects a tensor that violates it. Crystal symmetry removes most elements: LiNbO$_3$ (point group 3m) keeps
# $d_{33}$, $d_{31} = d_{32} = d_{15} = d_{24}$ (Kleinman) and $d_{22} = -d_{21} = -d_{16}$. We use the SHG values
# of Shoji et al. [4] at 1.064 µm, $d_{33} = 25.2$ pm/V and $d_{31} = 4.6$ pm/V, and set $d_{22} = 0$ in this
# example ($d_{22}$ does not act on a pump polarised along the c axis).

# %%
d_il = sm.linbo3_d_voigt_pm_per_V()
print("d_il [pm/V] (crystal frame, rows i = x, y, z; columns l = 1..6):")
print(np.array2string(d_il, precision=2, suppress_small=True))
chi_c = voigt_to_chi2(1e-12 * d_il)
print(f"chi2_zzz = 2 d33 = {chi_c[2, 2, 2] * 1e12:.1f} pm/V,  Kleinman defect = {kleinman_defect(chi_c):.1e}")
assert np.allclose(sm.linbo3_chi2_crystal_m_per_V(), voigt_to_chi2(1e-12 * point_group_d("3m", d33=25.2, d31=4.6)))

# %% [markdown]
# **Rotating the crystal into the grid.** `rotate_chi2(chi2, R)` applies
# $\chi'_{ijk} = \sum R_{ia}R_{jb}R_{kc}\chi_{abc}$ with the crystal axes as the *columns* of $R$. In an x-cut
# plate the beam travels along crystal $-x$ (grid $z$), and for rotation angle $\varphi = 0$ the c axis lies
# along grid $x$. Turning the plate by $\varphi$ about the beam, a pump polarised along grid $x$ has crystal
# components $(0, -\sin\varphi, \cos\varphi)$, and the effective coefficients
# $d_{\rm eff} = \tfrac12\sum\chi'_{ijk}e^{\rm out}_ie^{\rm in}_je^{\rm in}_k$ (`d_eff_m_per_V`) are
#
# $$d_{\parallel} = d_{33}\cos^3\varphi + 3d_{31}\cos\varphi\sin^2\varphi, \qquad
#   d_{\times} = (d_{33} - 2d_{31})\sin\varphi\cos^2\varphi + d_{31}\sin^3\varphi$$
#
# for a harmonic polarised along $x$ ($\parallel$) or $y$ ($\times$). The crossed coefficient is odd in
# $\varphi$, so a rotation applied in the wrong sense is visible; the transposed matrix $R^T$ (a common slip)
# moves the c axis onto the beam axis and gives $d_\parallel = -d_{31}$ at $\varphi=0$.

# %%
for phi_deg in (0.0, 30.0, -30.0):
    phi = np.deg2rad(phi_deg)
    tens = sm.d_eff_from_tensor_m_per_V(phi)
    closed = sm.d_eff_closed_form_m_per_V(phi)
    mut = sm.d_eff_from_tensor_m_per_V(phi, transpose_mutant=True)
    print(
        f"phi = {phi_deg:+5.1f} deg: d_par = {tens[0] * 1e12:6.2f} (closed form {closed[0] * 1e12:6.2f}), "
        f"d_cross = {tens[1] * 1e12:6.2f} ({closed[1] * 1e12:6.2f}) pm/V;  R^T mutant: "
        f"{mut[0] * 1e12:6.2f}, {mut[1] * 1e12:6.2f}"
    )
show("07_deff_rotation.png")

# %% [markdown]
# At $\varphi = 0$, $d_{\rm eff} = d_{33}$ and the only grid-frame element that acts on $E_x$ is
# $\chi'_{xxx} = 2d_{33}$: $\chi'_{yxx} = \chi'_{zxx} = 0$, so the $x$-polarised pump creates only an
# $x$-polarised harmonic. The simulation can therefore use `stencil="edge"`, which keeps only
# $\chi_{xxx}, \chi_{yyy}, \chi_{zzz}$. The full rotated 3m tensor with `stencil="octant"` is run as a check in
# the Batch sweep (Section 6).

# %%
chi_grid = rotate_chi2(chi_c, sm.xcut_rotation(0.0))
print("chi'_{i,xx} [pm/V]:", np.round(chi_grid[:, 0, 0] * 1e12, 6))
ex = np.array([1.0, 0.0, 0.0])
print(f"d_eff(x <- xx) = {d_eff_m_per_V(chi_grid, ex, ex) * 1e12:.2f} pm/V")

# %% [markdown]
# ## 2. Coupled-wave SHG, phase mismatch and the coherence length
#
# Take a plane wave along $z$ polarised along $x$, $E = \mathrm{Re}[a_1(z)e^{i\omega t} + a_2(z)e^{2i\omega t}]$
# (Wakis phasors $e^{+i\omega t}$, forward waves $e^{-ikz}$). The wave equation for the harmonic,
#
# $$\frac{d^2a_2}{dz^2} + k_2^2 a_2 = -\mu_0(2\omega)^2 P^{(2)}_{2\omega}, \qquad
#   P^{(2)}_{2\omega} = \tfrac12\varepsilon_0\chi^{(2)}_{\rm eff}a_1^2, \quad a_1 = E_1e^{-ik_1z},$$
#
# is driven by a polarisation wave with wavenumber $2k_1$, while free harmonic waves have $k_2 = 2\omega
# n(2\omega)/c$. With the slowly-varying-envelope approximation (SVEA), $a_2 = A_2(z)e^{-ik_2z}$ and
# $|A_2''| \ll k_2|A_2'|$, one gets Armstrong's [3] equation in the undepleted-pump limit,
#
# $$\frac{dA_2}{dz} = -i\kappa\,E_1^2\,e^{i\Delta k z}, \qquad \kappa = \frac{\omega\chi^{(2)}_{\rm eff}}{2n_2c}
#   = \frac{\omega d_{\rm eff}}{n_2c}, \qquad \Delta k = k_2 - 2k_1,$$
#
# so that (`shg_coupling_per_V`, `shg_undepleted_amplitude_V_per_m`)
#
# $$|A_2(L)| = \kappa E_1^2 L\left|\frac{\sin(\Delta kL/2)}{\Delta kL/2}\right|
#   = \kappa E_1^2\,\frac{2}{|\Delta k|}\left|\sin\frac{\pi L}{2L_c}\right|, \qquad L_c = \frac{\pi}{|\Delta k|}.$$
#
# The harmonic grows for one coherence length, then the newly generated light is out of phase with what is
# already there and the harmonic is converted back: $|A_2|$ oscillates with period $2L_c$. These are the
# Maker fringes [2] (they observed them versus angle, which changes the path length in the plate). The maximum
# harmonic field is reached at $L = L_c$ and is $2L_c/\pi$ times the phase-matched growth rate: in bulk
# LiNbO$_3$ that is only a few micrometres of useful crystal.
#
# The SVEA drops one physical effect: the polarisation also radiates backwards. The exact 1D Green's function
# $e^{-ik_2|z-z'|}/(2ik_2)$ gives
#
# $$\frac{a_2(z)}{a_1(z)^2} = -i\kappa\left[\frac{1-e^{-i\Delta kz}}{i\Delta k} + \frac{1}{i(k_2+2k_1)}\right],$$
#
# whose second term (the bound wave) is missing from the SVEA. Its relative size near $z = L_c$ is about
# $\Delta k/(2(k_2+2k_1))$, about 0.9 % for LiNbO$_3$ at 1064 nm. The study found this is the whole SVEA error in
# its test set-up (1.97 % there, because its toy crystal has more dispersion).

# %%
con = sm.wavenumbers(None)
n1, n2 = np.sqrt(con["eps1"]), np.sqrt(con["eps2"])
omega = 2 * np.pi * sm.c / sm.LAMBDA1_M
d33 = 1e-12 * sm.D33_PM_PER_V
kappa = shg_coupling_per_V(omega, 2 * d33, n2)
print(f"n_e(1064 nm) = {n1:.5f}, n_e(532 nm) = {n2:.5f}  (Zelmon 1997 Sellmeier, Wakis material library)")
print(f"dk = {con['dk']:.4e} rad/m, L_c = {coherence_length_m(con['k1'], con['k2']) * 1e6:.4f} um "
      f"= lambda1 / (4 (n2 - n1)) = {sm.LAMBDA1_M / (4 * (n2 - n1)) * 1e6:.4f} um")
print(f"kappa = {kappa:.4e} 1/V;  bound-wave ratio dk / (2 (k2 + 2 k1)) = {con['dk'] / (2 * (con['k2'] + 2 * con['k1'])):.2e}")
E1 = 5e7
print(f"|A2(L_c)| for E1 = {E1:.0e} V/m: {shg_undepleted_amplitude_V_per_m(E1, con['lc'], kappa, con['dk']):.4e} V/m")

# %% [markdown]
# ## 3. Simulation: x-cut LiNbO$_3$ at 1064 nm
#
# `shg_maker.run_maker` builds the set-up of Section 0 with
# `Chi2Material(eps_inf, chi2_m_per_V, poles=<Zelmon poles>, stencil="edge")`, runs until the slowest wave
# (phase or group velocity at $\omega$ or $2\omega$, on the lattice) has crossed $4.5\,L_c$ plus 8 periods,
# and then locks in on $\omega$ and $2\omega$ over 6 periods on every node:
# $a_n(z) = \frac{2}{N}\sum E_x(z, t_j)e^{-in\omega t_j}$. The pump field is $5\times10^7$ V/m, so the harmonic
# is $\sim 7\times10^{-3}$ of the pump: deep in the undepleted regime but far above round-off.
#
# Preflight (Rule 8): the 20 cpw run has ~12 000 cells and ~3 300 steps; the largest Batch run (160 cpw) has
# ~105 000 cells and 32 000 steps.

# %%
from wakis.estimate import estimate, preflight  # noqa: E402

for cpw in (20, 160):
    n_z, n_steps = sm.preflight_cells(cpw)
    est = estimate(cells=16 * n_z, steps=n_steps, cpml=True, nonlinear_edges=16 * n_z, n_poles=3)
    print(f"cpw = {cpw}: {n_z} z cells, {n_steps} steps, {est.host_bytes / 1e6:.0f} MB, "
          f"estimated {est.seconds:.0f} s; preflight laptop: {preflight(est, 'laptop', raise_error=False) or 'fits'}")

# %%
live = sm.run_maker(cpw=20)  # a few seconds on a laptop, ~20 s on a small cloud VM
m = live["metrics"]
print(f"wall time {live['wall_time_s']:.1f} s;  lattice L_c = {m['lc_lattice_m'] * 1e6:.4f} um "
      f"({live['lattice']['lc'] / live['lattice']['dz']:.1f} cells), continuum L_c = {m['lc_continuum_m'] * 1e6:.4f} um")
for k in ("rel_err_lattice_near_lc", "rel_err_continuum_near_lc", "rel_err_svea_near_lc",
          "rel_err_mutant_half_chi2_near_lc", "period_rel_err_vs_2lc_lattice", "period_rel_err_vs_2lc_continuum",
          "a1_ripple"):
    print(f"  {k:36s} {m[k]:+.3e}")

# %% [markdown]
# The field snapshot from the 40 cpw Batch run shows the pump, the harmonic left after subtracting the
# fundamental, and its envelope $|a_2|$ rising and falling with the coherence length:
#
# ![Snapshot](figures/03_field_snapshot.png)

# %% [markdown]
# ## 4. Maker fringes: simulation, lattice theory and continuum theory
#
# **The exact lattice law.** On the grid each $\chi^{(2)}$ edge at node $j$ is a point source of harmonic; the
# leapfrog update has its own 1D Green's function and its own wavenumbers, given by the discrete dispersion
# relation
#
# $$\sin\frac{k\Delta z}{2} = \sqrt{\varepsilon_d(\omega)}\,\frac{\Delta z}{c\Delta t}\sin\frac{\omega\Delta t}{2}$$
#
# (`fit_axis_wavenumber_rad_per_m`), where $\varepsilon_d$ is the discrete-time permittivity of the Lorentz
# ADE (`epsilon_discrete`). Summing the sources over $j$ (forward for $j\le m$, Abel-summed backward for
# $j > m$) gives the study's lattice Green's-function sum (`shg_lattice_green_sum_m`)
#
# $$\frac{a_{2,m}}{a_{1,m}^2} = -i\kappa_{\rm lat}S_m,\qquad
#   S_m = \Delta z\left[\frac{1-e^{-i\Delta k\Delta z(m+1)}}{1-e^{-i\Delta k\Delta z}}
#   + \frac{e^{-i\sigma}}{1-e^{-i\sigma}}\right],\quad \sigma = (k_2+2k_1)\Delta z,$$
#
# with the discrete coupling $\kappa_{\rm lat}$ (`shg_discrete_couplings_per_V`). As $\Delta z\to0$ the two
# terms become the continuum forward and bound-wave terms of Section 2. The law is exact for the discrete
# system up to the lock-in (transient and window) error, which the study measured at $10^{-4}$ for a
# 6-period rectangular window and pushed to $3\times10^{-6}$ with a Hann window.
#
# ![Maker fringes](figures/04_maker_fringes.png)
#
# At 40 cpw the simulated fringes follow the lattice law, and their period equals $2L_c^{\rm lat}$ to
# $2\times10^{-4}$ (the fit of each minimum uses 7 nodes around it). The continuum curves (full Green function and SVEA, with the true Zelmon indices) are
# visibly off: the grid has a shorter coherence length. The numbers of the live run and of the Batch run:

# %%
summary = json.loads((DATA / "summary.json").read_text())
base = json.loads((DATA / "conv_cpw40.json").read_text())
mb = base["metrics"]
print(f"cpw 40: sim vs lattice at L_c {mb['rel_err_lattice_near_lc']:.2e}, max over the fringes "
      f"{mb['rel_err_lattice_max']:.2e};  sim vs continuum {mb['rel_err_continuum_near_lc']:.2e};  "
      f"sim vs SVEA {mb['rel_err_svea_near_lc']:.2e}")
print(f"        fringe period / 2 L_c^lat - 1 = {mb['period_rel_err_vs_2lc_lattice']:+.2e};  "
      f"/ 2 L_c^cont - 1 = {mb['period_rel_err_vs_2lc_continuum']:+.3f}")
print(f"        mutant (chi2 = d instead of 2 d): error vs lattice {mb['rel_err_mutant_half_chi2_near_lc']:.2f}")
print("study baseline (toy crystal, studies/chi2-maker):", {k: f"{v:.3e}" for k, v in summary["study_baseline"].items()
                                                           if k.startswith("rel_err")})

# %% [markdown]
# Three checks in `tests/test_tut_03_02_shg_maker_fringes.py` make this a test that can fail:
#
# * $|a_2|$ near $z = L_c$ agrees with the lattice law to $\le 5\times10^{-3}$ (measured $\sim10^{-4}$; the
#   tolerance is the study's, set by the 6-period rectangular lock-in window, not by discretisation, because the
#   lattice law has no discretisation error);
# * the fringe period (from parabolic fits of the minima near $2L_c$ and $4L_c$) equals $2L_c^{\rm lat}$ to 1 %
#   and differs from $2L_c^{\rm cont}$ by more than 5 % at 20 cpw;
# * the factor-2 mutant ($\chi^{(2)} = d$) misses the lattice law by 50 % (the measured value, 1.0, is relative
#   to the halved prediction).

# %% [markdown]
# ## 5. Quadratic scaling with the pump
#
# In the undepleted limit $a_2\propto a_1^2$, so the harmonic power grows as the square of the pump power.
# The Batch sweep varies the incident field over a factor 81 (pump power over $6.6\times10^3$):
#
# ![Pump scaling](figures/05_pump_scaling.png)

# %%
print(f"fitted log-log slope P2 vs P1: {summary['pump_slope_P2_vs_P1']:.6f}")
for row in summary["pump"]:
    print(f"  E_inc = {row['e_drive_V_per_m']:.3e} V/m: |a1| = {row['a1_abs_mean_V_per_m']:.3e}, "
          f"|a2(L_c)| = {row['a2_abs_at_lc_V_per_m']:.3e} V/m, vs lattice {row['rel_err_lattice_near_lc']:.1e}")

# %% [markdown]
# The slope is 2 to within $4\times10^{-4}$. The next-order (cascaded $\chi^{(2)}$, pump depletion)
# corrections are of order $(|a_2|/|a_1|)^2 \approx 4\times10^{-4}$ at the strongest pump. The residual
# against the lattice law grows as the pump is *lowered* (from $1.1\times10^{-4}$ at $5\times10^7$ V/m to
# $3.3\times10^{-3}$ at $1.9\times10^6$ V/m, exactly $\propto 1/E$): the lock-in floor is the fundamental
# (and its switch-on transient) leaking into the $2\omega$ bin of the rectangular window. That leakage is
# linear in the pump while the harmonic is quadratic, which identifies it; the study's Hann window removes it.
#
# ## 6. Why the continuum formula differs on a grid: convergence
#
# Expanding the discrete dispersion relation for small $k\Delta z$ and $\omega\Delta t$,
#
# $$k_{\rm lat} \approx k\left[1 + \frac{(k\Delta z)^2 - (k_0 c\Delta t)^2}{24}\right],\qquad k_0 = \omega/c,$$
#
# each wavenumber is too large by a relative $O(h^2)$ amount that grows with $k^2$, so the harmonic (twice the
# wavenumber) is four times more wrong than the fundamental. The mismatch error
# $\delta(\Delta k) = \delta k_2 - 2\delta k_1$ does not cancel, and relative to $\Delta k$ it is multiplied by
# $k_2/\Delta k = n_2/\Delta n \approx 29$ for LiNbO$_3$. Hence a grid that resolves each wave to a fraction of
# a percent misplaces the Maker fringes by many percent. (The discrete-time ADE permittivity
# $\varepsilon_d$ adds a smaller $O(\Delta t^2)$ term.)

# %%
for cpw in (20, 40, 80, 160):
    lat = sm.wavenumbers(cpw)
    dz, dt = lat["dz"], lat["dt"]
    k0 = omega / sm.c
    est_rel = []
    for k, w0 in ((con["k1"], k0), (con["k2"], 2 * k0)):
        est_rel.append(k * ((k * dz) ** 2 - (w0 * sm.c * dt) ** 2) / 24.0)
    est = (est_rel[1] - 2 * est_rel[0]) / con["dk"]
    print(f"cpw {cpw:3d}: dk_lat / dk_cont - 1 = {lat['dk'] / con['dk'] - 1:+.4f}  (leading-order estimate {est:+.4f}), "
          f"L_c^lat / L_c^cont - 1 = {lat['lc'] / con['lc'] - 1:+.4f}")

# %% [markdown]
# ![Convergence](figures/06_convergence.png)
#
# The Batch sweep (20 to 160 cpw) separates three kinds of difference:
#
# * **simulation vs lattice law**: between $2\times10^{-5}$ and $3\times10^{-4}$ at $z = L_c$ at every resolution,
#   the lock-in window floor identified by the study. There is nothing to converge: the lattice law already
#   describes the grid. (Over the whole fringe pattern the worst point is $\sim3\times10^{-3}$, next to the
#   fringe minimum near $4L_c$, where the same absolute leakage is divided by a small harmonic.)
# * **lattice vs continuum (fringe period, amplitude at $L_c$)**: falls as cpw$^{-2}$, from 28 % at 20 cpw to
#   0.5 % at 160 cpw. This is the discretisation error, and it is large because of the $n/\Delta n$ amplification.
# * **SVEA vs exact (continuum)**: the bound-wave term, a model error that does not converge with resolution
#   (about 0.9 % here). At low cpw it is hidden under the grid error, and near 120 cpw the two have opposite
#   signs and cancel by accident (simulation vs SVEA $3\times10^{-4}$): agreement with a formula at one
#   resolution is not evidence that the formula is right.
#
# The full rotated 3m tensor with `stencil="octant"` reproduces the edge-stencil harmonic at 20 cpw:

# %%
print(f"octant (full x-cut tensor) vs edge (chi2_xxx only), max |a2| difference: "
      f"{summary['octant_vs_edge_a2_max_rel_diff']:.2e};  octant vs lattice at L_c: "
      f"{summary['octant_metrics']['rel_err_lattice_near_lc']:.2e}")
for row in summary["convergence"]:
    print(f"cpw {row['cpw']:3d}: sim-lattice {row['rel_err_lattice_near_lc']:.1e}, "
          f"period vs 2Lc^cont {row['period_rel_err_vs_2lc_continuum']:+.4f}, "
          f"vs 2Lc^lat {row['period_rel_err_vs_2lc_lattice']:+.1e}")

# %% [markdown]
# **Practical rule.** To predict a phase-matching quantity (coherence length, QPM period, phase-matching
# angle) to a relative accuracy $\epsilon$ on a second-order grid, resolve the *harmonic* so that
# $(k_2\Delta z)^2/24 \lesssim \epsilon\,\Delta n/n$, or compute the lattice $\Delta k$ with
# `fit_axis_wavenumber_rad_per_m` and design the device on the grid's own dispersion (Chapter 7 does this
# for quasi-phase-matching).
#
# ## 7. Pump depletion (optional)
#
# The undepleted law conserves nothing: it lets the harmonic grow without draining the pump. With phase
# matching ($\Delta k = 0$) and both waves kept, Armstrong et al. [3] found the exact solution
# $|A_2(L)|^2/E_1^2 = \tanh^2(L/L_{NL})$ (photon flux), with the nonlinear length
# $L_{NL} = 1/(\sqrt{\kappa_1\kappa_2}E_1)$ (`shg_depletion_length_m`, `shg_depleted_efficiency`).
# For $L\ll L_{NL}$ this is the undepleted $(L/L_{NL})^2$; at $L = L_{NL}$ the undepleted law already
# overestimates the efficiency by 72 %.

# %%
kap1 = shg_coupling_per_V(omega, 2 * d33, n1)  # pump equation dA1/dz = -i kappa_1 A2 A1* exp(-i dk z)
kap2 = shg_coupling_per_V(omega, 2 * d33, n2)
lnl = shg_depletion_length_m(5e7, kap1, kap2)
print(f"L_NL at E1 = 5e7 V/m: {lnl * 1e3:.3f} mm = {lnl / con['lc']:.0f} coherence lengths")
print(f"eta(L_NL) = {shg_depleted_efficiency(lnl, lnl):.3f} vs undepleted 1.000")
show("08_pump_depletion.png")

# %% [markdown]
# Without phase matching the harmonic never grows beyond the first coherence length, so the pump in Section 3
# cannot deplete ($L_{NL}$ is about 90 coherence lengths at $5\times10^7$ V/m). Depletion needs phase matching: birefringent
# phase matching, or quasi-phase-matching by periodic poling (`PeriodicPoling`, Chapter 7).
#
# ## 8. Limits and failure modes
#
# * **1D, normal incidence.** Maker measured fringes versus angle, which also changes the Fresnel factors and
#   the projected $d_{\rm eff}$ [2, 6]; here the thickness is varied at normal incidence with an index-matched
#   harmonic, which isolates the phase-mismatch physics. A plate with two real faces adds Fresnel and
#   multiple-reflection terms (Shoji et al. [4] show that neglecting them biased older $d$ values).
# * **Instantaneous, Kleinman-symmetric $\chi^{(2)}$.** No dispersion of $d$ (Miller's rule), no absorption at
#   $2\omega$; `Chi2Material` refuses non-Kleinman tensors unless asked to symmetrise them.
# * **The lattice law assumes** an undepleted pump, uniform $|a_1|$ (checked: ripple $< 10^{-4}$), a harmonic
#   index-matched at the entry face, CW steady state and no exit-face reflection inside the window.
# * **Lock-in floor.** The rectangular 6-period window leaves $\sim10^{-4}$ residual transients; the study
#   shows a Hann window or a later window lowers it to $\sim10^{-6}$.
# * **Edge vs octant.** The edge stencil keeps only $\chi_{xxx}, \chi_{yyy}, \chi_{zzz}$; it is exact here
#   because the x-cut tensor has no other element acting on $E_x$. The octant stencil handles the full tensor
#   and agrees with the edge result to $\sim10^{-4}$ in this set-up (different face treatment, not bitwise).
# * **Stability.** The three-pole Sellmeier model has a deep UV pole; at a 1D Courant number of 0.72 the
#   coupled Yee + Lorentz update is unstable at 20 cpw (`Chi2Material` raises before stepping).
# * **Field strength.** $5\times10^7$ V/m (about 0.7 GW/cm$^2$ in LiNbO$_3$) and the $1.5\times10^8$ V/m
#   pump-sweep point (6 GW/cm$^2$) are pulsed-laser intensities, far above CW damage thresholds; they are chosen for a clean numerical scaling test. The undepleted
#   physics scales exactly to lower fields.
#
# ## 9. References
#
# 1. P. A. Franken, A. E. Hill, C. W. Peters, G. Weinreich, "Generation of optical harmonics",
#    *Phys. Rev. Lett.* **7**, 118 (1961), doi:[10.1103/PhysRevLett.7.118](https://doi.org/10.1103/PhysRevLett.7.118).
# 2. P. D. Maker, R. W. Terhune, M. Nisenoff, C. M. Savage, "Effects of dispersion and focusing on the production
#    of optical harmonics", *Phys. Rev. Lett.* **8**, 21 (1962),
#    doi:[10.1103/PhysRevLett.8.21](https://doi.org/10.1103/PhysRevLett.8.21).
# 3. J. A. Armstrong, N. Bloembergen, J. Ducuing, P. S. Pershan, "Interactions between light waves in a nonlinear
#    dielectric", *Phys. Rev.* **127**, 1918 (1962), doi:[10.1103/PhysRev.127.1918](https://doi.org/10.1103/PhysRev.127.1918).
# 4. I. Shoji, T. Kondo, A. Kitamoto, M. Shirane, R. Ito, "Absolute scale of second-order nonlinear-optical
#    coefficients", *J. Opt. Soc. Am. B* **14**, 2268 (1997),
#    doi:[10.1364/JOSAB.14.002268](https://doi.org/10.1364/JOSAB.14.002268) (congruent LiNbO$_3$, SHG at 1.064 µm).
# 5. D. E. Zelmon, D. L. Small, D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
#    niobate and 5 mol.% magnesium oxide-doped lithium niobate", *J. Opt. Soc. Am. B* **14**, 3319 (1997),
#    doi:[10.1364/JOSAB.14.003319](https://doi.org/10.1364/JOSAB.14.003319) (coefficients as listed on
#    refractiveindex.info, LiNbO3 / Zelmon-e).
# 6. J. Jerphagnon, S. K. Kurtz, "Maker fringes: a detailed comparison of theory and experiment for isotropic and
#    uniaxial crystals", *J. Appl. Phys.* **41**, 1667 (1970), doi:[10.1063/1.1659090](https://doi.org/10.1063/1.1659090).
# 7. R. W. Boyd, *Nonlinear Optics*, 4th ed. (Academic Press, 2020), Ch. 1-2 (tensor $d$, coupled-wave equations).
# 8. Study [`studies/chi2-maker/`](../../../studies/chi2-maker/README.md): lattice Green's-function law, lock-in
#    diagnostics and the bound-wave explanation of the SVEA error.
