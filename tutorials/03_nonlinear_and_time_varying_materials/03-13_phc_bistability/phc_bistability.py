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
# # Tutorial 3.13 · Optical bistability in a photonic-crystal microcavity
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/phc_bistability.ipynb)
#
# **Abstract.** A resonator filled with a Kerr medium tunes itself: the light it stores raises the refractive index,
# which pulls the resonance towards (or away from) the laser. If the laser sits on the red side of the resonance by
# more than $\sqrt3$ half-linewidths, the feedback has two stable answers for the same input power, and the
# transmission follows an S-shaped curve with a hysteresis loop: an all-optical memory and switch. A photonic-crystal
# point-defect cavity concentrates the field in a volume of order $(\lambda/n)^D$ with a quality factor set by a
# few rows of rods, so the switching power, which scales as $V/(Q^2 n_2)$, can be tiny.
#
# This tutorial derives the coupled-mode theory (CMT) of the Kerr cavity from Maxwell's equations, builds the
# smallest honest FIT model (a 2D square lattice of silicon rods, line-defect waveguide, in-line point-defect cavity,
# TM polarisation), extracts the CMT parameters from FIT itself (resonance, $Q$ from harmonic inversion, Kerr
# coefficient from the FIT mode profile), and then drives the nonlinear cavity with a slow triangular power sweep.
# The FIT hysteresis loop is compared with the CMT, with no fitted parameter, and the Kerr coefficient FIT
# "measures" from the loop is compared with the one predicted from the mode volume.
#
# **Prerequisites:** Tutorial 3.1 (instantaneous Kerr in FIT, the 3/4 factor), Tutorial 3.4 (Kerr cavity, coupled-mode
# view), Tutorial 3.12 (silicon nonlinear coefficients); see the [chapter README](../README.md).

# %% [markdown]
# ## Learning goals
#
# * Derive $\mathrm da/\mathrm dt = [\,i(\omega_0-\kappa|a|^2) - 1/\tau\,]\,a + \sqrt{1/\tau}\,s_\mathrm{in}$ for an
#   in-line Kerr cavity, with $\kappa$ from first-order perturbation theory, and from it the S-curve, the
#   $\sqrt3$ criterion and the turning points.
# * Extract every CMT parameter from the *discrete* model (the grid's own $\omega_0$, $Q$, mode profile), so that a
#   FIT-vs-CMT difference measures the CMT approximations, not the grid dispersion (the lesson of Tutorial 3.11).
# * Understand why a swept switch overshoots: slow passage through a saddle-node bifurcation, delay
#   $\propto(\text{sweep rate})^{2/3}$; compare against the *dynamic* CMT, not only the steady S-curve.
# * Decide, with numbers, whether a published silicon photonic-crystal bistability is Kerr-driven.
#
# ## Contents
#
# 1. Physics from first principles · 2. Setup and assumptions · 3. Linear cavity: $\omega_0$, $Q$, mode, $\kappa$ ·
# 4. The Kerr coefficient checked directly · 5. Hysteresis loop · 6. Detuning below $\sqrt3$ and mutations ·
# 7. Convergence · 8. Real devices: is it Kerr? · 9. Limits & failure modes · 10. Reproduce · 11. References

# %% [markdown]
# ## 1. Physics from first principles
#
# ### 1.1 One mode, two ports
#
# Write the cavity field near resonance as one mode, $\mathbf E(\mathbf r,t)=\mathrm{Re}[\,a(t)\,\hat{\mathbf e}(\mathbf r)]$
# with Wakis' $e^{+i\omega t}$ convention and the normalisation $|a|^2=U$, the stored electromagnetic energy
# (per unit length in 2D). Without drive and loss, $a\propto e^{i\omega_0 t}$. Losses into the two waveguides
# are, by energy conservation, $\mathrm dU/\mathrm dt=-2U/\tau$, i.e. an amplitude decay rate $1/\tau$, split equally
# between the left and right ports for a mirror-symmetric cavity ($1/\tau = 2/\tau_e$); the loaded quality factor is
# $Q=\omega_0\tau/2$. Time reversal fixes the input coupling to the same rate as the output coupling (Haus [1]):
# with waveguide amplitudes normalised to power, $|s|^2=P$,
#
# $$\frac{\mathrm da}{\mathrm dt}=\Big(i\omega_0-\frac1\tau\Big)a+\sqrt{\frac2{\tau_e}}\,s_\mathrm{in},\qquad
# s_\mathrm{out}=\sqrt{\frac2{\tau_e}}\,a=\frac{a}{\sqrt\tau}.$$
#
# For a CW drive $s_\mathrm{in}\propto e^{i\omega t}$ the transmission is the Lorentzian
# $T=P_\mathrm{out}/P_\mathrm{in}=1/[1+(\omega-\omega_0)^2\tau^2]$, unity on resonance because the two ports are
# equal, and the stored energy is $U=\tau P_\mathrm{out}$.
#
# ### 1.2 The Kerr frequency shift
#
# An instantaneous Kerr medium has $P_\mathrm{NL}=\varepsilon_0\chi^{(3)}E^3$. For $E=\mathrm{Re}[\tilde E e^{i\omega t}]$
# the part oscillating at $\omega$ is $\tfrac34\varepsilon_0\chi^{(3)}|\tilde E|^2\tilde E$, i.e.
# $\Delta\varepsilon_r=\tfrac34\chi^{(3)}|\tilde E|^2$ (the $\cos^3=\tfrac34\cos+\tfrac14\cos3$ identity; the rest is
# third harmonic). First-order perturbation theory of a resonator, $\Delta\omega/\omega_0=-\tfrac12
# \int\Delta\varepsilon_r|\tilde E|^2/\int\varepsilon_r|\tilde E|^2$, then gives
#
# $$\omega_\mathrm{res}=\omega_0-\kappa U,\qquad
# \kappa=\frac{3\,\omega_0\int\chi^{(3)}|\tilde E|^4\,\mathrm dV}{4\,\varepsilon_0\big(\int\varepsilon_r|\tilde E|^2\,\mathrm dV\big)^2}
# =\frac{3\,\omega_0\chi^{(3)}}{4\,\varepsilon_0\,\varepsilon_r^2\,V_\mathrm{Kerr}},$$
#
# with $U=\tfrac12\varepsilon_0\int\varepsilon_r|\tilde E|^2$ and the nonlinear mode volume
# $V_\mathrm{Kerr}=(\int\varepsilon_r|\tilde E|^2)^2/\int_\mathrm{NL}\varepsilon_r^2|\tilde E|^4$
# (`wakis.nonlinear.effective_nonlinear_volume`, `kerr_cavity_frequency_shift`). With
# $\chi^{(3)}=\tfrac43 n_0^2\varepsilon_0 c\, n_2$ this is $\kappa=\omega_0 c n_2/(n_0^2V_\mathrm{Kerr})$. Three
# factors are easy to get wrong: the $\tfrac34$ cycle average, the $\tfrac12$ of the perturbation formula, and the
# standing-wave overlap hidden in $V_\mathrm{Kerr}$ (for a $\sin\cdot\sin$ mode $\int\sin^4/\int\sin^2=(3/4)^2$, so
# $V_\mathrm{Kerr}$ is $(4/3)^2$ times the physical area). Section 4 checks all three against FIT directly.
#
# ### 1.3 The S-curve
#
# Substituting $\omega_0\to\omega_0-\kappa|a|^2$ (valid when the shift is slow compared with $\omega_0$ and small
# compared with the free spectral range, i.e. one mode) and $U=\tau P_\mathrm{out}$:
#
# $$\frac{P_\mathrm{out}}{P_\mathrm{in}}=\frac1{1+(\delta+p)^2},\qquad
# \delta=(\omega-\omega_0)\tau,\quad p=\frac{P_\mathrm{out}}{P_0},\quad P_0=\frac1{\kappa\tau^2}
# =\frac{n_0^2V_\mathrm{Kerr}\,\omega_0}{4\,c\,n_2\,Q^2}.$$
#
# So $P_\mathrm{in}/P_0=p\,[1+(\delta+p)^2]$, a cubic in $p$. It is multivalued when
# $\mathrm dP_\mathrm{in}/\mathrm dp=3p^2+4\delta p+1+\delta^2$ has two positive roots,
# $p_\pm=(-2\delta\pm\sqrt{\delta^2-3})/3$: for $\kappa>0$ (positive $n_2$, red shift) bistability needs
# $\delta<-\sqrt3$, the laser red-detuned by more than $\sqrt3$ half-linewidths. At $\delta=-3$ the lower branch ends
# (switch up) at $P_\mathrm{in}=5.09\,P_0$ and the upper branch ends (switch down) at $2.91\,P_0$; the cusp
# ($\delta=-\sqrt3$) is at $8/(3\sqrt3)\,P_0=1.54\,P_0$, the minimum bistable power. Negative $n_2$ mirrors
# everything to $\delta>+\sqrt3$. The scaling $P_0\propto V/(Q^2n_2)$ is the reason for high-$Q$/small-$V$ cavities.
#
# ### 1.4 Sweeping through a fold
#
# The turning points are saddle-node bifurcations. A swept input crosses them with a delay: near the fold the
# relaxation rate vanishes, and for a sweep rate $r=\mathrm dP_\mathrm{in}/\mathrm dt$ the switching power overshoots
# the static value by $\propto r^{2/3}$ (slow passage through a saddle-node). A FIT run cannot afford an
# adiabatic sweep, so the honest comparison is with the *time-domain* CMT driven by the same $P_\mathrm{in}(t)$; the
# test suite checks the $r^{2/3}$ law in the CMT itself.

# %%
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path.cwd()
if not (HERE / "phc_sim.py").exists():  # Colab: fetch the tutorial folder
    import subprocess

    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/eshipton/Wakis.git", "/content/Wakis"],
                   check=False)
    HERE = Path("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability")
    sys.path.insert(0, "/content/Wakis")
sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

try:
    from IPython.display import Image, display
except ImportError:  # plain python
    def display(x):
        print(x)

    def Image(filename, **kw):
        return filename

import phc_sim as sim  # noqa: E402
import run_batch  # noqa: E402

SUMMARY = json.loads((DATA_DIR / "summary.json").read_text())
print("runs:", ", ".join(SUMMARY))

# %% [markdown]
# A quick numerical check of Section 1.3 (turning points at $\delta=-3$ and the cusp):

# %%
th = sim.cmt_thresholds(-3.0)
print(f"delta = -3: switch up at P_in = {th['P_in_up']:.3f} P0, switch down at {th['P_in_down']:.3f} P0")
print("cusp (delta -> -sqrt 3):", sim.cmt_thresholds(-np.sqrt(3) - 1e-9))
print("delta = -1:", sim.cmt_thresholds(-1.0))

# %% [markdown]
# ## 2. Setup and assumptions
#
# | Item | Value | Source / reason |
# |---|---|---|
# | Rods | Si, $n = 3.4777$ at 1550 nm, non-dispersive | Salzberg & Villa Sellmeier in `wakis.dispersive` [5]; the 1 % band is too narrow for dispersion to matter |
# | Lattice | square, $a = 550$ nm, $r = 0.2a$ rods in air, TM ($E_z$) | the classic TM gap of dielectric rods (Joannopoulos et al. [3]) |
# | Waveguide | one row of rods removed | line defect |
# | Cavity | in-line: defect rod $r_d = 0.30a$ with 2 rods on each side | chosen from a scan (below) |
# | Kerr | $n_2 = 2.3\times10^{-18}$ m²/W in the rods within 3 columns and 2 rows of the cavity | Si: $n_2 = \mathrm{NFOM}\,\lambda\beta$ with NFOM 0.3, $\beta = 0.5$ cm/GW (Lin et al. [4]), as in Tutorial 3.12 |
# | Not modelled | TPA, free carriers, heating, dispersion of $n_2$ | Section 8 discusses what they would change |
# | Grid | 14, 20, 28 cells per $a$ = 11, 16, 23 cells per wavelength in Si | rule: cpw counted in the highest index |
# | Boundaries | CPML in $x$, $y$ with the rods continuing into it; one periodic cell in $z$ | 2D |
#
# **Why 2D.** A 3D slab adds out-of-plane radiation loss and a 50-100x larger grid; the mechanism (one Kerr
# mode, two ports) and every check of this tutorial are the same in 2D. Powers are per unit length (W/m).
#
# **Why only the rods near the cavity are nonlinear.** The input waveguide must be linear so that the power
# injected by the soft source is exactly the one measured in a linear reference run. The $|E|^4$ overlap of the
# mode outside the Kerr rods is printed below (it is about $2\times10^{-6}$).
#
# **Choosing the cavity.** A linear scan of the defect radius $r_d$ and of the number of barrier rods
# (`run_batch.py scan`, 12 cavities at 11 cpw) gave, for 2 barrier rods, $Q\approx 330$ (rod removed, mode in
# air), 930 ($r_d = 0.10a$), 780 ($r_d = 0.30a$), 820 ($r_d = 0.35a$), and two close modes for $r_d = 0.45a$;
# 3 barrier rods multiply $Q$ by about 10. The cost of the sweep grows linearly with $Q$ (the sweep must be slow
# compared with $\tau$), so $r_d = 0.30a$ with two barriers (one isolated mode with its two lobes in the defect
# rod along the waveguide axis, $Q\approx 780$ at 11 cpw) is the smallest honest choice.

# %%
display(Image(filename=str(FIG_DIR / "01_setup_schematic.png")))
display(Image(filename=str(FIG_DIR / "02_mesh.png")))

# %% [markdown]
# The mesh figure shows the input of the octant averaging: each cell's Si area fraction (8 x 8 sub-samples).
# A $z$ edge sits on a node and sees the mean fill $w$ of its four cells; for $E_z$ parallel to every rod wall the
# arithmetic average $\varepsilon = 1 + w(\varepsilon_\mathrm{Si} - 1)$ is the correct (Kottke) rule. The Kerr
# rods carry $\chi^{(3)}$ with the same weight $w$ (`add_nonlinear_cells`, octant coupling); the linear rods are
# written straight into `solver.ieps` with the same rule (the test suite checks that this equals a $\chi^{(3)}=0$
# octant group to $10^{-10}$).

# %% [markdown]
# ## 3. Linear cavity: $\omega_0$, $Q$, mode and $\kappa$, all from FIT
#
# A weak broadband pulse is launched in the input waveguide. Harmonic inversion (`wakis.resonances.harminv`) of
# the cavity probe after the pulse gives $\omega_0$ and $Q$ of the *grid's own* resonance; a running DFT of $E_z$
# at $\omega_0$ during the ring-down (with the $e^{+t/\tau}$ decay compensated) gives the mode profile, and
# `kerr_cavity_frequency_shift` turns it into $\kappa$ and $P_0 = 1/(\kappa\tau^2)$. These are the only inputs
# of the CMT; nothing is fitted.

# %%
display(Image(filename=str(FIG_DIR / "03_cavity_mode.png")))
rows = ["cpw10", "cpw15", "main", "dt_half"]
print(f"{'run':10s} {'cpw':>5s} {'f0 [c/a]':>9s} {'Q':>7s} {'V_Kerr/a^2':>10s} {'P0 [W/m]':>10s} {'outside':>8s}")
for n in rows:
    if n in SUMMARY:
        s = SUMMARY[n]
        print(f"{n:10s} {s['cpw_si']:5.1f} {s['f0_norm']:9.5f} {s['Q']:7.1f} {s['V_kerr_over_a2']:10.4f} "
              f"{s['P0_pred_W_m']:10.4g} {s['kerr_overlap_outside']:8.1e}")

# %% [markdown]
# ## 4. The Kerr coefficient, checked directly
#
# Before any loop, check $\kappa$ itself, twice.
#
# **(a) Uniform Kerr medium in a PEC box** (TM$_{11}$, a few seconds, runs here): the field is initialised to the
# mode, the oscillation frequency is the slope of the unwrapped phase of the mode projection, and two amplitudes
# give $\kappa_\mathrm{FIT} = -\Delta\omega/\Delta U$ with $U$ the discrete field energy.

# %%
box = sim.uniform_box_kappa(n_cells=15)
print(f"PEC box: kappa_FIT / kappa_theory = {box['ratio']:.5f}  (relative shift {box['rel_shift']:.2e})")
print(f"  with factor 1/2 instead of 3/8 the theory would be off by {0.375 / 0.5 - 1:+.0%}; "
      f"ignoring the (3/4)^2 standing-wave overlap by {(3 / 4) ** 2 - 1:+.0%}")

# %% [markdown]
# **(b) The photonic-crystal cavity.** A narrowband pulse loads the cavity to a peak $U\approx1.5\,P_0\tau$ (the
# regression uses the free ring-down from $0.5\,P_0\tau$ down) and the
# instantaneous frequency of the mode projection is recorded against the box energy during the free ring-down:
# first-order theory says $\omega(t) = \omega_0 - \kappa U(t)$, a straight line whose slope is $\kappa$ and whose
# intercept is the linear $\omega_0$. This measures $\kappa$ with the real rods, partial cells and leaky mode, and
# isolates it from everything else in the loop (input calibration, delays, sweep dynamics).

# %%
display(Image(filename=str(FIG_DIR / "04_kerr_coefficient.png")))
for n in ["cpw10", "cpw15", "main", "dt_half"]:
    if n in SUMMARY and SUMMARY[n].get("ringdown"):
        rd = SUMMARY[n]["ringdown"]
        print(f"{n:8s} kappa_FIT/kappa_pred = {rd['kappa_over_pred']:.4f}, omega0 intercept / linear omega0 - 1 = "
              f"{rd['omega0_fit_over_lin'] - 1:+.1e}")

# %% [markdown]
# ## 5. The hysteresis loop
#
# The drive sits at $\delta = -3$ (three half-linewidths on the red side). Its power, referred to the cavity plane
# with the reference run, follows a triangle $0\to10\,P_0\to0$ with 30 $\tau$ per half; the output is the
# period-averaged Poynting flux five periods behind the cavity, referred back to the cavity plane (group delay and
# the 1 % waveguide transmission between the planes, both from the reference run). The dashed line is the
# time-domain CMT driven by the same $P_\mathrm{in}(t)$ with the FIT $\omega_0$, $\tau$ and the *predicted*
# $P_0$: no fitted parameter.

# %%
display(Image(filename=str(FIG_DIR / "05_hysteresis_loop.png")))
for n in ["cpw10", "cpw15", "main", "dt_half"]:
    if n in SUMMARY:
        s = SUMMARY[n]
        print(f"{n:8s} up: FIT {s['fit_switch']['P_in_up']:.2f}, CMT {s['cmt_switch']['P_in_up']:.2f}, steady "
              f"{s['steady_thresholds']['P_in_up']:.2f} | down: FIT {s['fit_switch']['P_in_down']:.2f}, CMT "
              f"{s['cmt_switch']['P_in_down']:.2f}, steady {s['steady_thresholds']['P_in_down']:.2f}  [P0]")
        print(f"         P0 fitted to the FIT trajectory / predicted = {s['P0_fit_over_pred']:.3f}; rms misfit "
              f"no-fit {s['rms_pred_over_max']:.3f}, fitted {s['rms_fit_over_max']:.3f} (of max P_out)")

# %% [markdown]
# Read the figure in three layers. The steady S-curve (grey) has its turning points at 5.09 and 2.91 $P_0$. A
# 30 $\tau$ sweep cannot sit on it: the switch up comes late and the switch down comes late (Section 1.4), and
# the output overshoots and rings once after the upward jump while the resonance settles. The time-domain CMT
# (dashed) reproduces all of that, and the FIT curves follow it. What remains between FIT and CMT is the small
# offset of $P_0$ quoted above, which the convergence study (Section 7) shows is not a grid error.

# %% [markdown]
# ## 6. Below $\sqrt3$, and four ways to break it
#
# * $\delta = -1$ (below $\sqrt3$): no bistability. A finite-rate sweep still shows a thin *dynamic* loop (the
#   output lags the input by about $\tau$), but no jump: the largest change of $P_\mathrm{out}$ within one $\tau$
#   stays at the level of a smooth sweep, while every bistable run jumps.
# * $\delta=-2$, just above $\sqrt3$: a narrow loop near the cusp.
# * Mutation $\chi^{(3)}=0$: the Lorentzian, $P_\mathrm{out} = P_\mathrm{in}/(1+\delta^2)$; this run checks the
#   input calibration and the detuning (the CMT with the physical $n_2$ misses it completely).
# * Mutation $n_2\to-n_2$ at $\delta=-3$: the resonance runs away from the laser; monostable, no jump.
# * $n_2<0$ at $\delta=+3$: the mirror image; the loop comes back on the blue side.

# %%
display(Image(filename=str(FIG_DIR / "06_detuning_and_mutations.png")))
print(f"{'run':18s} {'jump/tau':>8s} {'CMT':>6s} {'rms vs physical CMT':>20s} {'rms vs own-sign CMT':>20s} {'T_low':>6s}")
for n in ["cpw10", "delta_m1", "delta_m2", "mut_chi3_zero", "mut_n2_sign", "mut_n2_sign_blue"]:
    if n in SUMMARY:
        s = SUMMARY[n]
        print(f"{n:18s} {s['jump_per_tau']:8.3f} {s['cmt_jump_per_tau']:6.3f} {s['rms_pred_over_max']:20.3f} "
              f"{s['rms_run_sign_over_max']:20.3f} {s['T_low']:6.3f}")

# %% [markdown]
# ## 7. Convergence: grid, time step and sweep rate
#
# Every resolution extracts its own $\omega_0$, $Q$ and mode, so the FIT-vs-CMT comparison is made on the grid's
# own resonance. Three numbers are tracked: $\kappa$ from the ring-down, $P_0$ fitted to the loop (both over the
# mode-volume prediction), and the resonance itself.

# %%
display(Image(filename=str(FIG_DIR / "07_convergence.png")))
for n in ["cpw10", "cpw15", "main", "dt_half", "slow"]:
    if n in SUMMARY:
        s = SUMMARY[n]
        rd = s.get("ringdown") or {}
        print(f"{n:8s} cpw {s['cpw_si']:5.1f}: f0 {s['f0_norm']:.5f} c/a, Q {s['Q']:6.1f}, "
              f"kappa_rd/pred {rd.get('kappa_over_pred', float('nan')):.4f}, P0_fit/pred {s['P0_fit_over_pred']:.4f}")
if "slow" in SUMMARY and "cpw10" in SUMMARY:
    # up-switch (first crossing of the mid-branch level), in units of the P0 fitted to the 30-tau run of the same
    # grid; the 90-tau run's own fit is spoiled by the upper-branch instability (Section 9, item 3)
    r = SUMMARY["cpw10"]["P0_fit_over_pred"]
    up_st = SUMMARY["cpw10"]["steady_thresholds"]["P_in_up"]
    fit = {n: SUMMARY[n]["fit_cross"]["P_in_up"] / r - up_st
           for n in ("cpw10", "slow")}
    cmt = {n: SUMMARY[n]["cmt_cross"]["P_in_up"] - up_st for n in ("cpw10", "slow")}
    print(f"up-switch overshoot, 30 tau -> 90 tau sweep: FIT {fit['cpw10']:.2f} -> {fit['slow']:.2f} P0 "
          f"(ratio {fit['cpw10'] / fit['slow']:.2f}); CMT {cmt['cpw10']:.2f} -> {cmt['slow']:.2f} "
          f"(ratio {cmt['cpw10'] / cmt['slow']:.2f}); saddle-node law 3^(2/3) = {3 ** (2 / 3):.2f}")

# %% [markdown]
# The resonance moves with the grid (the loaded $Q$ goes from 781 at 11 cpw to 967 and 997 at 16 and 23 cpw:
# the tunnelling through two barrier rods is sensitive to how the rod edges are resolved), which is why every
# run extracts its own $\omega_0$, $Q$ and $\kappa$. With that, the Kerr physics converges: $\kappa_\mathrm{FIT}/
# \kappa_\mathrm{pred}$ = 1.016, 1.009, 1.010 and $P_0^\mathrm{fit}/P_0^\mathrm{pred}$ = 0.951, 0.966, 0.970 at
# 11, 16, 23 cpw; halving $\Delta t$ moves them by 0.02 % and 0.7 %. The remaining 3 % between the loop and the
# prediction is a CMT approximation, not a grid error (Section 9). The 3x slower sweep cuts the up-switch overshoot
# by 1.95 in FIT and 1.91 in the CMT, against the saddle-node factor $3^{2/3}=2.08$.

# %%
display(Image(filename=str(FIG_DIR / "08_slow_sweep.png")))

# %% [markdown]
# ## 8. Real devices: is a silicon photonic-crystal bistability Kerr-driven?
#
# Silicon photonic-crystal nanocavities have shown bistable switching (Notomi et al. 2005 [6]) and nonlinear
# red shifts at microwatt powers (Uesugi et al. 2006 [7]: $Q\approx230\,000$, mode volume $\approx1.2$ cubic
# wavelengths, nonlinear response from about 10 µW; their coupled-mode model includes two-photon absorption,
# free-carrier absorption and dispersion, the thermo-optic effect and Kerr). We had access to the abstracts only
# (the publisher's site blocks automated download); the numbers below use nothing else.
#
# **Kerr alone.** For an ideal in-line cavity, Section 1.3 gives $P_0 = n^2V\omega_0/(4cn_2Q^2)$ and the smallest
# bistable input power $8/(3\sqrt3)\,P_0$. With the Uesugi $Q$ and $V$ (read as $1.2(\lambda/n)^3$, the smaller
# reading, which favours Kerr) and the silicon $n_2$ of this tutorial:

# %%
import analyse  # noqa: E402

k = analyse.kerr_only_scale_3d(2.3e5, 1.2)
tau_u = 2 * 2.3e5 / (2 * np.pi * sim.C0 / 1.55e-6)
print(f"Kerr-only P0 = {k['P0_W'] * 1e6:.1f} uW, cusp (minimum bistable input) = {k['P_cusp_W'] * 1e6:.1f} uW, "
      f"photon lifetime tau = {tau_u * 1e9:.2f} ns")
print(f"Kerr shift per unit TPA damping rate (same overlap): 4 pi NFOM = {4 * np.pi * sim.NFOM:.2f}")

# %% [markdown]
# So at this $Q$ the Kerr effect alone would already act at the 10 µW scale: Kerr is *not* negligible. But in
# silicon it never comes alone. With the same $|E|^4$ overlap, the Kerr frequency shift divided by the TPA damping
# rate it brings along is $|\Delta\omega|/(\alpha_\mathrm{TPA}c/2n) = 2\omega n_2/(\beta c) = 4\pi\,\mathrm{NFOM}
# \approx 3.8$ (derivation: $\Delta n = n_2 I$, $\alpha_\mathrm{TPA}=\beta I$); every absorbed photon pair leaves a
# carrier pair that lives about a nanosecond (Lin et al. [4], Tutorial 3.12), comparable to $\tau$, and the
# absorbed power heats the cavity, which integrates it over the much slower thermal response. Free carriers
# blue-shift the resonance (Tutorial 3.12); Kerr and heat red-shift it. The observed CW shift is a red shift, so
# carrier dispersion is not the dominant term; Kerr and heating remain, and the authors' model contains both.
# Our model addresses the Kerr part exactly, and the carrier part in principle (`KerrMaterial(beta_tpa=...,
# carrier_lifetime=...)` from Tutorial 3.12), but one nanosecond is already about $2\times10^5$ optical periods:
# carrier and thermal dynamics belong in a CMT with FIT-extracted parameters (the workflow of this tutorial),
# not in a time-domain sweep. Wakis has no thermal model.
#
# **Where Kerr bistability is the right model:** materials with a large nonlinear figure of merit (no TPA at the
# operating wavelength, e.g. operation below the half-bandgap), and pulsed operation shorter than the carrier and
# thermal times. The CMT power scale of this tutorial applies to them unchanged.

# %% [markdown]
# ## 9. Limits & failure modes
#
# 1. **2D.** Rods are infinite along $z$, powers are per unit length, there is no out-of-plane loss. A slab adds a
#    radiative $Q$ and turns the mode area into a volume; the CMT and the checks carry over.
# 2. **Instantaneous Kerr only.** No TPA, free carriers, heating, or dispersion of $n_2$ (Section 8). The real
#    field also generates a third harmonic ($\cos^3$ term), which this model radiates through the crystal; at the
#    Kerr index changes used here ($\Delta\omega/\omega_0 \lesssim 0.3\,\%$) it is a small loss not included in
#    the CMT.
# 3. **Single-mode CMT and an upper-branch instability.** When the cavity sits on the upper branch for long
#    enough, FIT shows dips and a lasting drop of $P_\mathrm{out}$ that the single-mode CMT does not have: in the
#    90 $\tau$ sweep it starts at $P_\mathrm{in}\approx9.4\,P_0$ after about 85 $\tau$ (figure below), in the
#    $\delta=-2$ run and in the mirrored $n_2<0$, $\delta=+3$ run near the down-switch (Section 6 figure); the
#    30 $\tau$, $\delta=-3$ runs pass through before it develops. What we know: the cavity-centre probe changes
#    smoothly through the dip, its spectrum shows no sideband above $10^{-4}$ of the pump within $\pm10\,\%$, and the
#    third-harmonic line seen at $10^{-4}$ before the event falls below $10^{-6}$ after it. The linear spectrum also
#    contains low-$Q$ ($Q\approx15$-30) resonances of the finite waveguide sections, one 1.2 % below $f_0$.
#    Hypotheses: coupling to these external resonances, or a resonant third-harmonic channel. Not resolved here
#    (open question); the claims of this tutorial use the 30 $\tau$ sweeps and the up-switch of the 90 $\tau$ sweep.
# 4. **Sweep rate.** A 30 $\tau$ sweep overshoots both turning points by about one $P_0$ (Section 7); compare
#    with the time-domain CMT, not the steady S-curve, unless the sweep is 100x slower.
# 5. **CMT approximations.** First-order perturbation, a frequency-independent coupling to the waveguides and a
#    constant $Q$ while the resonance moves by several linewidths: together a few per cent in $P_0$ (the fitted
#    $P_0$ is 3.0 % below the prediction at 23 cpw, 4.9 % at 11 cpw, while the directly measured $\kappa$ agrees
#    within 1.0-1.6 %).
# 6. **Calibration.** $P_\mathrm{in}$ comes from a linear straight-waveguide reference run with the same source,
#    so the input region must stay linear (Kerr only near the cavity; the $|E|^4$ overlap outside is $2\times10^{-6}$).
# 7. **Discrete material rule.** Rod edges are averaged arithmetically, exact for $E_z$ parallel to the walls; the
#    TE polarisation would need the inverse rule.
# 8. **GPU.** `SolverFIT3D.update_tensors("ieps")` fails on cupy arrays (`np.asarray` in `boundaries._dia_view`);
#    on the GPU the linear rods are placed through an equivalent $\chi^{(3)}=0$ octant group instead.

# %% [markdown]
# ## 10. Reproduce
#
# ```bash
# # linear scan of the cavity (12 cavities, about 3 h on one CPU)
# bin/batch-run tut313-scan <wt> tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/data/runs \
#     -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability && python run_batch.py scan'
# # one job per case (python run_batch.py --list): cpw10, dt_half, delta_m1, delta_m2, slow, mut_* on c3-standard-4,
# # cpw15 on c3-standard-4, main with --gpu on one L4
# python run_batch.py <case> [--gpu]
# python analyse.py        # data/summary.json
# python make_figures.py   # figures/
# ```
#
# Runtimes (Batch): about 2 h per 11-cpw case on c3-standard-4 (4 h with $\Delta t/2$, 5.4 h for the 90 $\tau$
# sweep), 9 h for 16 cpw on c3-standard-4, 12.7 h for 23 cpw on one L4 (the GPU is latency-bound here: 12-16 ms
# per step at every grid size, so it only pays at the finest grid).

# %% [markdown]
# ## 11. References
#
# 1. H. A. Haus, *Waves and Fields in Optoelectronics* (Prentice-Hall, 1984), ISBN 0139460535 (coupled-mode theory
#    of resonators with ports).
# 2. M. Soljačić, M. Ibanescu, S. G. Johnson, Y. Fink, J. D. Joannopoulos, "Optimal bistable switching in nonlinear
#    photonic crystals," *Phys. Rev. E* **66**, 055601(R) (2002), doi:10.1103/PhysRevE.66.055601 (abstract only).
# 3. J. D. Joannopoulos, S. G. Johnson, J. N. Winn, R. D. Meade, *Photonic Crystals: Molding the Flow of Light*,
#    2nd ed. (Princeton University Press, 2008), ISBN 9780691124568.
# 4. Q. Lin, O. J. Painter, G. P. Agrawal, "Nonlinear optical phenomena in silicon waveguides: modeling and
#    applications," *Opt. Express* **15**, 16604 (2007), doi:10.1364/OE.15.016604.
# 5. C. D. Salzberg, J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass,"
#    *J. Opt. Soc. Am.* **47**, 244 (1957), doi:10.1364/JOSA.47.000244.
# 6. M. Notomi, A. Shinya, S. Mitsugi, G. Kira, E. Kuramochi, T. Tanabe, "Optical bistable switching action of Si
#    high-Q photonic-crystal nanocavities," *Opt. Express* **13**, 2678 (2005), doi:10.1364/OPEX.13.002678
#    (abstract only).
# 7. T. Uesugi, B.-S. Song, T. Asano, S. Noda, "Investigation of optical nonlinearities in an ultra-high-Q Si
#    nanocavity in a two-dimensional photonic crystal slab," *Opt. Express* **14**, 377 (2006),
#    doi:10.1364/OPEX.14.000377 (abstract only).
# 8. M. F. Yanik, S. Fan, M. Soljačić, "High-contrast all-optical bistable switching in photonic crystal
#    microcavities," *Appl. Phys. Lett.* **83**, 2739 (2003), doi:10.1063/1.1615835 (not consulted; further reading).
# 9. J. Bravo-Abad, S. Fan, S. G. Johnson, J. D. Joannopoulos, M. Soljačić, "Modeling nonlinear optical phenomena
#    in nanophotonics," *J. Lightwave Technol.* **25**, 2539 (2007), doi:10.1109/JLT.2007.903547 (not consulted;
#    further reading).
