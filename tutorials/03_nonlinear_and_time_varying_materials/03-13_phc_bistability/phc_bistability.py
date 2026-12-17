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
# 7. Convergence · 7b. Study: what ends the upper branch, and the few-per-cent $P_0$ gap · 8. Real devices: is it
# Kerr? · 9. Limits & failure modes · 10. Reproduce · 11. References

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
    # grid; the 90-tau run's own fit is spoiled by the upper-branch instability (Section 7b)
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
# prediction is not a grid error; Section 7b splits it into two measured parts. The 3x slower sweep cuts the
# up-switch overshoot by 1.95 in FIT and 1.91 in the CMT, against the saddle-node factor $3^{2/3}=2.08$.

# %%
display(Image(filename=str(FIG_DIR / "08_slow_sweep.png")))

# %% [markdown]
# ## 7b. Study: what ends the upper branch, and the few-per-cent $P_0$ gap
#
# **The observation.** In the 90 $\tau$ sweep (figure above) $P_\mathrm{out}$ dips at $P_\mathrm{in}\approx9.4\,P_0$
# and then stays about 15 % lower, which no single-mode CMT can do. The first diagnosis used the probe at the centre
# of the defect rod, and that probe turned out to sit on a *node* of the cavity mode (the mode is odd in $x$): it
# only saw the non-resonant background, proportional to $\sqrt{P_\mathrm{in}}$, so it could not show what the
# cavity did. The study (`upper_branch.py`) records the right signals: the projection of $E_z$ on the cavity mode,
# the y-odd share of the field energy in the cavity box, the reflected power, the power leaving a closed box on all
# four sides, and windowed DFTs at $\omega_d$ and $3\omega_d$.
#
# **Four hypotheses, nine runs, predictions written down before running** (module docstring of `upper_branch.py`,
# committed before the jobs were launched): (a) another cavity mode takes part, possibly one of the other mirror
# parity in $y$ (structure and drive are exactly y-symmetric, so such a mode can only grow from round-off) or a
# resonant third harmonic; (b) the access waveguides' Fabry-Perot resonances; (c) Kerr in the waveguide-wall rods;
# (d) a numerical artefact. One argument settles (b) on paper: at a fixed drive frequency any *linear* resonator
# coupled to the Kerr mode can be eliminated exactly, which leaves a cubic again, with at most two stable states
# (`two_resonator_steady`; the test suite checks it against the time-domain two-resonator CMT). The runs: the 90
# $\tau$ sweep repeated with the new monitors, and a "hold" protocol (ramp to 9.4 $P_0$ in 30 $\tau$, hold 70
# $\tau$) with no change, with a y-odd seed of $10^{-9}$ or $10^{-5}$ in the source, with Kerr only in the cavity
# rods, with access waveguides 6 $a$ longer, with $\Delta t/2$, and at 16 cpw; plus a linear search for cavity modes
# of both y parities with point sources inside the cavity.

# %%
display(Image(filename=str(FIG_DIR / "09_upper_branch_instability.png")))
UB = json.loads((DATA_DIR / "upper_branch" / "diag.json").read_text())
print(f"{'run':14s} {'t_event/tau':>11s} {'gamma*tau':>9s} {'P_out after/before':>18s} {'y-odd share after':>17s}")
for n in ("hold", "hold_seed9", "hold_seed5", "hold_kerrcav", "hold_long", "hold_dt", "hold_cpw15", "slow_diag"):
    d = UB[n]
    print(f"{n:14s} {d['t_event_tau']:11.1f} {d['odd_growth_per_tau']:9.2f} {d.get('pout_post_over_pre', float('nan')):18.3f} "
          f"{d.get('post', {}).get('odd_frac', float('nan')):17.2f}")
for k, v in UB["_seed_test"].items():
    print(f"{k}: event earlier by {v['observed_shift_tau']:.1f} tau, predicted ln(seed ratio)/(2 gamma) = "
          f"{v['predicted_shift_tau']:.1f} tau")
h = UB["hold"]
print(f"hold, before -> after: P_out {h['pre']['pout_P0']:.2f} -> {h['post']['pout_P0']:.2f} P0, P_refl "
      f"{h['pre']['prefl_P0']:.2f} -> {h['post']['prefl_P0']:.2f} P0, sideways {h['post']['pside_P0']:.3f} P0, "
      f"3 omega {h['pre']['p3w_over_pin']:.1e} -> {h['post']['p3w_over_pin']:.1e} of P_in")

# %% [markdown]
# **Verdict: (a), a y-symmetry-breaking instability of a dark cavity mode.** The linear search finds, next to the
# bright y-even mode ($Q=781$), a y-odd mode $2.8\times10^{-4}$ above it in frequency with $Q\approx7\times10^4$
# (harmonic inversion of a 12 $\tau$ record: an estimate, not converged): it cannot couple to the y-even
# waveguide mode, so it is dark from the ports. Once the bright mode is on the upper branch its Kerr
# cross-coupling drives this mode parametrically at $\omega_d$ (degenerate four-wave mixing: the odd field oscillates at $\omega_d$, with no sideband above the window's
# leakage floor), and the y-odd share grows from the round-off floor ($\sim10^{-29}$) at a rate $\gamma\approx1.2/\tau$
# until it carries about a third of the field energy in the cavity box. The dark mode's cross-phase shift detunes the
# bright mode further; the power it no longer transmits is reflected (the reflected power rises by as much as
# $P_\mathrm{out}$ falls), and the system settles in a stationary, symmetry-broken state with $P_\mathrm{out}$ at
# 0.85 of the single-mode value. Every pre-registered discriminator agrees: the seeds move the event earlier by
# $\ln(\text{seed ratio})/2\gamma$ (within 0.6 $\tau$), while Kerr only in the cavity rods, longer access
# waveguides, $\Delta t/2$ and 16 cpw all keep the event, its growth rate (within 8 %) and the 15 % drop. The 30
# $\tau$ sweeps stay above the growth threshold ($P_\mathrm{in}\approx6\,P_0$ at $\delta=-3$) for only about 23
# $\tau$, too short to grow from $10^{-29}$; that is why they agree with the single-mode CMT. The $\delta=-2$ and
# mirrored $n_2<0$ events were not rerun; they look the same but are not tested here.
#
# Two pre-registered expectations failed and are worth saying: the third harmonic leaving the box is about $10^{-2}$
# of $P_\mathrm{in}$ at 11 cpw and $2\times10^{-3}$ at 16 cpw on the upper branch (we expected below $10^{-3}$; it is
# not converged, because $3\omega_d$ is resolved by fewer than 4 cells per wavelength in Si at 11 cpw), and the
# $\omega$-power balance of the closed box closes to that same 3$\omega$ loss. Neither comes near the 15 % of the
# event. The longer access waveguides change the loaded $Q$ by 8 % (781 to 717): the access sections do matter for
# the linear parameters, which every run extracts for itself, but not for the instability.
#
# **Physics lesson.** A symmetric structure driven symmetrically can still choose an asymmetric state when a mode of
# the other parity sits within reach of the Kerr shift; a dark mode, invisible in any port spectrum, sets the limit
# of the bistable device. A two-mode CMT (bright + dark, with self-, cross- and four-wave-mixing overlaps from the two
# FIT mode profiles) is the model that should predict the threshold and $\gamma$; it is not built here.
#
# **The few-per-cent $P_0$ gap.** The one-parameter fit (detuning fixed at the harminv value $\delta=-3$) gives
# $P_0$ 4.9, 3.4 and 3.0 % below the mode-volume prediction at 11, 16 and 23 cpw. Fitting $P_0$ and $\delta$
# together removes the gap down to the Kerr coefficient that the ring-down measures directly:

# %%
display(Image(filename=str(FIG_DIR / "10_p0_gap.png")))
GAP = json.loads((DATA_DIR / "upper_branch" / "gap.json").read_text())
for n, r in GAP["runs"].items():
    print(f"{n:8s} cpw {r['cpw_si']:5.1f}: P0 fit/pred 1-param {r['P0_fit_over_pred_1p']:.4f} (rms {r['rms_1p']:.4f}), "
          f"2-param {r['P0_fit_over_pred_2p']:.4f} (rms {r['rms_2p']:.4f}), kappa_pred/kappa_FIT {r['inv_kappa_rd']:.4f}, "
          f"delta_fit {r['delta_fit_2p']:+.4f}")
c0 = GAP["chi3_zero"]
print(f"chi3 = 0 run (11 cpw): transmission at the drive {c0['T_sym']:.4f} (Lorentzian 0.1000) -> |delta_eff| = "
      f"{c0['delta_eff_abs']:.4f}")

# %% [markdown]
# With $\delta$ free the fitted $P_0$ is 0.986 of the prediction at every resolution and the rms misfit drops 5-12
# times; 0.986 is $\kappa_\mathrm{pred}/\kappa_\mathrm{FIT}$ from the ring-down within 0.5 %. The fitted detuning
# at 11 cpw, $|\delta|=2.949$, is the one the $\chi^{(3)}=0$ run measures independently from its transmission at the
# drive frequency ($T = 0.1031$ instead of the Lorentzian's 0.1000). So the gap is two measured, small effects: the
# Kerr coefficient is 1-1.6 % above first-order perturbation theory, and the drive sees a detuning 0.8-1.7 %
# smaller than $(\omega_d-\omega_0)\tau$ from the harmonic-inversion pole (it converges towards 3 with the grid:
# 2.949, 2.970, 2.977). We did not separate the cause of the second (a coupling that varies over the 0.2 % between
# $\omega_0$ and $\omega_d$, or the input-power calibration); a transmission spectrum on the 23 cpw grid would.

# %% [markdown]
# ## 8. Real devices: is a silicon photonic-crystal bistability Kerr-driven?
#
# Two classic measurements on silicon photonic-crystal slab nanocavities (full texts read; every number below is
# quoted from them):
#
# | | Notomi et al. 2005 [6] | Uesugi et al. 2006 [7] |
# |---|---|---|
# | Device | in-line cavity (input and output line-defect waveguides), $a = 420$ nm, $t = 200$ nm | double-heterostructure cavity side-coupled to one waveguide, light collected from the top |
# | Q | mode A: loaded $Q_L = 33\,400$, $T = 40\,\%$, unloaded $Q_U = 9.0\times10^4$, at 1568.7 nm | $Q \approx 230\,000$ (FWHM at 4 µW); $Q_\mathrm{in} = 3.7\times10^5$, $Q_v = 6\times10^5$ |
# | Mode volume | 0.102 µm³ (mode A, calculated) | $\approx1.2\,(\lambda/n)^3$; for TPA and Kerr $V_\mathrm{TPA} = V_\mathrm{Kerr} = 4.9\,(\lambda/n)^3 = 0.47$ µm³ |
# | Powers | nonlinear from 10 µW, bistable from about 40 µW; hysteresis for detuning $> 60$ pm; at 180 pm the loop is 8 dB wide | asymmetric (red-shifted) lineshapes at 10, 28, 54 µW; no hysteresis measured (input chopped at about 1 kHz so that none persisted) |
# | Timescales | switch-off (thermal relaxation) about 100 ns; incident switching energy about 4 pJ, switch-on energy at least about 11 pJ; critical slowing down near threshold | 0.5 ms pulses, long enough for thermal equilibrium; carrier recombination time 0.5 ns (model input) |
# | Mechanism (authors) | thermal nonlinearity, primarily due to TPA (time-resolved measurements and rate equations); at 40 µW about 7 % of $P_\mathrm{in}$ is absorbed by TPA (280 fJ) against about 210 fJ of heat needed for the minimum detuning | CMT with TPA, FCA, carrier plasma dispersion, thermo-optic effect and Kerr: the total index change is dominated by the thermo-optic term (their Fig. 6), the absorption by TPA (their Fig. 5) |
#
# **Kerr alone, with their numbers.** The ideal in-line two-port of Section 1.3 gives $P_0 = n^2V_\mathrm{Kerr}
# \omega_0/(4cn_2Q^2)$ and the smallest bistable input $8/(3\sqrt3)\,P_0$. Uesugi's own Kerr volume is
# $V_\mathrm{Kerr} = 4.9\,(\lambda/n)^3$ (the abstract's 1.2 is the electromagnetic mode volume; an earlier version
# of this section used it and was 4x too optimistic for Kerr):
# %%
import analyse  # noqa: E402

ue = analyse.kerr_only_scale_3d(2.3e5, 4.9, wavelength_m=1580.96e-9)
ue_their_n2 = analyse.kerr_only_scale_3d(2.3e5, 4.9, wavelength_m=1580.96e-9, n2=4.5e-18)
no = analyse.kerr_only_scale_3d(33400, 0.102e-18 / (1568.7e-9 / sim.N_SI) ** 3, wavelength_m=1568.7e-9)
print(f"Uesugi (Q 2.3e5, V_Kerr 4.9 (lambda/n)^3): Kerr-only cusp {ue['P_cusp_W'] * 1e6:.0f} uW with n2 = 2.3e-18 m^2/W,"
      f" {ue_their_n2['P_cusp_W'] * 1e6:.0f} uW with their n2 = 4.5e-18 m^2/W")
print(f"Notomi (Q_L 33400, V 0.102 um^3 used as V_Kerr): Kerr-only cusp {no['P_cusp_W'] * 1e6:.0f} uW "
      f"(measured bistability from ~40 uW)")
print(f"Kerr shift per unit TPA damping rate (same overlap): 4 pi NFOM = {4 * np.pi * sim.NFOM:.2f}")

# %% [markdown]
# Two caveats keep these as scale estimates: Uesugi's cavity is side-coupled with $Q_v < \infty$ (not our lossless
# in-line two-port), and Notomi's 0.102 µm³ is an electromagnetic mode volume, not the $|E|^4$-weighted
# $V_\mathrm{Kerr}$, which is larger (a factor of 4 for Uesugi's cavity), so the Notomi Kerr-only threshold is if
# anything higher than printed. The verdict is the same for both experiments and matches their authors' own
# analyses:
#
# * **Notomi 2005: thermal.** Instantaneous Kerr alone would need roughly 0.7 mW at the cusp, more than ten times
#   the measured 40 µW; the 100 ns recovery is a thermal time, and the absorbed TPA energy matches the heat needed.
# * **Uesugi 2006: thermal, fed by TPA.** Kerr alone would reach its cusp at a few tens of µW, i.e. it is *not*
#   negligible at $Q\approx2.3\times10^5$, but the authors' CMT, with the same TPA that comes with Kerr in silicon
#   ($|\Delta\omega_\mathrm{Kerr}|/(1/\tau_\mathrm{TPA}) = 4\pi\,\mathrm{NFOM}\approx3.8$ with our $n_2$, $\beta$), puts
#   most of the red shift into heating, which reaches equilibrium within their 0.5 ms pulses.
#   Free carriers blue-shift (Tutorial 3.12) and do not dominate in either experiment.
#
# **What our model can and cannot address.** FIT with `KerrMaterial` gives the instantaneous Kerr part exactly
# and, with Tutorial 3.12's `beta_tpa` and `carrier_lifetime`, the TPA and free-carrier parts in principle. But
# the measured switching is set by heat: 100 ns is about $2\times10^7$ optical periods and Wakis has no thermal
# model, so neither measurement is a time-domain FIT problem. The workflow that does address them is the one of
# this tutorial: extract $\omega_0$, $Q$ and the overlap volumes ($V_\mathrm{Kerr}$, $V_\mathrm{TPA}$, carrier
# volume) from a linear FIT run of the real 3D cavity, then integrate a CMT with Kerr, TPA, FCA, carrier dispersion
# and a thermal resistance as in Uesugi's Eq. (1)-(12). The thermal resistance (50 K/mW there) must come from a
# heat model or a measurement.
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
#    field also generates a third harmonic ($\cos^3$ term), which this model radiates through the crystal: on the
#    upper branch about 1 % of $P_\mathrm{in}$ at 11 cpw and 0.2 % at 16 cpw (Section 7b; not converged, $3\omega$
#    is under-resolved), a loss not included in the CMT.
# 3. **Single-mode CMT and the dark mode.** A y-odd cavity mode $2.8\times10^{-4}$ above the bright one, invisible
#    from the ports, is driven parametrically once the bright mode is on the upper branch; from round-off it needs
#    about 30 $\tau$ above $P_\mathrm{in}\approx6\,P_0$, after which the device sits in a symmetry-broken state with
#    $P_\mathrm{out}$ 15 % lower (Section 7b). The single-mode CMT, and every claim of this tutorial except Section
#    7b, holds only before that; a real device with fabrication disorder has a much larger seed than round-off and
#    would break the symmetry sooner. The nonlinear-stage probe of the original runs sat on a node of the cavity
#    mode; it now sits off axis.
# 4. **Sweep rate.** A 30 $\tau$ sweep overshoots both turning points by about one $P_0$ (Section 7); compare
#    with the time-domain CMT, not the steady S-curve, unless the sweep is 100x slower.
# 5. **CMT approximations.** First-order perturbation and the detuning taken from the harmonic-inversion pole:
#    together a few per cent in $P_0$ (the one-parameter fit is 3.0 % below the prediction at 23 cpw, 4.9 % at 11
#    cpw). Section 7b splits this into the measured Kerr coefficient (1.0-1.6 % high) and the effective detuning at
#    the drive (0.8-1.7 % smaller); with both, the loop agrees with the prediction within 0.5 %.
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
# # Section 7b study: one job per run (python upper_branch.py <run>; runs: slow_diag, hold, hold_seed9, hold_seed5,
# # hold_kerrcav, hold_long, hold_dt, hold_cpw15, modes) on c3-standard-4, then, with the raw outputs in <dir>:
# python analyse_upper_branch.py <dir>   # data/upper_branch/
# python make_figures.py   # figures/
# ```
#
# Runtimes (Batch): about 2 h per 11-cpw case on c3-standard-4 (4 h with $\Delta t/2$, 5.4 h for the 90 $\tau$
# sweep), 9 h for 16 cpw on c3-standard-4 (Section 7b runs: 3.7-5.6 h each at 11 cpw, 8.1 h with $\Delta t/2$,
# 10 h at 16 cpw, 30 min for the mode search), 12.7 h for 23 cpw on one L4 (the GPU is latency-bound here: 12-16 ms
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
#    (open access; full text read).
# 7. T. Uesugi, B.-S. Song, T. Asano, S. Noda, "Investigation of optical nonlinearities in an ultra-high-Q Si
#    nanocavity in a two-dimensional photonic crystal slab," *Opt. Express* **14**, 377 (2006),
#    doi:10.1364/OPEX.14.000377 (open access; full text read).
# 8. M. F. Yanik, S. Fan, M. Soljačić, "High-contrast all-optical bistable switching in photonic crystal
#    microcavities," *Appl. Phys. Lett.* **83**, 2739 (2003), doi:10.1063/1.1615835 (not consulted; further reading).
# 9. J. Bravo-Abad, S. Fan, S. G. Johnson, J. D. Joannopoulos, M. Soljačić, "Modeling nonlinear optical phenomena
#    in nanophotonics," *J. Lightwave Technol.* **25**, 2539 (2007), doi:10.1109/JLT.2007.903547 (not consulted;
#    further reading).
