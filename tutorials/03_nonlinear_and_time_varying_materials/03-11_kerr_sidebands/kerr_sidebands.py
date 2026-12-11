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
# # Tutorial 3.11 · Kerr sidebands: four-wave mixing and the third harmonic
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/kerr_sidebands.ipynb)
#
# **Abstract.** Tutorial 3.1 sent *one* pulse through a Kerr medium and watched its own intensity modulate its
# phase (self-phase modulation). Send *two* colours instead, a pump at $f_p$ and a signal at $f_s$, and the
# cubic polarization $P = \varepsilon_0\chi^{(3)}E^3$ beats them into new colours: an **idler** at
# $2f_p - f_s$, a second sideband at $2f_s - f_p$, the **third harmonic** $3f_p$, and a cascade of weaker lines,
# all on the comb $f_p \pm m(f_p - f_s)$ and its harmonics. This is **four-wave mixing (FWM)**, the process behind
# fibre wavelength converters, optical parametric amplifiers and Kerr frequency combs (Tutorial 3.4). We derive
# the idler and third-harmonic amplitudes from the $\chi^{(3)}$ tensor, with their degeneracy factors 3/4 and
# 1/4, then simulate a 1550 nm pump and a 2067 nm signal in **bulk fused silica** (Malitson Sellmeier [1],
# $n_2 = 1.9\times10^{-20}$ m$^2$/W measured by Moysés et al. [2]) with `wakis.nonlinear.KerrMaterial`.
# The FIT lock-in amplitudes of the idler, the 3100 nm sideband and the 517 nm third harmonic agree with the
# exact lattice Green's function of the grid to $4\times10^{-7}$ / $9\times10^{-5}$ / $10^{-4}$ of their peak over 1.2 mm, and with an
# independent coupled-amplitude integration to $4\times10^{-4}$ / $2\times10^{-3}$ / $1.6\times10^{-2}$. The generated powers scale as
# $P_p^2P_s$, $P_pP_s^2$ and $P_p^3$ (measured slopes 1.998 and 1.000, 0.996 and 2.000, 2.985). Two lessons go beyond SPM: the FWM phase mismatch
# of silica is so small that **grid dispersion reverses its sign at 20 cells per wavelength**, and an
# instantaneous $\chi^{(3)}$ ignores the measured 40 % rise of $n_2$ from 1028 to 343 nm.
#
# **Prerequisites:** [Tutorial 3.1 · Kerr self-phase modulation](../03-01_kerr_spm/kerr_spm.ipynb)
# (instantaneous $\chi^{(3)}$, $n_2 = \tfrac34\chi^{(3)}/(c\varepsilon_0 n_0^2)$, the Newton edge update) and
# [Tutorial 3.2 · SHG and Maker fringes](../03-02_shg_maker_fringes/shg_maker_fringes.ipynb) (lock-in amplitudes,
# phase mismatch, the lattice Green's function and why the continuum $\Delta k$ is wrong on a grid).
#
# ## Learning goals
#
# 1. Expand $E^3$ for a two-tone field and read off every mixing product with its degeneracy factor
#    (SPM 3/4, XPM 6/4, FWM 3/4, THG 1/4); relate them to the isotropic tensor ($\chi_{1111} = 3\chi_{1122}$).
# 2. Derive the undepleted idler $|a_i| = \tfrac{\omega_i}{2n_ic}\,\tfrac34\chi^{(3)}|a_p|^2|a_s|\,
#    \big|\tfrac{\sin(\Delta k L/2)}{\Delta k/2}\big|$ and its fibre form $(\gamma P_p L_{\rm eff})^2$.
# 3. Simulate two CW tones in a dispersive Kerr crystal and separate a whole frequency comb by lock-in.
# 4. Validate with three references of increasing independence: the lattice Green's function driven by the
#    simulation's own pump, a coupled-amplitude integration of the whole comb, and power-law slopes.
# 5. Recognise when grid dispersion beats material dispersion, and what an instantaneous $\chi^{(3)}$ cannot do.
#
# ## Contents
#
# 0. Set-up and mesh
# 1. The cubic polarization of two tones: degeneracy factors
# 2. Undepleted four-wave mixing and third-harmonic generation
# 3. Simulation: pump 1550 nm + signal 2067 nm in fused silica
# 4. The output comb
# 5. Idler and third harmonic versus length: three references
# 6. Power scaling and mutations
# 7. Convergence: grid dispersion versus material dispersion
# 8. Comparison with measurement
# 9. Limits and failure modes
# 10. Reproduce
# 11. References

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
    HERE = Path("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands")
else:
    HERE = Path.cwd()
    if not (HERE / "sideband_model.py").exists():
        HERE = Path(__file__).resolve().parent if "__file__" in globals() else HERE
sys.path.insert(0, str(HERE))

import sideband_model as sm  # noqa: E402
from wakis.nonlinear import chi3_to_n2  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"
S = json.loads((DATA / "summary.json").read_text())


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
# Two continuous waves, a pump at $\lambda_p = 1550$ nm and a signal at $\lambda_s = 2067$ nm, are launched
# together by one current sheet and enter a semi-infinite fused-silica crystal at $z = 0$. The signal frequency is
# chosen as $f_s = \tfrac34 f_p$, so every mixing product lies on the comb $q\,\delta f$ with
# $\delta f = f_p/4 = 48.4$ THz: signal $q = 3$, pump 4, idler $2f_p - f_s$ at $q = 5$ (1240 nm), the second
# sideband $2f_s - f_p$ at $q = 2$ (3100 nm) and the third harmonic at $q = 12$ (517 nm). A lock-in over an
# integer number of periods $1/\delta f$ then separates all lines *exactly*. All of them lie inside the
# 0.21–6.7 µm range of the Malitson fit. A wide detuning keeps the FWM coherence length of silica near 1 mm,
# short enough to simulate several fringes.
#
# The medium in front of the crystal is linear and index-matched to silica at $f_p$ (on the grid), so the pump
# enters without reflection; the exit face is so far away that its echo cannot reach the analysed depth during
# the lock-in window. $|a_q(z)|$ at depth $z$ is therefore the field generated by a plate of thickness $z$.
#
# ![Set-up](figures/01_setup_schematic.png)
#
# The grid is one line of cells along $z$ (a $1\times1$ periodic cell across, i.e. a plane wave). "cpw" counts
# cells per *pump* wavelength in silica; the third harmonic has a third as many. The time step is
# $\Delta t = T_p/120$: the three-pole Sellmeier model has $\varepsilon_\infty = 1$ and a pole at 68 nm, and the
# coupled Yee + Lorentz update is von Neumann stable only below about $T_p/105$ at 20–40 cpw
# (`DispersiveMaterial.is_stable`; `KerrMaterial` refuses to step otherwise).
#
# ![Mesh and grid dispersion](figures/02_mesh_dispersion.png)
#
# Panel (b) is the first warning of this tutorial: at 20 cpw the lattice FWM mismatch $2k_p - k_s - k_i$ has the
# *opposite sign* to the material value. More in Section 7.
#
# | Item | Value |
# | :--- | :--- |
# | Domain | $1\times1$ periodic cell (1 µm) transversally, 1D line along $z$, CPML (12 cells) at both $z$ ends |
# | Crystal | fused silica, Malitson (1965) Sellmeier [1] (`dispersive_lib["fused silica"]`, three lossless Lorentz poles) |
# | Nonlinearity | instantaneous $\chi^{(3)}_{xxxx}$ from $n_2 = 1.9\times10^{-20}$ m$^2$/W (Moysés et al. 2026 [2], 1028 nm), `KerrMaterial(method="newton")` |
# | Source | `CurrentSource` $J_x$ sheet, $E_p\sin\omega_pt + E_s\sin\omega_st$, $\sin^2$ ramp of $4/\delta f$; $E_p = 3\times10^8$ V/m, $E_s = 1.5\times10^8$ V/m |
# | Monitors | lock-in of $E_x$ at $q\,\delta f$, $q = 0..15$, on every node; Hann window over 4 periods of $1/\delta f$ |
# | Resolution | 20 cpw (1.2 mm runs at 20 and 40 cpw); 10 / 20 / 40 / 80 cpw and $\Delta t/2$ at 0.25 mm |

# %%
chi3 = sm.chi3_m2_V2()
n_p = sm.index(sm.F_P_HZ)
print(f"n(1550) = {n_p:.5f}, n(2067) = {sm.index(sm.Q_S * sm.DF_HZ):.5f}, n(1240) = {sm.index(sm.Q_I * sm.DF_HZ):.5f}, "
      f"n(517) = {sm.index(sm.Q_THG * sm.DF_HZ):.5f}")
print(f"chi3 = {chi3:.4e} m^2/V^2 from n2 = {sm.N2_M2_W:.2e} m^2/W (back-converted n2 = {chi3_to_n2(chi3, n0=n_p):.3e})")
for cpw in (20, 40):
    est, lay = sm.preflight_run(cpw, 1.2e-3)
    print(f"{cpw} cpw, L = 1.2 mm: dz = {lay['dz_m'] * 1e9:.1f} nm, n_z = {lay['n_z']}, steps = {lay['n_steps']}, "
          f"preflight {est.seconds / 60:.0f} min on one core")

# %% [markdown]
# ## 1. The cubic polarization of two tones: degeneracy factors
#
# In an isotropic medium the third-order susceptibility has three independent elements,
# $\chi_{ijkl} = \chi_{1122}\delta_{ij}\delta_{kl} + \chi_{1212}\delta_{ik}\delta_{jl} + \chi_{1221}\delta_{il}\delta_{jk}$,
# and for a purely electronic (non-resonant) response all three are equal, so $\chi_{1111} = 3\chi_{1122}$
# (Moysés et al. [2] state the same in the $A, B$ notation, $B = A$ for electronic nonlinear refraction).
# With all fields polarised along $x$ only $\chi_{xxxx} \equiv \chi^{(3)}$ enters: $P_x = \varepsilon_0\chi^{(3)}E_x^3$.
# This is what `KerrMaterial` updates on every edge.
#
# Write the real field as a sum of phasors in the Wakis convention $e^{+i\omega t}$,
# $E = \mathrm{Re}\sum_q a_q e^{iq\,\delta\omega\,t} = \tfrac12\sum_q (a_q e^{i\omega_q t} + {\rm c.c.})$.
# $E^3$ has a factor $1/8$ and one term for every *ordered* choice of three factors. Collecting the terms at a
# frequency $\omega$ and writing $P = \varepsilon_0\,\mathrm{Re}\,p\,e^{i\omega t}$ gives $p = \tfrac{2}{8}N\chi^{(3)}\times$
# (product), with $N$ the number of orderings:
#
# | Process | Frequency | Orderings $N$ | Phasor $p/\chi^{(3)}$ |
# | :--- | :--- | :---: | :--- |
# | SPM of the pump | $f_p + f_p - f_p$ | 3 | $\tfrac34|a_p|^2a_p$ |
# | XPM of the pump by the signal | $f_p + f_s - f_s$ | 6 | $\tfrac64|a_s|^2a_p$ |
# | FWM idler | $f_p + f_p - f_s$ | 3 | $\tfrac34 a_p^2 a_s^*$ |
# | FWM second sideband | $f_s + f_s - f_p$ | 3 | $\tfrac34 a_s^2 a_p^*$ |
# | Third harmonic | $f_p + f_p + f_p$ | 1 | $\tfrac14 a_p^3$ |
#
# XPM is twice SPM, and the third harmonic carries a third of the FWM factor. `sm.polarization_phasors` does not
# use this table: it samples $\chi^{(3)}e(t)^3$ over one period $1/\delta f$ and projects it on the comb, which
# includes every cascade automatically. Here it reproduces the table:

# %%
a = np.zeros(sm.Q_MAX + 1, dtype=complex)
a[sm.Q_P], a[sm.Q_S] = 1.0 * np.exp(0.3j), 0.5 * np.exp(-1.1j)
p = sm.polarization_phasors(a, 1.0)
ex = sm.explicit_drivers(a, 1.0)
rows = [("SPM+XPM (q=4)", p[sm.Q_P], 0.75 * abs(a[sm.Q_P]) ** 2 * a[sm.Q_P] + 1.5 * abs(a[sm.Q_S]) ** 2 * a[sm.Q_P]),
        ("idler (q=5)", p[sm.Q_I], ex[sm.Q_I]), ("2fs-fp (q=2)", p[sm.Q_L], ex[sm.Q_L]),
        ("THG (q=12)", p[sm.Q_THG], ex[sm.Q_THG])]
for name, got, ref in rows:
    print(f"{name:15s} projection {got:+.6f}   table {ref:+.6f}   rel. diff {abs(got - ref) / abs(ref):.1e}")

# %% [markdown]
# ## 2. Undepleted four-wave mixing and third-harmonic generation
#
# A line at $\omega$ driven by a polarization phasor $\varepsilon_0 p(z)$ obeys, in the slowly-varying-envelope
# approximation (SVEA) and with $a = A e^{-ikz}$,
#
# $$\frac{dA}{dz} = -i\,\frac{\omega}{2nc}\,p(z)\,e^{+ikz}.$$
#
# For the idler, $p = \tfrac34\chi^{(3)}a_p^2a_s^*$ carries the wavevector $2k_p - k_s$; with undepleted pump and
# signal and $A_i(0) = 0$,
#
# $$|a_i(L)| = \frac{\omega_i}{2n_ic}\,\frac34\chi^{(3)}\,|a_p|^2|a_s|\;\left|\frac{\sin(\Delta k L/2)}{\Delta k/2}\right|,
# \qquad \Delta k = 2k_p - k_s - k_i .$$
#
# With $I = \tfrac12 c\varepsilon_0 n|a|^2$ and $n_2 = \tfrac34\chi^{(3)}/(c\varepsilon_0n^2)$ this is, to the
# percent-level differences between $n_p, n_s, n_i$, $I_i(L)/I_s(0) = (k_in_2I_pL_{\rm eff})^2$ with
# $L_{\rm eff} = |\sin(\Delta kL/2)/(\Delta k/2)|$: the plane-wave form of the fibre result
# $P_i/P_s = (\gamma P_pL_{\rm eff})^2$, $\gamma = n_2\omega/(cA_{\rm eff})$ (Agrawal [3], Ch. 10). The idler grows as
# $L^2$ while $|\Delta k|L \ll 1$ and oscillates with period $2L_c = 2\pi/|\Delta k|$ beyond. Its power scales as
# $P_p^2P_s$: slope 2 in the pump, 1 in the signal. The second sideband swaps the roles ($P_pP_s^2$).
#
# The third harmonic follows from $p = \tfrac14\chi^{(3)}a_p^3$ in the same way
# (`wakis.nonlinear.thg_conversion_efficiency`), with $\Delta k_{\rm THG} = 3k_p - k_3$. In silica the normal
# dispersion makes $n(517\,{\rm nm}) > n(1550\,{\rm nm})$ and $L_c^{\rm THG}$ only 15 µm, so the harmonic stays
# bounded and oscillates; its power scales as $P_p^3$ and does not depend on the signal.
#
# Kerr phase. SPM and XPM shift the pump wavenumber by $\frac{\omega_p}{2n_pc}\chi^{(3)}(\tfrac34|a_p|^2 + \tfrac64|a_s|^2)$
# (and similarly the other lines), which adds a nonlinear part to $\Delta k$. At the fields used here it is
# below 1 % of the linear mismatch, and the coupled-amplitude reference (Section 5) includes it anyway.

# %%
cont = sm.mismatches()
print(f"continuum (Malitson): dk_FWM = {cont['dk_idler']:.1f} rad/m -> L_c = {np.pi / abs(cont['dk_idler']) * 1e3:.3f} mm;"
      f" dk(2fs-fp) = {cont['dk_low']:.0f} rad/m; dk_THG = {cont['dk_thg']:.0f} rad/m -> "
      f"L_c = {np.pi / abs(cont['dk_thg']) * 1e6:.2f} um")
ph = S["physical"]
print(f"pump {ph['pump_intensity_W_m2'] / 1e13:.1f} GW/cm^2, signal {ph['signal_intensity_W_m2'] / 1e13:.1f} GW/cm^2; "
      f"peak idler / signal intensity in bulk silica: {ph['idler_peak_over_signal_intensity']:.2e}")

# %% [markdown]
# ## 3. Simulation: pump 1550 nm + signal 2067 nm in fused silica
#
# One run (`sm.run_fit`) builds the grid, fills $z>0$ with `KerrMaterial(eps_inf=1, chi3=..., poles=Malitson)`,
# drives the two tones, and after the switch-on has passed the deepest analysed node accumulates
#
# $$a_q(z) = \frac{2}{\sum_n w_n}\sum_n w_n\,E_x(z, t_n)\,e^{-iq\,\delta\omega\,t_n}$$
#
# with a Hann window $w_n$ over four periods $1/\delta f$. On an exact comb the Hann window keeps all lines
# orthogonal (they are at least two frequency bins apart), and it suppresses a slow, non-periodic field that a
# rectangular window would leak into every line (Section 9). The cell below runs a short crystal live
# (40 µm, about 5–20 s); the 0.25 mm and 1.2 mm runs were made on Cloud Batch (Section 10).

# %%
live = sm.run_fit(cpw=20, length_m=40e-6)
m = live["metrics"]
print(f"wall time {live['wall_time_s']:.1f} s, n_z = {live['layout']['n_z']}, steps = {live['layout']['n_steps']}")
for line in ("idler", "low", "thg"):
    print(f"{line:5s}: |a| at 40 um = {m[line]['abs_end_V_m']:.4g} V/m, lattice Green {m[line]['green_abs_end_V_m']:.4g} V/m "
          f"(rel. err {m[line]['rel_err_green_end']:.1e})")
print(f"pump wavenumber shift (SPM + XPM): FIT {m['pump_k_shift_rad_m']:.3f} rad/m, theory "
      f"{m['pump_k_shift_theory_rad_m']:.3f} rad/m")

# %% [markdown]
# ## 4. The output comb
#
# At the end of the 0.25 mm crystal the lock-in spectrum shows the two input tones, the idler and the second
# sideband at the $10^{-3}$–$10^{-2}$ level in power, the third harmonic, and the cascades ($q = 1, 6, 7, \dots$,
# products of the first sidebands with the tones) several orders of magnitude lower. With $\chi^{(3)} = 0$ every
# generated line drops to the lock-in floor (grey).

# %%
show("03_output_comb.png")
mu = S["mutations"]["chi3_zero"]
print("chi3 = 0, amplitude relative to nominal:", {k: f"{v:.1e}" for k, v in mu.items() if k in ("idler", "low", "thg")})

# %% [markdown]
# ## 5. Idler and third harmonic versus length: three references
#
# The simulation is compared with three references of increasing independence:
#
# 1. **Lattice Green's function.** The steady state of the 1D Yee + ADE line driven by a polarization
#    $\varepsilon_0p_j$ on node $j$ is $a_m = -i\,K\,\Delta z\sum_j p_j\,e^{-ik|m-j|\Delta z}$, with the lattice
#    wavenumber $k$ (`wakis.chi2.fit_axis_wavenumber_rad_per_m` with the time-discrete ADE permittivity) and the
#    lattice coupling $K = \tan(k\Delta z/2)/(\varepsilon_d\Delta z)$ ($\to \omega/2nc$). Tutorial 3.2 used it
#    for a uniform pump; here $p_j$ is the cubic projection of the *measured* comb at every node, so pump
#    depletion, SPM/XPM phases and cascades are all inside the drive. No discretisation error, no SVEA.
# 2. **Coupled amplitudes.** `sm.coupled_amplitudes` integrates $dA_q/dz = -iK_q\,p_q\,e^{ik_qz}$ for all 16 comb
#    lines at once (RK4), starting from the measured amplitudes at the first crystal node only. Same lattice
#    $k_q$, $K_q$, but forward-only (SVEA) and independent of the FIT field inside the crystal.
# 3. **Continuum silica.** The same integrator with Malitson $k(\omega)$ and $\omega/2nc$: what real bulk silica
#    does with this input (green dash-dot). It is *not* expected to match the 20 cpw run.

# %%
show("04_idler_vs_length.png")
for name in ("main", "main40"):
    mm = S["runs"][name]["metrics"]
    print(f"{name}: lattice dk_FWM = {mm['lattice_mismatch_rad_m']['dk_idler']:.0f} rad/m; max error / max, "
          + ", ".join(f"{ln}: Green {mm[ln]['rel_err_green_norm_max']:.1e}, coupled {mm[ln]['rel_err_coupled_norm_max']:.1e}"
                      for ln in ("idler", "low", "thg")))

# %% [markdown]
# The three lines in each panel lie on top of each other. At 20 cpw the largest deviation of the FIT idler from the
# lattice Green prediction is $3.7\times10^{-7}$ of its peak, $4\times10^{-5}$ for the 3100 nm sideband and
# $9\times10^{-5}$ for the third harmonic; at 40 cpw $1\times10^{-7}$, $8\times10^{-5}$ and $3\times10^{-5}$. The
# forward-only coupled amplitudes agree to $4\times10^{-4}$ (idler) and $1.6\times10^{-2}$ (THG at 20 cpw): the
# SVEA drops the backward-generated bound wave, whose relative size is $|\Delta k|/(k_3 + 3k_p) \approx 2.5\,\%$ for the
# third harmonic on this grid and $<10^{-3}$ for the idler. The pump wavenumber shift measured from the phase slope
# (SPM + XPM) agrees with $\frac{\omega_p}{2n_pc}\chi^{(3)}(\tfrac34|a_p|^2 + \tfrac64|a_s|^2)$ to $10^{-3}$.
#
# But the 20 cpw idler is **not** what silica does. Its fringe has a period of 0.99 mm and reaches only half the
# physical peak, because the lattice mismatch is $-6.37$ rad/mm against the material $+2.96$ rad/mm: the grid
# reversed the sign. At 40 cpw the lattice mismatch is $+0.89$ rad/mm, still a factor 3.3 too small, and the idler
# keeps growing where real silica has already turned over. The simulation is right about the grid it solves; the
# grid is not yet silica. Section 7 quantifies this.
#
# The third harmonic (below) oscillates with the lattice coherence length 3.6 µm, four times shorter than the
# 14.8 µm of silica, for the same reason: at 20 cpw it is resolved by 6.7 cells per wavelength. Its amplitude
# never grows: about $1.1\times10^{4}$ V/m, i.e. $3.5\times10^{-5}$ of the pump field. (Stored profiles are
# sampled every 0.8 µm, which clips the fringe minima in the plot; the metrics use every node.)

# %%
show("05_third_harmonic.png")

# %% [markdown]
# ## 6. Power scaling and mutations
#
# Five 0.25 mm runs halve and double the pump and the signal power. The idler power must follow $P_p^2P_s$,
# the second sideband $P_pP_s^2$ and the third harmonic $P_p^3$ independent of $P_s$. Three mutations of the FIT
# update (the references are not mutated) must break the agreement: $\chi^{(3)} = 0$; the degeneracy factor
# multiplied by 4/3 (`KerrMaterial(degeneracy_factor=4/3)`, the classic error of dropping the 3/4 when
# converting $n_2$ to $\chi^{(3)}$); and swapped tone powers, which must scale the idler by $E_s/E_p = 1/2$ and
# the second sideband by 2.

# %%
show("06_power_slopes_mutations.png")
print("slopes:", {k: round(v, 4) for k, v in S["slopes"].items()})
for k in ("deg_4_3", "swap"):
    print(k, {ln: round(S["mutations"][k][ln], 4) for ln in ("idler", "low", "thg")})

# %% [markdown]
# Every expectation holds: slopes 1.998 / 1.000 (idler vs pump / signal power), 0.996 / 2.000 (3100 nm sideband),
# 2.985 / 0.0002 (third harmonic); the 4/3 mutant moves all three lines by 1.333 and fails the Green comparison by
# 33 %; swapping the powers scales the idler by 0.501, the sideband by 2.004 and the harmonic by 0.126
# ($=(1/2)^3$). With $\chi^{(3)} = 0$ the idler falls to $5\times10^{-7}$ and the harmonic to $2\times10^{-6}$ of
# nominal; the 3100 nm line stops at $1\times10^{-4}$, the lock-in floor of the slow field that rings near the
# 9.9 µm Malitson pole (Section 9). The THG slope is 0.015 below 3 because the Kerr phase shifts the THG mismatch
# with power and the 0.25 mm probe sits on a fringe slope.
#
# ## 7. Convergence: grid dispersion versus material dispersion
#
# Against its own lattice reference the simulation has no discretisation error left to converge; the error
# at every resolution is set by the drive tail, the window and the reference assumptions (panel a). Against
# real silica, the error is the lattice phase mismatch (panel b), which converges as $O(\Delta z^2)$.

# %%
show("07_convergence.png")
for n, r in S["convergence"].items():
    print(f"{n:8s} cpw={r['cpw']:3d} steps/period={r['steps_per_period']:3d}: dk_FWM = {r['dk_lattice']['dk_idler']:8.0f} rad/m, "
          f"dk_THG = {r['dk_lattice']['dk_thg']:9.0f} rad/m, idler(0.25 mm) = {r['idler_end_V_m']:.4g} V/m")

# %% [markdown]
# The FWM mismatch $2k_p - k_s - k_i$ is a *second difference* of the dispersion relation: it measures its
# curvature (in a fibre $\Delta k \approx -\beta_2\,\Omega^2$ with $\Omega = \omega_p - \omega_s$). The Yee scheme adds
# its own curvature, $k\Delta z \to 2\arcsin(\dots)$, of relative size $(k\Delta z)^2/24$, and in silica near
# 1550 nm the material curvature is small. At 20 cpw the grid's contribution ($\approx -9.3$ rad/mm) is three times
# the material's (+2.96 rad/mm) and flips the sign; the relative error falls as cpw$^{-2}$ (panel b) and is
# 3.2, 0.70 and 0.17 at 20, 40 and 80 cpw. Reaching 5 % on $\Delta k_{\rm FWM}$ needs about 150 cpw: 7.5 times the cells
# of 20 cpw (and, with $\Delta t = T_p/(3\,{\rm cpw})$ above 40 cpw, 3.75 times the steps) in 1D, and $7.5^3$ times
# the cells in 3D. This is Tutorial 3.2's lesson (there $n/\Delta n
# \approx 29$) in a sharper form, and it applies to any time-domain solver with second-order differences.
#
# Practical rule: for FWM, parametric gain or comb design, compute the lattice $\Delta k$ (as `sm.mismatches(cpw)`
# does) before trusting a phase-matching result; design on the continuum with the coupled-amplitude model that the
# FIT run has validated, or use a higher-order or dispersion-corrected scheme. Panel (a) shows what does converge:
# FIT against its own lattice reference stays at $10^{-7}$–$10^{-4}$ at every resolution from 20 to 80 cpw and at
# half the time step. At 10 cpw (3.3 cells per THG wavelength, $k_3\Delta z = 2.5$ rad) the THG comparison
# degrades to 16 %; the error is present at the entry face, so the likely cause is the reflection of the backward
# THG at the index step between the entry medium and the strongly dispersive lattice near cut-off (not verified).
#
# ## 8. Comparison with measurement
#
# **Kerr coefficient.** The only nonlinear input is $n_2 = (1.9\pm0.3)\times10^{-20}$ m$^2$/W, measured at 1028 nm by
# nonlinear ellipse rotation with 180–220 fs pulses (electronic response, thermal contribution excluded) [2]. We use it
# at 1550 nm with $n_0(1550)$; the paper gives no 1550 nm value. The $\pm16\,\%$ uncertainty on $n_2$ is a
# $\pm16\,\%$ uncertainty on every generated *amplitude* ($\pm32\,\%$ in idler power, $\pm47\,\%$ in THG power).
#
# **Dispersion of $\chi^{(3)}$ (panel a).** The same paper measures $n_2 = 2.3$ and $2.7\times10^{-20}$ m$^2$/W at 514
# and 343 nm. A single instantaneous $\chi^{(3)}$ predicts $n_2 \propto 1/n_0^2$, i.e. 3.8 % *lower* at 343 nm than
# at 1028 nm, while the measurement is 42 % higher. The constant-$\chi^{(3)}$ model is therefore accurate for
# processes whose frequencies stay near the measurement band (SPM, XPM, the idler at 1240 nm), and has an
# unquantified error for the third harmonic, whose polarization oscillates at 517 nm and whose susceptibility
# $\chi^{(3)}(-3\omega;\omega,\omega,\omega)$ is a different function of frequency from the Kerr
# $\chi^{(3)}(-\omega;\omega,-\omega,\omega)$. The absolute THG susceptibility of fused silica was measured by
# Gubler and Bosshard [6]; that paper is closed access and was not read, so the THG amplitudes here carry no
# comparison with a THG measurement (open question).
#
# **What bulk silica would do (panel b).** With the validated model on the Malitson dispersion, the 18 GW/cm$^2$ pump
# and 4.4 GW/cm$^2$ signal of the FIT runs convert at most $1.35\times10^{-4}$ of the signal intensity into the
# idler, at $L = L_c = 1.06$ mm; the undepleted sinc$^2$ law agrees to within the Kerr phase correction. Such
# intensities are pulsed-laser intensities; the plane-wave result is the fibre formula with $\gamma = n_2\omega/(cA_{\rm eff})$,
# which is how FWM is usually measured [3, 5], but no fibre or waveguide measurement is compared here.

# %%
show("08_n2_dispersion_and_conversion.png")
for r in S["n2_dispersion"]:
    print(f"{r['wavelength_m'] * 1e9:6.0f} nm: n2 measured {r['n2_measured_m2_W']:.2e}, constant-chi3 model "
          f"{r['n2_model_m2_W']:.2e} m^2/W (ratio {r['n2_measured_m2_W'] / r['n2_model_m2_W']:.2f})")

# %% [markdown]
# ## 9. Limits and failure modes
#
# * **Grid dispersion dominates phase matching.** At 20 cpw the FWM mismatch has the wrong sign and the THG
#   coherence length is 4 times too short (Section 7). FIT results here validate the mixing physics on the grid's
#   own dispersion; physical lengths and efficiencies come from the coupled-amplitude model on the continuum.
# * **Instantaneous, non-dispersive $\chi^{(3)}$.** No Raman response (`KerrMaterial(f_R=0)`; silica has
#   $f_R \approx 0.18$, which would add Raman gain for detunings near 13 THz and modify XPM), no dispersion of
#   $\chi^{(3)}$ (measured $n_2$ rises 42 % from 1028 to 343 nm), no two-photon absorption.
# * **One polarization.** Only $\chi_{xxxx}$ is exercised; cross-polarised FWM needs $\chi_{xxyy}$ and the
#   `coupling="octant"` stencil.
# * **Plane wave, normal incidence, index-matched entry, no exit face.** A real plate adds Fresnel factors at each
#   tone and multiple reflections; a fibre or waveguide adds the modal overlap ($A_{\rm eff}$) and waveguide dispersion.
# * **Lock-in floor.** The lossless 9.9 µm Malitson pole keeps ringing after the switch-on (a slow field near
#   30 THz inside the crystal). A rectangular 2-period window leaked it into every line at $3\times10^{-3}$ of the
#   idler; the 4-period Hann window lowers this to $\sim10^{-6}$ (idler, THG) and $10^{-4}$ (3100 nm line, nearest
#   the pole). The $q = 1$ line (6.2 µm, outside Malitson's range) is dominated by this ringing and is not used.
# * **Time step.** The Sellmeier model has $\varepsilon_\infty = 1$ and a 68 nm pole; the coupled Yee + ADE update is
#   unstable above about $T_p/105$, so $\Delta t = T_p/120$ (Courant number 0.12–0.48 depending on cpw).
# * **Field strength and run time.** $3\times10^8$ V/m (18 GW/cm$^2$) is a pulsed intensity; undepleted mixing scales
#   exactly to lower fields. The 1.2 mm run at 40 cpw took 4.3 h on one core (`wakis.estimate` predicted 46 min:
#   the estimate is about 4–6 times low for 1D Kerr + 3-pole runs); a 2.3 mm attempt at 20 cpw exceeded a 6 h limit.
# * **10 cpw.** The third harmonic is then within 20 % of the lattice cut-off and the comparison fails (16 %).
#
# ## 10. Reproduce
#
# ```bash
# T=tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands
# python $T/run_studies.py --list                 # grid sizes and preflight estimates
# python $T/run_studies.py --run main             # one run per Batch job (main, main40, base, pp_half, ...)
# python $T/run_studies.py --summarize            # data/runs/*.json -> data/summary.json
# python $T/make_figures.py
# pytest tests/test_tut_03_11_kerr_sidebands.py
# ```
#
# ## 11. References
#
# 1. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica", *J. Opt. Soc. Am.* **55**,
#    1205 (1965), doi:[10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205).
# 2. R. M. Moysés, J. V. P. Valverde, R. Cunha, C. R. Mendonça, E. C. Barbano, L. Misoguti, "Precise measurements
#    of the absolute nonlinear refractive index of fused silica using high-repetition-rate femtosecond laser and
#    nonlinear ellipse rotation signal", *ACS Omega* **11**, 48111 (2026),
#    doi:[10.1021/acsomega.6c04354](https://doi.org/10.1021/acsomega.6c04354) (open access, CC-BY 4.0;
#    $n_2$ = 1.9 ± 0.3, 2.3 ± 0.3, 2.7 ± 0.5 $\times10^{-20}$ m$^2$/W at 1028, 514, 343 nm).
# 3. G. P. Agrawal, *Nonlinear Fiber Optics*, 6th ed. (Academic Press, 2019), Ch. 10 (four-wave mixing).
# 4. R. W. Boyd, *Nonlinear Optics*, 4th ed. (Academic Press, 2020), Ch. 1 and 4 (tensor $\chi^{(3)}$,
#    degeneracy factors, isotropic media).
# 5. R. H. Stolen, J. E. Bjorkholm, "Parametric amplification and frequency conversion in optical fibers",
#    *IEEE J. Quantum Electron.* **18**, 1062 (1982), doi:[10.1109/JQE.1982.1071660](https://doi.org/10.1109/JQE.1982.1071660)
#    (first FWM in fibres; not read, cited for history).
# 6. U. Gubler, C. Bosshard, "Optical third-harmonic generation of fused silica in gas atmosphere: absolute value
#    of the third-order nonlinear optical susceptibility $\chi^{(3)}$", *Phys. Rev. B* **61**, 10702 (2000),
#    doi:[10.1103/PhysRevB.61.10702](https://doi.org/10.1103/PhysRevB.61.10702) (not read: closed access; the
#    THG comparison it would allow is an open question).
# 7. Tutorial 3.1 (SPM, the Newton Kerr update) and Tutorial 3.2 (lock-in, lattice Green's function).
