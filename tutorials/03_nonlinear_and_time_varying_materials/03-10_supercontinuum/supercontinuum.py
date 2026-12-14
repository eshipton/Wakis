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
# # Tutorial 3.10 · Supercontinuum generation: soliton fission, Cherenkov radiation and the Raman shift
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-10_supercontinuum/supercontinuum.ipynb)
#
# **Abstract.** A 50 fs pulse at 835 nm with 10 kW peak power enters 15 cm of photonic crystal fibre and leaves
# as a continuum from 495 to 1303 nm. We take apart this standard benchmark of Dudley, Genty and Coen [1] with
# closed-form theory, a generalized nonlinear Schrödinger equation (GNLSE) and full Maxwell. Before simulating we
# predict a soliton order $N = 8.7$, fission after $L_D/N = 7.9$ mm (measured: 7.5 mm), a dispersive (Cherenkov)
# wave between 616 and 684 nm from phase matching (measured centroid: 644 nm), and the Raman self-frequency shift from
# the moment equation (measured $-22.6$ THz from 5 to 15 cm, predicted $-22.3$ THz). A clean $N=1$ soliton puts its
# dispersive wave 0.2 nm from the phase-matching prediction. Wakis FIT then propagates the field itself — Kerr,
# Raman and a two-pole Lorentz host whose *discrete* grid dispersion is fitted to the fibre — for 3 cm, and agrees
# with the GNLSE on the same dispersion on the fission distance, the peak power (0.8 %), the dispersive wave (0.2 nm),
# the Raman shift (0.7 %) and the whole spectrum (0.34 dB rms median). Switching off the Kerr effect, the Raman
# response, or the sign of the odd dispersion orders removes broadening, the soliton's red shift, or moves the
# dispersive wave to the mirror frequency (exact to $5\times10^{-16}$ without self-steepening). Finally 200 noisy
# shots per pulse length show why the continuum is a coherent light source only for short pumps: $\langle|g_{12}|\rangle
# = 0.994$, 0.149 and 0.061 for 50, 100 and 150 fs.
#
# **Prerequisites:** [Tutorial 3.1 · Kerr self-phase modulation](../03-01_kerr_spm/kerr_spm.ipynb) and
# [Tutorial 3.3 · Raman solitons: full Maxwell against the GNLSE](../03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb)
# (the GNLSE, the 1D periodic ring, the Lorentz host fitted on the *discrete* FIT dispersion relation, the
# cycle-averaged Raman fraction and the 1D Maxwell self-steepening factor). Tutorial 3.3 asks *whether* full
# Maxwell and the GNLSE agree; this tutorial uses both to explain *how a white-light source is made*.
#
# ## Learning goals
#
# 1. Predict, before any simulation, the soliton order $N$, the fission length $L_{\rm fiss}\approx L_D/N$, the
#    duration and power of the first ejected soliton, and the wavelength of the dispersive wave from the
#    phase-matching condition $\beta(\omega)-\beta(\omega_s)-\beta_1(\omega_s)(\omega-\omega_s)=\gamma P_s/2$.
# 2. Derive the Raman self-frequency shift of a soliton from the moment equation of the GNLSE, in the full-response
#    form and in its $-\tfrac{8}{15}|\beta_2|T_R/t_s^4$ limit, and know when the limit fails.
# 3. Reproduce the standard photonic-crystal-fibre benchmark (835 nm, 50 fs, 10 kW, 15 cm) with a GNLSE, and
#    measure fission, the dispersive wave and the Raman shift from the simulated field.
# 4. Run the same physics in full Maxwell (Wakis FIT, Kerr + Raman + Lorentz poles) on a host whose grid
#    dispersion is fitted to the fibre, and compare it with the GNLSE on exactly that dispersion.
# 5. Quantify the shot-to-shot coherence $|g_{12}(\lambda)|$ of the continuum and explain why longer pumps at the
#    same peak power give a noisy continuum.
#
# ## Contents
#
# 0. Set-up and mesh
# 1. The benchmark in one page
# 2. Predictions before simulating: fission, phase matching, Raman shift
# 3. The continuum in the GNLSE
# 4. Fission, Cherenkov radiation and the Raman shift, measured
# 5. Full Maxwell: FIT on the fitted host against the GNLSE on the same grid dispersion
# 6. Convergence and the grid-dispersion lesson
# 7. Mutations: switching the mechanisms off one at a time
# 8. Coherence: one photon per mode
# 9. Limits and failure modes
# 10. Reproduce
# 11. References

# %%
import json
import sys
from pathlib import Path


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
    HERE = Path("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-10_supercontinuum")
    sys.path.insert(0, "/content/Wakis")
else:
    HERE = Path.cwd()
    if not (HERE / "sc_model.py").exists():
        HERE = Path(__file__).resolve().parent if "__file__" in globals() else HERE
sys.path.insert(0, str(HERE))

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
# Two models of the same fibre are run side by side (figure below).
#
# * **GNLSE (envelope, fibre frame).** The complex envelope $A(z,T)$ of the fundamental mode on a periodic time
#   window that moves with the pump group velocity; dispersion enters as the integrated operator
#   $D(\Omega)=\beta(\omega_0+\Omega)-\beta_0-\beta_1\Omega$, the Kerr and Raman response as
#   $\gamma\,(1+\Omega/\omega_0)\,A\,[R*|A|^2]$ with $R(t)=(1-f_R)\delta(t)+f_Rh_R(t)$. We reuse the RK4IP
#   integrator of Tutorial 3.3 (`studies/diamond-effective-host/gnlse_diamond.propagate`).
# * **Full Maxwell (Wakis FIT, laboratory frame).** A plane wave $E_x(z,t)$ on a 1D periodic ring (one transverse
#   cell, `SolverFIT3D` with periodic boundaries), in a lossless two-pole Lorentz host carrying
#   `KerrMaterial` (instantaneous $\chi^{(3)}$ plus a Raman oscillator). No envelope, no slowly varying
#   approximation, no unidirectionality: forward and backward waves, third-harmonic generation and the carrier
#   are all resolved. The pulse goes around the ring many times; four probes record $E_x(t)$ and each complete
#   transit window at a probe is the field at one propagation distance.
#
# A 1D medium has no waveguide, so the fibre dispersion has to be *put into the material*: the host's two
# lossless Lorentz poles are fitted so that the **discrete** FIT dispersion relation of the grid,
# $\tfrac{2}{\Delta z}\sin\tfrac{k\Delta z}{2}=\sqrt{\varepsilon(W)}\,\tfrac{W}{c}$ with
# $W=\tfrac{2}{\Delta t}\sin\tfrac{\omega\Delta t}{2}$, reproduces the fibre's integrated dispersion $D(\Omega)$
# over 520–1300 nm (Tutorial 3.3, Sec. 2; `sc_model.fit_host`). We fit $D$, the quantity that enters both the
# propagation equation and the phase-matching condition, rather than $\beta_2$. A lossless Lorentz permittivity
# cannot match a waveguide everywhere (Tutorial 3.3 shows why), so the fit trades the pump $\beta_2$ against the
# band; the table below lists what that costs.
#
# The ring length is one transit time $T=2.5$ ps at the pump group velocity. The grid has
# $\Delta z = 18$ nm ($20$ cells per wavelength at 500 nm in the host, the short edge of the $-40$ dB continuum),
# $12$ nm and $9$ nm for convergence, and the Kerr coefficient is normalised to a reference area of 1 µm$^2$ so that
# $\gamma=\omega_0 n_2/(cA_{\rm ref})=0.11$ W$^{-1}$m$^{-1}$; a 1D run only depends on $\gamma P_0$, so $A_{\rm ref}$
# is a normalisation, not a physical area.
#
# ![Set-up](figures/01_setup_schematic.png)
#
# ![Dispersion on the grid](figures/02_mesh_dispersion.png)

# %%
print("Host fits (sc_model.fit_host; data/hosts/host_<grid>.json)")
print(f"{'grid':10s} {'beta2/PCF':>9s} {'beta3/PCF':>9s} {'ZDW nm':>7s} {'N':>6s} {'L_fiss mm':>9s} "
      f"{'DW(P1) nm':>9s} {'|dD| rad/L_fiss':>15s} | continuous relation: beta2/PCF, ZDW")
for g, h in S["hosts"].items():
    d, cc = h["discrete"], h["continuous"]
    print(f"{g:10s} {d['beta2_ratio']:9.3f} {d['beta3_ratio']:9.3f} {d['zdw_nm'][0]:7.1f} {d['N']:6.2f} "
          f"{d['L_fiss_m'] * 1e3:9.2f} {d['dw_P1_nm'][0]:9.1f} {h['max_band_phase_err_rad_per_Lfiss']:15.2f} | "
          f"{cc['beta2_ratio']:.2f}, {cc['zdw_nm']}")

# %% [markdown]
# **Reading the table.** On its own grid each host reproduces the fibre's $\beta_3$ within 1 %, its zero-dispersion
# wavelength within 6 nm (786 nm against 780 nm) and the dispersive-wave phase matching within 4 nm (619 nm against
# 616 nm with $P_1$); the price is a pump $\beta_2$ 13 % lower than the fibre's, so the host soliton order is
# $N = 9.3$ instead of 8.7 and the fission length estimate 8.4 mm instead of 7.9 mm. The integrated dispersion
# stays within 4 rad per fission length over 520–1300 nm. The FIT-versus-GNLSE comparison of Section 5 uses the
# host's own dispersion on both sides, so this mismatch does not enter it; it only separates the host from the fibre.
# 
# The last two columns are the lesson of Tutorials 3.3 and 3.11 in a sharper form. The *same* poles evaluated with
# the continuous relation $k=\omega\sqrt{\varepsilon(\omega)}/c$ give a $\beta_2$ 1.8–2.7 times the grid's and move
# the zero-dispersion wavelength by 70–160 nm, even at 9 nm cells (40 cells per wavelength at 500 nm). Group-velocity
# dispersion is a small difference of large terms, and over centimetres the grid's own dispersion is larger than the
# fibre's: a host fitted on the continuous relation would put the pump in the wrong dispersion regime. Fitting on
# the discrete relation absorbs the grid dispersion into the poles, which is why the convergence study of Section 6
# refits the host for every grid.
#
# ## 1. The benchmark in one page
#
# The test case is the photonic-crystal-fibre (PCF) simulation that Dudley, Genty and Coen used throughout their
# review [1] and that most open GNLSE codes reproduce [3, 4, 5]. All parameters below are taken from the open-access
# restatement by Melchert and Demircan [2] (Sec. 4 and their Listing 1, CC BY 4.0), which reproduces the review's
# Figs. 18 and 19; the review itself is not open access and was not read for this tutorial.
#
# | quantity | value |
# |---|---|
# | pump | 835 nm, $u_0(t)=\sqrt{P_0}\,\mathrm{sech}(t/t_0)$, $t_0=28.4$ fs (50 fs FWHM), $P_0=10$ kW |
# | dispersion | Taylor series $\beta_2\ldots\beta_{10}$ at 835 nm, $\beta_2=-11.83$ ps$^2$/km, $\beta_3=0.0810$ ps$^3$/km |
# | nonlinearity | $\gamma = 0.11$ W$^{-1}$m$^{-1}$, self-steepening $1+\Omega/\omega_0$ |
# | Raman | Blow–Wood $h_R\propto e^{-t/\tau_2}\sin(t/\tau_1)$, $f_R=0.18$, $\tau_1=12.2$ fs, $\tau_2=32$ fs |
# | length, window | 15 cm (spectra after 14 cm in [2]); 7 ps, $2^{13}$ points |
# | coherence | 200 seeds, one photon per mode, $t_0 = 28.4,\,56.7,\,85.0$ fs, 10 cm |
#
# ## 2. Predictions before simulating
#
# **Soliton order and fission.** With $L_D=t_0^2/|\beta_2|$ and $L_{NL}=1/(\gamma P_0)$ the pulse is a
# higher-order soliton of order $N=\sqrt{L_D/L_{NL}}$. An ideal ($\beta_3=0$, no Raman) $N$-soliton breathes
# periodically; its inverse-scattering spectrum (Satsuma and Yajima [12]) contains $N$ fundamental solitons of durations
# $t_k=t_0/(2N-2k+1)$ and powers $P_k=(2N-2k+1)^2P_0/N^2$, bound together because they share one group velocity.
# Higher-order dispersion and Raman scattering break that degeneracy at the point of maximum compression,
# $L_{\rm fiss}\approx L_D/N$ [1, Eq. 13], and the bound state **fissions** into its constituents [6]; the first one
# is the shortest and most intense.
#
# **Cherenkov (dispersive-wave) radiation.** A fundamental soliton at $\omega_s$ is a rigid object: all its
# frequency components travel with $\beta_1(\omega_s)$ and acquire the same nonlinear phase rate $\gamma P_s/2$
# (for $u=\sqrt{P_s}\,\mathrm{sech}(t/t_s)\,e^{i\gamma P_s z/2}$). Its wavenumber is therefore a straight line in
# $\omega$, $k_s(\omega)=\beta(\omega_s)+\beta_1(\omega_s)(\omega-\omega_s)+\gamma P_s/2$. Linear waves of the fibre
# follow $\beta(\omega)$. Where the two curves cross, the soliton's spectral tail drives a linear wave in phase over
# many dispersion lengths and radiates it [7]:
#
# $$
# D(\Omega)-D(\Omega_s)-D'(\Omega_s)\,(\Omega-\Omega_s)=\frac{\gamma P_s}{2}.
# $$
#
# With only $\beta_2$ and $\beta_3$ and $P_s\to0$ the root is $\Omega_{\rm DW}=-3\beta_2/\beta_3$: anomalous $\beta_2<0$
# and $\beta_3>0$ put the wave on the **blue** side, beyond the zero-dispersion wavelength. Flipping the odd orders
# maps $D(\Omega)\to D(-\Omega)$ and mirrors it to the red side (Section 7). `sc_model.dw_phase_matching` solves the
# full condition on any $D$.
#
# **Raman self-frequency shift.** Multiply the GNLSE by $A^*\,\partial_t$-moments and integrate: the
# Kerr and dispersion terms conserve the mean frequency, the delayed Raman term does not. For a sech soliton
# with intensity $I(t)=P_s\,\mathrm{sech}^2(t/t_s)$ and energy $E=2P_st_s$,
#
# $$
# \frac{d\Omega_c}{dz}=-\frac{\gamma f_R}{E}\int\Omega\,\mathrm{Im}\,H_R(\Omega)\,|\tilde I(\Omega)|^2\,\frac{d\Omega}{2\pi},
# \qquad \tilde I(\Omega)=\frac{\pi P_s t_s^2\,\Omega}{\sinh(\pi\Omega t_s/2)},
# $$
#
# with $H_R(\Omega)=\int h_R(t)e^{i\Omega t}dt$ and $\gamma P_s=|\beta_2|/t_s^2$ (`sc_model.gordon_rate`; Gordon [8]
# derived the equivalent form). For $t_s\gg\tau_1,\tau_2$, $\mathrm{Im}H_R\approx\Omega\langle t\rangle$ and the
# integral collapses to $d\Omega_c/dz=-\tfrac{8}{15}|\beta_2|T_R/t_s^4$ with $T_R=f_R\langle t\rangle$; the steep
# $t_s^{-4}$ is why only the short solitons ejected at fission shift appreciably. For the Blow–Wood response
# $T_R = 1.46$ fs, and for $t_s\lesssim 20$ fs the first-moment form is wrong by tens of percent
# (test `test_gordon_rate_reduces_to_first_moment_law_for_long_solitons`).

# %%
th = S["theory"]
print(f"L_D = {th['L_D_m'] * 1e3:.1f} mm, L_NL = {th['L_NL_m'] * 1e3:.3f} mm, N = {th['N']:.2f}, "
      f"L_fiss = L_D/N = {th['L_fiss_m'] * 1e3:.2f} mm")
print(f"first ejected soliton (N -> {th['N_round']}): t1 = {th['t1_s'] * 1e15:.2f} fs, P1 = {th['P1_W'] / 1e3:.1f} kW")
print(f"zero-dispersion wavelength: {th['zdw_nm'][0]:.1f} nm; T_R (Blow-Wood first moment) = {th['T_R_s'] * 1e15:.2f} fs")
print(f"DW phase matching to a soliton at the pump frequency: linear {th['dw_linear_nm'][0]:.0f} nm, "
      f"with P0 {th['dw_P0_nm'][0]:.0f} nm, with P1 {th['dw_P1_nm'][0]:.0f} nm")
print(f"Raman shift rate of the t1 soliton: first-moment {th['ssfs_first_moment_THz_per_cm_t1']:.0f} THz/cm, "
      f"full response {th['ssfs_gordon_THz_per_cm_t1']:.0f} THz/cm (neither holds for long: the soliton broadens)")

# %% [markdown]
# **What we expect.** The pulse is a soliton of order $N \approx 8.7$; it should compress and fission after
# $\approx 8$ mm, eject a first soliton of a few femtoseconds and $\approx 36$ kW, and shed a dispersive wave on the
# blue side of the 780 nm zero-dispersion wavelength, between 616 nm (phase matched to that soliton) and 684 nm
# (linear limit). The two Raman-shift rates show why the first-moment law cannot be used near fission: for a
# 1.7 fs soliton it overestimates the full-response rate by two orders of magnitude, because the soliton spectrum is
# far wider than the 13 THz Raman gain band. Its validity returns once the solitons have broadened to tens of
# femtoseconds.
#
# ## 3. The continuum in the GNLSE
#
# ![GNLSE evolution](figures/03_gnlse_evolution.png)

# %%
b = S["bench"]
print(f"fission (first peak-power maximum): z = {b['z_fiss_m'] * 1e3:.1f} mm, P = {b['P_fiss_W'] / 1e3:.1f} kW, "
      f"centre {b['lam_s_fiss_nm']:.0f} nm")
for k, v in b["span_minus40dB_nm"].items():
    print(f"  z = {float(k) * 100:5.1f} cm: -40 dB span {v[0]:.0f}-{v[1]:.0f} nm, "
          f"-20 dB span {b['span_minus20dB_nm'][k][0]:.0f}-{b['span_minus20dB_nm'][k][1]:.0f} nm")
for k, v in S["bench_convergence"].items():
    print(f"convergence {k}: rms dB difference (above -40 dB) at 5 / 15 cm = {v['0.050']:.2f} / {v['0.150']:.2f} dB; "
          f"tracked soliton at 15 cm {v['soliton_lam_15cm_nm']:.1f} nm (reference {b['soliton_lam_nm']['0.15']:.1f})")
print(f"photon-number drift over 15 cm: {b['C_ph_max_rel_drift']:.1e}")

# %% [markdown]
# The map shows the textbook sequence [1, 2]: self-phase modulation and compression to the first maximum of the peak
# power at 7.5 mm, a sudden spectral explosion at fission, a blue dispersive wave that separates in time
# (it is slower than the solitons), and a train of solitons whose spectra drift to the red and whose trajectories bend
# to later times as they slow down. After 15 cm the continuum covers 495–1303 nm at $-40$ dB (519–1245 nm at
# $-20$ dB). Melchert and Demircan [2] describe the same benchmark in words: a feature "at z ≈ 1 cm" that indicates
# the onset of soliton fission and, near 7 cm, the onset of soliton–dispersive-wave interaction; their Fig. 2 plots
# the spectrum after 14 cm over 450–1400 nm. We compare against that description and do not digitise their figure. The solution is converged: halving the step or doubling the number of time points changes the
# spectrum at 15 cm by 0.003 dB and 0.15 dB rms, and the tracked soliton wavelength by less than 0.01 nm. The photon
# number, which the GNLSE with Raman and self-steepening conserves, drifts by $10^{-6}$.
#
# ## 4. Fission, Cherenkov radiation and the Raman shift, measured
#
# ![Mechanisms](figures/04_mechanisms.png)

# %%
print(f"DW predicted from the measured soliton at fission ({b['lam_s_fiss_nm']:.0f} nm, {b['P_fiss_W'] / 1e3:.1f} kW): "
      f"{b['dw_pm_measured_soliton_nm']:.0f} nm")
print(f"DW measured, 2-5 cm: band centroid {b['dw_centroid_2_5cm_nm']:.0f} nm, interior peak {b['dw_peak_2_5cm_nm']:.0f} nm")
for w, v in b["ssfs"].items():
    if isinstance(v, dict):
        print(f"Raman shift, z = {w} m: measured {v['measured_THz']:.1f} THz; moment equation with t_s = FWHM/1.763: "
              f"{v['gordon_fwhm_THz']:.1f} THz, with t_s from the peak power: {v['gordon_power_THz']:.1f} THz")
print(f"same soliton without Raman (f_R = 0), z = 2-5 cm: {b['ssfs']['raman0_0.02-0.05_measured_THz']:+.1f} THz")
print("tracked soliton centre:", {k: round(v) for k, v in b["soliton_lam_nm"].items()})

# %% [markdown]
# **Fission.** The peak power peaks at 7.5 mm, 5 % before the $L_D/N$ estimate, at 37.9 kW (ideal first soliton:
# 35.7 kW).
# 
# **Dispersive wave.** Phase matching the measured soliton at fission (801 nm, 37.9 kW) predicts 624 nm; the
# dispersive-wave band (560–700 nm) has its centroid at 644 nm and its strongest interior peak at 657 nm between
# 2 and 5 cm. Both lie inside the predicted bracket 616–684 nm, but the 20–30 nm offset from the fission estimate is
# real: the radiating object is not a clean fundamental soliton at that moment, its power falls as it radiates (which
# moves the resonance towards the linear root), and later solitons radiate at other wavelengths. The phase-matching
# formula itself is exact for a clean case: an $N=1$ soliton of 10 fs at 835 nm without Raman (Section 7) puts its
# dispersive wave at 678.7 nm after 2 cm, against 678.9 nm predicted with its launch power and 684.0 nm in the linear
# limit.
# 
# **Raman shift.** The tracked (reddest) soliton moves from 801 nm at fission to 987 nm at 2 cm, 1067 nm at 5 cm
# and 1161 nm at 15 cm. Without Raman (Section 7) it stops near 960 nm: the first jump is the recoil from
# dispersive-wave emission, the rest is Raman. Between 2 and 5 cm the soliton shifts by $-22.7$ THz; the moment
# equation integrated along its measured duration gives $-14.0$ THz with $t_s=\mathrm{FWHM}/1.763$ and $-26.3$ THz with
# the duration implied by its peak power, $t_s=\sqrt{|\beta_2|/\gamma P_s}$. The two estimates differ by a factor of
# two because the rate scales as $t_s^{-4}$ and a soliton that is still shedding radiation is not a clean sech. Between
# 5 and 15 cm the soliton has relaxed: the measured shift is $-22.6$ THz and the FWHM-based prediction $-22.3$ THz.
#
# ## 5. Full Maxwell: FIT against the GNLSE on the same grid dispersion
#
# ![FIT vs GNLSE](figures/05_fit_vs_gnlse.png)

# %%
f = S["fit"]["main"]
r = f["refs"]["dz18"]
print(f"FIT main run: {f['nz']} cells x {f['steps']} steps, {f['wall_s'] / 3600:.2f} h, "
      f"{f['us_per_cell_step'] * 1e3:.0f} ns per cell-step, max|E|/E0 = {f['max_abs_E_over_E0']:.2f}, finite = {f['finite']}")
print(f"{'':28s} {'FIT':>10s} {'GNLSE(host)':>12s}")
print(f"{'fission z [mm]':28s} {f['z_fiss_m'] * 1e3:10.2f} {r['z_fiss_m'] * 1e3:12.2f}")
print(f"{'peak power at fission [kW]':28s} {f['P_fiss_W'] / 1e3:10.1f} {r['P_fiss_W'] / 1e3:12.1f}")
print(f"{'DW centroid, last 5 mm [nm]':28s} {f['dw_centroid_late_nm']:10.1f} {r['dw_centroid_late_nm']:12.1f}")
print(f"{'soliton centre at end [nm]':28s} {f['soliton_lam_end_nm']:10.1f} {r['soliton_lam_end_nm']:12.1f}")
print(f"{'Raman shift measured [THz]':28s} {f['ssfs_shift_THz_measured']:10.1f} {r['ssfs_shift_THz_measured']:12.1f}")
print(f"{'Raman shift, moment eq. [THz]':28s} {f['ssfs_shift_THz_gordon']:10.1f} {r['ssfs_shift_THz_gordon']:12.1f}")
print(f"DW predicted from FIT's own soliton at fission: {f['dw_pm_measured_soliton_nm']:.0f} nm")
print("spectral rms difference FIT vs GNLSE(host) [dB, where either > -30 dB]:", r["rms_dB_at"],
      f"median {r['rms_dB_median']:.2f}, max {r['rms_dB_max']:.2f}")

# %% [markdown]
# **Agreement.** The full-Maxwell run (25 280 cells, 3.05 million steps, 9.6 h on one core of a Cloud Batch
# n2-standard-4, 0.45 µs per cell-step) and the GNLSE on the same discrete host dispersion agree on every mechanism of
# the continuum to the sampling resolution of the probes (one spectrum every 0.114 mm):
# 
# * fission (the maximum of the peak power) at 7.39 mm against 7.51 mm, adjacent probe samples on a flat maximum,
#   with peak powers 37.32 and 37.63 kW (0.8 %);
# * the dispersive wave, band centroid over the last 5 mm 663.05 nm against 663.22 nm;
# * the Raman-shifted soliton, at 1017.6 nm against 1017.4 nm at 2.96 cm, shifting by $-8.58$ against $-8.64$ THz
#   between 2 and 2.96 cm (moment equation: $-5.9$ to $-8.8$ THz, the bracket of Section 4);
# * whole spectra within 0.14, 0.19 and 0.47 dB rms at 0.5, 1 and 2 cm wherever either is above $-30$ dB (median over
#   all 259 distances 0.34 dB, worst 0.92 dB).
# 
# The residual is not a discretisation error (the GNLSE uses the grid's own dispersion): it is what the envelope
# equation leaves out and Maxwell keeps — the backward-projected field, forward third-harmonic generation and the
# approximations behind the cycle-averaged Raman fraction — which Tutorial 3.3 budgets term by term. Using the textbook
# self-steepening factor 1 instead of the 1D Maxwell value $2-n_g/n_0 = 0.977$ in the GNLSE raises the median
# difference to 0.53 dB.
# 
# **Host against fibre.** The host fissions where the fibre does (7.4–7.5 mm against 7.5 mm, at 37.3 against
# 37.9 kW) although its $L_D/N$ estimate is 8.4 mm: the estimate is only a scale. Its dispersive wave sits 19 nm
# redder (663 against 644 nm over the last 5 mm), as its weaker pump $\beta_2$ predicts, and again lies about 35 nm
# redder than the phase-matching estimate from the soliton at fission (627 nm), the same pattern as in the fibre. The total electromagnetic energy of
# the Maxwell run falls by 3.6 % over 3 cm: the Raman oscillator absorbs the energy difference of every photon that is
# shifted to the red, while the photon number is conserved.
#
# ## 6. Convergence and the grid-dispersion lesson
#
# ![Convergence](figures/06_convergence.png)

# %%
print("Convergence set: 1.2 cm in a 1.0 ps ring, each FIT run against the GNLSE on its own grid's dispersion")
print(f"{'run':14s} {'dz nm':>6s} {'dt as':>7s} {'fiss mm':>8s} {'P kW':>6s} {'lam_s nm':>8s} {'DW nm':>7s} "
      f"{'sol nm':>7s} {'rms dB median/max':>18s}")
for run in ("dz18_short", "dt_half_short", "dz12_short", "dz9_short"):
    if run not in S["fit"]:
        print(run, "pending")
        continue
    e = S["fit"][run]
    rr = list(e["refs"].values())[0]
    print(f"{run:14s} {e['dz_m'] * 1e9:6.0f} {e['dt_s'] * 1e18:7.1f} {e['z_fiss_m'] * 1e3:8.2f} {e['P_fiss_W'] / 1e3:6.2f} "
          f"{e['lam_s_fiss_nm']:8.1f} {e['dw_centroid_late_nm']:7.1f} {e['soliton_lam_end_nm']:7.1f} "
          f"{rr['rms_dB_median']:9.2f}/{rr['rms_dB_max']:.2f}")
for k in ("dz18_cont", "dz18_stdshock"):
    rr = S["fit"]["main"]["refs"][k]
    print(f"control {k}: median rms {rr['rms_dB_median']:.2f} dB, fission {rr['z_fiss_m'] * 1e3:.2f} mm "
          f"at {rr['P_fiss_W'] / 1e3:.1f} kW, DW {rr['dw_centroid_late_nm']:.1f} nm, soliton {rr['soliton_lam_end_nm']:.1f} nm")


# %% [markdown]
# **Convergence.** Each convergence run is compared with the GNLSE on its *own* grid's discrete dispersion (the host
# is refitted for every grid, so all four realise nearly the same fibre model: phase-matched dispersive wave 618.9–619.1 nm).
# Across 18, 12 and 9 nm cells and a halved time step the physics does not move: fission at 7.46–7.55 mm and
# 37.4–37.9 kW, dispersive-wave centroid 653.8–654.4 nm and soliton centre 944.7–945.6 nm at 1.2 cm. The FIT-versus-GNLSE
# spectral residual falls from 0.14 dB (18 nm) to 0.08 dB (12 nm) and 0.06 dB (9 nm) rms median, roughly as
# $\Delta z^{1.3}$, and does not change when the time step is halved (0.14 dB; a full 3 cm run with
# the halved time step, 16.2 h, reproduces the main run: 0.34 dB median, dispersive wave 663.1 nm, soliton 1017.9 nm).
# The full 3 cm run on 12 nm cells (18.9 h) confirms the trend at the full length: median 0.19 dB and worst 0.55 dB
# (0.34 and 0.92 dB on 18 nm cells), dispersive wave 663.0 nm, soliton 1017.7 nm. (A 3 cm run on 9 nm cells exceeded
# the 20 h Batch limit and is not used.) So part of the residual of Section 5 is
# spatial discretisation that the discrete-dispersion fit does not absorb (the nonlinear update and the coupling of
# forward and backward waves are not exactly the continuum's), and the rest is the envelope model.
# 
# **The grid-dispersion control.** The GNLSE run on the *continuous* relation of the 18 nm host — what one would
# naively call "the material" — fissions at 4.6 mm with 80 kW and misses the Maxwell spectrum by 15 dB rms. At 20 cells
# per wavelength the grid's own dispersion is not a small correction to the group-velocity dispersion of a fibre; it
# is larger than it.
#
# ## 7. Mutations: switching the mechanisms off one at a time
#
# ![Mutations](figures/07_mutations.png)

# %%
mu = S["gnlse_mutations"]
print(f"{'PCF, 5 cm':16s} {'-20 dB span nm':>16s} {'soliton nm':>10s} {'E blue':>7s} {'E red':>7s}")
for k in ("base", "gamma0", "raman0", "b3flip", "b3flip_raman0"):
    v = mu[k]
    print(f"{k:16s} {v['span_minus20dB_end_nm'][0]:7.0f}-{v['span_minus20dB_end_nm'][1]:<8.0f} "
          f"{v['soliton_lam_end_nm']:10.0f} {v['energy_frac_blue']:7.3f} {v['energy_frac_red']:7.3f}")
print("clean N = 1 soliton, 10 fs, 2 cm, no Raman:")
for k in ("n1", "n1_noshock", "n1_b3flip", "n1_b3flip_noshock"):
    v = mu[k]
    dw = v["dw_red_nm"] if "b3flip" in k else v["dw_blue_nm"]
    print(f"  {k:18s} DW {dw:7.1f} nm; phase matching with P0 {v['dw_pm_P0_nm'][0]:7.1f} nm, "
          f"linear {v['dw_pm_linear_nm'][0]:7.1f} nm")
print(f"mirror test |Omega_red + Omega_blue| / Omega_blue: no shock {mu['mirror_rel_err_noshock']:.1e}, "
      f"with self-steepening {mu['mirror_rel_err_shock']:.3f}")
for run in ("raman_off", "kerr_off"):
    if run in S["fit"]:
        print("FIT", run, {k: v for k, v in S["fit"][run].items() if k != "refs"})


# %% [markdown]
# Each mechanism has a switch, and each switch changes exactly what the theory says it should:
# 
# * **$\gamma=0$** (GNLSE) and **$\chi^{(3)}=0$** (FIT): no broadening at all. The FIT spectrum after 1.46 cm differs
#   from the first sample by $2\times10^{-7}$ dB and the electromagnetic energy by $2\times10^{-12}$: the Lorentz host,
#   the probes and the launch add no spurious nonlinearity.
# * **$f_R=0$**: fission and the dispersive wave survive, the Raman shift does not. In the fibre the tracked soliton
#   stops near 960 nm (the jump from 835 nm is the recoil from dispersive-wave emission) instead of reaching 1067 nm at
#   5 cm; between 2 and 5 cm it moves by $+3.4$ THz instead of $-22.7$ THz. FIT shows the same (968 nm against 1018 nm
#   at 2.96 cm) and still agrees with its GNLSE reference to 0.30 dB median.
# * **odd orders flipped** ($\beta_3\to-\beta_3$, with $\beta_5,\beta_7,\beta_9$, i.e. $D(\Omega)\to D(-\Omega)$): the
#   dispersive wave moves to the red side. For the clean $N=1$ soliton without self-steepening the GNLSE is symmetric
#   under this flip combined with $t\to-t$, and the red dispersive wave lands at the mirror frequency of the blue one to
#   $5\times10^{-16}$ (1074.4 nm against 682.8 nm). Self-steepening breaks the symmetry: with it the red wave sits at
#   1060.3 nm, 7.8 % closer to the pump in frequency than the mirror of the blue one, while the blue wave (678.7 nm)
#   lands 0.2 nm from the phase-matching prediction with the launch power.
# * **wrong grid model** (Section 6): a GNLSE with the host's *continuous* dispersion disagrees with FIT by 13–18 dB.
# 
# A lossless Lorentz host cannot have $\beta_3<0$ at an anomalous pump (its $\beta_2$ rises monotonically above an
# infrared pole; Tutorial 3.3), so the odd-order flip is a GNLSE-only mutation.
#
# ## 8. Coherence: one photon per mode
#
# Every real pump pulse carries quantum noise. Seeding each run with one photon per spectral mode and random
# phase (`sc_model.one_photon_per_mode_noise`; 2.39e9 photons in the pulse against 6609 noise photons in the
# window) and propagating 200 independent shots gives the first-order degree of coherence
#
# $$
# |g_{12}(\lambda)|=\left|\frac{\langle A_i^*(\lambda)A_j(\lambda)\rangle_{i\neq j}}{\langle|A(\lambda)|^2\rangle}\right|
# $$
#
# [9], 1 for a shot-to-shot identical spectrum and near 0 for random phases.
#
# ![Coherence](figures/08_coherence.png)

# %%
for k, v in S["coherence"].items():
    print(f"t0 = {k} fs (N = {v['N']:.1f}): <|g12|> = {v['g12_mean_weighted']:.3f} "
          f"(halves {v['g12_mean_halves'][0]:.3f} / {v['g12_mean_halves'][1]:.3f}), "
          f"mean over the -20 dB band {v['g12_mean_in_minus20dB_band']:.3f}")

# %% [markdown]
# The 50 fs (FWHM) pump gives a continuum with $\langle|g_{12}|\rangle = 0.994$: soliton fission is a deterministic
# process seeded by the pulse itself, so every shot is the same. At the same 10 kW the 100 fs and 150 fs pumps have
# $N = 17.3$ and $25.9$ and give $0.149$ and $0.061$. Their fission length grows as $L_D/N = t_0/\sqrt{\gamma P_0|\beta_2|}
# \propto t_0$, while modulation instability amplifies the noise with a peak power gain $2\gamma P_0$ that does not
# depend on $t_0$ at all. The longer the pulse waits before it fissions, the more e-folds of noise amplification the
# continuum inherits, until it grows out of noise and loses its phase. This is the $N\lesssim 10$ rule of thumb for
# coherent supercontinua discussed in [1, 9], reproduced here with 200 seeds per duration (the two halves of each
# ensemble agree within 0.004). Melchert and Demircan [2] compute the same three cases (their Fig. 4, after Fig. 19
# of [1]); we did not extract numbers from that figure.
#
# ## 9. Limits and failure modes
#
# 1. **A 1D plane wave is not a fibre.** There is no mode profile, no frequency-dependent effective area and no
#    transverse field; $\gamma$ is imposed through a reference area. The fibre's dispersion is carried by a lossless
#    two-pole Lorentz material, which cannot match a waveguide $D(\Omega)$ everywhere: the fit trades a 13 % low pump
#    $\beta_2$ for a phase error below 4 rad per fission length over 520–1300 nm. Outside that band the host and the
#    fibre part ways; so do the fibre's own Taylor series and any real fibre (the series is a fit near the pump).
# 2. **Grid dispersion dominates group-velocity dispersion.** Evaluated with the continuous relation, the hosts'
#    $\beta_2$ is 1.8–2.7 times the grid's even at 9–18 nm cells; a host fitted that way would be in the wrong
#    dispersion regime, and the GNLSE on that relation misses FIT by 13–18 dB. Always fit, and compare, on the
#    discrete relation.
# 3. **Length.** FIT covers 3 cm of the 15 cm benchmark: fission, dispersive-wave emission and the start of the Raman
#    shift. 15 cm needs a five times longer run in a wider ring (content spreads over the 7 ps window by then); at the
#    measured 0.45 µs per cell-step that is about 5.6 days on one core (70 800 cells in a 7 ps ring, 15 million
#    steps). `wakis.estimate` predicted 0.84 h for the 9.6 h
#    main run: it does not yet include the cost of a Kerr + Raman + two-pole update on every edge.
# 4. **Ring wrap-around.** The ring is periodic in $z$, the GNLSE window in $t$; they agree only while the radiation
#    stays inside one transit time (checked: $<10^{-8}$ of the energy outside the analysis window at 3 cm).
# 5. **Coherence is GNLSE-only and includes input noise only.** One photon per mode, no spontaneous Raman noise, 200
#    shots; 200 FIT runs of 3 cm would take 80 core-days. Spontaneous Raman scattering is a further noise source that
#    is not modelled here.
# 6. **Diagnostics have definitions.** The dispersive-wave "position" is a band centroid (560–700 nm) or an interior
#    peak, the tracked soliton is the reddest peak above 20 % of the maximum, and $t_s$ is either the FWHM or the
#    power-implied width. Phase matching places the wave within the bracket of the soliton parameters (±30 nm in the
#    benchmark, 0.2 nm for a clean soliton); the moment equation is only as good as $t_s^{-4}$ allows.
# 7. **Raman model.** The Blow–Wood single damped oscillator [10, 11] reproduces the main Raman peak of silica but not
#    its shoulder; its first moment is $T_R = 1.46$ fs.
# 8. **No experiment.** The benchmark is a simulation case; agreement here is between independent solvers and with
#    closed-form theory, not with a measured spectrum.
#
# ## 10. Reproduce
#
# Nothing heavy runs in this notebook; it reads `data/summary.json` and the committed figures.
#
# | step | command | where |
# |---|---|---|
# | host fits | `python fit_run.py --fit-hosts` | laptop, seconds |
# | FIT runs | `python fit_run.py --run main` (also `dz12`, `dz9`, `dt_half`, `raman_off`, `kerr_off`) | Cloud Batch, one n2-standard-4 per run |
# | GNLSE studies | `python gnlse_studies.py --task all` | Cloud Batch, n2-standard-16 |
# | reduction | `python fit_analysis.py --run main dz12 dz9 dt_half raman_off kerr_off`, `python summarize.py` | laptop |
# | figures | `python make_figures.py` | laptop |
#
# The raw probe traces (`data/fit_runs/*.npz`, 10–40 MB each) stay on Cloud Storage
# (`gs://cloud-code-511302-autoresearch/runs/t310-*/`); `data/fit/*_reduced.npz` holds the spectra used here.
#
# ## 11. References
#
# 1. J. M. Dudley, G. Genty, S. Coen, "Supercontinuum generation in photonic crystal fiber," Rev. Mod. Phys. 78,
#    1135–1184 (2006). doi:10.1103/RevModPhys.78.1135 (not open access; parameters taken from [2]).
# 2. O. Melchert, A. Demircan, "GNLStools.py: A generalized nonlinear Schrödinger Python module implementing
#    different models of input pulse quantum noise," SoftwareX 20, 101232 (2022). doi:10.1016/j.softx.2022.101232;
#    arXiv:2206.07526 (CC BY 4.0).
# 3. J. Hult, "A fourth-order Runge–Kutta in the interaction picture method for simulating supercontinuum
#    generation in optical fibers," J. Lightwave Technol. 25, 3770–3775 (2007). doi:10.1109/JLT.2007.909373
# 4. P. Redman et al., "gnlse-python: Open source software to simulate nonlinear light propagation in optical
#    fibers," arXiv:2110.00298 (2021).
# 5. Tutorial 3.3 of this series and `studies/diamond-effective-host/` (GNLSE integrator, host fit, launch).
# 6. A. V. Husakou, J. Herrmann, "Supercontinuum generation of higher-order solitons by fission in photonic crystal
#    fibers," Phys. Rev. Lett. 87, 203901 (2001). doi:10.1103/PhysRevLett.87.203901
# 7. N. Akhmediev, M. Karlsson, "Cherenkov radiation emitted by solitons in optical fibers," Phys. Rev. A 51,
#    2602–2607 (1995). doi:10.1103/PhysRevA.51.2602
# 8. J. P. Gordon, "Theory of the soliton self-frequency shift," Opt. Lett. 11, 662 (1986).
#    doi:10.1364/OL.11.000662
# 9. J. M. Dudley, S. Coen, "Coherence properties of supercontinuum spectra generated in photonic crystal and
#    tapered optical fibers," Opt. Lett. 27, 1180 (2002). doi:10.1364/OL.27.001180
# 10. R. H. Stolen, J. P. Gordon, W. J. Tomlinson, H. A. Haus, "Raman response function of silica-core fibers,"
#     J. Opt. Soc. Am. B 6, 1159 (1989). doi:10.1364/JOSAB.6.001159
# 11. K. J. Blow, D. Wood, "Theoretical description of transient stimulated Raman scattering in optical fibers,"
#     IEEE J. Quantum Electron. 25, 2665–2673 (1989). doi:10.1109/3.40655
# 12. J. Satsuma, N. Yajima, "Initial value problems of one-dimensional self-modulation of nonlinear waves in
#     dispersive media," Prog. Theor. Phys. Suppl. 55, 284–306 (1974). doi:10.1143/PTPS.55.284
