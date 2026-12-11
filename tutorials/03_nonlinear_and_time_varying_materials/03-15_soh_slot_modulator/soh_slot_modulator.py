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
# # Tutorial 3.15 · Silicon-organic hybrid slot electro-optic modulator
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/soh_slot_modulator.ipynb)
#
# **Abstract.** A silicon slot waveguide squeezes the quasi-TE optical mode into a gap of 100-200 nm between two
# silicon rails, because the normal component of $\mathbf D$ is continuous and the field must jump by
# $\varepsilon_\mathrm{Si}/\varepsilon_\mathrm{EO}\approx 3.7$ into the low-index gap (Almeida *et al.* 2004 [1]). In a
# silicon-organic hybrid (SOH) modulator the same gap is filled with a poled electro-optic (EO) polymer and the rails
# are connected to the metal electrodes through thin doped-silicon slabs, so the *modulating* voltage also drops
# across the gap: the optical and the RF field are concentrated in the same 0.04 µm$^2$. That is how Kieninger
# *et al.* (2018) [2] reached $U_\pi L = 0.32$ V·mm with the chromophore JRD1, more than ten times below the
# thin-film LiNbO$_3$ modulator of Tutorial 3.14. This tutorial reuses the 3.14 machinery (FIT electrostatics,
# `solve_modes`, perturbation theory checked by exact re-solves, a 3D time-domain phase measurement) and adds the
# physics that is new here: (i) conductor rails, which put the full drive voltage across the slot at DC, and the
# RC charging through the slabs that limits it at high frequency (analytic, cited, not simulated); (ii) the poled
# polymer as a uniaxial medium with $r_{13} = r_{33}/3$ along the local poling field; (iii) the discrete slot-field
# enhancement, validated against the $\mathbf D$-continuity ratio with its first-order grid error; (iv) the
# free-carrier absorption of the doped slabs (Soref-Bennett) against the RC bandwidth.
#
# **Prerequisites:** **Tutorial 3.14** (Pockels effect, FIT electrostatics, overlap $\Gamma$, push-pull $V_\pi L$) and
# Chapter 6 (`solve_modes`, Tutorial 6.4 strip-to-slot converter); see the [chapter README](../README.md).
#
# ---
#
# ## Learning goals
#
# 1. **Derive** the slot-field enhancement from normal-$\mathbf D$ continuity and show how a FIT grid reproduces it,
#    with an $O(h)$ error that sets how many cells the slot needs.
# 2. **Explain** why the doped rails put the whole voltage across the slot at DC, and why the slot then forms an
#    RC low-pass with the slab resistance.
# 3. **Model** a poled polymer (point group $C_{\infty v}$) as a uniaxial EO medium with its axis along the local
#    poling field, and compute $\Gamma$ and $V_\pi L$ versus slot width, checked by exact mode re-solves.
# 4. **Quantify** the trade-off between slab doping (RC bandwidth) and free-carrier optical loss.
# 5. **Verify** the phase shift of a biased slot section in a 3D time-domain FIT run.
#
# ## Contents
#
# 1. [Slot physics from first principles](#1.-Slot-physics-from-first-principles)
# 2. [Device, materials and assumptions](#2.-Device,-materials-and-assumptions)
# 3. [The RF field: conductor rails](#3.-The-RF-field:-conductor-rails)
# 4. [The slot mode and its field enhancement](#4.-The-slot-mode-and-its-field-enhancement)
# 5. [Poled polymer, overlap and $V_\pi L$](#5.-Poled-polymer,-overlap-and-V_\pi-L)
# 6. [Free-carrier loss against RC bandwidth](#6.-Free-carrier-loss-against-RC-bandwidth)
# 7. [Time-domain cross-check](#7.-Time-domain-cross-check)
# 8. [Limits & failure modes](#8.-Limits-&-failure-modes)
# 9. [References](#9.-References)
#
# ![Set-up: strip-loaded Si slot waveguide filled with poled EO polymer; push-pull Mach-Zehnder](figures/01_setup_schematic.png)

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
    os.chdir("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator")

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE))
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

import matplotlib  # noqa: E402

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import numpy as np  # noqa: E402

try:
    from IPython.display import Image, display
except ImportError:  # plain python

    def display(*_a, **_k):
        """No-op outside a notebook."""

    def Image(*_a, **_k):
        """Placeholder outside a notebook."""


import soh_model as sm  # noqa: E402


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
# ## 1. Slot physics from first principles
#
# **Optical enhancement.** At a charge-free interface between media 1 and 2, Gauss's law on a pill box gives
# continuity of the normal displacement, $\varepsilon_1E_{n,1} = \varepsilon_2E_{n,2}$, while Faraday's law on a
# thin loop gives continuity of the tangential $\mathbf E$. For the quasi-TE mode of two Si rails, $E_x$ is
# *normal* to the vertical slot walls, so just inside the slot
#
# $$ \frac{E_x^\mathrm{slot}}{E_x^\mathrm{Si}} = \frac{\varepsilon_\mathrm{Si}}{\varepsilon_\mathrm{EO}}
#    = \frac{n_\mathrm{Si}^2}{n_\mathrm{EO}^2} \approx 3.7 . $$
#
# If the slot is narrower than the decay length of the field in the low-index material,
# $1/\gamma_\mathrm{EO} = 1/(k_0\sqrt{n_\mathrm{eff}^2 - n_\mathrm{EO}^2})$, about 200 nm here (printed below), the enhanced field
# fills the whole slot (Almeida *et al.* [1]): this is a *continuum* statement, not a resonance, and it holds at
# any wavelength. The TM-like mode ($E$ along the walls) is not enhanced.
#
# **On the FIT grid.** The grid nodes sit on the walls; $E_x$ lives on $x$-edges entirely inside either the Si or
# the polymer, half a cell from the wall. FIT enforces $\nabla\cdot\mathbf D = 0$ on the dual cell around each wall
# node exactly (it is the divergence of a discrete curl), which reads
# $\varepsilon_\mathrm{EO}E_x^{(+)} - \varepsilon_\mathrm{Si}E_x^{(-)} = O(h)\cdot(\partial_yD_y + \partial_zD_z)$.
# The *discrete* ratio of the two edge samples therefore tends to $\varepsilon_\mathrm{Si}/\varepsilon_\mathrm{EO}$
# with an $O(h)$ error, also because the two samples are $h/2$ away from the wall where the field varies on the
# scale $1/\gamma$. The slot thus needs *sub-slot* resolution; Section 4 measures the first-order convergence.
#
# **RF concentration.** The rails and slabs are doped silicon. A doped semiconductor screens a field within its
# dielectric relaxation time $\tau_\mathrm{d} = \varepsilon_\mathrm{Si}\varepsilon_0\rho$, which is well below a
# picosecond for the doping levels used (printed below), so at the drive frequencies each rail is an equipotential
# conductor: the full drive voltage $U$ appears between the rails and the slot field is $E\approx U/w$ — not the
# $U/g$ of a coplanar gap of several microns as in Tutorial 3.14. The price is that the slot is a capacitor $C'$
# (per unit length) charged through the slab resistance $R'$ on each side: the slot voltage follows
# $H_\mathrm{RC}(\omega) = 1/(1 + j\omega\tau)$, $\tau = 2R'C'$ (the RC element of the equivalent circuit of Zwickel
# *et al.* [4], Eq. 11, where it is written $C_S/G_S$ for the pair of slots). This RC limit is treated analytically
# here; the full travelling-wave model of [4] (electrode loss, impedance and velocity mismatch) is not simulated.

# %%
for n in (1e16, 1e17, 1e18, 1e19):
    print(f"N_D = {n:.0e} cm^-3: mu_n = {sm.electron_mobility_cm2(n):6.1f} cm^2/Vs, rho = {sm.resistivity_ohm_m(n) * 100:.3e} Ohm cm, "
          f"tau_d = {sm.dielectric_relaxation_s(n) * 1e15:.1f} fs, alpha_FCA = {sm.fca_alpha_per_m(n) / 100:.3g} 1/cm")
gamma_eo = sm.K0 * np.sqrt(2.17**2 - sm.N_EO**2)
print(f"eps_Si/eps_EO = {sm.EPS_OPT_SI / sm.EPS_OPT_EO:.3f};  1/gamma_EO at n_eff = 2.17: {1e9 / gamma_eo:.0f} nm")

# %% [markdown]
# ## 2. Device, materials and assumptions
#
# **Device.** Two Si rails (240 nm × 220 nm) separated by the slot $w$, on the buried oxide (BOX), connected by
# 70 nm Si slabs to the metal vias 1.66 µm away; the EO polymer fills the slot and covers the chip. In a push-pull
# Mach-Zehnder modulator (MZM) each arm is such a phase shifter, driven by a ground-signal-ground (GSG) line. The
# polymer is poled once at its glass transition with a voltage across the two floating grounds, so the poling field
# points the same way through both slots while the RF field of the signal line points opposite ways in the two
# arms: push-pull for free [2]. With $\Delta n_\mathrm{eff} = \mp\tfrac12 n_\mathrm{EO}^3 r_{33}\Gamma U/w$ in the
# two arms,
#
# $$ U_\pi L = \frac{\lambda}{4\,|\partial n_\mathrm{eff}/\partial U|} = \frac{\lambda\, w}{2\,n_\mathrm{EO}^3 r_{33}\,\Gamma}, $$
#
# the relation used by Kieninger *et al.* [2] (and the 3.14 formula with the electrode gap replaced by $w$).
#
# | quantity | value | source |
# |---|---|---|
# | $n_\mathrm{Si}$ (1550 nm) | Sellmeier | Salzberg & Villa 1957 [7] (`wakis.material_library`) |
# | $n_{\mathrm{SiO_2}}$ | Sellmeier | Malitson 1965 [8] |
# | $n_\mathrm{EO}$ (JRD1) | 1.81 | Kieninger *et al.*, CLEO 2017 [3] |
# | in-device $n^3r_{33}$ (JRD1, 190 nm slot) | 2300 pm/V | Kieninger *et al.* 2018 [2] |
# | $r_{13}/r_{33}$ | 1/3 | isotropic low-field poling model, Singer, Kuzyk & Sohn 1987 [5] |
# | rail width / height, slab height | 240 / 220 / 70 nm | [2] |
# | slab width (rail to via) | 1.66 µm | Zwickel *et al.* 2020 [4], Fig. 10 |
# | free-electron absorption | $\Delta\alpha = 8.5\times10^{-18}\,N$ cm$^{-1}$ | Soref & Bennett 1987 [6] |
# | electron mobility vs $N_D$ (phosphorus) | Masetti model, Table I | Masetti *et al.* 1983 [9] |
# | RF permittivity of the polymer | $n_\mathrm{EO}^2 = 3.28$ (**assumed**; capacitances also given for 3-6) | no value found in [2-4] |
# | BOX and cladding thickness | optics: 1 µm (PEC walls; checked at 1.5 and 2 µm); electrostatics: 4 µm (checked 1-8 µm) | assumption |
#
# **Assumptions to keep in mind.** $r_{33}$ is held at the 190 nm in-device value for every slot width, although [2]
# measured systematically lower $n^3r_{33}$ in 150 nm slots (surface effects on poling); the curves below are
# therefore the *geometric* trend at fixed material response. Only the polymer in the slot is poled in the main
# model; a variant poles the whole cladding with $r\propto|E_\mathrm{pol}|$ (Section 5). The published
# $n^3r_{33}$ of [2] is defined with a poled trench and cladding; Section 5b reconciles the two definitions.

# %%
geom = sm.Geometry()
print(geom)
x, y = sm.build_mesh(geom, cpw=20, n_slot=16)
print(f"n_Si(1550) = {sm.N_SI:.5f}, n_EO = {sm.N_EO}, r33 = n^3 r33 / n^3 = {sm.R33_M_PER_V * 1e12:.0f} pm/V, r13 = {sm.R13_OVER_R33 * sm.R33_M_PER_V * 1e12:.0f} pm/V")
print(f"mesh: 20 cells per wavelength in Si ({sm.cell_size(20) * 1e9:.1f} nm), 16 cells across the slot "
      f"({geom.w_slot / 16 * 1e9:.1f} nm): {x.size} x {y.size} nodes")
show("02_mesh.png")

# %% [markdown]
# ## 3. The RF field: conductor rails
#
# The electrostatic problem is solved with the 3.14 FIT operators ($\mathbf G^\mathsf T\mathbf M_\varepsilon\mathbf
# G\varphi = 0$, `wakis.electrostatics`), with every node of the left Si (rail and slab) fixed at $U$ and of the
# right Si at 0. Three checks: (a) along any row across the slot, $\sum E_x\,\Delta x = U$ exactly (a telescoping
# sum: the rails *are* the electrodes); (b) the slot-centre field approaches $U/w$; (c) the capacitance per unit
# length $C' = 2W'/U^2$ is larger than the parallel-plate value $\varepsilon_0\varepsilon h/w$ by the fringing
# through the cladding, the BOX and between the slabs. Its refinement study converges monotonically; the outer
# corners of the rails are $270^\circ$ conductor corners, where $\varphi\sim r^{2/3}$, so the energy error is
# expected to fall as $h^{4/3}$. For tall rails, $C' - \varepsilon_0\varepsilon h/w$ tends to a constant
# (the two end fringes), a structural check of the solver.
#
# The comparison case shows why the doping matters: with *undoped*, dielectric Si and the voltage applied at the
# vias (the limit $\omega\tau\gg 1$, when the slabs cannot charge the slot in time) the voltage divides
# capacitively and only a few per cent of it reaches the slot.

# %%
rf = sm.rf_field(geom, x, y, 1.0)
diel = sm.rf_field_dielectric_si(geom, x, y, 1.0)
print(f"slot-centre E_x * w / U: doped rails {sm.slot_centre_field(geom, x, y, rf) * geom.w_slot:.4f}, "
      f"undoped Si {sm.slot_centre_field(geom, x, y, diel) * geom.w_slot:.4f}")
print(f"C' = {rf['C_per_m'] * 1e12:.1f} pF/m on this 1 um BOX/cladding mesh (eps_EO,RF = {sm.EPS_RF_EO:.2f}); parallel plate "
      f"{sm.parallel_plate_C_per_m(geom) * 1e12:.1f} pF/m. Refinement study below: 4 um BOX/cladding")
es = load("es_conv")
for k in sorted(es, key=lambda s: es[s]["n_slot"]):
    r = es[k]
    print(f"{r['n_slot']:4d} cells across the slot: C' = {r['C_per_m'] * 1e12:.4f} pF/m, E_centre w/U = {r['E_centre_w_over_V']:.5f}")
tall = load("tall")
for k in sorted(tall, key=lambda s: tall[s]["geometry"]["h_rail"]):
    r = tall[k]
    print(f"w = 100 nm, h_rail = {r['geometry']['h_rail'] * 1e6:.2f} um: C' - C_pp = {(r['C_per_m'] - r['C_pp_per_m']) * 1e12:.2f} pF/m")
show("03_rf_field.png")

# %% [markdown]
# ## 4. The slot mode and its field enhancement
#
# `solve_modes` on the same grid gives the quasi-TE slot mode as the highest-index mode of this cross-section; it is
# selected as the mode with the largest share of $|E|^2$ carried by $E_x$ inside the slot (slab modes and the
# quasi-TM mode have less than 5 %). The discrete enhancement ratio (Section 1) is printed for the joint
# refinement study (cells per wavelength in Si, cells across the slot):

# %%
res = sm.analyse(geom, cpw=20, n_slot=16, exact_volts=(0.05, 0.1), keep_fields=True)
print(f"slot mode: n_eff = {res['neff']:.5f} (rank {res['mode_rank']}), |E_x|^2 in slot = {res['slot_fraction_Ex2']:.3f}, "
      f"|E|^2 in slot = {res['slot_power_fraction_E2']:.3f}")
conv = load("conv")
for w in (190e-9, 100e-9):
    rows = sorted((r for r in conv.values() if abs(r["geometry"]["w_slot"] - w) < 1e-12), key=lambda r: r["n_slot"])
    for r in rows:
        print(f"w = {w * 1e9:.0f} nm, cpw {r['cpw']:3d}, {r['n_slot']:4d} cells/slot: n_eff = {r['neff']:.6f}, "
              f"E_x ratio = {r['enhancement_ratio']:.4f} (exact {r['enhancement_ratio_exact']:.4f}), Gamma = {r['gamma_pert']:.5f}, "
              f"V_pi L = {r['vpil_Vmm']:.5f} V mm")
show("04_optical_mode.png")

# %% [markdown]
# ## 5. Poled polymer, overlap and $V_\pi L$
#
# **The poled-polymer tensor.** Before poling the chromophores are randomly oriented and the polymer is isotropic
# (no $\chi^{(2)}$). Poling aligns them partially along the field $\mathbf E_\mathrm{pol}$; the result has
# $C_{\infty v}$ symmetry with the axis $\hat{\mathbf a}\parallel\mathbf E_\mathrm{pol}$, whose only Pockels elements
# are $r_{33}$ and $r_{13} = r_{23}$ (and $r_{42} = r_{51}$, which vanish under Kleinman symmetry for a
# one-dimensional chromophore). In the isotropic model at low poling field the orientational averages give
# $r_{33}/r_{13} = 3$ (Singer *et al.* [5]). In the lab frame, with $\Delta\eta = -\varepsilon^{-1}\Delta\varepsilon
# \,\varepsilon^{-1}$ as in 3.14 and an isotropic optical index,
#
# $$ \Delta\varepsilon_{ij} = -n_\mathrm{EO}^4\,(\mathbf E\cdot\hat{\mathbf a})\left[r_{13}\,\delta_{ij}
#    + (r_{33}-r_{13})\,\hat a_i\hat a_j\right]. $$
#
# The RF field comes from the same rails as the poling field, so $\hat{\mathbf a} = \pm\mathbf E/|\mathbf E|$ point by
# point. We keep the diagonal part (the mode solver takes diagonal tensors; in the slot $\mathbf E$ is along $x$ and
# the off-diagonal terms vanish).
#
# **Overlap.** Exactly as in 3.14, first-order perturbation theory gives
# $\Delta n_\mathrm{eff} = \frac{c\varepsilon_0}{4P}\int\Delta\varepsilon_{ij}E_i^*E_j\,dA$ and we define
#
# $$ \Gamma = \frac{w}{U}\,\frac{c\,\varepsilon_0 n_\mathrm{EO}}{2P}\int_\mathrm{slot}E^\mathrm{RF}_x|E_x|^2\,dA ,\qquad
#    \Delta n_\mathrm{eff} = -\tfrac12 n_\mathrm{EO}^3 r_{33}\,\Gamma\,\frac{U}{w}, $$
#
# so $\Gamma$ contains both the RF field ($\approx U/w$ in the slot) and the optical confinement in the slot. It is
# checked against exact re-solves of the mode with $\varepsilon + \Delta\varepsilon(U)$ at $U$ = 0.05 and 0.1 V
# (the in-slot $\Delta\varepsilon$ is $10^{-3}$ already at 0.05 V: the second-order term is visible at 1 V).

# %%
print(f"w = {geom.w_slot * 1e9:.0f} nm, 20 cpw, 16 cells/slot: Gamma = {res['gamma_pert']:.4f} (conventional {res['gamma_conv']:.4f})")
for e in res["exact_x_r33"]:
    print(f"  exact re-solve (r33 along x), U = {e['V']:.2f} V: dn/U = {e['dneff'] / e['V']:.6e}  "
          f"(perturbation {res['dn_per_volt_x_r33']:.6e}, ratio {res['dn_per_volt_x_r33'] / (e['dneff'] / e['V']):.6f})")
print(f"  full poled tensor (axis along E, r13 = r33/3): dn/U = {res['dn_per_volt_full']:.6e} "
      f"({res['dn_per_volt_full'] / res['dn_per_volt_x_r33'] - 1:+.2%} vs r33 along x)")
print(f"  V_pi L (push-pull MZM): slot model {res['vpil_Vmm']:.4f} V mm, full tensor {res['vpil_full_Vmm']:.4f} V mm, "
      f"poled cladding {res['vpil_cladding_Vmm']:.4f} V mm")
show("05_overlap.png")

# %%
slot = load("slot")
rows = sorted((r for r in slot.values() if r.get("ok")), key=lambda r: r["geometry"]["w_slot"])
print(" w [nm]  n_eff    |E|^2 slot  Gamma    V_pi L [V mm]: slot / full tensor / poled cladding   C' [pF/m]  C'/C_pp")
for r in rows:
    print(f"  {r['geometry']['w_slot'] * 1e9:4.0f}  {r['neff']:.5f}   {r['slot_power_fraction_E2']:.3f}     {r['gamma_pert']:.4f}"
          f"   {r['vpil_Vmm']:.4f} / {r['vpil_full_Vmm']:.4f} / {r['vpil_cladding_Vmm']:.4f}            {r['C_per_m'] * 1e12:6.1f}    {r['C_per_m'] / r['C_pp_per_m']:.2f}")
show("06_vpil_vs_slot.png")

# %% [markdown]
# **Comparison with Kieninger *et al.* [2].** Their 1.5 mm JRD1 MZM with 190 nm slots has $U_\pi = 210$ mV,
# $U_\pi L = 0.32$ V·mm, from which they *derived* $n^3r_{33} = 2300$ pm/V with their own simulated overlap. Using
# that same $n^3r_{33}$ and our overlap, the model must therefore reproduce 0.32 V·mm only if our $\Gamma$ equals
# theirs: the comparison below tests the overlap computation, not the material. The overlap implied by their two
# numbers is $\Gamma = \lambda w/(2U_\pi L\,n^3r_{33})$.

# %%
r190 = next(r for r in rows if abs(r["geometry"]["w_slot"] - 190e-9) < 1e-12)
g_impl = sm.gamma_from_vpil(190e-9, 0.32)
print(f"Gamma implied by U_pi L = 0.32 V mm and n^3 r33 = 2300 pm/V at w = 190 nm: {g_impl:.3f}")
print(f"this model at w = 190 nm: Gamma = {r190['gamma_pert']:.3f}, V_pi L = {r190['vpil_Vmm']:.3f} V mm "
      f"(slot only), {r190['vpil_cladding_Vmm']:.3f} V mm (poled cladding)")
print(f"n^3 r33 that this model would infer from 0.32 V mm: {2300 * r190['vpil_Vmm'] / 0.32:.0f} pm/V (slot only), "
      f"{2300 * r190['vpil_cladding_Vmm'] / 0.32:.0f} pm/V (poled cladding)")

# %% [markdown]
# The model's slot-only overlap is below the one implied by [2], i.e. with the same material figure of merit the
# model predicts a larger $U_\pi L$. The ranking of the slot widths is robust: at fixed $r_{33}$ a narrower slot
# always gives a smaller $V_\pi L$ (the $1/w$ RF field wins over the loss of optical confinement), which is why [2]
# obtains the same $U_\pi L$ from 150 nm slots despite their lower measured $n^3r_{33}$. Where the 17 % comes from is
# the subject of the next subsection.
#
# ### 5b. Reconciling $\Gamma$ with Kieninger *et al.*: definition, poling extent and geometry
#
# The supplement of [2] (Supplement 1, open access under CC BY 4.0 [12]) states how their $n^3r_{33}$ was obtained.
# Three points matter (page numbers of the supplement):
#
# 1. **Poling model (p. 2, Eq. S3).** The chromophores align along the local poling field, whose shape is taken equal
#    to the RF field, and $r_{33}$ is *proportional to it*: $r_{33}(x,y) = \overline{r_{33}}_\mathrm{slot}\,
#    |E_\mathrm{RF}|/\overline{|E_\mathrm{RF}|}_\mathrm{slot}\;\rho(x,y)$, with $\rho = 1$ in *all* EO material,
#    cladding included. The quoted "in-device $n^3r_{33}$" is the slot **mean** $n^3\overline{r_{33}}_\mathrm{slot}$
#    (p. 4: "all reported values for $n^3r_{33}$ ... actually refer to $n^3\overline{r_{33}}_\mathrm{slot}$").
# 2. **Interaction factor (p. 3, Eq. S6).**
#
# $$ \Gamma_\mathrm{K} = \frac{\varepsilon_0 c\,n}{2P}\int \frac{|E_\mathrm{RF}|^2\rho}
#    {\overline{|E_\mathrm{RF}|}_\mathrm{slot}\,U/w}\,|E_\mathrm{opt}|^2\cos^2\vartheta\,dA,\qquad
#    n^3\overline{r_{33}}_\mathrm{slot} = \frac{\lambda w}{2U_\pi L}\,\frac{1}{\Gamma_\mathrm{K}}, $$
#
#    integrated over an area $A_\mathrm{EO}$ of 0.9 µm × 0.7 µm that already gives the full-domain value (Fig. S3).
#    With $|E_\mathrm{RF}|^2|E_\mathrm{opt}|^2\cos^2\vartheta = |\mathbf E_\mathrm{RF}\cdot\mathbf e|^2$ this is exactly
#    the first-order phase shift of a uniaxial medium with $\Delta\varepsilon_{ij} = -n^4 r_{33}(x,y)|E|\,a_ia_j$
#    (no $r_{13}$), including the off-diagonal term. Our Section 5 $\Gamma$ is the special case
#    $\rho$ = slot, $r_{33}$ uniform, $\hat{\mathbf a} = \hat{\mathbf x}$.
# 3. **Cross-section (Fig. S2 caption, p. 3).** Slot over-etched 150 nm into the BOX (FIB: 130 ± 20 nm), the trench
#    filled with EO material; rail sidewalls inclined by 5°; slot width measured at half the rail height. They report
#    $\Gamma_\mathrm{K}$ = 0.208 ± 0.011 at 190 nm for $n$ = 1.81 ± 0.1 (Fig. S5) and $\Gamma_\mathrm{K}(w)$ in Fig. S4.
#
# So the 2300 pm/V is not a material constant that can be dropped into a slot-only model: it is defined *together*
# with $\Gamma_\mathrm{K}$. The consistent test of our machinery is therefore to compute $\Gamma_\mathrm{K}$ itself on
# their cross-section and compare it with 0.208. `sm.analyse_kieninger` does this (`sm.gamma_kieninger`: the diagonal
# terms on the native FIT edges, the oblique cross term on cell centres; the tilted walls enter through sub-cell fill
# fractions, harmonic for $\varepsilon_x$ and arithmetic for $\varepsilon_y,\varepsilon_z$, while the conductor rails
# are staircased on the majority rule). The diagonal part is checked against an exact mode re-solve with the
# corresponding $\Delta\varepsilon$, and the cross term against an independent nodal discretisation (both give a
# 5.0 % share at 16 and 32 cells across the slot). The Batch run (`run_sweeps.py --group kieninger`, data in
# `data/kieninger.json`) steps from our definition to theirs at 40 cpw and 64 cells across the slot. Nothing is
# fitted: every input is the published value.

# %%
kd = load("kieninger")
ref = sm.KIENINGER_2018_SUPP
v, fb = kd["step_vertical_fine"], kd["step_fab_fine"]
steps = [("this tutorial (slot only, E_x, uniform r33, vertical walls)", v["gamma_ours"]),
         ("Eq. (S6) weighting |E|^2/mean|E| (diagonal), slot only", v["gamma_k_slot_diag"]),
         ("+ oblique cross term (cos^2 theta)", v["gamma_k_slot"]),
         ("+ fabricated geometry (5 deg walls, 150 nm trench, trench not counted)", fb["gamma_k_slot"]),
         ("+ poled trench", fb["gamma_k_slot_trench"]),
         ("+ poled cladding inside A_EO (= Eq. S6 on their cross-section)", fb["gamma_k_window"])]
prev = None
for name, g in steps:
    dv = "" if prev is None else f"  ({g - prev:+.4f})"
    print(f"{name:74s} Gamma = {g:.4f}{dv}   V_pi L (n^3 r33 = 2300 pm/V) = {sm.vpil_from_gamma_Vmm(190e-9, g):.4f} V mm")
    prev = g
vpil_meas = ref["u_pi_V"] * ref["length_mm"]
print(f"published Gamma (Fig. S5): {ref['gamma_190nm']:.3f};  implied by 2300 pm/V and U_pi L = {vpil_meas:.3f} V mm "
      f"(210 mV x 1.5 mm): {sm.gamma_from_vpil(190e-9, vpil_meas):.4f}; by the rounded 0.32 V mm: {sm.gamma_from_vpil(190e-9, 0.32):.4f}")
print(f"residual: this model / published = {fb['gamma_k_window'] / ref['gamma_190nm']:.4f}; n^3 r33 this model infers from "
      f"{vpil_meas:.3f} V mm: {2300 * sm.gamma_from_vpil(190e-9, vpil_meas) / fb['gamma_k_window']:.0f} pm/V "
      f"(published 2300 +- 170)")
print(f"diagonal part vs exact re-solve: {fb['gamma_k_pert_diag']:.5f} / {fb['gamma_k_exact_diag']:.5f};  "
      f"with r13 = r33/3 (diagonal): {fb['gamma_k_r13_diag']:.4f} vs {fb['gamma_k_window_diag']:.4f}")
conv = sorted([fb] + [r for k, r in kd.items() if k.startswith("conv_")], key=lambda r: r["n_slot"])
print("mesh (cpw, cells/slot): " + ", ".join(f"({r['cpw']}, {r['n_slot']}) {r['gamma_k_window']:.4f}" for r in conv))
print("unstated inputs: eps_RF of the polymer 3.28 / 4 / 5 -> " + " / ".join(
    f"{r['gamma_k_window']:.4f}" for r in (fb, kd["epsrf_4.0"], kd["epsrf_5.0"]))
      + ";  trench 110 / 130 / 150 / 170 nm -> " + " / ".join(
    f"{r['gamma_k_window']:.4f}" for r in (kd["trench_110nm"], kd["trench_130nm"], fb, kd["trench_170nm"])))
g_area = ref["gamma_190nm"] * ref["n3r33_pm_per_V"] / ref["n3r33_slot_area_only_pm_per_V"]
print(f"slot + trench only: this model {fb['gamma_k_slot_trench']:.4f}, Fig. S3(a) implies {g_area:.4f} (2700 pm/V)")
show("09_gamma_reconciliation.png")

# %% [markdown]
# **What the waterfall says.** With the same $n^3r_{33}$ = 2300 pm/V, the slot-only model of Section 5 gives
# $\Gamma$ = 0.167 and $V_\pi L$ = 0.384 V·mm. Evaluating *their* integral on *their* cross-section gives
# $\Gamma_\mathrm{K}$ = 0.215 and 0.298 V·mm. The steps, in the order above:
#
# * the Eq. (S6) weighting and the oblique term together add 0.005 (3 %): inside the slot $|E_\mathrm{RF}|\approx U/w$,
#   so the two definitions agree there, as they must;
# * the fabricated geometry adds 0.005 (tilted walls and trench change both the mode and the RF field);
# * the poled EO material outside the slot adds most of it: 0.016 from the trench and 0.022 from the cladding above
#   and around the rails, where the poling model of [2] gives $r_{33}\propto|E|$ with no cap.
#
# The steps are not additive in another order: poling the cladding first on vertical walls adds 0.026. The
# split between trench and cladding does not match theirs: Fig. S3(a) implies $\Gamma$ = 0.177 for slot + trench
# alone, and we get 0.193. So the 17 % gap was a definition mismatch, not slot physics. The published $n^3r_{33}$ is
# the slot mean of a profile that also poles the trench and the cladding, and a model that poles only the slot has
# to use a larger value (about 2800 pm/V, from 0.315 V·mm) to reproduce the same $U_\pi L$.
#
# **What remains.** Our $\Gamma_\mathrm{K}$ is 3.2 % *above* the published 0.208. It is mesh-converged (0.04 % from
# 64 to 128 cells across the slot) and insensitive to the two inputs [2] does not state precisely: the polymer RF
# permittivity (3.28 to 5: 0.05 %) and the trench depth (110 to 170 nm: 0.3 %). The residual lies within their own
# stated uncertainty (±0.011 from the index, ±170 pm/V overall). It is also comparable to the inconsistency between
# their published numbers: 2300 pm/V with $\Gamma$ = 0.208 implies 0.308 V·mm, while 210 mV × 1.5 mm = 0.315 V·mm.
#
# The trends agree in sign but not exactly in size:
#
# * $d\Gamma/dn$ is 8 % below theirs (0.101 against 0.11 per unit index, Fig. S5);
# * our $\Gamma(w)$ falls 28 % more steeply with slot width than in Fig. S4. The residual grows from +0.8 % at 310 nm
#   to +6 % at 110 nm.
#
# Eq. (S6) has no $r_{13}$. Adding $r_{13} = r_{33}/3$ along the same poling profile would raise $\Gamma$ by another
# 2.5 % (diagonal part, 0.204 to 0.209). Their quoted $n^3r_{33}$ would then be a few per cent lower.
#
# A residual that grows in narrow slots, together with our own coarse meshes landing near 0.204, points to grid
# resolution in the original CST computation. That is a hypothesis we cannot test without their mesh. The rail
# width (measured at the top or at mid-height) and corner rounding are the other unknowns.
# ## 6. Free-carrier loss against RC bandwidth
#
# **Optical loss.** The doped Si absorbs through free carriers; at 1550 nm, for electrons,
# $\Delta\alpha = 8.5\times10^{-18}N$ cm$^{-1}$ with $N$ in cm$^{-3}$ (Soref & Bennett [6]). With
# $\mathrm{Im}\,\varepsilon = n_\mathrm{Si}\alpha_\mathrm{bulk}/k_0$, the absorption formula of 3.14 becomes
# $\alpha_\mathrm{mode} = \sum_i\alpha_\mathrm{bulk}(N(x_i))S_i$ with the per-column overlaps
# $S_i = \frac{c\varepsilon_0n_\mathrm{Si}}{2P}\sum_{j\in\mathrm{Si}}|\mathbf E|^2\Delta A$ of the solved mode, so
# any lateral doping profile is evaluated without re-solving (the real-index change $\Delta n\approx-8.8\times10^{-22}N$
# [6] is neglected; it shifts $n_\mathrm{eff}$ by $< 10^{-3}$ for $N < 10^{18}$ cm$^{-3}$).
#
# **RC corner.** Each slab is a resistor $R' = \int\rho\,dx/h_\mathrm{slab}$ (plus $\rho\,w_\mathrm{rail}/h_\mathrm{rail}$
# for the rail, an upper bound), $\rho = 1/(qN\mu_n(N))$ with the Masetti mobility [9]; if all of $C'$ sat on the
# rails, one arm would be $C'$ in series with two such resistors, $\tau = 2R'C'$ (checked in the tests against the
# corner $G_S/C_S$ of the equivalent circuit of [4] with their fitted values, 2.75 GHz). But the electrostatic
# solve shows (as [4] cautions, citing Witzens *et al.* [10], fringing is a large part of the slot capacitance)
# that only about two thirds of the charge sit on the rails: the rest is fringe charge on the top and bottom of the
# slabs, reaching microns into the BOX and the cladding, and a charge near the via is fed through less of the slab.
# The charge on every conductor node follows from Gauss's law on its dual cell, $q = \mathbf K\varphi$, and the
# first moment of the step response of this distributed RC network is the **Elmore time constant** (Elmore 1948 [11])
#
# $$ \tau_\mathrm{E} = \frac{2}{U}\sum_i q_i\,R(x_i) \;\le\; 2R'C', $$
#
# with $R(x)$ the resistance from the via to the charge (factor 2: the image charge on the other rail). Unlike $C'$,
# which keeps growing as the BOX and cladding are made thicker (the far fringe), $\tau_\mathrm{E}$ converges,
# because the far charge sits next to the via. We quote $f_\mathrm{RC} = 1/(2\pi\tau_\mathrm{E})$; the
# electrostatics use a 4 µm BOX and cladding (convergence printed below).
#
# Raising $N$ raises $f_\mathrm{RC}\propto N\mu(N)$ but also $\alpha\propto N$. The two-level profile of [4] (weak
# doping in and next to the rails, strong doping further out, where the mode has decayed) lowers the loss at a given
# $f_\mathrm{RC}$ when the uniform doping needed is well above the weak level (narrow slots, large $C'$); wide slots
# need little doping and gain nothing from it (printed below for $10^{17}$ cm$^{-3}$ within 0.5 µm of the rails).
# The product $\alpha\,V_\pi L$ [V·dB] is length-independent: the loss of a device just long enough for a
# $\pi$ shift at 1 V.

# %%
pad = load("es_pad")
for k in sorted(pad, key=lambda s: -pad[s]["geometry"]["y_min"]):
    r = pad[k]
    print(f"BOX/cladding {-r['geometry']['y_min'] * 1e6:.0f} um: C' = {r['C_per_m'] * 1e12:.1f} pF/m, tau_Elmore = {r['tau_elmore_1e17_s'] * 1e12:.3f} ps, "
          f"lumped 2R'C' = {r['tau_lumped_1e17_s'] * 1e12:.3f} ps (uniform 1e17 cm^-3)")
nlist = np.logspace(16, 19, 13)
for r in rows[::2]:
    t = sm.tradeoff_curve(r, nlist)
    t2 = sm.tradeoff_curve(r, np.full_like(nlist, 1e17), nlist * 10, w_weak=0.5e-6)
    i = int(np.argmin(np.abs(t["f_rc_hz"] - 50e9)))
    j = int(np.argmin(np.abs(t2["f_rc_hz"] - 50e9)))
    print(f"w = {r['geometry']['w_slot'] * 1e9:.0f} nm, C' = {t['C_per_m'] * 1e12:.0f} pF/m: uniform N = {nlist[i]:.1e} cm^-3 -> "
          f"f_RC = {t['f_rc_hz'][i] / 1e9:.0f} GHz, loss {t['loss_dB_per_mm'][i]:.3f} dB/mm, alpha V_pi L = {t['a_vpil_VdB'][i]:.3f} V dB;"
          f" two-level (1e17 within 0.5 um, {nlist[j] * 10:.1e} beyond): f_RC = {t2['f_rc_hz'][j] / 1e9:.0f} GHz, loss {t2['loss_dB_per_mm'][j]:.3f} dB/mm")
show("07_loss_bandwidth.png")

# %% [markdown]
# ## 7. Time-domain cross-check
#
# A 3D FIT run of a straight 190 nm slot section (CPML ends, 5 µm between two mode monitors) is driven by a
# `ModeSource` pulse of the slot mode, with and without the Pockels permittivity change of 5 V across the slot (full
# poled tensor, diagonal part). The biased-minus-unbiased phase gives $\Delta n_\mathrm{eff}$ directly; the
# reference is the exact mode re-solve on the same grid (the method and helper of Tutorial 3.14, Section 7b). The
# runs use 12, 16 and 20 cells per wavelength in Si with 8, 12 and 16 cells across the slot. Two references: the
# `ModeMonitor` modes, which are solved on the 3D grid itself (same $\Delta z$ and time step: the same discrete
# operator as the run), and the cross-section re-solve of Section 5, whose $z$ spacing is the smallest transverse
# cell; the two differ by the discrete dispersion along $z$, which shrinks with refinement.

# %%
import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location("td_check_315", HERE / "td_check.py")
tdm = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(tdm)
for cpw in (12, 16, 20):
    p = DATA_DIR / f"td_3d_cpw{cpw}.json"
    if not p.exists():
        print(f"cpw {cpw}: missing")
        continue
    r = json.loads(p.read_text())
    s = tdm.summarize(r)
    print(f"cpw {cpw} ({r['inputs']['n_slot']} cells/slot, {r['inputs']['cells']:,} cells): dn_eff TD = {r['dneff_td']:.6e}; "
          f"monitor modes on the 3D grid {s['dneff_monitor_ref']:.6e} (ratio {s['ratio_td_monitor']:.5f}); "
          f"cross-section re-solve {r['dneff_mode_exact']:.6e} (ratio {s['ratio_td_cross_section']:.5f}); "
          f"first-order {r['dneff_pert_transverse']:.6e}")
show("08_td_crosscheck.png")

# %% [markdown]
# ## 8. Limits & failure modes
#
# * **Overlap vs the reference device.** The published in-device $n^3r_{33}$ of [2] is the slot mean of a poling
#   profile $r\propto|E|$ that extends into the trench and the cladding (Section 5b). The slot-only model of Section 5
#   therefore needs a larger $n^3r_{33}$ (about 2800 pm/V) than [2] quotes to reproduce their $U_\pi L$. On their
#   cross-section and with their definition, our $\Gamma$ is 3.2 % above theirs (0.215 against 0.208). We also get a
#   different split between trench and cladding (slot + trench 0.193 against 0.177) and a 28 % steeper fall of
#   $\Gamma$ with slot width. $r_{33}$ is fixed at the 190 nm value; in narrow slots poling is less efficient [2],
#   so the narrow-slot advantage at fixed $r_{33}$ overstates the real one.
# * **Poled-polymer model.** $r_{13} = r_{33}/3$ is the low-field isotropic limit [5]; at high poling fields the
#   ratio grows. The diagonal part of $\Delta\varepsilon$ only is kept; the poled-cladding variant assumes
#   $r\propto|E_\mathrm{pol}|$ capped at the slot value and the RF field as the poling-field shape. Thermal
#   relaxation, photo-degradation and DC drift of the polymer are not modelled.
# * **RF model.** Quasi-static: the Si is a perfect conductor (dielectric relaxation $\ll$ 1 ps) and the slot
#   charging is the analytic single-pole RC element; electrode loss, impedance and velocity mismatch, the BOX/substrate
#   shunt and gate-induced accumulation layers ([4]) are not modelled. The RF permittivity of the polymer is an
#   assumption (capacitances are reported for 3-6). The slot-pair capacitance fitted by [4] from RF measurements
#   (160 pF/m for two 120 nm slots, i.e. 80 pF/m per slot) is well below the electrostatic $C'$ of this model
#   (142 pF/m per 120 nm slot at $\varepsilon = 3.28$, of which only ~70 % is on the rails); their fitted element is an
#   effective lumped value of a device with lightly doped slabs, and the comparison is left as an open question.
# * **Free-carrier absorption.** The Soref-Bennett fit is empirical and linear in $N$; at high doping and near
#   surfaces (implant damage, accumulation layers) the loss differs [4]; the real-index change and holes are omitted.
# * **Grid.** The slot field ratio carries an $O(h)$ error: at 16 cells across the slot it is 5-12 % low and at 4
#   cells 16-32 % low. $\Gamma$ and $V_\pi L$ (integrals over the slot, where the field error averages out) are much
#   less sensitive: they move by at most 1.6 % from 4 to 128 cells across the slot. Rail corners are rectangular
#   (no rounding). Tilted sidewalls (Section 5b) are resolved by sub-cell fill fractions for the optics but staircased
#   for the conductor. That cross-section converges more slowly ($\Gamma_\mathrm{K}$ 0.204, 0.211, 0.213, 0.215,
#   0.215 for 8 to 128 cells across the slot).
# * **Time-domain check.** $\Delta n_\mathrm{eff}$ (biased minus unbiased) agrees with the same-grid reference to
#   0.3 %, but the *absolute* unbiased $n_\mathrm{eff}$ read from the phase delay between the two monitors differs from
#   the monitor-mode index by a few $10^{-3}$ with alternating sign (Figure 8b); this cancels in the difference and is
#   an open question (monitor projection phase over a 5 µm baseline, residual CPML reflection). The bias is
#   prescribed as a permittivity change (no RF propagation), as in 3.14.
# * **Domain.** BOX and cladding are truncated at 1 µm with PEC walls for the optics (checked at 1.5 and 2 µm) and at
#   4 µm with zero-flux walls for the capacitance (the Elmore time constant changes by 0.1 % from 4 to 8 µm, $C'$ by
#   0.15 %; the Si handle wafer under a real BOX is not modelled); the optical domain
#   ends at the vias.
#
# **Tests** (`tests/test_tut_03_15_soh_slot_modulator.py`): slot-mode selection (other modes have < 5 % slot share);
# first-order convergence of the enhancement ratio while the tangential field stays continuous; perturbation = exact
# re-solve (wrong tensor component and $n^3$ instead of $n^4$ fail by > 40 %); the $V_\pi L$/$\Gamma$ identity
# (single-arm formula fails by 2×); the rails carry the voltage (undoped Si fails); free-carrier and RC formulas
# against the general absorption formula and the circuit of [4]; the Eq. (S6) overlap of [2]. That last check means
# perturbation = exact re-solve for their poling model, the $A_\mathrm{EO}$ window and the published 0.208 (within
# their ±0.011), their $d\Gamma/dn$ (30 %) and Fig. S4 (±0.011 inside its 112-317 nm range). Mutations that drop the trench, cap $r$ at the slot
# value, drop the cross term or keep the slot-only definition fail it. The committed Batch summaries are tested too.
#
# ## 9. References
#
# 1. V. R. Almeida, Q. Xu, C. A. Barrios, M. Lipson, "Guiding and confining light in void nanostructure,"
#    *Opt. Lett.* **29**, 1209 (2004). [doi:10.1364/OL.29.001209](https://doi.org/10.1364/OL.29.001209)
# 2. C. Kieninger, Y. Kutuvantavida, D. L. Elder, S. Wolf, H. Zwickel, M. Blaicher, J. N. Kemal, M. Lauermann,
#    S. Randel, W. Freude, L. R. Dalton, C. Koos, "Ultra-high electro-optic activity demonstrated in a silicon-organic
#    hybrid modulator," *Optica* **5**, 739 (2018). [doi:10.1364/OPTICA.5.000739](https://doi.org/10.1364/OPTICA.5.000739)
#    (open preprint arXiv:1709.06338)
# 3. C. Kieninger *et al.*, "Record-high in-device electro-optic coefficient of 359 pm/V in a silicon-organic hybrid
#    (SOH) modulator," CLEO 2017, paper STu3N.2. [doi:10.1364/CLEO_SI.2017.STu3N.2](https://doi.org/10.1364/CLEO_SI.2017.STu3N.2)
# 4. H. Zwickel, S. Singer, C. Kieninger *et al.*, "Verified equivalent-circuit model for slot-waveguide modulators,"
#    *Opt. Express* **28**, 12951 (2020). [doi:10.1364/OE.383120](https://doi.org/10.1364/OE.383120)
# 5. K. D. Singer, M. G. Kuzyk, J. E. Sohn, "Second-order nonlinear-optical processes in orientationally ordered
#    materials: relationship between molecular and macroscopic properties," *J. Opt. Soc. Am. B* **4**, 968 (1987).
#    [doi:10.1364/JOSAB.4.000968](https://doi.org/10.1364/JOSAB.4.000968)
# 6. R. A. Soref, B. R. Bennett, "Electrooptical effects in silicon," *IEEE J. Quantum Electron.* **23**, 123 (1987).
#    [doi:10.1109/JQE.1987.1073206](https://doi.org/10.1109/JQE.1987.1073206)
# 7. C. D. Salzberg, J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass,"
#    *J. Opt. Soc. Am.* **47**, 244 (1957). [doi:10.1364/JOSA.47.000244](https://doi.org/10.1364/JOSA.47.000244)
# 8. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.* **55**,
#    1205 (1965). [doi:10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205)
# 9. G. Masetti, M. Severi, S. Solmi, "Modeling of carrier mobility against carrier concentration in arsenic-,
#    phosphorus-, and boron-doped silicon," *IEEE Trans. Electron Devices* **30**, 764 (1983).
#    [doi:10.1109/T-ED.1983.21207](https://doi.org/10.1109/T-ED.1983.21207)
# 10. J. Witzens, T. Baehr-Jones, M. Hochberg, "Design of transmission line driven slot waveguide Mach-Zehnder
#     interferometers and application to analog optical links," *Opt. Express* **18**, 16902 (2010).
#     [doi:10.1364/OE.18.016902](https://doi.org/10.1364/OE.18.016902) (RC model of slot modulators; fringing capacitance)
# 11. W. C. Elmore, "The transient response of damped linear networks with particular regard to wideband
#     amplifiers," *J. Appl. Phys.* **19**, 55 (1948). [doi:10.1063/1.1697872](https://doi.org/10.1063/1.1697872)
# 12. C. Kieninger *et al.*, "Ultra-high electro-optic activity demonstrated in a silicon-organic hybrid modulator:
#     supplementary material," Optica (2018), CC BY 4.0. [doi:10.6084/m9.figshare.6002063](https://doi.org/10.6084/m9.figshare.6002063)
