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
# # Tutorial 3.14 · Thin-film lithium niobate electro-optic modulator
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/tfln_eo_modulator.ipynb)
#
# **Abstract.** A static or RF field $E$ along the optic axis of lithium niobate changes its extraordinary index
# by $\Delta n_e = -\tfrac12 n_e^3 r_{33} E$ (the Pockels effect). In a thin-film LiNbO$_3$ (TFLN) Mach-Zehnder
# modulator the optical mode of a sub-micron rib and the RF field of two coplanar gold electrodes share the same
# few microns, which is why Wang *et al.* (2018) [1] reached a half-wave voltage of 1.4 V over 2 cm. This tutorial
# builds the modulator cross-section on one FIT grid and computes, from first principles and with no fitted
# parameter: the quasi-static RF field of the electrodes on the anisotropic LiNbO$_3$/SiO$_2$ stack (a new
# `wakis.electrostatics` solve, validated against a conformal map), the TE$_{00}$ optical mode (`solve_modes`), the
# electro-optic overlap and $V_\pi L$ (checked by re-solving the mode with the biased permittivity tensor), the
# optical absorption of the gold electrodes (dispersive Rakic gold), and the voltage-loss trade-off set by the
# electrode gap. Two time-domain runs close the loop: a bulk plane wave through `Chi2Material`'s electro-optic
# term, which audits the conversion $\chi^{(2)}_\mathrm{EO} = -\varepsilon_{ii}\varepsilon_{jj} r_{ijk}/2$, and a 3D
# FIT run of a biased rib section, whose measured phase shift is compared with the mode-solver prediction.
#
# **Prerequisites:** Chapter 1 (FIT, staggered grids), Chapter 6 (`solve_modes`, mode sources and monitors) and
# **Tutorial 3.2** (the $\chi^{(2)}$ tensor, Voigt notation and `Chi2Material`); see the
# [chapter README](../README.md).
#
# ---
#
# ## Learning goals
#
# 1. **Derive** the Pockels permittivity change $\Delta\varepsilon_{ij} = -\varepsilon_{ii}\varepsilon_{jj}r_{ijk}E_k$
#    from the index ellipsoid and its equivalent electro-optic susceptibility, including the factor 2 of
#    $P = 2\varepsilon_0\chi^{(2)}(\omega;\omega,0)E(\omega)E(0)$, and explain why $r_{33}$ cannot be obtained
#    from the SHG coefficient $d_{33}$.
# 2. **Solve** the electrostatics of coplanar electrodes on an anisotropic substrate with the same FIT operators
#    as the wave solver ($\mathbf G^\mathsf T\mathbf M_\varepsilon\mathbf G\varphi = 0$) and validate it against
#    the conformal map of two coplanar plates.
# 3. **Compute** the electro-optic overlap $\Gamma$ and $V_\pi L$ of a push-pull Mach-Zehnder modulator, and show
#    that first-order perturbation theory equals an exact re-solve of the mode.
# 4. **Quantify** the trade-off between $V_\pi L$ and the absorption of the gold electrodes as the gap shrinks.
# 5. **Verify** the whole chain in the time domain: the $\chi^{(2)}_\mathrm{EO}$ convention in `Chi2Material`
#    and the phase shift of a biased 3D rib section.
#
# ## Contents
#
# 1. [The Pockels effect from the index ellipsoid](#1.-The-Pockels-effect-from-the-index-ellipsoid)
# 2. [Device, materials and assumptions](#2.-Device,-materials-and-assumptions)
# 3. [The RF field: FIT electrostatics](#3.-The-RF-field:-FIT-electrostatics)
# 4. [The optical mode](#4.-The-optical-mode)
# 5. [Overlap and $V_\pi L$](#5.-Overlap-and-V_\pi-L)
# 6. [The gap trade-off: $V_\pi L$ against electrode absorption](#6.-The-gap-trade-off)
# 7. [Time-domain cross-checks](#7.-Time-domain-cross-checks)
# 8. [Limits & failure modes](#8.-Limits-&-failure-modes)
# 9. [References](#9.-References)
#
# ![Set-up: X-cut TFLN rib between coplanar gold electrodes; push-pull Mach-Zehnder layout](figures/01_setup_schematic.png)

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
    os.chdir("/content/Wakis/tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator")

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


import eo_model as em  # noqa: E402
import td_check as td  # noqa: E402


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
# ## 1. The Pockels effect from the index ellipsoid
#
# **Definition.** In the principal axes of an anisotropic crystal the optical indicatrix is
# $\sum_i x_i^2/n_i^2 = 1$, i.e. the inverse relative permittivity (impermeability) $\eta = \varepsilon^{-1}$ is
# diagonal with $\eta_{ii} = 1/n_i^2$. The linear electro-optic effect is *defined* as a change of $\eta$ linear in
# a slowly varying field (Yariv & Yeh [6]; Weis & Gaylord [3]):
#
# $$ \Delta\eta_{ij} = \Delta\!\left(\frac{1}{n^2}\right)_{ij} = \sum_k r_{ijk} E_k,
#    \qquad r_{ijk} = r_{jik} \;\to\; r_{Ik}\ \text{(Voigt: } I = 1..6\text{)}. $$
#
# For point group $3m$ (LiNbO$_3$, $c$ axis $= z$) the non-zero elements are $r_{13} = r_{23}$, $r_{33}$,
# $r_{22} = -r_{12} = -r_{61}$ and $r_{42} = r_{51}$ (Zhu *et al.* [2], Eq. 1).
#
# **From $\Delta\eta$ to $\Delta\varepsilon$.** Since $(\varepsilon + \Delta\varepsilon)^{-1} = \varepsilon^{-1}
# - \varepsilon^{-1}\Delta\varepsilon\,\varepsilon^{-1} + O(\Delta^2)$, we have $\Delta\eta =
# -\varepsilon^{-1}\Delta\varepsilon\,\varepsilon^{-1}$, so in the principal frame
#
# $$ \Delta\varepsilon_{ij} = -\varepsilon_{ii}\,\varepsilon_{jj}\,r_{ijk}E_k,\qquad
#    \Delta\varepsilon_{zz} = -n_e^4 r_{33}E_z,\qquad
#    \Delta n_e = \frac{\Delta\varepsilon_{zz}}{2n_e} = -\tfrac12 n_e^3 r_{33} E_z. $$
#
# The $\varepsilon_{ii}$ are the *optical* permittivities at the probe wavelength (here 1550 nm).
#
# **The same physics as a $\chi^{(2)}$ process.** With $E = E(\omega) + E(0)$ in
# $P_i = \varepsilon_0\sum_{jk}\chi^{(2)}_{ijk}E_jE_k$, the cross terms give
# $P_i(\omega) = \varepsilon_0[\chi^{(2)}_{ijk}(\omega;\omega,0) + \chi^{(2)}_{ikj}(\omega;0,\omega)]E_j(\omega)E_k(0)
# = 2\varepsilon_0\chi^{(2)}_{ijk}(\omega;\omega,0)E_j(\omega)E_k(0)$ (intrinsic permutation symmetry). This is
# exactly the bias term of `wakis.chi2.Chi2Material`, $P^\mathrm{NL}_i/\varepsilon_0 = 2\sum_{jk}
# \chi^{(2)}_{\mathrm{eo},ijk}E_jE_{b,k}$. Equating it with $\varepsilon_0\Delta\varepsilon_{ij}E_j$:
#
# $$ \boxed{\chi^{(2)}_{\mathrm{eo},ijk} = -\tfrac12\,\varepsilon_{ii}\,\varepsilon_{jj}\,r_{ijk}} $$
#
# which is `wakis.chi2.pockels_r_m_per_V` inverted. Section 7 runs this in the time domain and shows that the
# sign and the factor $1/2$ are both needed.
#
# **Why $r_{33}$ is not $d_{33}$.** The EO susceptibility $\chi^{(2)}(\omega;\omega,0)$ has a field at zero (or
# RF) frequency, which also displaces the Nb and Li ions; the SHG susceptibility $\chi^{(2)}(2\omega;\omega,\omega)$
# only has optical fields, to which the ions cannot respond. Kleinman/Miller-type relations between the two
# therefore fail. The cell below compares the "SHG-equivalent" coefficient $n_e^4 r_{33}/4$ with the measured
# $d_{33}$ used in Tutorial 3.5 (Shoji *et al.*, 25.2 pm/V at 1064 nm): the EO response is several times larger,
# so $r_{33}$ has to be taken from electro-optic measurements (Weis & Gaylord [3]), never derived from $d_{33}$.

# %%
D33_SHOJI_PM_PER_V = 25.2  # Tutorial 3.5, Shoji et al. JOSA B 14, 2268 (1997), 1064 nm
chi_eo = td.chi2_eo_crystal()
print(f"n_e(1550) = {em.N_E:.5f}, n_o(1550) = {em.N_O:.5f}   (Zelmon 1997)")
print(f"r33 = {em.R33_M_PER_V * 1e12:.1f} pm/V, r13 = {em.R13_M_PER_V * 1e12:.1f} pm/V")
print(f"chi2_eo,zzz = -n_e^4 r33/2 = {chi_eo[2, 2, 2] * 1e12:+.1f} pm/V;  chi2_eo,xxz = {chi_eo[0, 0, 2] * 1e12:+.1f} pm/V")
print(f"SHG-equivalent |d| = n_e^4 r33 / 4 = {abs(chi_eo[2, 2, 2]) / 2 * 1e12:.0f} pm/V vs measured d33 = {D33_SHOJI_PM_PER_V} pm/V"
      f"  (ratio {abs(chi_eo[2, 2, 2]) / 2 * 1e12 / D33_SHOJI_PM_PER_V:.1f})")
print(f"Delta n_e at E = 1 V/um: {-0.5 * em.N_E**3 * em.R33_M_PER_V * 1e6:+.3e}")

# %% [markdown]
# ## 2. Device, materials and assumptions
#
# **Device.** An X-cut film (crystal $z$ in the plane of the wafer) is etched into a rib along crystal $y$. Gold
# electrodes on the etched slab on both sides apply a field along crystal $z$; the TE$_{00}$ mode (optical $E$
# along $z$) then sees $n_e$ and the large $r_{33}$. Two such arms in the gaps of a ground-signal-ground (GSG)
# line see opposite fields, so a voltage $V$ on the signal line shifts their phases by $\pm k_0\,\Delta n_\mathrm{eff}L$
# (push-pull): the interferometer switches when $2k_0|\Delta n_\mathrm{eff}|L = \pi$,
#
# $$ V_\pi L\big|_\mathrm{MZM,\,push\text{-}pull} = \frac{\lambda}{4\,|\partial n_\mathrm{eff}/\partial V|}
#    = \frac{\lambda\, g}{2\,n_e^3 r_{33}\,\Gamma}, $$
#
# half of the single-arm phase-modulator value $\lambda/(2|\partial n_\mathrm{eff}/\partial V|)$. $\Gamma$ is
# the electro-optic overlap (Section 5) and $g$ the electrode gap. We model one arm in one gap (signal at $V$,
# ground at 0); the coupling between the two gaps of the GSG line is neglected.
#
# **Grid frame.** $x$ = crystal $z$ (horizontal, across the rib), $y$ = crystal $x$ (film normal), $z$ = crystal
# $y$ (propagation). $y = 0$ is the bottom of the film.
#
# | quantity | value | source |
# |---|---|---|
# | $n_e$, $n_o$ at 1550 nm | Sellmeier | Zelmon *et al.* 1997 [4] (`wakis.material_library`) |
# | $n_{\mathrm{SiO_2}}$ | Sellmeier | Malitson 1965 [5] |
# | $\varepsilon_\mathrm{Au}(1550\ \mathrm{nm})$ | Lorentz-Drude | Rakic *et al.* 1998 [7] |
# | $r_{33}$, $r_{13}$ | 30.9, 9.6 pm/V | Zhu *et al.* 2021 [2], Table 1 (LiNbO$_3$ data from Weis & Gaylord [3]) |
# | $\varepsilon_{11}$, $\varepsilon_{33}$ (RF, clamped) | 44, 27.9 | same |
# | $\varepsilon_{\mathrm{SiO_2}}$ (RF) | 3.9 | same |
# | film / Au / cladding thickness | 600 / 500 / 800 nm | Wang *et al.* 2018 [1], Methods |
# | etch depth, top width, sidewall angle | 300 nm, 1.2 µm, 60° | **assumed** (not given in the version of [1] we could read) |
# | electrode gap $g$ | 2.5 - 10 µm | swept |
#
# **Clamped or unclamped?** Above the acoustic resonances of the chip (RF modulation) the crystal cannot strain,
# and the *clamped* (constant-strain, superscript $S$) coefficients apply; at DC and low frequency the unclamped
# ($T$) ones, which add a piezo-elasto-optic contribution. The RF permittivities above are the clamped values
# [2]. Table 1 of [2] lists $r_{33} = 30.9$ pm/V without stating the clamping condition; we use it for both
# regimes and flag the difference (a few per cent for $r_{33}$ in the literature) as an open question. The
# electro-optic coefficients are also mildly dispersive between the 633 nm of most measurements and 1550 nm.

# %%
geom = em.Geometry()
print(geom)
print(f"rib bottom width = {geom.w_bottom * 1e6:.3f} um;  eps_Au(1550) = {em.EPS_OPT_AU:.2f}")
x, y = em.build_mesh(geom, cpw=20)
print(f"mesh at 20 cells per wavelength (in n_o): {x.size} x {y.size} nodes, fine cell {em.cell_size(20) * 1e9:.1f} nm")

# %%
show("02_mesh.png")

# %% [markdown]
# ## 3. The RF field: FIT electrostatics
#
# **Quasi-statics.** At the modulation frequencies of interest ($\lesssim 100$ GHz, wavelength in LiNbO$_3$
# $\gtrsim 0.5$ mm) the cross-section is $\sim 10^{-2}$ wavelengths wide, so the transverse RF field of the
# quasi-TEM line is the electrostatic field of the electrode voltages. On the FIT grid the potential $\varphi$
# lives on primary nodes, the voltages $\mathbf e = -\mathbf G\varphi$ on primary edges, the fluxes cross dual
# faces, and Gauss's law on every dual cell reads
#
# $$ \mathbf G^\mathsf T \mathbf M_\varepsilon \mathbf G\,\varphi = 0,\qquad
#    (\mathbf M_\varepsilon)_{ee} = \varepsilon_0\,\bar\varepsilon_e\,\tilde A_e / L_e, $$
#
# the static limit of the operators of `SolverFIT3D` (`wakis.electrostatics`). Diagonal anisotropy enters through
# separate $x$- and $y$-edge permittivities ($\varepsilon_{33} = 27.9$ along $x$, $\varepsilon_{11} = 44$ along
# $y$ for X-cut), each the dual-area average of the cells that share the edge. Gold cells are perfect conductors
# (their nodes are fixed at $V$ or 0); the outer boundary is a zero-flux wall. $\mathbf e = -\mathbf G\varphi$ is
# exactly curl-free, and $\varphi^\mathsf T\mathbf K\varphi/2$ is the discrete energy (tested).
#
# **Analytic reference (derived here).** Two coplanar, zero-thickness, semi-infinite plates on $y = 0$ with a gap
# $g = 2a$, at potentials $V_L$ (left) and $V_R$ (right), have the complex potential
# $f(z) = \frac{V_R - V_L}{\pi}\arcsin(z/a) + \frac{V_L + V_R}{2}$, $z = x + i|y|$; the field on the gap line is
# $E_x = (V_L - V_R)/(\pi\sqrt{a^2 - x^2})$, which integrates to $V_L - V_R$ (the conformal-mapping approach to
# modulator electrodes goes back to Marcuse [8]). Because $\varphi$ is even in $y$, $D_y = 0$ on the gap line on
# both sides, so the same $\varphi$ solves the problem for *any* two half-spaces; an anisotropic half-space
# $(\varepsilon_x, \varepsilon_y)$ follows from $y' = y\sqrt{\varepsilon_x/\varepsilon_y}$. The test below puts
# SiO$_2$ above and the LiNbO$_3$ tensor below, imposes the analytic potential on the outer walls and compares
# $E_x$ at depth $g/4$: the error falls at first order, as expected from the $r^{1/2}$ singularity of the
# potential at the plate edges, whose pollution of the interior is $O(h^{2\cdot 1/2})$.

# %%
rf_conv = load("rf_conv")
for k in sorted(rf_conv, key=lambda s: rf_conv[s]["n_per_gap"]):
    r = rf_conv[k]
    print(f"{r['n_per_gap']:4d} cells per gap: max |E_x - E_x,exact| / max |E_x,exact| = {r['depth_quarter_gap']:.2e} (depth g/4), "
          f"{r['gap_line']:.2e} (gap line)")

# %%
rf = em.rf_field(geom, x, y, voltage=1.0)
xm = 0.5 * (x[1:] + x[:-1])
i0 = int(np.argmin(np.abs(xm)))
j0 = int(np.argmin(np.abs(y - 0.5 * geom.t_film)))
print(f"E_x at the rib centre for 1 V across g = {geom.gap * 1e6:.0f} um: {rf['Ex'][i0, j0]:.4e} V/m "
      f"= {rf['Ex'][i0, j0] * geom.gap:.3f} V/g")
show("03_rf_field.png")

# %% [markdown]
# The field inside the rib is well below $V/g$: the clamped permittivity of LiNbO$_3$ (28 along $x$) is seven times
# that of the SiO$_2$ cladding, and $D_x$ continuity across the rib sidewalls pushes the voltage drop into the
# low-permittivity gaps between rib and electrodes (Zhu *et al.* [2], Sec. 3.2.1). The thicker the slab under the
# electrodes, the more of the field reaches the rib.
#
# ## 4. The optical mode
#
# `solve_modes` finds the transverse fields on the same grid plane with the same staggered samples and material
# tensors as the 3D solver (diagonal anisotropy: $\varepsilon_x = n_e^2$, $\varepsilon_{y,z} = n_o^2$ in LiNbO$_3$).
# The electrodes act as perfect conductors here; the slab under them then guides metal-clad TM-like slab
# modes whose index is *above* TE$_{00}$, so the TE$_{00}$ eigenvalue is located with `neff_target` (new in this
# tutorial) from a solve without electrodes, and picked as the mode with the largest $|E_x|^2$ fraction in the rib.

# %%
res = em.analyse(geom, cpw=20, keep_fields=True)
mode = res["_fields"]["mode"]
print(f"TE00: n_eff = {res['neff']:.5f}, fraction of |E_x|^2 in the rib = {res['rib_fraction']:.3f}")
cpw_data = load("cpw")
for k in sorted(cpw_data, key=lambda s: cpw_data[s]["cpw"]):
    r = cpw_data[k]
    print(f"cpw = {r['cpw']:3d}: n_eff = {r['neff']:.6f}, Gamma = {r['gamma_pert']:.5f}, V_pi L = {r['vpil_mzm_Vcm']:.4f} V cm")
show("04_optical_mode.png")

# %% [markdown]
# ## 5. Overlap and $V_\pi L$
#
# **Perturbation theory.** For a $z$-invariant guide carrying power $P$, a small permittivity change shifts the
# propagation constant by $\delta\beta = \frac{\omega\varepsilon_0}{4P}\int\Delta\varepsilon_r\,|\mathbf E|^2\,dA$
# (lossless modes, $e^{+i\omega t}$; Haus [9]), so
#
# $$ \Delta n_\mathrm{eff} = \frac{c\,\varepsilon_0}{4P}\int \Delta\varepsilon_{r,ij}E_i^*E_j\,dA
#    \approx -\frac{c\,\varepsilon_0\, n_e^4 r_{33}}{4P}\int_\mathrm{LN} E^\mathrm{RF}_x |E_x|^2\,dA. $$
#
# We define the overlap by the textbook form $\Delta n_\mathrm{eff} = -\tfrac12 n_e^3 r_{33}\Gamma V/g$:
#
# $$ \Gamma = \frac{g}{V}\,\frac{c\,\varepsilon_0 n_e}{2P}\int_\mathrm{LN} E^\mathrm{RF}_x|E_x|^2\,dA , $$
#
# which reduces to the commonly quoted $\Gamma_\mathrm{conv} = \frac{g}{V}\int_\mathrm{LN}E^\mathrm{RF}_x|E_x|^2 dA
# \big/ \int|\mathbf E|^2 dA$ when $2P = c\varepsilon_0 n_e\int|\mathbf E|^2 dA$, i.e. for a plane wave in
# LiNbO$_3$; for this confined mode they differ by about 8 % (printed below), and only $\Gamma$ gives the
# correct $\Delta n_\mathrm{eff}$. The $r_{13}$ terms ($\Delta\varepsilon_{yy} = \Delta\varepsilon_{zz} =
# -n_o^4 r_{13}E_x$) act on the small $E_y$ and $E_z$ of the quasi-TE mode.
#
# **Exact check.** Re-solving the mode with $\varepsilon + \Delta\varepsilon(V)$ on every edge gives
# $\Delta n_\mathrm{eff}$ with no perturbation theory. With $r_{33}$ only, it must agree with the formula above to
# second order in $\Delta\varepsilon$; with $r_{13}$ added it shows that share.

# %%
print(f"gap {geom.gap * 1e6:.0f} um, 20 cells per wavelength:")
print(f"  Gamma (perturbative definition) = {res['gamma_pert']:.4f};  Gamma_conv = {res['gamma_conv']:.4f}")
for e in res["exact_r33"]:
    print(f"  exact re-solve, r33 only, V = {e['V']:.0f} V: dn/V = {e['dneff'] / e['V']:.6e}"
          f"  (perturbation {res['dn_per_volt_pert']:.6e}, ratio {res['dn_per_volt_pert'] / (e['dneff'] / e['V']):.6f})")
print(f"  with r13: dn/V = {res['dn_per_volt_exact_r33_r13']:.6e}  "
      f"(r13 share {res['dn_per_volt_exact_r33_r13'] / res['exact_r33'][0]['dneff'] - 1:+.2%})")
print(f"  V_pi L (push-pull MZM) = {res['vpil_mzm_Vcm']:.3f} V cm; single-arm phase modulator {2 * res['vpil_mzm_Vcm']:.3f} V cm")
show("05_overlap.png")

# %%
gap = load("gap")
rows = sorted((r for r in gap.values() if r.get("ok")), key=lambda r: r["geometry"]["gap"])
print(" gap [um]   n_eff     Gamma    V_pi L [V cm]  (exact)   loss [dB/cm] at h_Au = 4/2/1 nm")
for r in rows:
    ex = r["exact_r33"][0]["dneff"] / r["exact_r33"][0]["V"]
    losses = " / ".join(f"{L['loss_dB_per_cm']:.3g}" for L in r["loss"])
    print(f"  {r['geometry']['gap'] * 1e6:5.1f}   {r['neff']:.5f}  {r['gamma_pert']:.4f}   {r['vpil_mzm_Vcm']:7.3f}"
          f"     {em.vpil_mzm_Vcm(ex):7.3f}    {losses}")
show("06_vpil_vs_gap.png")

# %% [markdown]
# **Comparison with Wang *et al.* [1].** Their 5, 10 and 20 mm push-pull devices have $V_\pi$ = 4.4, 2.3 and 1.4 V,
# i.e. $V_\pi L$ = 2.2, 2.3 and 2.8 V·cm, measured with a 75 kHz triangular drive. The model gap that gives
# the same $V_\pi L$ is printed below. This is a consistency check, not a validation: the rib width, etch depth,
# sidewall angle and gap of [1] are assumptions here, and the modelled $V_\pi L$ moves by tens of per cent
# across plausible values (Section 6, width sweep).

# %%
vp = np.array([r["vpil_mzm_Vcm"] for r in rows])
gp = np.array([r["geometry"]["gap"] for r in rows])
for target in (2.2, 2.8):
    print(f"model gap for V_pi L = {target} V cm: {np.interp(target, vp, gp) * 1e6:.2f} um")
width = load("width")
for k in sorted(width, key=lambda s: width[s]["geometry"]["w_top"]):
    r = width[k]
    print(f"top width {r['geometry']['w_top'] * 1e6:.1f} um (gap 5 um): Gamma = {r['gamma_pert']:.3f}, V_pi L = {r['vpil_mzm_Vcm']:.3f} V cm")

# %% [markdown]
# ## 6. The gap trade-off
#
# Closing the gap raises the RF field ($\propto 1/g$) but brings the gold into the evanescent tail of the mode.
# **Absorption.** For a lossy region, the absorbed power per unit length is
# $\frac12\omega\varepsilon_0\int|\mathrm{Im}\,\varepsilon_r|\,|\mathbf E|^2dA$, so to first order in
# $\mathrm{Im}\,\varepsilon_\mathrm{Au}$ the power attenuation is
#
# $$ \alpha = \frac{\omega\varepsilon_0|\mathrm{Im}\,\varepsilon_\mathrm{Au}|}{2P}\int_\mathrm{Au}|\mathbf E|^2 dA,
#    \qquad \alpha_\mathrm{dB} = 10\log_{10}(e)\,\alpha, $$
#
# evaluated with the mode solved with $\mathrm{Re}\,\varepsilon_\mathrm{Au} = -93$ inside the gold (Rakic
# model at 1550 nm), on a grid refined to $h_\mathrm{Au}$ at the gold faces that see the mode so that the
# skin depth $\delta = \lambda/(2\pi\,\mathrm{Im}\sqrt{\varepsilon_\mathrm{Au}}) \approx 26$ nm is resolved. The
# formula is tested on a dielectric-filled PEC guide against the exact $2\,\mathrm{Im}\,\beta$. The first-order
# error is $O((\mathrm{Im}/\mathrm{Re}\,\varepsilon_\mathrm{Au})^2) \sim 1\%$; the discretisation error at the gold
# faces is the larger one and is shown by the $h_\mathrm{Au}$ refinement below.

# %%
loss = load("loss")
for gap_um in (3, 5):
    sel = sorted((r for r in loss.values() if r.get("ok") and abs(r["gap"] - gap_um * 1e-6) < 1e-9),
                 key=lambda r: -r["h_metal"])
    print(f"gap {gap_um} um: " + ", ".join(f"h={r['h_metal'] * 1e9:g} nm: {r['loss_dB_per_cm']:.4g}" for r in sel) + " dB/cm")
show("07_loss_tradeoff.png")

# %% [markdown]
# The product $V_\pi L\cdot\alpha_\mathrm{dB}$ [V·dB] is independent of the device length: it is the voltage
# needed for a $\pi$ shift times the electrode-induced insertion loss of that same device, the figure of merit
# behind the constant-V·dB lines of Wang *et al.* (Fig. 4(d) of the version of [1] we read, which plots
# $V_\pi$ against the on-chip loss of the active region across platforms). The panel on the right of Figure 7 shows where the electrode loss
# stops being negligible against the propagation loss of etched TFLN ribs.
#
# ## 7. Time-domain cross-checks
#
# **(a) The $\chi^{(2)}_\mathrm{EO}$ convention in `Chi2Material`.** A plane wave polarised along the $c$ axis
# runs through bulk LiNbO$_3$ with a prescribed uniform bias $E_b = 10^7$ V/m along the same axis, using the
# octant $\chi^{(2)}$ machinery with $\chi^{(2)} = 0$ for SHG and $\chi^{(2)}_\mathrm{eo}$ from the boxed relation.
# A lock-in measures the wavenumber along the crystal with and without bias. The exact reference is the
# discrete dispersion relation of the FIT leapfrog in a medium $\varepsilon + \Delta\varepsilon$
# (`fit_axis_wavenumber_rad_per_m`). The mutants with the opposite sign and without the $1/2$ are run too.
# A live 4 µm run first (well under a second), then the Batch runs at 20, 40 and 80 cells per wavelength:

# %%
live = td.run_1d_pockels(cpw=12, length_m=4e-6, n_avg=4)
print(f"live, 12 cpw: dk measured = {live['dk_meas']:.2f} 1/m, discrete prediction = {live['dk_discrete']:.2f} 1/m "
      f"(ratio {live['dk_meas'] / live['dk_discrete']:.4f})")
td1 = load("td_1d")
for k in sorted(td1, key=float):
    r = td1[k]
    print(f"{float(k):4.0f} cpw: dk_meas/dk_discrete = {r['dk_meas'] / r['dk_discrete']:.5f};  dn_meas = {r['dn_meas_over_k0']:.5e}, "
          f"continuum exact {r['dn_exact_continuum']:.5e}, first order {r['dn_first_order']:.5e}")
mut = load("td_1d_mutants")
for k, r in mut.items():
    print(f"mutant {k}: dk_meas / dk_correct = {r['dk_meas'] / r['dk_discrete']:+.3f}")

# %% [markdown]
# **(b) Phase shift of a biased 3D rib section.** A 3D FIT run of a straight rib (CPML ends, 10 µm between two
# mode monitors) is driven by a TE$_{00}$ `ModeSource` pulse. The bias is the full non-uniform Pockels
# permittivity change of the electrostatic field (r33 and r13), scaled to 100 V across the 5 µm gap so that the
# phase shift over 10 µm is a sizeable fraction of a radian (the model is linear; real devices would break
# down far below this field). The gold is left out of the *optical* structure of this run, so that TE$_{00}$ is
# the fundamental mode of the section (Section 4). Biased minus unbiased phase gives $\Delta n_\mathrm{eff}$
# directly, compared with the exact mode re-solve on the same grid:

# %%
for cpw in (12, 16, 20):
    p = DATA_DIR / f"td_3d_cpw{cpw}.json"
    if not p.exists():
        print(f"cpw {cpw}: missing")
        continue
    r = json.loads(p.read_text())
    print(f"cpw {cpw}: {r['inputs']['cells']:,} cells; dn_eff TD = {r['dneff_td']:.6e}, mode re-solve = {r['dneff_mode_exact']:.6e} "
          f"(ratio {r['dneff_td'] / r['dneff_mode_exact']:.5f}); first-order transverse {r['dneff_pert_transverse']:.6e}")
show("08_td_crosscheck.png")

# %% [markdown]
# ## 8. Limits & failure modes
#
# * **Assumed rib geometry.** Etch depth, width, sidewall angle and gap of the reference device are assumptions;
#   $V_\pi L$ depends on them at the tens-of-per-cent level. The comparison with [1] is a consistency check only.
# * **Quasi-static RF field.** The electrostatic solution is the low-frequency limit of the quasi-TEM line. At tens
#   of GHz, velocity mismatch, conductor (skin-effect) loss and impedance set the bandwidth; none is modelled.
#   The substrate is SiO$_2$ to the domain edge (no Si handle), the far boundaries are zero-flux walls, and the GSG
#   coupling between the two arms is neglected.
# * **EO coefficients.** $r_{33}$ and $r_{13}$ are single values with an unstated clamping condition, measured at
#   visible wavelengths; dispersion to 1550 nm, clamping, photorefraction and DC drift (charge screening in the
#   film, Zhu *et al.* [2]) are not modelled. $r_{22}$ and $r_{51}$ (TE-TM coupling) are omitted.
# * **Gold loss.** First order in $\mathrm{Im}\,\varepsilon_\mathrm{Au}$ with a lossless mode solved at
#   $\mathrm{Re}\,\varepsilon_\mathrm{Au}$. It needs gold-face cells well below the skin depth: 16 nm cells
#   overestimate the loss by a factor 14 (3 µm gap) to 170 (5 µm gap), 4 nm cells by ~12 %, and 1 nm and 0.5 nm agree
#   to < 1 % (Figure 7, left). Thin-film gold differs from the bulk
#   Rakic model; adhesion layers (Ti, Cr) absorb more and are not modelled.
# * **Mode selection.** With metal present, metal-clad slab modes and (with real gold) surface plasmons crowd the
#   spectrum; `te00` selects by rib fraction near a guess. At very small gaps TE$_{00}$ can hybridise with them,
#   which shows up as a drop of the rib fraction (stored in the data).
# * **Time-domain check.** The 3D run uses an exaggerated bias and no electrodes in the optical structure, and the
#   1D run a uniform bias: they test the discretisation and the convention, not breakdown, poling quality or
#   electrode loss.
#
# **Tests** (`tests/test_tut_03_14_tfln_eo_modulator.py`, `tests/test_electrostatics_2d.py`): the conformal-map
# field is the gradient of its potential and integrates to $V$ (dropping the anisotropy factor fails); FIT
# electrostatics converges at first order to it (an isotropic reference fails); the TE$_{00}$ selection (the
# highest-index mode is a slab mode under the gold); perturbation = exact re-solve to $10^{-3}$ (the wrong tensor
# component and $n_e^3$ instead of $n_e^4$ fail by > 30 %); the absorption formula on a lossy guide (field instead
# of power attenuation fails); the live 1D $\chi^{(2)}_\mathrm{EO}$ run (sign-flipped and factor-2 mutants fail);
# and the committed Batch summaries.
#
# ## 9. References
#
# 1. C. Wang, M. Zhang, X. Chen, M. Bertrand, A. Shams-Ansari, S. Chandrasekhar, P. Winzer, M. Lončar,
#    "Integrated lithium niobate electro-optic modulators operating at CMOS-compatible voltages," *Nature*
#    **562**, 101 (2018). [doi:10.1038/s41586-018-0551-y](https://doi.org/10.1038/s41586-018-0551-y)
# 2. D. Zhu *et al.*, "Integrated photonics on thin-film lithium niobate," *Adv. Opt. Photon.* **13**, 242 (2021).
#    [doi:10.1364/AOP.411024](https://doi.org/10.1364/AOP.411024)
# 3. R. S. Weis, T. K. Gaylord, "Lithium niobate: summary of physical properties and crystal structure,"
#    *Appl. Phys. A* **37**, 191 (1985). [doi:10.1007/BF00614817](https://doi.org/10.1007/BF00614817)
# 4. D. E. Zelmon, D. L. Small, D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium
#    niobate and 5 mol.% magnesium oxide-doped lithium niobate," *J. Opt. Soc. Am. B* **14**, 3319 (1997).
#    [doi:10.1364/JOSAB.14.003319](https://doi.org/10.1364/JOSAB.14.003319)
# 5. I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica," *J. Opt. Soc. Am.*
#    **55**, 1205 (1965). [doi:10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205)
# 6. A. Yariv, P. Yeh, *Photonics: Optical Electronics in Modern Communications*, 6th ed. (Oxford University
#    Press, 2007) (electro-optic modulation chapter).
# 7. A. D. Rakić, A. B. Djurišić, J. M. Elazar, M. L. Majewski, "Optical properties of metallic films for
#    vertical-cavity optoelectronic devices," *Appl. Opt.* **37**, 5271 (1998).
#    [doi:10.1364/AO.37.005271](https://doi.org/10.1364/AO.37.005271)
# 8. D. Marcuse, "Optimal electrode design for integrated optics modulators," *IEEE J. Quantum Electron.*
#    **18**, 393 (1982), [doi:10.1109/JQE.1982.1071539](https://doi.org/10.1109/JQE.1982.1071539); correction
#    *ibid.* **18**, 807 (1982), [doi:10.1109/JQE.1982.1071605](https://doi.org/10.1109/JQE.1982.1071605).
# 9. H. A. Haus, *Waves and Fields in Optoelectronics* (Prentice-Hall, 1984) (perturbation theory of
#    waveguide modes).
