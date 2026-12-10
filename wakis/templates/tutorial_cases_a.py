# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial-derived simulation templates for Chapters 01--04 (`tutorial_cases_a`).

Provides six parameterized, self-contained template builders and their result
analyzers and analytical reference functions, derived from the Wakis tutorial
textbook:

* Ch01 `oblique_dielectric_slab` (`tutorials/01_fields_on_a_grid/01-02_slab_rt`)
* Ch02 `emi_shielding_slab` (`tutorials/02_materials/02-04_emi_shielding_materials`)
* Ch03 `temporal_interface_1d` (`tutorials/03_nonlinear_and_time_varying_materials/03-06_time_varying_media`)
* Ch04 `mie_cylinder_2d` (`tutorials/04_diffraction_and_scattering/04-04_mie_cylinder`)
* Ch04 `single_slit_diffraction_2d` (`tutorials/04_diffraction_and_scattering/04-01_single_slit`)
* Ch05 `dipole_near_mirror_2d` (`tutorials/05_radiation_and_antennas/05-03_dipole_near_mirror`)
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from scipy.constants import c as c_light
from scipy.constants import e as q_e
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import hbar, mu_0
from scipy.integrate import quad
from scipy.special import j0, jn, jv, jvp, yv, yvp

from ..analytic.mie_cylinder import (
    cylinder_efficiencies,
    cylinder_rayleigh_efficiencies,
)
from ..dispersive import DispersiveMaterial, Drude, dispersive_lib
from ..field_monitors import DFTMonitor, FluxMonitor
from ..gridFIT3D import GridFIT3D
from ..near2far import Near2FarMonitor
from ..solverFIT3D import SolverFIT3D
from ..sources import CurrentSource, GaussianSource
from ..subcell import sheet_transmission_reflection
from ..tfsf import TFSFSource
from ..time_varying import (
    StepProfile,
    TimeVaryingMaterial,
    temporal_fresnel_coefficients,
)
from . import meshing
from .formulas import slab_reflection_transmission
from .periodic import reflection_transmission
from .shapes import (
    Box,
    Cylinder,
    Sheet,
    material_eps,
    resolve_material,
)
from .simulation import Simulation

ETA_0: float = float(np.sqrt(mu_0 / eps_0))
NP_TO_DB: float = float(20.0 / np.log(10.0))
EV_TO_RAD_S: float = float(q_e / hbar)

__all__ = [
    "dipole_near_mirror_2d",
    "dipole_near_mirror_results",
    "emi_shielding_results",
    "emi_shielding_slab",
    "exact_emi_slab_rt",
    "fraunhofer_single_slit_pattern",
    "mie_cylinder_2d",
    "mie_cylinder_results",
    "oblique_dielectric_slab",
    "oblique_slab_results",
    "pec_cylinder_efficiencies",
    "pec_mirror_pattern_2d",
    "pec_mirror_purcell_2d",
    "rayleigh_sommerfeld_single_slit_pattern",
    "schelkunoff_shielding_decomposition",
    "single_slit_diffraction_2d",
    "single_slit_results",
    "slab_rt_oblique",
    "temporal_interface_1d",
    "temporal_interface_results",
]


# ===========================================================================
# Chapter 01 · 01-02_slab_rt: oblique_dielectric_slab
# ===========================================================================
class _PlanarSlabZ(Box):
    """Planar dielectric slab `z in [z_lo, z_hi]` with subpixel `fill` and `normal`."""

    def __init__(
        self, z_lo: float, z_hi: float, xy_span: float, material: float | str
    ) -> None:
        if z_hi <= z_lo:
            raise ValueError("z_hi must be > z_lo.")
        self.z_lo = float(z_lo)
        self.z_hi = float(z_hi)
        self.xy_span = float(xy_span)
        center = (0.5 * xy_span, 0.5 * xy_span, 0.5 * (self.z_lo + self.z_hi))
        size = (xy_span, xy_span, self.z_hi - self.z_lo)
        super().__init__(center, size, material)

    @staticmethod
    def _overlap(c, h, lo, hi):
        """Fraction of [c - h/2, c + h/2] inside [lo, hi] (point test where h == 0)."""
        c, h = np.broadcast_arrays(np.asarray(c, dtype=float), np.asarray(h, dtype=float))
        a = np.maximum(c - 0.5 * h, lo)
        b = np.minimum(c + 0.5 * h, hi)
        inside = ((c >= lo) & (c <= hi)).astype(float)
        return np.where(h > 0, np.clip(b - a, 0.0, None) / np.where(h > 0, h, 1.0), inside)

    def fill(self, x, y, z, hx, hy, hz, n_sub: int = 16) -> np.ndarray:
        """True volume overlap of the cell with the box [0, xy_span]^2 x [z_lo, z_hi].

        The x and y factors matter: the slab spans exactly one periodic cell, and
        `_periodic_fill` sums the fills of its periodic images, so an x/y-blind fill
        would be counted once per image.
        """
        del n_sub
        return (
            self._overlap(x, hx, 0.0, self.xy_span)
            * self._overlap(y, hy, 0.0, self.xy_span)
            * self._overlap(z, hz, self.z_lo, self.z_hi)
        )

    def normal(self, x, y, z) -> np.ndarray:
        del y
        n = np.zeros((np.asarray(x).size, 3), dtype=float)
        z_mid = 0.5 * (self.z_lo + self.z_hi)
        n[:, 2] = np.where(np.asarray(z).ravel() >= z_mid, 1.0, -1.0)
        return n


def slab_rt_oblique(
    eps_r: complex,
    thickness: float,
    frequency: np.ndarray | float,
    theta_inc_rad: np.ndarray | float = 0.0,
    polarization: str = "s",
    n_out: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Exact transfer-matrix (Airy) reflection and transmission of a dielectric slab.

    At normal incidence (`theta_inc_rad == 0`), `R` and `T` match
    `wakis.templates.formulas.slab_reflection_transmission` identically.

    Parameters
    ----------
    eps_r : float or complex
        Slab relative permittivity [-].
    thickness : float
        Slab physical thickness [m].
    frequency : float or array_like
        Frequencies [Hz].
    theta_inc_rad : float or array_like, optional
        Angle of incidence in surrounding medium `n_out` [rad]. Default 0.0.
    polarization : {'s', 'p', 'te', 'tm'}, optional
        Wave polarization ('s'/'te' or 'p'/'tm') [-]. Default 's'.
    n_out : float, optional
        Surrounding medium refractive index [-]. Default 1.0.

    Returns
    -------
    dict
        `{'r': r, 't': t, 'R': R, 'T': T}` complex amplitudes and power spectra.
    """
    freqs = np.atleast_1d(np.asarray(frequency, dtype=float))
    n_slab = np.sqrt(np.asarray(eps_r, dtype=complex))
    n_slab = np.where(np.imag(n_slab) > 0, -n_slab, n_slab)
    th = np.asarray(theta_inc_rad, dtype=float)
    c1 = np.cos(th)
    s1 = np.sin(th)
    c2 = np.sqrt(1.0 - (float(n_out) * s1 / n_slab) ** 2 + 0j)
    c2 = np.where(np.imag(n_slab * c2) > 0, -c2, c2)

    pol = polarization.lower()
    if pol in ("s", "te"):
        q1 = float(n_out) * c1
        q2 = n_slab * c2
    elif pol in ("p", "tm"):
        q1 = float(n_out) / c1
        q2 = n_slab / c2
    else:
        raise ValueError(f"Unknown polarization {polarization!r}.")

    delta = (2.0 * np.pi * freqs / c_light) * n_slab * c2 * float(thickness)
    m11 = np.cos(delta)
    m22 = np.cos(delta)
    m12 = 1j * np.sin(delta) / q2
    m21 = 1j * q2 * np.sin(delta)
    den = q1 * m11 + (q1**2) * m12 + m21 + q1 * m22
    r = (q1 * m11 + (q1**2) * m12 - m21 - q1 * m22) / den
    t = 2.0 * q1 / den
    R = np.abs(r) ** 2
    T = np.abs(t) ** 2
    return {"r": r, "t": t, "R": R, "T": T}


class _ObliqueSlabSimulation(Simulation):
    """`Simulation` subclass for normal and oblique Bloch incidence on a planar slab."""

    def __init__(
        self,
        *,
        f_min: float,
        f_max: float,
        f0_ref: float,
        lam0_ref: float,
        eps_r: float | str,
        thickness: float,
        theta_inc_rad: float,
        polarization: str,
        cpw: int,
        n_freqs: int,
        n_pml: int,
        cfln: float,
        use_gpu: bool,
        averaging: str,
    ) -> None:
        pol = polarization.strip().lower()
        if pol not in ("s", "p", "te", "tm"):
            raise ValueError(
                f"polarization must be 's', 'p', 'te' or 'tm', got {polarization!r}."
            )
        pol_norm = "s" if pol in ("s", "te") else "p"
        mat = resolve_material(eps_r)
        is_dispersive = isinstance(mat, DispersiveMaterial)
        eps_val = float(material_eps(mat, f_max))
        n_slab = float(np.sqrt(max(eps_val, 1.0)))
        dz = (lam0_ref / n_slab) / float(cpw)

        if is_dispersive:
            n_slab_cells = max(4, math.ceil(float(thickness) / dz - 1e-9))
            dz = float(thickness) / n_slab_cells
            z_lo = float(round(1.00 * lam0_ref / dz) * dz)
        else:
            z_lo = 1.00 * lam0_ref
        z_hi = z_lo + float(thickness)
        z_pad = 0.70 * lam0_ref if abs(theta_inc_rad) > 1e-12 else 0.85 * lam0_ref
        nz = round((z_hi + z_pad) / dz) + 2 * int(n_pml)

        self._custom_axes = [
            np.array([0.0, dz], dtype=float),
            np.array([0.0, dz], dtype=float),
            np.arange(nz + 1, dtype=float) * dz,
        ]
        slab: Box = (
            Box((0.5 * dz, 0.5 * dz, 0.5 * (z_lo + z_hi)), (dz, dz, z_hi - z_lo), eps_r)
            if is_dispersive
            else _PlanarSlabZ(z_lo, z_hi, dz, eps_r)
        )

        is_oblique = abs(theta_inc_rad) > 1e-12
        kx = (2.0 * np.pi / lam0_ref) * math.sin(theta_inc_rad) if is_oblique else 0.0
        bc_x = "bloch" if is_oblique else "periodic"
        boundaries = ([bc_x, "periodic", "cpml"], [bc_x, "periodic", "cpml"])
        dtype = np.complex128 if is_oblique else np.float64
        # In Wakis's exp(+j*omega*t) convention, a forward +x/+z plane wave
        # exp(j*(omega*t - kx*x - kz*z)) has Bloch wavevector k_bloch = (-kx, 0, 0)
        # and source profile exp(-j*kx*x), matching wakis.floquet and DiffractionMonitor.
        k_bloch = (-kx, 0.0, 0.0) if is_oblique else None

        super().__init__(
            f_min,
            f_max,
            structures=[slab],
            boundaries=boundaries,
            domain=(0.0, dz, 0.0, dz, 0.0, float(nz * dz)),
            cells_per_wavelength=float(cpw * n_slab),
            n_pml=int(n_pml),
            n_freqs=int(n_freqs),
            cfln=float(cfln),
            dtype=dtype,
            k_bloch=k_bloch,
            use_gpu=bool(use_gpu),
            averaging=averaging,
        )
        self.f0_ref = float(f0_ref)
        self.lam0_ref = float(lam0_ref)
        self.theta_inc_rad = float(theta_inc_rad)
        self.polarization = pol_norm
        self.kx = float(kx)
        self.dz = float(dz)

        if is_oblique:
            th_deg = math.degrees(abs(theta_inc_rad))
            fw = (
                0.055 * f0_ref
                if th_deg > 55.0
                else (0.11 * f0_ref if th_deg > 30.0 else 0.22 * f0_ref)
            )
            self.pulse = GaussianSource(f0_ref, fwidth=fw, cutoff=4.2)
            ring_time = 14.0 * lam0_ref / (c_light * (math.cos(theta_inc_rad) ** 2))
        else:
            self.pulse = GaussianSource(f0_ref, fwidth=0.38 * f0_ref, cutoff=4.5)
            ring_time = 18.0 * lam0_ref / c_light

        dt_est = float(cfln / (c_light * math.sqrt(3.0 / (dz**2))))
        self._nt_single = math.ceil((self.pulse.end_time + ring_time) / dt_est)
        self._natural_max_time = float(self.pulse.end_time + ring_time)
        self.max_steps_default = math.ceil(2.5 * self._nt_single)
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "complex128" if is_oblique else "float64",
            "monitors": [(int(n_freqs), 1, 2), (int(n_freqs), 1, 2)],
        }

        z_src = float((n_pml + round(0.35 * lam0_ref / dz)) * dz)
        z_refl = float((n_pml + round(0.68 * lam0_ref / dz)) * dz)
        z_tran = float(z_hi + (0.30 if is_oblique else 0.35) * lam0_ref)
        comp = "y" if (is_oblique and pol_norm == "s") else "x"
        amp_fn = (lambda X, Y, Z, kx=kx: np.exp(-1j * kx * X)) if is_oblique else None
        self.add_source(
            CurrentSource(
                self.pulse,
                component=comp,
                center=(0.5 * dz, 0.5 * dz, z_src),
                size=(dz, dz, 0.0),
                amplitude=1.0,
                amp_func=amp_fn,
            )
        )
        self.add_monitor(
            "reflection",
            FluxMonitor(
                self.frequencies,
                center=(0.5 * dz, 0.5 * dz, z_refl),
                size=(dz, dz, 0.0),
            ),
        )
        self.add_monitor(
            "transmission",
            FluxMonitor(
                self.frequencies,
                center=(0.5 * dz, 0.5 * dz, z_tran),
                size=(dz, dz, 0.0),
            ),
        )

        # Analytical reference at band center and across frequencies
        if is_oblique:
            sin_th_f = np.clip(
                (f0_ref / self.frequencies) * math.sin(theta_inc_rad),
                -0.999999,
                0.999999,
            )
            th_f = np.arcsin(sin_th_f)
        else:
            th_f = np.zeros_like(self.frequencies)
        self._th_f = th_f
        eps_center_c = (
            complex(mat.epsilon(f0_ref)) if is_dispersive else complex(eps_val)
        )
        rt_center = slab_rt_oblique(
            eps_center_c, thickness, f0_ref, theta_inc_rad, pol_norm
        )
        self.design = {
            "eps_r": eps_r,
            "n_slab": n_slab,
            "thickness": float(thickness),
            "theta_inc_rad": float(theta_inc_rad),
            "theta_inc_deg": float(math.degrees(theta_inc_rad)),
            "brewster_angle_rad": float(math.atan(n_slab)),
            "brewster_angle_deg": float(math.degrees(math.atan(n_slab))),
            "polarization": pol_norm,
            "cpw": int(cpw),
            "dz_m": float(dz),
            "cells_across_slab": float(thickness / dz),
            "R_analytic_center": float(rt_center["R"][0]),
            "T_analytic_center": float(rt_center["T"][0]),
        }

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def run(
        self,
        energy_decay: float | None = 1e-4,
        max_time: float | None = None,
        reference: bool = True,
    ) -> _ObliqueSlabSimulation:
        del energy_decay
        if self.solver is None or not self.solver.step_0:
            self.build()
        nt_natural = int(np.ceil(self._natural_max_time / self.solver.dt))
        if max_time is None:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        else:
            self.Nt_max = int(np.ceil(float(max_time) / self.solver.dt))
        nt_run = min(self.Nt_max, nt_natural)
        self.run_sources, self.run_monitors = self._run(self.solver, None, nt_run)
        if reference:
            ref_solver = self._new_solver(with_structures=False)
            _, self.reference_monitors = self._run(ref_solver, None, nt_run)
        self.stopped_by = "step_budget" if self.Nt_max < nt_natural else "fixed_steps"
        return self


def oblique_dielectric_slab(
    eps_r: float | str = 4.0,
    thickness: float = 0.625e-6,
    f_min: float = 1.798754748e14,
    f_max: float = 4.197094412e14,
    theta_inc_rad: float = 0.0,
    polarization: str = "s",
    cpw: int = 28,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    Dielectric slab under normal or oblique Bloch plane-wave incidence (Tutorial 1.2).

    Extends `dielectric_slab_cell` with incidence angle `theta_inc_rad`,
    `s`/`p` polarization, and Kottke subpixel smoothing. Validated against the
    exact Fresnel/Airy transfer matrix (`slab_reflection_transmission` and
    `slab_rt_oblique`) and energy conservation `R + T = 1`.

    Parameters
    ----------
    eps_r : float or str, optional
        Slab relative permittivity (number >= 1 or dispersive material key) [-]. Default 4.0.
    thickness : float, optional
        Slab physical thickness along z [m]. Default 0.625e-6.
    f_min : float, optional
        Lower frequency bound [Hz]. Default 1.798754748e14.
    f_max : float, optional
        Upper frequency bound [Hz]. Default 4.197094412e14.
    theta_inc_rad : float, optional
        Incidence angle from the normal in vacuum [rad], in [0, pi/2). Default 0.0.
    polarization : str, optional
        Wave polarization ('s'/'te' or 'p'/'tm') [-]. Default 's'.
    cpw : int, optional
        Cells per wavelength inside the dielectric slab [cells]. Default 28.
    **simulation_kwargs
        Optional `Simulation` overrides (`n_freqs`, `cells_per_wavelength`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured slab simulation. Run with `sim.run(reference=True)` and
        analyze with `oblique_slab_results(sim)` or `reflection_transmission(sim)`.
    """
    if float(thickness) <= 0.0:
        raise ValueError(f"thickness must be > 0, got {thickness}.")
    if not (0.0 < float(f_min) < float(f_max)):
        raise ValueError("Require 0 < f_min < f_max.")
    if not (0.0 <= float(theta_inc_rad) < 0.5 * math.pi):
        raise ValueError("theta_inc_rad must lie in [0, pi/2).")
    if int(cpw) < 4:
        raise ValueError(f"cpw must be >= 4, got {cpw}.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw = max(4, round(float(simulation_kwargs["cells_per_wavelength"])))

    f0_ref = 0.5 * (float(f_min) + float(f_max))
    lam0_ref = c_light / f0_ref
    is_oblique = abs(float(theta_inc_rad)) > 1e-12
    f_min_eff = float(f_min)
    f_max_eff = float(f_max)
    if is_oblique:
        # Ensure all monitored frequencies lie strictly above the Bloch cutoff f_cut = f0 * sin(theta)
        f_cut = f0_ref * abs(math.sin(float(theta_inc_rad)))
        th_deg = math.degrees(abs(float(theta_inc_rad)))
        fw = (
            0.055 * f0_ref
            if th_deg > 55.0
            else (0.11 * f0_ref if th_deg > 30.0 else 0.22 * f0_ref)
        )
        half_band = min(
            0.5 * (f_max_eff - f_min_eff), 0.5 * fw, 0.35 * (f0_ref - f_cut)
        )
        f_min_eff = f0_ref - half_band
        f_max_eff = f0_ref + half_band

    n_freqs = int(simulation_kwargs.get("n_freqs", 11 if is_oblique else 41))
    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _ObliqueSlabSimulation(
        f_min=f_min_eff,
        f_max=f_max_eff,
        f0_ref=f0_ref,
        lam0_ref=lam0_ref,
        eps_r=eps_r,
        thickness=float(thickness),
        theta_inc_rad=float(theta_inc_rad),
        polarization=polarization,
        cpw=int(cpw),
        n_freqs=n_freqs,
        n_pml=10,
        cfln=0.5,
        use_gpu=use_gpu,
        averaging="kottke",
    )


def oblique_slab_results(sim: Simulation) -> dict[str, Any]:
    """
    Extract reflectance, transmittance, power balance, and Fresnel/Airy error metrics.

    Parameters
    ----------
    sim : Simulation
        Completed `oblique_dielectric_slab` simulation run with `reference=True`.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    r_spec, t_spec = reflection_transmission(sim)
    r_arr = np.asarray(r_spec, dtype=float)
    t_arr = np.asarray(t_spec, dtype=float)
    rt_arr = r_arr + t_arr
    f_hz = np.asarray(sim.frequencies, dtype=float)

    mat = resolve_material(sim.design["eps_r"])
    eps_f: np.ndarray | float = (
        mat.epsilon(f_hz)
        if isinstance(mat, DispersiveMaterial)
        else float(material_eps(mat, sim.f_center))
    )
    thickness = float(sim.design["thickness"])
    th_inc = float(sim.design.get("theta_inc_rad", 0.0))
    pol = str(sim.design.get("polarization", "s"))
    th_f = getattr(sim, "_th_f", th_inc)

    if abs(th_inc) <= 1e-12:
        r_ex, t_ex = slab_reflection_transmission(eps_f, thickness, f_hz)
    else:
        ob = slab_rt_oblique(eps_f, thickness, f_hz, th_f, pol)
        r_ex, t_ex = ob["R"], ob["T"]

    mid = f_hz.size // 2
    rms_r = float(np.sqrt(np.mean((r_arr - r_ex) ** 2)))
    rms_t = float(np.sqrt(np.mean((t_arr - t_ex) ** 2)))
    metrics = {
        "min_R": float(np.min(r_arr)),
        "max_R": float(np.max(r_arr)),
        "min_T": float(np.min(t_arr)),
        "max_T": float(np.max(t_arr)),
        "R_center": float(r_arr[mid]),
        "T_center": float(t_arr[mid]),
        "power_balance_min": float(np.min(rt_arr)),
        "power_balance_max": float(np.max(rt_arr)),
        "rms_error_R": rms_r,
        "rms_error_T": rms_t,
    }
    spectra = {
        "f_hz": [float(v) for v in f_hz],
        "R": [float(v) for v in r_arr],
        "T": [float(v) for v in t_arr],
        "R_plus_T": [float(v) for v in rt_arr],
        "R_analytic": [float(v) for v in r_ex],
        "T_analytic": [float(v) for v in t_ex],
    }
    npz = {
        "f_hz": f_hz,
        "R": r_arr,
        "T": t_arr,
        "R_plus_T": rt_arr,
        "R_analytic": r_ex,
        "T_analytic": t_ex,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}


# ===========================================================================
# Chapter 02 · 02-04_emi_shielding_materials: emi_shielding_slab
# ===========================================================================
def _passive_index_and_impedance(
    eps_r: np.ndarray | complex,
    mu_r: np.ndarray | complex,
) -> tuple[np.ndarray, np.ndarray]:
    """Passive refractive index `n` (`Im(n) <= 0`) and relative impedance `z_rel` (`Re(z_rel) >= 0`)."""
    eps_c = np.asarray(eps_r, dtype=np.complex128)
    mu_c = np.asarray(mu_r, dtype=np.complex128)
    n = np.sqrt(eps_c * mu_c)
    n = np.where((np.imag(n) > 0.0) | ((np.imag(n) == 0.0) & (np.real(n) < 0.0)), -n, n)
    z_rel = np.sqrt(mu_c / eps_c)
    z_rel = np.where(np.real(z_rel) < 0.0, -z_rel, z_rel)
    return n, z_rel


def exact_emi_slab_rt(
    f_hz: np.ndarray | float,
    eps_r: np.ndarray | complex,
    mu_r: np.ndarray | complex,
    thickness: float,
) -> dict[str, np.ndarray]:
    """
    Exact normal-incidence transfer-matrix R, T, and absorption A for a magnetodielectric slab.

    Parameters
    ----------
    f_hz : float or array_like
        Frequencies [Hz].
    eps_r, mu_r : complex or array_like
        Complex relative permittivity and permeability in `exp(+i*omega*t)` [-].
    thickness : float
        Slab thickness [m].

    Returns
    -------
    dict
        `{'r', 't', 'R', 'T', 'A', 'n', 'z_rel', 'r12', 'P'}`.
    """
    omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    n, z_rel = _passive_index_and_impedance(eps_r, mu_r)
    r12 = (z_rel - 1.0) / (z_rel + 1.0)
    P = np.exp(-1j * (omega / c_light) * n * float(thickness))
    denom = 1.0 - (r12**2) * (P**2)
    r = r12 * (1.0 - P**2) / denom
    t = (1.0 - r12**2) * P / denom
    R = np.abs(r) ** 2
    T = np.abs(t) ** 2
    A = 1.0 - R - T
    return {
        "r": r,
        "t": t,
        "R": R,
        "T": T,
        "A": A,
        "n": n,
        "z_rel": z_rel,
        "r12": r12,
        "P": P,
    }


def schelkunoff_shielding_decomposition(
    f_hz: np.ndarray | float,
    eps_r: np.ndarray | complex,
    mu_r: np.ndarray | complex,
    thickness: float,
) -> dict[str, np.ndarray]:
    """
    Schelkunoff (1943) shielding effectiveness decomposition `SE = SE_R + SE_A + SE_M` [dB].

    Parameters
    ----------
    f_hz : float or array_like
        Frequencies [Hz].
    eps_r, mu_r : complex or array_like
        Complex relative permittivity and permeability in `exp(+i*omega*t)` [-].
    thickness : float
        Slab thickness [m].

    Returns
    -------
    dict
        `{'SE_total_db', 'SE_R_db', 'SE_A_db', 'SE_M_db', 'R', 'T', 'A'}`.
    """
    omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    tm = exact_emi_slab_rt(f_hz, eps_r, mu_r, thickness)
    z_rel = tm["z_rel"]
    r12 = tm["r12"]
    P = tm["P"]
    T = np.maximum(tm["T"], 1e-300)

    se_r = np.broadcast_to(
        20.0
        * np.log10(np.abs(1.0 + z_rel) ** 2 / np.maximum(4.0 * np.abs(z_rel), 1e-300)),
        np.shape(T),
    ).copy()
    se_a = np.broadcast_to(
        NP_TO_DB * (omega / c_light) * (-np.imag(tm["n"])) * float(thickness),
        np.shape(T),
    ).copy()
    se_m = 20.0 * np.log10(np.maximum(np.abs(1.0 - (r12**2) * (P**2)), 1e-300))
    se_total = np.where(tm["T"] > 1e-290, -10.0 * np.log10(T), se_r + se_a + se_m)
    return {
        "SE_total_db": se_total,
        "SE_R_db": se_r,
        "SE_A_db": se_a,
        "SE_M_db": se_m,
        "R": tm["R"],
        "T": tm["T"],
        "A": tm["A"],
    }


def _build_emi_graded_z_grid(
    z_lo: float,
    z_hi: float,
    dz_slab: float,
    z_min_dom: float,
    z_max_dom: float,
    dz_vac: float,
    ratio: float = 1.16,
    collar_cells: int = 4,
) -> tuple[np.ndarray, float]:
    """Locally refined 1D `z` node array with exact slab interface alignment."""
    d = float(z_hi - z_lo)
    n_slab = max(4, int(np.ceil(d / float(dz_slab) - 1e-9)))
    dz_actual = d / n_slab
    z_fine_lo = float(z_lo) - collar_cells * dz_actual
    z_fine_hi = float(z_hi) + collar_cells * dz_actual
    n_fine = n_slab + 2 * collar_cells
    z_fine = np.linspace(z_fine_lo, z_fine_hi, n_fine + 1)
    margin = 2.0 * max(dz_actual, float(dz_vac))
    z_min_eff = min(float(z_min_dom), z_fine_lo - margin)
    z_max_eff = max(float(z_max_dom), z_fine_hi + margin)

    def _grade_side(z_start: float, z_stop: float) -> np.ndarray:
        pts = [z_start]
        dz = dz_actual
        direction = 1.0 if z_stop > z_start else -1.0
        while abs(z_stop - pts[-1]) > 1.25 * dz:
            dz = min(dz * ratio, float(dz_vac))
            pts.append(pts[-1] + direction * dz)
        rem = abs(z_stop - pts[-1])
        n_rem = max(1, int(np.ceil(rem / float(dz_vac))))
        tail = np.linspace(pts[-1], z_stop, n_rem + 1)[1:]
        return np.sort(np.concatenate([pts, tail]))

    z_left = _grade_side(z_fine_lo, z_min_eff)[:-1]
    z_right = _grade_side(z_fine_hi, z_max_eff)[1:]
    return np.concatenate([z_left, z_fine, z_right]), float(dz_actual)


class _EMIShieldingSlabSimulation(Simulation):
    """`Simulation` subclass for conductive/magnetic EMI shielding slabs (Tutorial 2.4)."""

    def __init__(
        self,
        *,
        material_name: str,
        thickness: float,
        f_min: float,
        f_max: float,
        use_thin_sheet: bool,
        cpw_target: float,
        n_freqs: int,
        use_gpu: bool,
    ) -> None:
        key = material_name.strip().lower()
        if key not in dispersive_lib:
            raise ValueError(
                f"Unknown EMI material {material_name!r}. Choose one of {sorted(dispersive_lib)}."
            )
        mat = dispersive_lib[key]
        freqs = np.linspace(float(f_min), float(f_max), int(n_freqs))
        f0 = 0.5 * (float(f_min) + float(f_max))
        fwidth = 0.72 * (float(f_max) - float(f_min))

        dz_vac = (c_light / float(f_max)) / max(float(cpw_target) * 1.25, 25.0)
        z_min_dom = -0.045
        z_max_dom = (0.0 if use_thin_sheet else float(thickness)) + 0.045

        if use_thin_sheet:
            if mat.sigma <= 0.0:
                raise ValueError(
                    f"use_thin_sheet=True requires a conductive material (sigma > 0), "
                    f"got sigma={mat.sigma} for {key!r}."
                )
            mu_r_max = max(float(np.real(mat.mu(float(f_max)))), 1.0)
            delta_min = float(
                np.sqrt(
                    2.0 / (2.0 * np.pi * float(f_max) * mu_0 * mu_r_max * mat.sigma)
                )
            )
            if float(thickness) > delta_min:
                raise ValueError(
                    f"use_thin_sheet=True requires thickness <= skin depth "
                    f"delta(f_max)={delta_min:.3e} m for {key!r} at f_max={float(f_max):.3e} Hz "
                    f"(got thickness={float(thickness):.3e} m, d/delta={float(thickness) / delta_min:.2f} > 1); "
                    f"use use_thin_sheet=False to resolve thick-foil skin-effect attenuation."
                )
            dz_act = min(dz_vac, 1.5e-3)
            nz = round((z_max_dom - z_min_dom) / dz_act)
            z_nodes = np.linspace(z_min_dom, z_max_dom, nz + 1)
            iz_zero = int(np.argmin(np.abs(z_nodes - 0.0)))
            z_nodes = z_nodes - z_nodes[iz_zero]
            dz_act = float(z_nodes[1] - z_nodes[0])
            n_slab_cells = 1
        else:
            eps_f = mat.epsilon(freqs)
            mu_f = mat.mu(freqs)
            n_f, _ = _passive_index_and_impedance(eps_f, mu_f)
            n_abs_max = float(np.max(np.abs(n_f)))
            lam_mat_min = (c_light / float(f_max)) / max(n_abs_max, 1.0)
            dz_target = min(
                lam_mat_min / float(cpw_target),
                float(thickness) / max(6.0, 0.35 * float(cpw_target)),
            )
            if mat.sigma > 0.0:
                delta_min = float(
                    np.sqrt(2.0 / (2.0 * np.pi * float(f_max) * mu_0 * mat.sigma))
                )
                dz_target = min(
                    dz_target, delta_min / max(4.5, 0.22 * float(cpw_target))
                )
            z_nodes, dz_act = _build_emi_graded_z_grid(
                0.0, float(thickness), dz_target, z_min_dom, z_max_dom, dz_vac
            )
            n_slab_cells = max(4, round(float(thickness) / dz_act))

        dxy = max(dz_act * 8.0, 2.0e-3)
        x_nodes = np.linspace(-dxy, dxy, 3)
        y_nodes = np.linspace(-dxy, dxy, 3)
        self._custom_axes = [x_nodes, y_nodes, z_nodes]

        slab_box = Box(
            (0.0, 0.0, 0.0 if use_thin_sheet else 0.5 * float(thickness)),
            (2.0 * dxy, 2.0 * dxy, 0.0 if use_thin_sheet else float(thickness)),
            "pec" if use_thin_sheet else mat,
        )
        super().__init__(
            f_min,
            f_max,
            structures=[slab_box],
            boundaries=(
                ["periodic", "periodic", "cpml"],
                ["periodic", "periodic", "cpml"],
            ),
            domain=(-dxy, dxy, -dxy, dxy, float(z_nodes[0]), float(z_nodes[-1])),
            cells_per_wavelength=float(cpw_target),
            n_pml=10,
            n_freqs=int(n_freqs),
            cfln=0.80,
            use_gpu=bool(use_gpu),
        )
        self.pulse = GaussianSource(f0, fwidth=fwidth, cutoff=3.6)
        self.material_name = key
        self.mat = mat
        self.thickness = float(thickness)
        self.use_thin_sheet = bool(use_thin_sheet)
        self.dxy = float(dxy)
        self.dz_act = float(dz_act)

        z_hi_slab = 0.0 if use_thin_sheet else float(thickness)
        iz_src = int(np.argmin(np.abs(z_nodes - (-0.015))))
        iz_r = int(np.argmin(np.abs(z_nodes - (-0.006))))
        iz_t = int(np.argmin(np.abs(z_nodes - (z_hi_slab + 0.006))))
        self.z_src = float(z_nodes[iz_src])
        self.z_r = float(z_nodes[iz_r])
        self.z_t = float(z_nodes[iz_t])

        if key == "tio2 ceramic":
            t_ring = 4.5e-9
        elif key in ("cnt silicone", "ni-graphite silicone", "copper foil"):
            t_ring = 1.2e-9
        else:
            t_ring = 2.1e-9
        self.t_ring = float(t_ring)

        min_dz = float(np.min(np.diff(z_nodes)))
        inv_sq = 1.0 / (dxy**2) + 1.0 / (dxy**2) + 1.0 / (min_dz**2)
        dt_est = float(0.80 / (c_light * math.sqrt(inv_sq)))
        self._nt_ref = math.ceil((self.pulse.end_time + 0.45e-9) / dt_est)
        self._nt_slab = math.ceil((self.pulse.end_time + t_ring) / dt_est)
        self._natural_max_time = float(self.pulse.end_time + t_ring)
        self.max_steps_default = math.ceil(1.25 * (self._nt_ref + self._nt_slab))
        n_poles = max(
            1, len(getattr(mat, "poles", ())) + len(getattr(mat, "mu_poles", ()))
        )
        self.estimate_kwargs: dict[str, Any] = {
            "dispersive_edges": 0 if use_thin_sheet else int(12 * n_slab_cells),
            "n_poles": n_poles,
            "monitors": [(int(n_freqs), 4, 2), (int(n_freqs), 4, 2)],
        }

        self.add_source(
            CurrentSource(
                self.pulse,
                component="x",
                center=(0.0, 0.0, self.z_src),
                size=(2.0 * dxy, 2.0 * dxy, 0.0),
                amplitude=1.0,
            )
        )
        self.add_monitor(
            "reflection",
            FluxMonitor(
                self.frequencies,
                center=(0.0, 0.0, self.z_r),
                size=(2.0 * dxy, 2.0 * dxy, 0.0),
            ),
        )
        self.add_monitor(
            "transmission",
            FluxMonitor(
                self.frequencies,
                center=(0.0, 0.0, self.z_t),
                size=(2.0 * dxy, 2.0 * dxy, 0.0),
            ),
        )

        sch_center = schelkunoff_shielding_decomposition(
            np.array([f0]), mat.epsilon(f0), mat.mu(f0), float(thickness)
        )
        self.design = {
            "material_name": key,
            "thickness": float(thickness),
            "use_thin_sheet": bool(use_thin_sheet),
            "cpw_target": float(cpw_target),
            "dz_slab_m": float(dz_act),
            "SE_total_center_db": float(sch_center["SE_total_db"][0]),
            "SE_R_center_db": float(sch_center["SE_R_db"][0]),
            "SE_A_center_db": float(sch_center["SE_A_db"][0]),
            "SE_M_center_db": float(sch_center["SE_M_db"][0]),
        }

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def build(self) -> SolverFIT3D:
        x, y, z = self._axes = [self._axis(a) for a in range(3)]
        self.grid = GridFIT3D(x=x, y=y, z=z, verbose=0)
        self.solver = self._new_solver(with_structures=True)
        return self.solver

    def _new_solver(self, with_structures: bool) -> SolverFIT3D:
        x, y, z = self._axes
        grid = self.grid if with_structures else GridFIT3D(x=x, y=y, z=z, verbose=0)
        solver = SolverFIT3D(
            grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            cfln=self.cfln,
            use_stl=False,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        if with_structures:
            if self.use_thin_sheet:
                solver.add_sheet(
                    plane="xy",
                    position=0.0,
                    sigma_s=self.mat.sigma,
                    thickness=float(self.thickness),
                    mode="thin",
                )
            else:
                solver.add_dispersive_material(
                    self.mat,
                    center=(0.0, 0.0, 0.5 * float(self.thickness)),
                    size=(10.0 * self.dxy, 10.0 * self.dxy, float(self.thickness)),
                )
        return solver

    def run(
        self,
        energy_decay: float | None = 1e-4,
        max_time: float | None = None,
        reference: bool = True,
    ) -> _EMIShieldingSlabSimulation:
        del energy_decay
        if self.solver is None or not self.solver.step_0:
            self.build()
        nt_natural = int(np.ceil(self._natural_max_time / self.solver.dt))
        if max_time is None:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        else:
            self.Nt_max = int(np.ceil(float(max_time) / self.solver.dt))
        nt_slab = min(self.Nt_max, nt_natural)
        nt_ref = min(
            nt_slab,
            int(np.ceil((self.pulse.end_time + 0.45e-9) / self.solver.dt)),
        )
        self.run_sources, self.run_monitors = self._run(self.solver, None, nt_slab)
        if reference:
            ref_solver = self._new_solver(with_structures=False)
            _, self.reference_monitors = self._run(ref_solver, None, nt_ref)
        self.stopped_by = "step_budget" if self.Nt_max < nt_natural else "fixed_steps"
        return self


def emi_shielding_slab(
    material_name: str = "magnetic particle silicone",
    thickness: float = 1.0e-3,
    f_min: float = 0.4e9,
    f_max: float = 2.2e9,
    use_thin_sheet: bool = False,
    cpw_target: float = 20.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    Conductive, dielectric, or magnetodielectric EMI shielding slab (Tutorial 2.4).

    Simulates normal-incidence plane-wave reflection $R(f)$, transmission $T(f)$,
    absorption $A(f) = 1 - R - T$, and shielding effectiveness
    $\\mathrm{SE}(f) = -10\\log_{10} T(f)$ across the six commercial EMI material
    classes in `wakis.material_library` using a skin-depth-graded $z$-mesh or
    `solver.add_sheet` for subcell metallic films.

    Parameters
    ----------
    material_name : str, optional
        Material name in `wakis.dispersive.dispersive_lib` (e.g. 'magnetic particle silicone',
        'sendust flake sheet', 'tio2 ceramic', 'cnt silicone', 'ni-graphite silicone',
        'copper foil') [-]. Default 'magnetic particle silicone'.
    thickness : float, optional
        Slab or conductive film thickness [m]. Default 1.0e-3.
    f_min : float, optional
        Lower frequency bound [Hz]. Default 0.4e9.
    f_max : float, optional
        Upper frequency bound [Hz]. Default 2.2e9.
    use_thin_sheet : bool, optional
        If True, model the layer as a subcell zero-thickness conductive sheet via
        `solver.add_sheet(..., mode='thin')` [-]. Default False.
    cpw_target : float, optional
        Target minimum cells per wavelength inside the slab [cells]. Default 20.0.
    **simulation_kwargs
        Optional `Simulation` overrides (`n_freqs`, `cells_per_wavelength`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured EMI slab simulation. Run with `sim.run(reference=True)` and
        analyze with `emi_shielding_results(sim)`.
    """
    if float(thickness) <= 0.0:
        raise ValueError(f"thickness must be > 0, got {thickness}.")
    if not (0.0 < float(f_min) < float(f_max)):
        raise ValueError("Require 0 < f_min < f_max.")
    if float(cpw_target) < 4.0:
        raise ValueError(f"cpw_target must be >= 4, got {cpw_target}.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw_target = max(4.0, float(simulation_kwargs["cells_per_wavelength"]))

    n_freqs = int(simulation_kwargs.get("n_freqs", 19))
    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _EMIShieldingSlabSimulation(
        material_name=material_name,
        thickness=float(thickness),
        f_min=float(f_min),
        f_max=float(f_max),
        use_thin_sheet=bool(use_thin_sheet),
        cpw_target=float(cpw_target),
        n_freqs=n_freqs,
        use_gpu=use_gpu,
    )


def emi_shielding_results(sim: _EMIShieldingSlabSimulation) -> dict[str, Any]:
    """
    Extract R, T, absorption A, shielding effectiveness SE [dB], and transfer-matrix errors.

    Parameters
    ----------
    sim : Simulation
        Completed `emi_shielding_slab` simulation run with `reference=True`.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    pr0 = sim.reference_monitor("reflection").get_flux()
    pt0 = sim.reference_monitor("transmission").get_flux()
    pr1 = sim.monitor("reflection").get_flux()
    pt1 = sim.monitor("transmission").get_flux()

    r_arr = np.asarray(1.0 - pr1 / pr0, dtype=float)
    t_arr = np.asarray(pt1 / pt0, dtype=float)
    rt_arr = r_arr + t_arr
    a_arr = 1.0 - rt_arr
    se_db = -10.0 * np.log10(np.maximum(t_arr, 1e-300))
    f_hz = np.asarray(sim.frequencies, dtype=float)

    mat = sim.mat
    d = float(sim.thickness)
    if sim.use_thin_sheet:
        _, _, t_ex, r_ex = sheet_transmission_reflection(
            np.full_like(f_hz, mat.sigma * d), f=f_hz
        )
        se_ex_db = -10.0 * np.log10(np.maximum(t_ex, 1e-300))
        se_r_mid = float(se_ex_db[f_hz.size // 2])
        se_a_mid = 0.0
    else:
        sch = schelkunoff_shielding_decomposition(
            f_hz, mat.epsilon(f_hz), mat.mu(f_hz), d
        )
        r_ex, t_ex, _a_ex = sch["R"], sch["T"], sch["A"]
        se_ex_db = sch["SE_total_db"]
        mid = f_hz.size // 2
        se_r_mid = float(sch["SE_R_db"][mid])
        se_a_mid = float(sch["SE_A_db"][mid])

    rms_r = float(np.sqrt(np.mean((r_arr - r_ex) ** 2)))
    rms_t = float(np.sqrt(np.mean((t_arr - t_ex) ** 2)))
    metrics = {
        "min_R": float(np.min(r_arr)),
        "max_R": float(np.max(r_arr)),
        "min_T": float(np.min(t_arr)),
        "max_T": float(np.max(t_arr)),
        "mean_A": float(np.mean(a_arr)),
        "mean_SE_db": float(np.mean(se_db)),
        "max_SE_db": float(np.max(se_db)),
        "SE_R_center_db": se_r_mid,
        "SE_A_center_db": se_a_mid,
        "rms_error_R": rms_r,
        "rms_error_T": rms_t,
    }
    spectra = {
        "f_hz": [float(v) for v in f_hz],
        "R": [float(v) for v in r_arr],
        "T": [float(v) for v in t_arr],
        "R_plus_T": [float(v) for v in rt_arr],
        "A": [float(v) for v in a_arr],
        "SE_db": [float(v) for v in se_db],
        "R_analytic": [float(v) for v in r_ex],
        "T_analytic": [float(v) for v in t_ex],
        "SE_analytic_db": [float(v) for v in se_ex_db],
    }
    npz = {
        "f_hz": f_hz,
        "R": r_arr,
        "T": t_arr,
        "R_plus_T": rt_arr,
        "A": a_arr,
        "SE_db": se_db,
        "R_analytic": r_ex,
        "T_analytic": t_ex,
        "SE_analytic_db": se_ex_db,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}


# ===========================================================================
# Chapter 03 · 03-06_time_varying_media: temporal_interface_1d
# ===========================================================================
class _TemporalInterfaceSimulation(Simulation):
    """`Simulation` subclass for a 1D periodic temporal permittivity interface (Tutorial 3.6)."""

    def __init__(
        self,
        *,
        eps1: float,
        eps2: float,
        nz: int,
        lz: float,
        mode_m: int,
        cfln: float,
        n_switch: int,
        n_post: int,
        use_gpu: bool,
    ) -> None:
        dz = float(lz) / int(nz)
        x_nodes = np.array([-2.0 * dz, 2.0 * dz], dtype=float)
        y_nodes = np.array([-2.0 * dz, 2.0 * dz], dtype=float)
        z_nodes = np.linspace(0.0, float(lz), int(nz) + 1)
        self._custom_axes = [x_nodes, y_nodes, z_nodes]

        k_z = 2.0 * math.pi * int(mode_m) / float(lz)
        f1 = (c_light * k_z) / (2.0 * math.pi * math.sqrt(float(eps1)))
        f2 = (c_light * k_z) / (2.0 * math.pi * math.sqrt(float(eps2)))
        f_lo = 0.5 * min(f1, f2)
        f_hi = 1.5 * max(f1, f2)
        nt_total = int(n_switch) + int(n_post)

        slab = Box(
            (0.0, 0.0, 0.5 * float(lz)), (4.0 * dz, 4.0 * dz, float(lz)), float(eps2)
        )
        super().__init__(
            f_lo,
            f_hi,
            structures=[slab],
            boundaries=(
                ["periodic", "periodic", "periodic"],
                ["periodic", "periodic", "periodic"],
            ),
            domain=(-2.0 * dz, 2.0 * dz, -2.0 * dz, 2.0 * dz, 0.0, float(lz)),
            cells_per_wavelength=float(nz) / float(mode_m),
            n_pml=10,
            n_freqs=min(nt_total, 2001),
            cfln=float(cfln),
            use_gpu=bool(use_gpu),
        )
        self.eps1 = float(eps1)
        self.eps2 = float(eps2)
        self.nz = int(nz)
        self.lz = float(lz)
        self.dz = float(dz)
        self.mode_m = int(mode_m)
        self.n_switch = int(n_switch)
        self.n_post = int(n_post)
        self.k_z = float(k_z)

        inv_sq = 1.0 / ((4.0 * dz) ** 2) + 1.0 / ((4.0 * dz) ** 2) + 1.0 / (dz**2)
        dt_est = float(cfln / (c_light * math.sqrt(inv_sq)))
        self._natural_max_time = float(nt_total * dt_est)
        self.max_steps_default = math.ceil(1.25 * nt_total)
        self.estimate_kwargs: dict[str, Any] = {"cpml": False}

        ref = temporal_fresnel_coefficients(float(eps1), float(eps2))
        self.design = {
            "eps1": float(eps1),
            "eps2": float(eps2),
            "nz": int(nz),
            "lz": float(lz),
            "mode_m": int(mode_m),
            "k_z_rad_m": float(k_z),
            "f1_hz": float(f1),
            "f2_hz": float(f2),
            "tau_E_analytic": float(ref["tau_E"]),
            "rho_E_analytic": float(ref["rho_E"]),
            "tau_D_analytic": float(ref["tau_D"]),
            "rho_D_analytic": float(ref["rho_D"]),
            "omega_ratio_analytic": float(ref["omega_ratio"]),
            "energy_ratio_analytic": float(ref["energy_ratio"]),
        }
        self._tv_results: dict[str, Any] = {}

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def build(self) -> SolverFIT3D:
        dz = self.dz
        self.grid = GridFIT3D(
            -2.0 * dz,
            2.0 * dz,
            -2.0 * dz,
            2.0 * dz,
            0.0,
            self.lz,
            2,
            2,
            int(self.nz) + 1,
            verbose=0,
        )
        self.solver = SolverFIT3D(
            self.grid,
            bc_low=["periodic", "periodic", "periodic"],
            bc_high=["periodic", "periodic", "periodic"],
            bg=[self.eps1, 1.0],
            cfln=self.cfln,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        return self.solver

    def run(
        self,
        energy_decay: float | None = 1e-4,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _TemporalInterfaceSimulation:
        del energy_decay, reference
        self.build()
        solver = self.solver
        dz = float(solver.grid.dz[0])
        nz = int(solver.Nz) - 1
        dt = float(solver.dt)
        k_z = self.k_z
        z_e = np.arange(nz) * dz
        z_h = (np.arange(nz) + 0.5) * dz

        v1 = c_light / math.sqrt(self.eps1)
        sin_arg1 = np.clip(v1 * dt / dz * math.sin(0.5 * k_z * dz), -0.999999, 0.999999)
        omega1_disc = 2.0 / dt * math.asin(float(sin_arg1))
        z_imp1 = ETA_0 / math.sqrt(self.eps1)

        solver.E[0, 0, :nz, "x"] = np.cos(k_z * z_e)
        solver.E[0, 0, nz, "x"] = solver.E[0, 0, 0, "x"]
        solver.H[0, 0, :nz, "y"] = (1.0 / z_imp1) * np.cos(
            k_z * z_h + 0.5 * omega1_disc * dt
        )
        solver.H[0, 0, nz, "y"] = 0.0

        t_switch = (self.n_switch + 0.5) * dt
        mat = TimeVaryingMaterial(
            eps_r=StepProfile(self.eps1, self.eps2, t_switch=t_switch)
        )
        solver.add_time_varying_material(mat)
        basis = np.exp(-1j * k_z * z_e)

        nt_natural = self.n_switch + self.n_post
        if max_time is not None:
            self.Nt_max = int(np.ceil(float(max_time) / dt))
        else:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        nt = min(nt_natural, self.Nt_max)

        t_pre, ak_e_pre, ak_d_pre, w_pre = [], [], [], []
        t_post, ak_e_post, ak_d_post, w_post = [], [], [], []
        t_trace, e_probe, d_probe, b_probe = [], [], [], []
        k_probe = nz // 8
        d_before_vec = None
        d_after_vec = None
        hy_half = None

        for n in range(nt):
            if n == self.n_switch:
                d_before_vec = solver.get_D()[0, 0, :nz, "x"].copy()
            solver.one_step()
            t_now = solver._tv_step * dt
            ex = solver.E[0, 0, :nz, "x"].copy()
            dx_val = solver.get_D()[0, 0, :nz, "x"].copy()
            by_val = solver.get_B()[0, 0, :nz, "y"].copy()
            ak_e = (2.0 / nz) * np.sum(ex * basis)
            ak_d = (2.0 / nz) * np.sum(dx_val * basis)

            t_trace.append(float(t_now))
            e_probe.append(float(ex[k_probe]))
            d_probe.append(float(dx_val[k_probe] / eps_0))
            b_probe.append(float(by_val[k_probe] * c_light))

            if n < self.n_switch:
                t_pre.append(float(t_now))
                ak_e_pre.append(complex(ak_e))
                ak_d_pre.append(complex(ak_d))
                w_pre.append(float(solver.field_energy()))
            else:
                if n == self.n_switch:
                    d_after_vec = dx_val.copy()
                    hy_half = solver.H[0, 0, :nz, "y"].copy()
                t_post.append(float(t_now))
                ak_e_post.append(complex(ak_e))
                ak_d_post.append(complex(ak_d))
                w_post.append(float(solver.field_energy()))

        solver.Nt = nt
        self.stopped_by = "step_budget" if self.Nt_max < nt_natural else "fixed_steps"

        def _extract_omega(ak_arr: np.ndarray, dt_step: float) -> float:
            # For any superposition a_k(t) = c_+ exp(-j*omega*t) + c_- exp(+j*omega*t)
            # on a uniform grid, a_k(t_{n+1}) + a_k(t_{n-1}) = 2 cos(omega * dt) a_k(t_n).
            if ak_arr.size >= 3:
                mid_slice = ak_arr[1:-1]
                denom = float(np.real(np.vdot(mid_slice, mid_slice)))
                if denom > 0.0:
                    c_val = 0.5 * float(
                        np.real(np.vdot(mid_slice, ak_arr[2:] + ak_arr[:-2])) / denom
                    )
                    return float(math.acos(float(np.clip(c_val, -1.0, 1.0))) / dt_step)
            if ak_arr.size >= 2:
                dphi = float(np.mean(-np.diff(np.unwrap(np.angle(ak_arr)))))
                return float(abs(dphi) / dt_step)
            return float("nan")

        ak_e_pre_arr = np.asarray(ak_e_pre, dtype=complex)
        ak_d_pre_arr = np.asarray(ak_d_pre, dtype=complex)
        ak_e_post_arr = np.asarray(ak_e_post, dtype=complex)
        ak_d_post_arr = np.asarray(ak_d_post, dtype=complex)

        omega1_sim = _extract_omega(ak_e_pre_arr, dt)
        omega2_sim = _extract_omega(ak_e_post_arr, dt)
        omega_ratio_sim = float(omega2_sim / omega1_sim)

        if len(t_post) >= 2 and math.isfinite(omega1_sim) and math.isfinite(omega2_sim):
            t_post_arr = np.asarray(t_post, dtype=float)
            tau = t_post_arr - t_switch
            design_mat = np.column_stack(
                [
                    np.exp(-1j * (omega1_sim * t_switch + omega2_sim * tau)),
                    np.exp(-1j * (omega1_sim * t_switch - omega2_sim * tau)),
                ]
            )
            e0_amp = float(np.mean(np.abs(ak_e_pre_arr))) if ak_e_pre_arr.size else 1.0
            d0_amp = (
                float(np.mean(np.abs(ak_d_pre_arr)))
                if ak_d_pre_arr.size
                else float(eps_0 * self.eps1)
            )
            coeffs_e, _, _, _ = np.linalg.lstsq(
                design_mat, ak_e_post_arr / e0_amp, rcond=None
            )
            coeffs_d, _, _, _ = np.linalg.lstsq(
                design_mat, ak_d_post_arr / d0_amp, rcond=None
            )
            tau_E_sim = float(np.real(coeffs_e[0]))
            rho_E_sim = float(np.real(coeffs_e[1]))
            tau_D_sim = float(np.real(coeffs_d[0]))
            rho_D_sim = float(np.real(coeffs_d[1]))
        else:
            tau_E_sim = float("nan")
            rho_E_sim = float("nan")
            tau_D_sim = float("nan")
            rho_D_sim = float("nan")

        w1 = float(np.mean(w_pre)) if w_pre else 1.0
        w2 = float(np.mean(w_post)) if w_post else w1
        energy_ratio_sim = float(w2 / w1)
        action_ratio_sim = float(
            (tau_D_sim**2 - rho_D_sim**2) * (self.eps1 / self.eps2) / omega_ratio_sim
        )

        self.d_before_vec = d_before_vec
        self.d_after_vec = d_after_vec
        self.hy_half = hy_half
        self.dt_s = float(dt)
        if d_before_vec is not None and d_after_vec is not None and hy_half is not None:
            # Discrete Ampere curl jump across the switch step [t^n_switch, t^(n_switch+1)]:
            # D^(n+1) - D^n = -dt * dH_y^(n+1/2)/dz
            curl_h = (hy_half - np.roll(hy_half, 1)) / dz
            d_switch_rel_err = float(
                np.max(np.abs((d_after_vec - d_before_vec) - (-dt * curl_h)))
                / np.max(np.abs(d_before_vec))
            )
        else:
            d_switch_rel_err = float("nan")

        self._tv_results = {
            "tau_E": tau_E_sim,
            "rho_E": rho_E_sim,
            "tau_D": tau_D_sim,
            "rho_D": rho_D_sim,
            "omega_ratio": omega_ratio_sim,
            "energy_ratio": energy_ratio_sim,
            "action_ratio": action_ratio_sim,
            "d_continuity_rel_err": d_switch_rel_err,
            "t_s": np.asarray(t_trace, dtype=float),
            "e_probe": np.asarray(e_probe, dtype=float),
            "d_probe": np.asarray(d_probe, dtype=float),
            "b_probe": np.asarray(b_probe, dtype=float),
        }
        return self


def temporal_interface_1d(
    eps1: float = 2.25,
    eps2: float = 6.25,
    nz: int = 160,
    lz: float = 4.0,
    mode_m: int = 4,
    cfln: float = 0.20,
    n_switch: int = 40,
    n_post: int = 200,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    1D temporal permittivity interface $\\varepsilon_1 \\to \\varepsilon_2$ (Tutorial 3.6).

    Seeds a forward-travelling 1D Yee harmonic mode $k_z = 2\\pi m / L_z$ in a
    periodic medium of relative permittivity `eps1`, applies an abrupt temporal
    step to `eps2` via `TimeVaryingMaterial` + `StepProfile`, and extracts the
    time-refracted forward amplitude $\\tau_E$, time-reflected backward amplitude
    $\\rho_E$, frequency shift $\\omega_2/\\omega_1$, energy ratio $W_2/W_1$,
    wave-action conservation, and $\\mathbf{D}$-continuity residual.

    Parameters
    ----------
    eps1 : float, optional
        Initial relative permittivity before the temporal switch [-]. Default 2.25.
    eps2 : float, optional
        Final relative permittivity after the temporal switch [-]. Default 6.25.
    nz : int, optional
        Number of grid cells along the 1D periodic z domain [cells]. Default 160.
    lz : float, optional
        Periodic domain length along z [m]. Default 4.0.
    mode_m : int, optional
        Spatial harmonic mode index m [-]. Default 4.
    cfln : float, optional
        Courant-Friedrichs-Lewy stability factor [-]. Default 0.20.
    n_switch : int, optional
        Time step index of the permittivity switch [steps]. Default 40.
    n_post : int, optional
        Number of time steps evolved after the switch [steps]. Default 200.
    **simulation_kwargs
        Optional simulation overrides (`use_gpu`).

    Returns
    -------
    Simulation
        Configured 1D temporal-interface simulation. Run with `sim.run()` and
        analyze with `temporal_interface_results(sim)`.
    """
    if float(eps1) < 1.0 or float(eps2) < 1.0:
        raise ValueError("eps1 and eps2 must be >= 1.0.")
    if int(nz) < 8:
        raise ValueError(f"nz must be >= 8, got {nz}.")
    if float(lz) <= 0.0:
        raise ValueError(f"lz must be > 0, got {lz}.")
    if int(mode_m) < 1 or int(mode_m) >= int(nz) // 2:
        raise ValueError(f"mode_m must lie in [1, nz//2 - 1], got {mode_m}.")
    if not (0.0 < float(cfln) <= 1.0):
        raise ValueError(f"cfln must lie in (0, 1], got {cfln}.")
    if int(n_switch) < 4 or int(n_post) < 10:
        raise ValueError("Require n_switch >= 4 and n_post >= 10.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw_val = float(simulation_kwargs["cells_per_wavelength"])
        nz = max(2 * int(mode_m) + 2, round(cpw_val * int(mode_m)))

    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _TemporalInterfaceSimulation(
        eps1=float(eps1),
        eps2=float(eps2),
        nz=int(nz),
        lz=float(lz),
        mode_m=int(mode_m),
        cfln=float(cfln),
        n_switch=int(n_switch),
        n_post=int(n_post),
        use_gpu=use_gpu,
    )


def temporal_interface_results(sim: _TemporalInterfaceSimulation) -> dict[str, Any]:
    """
    Extract temporal Fresnel coefficients, frequency shift, and D-continuity metrics.

    Parameters
    ----------
    sim : Simulation
        Completed `temporal_interface_1d` simulation.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    res = sim._tv_results
    ref = temporal_fresnel_coefficients(sim.eps1, sim.eps2)
    t_s = np.asarray(res["t_s"], dtype=float)
    e_probe = np.asarray(res["e_probe"], dtype=float)
    d_probe = np.asarray(res["d_probe"], dtype=float)
    b_probe = np.asarray(res["b_probe"], dtype=float)

    d_before = getattr(sim, "d_before_vec", None)
    d_after = getattr(sim, "d_after_vec", None)
    hy_half = getattr(sim, "hy_half", None)
    if d_before is not None and d_after is not None and hy_half is not None:
        dt_val = float(getattr(sim, "dt_s", sim.solver.dt))
        curl_h = (hy_half - np.roll(hy_half, 1)) / float(sim.dz)
        d_cont_err = float(
            np.max(np.abs((d_after - d_before) - (-dt_val * curl_h)))
            / np.max(np.abs(d_before))
        )
    else:
        d_cont_err = float(res["d_continuity_rel_err"])

    metrics = {
        "tau_E": float(res["tau_E"]),
        "rho_E": float(res["rho_E"]),
        "tau_D": float(res["tau_D"]),
        "rho_D": float(res["rho_D"]),
        "omega_ratio": float(res["omega_ratio"]),
        "energy_ratio": float(res["energy_ratio"]),
        "action_ratio": float(res["action_ratio"]),
        "d_continuity_rel_err": d_cont_err,
        "tau_E_analytic": float(ref["tau_E"]),
        "rho_E_analytic": float(ref["rho_E"]),
        "omega_ratio_analytic": float(ref["omega_ratio"]),
    }
    spectra = {
        "t_s": [float(v) for v in t_s],
        "e_probe": [float(v) for v in e_probe],
        "d_probe": [float(v) for v in d_probe],
        "b_probe": [float(v) for v in b_probe],
    }
    npz = {
        "t_s": t_s,
        "e_probe": e_probe,
        "d_probe": d_probe,
        "b_probe": b_probe,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}


# ===========================================================================
# Chapter 04 · 04-04_mie_cylinder: mie_cylinder_2d
# ===========================================================================
def pec_cylinder_efficiencies(
    x: np.ndarray | float, polarization: str = "TM"
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[float, float, float]:
    """
    Exact 2D Mie extinction, scattering, and absorption efficiencies of a PEC cylinder.

    Uses the exact Bohren & Huffman (1983), Ch. 8 PEC boundary-condition Bessel/Hankel
    ratios $b_n(x) = J_n(x)/H_n^{(1)}(x)$ for TM ($\\mathbf{E} \\parallel \\hat{z}$) and
    $a_n(x) = J_n'(x)/H_n^{(1)\\prime}(x)$ for TE ($\\mathbf{H} \\parallel \\hat{z}$).

    Parameters
    ----------
    x : float or array_like
        Size parameter(s) $x = k a > 0$ [-].
    polarization : {'TM', 'TE'}, optional
        Incident wave polarization ('TM' or 'TE') [-]. Default 'TM'.

    Returns
    -------
    q_ext, q_sca, q_abs : float or ndarray
        Extinction, scattering, and absorption efficiencies $Q = C / (2a)$ [-].
    """
    pol = polarization.strip().upper()
    if pol not in ("TM", "TE"):
        raise ValueError(f"polarization must be 'TM' or 'TE', got {polarization!r}.")
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if np.any(xs <= 0.0):
        raise ValueError("size parameter x must be > 0.")
    q_ext = np.empty(xs.size, dtype=float)
    q_sca = np.empty(xs.size, dtype=float)
    for i, xi in enumerate(xs.ravel()):
        n_max = int(np.floor(xi + 4.0 * xi ** (1.0 / 3.0) + 2.0))
        n = np.arange(n_max + 1)
        if pol == "TM":
            num = jv(n, xi)
            den = num + 1j * yv(n, xi)
        else:
            num = jvp(n, xi)
            den = num + 1j * yvp(n, xi)
        c = num / den
        w = np.full(c.size, 2.0)
        w[0] = 1.0
        q_sca[i] = float(2.0 / xi * np.sum(w * (np.abs(c) ** 2)))
        q_ext[i] = float(2.0 / xi * np.sum(w * np.real(c)))
    q_abs = q_ext - q_sca
    if np.ndim(x) == 0:
        return float(q_ext[0]), float(q_sca[0]), float(q_abs[0])
    return (
        q_ext.reshape(xs.shape),
        q_sca.reshape(xs.shape),
        q_abs.reshape(xs.shape),
    )


def _pec_cylinder_rayleigh_efficiencies(
    x: np.ndarray | float, polarization: str = "TM"
) -> np.ndarray | float:
    """Long-wavelength (n = 0, 1) Rayleigh scattering efficiency of a 2D PEC cylinder."""
    pol = polarization.strip().upper()
    xs = np.atleast_1d(np.asarray(x, dtype=float))
    if pol == "TM":
        c0 = jv(0, xs) / (jv(0, xs) + 1j * yv(0, xs))
        c1 = jv(1, xs) / (jv(1, xs) + 1j * yv(1, xs))
        out = (2.0 / xs) * (np.abs(c0) ** 2 + 2.0 * (np.abs(c1) ** 2))
    else:
        # Exact m -> inf limit of Bohren & Huffman TE Rayleigh formula
        out = (3.0 * (np.pi**2) / 8.0) * (xs**3)
    return float(out[0]) if np.ndim(x) == 0 else out


class _MieCylinder2DSimulation(Simulation):
    """`Simulation` subclass for 2D TF/SF Mie scattering by a cylinder (Tutorial 4.4)."""

    def __init__(
        self,
        *,
        radius: float,
        n_cyl: float | str,
        x_min: float,
        x_max: float,
        polarization: str,
        resolution_per_um: float,
        conformal: str,
        n_freqs: int,
        use_gpu: bool,
    ) -> None:
        pol = polarization.strip().upper()
        if pol not in ("TM", "TE"):
            raise ValueError(
                f"polarization must be 'TM' or 'TE', got {polarization!r}."
            )
        conf = conformal.strip().lower()
        if conf not in ("staircase", "all", "tensor", "pec"):
            raise ValueError(
                f"conformal must be 'staircase', 'all', 'tensor' or 'pec', got {conformal!r}."
            )
        is_pec = isinstance(n_cyl, str) and n_cyl.strip().lower() == "pec"
        if not is_pec:
            n_val = float(n_cyl)
            if n_val < 1.0:
                raise ValueError(f"n_cyl must be >= 1.0 or 'pec', got {n_cyl!r}.")
        else:
            n_val = 1.0

        dx = 1.0e-6 / float(resolution_per_um)
        if float(radius) / dx < 4.0 - 1e-9:
            raise ValueError(
                f"radius ({radius:.3e} m) at resolution_per_um={resolution_per_um} "
                f"(dx={dx:.3e} m) spans fewer than 4 cells across the cylinder radius."
            )
        n_pml = 8
        nz = 1
        i_a = int(np.ceil(float(radius) / dx - 1e-9))
        i_in = i_a + 2
        i_tf = max(i_in + 2, round(1.20 * float(radius) / dx))
        i_flux = i_tf + max(2, round(0.15 * float(radius) / dx))
        i_pml = i_flux + max(4, round(0.40 * float(radius) / dx))
        n_half = i_pml + n_pml
        h = n_half * dx
        n_xy = 2 * n_half
        lz = 4.0 * dx

        x_nodes = np.linspace(-h, h, n_xy + 1)
        y_nodes = np.linspace(-h, h, n_xy + 1)
        z_nodes = np.array([-0.5 * lz, 0.5 * lz], dtype=float)
        self._custom_axes = [x_nodes, y_nodes, z_nodes]

        f_lo = float(x_min) * c_light / (2.0 * math.pi * float(radius))
        f_hi = float(x_max) * c_light / (2.0 * math.pi * float(radius))
        cyl_shape = Cylinder(
            (0.0, 0.0, 0.0),
            float(radius),
            lz,
            "pec" if is_pec else float(n_val**2),
            axis="z",
        )
        super().__init__(
            f_lo,
            f_hi,
            structures=[cyl_shape],
            boundaries=(["cpml", "cpml", "periodic"], ["cpml", "cpml", "periodic"]),
            domain=(-h, h, -h, h, -0.5 * lz, 0.5 * lz),
            cells_per_wavelength=float(
                2.0 * math.pi * float(radius) / float(x_max) / n_val / dx
            ),
            n_pml=n_pml,
            n_freqs=int(n_freqs),
            cfln=0.5,
            use_gpu=bool(use_gpu),
        )
        self.radius = float(radius)
        self.n_cyl = "pec" if is_pec else float(n_val)
        self.is_pec = bool(is_pec)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.polarization = pol
        self.resolution_per_um = float(resolution_per_um)
        self.conformal_mode = conf
        self.dx = float(dx)
        self.lz = float(lz)
        self.h = float(h)
        self.n_xy = int(n_xy)
        self.nz = int(nz)
        self.tf_half = float(i_tf * dx)
        self.flux_half = float(i_flux * dx)
        self.inner_half = float(i_in * dx)

        f_center = 0.5 * (f_lo + f_hi)
        f_width = 0.30 * (f_hi - f_lo)
        self.pulse = GaussianSource(frequency=f_center, fwidth=f_width)

        inv_sq = 1.0 / (dx**2) + 1.0 / (dx**2) + 1.0 / (lz**2)
        dt_est = float(0.5 / (c_light * math.sqrt(inv_sq)))
        t_window = float(350.0e-15 * (float(radius) / 1.0e-6))
        self._natural_max_time = t_window
        self.max_steps_default = math.ceil(1.25 * (t_window / dt_est))

        eff_conf = False if conf == "staircase" else ("pec" if is_pec else conf)
        n_flux_samples = int(4 * (2 * i_flux) * 2)
        self.estimate_kwargs: dict[str, Any] = {
            "conformal": eff_conf,
            "interface_cells": int(2 * 2 * math.pi * float(radius) / dx * nz),
            "monitors": [
                (int(n_freqs), n_flux_samples, 4),
                (int(n_freqs), n_flux_samples, 4),
            ],
        }

        x_mid = 0.5 * (float(x_min) + float(x_max))
        if is_pec:
            q_ext_mid, q_sca_mid, _ = pec_cylinder_efficiencies(x_mid, pol)
        else:
            q_ext_mid, q_sca_mid, _ = cylinder_efficiencies(float(n_val), x_mid, pol)
        self.design = {
            "radius": float(radius),
            "n_cyl": "pec" if is_pec else float(n_val),
            "x_min": float(x_min),
            "x_max": float(x_max),
            "polarization": pol,
            "resolution_per_um": float(resolution_per_um),
            "conformal": conf,
            "dx_m": float(dx),
            "Q_sca_mie_center": float(q_sca_mid),
            "Q_ext_mie_center": float(q_ext_mid),
            "C_sca_mie_center_m": float(q_sca_mid * 2.0 * float(radius)),
        }

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def build(self) -> SolverFIT3D:
        self._axes = [self._axis(a) for a in range(3)]
        eff_conf = (
            False
            if self.conformal_mode == "staircase"
            else ("pec" if self.is_pec else self.conformal_mode)
        )
        stl_mat: Any = "pec" if self.is_pec else [float(self.n_cyl) ** 2, 1.0]
        with tempfile.TemporaryDirectory() as tmpd:
            stl_file = str(Path(tmpd) / "cylinder.stl")
            cyl_mesh = pv.Cylinder(
                radius=self.radius,
                height=10.0 * self.radius,
                direction=(0, 0, 1),
                resolution=360,
                capping=True,
            ).triangulate()
            cyl_mesh.save(stl_file)
            self.grid = GridFIT3D(
                -self.h,
                self.h,
                -self.h,
                self.h,
                -0.5 * self.lz,
                0.5 * self.lz,
                self.n_xy + 1,
                self.n_xy + 1,
                self.nz + 1,
                stl_solids={"cylinder": stl_file},
                stl_materials={"cylinder": stl_mat},
                conformal=eff_conf,
                verbose=0,
            )
            self.solver = SolverFIT3D(
                self.grid,
                bc_low=["cpml", "cpml", "periodic"],
                bc_high=["cpml", "cpml", "periodic"],
                n_pml=self.n_pml,
                use_stl=True,
                use_gpu=self.use_gpu,
                verbose=0,
            )
        return self.solver

    def run(
        self,
        energy_decay: float | None = 2.5e-4,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _MieCylinder2DSimulation:
        del reference
        if self.solver is None or not self.solver.step_0:
            self.build()
        nt_natural = int(np.ceil(self._natural_max_time / self.solver.dt))
        if max_time is None:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        else:
            self.Nt_max = int(np.ceil(float(max_time) / self.solver.dt))
        nt_run = min(self.Nt_max, nt_natural)

        pol_comp = "z" if self.polarization == "TM" else "y"
        src = TFSFSource(
            self.pulse,
            center=(0.0, 0.0, 0.0),
            size=(2.0 * self.tf_half, 2.0 * self.tf_half, None),
            direction="+x",
            polarization=pol_comp,
            amplitude=1.0,
        )
        # Use 2 * lz along the periodic z axis (with the z-normal caps dropped)
        # so the single periodic z node at z = -lz/2 is not half-weighted as a
        # box boundary by FluxMonitor for TE (E_x, E_y) polarization.
        scat = FluxMonitor(
            self.frequencies,
            size=(2.0 * self.flux_half, 2.0 * self.flux_half, 2.0 * self.lz),
        )
        inner = FluxMonitor(
            self.frequencies,
            size=(2.0 * self.inner_half, 2.0 * self.inner_half, 2.0 * self.lz),
        )
        scat.faces = [f for f in scat.faces if f[0] != 2]
        inner.faces = [f for f in inner.faces if f[0] != 2]

        stop_crit = (float(energy_decay), 50) if energy_decay is not None else None
        self.solver.emsolve(
            nt_run,
            source=[src],
            monitors=[scat, inner],
            stop_when_energy_decayed=stop_crit,
        )
        if stop_crit is not None and int(self.solver.Nt) < nt_run:
            self.stopped_by = "energy_decay"
        elif self.Nt_max < nt_natural:
            self.stopped_by = "step_budget"
        else:
            self.stopped_by = "fixed_steps" if stop_crit is None else "step_budget"
        self.run_sources = [src]
        self.run_monitors = {"scattered": scat, "inner": inner}
        return self


def mie_cylinder_2d(
    radius: float = 1.0e-6,
    n_cyl: float | str = 2.0,
    x_min: float = 1.5,
    x_max: float = 5.0,
    polarization: str = "TM",
    resolution_per_um: float = 20.0,
    conformal: str = "all",
    **simulation_kwargs: Any,
) -> Simulation:
    """
    2D Mie scattering by a dielectric or PEC circular cylinder via TF/SF (Tutorial 4.4).

    Launches a broadband plane-wave pulse through a `TFSFSource` box onto a
    cylinder of radius `radius` and refractive index `n_cyl` (or `'pec'`) and
    measures scattering and extinction cross sections and efficiencies per unit
    length against the exact Bohren & Huffman Bessel/Hankel series
    (`wakis.analytic.cylinder_efficiencies`).

    Parameters
    ----------
    radius : float, optional
        Cylinder radius a [m]. Default 1.0e-6.
    n_cyl : float or str, optional
        Cylinder refractive index (>= 1.0) or 'pec' [-]. Default 2.0.
    x_min : float, optional
        Minimum size parameter x = k a [-]. Default 1.5.
    x_max : float, optional
        Maximum size parameter x = k a [-]. Default 5.0.
    polarization : str, optional
        Incident wave polarization ('TM' for E || axis or 'TE' for E perp axis) [-]. Default 'TM'.
    resolution_per_um : float, optional
        Grid resolution in cells per micrometre [cells/um]. Default 20.0.
    conformal : str, optional
        Subcell material model ('staircase', 'all', 'tensor', or 'pec') [-]. Default 'all'.
    **simulation_kwargs
        Optional `Simulation` overrides (`n_freqs`, `cells_per_wavelength`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D Mie cylinder simulation. Run with `sim.run()` and analyze
        with `mie_cylinder_results(sim)`.
    """
    if float(radius) <= 0.0:
        raise ValueError(f"radius must be > 0, got {radius}.")
    if not (0.0 < float(x_min) < float(x_max)):
        raise ValueError("Require 0 < x_min < x_max.")
    if float(resolution_per_um) < 5.0:
        raise ValueError(f"resolution_per_um must be >= 5.0, got {resolution_per_um}.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw_val = float(simulation_kwargs["cells_per_wavelength"])
        n_eff = (
            1.0
            if (isinstance(n_cyl, str) and n_cyl.strip().lower() == "pec")
            else float(n_cyl)
        )
        lam_min_um = (2.0 * math.pi * (float(radius) / 1.0e-6) / float(x_max)) / n_eff
        resolution_per_um = max(5.0, cpw_val / lam_min_um)

    n_freqs = int(simulation_kwargs.get("n_freqs", 36))
    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _MieCylinder2DSimulation(
        radius=float(radius),
        n_cyl=n_cyl,
        x_min=float(x_min),
        x_max=float(x_max),
        polarization=polarization,
        resolution_per_um=float(resolution_per_um),
        conformal=conformal,
        n_freqs=n_freqs,
        use_gpu=use_gpu,
    )


def mie_cylinder_results(sim: _MieCylinder2DSimulation) -> dict[str, Any]:
    """
    Extract scattering/extinction cross sections and efficiencies vs exact 2D Mie series.

    Parameters
    ----------
    sim : Simulation
        Completed `mie_cylinder_2d` simulation.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    f_hz = np.asarray(sim.frequencies, dtype=float)
    x_sim = 2.0 * np.pi * sim.radius * f_hz / c_light
    src = sim.run_sources[0]
    scat = sim.monitor("scattered")
    inner = sim.monitor("inner")

    phi_inc = src.incident_flux_density(f_hz)
    width = 2.0 * sim.radius
    c_sca = scat.get_flux() / (sim.lz * phi_inc)
    c_abs = -inner.get_flux() / (sim.lz * phi_inc)
    c_ext = c_sca + c_abs
    q_sca = c_sca / width
    q_abs = c_abs / width
    q_ext = c_ext / width

    if sim.is_pec:
        q_ext_ref, q_sca_ref, _ = pec_cylinder_efficiencies(x_sim, sim.polarization)
        q_rayleigh = _pec_cylinder_rayleigh_efficiencies(x_sim, sim.polarization)
    else:
        m_ref = float(sim.n_cyl)
        q_ext_ref, q_sca_ref, _ = cylinder_efficiencies(m_ref, x_sim, sim.polarization)
        q_rayleigh = cylinder_rayleigh_efficiencies(m_ref, x_sim, sim.polarization)

    rel_rms_sca = float(
        np.sqrt(np.mean((q_sca - q_sca_ref) ** 2) / np.mean(q_sca_ref**2))
    )
    rel_rms_ext = float(
        np.sqrt(np.mean((q_ext - q_ext_ref) ** 2) / np.mean(q_ext_ref**2))
    )
    metrics = {
        "mean_Q_sca": float(np.mean(q_sca)),
        "max_Q_sca": float(np.max(q_sca)),
        "mean_Q_ext": float(np.mean(q_ext)),
        "max_C_sca_m": float(np.max(c_sca)),
        "max_abs_Q_abs": float(np.max(np.abs(q_abs))),
        "rel_rms_error_Q_sca": rel_rms_sca,
        "rel_rms_error_Q_ext": rel_rms_ext,
    }
    spectra = {
        "f_hz": [float(v) for v in f_hz],
        "x_size": [float(v) for v in x_sim],
        "Q_sca": [float(v) for v in q_sca],
        "Q_ext": [float(v) for v in q_ext],
        "Q_abs": [float(v) for v in q_abs],
        "Q_sca_mie": [float(v) for v in q_sca_ref],
        "Q_ext_mie": [float(v) for v in q_ext_ref],
        "Q_sca_rayleigh": [float(v) for v in q_rayleigh],
        "C_sca_m": [float(v) for v in c_sca],
        "C_ext_m": [float(v) for v in c_ext],
    }
    npz = {
        "f_hz": f_hz,
        "x_size": x_sim,
        "Q_sca": q_sca,
        "Q_ext": q_ext,
        "Q_abs": q_abs,
        "Q_sca_mie": q_sca_ref,
        "Q_ext_mie": q_ext_ref,
        "C_sca_m": c_sca,
        "C_ext_m": c_ext,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}


# ===========================================================================
# Chapter 04 · 04-01_single_slit: single_slit_diffraction_2d
# ===========================================================================
def fraunhofer_single_slit_pattern(
    theta_rad: np.ndarray | float,
    slit_width: float,
    wavelength: float = 0.6e-6,
) -> np.ndarray:
    """
    Normalized Fraunhofer far-field intensity pattern $\\mathrm{sinc}^2(\\pi (a/\\lambda)\\sin\\theta)$.

    Parameters
    ----------
    theta_rad : float or array_like
        Diffraction angle measured from the forward (+y) normal [rad].
    slit_width : float
        Slit opening width a [m].
    wavelength : float, optional
        Free-space wavelength lambda [m]. Default 0.6e-6.

    Returns
    -------
    ndarray
        Normalized angular intensity I(theta) / I(0) [-].
    """
    th = np.asarray(theta_rad, dtype=float)
    beta = (float(slit_width) / float(wavelength)) * np.sin(th)
    return np.sinc(beta) ** 2


def rayleigh_sommerfeld_single_slit_pattern(
    theta_rad: np.ndarray | float,
    slit_width: float,
    wavelength: float = 0.6e-6,
    polarization: str = "Ez",
) -> np.ndarray:
    """
    Normalized 2D Rayleigh-Sommerfeld far-field angular intensity pattern.

    For `polarization='Ez'` (Dirichlet screen, RS-I), includes the $\\cos^2\\theta$
    obliquity factor; for `polarization='Hz'` (Neumann screen, RS-II), has unit
    obliquity factor.

    Parameters
    ----------
    theta_rad : float or array_like
        Diffraction angle measured from the forward (+y) normal [rad].
    slit_width : float
        Slit opening width a [m].
    wavelength : float, optional
        Free-space wavelength lambda [m]. Default 0.6e-6.
    polarization : {'Ez', 'Hz'}, optional
        Wave polarization ('Ez' or 'Hz') [-]. Default 'Ez'.

    Returns
    -------
    ndarray
        Normalized angular intensity I(theta) / I(0) [-].
    """
    th = np.asarray(theta_rad, dtype=float)
    base = fraunhofer_single_slit_pattern(th, slit_width, wavelength)
    if polarization.strip() == "Ez":
        return (np.cos(th) ** 2) * base
    if polarization.strip() == "Hz":
        return base
    raise ValueError(f"polarization must be 'Ez' or 'Hz', got {polarization!r}.")


class _SingleSlit2DSimulation(Simulation):
    """`Simulation` subclass for 2D single-slit diffraction in a PEC screen (Tutorial 4.1)."""

    def __init__(
        self,
        *,
        slit_width: float,
        wavelength: float,
        screen_thickness: float,
        polarization: str,
        cpw: int,
        n_cycles: float,
        n_freqs: int,
        use_gpu: bool,
    ) -> None:
        pol = polarization.strip()
        if pol not in ("Ez", "Hz"):
            raise ValueError(
                f"polarization must be 'Ez' or 'Hz', got {polarization!r}."
            )

        f0 = c_light / float(wavelength)
        half_t = 0.5 * float(screen_thickness)
        x_half_span = max(4.8 * float(wavelength), 2.2 * float(slit_width))
        y_upstream = max(1.2 * float(wavelength), half_t + 0.8 * float(wavelength))
        y_downstream = max(2.0 * float(wavelength), half_t + 1.2 * float(wavelength))
        n_pml = 10

        min_slit_cells = max(4, round(2.0 * int(cpw)))
        min_screen_cells = max(2, round(0.15 * int(cpw)))
        dx_base = float(wavelength) / float(cpw)
        dx_slit = min(dx_base, float(slit_width) / float(max(min_slit_cells, 4)))
        if screen_thickness > 0.0:
            dy_screen = min(
                dx_base, float(screen_thickness) / float(max(min_screen_cells, 4))
            )
        else:
            dy_screen = dx_base

        x_core = meshing.graded_axis(
            [
                -x_half_span,
                -0.5 * float(slit_width),
                0.5 * float(slit_width),
                x_half_span,
            ],
            [dx_base, dx_slit, dx_base],
            min_cells=[4, max(min_slit_cells, 4), 4],
        )
        x_core = 0.5 * (x_core - x_core[::-1])

        if screen_thickness > 0.0:
            y_core = meshing.graded_axis(
                [-y_upstream, -half_t, half_t, y_downstream],
                [dx_base, dy_screen, dx_base],
                min_cells=[4, max(min_screen_cells, 4), 4],
            )
        else:
            y_core = meshing.graded_axis(
                [-y_upstream, 0.0, y_downstream],
                [dx_base, dx_base],
                min_cells=[4, 4],
            )

        dx_left = float(x_core[1] - x_core[0])
        dx_right = float(x_core[-1] - x_core[-2])
        x_nodes = np.concatenate(
            [
                x_core[0] - np.arange(n_pml, 0, -1) * dx_left,
                x_core,
                x_core[-1] + np.arange(1, n_pml + 1) * dx_right,
            ]
        )

        dy_bot = float(y_core[1] - y_core[0])
        dy_top = float(y_core[-1] - y_core[-2])
        y_nodes = np.concatenate(
            [
                y_core[0] - np.arange(n_pml, 0, -1) * dy_bot,
                y_core,
                y_core[-1] + np.arange(1, n_pml + 1) * dy_top,
            ]
        )

        dx_min = float(min(np.min(np.diff(x_nodes)), np.min(np.diff(y_nodes))))
        lz = 10.0 * dx_min
        z_nodes = np.array([-0.5 * lz, 0.5 * lz], dtype=float)
        self._custom_axes = [x_nodes, y_nodes, z_nodes]

        left_edge = float(x_nodes[0] - 2.0 * float(wavelength))
        right_edge = float(x_nodes[-1] + 2.0 * float(wavelength))
        w_left = (-0.5 * float(slit_width)) - left_edge
        xc_left = 0.5 * (left_edge - 0.5 * float(slit_width))
        w_right = right_edge - (0.5 * float(slit_width))
        xc_right = 0.5 * (0.5 * float(slit_width) + right_edge)

        if screen_thickness == 0.0:
            structs: list[Any] = [
                Sheet((xc_left, 0.0, 0.0), (w_left, 0.0, 2.0 * lz)),
                Sheet((xc_right, 0.0, 0.0), (w_right, 0.0, 2.0 * lz)),
            ]
        else:
            structs = [
                Box(
                    (xc_left, 0.0, 0.0),
                    (w_left, float(screen_thickness), 2.0 * lz),
                    "pec",
                ),
                Box(
                    (xc_right, 0.0, 0.0),
                    (w_right, float(screen_thickness), 2.0 * lz),
                    "pec",
                ),
            ]

        super().__init__(
            0.75 * f0,
            1.25 * f0,
            structures=structs,
            boundaries=(["cpml", "cpml", "periodic"], ["cpml", "cpml", "periodic"]),
            domain=(
                float(x_nodes[0]),
                float(x_nodes[-1]),
                float(y_nodes[0]),
                float(y_nodes[-1]),
                -0.5 * lz,
                0.5 * lz,
            ),
            cells_per_wavelength=float(cpw),
            n_pml=n_pml,
            n_freqs=int(n_freqs),
            cfln=0.65,
            use_gpu=bool(use_gpu),
        )
        self.slit_width = float(slit_width)
        self.wavelength = float(wavelength)
        self.screen_thickness = float(screen_thickness)
        self.polarization = pol
        self.cpw = int(cpw)
        self.n_cycles = float(n_cycles)
        self.f0 = float(f0)
        self.lz = float(lz)
        self.x_core = x_core
        self.y_core = y_core
        self.dx_slit = float(dx_slit)
        self.dy_screen = float(dy_screen)

        self.pulse = GaussianSource(frequency=f0, fwidth=0.5 * f0, cutoff=3.5)
        y_src = float(y_core[0] + 0.35 * float(wavelength))
        src_span_x = float(x_nodes[-1] - x_nodes[0])
        src_comp = "z" if pol == "Ez" else "x"

        self.w_ref = float((x_core[-1] - x_core[0]) - 0.6 * float(wavelength))
        self.y_n2f = float(half_t + 2.5 * dy_screen)
        self.n_angles = 181

        self.add_source(
            CurrentSource(
                src_time=self.pulse,
                component=src_comp,
                center=(0.0, y_src, 0.0),
                size=(src_span_x, 0.0, 2.0 * lz),
                amplitude=1.0,
            )
        )
        f0_arr = np.array([f0], dtype=float)
        self.add_monitor(
            "flux_wide",
            FluxMonitor(
                frequencies=f0_arr,
                center=(0.0, self.y_n2f, 0.0),
                size=(self.w_ref, 0.0, 2.0 * lz),
            ),
        )
        self.add_monitor(
            "n2f",
            Near2FarMonitor(
                frequencies=f0_arr,
                center=(0.0, self.y_n2f, 0.0),
                size=(self.w_ref, 0.0, 2.0 * lz),
            ),
        )

        domain_diag = float(np.hypot(x_core[-1] - x_core[0], y_core[-1] - y_core[0]))
        t_total = float(
            self.pulse.t0 + (float(n_cycles) / f0) + (domain_diag / c_light)
        )
        inv_sq = (
            1.0 / (float(np.min(np.diff(x_nodes))) ** 2)
            + 1.0 / (float(np.min(np.diff(y_nodes))) ** 2)
            + 1.0 / (lz**2)
        )
        dt_est = float(0.65 / (c_light * math.sqrt(inv_sq)))
        self._natural_max_time = t_total
        self.max_steps_default = math.ceil(2.5 * (t_total / dt_est))
        nx_int = len(x_nodes)
        self.estimate_kwargs: dict[str, Any] = {
            "conformal": "pec" if screen_thickness == 0.0 else False,
            "monitors": [(1, nx_int, 2), (1, nx_int, 4)],
        }

        slit_mask = (x_core >= -0.5 * float(slit_width) - 1e-15) & (
            x_core <= 0.5 * float(slit_width) + 1e-15
        )
        cells_across_slit = int(max(np.count_nonzero(slit_mask) - 1, 0))
        if screen_thickness > 0.0:
            scr_mask = (y_core >= -half_t - 1e-15) & (y_core <= half_t + 1e-15)
            cells_across_screen = int(max(np.count_nonzero(scr_mask) - 1, 0))
        else:
            cells_across_screen = 0

        ratio_lam_a = float(wavelength) / float(slit_width)
        first_null_ana = (
            float(math.degrees(math.asin(ratio_lam_a)))
            if ratio_lam_a <= 1.0
            else float("nan")
        )
        self.design = {
            "slit_width": float(slit_width),
            "wavelength": float(wavelength),
            "a_over_lambda": float(slit_width / wavelength),
            "screen_thickness": float(screen_thickness),
            "polarization": pol,
            "cpw": int(cpw),
            "cells_across_slit": cells_across_slit,
            "cells_across_screen": cells_across_screen,
            "first_null_analytic_deg": first_null_ana,
        }

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def run(
        self,
        energy_decay: float | None = 1e-4,
        max_time: float | None = None,
        reference: bool = True,
    ) -> _SingleSlit2DSimulation:
        del energy_decay
        if self.solver is None or not self.solver.step_0:
            self.build()
        nt_natural = int(np.ceil(self._natural_max_time / self.solver.dt))
        if max_time is None:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        else:
            self.Nt_max = int(np.ceil(float(max_time) / self.solver.dt))
        nt_run = min(self.Nt_max, nt_natural)
        self.run_sources, self.run_monitors = self._run(self.solver, None, nt_run)
        if reference:
            ref_solver = self._new_solver(with_structures=False)
            _, self.reference_monitors = self._run(ref_solver, None, nt_run)
        self.stopped_by = "step_budget" if self.Nt_max < nt_natural else "fixed_steps"
        return self


def single_slit_diffraction_2d(
    slit_width: float = 1.2e-6,
    wavelength: float = 0.6e-6,
    screen_thickness: float = 0.09e-6,
    polarization: str = "Ez",
    cpw: int = 20,
    n_cycles: float = 12.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    2D diffraction of a plane wave by a single slit in a PEC screen (Tutorial 4.1).

    Builds a 2D graded Cartesian FIT mesh snapped to the slit edges
    $x = \\pm a/2$ and PEC screen faces $y = \\pm t/2$ (or a conformal zero-thickness
    knife-edge PEC sheet when `screen_thickness == 0`), launches a full-width
    plane wave, and measures aperture transmission efficiency $\\tau(a/\\lambda)$
    and the 2D cylindrical far-field pattern $I(\\theta)/I(0)$ via `Near2FarMonitor`.

    Parameters
    ----------
    slit_width : float, optional
        Slit opening width a [m]. Default 1.2e-6.
    wavelength : float, optional
        Free-space wavelength lambda [m]. Default 0.6e-6.
    screen_thickness : float, optional
        PEC screen thickness t along y (0.0 for conformal PEC sheet) [m]. Default 0.09e-6.
    polarization : str, optional
        Wave polarization ('Ez' for E || slit edges or 'Hz' for H || slit edges) [-]. Default 'Ez'.
    cpw : int, optional
        Background cells per wavelength [cells]. Default 20.
    n_cycles : float, optional
        Simulated optical cycles after source injection [-]. Default 12.0.
    **simulation_kwargs
        Optional `Simulation` overrides (`n_freqs`, `cells_per_wavelength`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D single-slit simulation. Run with `sim.run(reference=True)`
        and analyze with `single_slit_results(sim)`.
    """
    if float(slit_width) <= 0.0:
        raise ValueError(f"slit_width must be > 0, got {slit_width}.")
    if float(wavelength) <= 0.0:
        raise ValueError(f"wavelength must be > 0, got {wavelength}.")
    if float(screen_thickness) < 0.0:
        raise ValueError(f"screen_thickness must be >= 0, got {screen_thickness}.")
    if int(cpw) < 6:
        raise ValueError(f"cpw must be >= 6, got {cpw}.")
    if float(n_cycles) < 2.0:
        raise ValueError(f"n_cycles must be >= 2.0, got {n_cycles}.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw = max(6, round(float(simulation_kwargs["cells_per_wavelength"])))

    n_freqs = int(simulation_kwargs.get("n_freqs", 1))
    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _SingleSlit2DSimulation(
        slit_width=float(slit_width),
        wavelength=float(wavelength),
        screen_thickness=float(screen_thickness),
        polarization=polarization,
        cpw=int(cpw),
        n_cycles=float(n_cycles),
        n_freqs=n_freqs,
        use_gpu=use_gpu,
    )


def single_slit_results(sim: _SingleSlit2DSimulation) -> dict[str, Any]:
    """
    Extract transmitted power, 2D far-field pattern, first diffraction null, and RS/Fraunhofer errors.

    Parameters
    ----------
    sim : Simulation
        Completed `single_slit_diffraction_2d` simulation run with `reference=True`.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    n_angles = int(getattr(sim, "n_angles", 181))
    theta_deg = np.linspace(-90.0, 90.0, n_angles)
    theta_rad = np.deg2rad(theta_deg)

    s_f0 = complex(sim.pulse.fourier_transform(sim.f0))
    power_norm = float(2.0 * (abs(s_f0) ** 2))
    lz = float(sim.lz)
    k0 = 2.0 * math.pi / float(sim.wavelength)

    n2f = sim.monitor("n2f")
    theta_sph = np.full_like(theta_rad, 0.5 * np.pi)
    phi_sph = 0.5 * np.pi - theta_rad
    u3d = np.asarray(n2f.radiation_intensity(theta_sph, phi_sph)[0], dtype=float)
    u2d = (2.0 * np.pi / (k0 * (lz**2))) * u3d / power_norm
    u2d_integral = float(np.trapezoid(u2d, theta_rad))

    p_n2f_per_z = float(n2f.get_flux()[0] / (lz * power_norm))
    parseval_ratio = float(u2d_integral / max(abs(p_n2f_per_z), 1e-30))

    ref_wide_per_z = float(
        sim.reference_monitor("flux_wide").get_flux()[0] / (lz * power_norm)
    )
    i_inc = ref_wide_per_z / float(sim.w_ref)
    tau = float(p_n2f_per_z / (float(sim.slit_width) * i_inc))

    idx0 = int(np.argmin(np.abs(theta_deg)))
    i_fit = u2d / max(float(u2d[idx0]), 1e-30)
    i_fraun = fraunhofer_single_slit_pattern(theta_rad, sim.slit_width, sim.wavelength)
    i_rs = rayleigh_sommerfeld_single_slit_pattern(
        theta_rad, sim.slit_width, sim.wavelength, sim.polarization
    )

    ang_mask = np.abs(theta_deg) <= 65.0
    l2_rs = float(
        np.linalg.norm(i_fit[ang_mask] - i_rs[ang_mask])
        / np.linalg.norm(i_rs[ang_mask])
    )
    l2_fraun = float(
        np.linalg.norm(i_fit[ang_mask] - i_fraun[ang_mask])
        / np.linalg.norm(i_fraun[ang_mask])
    )

    ratio_lam_a = float(sim.wavelength) / float(sim.slit_width)
    if ratio_lam_a < 0.95:
        null_ana_deg = float(math.degrees(math.asin(ratio_lam_a)))
        win = (theta_deg >= max(5.0, null_ana_deg - 12.0)) & (
            theta_deg <= min(78.0, null_ana_deg + 14.0)
        )
        if np.any(win):
            th_w = theta_deg[win]
            pat_w = i_fit[win]
            imin = int(np.argmin(pat_w))
            null_sim_deg = float(th_w[imin])
        else:
            null_sim_deg = float("nan")
        null_err_deg = float(abs(null_sim_deg - null_ana_deg))
    else:
        null_ana_deg = float("nan")
        null_sim_deg = float("nan")
        null_err_deg = 0.0

    metrics = {
        "transmission_efficiency": tau,
        "transmitted_power_per_z": p_n2f_per_z,
        "parseval_ratio": parseval_ratio,
        "first_null_deg": null_sim_deg,
        "first_null_analytic_deg": null_ana_deg,
        "first_null_error_deg": null_err_deg,
        "l2_error_rayleigh_sommerfeld": l2_rs,
        "l2_error_fraunhofer": l2_fraun,
    }
    spectra = {
        "theta_deg": [float(v) for v in theta_deg],
        "I_farfield": [float(v) for v in i_fit],
        "I_fraunhofer": [float(v) for v in i_fraun],
        "I_rayleigh_sommerfeld": [float(v) for v in i_rs],
    }
    npz = {
        "theta_deg": theta_deg,
        "I_farfield": i_fit,
        "I_fraunhofer": i_fraun,
        "I_rayleigh_sommerfeld": i_rs,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}


# ===========================================================================
# Chapter 05 · 05-03_dipole_near_mirror: dipole_near_mirror_2d
# ===========================================================================
def pec_mirror_purcell_2d(
    kh: np.ndarray | float, polarization: str = "y"
) -> np.ndarray:
    """
    Exact 2D Purcell factor $F_P(kh) = P'(h)/P'_0$ for a line dipole above a PEC mirror.

    Parameters
    ----------
    kh : float or array_like
        Normalized dipole-to-mirror distance $k h = 2\\pi h / \\lambda$ [-].
    polarization : {'y', 'x', 'z', 'te_par', 'tm_par', 'tm_perp'}, optional
        Dipole orientation relative to the mirror plane $z = 0$ [-]. Default 'y'.

    Returns
    -------
    ndarray
        Normalized radiated power per unit length $P'(h)/P'_0$ [-].
    """
    u = 2.0 * np.asarray(kh, dtype=float)
    pol_key = polarization.strip().lower()
    if pol_key in ("y", "te_par", "te"):
        return 1.0 - j0(u)
    if pol_key in ("x", "tm_par"):
        return 1.0 - j0(u) + jn(2, u)
    if pol_key in ("z", "tm_perp", "perp"):
        return 1.0 + j0(u) + jn(2, u)
    raise ValueError(f"Unknown polarization {polarization!r}.")


def pec_mirror_pattern_2d(
    theta_rad: np.ndarray | float, kh: float, polarization: str = "y"
) -> np.ndarray:
    """
    Exact 2D angular power density $(1/P'_0) dP'(\\theta)/d\\theta$ above a PEC mirror.

    Parameters
    ----------
    theta_rad : float or array_like
        Polar angle from the +z mirror normal in $[-\\pi/2, \\pi/2]$ [rad].
    kh : float
        Normalized dipole height $k h$ [-].
    polarization : {'y', 'x', 'z'}, optional
        Dipole orientation [-]. Default 'y'.

    Returns
    -------
    ndarray
        Normalized angular power density [1/rad].
    """
    th = np.asarray(theta_rad, dtype=float)
    mask = np.abs(th) <= (0.5 * np.pi + 1e-12)
    ct = np.cos(th)
    st = np.sin(th)
    pol_key = polarization.strip().lower()
    if pol_key in ("y", "te_par", "te"):
        val = (2.0 / np.pi) * (np.sin(kh * ct) ** 2)
    elif pol_key in ("x", "tm_par"):
        val = (4.0 / np.pi) * (ct**2) * (np.sin(kh * ct) ** 2)
    elif pol_key in ("z", "tm_perp", "perp"):
        val = (4.0 / np.pi) * (st**2) * (np.cos(kh * ct) ** 2)
    else:
        raise ValueError(f"Unknown polarization {polarization!r}.")
    return np.where(mask, val, 0.0)


def _drude_ag_cps_purcell_2d(
    kh_array: np.ndarray | float,
    wavelength_array: np.ndarray | float,
    polarization: str = "y",
) -> np.ndarray:
    """2D Chance-Prock-Silbey Sommerfeld total Purcell factor above a Drude Ag mirror."""
    kh_vals = np.atleast_1d(np.asarray(kh_array, dtype=float))
    lams = np.broadcast_to(np.asarray(wavelength_array, dtype=float), kh_vals.shape)
    out = np.zeros_like(kh_vals)
    pol_key = polarization.strip().lower()
    wp = 9.01 * EV_TO_RAD_S
    gamma = 0.048 * EV_TO_RAD_S

    for idx, (kh, lam) in enumerate(zip(kh_vals, lams)):
        omega = 2.0 * math.pi * c_light / float(lam)
        eps_m = 3.7 - (wp**2) / (omega * (omega + 1j * gamma))

        def _fresnel(
            u_val: float, _eps: complex = eps_m
        ) -> tuple[complex, complex, complex]:
            kz1 = np.sqrt(1.0 - u_val**2 + 0j)
            kz2 = np.sqrt(_eps - u_val**2 + 0j)
            if np.imag(kz1) < 0:
                kz1 = -kz1
            if np.imag(kz2) < 0:
                kz2 = -kz2
            rs = (kz1 - kz2) / (kz1 + kz2)
            rp = (_eps * kz1 - kz2) / (_eps * kz1 + kz2)
            return rs, rp, kz1

        def _prop(theta: float, _kh: float = float(kh), _fres: Any = _fresnel) -> float:
            u_val = math.sin(theta)
            ct = math.cos(theta)
            rs, rp, kz1 = _fres(u_val)
            phase = np.exp(2j * kz1 * _kh)
            if pol_key in ("y", "te_par", "te"):
                return float((2.0 / math.pi) * np.real(1.0 + rs * phase))
            if pol_key in ("x", "tm_par"):
                return float((4.0 / math.pi) * (ct**2) * np.real(1.0 - rp * phase))
            return float((4.0 / math.pi) * (u_val**2) * np.real(1.0 + rp * phase))

        def _evan(t_val: float, _kh: float = float(kh), _fres: Any = _fresnel) -> float:
            u_val = math.cosh(t_val)
            kappa = math.sinh(t_val)
            rs, rp, _ = _fres(u_val)
            decay = math.exp(-2.0 * kappa * _kh)
            if pol_key in ("y", "te_par", "te"):
                return float((2.0 / math.pi) * np.imag(rs) * decay)
            if pol_key in ("x", "tm_par"):
                return float((4.0 / math.pi) * (kappa**2) * np.imag(rp) * decay)
            return float((4.0 / math.pi) * (u_val**2) * np.imag(rp) * decay)

        rad_part, _ = quad(_prop, 0.0, 0.5 * math.pi, limit=150)
        evan_part, _ = quad(_evan, 0.0, float(math.acosh(30.0)), limit=200)
        out[idx] = rad_part + evan_part
    return out


class _DipoleNearMirror2DSimulation(Simulation):
    """`Simulation` subclass for a 2D line dipole above a PEC or Drude Ag mirror (Tutorial 5.3)."""

    def __init__(
        self,
        *,
        wavelength: float,
        height: float,
        mirror_type: str,
        polarization: str,
        cpw: int,
        n_freqs: int,
        use_gpu: bool,
    ) -> None:
        mtype = mirror_type.strip().lower()
        if mtype not in ("pec", "drude_ag"):
            raise ValueError(
                f"mirror_type must be 'pec' or 'drude_ag', got {mirror_type!r}."
            )
        pol = polarization.strip().lower()
        if pol not in ("y", "x", "z"):
            raise ValueError(
                f"polarization must be 'y', 'x' or 'z', got {polarization!r}."
            )

        f0 = c_light / float(wavelength)
        ny = 3

        if mtype == "pec":
            dx = float(wavelength) / float(cpw)
            if float(height) < 1.5 * dx:
                raise ValueError(
                    f"For mirror_type='pec', height ({height:.3e} m) must be >= 1.5 * dx "
                    f"({1.5 * dx:.3e} m at cpw={cpw}) above the PEC mirror."
                )
            n_x = max(20, round(1.20 * float(wavelength) / dx))
            n_z = max(
                24,
                round(
                    max(
                        2.10 * float(wavelength),
                        float(height) + 1.40 * float(wavelength),
                    )
                    / dx
                ),
            )
            x_nodes = np.arange(-n_x, n_x + 1, dtype=float) * dx
            y_nodes = np.arange(ny + 1, dtype=float) * dx
            z_nodes = np.arange(0, n_z + 1, dtype=float) * dx
            dx_core = dx
            dz_fine = dx
            ic = max(2, round(float(height) / dx))
            h_val = (ic + 0.5) * dx if pol == "z" else ic * dx
            f_lo, f_hi = 0.60 * f0, 1.25 * f0
            cfln = 0.5
            structs = [
                Box((0.0, 0.5 * ny * dx, 0.0), (2.0 * n_x * dx, ny * dx, 0.0), "pec")
            ]
            n_ag_cells = 0
        else:
            dz_fine = 4.0e-9
            if float(height) < 2.0 * dz_fine:
                raise ValueError(
                    f"For mirror_type='drude_ag', height ({height:.3e} m) must be >= 2 * dz_fine "
                    f"({2.0 * dz_fine:.3e} m) so the dipole and enclosing flux box do not enter the metal (z <= 0)."
                )
            dx_core = min(2.0 * dz_fine, 16.0e-9)
            dx_bg = float(wavelength) / float(cpw)
            n_core = max(3, round(48.0e-9 / dx_core))
            x_core = np.arange(-n_core, n_core + 1, dtype=float) * dx_core
            x_max = max(
                360.0e-9, 0.6 * float(wavelength), float(x_core[-1]) + 8.0 * dx_bg
            )
            x_right = meshing.graded_axis(
                [x_core[-1], x_max], [dx_bg], min_cells=8, grading=1.25
            )[1:]
            x_nodes = np.concatenate([-x_right[::-1], x_core, x_right])
            y_nodes = np.arange(ny + 1, dtype=float) * dx_core

            h_max_fine = max(120.0e-9, float(height) + 40.0e-9)
            n_ag_fine = max(4, round(84.0e-9 / dz_fine))
            n_air_fine = max(6, round(h_max_fine / dz_fine))
            z_fine = np.arange(-n_ag_fine, n_air_fine + 1, dtype=float) * dz_fine
            z_top_end = max(
                h_max_fine + 200.0e-9, 400.0e-9, float(z_fine[-1]) + 8.0 * dx_bg
            )
            z_top = meshing.graded_axis(
                [z_fine[-1], z_top_end],
                [dx_bg],
                min_cells=8,
                grading=1.25,
            )[1:]
            dz_bot_step = max(2.0 * dz_fine, 12.0e-9)
            z_bot_end = max(150.0e-9, abs(float(z_fine[0])) + 3.0 * dz_bot_step)
            z_bot = -meshing.graded_axis(
                [abs(z_fine[0]), z_bot_end],
                [dz_bot_step],
                min_cells=3,
                grading=1.25,
            )[1:][::-1]
            z_nodes = np.concatenate([z_bot, z_fine, z_top])
            ih = max(2, round(float(height) / dz_fine))
            h_val = (ih + 0.5) * dz_fine if pol == "z" else ih * dz_fine
            f_lo, f_hi = 0.85 * f0, 1.15 * f0
            cfln = 0.48
            z_ag = float(z_nodes[0])
            structs = [
                Box(
                    (0.0, 0.5 * ny * dx_core, 0.5 * z_ag),
                    (2.0 * float(x_nodes[-1]), ny * dx_core, abs(z_ag)),
                    3.7,
                )
            ]
            n_ag_cells = int(len(x_nodes) * ny * (n_ag_fine + 4))

        self._custom_axes = [x_nodes, y_nodes, z_nodes]
        super().__init__(
            f_lo,
            f_hi,
            structures=structs,
            boundaries=(["cpml", "periodic", "pec"], ["cpml", "periodic", "cpml"]),
            domain=(
                float(x_nodes[0]),
                float(x_nodes[-1]),
                float(y_nodes[0]),
                float(y_nodes[-1]),
                float(z_nodes[0]),
                float(z_nodes[-1]),
            ),
            cells_per_wavelength=float(cpw),
            n_pml=8,
            n_freqs=int(n_freqs),
            cfln=cfln,
            use_gpu=bool(use_gpu),
        )
        self.wavelength = float(wavelength)
        self.height = float(height)
        self.h_val = float(h_val)
        self.mirror_type = mtype
        self.polarization = pol
        self.cpw = int(cpw)
        self.f0 = float(f0)
        self.dx_core = float(dx_core)
        self.dz_fine = float(dz_fine)
        self.y_mid = 0.5 * ny * dx_core

        self.pulse = GaussianSource(
            f0,
            0.35 * f0,
            cutoff=3.8 if mtype == "pec" else 5.2,
        )
        ring_time = (
            2.8 * (2.0 * h_val + float(wavelength)) / c_light
            if mtype == "pec"
            else 1.8 * float(wavelength) / c_light
        )
        dx_min = float(np.min(np.diff(x_nodes)))
        dy_min = float(np.min(np.diff(y_nodes)))
        dz_min = float(np.min(np.diff(z_nodes)))
        dt_est = float(
            cfln
            / (c_light * math.sqrt(1.0 / dx_min**2 + 1.0 / dy_min**2 + 1.0 / dz_min**2))
        )
        self._natural_max_time = float(self.pulse.end_time + ring_time)
        self.max_steps_default = math.ceil(1.25 * (self._natural_max_time / dt_est))
        self.estimate_kwargs: dict[str, Any] = {
            "dispersive_edges": int(3 * n_ag_cells) if mtype == "drude_ag" else 0,
            "n_poles": 1,
            "monitors": [(int(n_freqs), 1, 1), (int(n_freqs), 64, 4)],
        }

        self.add_source(
            CurrentSource(
                self.pulse,
                component=pol,
                center=(0.0, self.y_mid, h_val),
                size=(0.0, 1.0, 0.0),
                amplitude=1.0,
            )
        )
        self.add_monitor(
            "dipole_work",
            DFTMonitor(
                self.frequencies,
                ["E" + pol],
                center=(0.0, self.y_mid, h_val),
                size=(0.0, 0.0, 0.0),
            ),
        )
        if mtype == "pec":
            ic_h = round(h_val / dx_core)
            z_top_box = max((ic_h + 4) * dx_core, 10.0 * dx_core)
            self.add_monitor(
                "flux_box",
                Near2FarMonitor(
                    frequencies=self.frequencies,
                    center=(0.0, self.y_mid, 0.5 * z_top_box),
                    size=(14.0 * dx_core, dx_core, z_top_box),
                    ground_plane="-z",
                ),
            )
        else:
            half_box_z = min(2.0 * dz_fine, h_val - dz_fine)
            if half_box_z <= 0.0:
                raise ValueError(
                    f"Dipole height h={h_val:.3e} m is too close to the metal surface z=0 "
                    f"for an enclosing vacuum flux box (dz_fine={dz_fine:.3e} m)."
                )
            self.add_monitor(
                "flux_box",
                FluxMonitor(
                    self.frequencies,
                    center=(0.0, self.y_mid, h_val),
                    size=(4.0 * dx_core, dx_core, 2.0 * half_box_z),
                ),
            )

        kh0 = (2.0 * math.pi / float(wavelength)) * h_val
        if mtype == "pec":
            fp0 = float(pec_mirror_purcell_2d(kh0, pol))
        else:
            fp0 = float(_drude_ag_cps_purcell_2d(kh0, float(wavelength), pol)[0])
        self.design = {
            "wavelength": float(wavelength),
            "height": float(height),
            "height_snapped_m": float(h_val),
            "h_over_lambda_center": float(h_val / wavelength),
            "kh_center": float(kh0),
            "mirror_type": mtype,
            "polarization": pol,
            "cpw": int(cpw),
            "purcell_analytic_center": fp0,
        }

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[axis]

    def build(self) -> SolverFIT3D:
        x, y, z = self._axes = [self._axis(a) for a in range(3)]
        self.grid = GridFIT3D(x=x, y=y, z=z, verbose=0)
        self.solver = SolverFIT3D(
            self.grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            cfln=self.cfln,
            use_stl=False,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        if self.mirror_type == "drude_ag":
            z_ag = float(z[0])
            ag = DispersiveMaterial(
                3.7, [Drude(9.01 * EV_TO_RAD_S, 0.048 * EV_TO_RAD_S)]
            )
            self.solver.add_dispersive_material(
                ag, center=(0.0, 0.0, 0.5 * z_ag), size=(2.0, 2.0, abs(z_ag))
            )
        return self.solver

    def run(
        self,
        energy_decay: float | None = 1e-4,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _DipoleNearMirror2DSimulation:
        del energy_decay, reference
        if self.solver is None or not self.solver.step_0:
            self.build()
        nt_natural = int(np.ceil(self._natural_max_time / self.solver.dt))
        if max_time is None:
            self.Nt_max = int(np.ceil(1.25 * nt_natural))
        else:
            self.Nt_max = int(np.ceil(float(max_time) / self.solver.dt))
        nt_run = min(self.Nt_max, nt_natural)
        self.run_sources, self.run_monitors = self._run(self.solver, None, nt_run)
        self.stopped_by = "step_budget" if self.Nt_max < nt_natural else "fixed_steps"
        return self


def dipole_near_mirror_2d(
    wavelength: float = 1.0e-6,
    height: float = 0.25e-6,
    mirror_type: str = "pec",
    polarization: str = "y",
    cpw: int = 20,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    2D line dipole at height $h$ above a PEC or Drude silver mirror (Tutorial 5.3).

    Computes the normalized radiated power (Purcell factor)
    $F_P(h/\\lambda) = P'(h/\\lambda) / P'_0$ across frequency via both local
    Poynting work (`DFTMonitor` at the dipole) and enclosing box flux
    (`Near2FarMonitor(..., ground_plane='-z')` or `FluxMonitor`), validated
    against exact 2D Bessel image-dipole theory (`pec_mirror_purcell_2d`) or
    the 2D Chance-Prock-Silbey Sommerfeld integral (`drude_ag`).

    Parameters
    ----------
    wavelength : float, optional
        Center free-space wavelength lambda_0 [m]. Default 1.0e-6.
    height : float, optional
        Dipole height h above the mirror surface z = 0 [m]. Default 0.25e-6.
    mirror_type : str, optional
        Mirror material model ('pec' or 'drude_ag') [-]. Default 'pec'.
    polarization : str, optional
        Dipole current orientation ('y' for TE_par, 'x' for TM_par, 'z' for TM_perp) [-]. Default 'y'.
    cpw : int, optional
        Mesh resolution in cells per wavelength at lambda_0 [cells]. Default 20.
    **simulation_kwargs
        Optional `Simulation` overrides (`n_freqs`, `cells_per_wavelength`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D dipole-near-mirror simulation. Run with `sim.run()` and
        analyze with `dipole_near_mirror_results(sim)`.
    """
    if float(wavelength) <= 0.0:
        raise ValueError(f"wavelength must be > 0, got {wavelength}.")
    if float(height) <= 0.0:
        raise ValueError(f"height must be > 0, got {height}.")
    if int(cpw) < 8:
        raise ValueError(f"cpw must be >= 8, got {cpw}.")

    if "cells_per_wavelength" in simulation_kwargs:
        cpw = max(8, round(float(simulation_kwargs["cells_per_wavelength"])))

    n_freqs = int(simulation_kwargs.get("n_freqs", 21))
    use_gpu = bool(simulation_kwargs.get("use_gpu", False))
    return _DipoleNearMirror2DSimulation(
        wavelength=float(wavelength),
        height=float(height),
        mirror_type=mirror_type,
        polarization=polarization,
        cpw=int(cpw),
        n_freqs=n_freqs,
        use_gpu=use_gpu,
    )


def dipole_near_mirror_results(sim: _DipoleNearMirror2DSimulation) -> dict[str, Any]:
    """
    Extract normalized radiated power (Purcell factor) vs h/lambda and image-theory errors.

    Parameters
    ----------
    sim : Simulation
        Completed `dipole_near_mirror_2d` simulation.

    Returns
    -------
    dict
        Dictionary containing scalar `metrics`, `spectra`, and `npz` arrays.
    """
    f_hz = np.asarray(sim.frequencies, dtype=float)
    s_f = sim.pulse.fourier_transform(f_hz)
    k = 2.0 * np.pi * f_hz / c_light
    pref = 0.25 if sim.polarization == "y" else 0.125
    p0 = pref * k * ETA_0 * (np.abs(s_f) ** 2)

    dft_pt = sim.monitor("dipole_work")
    e_pt = dft_pt.get_field("E" + sim.polarization)[0].reshape(-1)
    f_work = -np.real(e_pt * np.conj(s_f)) / p0

    flux_mon = sim.monitor("flux_box")
    f_flux = (flux_mon.get_flux() / sim.dx_core) / p0

    kh_pts = k * sim.h_val
    h_over_lam = f_hz * sim.h_val / c_light
    if sim.mirror_type == "pec":
        f_ana = pec_mirror_purcell_2d(kh_pts, sim.polarization)
    else:
        f_ana = _drude_ag_cps_purcell_2d(kh_pts, c_light / f_hz, sim.polarization)

    # Both local Poynting work (-Re{E * I^*}) and enclosing box flux measure F_P / F_tot.
    f_primary = f_work
    mid = f_hz.size // 2
    rms_err = float(np.sqrt(np.mean((f_primary - f_ana) ** 2)))
    rel_err_mid = float(
        abs(f_primary[mid] - f_ana[mid]) / max(abs(float(f_ana[mid])), 1e-12)
    )

    metrics = {
        "purcell_center": float(f_primary[mid]),
        "purcell_flux_center": float(f_flux[mid]),
        "purcell_analytic_center": float(f_ana[mid]),
        "min_purcell": float(np.min(f_primary)),
        "max_purcell": float(np.max(f_primary)),
        "h_over_lambda_center": float(h_over_lam[mid]),
        "rms_error_purcell": rms_err,
        "rel_error_center": rel_err_mid,
    }
    spectra = {
        "f_hz": [float(v) for v in f_hz],
        "h_over_lambda": [float(v) for v in h_over_lam],
        "kh": [float(v) for v in kh_pts],
        "purcell_factor": [float(v) for v in f_primary],
        "purcell_flux": [float(v) for v in f_flux],
        "purcell_analytic": [float(v) for v in f_ana],
    }
    npz = {
        "f_hz": f_hz,
        "h_over_lambda": h_over_lam,
        "kh": kh_pts,
        "purcell_factor": f_primary,
        "purcell_flux": f_flux,
        "purcell_analytic": f_ana,
    }
    return {"metrics": metrics, "spectra": spectra, "npz": npz}
