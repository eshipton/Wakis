# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Cartesian FIT solver arm for the 3D sphere monostatic RCS benchmark.

Supports ``conformal='pec'`` (`wakis-cart-conformal`, Dey-Mittra conformal PEC)
and ``conformal=False`` (`wakis-cart-staircase`, legacy STL cell masks).
"""

import math
import os
import resource
import sys
import time

import numpy as np
import pyvista as pv
from scipy.constants import c as c0

import wakis

from ....estimate import interface_cells_from_area
from ....sources import GaussianSource
from ...runner import Arm
from ..metrics import rcs_from_farfield

__all__ = ["SphereCartesianArm"]


def _self_rss_bytes():
    """Return current process peak RSS in bytes from resource.getrusage."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss * 1024)


def _mesh_layout(radius_m, q, n_pml=10):
    """Compute uniform grid counts and box half-sizes [m] for resolution q."""
    q = int(q)
    a = float(radius_m)
    h = a / q
    n_tf = q + max(3, math.ceil(q / 4.0))
    n_n2f = n_tf + 3
    n_pad = max(6, math.ceil(q / 2.0))
    n_int = n_n2f + n_pad
    n_half = n_int + int(n_pml)
    return {
        "q": q,
        "h_m": h,
        "n_tf": n_tf,
        "r_tf_m": n_tf * h,
        "n_n2f": n_n2f,
        "r_n2f_m": n_n2f * h,
        "n_pad": n_pad,
        "n_pml": int(n_pml),
        "n_half": n_half,
        "r_dom_m": n_half * h,
        "nx": 2 * n_half,
    }


def _build_sphere_stl(radius_m, theta_res=181, phi_res=360):
    """
    Build a triangulated sphere with facet sag < 1e-4 a, scaled to exact volume.

    Returns (mesh, sag_over_a, volume_scale).
    """
    a = float(radius_m)
    sphere = pv.Sphere(
        radius=a,
        theta_resolution=int(theta_res),
        phi_resolution=int(phi_res),
    ).triangulate()
    d_theta = math.pi / (int(theta_res) - 1)
    d_phi = 2.0 * math.pi / int(phi_res)
    d_alpha = max(d_theta, d_phi)
    sag_over_a = float(1.0 - math.cos(0.5 * d_alpha))
    v_exact = (4.0 / 3.0) * math.pi * a**3
    v_raw = float(sphere.volume)
    vol_scale = float((v_exact / v_raw) ** (1.0 / 3.0))
    sphere.points = np.asarray(sphere.points, dtype=float) * vol_scale
    return sphere, sag_over_a, vol_scale


class SphereCartesianArm(Arm):
    """
    Cartesian FIT arm for ``sphere-rcs`` using TF/SF injection and Near2FarMonitor.

    Parameters
    ----------
    conformal : {'pec', False}, optional
        ``'pec'`` for conformal PEC (`wakis-cart-conformal`) or ``False`` for
        legacy STL staircase cell masks (`wakis-cart-staircase`). Default is
        ``'pec'``.
    n_pml : int, optional
        Number of CPML absorber cells on each face. Default is 10.
    cfln : float, optional
        CFL factor. Default is 0.5.
    name : str, optional
        Custom arm name override.
    """

    def __init__(self, conformal="pec", n_pml=10, cfln=0.5, name=None):
        if conformal not in ("pec", False):
            raise ValueError("conformal must be 'pec' or False.")
        self.conformal = conformal
        self.n_pml = int(n_pml)
        self.cfln = float(cfln)
        if name is not None:
            self.name = str(name)
        else:
            self.name = (
                "wakis-cart-conformal" if conformal == "pec" else "wakis-cart-staircase"
            )

    def supports(self, case):
        """Return True when ``case`` is ``sphere-rcs``."""
        return getattr(case, "name", None) == "sphere-rcs"

    def resolutions(self, case):
        """Return the case resolution ladder."""
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        return list(case.ladder)

    def plan(self, case, q):
        """
        Estimate grid size, timestep count and interface cells without building a solver.

        Parameters
        ----------
        case : RFCase
            ``sphere-rcs`` case.
        q : int
            Cells per sphere radius.

        Returns
        -------
        dict
            ``cells``, ``steps_est``, ``conformal``, ``interface_cells``,
            ``n_solves``.
        """
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        a = float(case.geometry["radius_m"])
        layout = _mesh_layout(a, q, n_pml=self.n_pml)
        nx = layout["nx"]
        h = layout["h_m"]
        freqs = np.asarray(case.freqs_hz, dtype=float)
        f_center = 0.5 * (freqs.min() + freqs.max())
        f_width = 0.5 * (freqs.max() - freqs.min())
        pulse = GaussianSource(frequency=f_center, fwidth=f_width)
        dt_est = self.cfln * h / (c0 * math.sqrt(3.0))
        t_est = pulse.end_time + 8.0 * (2.0 * layout["r_dom_m"]) / c0
        steps_est = math.ceil(t_est / dt_est)
        iface = (
            interface_cells_from_area(4.0 * math.pi * a**2, h, conformal="pec")
            if self.conformal == "pec"
            else 0
        )
        return {
            "cells": (nx, nx, nx),
            "steps_est": steps_est,
            "conformal": self.conformal,
            "interface_cells": int(iface),
            "n_solves": 1,
        }

    def run(self, case, q, empty=False, energy_decay=1e-6):
        """
        Run one ``sphere-rcs`` simulation at resolution ``q`` [cells / radius].

        Parameters
        ----------
        case : RFCase
            ``sphere-rcs`` benchmark case.
        q : int
            Cells per sphere radius.
        empty : bool, optional
            If True, omit the sphere (control check A3). Default is False.
        energy_decay : float, optional
            Steady-state energy decay stopping threshold. Default is ``1e-6``.

        Returns
        -------
        dict
            ``rcs_m2``, ``rcs_xpol_m2``, and ``cost``.
        """
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        a = float(case.geometry["radius_m"])
        layout = _mesh_layout(a, q, n_pml=self.n_pml)
        nx = layout["nx"]
        r_dom = layout["r_dom_m"]
        r_tf = layout["r_tf_m"]
        r_n2f = layout["r_n2f_m"]
        freqs = np.asarray(case.freqs_hz, dtype=float)
        f_center = 0.5 * (freqs.min() + freqs.max())
        f_width = 0.5 * (freqs.max() - freqs.min())

        rss_base = _self_rss_bytes()
        t_setup0 = time.perf_counter()

        axis = np.linspace(-r_dom, r_dom, nx + 1)
        if empty:
            sag_over_a = 0.0
            vol_scale = 1.0
            grid = wakis.GridFIT3D(x=axis, y=axis.copy(), z=axis.copy(), verbose=0)
            solver = wakis.SolverFIT3D(
                grid,
                bc_low=["cpml"] * 3,
                bc_high=["cpml"] * 3,
                n_pml=self.n_pml,
                use_stl=False,
                cfln=self.cfln,
                verbose=0,
            )
        else:
            sphere, sag_over_a, vol_scale = _build_sphere_stl(a)
            grid = wakis.GridFIT3D(
                x=axis,
                y=axis.copy(),
                z=axis.copy(),
                stl_solids={"sphere": sphere},
                stl_materials={"sphere": "pec"},
                conformal=self.conformal,
                verbose=0,
            )
            solver = wakis.SolverFIT3D(
                grid,
                bc_low=["cpml"] * 3,
                bc_high=["cpml"] * 3,
                n_pml=self.n_pml,
                use_stl=True,
                cfln=self.cfln,
                verbose=0,
            )

        pulse = GaussianSource(frequency=f_center, fwidth=f_width)
        src = wakis.TFSFSource(
            pulse,
            center=(0.0, 0.0, 0.0),
            size=(2.0 * r_tf,) * 3,
            direction="+z",
            polarization="x",
        )
        mon = wakis.Near2FarMonitor(
            freqs,
            center=(0.0, 0.0, 0.0),
            size=(2.0 * r_n2f,) * 3,
        )
        t_max = pulse.end_time + 8.0 * (2.0 * r_dom) / c0
        nt_max = math.ceil(t_max / solver.dt)
        setup_s = float(time.perf_counter() - t_setup0)

        t_solve0 = time.perf_counter()
        solver.emsolve(
            nt_max,
            source=[src],
            monitors=[mon],
            stop_when_energy_decayed=energy_decay,
        )
        solve_s = float(time.perf_counter() - t_solve0)

        t_post0 = time.perf_counter()
        ff = mon.get_farfield(np.pi, 0.0)
        e_inc, _ = src.incident_fields(freqs)
        rcs_m2 = rcs_from_farfield(ff["Etheta"], e_inc)
        rcs_xpol_m2 = rcs_from_farfield(ff["Ephi"], e_inc)
        post_s = float(time.perf_counter() - t_post0)

        rss_peak = max(rss_base, _self_rss_bytes())
        n_cells = int(nx * nx * nx)
        steps_run = int(solver.Nt)
        threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
        cost = {
            "setup_s": setup_s,
            "solve_s": solve_s,
            "post_s": post_s,
            "total_s": setup_s + solve_s + post_s,
            "cells": n_cells,
            "unknowns": 3 * n_cells,
            "steps": steps_run,
            "dt_s": float(solver.dt),
            "peak_rss_bytes": rss_peak,
            "baseline_rss_bytes": rss_base,
            "n_solves": 1,
            "backend": "cpu",
            "threads": threads,
            "info": {
                "conformal": self.conformal,
                "empty": bool(empty),
                "q": int(q),
                "h_m": float(layout["h_m"]),
                "tf_half_size_m": float(r_tf),
                "n2f_half_size_m": float(r_n2f),
                "domain_half_size_m": float(r_dom),
                "n_pml": int(self.n_pml),
                "energy_decay": float(energy_decay),
                "stl_sag_over_a": float(sag_over_a),
                "stl_volume_scale": float(vol_scale),
            },
        }
        return {
            "rcs_m2": rcs_m2,
            "rcs_xpol_m2": rcs_xpol_m2,
            "cost": cost,
        }
