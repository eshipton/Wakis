# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Cartesian FIT solver arm for the rectangular waveguide S-parameter benchmarks
(``wr90-empty``, ``wr90-slab``, ``wr90-post``).

Uses PEC transverse domain walls, CPML longitudinal absorbers, a TE10
``ModeSource`` upstream of port 1, and two ``ModeMonitor`` planes snapped to
the grid planes nearest ``z = -L_ref`` and ``z = +L_ref`` followed by analytic
TE10 sub-cell de-embedding (`wakis.templates.formulas.te10_beta`).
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
from ....mode_solver import ModeMonitor, ModeSource
from ....sources import GaussianSource
from ....templates.formulas import te10_beta
from ....templates.shapes import Box, Cylinder, assign_materials
from ...runner import Arm
from ..metrics import deembed_s

__all__ = ["WaveguideCartesianArm"]


def _self_rss_bytes():
    """Return current process peak RSS in bytes from resource.getrusage."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss * 1024)


def _waveguide_layout(case, q, n_pml=10):
    """
    Compute grid axes and counts for a WR-90 benchmark case at resolution q.

    For ``wr90-slab`` and ``wr90-empty``, ``hz`` divides the 12 mm slab
    thickness into an even number of cells so that ``z = 0`` and the slab
    faces ``z = +-6 mm`` lie on grid nodes. For ``wr90-post``, ``hz = hx``
    with ``z = 0`` on a grid node.
    """
    q = int(q)
    geom = case.geometry
    a = float(geom["a_m"])
    b = float(geom["b_m"])
    l_ref = float(geom["l_ref_m"])
    hx = a / q
    nx = q
    ny = max(4, round(b / hx))
    d_slab = float(geom.get("thickness_m", 0.012))
    if case.name in ("wr90-empty", "wr90-slab"):
        n_slab = max(4, 2 * round(0.5 * d_slab / hx))
        hz = d_slab / n_slab
    else:
        n_slab = 0
        hz = hx

    n_ref = round(l_ref / hz)
    n_src = n_ref + max(4, round(0.008 / hz))
    n_int_half = n_src + max(4, round(0.008 / hz))
    nz_half = n_int_half + int(n_pml)
    nz = 2 * nz_half
    z_max = nz_half * hz
    return {
        "q": q,
        "a_m": a,
        "b_m": b,
        "l_ref_m": l_ref,
        "hx_m": hx,
        "hy_m": b / ny,
        "hz_m": hz,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "n_pml": int(n_pml),
        "n_slab": n_slab,
        "z_src_m": -n_src * hz,
        "z_max_m": z_max,
    }


def _build_post_stl(x0_m, b_m, radius_m, hz_m, resolution=360):
    """
    Build a triangulated circular cylinder along y scaled to exact cross-section pi r^2.
    """
    r = float(radius_m)
    n_res = int(resolution)
    d_phi = 2.0 * math.pi / n_res
    # Scale polygon radius so inscribed n-gon area (n/2 R^2 sin(2 pi / n)) == pi r^2
    area_scale = math.sqrt((2.0 * math.pi / n_res) / math.sin(d_phi))
    sag_over_r = float(1.0 - math.cos(0.5 * d_phi))
    cyl = pv.Cylinder(
        center=(float(x0_m), 0.5 * float(b_m), 0.0),
        direction=(0.0, 1.0, 0.0),
        radius=r * area_scale,
        height=float(b_m) + 2.0 * float(hz_m),
        resolution=n_res,
    ).triangulate()
    return cyl, sag_over_r, area_scale


class WaveguideCartesianArm(Arm):
    """
    Cartesian FIT arm for ``wr90-empty``, ``wr90-slab``, and ``wr90-post``.

    Parameters
    ----------
    conformal : bool, optional
        If True (`wakis-cart-conformal`), represent the inductive post with
        ``GridFIT3D(..., conformal='pec')`` on an STL cylinder. If False
        (`wakis-cart-staircase`), represent the post with edge-wise staircase
        (`wakis.templates.shapes.Cylinder`). On ``wr90-empty`` and
        ``wr90-slab`` the slab faces lie on grid planes, so both arms are
        identical (recorded in ``cost['info']``).
    n_pml : int, optional
        Number of CPML cells at both ``z`` ends. Default is 10.
    cfln : float, optional
        CFL number. Default is 0.5.
    name : str, optional
        Custom arm name override.
    """

    def __init__(self, conformal=True, n_pml=10, cfln=0.5, name=None):
        self.conformal = bool(conformal)
        self.n_pml = int(n_pml)
        self.cfln = float(cfln)
        if name is not None:
            self.name = str(name)
        else:
            self.name = (
                "wakis-cart-conformal" if self.conformal else "wakis-cart-staircase"
            )

    def supports(self, case):
        """Return True for the three WR-90 waveguide benchmark cases."""
        return getattr(case, "name", None) in (
            "wr90-empty",
            "wr90-slab",
            "wr90-post",
        )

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
            Waveguide benchmark case.
        q : int
            Cells across the broad wall ``a``.

        Returns
        -------
        dict
            ``cells``, ``steps_est``, ``conformal``, ``interface_cells``,
            ``n_solves``.
        """
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        layout = _waveguide_layout(case, q, n_pml=self.n_pml)
        nx, ny, nz = layout["nx"], layout["ny"], layout["nz"]
        hx, hy, hz = layout["hx_m"], layout["hy_m"], layout["hz_m"]
        dt_est = self.cfln / (c0 * math.sqrt(1.0 / hx**2 + 1.0 / hy**2 + 1.0 / hz**2))
        freqs = np.asarray(case.freqs_hz, dtype=float)
        f_center = 0.5 * (freqs.min() + freqs.max())
        f_width = 0.5 * (freqs.max() - freqs.min())
        pulse = GaussianSource(frequency=f_center, fwidth=f_width)
        t_est = pulse.end_time + 25.0 * (2.0 * layout["z_max_m"]) / c0
        steps_est = math.ceil(t_est / dt_est)

        use_conf = "pec" if (self.conformal and case.name == "wr90-post") else False
        if use_conf:
            r = float(case.geometry["radius_m"])
            b = float(case.geometry["b_m"])
            h_mean = (hx * hy * hz) ** (1.0 / 3.0)
            iface = interface_cells_from_area(
                2.0 * math.pi * r * b, h_mean, conformal="pec"
            )
        else:
            iface = 0
        return {
            "cells": (nx, ny, nz),
            "steps_est": steps_est,
            "conformal": use_conf,
            "interface_cells": int(iface),
            "n_solves": 1,
        }

    def run(self, case, q, energy_decay=1e-6):
        """
        Run one waveguide S-parameter simulation at resolution ``q`` [cells across a].

        Parameters
        ----------
        case : RFCase
            Waveguide benchmark case (``wr90-empty``, ``wr90-slab``, or ``wr90-post``).
        q : int
            Cells across the broad wall ``a``.
        energy_decay : float, optional
            Steady-state energy decay stopping criterion. Default is ``1e-6``.

        Returns
        -------
        dict
            ``s11``, ``s21``, and ``cost``.
        """
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        layout = _waveguide_layout(case, q, n_pml=self.n_pml)
        a = layout["a_m"]
        b = layout["b_m"]
        l_ref = layout["l_ref_m"]
        nx, ny, nz = layout["nx"], layout["ny"], layout["nz"]
        hz = layout["hz_m"]
        z_max = layout["z_max_m"]
        z_src = layout["z_src_m"]

        freqs = np.asarray(case.freqs_hz, dtype=float)
        f_center = 0.5 * (freqs.min() + freqs.max())
        f_width = 0.5 * (freqs.max() - freqs.min())

        rss_base = _self_rss_bytes()
        t_setup0 = time.perf_counter()

        x = np.linspace(0.0, a, nx + 1)
        y = np.linspace(0.0, b, ny + 1)
        z = np.linspace(-z_max, z_max, nz + 1)

        info_extra = {}
        if case.name == "wr90-empty":
            grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
            solver = wakis.SolverFIT3D(
                grid,
                bc_low=["pec", "pec", "cpml"],
                bc_high=["pec", "pec", "cpml"],
                n_pml=self.n_pml,
                use_stl=False,
                cfln=self.cfln,
                verbose=0,
            )
            info_extra["arms_identical"] = (
                "Empty guide has no interior interface; conformal and staircase arms are identical."
            )
        elif case.name == "wr90-slab":
            d_slab = float(case.geometry["thickness_m"])
            eps_r = float(case.materials["slab"]["eps_r"])
            grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
            solver = wakis.SolverFIT3D(
                grid,
                bc_low=["pec", "pec", "cpml"],
                bc_high=["pec", "pec", "cpml"],
                n_pml=self.n_pml,
                use_stl=False,
                cfln=self.cfln,
                verbose=0,
            )
            slab_box = Box((0.5 * a, 0.5 * b, 0.0), (2.0 * a, 2.0 * b, d_slab), eps_r)
            assign_materials(solver, [slab_box], f_center)
            info_extra["arms_identical"] = (
                "Mesh lines lie on slab faces z = +-thickness_m/2; conformal and staircase arms are identical."
            )
            info_extra["slab_cells_z"] = int(layout["n_slab"])
        elif case.name == "wr90-post":
            r_post = float(case.geometry["radius_m"])
            x0_post = float(case.geometry.get("x0_m", 0.5 * a))
            if self.conformal:
                cyl, sag_over_r, area_scale = _build_post_stl(x0_post, b, r_post, hz)
                grid = wakis.GridFIT3D(
                    x=x,
                    y=y,
                    z=z,
                    stl_solids={"post": cyl},
                    stl_materials={"post": "pec"},
                    conformal="pec",
                    verbose=0,
                )
                solver = wakis.SolverFIT3D(
                    grid,
                    bc_low=["pec", "pec", "cpml"],
                    bc_high=["pec", "pec", "cpml"],
                    n_pml=self.n_pml,
                    use_stl=True,
                    cfln=self.cfln,
                    verbose=0,
                )
                info_extra["post_model"] = "conformal_pec_stl"
                info_extra["stl_sag_over_r"] = float(sag_over_r)
                info_extra["stl_area_scale"] = float(area_scale)
            else:
                grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
                solver = wakis.SolverFIT3D(
                    grid,
                    bc_low=["pec", "pec", "cpml"],
                    bc_high=["pec", "pec", "cpml"],
                    n_pml=self.n_pml,
                    use_stl=False,
                    cfln=self.cfln,
                    verbose=0,
                )
                post_cyl = Cylinder(
                    (x0_post, 0.5 * b, 0.0),
                    r_post,
                    2.0 * b,
                    "pec",
                    axis="y",
                )
                assign_materials(solver, [post_cyl], f_center)
                info_extra["post_model"] = "edge_staircase_cylinder"
        else:
            raise ValueError(f"Unsupported waveguide case {case.name!r}.")

        pulse = GaussianSource(frequency=f_center, fwidth=f_width)
        plane = (np.inf, np.inf, 0.0)
        src = ModeSource(
            pulse,
            center=(0.5 * a, 0.5 * b, z_src),
            size=plane,
            mode_frequency=f_center,
        )
        mon1 = ModeMonitor(freqs, center=(0.5 * a, 0.5 * b, -l_ref), size=plane)
        mon2 = ModeMonitor(freqs, center=(0.5 * a, 0.5 * b, l_ref), size=plane)

        t_max = pulse.end_time + 80.0 * (2.0 * z_max) / c0
        nt_max = math.ceil(t_max / solver.dt)
        setup_s = float(time.perf_counter() - t_setup0)

        t_solve0 = time.perf_counter()
        solver.emsolve(
            nt_max,
            source=[src],
            monitors=[mon1, mon2],
            stop_when_energy_decayed=energy_decay,
        )
        solve_s = float(time.perf_counter() - t_solve0)

        t_post0 = time.perf_counter()
        a1_plus, a1_minus = mon1.get_amplitudes()
        a2_plus, _ = mon2.get_amplitudes()
        s11_raw = a1_minus / a1_plus
        s21_raw = a2_plus / a1_plus
        z1_actual = float(mon1.plane.position)
        z2_actual = float(mon2.plane.position)
        dz1 = -l_ref - z1_actual
        dz2 = l_ref - z2_actual
        beta = te10_beta(a, freqs)
        s11, s21 = deembed_s(s11_raw, s21_raw, beta, dz1, dz2)
        post_s = float(time.perf_counter() - t_post0)

        rss_peak = max(rss_base, _self_rss_bytes())
        n_cells = int(nx * ny * nz)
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
                "q": int(q),
                "hx_m": float(layout["hx_m"]),
                "hy_m": float(layout["hy_m"]),
                "hz_m": float(hz),
                "z_src_m": float(z_src),
                "z1_monitor_m": z1_actual,
                "z2_monitor_m": z2_actual,
                "dz1_deembed_m": float(dz1),
                "dz2_deembed_m": float(dz2),
                "n_pml": int(self.n_pml),
                "energy_decay": float(energy_decay),
                **info_extra,
            },
        }
        return {
            "s11": s11,
            "s21": s21,
            "cost": cost,
        }
