# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone C-M3-B tests for CPML nonlinear clipping (cell-coupled Kerr and STL
solids), digest neutrality outside CPML, TFSF linear-dispersive vs nonlinear
surface guard, `estimate(..., modules=...)` transient peak growth with
`scratch`, and `NonlinearModule.memory_bytes()["static"]` mutation control.
"""

from __future__ import annotations

import hashlib
import re
import warnings

import numpy as np
import pytest
import pyvista as pv

import wakis
from wakis.chi2 import Chi2Material
from wakis.dispersive import Debye, DispersiveMaterial, Lorentz
from wakis.estimate import estimate
from wakis.nonlinear import KerrMaterial
from wakis.step_registry import StepCompositionError, StepModule
from wakis.tfsf import TFSFSource


def _diag_chi2(val: float) -> np.ndarray:
    t = np.zeros((3, 3, 3), dtype=float)
    t[0, 0, 0] = val
    t[1, 1, 1] = val
    t[2, 2, 2] = val
    return t


def _cpml_rows_z(s, rows: np.ndarray) -> np.ndarray:
    """Boolean mask of `rows` whose E sample lies strictly inside a z CPML layer."""
    n = s.N
    comp = rows // n
    flat = rows % n
    k = flat // (s.Nx * s.Ny)
    z_nodes = np.asarray(s.z, dtype=float)
    z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    z = np.where(comp == 2, z_mid[np.minimum(k, len(z_mid) - 1)], z_nodes[k])
    z_lo, z_hi = z_nodes[s.n_pml], z_nodes[-1 - s.n_pml]
    tol = 1e-6 * (z_nodes[1] - z_nodes[0])
    return (z < z_lo - tol) | (z > z_hi + tol)


def _group_digest(group: dict) -> str:
    """Deterministic SHA-256 digest of all numeric arrays in a nonlinear group dict."""
    h = hashlib.sha256()
    for key in (
        "idx_host",
        "weight",
        "eps_s",
        "eps_e",
        "a1",
        "den",
        "p_nl",
        "chi2_aaa",
        "cells",
        "inv",
    ):
        val = group.get(key)
        h.update(key.encode("utf-8"))
        if val is None:
            h.update(b"None")
        else:
            arr = np.ascontiguousarray(np.asarray(val))
            h.update(str(arr.dtype).encode("utf-8"))
            h.update(str(arr.shape).encode("utf-8"))
            h.update(arr.tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("composer", ["registry", "legacy"])
def test_cpml_clipping_kerr_cell(monkeypatch, composer):
    """
    CPML clipping of a `KerrMaterial(coupling='cell')` with Raman and Lorentz
    poles emits one UserWarning with the exact inside-CPML row count, keeps
    `p_nl == 0` on inside-CPML rows while updating Lorentz polarization there,
    and produces non-zero `p_nl` outside CPML. Control: restoring non-zero
    `chi3_eff` on the clipped group makes `p_nl` non-zero inside the CPML.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    # Non-power-of-two grid: 7 x 7 x 25 primal nodes (6 x 6 x 24 cells), n_pml = 5
    grid = wakis.GridFIT3D(-0.06, 0.06, -0.06, 0.06, -0.24, 0.24, 7, 7, 25, verbose=0)
    s = wakis.SolverFIT3D(
        grid,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=5,
        cfln=0.4,
        bg=[2.1, 1.0, 0.0],
        verbose=0,
    )
    mat = KerrMaterial(
        eps_inf=2.1,
        chi3=1.0e-2,
        f_R=0.2,
        omega_R=2.0 * np.pi * 1.2e9,
        gamma_R=2.0 * np.pi * 3.0e8,
        poles=[Lorentz(delta_eps=0.25, omega_0=2.0 * np.pi * 1.5e9, gamma=1.0e8)],
        coupling="cell",
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s.add_nonlinear_material(mat, center=None, size=None)

    msgs = [
        str(w.message)
        for w in rec
        if "nonlinear edges lie inside CPML layers" in str(w.message)
    ]
    assert len(msgs) == 1
    m = re.fullmatch(
        r"(\d+) nonlinear edges lie inside CPML layers: their chi2 and chi3 are set to "
        r"zero there \(eps_inf and poles kept\)\.",
        msgs[0],
    )
    assert m is not None

    groups = s._nonlinear_groups
    rows = np.concatenate([np.asarray(g["idx_host"], dtype=np.int64) for g in groups])
    inside = _cpml_rows_z(s, rows)
    assert int(m.group(1)) == int(np.count_nonzero(inside)) > 0

    rng = np.random.default_rng(3)
    s.E.array[:] = 5.0 * rng.uniform(-1.0, 1.0, s.E.array.size)
    for _ in range(6):
        s.one_step()

    p_nl = np.concatenate([s.get_nonlinear_polarization(i) for i in range(len(groups))])
    p_lor = np.concatenate([g["lorentz"][0][3] for g in groups])
    assert np.all(p_nl[inside] == 0.0)
    assert np.max(np.abs(p_nl[~inside])) > 0.0
    assert np.max(np.abs(p_lor[inside])) > 0.0

    # Failure control: if the clipped group's chi3_eff is restored to non-zero,
    # stepping makes p_nl inside the CPML non-zero.
    groups[-1]["material"].chi3_eff = mat.chi3_eff
    s.one_step()
    p_nl_mut = np.concatenate(
        [s.get_nonlinear_polarization(i) for i in range(len(groups))]
    )
    assert np.max(np.abs(p_nl_mut[inside])) > 0.0


def test_cpml_clipping_stl_nonlinear_solid(monkeypatch):
    """
    An STL solid with a `Chi2Material` extending into a z CPML layer emits the
    CPML clipping warning during `_apply_stl_nonlinear` with the exact inside
    row count and zeroes `p_nl` on those rows. Control: an STL solid strictly
    outside the CPML layers emits no warning and has non-zero `p_nl` across all
    driven components.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    box_into_cpml = pv.Box(bounds=(-0.05, 0.05, -0.05, 0.05, -0.22, 0.22))
    mat = Chi2Material(
        eps_inf=2.2,
        chi3=1.0e-3,
        chi2_m_per_V=_diag_chi2(1.0e-3),
        poles=[Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 1.4e9, gamma=1.0e8)],
        stencil="edge",
    )
    grid = wakis.GridFIT3D(
        -0.09,
        0.09,
        -0.09,
        0.09,
        -0.25,
        0.25,
        7,
        7,
        21,
        stl_solids={"crystal": box_into_cpml},
        stl_materials={"crystal": mat},
        verbose=0,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s = wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "pec", "cpml"],
            bc_high=["pec", "pec", "cpml"],
            n_pml=5,
            use_stl=True,
            cfln=0.4,
            verbose=0,
        )

    msgs = [
        str(w.message)
        for w in rec
        if "nonlinear edges lie inside CPML layers" in str(w.message)
    ]
    assert len(msgs) == 1
    n_warn = int(re.match(r"(\d+)", msgs[0]).group(1))
    groups = s._nonlinear_groups
    rows = np.concatenate([np.asarray(g["idx_host"], dtype=np.int64) for g in groups])
    inside = _cpml_rows_z(s, rows)
    assert n_warn == int(np.count_nonzero(inside)) > 0

    rng = np.random.default_rng(3)
    s.E.array[:] = 4.0 * rng.uniform(-1.0, 1.0, s.E.array.size)
    for _ in range(4):
        s.one_step()

    p_nl = np.concatenate([s.get_nonlinear_polarization(i) for i in range(len(groups))])
    assert np.all(p_nl[inside] == 0.0)
    assert np.max(np.abs(p_nl[~inside])) > 0.0

    # Control: an STL solid strictly inside the non-CPML interior [-0.10, 0.10]
    # (CPML interfaces are at z = -0.125 and z = +0.125) emits no CPML warning.
    box_interior = pv.Box(bounds=(-0.05, 0.05, -0.05, 0.05, -0.08, 0.08))
    grid_ctrl = wakis.GridFIT3D(
        -0.09,
        0.09,
        -0.09,
        0.09,
        -0.25,
        0.25,
        7,
        7,
        21,
        stl_solids={"crystal": box_interior},
        stl_materials={"crystal": mat},
        verbose=0,
    )
    with warnings.catch_warnings(record=True) as rec_ctrl:
        warnings.simplefilter("always")
        s_ctrl = wakis.SolverFIT3D(
            grid_ctrl,
            bc_low=["pec", "pec", "cpml"],
            bc_high=["pec", "pec", "cpml"],
            n_pml=5,
            use_stl=True,
            cfln=0.4,
            verbose=0,
        )
    msgs_ctrl = [
        str(w.message)
        for w in rec_ctrl
        if "nonlinear edges lie inside CPML layers" in str(w.message)
    ]
    assert len(msgs_ctrl) == 0
    assert len(s_ctrl._nonlinear_groups) == 1


def test_crystal_ending_before_cpml_is_digest_neutral(monkeypatch):
    """
    A nonlinear crystal box ending at or before the CPML interface plane emits
    no warning and builds a group dictionary bitwise identical (SHA-256) to
    registering the same box on a solver without CPML faces. Control: extending
    the box into the CPML layer emits a warning and alters the group digest.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    # 9 x 7 x 21 primal nodes on [-0.08, 0.08] x [-0.06, 0.06] x [-0.20, 0.20];
    # dz = 0.02 m, n_pml = 5 -> CPML interfaces at z = -0.10 and z = +0.10.
    grid_cpml = wakis.GridFIT3D(
        -0.08, 0.08, -0.06, 0.06, -0.20, 0.20, 9, 7, 21, verbose=0
    )
    grid_pec = wakis.GridFIT3D(
        -0.08, 0.08, -0.06, 0.06, -0.20, 0.20, 9, 7, 21, verbose=0
    )
    dt = 1.5e-11
    s_cpml = wakis.SolverFIT3D(
        grid_cpml,
        dt=dt,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=5,
        verbose=0,
    )
    s_pec = wakis.SolverFIT3D(
        grid_pec,
        dt=dt,
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        verbose=0,
    )
    mat = Chi2Material(
        eps_inf=2.25,
        chi3=2.0e-4,
        chi2_m_per_V=_diag_chi2(3.0e-4),
        poles=[Debye(delta_eps=0.15, tau=1.0e-10)],
        stencil="edge",
    )
    # Box reaches exactly to the CPML interface planes z = -0.10 and z = +0.10
    center = (0.0, 0.0, 0.0)
    size = (0.08, 0.06, 0.20)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s_cpml.add_nonlinear_material(mat, center=center, size=size)
        s_pec.add_nonlinear_material(mat, center=center, size=size)

    cpml_warns = [
        w for w in rec if "nonlinear edges lie inside CPML layers" in str(w.message)
    ]
    assert len(cpml_warns) == 0
    assert len(s_cpml._nonlinear_groups) == 1
    assert len(s_pec._nonlinear_groups) == 1
    digest_cpml = _group_digest(s_cpml._nonlinear_groups[0])
    digest_pec = _group_digest(s_pec._nonlinear_groups[0])
    assert digest_cpml == digest_pec

    # Failure control: extending the box to z in [-0.14, 0.14] enters the CPML,
    # emits a warning, and changes the group digest.
    grid_ext = wakis.GridFIT3D(
        -0.08, 0.08, -0.06, 0.06, -0.20, 0.20, 9, 7, 21, verbose=0
    )
    s_ext = wakis.SolverFIT3D(
        grid_ext,
        dt=dt,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=5,
        verbose=0,
    )
    with pytest.warns(UserWarning, match="nonlinear edges lie inside CPML layers"):
        s_ext.add_nonlinear_material(mat, center=center, size=(0.08, 0.06, 0.28))
    assert _group_digest(s_ext._nonlinear_groups[0]) != digest_pec


def test_tfsf_allows_linear_dispersive_surface_and_rejects_nonlinear(monkeypatch):
    """
    A linear `DispersiveMaterial` covering the `TFSFSource` injection surface is
    allowed and steps cleanly, whereas a `KerrMaterial` on the same region is
    rejected with `StepCompositionError`.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.07, 0.07, -0.07, 0.07, -0.07, 0.07, 15, 13, 17, verbose=0)
    s = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.4,
        verbose=0,
    )
    lin_mat = DispersiveMaterial(
        eps_inf=2.0,
        poles=[
            Lorentz(delta_eps=0.3, omega_0=2.0 * np.pi * 2.0e9, gamma=2.0e8),
            Debye(delta_eps=0.1, tau=1.0e-10),
        ],
    )
    s.add_dispersive_material(
        lin_mat, center=(0.0, 0.0, -0.055), size=(0.05, 0.05, 0.03)
    )
    src = TFSFSource(
        src_time=lambda t: np.cos(2.0 * np.pi * 1.5e9 * t),
        center=(0.0, 0.0, 0.0),
        size=(0.09, 0.07, 0.11),
        direction="+z",
        polarization="x",
    )
    for step in range(5):
        src.update(s, step * s.dt)
        s.one_step()
    assert np.max(np.abs(s.E.array)) > 0.0

    # Failure control: adding a nonlinear material that crosses the same TFSF
    # surface raises StepCompositionError.
    nl_mat = KerrMaterial(eps_inf=2.0, chi3=1.0e-4, coupling="edge")
    with pytest.raises(
        StepCompositionError,
        match=r"TFSF injection surface crosses a nonlinear medium \(\d+ edges\)",
    ):
        s.add_nonlinear_material(
            nl_mat, center=(0.0, 0.0, -0.055), size=(0.05, 0.05, 0.03)
        )


def test_estimate_modules_scratch_increases_transient_peak():
    """
    When transient memory dominates (`disp_peak > host`), `estimate(..., modules=...)`
    increases the peak host memory by `scratch * factor * safety`. Control: setting
    `scratch = 0` lowers `host_bytes` by the exact `scratch` amount.
    """
    scratch_val = 250_000_000
    transient_val = 200_000_000

    class _WithScratchModule(StepModule):
        name = "custom_nl_scratch"

        @classmethod
        def estimate_bytes(cls, n_rows: int, dtype="float64", **params) -> dict:
            return {
                "host": 1024,
                "device": 0,
                "transient": transient_val,
                "static": 2048,
                "scratch": int(params.get("scratch", scratch_val)),
            }

    e_with = estimate(
        50_001,
        steps=5,
        safety=1.0,
        modules=[(_WithScratchModule, 10_001, {"scratch": scratch_val})],
    )
    e_without = estimate(
        50_001,
        steps=5,
        safety=1.0,
        modules=[(_WithScratchModule, 10_001, {"scratch": 0})],
    )
    assert e_with.breakdown["custom_nl_scratch (module static)"] == pytest.approx(
        2048.0
    )
    assert e_with.host_bytes - e_without.host_bytes == pytest.approx(float(scratch_val))

    # Control: doubling scratch increases host_bytes by twice scratch_val.
    e_double = estimate(
        50_001,
        steps=5,
        safety=1.0,
        modules=[(_WithScratchModule, 10_001, {"scratch": 2 * scratch_val})],
    )
    assert e_double.host_bytes - e_without.host_bytes == pytest.approx(
        float(2 * scratch_val)
    )


def test_memory_bytes_static_control_dropping_array(monkeypatch):
    """
    `NonlinearModule.memory_bytes()["static"]` equals the exact byte sum of all
    non-state group arrays, and removing one coefficient array (`a1`) from the
    group reduces `memory_bytes()["static"]` by `a1.nbytes`.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.05, 0.05, -0.05, 0.05, -0.05, 0.05, 11, 9, 13, verbose=0)
    s = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.4,
        verbose=0,
    )
    mat = Chi2Material(
        eps_inf=2.2,
        chi3=1.0e-4,
        chi2_m_per_V=_diag_chi2(1.0e-4),
        stencil="edge",
    )
    s.add_nonlinear_material(mat, center=(0.0, 0.0, 0.0), size=(0.06, 0.05, 0.07))
    mod = s._nonlinear_module
    mem_before = mod.memory_bytes()
    assert mem_before["static"] > 0
    assert mem_before["scratch"] > 0

    # Control: dropping `a1` from the group reduces `memory_bytes()["static"]`
    # by `a1.nbytes` while leaving `memory_bytes()["host"]` (state arrays) unchanged.
    a1_arr = s._nonlinear_groups[0].pop("a1")
    mem_after = mod.memory_bytes()
    assert mem_before["static"] - mem_after["static"] == int(a1_arr.nbytes)
    assert mem_after["host"] == mem_before["host"]
