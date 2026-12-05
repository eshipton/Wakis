# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone C-M2b-B tests for the raised-cosine CPML taper of ``chi^(2)`` and
``chi^(3)`` nonlinear weights:

a. Two-axis CPML (``x`` and ``z``) with a non-uniform ``z`` grid near both
   entrances: ``nl_weight / weight`` on electric edges and ``_cpml_taper_cells``
   on primary cells equal the product of per-face raised cosines computed from
   coordinates; ``restrict``, ``state``, and ``memory_bytes`` carry
   ``nl_weight`` as a static array.
b. ``cpml_taper_cells=0`` sets ``nl_weight = None`` on every group and produces
   a 300-step driven field and energy bitwise identical to bypassing the taper
   machinery (control: default 20-cell taper differs).
c. Without CPML (PEC box), every group has ``nl_weight is None`` and a 100-step
   run is bitwise identical between ``cpml_taper_cells=0`` and
   ``cpml_taper_cells=7`` (control: scaling ``nl_weight`` changes the field).
d. Under MPI (``mpiexec -n 2`` and ``-n 3``), a crystal spanning the ``z`` CPML
   taper and a second box in the upper slab match the serial run within
   ``1e-12`` relative after 200 steps.
e. In the T12 plane-wave SHG reflection geometry, ``R(2w)`` for taper lengths
   ``0``, ``10``, and ``20`` cells decreases strictly monotonically with
   ``R_20 < 0.25 * R_0``.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0

import wakis
from wakis.chi2 import Chi2Material
from wakis.dispersive import DispersiveMaterial, Lorentz
from wakis.nonlinear import DEFAULT_CPML_TAPER_CELLS, KerrMaterial
from wakis.sources import CurrentSource, GaussianSource

try:
    from mpi4py import MPI

    MPI_SIZE = MPI.COMM_WORLD.Get_size()
    MPI_RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:  # pragma: no cover
    MPI = None
    MPI_SIZE = 1
    MPI_RANK = 0

needs_mpi = pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")
serial_only = pytest.mark.skipif(MPI_SIZE > 1, reason="serial test")


def _diag_chi2(xxx: float, yyy: float = 0.0, zzz: float = 0.0) -> np.ndarray:
    t = np.zeros((3, 3, 3), dtype=float)
    t[0, 0, 0] = xxx
    t[1, 1, 1] = yyy
    t[2, 2, 2] = zzz
    return t


def _face_raised_cosine(
    coord: np.ndarray, nodes: np.ndarray, n_pml: int, n_cells: int, side: str
) -> np.ndarray:
    """Reference per-face raised-cosine taper evaluated directly from 1-D coordinates [m]."""
    if side == "low":
        dist = coord - nodes[n_pml]
        h = float(nodes[n_pml + 1] - nodes[n_pml])
    else:
        dist = nodes[-1 - n_pml] - coord
        h = float(nodes[-1 - n_pml] - nodes[-2 - n_pml])
    tol = 1e-6 * h
    if n_cells == 0:
        return np.where(dist >= -tol, 1.0, 0.0)
    ell = n_cells * h
    return np.where(
        dist >= ell - tol,
        1.0,
        np.where(dist <= tol, 0.0, 0.5 * (1.0 - np.cos(np.pi * dist / ell))),
    )


@serial_only
def test_two_axis_cpml_nonuniform_z_taper_profile(monkeypatch):
    """
    With CPML active on both `x` and `z` and a non-uniform `z` mesh whose
    boundary, low-entrance, and high-entrance cell widths all differ,
    `nl_weight / weight` equals the product of the four per-face raised-cosine
    factors computed from edge sample coordinates. Also checks `_cpml_taper_cells`,
    `NonlinearModule.restrict`, `state`, `memory_bytes`, and `nonlinear_field_energy`.
    Controls: dropping the `x`-axis factor (or using `min` instead of the product)
    or using `z[1] - z[0]` in place of the entrance cell width fails by > 1e-2.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    n_pml = 3
    n_taper = 5

    # Non-power-of-two node counts: Nx = 19, Ny = 5, Nz = 23 (18 x 4 x 22 cells)
    x_nodes = np.linspace(-0.09, 0.09, 19)
    y_nodes = np.linspace(-0.02, 0.02, 5)
    # Non-uniform z spacing: PML cells have width 0.005 m, low entrance physical
    # cell has width 0.012 m, interior cells vary smoothly, high entrance physical
    # cell has width 0.017 m, high PML cells have width 0.006 m.
    dz_cells = np.array(
        [0.005, 0.005, 0.005]
        + [0.012, 0.011, 0.013, 0.010, 0.014, 0.012, 0.015, 0.013]
        + [0.014, 0.016, 0.015, 0.018, 0.016, 0.015, 0.014, 0.017]
        + [0.006, 0.006, 0.006],
        dtype=float,
    )
    assert dz_cells.size == 22  # Nz = 23 nodes (non-power-of-two)
    z_nodes = np.concatenate([[0.0], np.cumsum(dz_cells)])

    grid = wakis.GridFIT3D(x=x_nodes, y=y_nodes, z=z_nodes, verbose=0)
    s = wakis.SolverFIT3D(
        grid,
        bc_low=["cpml", "periodic", "cpml"],
        bc_high=["cpml", "periodic", "cpml"],
        n_pml=n_pml,
        cfln=0.4,
        bg=[1.5, 1.0, 0.0],
        verbose=0,
    )

    mat = Chi2Material(
        eps_inf=2.25,
        chi3=2.0e-3,
        chi2_m_per_V=_diag_chi2(1.5e-3, -1.0e-3, 1.2e-3),
        stencil="edge",
        cpml_taper_cells=n_taper,
    )
    # Box covers all x and z but only y in [-0.01, 0.01] so y-boundary edges have weight = 0.5
    center = (0.0, 0.0, 0.5 * (z_nodes[0] + z_nodes[-1]))
    size = (x_nodes[-1] - x_nodes[0], 0.02, z_nodes[-1] - z_nodes[0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s.add_nonlinear_material(mat, center=center, size=size)

    nl_groups = [
        g
        for g in s._nonlinear_groups
        if g["material"].chi3_eff != 0.0 or g.get("chi2_aaa") is not None
    ]
    assert len(nl_groups) == 1
    g = nl_groups[0]
    rows = np.asarray(g["idx_host"], dtype=np.int64)
    w = np.asarray(g["weight"], dtype=float)
    wn = np.asarray(g["nl_weight"], dtype=float)
    assert np.any(np.isclose(w, 0.5)) and np.any(np.isclose(w, 1.0))

    # Independent coordinate evaluation of the 4 CPML faces (x low/high, z low/high)
    comp = rows // s.N
    flat = rows % s.N
    ix = flat % s.Nx
    iy = (flat // s.Nx) % s.Ny
    iz = flat // (s.Nx * s.Ny)
    x_mid = 0.5 * (x_nodes[:-1] + x_nodes[1:])
    y_mid = 0.5 * (y_nodes[:-1] + y_nodes[1:])
    z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    cx = np.where(comp == 0, x_mid[np.minimum(ix, len(x_mid) - 1)], x_nodes[ix])
    cy = np.where(comp == 1, y_mid[np.minimum(iy, len(y_mid) - 1)], y_nodes[iy])
    cz = np.where(comp == 2, z_mid[np.minimum(iz, len(z_mid) - 1)], z_nodes[iz])

    tx_lo = _face_raised_cosine(cx, x_nodes, n_pml, n_taper, "low")
    tx_hi = _face_raised_cosine(cx, x_nodes, n_pml, n_taper, "high")
    tz_lo = _face_raised_cosine(cz, z_nodes, n_pml, n_taper, "low")
    tz_hi = _face_raised_cosine(cz, z_nodes, n_pml, n_taper, "high")
    t_ref = tx_lo * tx_hi * tz_lo * tz_hi

    ratio = wn / w
    assert np.allclose(ratio, t_ref, rtol=0.0, atol=1e-14)
    assert np.allclose(
        s._cpml_taper_points((cx, cy, cz), n_taper), t_ref, rtol=0.0, atol=1e-14
    )

    # Check warning message count matches exact number of rows with t < 1
    taper_msgs = [
        str(w_rec.message) for w_rec in rec if "CPML taper" in str(w_rec.message)
    ]
    assert len(taper_msgs) == 1
    m_warn = re.fullmatch(
        rf"(\d+) nonlinear edges lie in the {n_taper}-cell CPML taper: "
        r"their chi2 and chi3 weights ramp to zero at the CPML entrance \(raised cosine\)\.",
        taper_msgs[0],
    )
    assert m_warn is not None
    assert int(m_warn.group(1)) == int(np.count_nonzero(t_ref < 1.0)) > 0

    # Corner edges where both x and z tapers are strictly in (0, 1)
    both_tapered = (
        (tx_lo * tx_hi > 0.0)
        & (tx_lo * tx_hi < 1.0)
        & (tz_lo * tz_hi > 0.0)
        & (tz_lo * tz_hi < 1.0)
    )
    assert np.any(both_tapered)
    # Control 1: using min(t_x, t_z) or z-only taper instead of the product fails by > 1e-2
    t_min_bad = np.minimum(tx_lo * tx_hi, tz_lo * tz_hi)
    assert np.max(np.abs(ratio[both_tapered] - t_min_bad[both_tapered])) > 1e-2
    assert np.max(np.abs(ratio[both_tapered] - (tz_lo * tz_hi)[both_tapered])) > 1e-2

    # Control 2: using the boundary cell width z[1] - z[0] instead of entrance cell width fails by > 1e-2
    ell_wrong = n_taper * float(z_nodes[1] - z_nodes[0])
    dist_zlo = cz - z_nodes[n_pml]
    tz_lo_wrong = np.clip(
        0.5 * (1.0 - np.cos(np.pi * np.clip(dist_zlo / ell_wrong, 0.0, 1.0))), 0.0, 1.0
    )
    t_wrong_h = tx_lo * tx_hi * tz_lo_wrong * tz_hi
    assert np.max(np.abs(ratio - t_wrong_h)) > 1e-2

    # Check _cpml_taper_cells at primary cell centres
    ci, cj, ck = np.meshgrid(
        np.arange(s.Nx - 1), np.arange(s.Ny - 1), np.arange(s.Nz - 1), indexing="ij"
    )
    cells_flat = (ci + s.Nx * cj + s.Nx * s.Ny * ck).ravel()
    cells_ijk = np.column_stack([ci.ravel(), cj.ravel(), ck.ravel()])
    tc_flat = s._cpml_taper_cells(cells_flat, n_taper)
    tc_ijk = s._cpml_taper_cells(cells_ijk, n_taper)
    cx_c = x_mid[ci.ravel()]
    cz_c = z_mid[ck.ravel()]
    tc_ref = (
        _face_raised_cosine(cx_c, x_nodes, n_pml, n_taper, "low")
        * _face_raised_cosine(cx_c, x_nodes, n_pml, n_taper, "high")
        * _face_raised_cosine(cz_c, z_nodes, n_pml, n_taper, "low")
        * _face_raised_cosine(cz_c, z_nodes, n_pml, n_taper, "high")
    )
    assert np.allclose(tc_flat, tc_ref, rtol=0.0, atol=1e-14)
    assert np.array_equal(tc_flat, tc_ijk)

    # Check nonlinear_field_energy uses nl_weight for chi2/chi3 terms and keeps eps_e linear term
    rng = np.random.default_rng(3)
    s.E.array[:] = 10.0 * rng.uniform(-1.0, 1.0, s.E.array.size)
    e_taper = float(s.nonlinear_field_energy())
    saved_nl_w = g["nl_weight"]
    g["nl_weight"] = None
    e_untapered = float(s.nonlinear_field_energy())
    g["nl_weight"] = saved_nl_w
    assert abs(e_taper - e_untapered) > 1e-4 * abs(e_taper - float(s.field_energy()))

    # Check NonlinearModule.state, memory_bytes, and restrict carry nl_weight as static
    mod = next(m for m in s.step_registry.modules() if m.name == "nonlinear")
    assert all(v is not g["nl_weight"] for v in mod.state().values())
    mem_before = mod.memory_bytes()["static"]
    g["nl_weight"] = None
    mem_without = mod.memory_bytes()["static"]
    g["nl_weight"] = saved_nl_w
    assert mem_before - mem_without == saved_nl_w.nbytes

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.add_dispersive_material(
            DispersiveMaterial(eps_inf=2.0, poles=[Lorentz(0.2, 2.0e10, 1.0e9)]),
            center=(0.0, 0.0, z_nodes[n_pml + 1]),
            size=(0.04, 0.02, 0.03),
        )
    assert g["nl_weight"].shape == g["weight"].shape
    assert g["idx_host"].size < rows.size


@serial_only
@pytest.mark.parametrize("composer", ["registry", "legacy"])
def test_cpml_taper_zero_bitwise_equals_bypass(monkeypatch, composer):
    """
    With `cpml_taper_cells=0`, every group dictionary has `nl_weight is None`
    and 300 driven steps produce an electric field and nonlinear energy bitwise
    identical to a run where the taper machinery is bypassed (`_cpml_taper_rows`
    returning all ones). Control: the default 20-cell taper modifies `E` and
    `nonlinear_field_energy()`.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    # 5 x 5 x 35 primal nodes (4 x 4 x 34 cells, non-power-of-two), n_pml = 5
    dz = 1.0e-2
    dt = 1.2e-11
    n_steps = 300

    def _run(mode: str):
        grid = wakis.GridFIT3D(
            0.0, 4 * dz, 0.0, 4 * dz, 0.0, 34 * dz, 5, 5, 35, verbose=0
        )
        s = wakis.SolverFIT3D(
            grid,
            dt=dt,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=5,
            bg=[2.25, 1.0, 0.0],
            verbose=0,
        )
        if mode == "bypass":
            s._cpml_taper_rows = lambda idx, n_cells, **kw: np.ones(
                len(idx), dtype=np.float64
            )
            taper_arg = DEFAULT_CPML_TAPER_CELLS
        elif mode == "zero":
            taper_arg = 0
        else:
            taper_arg = None

        mat = Chi2Material(
            eps_inf=2.25,
            chi3=5.0e-3,
            chi2_m_per_V=_diag_chi2(8.0e-3),
            f_R=0.15,
            omega_R=2.0 * np.pi * 4.0e9,
            gamma_R=2.0 * np.pi * 5.0e8,
            poles=[Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 6.0e9, gamma=2.0e8)],
            stencil="edge",
            cpml_taper_cells=taper_arg,
        )
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            s.add_nonlinear_material(mat, center=None, size=None)
        taper_warns = [w for w in rec if "CPML taper" in str(w.message)]

        for n in range(n_steps):
            t = n * dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, 40) / 40))
            s.J[0:4, 0:4, 17, "x"] = 25.0 * ramp * np.sin(2.0 * np.pi * 3.0e9 * t)
            s.one_step()
        return s, taper_warns

    s_zero, warns_zero = _run("zero")
    s_byp, warns_byp = _run("bypass")
    s_def, warns_def = _run("default")

    assert len(warns_zero) == 0 and len(warns_byp) == 0
    assert len(warns_def) == 1
    for g in s_zero._nonlinear_groups:
        assert g["nl_weight"] is None
    for g in s_byp._nonlinear_groups:
        assert g["nl_weight"] is None
    assert s_def._nonlinear_groups[0]["nl_weight"] is not None

    e_zero = s_zero.E.toarray()
    e_byp = s_byp.E.toarray()
    e_def = s_def.E.toarray()
    assert np.array_equal(e_zero, e_byp)
    assert float(s_zero.nonlinear_field_energy()) == float(
        s_byp.nonlinear_field_energy()
    )

    scale = float(np.max(np.abs(e_zero)))
    assert scale > 0.0
    assert float(np.max(np.abs(e_def - e_zero))) > 1e-4 * scale


@serial_only
@pytest.mark.parametrize("coupling", ["edge", "cell"])
def test_taper_only_where_material_reaches_cpml(monkeypatch, coupling):
    """
    The CPML taper applies only to faces whose CPML layer the material enters.
    A Kerr box ending about 4.7 cells before the z CPML entrances (inside the
    10-cell taper zone), or exactly at the upper entrance plane, keeps its full
    chi3 weight (no `nl_weight`, no taper warning); the same box extended into
    the upper CPML is tapered near the upper entrance only (Tutorial 6.11 ring regression: a ring 7 cells from the
    CPML lost 23 % of its Kerr shift when every face was tapered).
    """
    mat = KerrMaterial(eps_inf=2.0, chi3=1e-3, coupling=coupling, cpml_taper_cells=10)
    z_entrance = -0.42 + 35 * 0.84 / 41  # upper CPML entrance node (n_pml = 6 of 42 nodes)
    for z_hi, tapered in ((0.20, False), (z_entrance, False), (0.31, True)):
        s = _mpi_cpml_solver(monkeypatch, use_mpi=False)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            s.add_nonlinear_material(mat, center=(0.0, 0.0, 0.5 * (z_hi - 0.20)), size=(0.1, 0.1, z_hi + 0.20))
        msgs = [str(w.message) for w in rec if "CPML taper" in str(w.message)]
        groups = [g for g in s._nonlinear_groups if g["material"].chi3_eff != 0.0]
        assert groups
        if coupling == "edge":
            has_taper = any(g.get("nl_weight") is not None for g in groups)
        else:
            has_taper = bool(msgs)
        assert has_taper == tapered, (z_hi, msgs)
        assert bool(msgs) == tapered
        if tapered and coupling == "edge":
            g = next(g for g in groups if g.get("nl_weight") is not None)
            rows = np.asarray(g["idx_host"], dtype=np.int64)
            k = (rows % s.N) // (s.Nx * s.Ny)
            ratio = np.asarray(g["nl_weight"]) / np.asarray(g["weight"])
            # lower part (z < 0, far from the reached upper face) is untouched
            assert np.all(ratio[np.asarray(s.z)[k] < 0.0] == 1.0)
            assert np.any(ratio < 1.0)


@serial_only
def test_pec_box_no_cpml_bitwise_unchanged(monkeypatch):
    """
    Without CPML (PEC box), every group has `nl_weight is None` and a 100-step
    run with `cpml_taper_cells=7` is bitwise identical to `cpml_taper_cells=0`
    across both edge-coupled `Chi2Material` and cell-coupled `KerrMaterial`
    groups. Controls: setting `chi2 = chi3 = 0` or artificially scaling
    `nl_weight` changes the 100-step field by > 1e-3 relative.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    n_steps = 100

    def _run_pec(taper_cells: int, scale_nl: float = 1.0, force_taper: bool = False):
        # 7 x 5 x 19 primal nodes (6 x 4 x 18 cells, non-power-of-two)
        grid = wakis.GridFIT3D(
            -0.06, 0.06, -0.04, 0.04, -0.18, 0.18, 7, 5, 19, verbose=0
        )
        s = wakis.SolverFIT3D(
            grid,
            bc_low=["pec"] * 3,
            bc_high=["pec"] * 3,
            cfln=0.4,
            bg=[2.0, 1.0, 0.0],
            verbose=0,
        )
        mat_chi2 = Chi2Material(
            eps_inf=2.0,
            chi3=scale_nl * 4.0e-3,
            chi2_m_per_V=_diag_chi2(
                scale_nl * 6.0e-3, -scale_nl * 3.0e-3, scale_nl * 2.0e-3
            ),
            stencil="edge",
            cpml_taper_cells=taper_cells,
        )
        mat_kerr = KerrMaterial(
            eps_inf=2.1,
            chi3=scale_nl * 5.0e-3,
            f_R=0.2,
            omega_R=2.0 * np.pi * 2.0e9,
            gamma_R=2.0 * np.pi * 3.0e8,
            coupling="cell",
            method="explicit_ade",
            cpml_taper_cells=taper_cells,
        )
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            s.add_nonlinear_material(
                mat_chi2, center=(0.0, 0.0, -0.06), size=(0.08, 0.06, 0.12)
            )
            s.add_nonlinear_material(
                mat_kerr, center=(0.0, 0.0, 0.08), size=(0.08, 0.06, 0.10)
            )
        assert not [w for w in rec if "CPML taper" in str(w.message)]
        for g in s._nonlinear_groups:
            assert g["nl_weight"] is None
            if force_taper:
                g["nl_weight"] = 0.5 * g["weight"]

        rng = np.random.default_rng(3)
        s.E.array[:] = 5.0 * rng.uniform(-1.0, 1.0, s.E.array.size)
        for _ in range(n_steps):
            s.one_step()
        return s.E.toarray().copy(), float(s.nonlinear_field_energy())

    e_0, w_0 = _run_pec(0)
    e_7, w_7 = _run_pec(7)
    e_lin, _ = _run_pec(0, scale_nl=0.0)
    e_forced, w_forced = _run_pec(7, force_taper=True)

    assert np.array_equal(e_0, e_7)
    assert w_0 == w_7
    scale = float(np.max(np.abs(e_0)))
    assert scale > 0.0
    assert float(np.max(np.abs(e_0 - e_lin))) > 1e-3 * scale
    assert float(np.max(np.abs(e_0 - e_forced))) > 1e-3 * scale
    assert abs(w_0 - w_forced) > 1e-6 * abs(w_0)


# z nodes of the MPI CPML case: 42 (divides 1, 2, 3 ranks), else 48 (divides 4)
_MPI_CPML_NZ = 42 if 42 % MPI_SIZE == 0 else 48
_MPI_CPML_ZMAX = 0.42 if _MPI_CPML_NZ == 42 else 0.5 * 47 * 0.84 / 41  # [m], dz = 0.84/41 m


def _mpi_cpml_solver(monkeypatch, use_mpi: bool, dt: float | None = None):
    """5 x 5 x 42 nodes on z in [-0.42, 0.42] m (48 nodes on 4 ranks, same dz), CPML in z."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    kw = {"use_mpi": True} if use_mpi else {}
    zmax = _MPI_CPML_ZMAX
    grid = wakis.GridFIT3D(
        -0.05, 0.05, -0.05, 0.05, -zmax, zmax, 5, 5, _MPI_CPML_NZ, verbose=0, **kw
    )
    return wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=6,
        dt=dt,
        cfln=0.4,
        bg=[2.2, 1.0, 0.0],
        verbose=0,
        **kw,
    )


def _mpi_cpml_materials(emax: float, taper_cells: int = 10):
    eps = 2.2
    chi2 = 0.01 * eps / (2.0 * emax)
    chi3 = 0.01 * eps / (3.0 * emax**2)
    crystal = Chi2Material(
        eps_inf=eps,
        chi3=chi3,
        chi2_m_per_V=_diag_chi2(chi2, -0.6 * chi2, 0.4 * chi2),
        poles=[Lorentz(delta_eps=0.3, omega_0=2.0 * np.pi * 1.8e9, gamma=4.0e8)],
        stencil="edge",
        cpml_taper_cells=taper_cells,
    )
    kerr_top = KerrMaterial(
        eps_inf=2.0,
        chi3=chi3,
        f_R=0.2,
        omega_R=2.0 * np.pi * 1.5e9,
        gamma_R=2.0 * np.pi * 3.0e8,
        coupling="cell",
        cpml_taper_cells=taper_cells,
    )
    return [
        (crystal, None, None),
        (kerr_top, (0.0, 0.0, _MPI_CPML_ZMAX - 0.18), (0.06, 0.06, 0.14)),
    ]


def _mpi_pulse():
    return CurrentSource(
        GaussianSource(frequency=1.8e9, fwidth=1.2e9),
        component="x",
        center=(0.0, 0.0, -0.10),
    )


@needs_mpi
def test_mpi_cpml_taper_equals_serial(monkeypatch):
    """
    Under MPI (`mpiexec -n 2` and `-n 3`), a `Chi2Material` crystal spanning the
    domain and its `z` CPML tapers plus a `KerrMaterial` box in the upper `z`
    CPML taper match the serial run within `1e-12` relative after 200 steps,
    with identical group structure (`nl_weight` present on every rank) and
    `nonlinear_field_energy()` within `1e-12` relative. Control: `cpml_taper_cells=0`
    differs from `cpml_taper_cells=10` by > 1e-5 relative.
    """
    n_steps = 200
    probe = _mpi_cpml_solver(monkeypatch, use_mpi=False)
    dt = float(probe.dt)
    probe.emsolve(n_steps, source=_mpi_pulse())
    emax = float(np.max(np.abs(probe.E.toarray())))

    s_mpi = _mpi_cpml_solver(monkeypatch, use_mpi=True, dt=dt)
    with warnings.catch_warnings(record=True) as rec_mpi:
        warnings.simplefilter("always")
        for mat, center, size in _mpi_cpml_materials(emax, taper_cells=10):
            s_mpi.add_nonlinear_material(mat, center=center, size=size)
    taper_msgs_mpi = [str(w.message) for w in rec_mpi if "CPML taper" in str(w.message)]
    assert len(taper_msgs_mpi) == 2
    # Every rank gets an array nl_weight on the nonlinear groups (even if rank 0 holds 0 rows of kerr_top)
    assert s_mpi._nonlinear_groups[0]["nl_weight"] is not None
    assert s_mpi._nonlinear_groups[2]["nl_weight"] is not None

    s_mpi.emsolve(n_steps, source=_mpi_pulse())
    w_mpi = float(s_mpi.nonlinear_field_energy())
    e_mpi = s_mpi.mpi_gather_asField("E")
    if MPI_RANK != 0:
        return

    s_ser = _mpi_cpml_solver(monkeypatch, use_mpi=False, dt=dt)
    with warnings.catch_warnings(record=True) as rec_ser:
        warnings.simplefilter("always")
        for mat, center, size in _mpi_cpml_materials(emax, taper_cells=10):
            s_ser.add_nonlinear_material(mat, center=center, size=size)
    taper_msgs_ser = [str(w.message) for w in rec_ser if "CPML taper" in str(w.message)]
    assert taper_msgs_mpi == taper_msgs_ser
    s_ser.emsolve(n_steps, source=_mpi_pulse())
    w_ser = float(s_ser.nonlinear_field_energy())

    s_hard = _mpi_cpml_solver(monkeypatch, use_mpi=False, dt=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mat, center, size in _mpi_cpml_materials(emax, taper_cells=0):
            s_hard.add_nonlinear_material(mat, center=center, size=size)
    s_hard.emsolve(n_steps, source=_mpi_pulse())

    a = e_mpi.toarray()
    b = s_ser.E.toarray()
    c = s_hard.E.toarray()
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(a - b))) <= 1e-12 * max_b
    assert abs(w_mpi - w_ser) <= 1e-12 * abs(w_ser)
    assert float(np.max(np.abs(b - c))) > 1e-5 * max_b


# ---------------------------------------------------------------------------
# Item (e): 1-D check of the derivation in the T12 geometry (taper 0, 10, 20)
# ---------------------------------------------------------------------------

_F0 = 200.0e12
_EPS = 2.25
_SPP = 120
_CPW1 = 40


def _t12_solver(n_cells_z: int, monkeypatch, n_pml: int = 10):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    dz = c_light / (_F0 * np.sqrt(_EPS) * _CPW1)
    dt = 1.0 / (_F0 * _SPP)
    grid = wakis.GridFIT3D(
        0.0, 2 * dz, 0.0, 2 * dz, 0.0, n_cells_z * dz, 3, 3, n_cells_z + 1, verbose=0
    )
    s = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=n_pml,
        bg=[_EPS, 1.0, 0.0],
        verbose=0,
    )
    return s, dz, dt


def _lockin(series: np.ndarray, n0: int, n_win: int, harmonic: int) -> complex:
    n = np.arange(n0, n0 + n_win)
    return complex(
        (2.0 / n_win)
        * np.sum(series[n0 : n0 + n_win] * np.exp(-2j * np.pi * harmonic * n / _SPP))
    )


@serial_only
def test_t12_reflection_monotonic_in_taper_length(monkeypatch, record_property):
    """
    In the T12 geometry, the reflected second-harmonic amplitude ratio `R(2w)`
    at taper lengths `0`, `10`, and `20` cells decreases strictly monotonically
    (`R_0 > R_10 > R_20 > 0`) and the 20-cell value is below `1/4` of the
    0-cell hard-clip value. Control: the forward second harmonic at the CPML
    entrance exceeds `1e-3` of the fundamental.
    """
    n_short, n_long = 150, 450
    k_s, k_p, k_c = 40, 80, 135
    n_ramp, n0, n_win = 3 * _SPP, 1000, 8 * _SPP
    n_tot = n0 + n_win
    e_amp = 1.0
    chi2 = 0.01 * _EPS / (2.0 * e_amp)
    chi3 = 0.01 * _EPS / (3.0 * e_amp**2)

    def _run_trace(n_cells_z: int, taper_cells: int):
        s, dz, dt = _t12_solver(n_cells_z, monkeypatch)
        mat = Chi2Material(
            eps_inf=_EPS,
            chi3=chi3,
            chi2_m_per_V=_diag_chi2(chi2),
            stencil="edge",
            cpml_taper_cells=taper_cells,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.add_nonlinear_material(mat, center=None, size=None)
        j_amp = 2.0 * e_amp / (dz * np.sqrt(mu_0 / (epsilon_0 * _EPS)))
        p = np.zeros(n_tot)
        cc = np.zeros(n_tot)
        for n in range(n_tot):
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, n_ramp) / n_ramp))
            s.J[0:2, 0:2, k_s, "x"] = j_amp * ramp * np.sin(2.0 * np.pi * _F0 * n * dt)
            s.one_step()
            p[n] = float(s.E[1, 1, k_p, "x"])
            cc[n] = float(s.E[1, 1, k_c, "x"])
        return p, cc

    r2_by_taper = {}
    for taper in (0, 10, 20):
        p_short, _ = _run_trace(n_short, taper)
        p_long, cc_long = _run_trace(n_long, taper)
        a1_ref = abs(_lockin(cc_long, n0, n_win, 1))
        a2_ref = abs(_lockin(cc_long, n0, n_win, 2))
        assert a2_ref > 1e-3 * a1_ref
        d = p_short - p_long
        r2 = abs(_lockin(d, n0, n_win, 2)) / a2_ref
        r2_by_taper[taper] = float(r2)
        record_property(f"R_2w_taper_{taper}", float(r2))
        print(f"T12 R(2w) [cpml_taper_cells={taper}]: {r2:.6e}")

    assert r2_by_taper[0] > r2_by_taper[10] > r2_by_taper[20] > 0.0
    assert r2_by_taper[20] < 0.25 * r2_by_taper[0]
