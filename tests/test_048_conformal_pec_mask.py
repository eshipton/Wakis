"""
Conformal PEC STL solids in a non-PEC background: the conformal metrics, not
the legacy cell mask, decide which E edges carry field.

`SolverFIT3D._apply_stl_materials` zeroes ``ieps`` on the lower-corner edges
of every cell with any node inside a PEC solid (a staircase thickened by up
to one cell towards -x, -y, -z). Before the fix, `conformal.apply_conformal_
materials` kept those zeros when no dielectric solid was present and the
background was not PEC, so edges with a positive open length stayed dead and
the conformal PEC converged at first order (TM010 of a tube: +2.0 % at 24
cells per radius, local orders 0.65-1.5) instead of second order.
"""

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c, epsilon_0

import wakis
from wakis.conformal import rectangle_sheet
from wakis.sources import CurrentSource, GaussianSource

H = 0.5e-3


def _edge_arrays(solver):
    """ieps and open length L per E edge, shape (3, Nx, Ny, Nz)."""
    shape = (solver.Nx, solver.Ny, solver.Nz)

    def split(a):
        a = np.asarray(a)
        return np.stack([a[i * solver.N : (i + 1) * solver.N].reshape(shape, order="F")
                         for i in range(3)])  # fmt: skip

    return split(solver.ieps.toarray()), split(solver.L.toarray())


def _wire_solver(conformal, dielectric=False, sheet=False):
    """PEC STL cylinder (radius 1.3 cells) on the z axis, PEC box walls."""
    x = H * np.arange(-8, 9)
    solids = {
        "w": pv.Cylinder(
            center=(0, 0, 0), radius=1.3 * H, height=6e-3, direction=(0, 0, 1),
            resolution=180,
        ).triangulate()
    }  # fmt: skip
    materials = {"w": "pec"}
    if dielectric:  # far from the wire: must not change the wire edges
        solids["d"] = pv.Cube(center=(2.6e-3, 2.6e-3, 0), x_length=1e-3,
                              y_length=1e-3, z_length=1e-3).triangulate()  # fmt: skip
        materials["d"] = [4.0, 1.0, 0.0]
    sheets = None
    if sheet:  # sheets alone also switch on the conformal PEC metrics
        sheets = {"s": rectangle_sheet((-3.0e-3, 3.0e-3, 0.0), (0.5e-3, 0.5e-3, 0.0))}
    grid = wakis.GridFIT3D(
        x=x, y=x.copy(), z=x.copy(), stl_solids=solids, stl_materials=materials,
        sheets=sheets, conformal=conformal, verbose=0,
    )  # fmt: skip
    return wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True, verbose=0
    )


@pytest.mark.parametrize(
    "conformal, dielectric, sheet",
    [
        ("pec", False, False),  # the affected path before the fix
        ("all", False, False),
        ("tensor", False, False),
        (False, False, True),  # sheets only: conformal PEC metrics as well
        ("pec", True, False),  # dielectric present (was already correct)
        ("all", True, False),
    ],
)
def test_open_edges_carry_field(conformal, dielectric, sheet):
    """
    Every edge with open length L > 0 near the wire has the background
    1/eps_0, every closed edge (L = 0) has ieps = 0, and the closed z edges
    of a cross-section are the 5 nodes inside the cylinder, centred on the
    axis (the legacy mask zeroes 12, centred at (-h/2, -h/2)).
    """
    solver = _wire_solver(conformal, dielectric, sheet)
    ieps, L = _edge_arrays(solver)
    near = np.zeros(L.shape, bool)
    near[:, 4:12, 4:12, 2:14] = True  # around the wire, away from the extras
    open_ = (L > 0) & near
    assert np.count_nonzero(open_) > 0
    assert np.count_nonzero(ieps[open_] == 0) == 0
    np.testing.assert_allclose(ieps[open_], 1 / epsilon_0, rtol=1e-12)
    assert np.all(ieps[L == 0] == 0)

    x = np.asarray(solver.grid.x)
    closed = np.argwhere(L[2, :, :, 8] == 0)
    assert len(closed) == 5
    centroid = x[closed].mean(axis=0)
    np.testing.assert_allclose(centroid, 0.0, atol=1e-9)


def test_nonconformal_mask_unchanged():
    """
    Without conformal metrics the staggered midpoint mask (primal_masks) is
    kept: 5 z edges of the cross-section are dead, centred on the axis, and
    the 4 partially cut x edges per slice whose midpoints lie inside the
    r = 1.3 H cylinder (r_mid = sqrt(1.25) H < 1.3 H < sqrt(2) H) are also
    zeroed (6 interior x edges dead vs 2 with L = 0 in conformal='pec').
    """
    solver = _wire_solver(False)
    ieps, _ = _edge_arrays(solver)
    x = np.asarray(solver.grid.x)
    dead = np.argwhere(ieps[2, :, :, 8] == 0)
    assert len(dead) == 5
    np.testing.assert_allclose(x[dead].mean(axis=0), 0.0, atol=1e-9)
    dead_x = np.argwhere(ieps[0, :-1, :-1, 8] == 0)
    ieps_c, L_c = _edge_arrays(_wire_solver("pec"))
    closed_x = np.argwhere(ieps_c[0, :-1, :-1, 8] == 0)
    assert len(dead_x) == 6 and len(closed_x) == 2
    assert (
        np.count_nonzero((L_c[0, :-1, :-1, 8] > 0) & (ieps[0, :-1, :-1, 8] == 0)) == 4
    )


# ------------------------------------------------- TM010 of a PEC tube (STL)
TUBE_A = 0.01
X01 = 2.404825557695773  # first zero of J0
TUBE_CENTER = np.array([0.00037, -0.00023])  # cuts the cells irregularly


class _Probe:
    def __init__(self, solver, point):
        coords = [solver.grid.x[:-1], solver.grid.y[:-1], solver.grid.z[:-1]]
        coords[2] = coords[2] + solver.grid.dz / 2
        self.index = (
            *(int(np.argmin(abs(q - p))) for q, p in zip(coords, point)),
            "z",
        )
        self.values = []

    def update(self, solver, t):
        self.values.append(float(solver.E[self.index]))


def _pencil(signal, dt, n_modes=16):
    """Frequencies and amplitudes of damped exponentials (matrix pencil)."""
    n = len(signal)
    Y = np.lib.stride_tricks.sliding_window_view(signal, n // 3 + 1)
    _, s, vh = np.linalg.svd(Y, full_matrices=False)
    m = min(n_modes, int(np.sum(s > 1e-9 * s[0])))
    v = vh[:m].T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    amp = np.linalg.lstsq(np.vander(z, n, increasing=True).T, signal, rcond=None)[0]
    return np.angle(z) / (2 * np.pi * dt), np.abs(amp)


def _tube_tm010_error(n, use_gpu=False):
    """
    Relative TM010 error of the hollow (radius a, n cells per radius) of a
    PEC STL tube in vacuum, two cells high between PEC walls (no z
    variation). Leapfrog time dispersion removed, so the error is spatial.
    """
    h = TUBE_A / n
    ncell = 2 * n + 6
    half = ncell * h / 2
    surf = (
        pv.CylinderStructured(
            radius=[TUBE_A, TUBE_A + 2 * h], height=10 * h,
            center=(*TUBE_CENTER, 0), direction=(0, 0, 1),
            theta_resolution=360, z_resolution=2,
        ).extract_surface().triangulate()
    )  # fmt: skip
    cx, cy = TUBE_CENTER
    grid = wakis.GridFIT3D(
        cx - half, cx + half, cy - half, cy + half, -h, h, ncell + 1, ncell + 1, 3,
        stl_solids={"tube": surf}, stl_materials={"tube": "pec"},
        conformal="pec", verbose=0,
    )  # fmt: skip
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True,
        use_gpu=use_gpu, verbose=0,
    )  # fmt: skip
    f0 = X01 * c / (2 * np.pi * TUBE_A)
    pulse = GaussianSource(frequency=f0, fwidth=0.25 * f0)
    src = CurrentSource(
        pulse,
        component="z",
        center=(*(TUBE_CENTER + np.array([0.13, 0.07]) * TUBE_A), 0),
    )
    probe = _Probe(solver, (*(TUBE_CENTER + np.array([-0.11, 0.17]) * TUBE_A), 0.0))
    Nt = int((pulse.end_time + 30 / f0) / solver.dt)
    solver.emsolve(Nt, source=src, monitors=[probe])
    start = int(np.ceil(pulse.end_time / solver.dt))
    step = max(1, int(1 / (6 * f0 * solver.dt)))
    f, amp = _pencil(np.array(probe.values[start::step]), step * solver.dt)
    keep = np.abs(f - f0) < 0.2 * f0
    f_res = f[keep][np.argmax(amp[keep])]
    f_space = 2 / solver.dt * np.sin(np.pi * f_res * solver.dt) / (2 * np.pi)
    return f_space / f0 - 1


def test_tube_tm010_second_order(use_gpu):
    """
    TM010 of a conformal PEC STL tube converges at second order: observed
    -2.32e-3 / -5.46e-4 at 8 / 16 cells per radius (order 2.09). With the
    legacy mask left in ieps the errors were +5.8e-2 / +2.8e-2 (order 1.05),
    worse than the plain staircase (+4.8e-2 / +2.2e-2).
    """
    e8, e16 = (_tube_tm010_error(n, use_gpu) for n in (8, 16))
    order = np.log(abs(e8) / abs(e16)) / np.log(2)
    assert order > 1.7, (e8, e16, order)
    assert abs(e16) < 1e-3, e16


# ------------------------------------------------------ exact adjoint (PEC only)
@pytest.mark.parametrize("bc", ["pec", "cpml"])
def test_pec_only_adjoint_dot_product(bc):
    """
    The PEC-only conformal path (background materials on the open edges,
    ieps = 0 on the closed ones) keeps the transposed step of
    `AdjointStepper` exact: <U x, y> = <x, U^T y> to float64 rounding.
    """
    from wakis.inverse import AdjointStepper

    grid = wakis.GridFIT3D(
        -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, 15, 13, 13,
        stl_solids={"ball": pv.Sphere(radius=0.043, center=(0.021, -0.013, 0.008))},
        stl_materials={"ball": "pec"}, conformal="pec", verbose=0,
    )  # fmt: skip
    solver = wakis.SolverFIT3D(
        grid, bc_low=[bc] * 3, bc_high=[bc] * 3, use_stl=True, n_pml=4, verbose=0
    )
    # the fixed path: open edges near the ball carry the background material
    ieps, L = _edge_arrays(solver)
    ieps, L = ieps[:, :-1, :-1, :-1], L[:, :-1, :-1, :-1]  # no ghost edges
    assert np.all(ieps[L > 0] > 0) and np.all(ieps[L == 0] == 0)
    solver.one_step()
    stepper = AdjointStepper(solver)
    rng = np.random.default_rng(2)
    keys = stepper.zero_state().keys()

    def random_state():
        return {
            k: rng.standard_normal(v.shape) for k, v in stepper.zero_state().items()
        }

    x = random_state()
    stepper.set_state(x)
    solver.one_step()
    ux = stepper.get_state()
    y = random_state()
    uty = stepper.step(y)
    lhs = sum(np.dot(ux[k], y[k]) for k in keys)
    rhs = sum(np.dot(x[k], uty[k]) for k in keys)
    scale = sum(np.abs(ux[k]) @ np.abs(y[k]) for k in keys)
    assert abs(lhs - rhs) < 1e-13 * scale


# ----------------------------------------------------------- MPI consistency
def _mpi_solver(use_mpi):
    """PEC-only conformal ball across the MPI slab interface (14 x 14 x 16 nodes, z rounded up to a multiple of the rank count)."""
    kw = {"use_mpi": True} if use_mpi else {}
    size = _mpi_ranks().COMM_WORLD.Get_size()
    grid = wakis.GridFIT3D(
        -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, 14, 14, -(-16 // size) * size,
        stl_solids={"ball": pv.Sphere(radius=0.043, center=(0.021, -0.013, 0.008))},
        stl_materials={"ball": "pec"}, conformal="pec", verbose=0, **kw,
    )  # fmt: skip
    return wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_stl=True, dt=2e-11,
        verbose=0, **kw,
    )  # fmt: skip


def _mpi_ranks():
    MPI = pytest.importorskip("mpi4py.MPI")
    if MPI.COMM_WORLD.Get_size() < 2:
        pytest.skip("needs mpiexec -n >= 2")
    return MPI


def test_pec_only_mpi_materials_match_serial():
    """
    On MPI slabs (each rank builds its own conformal geometry) the fixed
    PEC-only path gives every rank the serial ieps, sigma and open lengths
    on all its edges, ghost layers included, except the z edges of the high
    ghost layer (ranks below the last): their far node lies outside the slab,
    so the slab gives them open length 0 and ieps 0, as the global grid does
    for the z edges of its last node. That E layer is overwritten with the
    neighbour's owned values after every E update
    (`SolverFIT3D._mpi_communicate`), so those values never act on a field;
    the test pins them to 0. The count of unstable small faces (summed over
    the ranks) equals the serial one. Every rank reports before any rank asserts, so
    a mismatch on one rank fails all ranks instead of leaving the others
    waiting in a collective. Runs under ``mpiexec -n >= 2``.
    """
    MPI = _mpi_ranks()
    par, ser = _mpi_solver(True), _mpi_solver(False)
    g = par.grid
    off = g.rank * (g.NZ // g.size) - (1 if g.rank > 0 else 0)
    has_hi_ghost = g.rank < g.size - 1
    errors = []
    for name in ("ieps", "sigma", "L"):
        p = _edge_arrays_named(par, name)
        s = _edge_arrays_named(ser, name)[:, :, :, off : off + par.Nz].copy()
        if has_hi_ghost and name in ("ieps", "L"):
            n_nonzero = int(np.count_nonzero(p[2, :, :, -1]))
            if n_nonzero:
                errors.append(f"{name}: {n_nonzero} high-ghost z edges are not 0")
            s[2, :, :, -1] = 0.0
        try:
            np.testing.assert_allclose(p, s, rtol=1e-12, atol=0, err_msg=name)
        except AssertionError as exc:
            errors.append(str(exc))
    if par.conformal_unstable_faces != ser.conformal_unstable_faces:
        errors.append(
            f"unstable faces: MPI {par.conformal_unstable_faces}, "
            f"serial {ser.conformal_unstable_faces}"
        )
    failed = {r: e for r, e in enumerate(MPI.COMM_WORLD.allgather(errors)) if e}
    assert not failed, failed


def _edge_arrays_named(solver, name):
    a = np.asarray(getattr(solver, name).toarray())
    shape = (solver.Nx, solver.Ny, solver.Nz)
    return np.stack([a[i * solver.N : (i + 1) * solver.N].reshape(shape, order="F")
                     for i in range(3)])  # fmt: skip


def test_pec_only_mpi_fields_match_serial():
    """
    Point DFT of an MPI run equals the serial run on any number of ranks.
    The redistribution groups of small cut faces (an unstable face and its
    receivers, up to 2 cells apart in the face plane) of x and y faces
    extend along z and can straddle a slab face. Built on each slab alone
    they differed from serial and between the two ranks, so the global
    operator was not symmetric: on 3 ranks the run was unstable (field
    energy up by 1e21 in 3000 steps, point DFT 5.1e-1 off at 300 steps),
    on 4 ranks wrong (6.9e-2); 2 ranks happened to cut no group;
    each rank now builds its rows on a global window around its slab and
    takes the fluxes of faces owned by other ranks from them every step
    (`conformal._mpi_redistribution`, `conformal.ConformalHalo`).
    """
    MPI = _mpi_ranks()

    def run(use_mpi):
        solver = _mpi_solver(use_mpi)
        pulse = GaussianSource(frequency=1.5e9, fwidth=0.5e9)
        src = CurrentSource(pulse, component="z", center=(-0.05, 0.04, 0.0))
        f = np.linspace(1e9, 2e9, 5)
        point = wakis.DFTMonitor(f, components=["Ez"], center=(0.07, -0.05, 0.03))
        solver.emsolve(300, source=src, monitors=[point])
        Ez = point.get_field("Ez")[0].ravel()
        if use_mpi:
            Ez = MPI.COMM_WORLD.allreduce(Ez if Ez.size else np.zeros(f.size, complex))
        return Ez

    parallel = run(True)
    serial = run(False)  # every rank, so that all ranks report the same
    np.testing.assert_allclose(parallel, serial, rtol=1e-8,
                               atol=1e-8 * np.abs(serial).max())  # fmt: skip
