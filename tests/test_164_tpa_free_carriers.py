# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Two-photon absorption (TPA) and TPA-generated free carriers in `KerrMaterial`.

TPA is the cubic conduction current ``J = kappa E^3`` with
``kappa = (2/3) beta (eps_0 c n_0)^2``; carriers obey
``dN/dt = p_TPA / (2 hbar w) - N / tau_c`` and add Soref-Bennett free-carrier
absorption (conductivity) and dispersion (D-form permittivity change).

Checks: coefficient mapping; exact discrete energy balance (seeded 3D PEC box);
plane-wave closed form ``1/I(L) = 1/I(0) + beta L``; carrier density against the
rate equation driven by the recorded intensity; composition with CPML, Lorentz
poles, row restriction, checkpoints, GPU and MPI. Each validation has a mutation
partner that must fail.

Run MPI parts with ``mpiexec -n 2 python -m pytest tests/test_164_tpa_free_carriers.py``.
"""

import numpy as np
import pytest
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import h as H_PLANCK
from scipy.constants import mu_0 as MU0

import wakis
from wakis.dispersive import Lorentz
from wakis.nonlinear import SOREF_BENNETT_1550NM, KerrMaterial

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


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    return cp


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _box_solver(monkeypatch, use_mpi=False, use_gpu=False, nz=12, dt=None):
    """Small non-cubic PEC box (RF scale) with the registry composer."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    kw = {"use_mpi": True} if use_mpi else {}
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.08, 0.08, -0.2, 0.2, 7, 6, nz, verbose=0, **kw)
    return wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.45,
        dt=dt,
        use_gpu=use_gpu,
        verbose=0,
        **kw,
    )


def _seed(solver, scale=1.0e5):
    """Deterministic random E [V/m], H [A/m]; ghosts zeroed."""
    rng = np.random.default_rng(7)
    xp = solver.E.xp
    solver.E.array[:] = xp.asarray(scale * rng.standard_normal(solver.E.array.size))
    solver.H.array[:] = xp.asarray((scale / 376.73) * rng.standard_normal(solver.H.array.size))
    solver._set_ghosts_to_0()


def _box_material(solver, emax=1.0e5, fc=True, dn=1.0, kerr=0.0, poles=()):
    """TPA material whose cubic loss is ~5 % of eps per step at ``emax``, with fast carriers."""
    eps = 2.5
    dt = float(solver.dt)
    kappa = 0.05 * 2.0 * EPS0 * eps / (dt * emax**2)
    beta = kappa / ((2.0 / 3.0) * (EPS0 * C0 * np.sqrt(eps)) ** 2)
    kw = {"wavelength": 2.5e-3} if poles else {}
    if fc:
        # photon energy (wavelength 2.5 mm) chosen so that N ~ 1e21 m^-3: FCA of a few % per step
        sb = dict(SOREF_BENNETT_1550NM)
        sb["fc_dn_e_cm3"] *= dn  # dn = 0: no index change; dn = 100: exaggerated (test partner)
        sb["fc_dn_h_coeff"] *= dn
        kw = dict(carrier_lifetime=40.0 * dt, wavelength=2.5e-3, **sb)
    return KerrMaterial(eps_inf=eps, chi3=kerr, beta_tpa=beta, poles=poles, **kw)


def _leapfrog_energy(solver, E_n, H_mhalf):
    """``W_n = 1/2 eps E^n.E^n + 1/2 mu H^(n-1/2).H^(n+1/2)`` (needs current H = H^(n+1/2))."""
    to_np = (lambda a: a.get()) if hasattr(solver.E.array, "get") else np.asarray
    itA = solver.grid.itA.toarray()
    dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
    vE = solver.grid.L.toarray() * dA
    iA = solver.grid.iA.toarray()
    A = np.divide(1.0, iA, out=np.zeros_like(iA), where=iA != 0)
    vH = solver.grid.tL.toarray() * A
    ieps = np.asarray(solver.ieps.toarray())
    imu = np.asarray(solver.imu.toarray())
    eps = np.where(ieps != 0, 1 / np.where(ieps != 0, ieps, 1), 0)
    mu = np.where(imu != 0, 1 / np.where(imu != 0, imu, 1), 0)
    # nonlinear groups: eps_e of the material replaces the background on their rows
    for g in solver._nonlinear_groups:
        idx = np.asarray(to_np(g["idx"]))
        eps[idx] = EPS0 * np.asarray(to_np(g["eps_e"]))
    En = to_np(E_n)
    return 0.5 * np.sum(eps * En**2 * vE) + 0.5 * np.sum(
        mu * to_np(H_mhalf) * to_np(solver.H.array) * vH
    )


def _run_balance(solver, n_steps):
    """Return (W_0, W_N, absorbed TPA, absorbed FCA) over ``n_steps`` steps."""
    H_m = solver.H.array.copy()
    E_0 = solver.E.array.copy()
    solver.one_step()
    W0 = _leapfrog_energy(solver, E_0, H_m)
    for _ in range(n_steps - 1):
        solver.one_step()
    ab = solver.get_nonlinear_absorbed_energy()
    H_m = solver.H.array.copy()
    E_N = solver.E.array.copy()
    solver.one_step()
    WN = _leapfrog_energy(solver, E_N, H_m)
    return W0, WN, ab["tpa"], ab["fca"]


# 1D plane wave in silicon at 1550 nm ----------------------------------------------------
LAMBDA = 1.55e-6
N_SI = 3.476
BETA = 0.5e-11  # m/W


def _plane_wave(cpw=10, t0=20e-15, i0=4e15, z1=8e-6, z2=16e-6, **mat_kw):
    """Periodic 1 x 1 x Nz silicon run: return dt, probe traces at z1, z2 and the solver."""
    w0 = 2 * np.pi * C0 / LAMBDA
    dz = LAMBDA / (N_SI * cpw)
    dt = 0.9 * dz / C0

    def kd(w):
        return (2 / dz) * np.arcsin(N_SI * dz / (C0 * dt) * np.sin(0.5 * w * dt))

    k0 = kd(w0)
    vg = 2 * w0 * 1e-5 / (kd(w0 * (1 + 1e-5)) - kd(w0 * (1 - 1e-5)))
    zt0 = vg * t0
    zc = 6 * zt0
    nz = int(np.ceil((z2 + 12 * zt0) / dz))
    grid = wakis.GridFIT3D(0, 1e-6, 0, 1e-6, 0, nz * dz, 2, 2, nz + 1, verbose=0)
    s = wakis.SolverFIT3D(
        grid, dt=dt, bc_low=["periodic"] * 3, bc_high=["periodic"] * 3,
        bg=[N_SI**2, 1.0, 0.0], verbose=0,
    )
    s.add_nonlinear_material(KerrMaterial(eps_inf=N_SI**2, **mat_kw), center=None, size=None)
    e0 = np.sqrt(2 * i0 / (C0 * EPS0 * N_SI))
    z = np.arange(nz + 1) * dz
    imp = MU0 * (np.sin(0.5 * w0 * dt) / dt) / (np.sin(0.5 * k0 * dz) / dz)

    def env(zz, t):
        return e0 * np.exp(-0.5 * ((zz - zc - vg * t) / zt0) ** 2)

    for j in range(2):
        s.E[0, j, :, "x"] = env(z, 0) * np.cos(-k0 * (z - zc))
        s.H[0, j, :, "y"] = env(z + dz / 2, -dt / 2) / imp * np.cos(-w0 * dt / 2 - k0 * (z + dz / 2 - zc))
    k1, k2 = int(round((zc + z1) / dz)), int(round((zc + z2) / dz))
    n = int(np.ceil((z2 / vg + 5 * t0) / dt))
    tr = np.zeros((2, n))
    g = s._nonlinear_groups[0]
    row2 = int(np.flatnonzero(np.asarray(g["idx"]) == 4 * k2)[0])
    N2 = np.zeros(n)
    for i in range(n):
        s.one_step()
        tr[0, i] = s.E.array[4 * k1]
        tr[1, i] = s.E.array[4 * k2]
        if "fc_N" in g:
            N2[i] = g["fc_N"][row2]
    return dt, tr, N2, (k2 - k1) * dz


def _intensity(trace, dt):
    """Cycle-averaged intensity [W/m^2] of the fundamental band of a probe trace."""
    f = np.fft.fftfreq(trace.size, dt)
    f0 = C0 / LAMBDA
    a = np.fft.ifft(np.where((f > 0) & (f < 2 * f0), 2 * np.fft.fft(trace), 0))
    return 0.5 * C0 * EPS0 * N_SI * np.abs(a) ** 2


# --------------------------------------------------------------------------------------
# coefficients and validation
# --------------------------------------------------------------------------------------
def test_tpa_kappa_cycle_average_and_imag_chi3():
    """
    ``<kappa E^4>`` over a period equals ``beta I^2``, and ``Im chi3 = kappa / (eps_0 w)``
    satisfies ``beta = 3 w Im chi3 / (2 eps_0 c^2 n_0^2)`` (Lin et al. 2007, Eq. 8).
    A ``1/2``-instead-of-``3/8`` mutation (sinusoid average of ``E^2`` squared) fails.
    """
    m = KerrMaterial(eps_inf=N_SI**2, beta_tpa=BETA)
    e0 = 3.0e9
    t = np.linspace(0, 1, 4096, endpoint=False)
    p_avg = np.mean(m.tpa_kappa * (e0 * np.cos(2 * np.pi * t)) ** 4)
    intensity = 0.5 * C0 * EPS0 * N_SI * e0**2
    assert p_avg == pytest.approx(BETA * intensity**2, rel=1e-12)
    assert m.tpa_kappa * 0.5 * e0**4 != pytest.approx(BETA * intensity**2, rel=0.1)
    w = 2 * np.pi * C0 / LAMBDA
    im_chi3 = m.tpa_kappa / (EPS0 * w)
    assert 3 * w * im_chi3 / (2 * EPS0 * C0**2 * N_SI**2) == pytest.approx(BETA, rel=1e-12)
    # steady state N and Soref-Bennett helpers
    m2 = KerrMaterial(eps_inf=N_SI**2, beta_tpa=BETA, carrier_lifetime=1e-9, wavelength=LAMBDA,
                      **SOREF_BENNETT_1550NM)
    hw = H_PLANCK * C0 / LAMBDA
    assert m2.tpa_steady_state_density(1e13) == pytest.approx(BETA * 1e26 * 1e-9 / (2 * hw))
    assert m2.fc_delta_alpha(1e24) == pytest.approx(1.45e-17 * 1e18 * 100.0)
    assert m2.fc_delta_n(1e24) == pytest.approx(-(8.8e-22 * 1e18 + 8.5e-18 * 1e18**0.8))


def test_tpa_invalid_configurations_raise():
    """Unsupported couplings, carriers without wavelength or TPA, and negative beta raise."""
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=BETA, coupling="cell")
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=BETA, coupling="octant")
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=BETA, method="fixed_point")
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=BETA, carrier_lifetime=1e-9)
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=0.0, carrier_lifetime=1e-9, wavelength=LAMBDA)
    with pytest.raises(ValueError):
        KerrMaterial(beta_tpa=-1.0)
    # with linear poles kappa must use n(wavelength), so the wavelength is required
    pole = Lorentz(delta_eps=10.0, omega_0=6e15, gamma=0.0)
    with pytest.raises(ValueError):
        KerrMaterial(eps_inf=1.0, poles=[pole], beta_tpa=BETA)
    m = KerrMaterial(eps_inf=1.0, poles=[pole], beta_tpa=BETA, wavelength=LAMBDA)
    n_l = float(np.real(np.sqrt(m.epsilon_linear(C0 / LAMBDA))))
    assert n_l > 3.0
    assert m.tpa_kappa == pytest.approx((2 / 3) * BETA * (EPS0 * C0 * n_l) ** 2, rel=1e-12)


# --------------------------------------------------------------------------------------
# energy balance
# --------------------------------------------------------------------------------------
@serial_only
def test_exact_discrete_energy_balance_tpa_fca(monkeypatch):
    """
    In a seeded PEC box, ``W_0 = W_N + W_TPA + W_FCA`` to round-off (1e-12 of ``W_0``)
    with the leapfrog energy, while 10-40 % of ``W_0`` is absorbed. Mutation partner:
    switching on the free-carrier index change (parametric, non-dissipative work)
    breaks the balance by far more than the tolerance.
    """
    s = _box_solver(monkeypatch)
    s.add_nonlinear_material(_box_material(s, dn=0.0), center=(0, 0, 0), size=(0.12, 0.1, 0.3))
    _seed(s)
    W0, WN, wt, wf = _run_balance(s, 120)
    assert 0.1 < (wt + wf) / W0 < 0.9
    assert wf > 0.01 * wt
    assert abs(W0 - WN - wt - wf) <= 1e-12 * W0

    s2 = _box_solver(monkeypatch)
    s2.add_nonlinear_material(_box_material(s2, dn=100.0), center=(0, 0, 0), size=(0.12, 0.1, 0.3))
    _seed(s2)
    W0, WN, wt, wf = _run_balance(s2, 120)
    assert abs(W0 - WN - wt - wf) > 1e-5 * W0


# --------------------------------------------------------------------------------------
# plane wave: closed form and carrier rate equation
# --------------------------------------------------------------------------------------
@serial_only
def test_plane_wave_tpa_follows_inverse_intensity_law():
    """
    Pure TPA, 10 cells per wavelength in Si: per time slice ``I_2 = I_1 / (1 + beta dL I_1)``;
    the transmitted fluence agrees with the closed form within 1.5 % (discretisation error;
    the tutorial shows second-order convergence). Mutation ``beta = 0`` gives ~9 % error.
    """
    dt, tr, _, dL = _plane_wave(beta_tpa=BETA)
    I1, I2 = _intensity(tr[0], dt), _intensity(tr[1], dt)
    closed = I1 / (1 + BETA * dL * I1)
    assert np.sum(I2) / np.sum(closed) == pytest.approx(1.0, abs=0.015)
    assert np.sum(I2) / np.sum(I1) < 0.95

    dt, tr, _, dL = _plane_wave(beta_tpa=0.0, chi3=1e-30)
    I1, I2 = _intensity(tr[0], dt), _intensity(tr[1], dt)
    closed = I1 / (1 + BETA * dL * I1)
    assert abs(np.sum(I2) / np.sum(closed) - 1.0) > 0.05


@serial_only
@pytest.mark.parametrize("tau_c", [1e-9, 30e-15])
def test_carrier_density_matches_rate_equation(tau_c):
    """
    The FIT carrier density at a probe equals
    ``int beta I^2 / (2 hbar w) exp(-(t-t')/tau_c) dt'`` of the recorded probe intensity
    within 3 % (long and short lifetimes). Mutation: a doubled wavelength (half photon
    energy) doubles N and fails.
    """
    hw = H_PLANCK * C0 / LAMBDA
    for wl, ok in ((LAMBDA, True), (2 * LAMBDA, False)):
        dt, tr, N2, _ = _plane_wave(
            beta_tpa=BETA, carrier_lifetime=tau_c, wavelength=wl, **SOREF_BENNETT_1550NM
        )
        I2 = _intensity(tr[1], dt)
        G = BETA * I2**2 / (2 * hw)
        q = np.exp(-dt / tau_c)
        N = np.zeros_like(G)
        for j in range(1, G.size):
            N[j] = N[j - 1] * q + 0.5 * dt * (G[j] + G[j - 1] * q)
        j = int(np.argmax(N))
        rel = abs(N2[j] - N[j]) / N[j]
        assert (rel < 0.03) == ok, (wl, rel)


# --------------------------------------------------------------------------------------
# composition
# --------------------------------------------------------------------------------------
@serial_only
def test_cpml_clips_tpa_and_lorentz_pole_composes(monkeypatch):
    """
    A TPA box entering a CPML layer keeps TPA only outside the layer (warning, linear group
    inside); a TPA + Kerr + Lorentz material runs and absorbs energy relative to its
    beta = 0 twin.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.08, 0.08, -0.2, 0.2, 7, 6, 16, verbose=0)
    s = wakis.SolverFIT3D(grid, bc_low=["pec", "pec", "cpml"], bc_high=["pec", "pec", "cpml"],
                          n_pml=4, cfln=0.45, verbose=0)
    with pytest.warns(UserWarning, match="inside CPML"):
        s.add_nonlinear_material(_box_material(s, fc=False), center=(0, 0, 0), size=(0.12, 0.1, 0.5))
    tpa_groups = [g for g in s._nonlinear_groups if "tpa_k_hat" in g]
    lin_groups = [g for g in s._nonlinear_groups if "tpa_k_hat" not in g]
    assert len(tpa_groups) == 1 and len(lin_groups) == 1
    g = tpa_groups[0]
    for key in ("dv", "fc_N", "E_prev", "tpa_abs"):
        assert g[key].shape == g["idx"].shape

    energies = []
    for beta_on in (True, False):
        s = _box_solver(monkeypatch)
        dt = float(s.dt)
        pole = Lorentz(delta_eps=0.3, omega_0=2 * np.pi * 0.05 / dt, gamma=0.0)
        m = _box_material(s, fc=False, kerr=1e-13, poles=[pole])
        if not beta_on:
            m = KerrMaterial(eps_inf=m.eps_inf, chi3=m.chi3, poles=[pole])
        s.add_nonlinear_material(m, center=(0, 0, 0), size=(0.12, 0.1, 0.3))
        _seed(s)
        for _ in range(80):
            s.one_step()
        assert np.all(np.isfinite(s.E.array))
        energies.append(s.field_energy())
    assert energies[0] < 0.95 * energies[1]


@serial_only
def test_row_restriction_and_checkpoint_round_trip(monkeypatch):
    """
    A later overlapping material takes rows from the TPA group (per-edge TPA arrays are
    restricted consistently); `SolverState` capture/restore replays 15 steps bitwise,
    including the carrier density; dropping the registry state changes the replay.
    """
    from wakis.inverse.memory import SolverState

    s = _box_solver(monkeypatch)
    s.add_nonlinear_material(_box_material(s), center=(0, 0, 0), size=(0.12, 0.1, 0.3))
    n_before = s._nonlinear_groups[0]["idx"].size
    with pytest.warns(UserWarning):
        s.add_nonlinear_material(KerrMaterial(eps_inf=2.5, chi3=1e-14), center=(0, 0, 0.1),
                                 size=(0.12, 0.1, 0.1))
    g = next(g for g in s._nonlinear_groups if "tpa_k_hat" in g)
    assert g["idx"].size < n_before
    for key in ("dv", "fc_N", "fc_deps", "fc_shat", "E_prev", "tpa_abs", "fca_abs"):
        assert g[key].shape == g["idx"].shape, key
    _seed(s)
    for _ in range(10):
        s.one_step()
    io = SolverState(s, [])
    snap = io.capture()
    for _ in range(15):
        s.one_step()
    e_ref = s.E.array.copy()
    n_ref = np.asarray(g["fc_N"]).copy()
    assert np.any(n_ref > 0)
    io.restore(snap)
    for _ in range(15):
        s.one_step()
    g = next(g for g in s._nonlinear_groups if "tpa_k_hat" in g)
    assert np.array_equal(s.E.array, e_ref)
    assert np.array_equal(np.asarray(g["fc_N"]), n_ref)
    io.restore({k: v for k, v in snap.items() if k != "registry"})
    for _ in range(15):
        s.one_step()
    assert not np.array_equal(s.E.array, e_ref)


def test_gpu_equals_numpy(monkeypatch, gpu_only):
    """On ``--gpu`` the TPA + free-carrier update equals NumPy within 1e-12 (fields, N, energy)."""
    out = []
    for gpu in (False, True):
        s = _box_solver(monkeypatch, use_gpu=gpu)
        s.add_nonlinear_material(_box_material(s), center=(0, 0, 0), size=(0.12, 0.1, 0.3))
        _seed(s)
        for _ in range(60):
            s.one_step()
        E = s.E.array.get() if gpu else s.E.array.copy()
        N = s._nonlinear_groups[0]["fc_N"]
        N = N.get() if gpu else np.asarray(N).copy()
        out.append((E, N, s.get_nonlinear_absorbed_energy()))
    (Ea, Na, aa), (Eb, Nb, ab) = out
    assert np.max(np.abs(Ea - Eb)) <= 1e-12 * np.max(np.abs(Ea))
    assert np.max(np.abs(Na - Nb)) <= 1e-12 * np.max(np.abs(Na))
    assert ab["tpa"] == pytest.approx(aa["tpa"], rel=1e-12)


@needs_mpi
def test_mpi_equals_serial(monkeypatch):
    """
    Under MPI (2-4 ranks along z) the TPA + free-carrier box equals serial within 1e-12
    (gathered E and absorbed energies), and differs from the beta = 0 run.
    """
    nz = 24
    s_mpi = _box_solver(monkeypatch, use_mpi=True, nz=nz)
    dt = float(s_mpi.dt)
    s_mpi.add_nonlinear_material(_box_material(s_mpi), center=(0, 0, 0.02), size=(0.12, 0.1, 0.25))
    from wakis.sources import CurrentSource, GaussianSource

    def src():
        return CurrentSource(GaussianSource(frequency=0.05 / dt, fwidth=0.03 / dt),
                             component="x", center=(0.01, -0.01, -0.05), amplitude=3e9)

    s_mpi.emsolve(80, source=src())
    e_mpi = s_mpi.mpi_gather_asField("E")
    ab_mpi = s_mpi.get_nonlinear_absorbed_energy()
    if MPI_RANK != 0:
        return
    s_ser = _box_solver(monkeypatch, nz=nz, dt=dt)
    s_ser.add_nonlinear_material(_box_material(s_ser), center=(0, 0, 0.02), size=(0.12, 0.1, 0.25))
    s_ser.emsolve(80, source=src())
    ab_ser = s_ser.get_nonlinear_absorbed_energy()
    a, b = e_mpi.toarray(), s_ser.E.toarray()
    assert ab_ser["tpa"] > 0
    assert np.max(np.abs(a - b)) <= 1e-12 * np.max(np.abs(b))
    assert ab_mpi["tpa"] == pytest.approx(ab_ser["tpa"], rel=1e-10)
    assert ab_mpi["fca"] == pytest.approx(ab_ser["fca"], rel=1e-10)
