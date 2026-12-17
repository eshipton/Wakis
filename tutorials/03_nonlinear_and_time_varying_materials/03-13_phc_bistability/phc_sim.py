# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Simulation core of Tutorial 3.13 (Kerr optical bistability in a photonic-crystal microcavity).

Two-dimensional TM (``E_z``) FIT model of a square lattice of silicon rods in air: a line-defect
waveguide (one row of rods removed) feeds an in-line point-defect cavity (one rod of radius ``r_d``
between ``n_barrier`` rods on each side), which feeds an identical output waveguide. The rods within a
few periods of the cavity carry an instantaneous Kerr ``chi^(3)`` (`wakis.nonlinear.KerrMaterial`,
octant coupling through `SolverFIT3D.add_nonlinear_cells`); every other rod is the same material with
``chi^(3) = 0`` placed through the same call, so linear and nonlinear rods are averaged by the same rule.

Each `Case` runs, in one process,

1. a weak broadband pulse through the cavity: harmonic inversion of the cavity probe gives the
   grid's own ``f_0`` and ``Q``; a running DFT of ``E_z`` during the ring-down gives the mode profile,
   from which `wakis.nonlinear.kerr_cavity_frequency_shift` gives the Kerr coefficient ``kappa``
   (``omega_res = omega_0 - kappa U``) and the coupled-mode power scale ``P_0 = 1 / (kappa tau^2)``;
2. a reference straight waveguide driven by the same CW source (smooth turn-on): input power per
   squared source amplitude ``C`` and the group delays source -> cavity plane -> output plane;
3. the nonlinear run: CW drive at ``omega_d = omega_0 + delta / tau`` whose power follows a slow
   triangle (0 -> ``p_max P_0`` -> 0); the period-averaged Poynting flux through the output plane is
   ``P_out(t)``, the reference calibration gives ``P_in(t)``.

Conventions: 2D quantities are per unit length along z (powers in W/m, energies in J/m). Wakis
``exp(+i omega t)``; ``tau`` is the amplitude decay time of the loaded cavity, ``Q = omega_0 tau / 2``;
``delta = (omega_d - omega_0) tau``. Positive ``n_2`` red-shifts the resonance, so the bistable side is
``delta < -sqrt(3)``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# --------------------------------------------------------------------------------------------------
# Material and lattice (sources in the notebook table)
# --------------------------------------------------------------------------------------------------
N_SI = 3.4777  # Si at 1550 nm, Salzberg & Villa (1957) Sellmeier in wakis.dispersive.dispersive_lib["silicon"]
EPS_SI = N_SI**2
BETA_TPA_M_W = 0.5e-11  # Si TPA, Lin, Painter & Agrawal, Opt. Express 15, 16604 (2007), Sec. 3.2
NFOM = 0.3  # n2 / (lambda beta) of Si near 1.55 um, Lin et al. (2007), Sec. 2.2
N2_SI_M2_W = NFOM * 1.55e-6 * BETA_TPA_M_W  # 2.3e-18 m^2/W (as in Tutorial 3.12)
A_M = 0.55e-6  # lattice constant [m]; frequencies are reported in c/a so the design scales
R_OVER_A = 0.2  # rod radius / a


def chi3_from_n2(n2):
    """``chi^(3) = (4/3) n_0^2 eps_0 c n_2`` [m^2/V^2] (``Delta n = n_2 I``, ``I = (1/2) c eps_0 n_0 |E|^2``)."""
    return 4.0 / 3.0 * EPS_SI * EPS0 * C0 * n2


@dataclass
class Case:
    """One bistability run (geometry, discretisation, drive).

    Attributes
    ----------
    cells_per_a : int
        Grid cells per lattice constant (even). 14, 20, 28 give about 10.6, 15, 21 cells per wavelength in
        silicon at ``f = 0.36 c/a``.
    rd_over_a : float
        Radius of the defect rod / a.
    n_barrier : int
        Rods between the cavity and each waveguide.
    n_rows : int
        Rows of rods on each side of the waveguide row.
    nx_half : int
        Columns on each side of the cavity (domain ``(2 nx_half + 1) a`` long).
    cfln : float
        Courant number passed to `SolverFIT3D` (3D formula with ``dz = 10 h``).
    delta : float
        Detuning ``(omega_d - omega_0) tau``.
    n2_m2_w : float
        Kerr index of the nonlinear rods [m^2/W] (0: linear mutation; negative: sign mutation).
    p_max : float
        Peak input power of the triangle in units of the predicted ``P_0``.
    ramp_tau : float
        Duration of each half of the triangle in units of ``tau``.
    kerr_cols, kerr_rows : int
        Rods with ``|i| <= kerr_cols`` and ``|j| <= kerr_rows`` are nonlinear.
    kappa_factor : float
        Multiplies the 3/8 perturbation factor in the CMT prediction (1: physical; a mutation otherwise).
    nonlinear : bool
        Run stage 3 (False: linear characterisation only).
    """

    name: str = "main"
    cells_per_a: int = 28
    rd_over_a: float = 0.0
    n_barrier: int = 3
    n_rows: int = 5
    nx_half: int = 10
    cfln: float = 0.9
    delta: float = -3.0
    n2_m2_w: float = N2_SI_M2_W
    p_max: float = 7.0
    ramp_tau: float = 60.0
    kerr_cols: int = -1  # -1: n_barrier + 1
    kerr_rows: int = 2
    kappa_factor: float = 1.0
    nonlinear: bool = True
    pulse_periods: float = 12.0
    f_lo_norm: float = 0.30
    f_hi_norm: float = 0.45
    ringdown_tau: float = 4.0
    q_guess: float = 600.0
    f_target_norm: float = 0.0  # > 0: the cavity mode is the Q > 100 mode nearest to this frequency [c/a]
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------------
def rods(case: Case):
    """Rod list ``(x, y, r, kerr)`` [m] of the waveguide-cavity-waveguide crystal."""
    out = []
    kc = case.n_barrier + 1 if case.kerr_cols < 0 else case.kerr_cols
    for i in range(-case.nx_half - 2, case.nx_half + 3):  # rods continue into the CPML
        for j in range(-case.n_rows - 2, case.n_rows + 3):
            if j == 0 and abs(i) > case.n_barrier:
                continue  # waveguide row
            r = R_OVER_A
            if j == 0 and i == 0:
                r = case.rd_over_a
            if r <= 0:
                continue
            kerr = abs(i) <= kc and abs(j) <= case.kerr_rows
            out.append((i * A_M, j * A_M, r * A_M, kerr))
    return out


def straight_rods(case: Case):
    """Rods of the reference straight waveguide (the whole row 0 removed), all linear."""
    return [(x, y, r, False) for (x, y, r, k) in rods(case) if abs(y) > 0.5 * A_M]


def grid_nodes(case: Case):
    """Node coordinates [m]: rod centres on nodes, domain ``[-(nx_half+1/2) a, ...] x [-(n_rows+1/2) a, ...]``."""
    h = A_M / case.cells_per_a
    mx = (case.nx_half + 0.5) * case.cells_per_a
    my = (case.n_rows + 0.5) * case.cells_per_a
    x = (np.arange(int(round(2 * mx)) + 1) - mx) * h
    y = (np.arange(int(round(2 * my)) + 1) - my) * h
    return x, y, h


def cell_fill(x, y, rod_list, n_sub=8):
    """Area fill fraction of every primary cell ``[x_i, x_{i+1}] x [y_j, y_{j+1}]`` by the rods.

    Returns
    -------
    fill_lin, fill_kerr : ndarray, shape (len(x)-1, len(y)-1)
    """
    h = x[1] - x[0]
    fl = np.zeros((x.size - 1, y.size - 1))
    fk = np.zeros_like(fl)
    sub = (np.arange(n_sub) + 0.5) / n_sub
    for xc, yc, r, kerr in rod_list:
        i0 = max(int(np.floor((xc - r - x[0]) / h)) - 1, 0)
        i1 = min(int(np.ceil((xc + r - x[0]) / h)) + 1, x.size - 1)
        j0 = max(int(np.floor((yc - r - y[0]) / h)) - 1, 0)
        j1 = min(int(np.ceil((yc + r - y[0]) / h)) + 1, y.size - 1)
        if i1 <= i0 or j1 <= j0:
            continue
        xs = x[i0:i1, None] + h * sub[None, :]  # (ni, n_sub)
        ys = y[j0:j1, None] + h * sub[None, :]
        d2 = (xs[:, None, :, None] - xc) ** 2 + (ys[None, :, None, :] - yc) ** 2
        f = (d2 <= r * r).mean(axis=(2, 3))
        (fk if kerr else fl)[i0:i1, j0:j1] += f
    return np.clip(fl, 0, 1), np.clip(fk, 0, 1)


# --------------------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------------------
def build(case: Case, rod_list, n2_kerr=0.0):
    """Solver with CPML in x, y (rods continue into it), one periodic cell along z."""
    import wakis
    from wakis.nonlinear import KerrMaterial

    x, y, h = grid_nodes(case)
    z = np.array([0.0, 10.0 * h])
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    n_pml = max(8, int(round(0.75 * case.cells_per_a)))
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["cpml", "cpml", "periodic"],
        bc_high=["cpml", "cpml", "periodic"],
        n_pml=n_pml,
        cfln=case.cfln,
        dtype=np.float64,
        use_gpu=bool(case.extra.get("use_gpu", False)),
        verbose=0,
    )
    fl, fk = cell_fill(x, y, rod_list)
    nx, ny = x.size, y.size

    def add(fill2d, n2):
        ii, jj = np.nonzero(fill2d > 0)
        cells = ii + nx * jj  # k = 0
        mat = KerrMaterial(
            eps_inf=EPS_SI, chi3=chi3_from_n2(n2) if n2 else 0.0, coupling="octant"
        )
        solver.add_nonlinear_cells(mat, cells.astype(np.int64), fill=fill2d[ii, jj])

    gpu = bool(case.extra.get("use_gpu", False))
    if np.any(fl > 0) and gpu:
        # SolverFIT3D.update_tensors("ieps") converts with np.asarray and fails on cupy arrays (wakis issue noted
        # in the tutorial); on the GPU the linear rods go through an equivalent chi3 = 0 octant group instead
        add(fl, 0.0)
    elif np.any(fl > 0):
        # linear rods: the octant rule's edge permittivity (eps = 1 + w (eps_Si - 1), w = mean fill of the 4
        # cells around the z edge; identical to a chi3 = 0 octant group, checked in the tests) written
        # straight into ieps, which skips a nonlinear group (Newton update) on every step
        eps_z = 1.0 + node_weight(fl) * (EPS_SI - 1.0)
        for k in range(solver.Nz):
            solver.ieps[:, :, k, "z"] = 1.0 / (EPS0 * eps_z)
        solver.update_tensors("ieps")
    if np.any(fk > 0):
        add(fk, n2_kerr)
    return solver, {"x": x, "y": y, "h": h, "n_pml": n_pml, "fill_lin": fl, "fill_kerr": fk}


class Views:
    """Zero-copy (CPU and GPU) views of the k = 0 layer of E_z, H_x, H_y and a fast writer for the J_z source line.

    `Field.__getitem__` copies (and on GPU transfers) a whole component; the time loops here touch the field every
    step, so they work on reshaped views of the flat arrays instead (``i + Nx j + Nx Ny k``, Fortran order).
    """

    def __init__(self, solver, isrc=None, prof=None):
        self.s = solver
        self.xp = solver.E.xp
        self.N = solver.Nx * solver.Ny * solver.Nz
        self.shape = (solver.Nx, solver.Ny, solver.Nz)
        if isrc is not None:
            j = np.nonzero(prof)[0]
            self.src_idx = self.xp.asarray(2 * self.N + isrc + solver.Nx * j)
            self.src_prof = self.xp.asarray(prof[j])

    def _comp(self, F, c):
        return self.xp.reshape(F.array[c * self.N : (c + 1) * self.N], self.shape, order="F")[:, :, 0]

    def ez(self):
        return self._comp(self.s.E, 2)

    def hx(self):
        return self._comp(self.s.H, 0)

    def hy(self):
        return self._comp(self.s.H, 1)

    def set_source(self, value):
        self.s.J.array[self.src_idx] = float(value) * self.src_prof

    def host(self, a):
        return a.get() if hasattr(a, "get") else np.asarray(a)


class Probes:
    """Per-step recorders: cavity probes and Poynting flux through x-normal planes."""

    def __init__(self, solver, geo, case: Case, planes_x, views=None):
        self.s = solver
        self.v = views or Views(solver)
        x, y = geo["x"], geo["y"]
        self.ix = {k: int(np.argmin(np.abs(x - v))) for k, v in planes_x.items()}
        # flux line: the waveguide channel +- 2.5 a (the evanescent tails are 1e-3 there)
        self.jsl = self.v.xp.asarray(np.nonzero(np.abs(y) <= 2.5 * A_M)[0])
        self.dy = geo["h"]
        i0 = int(np.argmin(np.abs(x)))
        j0 = int(np.argmin(np.abs(y)))
        off = int(round(0.17 * case.cells_per_a))
        self.p_idx = [(i0, j0), (i0 + off, j0 + off // 2)]

    def ez(self):
        return self.v.ez()

    def flux(self, ez=None):
        """``P_x = -int E_z H_y dy`` [W/m] at every plane (E averaged onto the H_y position)."""
        ez = self.ez() if ez is None else ez
        hy = self.v.hy()
        out = {}
        for k, i in self.ix.items():
            e = 0.5 * (ez[i, self.jsl] + ez[i + 1, self.jsl])
            out[k] = -float((e * hy[i, self.jsl]).sum()) * self.dy
        return out


def source_profile(geo):
    """Transverse profile of the soft ``J_z`` line source (Gaussian, sigma = 0.3 a, |y| <= a)."""
    y = geo["y"]
    p = np.exp(-0.5 * (y / (0.3 * A_M)) ** 2)
    p[np.abs(y) > A_M] = 0.0
    return p


def src_index(case: Case, geo):
    return int(np.argmin(np.abs(geo["x"] + (case.nx_half - 2.0) * A_M)))


def planes(case: Case):
    """Flux planes [m]: cavity plane (reference only) and output plane."""
    return {"cav": 0.0, "out": (case.n_barrier + 3.0) * A_M}


# --------------------------------------------------------------------------------------------------
# Stage 1: linear characterisation
# --------------------------------------------------------------------------------------------------
def node_weight(fill):
    """Octant weight of the z edge at every node (i, j): mean fill of the 4 adjacent cells (uniform grid)."""
    pad = np.pad(fill, 1)
    return 0.25 * (pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:])


def gaussian_pulse(t, f0, df):
    tau_p = 1.0 / (np.pi * df)
    t_pk = 3.0 * tau_p
    return np.exp(-(((t - t_pk) / tau_p) ** 2)) * np.sin(2 * np.pi * f0 * (t - t_pk)), 6.0 * tau_p


def linear_stage(case: Case, verbose=True):
    """Weak pulse -> f0, Q (harminv), mode profile (DFT during ring-down), kappa and P0 prediction."""
    from wakis.nonlinear import kerr_cavity_frequency_shift
    from wakis.resonances import harminv

    rl = rods(case)
    solver, geo = build(case, rl, n2_kerr=case.n2_m2_w)
    dt = float(solver.dt)
    fc = 0.5 * (case.f_lo_norm + case.f_hi_norm) * C0 / A_M
    df = 0.5 * (case.f_hi_norm - case.f_lo_norm) * C0 / A_M
    amp = 1e-6  # weak: Kerr index change ~1e-20, linear
    prof = source_profile(geo)
    isrc = src_index(case, geo)
    vw = Views(solver, isrc, prof)
    xp = vw.xp
    pr = Probes(solver, geo, case, planes(case), vw)
    t_src_end = gaussian_pulse(0.0, fc, df)[1]
    f_guess = 0.36 * C0 / A_M
    tau_guess = 2 * case.q_guess / (2 * np.pi * f_guess)
    # first window: run until the source is off + 1.5 tau_guess, then harminv
    n1 = int(np.ceil((t_src_end + 1.5 * tau_guess) / dt))
    probes, flux_out = [], []
    t0 = time.perf_counter()

    def step(n):
        t = n * dt
        s = gaussian_pulse(t + 0.5 * dt, fc, df)[0] * amp if t < t_src_end else 0.0
        vw.set_source(s)
        solver.one_step()
        ez = pr.ez()
        probes.append([float(ez[i, j]) for (i, j) in pr.p_idx])
        flux_out.append(pr.flux(ez)["out"])
        return ez

    for n in range(n1):
        step(n)
    sig = np.asarray(probes)
    n_src = int(np.ceil(t_src_end / dt))
    modes = []
    for p in range(sig.shape[1]):
        r = harminv(sig[n_src:, p], dt, case.f_lo_norm * C0 / A_M, case.f_hi_norm * C0 / A_M, t0=n_src * dt)
        for f, q, a in zip(r.frequency, r.Q, np.abs(r.amplitude)):
            modes.append((float(f), float(q), float(a), p))
    if not modes:
        raise RuntimeError("no cavity mode found in the band")
    # the cavity mode: largest amplitude among high-Q modes (Q > 30)
    if case.f_target_norm > 0:
        good = [m for m in modes if m[1] > 100] or modes
        best = min(good, key=lambda m: abs(m[0] - case.f_target_norm * C0 / A_M))
    else:
        good = [m for m in modes if m[1] > 30]
        best = max(good, key=lambda m: m[2])
    f0, q0 = best[:2]
    tau = 2 * q0 / (2 * np.pi * f0)
    # second window: DFT of E_z over a cavity box for ~ case.ringdown_tau * tau, at f0
    x, y = geo["x"], geo["y"]
    bx = np.nonzero(np.abs(x) <= (case.n_barrier + 2.0) * A_M)[0]
    by = np.nonzero(np.abs(y) <= 3.0 * A_M)[0]
    n_dft = int(np.ceil(min(case.ringdown_tau, 3.0) * tau / dt))
    acc = xp.zeros((bx.size, by.size), complex)
    bxd, byd = xp.asarray(bx), xp.asarray(by)
    n = n1
    w0 = 2 * np.pi * f0
    for k in range(n_dft):
        ez = step(n)
        acc += ez[bxd[:, None], byd[None, :]] * complex(np.exp(-1j * w0 * n * dt) * np.exp(+(n - n1) * dt / tau))
        n += 1
    acc = vw.host(acc)
    # refine f0, Q on the whole ring-down
    sig = np.asarray(probes)
    p_main = int(best[3])
    r = harminv(sig[n_src:, p_main], dt, case.f_lo_norm * C0 / A_M, case.f_hi_norm * C0 / A_M, t0=n_src * dt)
    # the same resonance in the longer record: closest frequency among modes with at least half the first Q
    near = np.nonzero((np.abs(r.frequency - f0) < 0.002 * f0) & (r.Q > 0.5 * q0))[0]
    if near.size:
        k = near[int(np.argmin(np.abs(r.frequency[near] - f0)))]
        f0, q0 = float(r.frequency[k]), float(r.Q[k])
    tau = 2 * q0 / (2 * np.pi * f0)
    wall = time.perf_counter() - t0

    # Kerr coefficient from the mode profile (2D: per unit length, dV = h^2 [m^2])
    h = geo["h"]
    nlw = node_weight(geo["fill_kerr"])[np.ix_(bx, by)]
    w_all = node_weight(geo["fill_kerr"] + geo["fill_lin"])[np.ix_(bx, by)]
    # octant mixing of the z edges: eps = 1 + w (eps_Si - 1) (the nonlinear groups hold it, not solver.ieps)
    eps_edge = 1.0 + w_all * (EPS_SI - 1.0)
    chi3 = chi3_from_n2(case.n2_m2_w) if case.n2_m2_w else 0.0
    # perturbation: Delta eps = (3/4) chi3 w |E|^2 on each edge, U = (1/2) eps0 int eps |E|^2
    shift = kerr_cavity_frequency_shift(
        w0, chi3, e_field=acc, dV=h * h, eps_r=eps_edge, nl_mask=nlw, factor=0.375 * case.kappa_factor
    )
    U = shift["stored_energy"]
    kappa = -shift["delta_omega"] / U  # omega_res = omega_0 - kappa U  [rad/s per J/m]
    P0 = 1.0 / (kappa * tau**2) if kappa != 0 else np.inf
    # the physical (n2 of Si, factor 3/8) prediction: drive scale of every run, also the mutated ones
    sh_phys = kerr_cavity_frequency_shift(
        w0, chi3_from_n2(N2_SI_M2_W), e_field=acc, dV=h * h, eps_r=eps_edge, nl_mask=nlw, factor=0.375
    )
    kappa_phys = -sh_phys["delta_omega"] / sh_phys["stored_energy"]
    P0_phys = 1.0 / (kappa_phys * tau**2)
    # fraction of the Si |E|^4 overlap outside the Kerr rods (a check on the Kerr region size)
    e4 = np.abs(acc) ** 4
    frac_out = float(np.sum(e4 * (w_all - nlw)) / np.sum(e4 * w_all))
    # Kerr nonlinear volume in the 2D sense (area) [m^2], dielectric weighting as in effective_nonlinear_volume
    out = {
        "f0_hz": f0,
        "f0_norm": f0 * A_M / C0,
        "Q": q0,
        "tau_s": tau,
        "dt_s": dt,
        "h_m": h,
        "steps_per_period": 1.0 / (f0 * dt),
        "cpw_si": C0 / f0 / (N_SI * h),
        "kappa_rad_s_per_J_m": float(kappa),
        "P0_W_m": float(P0),
        "P0_phys_W_m": float(P0_phys),
        "kappa_phys": float(kappa_phys),
        "V_kerr_m2": shift["V_eff"],
        "V_kerr_over_a2": shift["V_eff"] / A_M**2,
        "kerr_overlap_outside_kerr_rods": frac_out,
        "modes": modes,
        "wall_s": wall,
        "probe": sig[:, p_main].tolist() if case.extra.get("keep_probe") else None,
        "flux_out": np.asarray(flux_out).tolist() if case.extra.get("keep_probe") else None,
        "mode_abs": np.abs(acc).tolist() if case.extra.get("keep_mode") else None,
        "mode_box": [float(x[bx[0]]), float(x[bx[-1]]), float(y[by[0]]), float(y[by[-1]])],
        "n_steps": int(n),
        "_mode": acc,  # complex DFT mode profile on the box (not written to JSON)
    }
    if verbose:
        print(
            f"[linear {case.name}] f0 = {out['f0_norm']:.5f} c/a, Q = {q0:.1f}, cpw_Si = {out['cpw_si']:.1f}, "
            f"V_kerr = {out['V_kerr_over_a2']:.4f} a^2, P0 = {P0:.4g} W/m, outside = {frac_out:.2e}, {wall:.0f} s",
            flush=True,
        )
    return out


def box_energy(vw, bx, by, eps_edge, h):
    """Electromagnetic energy per unit length [J/m] in the box: (1/2) sum (eps0 eps E_z^2 + mu0 (H_x^2 + H_y^2)) h^2.

    ``bx``, ``by`` and ``eps_edge`` live on the device of the views ``vw`` (`Views`).
    """
    from scipy.constants import mu_0

    ix = (bx[:, None], by[None, :])
    ez = vw.ez()[ix]
    hx = vw.hx()[ix]
    hy = vw.hy()[ix]
    return 0.5 * h * h * (EPS0 * float((eps_edge * ez * ez).sum()) + mu_0 * float((hx * hx + hy * hy).sum()))


def kerr_ringdown(case: Case, lin: dict, u_over_p0tau=1.5, n_tau=4.0, verbose=True):
    """Direct FIT measurement of ``kappa``: ring-down of a strongly excited Kerr cavity.

    A narrowband pulse at ``f_0`` loads the cavity to ``U ~ u_over_p0tau * P_0 tau`` (Kerr shift ~ that many
    half-linewidths); during the free ring-down the instantaneous frequency of the cavity probe (analytic signal)
    and the box energy ``U(t)`` are recorded. First-order theory: ``omega(t) = omega_0 - kappa U(t)``, so the
    regression slope gives ``kappa_FIT`` and the intercept ``omega_0``.
    """
    from scipy.signal import hilbert

    rl = rods(case)
    solver, geo = build(case, rl, n2_kerr=case.n2_m2_w)
    dt = float(solver.dt)
    f0, tau = lin["f0_hz"], lin["tau_s"]
    x, y, h = geo["x"], geo["y"], geo["h"]
    bx = np.nonzero(np.abs(x) <= (case.n_barrier + 2.0) * A_M)[0]
    by = np.nonzero(np.abs(y) <= 3.0 * A_M)[0]
    eps_edge = 1.0 + node_weight(geo["fill_kerr"] + geo["fill_lin"])[np.ix_(bx, by)] * (EPS_SI - 1.0)
    prof = source_profile(geo)
    isrc = src_index(case, geo)
    vw = Views(solver, isrc, prof)
    xp = vw.xp
    bxd, byd, eps_d = xp.asarray(bx), xp.asarray(by), xp.asarray(eps_edge)
    df = 1.0 / tau  # narrowband (the neighbouring modes are > 3 / tau away; the projection removes the rest)
    t_src = gaussian_pulse(0.0, f0, df)[1]
    n_src = int(np.ceil(t_src / dt))
    # calibrate the amplitude with a linear (weak) pass of the source: U is quadratic in amplitude
    u_target = u_over_p0tau * abs(lin["P0_W_m"]) * tau
    cal, _ = build(case, rl, n2_kerr=0.0)
    vc = Views(cal, isrc, prof)
    u_cal = 0.0
    for n in range(n_src):
        vc.set_source(gaussian_pulse((n + 0.5) * dt, f0, df)[0])
        cal.one_step()
        if n % 4 == 0:
            u_cal = max(u_cal, box_energy(vc, bxd, byd, eps_d, h))
    amp = float(np.sqrt(u_target / u_cal))
    del cal
    n_tot = n_src + int(np.ceil(n_tau * tau / dt))
    # project onto the (real, standing-wave) mode profile: suppresses other modes and the third harmonic
    m = lin["_mode"]
    phi = 0.5 * np.angle(np.sum(m * m))
    mode_real = np.real(m * np.exp(-1j * phi))
    mode_real /= np.sqrt(np.sum(mode_real**2))
    mode_d = xp.asarray(mode_real)
    probe = np.empty(n_tot)
    U = np.empty(n_tot)
    for n in range(n_tot):
        t = (n + 0.5) * dt
        s = gaussian_pulse(t, f0, df)[0] * amp if n < n_src else 0.0
        vw.set_source(s)
        solver.one_step()
        probe[n] = float((vw.ez()[bxd[:, None], byd[None, :]] * mode_d).sum())
        U[n] = box_energy(vw, bxd, byd, eps_d, h)
    t = (np.arange(n_tot) + 1) * dt
    nper = int(round(1.0 / (f0 * dt)))
    an = hilbert(probe[n_src:])
    ph = np.unwrap(np.angle(an))
    w_inst = np.gradient(ph, dt)
    w_s = period_average(w_inst, nper)
    U_s = period_average(U[n_src:], nper)
    cut = slice(3 * nper, w_s.size - 3 * nper)
    return {"t_s": t[n_src:][cut], "w_inst": w_s[cut], "U": U_s[cut], "amp": amp, "U_peak": float(np.max(U))}


def fit_kappa(rd, frac=(0.05, 0.9)):
    """Linear regression ``omega = omega_0 - kappa U`` over ``U`` in ``frac`` of its range."""
    U, w = rd["U"], rd["w_inst"]
    m = (U > frac[0] * U.max()) & (U < frac[1] * U.max())
    A = np.c_[np.ones(m.sum()), -U[m]]
    (w0, kappa), *_ = np.linalg.lstsq(A, w[m], rcond=None)
    resid = float(np.std(w[m] - A @ np.array([w0, kappa])))
    return float(w0), float(kappa), resid


def uniform_box_kappa(n_cells=30, amplitudes=(1e8, 4e8), n_periods=40, factor=0.375, chi3=1e-19, eps=12.0):
    """Kerr coefficient of the TM_11 mode of a square PEC box filled with a uniform Kerr medium: FIT vs theory.

    The box (side 1 um) is filled with `KerrMaterial` (octant coupling); ``E_z`` is initialised to
    ``A sin(pi x / L) sin(pi y / L)`` and the oscillation frequency is the slope of the unwrapped phase of the
    mode projection (analytic signal). Two amplitudes give ``kappa_FIT = -d omega / d U`` with ``U`` the
    discrete field energy; the prediction is `kerr_cavity_frequency_shift` on the same mode profile with
    the perturbation factor ``factor`` (3/8 physical).

    Returns
    -------
    dict with ``kappa_fit``, ``kappa_pred`` [rad/s per J/m], ``ratio``, ``omega_0`` [rad/s], ``rel_shift``.
    """
    import wakis
    from scipy.constants import mu_0
    from scipy.signal import hilbert

    from wakis.nonlinear import KerrMaterial, kerr_cavity_frequency_shift

    L = 1e-6
    h = L / n_cells
    x = np.arange(n_cells + 1) * h
    z = np.array([0.0, 10 * h])
    X, Y = np.meshgrid(x, x, indexing="ij")
    mode = np.sin(np.pi * X / L) * np.sin(np.pi * Y / L)
    ii, jj = np.meshgrid(np.arange(n_cells), np.arange(n_cells), indexing="ij")
    cells = (ii + (n_cells + 1) * jj).ravel().astype(np.int64)
    res = []
    for A in amplitudes:
        g = wakis.GridFIT3D(x=x, y=x, z=z, verbose=0)
        sv = wakis.SolverFIT3D(g, bc_low=["pec", "pec", "periodic"], bc_high=["pec", "pec", "periodic"],
                               cfln=0.9, verbose=0)
        sv.add_nonlinear_cells(KerrMaterial(eps_inf=eps, chi3=chi3, coupling="octant"), cells, fill=1.0)
        sv.E[:, :, 0, "z"] = A * mode
        dt = float(sv.dt)
        f_est = C0 / (np.sqrt(2.0 * eps) * L)
        n = int(np.ceil(n_periods / (f_est * dt)))
        pr = np.empty(n)
        U = np.empty(n)
        for k in range(n):
            sv.one_step()
            ez = sv.E[:, :, 0, "z"]
            pr[k] = np.sum(ez * mode)
            hx = sv.H[:, :, 0, "x"][:n_cells, :n_cells]
            hy = sv.H[:, :, 0, "y"][:n_cells, :n_cells]
            U[k] = 0.5 * h * h * (EPS0 * eps * np.sum(ez[1:-1, 1:-1] ** 2) + mu_0 * np.sum(hx**2 + hy**2))
        ph = np.unwrap(np.angle(hilbert(pr)))
        t = np.arange(n) * dt
        sl = slice(n // 8, n - n // 8)
        res.append((np.polyfit(t[sl], ph[sl], 1)[0], float(np.mean(U[sl]))))
    (w1, U1), (w2, U2) = res[0], res[-1]
    kfit = -(w2 - w1) / (U2 - U1)
    sh = kerr_cavity_frequency_shift(w1, chi3, e_field=mode, dV=h * h, eps_r=eps, factor=factor)
    kpred = -sh["delta_omega"] / sh["stored_energy"]
    return {"kappa_fit": kfit, "kappa_pred": kpred, "ratio": kfit / kpred, "omega_0": w1, "rel_shift": (w2 - w1) / w1}


# --------------------------------------------------------------------------------------------------
# Stage 2: reference straight waveguide (input power calibration and delays)
# --------------------------------------------------------------------------------------------------
def smooth_on(t, t_on):
    """C^1 turn-on 0 -> 1 over ``t_on`` (raised cosine)."""
    s = np.clip(t / t_on, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)


def reference_stage(case: Case, f_d, verbose=True, periods=None):
    """CW at ``f_d`` with a raised-cosine turn-on through the straight waveguide.

    Returns ``C`` [W/m per (A/m^2)^2] (input power = C * amplitude^2) and the half-rise delays [s]
    from the source envelope to the cavity plane (``t_cav``) and to the output plane (``t_out``).
    """
    solver, geo = build(case, straight_rods(case))
    dt = float(solver.dt)
    prof = source_profile(geo)
    isrc = src_index(case, geo)
    vw = Views(solver, isrc, prof)
    pr = Probes(solver, geo, case, planes(case), vw)
    T = 1.0 / f_d
    t_on = 10 * T
    periods = periods or int(case.extra.get("ref_periods", 70))
    n_steps = int(np.ceil(periods * T / dt))
    fl = {"cav": [], "out": []}
    t0 = time.perf_counter()
    for n in range(n_steps):
        t = (n + 0.5) * dt
        vw.set_source(smooth_on(t, t_on) * np.sin(2 * np.pi * f_d * t))
        solver.one_step()
        f = pr.flux()
        for k in fl:
            fl[k].append(f[k])
    nper = int(round(T / dt))
    t = (np.arange(n_steps) + 1) * dt
    res = {"wall_s": time.perf_counter() - t0, "steps_per_period_int": nper}
    for k, v in fl.items():
        pa = period_average(np.asarray(v), nper)
        win = slice(-6 * nper, -2 * nper)  # the double boxcar is zero-padded over the last ~1 period
        steady = float(np.mean(pa[win]))
        ripple = float(np.std(pa[win]) / steady)
        # delay: half-rise of the averaged flux vs the half-rise of the source power (t_on / 2)
        i_half = int(np.argmax(pa >= 0.5 * steady))
        t_half = np.interp(0.5 * steady, pa[i_half - 1 : i_half + 1], t[i_half - 1 : i_half + 1])
        res[f"C_{k}"] = steady  # amplitude 1
        res[f"ripple_{k}"] = ripple
        res[f"delay_{k}_s"] = float(t_half - 0.5 * t_on)
    if verbose:
        print(
            f"[reference {case.name}] C_cav = {res['C_cav']:.4g}, C_out = {res['C_out']:.4g} (ratio "
            f"{res['C_out'] / res['C_cav']:.5f}), delays {res['delay_cav_s'] * f_d:.1f}, "
            f"{res['delay_out_s'] * f_d:.1f} periods, ripple {res['ripple_out']:.1e}",
            flush=True,
        )
    return res


def period_average(x, nper):
    """Two passes of a boxcar of ``nper`` samples (removes the 2 omega ripple of the flux)."""
    k = np.ones(nper) / nper
    y = np.convolve(x, k, mode="same")
    return np.convolve(y, k, mode="same")


# --------------------------------------------------------------------------------------------------
# Stage 3: nonlinear triangle sweep
# --------------------------------------------------------------------------------------------------
def triangle_power(t, t_on, t_ramp, p_peak):
    """Input power envelope [same units as p_peak]: linear 0 -> p_peak over t_ramp, back to 0 over t_ramp.

    (A C^1 smooth start: the amplitude follows ``sqrt(P)`` times a raised cosine over ``t_on``.)
    """
    s = np.where(t < t_ramp, t / t_ramp, np.clip(2.0 - t / t_ramp, 0.0, None))
    return p_peak * s * smooth_on(t, t_on)


def nonlinear_stage(case: Case, lin, ref, verbose=True):
    """Triangle sweep of the input power at fixed detuning; P_in(t), P_out(t) series (period averaged)."""
    rl = rods(case)
    solver, geo = build(case, rl, n2_kerr=case.n2_m2_w)
    dt = float(solver.dt)
    tau = lin["tau_s"]
    f_d = lin["f0_hz"] + case.delta / tau / (2 * np.pi)
    P0 = lin["P0_phys_W_m"]
    C = ref["C_cav"]
    t_ramp = case.ramp_tau * tau
    t_on = 20.0 / f_d
    p_peak = case.p_max * P0
    n_steps = int(np.ceil((2 * t_ramp + 2 * tau) / dt))
    prof = source_profile(geo)
    isrc = src_index(case, geo)
    vw = Views(solver, isrc, prof)
    pr = Probes(solver, geo, case, {"out": planes(case)["out"]}, vw)
    flux = np.empty(n_steps)
    pin = np.empty(n_steps)
    probe = np.empty(n_steps, np.float32)
    # off-axis probe: the defect-rod centre (p_idx[0]) is a node of the cavity mode (odd in x) and only sees the
    # non-resonant background, ~sqrt(P_in) (runs of 2026-12-12; Tutorial 3.13 upper-branch study)
    ip, jp = pr.p_idx[1]
    t0 = time.perf_counter()
    for n in range(n_steps):
        t = (n + 0.5) * dt
        P = triangle_power(t, t_on, t_ramp, p_peak)
        pin[n] = P
        vw.set_source(np.sqrt(P / C) * np.sin(2 * np.pi * f_d * t))
        solver.one_step()
        ez = pr.ez()
        flux[n] = pr.flux(ez)["out"]
        probe[n] = float(ez[ip, jp])
        if verbose and n % max(1, n_steps // 20) == 0:
            el = time.perf_counter() - t0
            print(f"  [{case.name}] step {n}/{n_steps}, {el:.0f} s", flush=True)
    wall = time.perf_counter() - t0
    nper = int(round(1.0 / (f_d * dt)))
    dec = max(1, nper // 4)
    t_s = (np.arange(n_steps) + 1) * dt
    pout = period_average(flux, nper)
    return {
        "f_d_hz": f_d,
        "P0_used_W_m": P0,
        "t_ramp_s": t_ramp,
        "t_on_s": t_on,
        "p_peak_W_m": p_peak,
        "dt_s": dt,
        "n_steps": n_steps,
        "decimation": dec,
        "t_s": t_s[::dec],
        "pin_src_W_m": pin[::dec],  # source-plane-referred input power (delay ref['delay_cav_s'] to the cavity)
        "pout_W_m": pout[::dec],
        "probe": probe[::dec],
        "wall_s": wall,
        "s_per_step": wall / n_steps,
    }


# --------------------------------------------------------------------------------------------------
# Coupled-mode theory
# --------------------------------------------------------------------------------------------------
def cmt_steady(pin_over_p0, delta):
    """All steady-state solutions ``p = P_out / P_0`` of ``p (1 + (delta + p)^2) = P_in / P_0`` (real, >= 0)."""
    sols = []
    for s in np.atleast_1d(pin_over_p0):
        r = np.roots([1.0, 2 * delta, 1 + delta**2, -s])
        r = np.sort(r[np.abs(r.imag) < 1e-9 * max(1.0, abs(s))].real)
        sols.append(r[r >= 0])
    return sols


def cmt_thresholds(delta):
    """Turning points of the S-curve (``|delta| > sqrt(3)``): ``(P_in_up, P_in_down)`` / P_0 and the
    corresponding ``P_out / P_0``. Positive Kerr (``kappa > 0``) needs ``delta < -sqrt(3)``; for
    ``kappa < 0`` use ``-delta`` (the loop mirrors)."""
    d = float(delta)
    if d**2 <= 3.0:
        return None
    s = np.sqrt(d * d - 3.0)
    p = np.array([(-2 * d - s) / 3.0, (-2 * d + s) / 3.0])
    if np.any(p <= 0):
        return None
    pin = p * (1 + (d + p) ** 2)
    # lower branch ends at the smaller p (switch up at the larger P_in), upper branch ends at the larger p
    return {"P_in_up": float(pin[0]), "P_in_down": float(pin[1]), "p_out_lo": float(p[0]), "p_out_hi": float(p[1])}


def cmt_dynamics(t_s, pin_W_m, tau, delta, P0, sign=1.0, n_sub=4):
    """Integrate ``db/dt = [-i (delta/tau + sign |b|^2 / (P0 tau^3)) ... ]`` in the drive frame.

    With ``b`` the cavity amplitude (``|b|^2 = U``) and ``a = b exp(i omega_d t)``::

        db/dt = [ i (omega_0 - omega_d - kappa |b|^2) - 1/tau ] b + sqrt(P_in / tau),

    ``kappa = sign / (P0 tau^2)``, ``P_out = |b|^2 / tau``. RK4 on the sample grid (sub-stepped).
    Returns ``P_out(t)`` [W/m].
    """
    kappa = sign / (P0 * tau**2)
    dw = -delta / tau  # omega_0 - omega_d

    def rhs(b, p):
        return (1j * (dw - kappa * abs(b) ** 2) - 1.0 / tau) * b + np.sqrt(max(p, 0.0) / tau)

    b = 0j
    out = np.empty(t_s.size)
    out[0] = 0.0
    for k in range(1, t_s.size):
        h = (t_s[k] - t_s[k - 1]) / n_sub
        for m in range(n_sub):
            f = m / n_sub
            pa = pin_W_m[k - 1] + (pin_W_m[k] - pin_W_m[k - 1]) * f
            pm = pin_W_m[k - 1] + (pin_W_m[k] - pin_W_m[k - 1]) * (f + 0.5 / n_sub)
            pb = pin_W_m[k - 1] + (pin_W_m[k] - pin_W_m[k - 1]) * (f + 1.0 / n_sub)
            k1 = rhs(b, pa)
            k2 = rhs(b + 0.5 * h * k1, pm)
            k3 = rhs(b + 0.5 * h * k2, pm)
            k4 = rhs(b + h * k3, pb)
            b = b + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[k] = abs(b) ** 2 / tau
    return out


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------
def run_case(case: Case, out_dir: Path | None = None, verbose=True):
    """Stages 1-3 of `case`; writes ``<out_dir>/<name>.json`` (+ .npz series) and returns the summary."""
    t0 = time.perf_counter()
    lin = linear_stage(case, verbose)
    tau = lin["tau_s"]
    f_d = lin["f0_hz"] + case.delta / tau / (2 * np.pi)
    res = {"case": asdict(case), "linear": {k: v for k, v in lin.items() if not k.startswith("_")}}
    if case.n2_m2_w != 0 and case.extra.get("ringdown", True):
        rd = kerr_ringdown(case, lin)
        w0_rd, k_rd, resid = fit_kappa(rd)
        res["ringdown"] = {
            "kappa_fit": k_rd,
            "kappa_over_pred": k_rd / lin["kappa_rad_s_per_J_m"],
            "omega0_fit_over_lin": w0_rd / (2 * np.pi * lin["f0_hz"]),
            "resid_rad_s": resid,
            "U_peak_over_P0tau": rd["U_peak"] / (abs(lin["P0_W_m"]) * tau),
        }
        if verbose:
            print(f"[ringdown {case.name}] kappa_FIT / kappa_pred = {k_rd / lin['kappa_rad_s_per_J_m']:.4f}", flush=True)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / f"{case.name}_ringdown.npz", t_s=rd["t_s"][::8], w_inst=rd["w_inst"][::8],
                                U=rd["U"][::8])
    if case.nonlinear:
        ref = reference_stage(case, f_d, verbose)
        res["reference"] = ref
        nl = nonlinear_stage(case, lin, ref, verbose)
        res["nonlinear"] = {k: v for k, v in nl.items() if np.ndim(v) == 0}
        series = {k: np.asarray(v) for k, v in nl.items() if np.ndim(v) > 0}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / f"{case.name}.npz", **series)
    res["wall_s"] = time.perf_counter() - t0
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{case.name}.json").write_text(json.dumps(res, indent=1, default=_jsonable))
    return res


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
