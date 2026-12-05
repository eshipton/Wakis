# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial-derived simulation templates for Chapters 09 (Vacuum Electronics)
and 09 (Inverse Design):

- `space_charge_wave_bloch_2d` (Tutorial 09-01): fast and slow space-charge
  waves on a drifting sheet electron beam in a parallel-plate PEC drift
  tunnel using `wakis.beam_fluid.LinearizedBeam` with complex Bloch boundary
  conditions (`runner="linearized_beam"`).
- `sws_beam_wake_2d` (Tutorial 09-05): longitudinal wake potential, coupling
  impedance, and loss factor of a staggered double-vane slow-wave structure
  excited by a rigid Gaussian electron bunch via `SolverFIT3D.wakesolve` and
  `WakeSolver` (`runner="wake"`).
- `adjoint_bend_gradient_2d` (Tutorial 10-01): discrete-time adjoint
  sensitivity analysis of a 2D 90-degree dielectric waveguide bend using
  `wakis.inverse.AdjointSimulation` and `MaterialGrid` (`runner="adjoint"`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import e as q_e
from scipy.constants import m_e
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from ..beam_fluid import (
    LinearizedBeam,
    reduction_factor_planar,
    relativistic_gamma,
    space_charge_wave_dispersion,
)
from ..field_monitors import DFTMonitor
from ..gridFIT3D import GridFIT3D
from ..inverse import AdjointSimulation, MaterialGrid
from ..solverFIT3D import SolverFIT3D
from ..sources import Beam, CurrentSource, GaussianSource
from ..wakeSolver import WakeSolver
from .shapes import Box, assign_materials

__all__ = [
    "AdjointBendSimulation",
    "LinearizedBeamSimulation",
    "WakeSimulation",
    "adjoint_bend_gradient_2d",
    "adjoint_bend_results",
    "extract_space_charge_doublet",
    "planar_tm_eigenmode",
    "space_charge_wave_bloch_2d",
    "space_charge_wave_results",
    "sws_beam_wake_2d",
    "sws_wake_results",
]

U0_DEFAULT: float = float(0.16 * c_light)


def planar_tm_eigenmode(
    y: np.ndarray,
    omega: float,
    u0: float,
    b_half: float,
    a_half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Exact transverse TM eigenmode profiles `(Es(y), Eperp(y), J1s(y), T, tau, R)`
    for a symmetric 2D planar sheet beam of half-thickness `b_half` inside a
    parallel-plate PEC drift tunnel of half-height `a_half` (Branch & Mihran 1955).

    Parameters
    ----------
    y : ndarray
        Transverse coordinates [m].
    omega : float
        Modulation angular frequency [rad/s].
    u0 : float
        DC axial drift velocity [m/s].
    b_half : float
        Sheet-beam half-thickness [m].
    a_half : float
        PEC drift-tunnel half-height [m].

    Returns
    -------
    Es, Eperp, J1s : ndarray
        Normalized axial electric field, transverse electric field, and axial
        current density profiles across `y`.
    T, tau : float
        Internal transverse wavenumber and vacuum slow-wave decay constant [1/m].
    R : float
        Dimensionless plasma-frequency reduction factor [-].
    """
    y_arr = np.asarray(y, dtype=float)
    _, gamma0 = relativistic_gamma(u0=u0)
    beta_e = abs(float(omega)) / abs(float(u0))
    tau = beta_e / gamma0
    b = float(b_half)
    a = float(a_half)
    if np.isclose(b, a):
        T = 0.5 * np.pi / b
    else:
        rhs = tau * b / np.tanh(tau * (a - b))
        u_root = brentq(
            lambda u: u * np.tan(u) - rhs,
            0.0,
            0.5 * np.pi * (1.0 - 1e-12),
        )
        T = u_root / b
    R = 1.0 / np.sqrt(1.0 + (T / tau) ** 2)

    inside = np.abs(y_arr) <= b + 1e-12
    Es = np.zeros_like(y_arr)
    Eperp = np.zeros_like(y_arr)
    Es[inside] = np.cos(T * y_arr[inside])
    Eperp[inside] = (tau / max(T, 1e-30)) * np.sin(T * y_arr[inside])

    if not np.isclose(b, a):
        out = ~inside
        sh = np.sinh(tau * (a - b))
        Es[out] = np.cos(T * b) * np.sinh(tau * (a - np.abs(y_arr[out]))) / sh
        Eperp[out] = (
            np.sign(y_arr[out])
            * np.cos(T * b)
            * np.cosh(tau * (a - np.abs(y_arr[out])))
            / sh
        )
    J1s = np.where(inside, Es, 0.0)
    return Es, Eperp, J1s, float(T), float(tau), float(R)


def extract_space_charge_doublet(
    trace: np.ndarray,
    dt: float,
    f0_expected: float,
    wp_expected: float,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Extract fast and slow space-charge wave angular frequencies `(omega_fast,
    omega_slow, omega_q)` and normalized FFT spectrum from a complex Bloch
    time series `trace(t_n)`.

    Parameters
    ----------
    trace : ndarray of complex
        Complex electric-field probe trace sampled at interval `dt`.
    dt : float
        Time step [s].
    f0_expected : float
        Nominal carrier modulation frequency `beta * u0 / (2*pi)` [Hz].
    wp_expected : float
        Non-relativistic plasma angular frequency [rad/s].

    Returns
    -------
    omega_fast, omega_slow, omega_q : float
        Extracted fast, slow, and reduced space-charge angular frequencies [rad/s].
    f_band : ndarray
        Passband frequency vector [Hz].
    spec_norm : ndarray
        Normalized magnitude spectrum in the passband [-].
    """
    nt = len(trace)
    win = np.hanning(nt)
    n_fft = max(131072, 1 << int(np.ceil(np.log2(nt * 16))))
    spec = np.abs(np.fft.fft(trace * win, n=n_fft))
    freqs = np.fft.fftfreq(n_fft, d=dt)

    pos = freqs > 0
    f_pos = freqs[pos]
    s_pos = spec[pos]

    fp = wp_expected / (2.0 * np.pi)
    half_bw = max(2.2 * fp, 0.45 * f0_expected)
    band = (f_pos > max(0.05 * f0_expected, f0_expected - half_bw)) & (
        f_pos < f0_expected + half_bw
    )
    f_band = f_pos[band]
    s_band = s_pos[band]

    def _interp_peak(mask_sub: np.ndarray) -> float:
        idx_sub = np.where(mask_sub)[0]
        k = int(idx_sub[np.argmax(s_band[mask_sub])])
        if 0 < k < len(s_band) - 1:
            y0, y1, y2 = np.log(s_band[k - 1 : k + 2] + 1e-30)
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-30:
                delta = 0.5 * (y0 - y2) / denom
                df = f_band[1] - f_band[0]
                return float(f_band[k] + delta * df)
        return float(f_band[k])

    f_slow = _interp_peak(f_band < f0_expected)
    f_fast = _interp_peak(f_band > f0_expected)
    omega_slow = 2.0 * np.pi * f_slow
    omega_fast = 2.0 * np.pi * f_fast
    omega_q = 0.5 * (omega_fast - omega_slow)

    spec_norm = s_band / max(float(np.max(s_band)), 1e-30)
    return omega_fast, omega_slow, omega_q, f_band, spec_norm


class LinearizedBeamSimulation:
    """
    Declarative wrapper for a 2D complex-Bloch `LinearizedBeam` simulation
    (Tutorial 09-01).

    Computes the grid axes, CFL time step, and analytical Branch-Mihran
    reference values without allocating `GridFIT3D` or `SolverFIT3D` until
    `build()` or `run()` is called.
    """

    def __init__(
        self,
        b_half: float = 0.5e-3,
        a_half: float = 2.0e-3,
        f0: float = 5.0e9,
        u0: float = U0_DEFAULT,
        fp: float = 1.35e9,
        nx: int = 24,
        ny: int = 40,
        n_beat_periods: int = 3,
        cfln: float = 0.75,
        n_freqs: int = 101,
        use_gpu: bool = False,
    ) -> None:
        self.b_half = float(b_half)
        self.a_half = float(a_half)
        self.f0 = float(f0)
        self.u0 = float(u0)
        self.fp = float(fp)
        self.wp = float(2.0 * np.pi * self.fp)
        self.nx = int(nx)
        self.ny = int(ny)
        self.n_beat_periods = int(n_beat_periods)
        self.cfln = float(cfln)
        self.use_gpu = bool(use_gpu)

        omega0 = 2.0 * np.pi * self.f0
        self.beta = float(omega0 / self.u0)
        _, self.gamma0 = relativistic_gamma(u0=self.u0)
        self.beam_voltage_v = float((self.gamma0 - 1.0) * m_e * c_light**2 / q_e)
        self.lx = float(2.0 * np.pi / self.beta)
        self.dx = self.lx / self.nx
        self.dy = (2.0 * self.a_half) / self.ny
        self.dz = self.dx

        self._axes = [
            np.linspace(0.0, self.lx, self.nx + 1),
            np.linspace(-self.a_half, self.a_half, self.ny + 1),
            np.array([-0.5 * self.dz, 0.5 * self.dz], dtype=float),
        ]
        self.bc_low = ["bloch", "pec", "periodic"]
        self.bc_high = ["bloch", "pec", "periodic"]
        self.n_pml = 0
        self.dtype = np.complex128
        self.k_bloch = [-self.beta, 0.0, 0.0]

        inv_sq_sum = 1.0 / (self.dx**2) + 1.0 / (self.dy**2) + 1.0 / (self.dz**2)
        self.dt_s = float(self.cfln / (c_light * np.sqrt(inv_sq_sum)))

        self.R_analytic = float(
            reduction_factor_planar(omega0, self.u0, self.b_half, a=self.a_half)
        )
        omega_fast_th, omega_slow_th = space_charge_wave_dispersion(
            self.beta, self.u0, self.wp, R=self.R_analytic
        )
        self.omega_fast_analytic = float(omega_fast_th)
        self.omega_slow_analytic = float(omega_slow_th)
        self.omega_q_analytic = float(0.5 * (omega_fast_th - omega_slow_th))

        t_beat = 2.0 * np.pi / max(self.omega_q_analytic, 0.1 * self.wp)
        self.max_steps_default = max(
            int(np.ceil(self.n_beat_periods * t_beat / self.dt_s)), 1600
        )

        half_bw = max(2.2 * self.fp, 0.45 * self.f0)
        self.f_min = float(max(0.05 * self.f0, self.f0 - half_bw))
        self.f_max = float(self.f0 + half_bw)
        self.f_center = 0.5 * (self.f_min + self.f_max)
        self.frequencies = np.linspace(self.f_min, self.f_max, int(n_freqs))
        self.cells_per_wavelength = float(self.nx)

        # Sheet-beam region represented as a vacuum Box for mesh visualization
        self.structures = [
            Box(
                (0.5 * self.lx, 0.0, 0.0),
                (self.lx, 2.0 * self.b_half, self.dz),
                1.0,
            )
        ]
        self.design = {
            "b_half": self.b_half,
            "a_half": self.a_half,
            "filling_ratio": float(self.b_half / self.a_half),
            "f0": self.f0,
            "u0": self.u0,
            "fp": self.fp,
            "wp": self.wp,
            "beta": self.beta,
            "gamma0": self.gamma0,
            "beam_voltage_v": self.beam_voltage_v,
            "lambda_e_m": self.lx,
            "cells_across_beam": float(self.b_half / self.dy),
            "R_analytic": self.R_analytic,
            "omega_fast_analytic": self.omega_fast_analytic,
            "omega_slow_analytic": self.omega_slow_analytic,
            "omega_q_analytic": self.omega_q_analytic,
            "f_fast_analytic_hz": float(self.omega_fast_analytic / (2.0 * np.pi)),
            "f_slow_analytic_hz": float(self.omega_slow_analytic / (2.0 * np.pi)),
            "f_q_analytic_hz": float(self.omega_q_analytic / (2.0 * np.pi)),
        }
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "complex128",
            "cpml": False,
        }

        self.grid: GridFIT3D | None = None
        self.solver: SolverFIT3D | None = None
        self.beam: LinearizedBeam | None = None
        self.n_steps: int = 0
        self.Nt_max: int = self.max_steps_default
        self.stopped_by: str = "fixed_steps"
        self.trace_Ex: np.ndarray | None = None
        self.metrics: dict[str, float] | None = None
        self.spectra: dict[str, Any] | None = None

    def _axis(self, axis: int) -> np.ndarray:
        return self._axes[int(axis)]

    def build(self) -> SolverFIT3D:
        """Instantiate `GridFIT3D`, complex Bloch `SolverFIT3D`, and `LinearizedBeam`."""
        self.grid = GridFIT3D(
            0.0,
            self.lx,
            -self.a_half,
            self.a_half,
            -0.5 * self.dz,
            0.5 * self.dz,
            self.nx + 1,
            self.ny + 1,
            2,
            verbose=0,
        )
        self.solver = SolverFIT3D(
            self.grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            k_bloch=self.k_bloch,
            dtype=np.complex128,
            cfln=self.cfln,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        self.beam = LinearizedBeam(
            u0=self.u0,
            omega_p=self.wp,
            axis="x",
            half_thickness=self.b_half,
            solver=self.solver,
        )
        return self.solver

    def run(
        self,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> LinearizedBeamSimulation:
        """
        Seed the fundamental planar TM eigenmode and evolve the coupled
        `SolverFIT3D` + `LinearizedBeam` system in time.
        """
        _ = kwargs
        if self.solver is None or self.beam is None:
            self.build()
        assert self.solver is not None and self.beam is not None
        assert self.grid is not None

        omega0 = 2.0 * np.pi * self.f0
        y_nodes = self.grid.y[: self.solver.Ny]
        Es_prof, _, _, _, _, _ = planar_tm_eigenmode(
            y_nodes, omega0, self.u0, self.b_half, self.a_half
        )
        phase = np.exp(-1j * self.beta * self.beam.s_coords)[:, None]
        self.beam.v1[:] = 1.0e4 * phase * Es_prof[self.beam.keep_lines][None, :]
        self.solver.one_step()

        self.Nt_max = self.max_steps_default
        if max_steps is not None and int(max_steps) < self.max_steps_default:
            nt_run = int(max_steps)
            self.stopped_by = "step_budget"
        else:
            nt_run = self.max_steps_default
            self.stopped_by = "fixed_steps"
        trace_Ex = np.zeros(nt_run, dtype=np.complex128)
        iy_mid = self.solver.Ny // 2
        ix_probe = self.nx // 4

        for n in range(nt_run):
            self.solver.one_step()
            trace_Ex[n] = self.solver.E[ix_probe, iy_mid, 0, "x"]

        self.n_steps = int(nt_run)
        self.trace_Ex = trace_Ex

        omega_fast, omega_slow, omega_q_meas, f_band, spec_norm = (
            extract_space_charge_doublet(
                trace_Ex, float(self.solver.dt), self.f0, self.wp
            )
        )
        R_fit = float(omega_q_meas * (self.gamma0**1.5) / self.wp)
        f_fast_hz = float(omega_fast / (2.0 * np.pi))
        f_slow_hz = float(omega_slow / (2.0 * np.pi))
        f_q_hz = float(omega_q_meas / (2.0 * np.pi))

        self.metrics = {
            "f_fast_hz": f_fast_hz,
            "f_slow_hz": f_slow_hz,
            "f_q_hz": f_q_hz,
            "omega_fast": float(omega_fast),
            "omega_slow": float(omega_slow),
            "omega_q": float(omega_q_meas),
            "R_fit": R_fit,
            "R_analytic": self.R_analytic,
            "f_fast_analytic_hz": float(self.omega_fast_analytic / (2.0 * np.pi)),
            "f_slow_analytic_hz": float(self.omega_slow_analytic / (2.0 * np.pi)),
            "f_q_analytic_hz": float(self.omega_q_analytic / (2.0 * np.pi)),
            "omega_fast_analytic": self.omega_fast_analytic,
            "omega_slow_analytic": self.omega_slow_analytic,
            "omega_q_analytic": self.omega_q_analytic,
            "rel_error_R": float(
                abs(R_fit - self.R_analytic) / max(self.R_analytic, 1e-30)
            ),
            "rel_error_omega_q": float(
                abs(omega_q_meas - self.omega_q_analytic)
                / max(self.omega_q_analytic, 1e-30)
            ),
        }
        self.spectra = {
            "f_hz": [float(v) for v in f_band],
            "spectrum": [float(v) for v in spec_norm],
        }
        return self


def space_charge_wave_bloch_2d(
    b_half: float = 0.5e-3,
    a_half: float = 2.0e-3,
    f0: float = 5.0e9,
    u0: float = U0_DEFAULT,
    fp: float = 1.35e9,
    nx: int = 24,
    ny: int = 40,
    n_beat_periods: int = 3,
    **simulation_kwargs: Any,
) -> LinearizedBeamSimulation:
    """
    2D planar sheet-beam space-charge wave Bloch cell in a parallel-plate PEC
    drift tunnel (Tutorial 09-01).

    Models a cold relativistic electron sheet beam of half-thickness `b_half`
    drifting at velocity `u0` along `x` inside a grounded PEC tunnel of
    half-height `a_half` (`y in [-a_half, a_half]`). A complex Bloch boundary
    condition at the synchronous carrier wavenumber `beta = 2*pi*f0 / u0`
    excites the fast and slow space-charge wave doublet
    `omega_+- = beta * u0 +- R * omega_p / gamma_0^(3/2)`.

    Parameters
    ----------
    b_half : float, optional
        Sheet-beam half-thickness along y [m]. Default 0.5 mm.
    a_half : float, optional
        Parallel-plate PEC drift-tunnel half-height along y [m]. Default 2.0 mm.
    f0 : float, optional
        Synchronous modulation carrier frequency [Hz]. Default 5.0 GHz.
    u0 : float, optional
        DC axial beam drift velocity [m/s]. Default 0.16 c (~4.797e7 m/s, 6.70 kV).
    fp : float, optional
        Non-relativistic electron beam plasma frequency [Hz]. Default 1.35 GHz.
    nx : int, optional
        Number of grid cells per electronic wavelength along x [cells]. Default 24.
    ny : int, optional
        Number of grid cells across the full tunnel height 2*a_half along y [cells]. Default 40.
    n_beat_periods : int, optional
        Number of space-charge wave beat periods to simulate [periods]. Default 3.
    **simulation_kwargs
        Optional extra configuration keywords (`n_freqs`, `use_gpu`).

    Returns
    -------
    LinearizedBeamSimulation
        Configured 2D Bloch space-charge wave simulation. Call `sim.run()` and
        analyze with `space_charge_wave_results(sim)`.
    """
    if float(b_half) <= 0.0 or float(a_half) < float(b_half):
        raise ValueError(
            f"Require 0 < b_half <= a_half, got b_half={b_half}, a_half={a_half}."
        )
    if float(f0) <= 0.0 or float(fp) <= 0.0:
        raise ValueError("Frequencies 'f0' and 'fp' must be > 0.")
    if not (0.0 < float(u0) < c_light):
        raise ValueError(f"Drift velocity 'u0' must satisfy 0 < u0 < c, got {u0}.")
    if int(nx) < 4 or int(ny) < 4:
        raise ValueError("Grid counts 'nx' and 'ny' must be >= 4.")
    if int(n_beat_periods) < 1:
        raise ValueError("Parameter 'n_beat_periods' must be >= 1.")

    return LinearizedBeamSimulation(
        b_half=b_half,
        a_half=a_half,
        f0=f0,
        u0=u0,
        fp=fp,
        nx=nx,
        ny=ny,
        n_beat_periods=n_beat_periods,
        n_freqs=int(simulation_kwargs.get("n_freqs", 101)),
        use_gpu=bool(simulation_kwargs.get("use_gpu", False)),
    )


def space_charge_wave_results(sim: LinearizedBeamSimulation) -> dict[str, Any]:
    """
    Extract fast/slow space-charge wave frequencies, reduced plasma frequency,
    Branch-Mihran reduction factor `R`, and FFT spectrum from a completed
    `LinearizedBeamSimulation`.

    Parameters
    ----------
    sim : LinearizedBeamSimulation
        Simulation instance (runs `sim.run()` automatically if not yet run).

    Returns
    -------
    dict
        Scalar metrics (`f_fast_hz`, `f_slow_hz`, `f_q_hz`, `omega_fast`,
        `omega_slow`, `omega_q`, `R_fit`, `R_analytic`, `rel_error_R`,
        `rel_error_omega_q`, ...) plus `"spectra"` (`f_hz`, `spectrum`).
    """
    if sim.metrics is None or sim.spectra is None:
        sim.run()
    assert sim.metrics is not None and sim.spectra is not None
    return {**sim.metrics, "spectra": dict(sim.spectra)}


class WakeSimulation:
    """
    Declarative wrapper for a 2D staggered-vane SWS wakefield simulation
    driven by a 20 kV electron bunch (`Beam`) with smooth-wall reference
    subtraction and `WakeSolver` (Tutorial 09-05).

    Computes the 1D mesh axes, PEC vane `Box` structures, and CFL time step
    without allocating `GridFIT3D` or `SolverFIT3D` until `run()` is called.
    """

    def __init__(
        self,
        period_m: float = 0.50e-3,
        vane_thickness_m: float = 0.10e-3,
        vane_height_m: float = 0.30e-3,
        half_tunnel_m: float = 0.10e-3,
        sigmaz_m: float = 0.22e-3,
        q_coulomb: float = 1.0e-12,
        n_periods: int = 6,
        n_feat: int = 4,
        wakelength_m: float = 4.0e-3,
        n_freqs: int = 1001,
        use_gpu: bool = False,
    ) -> None:
        self.period_m = float(period_m)
        self.vane_thickness_m = float(vane_thickness_m)
        self.vane_height_m = float(vane_height_m)
        self.half_tunnel_m = float(half_tunnel_m)
        self.sigmaz_m = float(sigmaz_m)
        self.q_coulomb = float(q_coulomb)
        self.n_periods = int(n_periods)
        self.n_feat = int(n_feat)
        self.wakelength_m = float(wakelength_m)
        self.n_freqs = int(n_freqs)
        self.use_gpu = bool(use_gpu)

        # 20 kV electron beam synchronized to the n = -1 backward space harmonic (Tutorial 09-05)
        self.beam_voltage_v: float = 20.0e3
        self.u0, self.gamma0 = relativistic_gamma(voltage=self.beam_voltage_v)
        self.beta = float(self.u0 / c_light)

        self.y_wall = self.half_tunnel_m + self.vane_height_m
        self.taper_scales = (0.25, 0.50)
        n_tap = len(self.taper_scales)
        self.total_periods = self.n_periods + 2 * n_tap
        self.z_buffer_m = 1.5 * self.period_m
        self.z_total_m = 2.0 * self.z_buffer_m + self.total_periods * self.period_m
        self.active_length_m = float(self.n_periods * self.period_m)
        self.z_act_start_m = float(self.z_buffer_m + n_tap * self.period_m)
        self.z_act_end_m = float(self.z_act_start_m + self.active_length_m)
        self.z_vane_min_m = float(
            self.z_buffer_m + 0.25 * self.period_m - 0.5 * self.vane_thickness_m
        )
        self.transverse_width_m = 1.0e-3
        self.x_width_m = 1.0e-3
        self.width_scale = float(self.transverse_width_m / self.x_width_m)

        structures: list[Box] = []
        for k in range(self.total_periods):
            if k < n_tap:
                scale = self.taper_scales[k]
            elif k >= n_tap + self.n_periods:
                scale = self.taper_scales[self.total_periods - 1 - k]
            else:
                scale = 1.0
            hk = float(scale * self.vane_height_m)
            z0 = self.z_buffer_m + k * self.period_m
            z_bot = z0 + 0.25 * self.period_m
            z_top = z0 + 0.75 * self.period_m
            structures.append(
                Box(
                    (0.0, -self.y_wall + 0.5 * hk, z_bot),
                    (self.x_width_m, hk, self.vane_thickness_m),
                    "pec",
                )
            )
            structures.append(
                Box(
                    (0.0, self.y_wall - 0.5 * hk, z_top),
                    (self.x_width_m, hk, self.vane_thickness_m),
                    "pec",
                )
            )
        self.structures = structures

        dy = self.vane_thickness_m / float(self.n_feat)
        dz = self.vane_thickness_m / float(self.n_feat)
        x_ax = np.linspace(-0.5 * self.x_width_m, 0.5 * self.x_width_m, 2)
        ny_intervals = round(2.0 * self.y_wall / dy)
        y_ax = np.linspace(-self.y_wall, self.y_wall, ny_intervals + 1)
        nz_intervals = round(self.z_total_m / dz)
        z_ax = np.linspace(0.0, self.z_total_m, nz_intervals + 1)
        self._axes = [x_ax, y_ax, z_ax]

        self.bc_low = ["periodic", "pec", "cpml"]
        self.bc_high = ["periodic", "pec", "cpml"]
        self.n_pml = 10
        self.cfln = 0.5
        self.dtype = np.float64

        inv_sq_sum = 1.0 / (self.x_width_m**2) + 1.0 / (dy**2) + 1.0 / (dz**2)
        self.dt_s = float(self.cfln / (c_light * np.sqrt(inv_sq_sum)))

        self.ti_s = float(8.548921333333334 * self.sigmaz_m / self.u0)
        self.f_min = float(self.u0 / max(self.z_total_m, 1e-6))
        # Cap impedance band to <= 200 GHz and within the well-conditioned Gaussian
        # bunch spectrum (omega * sigmaz / u0 <= 3.39 -> |lambda(f)| >= 3.17e-3)
        self.f_max = float(min(200.0e9, 0.54 * self.u0 / self.sigmaz_m))
        self.f_center = 0.5 * (self.f_min + self.f_max)
        self.frequencies = np.linspace(0.0, self.f_max, self.n_freqs)
        self.cells_per_wavelength = float((c_light / self.f_max) / dz)

        tmax_default = self.ti_s + (self.z_total_m + self.wakelength_m) / self.u0
        self.max_steps_default = int(np.ceil(tmax_default / self.dt_s))
        ez_history_bytes = float(2 * 8 * self.max_steps_default * len(z_ax))

        self.design = {
            "period_m": self.period_m,
            "vane_thickness_m": self.vane_thickness_m,
            "vane_height_m": self.vane_height_m,
            "half_tunnel_m": self.half_tunnel_m,
            "total_height_m": float(2.0 * self.y_wall),
            "groove_width_m": float(self.period_m - self.vane_thickness_m),
            "active_length_m": self.active_length_m,
            "z_act_start_m": self.z_act_start_m,
            "z_act_end_m": self.z_act_end_m,
            "z_vane_min_m": self.z_vane_min_m,
            "z_total_m": self.z_total_m,
            "n_periods": self.n_periods,
            "n_feat": self.n_feat,
            "beam_voltage_v": self.beam_voltage_v,
            "beta": self.beta,
            "u0_m_s": self.u0,
            "gamma0": self.gamma0,
            "transverse_width_m": self.transverse_width_m,
            "width_scale": self.width_scale,
            "sigmaz_m": self.sigmaz_m,
            "q_coulomb": self.q_coulomb,
            "wakelength_m": self.wakelength_m,
            "f_max_hz": self.f_max,
            "ez_history_bytes": ez_history_bytes,
        }
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "float64",
            "cpml": True,
            "n_solvers": 2,
            "ez_history_bytes": ez_history_bytes,
        }

        self.grid: GridFIT3D | None = None
        self.solver: SolverFIT3D | None = None
        self.wake: WakeSolver | None = None
        self.n_steps: int = 0
        self.Nt_max: int = self.max_steps_default
        self.stopped_by: str = "fixed_steps"
        self.metrics: dict[str, float] | None = None
        self.spectra: dict[str, Any] | None = None

    def _axis(self, axis: int) -> np.ndarray:
        return self._axes[int(axis)]

    def run(
        self,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> WakeSimulation:
        """
        Execute the 2D SWS and smooth-wall reference simulations driven by a
        20 kV `Beam` source (Tutorial 09-05), integrate `ez_scat = ez_sws - ez_ref`
        over the active grating along the synchronous trajectory, and extract
        the wake potential, longitudinal coupling impedance, Pierce impedance,
        loss factor, and light-cone causality metrics.
        """
        _ = kwargs
        self.Nt_max = self.max_steps_default
        if max_steps is not None and int(max_steps) < self.max_steps_default:
            nt_run = int(max_steps)
            self.stopped_by = "step_budget"
            capped_w = (
                nt_run * self.dt_s * self.u0 - self.ti_s * self.u0 - self.z_total_m
            )
            eff_wakelength = max(4.0 * self.dt_s * self.u0, float(capped_w))
        else:
            nt_run = self.max_steps_default
            self.stopped_by = "fixed_steps"
            eff_wakelength = self.wakelength_m

        x_ax, y_ax, z_ax = self._axes
        self.grid = GridFIT3D(x=x_ax, y=y_ax, z=z_ax, verbose=0)
        self.solver = SolverFIT3D(
            self.grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            cfln=self.cfln,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        assign_materials(self.solver, self.structures, self.f_center)
        self.solver.source_type = "direct"

        grid_ref = GridFIT3D(x=x_ax, y=y_ax, z=z_ax, verbose=0)
        solver_ref = SolverFIT3D(
            grid_ref,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            cfln=self.cfln,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        solver_ref.source_type = "direct"

        beam_sws = Beam(
            xsource=0.0,
            ysource=0.0,
            beta=self.beta,
            q=self.q_coulomb,
            sigmaz=self.sigmaz_m,
            ti=self.ti_s,
        )
        beam_ref = Beam(
            xsource=0.0,
            ysource=0.0,
            beta=self.beta,
            q=self.q_coulomb,
            sigmaz=self.sigmaz_m,
            ti=self.ti_s,
        )

        dt = float(self.solver.dt)
        iy0 = int(np.argmin(np.abs(self.solver.grid.y - 0.0)))
        ez_sws = np.zeros((nt_run, self.solver.Nz), dtype=float)
        ez_ref = np.zeros((nt_run, solver_ref.Nz), dtype=float)
        t_arr = np.arange(nt_run, dtype=float) * dt

        for n in range(nt_run):
            t = float(t_arr[n])
            beam_sws.update(self.solver, t)
            self.solver.one_step()
            ez_sws[n] = self.solver.E[0, iy0, :, "z"]

            beam_ref.update(solver_ref, t)
            solver_ref.one_step()
            ez_ref[n] = solver_ref.E[0, iy0, :, "z"]

        self.n_steps = int(nt_run)

        ez_scat = ez_sws - ez_ref
        z_mid = 0.5 * (self.solver.z[:-1] + self.solver.z[1:])
        z_mask = (z_mid >= self.z_act_start_m) & (z_mid <= self.z_act_end_m)
        z_int = z_mid[z_mask]
        dz_int = self.solver.dz[z_mask]
        ez_int = ez_scat[:, :-1][:, z_mask]

        ds = self.u0 * dt
        ti_loc = self.ti_s + float(z_int[0]) / self.u0
        # Relativistic light-cone precursor bound: no vane-scattered wave can
        # precede the bunch arrival at the first vane z_vane_min_m propagating at c.
        s_causal_4 = (
            -(self.z_act_end_m - self.z_vane_min_m) * (1.0 - self.beta)
            - 4.0 * self.sigmaz_m
        )
        s_causal_5 = (
            -(self.z_act_end_m - self.z_vane_min_m) * (1.0 - self.beta)
            - 5.0 * self.sigmaz_m
        )
        s_start = min(-ti_loc * self.u0, s_causal_5 - 2.0 * self.sigmaz_m)
        s = np.arange(s_start, eff_wakelength, ds)
        wp = np.zeros_like(s)
        z_min_m = float(self.solver.z.min())
        for k in range(len(z_int)):
            ts = (float(z_int[k]) - z_min_m + s) / self.u0 + self.ti_s - 0.5 * dt
            wp += np.interp(ts, t_arr, ez_int[:, k], left=0.0, right=0.0) * float(
                dz_int[k]
            )
        wp = (wp / (self.q_coulomb * 1e12)) * self.width_scale

        self.wake = WakeSolver(
            q=self.q_coulomb,
            sigmaz=self.sigmaz_m,
            beta=self.beta,
            ti=ti_loc,
            wakelength=eff_wakelength,
            fmax=self.f_max,
            save=False,
            verbose=0,
        )
        self.wake.s = s
        self.wake.WP = wp
        self.wake.calc_long_Z(samples=min(self.n_freqs, 1000), fmax=self.f_max)
        k_loss_s = -float(self.wake.calc_loss_factor(save=False))

        s_arr = np.asarray(self.wake.s, dtype=float)
        wp_arr = np.asarray(self.wake.WP, dtype=float)
        f_arr = np.asarray(self.wake.f, dtype=float)
        z_arr = np.asarray(self.wake.Z, dtype=complex)
        lambdaf_arr = np.asarray(self.wake.lambdaf, dtype=complex)
        lambdas_arr = np.asarray(self.wake.lambdas, dtype=float)

        re_z = np.real(z_arr)
        im_z = np.imag(z_arr)
        k_loss_f = float(
            2.0 * 1e-12 * trapezoid(re_z * (np.abs(lambdaf_arr) ** 2), f_arr)
        )
        loss_rel_err = float(abs(k_loss_s - k_loss_f) / max(abs(k_loss_s), 1e-30))

        max_wp = float(np.max(np.abs(wp_arr)))
        ahead_4 = wp_arr[s_arr < s_causal_4]
        ahead_5 = wp_arr[s_arr < s_causal_5]
        causality_4 = (
            float(np.max(np.abs(ahead_4)) / max(max_wp, 1e-30)) if ahead_4.size else 0.0
        )
        causality_5 = (
            float(np.max(np.abs(ahead_5)) / max(max_wp, 1e-30)) if ahead_5.size else 0.0
        )

        i_pk = int(np.argmax(re_z))
        f_peak_hz = float(f_arr[i_pk])
        max_re_z_ohm = float(re_z[i_pk])
        beta_sync = 2.0 * np.pi * f_peak_hz / self.u0
        pierce_k_ohm = float(
            4.0 * max_re_z_ohm / max((beta_sync**2) * (self.active_length_m**2), 1e-30)
        )

        self.metrics = {
            "loss_factor_v_per_pc": k_loss_s,
            "loss_factor_integral_v_per_pc": k_loss_f,
            "loss_factor_rel_error": loss_rel_err,
            "max_re_z_ohm": max_re_z_ohm,
            "f_peak_hz": f_peak_hz,
            "pierce_k_ohm": pierce_k_ohm,
            "max_abs_wp_v_per_pc": max_wp,
            "causality_ahead_ratio": causality_4,
            "causality_ahead_5sigma_ratio": causality_5,
        }
        z_curve = {
            "re": [float(v) for v in re_z],
            "im": [float(v) for v in im_z],
        }
        self.spectra = {
            "f_hz": [float(v) for v in f_arr],
            "Zin": z_curve,
            "Z": dict(z_curve),
            "s_m": [float(v) for v in s_arr],
            "WP": [float(v) for v in wp_arr],
            "lambdas": [float(v) for v in lambdas_arr],
            "lambdaf_abs": [float(v) for v in np.abs(lambdaf_arr)],
        }
        return self


def sws_beam_wake_2d(
    period_m: float = 0.50e-3,
    vane_thickness_m: float = 0.10e-3,
    vane_height_m: float = 0.30e-3,
    half_tunnel_m: float = 0.10e-3,
    sigmaz_m: float = 0.22e-3,
    q_coulomb: float = 1.0e-12,
    n_periods: int = 6,
    n_feat: int = 4,
    wakelength_m: float = 4.0e-3,
    **simulation_kwargs: Any,
) -> WakeSimulation:
    """
    2D staggered double-vane slow-wave structure (SWS) excited by a Gaussian
    electron bunch with smooth-wall reference subtraction and `WakeSolver` (Tutorial 09-05).

    Models a planar glide-symmetric PEC grating of period `period_m`, vane
    thickness `vane_thickness_m`, vane height `vane_height_m`, and beam-tunnel
    half-height `half_tunnel_m` (Karetnikova et al. 2018) with two-stage
    adiabatic vane-height tapers into CPML terminations.

    Parameters
    ----------
    period_m : float, optional
        Grating axial period [m]. Default 0.50 mm.
    vane_thickness_m : float, optional
        PEC vane axial thickness [m]. Default 0.10 mm.
    vane_height_m : float, optional
        PEC vane height [m]. Default 0.30 mm.
    half_tunnel_m : float, optional
        Beam-tunnel half-height [m]. Default 0.10 mm.
    sigmaz_m : float, optional
        Gaussian bunch longitudinal RMS length [m]. Default 0.22 mm.
    q_coulomb : float, optional
        Total bunch charge [C]. Default 1.0 pC.
    n_periods : int, optional
        Number of active SWS grating periods [periods]. Default 6.
    n_feat : int, optional
        Grid cells across the vane thickness [cells]. Default 4.
    wakelength_m : float, optional
        Wake distance integrated behind the bunch [m]. Default 4.0 mm.
    **simulation_kwargs
        Optional extra configuration keywords (`n_freqs`, `use_gpu`).

    Returns
    -------
    WakeSimulation
        Configured 2D SWS wakefield simulation. Call `sim.run()` and analyze
        with `sws_wake_results(sim)`.
    """
    if float(vane_thickness_m) <= 0.0 or float(period_m) <= float(vane_thickness_m):
        raise ValueError("Require 0 < vane_thickness_m < period_m.")
    if float(vane_height_m) <= 0.0 or float(half_tunnel_m) <= 0.0:
        raise ValueError("Dimensions 'vane_height_m' and 'half_tunnel_m' must be > 0.")
    if float(sigmaz_m) <= 0.0 or float(q_coulomb) <= 0.0 or float(wakelength_m) <= 0.0:
        raise ValueError(
            "Parameters 'sigmaz_m', 'q_coulomb', and 'wakelength_m' must be > 0."
        )
    if int(n_periods) < 1 or int(n_feat) < 2:
        raise ValueError("Require n_periods >= 1 and n_feat >= 2.")

    return WakeSimulation(
        period_m=period_m,
        vane_thickness_m=vane_thickness_m,
        vane_height_m=vane_height_m,
        half_tunnel_m=half_tunnel_m,
        sigmaz_m=sigmaz_m,
        q_coulomb=q_coulomb,
        n_periods=n_periods,
        n_feat=n_feat,
        wakelength_m=wakelength_m,
        n_freqs=int(simulation_kwargs.get("n_freqs", 1001)),
        use_gpu=bool(simulation_kwargs.get("use_gpu", False)),
    )


def sws_wake_results(sim: WakeSimulation) -> dict[str, Any]:
    """
    Extract longitudinal wake potential `WP(s)`, coupling impedance `Z(f)`,
    loss factor `k_loss`, Parseval integral check, and causality metrics from
    a `WakeSimulation`.

    Parameters
    ----------
    sim : WakeSimulation
        Simulation instance (runs `sim.run()` automatically if not yet run).

    Returns
    -------
    dict
        Scalar metrics (`loss_factor_v_per_pc`, `loss_factor_integral_v_per_pc`,
        `loss_factor_rel_error`, `max_re_z_ohm`, `f_peak_hz`,
        `max_abs_wp_v_per_pc`, `causality_ahead_ratio`,
        `causality_ahead_5sigma_ratio`) plus `"spectra"` (`f_hz`, `Zin`, `Z`,
        `s_m`, `WP`).
    """
    if sim.metrics is None or sim.spectra is None:
        sim.run()
    assert sim.metrics is not None and sim.spectra is not None
    return {**sim.metrics, "spectra": dict(sim.spectra)}


class AdjointBendSimulation(AdjointSimulation):
    """
    2D 90-degree dielectric waveguide bend `AdjointSimulation` subclass
    (Tutorial 10-01).

    Provides declarative mesh/geometry attributes (`_axis`, `structures`,
    `design_info`, `cells`, `dt_s`, `max_steps_default`, `estimate_kwargs`)
    without allocating `GridFIT3D` or `SolverFIT3D` until `forward()` or
    `run()` is called.
    """

    def __init__(
        self,
        n_grid: int = 44,
        n_design: int = 16,
        nt: int = 420,
        cpl: int = 28,
        eps_wg: float = 6.0,
        rho_init: float = 0.5,
        fd_step: float = 1.0e-5,
        n_pml: int = 6,
        f0: float = 3.0e9,
        n_freqs: int = 11,
        use_gpu: bool = False,
    ) -> None:
        self.n_grid = int(n_grid)
        self.n_design = int(n_design)
        self.nt_default = int(nt)
        self.cpl = int(cpl)
        self.eps_wg = float(eps_wg)
        self.rho_init = float(rho_init)
        self.fd_step = float(fd_step)
        self.n_pml = int(n_pml)
        self.f0 = float(f0)
        self.use_gpu = bool(use_gpu)

        lam0 = c_light / self.f0
        self.dx = float(lam0 / float(self.cpl))
        self.dz = float(10.0 * self.dx)
        self.L = float(self.n_grid * self.dx)
        self.w = float(6.0 * self.dx)
        self.D = float(self.n_design * self.dx)
        self.x_src = float(-0.5 * self.L + (self.n_pml + 3) * self.dx)
        self.y_prb = float(0.5 * self.L - (self.n_pml + 3) * self.dx)

        self.f_min = float(0.85 * self.f0)
        self.f_max = float(1.15 * self.f0)
        self.f_center = self.f0
        self.frequencies = np.linspace(self.f_min, self.f_max, int(n_freqs))
        self.cells_per_wavelength = float(self.cpl / np.sqrt(self.eps_wg))

        self._axes = [
            np.linspace(-0.5 * self.L, 0.5 * self.L, self.n_grid + 1),
            np.linspace(-0.5 * self.L, 0.5 * self.L, self.n_grid + 1),
            np.array([-0.5 * self.dz, 0.5 * self.dz], dtype=float),
        ]
        self.bc_low = ["cpml", "cpml", "periodic"]
        self.bc_high = ["cpml", "cpml", "periodic"]
        self.cfln = 0.5

        inv_sq_sum = 2.0 / (self.dx**2) + 1.0 / (self.dz**2)
        self.dt_s = float(self.cfln / (c_light * np.sqrt(inv_sq_sum)))
        self.max_steps_default = self.nt_default

        self.structures = [
            Box(
                (-0.25 * self.L, 0.0, 0.0), (0.5 * self.L, self.w, self.dz), self.eps_wg
            ),
            Box(
                (0.0, 0.25 * self.L, 0.0), (self.w, 0.5 * self.L, self.dz), self.eps_wg
            ),
            Box(
                (0.0, 0.0, 0.0),
                (self.D, self.D, self.dz),
                1.0 + (self.eps_wg - 1.0) * self.rho_init,
            ),
        ]
        design_edges = int(3 * ((self.n_design + 1) ** 2))
        self.design_info = {
            "n_grid": self.n_grid,
            "n_design": self.n_design,
            "nt": self.nt_default,
            "cpl": self.cpl,
            "dx_m": self.dx,
            "dz_m": self.dz,
            "domain_size_m": self.L,
            "waveguide_width_m": self.w,
            "design_size_m": self.D,
            "eps_wg": self.eps_wg,
            "rho_init": self.rho_init,
            "fd_step": self.fd_step,
            "f0_hz": self.f0,
            "design_edges": design_edges,
        }
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "float64",
            "cpml": True,
            "adjoint": {
                "design_edges": design_edges,
                "store_bytes": 8,
                "extra_forward_solves": 4,
            },
        }

        L_val = self.L
        w_val = self.w
        dz_val = self.dz
        n_grid_val = self.n_grid
        n_pml_val = self.n_pml
        eps_wg_val = self.eps_wg
        use_gpu_val = self.use_gpu

        def make_solver() -> SolverFIT3D:
            grid = GridFIT3D(
                -0.5 * L_val,
                0.5 * L_val,
                -0.5 * L_val,
                0.5 * L_val,
                -0.5 * dz_val,
                0.5 * dz_val,
                n_grid_val + 1,
                n_grid_val + 1,
                2,
                verbose=0,
            )
            solver = SolverFIT3D(
                grid,
                bc_low=["cpml", "cpml", "periodic"],
                bc_high=["cpml", "cpml", "periodic"],
                n_pml=n_pml_val,
                use_gpu=use_gpu_val,
                verbose=0,
            )
            for center, size in (
                ((-0.25 * L_val, 0.0, 0.0), (0.5 * L_val, w_val, 0.0)),
                ((0.0, 0.25 * L_val, 0.0), (w_val, 0.5 * L_val, 0.0)),
            ):
                guide = MaterialGrid(
                    center, size, (1, 1, 1), eps_min=eps_wg_val, eps_max=eps_wg_val
                )
                guide.apply(solver, np.ones((1, 1, 1)))
            self.grid = grid
            self.solver = solver
            return solver

        design_grid = MaterialGrid(
            (0.0, 0.0, 0.0),
            (self.D, self.D, 0.0),
            (self.n_design, self.n_design, 1),
            eps_min=1.0,
            eps_max=self.eps_wg,
            smoothing=None,
        )
        src = CurrentSource(
            GaussianSource(self.f0, 0.65 * self.f0),
            component="z",
            center=(self.x_src, 0.0, 0.0),
            size=(0.0, self.w, 0.0),
        )
        monitors = {
            "probe": DFTMonitor(
                np.array([self.f0], dtype=float),
                components=["Ez"],
                center=(0.0, self.y_prb, 0.0),
                size=(self.w, 0.0, 0.0),
            ),
            "spectrum": DFTMonitor(
                self.frequencies,
                components=["Ez"],
                center=(0.0, self.y_prb, 0.0),
                size=(self.w, 0.0, 0.0),
            ),
        }
        super().__init__(make_solver, [src], monitors, design_grid, self.nt_default)

        self.grid: GridFIT3D | None = None
        self.solver: SolverFIT3D | None = None
        self.n_steps: int = 0
        self.Nt_max: int = self.nt_default
        self.stopped_by: str = "fixed_steps"
        self.gradient: np.ndarray | None = None
        self.metrics: dict[str, float] | None = None
        self.spectra: dict[str, Any] | None = None

    def _axis(self, axis: int) -> np.ndarray:
        return self._axes[int(axis)]

    def run(
        self,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> AdjointBendSimulation:
        """
        Execute forward + reverse-time adjoint (`vjp`) simulation and verify two
        asymmetric off-diagonal interior design pixels against central finite
        differences.
        """
        _ = kwargs
        self.Nt_max = self.nt_default
        if max_steps is not None and int(max_steps) < self.nt_default:
            nt_eff = int(max_steps)
            self.stopped_by = "step_budget"
        else:
            nt_eff = self.nt_default
            self.stopped_by = "fixed_steps"
        self.Nt = nt_eff
        self.n_steps = nt_eff

        rho0 = np.full(self.design.shape, self.rho_init, dtype=np.float64)
        scale = 1.0e20

        out = self.forward(rho0)
        ez_probe = out["probe"]["Ez"]
        ez_spec = out["spectrum"]["Ez"]
        objective = float(scale * np.sum(np.abs(ez_probe) ** 2))
        grad = self.vjp({"probe": {"Ez": 2.0 * scale * ez_probe}})
        self.gradient = grad

        # Verify 2 asymmetric off-diagonal interior design pixels (i0, j0) and
        # (j0, i0) against central finite differences (catches transpose bugs).
        i0 = max(0, min(self.n_design - 1, max(1, (3 * self.n_design) // 16)))
        j0 = max(0, min(self.n_design - 1, (3 * self.n_design) // 4))
        if j0 == i0 and self.n_design > 1:
            j0 = (i0 + 1) % self.n_design
        pixels = [(i0, j0, 0), (j0, i0, 0)]
        h = self.fd_step

        adj_vals: list[float] = []
        fd_vals: list[float] = []
        rel_errs: list[float] = []
        for px in pixels:
            pert = np.zeros_like(rho0)
            pert[px] = h
            out_p = self.forward(rho0 + pert, record=False)
            out_m = self.forward(rho0 - pert, record=False)
            fp = float(scale * np.sum(np.abs(out_p["probe"]["Ez"]) ** 2))
            fm = float(scale * np.sum(np.abs(out_m["probe"]["Ez"]) ** 2))
            fd_val = float((fp - fm) / (2.0 * h))
            adj_val = float(grad[px])
            err = float(abs(fd_val - adj_val) / max(abs(adj_val), abs(fd_val), 1e-30))
            adj_vals.append(adj_val)
            fd_vals.append(fd_val)
            rel_errs.append(err)

        probe_rms = np.sqrt(np.sum(np.abs(ez_spec) ** 2, axis=(1, 2, 3)))
        probe_spectrum = probe_rms / max(float(np.max(probe_rms)), 1e-30)

        self.metrics = {
            "objective": objective,
            "grad_norm": float(np.linalg.norm(grad)),
            "grad_max_abs": float(np.max(np.abs(grad))),
            "grad_mean": float(np.mean(grad)),
            "grad_min": float(np.min(grad)),
            "grad_max": float(np.max(grad)),
            "fd_step": h,
            "grad_adj_px0": adj_vals[0],
            "grad_fd_px0": fd_vals[0],
            "fd_rel_error_px0": rel_errs[0],
            "grad_adj_px1": adj_vals[1],
            "grad_fd_px1": fd_vals[1],
            "fd_rel_error_px1": rel_errs[1],
            "fd_max_rel_error": float(max(rel_errs)),
        }
        self.spectra = {
            "f_hz": [float(v) for v in self.frequencies],
            "spectrum": [float(v) for v in probe_spectrum],
            "gradient_flat": [float(v) for v in grad[:, :, 0].ravel()],
        }
        return self


def adjoint_bend_gradient_2d(
    n_grid: int = 44,
    n_design: int = 16,
    nt: int = 420,
    cpl: int = 28,
    eps_wg: float = 6.0,
    rho_init: float = 0.5,
    fd_step: float = 1.0e-5,
    **simulation_kwargs: Any,
) -> AdjointBendSimulation:
    """
    2D 90-degree dielectric waveguide bend discrete-time adjoint gradient
    simulation (Tutorial 10-01).

    Constructs a 2D TM_z (`Ez, Hx, Hy`) dielectric waveguide bend with input
    and output waveguide arms of relative permittivity `eps_wg` and a central
    `n_design x n_design` `MaterialGrid` design region `eps_r(rho) in [1, eps_wg]`.
    Running the simulation evaluates the guided transmission objective at the
    output `DFTMonitor`, computes the exact discrete-time adjoint gradient
    `dJ/drho` via `AdjointSimulation.vjp`, and checks two interior design pixels
    against central finite differences of step `fd_step`.

    Parameters
    ----------
    n_grid : int, optional
        Number of 2D grid cells per side along x and y [cells]. Default 44.
    n_design : int, optional
        Number of design-region grid nodes per side along x and y [cells]. Default 16.
    nt : int, optional
        Number of leapfrog time steps [steps]. Default 420.
    cpl : int, optional
        Grid cells per vacuum wavelength at 3.0 GHz [cells]. Default 28.
    eps_wg : float, optional
        Relative permittivity of the waveguide arms and upper design bound [-]. Default 6.0.
    rho_init : float, optional
        Initial uniform design density in (0, 1) [-]. Default 0.5.
    fd_step : float, optional
        Central finite-difference perturbation step size [-]. Default 1e-5.
    **simulation_kwargs
        Optional extra configuration keywords (`n_freqs`, `use_gpu`).

    Returns
    -------
    AdjointBendSimulation
        Configured `AdjointSimulation` subclass. Call `sim.run()` and analyze
        with `adjoint_bend_results(sim)`.
    """
    if int(n_grid) < 16 or int(n_design) < 2:
        raise ValueError("Require n_grid >= 16 and n_design >= 2.")
    if int(n_design) >= int(n_grid) - 12:
        raise ValueError(
            f"Design region n_design={n_design} must fit inside interior (n_grid - 12 = {int(n_grid) - 12})."
        )
    if int(nt) < 10 or int(cpl) < 8:
        raise ValueError("Require nt >= 10 and cpl >= 8.")
    if float(eps_wg) <= 1.0:
        raise ValueError(f"Waveguide permittivity 'eps_wg' must be > 1, got {eps_wg}.")
    if not (0.0 <= float(rho_init) <= 1.0):
        raise ValueError(f"Parameter 'rho_init' must be in [0, 1], got {rho_init}.")
    if not (1e-12 <= float(fd_step) <= 0.1):
        raise ValueError(f"Parameter 'fd_step' must be in [1e-12, 0.1], got {fd_step}.")

    return AdjointBendSimulation(
        n_grid=n_grid,
        n_design=n_design,
        nt=nt,
        cpl=cpl,
        eps_wg=eps_wg,
        rho_init=rho_init,
        fd_step=fd_step,
        n_freqs=int(simulation_kwargs.get("n_freqs", 11)),
        use_gpu=bool(simulation_kwargs.get("use_gpu", False)),
    )


def adjoint_bend_results(sim: AdjointBendSimulation) -> dict[str, Any]:
    """
    Extract objective value, adjoint gradient summary statistics, and 2-pixel
    central finite-difference verification metrics from an
    `AdjointBendSimulation`.

    Parameters
    ----------
    sim : AdjointBendSimulation
        Simulation instance (runs `sim.run()` automatically if not yet run).

    Returns
    -------
    dict
        Scalar metrics (`objective`, `grad_norm`, `grad_max_abs`, `grad_mean`,
        `grad_min`, `grad_max`, `fd_step`, `grad_adj_px0`, `grad_fd_px0`,
        `fd_rel_error_px0`, `grad_adj_px1`, `grad_fd_px1`, `fd_rel_error_px1`,
        `fd_max_rel_error`) plus `"spectra"` (`f_hz`, `spectrum`,
        `gradient_flat`).
    """
    if sim.metrics is None or sim.spectra is None:
        sim.run()
    assert sim.metrics is not None and sim.spectra is not None
    return {**sim.metrics, "spectra": dict(sim.spectra)}
