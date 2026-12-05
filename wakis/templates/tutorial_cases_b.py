# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Reusable simulation template builders and result analyzers derived from
Chapters 07-08 of the Wakis tutorial textbook:

- `soi_euler_bend` (`tutorials/06_guided_waves/06-02_euler_bend`):
  2D effective-index (EIM) silicon-on-insulator (SOI) 90-degree hybrid Euler
  vs. circular waveguide bend (Fujisawa et al., Opt. Express 2017).
- `soi_y_junction` (`tutorials/06_guided_waves/06-01_y_junction`):
  2D effective-index (EIM) SOI 1x2 multimode spline Y-junction optical power
  splitter (Zhang et al., Opt. Express 2013).
- `quasi_bic_metasurface` (`tutorials/07_periodic_structures/07-03_quasi_bic_metasurface`):
  2D TE dimerized silicon bar-pair metasurface exhibiting a symmetry-protected
  bound state in the continuum (BIC) with Fano resonance and radiative quality
  factor scaling $Q_{\\mathrm{rad}} \\propto \\alpha^{-2}$ (Koshelev et al., PRL 2018).
- `slanted_grating_coupler` (`tutorials/07_periodic_structures/07-05_slanted_grating_coupler`):
  2D Floquet slanted/blazed high-index surface-relief in-coupler grating with
  Kottke conformal subpixel smoothing (Levola 2006; Wang & Ma 2023).
- `dfb_laser_1d` (`tutorials/08_light_sources/08-07_dfb_laser`):
  1D index-coupled distributed-feedback (DFB) laser resonator with optional
  quarter-wave phase shift and saturable gain (Kogelnik & Shank 1972; Haus & Shank 1976).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0
from scipy.optimize import brentq, curve_fit, root

from ..diffraction import DiffractionMonitor
from ..floquet import (
    FloquetCell,
    FloquetPort,
    _build_plane_wave_source,
    grating_angles,
    rcwa_1d_grating,
)
from ..gain import SaturableGain
from ..mode_solver import ModeMonitor, ModeSource
from ..resonances import ResonanceMonitor, harminv
from ..solverFIT3D import SolverFIT3D
from ..sources import CurrentSource, GaussianSource
from . import meshing
from .photonics import (
    PHOTONIC_MATERIALS,
    PolySlab,
    Port,
    arc,
    euler_bend,
    n_to_eps,
    sbend,
    slab_neff,
    spline_taper,
)
from .shapes import Box
from .simulation import Simulation

__all__ = [
    "analytical_circular_bend_loss_db",
    "bragg_slant_angle_deg",
    "dfb_laser_1d",
    "dfb_laser_1d_results",
    "quasi_bic_metasurface",
    "quasi_bic_metasurface_results",
    "rcwa_multilayer_1d",
    "rcwa_qbic_fano_reference",
    "slanted_grating_coupler",
    "slanted_grating_coupler_results",
    "soi_euler_bend",
    "soi_euler_bend_results",
    "soi_y_junction",
    "soi_y_junction_results",
    "solve_cwt_qws",
    "solve_cwt_uniform",
]


# ==============================================================================
# Shared 2D Effective-Index Photonic Circuit Simulation Base
# ==============================================================================


class _Photonic2DSimulation(Simulation):
    """
    `Simulation` subclass for 2D effective-index (EIM) photonic integrated
    circuits with custom graded Cartesian axes and multi-port `ModeMonitor`s.
    """

    def __init__(
        self,
        f_min: float,
        f_max: float,
        structures: list[Any],
        ports: list[Port],
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        z_axis: np.ndarray,
        n_core: float,
        n_clad: float,
        n_eff_slab: float,
        default_energy_decay: float = 5e-4,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            f_min,
            f_max,
            structures=structures,
            boundaries=(["cpml", "cpml", "periodic"], ["cpml", "cpml", "periodic"]),
            **kwargs,
        )
        self._custom_axes = (
            np.asarray(x_axis, dtype=float),
            np.asarray(y_axis, dtype=float),
            np.asarray(z_axis, dtype=float),
        )
        self.ports = list(ports)
        self.port_map = {p.name: p for p in self.ports}
        self.n_core = float(n_core)
        self.n_clad = float(n_clad)
        self.n_eff_slab = float(n_eff_slab)
        self._default_energy_decay = float(default_energy_decay)
        n_comp_extra = int(len(x_axis) * len(y_axis))
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "float64",
            "runner_storage_bytes": float(48e6 + 953.0 * n_comp_extra),
        }
        self.stopped_by: str = "energy_decay"

        # Configure broadband Gaussian pulse matching PhotonicCircuit
        self.pulse = GaussianSource(
            frequency=self.f_center,
            fwidth=0.5 * (self.f_max - self.f_min),
        )

        lx = float(self._custom_axes[0][-1] - self._custom_axes[0][0])
        ly = float(self._custom_axes[1][-1] - self._custom_axes[1][0])
        transit = np.hypot(lx, ly) * self.n_core / c_light
        self._max_sim_time = float(self.pulse.end_time + 15.0 * transit)

        self._setup_ports_and_monitors()

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[int(axis)].copy()

    def _port_plane_args(self, port: Port) -> tuple[np.ndarray, np.ndarray, int]:
        x_ax, y_ax, z_ax = self._custom_axes
        center = port.center.copy()
        size = port.size.copy()
        center[2] = 0.5 * float(z_ax[0] + z_ax[-1])
        size[2] = np.inf
        a = port.axis
        mid_a = 0.5 * float((x_ax[0] + x_ax[-1]) if a == 0 else (y_ax[0] + y_ax[-1]))
        inward = 1 if center[a] <= mid_a else -1
        return center, size, inward

    def _setup_ports_and_monitors(self) -> None:
        in_port = self.ports[0]
        in_center, in_size, in_inward = self._port_plane_args(in_port)
        a_in = in_port.axis
        nodes_a = self._custom_axes[a_in]
        k_mon = int(np.argmin(np.abs(nodes_a - in_center[a_in])))
        k_src = int(np.clip(k_mon - 2 * in_inward, 2, len(nodes_a) - 3))
        src_center = in_center.copy()
        src_center[a_in] = float(nodes_a[k_src])

        self.add_source(
            ModeSource(
                self.pulse,
                center=tuple(float(v) for v in src_center),
                size=tuple(float(v) for v in in_size),
                direction="+" if in_inward > 0 else "-",
                mode_index=in_port.mode_index,
                mode_frequency=self.f_center,
            )
        )
        for p in self.ports:
            p_center, p_size, _ = self._port_plane_args(p)
            self.add_monitor(
                p.name,
                ModeMonitor(
                    self.frequencies,
                    center=tuple(float(v) for v in p_center),
                    size=tuple(float(v) for v in p_size),
                    n_modes=p.mode_index + 1,
                    mode_frequency=self.f_center,
                ),
            )

    def _new_solver(self, with_structures: bool) -> SolverFIT3D:
        solver = super()._new_solver(with_structures=with_structures)
        # Restrict 2D EIM to in-plane quasi-TE (Ex, Ey, Hz) by zeroing ieps_z
        solver.ieps[:, :, :, "z"] = 0.0
        return solver

    def run(
        self,
        energy_decay: float | None = None,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _Photonic2DSimulation:
        if energy_decay is None:
            energy_decay = self._default_energy_decay
        budget_cut = max_time is not None and float(max_time) < self._max_sim_time
        if max_time is None:
            eff_time = self._max_sim_time
        else:
            eff_time = min(float(max_time), self._max_sim_time)
        super().run(
            energy_decay=energy_decay,
            max_time=eff_time,
            reference=reference,
        )
        if energy_decay is not None and energy_decay > 0.0:
            self.stopped_by = (
                "energy_decay" if self.n_steps < self.Nt_max else "step_budget"
            )
        else:
            self.stopped_by = "step_budget" if budget_cut else "fixed_steps"
        return self

    def port_s_parameters(self) -> dict[tuple[str, str], np.ndarray]:
        """Extract normalized complex S-parameters `S[(out_port, in_port)](f)`."""
        in_port = self.ports[0]
        _, _, in_inward = self._port_plane_args(in_port)
        a_plus_in, a_minus_in = self.monitor(in_port.name).get_amplitudes(
            in_port.mode_index
        )
        a_inc = a_plus_in if in_inward > 0 else a_minus_in
        s_mat: dict[tuple[str, str], np.ndarray] = {}
        for p in self.ports:
            _, _, p_inward = self._port_plane_args(p)
            a_p, a_m = self.monitor(p.name).get_amplitudes(p.mode_index)
            b_out = a_m if p_inward > 0 else a_p
            s_mat[(p.name, in_port.name)] = b_out / a_inc
        return s_mat


# ==============================================================================
# 1. Ch06 `soi_euler_bend` (from tutorials/06_guided_waves/06-02_euler_bend)
# ==============================================================================


def analytical_circular_bend_loss_db(
    r_eff_m: float | np.ndarray,
    w_wg: float = 0.40e-6,
    n_eff: float | None = None,
    wl: float = 1.55e-6,
    h_si: float = 210e-9,
) -> float | np.ndarray:
    """
    Conformal-mapping Gaussian mode-mismatch estimate of the two-junction
    transition insertion loss [dB] of a 90-degree circular waveguide bend of
    radius `r_eff_m` [m] (`tutorials/06_guided_waves/06-02_euler_bend`).

    When `n_eff` is omitted (`None`), the 2D effective-index method (EIM)
    channel effective index is solved directly from `h_si` and `w_wg` at `wl`
    using a vertical TE slab reduction followed by a lateral TM slab reduction
    (the in-plane electric field is normal to the lateral waveguide sidewalls).
    """
    if n_eff is None:
        n_core = float(PHOTONIC_MATERIALS["Si"])
        n_clad = float(PHOTONIC_MATERIALS["SiO2"])
        n_eff_slab = float(
            slab_neff(n_core, n_clad, float(h_si), float(wl), polarization="TE")
        )
        n_eff = float(
            slab_neff(n_eff_slab, n_clad, float(w_wg), float(wl), polarization="TM")
        )
    r_arr = np.asarray(r_eff_m, dtype=float)
    k0 = 2.0 * np.pi / float(wl)
    sigma_0 = 0.435 * float(w_wg)
    delta_u = (k0 * float(n_eff)) ** 2 * (sigma_0**4) / r_arr
    overlap_two_junc = np.exp(-((delta_u / sigma_0) ** 2))
    loss = -10.0 * np.log10(np.maximum(overlap_two_junc, 1e-12))
    return float(loss) if np.ndim(r_eff_m) == 0 else loss


def soi_euler_bend(
    r_eff: float = 4.0e-6,
    width: float = 0.40e-6,
    h_si: float = 210e-9,
    p: float = 0.4108,
    wavelength_min: float = 1.50e-6,
    wavelength_max: float = 1.60e-6,
    cells_per_wavelength: float = 12.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    Compact 90-degree silicon-on-insulator (SOI) waveguide bend in the 2D
    effective-index method (EIM) with Kottke subpixel smoothing and a
    mirror-symmetric graded Cartesian mesh (`06-02_euler_bend`).

    Models a single-mode silicon strip waveguide connecting an input waveguide
    along +x (`y = 0, x <= 0`) to an orthogonal output waveguide along +y
    (`x = r_eff, y >= r_eff`). Setting `p = 0.0` builds a constant-radius
    circular 90-degree arc (`R = r_eff`), whereas `0 < p <= 1` builds a
    clothoid-transition Euler 90-degree bend of exact footprint `r_eff x r_eff`
    (`p = 0.4108` corresponds to the Fujisawa et al. 2017 hybrid Euler design
    with clothoid parameter `A = 0.6 * r_eff`).

    Parameters
    ----------
    r_eff : float, optional
        Effective 90-degree bend footprint radius [m]. Default 4.0 um.
    width : float, optional
        Silicon strip waveguide core width [m]. Default 0.40 um.
    h_si : float, optional
        Silicon slab thickness [m] for 2D EIM reduction. Default 210 nm.
    p : float, optional
        Euler clothoid fraction between 0.0 (circular arc) and 1.0 (pure
        clothoid). Default 0.4108 (Fujisawa et al. hybrid Euler bend).
    wavelength_min : float, optional
        Lower vacuum wavelength bound [m]. Default 1.50 um.
    wavelength_max : float, optional
        Upper vacuum wavelength bound [m]. Default 1.60 um.
    cells_per_wavelength : float, optional
        Mesh resolution in cells per wavelength inside the 2D EIM slab core.
        Default 12.0.
    **simulation_kwargs
        Additional keyword arguments (`n_freqs`, `max_cell`, `padding`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D EIM `Simulation` with `'in'` and `'out'` mode monitors.
        Analyze with `soi_euler_bend_results`.
    """
    r_eff = float(r_eff)
    width = float(width)
    h_si = float(h_si)
    p = float(p)
    wavelength_min = float(wavelength_min)
    wavelength_max = float(wavelength_max)
    cells_per_wavelength = float(cells_per_wavelength)

    if r_eff <= width:
        raise ValueError(f"r_eff ({r_eff}) must exceed waveguide width ({width}).")
    if width <= 0 or h_si <= 0:
        raise ValueError("width and h_si must be positive.")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Euler parameter p must lie in (0, 1) or equal 0, got {p}.")
    if not (0.0 < wavelength_min < wavelength_max):
        raise ValueError("Require 0 < wavelength_min < wavelength_max.")

    n_core = float(PHOTONIC_MATERIALS["Si"])
    n_clad = float(PHOTONIC_MATERIALS["SiO2"])
    wl_ref = 0.5 * (wavelength_min + wavelength_max)
    n_eff_slab = float(slab_neff(n_core, n_clad, h_si, wl_ref, polarization="TE"))
    # In-plane quasi-TE mode has E normal to the lateral waveguide sidewalls (TM 1D slab)
    n_eff_channel = float(
        slab_neff(n_eff_slab, n_clad, width, wl_ref, polarization="TM")
    )

    n_bend = 161
    hw = 0.5 * width
    straight_ext = 3.00e-6
    port_offset = 1.00e-6
    domain_pad = (
        float(simulation_kwargs.pop("padding"))
        if simulation_kwargs.get("padding") is not None
        else 1.25e-6
    )
    simulation_kwargs.pop("padding", None)

    if p == 0.0:
        bend_poly = arc(
            (0.0, r_eff),
            radius=r_eff,
            width=width,
            theta0=-0.5 * np.pi,
            theta1=0.0,
            n=n_bend,
        )
        r_min = r_eff
        bend_type = "circular"
    else:
        _, cl_unit = euler_bend(1.0, 90.0, width=0.1, p=p, n=n_bend)
        r_min = r_eff / float(cl_unit[-1, 0])
        bend_poly, _ = euler_bend(r_min, 90.0, width=width, p=p, n=n_bend)
        bend_type = "euler"

    x_in = -straight_ext
    y_out = r_eff + straight_ext
    bend_outer = bend_poly[:n_bend]
    bend_inner = bend_poly[n_bend:]
    verts = np.vstack(
        [
            [[x_in, -hw]],
            bend_outer,
            [[r_eff + hw, y_out], [r_eff - hw, y_out]],
            bend_inner,
            [[x_in, +hw]],
        ]
    )

    f_min = c_light / wavelength_max
    f_max = c_light / wavelength_min
    h_core = meshing.cell_size(f_max, n_eff_slab**2, cells_per_wavelength)
    zmin_2d, zmax_2d = -0.5 * h_core, 0.5 * h_core

    xmin, xmax = -domain_pad, r_eff + domain_pad
    ymin, ymax = -domain_pad, r_eff + domain_pad
    margin = 20.0 * wavelength_max
    bg_box = Box(
        center=(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.0),
        size=(xmax - xmin + margin, ymax - ymin + margin, 4.0 * h_core),
        material=n_to_eps(n_clad),
    )
    slab = PolySlab(
        verts,
        z_min=zmin_2d,
        z_max=zmax_2d,
        material=n_to_eps(n_eff_slab),
    )

    scale = 20.0 / max(cells_per_wavelength, 4.0)
    max_cell_user = simulation_kwargs.get("max_cell")
    du_core = float(min(26.64e-9 * scale, width / 4.0))
    du_lead = float(32.0e-9 * scale)
    du_clad = float(68.0e-9 * scale)
    if max_cell_user is not None:
        du_core = min(du_core, float(max_cell_user))
        du_lead = min(du_lead, float(max_cell_user))
        du_clad = min(du_clad, float(max_cell_user))

    n_pml = int(simulation_kwargs.pop("n_pml", 8))
    n_freqs = int(simulation_kwargs.pop("n_freqs", 51))
    core_margin = 0.55 * width
    x_int = meshing.graded_axis(
        [xmin, -core_margin, r_eff + core_margin, xmax],
        [du_lead, du_core, du_clad],
        grading=1.22,
    )
    y_int = r_eff - x_int[::-1]

    def _pad_pml(nodes: np.ndarray) -> np.ndarray:
        lo_pml = nodes[0] - np.arange(n_pml, 0, -1) * (nodes[1] - nodes[0])
        hi_pml = nodes[-1] + np.arange(1, n_pml + 1) * (nodes[-1] - nodes[-2])
        return np.concatenate([lo_pml, nodes, hi_pml])

    x_axis = _pad_pml(x_int)
    y_axis = _pad_pml(y_int)
    z_axis = np.array([zmin_2d, zmax_2d], dtype=float)

    port_span = min(1.60e-6, 1.8 * domain_pad)
    ports = [
        Port(
            "in",
            center=(-port_offset, 0.0, 0.0),
            size=(0.0, port_span, 1.26e-6),
            direction=+1,
        ),
        Port(
            "out",
            center=(r_eff, r_eff + port_offset, 0.0),
            size=(port_span, 0.0, 1.26e-6),
            direction=+1,
        ),
    ]

    sim = _Photonic2DSimulation(
        f_min,
        f_max,
        structures=[bg_box, slab],
        ports=ports,
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        n_core=n_core,
        n_clad=n_clad,
        n_eff_slab=n_eff_slab,
        default_energy_decay=5e-4,
        cells_per_wavelength=cells_per_wavelength,
        n_pml=n_pml,
        n_freqs=n_freqs,
        **simulation_kwargs,
    )
    circ_loss_ref = float(
        analytical_circular_bend_loss_db(
            r_eff, w_wg=width, n_eff=n_eff_channel, wl=wl_ref, h_si=h_si
        )
    )
    sim.design = {
        "r_eff": r_eff,
        "width": width,
        "h_si": h_si,
        "p": p,
        "r_min": float(r_min),
        "bend_type": bend_type,
        "n_eff_slab": n_eff_slab,
        "n_eff_channel": n_eff_channel,
        "circular_loss_ref_db": circ_loss_ref,
    }
    return sim


def soi_euler_bend_results(sim: _Photonic2DSimulation) -> dict[str, Any]:
    """
    Extract S11, S21, bend insertion loss [dB], and power balance from a
    completed `soi_euler_bend` simulation.
    """
    s_mat = sim.port_s_parameters()
    s11 = np.asarray(s_mat[("in", "in")], dtype=complex)
    s21 = np.asarray(s_mat[("out", "in")], dtype=complex)
    trans = np.abs(s21) ** 2
    pb = np.abs(s11) ** 2 + trans
    mean_trans = float(np.mean(trans))
    bend_loss_db = float(-10.0 * np.log10(max(mean_trans, 1e-15)))

    metrics = {
        "max_abs_s11": float(np.max(np.abs(s11))),
        "min_abs_s21": float(np.min(np.abs(s21))),
        "max_abs_s21": float(np.max(np.abs(s21))),
        "mean_transmission": mean_trans,
        "bend_loss_db": bend_loss_db,
        "circular_loss_ref_db": float(sim.design["circular_loss_ref_db"]),
        "power_balance_min": float(np.min(pb)),
        "power_balance_max": float(np.max(pb)),
        "n_eff_slab": float(sim.design["n_eff_slab"]),
        "n_eff_channel": float(sim.design["n_eff_channel"]),
    }
    spectra = {
        "S11": s11,
        "S21": s21,
        "transmission": trans,
        "power_balance": pb,
    }
    return {"metrics": metrics, "spectra": spectra, **metrics, **spectra}


# ==============================================================================
# 2. Ch06 `soi_y_junction` (from tutorials/06_guided_waves/06-01_y_junction)
# ==============================================================================

_Y_JUNCTION_KNOTS_UM = np.array(
    [0.50, 0.50, 0.60, 0.70, 0.90, 1.26, 1.40, 1.40, 1.40, 1.40, 1.31, 1.20, 1.20],
    dtype=float,
)


def soi_y_junction(
    wavelength_min: float = 1.50e-6,
    wavelength_max: float = 1.60e-6,
    w_wg: float = 0.50e-6,
    h_si: float = 220e-9,
    l_junction: float = 2.00e-6,
    l_sbend: float = 2.00e-6,
    tip_gap: float = 200e-9,
    dy_arm: float = 0.55e-6,
    cells_per_wavelength: float = 12.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    1x2 silicon-on-insulator (SOI) Y-junction optical power splitter (Zhang et
    al., Opt. Express 21, 2013) in the 2D effective-index method (EIM) with
    Kottke subpixel smoothing and a mirror-symmetric graded mesh (`06-01_y_junction`).

    Parameters
    ----------
    wavelength_min : float, optional
        Lower vacuum wavelength bound [m]. Default 1.50 um.
    wavelength_max : float, optional
        Upper vacuum wavelength bound [m]. Default 1.60 um.
    w_wg : float, optional
        Input and output strip waveguide width [m]. Default 0.50 um.
    h_si : float, optional
        Silicon core thickness [m]. Default 220 nm.
    l_junction : float, optional
        Length of the 13-knot spline multimode taper section [m]. Default 2.00 um.
    l_sbend : float, optional
        Axial length of the cosine S-bend output arms [m]. Default 2.00 um.
    tip_gap : float, optional
        Bifurcation tip gap between the two output arms at `x = l_junction` [m].
        Default 200 nm.
    dy_arm : float, optional
        Lateral S-bend offset of each output arm [m]. Default 0.55 um.
    cells_per_wavelength : float, optional
        Mesh resolution in cells per wavelength inside the 2D EIM slab core.
        Default 12.0.
    **simulation_kwargs
        Additional keyword arguments (`n_freqs`, `max_cell`, `padding`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D EIM `Simulation` with `'in'`, `'out1'`, and `'out2'`
        mode monitors. Analyze with `soi_y_junction_results`.
    """
    wavelength_min = float(wavelength_min)
    wavelength_max = float(wavelength_max)
    w_wg = float(w_wg)
    h_si = float(h_si)
    l_junction = float(l_junction)
    l_sbend = float(l_sbend)
    tip_gap = float(tip_gap)
    dy_arm = float(dy_arm)
    cells_per_wavelength = float(cells_per_wavelength)

    if not (0.0 < wavelength_min < wavelength_max):
        raise ValueError("Require 0 < wavelength_min < wavelength_max.")
    if min(w_wg, h_si, l_junction, l_sbend, tip_gap, dy_arm) <= 0.0:
        raise ValueError("All Y-junction geometric dimensions must be positive.")

    n_core = float(PHOTONIC_MATERIALS["Si"])
    n_clad = float(PHOTONIC_MATERIALS["SiO2"])
    wl_ref = 0.5 * (wavelength_min + wavelength_max)
    n_eff_slab = float(slab_neff(n_core, n_clad, h_si, wl_ref, polarization="TE"))

    l_in = 1.40e-6
    l_out = 1.20e-6
    y0_arm = 0.5 * (w_wg + tip_gap)
    y_out = y0_arm + dy_arm
    hw = 0.5 * w_wg

    w_end_target = 2.0 * w_wg + tip_gap
    base_knots = _Y_JUNCTION_KNOTS_UM * 1e-6
    w_knots = w_wg + (base_knots - 0.50e-6) * (
        (w_end_target - w_wg) / (1.20e-6 - 0.50e-6)
    )

    n_taper = 160
    n_sbend = 100
    x_in = -l_in
    x_sb_end = l_junction + l_sbend
    x_out = x_sb_end + l_out

    taper_v = spline_taper(l_junction, w_knots, x0=0.0, y0=0.0, n=n_taper)
    taper_bot = taper_v[:n_taper]
    taper_top = taper_v[n_taper:]

    sb_bot_v = sbend(
        (l_junction, -y0_arm),
        dx=l_sbend,
        dy=-dy_arm,
        width=w_wg,
        profile="cosine",
        n=n_sbend,
    )
    sb_bot_outer = sb_bot_v[:n_sbend]
    sb_bot_inner = sb_bot_v[n_sbend:]

    sb_top_v = sbend(
        (l_junction, +y0_arm),
        dx=l_sbend,
        dy=+dy_arm,
        width=w_wg,
        profile="cosine",
        n=n_sbend,
    )
    sb_top_inner = sb_top_v[:n_sbend]
    sb_top_outer = sb_top_v[n_sbend:]

    verts = np.vstack(
        [
            [[x_in, -hw]],
            taper_bot,
            sb_bot_outer[1:],
            [[x_out, -y_out - hw], [x_out, -y_out + hw]],
            sb_bot_inner,
            sb_top_inner,
            [[x_out, +y_out - hw], [x_out, +y_out + hw]],
            sb_top_outer,
            taper_top[1:],
            [[x_in, +hw]],
        ]
    )

    f_min = c_light / wavelength_max
    f_max = c_light / wavelength_min
    h_core = meshing.cell_size(f_max, n_eff_slab**2, cells_per_wavelength)
    zmin_2d, zmax_2d = -0.5 * h_core, 0.5 * h_core

    pad_y = (
        float(simulation_kwargs.pop("padding"))
        if simulation_kwargs.get("padding") is not None
        else 0.95e-6
    )
    simulation_kwargs.pop("padding", None)

    xmin = -1.15e-6
    xmax = x_sb_end + 0.85e-6
    ymax = y_out + max(pad_y, 1.8 * w_wg)
    ymin = -ymax

    margin = 20.0 * wavelength_max
    bg_box = Box(
        center=(0.5 * (xmin + xmax), 0.0, 0.0),
        size=(xmax - xmin + margin, ymax - ymin + margin, 4.0 * h_core),
        material=n_to_eps(n_clad),
    )
    slab = PolySlab(
        verts,
        z_min=zmin_2d,
        z_max=zmax_2d,
        material=n_to_eps(n_eff_slab),
    )

    scale = 28.0 / max(cells_per_wavelength, 4.0)
    dy_tip = float(min(16.67e-9 * scale, 0.25 * tip_gap))
    dy_core = float(18.82e-9 * scale)
    dy_clad = float(52.0e-9 * scale)
    dx_junc = float(18.82e-9 * scale)
    dx_lead = float(24.5e-9 * scale)
    max_cell_user = simulation_kwargs.get("max_cell")
    if max_cell_user is not None:
        mc = float(max_cell_user)
        dy_tip = min(dy_tip, mc)
        dy_core = min(dy_core, mc)
        dy_clad = min(dy_clad, mc)
        dx_junc = min(dx_junc, mc)
        dx_lead = min(dx_lead, mc)

    n_pml = int(simulation_kwargs.pop("n_pml", 8))
    n_freqs = int(simulation_kwargs.pop("n_freqs", 51))

    x_int = meshing.graded_axis(
        [xmin, -0.30 * w_wg, l_junction + 0.80 * w_wg, xmax],
        [dx_lead, dx_junc, dx_lead],
        grading=1.25,
    )
    # Build y >= 0 axis and reflect to guarantee exact y <-> -y grid symmetry
    y_half = meshing.graded_axis(
        [0.0, max(0.5 * tip_gap, 0.10e-6), y_out + 0.02e-6, ymax],
        [dy_tip, dy_core, dy_clad],
        grading=1.25,
    )
    y_int = np.concatenate([-y_half[:0:-1], y_half])

    def _pad_pml(nodes: np.ndarray) -> np.ndarray:
        lo_pml = nodes[0] - np.arange(n_pml, 0, -1) * (nodes[1] - nodes[0])
        hi_pml = nodes[-1] + np.arange(1, n_pml + 1) * (nodes[-1] - nodes[-2])
        return np.concatenate([lo_pml, nodes, hi_pml])

    x_axis = _pad_pml(x_int)
    y_axis = _pad_pml(y_int)
    z_axis = np.array([zmin_2d, zmax_2d], dtype=float)

    x_port_in = -0.80e-6
    x_port_out = x_sb_end + 0.45e-6
    port_span_out = min(1.5e-6, 1.8 * y_out)
    ports = [
        Port(
            "in",
            center=(x_port_in, 0.0, 0.0),
            size=(0.0, 1.8e-6, 0.8e-6),
            direction=+1,
        ),
        Port(
            "out1",
            center=(x_port_out, +y_out, 0.0),
            size=(0.0, port_span_out, 0.8e-6),
            direction=+1,
        ),
        Port(
            "out2",
            center=(x_port_out, -y_out, 0.0),
            size=(0.0, port_span_out, 0.8e-6),
            direction=+1,
        ),
    ]

    sim = _Photonic2DSimulation(
        f_min,
        f_max,
        structures=[bg_box, slab],
        ports=ports,
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        n_core=n_core,
        n_clad=n_clad,
        n_eff_slab=n_eff_slab,
        default_energy_decay=2e-3,
        cells_per_wavelength=cells_per_wavelength,
        n_pml=n_pml,
        n_freqs=n_freqs,
        **simulation_kwargs,
    )
    sim.design = {
        "w_wg": w_wg,
        "h_si": h_si,
        "l_junction": l_junction,
        "l_sbend": l_sbend,
        "tip_gap": tip_gap,
        "dy_arm": dy_arm,
        "y_out": y_out,
        "n_eff_slab": n_eff_slab,
    }
    return sim


def soi_y_junction_results(sim: _Photonic2DSimulation) -> dict[str, Any]:
    """
    Extract 3-port S-parameters (`S11`, `S21`, `S31`), splitting ratio,
    symmetry error, excess loss, and power balance from a completed
    `soi_y_junction` simulation.
    """
    s_mat = sim.port_s_parameters()
    s11 = np.asarray(s_mat[("in", "in")], dtype=complex)
    s21 = np.asarray(s_mat[("out1", "in")], dtype=complex)
    s31 = np.asarray(s_mat[("out2", "in")], dtype=complex)
    t21 = np.abs(s21) ** 2
    t31 = np.abs(s31) ** 2
    trans_total = t21 + t31
    pb = np.abs(s11) ** 2 + trans_total

    mean_t21 = float(np.mean(t21))
    mean_t31 = float(np.mean(t31))
    splitting_ratio = float(mean_t21 / max(mean_t21 + mean_t31, 1e-30))
    max_sym_err = float(np.max(np.abs(s21 - s31)))
    excess_loss_db = float(-10.0 * np.log10(max(float(np.mean(trans_total)), 1e-15)))

    metrics = {
        "max_abs_s11": float(np.max(np.abs(s11))),
        "min_abs_s21": float(np.min(np.abs(s21))),
        "max_abs_s21": float(np.max(np.abs(s21))),
        "min_abs_s31": float(np.min(np.abs(s31))),
        "max_abs_s31": float(np.max(np.abs(s31))),
        "mean_t21": mean_t21,
        "mean_t31": mean_t31,
        "splitting_ratio": splitting_ratio,
        "max_symmetry_error": max_sym_err,
        "excess_loss_db": excess_loss_db,
        "power_balance_min": float(np.min(pb)),
        "power_balance_max": float(np.max(pb)),
        "n_eff_slab": float(sim.design["n_eff_slab"]),
    }
    spectra = {
        "S11": s11,
        "S21": s21,
        "S31": s31,
        "transmission": trans_total,
        "power_balance": pb,
    }
    return {"metrics": metrics, "spectra": spectra, **metrics, **spectra}


# ==============================================================================
# 3. Ch07 `quasi_bic_metasurface` (from 07-03_quasi_bic_metasurface)
# ==============================================================================

_LAMBDA_BIC_REF = 1.573885e-6
_F0_BIC_REF = float(c_light / _LAMBDA_BIC_REF)


def _dimer_bar_geometry(
    alpha: float = 0.10,
    p: float = 0.680e-6,
    d: float = 0.255e-6,
    w0: float = 0.170e-6,
    h: float = 0.190e-6,
) -> dict[str, float]:
    """Return bar widths, centers, edge coordinates, and gaps for the dimer cell."""
    w1 = float(w0 * (1.0 + 0.5 * alpha))
    w2 = float(w0 * (1.0 - 0.5 * alpha))
    x1_c = -0.5 * float(d)
    x2_c = +0.5 * float(d)
    x1_min, x1_max = x1_c - 0.5 * w1, x1_c + 0.5 * w1
    x2_min, x2_max = x2_c - 0.5 * w2, x2_c + 0.5 * w2
    gap_inner = x2_min - x1_max
    gap_outer = float(p) - (x2_max - x1_min)
    return {
        "alpha": float(alpha),
        "alpha_half": 0.5 * float(alpha),
        "p": float(p),
        "d": float(d),
        "w0": float(w0),
        "h": float(h),
        "w1": w1,
        "w2": w2,
        "x1_c": x1_c,
        "x2_c": x2_c,
        "x1_min": x1_min,
        "x1_max": x1_max,
        "x2_min": x2_min,
        "x2_max": x2_max,
        "z_min": -0.5 * float(h),
        "z_max": +0.5 * float(h),
        "gap_inner": float(gap_inner),
        "gap_outer": float(gap_outer),
    }


def _compute_dimer_fill_2d(
    grid_x: np.ndarray,
    grid_z: np.ndarray,
    geom: dict[str, float],
) -> np.ndarray:
    """Compute exact 2D dual-cell subpixel volume fraction `fill[i, k]` on `(grid_x, grid_z)`."""
    x_nodes = np.asarray(grid_x[:-1], dtype=float)
    z_nodes = np.asarray(grid_z[:-1], dtype=float)
    dx = float(grid_x[1] - grid_x[0])

    x_lo = x_nodes - 0.5 * dx
    x_hi = x_nodes + 0.5 * dx
    f_x1 = (
        np.clip(
            np.minimum(x_hi, geom["x1_max"]) - np.maximum(x_lo, geom["x1_min"]),
            0.0,
            dx,
        )
        / dx
    )
    f_x2 = (
        np.clip(
            np.minimum(x_hi, geom["x2_max"]) - np.maximum(x_lo, geom["x2_min"]),
            0.0,
            dx,
        )
        / dx
    )
    f_x = f_x1 + f_x2

    z_mids = 0.5 * (grid_z[:-1] + grid_z[1:])
    z_lo = np.empty_like(z_nodes)
    z_lo[0] = float(grid_z[0])
    z_lo[1:] = z_mids[:-1]
    z_hi = z_mids
    dz_dual = z_hi - z_lo
    f_z = (
        np.clip(
            np.minimum(z_hi, geom["z_max"]) - np.maximum(z_lo, geom["z_min"]),
            0.0,
            dz_dual,
        )
        / dz_dual
    )
    return f_x[:, None] * f_z[None, :]


def _fano_lineshape_eq1(
    freq: np.ndarray | float,
    f0: float,
    df_fwhm: float,
    q: float,
    t0: float = 1.0,
    t_bg: float = 0.0,
) -> np.ndarray:
    """Evaluate Koshelev et al. (2018) Eq. (1) Fano transmission lineshape."""
    f_arr = np.asarray(freq, dtype=float)
    omega_dim = 2.0 * (f_arr - float(f0)) / float(df_fwhm)
    return (float(t0) / (1.0 + float(q) ** 2)) * (
        (float(q) + omega_dim) ** 2 / (1.0 + omega_dim**2)
    ) + float(t_bg)


def _fit_fano_spectrum(freqs: np.ndarray, t_spec: np.ndarray) -> dict[str, float]:
    """Fit Koshelev et al. Eq. (1) unitary Fano lineshape to `t_spec(freqs)`."""
    f_arr = np.asarray(freqs, dtype=float)
    t_arr = np.asarray(t_spec, dtype=float)
    idx_min = int(np.argmin(t_arr))
    idx_max = int(np.argmax(t_arr))
    f_min = float(f_arr[idx_min])
    f_max = float(f_arr[idx_max])
    t_min = float(t_arr[idx_min])
    t_max = float(t_arr[idx_max])
    contrast = t_max - t_min
    if contrast < 0.05:
        f_mid = float(np.mean(f_arr))
        return {
            "f0_hz": f_mid,
            "df_fwhm_hz": 0.0,
            "Q_fano": 1.0e12,
            "q_fano": 0.0,
            "contrast": float(contrast),
        }
    f_mid = 0.5 * (f_min + f_max)
    df_scale = max(abs(f_max - f_min), 1e6)
    u = (f_arr - f_mid) / df_scale
    q_sign = 1.0 if f_max > f_min else -1.0

    def _model_u(u_val: np.ndarray, u0: float, g_u: float, q_val: float) -> np.ndarray:
        return _fano_lineshape_eq1(u_val, u0, g_u, q_val, t0=1.0, t_bg=0.0)

    popt, _ = curve_fit(_model_u, u, t_arr, p0=[0.0, 0.9, q_sign * 1.15], maxfev=10000)
    u0_fit, g_u_fit, q_fit = float(popt[0]), float(abs(popt[1])), float(popt[2])
    f0_fit = f_mid + u0_fit * df_scale
    df_fit = g_u_fit * df_scale
    return {
        "f0_hz": float(f0_fit),
        "df_fwhm_hz": float(df_fit),
        "Q_fano": float(f0_fit / max(df_fit, 1e-30)),
        "q_fano": float(q_fit),
        "contrast": float(contrast),
    }


class _QuasiBICSimulation(Simulation):
    """
    2D TE FIT `Simulation` for the dimerized silicon bar-pair quasi-BIC
    metasurface (`07-03_quasi_bic_metasurface`).
    """

    def __init__(
        self,
        f_min: float,
        f_max: float,
        structures: list[Box],
        x_grid: np.ndarray,
        y_grid: np.ndarray,
        z_grid: np.ndarray,
        geom: dict[str, float],
        eps_si: float,
        kx: float,
        ring_cycles: float,
        f0_drive: float,
        **kwargs: Any,
    ) -> None:
        use_bloch = abs(float(kx)) > 0.0
        bc_x = "bloch" if use_bloch else "periodic"
        dtype = np.complex128 if use_bloch else np.float64
        super().__init__(
            f_min,
            f_max,
            structures=structures,
            boundaries=([bc_x, "periodic", "cpml"], [bc_x, "periodic", "cpml"]),
            cfln=0.95,
            dtype=dtype,
            k_bloch=(-float(kx), 0.0, 0.0),
            **kwargs,
        )
        self._custom_axes = (
            np.asarray(x_grid, dtype=float),
            np.asarray(y_grid, dtype=float),
            np.asarray(z_grid, dtype=float),
        )
        self.geom = geom
        self.eps_si = float(eps_si)
        self.kx = float(kx)
        self.ring_cycles = float(ring_cycles)
        self.f0_drive = float(f0_drive)
        self.estimate_kwargs: dict[str, Any] = {
            "dtype": "complex128" if use_bloch else "float64"
        }
        self.stopped_by: str = "fixed_steps"

        dx = float(x_grid[1] - x_grid[0])
        self.pulse = GaussianSource(
            frequency=self.f0_drive, fwidth=0.08 * self.f0_drive
        )
        self._max_sim_time = float(
            self.pulse.end_time + self.ring_cycles / self.f0_drive
        )

        self.add_source(
            CurrentSource(
                self.pulse,
                component="y",
                center=(-0.5 * geom["d"], 0.5 * dx, 0.0),
                size=(0.0, dx, 0.0),
            )
        )
        self.add_monitor(
            "left",
            ResonanceMonitor(
                "Ey",
                center=(-0.5 * geom["d"], 0.5 * dx, 0.0),
                t_start=self.pulse.end_time,
            ),
        )
        self.add_monitor(
            "right",
            ResonanceMonitor(
                "Ey",
                center=(+0.5 * geom["d"], 0.5 * dx, 0.0),
                t_start=self.pulse.end_time,
            ),
        )

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[int(axis)].copy()

    def _new_solver(self, with_structures: bool) -> SolverFIT3D:
        solver = SolverFIT3D(
            self.grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            cfln=self.cfln,
            dtype=self.dtype,
            k_bloch=self.k_bloch,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        if with_structures:
            fill = _compute_dimer_fill_2d(solver.grid.x, solver.grid.z, self.geom)
            eps_r = 1.0 + fill * (self.eps_si - 1.0)
            solver.ieps[:-1, 0, :-1, "y"] = 1.0 / (epsilon_0 * eps_r)
            solver.ieps[-1, 0, :-1, "y"] = solver.ieps[0, 0, :-1, "y"]
            solver.ieps[:, 1, :, "y"] = solver.ieps[:, 0, :, "y"]
        solver.update_tensors()
        solver.step_0 = True
        return solver

    def run(
        self,
        energy_decay: float | None = None,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _QuasiBICSimulation:
        _ = energy_decay
        budget_cut = max_time is not None and float(max_time) < self._max_sim_time
        if max_time is None:
            eff_time = self._max_sim_time
        else:
            eff_time = min(float(max_time), self._max_sim_time)
        super().run(
            energy_decay=None,
            max_time=eff_time,
            reference=reference,
        )
        self.stopped_by = "step_budget" if budget_cut else "fixed_steps"
        return self


def quasi_bic_metasurface(
    alpha: float = 0.10,
    p: float = 0.680e-6,
    d: float = 0.255e-6,
    w0: float = 0.170e-6,
    h: float = 0.190e-6,
    eps_r: float = 12.1104,
    theta_inc_deg: float = 0.0,
    nx: int = 32,
    ring_cycles: float = 38.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    2D TE symmetry-protected quasi-BIC silicon bar-pair dimer metasurface cell
    (`07-03_quasi_bic_metasurface`, Koshelev et al., Phys. Rev. Lett. 121, 193903, 2018).

    Two dielectric bars of thickness `h` centered at `x = +-d / 2` inside a
    sub-diffractive unit cell of period `p` have perturbed widths
    `w_1 = w0 * (1 + alpha / 2)` and `w_2 = w0 * (1 - alpha / 2)`. Breaking
    in-plane C2 symmetry (`alpha != 0`) or normal incidence (`theta_inc_deg != 0`)
    converts the dark BIC mode into a high-Q Fano resonance whose radiative
    quality factor follows the universal inverse-square law `Q_rad = Q_0 * alpha**(-2)`.

    Parameters
    ----------
    alpha : float, optional
        Dimensionless bar-width asymmetry `(w_1 - w_2) / w0`. Default 0.10.
    p : float, optional
        Unit-cell period along x [m]. Default 680 nm.
    d : float, optional
        Center-to-center bar-pair spacing [m]. Default 255 nm (`0.375 * p`).
    w0 : float, optional
        Nominal bar width at `alpha = 0` [m]. Default 170 nm (`0.250 * p`).
    h : float, optional
        Bar thickness along z [m]. Default 190 nm.
    eps_r : float, optional
        Relative permittivity of the dielectric bars (`n_si**2`). Default 12.1104.
    theta_inc_deg : float, optional
        Oblique incidence polar angle from the z normal [deg]. Default 0.0.
    nx : int, optional
        Number of grid cells across the period `p`. Default 32.
    ring_cycles : float, optional
        Number of optical cycles after the excitation pulse to record for
        filter-diagonalization (`harminv`) resonance extraction. Default 38.0.
    **simulation_kwargs
        Additional simulation keyword arguments (`n_freqs`, `cells_per_wavelength`,
        `max_cell`, `padding`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D TE `_QuasiBICSimulation`. Analyze with
        `quasi_bic_metasurface_results`.
    """
    alpha = float(alpha)
    p = float(p)
    d = float(d)
    w0 = float(w0)
    h = float(h)
    eps_si = float(n_to_eps(eps_r) if isinstance(eps_r, str) else float(eps_r))
    theta_inc_deg = float(theta_inc_deg)
    nx = int(nx)
    ring_cycles = float(ring_cycles)

    if abs(alpha) >= 1.8:
        raise ValueError(f"Asymmetry |alpha| must be < 1.8, got {alpha}.")
    if min(p, d, w0, h, eps_si, ring_cycles) <= 0.0:
        raise ValueError("Period, bar dimensions, eps_r, and ring_cycles must be > 0.")
    if abs(theta_inc_deg) >= 85.0:
        raise ValueError(f"|theta_inc_deg| must be < 85 deg, got {theta_inc_deg}.")

    geom = _dimer_bar_geometry(alpha=alpha, p=p, d=d, w0=w0, h=h)
    if geom["gap_inner"] <= 0.0 or geom["gap_outer"] <= 0.0:
        raise ValueError("Bar widths overlap; reduce w0, d, or |alpha|.")

    cpw_override = simulation_kwargs.pop("cells_per_wavelength", None)
    if cpw_override is not None and float(cpw_override) > 25.0:
        nx = max(
            nx,
            int(np.ceil(float(cpw_override) * p * np.sqrt(eps_si) / _LAMBDA_BIC_REF)),
        )

    dx = p / nx
    scale = 32.0 / float(nx)
    z_max = (
        float(simulation_kwargs.pop("padding"))
        if simulation_kwargs.get("padding") is not None
        else 1.30e-6
    )
    simulation_kwargs.pop("padding", None)
    dz_fine = 0.015e-6 * scale
    dz_coarse = 0.045e-6 * scale
    max_cell_user = simulation_kwargs.get("max_cell")
    if max_cell_user is not None:
        dz_fine = min(dz_fine, float(max_cell_user))
        dz_coarse = min(dz_coarse, float(max_cell_user))

    z_grid = meshing.graded_axis(
        [-z_max, -0.5 * h - 0.04e-6, 0.5 * h + 0.04e-6, z_max],
        [dz_coarse, dz_fine, dz_coarse],
        min_cells=4,
        grading=1.22,
    )
    x_grid = np.linspace(-0.5 * p, 0.5 * p, nx + 1)
    y_grid = np.array([0.0, dx], dtype=float)

    f0_scale = _F0_BIC_REF * (0.680e-6 / p) * np.sqrt(12.1104 / eps_si)
    q_est = 47.1 / max(alpha**2, 0.02**2)
    df_est = f0_scale / max(min(q_est, 1500.0), 20.0)
    f_min = f0_scale - 10.0 * df_est
    f_max = f0_scale + 10.0 * df_est

    k0_ref = 2.0 * np.pi * f0_scale / c_light
    kx = float(k0_ref * np.sin(np.deg2rad(theta_inc_deg)))

    bar1 = Box(
        center=(geom["x1_c"], 0.5 * dx, 0.0),
        size=(geom["w1"], dx, h),
        material=eps_si,
    )
    bar2 = Box(
        center=(geom["x2_c"], 0.5 * dx, 0.0),
        size=(geom["w2"], dx, h),
        material=eps_si,
    )

    n_pml = int(simulation_kwargs.pop("n_pml", 10))
    n_freqs = int(simulation_kwargs.pop("n_freqs", 101))
    cpw_eff = float((_LAMBDA_BIC_REF / np.sqrt(eps_si)) / max(dx, dz_fine))

    sim = _QuasiBICSimulation(
        f_min,
        f_max,
        structures=[bar1, bar2],
        x_grid=x_grid,
        y_grid=y_grid,
        z_grid=z_grid,
        geom=geom,
        eps_si=eps_si,
        kx=kx,
        ring_cycles=ring_cycles,
        f0_drive=f0_scale,
        cells_per_wavelength=cpw_eff if cpw_override is None else float(cpw_override),
        n_pml=n_pml,
        n_freqs=n_freqs,
        **simulation_kwargs,
    )
    sim.design = {
        **geom,
        "eps_r": eps_si,
        "theta_inc_deg": theta_inc_deg,
        "nx": nx,
        "grating_threshold": float(c_light / p),
    }
    return sim


def rcwa_qbic_fano_reference(
    alpha: float = 0.10,
    p: float = 0.680e-6,
    d: float = 0.255e-6,
    w0: float = 0.170e-6,
    h: float = 0.190e-6,
    eps_r: float = 12.1104,
    theta_inc_deg: float = 0.0,
    frequencies: np.ndarray | None = None,
    n_harmonics: int = 15,
    nx_profile: int = 4096,
) -> dict[str, Any]:
    """
    Compute the 1D Fourier-modal RCWA Fano reflectance/transmittance spectra and
    Koshelev et al. (2018) Eq. (1) Fano resonance parameters (`f0_rcwa_hz`,
    `wavelength_rcwa_nm`, `Q_fano_rcwa`, `q_fano_rcwa`) for the dimerized
    bar-pair quasi-BIC metasurface (`07-03_quasi_bic_metasurface`).
    """
    geom = _dimer_bar_geometry(alpha=alpha, p=p, d=d, w0=w0, h=h)
    p_val = float(geom["p"])
    h_val = float(geom["h"])
    eps_si = float(eps_r)
    if frequencies is None:
        f0_center = (
            float(c_light / 1.57555e-6) * (0.680e-6 / p_val) * np.sqrt(12.1104 / eps_si)
        )
        q_est = 46.5 / max(float(alpha) ** 2, 0.02**2)
        df_est = f0_center / max(q_est, 20.0)
        freqs = np.linspace(f0_center - 8.0 * df_est, f0_center + 8.0 * df_est, 161)
    else:
        freqs = np.asarray(frequencies, dtype=float)

    nx_prof = int(nx_profile)
    dx_p = p_val / nx_prof
    x = (np.arange(nx_prof) - 0.5 * nx_prof + 0.5) * dx_p
    f1 = (
        np.clip(
            np.minimum(x + 0.5 * dx_p, geom["x1_max"])
            - np.maximum(x - 0.5 * dx_p, geom["x1_min"]),
            0.0,
            dx_p,
        )
        / dx_p
    )
    f2 = (
        np.clip(
            np.minimum(x + 0.5 * dx_p, geom["x2_max"])
            - np.maximum(x - 0.5 * dx_p, geom["x2_min"]),
            0.0,
            dx_p,
        )
        / dx_p
    )
    eps_prof = 1.0 + (f1 + f2) * (eps_si - 1.0)
    theta_rad = float(np.deg2rad(theta_inc_deg))
    rcwa = rcwa_1d_grating(
        freqs,
        theta_rad,
        p_val,
        h_val,
        eps_prof,
        pol="TE",
        n_harmonics=int(n_harmonics),
        orders=(0,),
    )
    r_rcwa = np.asarray(rcwa["R_total"], dtype=float)
    t_rcwa = np.asarray(rcwa["T_total"], dtype=float)
    fano = _fit_fano_spectrum(freqs, t_rcwa)
    f0_rcwa = float(fano["f0_hz"])
    return {
        "f0_rcwa_hz": f0_rcwa,
        "wavelength_rcwa_nm": float(c_light / f0_rcwa * 1e9)
        if f0_rcwa > 0.0
        else float("nan"),
        "Q_fano_rcwa": float(fano["Q_fano"]),
        "q_fano_rcwa": float(fano["q_fano"]),
        "R_rcwa": r_rcwa,
        "T_rcwa": t_rcwa,
        "frequencies": freqs,
    }


def quasi_bic_metasurface_results(sim: _QuasiBICSimulation) -> dict[str, Any]:
    """
    Extract the FIT ring-down quasi-BIC resonance frequency `resonance_f_hz`,
    wavelength `resonance_wavelength_nm`, radiative quality factor `Q` (via
    `harminv`), bar-pair $C_2$ parity correlation `c2_parity_correlation`, and
    FIT ring-down amplitude spectrum `spectrum`, together with the clearly
    prefixed 1D RCWA Fano reference metrics and curves (`*_rcwa`).
    """
    mon_left = sim.monitor("left")
    mon_right = sim.monitor("right")
    f0_drive = float(sim.f0_drive)
    res_h = mon_left.harminv(0.88 * f0_drive, 1.12 * f0_drive)
    if len(res_h.frequency) == 0:
        res_h = mon_left.harminv(0.85 * f0_drive, 1.15 * f0_drive, max_rel_error=None)

    alpha = float(sim.geom["alpha"])
    if len(res_h.frequency) == 0:
        f0_mode = float("nan")
        q_mode = float("nan")
        gamma_mode = float("nan")
        lam0_nm = float("nan")
        q_alpha2 = float("nan")
    else:
        idx_mode = int(np.argmax(np.abs(res_h.amplitude)))
        f0_mode = float(res_h.frequency[idx_mode])
        q_mode = float(abs(res_h.Q[idx_mode]))
        gamma_mode = float(abs(res_h.decay_rate[idx_mode]))
        lam0_nm = float(c_light / f0_mode * 1e9)
        q_alpha2 = float(q_mode * (alpha**2))

    # FIT C2 parity correlation between left (-d/2) and right (+d/2) bar ring-downs
    t_l, x_l = mon_left.signal()
    _, x_r = mon_right.signal()
    sig_l = np.real(np.asarray(x_l, dtype=complex))
    sig_r = np.real(np.asarray(x_r, dtype=complex))
    norm_lr = float(np.linalg.norm(sig_l) * np.linalg.norm(sig_r))
    c2_parity = (
        float(np.dot(sig_l, sig_r) / norm_lr) if norm_lr > 1e-30 else float("nan")
    )

    # FIT ring-down amplitude spectrum on sim.frequencies
    t_rel = np.asarray(t_l, dtype=float) - float(t_l[0])
    sig_w = np.asarray(x_l, dtype=complex) * np.hanning(x_l.size)
    dft = np.sum(
        sig_w[None, :]
        * np.exp(-2j * np.pi * sim.frequencies[:, None] * t_rel[None, :]),
        axis=1,
    )
    spec_fit = np.abs(dft)
    spec_peak = float(np.max(spec_fit)) if spec_fit.size else 0.0
    spec_norm = (
        spec_fit / spec_peak
        if spec_peak > 1e-30
        else np.full_like(spec_fit, float("nan"), dtype=float)
    )

    # 1D RCWA Fano reference on sim.frequencies (explicitly prefixed *_rcwa)
    geom = sim.geom
    rcwa_ref = rcwa_qbic_fano_reference(
        alpha=alpha,
        p=float(geom["p"]),
        d=float(geom["d"]),
        w0=float(geom["w0"]),
        h=float(geom["h"]),
        eps_r=float(sim.eps_si),
        theta_inc_deg=float(sim.design["theta_inc_deg"]),
        frequencies=sim.frequencies,
        n_harmonics=11,
        nx_profile=1024,
    )
    r_rcwa = np.asarray(rcwa_ref["R_rcwa"], dtype=float)
    t_rcwa = np.asarray(rcwa_ref["T_rcwa"], dtype=float)

    metrics = {
        "resonance_f_hz": f0_mode,
        "resonance_wavelength_nm": lam0_nm,
        "Q": q_mode,
        "q_alpha2": q_alpha2,
        "decay_rate_s_inv": gamma_mode,
        "c2_parity_correlation": c2_parity,
        "f0_rcwa_hz": float(rcwa_ref["f0_rcwa_hz"]),
        "wavelength_rcwa_nm": float(rcwa_ref["wavelength_rcwa_nm"]),
        "Q_fano_rcwa": float(rcwa_ref["Q_fano_rcwa"]),
        "q_fano_rcwa": float(rcwa_ref["q_fano_rcwa"]),
        "min_R_rcwa": float(np.min(r_rcwa)),
        "max_R_rcwa": float(np.max(r_rcwa)),
        "min_T_rcwa": float(np.min(t_rcwa)),
        "max_T_rcwa": float(np.max(t_rcwa)),
    }
    spectra = {
        "spectrum": spec_norm,
        "R_rcwa": r_rcwa,
        "T_rcwa": t_rcwa,
    }
    return {"metrics": metrics, "spectra": spectra, **metrics, **spectra}


# ==============================================================================
# 4. Ch07 `slanted_grating_coupler` (from 07-05_slanted_grating_coupler)
# ==============================================================================


def bragg_slant_angle_deg(
    theta_inc_deg: float = 0.0,
    wavelength: float = 525.0e-9,
    period: float = 400.0e-9,
    n_inc: float = 1.0,
    n_sub: float = 1.74,
    order: int = -1,
) -> float:
    """
    Compute the geometric Bragg blaze/slant angle [deg] bisecting the incident
    ray in `n_inc` and the `order`-th diffracted ray inside `n_sub`
    (`07-05_slanted_grating_coupler`).
    """
    th_in = float(np.deg2rad(theta_inc_deg))
    sin_m = (
        float(n_inc) * np.sin(th_in) + int(order) * (float(wavelength) / float(period))
    ) / float(n_sub)
    sin_m = float(np.clip(sin_m, -0.999, 0.999))
    th_m = float(np.arcsin(sin_m))
    return float(0.5 * np.rad2deg(abs(th_m) - th_in))


def rcwa_multilayer_1d(
    frequencies: np.ndarray | list[float] | float,
    theta_inc: float,
    period: float,
    height: float,
    profile_type: str = "slanted",
    slant_deg: float = 25.0,
    fill_factor: float = 0.55,
    eps_ridge: float = 2.35**2,
    eps_groove: float = 1.0,
    eps_below: float = 1.0,
    eps_above: float = 1.74**2,
    pol: str = "TE",
    n_harmonics: int = 12,
    n_slices: int = 28,
    n_x_fft: int = 1024,
    orders: tuple[int, ...] | list[int] | None = None,
) -> dict[str, np.ndarray]:
    """
    Multi-layer 1D Fourier Modal Method (RCWA) for binary, slanted, and blazed
    gratings via enhanced transmittance-matrix recursion across `n_slices`
    staircase-free Fourier slices (`07-05_slanted_grating_coupler`; Moharam et
    al., J. Opt. Soc. Am. A 12, 1077, 1995).
    """
    freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
    pol_u = pol.upper().strip()
    if pol_u in ("S", "TE"):
        pol_u = "TE"
    elif pol_u in ("P", "TM"):
        pol_u = "TM"
    else:
        raise ValueError(f"Unsupported polarization '{pol}'.")

    ptype = profile_type.lower().strip()
    if ptype == "binary":
        slant_rad = 0.0
        n_slices_eff = 1
    elif ptype == "slanted":
        slant_rad = float(np.deg2rad(slant_deg))
        n_slices_eff = 1 if abs(slant_deg) < 1e-9 else max(8, int(n_slices))
    elif ptype == "blazed":
        slant_rad = 0.0
        n_slices_eff = max(12, int(n_slices))
    else:
        raise ValueError(f"Unknown profile_type '{profile_type}'.")

    m_max = int(n_harmonics)
    n_modes = 2 * m_max + 1
    m_vec = np.arange(-m_max, m_max + 1, dtype=int)
    g_recip = 2.0 * np.pi / float(period)
    dz = float(height) / n_slices_eff
    z_centers = (np.arange(n_slices_eff) + 0.5) * dz
    x_grid = (np.arange(n_x_fft) + 0.5) / n_x_fft * float(period)

    # Wakis spatial convention exp(-i*(k_x0 + m*G)*x) requires idx_diff = n - m
    idx_diff = np.arange(n_modes)[None, :] - np.arange(n_modes)[:, None]
    e_slices = []
    inv_e_slices = []
    for zc in z_centers:
        if ptype in ("binary", "slanted"):
            u = np.mod(
                (x_grid + zc * np.tan(slant_rad)) / float(period)
                + 0.5 * float(fill_factor),
                1.0,
            )
            in_ridge = u < float(fill_factor)
        else:
            u = np.mod(x_grid / float(period) + 0.5 * float(fill_factor), 1.0)
            local_fill = float(fill_factor) * (1.0 - zc / float(height))
            in_ridge = u < local_fill

        eps_x = np.where(in_ridge, float(eps_ridge), float(eps_groove))
        inv_eps_x = 1.0 / eps_x
        fft_eps = np.fft.fft(eps_x) / n_x_fft
        fft_inv = np.fft.fft(inv_eps_x) / n_x_fft
        e_slices.append(fft_eps[idx_diff % n_x_fft])
        inv_e_slices.append(fft_inv[idx_diff % n_x_fft])

    out_orders = m_vec.copy() if orders is None else np.asarray(orders, dtype=int)
    n_inc = float(np.sqrt(eps_below))
    r_orders = np.full((freqs.size, out_orders.size), np.nan, dtype=float)
    t_orders = np.full((freqs.size, out_orders.size), np.nan, dtype=float)
    r_total = np.zeros(freqs.size, dtype=float)
    t_total = np.zeros(freqs.size, dtype=float)
    eye_n = np.eye(n_modes, dtype=complex)

    for jf, f in enumerate(freqs):
        k0 = 2.0 * np.pi * f / c_light
        kx_inc = k0 * n_inc * np.sin(theta_inc)
        kx_m = kx_inc + m_vec * g_recip
        kx_mat = np.diag(kx_m / k0)

        kz1_sq = complex(eps_below) - (kx_m / k0) ** 2
        kz2_sq = complex(eps_above) - (kx_m / k0) ** 2
        kz1 = np.where(
            np.real(kz1_sq) >= 0.0,
            np.sqrt(kz1_sq + 0j),
            -1j * np.sqrt(-kz1_sq + 0j),
        )
        kz2 = np.where(
            np.real(kz2_sq) >= 0.0,
            np.sqrt(kz2_sq + 0j),
            -1j * np.sqrt(-kz2_sq + 0j),
        )

        if pol_u == "TE":
            y1 = np.diag(1j * kz1)
            y2 = np.diag(1j * kz2)
        else:
            y1 = np.diag(1j * kz1 / eps_below)
            y2 = np.diag(1j * kz2 / eps_above)

        g_prev = y2.copy()
        layer_ops = []

        for s_idx in range(n_slices_eff - 1, -1, -1):
            e_mat = e_slices[s_idx]
            inv_e_mat = inv_e_slices[s_idx]
            if pol_u == "TE":
                a_eig = kx_mat @ kx_mat - e_mat
                eigvals, w_mat = np.linalg.eig(a_eig)
                q = np.sqrt(eigvals + 0j)
                q = np.where(np.real(q) + np.imag(q) < 0.0, -q, q)
                v_mat = w_mat @ np.diag(q)
            else:
                e_inv_rule = np.linalg.inv(inv_e_mat)
                b_mat = kx_mat @ np.linalg.solve(e_mat, kx_mat) - eye_n
                a_eig = e_inv_rule @ b_mat
                eigvals, w_mat = np.linalg.eig(a_eig)
                q = np.sqrt(eigvals + 0j)
                q = np.where(np.real(q) + np.imag(q) < 0.0, -q, q)
                v_mat = np.linalg.solve(e_inv_rule, w_mat) @ np.diag(q)

            x_mat = np.diag(np.exp(-k0 * q * dz))
            s_top = np.linalg.solve(v_mat + g_prev @ w_mat, v_mat - g_prev @ w_mat)
            m1 = w_mat @ (eye_n + x_mat @ s_top @ x_mat)
            m2 = v_mat @ (eye_n - x_mat @ s_top @ x_mat)
            g_prev = np.linalg.solve(m1.T, m2.T).T
            layer_ops.append((w_mat, x_mat, s_top, m1, m2))

        layer_ops.reverse()
        _, _, _, m1_0, m2_0 = layer_ops[0]
        delta_0 = np.zeros(n_modes, dtype=complex)
        delta_0[m_max] = 1.0
        rhs = 2.0 * y1 @ delta_0
        f_0 = np.linalg.solve(y1 @ m1_0 + m2_0, rhs)
        e_curr = m1_0 @ f_0
        r_vec = e_curr - delta_0

        for s_idx, (w_s, x_s, s_top_s, m1_s, _) in enumerate(layer_ops):
            f_s = f_0 if s_idx == 0 else np.linalg.solve(m1_s, e_curr)
            e_curr = w_s @ (x_s + s_top_s @ x_s) @ f_s
        t_vec = e_curr

        kz1_0 = float(np.real(kz1[m_max]))
        if kz1_0 <= 0.0:
            continue

        if pol_u == "TE":
            r_m = np.where(
                np.real(kz1_sq) > 0.0,
                (np.real(kz1) / kz1_0) * np.abs(r_vec) ** 2,
                np.nan,
            )
            t_m = np.where(
                np.real(kz2_sq) > 0.0,
                (np.real(kz2) / kz1_0) * np.abs(t_vec) ** 2,
                np.nan,
            )
        else:
            r_m = np.where(
                np.real(kz1_sq) > 0.0,
                (np.real(kz1) / kz1_0) * np.abs(r_vec) ** 2,
                np.nan,
            )
            t_m = np.where(
                np.real(kz2_sq) > 0.0,
                (np.real(kz2 / eps_above) / (kz1_0 / eps_below)) * np.abs(t_vec) ** 2,
                np.nan,
            )

        r_total[jf] = float(np.nansum(r_m))
        t_total[jf] = float(np.nansum(t_m))
        for io, m_ord in enumerate(out_orders):
            idx = int(m_ord) + m_max
            if 0 <= idx < n_modes:
                r_orders[jf, io] = r_m[idx]
                t_orders[jf, io] = t_m[idx]

    return {
        "orders": out_orders,
        "R_orders": r_orders,
        "T_orders": t_orders,
        "R_total": r_total,
        "T_total": t_total,
    }


class _SlantedBlazedGratingCallback:
    """Kottke conformal subpixel permittivity callback for a slanted grating."""

    def __init__(
        self,
        period: float,
        height: float,
        slant_deg: float = 25.0,
        fill_factor: float = 0.55,
        eps_ridge: float = 2.35**2,
        eps_groove: float = 1.0,
        eps_below: float = 1.0,
        eps_above: float = 1.74**2,
        n_sub: int = 16,
    ) -> None:
        self.period = float(period)
        self.height = float(height)
        self.slant_deg = float(slant_deg)
        self.slant_rad = float(np.deg2rad(slant_deg))
        self.fill_factor = float(fill_factor)
        self.eps_ridge = float(eps_ridge)
        self.eps_groove = float(eps_groove)
        self.eps_below = float(eps_below)
        self.eps_above = float(eps_above)
        self.n_sub = int(n_sub)
        self.nx_wall = float(np.cos(self.slant_rad))
        self.nz_wall = float(np.sin(self.slant_rad))

    def _point_eps(self, xs: np.ndarray, zs: np.ndarray) -> np.ndarray:
        in_above = zs >= self.height
        in_below = zs < 0.0
        in_gr = (~in_above) & (~in_below)
        u = np.mod(
            (xs + zs * np.tan(self.slant_rad)) / self.period + 0.5 * self.fill_factor,
            1.0,
        )
        in_ridge = in_gr & (u < self.fill_factor)
        return np.where(
            in_above,
            self.eps_above,
            np.where(
                in_below,
                self.eps_below,
                np.where(in_ridge, self.eps_ridge, self.eps_groove),
            ),
        )

    def __call__(self, solver: SolverFIT3D) -> None:
        grid = solver.grid
        nodes = (grid.x, grid.y, grid.z)
        sub = (np.arange(self.n_sub) + 0.5) / self.n_sub - 0.5
        ox, oz = np.meshgrid(sub, sub, indexing="ij")
        ox, oz = ox.ravel(), oz.ravel()

        nx2 = self.nx_wall**2
        nz2 = self.nz_wall**2

        for ci, comp in enumerate("xyz"):
            pos = [
                np.append(0.5 * (n[:-1] + n[1:]), n[-1]) if d == ci else n
                for d, n in enumerate(nodes)
            ]
            dx_c = (
                np.append(grid.x[1:] - grid.x[:-1], grid.x[-1] - grid.x[-2])
                if ci == 0
                else np.full(grid.Nx, float(grid.dx[0]))
            )
            dz_c = (
                np.append(grid.z[1:] - grid.z[:-1], grid.z[-1] - grid.z[-2])
                if ci == 2
                else np.full(grid.Nz, float(grid.dz[0]))
            )
            X, _, Z = np.meshgrid(*pos, indexing="ij")
            DX, _, DZ = np.meshgrid(
                dx_c, np.full(grid.Ny, float(grid.dy[0])), dz_c, indexing="ij"
            )

            xs = X[..., None] + DX[..., None] * ox
            zs = Z[..., None] + DZ[..., None] * oz
            eps_s = self._point_eps(xs, zs)

            eps_arith = np.mean(eps_s, axis=-1)
            inv_eps_harm = np.mean(1.0 / eps_s, axis=-1)
            is_horiz = (np.abs(Z) < DZ) | (np.abs(Z - self.height) < DZ)

            if ci == 0:
                inv_wall = nz2 * (1.0 / eps_arith) + nx2 * inv_eps_harm
                inv_eps = np.where(is_horiz, 1.0 / eps_arith, inv_wall)
            elif ci == 2:
                inv_wall = nx2 * (1.0 / eps_arith) + nz2 * inv_eps_harm
                inv_eps = np.where(is_horiz, inv_eps_harm, inv_wall)
            else:
                inv_eps = 1.0 / eps_arith

            solver.ieps[:, :, :, comp] = inv_eps / epsilon_0


class _SlantedGratingSimulation(Simulation):
    """
    2D Floquet-Bloch FIT `Simulation` for the slanted/blazed in-coupler grating
    (`07-05_slanted_grating_coupler`).
    """

    def __init__(
        self,
        f_min: float,
        f_max: float,
        structures: list[Box],
        cell: FloquetCell,
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        z_axis: np.ndarray,
        k_par: float,
        phi: float,
        polarization: str = "TE",
        **kwargs: Any,
    ) -> None:
        sources, profile, k_bloch = _build_plane_wave_source(
            cell,
            k_par=k_par,
            phi=phi,
            polarization=polarization,
            f0=0.5 * (f_min + f_max),
            fwidth=max(0.12 * 0.5 * (f_min + f_max), 0.70 * (f_max - f_min)),
        )
        super().__init__(
            f_min,
            f_max,
            structures=structures,
            boundaries=(["bloch", "bloch", "cpml"], ["bloch", "bloch", "cpml"]),
            cfln=cell.cfl,
            dtype=np.complex128,
            k_bloch=k_bloch,
            **kwargs,
        )
        self.cell = cell
        self.k_par = float(k_par)
        self.phi = float(phi)
        self.polarization = str(polarization)
        self.estimate_kwargs: dict[str, Any] = {"dtype": "complex128"}
        self.stopped_by: str = "fixed_steps"
        self._custom_axes = (
            np.asarray(x_axis, dtype=float),
            np.asarray(y_axis, dtype=float),
            np.asarray(z_axis, dtype=float),
        )
        self.pulse = profile
        f0 = 0.5 * (self.f_min + self.f_max)
        self._max_sim_time = float(
            self.pulse.end_time + float(cell.run_time_cycles) / f0
        )

        for src in sources:
            self.add_source(src)
        plane_size = (float(cell.Lx), float(cell.Ly), 0.0)
        self.add_monitor(
            "below",
            DiffractionMonitor(
                self.frequencies,
                center=(0.0, 0.0, float(cell.z_refl)),
                size=plane_size,
            ),
        )
        self.add_monitor(
            "above",
            DiffractionMonitor(
                self.frequencies,
                center=(0.0, 0.0, float(cell.z_tran)),
                size=plane_size,
            ),
        )

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[int(axis)].copy()

    def _new_solver(self, with_structures: bool) -> SolverFIT3D:
        solver = SolverFIT3D(
            self.grid,
            bc_low=self.bc_low,
            bc_high=self.bc_high,
            n_pml=self.n_pml,
            k_bloch=self.k_bloch,
            dtype=self.dtype,
            cfln=self.cfln,
            use_gpu=self.use_gpu,
            verbose=0,
        )
        z_split = 0.5 * (self.cell.z_refl + self.cell.z_tran)
        iz_split = int(np.searchsorted(self.grid.z, z_split))
        for comp in ("x", "y", "z"):
            solver.ieps[:, :, :iz_split, comp] = 1.0 / (epsilon_0 * self.cell.eps_below)
            solver.imu[:, :, :iz_split, comp] = 1.0 / (mu_0 * self.cell.mu_below)
            solver.ieps[:, :, iz_split:, comp] = 1.0 / (epsilon_0 * self.cell.eps_above)
            solver.imu[:, :, iz_split:, comp] = 1.0 / (mu_0 * self.cell.mu_above)
        if with_structures and self.cell.material_callback is not None:
            self.cell.material_callback(solver)
        return solver

    def run(
        self,
        energy_decay: float | None = None,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _SlantedGratingSimulation:
        _ = energy_decay
        budget_cut = max_time is not None and float(max_time) < self._max_sim_time
        if max_time is None:
            eff_time = self._max_sim_time
        else:
            eff_time = min(float(max_time), self._max_sim_time)
        super().run(
            energy_decay=None,
            max_time=eff_time,
            reference=reference,
        )
        self.stopped_by = "step_budget" if budget_cut else "fixed_steps"
        return self


def slanted_grating_coupler(
    wavelength: float = 525.0e-9,
    period: float = 400.0e-9,
    height: float = 320.0e-9,
    slant_deg: float = 25.0,
    fill_factor: float = 0.55,
    eps_ridge: float = 5.5225,
    eps_substrate: float = 3.0276,
    theta_inc_deg: float = 0.0,
    cells_per_wavelength: float = 24.0,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    Slanted/blazed surface-relief waveguide in-coupler grating Floquet unit cell
    with Kottke conformal subpixel smoothing (`07-05_slanted_grating_coupler`,
    Wang & Ma 2023; Levola & Laakkonen 2007).

    Tilting the high-index dielectric ridge by `slant_deg` near the Bragg blaze
    condition `alpha_Bragg = 0.5 * (|theta_{-1}| - theta_inc)` breaks mirror
    symmetry `x -> -x` and directs the majority of transmitted power into the
    `m = -1` total-internal-reflection (TIR) order inside the glass substrate.

    Parameters
    ----------
    wavelength : float, optional
        Design vacuum wavelength [m]. Default 525 nm.
    period : float, optional
        Grating period along x [m]. Default 400 nm.
    height : float, optional
        Grating groove depth along z [m]. Default 320 nm.
    slant_deg : float, optional
        Ridge slant angle from the z axis [deg] (0.0 for symmetric binary
        grating). Default 25.0 deg.
    fill_factor : float, optional
        Ridge duty cycle between 0 and 1. Default 0.55.
    eps_ridge : float, optional
        Relative permittivity of the tilted grating ridge (`n_ridge**2`).
        Default 5.5225 (`n_ridge = 2.35`).
    eps_substrate : float, optional
        Relative permittivity of the waveguide substrate (`n_substrate**2`).
        Default 3.0276 (`n_substrate = 1.74`).
    theta_inc_deg : float, optional
        Polar angle of incidence in air [deg]. Default 0.0 deg.
    cells_per_wavelength : float, optional
        Mesh resolution in cells per minimum material wavelength. Default 24.0.
    **simulation_kwargs
        Additional simulation keyword arguments (`n_freqs`, `max_cell`,
        `padding`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 2D Floquet `_SlantedGratingSimulation`. Analyze with
        `slanted_grating_coupler_results`.
    """
    wavelength = float(wavelength)
    period = float(period)
    height = float(height)
    slant_deg = float(slant_deg)
    fill_factor = float(fill_factor)
    eps_ridge = float(eps_ridge)
    eps_substrate = float(eps_substrate)
    theta_inc_deg = float(theta_inc_deg)
    cpw = float(cells_per_wavelength)

    if min(wavelength, period, height, eps_ridge, eps_substrate, cpw) <= 0.0:
        raise ValueError(
            "Wavelength, period, height, permittivities, and cpw must be > 0."
        )
    if not (0.05 <= fill_factor <= 0.95):
        raise ValueError(f"fill_factor must lie in (0.05, 0.95), got {fill_factor}.")
    if abs(slant_deg) >= 75.0:
        raise ValueError(f"|slant_deg| must be < 75 deg, got {slant_deg}.")
    if abs(theta_inc_deg) >= 85.0:
        raise ValueError(f"|theta_inc_deg| must be < 85 deg, got {theta_inc_deg}.")

    n_ridge = float(np.sqrt(eps_ridge))
    n_sub = float(np.sqrt(eps_substrate))
    n_max = float(max(n_ridge, n_sub, 1.0))
    lam_min_mat = wavelength / n_max
    dx_cpw = lam_min_mat / cpw

    min_w_x = period * min(fill_factor, max(1.0 - fill_factor, 0.15))
    min_feat = min(min_w_x, height)
    dx_feat = min_feat / 4.0
    dx_target = min(dx_cpw, dx_feat)
    max_cell_user = simulation_kwargs.get("max_cell")
    if max_cell_user is not None:
        dx_target = min(dx_target, float(max_cell_user))

    nx = max(18, int(np.ceil(period / dx_target)))

    dz_target = min(dx_cpw, height / 6.0)
    if max_cell_user is not None:
        dz_target = min(dz_target, float(max_cell_user))
    n_grating_z = max(6, int(np.ceil(height / dz_target)))
    dz = height / n_grating_z

    pad_user = simulation_kwargs.pop("padding", None)
    pad_below = (
        float(pad_user) if pad_user is not None else max(1.15 * wavelength, 24.0 * dz)
    )
    pad_above = pad_below
    n_below = int(np.ceil(pad_below / dz))
    n_above = int(np.ceil(pad_above / dz))
    zmin = -n_below * dz
    zmax = height + n_above * dz
    nz = n_below + n_grating_z + n_above

    z_source = -0.62 * pad_below
    z_refl = -0.32 * pad_below
    z_tran = height + 0.36 * pad_above
    n_pml = int(simulation_kwargs.pop("n_pml", 14))
    n_freqs = int(simulation_kwargs.pop("n_freqs", 31))
    orders_x = (-2, -1, 0, 1, 2)

    cb = _SlantedBlazedGratingCallback(
        period=period,
        height=height,
        slant_deg=slant_deg,
        fill_factor=fill_factor,
        eps_ridge=eps_ridge,
        eps_groove=1.0,
        eps_below=1.0,
        eps_above=eps_substrate,
    )
    cell = FloquetCell(
        Lx=period,
        Ly=dz,
        zmin=zmin,
        zmax=zmax,
        nx=nx,
        ny=1,
        nz=nz,
        z_source=z_source,
        z_refl=z_refl,
        z_tran=z_tran,
        z_ref_below=0.0,
        z_ref_above=height,
        eps_below=1.0,
        eps_above=eps_substrate,
        orders_x=orders_x,
        orders_y=(0,),
        n_pml=n_pml,
        material_callback=cb,
        run_time_cycles=28.0,
    )

    x_axis = np.linspace(-0.5 * period, 0.5 * period, nx + 1)
    y_axis = np.array([-0.5 * dz, 0.5 * dz], dtype=float)
    z_axis = np.linspace(zmin, zmax, nz + 1)

    f0 = c_light / wavelength
    f_min = 0.94 * f0
    f_max = 1.06 * f0
    th_rad = float(np.deg2rad(theta_inc_deg))
    k0 = 2.0 * np.pi * f0 / c_light
    kx = k0 * cell.n_inc * float(np.sin(th_rad))
    k_par = abs(kx)
    phi = 0.0 if kx >= 0.0 else float(np.pi)

    sub_box = Box(
        center=(0.0, 0.0, 0.5 * (height + zmax)),
        size=(period, dz, zmax - height),
        material=eps_substrate,
    )
    ridge_box = Box(
        center=(0.0, 0.0, 0.5 * height),
        size=(fill_factor * period, dz, height),
        material=eps_ridge,
    )

    sim = _SlantedGratingSimulation(
        f_min,
        f_max,
        structures=[sub_box, ridge_box],
        cell=cell,
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        k_par=k_par,
        phi=phi,
        polarization="TE",
        cells_per_wavelength=cpw,
        n_pml=n_pml,
        n_freqs=n_freqs,
        **simulation_kwargs,
    )

    ang_tran = np.rad2deg(
        grating_angles(
            f0,
            th_rad,
            period,
            orders_x,
            n_inc=1.0,
            n_out=n_sub,
        )
    )
    ang_refl = np.rad2deg(
        grating_angles(
            f0,
            th_rad,
            period,
            orders_x,
            n_inc=1.0,
            n_out=1.0,
        )
    )
    signed_tran_deg = ang_tran

    bragg_alpha = bragg_slant_angle_deg(
        theta_inc_deg=theta_inc_deg,
        wavelength=wavelength,
        period=period,
        n_inc=1.0,
        n_sub=n_sub,
        order=-1,
    )
    sim.design = {
        "wavelength": wavelength,
        "period": period,
        "height": height,
        "slant_deg": slant_deg,
        "fill_factor": fill_factor,
        "n_ridge": n_ridge,
        "n_substrate": n_sub,
        "theta_inc_deg": theta_inc_deg,
        "bragg_slant_angle_deg": bragg_alpha,
        "theta_tran_m1_deg": float(signed_tran_deg[orders_x.index(-1)]),
        "theta_tran_0_deg": float(signed_tran_deg[orders_x.index(0)]),
        "theta_tran_p1_deg": float(signed_tran_deg[orders_x.index(+1)]),
        "theta_refl_0_deg": float(ang_refl[orders_x.index(0)]),
    }
    return sim


def slanted_grating_coupler_results(
    sim: _SlantedGratingSimulation,
) -> dict[str, Any]:
    """
    Extract per-order diffraction efficiencies `R_m`, `T_m`, blazing
    directionality `T_{-1} / T_{+1}`, grating-equation angles, and total power
    balance across all propagating orders from a completed
    `slanted_grating_coupler` simulation.
    """
    dz = float(sim.grid.dz[0])
    mon_below = sim.monitor("below")
    mon_above = sim.monitor("above")
    pb = FloquetPort(
        mon_below,
        side="below",
        reference_position=sim.cell.z_ref_below,
        port_id=1,
        dn=dz,
    )
    pa = FloquetPort(
        mon_above,
        side="above",
        reference_position=sim.cell.z_ref_above,
        port_id=2,
        dn=dz,
    )
    pol_u = "TE" if sim.polarization.upper() in ("TE", "S") else "TM"
    a_inc = pb.mode_amplitude((1, 0, 0, pol_u), direction="in")
    orders = tuple(int(m) for m in sim.cell.orders_x)
    n_f = sim.frequencies.size

    r_orders = np.full((n_f, len(orders)), np.nan, dtype=float)
    t_orders = np.full((n_f, len(orders)), np.nan, dtype=float)
    for io, m in enumerate(orders):
        r_amp = pb.mode_amplitude((1, m, 0, pol_u), direction="out")
        t_amp = pa.mode_amplitude((2, m, 0, pol_u), direction="out")
        with np.errstate(divide="ignore", invalid="ignore"):
            r_orders[:, io] = np.where(
                np.isfinite(r_amp), np.abs(r_amp / a_inc) ** 2, np.nan
            )
            t_orders[:, io] = np.where(
                np.isfinite(t_amp), np.abs(t_amp / a_inc) ** 2, np.nan
            )

    r_tot = np.nansum(r_orders, axis=1)
    t_tot = np.nansum(t_orders, axis=1)
    rt_tot = r_tot + t_tot

    mid = n_f // 2
    im_m2 = orders.index(-2)
    im_m1 = orders.index(-1)
    im_0 = orders.index(0)
    im_p1 = orders.index(+1)
    im_p2 = orders.index(+2)

    t_m1_c = float(t_orders[mid, im_m1])
    t_0_c = float(t_orders[mid, im_0])
    t_p1_c = float(t_orders[mid, im_p1])
    r_0_c = float(r_orders[mid, im_0])
    t_m2_c = float(t_orders[mid, im_m2]) if np.isfinite(t_orders[mid, im_m2]) else None
    t_p2_c = float(t_orders[mid, im_p2]) if np.isfinite(t_orders[mid, im_p2]) else None

    metrics = {
        "R_0": r_0_c,
        "T_m2": t_m2_c,
        "T_m1": t_m1_c,
        "T_0": t_0_c,
        "T_p1": t_p1_c,
        "T_p2": t_p2_c,
        "directionality_m1_over_p1": float(t_m1_c / max(t_p1_c, 1e-12)),
        "R_total": float(r_tot[mid]),
        "T_total": float(t_tot[mid]),
        "energy_total": float(rt_tot[mid]),
        "min_R": float(np.min(r_tot)),
        "max_R": float(np.max(r_tot)),
        "min_T": float(np.min(t_tot)),
        "max_T": float(np.max(t_tot)),
        "power_balance_min": float(np.min(rt_tot)),
        "power_balance_max": float(np.max(rt_tot)),
        "bragg_slant_angle_deg": float(sim.design["bragg_slant_angle_deg"]),
        "theta_tran_m1_deg": float(sim.design["theta_tran_m1_deg"]),
        "theta_tran_0_deg": float(sim.design["theta_tran_0_deg"]),
        "theta_tran_p1_deg": float(sim.design["theta_tran_p1_deg"]),
    }
    spectra = {
        "R": r_tot,
        "T": t_tot,
        "R_plus_T": rt_tot,
        "T_m1": np.where(np.isfinite(t_orders[:, im_m1]), t_orders[:, im_m1], 0.0),
        "T_0": np.where(np.isfinite(t_orders[:, im_0]), t_orders[:, im_0], 0.0),
        "T_p1": np.where(np.isfinite(t_orders[:, im_p1]), t_orders[:, im_p1], 0.0),
        "R_0": np.where(np.isfinite(r_orders[:, im_0]), r_orders[:, im_0], 0.0),
    }
    return {"metrics": metrics, "spectra": spectra, **metrics, **spectra}


# ==============================================================================
# 5. Ch08 `dfb_laser_1d` (from tutorials/08_light_sources/08-07_dfb_laser)
# ==============================================================================


def _cwt_transfer_matrix(
    length: float,
    kappa: float,
    alpha: float,
    delta: float,
    phase: float = 0.0,
) -> np.ndarray:
    """Compute the 2x2 Kogelnik-Shank coupled-wave transfer matrix."""
    q = complex(alpha) - 1j * complex(delta)
    gamma_c = np.sqrt(complex(kappa) ** 2 + q**2)
    u = gamma_c * float(length)
    ch = np.cosh(u)
    sh_over_gamma = float(length) if abs(u) < 1e-12 else np.sinh(u) / gamma_c
    ep = np.exp(-1j * float(phase))
    em = np.exp(1j * float(phase))
    m11 = ch + q * sh_over_gamma
    m12 = -1j * complex(kappa) * ep * sh_over_gamma
    m21 = 1j * complex(kappa) * em * sh_over_gamma
    m22 = ch - q * sh_over_gamma
    return np.array([[m11, m12], [m21, m22]], dtype=complex)


def _cwt_characteristic_residual(
    alpha_l: float,
    delta_l: float,
    kappa_l: float,
    phase_shift: float = 0.0,
) -> complex:
    m_left = _cwt_transfer_matrix(
        0.5, float(kappa_l), float(alpha_l), float(delta_l), phase=-float(phase_shift)
    )
    m_right = _cwt_transfer_matrix(
        0.5, float(kappa_l), float(alpha_l), float(delta_l), phase=float(phase_shift)
    )
    m_tot = m_right @ m_left
    return complex(m_tot[1, 1])


def solve_cwt_uniform(kappa_l: float, m_order: int = 1) -> dict[str, float]:
    """
    Solve the Kogelnik & Shank (1972) coupled-wave threshold equation for a
    uniform index-coupled DFB grating (`08-07_dfb_laser`).
    """
    kl = float(kappa_l)
    if kl <= 0.0:
        raise ValueError(f"kappa_l must be > 0, got {kappa_l}.")
    m = max(1, int(m_order))

    def _residual(x: np.ndarray) -> list[float]:
        gl = complex(float(x[0]), float(x[1]))
        sh_over_g = 1.0 + (gl**2) / 6.0 if abs(gl) < 1e-8 else np.sinh(gl) / gl
        val = sh_over_g - ((-1) ** (m - 1)) * (-1j / kl)
        return [float(val.real), float(val.imag)]

    u_guess = float(np.arcsinh(m * np.pi / kl))
    v_guess = (m - 0.15) * np.pi
    res = root(_residual, [u_guess, v_guess], tol=1e-14)
    gl = complex(abs(float(res.x[0])), abs(float(res.x[1])))
    ql = gl / np.tanh(gl)
    a_th, d_th = float(ql.real), abs(float(ql.imag))
    return {
        "kappa_l": kl,
        "alpha_th_l": a_th,
        "delta_th_l": d_th,
        "g_th_l": 2.0 * a_th,
    }


def solve_cwt_qws(kappa_l: float, m_order: int = 0) -> dict[str, float]:
    """
    Solve the Haus & Shank (1976) coupled-wave threshold equation for a
    quarter-wave-shifted (`Phi = pi / 2`) DFB grating (`08-07_dfb_laser`).
    """
    kl = float(kappa_l)
    if kl <= 0.0:
        raise ValueError(f"kappa_l must be > 0, got {kappa_l}.")
    if int(m_order) == 0:

        def _f0(al: float) -> float:
            gl = np.sqrt(kl**2 + al**2)
            return float(gl * np.cosh(0.5 * gl) - (al + kl) * np.sinh(0.5 * gl))

        a_th = float(brentq(_f0, 1e-9, max(10.0, 4.0 / max(kl, 0.1))))
        d_th = 0.0
    else:
        m = int(m_order)
        d0 = float(np.sqrt(kl**2 + ((m + 0.5) * np.pi) ** 2))
        a0 = max(0.8, 2.0 / max(kl, 0.3))

        def _res_side(x: np.ndarray) -> list[float]:
            val = _cwt_characteristic_residual(
                float(x[0]), float(x[1]), kl, phase_shift=0.5 * np.pi
            )
            return [float(val.real), float(val.imag)]

        sol = root(_res_side, [a0, d0], tol=1e-14)
        a_th, d_th = float(sol.x[0]), abs(float(sol.x[1]))

    return {
        "kappa_l": kl,
        "alpha_th_l": a_th,
        "delta_th_l": d_th,
        "g_th_l": 2.0 * a_th,
    }


def _solve_cwt_phase_shifted(kappa_l: float, phase_shift: float) -> dict[str, float]:
    """Solve for the lowest-threshold mode and stopband edge at general `phase_shift`."""
    kl = float(kappa_l)
    phi = float(phase_shift)
    if abs(phi) < 1e-9:
        u1 = solve_cwt_uniform(kl, m_order=1)
        return {
            "alpha_th_l": u1["alpha_th_l"],
            "delta_th_l": u1["delta_th_l"],
            "stopband_delta_l": u1["delta_th_l"],
            "stopband_alpha_th_l": u1["alpha_th_l"],
        }
    if abs(abs(phi) - 0.5 * np.pi) < 1e-9:
        q0 = solve_cwt_qws(kl, m_order=0)
        q1 = solve_cwt_qws(kl, m_order=1)
        return {
            "alpha_th_l": q0["alpha_th_l"],
            "delta_th_l": 0.0,
            "stopband_delta_l": q1["delta_th_l"],
            "stopband_alpha_th_l": q1["alpha_th_l"],
        }

    candidates: list[tuple[float, float]] = []
    for sgn in (1.0, -1.0):
        target = sgn * np.exp(-1j * phi)
        for d_guess in (-5.5, -3.5, -1.5, 0.0, 1.5, 3.5, 5.5):

            def _res(x: np.ndarray, _t: complex = target) -> list[float]:
                al, dl = float(x[0]), float(x[1])
                ql = al - 1j * dl
                gl = np.sqrt(kl**2 + ql**2)
                sh_over_x = 1.0 if abs(gl) < 1e-12 else np.sinh(0.5 * gl) / (0.5 * gl)
                ch = np.cosh(0.5 * gl)
                val = -1j * kl * 0.5 * sh_over_x - _t * (ch - 0.5 * ql * sh_over_x)
                return [float(val.real), float(val.imag)]

            sol = root(_res, [0.8, d_guess], tol=1e-12)
            if (
                sol.success
                and sol.x[0] > 0.01
                and abs(sol.fun[0]) + abs(sol.fun[1]) < 1e-8
            ):
                cand = (float(sol.x[0]), float(sol.x[1]))
                if not any(
                    abs(c[0] - cand[0]) < 1e-4 and abs(c[1] - cand[1]) < 1e-4
                    for c in candidates
                ):
                    candidates.append(cand)
    candidates.sort(key=lambda item: item[0])
    a0, d0 = candidates[0]
    a1, d1 = candidates[1] if len(candidates) > 1 else candidates[0]
    return {
        "alpha_th_l": a0,
        "delta_th_l": d0,
        "stopband_delta_l": abs(d1),
        "stopband_alpha_th_l": a1,
    }


def _grating_modulation(
    z_coords: np.ndarray,
    grating_period: float,
    phase_shift: float,
) -> np.ndarray:
    phi = float(phase_shift)
    if abs(phi) < 1e-12:
        return np.sin(2.0 * np.pi * z_coords / float(grating_period))
    if abs(phi - 0.5 * np.pi) < 1e-12:
        return -np.sin(2.0 * np.pi * np.abs(z_coords) / float(grating_period))
    theta = np.where(z_coords < 0.0, -phi, phi)
    return np.cos(2.0 * np.pi * z_coords / float(grating_period) + theta)


class _DFBLaser1DSimulation(Simulation):
    """
    1D index-coupled DFB laser resonator `Simulation` (`08-07_dfb_laser`).
    """

    def __init__(
        self,
        f_min: float,
        f_max: float,
        structures: list[Box],
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        z_axis: np.ndarray,
        meta: dict[str, Any],
        gain_g0: float,
        i_sat: float,
        n_cycles: float,
        cfln_eff: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            f_min,
            f_max,
            structures=structures,
            boundaries=(
                ["periodic", "periodic", "abc"],
                ["periodic", "periodic", "abc"],
            ),
            cfln=cfln_eff,
            **kwargs,
        )
        self._custom_axes = (
            np.asarray(x_axis, dtype=float),
            np.asarray(y_axis, dtype=float),
            np.asarray(z_axis, dtype=float),
        )
        self.meta = meta
        self.gain_g0 = float(gain_g0)
        self.i_sat = float(i_sat)
        self.n_cycles = float(n_cycles)
        self.estimate_kwargs: dict[str, Any] = {"dtype": "float64"}
        self.stopped_by: str = "fixed_steps"

        f_b = float(meta["f_B"])
        t0_opt = float(meta["T0"])
        self.pulse = GaussianSource(frequency=f_b, fwidth=0.08 * f_b)
        self._max_sim_time = float(self.n_cycles * t0_opt)
        self.trace: np.ndarray = np.array([], dtype=float)
        self.ex_profile: np.ndarray = np.array([], dtype=float)

    def _axis(self, axis: int) -> np.ndarray:
        return self._custom_axes[int(axis)].copy()

    def _new_solver(self, with_structures: bool) -> SolverFIT3D:
        n0 = float(self.meta["n0"])
        solver = SolverFIT3D(
            self.grid,
            cfln=self.cfln,
            bc_low=["periodic", "periodic", "abc"],
            bc_high=["periodic", "periodic", "abc"],
            bg=[n0**2, 1.0, 0.0],
            use_gpu=self.use_gpu,
            verbose=0,
        )
        if with_structures:
            z_nodes = self.grid.z[: solver.Nz]
            cav_len = float(self.meta["L"])
            n1 = float(self.meta["n1"])
            in_grat = (z_nodes >= -0.5 * cav_len) & (z_nodes <= 0.5 * cav_len)
            # Second-order Bragg-center calibration: in the 1D sinusoidal permittivity
            # grating eps(z) = eps_0_grat + 2*n0*n1*mod(z), second-order Bloch wave
            # coupling between forward and backward harmonics shifts the effective index
            # by O((n1/n0)^2). Setting eps_0_grat = n0^2 * (1 + 1.5 * (n1/n0)^2)
            # cancels this second-order shift on the discrete FIT grid and centers the
            # stopband on the Kogelnik-Shank Bragg frequency f_B = c / (2 * n0 * Lambda).
            eps_0_grat = (n0**2) * (1.0 + 1.5 * (n1 / n0) ** 2)
            mod = _grating_modulation(
                z_nodes,
                grating_period=float(self.meta["Lambda"]),
                phase_shift=float(self.meta["phase_shift"]),
            )
            eps_z = np.where(in_grat, eps_0_grat + 2.0 * n0 * n1 * mod, n0**2)
            for comp in ("x", "y", "z"):
                solver.ieps[:, :, :, comp] = (1.0 / (eps_z * epsilon_0))[None, None, :]
            solver.update_tensors()

            if abs(self.gain_g0) > 0.0:
                omega_b = float(self.meta["omega_B"])
                t0_opt = float(self.meta["T0"])
                dx = float(self.meta["dx"])
                sg = SaturableGain(
                    omega_0=omega_b,
                    gamma=1.5 * omega_b,
                    g0=self.gain_g0,
                    I_sat=self.i_sat,
                    tau_I=6.0 * t0_opt,
                    eps_inf=n0**2,
                )
                solver.add_gain_material(
                    sg,
                    center=(0.0, 0.0, 0.0),
                    size=(2.0 * dx, 2.0 * dx, cav_len),
                )
                # SolverFIT3D.add_gain_material initializes the ADE update coefficients
                # a1 and den from scalar sg.eps_inf = n0^2, which would overwrite the
                # spatially modulated grating permittivity stored in grp["eps_s"] during
                # step_gain: E = (a1 * E_old + (D - P) / eps_0) / den. Copying the
                # inhomogeneous static array grp["eps_s"] into a1 and den preserves the
                # Bragg index grating eps(z) inside the active gain region.
                grp = solver._gain_groups[-1]
                grp["a1"] = grp["eps_s"].copy()
                grp["den"] = grp["eps_s"].copy()
        return solver

    def _run(
        self, solver: SolverFIT3D, energy_decay: float | None, Nt: int
    ) -> tuple[list[Any], dict[str, Any]]:
        _ = energy_decay
        f_b = float(self.meta["f_B"])
        t0_opt = float(self.meta["T0"])
        dt = float(solver.dt)
        iz_c = int(self.meta["iz_center"])
        iz_3 = int(self.meta["iz_third"])
        t0 = 15.0 * t0_opt
        tau = 4.0 * t0_opt
        trace = np.zeros(int(Nt), dtype=float)
        snap_step = min(int(95.0 * t0_opt / dt), int(Nt) - 1)
        ex_prof = np.zeros(solver.Nz, dtype=float)

        for n in range(int(Nt)):
            t = n * dt
            if t < 3.5 * t0:
                env = np.exp(-0.5 * ((t - t0) / tau) ** 2) * np.sin(
                    2.0 * np.pi * f_b * (t - t0)
                )
                # Excite both symmetric center and off-center third point so both
                # the defect mode (m=0) and stopband-edge modes (m=+-1) are probed
                solver.E[:, :, iz_c, "x"] += env
                solver.E[:, :, iz_3, "x"] += 0.5 * env
            solver.one_step()
            trace[n] = float(solver.E[0, 0, iz_3, "x"])
            if n == snap_step:
                ex_prof = np.asarray(solver.E[0, 0, :, "x"], dtype=float).copy()

        solver.Nt = int(Nt)
        self.trace = trace
        self.ex_profile = ex_prof
        return [], {}

    def run(
        self,
        energy_decay: float | None = None,
        max_time: float | None = None,
        reference: bool = False,
    ) -> _DFBLaser1DSimulation:
        _ = energy_decay
        budget_cut = max_time is not None and float(max_time) < self._max_sim_time
        if max_time is None:
            eff_time = self._max_sim_time
        else:
            eff_time = min(float(max_time), self._max_sim_time)
        super().run(
            energy_decay=None,
            max_time=eff_time,
            reference=reference,
        )
        self.stopped_by = "step_budget" if budget_cut else "fixed_steps"
        return self


def dfb_laser_1d(
    lam0: float = 1.50e-6,
    n0: float = 3.0,
    n_periods: int = 40,
    kappa_l: float = 2.0,
    phase_shift: float = 1.5707963267948966,
    cpp: int = 24,
    gain_g0: float = 0.0,
    i_sat: float = 1.0e7,
    n_cycles: int = 160,
    **simulation_kwargs: Any,
) -> Simulation:
    """
    1D index-coupled distributed-feedback (DFB) laser resonator with optional
    central phase shift and saturable gain (`08-07_dfb_laser`, Kogelnik & Shank
    1972; Haus & Shank 1976).

    Models a periodic refractive-index grating of pitch `Lambda = lam0 / (2 * n0)`
    and length `L = n_periods * Lambda` terminated by index-matched reflectionless
    facets (`R_facet = 0`). With `phase_shift = pi / 2` (quarter-wave shift), a
    single non-degenerate defect mode forms at the Bragg center (`delta_L = 0`),
    flanked by stopband-edge side modes (`m = +-1`). With `phase_shift = 0.0`
    (uniform grating), the Bragg center is forbidden and the cavity oscillates on
    the symmetric stopband-edge doublet `+-|delta_th,1 * L|`.

    Parameters
    ----------
    lam0 : float, optional
        Bragg vacuum wavelength [m]. Default 1.50 um.
    n0 : float, optional
        Background effective refractive index. Default 3.0.
    n_periods : int, optional
        Number of Bragg grating periods (`L = n_periods * Lambda`). Default 40.
    kappa_l : float, optional
        Dimensionless index-coupling strength `kappa * L`. Default 2.0.
    phase_shift : float, optional
        One-way central grating phase shift [rad] (`pi / 2` for quarter-wave
        shifted DFB, `0.0` for uniform DFB). Default pi / 2.
    cpp : int, optional
        Grid cells per Bragg period `Lambda`. Default 24.
    gain_g0 : float, optional
        Small-signal modal power gain coefficient [1/m] inside the grating
        (`0.0` for cold-cavity ring-down). Default 0.0.
    i_sat : float, optional
        Saturation intensity [W/m^2] for `SaturableGain`. Default 1.0e7 W/m^2.
    n_cycles : int, optional
        Number of optical cycles at `f_B` to evolve. Default 160.
    **simulation_kwargs
        Additional simulation keyword arguments (`n_freqs`, `cells_per_wavelength`,
        `max_cell`, `padding`, `use_gpu`).

    Returns
    -------
    Simulation
        Configured 1D `_DFBLaser1DSimulation`. Analyze with
        `dfb_laser_1d_results`.
    """
    if "kappa_L" in simulation_kwargs:
        kappa_l = float(simulation_kwargs.pop("kappa_L"))
    lam0 = float(lam0)
    n0 = float(n0)
    n_periods = int(n_periods)
    kappa_l = float(kappa_l)
    phase_shift = float(phase_shift)
    cpp = int(cpp)
    gain_g0 = float(gain_g0)
    i_sat = float(i_sat)
    n_cycles = int(n_cycles)

    if min(lam0, n0, kappa_l, i_sat, n_cycles) <= 0.0:
        raise ValueError("lam0, n0, kappa_l, i_sat, and n_cycles must be > 0.")
    if n_periods < 4 or cpp < 6:
        raise ValueError("Require n_periods >= 4 and cpp >= 6.")

    cpw_override = simulation_kwargs.pop("cells_per_wavelength", None)
    if cpw_override is not None:
        cpp = max(cpp, int(np.ceil(0.5 * float(cpw_override))))
    max_cell_user = simulation_kwargs.get("max_cell")

    f_b = c_light / lam0
    omega_b = 2.0 * np.pi * f_b
    t0_opt = 1.0 / f_b
    grating_period = lam0 / (2.0 * n0)
    if max_cell_user is not None:
        cpp = max(cpp, int(np.ceil(grating_period / float(max_cell_user))))

    cav_len = n_periods * grating_period
    dz = grating_period / cpp
    pad_user = simulation_kwargs.pop("padding", None)
    pad_cells = (
        max(8, int(np.ceil(float(pad_user) / dz))) if pad_user is not None else 16
    )
    nz_grat = n_periods * cpp
    nz_total = nz_grat + 2 * pad_cells
    z_min = -0.5 * cav_len - pad_cells * dz
    z_max = 0.5 * cav_len + pad_cells * dz
    dx = 50.0 * dz

    kappa = kappa_l / cav_len
    n1 = kappa * lam0 / np.pi
    if abs(n1) >= 0.8 * n0:
        raise ValueError("Index modulation n1 exceeds physical waveguide bound.")

    cfln_med = 0.90
    cfln_eff = float(cfln_med * (n0 - abs(n1)) * np.sqrt(1.0 + 2.0 / (50.0**2)))

    x_axis = np.array([-0.5 * dx, 0.5 * dx], dtype=float)
    y_axis = np.array([-0.5 * dx, 0.5 * dx], dtype=float)
    z_axis = np.linspace(z_min, z_max, nz_total + 1)

    cwt_ref = _solve_cwt_phase_shifted(kappa_l, phase_shift)
    df_edge = float(
        cwt_ref["stopband_delta_l"] * c_light / (2.0 * np.pi * n0 * cav_len)
    )
    f_min = 0.92 * f_b
    f_max = 1.08 * f_b
    n_freqs = int(simulation_kwargs.pop("n_freqs", 101))
    simulation_kwargs.pop("n_pml", None)

    left_grat = Box(
        center=(0.0, 0.0, -0.25 * cav_len),
        size=(dx, dx, 0.5 * cav_len),
        material=n0**2,
    )
    right_grat = Box(
        center=(0.0, 0.0, +0.25 * cav_len),
        size=(dx, dx, 0.5 * cav_len),
        material=n0**2,
    )

    meta = {
        "lam0": lam0,
        "n0": n0,
        "n1": float(n1),
        "f_B": float(f_b),
        "omega_B": float(omega_b),
        "T0": float(t0_opt),
        "Lambda": float(grating_period),
        "L": float(cav_len),
        "n_periods": n_periods,
        "cells_per_period": cpp,
        "dz": float(dz),
        "dx": float(dx),
        "pad_cells": pad_cells,
        "nz_grat": nz_grat,
        "nz_total": nz_total,
        "iz_center": pad_cells + nz_grat // 2,
        "iz_third": pad_cells + nz_grat // 3,
        "kappa_l": kappa_l,
        "phase_shift": phase_shift,
    }
    cpw_eff = float((lam0 / (n0 + abs(n1))) / dz)

    sim = _DFBLaser1DSimulation(
        f_min,
        f_max,
        structures=[left_grat, right_grat],
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        meta=meta,
        gain_g0=gain_g0,
        i_sat=i_sat,
        n_cycles=n_cycles,
        cfln_eff=cfln_eff,
        cells_per_wavelength=cpw_eff if cpw_override is None else float(cpw_override),
        n_pml=10,
        n_freqs=n_freqs,
        **simulation_kwargs,
    )
    sim.design = {
        "lam0": lam0,
        "f_bragg_hz": float(f_b),
        "n0": n0,
        "grating_period_m": float(grating_period),
        "cavity_length_m": float(cav_len),
        "n_periods": n_periods,
        "kappa_l": kappa_l,
        "phase_shift": phase_shift,
        "cpp": cpp,
        "cwt_alpha_th_l": float(cwt_ref["alpha_th_l"]),
        "cwt_delta_th_l": float(cwt_ref["delta_th_l"]),
        "cwt_stopband_delta_l": float(cwt_ref["stopband_delta_l"]),
        "cwt_stopband_low_f_hz": float(f_b - df_edge),
        "cwt_stopband_high_f_hz": float(f_b + df_edge),
        "cwt_stopband_width_hz": float(2.0 * df_edge),
    }
    return sim


def dfb_laser_1d_results(sim: _DFBLaser1DSimulation) -> dict[str, Any]:
    """
    Extract the lasing/threshold mode frequency, quality factor, normalized
    threshold gain `alpha_th_l`, stopband edge frequencies, and coupled-wave
    theory (CWT) reference values from a completed `dfb_laser_1d` simulation.
    """
    f_b = float(sim.meta["f_B"])
    t0_opt = float(sim.meta["T0"])
    cav_len = float(sim.meta["L"])
    n0 = float(sim.meta["n0"])
    dt = float(sim.solver.dt)

    i_start = min(int(60.0 * t0_opt / dt), max(0, sim.trace.size // 3))
    ring_sig = sim.trace[i_start:]
    peak_trace = float(np.max(np.abs(sim.trace))) if sim.trace.size else 0.0
    peak_ring = float(np.max(np.abs(ring_sig))) if ring_sig.size else 0.0
    if peak_ring <= 1e-4 * max(peak_trace, 1e-30):
        res = harminv(ring_sig, dt, fmin=0.91 * f_b, fmax=1.09 * f_b)[0:0]
    else:
        res = harminv(
            ring_sig,
            dt,
            fmin=0.91 * f_b,
            fmax=1.09 * f_b,
            max_rel_error=2.5e-2,
            min_rel_amplitude=1e-3,
        )
        if len(res) > 0:
            res = res[np.abs(res.Q) > 15.0]

    if len(res) == 0:
        lasing_f_hz = float("nan")
        lasing_q = float("nan")
        alpha_l_0 = float("nan")
        delta_l_0 = float("nan")
        sb_low_f = float("nan")
        sb_high_f = float("nan")
        sb_delta_l = float("nan")
        sb_alpha_l = float("nan")
    else:
        order = np.argsort(res.decay_rate)
        i0 = int(order[0])
        lasing_f_hz = float(res.frequency[i0])
        lasing_q = float(abs(res.Q[i0]))
        alpha_l_0 = float(res.decay_rate[i0] * (n0 / c_light) * cav_len)
        delta_l_0 = float(2.0 * np.pi * n0 * (lasing_f_hz - f_b) / c_light * cav_len)

        # Identify lower and upper stopband-edge modes without falling back to CWT
        freqs_all = np.asarray(res.frequency, dtype=float)
        alphas_all = np.asarray(res.decay_rate, dtype=float) * (n0 / c_light) * cav_len
        deltas_all = 2.0 * np.pi * n0 * (freqs_all - f_b) / c_light * cav_len

        # Exclude the central defect mode (|delta_L| < 0.5) when finding stopband edges
        edge_mask = np.abs(deltas_all) > 0.5
        if np.any(edge_mask & (deltas_all < 0.0)) and np.any(
            edge_mask & (deltas_all > 0.0)
        ):
            neg_idx = np.flatnonzero(edge_mask & (deltas_all < 0.0))
            pos_idx = np.flatnonzero(edge_mask & (deltas_all > 0.0))
            i_low = int(neg_idx[int(np.argmin(alphas_all[neg_idx]))])
            i_high = int(pos_idx[int(np.argmin(alphas_all[pos_idx]))])
            sb_low_f = float(freqs_all[i_low])
            sb_high_f = float(freqs_all[i_high])
            sb_delta_l = 0.5 * float(abs(deltas_all[i_high] - deltas_all[i_low]))
            sb_alpha_l = 0.5 * float(alphas_all[i_low] + alphas_all[i_high])
        else:
            sb_low_f = float("nan")
            sb_high_f = float("nan")
            sb_delta_l = float("nan")
            sb_alpha_l = float("nan")

    # Normalized cavity spectral density on sim.frequencies via DFT of ringdown trace
    t_vec = np.arange(ring_sig.size, dtype=float) * dt
    window = np.hanning(ring_sig.size)
    sig_w = ring_sig * window
    dft = np.sum(
        sig_w[None, :]
        * np.exp(-2j * np.pi * sim.frequencies[:, None] * t_vec[None, :]),
        axis=1,
    )
    psd = np.abs(dft) ** 2
    psd_max = float(np.max(psd)) if psd.size else 0.0
    psd_norm = (
        psd / psd_max
        if psd_max > 1e-30
        else np.full_like(psd, float("nan"), dtype=float)
    )

    metrics = {
        "lasing_mode_f_hz": lasing_f_hz,
        "lasing_mode_q": lasing_q,
        "alpha_th_l": alpha_l_0,
        "delta_th_l": delta_l_0,
        "stopband_low_f_hz": sb_low_f,
        "stopband_high_f_hz": sb_high_f,
        "stopband_width_hz": float(sb_high_f - sb_low_f),
        "stopband_delta_l": sb_delta_l,
        "stopband_alpha_th_l": sb_alpha_l,
        "cwt_alpha_th_l": float(sim.design["cwt_alpha_th_l"]),
        "cwt_delta_th_l": float(sim.design["cwt_delta_th_l"]),
        "cwt_stopband_low_f_hz": float(sim.design["cwt_stopband_low_f_hz"]),
        "cwt_stopband_high_f_hz": float(sim.design["cwt_stopband_high_f_hz"]),
        "cwt_stopband_delta_l": float(sim.design["cwt_stopband_delta_l"]),
    }
    spectra = {
        "spectrum": psd_norm,
    }
    return {"metrics": metrics, "spectra": spectra, **metrics, **spectra}
