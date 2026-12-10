# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Model of Tutorial 3.9: second-harmonic generation (SHG) at a symmetry-protected quasi-BIC of a slanted
TiO2 nanograting on x-cut thin-film lithium niobate (Hou et al. 2026).

Device (Hou et al., Laser Photonics Rev. 20, e71456 (2026), doi:10.1002/lpor.71456, arXiv:2602.00830, Fig. 1):
TiO2 nano-PER wires of width W = 530 nm, height 510 nm, period P = 910 nm, slant angle alpha = 5 deg, on a
610 nm x-cut LN film on SiO2. The wires run along the LN optic axis. Under TE illumination (E along the wires)
the pump sees n_e and drives P_Z = 2 d33 E_Z^2 only: a scalar (E_z, H_x, H_y) problem at both omega and 2 omega.

Grid frame (2D unit cell, one cell along the wires):
  x = across the wires (period P, periodic)          = crystal -Y
  y = film normal (light propagates along -y, CPML)  = crystal X
  z = along the wires (invariant, periodic, 1 cell)  = crystal Z (optic axis)
R = [e_y, -e_x, e_z] (crystal axes as columns), det R = +1. The pump enters from the grating side (y > 0) as in
the experiment; the SH is collected on the substrate side (y < 0).

Numbers that are not in the paper are marked ASSUMED or INFERRED below; nothing is fitted to the measured
SHG efficiency or the measured Q.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0

import wakis
from wakis.chi2 import Chi2Material, point_group_d, rotate_chi2, voigt_to_chi2
from wakis.diffraction import DiffractionMonitor
from wakis.resonances import ResonanceMonitor
from wakis.sources import ContinuousSource, CurrentSource, GaussianSource
from wakis.templates.photonics import PolySlab
from wakis.templates.shapes import assign_materials

HERE = Path(__file__).resolve().parent


def _load_tfln_model():
    """Tutorial 3.8's material model (Zelmon LN, Malitson SiO2, Miller-scaled d), loaded by path so that its
    folder does not shadow this folder's modules on sys.path."""
    import importlib.util

    name = "tfln_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE.parent / "03-08_tfln_shg" / "tfln_model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tm = _load_tfln_model()

ETA0 = float(np.sqrt(mu_0 / epsilon_0))

# ------------------------------------------------------------------ device (Hou et al. 2026, Fig. 1c caption)
PERIOD_M = 910e-9
WIDTH_M = 530e-9  # horizontal width of a wire
H_TIO2_M = 510e-9
H_LN_M = 610e-9
SLANT_DEG = 5.0  # fabricated slant angle alpha
# Paper read-outs (main text / figures; see the notebook for where each comes from)
LAM_TE10_BIC_PAPER_NM = 1765.0  # Fig. 1d: TE10 band edge at kx = 0, alpha = 0 (read from the plot, +-3 nm)
LAM_TE20_PAPER_NM = 1757.0  # Fig. 1d: TE20 band edge at kx = 0, alpha = 0 (read from the plot, +-3 nm)
Q_TE10_SIM_PAPER_5DEG = 1e5  # text: "theoretical Q-factor of about 10^5" at alpha = 5 deg, normal incidence
ETA_NORM_MEASURED_CM2_GW = 0.15e-2  # text: eta_I,norm = 1.5e-3 cm^2/GW (= 0.15 % cm^2/GW), ps pump
Q_LASER_RANGE = (1400.0, 2200.0)  # text: ps laser "Q-factor" lambda/d_lambda
TAU_PULSE_S = 7e-12  # Methods: pulse duration ~7 ps
D_PAPER_PM_V = {"d33": -27.0, "d31": -4.3, "d22": 2.1}  # Methods: tensor used in their COMSOL model

# ------------------------------------------------------------------ assumptions
# INFERRED: the TiO2 nano-PER index is not reported in the paper. It is chosen so that the alpha = 0 TE10 BIC
# of this model sits at the paper's simulated 1765 nm (study "calib"); the TE20 position is then a prediction.
N_PER_DEFAULT = 1.57  # = round(n_per*, 3) from data/calib/summary.json (1.56998)
LAM_REF_M = 1765e-9  # wavelength at which LN / SiO2 permittivities are evaluated (pump band)


def eps_materials(lam_m=LAM_REF_M, n_per=N_PER_DEFAULT):
    """Relative permittivities at ``lam_m`` [m]: LN (n_e^2, n_o^2, Zelmon), SiO2 (Malitson), TiO2 nano-PER."""
    e, o = tm.eps_ln(lam_m)
    return {"ln_e": e, "ln_o": o, "sio2": tm.eps_sio2(lam_m), "per": float(n_per) ** 2}


def d_pm_V(lam_m=LAM_REF_M):
    """d33, d31, d22 [pm/V] at the pump wavelength (Schiek 2012 / Shoji 1997, Miller-scaled; Tutorial 3.8)."""
    return tm.d_coefficients_pm_V(lam_m)


# crystal axes as columns in the grid frame: X -> +y, Y -> -x, Z -> +z
R_GRID = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def chi2_crystal(d33, d31, d22):
    """3m chi^(2) = 2 d [m/V] in the crystal frame (Kleinman, d15 = d31)."""
    return voigt_to_chi2(point_group_d("3m", d33=d33 * 1e-12, d31=d31 * 1e-12, d22=d22 * 1e-12))


def bar_vertices(alpha_deg=SLANT_DEG, y_bottom=None):
    """
    Parallelogram (x, y) [m] of one slanted wire, centroid at x = 0, counter-clockwise.

    ``y_bottom`` < H_LN extends the slanted walls downwards (used only to set the background permittivity
    of the film's top interface edges in the chi2 build; the film overwrites the extension).
    """
    t = np.tan(np.deg2rad(alpha_deg))
    y0, y1 = H_LN_M, H_LN_M + H_TIO2_M
    yb = y0 if y_bottom is None else float(y_bottom)

    def xc(yy):  # wall-centre line, centroid of the physical wire at x = 0
        return (yy - 0.5 * (y0 + y1)) * t

    return np.array(
        [
            [xc(yb) - 0.5 * WIDTH_M, yb],
            [xc(yb) + 0.5 * WIDTH_M, yb],
            [xc(y1) + 0.5 * WIDTH_M, y1],
            [xc(y1) - 0.5 * WIDTH_M, y1],
        ]
    )


def y_nodes(h, pad_air_m=1.4e-6, pad_sub_m=1.4e-6, n_pml=20):
    """
    Film-normal nodes [m]: uniform step h_ln = H_LN / ceil(H_LN / h), nodes on y = 0 and y = H_LN.

    A single step across both film interfaces makes the dual cells of the interface edges symmetric, so the
    linear (assign_materials) and octant (chi2) paths give the same interface permittivity. The wire top
    (TiO2/air) is not snapped: E_z is tangential there and the subpixel fill handles it.
    """
    n_ln = int(np.ceil(H_LN_M / h - 1e-9))
    h_ln = H_LN_M / n_ln
    top = H_LN_M + H_TIO2_M
    n_lo = int(np.ceil(pad_sub_m / h_ln)) + n_pml
    n_hi = int(np.ceil((top + pad_air_m) / h_ln)) + n_pml
    return h_ln * np.arange(-n_lo, n_hi + 1, dtype=float)


def cell_size(cpw, lam_m=LAM_REF_M, n_per=N_PER_DEFAULT):
    """Grid step [m] for ``cpw`` cells per wavelength in the highest-index material at the pump."""
    eps = eps_materials(lam_m, n_per)
    n_max = float(np.sqrt(max(eps["ln_e"], eps["ln_o"], eps["per"], eps["sio2"])))
    return lam_m / n_max / float(cpw)


def build(
    alpha_deg=SLANT_DEG,
    cpw=20,
    n_per=N_PER_DEFAULT,
    lam_m=LAM_REF_M,
    chi2=None,
    kx=0.0,
    n_pml=20,
    cfln=0.95,
    f_sync_hz=None,
    defer_chi2=False,
):
    """
    Unit-cell solver and geometry.

    Parameters
    ----------
    alpha_deg : float
        Slant angle of the wires [deg] (0 = mirror-symmetric cell, true BIC).
    cpw : float
        Cells per pump wavelength in the highest-index material.
    n_per : float
        TiO2 nano-PER refractive index [-].
    lam_m : float
        Wavelength [m] at which the (non-dispersive) permittivities are evaluated.
    chi2 : None or dict
        ``None``: linear model, LN written into ``ieps`` (n_e^2 on the z edges). A dict
        ``{'d33', 'd31', 'd22'}`` [pm/V] (optionally ``'rotation'``): LN placed with
        `add_nonlinear_shape` and a `Chi2Material` (octant stencil).
    kx : float
        Bloch wavenumber along x [rad/m]; non-zero makes the fields complex (linear only).
    f_sync_hz : float or None
        If given, dt is lowered (from the CFL value) to 1 / (f_sync * N) with integer N, so that windowed
        DFTs over whole periods of f_sync (and 2 f_sync) are exact, without leakage of the strong pump into
        the weak second-harmonic bin.
    defer_chi2 : bool
        chi2 path only: prepare the background permittivity and the `Chi2Material` but do not call
        `add_nonlinear_shape` (the caller attaches it later, see `run_cw(warm_start_periods=...)`).
    """
    h = cell_size(cpw, lam_m, n_per)
    nx = max(8, int(np.round(PERIOD_M / h)))
    x = np.linspace(-0.5 * PERIOD_M, 0.5 * PERIOD_M, nx + 1)
    y = y_nodes(PERIOD_M / nx, n_pml=n_pml)
    dz = 2.0 * PERIOD_M / nx
    z = np.array([0.0, dz])
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    bloch = abs(kx) > 0.0
    if bloch and chi2 is not None:
        raise NotImplementedError("chi2 needs real fields: Bloch kx != 0 is linear only.")
    bx = "bloch" if bloch else "periodic"
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=[bx, "cpml", "periodic"],
        bc_high=[bx, "cpml", "periodic"],
        n_pml=int(n_pml),
        k_bloch=(-float(kx), 0.0, 0.0),
        dtype=np.complex128 if bloch else np.float64,
        cfln=float(cfln),
        verbose=0,
    )
    if f_sync_hz is not None:
        steps_per_period = int(np.ceil(1.0 / (float(f_sync_hz) * solver.dt)))
        dt_sync = 1.0 / (float(f_sync_hz) * steps_per_period)
        solver = wakis.SolverFIT3D(
            grid,
            bc_low=[bx, "cpml", "periodic"],
            bc_high=[bx, "cpml", "periodic"],
            n_pml=int(n_pml),
            k_bloch=(-float(kx), 0.0, 0.0),
            dtype=np.complex128 if bloch else np.float64,
            dt=dt_sync,
            verbose=0,
        )
    eps = eps_materials(lam_m, n_per)
    big = 1.0  # extrusion range along z [m], far beyond the 1-cell domain
    ln_shape = PolySlab(
        [[-0.5 * PERIOD_M, 0.0], [0.5 * PERIOD_M, 0.0], [0.5 * PERIOD_M, H_LN_M], [-0.5 * PERIOD_M, H_LN_M]],
        -big,
        big,
        eps["ln_e"],
    )
    f_ref = c_light / lam_m
    # Interface edges shared by two touching solids: assign_materials paints each solid over the value
    # already on the edge, so painting the film over the ambient-mixed edge of the wire would put air into
    # an LN/TiO2 edge (first-order error; found in this tutorial). Extend the neighbours half-way into the
    # film so that the film is painted (linear path) or octant-mixed (chi2 path, eps_bg=None) over the pure
    # neighbour: SiO2 below, wire or air above. The film interior overwrites the extensions.
    sub_ext = PolySlab(
        [[-0.5 * PERIOD_M, y[0] - 1e-6], [0.5 * PERIOD_M, y[0] - 1e-6], [0.5 * PERIOD_M, 0.5 * H_LN_M], [-0.5 * PERIOD_M, 0.5 * H_LN_M]],
        -big,
        big,
        eps["sio2"],
    )
    bar_ext = PolySlab(bar_vertices(alpha_deg, y_bottom=0.5 * H_LN_M), -big, big, eps["per"])
    if chi2 is None:
        assign_materials(solver, [sub_ext, bar_ext, ln_shape], f_ref, averaging="kottke")
        material = None
    else:
        assign_materials(solver, [sub_ext, bar_ext], f_ref, averaging="kottke")
        rot = chi2.get("rotation", R_GRID)
        material = Chi2Material(
            eps_inf=[eps["ln_o"], eps["ln_o"], eps["ln_e"]],
            chi2_m_per_V=chi2_crystal(chi2["d33"], chi2["d31"], chi2["d22"]),
            rotation=rot,
            stencil="octant",
            tol=1e-15,
        )
        if not defer_chi2:
            solver.add_nonlinear_shape(material, ln_shape)
    meta = {
        "alpha_deg": float(alpha_deg),
        "cpw": float(cpw),
        "n_per": float(n_per),
        "lam_ref_m": float(lam_m),
        "h_m": float(PERIOD_M / nx),
        "nx": int(nx),
        "ny": int(y.size - 1),
        "dz_m": float(dz),
        "n_cells": int(nx * (y.size - 1)),
        "dt_s": float(solver.dt),
        "n_pml": int(n_pml),
        "y_top_m": float(H_LN_M + H_TIO2_M),
        "y_pml_lo_m": float(y[n_pml]),
        "y_pml_hi_m": float(y[-1 - n_pml]),
        "eps": eps,
        "slant_offset_m": float(H_TIO2_M * np.tan(np.deg2rad(alpha_deg))),
        "kx": float(kx),
        "_ln_shape": ln_shape,
    }
    return solver, meta, material


def planes(meta):
    """Source and monitor planes [m] (all in homogeneous, uniformly meshed regions)."""
    h = meta["h_m"]
    top = meta["y_top_m"]
    y_src = top + 0.9e-6
    return {
        "y_src": y_src,
        "y_refl": top + 0.45e-6,  # between structure and source (air)
        "y_trans": -0.7e-6,  # substrate
        "y_above_src": y_src + 0.25e-6,  # outgoing reflected wave only
        "h": h,
    }


def _plane_size(meta):
    return (PERIOD_M, 0.0, meta["dz_m"])


def preflight_solver(solver, n_steps, machine="laptop"):
    """wakis.estimate preflight for ``n_steps`` on ``machine``; returns the estimate as a dict."""
    from wakis.estimate import estimate_from_solver, preflight

    est = estimate_from_solver(solver, steps=int(n_steps))
    preflight(est, machine)
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v)) for k, v in vars(est).items()}


# ================================================================== linear runs
def retune(alpha_deg, f_guess_hz, cpw=20, n_per=N_PER_DEFAULT, ring_periods=1500):
    """
    Resonance frequency of the q-BIC on the exact discrete operator of a CW run pumped near ``f_guess_hz``.

    A CW run lowers dt to a whole fraction of the pump period (`build(f_sync_hz=...)`), and the FIT resonance
    moves with dt (temporal dispersion, O((w dt)^2)): at 20 cpw the shift is ~3e-6 relative, comparable to the
    half width of a Q = 1e5 q-BIC. The ring-down is therefore repeated with the synced dt. The integer number
    of steps per period is unchanged by a shift this small, so one pass is exact.
    """
    r = run_ringdown(alpha_deg, cpw, n_per, lam_c_m=c_light / f_guess_hz, fwidth_frac=0.01, ring_periods=ring_periods, f_sync_hz=f_guess_hz)
    best = None
    for probe in r["probes"]:
        for m in probe:
            if "Q" in m and np.isfinite(m["Q"]) and (best is None or abs(m["Q"]) > best[1]):
                best = (m["f_hz"], abs(m["Q"]))
    # steps per period of the ring-down grid and of the CW grid that will be built at the retuned frequency
    n0 = int(round(1.0 / (f_guess_hz * r["meta"]["dt_s"])))
    s1, _, _ = build(alpha_deg, cpw, n_per, f_sync_hz=best[0])
    n1 = int(round(1.0 / (best[0] * s1.dt)))
    return {"f_hz": best[0], "Q": best[1], "f_guess_hz": float(f_guess_hz), "rel_shift": best[0] / f_guess_hz - 1.0, "same_dt": n0 == n1, "dt_s": r["meta"]["dt_s"]}



def run_ringdown(
    alpha_deg, cpw=20, n_per=N_PER_DEFAULT, lam_c_m=LAM_REF_M, fwidth_frac=0.03, ring_periods=600, kx=0.0, chi2=None, f_sync_hz=None
):
    """
    Broadband line-current kick inside the LN film, free ring-down, harminv.

    Returns the modes in +-3 fwidth around the centre frequency (f, Q, |amplitude|). ``f_sync_hz`` uses the
    time step of a CW run at that frequency (see `build`): the discrete resonance depends on dt.
    """
    solver, meta, _ = build(alpha_deg, cpw, n_per, kx=kx, chi2=chi2, f_sync_hz=f_sync_hz)
    f0 = c_light / lam_c_m
    wf = GaussianSource(frequency=f0, fwidth=fwidth_frac * f0)
    x_src = -0.31 * PERIOD_M  # off every symmetry plane
    src = CurrentSource(wf, component="z", center=(x_src, 0.37 * H_LN_M, 0.5 * meta["dz_m"]), size=(0.0, 0.0, meta["dz_m"]))
    probes = [
        ResonanceMonitor("Ez", center=(xp, yp, 0.5 * meta["dz_m"]), t_start=wf.end_time)
        for xp, yp in ((0.23 * PERIOD_M, 0.55 * H_LN_M), (-0.11 * PERIOD_M, 0.81 * H_LN_M))
    ]
    n_steps = int((wf.end_time + ring_periods / f0) / solver.dt)
    t0 = time.time()
    solver.emsolve(n_steps, source=src, monitors=probes)
    wall = time.time() - t0
    out = {"meta": _jsonable(meta), "n_steps": n_steps, "wall_s": wall, "probes": []}
    fmin, fmax = f0 * (1 - 3 * fwidth_frac), f0 * (1 + 3 * fwidth_frac)
    for p in probes:
        try:
            res = p.harminv(fmin, fmax, max_rel_error=None)
            modes = [
                {"f_hz": float(f), "lam_nm": float(c_light / f * 1e9), "Q": float(q), "amp": float(abs(a)), "err": float(e)}
                for f, q, a, e in zip(res.frequency, res.Q, res.amplitude, res.error)
            ]
        except Exception as exc:  # pragma: no cover - reported, not hidden
            modes = [{"error": repr(exc)}]
        out["probes"].append(modes)
    return out


def _sheet(meta, y, wf, amplitude=1.0, amp_func=None):
    return CurrentSource(
        wf,
        component="z",
        center=(0.0, y, 0.5 * meta["dz_m"]),
        size=_plane_size(meta),
        amplitude=amplitude,
        amp_func=amp_func,
    )


def run_spectrum(alpha_deg, cpw=20, n_per=N_PER_DEFAULT, lam_c_m=LAM_REF_M, fwidth_frac=0.04, n_freq=801, run_periods=4000, kx=0.0):
    """
    Plane-wave transmission/reflection (zero order) of the grating, normal incidence from the air side.

    A reference run without structure gives the incident flux; both runs use the same mesh and planes.
    """
    f0 = c_light / lam_c_m
    freqs = np.linspace(f0 * (1 - 2.5 * fwidth_frac), f0 * (1 + 2.5 * fwidth_frac), n_freq)
    out = {}
    for label in ("ref", "dev"):
        solver, meta, _ = build(alpha_deg, cpw, n_per, kx=kx)
        if label == "ref":
            solver.ieps.fromarray(np.full(3 * solver.N, 1.0 / epsilon_0) * (np.asarray(solver.ieps.toarray()) != 0))
        pl = planes(meta)
        wf = GaussianSource(frequency=f0, fwidth=fwidth_frac * f0)
        src = _sheet(meta, pl["y_src"], wf)
        m_r = DiffractionMonitor(freqs, center=(0.0, pl["y_refl"], 0.5 * meta["dz_m"]), size=_plane_size(meta))
        m_t = DiffractionMonitor(freqs, center=(0.0, pl["y_trans"], 0.5 * meta["dz_m"]), size=_plane_size(meta))
        n_steps = int((wf.end_time + run_periods / f0) / solver.dt)
        solver.emsolve(n_steps, source=src, monitors=[m_r, m_t])
        pr, pt = m_r.get_power(), m_t.get_power()
        i0 = int(np.flatnonzero(m_r.orders[0] == 0)[0])
        j0 = int(np.flatnonzero(m_r.orders[1] == 0)[0])
        out[label] = {"down_r": pr["down"][:, i0, j0], "up_r": pr["up"][:, i0, j0], "down_t": pt["down"][:, i0, j0]}
        out["meta"] = _jsonable(meta)
        out["n_steps"] = n_steps
    inc = out["ref"]["down_r"]
    return {
        "freqs_hz": freqs.tolist(),
        "lam_nm": (c_light / freqs * 1e9).tolist(),
        "T0": (out["dev"]["down_t"] / inc).tolist(),
        "R0": (out["dev"]["up_r"] / inc).tolist(),
        "inc_check": (out["dev"]["down_r"] / inc).tolist(),
        "meta": out["meta"],
        "n_steps": out["n_steps"],
    }


# ================================================================== CW drive (linear or chi2) with windowed DFT
class _Window:
    """Windowed DFT of the full Ez plane and of the source signal at a set of frequencies."""

    def __init__(self, solver, freqs):
        self.freqs = np.asarray(freqs, dtype=float)
        nx, ny = solver.Nx - 1, solver.Ny
        self.ez = np.zeros((self.freqs.size, nx, ny), dtype=complex)
        self.n = 0

    def update(self, solver, t):
        """Call after ``one_step`` that advanced E to t + dt."""
        ez = np.asarray(solver.E[:, :, 0, "z"])[:-1, :]
        ker = solver.dt * np.exp(-2j * np.pi * self.freqs * (t + solver.dt))
        self.ez += ker[:, None, None] * ez[None]
        self.n += 1


def run_cw(
    alpha_deg,
    f_pump_hz,
    q_load,
    cpw=20,
    n_per=N_PER_DEFAULT,
    chi2=None,
    e_inc_V_m=1.0e6,
    settle_tau=7.0,
    window_periods=40,
    source_y=None,
    harmonic_freqs=None,
    kx=0.0,
    amp_func=None,
    machine="laptop",
    log=print,
    warm_start_periods=None,
):
    """
    Continuous-wave sheet drive to steady state, then a windowed DFT of the planes and of Ez(x, y).

    ``source_y`` (``None`` = pump sheet in air, or a key of `planes`, e.g. ``'y_trans'``) places the sheet.

    The sheet current K is set so that a plane wave of amplitude ``e_inc_V_m`` leaves it in its own medium
    (|E| = eta K / 2, continuum; the reference flux is measured anyway). ``q_load`` (the loaded Q from the
    ring-down) sets the settling time ``settle_tau * Q / omega``.
    """
    f = float(f_pump_hz)
    warm = chi2 is not None and warm_start_periods is not None
    if warm:
        # linear run to the pump steady state, then attach chi2 (undepleted: the pump does not change) and run
        # only until the non-resonant SH settles
        solver, meta, _ = build(alpha_deg, cpw, n_per, chi2=None, kx=kx, f_sync_hz=f)
        s_bg, _, material = build(alpha_deg, cpw, n_per, chi2=chi2, kx=kx, f_sync_hz=f, defer_chi2=True)
        ieps_bg = np.asarray(s_bg.ieps.toarray()).copy()
        del s_bg
    else:
        solver, meta, material = build(alpha_deg, cpw, n_per, chi2=chi2, kx=kx, f_sync_hz=f)
    pl = planes(meta)
    freqs = [f] if harmonic_freqs is None else list(harmonic_freqs)
    tau = q_load / (2 * np.pi * f)
    period = 1.0 / f
    ramp = max(8 * period, min(tau, 400 * period))
    # pump: sheet in air above the wires; reciprocal runs: sheet on a monitor plane (source_y)
    y_src = pl["y_src"] if source_y is None else pl[source_y]
    n_src = float(np.sqrt(meta["eps"]["sio2"])) if y_src < 0 else 1.0
    k_sheet = 2.0 * e_inc_V_m * n_src / ETA0  # |E| = (eta0/n) K/2
    wf = ContinuousSource(f, ramp_time=ramp)
    src = _sheet(meta, y_src, wf, amplitude=k_sheet, amp_func=amp_func)
    t_settle = ramp + settle_tau * tau
    n_settle = int(np.ceil(t_settle / solver.dt))
    # integer number of pump periods in the window -> no leakage at f and 2f
    n_win = int(np.round(window_periods * period / solver.dt))  # exact: dt = period / integer
    n_attach = None
    if warm:
        n_attach = n_settle
        n_settle += int(np.round(warm_start_periods * period / solver.dt))
    n_total = n_settle + n_win
    est = preflight_solver(solver, n_total, machine=machine)
    log(f"cw: alpha={alpha_deg} f={f:.6e} Q={q_load:.3g} tau={tau:.3e}s steps={n_total} chi2={chi2 is not None}")
    mons = {
        key: DiffractionMonitor(freqs, center=(0.0, pl[key], 0.5 * meta["dz_m"]), size=_plane_size(meta))
        for key in ("y_refl", "y_trans")
    }
    win = _Window(solver, freqs)
    src_dft = np.zeros(len(freqs), dtype=complex)
    t0 = time.time()
    t = 0.0
    for n in range(n_total):
        if n_attach is not None and n == n_attach:
            solver.ieps.fromarray(ieps_bg)
            solver.add_nonlinear_shape(material, meta["_ln_shape"])
            log(f"  chi2 attached at step {n} (warm start)")
        src.update(solver, t)
        solver.one_step()
        if n >= n_settle:
            for m in mons.values():
                m.update(solver, t)
            win.update(solver, t)
            # source current enters at t + dt/2 (CurrentSource convention)
            src_dft += solver.dt * np.asarray(wf(t + 0.5 * solver.dt)) * np.exp(-2j * np.pi * np.asarray(freqs) * (t + 0.5 * solver.dt))
        t += solver.dt
        if n % 200000 == 0 and n:
            log(f"  step {n}/{n_total} ({(time.time() - t0) / n * 1e6:.1f} us/step)")
    wall = time.time() - t0
    t_win = n_win * solver.dt
    res = {
        "meta": _jsonable(meta),
        "f_pump_hz": f,
        "freqs_hz": freqs,
        "q_load": float(q_load),
        "e_inc_V_m": float(e_inc_V_m),
        "k_sheet_A_m": float(k_sheet),
        "n_steps": int(n_total),
        "n_window": int(n_win),
        "t_window_s": float(t_win),
        "wall_s": float(wall),
        "us_per_step": float(wall / n_total * 1e6),
        "estimate": est,
        "chi2": chi2 if chi2 is None else {k: v for k, v in chi2.items() if k != "rotation"},
        "source_dft": [[float(v.real), float(v.imag)] for v in src_dft],
        "warm_start_periods": warm_start_periods if warm else None,
        "n_attach": n_attach,
    }
    area = PERIOD_M * meta["dz_m"]
    for key, m in mons.items():
        pw = m.get_power()
        amps = m.get_amplitudes()
        # a y-normal plane has transverse axes (b, c) = (z, x): orders[0] along z (1 cell: only 0), orders[1]
        # along x (the grating orders)
        orders_m = np.asarray(m.orders[1])
        j0 = int(np.flatnonzero(np.asarray(m.orders[0]) == 0)[0])
        entry = {"orders": orders_m.tolist()}
        for d in ("up", "down"):
            # time-averaged power per order [W] = 2 Phi / T^2; intensity per unit cell area [W/m^2]
            entry[f"I_{d}_W_m2"] = (2.0 * pw[d][:, j0, :] / t_win**2 / area).tolist()
            a = amps[f"{d}_s"][:, j0, :] + amps[f"{d}_p"][:, j0, :]
            entry[f"amp_{d}"] = [[[float(v.real), float(v.imag)] for v in row] for row in a]
        res[key] = entry
    # x-averaged Ez phasor on every y row (zero-order field), and the full planes for the overlap check
    ez_ph = 2.0 * win.ez / t_win  # phasor amplitude (E(t) = Re[E exp(+i w t)])
    res["y_nodes_m"] = np.asarray(solver.grid.y).tolist()
    res["x_nodes_m"] = np.asarray(solver.grid.x[:-1]).tolist()
    res["_ez_phasor"] = ez_ph  # popped by the caller into an .npz
    res["_material"] = material
    return res


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    return obj


def save_json(path, obj):
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1))
