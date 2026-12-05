"""
Fit a lossless few-pole Lorentz effective 1D host to diamond waveguide dispersion targets.

Matches the exact discrete 1D FIT dispersion ``host_model.k_discrete`` (or the continuous relation
``host_model.k_continuous`` when ``--fit-mode continuous`` is selected) to a target waveguide group-velocity
dispersion curve ``beta2(omega)`` across a spectral band around the pump, with weighted constraints on
``beta2(omega0)``, ``beta3(omega0)``, and the lower zero-dispersion wavelength (ZDW).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import subprocess
import sys

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
for _p in (str(STUDY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from scipy.constants import c, centi, femto, micro, milli, nano, pi, pico, tera  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import brentq, least_squares  # noqa: E402

import host_model  # noqa: E402
from wakis.dispersive import Lorentz  # noqa: E402
from wakis.nonlinear import KerrMaterial  # noqa: E402

SOURCES_PATH = STUDY_DIR / "sources" / "material_sources.json"
TARGETS_DIR = STUDY_DIR / "targets"

DEFAULT_DZ_NM = 25.0
DEFAULT_DX_TRANSVERSE_NM = 1000.0
DEFAULT_COURANT = 0.9
DEFAULT_N_IR = 1
DEFAULT_N_UV = 1
DEFAULT_EPS_INF_MIN = 1.0
DEFAULT_EPS_INF_MAX = 20.0
DEFAULT_F_IR_MIN_THZ = 0.5
DEFAULT_RED_GUARD_FACTOR = 0.9
DEFAULT_LAMBDA_RED_GUARD_NM = 2600.0
DEFAULT_BLUE_GUARD_FACTOR = 1.1
DEFAULT_LAMBDA_BLUE_GUARD_NM = 400.0
DEFAULT_F_UV_MAX_THZ = 9000.0
DEFAULT_DE_MAX = 500.0
DEFAULT_N_BAND = 120
DEFAULT_BAND_HI_NM = 1300.0
DEFAULT_BAND_LO_NM = 700.0
DEFAULT_FLOOR_FRAC = 0.1
DEFAULT_W_CONSTRAINT = 30.0
DEFAULT_IR_STARTS_THZ = (5.0, 20.0, 35.0, 50.0, 70.0, 100.0)
DEFAULT_UV_STARTS_THZ = (800.0, 1200.0, 2000.0, 3000.0)
DEFAULT_EPS_INF_STARTS = (1.2, 2.5, 5.0)
DEFAULT_IR_DE_STARTS = (1.0, 5.0, 20.0)
DEFAULT_UV_DE_STARTS = (1.0,)
DEFAULT_SCAN_STEP_NM = 5.0
DEFAULT_TOL_BETA2 = 0.02
DEFAULT_TOL_BETA3 = 0.05
DEFAULT_TOL_ZDW_NM = 5.0
DEFAULT_REL_STEP = 2.0e-3
DEFAULT_ZDW_SEARCH_MARGIN_NM = 200.0
DEFAULT_DIV_THRESHOLDS = (0.05, 0.10)
DEFAULT_PENALTY = 1.0e6
DEFAULT_N_ROOT_GRID = 256


def load_material_sources(path: Path = SOURCES_PATH) -> dict:
    """
    Load physical material and pump parameters from ``sources/material_sources.json``.

    Parameters
    ----------
    path : Path, optional
        Path to the material sources JSON file.

    Returns
    -------
    dict
        Parsed JSON dictionary of physical parameters and citations.
    """
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _find_bracketing_root(
    fun,
    omega_nodes: np.ndarray,
    w_min: float,
    w_max: float,
) -> float | None:
    """
    Find a root of ``fun(omega)`` on ``[w_min, w_max]`` using ``brentq`` on the bracketing data interval.

    Parameters
    ----------
    fun : callable
        Scalar function of angular frequency ``omega`` [rad/s].
    omega_nodes : np.ndarray
        Sorted ascending data nodes in angular frequency [rad/s].
    w_min, w_max : float
        Lower and upper angular frequency bounds [rad/s].

    Returns
    -------
    float or None
        Root angular frequency [rad/s], or ``None`` if no sign change is found.
    """
    interior = omega_nodes[(omega_nodes > w_min) & (omega_nodes < w_max)]
    grid = np.concatenate([[float(w_min)], interior, [float(w_max)]])
    vals = np.asarray([float(fun(w)) for w in grid], dtype=float)
    for k in range(len(grid) - 1):
        v0, v1 = vals[k], vals[k + 1]
        if not (np.isfinite(v0) and np.isfinite(v1)):
            continue
        if v0 == 0.0:
            return float(grid[k])
        if v0 * v1 <= 0.0:
            return float(
                brentq(lambda w: float(fun(w)), float(grid[k]), float(grid[k + 1]))
            )
    return None


def load_target(
    name: str, sources_path: Path = SOURCES_PATH, targets_dir: Path = TARGETS_DIR
) -> dict:
    """
    Load a waveguide dispersion target curve and construct smooth ``beta2`` and ``beta3`` splines.

    Parameters
    ----------
    name : {'melchert_fig1', 'modesolver_richardson'}
        Target identifier.
    sources_path : Path, optional
        Path to ``material_sources.json``.
    targets_dir : Path, optional
        Directory containing target JSON files.

    Returns
    -------
    dict
        Target dictionary containing:
        - ``'name'``: target name,
        - ``'file_path'``: path to the source JSON file,
        - ``'beta2'``: callable ``omega [rad/s] -> beta2 [s^2/m]``,
        - ``'beta3'``: callable ``omega [rad/s] -> beta3 [s^3/m]``,
        - ``'zdw_m'``: lower ZDW of the target spline [m],
        - ``'zdw_nm'``: lower ZDW of the target spline [nm],
        - ``'zdw_upper_m'``: upper ZDW of the target spline [m] or None,
        - ``'zdw_upper_nm'``: upper ZDW of the target spline [nm] or None,
        - ``'wavelength_range_m'``: ``(lambda_min_m, lambda_max_m)`` [m],
        - ``'wavelength_range_nm'``: ``(lambda_min_nm, lambda_max_nm)`` [nm],
        - ``'reference_zdws_nm'``: dictionary of reference ZDW values [nm],
        - ``'zdw_vs_reference'``: differences between the target's own ZDW and reference ZDWs [nm].
    """
    mat_sources = load_material_sources(sources_path)
    pump_lam_nm = float(mat_sources["pump_case_A"]["wavelength_nm"])
    pump_lam_m = pump_lam_nm * nano
    w_pump = 2.0 * pi * c / pump_lam_m
    zdw_paper = mat_sources["zdw_paper_nm"]

    clean_name = str(name).strip()
    if clean_name == "melchert_fig1":
        target_path = Path(targets_dir) / "melchert_fig1_beta2.json"
        with target_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        lam_nm = np.asarray(raw["wavelength_nm"], dtype=float)
        lam_m = lam_nm * nano
        omega = 2.0 * pi * c / lam_m
        beta2_s2_m = np.asarray(raw["beta2_ps2_per_m"], dtype=float) * (pico**2)
        order = np.argsort(omega)
        omega_sorted = omega[order]
        beta2_sorted = beta2_s2_m[order]

        beta2_spline = CubicSpline(omega_sorted, beta2_sorted)
        beta3_spline = beta2_spline.derivative(1)
        ref_zdws_nm = {
            "zdw_paper_lower_nm": float(zdw_paper["lower"]),
            "zdw_paper_upper_nm": float(zdw_paper["upper"]),
        }
    elif clean_name == "modesolver_richardson":
        target_path = Path(targets_dir) / "richardson_peter_modesolver.json"
        with target_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        ext = raw["extrapolated_n_eff"]
        lam_nm = np.asarray(ext["wavelength_nm"], dtype=float)
        n_eff = np.asarray(ext["n_eff"], dtype=float)
        lam_m = lam_nm * nano
        omega = 2.0 * pi * c / lam_m
        order = np.argsort(omega)
        omega_sorted = omega[order]
        n_eff_sorted = n_eff[order]

        beta_nodes = omega_sorted * n_eff_sorted / c
        beta_spline = CubicSpline(omega_sorted, beta_nodes)
        beta2_spline = beta_spline.derivative(2)
        beta2_sorted = beta2_spline(omega_sorted)
        beta2_node_spline = CubicSpline(omega_sorted, beta2_sorted)
        beta3_spline = beta2_node_spline.derivative(1)
        zdw_ext = raw["zdw_extrapolated"]
        ref_zdws_nm = {
            "zdw_richardson_nm": float(zdw_ext[0]),
            "zdw_paper_lower_nm": float(zdw_paper["lower"]),
            "zdw_richardson_upper_nm": float(zdw_ext[1]),
            "zdw_paper_upper_nm": float(zdw_paper["upper"]),
        }
    else:
        raise ValueError(
            f"Unknown target {name!r}; expected 'melchert_fig1' or 'modesolver_richardson'."
        )

    w_zdw_lower = _find_bracketing_root(
        beta2_spline, omega_sorted, w_pump, float(omega_sorted[-1])
    )
    if w_zdw_lower is None:
        raise RuntimeError(f"Failed to bracket lower ZDW for target {clean_name!r}.")
    zdw_m = 2.0 * pi * c / w_zdw_lower
    zdw_nm = zdw_m / nano

    w_zdw_upper = _find_bracketing_root(
        beta2_spline, omega_sorted, float(omega_sorted[0]), w_pump
    )
    zdw_upper_m = (2.0 * pi * c / w_zdw_upper) if w_zdw_upper is not None else None
    zdw_upper_nm = (zdw_upper_m / nano) if zdw_upper_m is not None else None

    zdw_vs_ref = {}
    for key, ref_val in ref_zdws_nm.items():
        if "upper" in key:
            own_val = zdw_upper_nm
        else:
            own_val = zdw_nm
        if own_val is not None:
            diff_nm = float(own_val - ref_val)
            zdw_vs_ref[key] = {
                "target_nm": float(own_val),
                "reference_nm": float(ref_val),
                "diff_nm": diff_nm,
                "abs_diff_nm": abs(diff_nm),
                "differs": bool(abs(diff_nm) > 0.0),
            }

    lam_order = np.argsort(lam_nm)
    return {
        "name": clean_name,
        "file_path": str(target_path),
        "beta2": beta2_spline,
        "beta3": beta3_spline,
        "zdw_m": float(zdw_m),
        "zdw_nm": float(zdw_nm),
        "zdw_upper_m": float(zdw_upper_m) if zdw_upper_m is not None else None,
        "zdw_upper_nm": float(zdw_upper_nm) if zdw_upper_nm is not None else None,
        "wavelength_range_m": (float(lam_m.min()), float(lam_m.max())),
        "wavelength_range_nm": (float(lam_nm.min()), float(lam_nm.max())),
        "wavelength_nm": lam_nm[lam_order].tolist(),
        "beta2_s2_per_m": (
            beta2_spline(2.0 * pi * c / (lam_nm[lam_order] * nano))
        ).tolist(),
        "omega_nodes_rad_s": omega_sorted.tolist(),
        "reference_zdws_nm": ref_zdws_nm,
        "zdw_vs_reference": zdw_vs_ref,
    }


def make_grid(
    dz_nm: float = DEFAULT_DZ_NM,
    dx_transverse_nm: float = DEFAULT_DX_TRANSVERSE_NM,
    courant: float = DEFAULT_COURANT,
) -> dict:
    """
    Build the 1D/3D FIT grid dictionary with timestep ``dt`` and 3D Courant number ``C3``.

    Parameters
    ----------
    dz_nm : float, optional
        Longitudinal cell size ``dz`` [nm].
    dx_transverse_nm : float, optional
        Transverse cell size ``dx = dy`` [nm].
    courant : float, optional
        Courant factor [-].

    Returns
    -------
    dict
        Grid parameters ``dz_m`` [m], ``dx_transverse_m`` [m], ``courant`` [-],
        ``dt_s`` [s], and ``courant_3d`` [-].
    """
    dz_m = float(dz_nm) * nano
    dxt_m = float(dx_transverse_nm) * nano
    cfl = float(courant)
    dt_s = host_model.grid_dt(dz_m, dxt_m, cfl)
    c3 = float(c * dt_s * np.sqrt(2.0 / dxt_m**2 + 1.0 / dz_m**2))
    return {
        "dz_nm": float(dz_nm),
        "dx_transverse_nm": float(dx_transverse_nm),
        "dz_m": float(dz_m),
        "dx_transverse_m": float(dxt_m),
        "courant": cfl,
        "dt_s": float(dt_s),
        "courant_3d": c3,
    }


def _resolve_grid(grid: dict) -> tuple[float, float, float, float, float]:
    """Extract ``(dz_m, dxt_m, courant, dt_s, courant_3d)`` in SI units from a grid dict."""
    if "dz_m" in grid:
        dz_m = float(grid["dz_m"])
    elif "dz_nm" in grid:
        dz_m = float(grid["dz_nm"]) * nano
    else:
        dz_m = float(grid["dz"])

    if "dx_transverse_m" in grid:
        dxt_m = float(grid["dx_transverse_m"])
    elif "dx_transverse_nm" in grid:
        dxt_m = float(grid["dx_transverse_nm"]) * nano
    elif "dxt" in grid:
        dxt_m = float(grid["dxt"])
    else:
        dxt_m = DEFAULT_DX_TRANSVERSE_NM * nano

    courant = float(grid["courant"]) if "courant" in grid else DEFAULT_COURANT
    dt_s = (
        float(grid["dt_s"])
        if "dt_s" in grid
        else host_model.grid_dt(dz_m, dxt_m, courant)
    )
    c3 = (
        float(grid["courant_3d"])
        if "courant_3d" in grid
        else float(c * dt_s * np.sqrt(2.0 / dxt_m**2 + 1.0 / dz_m**2))
    )
    return dz_m, dxt_m, courant, dt_s, c3


def _build_stencil_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 7-point central-difference weights for ``(beta1, beta2, beta3)`` from ``host_model.taylor_coefficients``."""
    offsets = np.arange(-3, 3 + 1, dtype=float)
    n_pts = offsets.size
    eye = np.eye(n_pts, dtype=float)
    w_b1 = np.empty(n_pts, dtype=float)
    w_b2 = np.empty(n_pts, dtype=float)
    w_b3 = np.empty(n_pts, dtype=float)
    for idx in range(n_pts):
        tc = host_model.taylor_coefficients(
            lambda _, col=eye[idx]: col, 1.0, rel_step=1.0
        )
        w_b1[idx] = tc["beta1"]
        w_b2[idx] = tc["beta2"]
        w_b3[idx] = tc["beta3"]
    return w_b1, w_b2, w_b3


_STENCIL_W_B1, _STENCIL_W_B2, _STENCIL_W_B3 = _build_stencil_weights()


def _stencil_beta123(
    k_vals: np.ndarray, h: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate 7-point central-difference ``(beta1, beta2, beta3)`` matching ``host_model.taylor_coefficients``.

    Parameters
    ----------
    k_vals : np.ndarray
        Wavenumber values of shape ``(7, ...)`` at ``omega + h * np.arange(-3, 4)``.
    h : float or np.ndarray
        Step size ``rel_step * omega`` [rad/s].

    Returns
    -------
    beta1, beta2, beta3 : np.ndarray
        Derivatives ``d^n k / d omega^n`` [s^n/m].
    """
    b1 = np.tensordot(_STENCIL_W_B1, k_vals, axes=(0, 0)) / h
    b2 = np.tensordot(_STENCIL_W_B2, k_vals, axes=(0, 0)) / (h**2)
    b3 = np.tensordot(_STENCIL_W_B3, k_vals, axes=(0, 0)) / (h**3)
    return b1, b2, b3


def _vectorized_taylor_b1_b2(
    kfun, omega: np.ndarray, rel_step: float = DEFAULT_REL_STEP
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 7-point central-difference ``beta1`` and ``beta2`` on a 1D array of ``omega`` [rad/s]."""
    w = np.asarray(omega, dtype=float)
    h = float(rel_step) * w
    w_grid = w[None, :] + np.arange(-3, 3 + 1, dtype=float)[:, None] * h[None, :]
    k_vals = np.asarray(kfun(w_grid), dtype=float)
    b1, b2, _ = _stencil_beta123(k_vals, h)
    return b1, b2


def _unpack_params_to_host(x: np.ndarray, n_ir: int, n_uv: int) -> dict:
    """Convert optimization vector ``x = [eps_inf, de_1, f_1_thz, ...]`` to a ``host_model`` dict."""
    eps_inf = float(x[0])
    ir_poles = []
    idx = 1
    for _ in range(n_ir):
        de = float(x[idx])
        f_thz = float(x[idx + 1])
        idx += 2
        ir_poles.append(
            {
                "delta_eps": de,
                "omega_0_rad_s": float(2.0 * pi * f_thz * tera),
                "gamma_rad_s": 0.0,
            }
        )
    uv_poles = []
    for _ in range(n_uv):
        de = float(x[idx])
        f_thz = float(x[idx + 1])
        idx += 2
        uv_poles.append(
            {
                "delta_eps": de,
                "omega_0_rad_s": float(2.0 * pi * f_thz * tera),
                "gamma_rad_s": 0.0,
            }
        )
    ir_poles.sort(key=lambda p: p["omega_0_rad_s"])
    uv_poles.sort(key=lambda p: p["omega_0_rad_s"])
    return {"eps_inf": eps_inf, "poles": ir_poles + uv_poles}


def _enrich_host_human(host: dict, w_pump: float) -> tuple[dict, list[dict]]:
    """Return a clean ``host`` dict (with ``poles_human``) and a human-readable pole list in THz and um."""
    poles_clean = []
    poles_human = []
    for p in host["poles"]:
        w0 = float(p["omega_0_rad_s"])
        de = float(p["delta_eps"])
        gam = float(p["gamma_rad_s"]) if "gamma_rad_s" in p else 0.0
        f_thz = w0 / (2.0 * pi * tera)
        lam_um = (2.0 * pi * c / w0) / micro if w0 > 0.0 else None
        kind = "IR" if w0 < w_pump else "UV"
        poles_clean.append(
            {
                "delta_eps": de,
                "omega_0_rad_s": w0,
                "gamma_rad_s": gam,
            }
        )
        poles_human.append(
            {
                "kind": kind,
                "delta_eps": de,
                "omega_0_rad_s": w0,
                "f_0_thz": float(f_thz),
                "lambda_0_um": float(lam_um) if lam_um is not None else None,
                "gamma_rad_s": gam,
            }
        )
    host_out = {
        "eps_inf": float(host["eps_inf"]),
        "poles": poles_clean,
        "poles_human": poles_human,
    }
    return host_out, poles_human


def _is_host_stable_and_propagating(
    host: dict,
    dz_m: float,
    dt_s: float,
    courant_3d: float,
    w_guard: np.ndarray,
) -> tuple[bool, bool]:
    """Check (a) ``KerrMaterial.is_stable(dt, courant=C3)`` and (b) finite ``k_discrete`` across ``w_guard``."""
    poles = [
        Lorentz(
            float(p["delta_eps"]),
            float(p["omega_0_rad_s"]),
            float(p["gamma_rad_s"]) if "gamma_rad_s" in p else 0.0,
        )
        for p in host["poles"]
    ]
    km = KerrMaterial(eps_inf=float(host["eps_inf"]), poles=poles)
    stable = bool(km.is_stable(dt_s, courant=courant_3d))
    kd_guard = host_model.k_discrete(host, w_guard, dz_m, dt_s)
    propagating = bool(np.all(np.isfinite(kd_guard)))
    return stable, propagating


def _run_single_start(task: dict) -> dict:
    """Worker function for a single ``least_squares`` multi-start optimization."""
    x0 = np.asarray(task["x0"], dtype=float)
    lb = np.asarray(task["lb"], dtype=float)
    ub = np.asarray(task["ub"], dtype=float)
    n_ir = int(task["n_ir"])
    n_uv = int(task["n_uv"])
    fit_mode = str(task["fit_mode"])
    dz_m = float(task["dz_m"])
    dt_s = float(task["dt_s"])
    courant_3d = float(task["courant_3d"])
    w_stencil = np.asarray(task["w_stencil"], dtype=float)
    h_eval = np.asarray(task["h_eval"], dtype=float)
    b2_t_w0 = float(task["b2_t_w0"])
    b3_t_w0 = float(task["b3_t_w0"])
    b2_t_band = np.asarray(task["b2_t_band"], dtype=float)
    floor = float(task["floor"])
    w_c = float(task["w_c"])
    w_guard = np.asarray(task["w_guard"], dtype=float)
    penalty = float(task["penalty"])
    n_res = 3 + b2_t_band.size

    def residual(x: np.ndarray) -> np.ndarray:
        host = _unpack_params_to_host(x, n_ir, n_uv)
        if fit_mode == "discrete":
            k = host_model.k_discrete(host, w_stencil, dz_m, dt_s)
        else:
            k = host_model.k_continuous(host, w_stencil)
        if not np.all(np.isfinite(k)):
            return np.full(n_res, penalty, dtype=float)
        _, b2, b3 = _stencil_beta123(k, h_eval)
        r_b2_pump = w_c * (b2[0] - b2_t_w0) / abs(b2_t_w0)
        r_b3_pump = w_c * (b3[0] - b3_t_w0) / abs(b3_t_w0)
        r_zdw = w_c * b2[1] / abs(b2_t_w0)
        r_band = (b2[2:] - b2_t_band) / (np.abs(b2_t_band) + floor)
        res = np.empty(n_res, dtype=float)
        res[0] = r_b2_pump
        res[1] = r_b3_pump
        res[2] = r_zdw
        res[3:] = r_band
        if not np.all(np.isfinite(res)):
            return np.full(n_res, penalty, dtype=float)
        return res

    x0_clipped = np.clip(x0, lb, ub)
    sol = least_squares(residual, x0_clipped, bounds=(lb, ub), method="trf")
    host = _unpack_params_to_host(sol.x, n_ir, n_uv)
    stable, propagating = _is_host_stable_and_propagating(
        host, dz_m, dt_s, courant_3d, w_guard
    )
    return {
        "x": sol.x.tolist(),
        "cost": float(sol.cost),
        "host": host,
        "stable": stable,
        "propagating": propagating,
    }


def _find_discrete_zdw(
    kfun,
    w_low: float,
    w_high: float,
    rel_step: float = DEFAULT_REL_STEP,
    n_grid: int = DEFAULT_N_ROOT_GRID,
) -> float | None:
    """Find a root of 7-point ``beta2(omega)`` on ``[w_low, w_high]`` [rad/s] and return wavelength [nm]."""
    w_scan = np.linspace(float(w_low), float(w_high), int(n_grid))
    _, b2_scan = _vectorized_taylor_b1_b2(kfun, w_scan, rel_step=rel_step)

    def b2_scalar(w: float) -> float:
        return float(
            host_model.taylor_coefficients(kfun, float(w), rel_step=rel_step)["beta2"]
        )

    for i in range(len(w_scan) - 1):
        v0, v1 = b2_scan[i], b2_scan[i + 1]
        if not (np.isfinite(v0) and np.isfinite(v1)):
            continue
        if v0 == 0.0:
            w_root = float(w_scan[i])
            return float((2.0 * pi * c / w_root) / nano)
        if v0 * v1 <= 0.0:
            w_root = float(brentq(b2_scalar, float(w_scan[i]), float(w_scan[i + 1])))
            return float((2.0 * pi * c / w_root) / nano)
    return None


def evaluate_host(
    host: dict,
    target: dict | str,
    grid: dict,
    *,
    zdw_target_nm: float | None = None,
    n_band: int = DEFAULT_N_BAND,
    band_hi_nm: float = DEFAULT_BAND_HI_NM,
    band_lo_nm: float = DEFAULT_BAND_LO_NM,
    floor_frac: float = DEFAULT_FLOOR_FRAC,
    lambda_blue_guard_nm: float = DEFAULT_LAMBDA_BLUE_GUARD_NM,
    lambda_red_guard_nm: float = DEFAULT_LAMBDA_RED_GUARD_NM,
    scan_step_nm: float = DEFAULT_SCAN_STEP_NM,
    rel_step: float = DEFAULT_REL_STEP,
    zdw_search_margin_nm: float = DEFAULT_ZDW_SEARCH_MARGIN_NM,
    div_thresholds: tuple[float, ...] = DEFAULT_DIV_THRESHOLDS,
    tol_beta2: float = DEFAULT_TOL_BETA2,
    tol_beta3: float = DEFAULT_TOL_BETA3,
    tol_zdw_nm: float = DEFAULT_TOL_ZDW_NM,
    sources_path: Path = SOURCES_PATH,
    targets_dir: Path = TARGETS_DIR,
) -> dict:
    """
    Evaluate a fitted or mutated Lorentz host on the FIT grid against a dispersion target.

    Parameters
    ----------
    host : dict
        Host dictionary in ``host_model`` format ``{"eps_inf": float, "poles": [...]}``.
    target : dict or str
        Target dictionary from :func:`load_target` or target name string.
    grid : dict
        Grid dictionary from :func:`make_grid`.
    zdw_target_nm : float, optional
        Forced target lower ZDW [nm]; defaults to the target's own ``zdw_m``.
    n_band : int, optional
        Number of uniform angular frequency samples across the fit band.
    band_hi_nm, band_lo_nm : float, optional
        Long- and short-wavelength edges of the fit band [nm].
    floor_frac : float, optional
        Fraction of ``|beta2_target(omega0)|`` used as denominator floor.
    lambda_blue_guard_nm, lambda_red_guard_nm : float, optional
        Short- and long-wavelength guard bounds [nm].
    scan_step_nm : float, optional
        Wavelength step for the divergence scan [nm].
    rel_step : float, optional
        Relative finite-difference step for ``host_model.taylor_coefficients``.
    zdw_search_margin_nm : float, optional
        Margin below ``band_lo_nm`` when bracketing the fitted lower ZDW [nm].
    div_thresholds : tuple of float, optional
        Relative error thresholds for outward wavelength search around the pump.
    tol_beta2, tol_beta3, tol_zdw_nm : float, optional
        Default pass/fail tolerances passed to :func:`check_fit`.
    sources_path, targets_dir : Path, optional
        Paths to material sources and targets directory.

    Returns
    -------
    dict
        Complete evaluation dictionary with ``grid``, ``host``, ``pump``, ``zdw``,
        ``band``, ``divergence``, ``discrete_vs_continuous``, ``dw_phase_matching``,
        ``stable``, ``propagating``, and ``check``.
    """
    if isinstance(target, str):
        target_dict = load_target(
            target, sources_path=sources_path, targets_dir=targets_dir
        )
    else:
        target_dict = target

    mat_sources = load_material_sources(sources_path)
    pump_lam_nm = float(mat_sources["pump_case_A"]["wavelength_nm"])
    pump_lam_m = pump_lam_nm * nano
    w0 = 2.0 * pi * c / pump_lam_m

    dz_m, dxt_m, courant, dt_s, c3 = _resolve_grid(grid)
    grid_out = {
        "dz_nm": float(dz_m / nano),
        "dx_transverse_nm": float(dxt_m / nano),
        "dz_m": float(dz_m),
        "dx_transverse_m": float(dxt_m),
        "courant": float(courant),
        "dt_s": float(dt_s),
        "courant_3d": float(c3),
    }

    host_clean, poles_human = _enrich_host_human(host, w0)

    lam_scan_nm = np.arange(
        float(lambda_blue_guard_nm),
        float(lambda_red_guard_nm) + 0.5 * float(scan_step_nm),
        float(scan_step_nm),
        dtype=float,
    )
    w_guard = 2.0 * pi * c / (lam_scan_nm * nano)
    stable, propagating = _is_host_stable_and_propagating(
        host_clean, dz_m, dt_s, c3, w_guard
    )

    def kfun_d(w):
        return host_model.k_discrete(host_clean, w, dz_m, dt_s)

    def kfun_c(w):
        return host_model.k_continuous(host_clean, w)

    # Pump Taylor coefficients (discrete and continuous)
    tc_d = host_model.taylor_coefficients(kfun_d, w0, rel_step=rel_step)
    tc_c = host_model.taylor_coefficients(kfun_c, w0, rel_step=rel_step)
    n0_d = float(c * tc_d["beta0"] / w0)
    ng_d = float(c * tc_d["beta1"])
    n0_c = float(c * tc_c["beta0"] / w0)
    ng_c = float(c * tc_c["beta1"])

    b2_t_w0 = float(target_dict["beta2"](w0))
    b3_t_w0 = float(target_dict["beta3"](w0))
    rel_err_b2 = float(abs(tc_d["beta2"] - b2_t_w0) / abs(b2_t_w0))
    rel_err_b3 = float(abs(tc_d["beta3"] - b3_t_w0) / abs(b3_t_w0))
    signed_rel_err_b2 = float((tc_d["beta2"] - b2_t_w0) / abs(b2_t_w0))
    signed_rel_err_b3 = float((tc_d["beta3"] - b3_t_w0) / abs(b3_t_w0))
    rel_err_b2_cont = float(abs(tc_c["beta2"] - b2_t_w0) / abs(b2_t_w0))
    rel_err_b3_cont = float(abs(tc_c["beta3"] - b3_t_w0) / abs(b3_t_w0))

    pump_out = {
        "wavelength_nm": pump_lam_nm,
        "wavelength_m": pump_lam_m,
        "omega_0_rad_s": float(w0),
        "beta0": float(tc_d["beta0"]),
        "beta1": float(tc_d["beta1"]),
        "beta2": float(tc_d["beta2"]),
        "beta3": float(tc_d["beta3"]),
        "beta4": float(tc_d["beta4"]),
        "n0": n0_d,
        "ng": ng_d,
        "discrete": {
            **tc_d,
            "n0": n0_d,
            "ng": ng_d,
        },
        "continuous": {
            **tc_c,
            "n0": n0_c,
            "ng": ng_c,
        },
        "target_beta2": b2_t_w0,
        "target_beta3": b3_t_w0,
        "beta2_target": b2_t_w0,
        "beta3_target": b3_t_w0,
        "target": {
            "beta2": b2_t_w0,
            "beta3": b3_t_w0,
        },
        "rel_err_beta2": rel_err_b2,
        "rel_err_beta3": rel_err_b3,
        "signed_rel_err_beta2": signed_rel_err_b2,
        "signed_rel_err_beta3": signed_rel_err_b3,
        "rel_err_beta2_continuous": rel_err_b2_cont,
        "rel_err_beta3_continuous": rel_err_b3_cont,
    }

    # ZDW evaluation
    lam_zdw_lo_search_nm = float(band_lo_nm) - float(zdw_search_margin_nm)
    w_zdw_hi_search = 2.0 * pi * c / (lam_zdw_lo_search_nm * nano)
    fit_lower_nm = _find_discrete_zdw(kfun_d, w0, w_zdw_hi_search, rel_step=rel_step)
    fit_lower_cont_nm = _find_discrete_zdw(
        kfun_c, w0, w_zdw_hi_search, rel_step=rel_step
    )

    w_red_guard = 2.0 * pi * c / (float(lambda_red_guard_nm) * nano)
    fit_upper_nm = _find_discrete_zdw(kfun_d, w_red_guard, w0, rel_step=rel_step)

    target_zdw_nm = float(target_dict["zdw_m"] / nano)
    zdw_target_used_nm = (
        float(zdw_target_nm) if zdw_target_nm is not None else target_zdw_nm
    )
    ref_zdws_nm = dict(target_dict["reference_zdws_nm"])
    zdw_vs_ref = (
        dict(target_dict["zdw_vs_reference"])
        if "zdw_vs_reference" in target_dict and target_dict["zdw_vs_reference"]
        else {}
    )

    fit_minus_target_nm = (
        (float(fit_lower_nm) - target_zdw_nm) if fit_lower_nm is not None else None
    )
    fit_minus_used_nm = (
        (float(fit_lower_nm) - zdw_target_used_nm) if fit_lower_nm is not None else None
    )
    fit_vs_ref_nm = {}
    for k_ref, v_ref in ref_zdws_nm.items():
        if "upper" in k_ref:
            f_val = fit_upper_nm
        else:
            f_val = fit_lower_nm
        fit_vs_ref_nm[k_ref] = (
            (float(f_val) - float(v_ref)) if f_val is not None else None
        )

    target_vs_ref_nm = {
        k_ref: float(info["diff_nm"]) for k_ref, info in zdw_vs_ref.items()
    }
    target_differs = any(bool(info["differs"]) for info in zdw_vs_ref.values())

    zdw_out = {
        "fit_lower_nm": float(fit_lower_nm) if fit_lower_nm is not None else None,
        "fit_lower_m": float(fit_lower_nm * nano) if fit_lower_nm is not None else None,
        "fit_lower_continuous_nm": float(fit_lower_cont_nm)
        if fit_lower_cont_nm is not None
        else None,
        "fit_upper_nm": float(fit_upper_nm) if fit_upper_nm is not None else None,
        "fit_upper_m": float(fit_upper_nm * nano) if fit_upper_nm is not None else None,
        "target_zdw_nm": target_zdw_nm,
        "target_zdw_m": float(target_dict["zdw_m"]),
        "target_upper_nm": (
            target_dict["zdw_upper_nm"] if "zdw_upper_nm" in target_dict else None
        ),
        "zdw_target_used_nm": zdw_target_used_nm,
        "reference_zdws_nm": ref_zdws_nm,
        "target_differs_from_reference": bool(target_differs),
        "target_vs_reference": zdw_vs_ref,
        "differences_nm": {
            "fit_minus_target_nm": fit_minus_target_nm,
            "abs_fit_minus_target_nm": abs(fit_minus_target_nm)
            if fit_minus_target_nm is not None
            else None,
            "fit_minus_target_used_nm": fit_minus_used_nm,
            "abs_fit_minus_target_used_nm": abs(fit_minus_used_nm)
            if fit_minus_used_nm is not None
            else None,
            "target_minus_reference_nm": target_vs_ref_nm,
            "fit_minus_reference_nm": fit_vs_ref_nm,
        },
    }

    # Band metrics
    w_band = np.linspace(
        2.0 * pi * c / (float(band_hi_nm) * nano),
        2.0 * pi * c / (float(band_lo_nm) * nano),
        int(n_band),
    )
    b1_fit_band, b2_fit_band = _vectorized_taylor_b1_b2(
        kfun_d, w_band, rel_step=rel_step
    )
    _, b2_cont_band = _vectorized_taylor_b1_b2(kfun_c, w_band, rel_step=rel_step)
    b2_t_band = np.asarray(target_dict["beta2"](w_band), dtype=float)
    floor = float(floor_frac) * abs(b2_t_w0)

    rel_b2_band_floor = np.abs(b2_fit_band - b2_t_band) / (np.abs(b2_t_band) + floor)
    above_floor = np.abs(b2_t_band) >= floor
    rel_b2_band_unreg = (
        np.abs(b2_fit_band[above_floor] - b2_t_band[above_floor])
        / np.abs(b2_t_band[above_floor])
        if np.any(above_floor)
        else rel_b2_band_floor
    )
    abs_err_band_fs2_mm = np.abs(b2_fit_band - b2_t_band) / (femto**2 / milli)

    # Target relative beta1 = integral of target beta2 from w0 to w
    b2_callable = target_dict["beta2"]
    if hasattr(b2_callable, "antiderivative"):
        b1_anti = b2_callable.antiderivative(1)
        rel_b1_t_band = np.asarray(b1_anti(w_band) - b1_anti(w0), dtype=float)
    else:
        rel_b1_t_band = np.asarray(
            [quad(lambda u: float(b2_callable(u)), w0, float(wb))[0] for wb in w_band],
            dtype=float,
        )
    rel_b1_fit_band = b1_fit_band - tc_d["beta1"]
    rgd_err_fs_mm = np.abs(rel_b1_fit_band - rel_b1_t_band) / (femto / milli)

    band_out = {
        "band_lo_nm": float(band_lo_nm),
        "band_hi_nm": float(band_hi_nm),
        "n_band": int(n_band),
        "floor_s2_per_m": float(floor),
        "max_rel_beta2_error": float(np.max(rel_b2_band_floor)),
        "rms_rel_beta2_error": float(np.sqrt(np.mean(rel_b2_band_floor**2))),
        "max_rel_beta2_error_above_floor": float(np.max(rel_b2_band_unreg)),
        "rms_rel_beta2_error_above_floor": float(
            np.sqrt(np.mean(rel_b2_band_unreg**2))
        ),
        "max_abs_error_fs2_per_mm": float(np.max(abs_err_band_fs2_mm)),
        "max_rel_group_delay_error_fs_per_mm": float(np.max(rgd_err_fs_mm)),
    }

    # Divergence scan 400-2600 nm
    _, b2_scan_d = _vectorized_taylor_b1_b2(kfun_d, w_guard, rel_step=rel_step)
    _, b2_scan_c = _vectorized_taylor_b1_b2(kfun_c, w_guard, rel_step=rel_step)
    lam_min_t_nm, lam_max_t_nm = target_dict["wavelength_range_nm"]
    in_target_range = (lam_scan_nm >= float(lam_min_t_nm)) & (
        lam_scan_nm <= float(lam_max_t_nm)
    )
    b2_scan_t = np.where(
        in_target_range, np.asarray(target_dict["beta2"](w_guard), dtype=float), np.nan
    )

    valid_rel = in_target_range & (np.abs(b2_scan_t) >= floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_err_scan = np.where(
            valid_rel, (b2_scan_d - b2_scan_t) / np.abs(b2_scan_t), np.nan
        )
        rel_err_scan_floor = np.where(
            in_target_range,
            (b2_scan_d - b2_scan_t) / (np.abs(b2_scan_t) + floor),
            np.nan,
        )

    short_indices = np.where((lam_scan_nm <= pump_lam_nm) & valid_rel)[0][::-1]
    long_indices = np.where((lam_scan_nm >= pump_lam_nm) & valid_rel)[0]
    threshold_bounds = {}
    for thresh in div_thresholds:
        pct_key = f"{int(round(thresh / centi))}pct"
        short_lam = next(
            (
                float(lam_scan_nm[i])
                for i in short_indices
                if abs(rel_err_scan[i]) > thresh
            ),
            None,
        )
        long_lam = next(
            (
                float(lam_scan_nm[i])
                for i in long_indices
                if abs(rel_err_scan[i]) > thresh
            ),
            None,
        )
        threshold_bounds[pct_key] = {
            "threshold": float(thresh),
            "shortest_wavelength_nm": short_lam,
            "longest_wavelength_nm": long_lam,
        }

    key_t0 = f"{int(round(DEFAULT_DIV_THRESHOLDS[0] / centi))}pct"
    key_t1 = f"{int(round(DEFAULT_DIV_THRESHOLDS[1] / centi))}pct"
    divergence_out = {
        "lambda_nm": lam_scan_nm.tolist(),
        "fit_beta2_discrete": b2_scan_d.tolist(),
        "fit_beta2_continuous": b2_scan_c.tolist(),
        "target_beta2": b2_scan_t.tolist(),
        "rel_error": rel_err_scan.tolist(),
        "rel_error_floor_reg": rel_err_scan_floor.tolist(),
        "thresholds_nm": threshold_bounds,
        "shortest_5pct_nm": (
            threshold_bounds[key_t0]["shortest_wavelength_nm"]
            if key_t0 in threshold_bounds
            else None
        ),
        "longest_5pct_nm": (
            threshold_bounds[key_t0]["longest_wavelength_nm"]
            if key_t0 in threshold_bounds
            else None
        ),
        "shortest_10pct_nm": (
            threshold_bounds[key_t1]["shortest_wavelength_nm"]
            if key_t1 in threshold_bounds
            else None
        ),
        "longest_10pct_nm": (
            threshold_bounds[key_t1]["longest_wavelength_nm"]
            if key_t1 in threshold_bounds
            else None
        ),
    }

    # Discrete vs continuous of the SAME host
    rel_diff_pump_dc = float(abs(tc_d["beta2"] - tc_c["beta2"]) / abs(tc_c["beta2"]))
    rel_diff_band_dc_floor = np.abs(b2_fit_band - b2_cont_band) / (
        np.abs(b2_cont_band) + floor
    )
    above_floor_c = np.abs(b2_cont_band) >= floor
    rel_diff_band_dc_unreg = (
        np.abs(b2_fit_band[above_floor_c] - b2_cont_band[above_floor_c])
        / np.abs(b2_cont_band[above_floor_c])
        if np.any(above_floor_c)
        else rel_diff_band_dc_floor
    )
    discrete_vs_continuous_out = {
        "pump_rel_diff": rel_diff_pump_dc,
        "rel_diff_pump": rel_diff_pump_dc,
        "pump_abs_diff_s2_per_m": float(abs(tc_d["beta2"] - tc_c["beta2"])),
        "pump_abs_diff_fs2_per_mm": float(
            abs(tc_d["beta2"] - tc_c["beta2"]) / (femto**2 / milli)
        ),
        "band_max_rel_diff": float(np.max(rel_diff_band_dc_floor)),
        "max_rel_diff_band": float(np.max(rel_diff_band_dc_floor)),
        "band_max_rel_diff_above_floor": float(np.max(rel_diff_band_dc_unreg)),
    }

    # Dispersive-wave linear phase matching D(Omega) = beta(w0 + Omega) - beta0 - beta1 * Omega = 0
    omega_pm_max = 2.0 * pi * c / (float(lambda_blue_guard_nm) * nano) - w0
    om_search = np.linspace(
        omega_pm_max / float(DEFAULT_N_ROOT_GRID),
        omega_pm_max,
        int(DEFAULT_N_ROOT_GRID),
    )

    d_fit_vals = kfun_d(w0 + om_search) - tc_d["beta0"] - tc_d["beta1"] * om_search
    om_pm_fit = None
    for i in range(len(om_search) - 1):
        v0, v1 = d_fit_vals[i], d_fit_vals[i + 1]
        if np.isfinite(v0) and np.isfinite(v1) and v0 * v1 <= 0.0:
            om_pm_fit = float(
                brentq(
                    lambda om: (
                        float(kfun_d(w0 + om)) - tc_d["beta0"] - tc_d["beta1"] * om
                    ),
                    float(om_search[i]),
                    float(om_search[i + 1]),
                )
            )
            break

    if hasattr(b2_callable, "antiderivative"):
        b2_anti2 = b2_callable.antiderivative(2)
        b2_anti1 = b2_callable.antiderivative(1)

        def d_target_fun(om: float) -> float:
            return float(b2_anti2(w0 + om) - b2_anti2(w0) - b2_anti1(w0) * om)
    else:

        def d_target_fun(om: float) -> float:
            return float(
                quad(lambda s: (om - s) * float(b2_callable(w0 + s)), 0.0, om)[0]
            )

    d_t_vals = np.asarray([d_target_fun(float(om)) for om in om_search], dtype=float)
    om_pm_target = None
    for i in range(len(om_search) - 1):
        v0, v1 = d_t_vals[i], d_t_vals[i + 1]
        if np.isfinite(v0) and np.isfinite(v1) and v0 * v1 <= 0.0:
            om_pm_target = float(
                brentq(d_target_fun, float(om_search[i]), float(om_search[i + 1]))
            )
            break

    lam_pm_fit_nm = (
        float((2.0 * pi * c / (w0 + om_pm_fit)) / nano)
        if om_pm_fit is not None
        else None
    )
    lam_pm_target_nm = (
        float((2.0 * pi * c / (w0 + om_pm_target)) / nano)
        if om_pm_target is not None
        else None
    )
    om_pm_fit_rad_fs = float(om_pm_fit * femto) if om_pm_fit is not None else None
    om_pm_target_rad_fs = (
        float(om_pm_target * femto) if om_pm_target is not None else None
    )

    dw_pm_out = {
        "fit_omega_pm_rad_s": om_pm_fit,
        "fit_omega_pm_rad_fs": om_pm_fit_rad_fs,
        "fit_wavelength_pm_nm": lam_pm_fit_nm,
        "target_omega_pm_rad_s": om_pm_target,
        "target_omega_pm_rad_fs": om_pm_target_rad_fs,
        "target_wavelength_pm_nm": lam_pm_target_nm,
        "diff_omega_pm_rad_fs": (
            float(om_pm_fit_rad_fs - om_pm_target_rad_fs)
            if (om_pm_fit_rad_fs is not None and om_pm_target_rad_fs is not None)
            else None
        ),
        "diff_wavelength_pm_nm": (
            float(lam_pm_fit_nm - lam_pm_target_nm)
            if (lam_pm_fit_nm is not None and lam_pm_target_nm is not None)
            else None
        ),
    }

    result = {
        "grid": grid_out,
        "host": host_clean,
        "poles_human": poles_human,
        "stable": stable,
        "propagating": propagating,
        "pump": pump_out,
        "zdw": zdw_out,
        "band": band_out,
        "divergence": divergence_out,
        "discrete_vs_continuous": discrete_vs_continuous_out,
        "dw_phase_matching": dw_pm_out,
    }
    result["check"] = check_fit(
        result,
        tol_beta2=tol_beta2,
        tol_beta3=tol_beta3,
        tol_zdw_nm=tol_zdw_nm,
    )
    return result


def check_fit(
    result: dict,
    tol_beta2: float = DEFAULT_TOL_BETA2,
    tol_beta3: float = DEFAULT_TOL_BETA3,
    tol_zdw_nm: float = DEFAULT_TOL_ZDW_NM,
) -> dict:
    """
    Validate a fitted or evaluated host dictionary against accuracy, stability, and propagation gates.

    Parameters
    ----------
    result : dict
        Result dictionary from :func:`fit_host` or :func:`evaluate_host`.
    tol_beta2 : float, optional
        Maximum allowed relative error on ``beta2(omega0)`` [-]. Default ``0.02``.
    tol_beta3 : float, optional
        Maximum allowed relative error on ``beta3(omega0)`` [-]. Default ``0.05``.
    tol_zdw_nm : float, optional
        Maximum allowed absolute error on the lower ZDW [nm]. Default ``5.0``.

    Returns
    -------
    dict
        ``{"passed": bool, "reasons": list[str]}``.
    """
    reasons: list[str] = []
    if "stable" in result and not bool(result["stable"]):
        reasons.append(
            "Host material is not stable on the FIT grid (KerrMaterial.is_stable is False)."
        )
    if "propagating" in result and not bool(result["propagating"]):
        reasons.append(
            "Host material has non-propagating (NaN) k_discrete within guard wavelengths."
        )

    pump = result["pump"]
    rel_b2 = float(pump["rel_err_beta2"])
    if not np.isfinite(rel_b2) or rel_b2 > float(tol_beta2):
        reasons.append(
            f"beta2 relative error {rel_b2:.6g} exceeds tol_beta2={float(tol_beta2):.6g}"
        )

    rel_b3 = float(pump["rel_err_beta3"])
    if not np.isfinite(rel_b3) or rel_b3 > float(tol_beta3):
        reasons.append(
            f"beta3 relative error {rel_b3:.6g} exceeds tol_beta3={float(tol_beta3):.6g}"
        )

    zdw = result["zdw"]
    fit_zdw_nm = zdw["fit_lower_nm"]
    target_zdw_nm = (
        zdw["zdw_target_used_nm"]
        if "zdw_target_used_nm" in zdw
        else zdw["target_zdw_nm"]
    )
    if fit_zdw_nm is None or not np.isfinite(float(fit_zdw_nm)):
        reasons.append("ZDW (zdw) root not found in search interval.")
    else:
        zdw_err_nm = abs(float(fit_zdw_nm) - float(target_zdw_nm))
        if zdw_err_nm > float(tol_zdw_nm):
            reasons.append(
                f"ZDW (zdw) error {zdw_err_nm:.6g} nm exceeds tol_zdw_nm={float(tol_zdw_nm):.6g} nm"
            )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def _git_commit_hash() -> str:
    """Return the current git commit SHA of the repository."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=STUDY_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip()


def fit_host(
    target_name: str = "melchert_fig1",
    *,
    fit_mode: str = "discrete",
    dz_nm: float = DEFAULT_DZ_NM,
    dx_transverse_nm: float = DEFAULT_DX_TRANSVERSE_NM,
    courant: float = DEFAULT_COURANT,
    n_ir: int = DEFAULT_N_IR,
    n_uv: int = DEFAULT_N_UV,
    eps_inf_max: float = DEFAULT_EPS_INF_MAX,
    f_ir_min_thz: float = DEFAULT_F_IR_MIN_THZ,
    lambda_red_guard_nm: float = DEFAULT_LAMBDA_RED_GUARD_NM,
    lambda_blue_guard_nm: float = DEFAULT_LAMBDA_BLUE_GUARD_NM,
    f_uv_max_thz: float = DEFAULT_F_UV_MAX_THZ,
    de_max: float = DEFAULT_DE_MAX,
    zdw_target_nm: float | None = None,
    n_band: int = DEFAULT_N_BAND,
    band_hi_nm: float = DEFAULT_BAND_HI_NM,
    band_lo_nm: float = DEFAULT_BAND_LO_NM,
    floor_frac: float = DEFAULT_FLOOR_FRAC,
    w_constraint: float = DEFAULT_W_CONSTRAINT,
    ir_starts_thz: tuple[float, ...] | list[float] = DEFAULT_IR_STARTS_THZ,
    uv_starts_thz: tuple[float, ...] | list[float] = DEFAULT_UV_STARTS_THZ,
    eps_inf_starts: tuple[float, ...] | list[float] = DEFAULT_EPS_INF_STARTS,
    ir_de_starts: tuple[float, ...] | list[float] = DEFAULT_IR_DE_STARTS,
    uv_de_starts: tuple[float, ...] | list[float] = DEFAULT_UV_DE_STARTS,
    workers: int | None = None,
    scan_step_nm: float = DEFAULT_SCAN_STEP_NM,
    tol_beta2: float = DEFAULT_TOL_BETA2,
    tol_beta3: float = DEFAULT_TOL_BETA3,
    tol_zdw_nm: float = DEFAULT_TOL_ZDW_NM,
    rel_step: float = DEFAULT_REL_STEP,
    sources_path: Path = SOURCES_PATH,
    targets_dir: Path = TARGETS_DIR,
) -> dict:
    """
    Run multi-start bounded TRF least-squares fitting of the lossless Lorentz effective host.

    Parameters
    ----------
    target_name : {'melchert_fig1', 'modesolver_richardson'}, optional
        Dispersion target identifier.
    fit_mode : {'discrete', 'continuous'}, optional
        Dispersion relation used inside the least-squares objective; the resulting host is
        always evaluated on the FIT grid with ``k_discrete``.
    dz_nm, dx_transverse_nm, courant : float, optional
        Grid cell sizes [nm] and Courant factor [-].
    n_ir, n_uv : int, optional
        Number of lossless IR and UV Lorentz poles.
    eps_inf_max, f_ir_min_thz, lambda_red_guard_nm, lambda_blue_guard_nm, f_uv_max_thz, de_max : float, optional
        Box bounds for ``eps_inf`` [-], pole frequencies [THz] / guard wavelengths [nm], and ``delta_eps`` [-].
    zdw_target_nm : float, optional
        Explicit ZDW target override [nm]; defaults to the target spline's own lower ZDW.
    n_band : int, optional
        Number of uniform angular frequency points in the fit band.
    band_hi_nm, band_lo_nm : float, optional
        Fit band wavelength limits [nm].
    floor_frac : float, optional
        Relative floor fraction of ``|beta2_target(omega0)|``.
    w_constraint : float, optional
        Weight ``w_c`` on pump ``beta2``, pump ``beta3``, and ZDW residuals.
    ir_starts_thz, uv_starts_thz, eps_inf_starts, ir_de_starts, uv_de_starts : sequence of float, optional
        Multi-start initial guess grids.
    workers : int, optional
        Number of worker processes for ``ProcessPoolExecutor`` (defaults to ``os.cpu_count()``).
    scan_step_nm : float, optional
        Wavelength step [nm] for the divergence scan.
    tol_beta2, tol_beta3, tol_zdw_nm : float, optional
        Validation tolerances for :func:`check_fit`.
    rel_step : float, optional
        Relative finite-difference step for ``host_model.taylor_coefficients``.
    sources_path, targets_dir : Path, optional
        Paths to material sources and targets directory.

    Returns
    -------
    dict
        Complete fit result dictionary ready for JSON serialization.
    """
    if fit_mode not in ("discrete", "continuous"):
        raise ValueError(
            f"fit_mode must be 'discrete' or 'continuous', got {fit_mode!r}."
        )

    mat_sources = load_material_sources(sources_path)
    target = load_target(
        target_name, sources_path=sources_path, targets_dir=targets_dir
    )
    grid = make_grid(dz_nm=dz_nm, dx_transverse_nm=dx_transverse_nm, courant=courant)

    w0 = 2.0 * pi * c / (float(mat_sources["pump_case_A"]["wavelength_nm"]) * nano)
    w_zdw_target = (
        2.0 * pi * c / (float(zdw_target_nm) * nano)
        if zdw_target_nm is not None
        else 2.0 * pi * c / float(target["zdw_m"])
    )
    w_band = np.linspace(
        2.0 * pi * c / (float(band_hi_nm) * nano),
        2.0 * pi * c / (float(band_lo_nm) * nano),
        int(n_band),
    )

    b2_t_w0 = float(target["beta2"](w0))
    b3_t_w0 = float(target["beta3"](w0))
    b2_t_band = np.asarray(target["beta2"](w_band), dtype=float)
    floor = float(floor_frac) * abs(b2_t_w0)

    w_eval = np.concatenate([[w0, w_zdw_target], w_band])
    h_eval = float(rel_step) * w_eval
    w_stencil = (
        w_eval[None, :] + np.arange(-3, 3 + 1, dtype=float)[:, None] * h_eval[None, :]
    )

    lam_guard_nm = np.arange(
        float(lambda_blue_guard_nm),
        float(lambda_red_guard_nm) + 0.5 * float(scan_step_nm),
        float(scan_step_nm),
        dtype=float,
    )
    w_guard = 2.0 * pi * c / (lam_guard_nm * nano)

    f_ir_max_thz = (
        DEFAULT_RED_GUARD_FACTOR * (c / (float(lambda_red_guard_nm) * nano)) / tera
    )
    f_uv_min_thz = (
        DEFAULT_BLUE_GUARD_FACTOR * (c / (float(lambda_blue_guard_nm) * nano)) / tera
    )

    lb_list = [DEFAULT_EPS_INF_MIN]
    ub_list = [float(eps_inf_max)]
    for _ in range(int(n_ir)):
        lb_list.extend([0.0, float(f_ir_min_thz)])
        ub_list.extend([float(de_max), float(f_ir_max_thz)])
    for _ in range(int(n_uv)):
        lb_list.extend([0.0, float(f_uv_min_thz)])
        ub_list.extend([float(de_max), float(f_uv_max_thz)])
    lb = np.asarray(lb_list, dtype=float)
    ub = np.asarray(ub_list, dtype=float)

    ir_f_list = [float(v) for v in ir_starts_thz]
    uv_f_list = [float(v) for v in uv_starts_thz]
    eps_list = [float(v) for v in eps_inf_starts]
    ir_de_list = [float(v) for v in ir_de_starts]
    uv_de_list = [float(v) for v in uv_de_starts]

    ir_f_combos = (
        list(itertools.combinations(ir_f_list, int(n_ir)))
        if len(ir_f_list) >= int(n_ir)
        else list(itertools.product(ir_f_list, repeat=int(n_ir)))
    )
    uv_f_combos = (
        list(itertools.combinations(uv_f_list, int(n_uv)))
        if len(uv_f_list) >= int(n_uv)
        else list(itertools.product(uv_f_list, repeat=int(n_uv)))
    )
    ir_de_combos = list(itertools.product(ir_de_list, repeat=int(n_ir)))
    uv_de_combos = list(itertools.product(uv_de_list, repeat=int(n_uv)))

    tasks = []
    for eps0 in eps_list:
        for ir_des in ir_de_combos:
            for ir_fs in ir_f_combos:
                for uv_des in uv_de_combos:
                    for uv_fs in uv_f_combos:
                        x0 = [eps0]
                        for de_v, f_v in zip(ir_des, ir_fs):
                            x0.extend([de_v, f_v])
                        for de_v, f_v in zip(uv_des, uv_fs):
                            x0.extend([de_v, f_v])
                        tasks.append(
                            {
                                "x0": x0,
                                "lb": lb,
                                "ub": ub,
                                "n_ir": int(n_ir),
                                "n_uv": int(n_uv),
                                "fit_mode": fit_mode,
                                "dz_m": grid["dz_m"],
                                "dt_s": grid["dt_s"],
                                "courant_3d": grid["courant_3d"],
                                "w_stencil": w_stencil,
                                "h_eval": h_eval,
                                "b2_t_w0": b2_t_w0,
                                "b3_t_w0": b3_t_w0,
                                "b2_t_band": b2_t_band,
                                "floor": floor,
                                "w_c": float(w_constraint),
                                "w_guard": w_guard,
                                "penalty": DEFAULT_PENALTY,
                            }
                        )

    n_workers = int(workers) if workers is not None else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(tasks)))
    if n_workers == 1:
        outcomes = [_run_single_start(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outcomes = list(pool.map(_run_single_start, tasks))

    rejected_unstable = 0
    rejected_nonpropagating = 0
    rejected_either = 0
    best_outcome = None
    for out in outcomes:
        if not out["stable"]:
            rejected_unstable += 1
        if not out["propagating"]:
            rejected_nonpropagating += 1
        if not (out["stable"] and out["propagating"]):
            rejected_either += 1
            continue
        if best_outcome is None or out["cost"] < best_outcome["cost"]:
            best_outcome = out

    if best_outcome is None:
        raise RuntimeError(
            "All multi-start optimization candidates were rejected for stability or propagation."
        )

    eval_res = evaluate_host(
        best_outcome["host"],
        target,
        grid,
        zdw_target_nm=zdw_target_nm,
        n_band=n_band,
        band_hi_nm=band_hi_nm,
        band_lo_nm=band_lo_nm,
        floor_frac=floor_frac,
        lambda_blue_guard_nm=lambda_blue_guard_nm,
        lambda_red_guard_nm=lambda_red_guard_nm,
        scan_step_nm=scan_step_nm,
        rel_step=rel_step,
        tol_beta2=tol_beta2,
        tol_beta3=tol_beta3,
        tol_zdw_nm=tol_zdw_nm,
        sources_path=sources_path,
        targets_dir=targets_dir,
    )

    inputs_dict = {
        "target": target_name,
        "fit_mode": fit_mode,
        "dz_nm": float(dz_nm),
        "dx_transverse_nm": float(dx_transverse_nm),
        "courant": float(courant),
        "n_ir": int(n_ir),
        "n_uv": int(n_uv),
        "eps_inf_max": float(eps_inf_max),
        "f_ir_min_thz": float(f_ir_min_thz),
        "lambda_red_guard_nm": float(lambda_red_guard_nm),
        "lambda_blue_guard_nm": float(lambda_blue_guard_nm),
        "f_uv_max_thz": float(f_uv_max_thz),
        "de_max": float(de_max),
        "zdw_target_nm": float(zdw_target_nm) if zdw_target_nm is not None else None,
        "zdw_target_used_nm": float(eval_res["zdw"]["zdw_target_used_nm"]),
        "n_band": int(n_band),
        "band_hi_nm": float(band_hi_nm),
        "band_lo_nm": float(band_lo_nm),
        "floor_frac": float(floor_frac),
        "w_constraint": float(w_constraint),
        "ir_starts_thz": ir_f_list,
        "uv_starts_thz": uv_f_list,
        "eps_inf_starts": eps_list,
        "ir_de_starts": ir_de_list,
        "uv_de_starts": uv_de_list,
        "workers": n_workers,
        "scan_step_nm": float(scan_step_nm),
        "tol_beta2": float(tol_beta2),
        "tol_beta3": float(tol_beta3),
        "tol_zdw_nm": float(tol_zdw_nm),
        "rel_step": float(rel_step),
        "file_paths": {
            "material_sources": str(Path(sources_path).resolve()),
            "target": str(Path(target["file_path"]).resolve()),
            "host_model": str(Path(host_model.__file__).resolve()),
        },
        "git_commit": _git_commit_hash(),
    }

    return {
        "inputs": inputs_dict,
        **eval_res,
        "rejected_starts": {
            "unstable": rejected_unstable,
            "non_propagating": rejected_nonpropagating,
            "total_rejected": rejected_either,
            "accepted": len(tasks) - rejected_either,
        },
        "cost": float(best_outcome["cost"]),
        "n_starts": len(tasks),
    }


def _parse_float_list(values: list[str] | str | tuple[float, ...]) -> list[float]:
    """Parse comma- or whitespace-separated float CLI arguments."""
    if isinstance(values, str):
        tokens = values.split(",")
    else:
        tokens = []
        for item in values:
            tokens.extend(str(item).split(","))
    return [float(tok.strip()) for tok in tokens if tok.strip()]


def format_dz_tag(dz_nm: float) -> str:
    """Format ``dz_nm`` for output filenames, replacing ``.`` with ``p``."""
    return f"{float(dz_nm):g}".replace(".", "p")


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``fit_host.py``."""
    parser = argparse.ArgumentParser(
        description="Fit a lossless few-pole Lorentz 1D effective host to diamond waveguide dispersion."
    )
    parser.add_argument(
        "--target",
        type=str,
        default="melchert_fig1",
        choices=("melchert_fig1", "modesolver_richardson", "all"),
        help="Dispersion target name (default: melchert_fig1).",
    )
    parser.add_argument(
        "--fit-mode",
        type=str,
        default="discrete",
        choices=("discrete", "continuous"),
        help="Dispersion relation used in the fit objective (default: discrete).",
    )
    parser.add_argument(
        "--dz-nm",
        type=float,
        default=DEFAULT_DZ_NM,
        help="Grid cell size dz [nm] (default: 25).",
    )
    parser.add_argument(
        "--dx-transverse-nm",
        type=float,
        default=DEFAULT_DX_TRANSVERSE_NM,
        help="Transverse cell size [nm] (default: 1000).",
    )
    parser.add_argument(
        "--courant",
        type=float,
        default=DEFAULT_COURANT,
        help="Courant number (default: 0.9).",
    )
    parser.add_argument(
        "--n-ir",
        type=int,
        default=DEFAULT_N_IR,
        help="Number of IR poles (default: 1).",
    )
    parser.add_argument(
        "--n-uv",
        type=int,
        default=DEFAULT_N_UV,
        help="Number of UV poles (default: 1).",
    )
    parser.add_argument(
        "--eps-inf-max",
        type=float,
        default=DEFAULT_EPS_INF_MAX,
        help="Upper bound on eps_inf (default: 20).",
    )
    parser.add_argument(
        "--f-ir-min-thz",
        type=float,
        default=DEFAULT_F_IR_MIN_THZ,
        help="Lower bound on IR pole frequency [THz] (default: 0.5).",
    )
    parser.add_argument(
        "--lambda-red-guard-nm",
        type=float,
        default=DEFAULT_LAMBDA_RED_GUARD_NM,
        help="Long-wavelength guard [nm] (default: 2600).",
    )
    parser.add_argument(
        "--lambda-blue-guard-nm",
        type=float,
        default=DEFAULT_LAMBDA_BLUE_GUARD_NM,
        help="Short-wavelength guard [nm] (default: 400).",
    )
    parser.add_argument(
        "--f-uv-max-thz",
        type=float,
        default=DEFAULT_F_UV_MAX_THZ,
        help="Upper bound on UV pole frequency [THz] (default: 9000).",
    )
    parser.add_argument(
        "--de-max",
        type=float,
        default=DEFAULT_DE_MAX,
        help="Upper bound on pole oscillator strength delta_eps (default: 500).",
    )
    parser.add_argument(
        "--zdw-target-nm",
        type=float,
        default=None,
        help="Override target lower ZDW [nm] (default: target curve's own zdw_m).",
    )
    parser.add_argument(
        "--n-band",
        type=int,
        default=DEFAULT_N_BAND,
        help="Number of uniform frequency samples in fit band (default: 120).",
    )
    parser.add_argument(
        "--band-hi-nm",
        type=float,
        default=DEFAULT_BAND_HI_NM,
        help="Long-wavelength edge of fit band [nm] (default: 1300).",
    )
    parser.add_argument(
        "--band-lo-nm",
        type=float,
        default=DEFAULT_BAND_LO_NM,
        help="Short-wavelength edge of fit band [nm] (default: 700).",
    )
    parser.add_argument(
        "--floor-frac",
        type=float,
        default=DEFAULT_FLOOR_FRAC,
        help="Floor fraction of |beta2_t(w0)| in band denominator (default: 0.1).",
    )
    parser.add_argument(
        "--w-constraint",
        type=float,
        default=DEFAULT_W_CONSTRAINT,
        help="Constraint weight w_c on pump beta2, beta3, and ZDW (default: 30).",
    )
    parser.add_argument(
        "--ir-starts",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_IR_STARTS_THZ)],
        help="IR start frequencies [THz] (default: 5,20,35,50,70,100).",
    )
    parser.add_argument(
        "--uv-starts",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_UV_STARTS_THZ)],
        help="UV start frequencies [THz] (default: 800,1200,2000,3000).",
    )
    parser.add_argument(
        "--eps-inf-starts",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_EPS_INF_STARTS)],
        help="eps_inf start values (default: 1.2,2.5,5).",
    )
    parser.add_argument(
        "--ir-de-starts",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_IR_DE_STARTS)],
        help="IR delta_eps start values (default: 1,5,20).",
    )
    parser.add_argument(
        "--uv-de-starts",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_UV_DE_STARTS)],
        help="UV delta_eps start values (default: 1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Number of worker processes (default: os.cpu_count()).",
    )
    parser.add_argument(
        "--scan-step-nm",
        type=float,
        default=DEFAULT_SCAN_STEP_NM,
        help="Wavelength step [nm] for divergence scan (default: 5).",
    )
    parser.add_argument(
        "--tol-beta2",
        type=float,
        default=DEFAULT_TOL_BETA2,
        help="Relative tolerance on pump beta2 (default: 0.02).",
    )
    parser.add_argument(
        "--tol-beta3",
        type=float,
        default=DEFAULT_TOL_BETA3,
        help="Relative tolerance on pump beta3 (default: 0.05).",
    )
    parser.add_argument(
        "--tol-zdw-nm",
        type=float,
        default=DEFAULT_TOL_ZDW_NM,
        help="Absolute tolerance on lower ZDW [nm] (default: 5).",
    )
    parser.add_argument(
        "--rel-step",
        type=float,
        default=DEFAULT_REL_STEP,
        help="Relative step for 7-point Taylor derivative stencil (default: 2e-3).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(STUDY_DIR / "results"),
        help="Output directory or JSON file path (default: results/).",
    )
    return parser


def main(argv: list[str] | None = None) -> list[Path]:
    """CLI entry point for ``fit_host.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    ir_starts = _parse_float_list(args.ir_starts)
    uv_starts = _parse_float_list(args.uv_starts)
    eps_starts = _parse_float_list(args.eps_inf_starts)
    ir_de_starts = _parse_float_list(args.ir_de_starts)
    uv_de_starts = _parse_float_list(args.uv_de_starts)

    targets = (
        ["melchert_fig1", "modesolver_richardson"]
        if args.target == "all"
        else [args.target]
    )

    written_paths: list[Path] = []
    out_arg = Path(args.out)

    for t_name in targets:
        res = fit_host(
            target_name=t_name,
            fit_mode=args.fit_mode,
            dz_nm=args.dz_nm,
            dx_transverse_nm=args.dx_transverse_nm,
            courant=args.courant,
            n_ir=args.n_ir,
            n_uv=args.n_uv,
            eps_inf_max=args.eps_inf_max,
            f_ir_min_thz=args.f_ir_min_thz,
            lambda_red_guard_nm=args.lambda_red_guard_nm,
            lambda_blue_guard_nm=args.lambda_blue_guard_nm,
            f_uv_max_thz=args.f_uv_max_thz,
            de_max=args.de_max,
            zdw_target_nm=args.zdw_target_nm,
            n_band=args.n_band,
            band_hi_nm=args.band_hi_nm,
            band_lo_nm=args.band_lo_nm,
            floor_frac=args.floor_frac,
            w_constraint=args.w_constraint,
            ir_starts_thz=ir_starts,
            uv_starts_thz=uv_starts,
            eps_inf_starts=eps_starts,
            ir_de_starts=ir_de_starts,
            uv_de_starts=uv_de_starts,
            workers=args.workers,
            scan_step_nm=args.scan_step_nm,
            tol_beta2=args.tol_beta2,
            tol_beta3=args.tol_beta3,
            tol_zdw_nm=args.tol_zdw_nm,
            rel_step=args.rel_step,
        )
        dz_tag = format_dz_tag(args.dz_nm)
        fname = f"host_{t_name}_{args.fit_mode}_dz{dz_tag}nm.json"
        if out_arg.suffix == ".json" and len(targets) == 1:
            out_path = out_arg
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_arg.mkdir(parents=True, exist_ok=True)
            out_path = out_arg / fname

        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        written_paths.append(out_path)

    return written_paths


if __name__ == "__main__":
    main()
