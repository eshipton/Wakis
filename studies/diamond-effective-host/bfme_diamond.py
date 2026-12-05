# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Yee-coupled backward-locked forward Maxwell equation (BFME) and forward
Maxwell equation (FME) reference solver for the diamond effective host.

Adapts ``studies/nonlinear-periodic-soliton/mapping_check/fwd_field.py``,
``kerr_check.py``, and ``run_periodic_soliton.py`` by import to the multi-pole
diamond effective host via an explicit, documented context-manager monkeypatch
(:func:`diamond_host_patch`) that restores the original callables on exit.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator

import numpy as np
from scipy.constants import c, epsilon_0, femto, micro, milli, mu_0, nano, pi, pico
from scipy.fft import rfft
from scipy.signal import hilbert

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
_SOLITON_DIR = _REPO_ROOT / "studies" / "nonlinear-periodic-soliton"
_MAPPING_DIR = _SOLITON_DIR / "mapping_check"

for _p in (str(_STUDY_DIR), str(_MAPPING_DIR), str(_SOLITON_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fwd_field as ff  # noqa: E402
import host_model  # noqa: E402
import kerr_check as kc  # noqa: E402
import run_periodic_soliton as r  # noqa: E402
from wakis.dispersive import Lorentz  # noqa: E402
from wakis.nonlinear import KerrMaterial  # noqa: E402

DEFAULT_SOURCES_JSON = _STUDY_DIR / "sources" / "material_sources.json"
DEFAULT_HOST_JSON = _STUDY_DIR / "results" / "host_melchert_fig1_discrete_dz25nm.json"
DEFAULT_RAMAN_JSON = (
    _STUDY_DIR / "results" / "diamond_raman_host_melchert_fig1_discrete_dz25nm.json"
)
DEFAULT_OUT_DIR = _STUDY_DIR / "results"

DEFAULT_VARIANT = "melchert"
DEFAULT_VARIANTS_CSV = "melchert,phonon_line,none"
DEFAULT_BOX_T0_MULTIPLE = 100.0
DEFAULT_Z_MAX_MM = 3.0
DEFAULT_N_T = 2**14
DEFAULT_T_WINDOW_PS = 4.0
DEFAULT_DZ_SCALE = 20.0
DEFAULT_LD_STEPS_GNLSE = 2000
DEFAULT_F_CUT_F0 = 2.2
DEFAULT_N_MIN_FRAC = 0.05
DEFAULT_BL_ITERS = 2
DEFAULT_BAND_MIN_F0_FRAC = 0.5
DEFAULT_BAND_MAX_F0_FRAC = 2.0
DEFAULT_N_OMEGA_TRACE = 512
DEFAULT_N_T_TRACE = 512
DEFAULT_PATCH_REL_TOL = 1.0e-12
DEFAULT_SPEC_FLOOR_DB = -300.0


def sech(x: np.ndarray | float) -> np.ndarray:
    """
    Numerically stable hyperbolic secant ``sech(x) = 1 / cosh(x)`` [-].

    Parameters
    ----------
    x : ndarray or float
        Dimensionless argument ``x`` [-].

    Returns
    -------
    ndarray
        ``sech(x)`` [-].
    """
    abs_x = np.abs(np.asarray(x, dtype=float))
    exp_neg = np.exp(-abs_x)
    return 2.0 * exp_neg / (1.0 + exp_neg * exp_neg)


def _load_json_or_dict(
    obj: str | Path | dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """
    Load a JSON file or copy a dict, returning ``(data_dict, source_label)``.

    Parameters
    ----------
    obj : str, Path, or dict
        File path or already-parsed dictionary.

    Returns
    -------
    data : dict
        Parsed dictionary.
    source_label : str
        Resolved path string or ``'<dict>'``.
    """
    if isinstance(obj, dict):
        return dict(obj), "<dict>"
    path = Path(obj)
    if not path.exists():
        cand = _STUDY_DIR / path
        if cand.exists():
            path = cand
    return json.loads(path.read_text(encoding="utf-8")), str(path)


def _extract_variant_table(
    raman_payload: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """
    Build a normalized lookup table of ``(f_R, tau_1_s, tau_2_s, chi3_m2_v2)`` per variant.

    Parameters
    ----------
    raman_payload : dict
        Loaded ``diamond_raman_*.json`` dictionary.

    Returns
    -------
    dict of str to dict
        Mapping for ``'melchert'``, ``'phonon_line'``, and ``'none'``.
    """
    variants_block = raman_payload.get("variants", raman_payload)
    kerr_block = raman_payload["kerr"]
    table: dict[str, dict[str, float]] = {}

    for v_name in ("melchert", "phonon_line"):
        if v_name in variants_block:
            vb = variants_block[v_name]
            table[v_name] = {
                "f_R": float(vb["envelope_mapping"]["f_maxwell"]),
                "tau_1_s": float(vb["tau_1_s"]),
                "tau_2_s": float(vb["tau_2_s"]),
                "chi3_m2_v2": float(vb["chi3_m2_per_V2"]),
            }

    if "none" in variants_block and isinstance(variants_block["none"], dict):
        vb_none = variants_block["none"]
        ref_mel = table["melchert"]
        table["none"] = {
            "f_R": 0.0,
            "tau_1_s": (
                float(vb_none["tau_1_s"])
                if "tau_1_s" in vb_none
                else float(ref_mel["tau_1_s"])
            ),
            "tau_2_s": (
                float(vb_none["tau_2_s"])
                if "tau_2_s" in vb_none
                else float(ref_mel["tau_2_s"])
            ),
            "chi3_m2_v2": float(
                vb_none["chi3_m2_per_V2"]
                if "chi3_m2_per_V2" in vb_none
                else kerr_block["chi3_kerr_only_m2_per_V2"]
            ),
        }
    else:
        ref_mel = table["melchert"]
        table["none"] = {
            "f_R": 0.0,
            "tau_1_s": float(ref_mel["tau_1_s"]),
            "tau_2_s": float(ref_mel["tau_2_s"]),
            "chi3_m2_v2": float(kerr_block["chi3_kerr_only_m2_per_V2"]),
        }
    return table


def build_params(
    host_json: str | Path | dict[str, Any] = DEFAULT_HOST_JSON,
    raman_json: str | Path | dict[str, Any] = DEFAULT_RAMAN_JSON,
    variant: str = DEFAULT_VARIANT,
    box_t0_multiple: float = DEFAULT_BOX_T0_MULTIPLE,
    z_max_mm: float = DEFAULT_Z_MAX_MM,
    n_t: int = DEFAULT_N_T,
    t_window_ps: float = DEFAULT_T_WINDOW_PS,
    *,
    sources_json: str | Path | dict[str, Any] | None = None,
    dz_scale: float = DEFAULT_DZ_SCALE,
    ld_steps_gnlse: int = DEFAULT_LD_STEPS_GNLSE,
    f_cut_f0: float = DEFAULT_F_CUT_F0,
    n_min_frac: float = DEFAULT_N_MIN_FRAC,
    bl_iters: int = DEFAULT_BL_ITERS,
    band_min_f0_frac: float = DEFAULT_BAND_MIN_F0_FRAC,
    band_max_f0_frac: float = DEFAULT_BAND_MAX_F0_FRAC,
    n_omega_trace: int = DEFAULT_N_OMEGA_TRACE,
    n_t_trace: int = DEFAULT_N_T_TRACE,
    n_passes: int | None = None,
) -> dict[str, Any]:
    """
    Build the parameter dictionary required by ``fwd_field`` and ``kerr_check``.

    Reads grid ``dz, dt`` and discrete pump dispersion ``(w0, k0_discrete, beta1, ...)``
    from ``host_json``; ``eps_inf`` and multi-pole Lorentz parameters from ``host_json``;
    ``chi3``, ``f_R`` (``envelope_mapping.f_maxwell``, or ``0`` for ``variant='none'``),
    ``tau_1``, and ``tau_2`` from ``raman_json``; ``E0`` and ``I0`` from the ``kerr``
    block of ``raman_json``; and ``T0`` (Case A ``t0_fs``) from ``material_sources.json``.
    Computes the periodic box length ``L = round(m * vg * T0 / dz) * dz`` with
    ``vg = 1 / beta1`` and ``n_passes = ceil(z_max / L)``, storing the derivation of
    every key in ``params['provenance']``.

    Parameters
    ----------
    host_json : str, Path, or dict, optional
        Path to host JSON from ``fit_host.py`` or loaded dictionary.
    raman_json : str, Path, or dict, optional
        Path to Raman JSON from ``diamond_raman.py`` or loaded dictionary.
    variant : {'melchert', 'phonon_line', 'none'}, optional
        Raman variant name. Default ``'melchert'``.
    box_t0_multiple : float, optional
        Periodic box transit multiple ``m`` in ``L = round(m * vg * T0 / dz) * dz`` [-].
        Default ``100.0``.
    z_max_mm : float, optional
        Target propagation distance ``z_max`` [mm]. Default ``3.0``.
    n_t : int, optional
        Number of temporal FFT grid points ``N_T`` [-]. Default ``16384``.
    t_window_ps : float, optional
        Periodic temporal window ``T_w`` [ps]. Default ``4.0``.
    sources_json : str, Path, or dict, optional
        Path to ``sources/material_sources.json`` or loaded dict.
    dz_scale : float, optional
        Spatial step scale factor forwarded to :func:`fwd_field.fwd_setup` [-].
        Default ``20.0``.
    ld_steps_gnlse : int, optional
        Reference steps per dispersion length ``L_D`` [-]. Default ``2000``.
    f_cut_f0 : float, optional
        Upper frequency cutoff in units of ``f_0`` [-]. Default ``2.2``.
    n_min_frac : float, optional
        Minimum refractive index threshold in units of ``n_0`` [-]. Default ``0.05``.
    bl_iters : int, optional
        Fixed-point iterations for the locked backward field [-]. Default ``2``.
    band_min_f0_frac : float, optional
        Lower spectral centroid band edge in units of ``f_0`` [-]. Default ``0.5``.
    band_max_f0_frac : float, optional
        Upper spectral centroid band edge in units of ``f_0`` [-]. Default ``2.0``.
    n_omega_trace : int, optional
        Number of decimated frequency bins stored per pass [-]. Default ``512``.
    n_t_trace : int, optional
        Number of decimated temporal bins stored per pass [-]. Default ``512``.
    n_passes : int, optional
        Explicit override for number of periodic box passes [-]. When ``None``,
        computed as ``ceil(z_max / L)``.

    Returns
    -------
    dict
        Complete parameter dictionary for ``fwd_field`` / ``kerr_check`` plus
        ``'provenance'``.
    """
    host_payload, host_src = _load_json_or_dict(host_json)
    raman_payload, raman_src = _load_json_or_dict(raman_json)
    src_obj = DEFAULT_SOURCES_JSON if sources_json is None else sources_json
    sources_payload, sources_src = _load_json_or_dict(src_obj)

    var_clean = str(variant).strip().lower()
    variants_table = _extract_variant_table(raman_payload)
    if var_clean not in variants_table:
        raise ValueError(
            f"Unknown variant={variant!r}; expected one of {sorted(variants_table)}."
        )
    v_entry = variants_table[var_clean]

    grid = host_payload["grid"]
    dz = float(grid["dz_m"])
    dt = float(grid["dt_s"])
    dxt = (
        float(grid["dx_transverse_m"])
        if grid.get("dx_transverse_m") is not None
        else dz
    )
    courant = float(grid["courant"])
    courant_1d = c * dt / dz

    pump = host_payload["pump"]
    pump_disc = pump["discrete"]
    pump_cont = pump.get("continuous", pump_disc)

    w0 = float(pump["omega_0_rad_s"])
    f0 = float(pump["f_0_hz"]) if "f_0_hz" in pump else w0 / (2.0 * pi)
    lam0 = float(pump["wavelength_m"]) if "wavelength_m" in pump else c / f0

    k0_disc = float(pump_disc["beta0"])
    beta1 = float(pump_disc["beta1"])
    beta2 = float(pump_disc["beta2"])
    beta3 = float(pump_disc["beta3"])
    n0 = float(pump_disc["n0"])
    n_g = float(pump_disc["ng"])
    vg = 1.0 / beta1

    k0_cont = float(pump_cont["beta0"])
    beta1_cont = float(pump_cont["beta1"])
    beta2_cont = float(pump_cont["beta2"])
    beta3_cont = float(pump_cont["beta3"])
    vg_cont = 1.0 / beta1_cont
    ng_cont = c * beta1_cont

    inner_host = dict(host_payload["host"])
    eps_inf = float(inner_host["eps_inf"])
    poles = [dict(p) for p in inner_host["poles"]]
    inner_host["poles"] = poles

    # Select the highest IR pole below the pump for single-pole metadata keys
    ir_poles = [p for p in poles if float(p["omega_0_rad_s"]) < w0]
    ref_pole = (
        max(ir_poles, key=lambda p: float(p["omega_0_rad_s"])) if ir_poles else poles[0]
    )
    omega_p = float(ref_pole["omega_0_rad_s"])
    f_p = omega_p / (2.0 * pi)
    delta_eps = float(ref_pole["delta_eps"])
    gamma_p = float(ref_pole["gamma_rad_s"])

    f_R = float(v_entry["f_R"])
    tau_1 = float(v_entry["tau_1_s"])
    tau_2 = float(v_entry["tau_2_s"])
    chi3 = float(v_entry["chi3_m2_v2"])

    kerr = raman_payload["kerr"]
    E0 = float(kerr["E0_V_per_m"])
    I0 = float(kerr["I0_W_per_m2"])
    n2 = float(kerr["n2_target_m2_per_W"])
    gamma_1d = float(kerr["gamma_1D_m_per_W"])
    L_D_file = float(kerr["L_D_m"])
    N_soliton = float(kerr["N_fit"])

    case_a = sources_payload["pump_case_A"]
    T0 = float(case_a["t0_fs"]) * femto
    L_D = (T0**2) / abs(beta2)
    L_NL = 1.0 / (gamma_1d * I0)

    m = float(box_t0_multiple)
    Nz = int(round(m * vg * T0 / dz))
    L_dom = float(Nz) * dz
    z_max_m = float(z_max_mm) * milli
    n_passes_calc = max(1, int(np.ceil(z_max_m / L_dom)))
    passes = int(n_passes) if n_passes is not None else n_passes_calc

    steps_per_pass = int(round((L_dom / vg) / dt))
    total_steps = passes * steps_per_pass

    N_T_int = int(n_t)
    T_w_s = float(t_window_ps) * pico
    dT_s = T_w_s / float(N_T_int)

    ld_steps = int(ld_steps_gnlse)
    steps_per_pass_gnlse = max(1, int(np.ceil(L_dom / (L_D / float(ld_steps)))))
    dz_gnlse = L_dom / float(steps_per_pass_gnlse)

    band_min_hz = float(band_min_f0_frac) * f0
    band_max_hz = float(band_max_f0_frac) * f0

    Z0 = float(np.sqrt(mu_0 / epsilon_0))
    Z_med = Z0 / n0
    k0_med = w0 * n0 / c
    k_probe = Nz // 3
    z_probe = (k_probe + 0.5) * dz

    provenance: dict[str, str] = {
        "host_json": host_src,
        "raman_json": raman_src,
        "sources_json": sources_src,
        "variant": f"CLI/argument variant={var_clean!r}",
        "dz_m": f"{host_src}: grid.dz_m",
        "dx_m": f"{host_src}: grid.dz_m (1D longitudinal spacing alias)",
        "dx_transverse_m": f"{host_src}: grid.dx_transverse_m",
        "dt_s": f"{host_src}: grid.dt_s",
        "courant": f"{host_src}: grid.courant",
        "courant_1d": "derived: c * dt_s / dz_m",
        "omega0_rad_s": f"{host_src}: pump.omega_0_rad_s",
        "f0_hz": "derived: omega0_rad_s / (2 * pi)",
        "wavelength_m": f"{host_src}: pump.wavelength_m",
        "k0_discrete_rad_m": f"{host_src}: pump.discrete.beta0",
        "beta1_s_m": f"{host_src}: pump.discrete.beta1",
        "beta2_s2_m": f"{host_src}: pump.discrete.beta2",
        "beta3_s3_m": f"{host_src}: pump.discrete.beta3",
        "n_f0": f"{host_src}: pump.discrete.n0",
        "n_g": f"{host_src}: pump.discrete.ng",
        "vg_m_s": "derived: 1 / beta1_s_m",
        "k0_cont_rad_m": f"{host_src}: pump.continuous.beta0",
        "beta1_cont_s_m": f"{host_src}: pump.continuous.beta1",
        "beta2_cont_s2_m": f"{host_src}: pump.continuous.beta2",
        "beta3_cont_s3_m": f"{host_src}: pump.continuous.beta3",
        "eps_inf": f"{host_src}: host.eps_inf",
        "poles": f"{host_src}: host.poles (all multi-pole Lorentz oscillators)",
        "omega_p_rad_s": f"{host_src}: highest IR pole omega_0_rad_s < omega0_rad_s",
        "delta_eps": f"{host_src}: highest IR pole delta_eps",
        "gamma_p_rad_s": f"{host_src}: highest IR pole gamma_rad_s",
        "chi3_m2_v2": (
            f"{raman_src}: variants.{var_clean}.chi3_m2_per_V2"
            if var_clean != "none"
            else f"{raman_src}: kerr.chi3_kerr_only_m2_per_V2 (variant='none')"
        ),
        "f_R_raman": (
            f"{raman_src}: variants.{var_clean}.envelope_mapping.f_maxwell"
            if var_clean != "none"
            else "0.0 for variant='none'"
        ),
        "tau_1_s": (
            f"{raman_src}: variants.{var_clean}.tau_1_s"
            if var_clean != "none"
            else f"{raman_src}: variants.melchert.tau_1_s (inactive for f_R=0)"
        ),
        "tau_2_s": (
            f"{raman_src}: variants.{var_clean}.tau_2_s"
            if var_clean != "none"
            else f"{raman_src}: variants.melchert.tau_2_s (inactive for f_R=0)"
        ),
        "E0_v_m": f"{raman_src}: kerr.E0_V_per_m",
        "I0_w_m2": f"{raman_src}: kerr.I0_W_per_m2",
        "n2_m2_w": f"{raman_src}: kerr.n2_target_m2_per_W",
        "gamma_w_m": f"{raman_src}: kerr.gamma_1D_m_per_W",
        "N_soliton": f"{raman_src}: kerr.N_fit",
        "T0_s": f"{sources_src}: pump_case_A.t0_fs * 1e-15",
        "L_D_m": f"derived: T0_s^2 / |beta2_s2_m| (matches {raman_src}: kerr.L_D_m={L_D_file:.6e})",
        "L_NL_m": "derived: 1 / (gamma_w_m * I0_w_m2)",
        "box_t0_multiple": f"CLI/argument box_t0_multiple={m}",
        "Nz": "derived: round(box_t0_multiple * vg_m_s * T0_s / dz_m)",
        "L_dom_m": "derived: Nz * dz_m = round(box_t0_multiple * vg_m_s * T0_s / dz_m) * dz_m",
        "z_max_m": f"derived: z_max_mm ({z_max_mm}) * 1e-3",
        "n_passes": (
            "derived: ceil(z_max_m / L_dom_m)"
            if n_passes is None
            else f"explicit override n_passes={passes}"
        ),
        "steps_per_pass": "derived: round((L_dom_m / vg_m_s) / dt_s)",
        "total_steps": "derived: n_passes * steps_per_pass",
        "N_T": f"CLI/argument n_t={N_T_int}",
        "T_w_s": f"derived: t_window_ps ({t_window_ps}) * 1e-12",
        "dT_s": "derived: T_w_s / N_T",
        "ld_steps_gnlse": f"CLI/argument ld_steps_gnlse={ld_steps}",
        "steps_per_pass_gnlse": "derived: ceil(L_dom_m / (L_D_m / ld_steps_gnlse))",
        "dz_gnlse_m": "derived: L_dom_m / steps_per_pass_gnlse",
        "dz_scale": f"CLI/argument dz_scale={dz_scale}",
        "f_cut_f0": f"CLI/argument f_cut_f0={f_cut_f0}",
        "n_min_frac": f"CLI/argument n_min_frac={n_min_frac}",
        "bl_iters": f"CLI/argument bl_iters={bl_iters}",
        "band_min_hz": f"derived: band_min_f0_frac ({band_min_f0_frac}) * f0_hz",
        "band_max_hz": f"derived: band_max_f0_frac ({band_max_f0_frac}) * f0_hz",
    }

    return {
        "label": f"diamond_host_{var_clean}",
        "variant": var_clean,
        "f0_hz": f0,
        "omega0_rad_s": w0,
        "wavelength_m": lam0,
        "wavelength_um": lam0 / micro,
        "wavelength_medium_m": lam0 / n0,
        "f_p_hz": f_p,
        "omega_p_rad_s": omega_p,
        "delta_eps": delta_eps,
        "gamma_p_rad_s": gamma_p,
        "eps_inf": eps_inf,
        "poles": poles,
        "host": {
            "eps_inf": eps_inf,
            "poles": poles,
            "pump": {"omega_0_rad_s": w0},
        },
        "n_f0": n0,
        "n_g": n_g,
        "chi3_m2_v2": chi3,
        "n2_m2_w": n2,
        "f_R_raman": f_R,
        "tau_1_s": tau_1,
        "tau_2_s": tau_2,
        "T0_s": T0,
        "T0_fs": T0 / femto,
        "dx_m": dz,
        "dz_m": dz,
        "dx_transverse_m": dxt,
        "dy_m": dxt,
        "dx_nm": dz / nano,
        "Nz": Nz,
        "courant": courant,
        "courant_1d": courant_1d,
        "dt_s": dt,
        "dt_fs": dt / femto,
        "k0_rad_m": k0_med,
        "k0_cont_rad_m": k0_cont,
        "k0_discrete_rad_m": k0_disc,
        "beta1_s_m": beta1,
        "beta2_s2_m": beta2,
        "beta3_s3_m": beta3,
        "beta1_cont_s_m": beta1_cont,
        "beta2_cont_s2_m": beta2_cont,
        "beta3_cont_s3_m": beta3_cont,
        "vg_m_s": vg,
        "vg_cont_m_s": vg_cont,
        "n_g_cont": ng_cont,
        "gamma_w_m": gamma_1d,
        "L_D_m": L_D,
        "L_NL_m": L_NL,
        "I0_w_m2": I0,
        "E0_v_m": E0,
        "N_soliton": N_soliton,
        "Z0_ohm": Z0,
        "Z_medium_ohm": Z_med,
        "box_t0_multiple": m,
        "L_dom_m": L_dom,
        "z_max_m": z_max_m,
        "z_max_mm": float(z_max_mm),
        "total_distance_m": float(passes) * L_dom,
        "box_ld_effective": L_dom / L_D,
        "box_t0_effective": L_dom / (vg * T0),
        "k_probe": k_probe,
        "z_probe_m": z_probe,
        "n_passes": passes,
        "steps_per_pass": steps_per_pass,
        "total_steps": total_steps,
        "T_w_s": T_w_s,
        "t_window_ps": float(t_window_ps),
        "N_T": N_T_int,
        "dT_s": dT_s,
        "ld_steps_gnlse": ld_steps,
        "steps_per_pass_gnlse": steps_per_pass_gnlse,
        "dz_gnlse_m": dz_gnlse,
        "dz_scale": float(dz_scale),
        "f_cut_f0": float(f_cut_f0),
        "n_min_frac": float(n_min_frac),
        "bl_iters": int(bl_iters),
        "band_min_hz": band_min_hz,
        "band_max_hz": band_max_hz,
        "n_omega_trace": int(n_omega_trace),
        "n_t_trace": int(n_t_trace),
        "variants_table": variants_table,
        "provenance": provenance,
    }


def _resolve_patch_host_and_pump(
    host: dict[str, Any] | str | Path,
) -> tuple[dict[str, Any], float]:
    """
    Extract the inner host dictionary ``{'eps_inf': ..., 'poles': [...]}`` and pump ``omega_0`` [rad/s].

    Parameters
    ----------
    host : dict, str, or Path
        Inner host dict, full host JSON payload, or path to host JSON.

    Returns
    -------
    inner_host : dict
        Dictionary with ``'eps_inf'`` and ``'poles'``.
    w_pump : float
        Pump angular frequency [rad/s] used to identify the main polariton branch.
    """
    payload, _ = _load_json_or_dict(host)
    if "host" in payload and isinstance(payload["host"], dict):
        inner_host = payload["host"]
    else:
        inner_host = payload

    if (
        "pump" in payload
        and isinstance(payload["pump"], dict)
        and "omega_0_rad_s" in payload["pump"]
    ):
        w_pump = float(payload["pump"]["omega_0_rad_s"])
    elif (
        "pump" in inner_host
        and isinstance(inner_host["pump"], dict)
        and "omega_0_rad_s" in inner_host["pump"]
    ):
        w_pump = float(inner_host["pump"]["omega_0_rad_s"])
    else:
        sources, _ = _load_json_or_dict(DEFAULT_SOURCES_JSON)
        lam_nm = float(sources["pump_case_A"]["wavelength_nm"])
        w_pump = 2.0 * pi * c / (lam_nm * nano)
    return inner_host, w_pump


@contextmanager
def diamond_host_patch(
    host: dict[str, Any] | str | Path,
    f_R: float,
    tau_1: float,
    tau_2: float,
    chi3: float,
    *,
    rel_tol: float = DEFAULT_PATCH_REL_TOL,
) -> Iterator[dict[str, Any]]:
    """
    Temporarily patch ``fwd_field._build_kerr_material`` and ``run_periodic_soliton.solve_discrete_k_grid``.

    Replaces:
    - :func:`fwd_field._build_kerr_material` with a factory returning a multi-pole
      :class:`wakis.nonlinear.KerrMaterial` carrying ``eps_inf``, ``chi3``, ``f_R``,
      ``tau_1``, ``tau_2``, and all Lorentz poles from ``host['poles']``.
    - :func:`run_periodic_soliton.solve_discrete_k_grid` (on the module object
      imported by both ``fwd_field`` and ``kerr_check``) with a function returning
      ``(k_d, passband)`` from :func:`host_model.k_discrete` restricted to finite
      ``k > 0`` on the main polariton branch containing the pump (zero elsewhere).

    Asserts inside the patch that ``k_d`` equals :func:`host_model.k_discrete` on
    ``passband`` to within ``rel_tol`` (``1e-12`` relative). Restores the original
    functions on exit.

    Parameters
    ----------
    host : dict, str, or Path
        Host dictionary with ``'eps_inf'`` and ``'poles'`` (or full host JSON dict/path).
    f_R : float
        Maxwell Raman fraction ``f_R`` [-].
    tau_1 : float
        Raman oscillation time scale ``tau_1`` [s].
    tau_2 : float
        Raman damping time scale ``tau_2`` [s].
    chi3 : float
        Cubic susceptibility ``chi^(3)`` [m^2/V^2].
    rel_tol : float, optional
        Relative tolerance for asserting ``k_d == host_model.k_discrete`` on
        the passband [-]. Default ``1e-12``.

    Yields
    ------
    dict
        Dictionary with references to the patched callables and branch bounds.
    """
    inner_host, w_pump = _resolve_patch_host_and_pump(host)
    eps_inf_val = float(inner_host["eps_inf"])
    poles_list = [
        Lorentz(
            delta_eps=float(p["delta_eps"]),
            omega_0=float(p["omega_0_rad_s"]),
            gamma=float(p["gamma_rad_s"]),
        )
        for p in inner_host["poles"]
    ]
    pole_omegas = [float(p["omega_0_rad_s"]) for p in inner_host["poles"]]
    w_ir_max = max((w_p for w_p in pole_omegas if w_p < w_pump), default=0.0)
    w_uv_min = min((w_p for w_p in pole_omegas if w_p > w_pump), default=np.inf)

    f_r_val = float(f_R)
    tau_1_val = float(tau_1)
    tau_2_val = float(tau_2)
    chi3_val = float(chi3)
    tol_val = float(rel_tol)

    orig_build_kerr_material = ff._build_kerr_material
    orig_solve_discrete_k_grid = r.solve_discrete_k_grid
    assert ff.r is r and kc.r is r, (
        "fwd_field and kerr_check must share the run_periodic_soliton module object."
    )

    def _patched_build_kerr_material(params: dict[str, Any]) -> KerrMaterial:
        return KerrMaterial(
            eps_inf=eps_inf_val,
            chi3=chi3_val,
            f_R=f_r_val,
            tau_1=tau_1_val,
            tau_2=tau_2_val,
            poles=list(poles_list),
        )

    def _patched_solve_discrete_k_grid(
        material: KerrMaterial,
        omega_grid: np.ndarray | float,
        dz: float,
        dt: float,
        omega_p: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        w_arr = np.atleast_1d(np.asarray(omega_grid, dtype=float))
        dz_f = float(dz)
        dt_f = float(dt)

        in_nyq = (w_arr > 0.0) & (w_arr * dt_f < np.pi)
        w_dt_safe = np.where(in_nyq, w_arr * dt_f, 0.0)
        W = (2.0 / dt_f) * np.sin(0.5 * w_dt_safe)
        in_main = in_nyq & (W > w_ir_max) & (W < w_uv_min)

        with np.errstate(divide="ignore", invalid="ignore"):
            k_raw = np.asarray(
                host_model.k_discrete(inner_host, w_arr, dz_f, dt_f),
                dtype=float,
            )
        passband = in_main & np.isfinite(k_raw) & (k_raw > 0.0)
        k_d = np.where(passband, k_raw, 0.0)

        if np.any(passband):
            rel_err = float(
                np.max(
                    np.abs(k_d[passband] - k_raw[passband]) / np.abs(k_raw[passband])
                )
            )
            assert rel_err < tol_val, (
                f"Patched k_d deviates from host_model.k_discrete on passband: "
                f"max relative error {rel_err:.3e} >= {tol_val:.3e}"
            )
        return k_d, passband

    ff._build_kerr_material = _patched_build_kerr_material
    r.solve_discrete_k_grid = _patched_solve_discrete_k_grid
    try:
        yield {
            "build_kerr_material": _patched_build_kerr_material,
            "solve_discrete_k_grid": _patched_solve_discrete_k_grid,
            "w_ir_max_rad_s": w_ir_max,
            "w_uv_min_rad_s": w_uv_min,
            "w_pump_rad_s": w_pump,
        }
    finally:
        ff._build_kerr_material = orig_build_kerr_material
        r.solve_discrete_k_grid = orig_solve_discrete_k_grid


def _decimate_1d(arr: np.ndarray, n_out: int) -> np.ndarray:
    """
    Subsample a 1D array onto at most ``n_out`` evenly spaced indices.

    Parameters
    ----------
    arr : ndarray
        Input 1D array.
    n_out : int
        Target number of samples [-].

    Returns
    -------
    ndarray
        Subsampled 1D array.
    """
    a = np.asarray(arr)
    if a.size <= int(n_out) or int(n_out) < 2:
        return a.copy()
    idx = np.unique(np.linspace(0, a.size - 1, int(n_out), dtype=int))
    return a[idx].copy()


def run_bfme(
    params: dict[str, Any],
    variant: str | None = None,
    backward_locked: bool = True,
    coupling: str = "yee",
    *,
    bl_iters: int | None = None,
    dz_scale: float | None = None,
    f_cut_f0: float | None = None,
    n_min_frac: float | None = None,
    k_mode: str = "discrete",
    chi3_scale: float = 1.0,
    coupling_scale: float = 1.0,
    n_passes: int | None = None,
    A0: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Run the multi-pole diamond BFME (``backward_locked=True``) or FME (``backward_locked=False``).

    Constructs the sech launch envelope ``A_0(T) = sqrt(I_0) * sech(T / T_0)``
    (matching the Maxwell driver and ``fwd_field_check.py``), enters
    :func:`diamond_host_patch`, integrates :func:`fwd_field.solve_fwd_field`,
    and evaluates per-pass diagnostics via :func:`fwd_field.maxwell_style_pass_analysis`.

    Parameters
    ----------
    params : dict
        Parameters dictionary from :func:`build_params`.
    variant : {'melchert', 'phonon_line', 'none'}, optional
        Raman variant name. Defaults to ``params['variant']``. For ``'none'``,
        forces ``f_R = 0``.
    backward_locked : bool, optional
        Include the self-consistent pulse-locked backward wave (BFME) when
        ``True``, or drop it (FME) when ``False``. Default ``True``.
    coupling : {'yee', 'cont', 'const_n'}, optional
        Nonlinear coupling factor mode. Default ``'yee'``.
    bl_iters : int, optional
        Fixed-point iterations for the locked backward wave [-]. Defaults to
        ``params['bl_iters']``.
    dz_scale : float, optional
        Spatial step scale factor [-]. Defaults to ``params['dz_scale']``.
    f_cut_f0 : float, optional
        Upper passband cutoff in units of ``f_0`` [-]. Defaults to
        ``params['f_cut_f0']``.
    n_min_frac : float, optional
        Minimum refractive index threshold in units of ``n_0`` [-]. Defaults to
        ``params['n_min_frac']``.
    k_mode : {'discrete', 'continuous'}, optional
        Dispersion wavenumber mode forwarded to :func:`fwd_field.solve_fwd_field`.
        Default ``'discrete'``.
    chi3_scale : float, optional
        Multiplicative scale factor on ``params['chi3_m2_v2']`` [-]. Default ``1.0``.
    coupling_scale : float, optional
        Multiplicative scale factor on ``C(omega)`` [-]. Default ``1.0``.
    n_passes : int, optional
        Override for number of periodic box passes [-].
    A0 : ndarray of complex, optional
        Optional initial complex envelope ``A_0(T)`` [W^(1/2)/m].

    Returns
    -------
    dict
        Dictionary containing per-pass arrays (``z_m`` [m], ``envelope_peak`` [W/m^2],
        ``bandlimited_peak`` [W/m^2], ``spectral_centroid_rad_s`` [rad/s],
        ``spectrum_db`` [dB], ``intensity_trace`` [W/m^2], ``flux_drift`` [-]),
        ``wall_time_s`` [s], and field arrays ``pass_E`` and ``E0_field``.
    """
    t0_wall = time.perf_counter()
    run_params = dict(params)

    var_clean = (
        str(variant).strip().lower()
        if variant is not None
        else str(run_params.get("variant", DEFAULT_VARIANT)).strip().lower()
    )
    param_var = str(run_params.get("variant", var_clean)).strip().lower()
    variants_table = run_params.get("variants_table", {})

    if var_clean == "none":
        f_r_val = 0.0
        if var_clean != param_var and "none" in variants_table:
            v_info = variants_table["none"]
            tau_1_val = float(v_info["tau_1_s"])
            tau_2_val = float(v_info["tau_2_s"])
            if float(run_params["chi3_m2_v2"]) != 0.0:
                run_params["chi3_m2_v2"] = float(v_info["chi3_m2_v2"])
        else:
            tau_1_val = float(run_params["tau_1_s"])
            tau_2_val = float(run_params["tau_2_s"])
        run_params["f_R_raman"] = 0.0
    elif var_clean != param_var and var_clean in variants_table:
        v_info = variants_table[var_clean]
        f_r_val = float(v_info["f_R"])
        tau_1_val = float(v_info["tau_1_s"])
        tau_2_val = float(v_info["tau_2_s"])
        run_params["f_R_raman"] = f_r_val
        run_params["tau_1_s"] = tau_1_val
        run_params["tau_2_s"] = tau_2_val
        if float(run_params["chi3_m2_v2"]) != 0.0:
            run_params["chi3_m2_v2"] = float(v_info["chi3_m2_v2"])
    else:
        f_r_val = float(run_params["f_R_raman"])
        tau_1_val = float(run_params["tau_1_s"])
        tau_2_val = float(run_params["tau_2_s"])

    chi3_val = float(run_params["chi3_m2_v2"]) * float(chi3_scale)
    run_params["variant"] = var_clean

    dz_sc = float(
        run_params.get("dz_scale", DEFAULT_DZ_SCALE) if dz_scale is None else dz_scale
    )
    f_cut = float(
        run_params.get("f_cut_f0", DEFAULT_F_CUT_F0) if f_cut_f0 is None else f_cut_f0
    )
    n_min = float(
        run_params.get("n_min_frac", DEFAULT_N_MIN_FRAC)
        if n_min_frac is None
        else n_min_frac
    )
    bl_it = int(
        run_params.get("bl_iters", DEFAULT_BL_ITERS) if bl_iters is None else bl_iters
    )
    passes = int(run_params["n_passes"] if n_passes is None else n_passes)
    run_params["n_passes"] = passes

    host_dict = run_params["host"]

    with diamond_host_patch(
        host_dict,
        f_R=f_r_val,
        tau_1=tau_1_val,
        tau_2=tau_2_val,
        chi3=chi3_val,
    ):
        setup = ff.fwd_setup(
            run_params,
            coupling=coupling,
            coupling_scale=float(coupling_scale),
            f_cut_f0=f_cut,
            n_min_frac=n_min,
            dz_scale=dz_sc,
            k_mode=k_mode,
        )
        T = setup["T"]
        w_k = setup["w_k"]
        mask = setup["mask"]

        if A0 is None:
            I0 = float(run_params["I0_w_m2"])
            T0 = float(run_params["T0_s"])
            A0_arr = np.sqrt(I0) * sech(T / T0) + 0.0j
        else:
            A0_arr = np.asarray(A0, dtype=complex).copy()

        sol = ff.solve_fwd_field(
            run_params,
            A0_arr,
            f_R=f_r_val,
            coupling=coupling,
            backward_locked=bool(backward_locked),
            bl_iters=bl_it,
            chi3_scale=float(chi3_scale),
            coupling_scale=float(coupling_scale),
            f_cut_f0=f_cut,
            n_min_frac=n_min,
            dz_scale=dz_sc,
            k_mode=k_mode,
            n_passes=passes,
        )

        L_dom = float(run_params["L_dom_m"])
        n0 = float(run_params["n_f0"])
        w0 = float(run_params["omega0_rad_s"])
        n_omega_dec = int(run_params.get("n_omega_trace", DEFAULT_N_OMEGA_TRACE))
        n_t_dec = int(run_params.get("n_t_trace", DEFAULT_N_T_TRACE))

        E0_field = np.asarray(sol["E0_field"], dtype=float)
        spec0 = np.abs(rfft(E0_field) * mask) ** 2
        spec_ref = max(float(np.max(spec0)), 1.0e-300)

        mask_idx = np.flatnonzero(mask)
        if mask_idx.size > 0:
            w_mask = w_k[mask_idx]
        else:
            w_mask = w_k
            mask_idx = np.arange(w_k.size)

        w_trace_rad_s = _decimate_1d(w_mask, n_omega_dec)
        t_trace_s = _decimate_1d(T, n_t_dec)

        z_list: list[float] = []
        env_peak_w_m2: list[float] = []
        env_peak_v_m: list[float] = []
        bl_peak_w_m2: list[float] = []
        bl_peak_v_m: list[float] = []
        centroid_rad_s: list[float] = []
        centroid_shift_rad_s: list[float] = []
        fc_hz_list: list[float] = []
        df_thz_list: list[float] = []
        spectrum_db_list: list[list[float]] = []
        intensity_trace_list: list[list[float]] = []

        fc0_cached: float | None = None
        for idx, e_pass in enumerate(sol["pass_E"]):
            z_val = float(idx + 1) * L_dom
            z_list.append(z_val)

            diag = ff.maxwell_style_pass_analysis(
                run_params,
                e_pass,
                T,
                fc0_hz=fc0_cached,
            )
            fc0_cached = float(diag["fc0_hz"])
            i_pk = float(diag["i_peak_w_m2"])
            i_pk_bl = float(diag["i_peak_bandlimited"])
            e_pk = float(np.sqrt(2.0 * i_pk / (c * epsilon_0 * n0)))
            e_pk_bl = float(np.sqrt(2.0 * i_pk_bl / (c * epsilon_0 * n0)))
            fc_val = float(diag["fc_hz"])
            wc_val = 2.0 * pi * fc_val
            dwc_val = 2.0 * pi * (fc_val - fc0_cached)

            env_peak_w_m2.append(i_pk)
            env_peak_v_m.append(e_pk)
            bl_peak_w_m2.append(i_pk_bl)
            bl_peak_v_m.append(e_pk_bl)
            centroid_rad_s.append(wc_val)
            centroid_shift_rad_s.append(dwc_val)
            fc_hz_list.append(fc_val)
            df_thz_list.append(float(diag["df_thz"]))

            spec_pass = np.abs(rfft(e_pass)[mask_idx]) ** 2
            spec_dec = _decimate_1d(spec_pass, n_omega_dec)
            with np.errstate(divide="ignore"):
                spec_db = np.maximum(
                    10.0 * np.log10(np.maximum(spec_dec / spec_ref, 1.0e-30)),
                    DEFAULT_SPEC_FLOOR_DB,
                )
            spectrum_db_list.append([float(x) for x in spec_db])

            i_env_full = 0.5 * c * epsilon_0 * n0 * (np.abs(hilbert(e_pass)) ** 2)
            i_env_dec = _decimate_1d(i_env_full, n_t_dec)
            intensity_trace_list.append([float(x) for x in i_env_dec])

    flux_drift = [float(x) for x in sol["pass_flux_rel"]]
    wall_time_s = float(time.perf_counter() - t0_wall)

    return {
        "variant": var_clean,
        "backward_locked": bool(backward_locked),
        "mode": "bfme" if backward_locked else "fme",
        "coupling": str(coupling),
        "k_mode": str(k_mode),
        "f_R": f_r_val,
        "chi3_m2_v2": chi3_val,
        "tau_1_s": tau_1_val,
        "tau_2_s": tau_2_val,
        "h_m": float(sol["h_m"]),
        "steps_per_pass": int(sol["steps_per_pass"]),
        "z_m": z_list,
        "z": z_list,
        "envelope_peak": env_peak_w_m2,
        "envelope_peak_w_m2": env_peak_w_m2,
        "envelope_peak_v_m": env_peak_v_m,
        "pass_i_peak_w_m2": env_peak_w_m2,
        "bandlimited_peak": bl_peak_w_m2,
        "band_limited_peak": bl_peak_w_m2,
        "bandlimited_peak_w_m2": bl_peak_w_m2,
        "bandlimited_peak_v_m": bl_peak_v_m,
        "pass_i_peak_bandlimited": bl_peak_w_m2,
        "spectral_centroid_rad_s": centroid_rad_s,
        "spectral_centroid": centroid_rad_s,
        "spectral_centroid_shift_rad_s": centroid_shift_rad_s,
        "pass_fc_hz": fc_hz_list,
        "pass_df_thz": df_thz_list,
        "spectrum_db": spectrum_db_list,
        "spectrum_dB": spectrum_db_list,
        "spectrum_omega_rad_s": [float(x) for x in w_trace_rad_s],
        "spectrum_Omega_rad_fs": [float((x - w0) * femto) for x in w_trace_rad_s],
        "intensity_trace": intensity_trace_list,
        "intensity_trace_w_m2": intensity_trace_list,
        "trace_t_s": [float(x) for x in t_trace_s],
        "trace_t_ps": [float(x / pico) for x in t_trace_s],
        "flux_drift": flux_drift,
        "pass_flux_rel": flux_drift,
        "wall_time_s": wall_time_s,
        "pass_E": sol["pass_E"],
        "E0_field": E0_field,
    }


def _serializable_run_dict(run_res: dict[str, Any]) -> dict[str, Any]:
    """
    Return a JSON-serializable copy of a :func:`run_bfme` result without full raw ``pass_E`` arrays.

    Parameters
    ----------
    run_res : dict
        Result dictionary from :func:`run_bfme`.

    Returns
    -------
    dict
        JSON-serializable dictionary of pass metrics and decimated traces.
    """
    return {k: v for k, v in run_res.items() if k not in ("pass_E", "E0_field")}


def _serializable_params_dict(params: dict[str, Any]) -> dict[str, Any]:
    """
    Return a JSON-serializable copy of a :func:`build_params` dictionary.

    Parameters
    ----------
    params : dict
        Parameters dictionary from :func:`build_params`.

    Returns
    -------
    dict
        JSON-serializable parameters dictionary.
    """
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def _worker_run_single(task: dict[str, Any]) -> dict[str, Any]:
    """
    Execute a single ``(variant, backward_locked)`` simulation task in a worker process.

    Parameters
    ----------
    task : dict
        Worker task specification dictionary.

    Returns
    -------
    dict
        Serializable result dictionary from :func:`run_bfme`.
    """
    os.environ["OMP_NUM_THREADS"] = "1"
    params = build_params(
        host_json=task["host_json"],
        raman_json=task["raman_json"],
        variant=task["variant"],
        box_t0_multiple=task["box_t0_multiple"],
        z_max_mm=task["z_max_mm"],
        n_t=task["n_t"],
        t_window_ps=task["t_window_ps"],
        sources_json=task.get("sources_json"),
        dz_scale=task["dz_scale"],
        f_cut_f0=task["f_cut_f0"],
        n_min_frac=task["n_min_frac"],
        bl_iters=task["bl_iters"],
    )
    res = run_bfme(
        params,
        variant=task["variant"],
        backward_locked=bool(task["backward_locked"]),
        coupling=task["coupling"],
        bl_iters=task["bl_iters"],
        dz_scale=task["dz_scale"],
        f_cut_f0=task["f_cut_f0"],
        n_min_frac=task["n_min_frac"],
    )
    return _serializable_run_dict(res)


def _compute_bfme_minus_fme(
    bfme_res: dict[str, Any],
    fme_res: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """
    Compute the per-pass ``BFME - FME`` envelope-peak and centroid differences.

    Parameters
    ----------
    bfme_res : dict
        Result dictionary for ``backward_locked=True`` (BFME).
    fme_res : dict or None
        Result dictionary for ``backward_locked=False`` (FME).

    Returns
    -------
    dict or None
        Difference dictionary quantifying the pulse-locked backward term, or
        ``None`` when ``fme_res`` is ``None``.
    """
    if fme_res is None:
        return None
    pk_b = np.asarray(bfme_res["envelope_peak"], dtype=float)
    pk_f = np.asarray(fme_res["envelope_peak"], dtype=float)
    diff_pk = pk_b - pk_f
    denom_f = np.where(np.abs(pk_f) > 0.0, np.abs(pk_f), 1.0)
    rel_diff_pk = diff_pk / denom_f

    epk_b = np.asarray(bfme_res["envelope_peak_v_m"], dtype=float)
    epk_f = np.asarray(fme_res["envelope_peak_v_m"], dtype=float)
    diff_epk = epk_b - epk_f
    denom_ef = np.where(np.abs(epk_f) > 0.0, np.abs(epk_f), 1.0)
    rel_diff_epk = diff_epk / denom_ef

    bl_b = np.asarray(bfme_res["bandlimited_peak"], dtype=float)
    bl_f = np.asarray(fme_res["bandlimited_peak"], dtype=float)
    diff_bl = bl_b - bl_f

    wc_b = np.asarray(bfme_res["spectral_centroid_rad_s"], dtype=float)
    wc_f = np.asarray(fme_res["spectral_centroid_rad_s"], dtype=float)
    diff_wc = wc_b - wc_f

    return {
        "z_m": list(bfme_res["z_m"]),
        "envelope_peak_diff": [float(x) for x in diff_pk],
        "envelope_peak_diff_w_m2": [float(x) for x in diff_pk],
        "envelope_peak_rel_diff": [float(x) for x in rel_diff_pk],
        "envelope_peak_diff_v_m": [float(x) for x in diff_epk],
        "envelope_peak_rel_diff_v_m": [float(x) for x in rel_diff_epk],
        "bandlimited_peak_diff": [float(x) for x in diff_bl],
        "bandlimited_peak_diff_w_m2": [float(x) for x in diff_bl],
        "spectral_centroid_diff_rad_s": [float(x) for x in diff_wc],
        "max_abs_envelope_peak_diff_w_m2": float(np.max(np.abs(diff_pk))),
        "max_abs_envelope_peak_rel_diff": float(np.max(np.abs(rel_diff_pk))),
    }


def get_git_commit() -> str:
    """Return the current git commit SHA of the worktree."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(_STUDY_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line options for ``bfme_diamond.py``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    argparse.Namespace
        Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Yee-coupled BFME (backward_locked=True) and FME (backward_locked=False) "
            "reference solver for the diamond effective host."
        )
    )
    parser.add_argument(
        "--host-json",
        type=str,
        default=str(DEFAULT_HOST_JSON),
        help="Path to host JSON file from fit_host.py.",
    )
    parser.add_argument(
        "--raman-json",
        type=str,
        default=str(DEFAULT_RAMAN_JSON),
        help="Path to Raman JSON file from diamond_raman.py.",
    )
    parser.add_argument(
        "--sources-json",
        type=str,
        default=str(DEFAULT_SOURCES_JSON),
        help="Path to sources/material_sources.json.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=DEFAULT_VARIANTS_CSV,
        help="Comma-separated Raman variants (default: melchert,phonon_line,none).",
    )
    parser.add_argument(
        "--box-t0-multiple",
        type=float,
        default=DEFAULT_BOX_T0_MULTIPLE,
        help="Periodic box multiple m in L = round(m * vg * T0 / dz) * dz (default: 100).",
    )
    parser.add_argument(
        "--z-max-mm",
        type=float,
        default=DEFAULT_Z_MAX_MM,
        help="Target propagation distance z_max [mm] (default: 3.0).",
    )
    parser.add_argument(
        "--no-backward-locked-too",
        action="store_true",
        default=True,
        help="Run the FME (backward_locked=False) alongside the BFME (backward_locked=True).",
    )
    parser.add_argument(
        "--n-t",
        type=int,
        default=DEFAULT_N_T,
        help=f"Number of temporal FFT points N_T (default: {DEFAULT_N_T}).",
    )
    parser.add_argument(
        "--t-window-ps",
        type=float,
        default=DEFAULT_T_WINDOW_PS,
        help=f"Periodic temporal window [ps] (default: {DEFAULT_T_WINDOW_PS}).",
    )
    parser.add_argument(
        "--dz-scale",
        type=float,
        default=DEFAULT_DZ_SCALE,
        help=f"RK4IP spatial step scale factor (default: {DEFAULT_DZ_SCALE}).",
    )
    parser.add_argument(
        "--f-cut-f0",
        type=float,
        default=DEFAULT_F_CUT_F0,
        help=f"Upper passband frequency cutoff in units of f0 (default: {DEFAULT_F_CUT_F0}).",
    )
    parser.add_argument(
        "--n-min-frac",
        type=float,
        default=DEFAULT_N_MIN_FRAC,
        help=f"Minimum refractive index fraction of n0 (default: {DEFAULT_N_MIN_FRAC}).",
    )
    parser.add_argument(
        "--bl-iters",
        type=int,
        default=DEFAULT_BL_ITERS,
        help=f"Locked-backward fixed-point iterations (default: {DEFAULT_BL_ITERS}).",
    )
    parser.add_argument(
        "--ld-steps-gnlse",
        type=int,
        default=DEFAULT_LD_STEPS_GNLSE,
        help=f"Reference steps per dispersion length L_D (default: {DEFAULT_LD_STEPS_GNLSE}).",
    )
    parser.add_argument(
        "--band-min-f0-frac",
        type=float,
        default=DEFAULT_BAND_MIN_F0_FRAC,
        help=f"Lower centroid band edge in units of f0 (default: {DEFAULT_BAND_MIN_F0_FRAC}).",
    )
    parser.add_argument(
        "--band-max-f0-frac",
        type=float,
        default=DEFAULT_BAND_MAX_F0_FRAC,
        help=f"Upper centroid band edge in units of f0 (default: {DEFAULT_BAND_MAX_F0_FRAC}).",
    )
    parser.add_argument(
        "--n-omega-trace",
        type=int,
        default=DEFAULT_N_OMEGA_TRACE,
        help=f"Decimated frequency trace bins per pass (default: {DEFAULT_N_OMEGA_TRACE}).",
    )
    parser.add_argument(
        "--n-t-trace",
        type=int,
        default=DEFAULT_N_T_TRACE,
        help=f"Decimated temporal trace bins per pass (default: {DEFAULT_N_T_TRACE}).",
    )
    parser.add_argument(
        "--coupling",
        type=str,
        default="yee",
        choices=["yee", "cont", "const_n"],
        help="Nonlinear coupling factor mode (default: yee).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum worker processes for ProcessPoolExecutor.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="default",
        help="Tag T for output file DIR/bfme_<tag>.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Output directory DIR (or .json file path) for DIR/bfme_<tag>.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """
    CLI entry point running BFME and FME across variants and writing ``DIR/bfme_<tag>.json``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    Path
        Path to the written ``bfme_<tag>.json`` file.
    """
    args = parse_args(argv)
    t0_wall = time.perf_counter()

    variants = [v.strip().lower() for v in str(args.variants).split(",") if v.strip()]
    if not variants:
        raise ValueError("At least one variant must be provided via --variants.")

    modes = [True, False] if args.no_backward_locked_too else [True]

    params_by_variant: dict[str, dict[str, Any]] = {}
    provenance_by_variant: dict[str, dict[str, str]] = {}
    for var in variants:
        p_var = build_params(
            host_json=args.host_json,
            raman_json=args.raman_json,
            variant=var,
            box_t0_multiple=args.box_t0_multiple,
            z_max_mm=args.z_max_mm,
            n_t=args.n_t,
            t_window_ps=args.t_window_ps,
            sources_json=args.sources_json,
            dz_scale=args.dz_scale,
            f_cut_f0=args.f_cut_f0,
            n_min_frac=args.n_min_frac,
            bl_iters=args.bl_iters,
        )
        params_by_variant[var] = _serializable_params_dict(p_var)
        provenance_by_variant[var] = dict(p_var["provenance"])

    tasks: list[dict[str, Any]] = []
    for var in variants:
        for bl_flag in modes:
            tasks.append(
                {
                    "host_json": str(args.host_json),
                    "raman_json": str(args.raman_json),
                    "sources_json": str(args.sources_json),
                    "variant": var,
                    "backward_locked": bool(bl_flag),
                    "box_t0_multiple": float(args.box_t0_multiple),
                    "z_max_mm": float(args.z_max_mm),
                    "n_t": int(args.n_t),
                    "t_window_ps": float(args.t_window_ps),
                    "dz_scale": float(args.dz_scale),
                    "f_cut_f0": float(args.f_cut_f0),
                    "n_min_frac": float(args.n_min_frac),
                    "bl_iters": int(args.bl_iters),
                    "coupling": str(args.coupling),
                }
            )

    n_workers = max(1, min(int(args.workers), len(tasks)))
    if n_workers == 1:
        task_results = [_worker_run_single(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            task_results = list(pool.map(_worker_run_single, tasks))

    runs_flat: dict[str, dict[str, Any]] = {}
    for res in task_results:
        key = f"{res['variant']}_{res['mode']}"
        runs_flat[key] = res

    variants_out: dict[str, dict[str, Any]] = {}
    bfme_minus_fme_out: dict[str, dict[str, Any] | None] = {}
    for var in variants:
        bfme_res = runs_flat[f"{var}_bfme"]
        fme_res = runs_flat.get(f"{var}_fme")
        diff_block = _compute_bfme_minus_fme(bfme_res, fme_res)
        bfme_minus_fme_out[var] = diff_block
        variants_out[var] = {
            "variant": var,
            "f_R": float(bfme_res["f_R"]),
            "chi3_m2_v2": float(bfme_res["chi3_m2_v2"]),
            "tau_1_s": float(bfme_res["tau_1_s"]),
            "tau_2_s": float(bfme_res["tau_2_s"]),
            "bfme": bfme_res,
            "fme": fme_res,
            "bfme_minus_fme": diff_block,
            "diff_envelope_peak": (
                diff_block["envelope_peak_diff"] if diff_block is not None else None
            ),
            "rel_diff_envelope_peak": (
                diff_block["envelope_peak_rel_diff"] if diff_block is not None else None
            ),
        }

    first_var = variants[0]
    top_provenance = {
        **provenance_by_variant[first_var],
        "by_variant": provenance_by_variant,
    }

    payload = {
        "tag": str(args.tag),
        "git_commit": get_git_commit(),
        "provenance": top_provenance,
        "settings": {
            "host_json": str(args.host_json),
            "raman_json": str(args.raman_json),
            "sources_json": str(args.sources_json),
            "variants": variants,
            "box_t0_multiple": float(args.box_t0_multiple),
            "z_max_mm": float(args.z_max_mm),
            "no_backward_locked_too": bool(args.no_backward_locked_too),
            "n_t": int(args.n_t),
            "t_window_ps": float(args.t_window_ps),
            "dz_scale": float(args.dz_scale),
            "f_cut_f0": float(args.f_cut_f0),
            "n_min_frac": float(args.n_min_frac),
            "bl_iters": int(args.bl_iters),
            "coupling": str(args.coupling),
            "workers": n_workers,
        },
        "params": params_by_variant,
        "runs": runs_flat,
        "variants": variants_out,
        "bfme_minus_fme": bfme_minus_fme_out,
        "total_wall_time_s": float(time.perf_counter() - t0_wall),
    }

    out_arg = Path(args.out)
    if out_arg.suffix.lower() == ".json":
        out_path = out_arg
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_arg.mkdir(parents=True, exist_ok=True)
        out_path = out_arg / f"bfme_{args.tag}.json"

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for var in variants:
        v_block = variants_out[var]
        b_pk = v_block["bfme"]["envelope_peak"][-1]
        if v_block["fme"] is not None and v_block["bfme_minus_fme"] is not None:
            f_pk = v_block["fme"]["envelope_peak"][-1]
            r_diff = v_block["bfme_minus_fme"]["envelope_peak_rel_diff"][-1]
            print(
                f"[{var}] f_R={v_block['f_R']:.6f}, "
                f"BFME_pk={b_pk:.4e} W/m^2, FME_pk={f_pk:.4e} W/m^2, "
                f"rel_diff(BFME-FME)={r_diff:+.3e}"
            )
        else:
            print(f"[{var}] f_R={v_block['f_R']:.6f}, BFME_pk={b_pk:.4e} W/m^2")

    return out_path


if __name__ == "__main__":
    main()
