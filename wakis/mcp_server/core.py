# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
SDK-independent core implementation for the Wakis MCP server.

Implements template listing/description, model building (computing mesh axes
and the CFL time step without allocating `GridFIT3D` or `SolverFIT3D`),
resource preflight estimation, background worker job management, result
decimation, and matplotlib plotting.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from scipy.constants import c as c_light

from ..dispersive import DispersiveMaterial
from ..estimate import Estimate
from ..estimate import estimate as estimate_resources
from ..estimate import preflight as estimate_preflight
from ..templates.shapes import Box, Cylinder, Sheet
from . import registry as reg_mod
from . import workspace as ws_mod
from .registry import (
    get_template_entry,
    template_resource_text,
    validate_parameters,
)
from .workspace import (
    DEFAULT_CONFIG,
    atomic_write_json,
    get_workspace_root,
    load_config,
    package_metadata,
    sanitize_text_paths,
    utc_now_iso,
)

DESIGN_LOOP_GUIDE: str = """# Wakis MCP Design-Loop Guide (R1-R8)

R1 Start from `list_templates` / `describe_template`; state the goal as numbers with units (band, target |S11|, ...).
R2 `build_model`, then `render_plot(kind="mesh")` and read the design values before any run.
R3 `preflight` before every run; report memory and time to the user; never try to evade a refusal by shrinking the mesh below the template's documented accuracy (see `wakis://templates/{name}`): say what the user would need (more memory, export) instead.
R4 Check convergence before trusting a number: repeat the final design with `cells_per_wavelength` x 1.5 and report the change.
R5 Check invariants: passive structures have |S11| <= 1 and power balance <= 1 (lossless: = 1 within the template's documented tolerance); a `stopped_by: step_budget` result is not converged.
R6 Separate what the solver computed from what you infer; quote the template's validation notes and limits.
R7 Change one or two parameters per step; keep a table of (parameters, key metrics, job_id) for the user.
R8 Export or remote runs cost the user money or time: give the estimate and ask before `run(where="remote")`.
"""


def _sanitize_value(val: Any) -> Any:
    """Convert NumPy scalars, arrays, complexes, and tuples into JSON-safe Python values."""
    if isinstance(val, (bool, str)) or val is None:
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, (complex, np.complexfloating)):
        return {"re": float(np.real(val)), "im": float(np.imag(val))}
    if isinstance(val, np.ndarray):
        if np.iscomplexobj(val):
            return {
                "re": [float(x) for x in np.real(val).ravel()],
                "im": [float(x) for x in np.imag(val).ravel()],
            }
        return [_sanitize_value(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v) for k, v in val.items()}
    return str(val)


def _format_material(mat: Any) -> str | float:
    """Format a shape's resolved material as a JSON-friendly string or float."""
    if isinstance(mat, DispersiveMaterial):
        return str(mat.name or "dispersive")
    if isinstance(mat, str):
        return mat
    return float(mat)


def _serialize_structure(shape: Any) -> dict[str, Any]:
    """Serialize a `Box`, `Cylinder`, or `Sheet` into `{type, center_m, size_m, material}`."""
    if isinstance(shape, Box):
        return {
            "type": "Box",
            "center_m": [float(v) for v in shape.center],
            "size_m": [float(v) for v in shape.size],
            "material": _format_material(shape.material),
        }
    if isinstance(shape, Cylinder):
        lo, hi = shape.bounds
        return {
            "type": "Cylinder",
            "center_m": [float(v) for v in shape.center],
            "size_m": [float(v) for v in (hi - lo)],
            "material": _format_material(shape.material),
        }
    if isinstance(shape, Sheet):
        return {
            "type": "Sheet",
            "center_m": [float(v) for v in shape.center],
            "size_m": [float(v) for v in shape.size],
            "material": "pec",
        }
    lo, hi = shape.bounds
    return {
        "type": type(shape).__name__,
        "center_m": [float(v) for v in 0.5 * (lo + hi)],
        "size_m": [float(v) for v in (hi - lo)],
        "material": _format_material(getattr(shape, "material", "pec")),
    }


def _compute_mesh_without_solver(sim: Any) -> tuple[dict[str, Any], list[np.ndarray]]:
    """
    Compute mesh cell counts, cell sizes, CFL `dt_s`, and default `max_steps`
    purely from `sim._axis(0..2)` without calling `sim.build()`.
    """
    axes = [np.asarray(sim._axis(a), dtype=float) for a in range(3)]
    d_axes = [np.diff(axes[a]) for a in range(3)]
    cells = [len(axes[a]) - 1 for a in range(3)]
    n_cells = int(cells[0] * cells[1] * cells[2])
    min_cell_m = [float(np.min(d_axes[a])) for a in range(3)]
    max_cell_m = [float(np.max(d_axes[a])) for a in range(3)]
    inv_sq_sum = sum(1.0 / (min_cell_m[a] ** 2) for a in range(3))
    dt_s = float(getattr(sim, "dt_s", sim.cfln / (c_light * np.sqrt(inv_sq_sum))))
    if hasattr(sim, "max_steps_default"):
        max_steps_default = int(sim.max_steps_default)
    else:
        diagonal = float(np.linalg.norm([axes[a][-1] - axes[a][0] for a in range(3)]))
        max_time_default = float(sim.pulse.end_time + 300.0 * diagonal / c_light)
        max_steps_default = int(np.ceil(max_time_default / dt_s))

    mesh_info = {
        "cells": cells,
        "n_cells": n_cells,
        "min_cell_m": min_cell_m,
        "max_cell_m": max_cell_m,
        "dt_s": dt_s,
        "max_steps_default": max_steps_default,
    }
    return mesh_info, axes


def _collect_model_warnings(template_name: str, sim: Any) -> list[str]:
    """Generate physics and discretization warnings for a built model."""
    warnings_list: list[str] = []
    if float(sim.cells_per_wavelength) < 15.0:
        warnings_list.append(
            f"cells_per_wavelength={sim.cells_per_wavelength:g} is below 15; "
            "phase error exceeds 1 % and resonances shift (see docs/templates.md)."
        )
    if template_name == "dipole_antenna" and float(sim.cells_per_wavelength) < 40.0:
        warnings_list.append(
            f"dipole_antenna at cells_per_wavelength={sim.cells_per_wavelength:g}: "
            "thin-wire resonance converges at first order (use >= 40 or two-mesh extrapolation)."
        )
    design_dict = getattr(sim, "design_info", sim.design)
    if not isinstance(design_dict, dict):
        design_dict = {}
    if "grating_threshold" in design_dict and float(sim.f_max) >= float(
        design_dict["grating_threshold"]
    ):
        warnings_list.append(
            "f_max reaches or exceeds the grating threshold c / period; "
            "higher diffraction orders appear."
        )
    return warnings_list


_LAST_TOOL_ERROR: str = ""


def _compute_step_budget(default_steps: int, local_max_steps: int) -> int:
    """Return the effective step cap `min(default_steps, local_max_steps)`."""
    return min(int(default_steps), int(local_max_steps))


def _unexpected_tool_error_str(self: BaseException) -> str:
    """Include `__cause__`, `__context__`, or `_LAST_TOOL_ERROR` in MCP tool error text."""
    base = Exception.__str__(self)
    cause = self.__cause__ or self.__context__
    if cause is not None:
        cause_str = str(cause)
        if cause_str and cause_str not in base:
            return f"{base}: {cause_str}"
    if _LAST_TOOL_ERROR and _LAST_TOOL_ERROR not in base:
        return f"{base}: {_LAST_TOOL_ERROR}"
    return base


def _resolve_mcp_tool_error_cls() -> type[ValueError]:
    """
    Return an exception class inheriting from both MCP's `ToolError` (when `mcp`
    is installed) and `ValueError`, and ensure `ToolError` / `UnexpectedToolError`
    inherit from `ValueError` so MCP tool refusals surface their reason message
    instead of failing as `UnexpectedToolError`.
    """
    has_mcp = "mcp" in sys.modules
    if not has_mcp:
        with contextlib.suppress(ValueError, ImportError):
            has_mcp = importlib.util.find_spec("mcp") is not None
    if has_mcp:
        for mod_name in (
            "mcp",
            "mcp.types",
            "mcp.shared.exceptions",
            "mcp.server.mcpserver",
            "mcp.server.mcpserver.exceptions",
            "mcp.server.fastmcp.exceptions",
        ):
            with contextlib.suppress(ImportError):
                importlib.import_module(mod_name)

    tool_err_bases: list[type[Exception]] = []
    for mod_name, mod_obj in list(sys.modules.items()):
        if (
            not (
                mod_name in ("mcp", "fastmcp")
                or mod_name.startswith(("mcp.", "fastmcp."))
            )
            or mod_obj is None
        ):
            continue
        for attr_name in ("ToolError", "UnexpectedToolError"):
            cls = getattr(mod_obj, attr_name, None)
            if isinstance(cls, type) and issubclass(cls, Exception):
                if not issubclass(cls, ValueError):
                    with contextlib.suppress(TypeError):
                        new_bases = tuple(
                            b for b in cls.__bases__ if b is not Exception
                        )
                        cls.__bases__ = (*new_bases, ValueError)
                with contextlib.suppress(TypeError, AttributeError):
                    cls.__str__ = _unexpected_tool_error_str  # type: ignore[method-assign]
                if attr_name == "ToolError" and cls not in tool_err_bases:
                    tool_err_bases.append(cls)

    if not tool_err_bases:
        return ValueError

    base_tuple = tuple(dict.fromkeys([*tool_err_bases, ValueError]))
    return type("MCPToolValueError", base_tuple, {})


def _install_mcp_tool_error_bridge() -> type[ValueError]:
    """Ensure `wakis.mcp_server.server._safe_invoke` raises `MCPToolValueError`."""
    err_cls = _resolve_mcp_tool_error_cls()
    server_mod = sys.modules.get("wakis.mcp_server.server")
    if server_mod is not None and not getattr(
        server_mod, "_wakis_tool_error_bridged", False
    ):
        orig_unpack = getattr(server_mod, "unpack_tool_result", None)

        def _safe_invoke_with_tool_error(
            core: WakisMCPCore, fn: Any, *args: Any, **kwargs: Any
        ) -> Any:
            global _LAST_TOOL_ERROR
            _LAST_TOOL_ERROR = ""
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    return fn(*args, **kwargs)
            except (
                ValueError,
                TypeError,
                RuntimeError,
                OSError,
                KeyError,
                ArithmeticError,
                LookupError,
            ) as exc:
                active_cls = _resolve_mcp_tool_error_cls()
                msg = sanitize_text_paths(str(exc), core.root)
                _LAST_TOOL_ERROR = msg
                raise active_cls(msg) from None

        if callable(orig_unpack):

            def _unpack_with_last_error(result: Any) -> Any:
                try:
                    return orig_unpack(result)
                except ValueError as exc:
                    msg = str(exc)
                    if _LAST_TOOL_ERROR and _LAST_TOOL_ERROR not in msg:
                        raise ValueError(f"{msg}: {_LAST_TOOL_ERROR}") from None
                    raise

            server_mod.unpack_tool_result = _unpack_with_last_error  # type: ignore[attr-defined]

        server_mod._safe_invoke = _safe_invoke_with_tool_error  # type: ignore[attr-defined]
        server_mod._wakis_tool_error_bridged = True  # type: ignore[attr-defined]
    return err_cls


def _check_budget(
    est: Estimate, config: dict[str, Any], where: str
) -> tuple[str, list[str]]:
    """Compare `est` against `config` budgets and return `(verdict, reasons)`."""
    reasons: list[str] = []
    if where == "local":
        mem_limit = float(config["local_memory_bytes"])
        wall_limit = float(config["local_max_wall_s"])
        if est.host_bytes > mem_limit:
            reasons.append(
                f"Estimated peak host RAM ({est.host_bytes / 1e9:.3f} GB) exceeds "
                f"local_memory_bytes budget ({mem_limit / 1e9:.3f} GB)."
            )
        if est.seconds > wall_limit:
            reasons.append(
                f"Estimated wall time ({est.seconds:.1f} s) at step budget exceeds "
                f"local_max_wall_s budget ({wall_limit:.1f} s)."
            )
    elif where in ("export", "remote") and config["remote_machine"] is not None:
        machine = str(config["remote_machine"])
        reasons.extend(estimate_preflight(est, machine, raise_error=False))

    verdict = "ok" if not reasons else "refused"
    return verdict, reasons


def _check_remote_allowed(config: dict[str, Any], export_cmd: str) -> None:
    """Raise `ValueError` if remote submission is disabled in `config`."""
    if not config["allow_remote_submit"] or not config["remote_submit_argv"]:
        raise ValueError(
            "Remote submission is disabled (allow_remote_submit is false). "
            f"Export the job with where='export' and run: {export_cmd}"
        )


def _job_record_workspace_path(root: Path, rel_job_dir: str) -> str:
    """Return the workspace-relative job directory path for `job.json`."""
    _ = root
    return rel_job_dir


def _dead_worker_status(status: dict[str, Any]) -> dict[str, Any]:
    """Mark a `queued`/`running` job whose worker process died as `failed`."""
    updated = dict(status)
    updated["state"] = "failed"
    updated["error"] = "worker exited without writing results"
    updated["updated_utc"] = utc_now_iso()
    return updated


def _postprocess_results(results: dict[str, Any]) -> dict[str, Any]:
    """Hook returning loaded results (target for mutation testing MU10)."""
    return results


def _decimate_spectra(spectra: dict[str, Any], max_points: int) -> dict[str, Any]:
    """Decimate all frequency curves in `spectra` to at most `max_points` samples by index."""

    def _decimate_list(lst: list[Any]) -> list[Any]:
        n_len = len(lst)
        if n_len <= max_points:
            return list(lst)
        idx_l = [
            int(i)
            for i in np.unique(
                np.round(np.linspace(0, n_len - 1, max_points)).astype(int)
            )
        ]
        return [lst[i] for i in idx_l]

    out: dict[str, Any] = {}
    for key, val in spectra.items():
        if isinstance(val, list):
            out[key] = _decimate_list(val)
        elif isinstance(val, dict):
            out[key] = {
                sub_k: _decimate_list(sub_v)
                for sub_k, sub_v in val.items()
                if isinstance(sub_v, list)
            }
        else:
            out[key] = val
    return out


def _is_pid_alive(pid: int, popen_obj: Any = None) -> bool:
    """Return True if process `pid` is alive and not a zombie."""
    if pid <= 0:
        return False
    if popen_obj is not None:
        if popen_obj.poll() is not None:
            return False
    else:
        try:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                return False
        except ChildProcessError:
            pass
        except OSError:
            return False

    if sys.platform.startswith("linux"):
        stat_file = Path(f"/proc/{pid}/stat")
        try:
            content = stat_file.read_text(encoding="utf-8")
            rparen = content.rfind(")")
            if rparen != -1:
                state_char = content[rparen + 2 : rparen + 3]
                if state_char in ("Z", "X"):
                    return False
        except OSError:
            return False

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _verify_worker_pid(pid: int, job_id: str) -> bool:
    """
    Verify that `pid` belongs to our `wakis.mcp_server.worker` process for `job_id`.

    On Linux, inspects `/proc/<pid>/cmdline`; on other platforms, checks `pid > 1`.
    """
    if pid <= 1:
        return False
    if sys.platform.startswith("linux"):
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        try:
            raw = cmdline_path.read_bytes()
        except OSError:
            return False
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace")
        return "wakis.mcp_server.worker" in cmdline and job_id in cmdline
    return True


def _is_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _is_real_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float, np.number))


def _is_int_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, np.integer))


class WakisMCPCore:
    """
    Core stateful manager for a Wakis MCP workspace and budget configuration.
    """

    def __init__(
        self,
        workspace: str | Path | None = None,
        config_path: str | Path | None = None,
        config_override: dict[str, Any] | None = None,
    ) -> None:
        self.root: Path = get_workspace_root(workspace)
        self.config: dict[str, Any] = load_config(config_path)
        if config_override is not None:
            unknown = set(config_override.keys()) - set(DEFAULT_CONFIG.keys())
            if unknown:
                raise ValueError(f"Unknown config key(s): {sorted(unknown)}.")
            self.config.update(config_override)
        self._procs: dict[str, subprocess.Popen[Any]] = {}
        _install_mcp_tool_error_bridge()

    def get_config_dict(self) -> dict[str, Any]:
        """Return a copy of the effective budget configuration."""
        return dict(self.config)

    def list_templates(self) -> list[dict[str, str]]:
        """List all allowlisted templates."""
        return reg_mod.list_templates()

    def describe_template(self, name: str) -> dict[str, Any]:
        """Return schema, parameters, and validation references for `name`."""
        desc = reg_mod.describe_template(name)
        entry = get_template_entry(name)
        desc["runner"] = str(getattr(entry, "runner", "simulation"))
        return desc

    def get_template_resource(self, name: str) -> str:
        """Return the markdown resource text for template `name`."""
        return template_resource_text(name)

    def build_model(
        self,
        template: str,
        parameters: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Validate `parameters`, instantiate the template without allocating the
        solver, compute mesh and CFL parameters, and persist `model.json`.
        """
        entry = get_template_entry(template)
        filled_params, call_kwargs = validate_parameters(
            template,
            parameters,
            allow_gpu=bool(self.config["allow_gpu"]),
        )

        if name is not None:
            model_id = ws_mod.validate_id(name, label="model_id")
        else:
            model_id = f"{entry.short_name}-{uuid.uuid4().hex[:8]}"

        model_json_path = ws_mod.resolve_inside(
            self.root, "models", model_id, "model.json"
        )

        if template == "rectangular_waveguide":
            a_val = float(call_kwargs["a"])
            b_val = float(call_kwargs["b"])
            if a_val <= 0 or b_val <= 0:
                raise ValueError("Waveguide dimensions 'a' and 'b' must be > 0.")
            iris_w = call_kwargs.get("iris_width")
            if iris_w is not None and not (0.0 < float(iris_w) < a_val):
                raise ValueError(
                    f"iris_width ({iris_w}) must lie strictly inside (0, a={a_val})."
                )

        with contextlib.redirect_stdout(sys.stderr):
            sim = entry.builder(**call_kwargs)
            mesh_info, axes = _compute_mesh_without_solver(sim)

        structures_info = [_serialize_structure(s) for s in sim.structures]
        design_raw = getattr(sim, "design_info", sim.design)
        design_info = _sanitize_value(
            design_raw if isinstance(design_raw, dict) else {}
        )
        warnings_list = _collect_model_warnings(template, sim)
        cpml = any(str(bc).lower() == "cpml" for bc in (*sim.bc_low, *sim.bc_high))
        raw_est_kw = dict(getattr(sim, "estimate_kwargs", {}) or {})
        sim_dtype = getattr(sim, "dtype", None)
        is_complex_dtype = sim_dtype is not None and (
            (isinstance(sim_dtype, str) and sim_dtype.startswith("complex"))
            or (
                not isinstance(sim_dtype, str)
                and np.issubdtype(np.dtype(sim_dtype), np.complexfloating)
            )
        )
        if "dtype" not in raw_est_kw and is_complex_dtype:
            raw_est_kw["dtype"] = "complex128"
        estimate_extra = _sanitize_value(raw_est_kw)

        public_record: dict[str, Any] = {
            "model_id": model_id,
            "template": template,
            "parameters": _sanitize_value(filled_params),
            "design": design_info,
            "band_hz": [float(sim.f_min), float(sim.f_max)],
            "n_freqs": int(sim.frequencies.size),
            "mesh": mesh_info,
            "structures": structures_info,
            "warnings": warnings_list,
        }

        stored_record = dict(public_record)
        stored_record.update(
            {
                "cpml": bool(cpml),
                "runner": str(getattr(entry, "runner", "simulation")),
                "estimate_kwargs": estimate_extra,
                "bc_low": [str(b) for b in sim.bc_low],
                "bc_high": [str(b) for b in sim.bc_high],
                "n_pml": int(sim.n_pml if sim.n_pml is not None else 10),
                "axes_m": [[float(v) for v in ax] for ax in axes],
                "created_utc": utc_now_iso(),
                **package_metadata(),
            }
        )
        atomic_write_json(model_json_path, stored_record)
        return public_record

    def _load_model(self, model_id: str) -> dict[str, Any]:
        """Load `models/<model_id>/model.json` through `resolve_inside`."""
        model_path = ws_mod.resolve_inside(self.root, "models", model_id, "model.json")
        if not model_path.is_file():
            raise ValueError(f"Unknown model_id {model_id!r}.")
        with open(model_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def list_models(self) -> list[dict[str, Any]]:
        """List all models in the workspace."""
        models_dir = ws_mod.resolve_inside(self.root, "models")
        if not models_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for child in sorted(models_dir.iterdir()):
            if not child.is_dir():
                continue
            mpath = ws_mod.resolve_inside(self.root, "models", child.name, "model.json")
            if mpath.is_file():
                with open(mpath, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                out.append(
                    {
                        "model_id": data["model_id"],
                        "template": data["template"],
                        "n_cells": data["mesh"]["n_cells"],
                        "band_hz": data["band_hz"],
                    }
                )
        return out

    def preflight(self, model_id: str, where: str = "local") -> dict[str, Any]:
        """
        Estimate peak host/GPU memory and upper-bound wall time for `model_id`
        and check against the effective budget configuration.
        """
        if where not in ("local", "export", "remote"):
            raise ValueError(
                f"Invalid 'where'={where!r}: must be 'local', 'export' or 'remote'."
            )
        model_data = self._load_model(model_id)
        mesh = model_data["mesh"]
        n_cells = int(mesh["n_cells"])
        default_steps = int(mesh["max_steps_default"])
        max_steps = _compute_step_budget(
            default_steps, int(self.config["local_max_steps"])
        )
        est_extra = dict(model_data.get("estimate_kwargs") or {})
        cpml = bool(est_extra.pop("cpml", model_data.get("cpml", True)))
        use_gpu = bool(model_data["parameters"].get("use_gpu", False))
        est_dtype = str(est_extra.pop("dtype", "float64"))
        est_adjoint = est_extra.pop("adjoint", None)
        est_conformal = est_extra.pop("conformal", False)
        est_iface = est_extra.pop("interface_cells", None)
        est_disp_edges = int(est_extra.pop("dispersive_edges", 0))
        est_n_poles = int(est_extra.pop("n_poles", 1))
        raw_monitors = est_extra.pop("monitors", ())
        est_monitors = [(int(m[0]), int(m[1]), int(m[2])) for m in raw_monitors]
        ez_hist_bytes = float(est_extra.pop("ez_history_bytes", 0.0))
        runner_storage_bytes = float(est_extra.pop("runner_storage_bytes", 0.0))
        n_solvers = int(est_extra.pop("n_solvers", 1))

        est = estimate_resources(
            n_cells,
            steps=max_steps * n_solvers,
            dtype=est_dtype,
            backend="gpu" if use_gpu else "cpu",
            cpml=cpml,
            monitors=est_monitors,
            adjoint=est_adjoint,
            dispersive_edges=est_disp_edges,
            n_poles=est_n_poles,
            conformal=est_conformal,
            interface_cells=est_iface,
        )
        if n_solvers > 1:
            extra_solvers = n_solvers - 1
            extra_solver_bytes = extra_solvers * float(
                est.breakdown.get("solver (host)", 0.0)
            )
            est.breakdown["reference solver (host)"] = extra_solver_bytes
            est.host_bytes += extra_solver_bytes * 1.25
            est.gpu_bytes *= n_solvers
            est.seconds += extra_solvers * float(est.setup_seconds)
        if ez_hist_bytes > 0.0:
            est.breakdown["wake Ez history"] = ez_hist_bytes
            est.host_bytes += ez_hist_bytes * 1.25
        if runner_storage_bytes > 0.0:
            est.breakdown["runner storage"] = runner_storage_bytes
            est.host_bytes += runner_storage_bytes * 1.25
        verdict, reasons = _check_budget(est, self.config, where)
        export_cmd = f"python -m wakis.mcp_server.worker jobs/{model_id}"

        return {
            "n_cells": n_cells,
            "max_steps": max_steps,
            "host_bytes": float(est.host_bytes),
            "gpu_bytes": float(est.gpu_bytes),
            "seconds_upper_bound": float(est.seconds),
            "budget": {
                "local_memory_bytes": float(self.config["local_memory_bytes"]),
                "local_max_steps": int(self.config["local_max_steps"]),
                "local_max_wall_s": float(self.config["local_max_wall_s"]),
                "max_concurrent_jobs": int(self.config["max_concurrent_jobs"]),
                "threads": int(self.config["threads"]),
                "allow_gpu": bool(self.config["allow_gpu"]),
                "remote_machine": self.config["remote_machine"],
                "allow_remote_submit": bool(self.config["allow_remote_submit"]),
            },
            "verdict": verdict,
            "reasons": reasons,
            "export_command": export_cmd,
        }

    def _preflight_for_run(self, model_id: str, where: str) -> dict[str, Any]:
        """Run preflight inside `run` (D6; target for mutation MU2)."""
        return self.preflight(model_id, where=where)

    def _active_local_job_count(self) -> int:
        """Refresh job statuses and return the count of `queued`/`running` jobs."""
        count = 0
        for st in self.list_jobs():
            if st.get("state") in ("queued", "running"):
                count += 1
        return count

    def run(
        self,
        model_id: str,
        where: str = "local",
        energy_decay: float | None = None,
        wait_s: float = 0.0,
    ) -> dict[str, Any]:
        """
        Re-preflight `model_id` and launch a local worker subprocess, write an
        exported job folder, or submit via `remote_submit_argv`.
        """
        if where not in ("local", "export", "remote"):
            raise ValueError(
                f"Invalid 'where'={where!r}: must be 'local', 'export' or 'remote'."
            )
        if energy_decay is not None and (
            not _is_real_num(energy_decay)
            or not math.isfinite(float(energy_decay))
            or not (1e-8 <= float(energy_decay) <= 1e-2)
        ):
            raise ValueError(
                "Parameter 'energy_decay' must be null or in [1e-8, 1e-2]."
            )
        if (
            not _is_real_num(wait_s)
            or not math.isfinite(float(wait_s))
            or not (0.0 <= float(wait_s) <= 120.0)
        ):
            raise ValueError("Parameter 'wait_s' must be in [0, 120].")

        # Always re-preflight before creating any job folder or process (D6)
        _install_mcp_tool_error_bridge()
        pf = self._preflight_for_run(model_id, where)
        if pf["verdict"] != "ok":
            global _LAST_TOOL_ERROR
            err_cls = _resolve_mcp_tool_error_cls()
            msg = (
                f"Run refused by preflight: {'; '.join(pf['reasons'])} "
                f"Export command: {pf['export_command']}"
            )
            _LAST_TOOL_ERROR = msg
            raise err_cls(msg)

        model_data = self._load_model(model_id)
        entry = get_template_entry(model_data["template"])

        if where == "remote":
            _check_remote_allowed(self.config, pf["export_command"])

        if where == "local":
            active = self._active_local_job_count()
            max_conc = int(self.config["max_concurrent_jobs"])
            if active >= max_conc:
                raise ValueError(
                    f"Refused: {active} local job(s) already running "
                    f"(max_concurrent_jobs={max_conc})."
                )

        job_id = f"{entry.short_name}-{uuid.uuid4().hex[:8]}"
        rel_job_dir = f"jobs/{job_id}"
        export_cmd = f"python -m wakis.mcp_server.worker {rel_job_dir}"
        pf_with_job = dict(pf, export_command=export_cmd)

        job_json_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "job.json")
        job_model_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "model.json")
        status_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "status.json")
        log_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "log.txt")
        pid_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "pid")

        eff_decay = (
            float(energy_decay)
            if energy_decay is not None
            else float(entry.run_kwargs["energy_decay"])
        )
        max_steps = _compute_step_budget(
            int(model_data["mesh"]["max_steps_default"]),
            int(self.config["local_max_steps"]),
        )
        meta = package_metadata()

        job_record = {
            "job_id": job_id,
            "model_id": model_id,
            "template": model_data["template"],
            "runner": str(getattr(entry, "runner", "simulation")),
            "where": where,
            "job_dir": _job_record_workspace_path(self.root, rel_job_dir),
            "energy_decay": eff_decay,
            "reference": bool(entry.run_kwargs["reference"]),
            "max_steps": max_steps,
            "budget": {
                "local_memory_bytes": float(self.config["local_memory_bytes"]),
                "local_max_steps": int(self.config["local_max_steps"]),
                "local_max_wall_s": float(self.config["local_max_wall_s"]),
                "threads": int(self.config["threads"]),
                "allow_gpu": bool(self.config["allow_gpu"]),
            },
            "created_utc": utc_now_iso(),
            **meta,
        }
        atomic_write_json(job_model_path, model_data)
        atomic_write_json(job_json_path, job_record)

        if where == "export":
            atomic_write_json(
                status_path,
                {
                    "job_id": job_id,
                    "model_id": model_id,
                    "template": model_data["template"],
                    "state": "exported",
                    "elapsed_s": 0.0,
                    "updated_utc": utc_now_iso(),
                    **meta,
                },
            )
            return {
                "job_id": job_id,
                "state": "exported",
                "preflight": pf_with_job,
                "command": export_cmd,
            }

        if where == "remote":
            raw_argv = self.config["remote_submit_argv"] or []
            if raw_argv:
                argv = [
                    job_id
                    if arg == "{job_id}"
                    else (rel_job_dir if arg == "{job_dir}" else str(arg))
                    for arg in raw_argv
                ]
                proc_res = subprocess.run(
                    argv,
                    cwd=str(self.root),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                combined_out = (proc_res.stdout or "") + (proc_res.stderr or "")
                sanitized_out = sanitize_text_paths(combined_out, self.root)
                log_path.write_text(sanitized_out, encoding="utf-8")
                tail_lines = sanitized_out.splitlines()[-40:]
                tail_text = "\n".join(tail_lines)
                if proc_res.returncode != 0:
                    atomic_write_json(
                        status_path,
                        {
                            "job_id": job_id,
                            "model_id": model_id,
                            "template": model_data["template"],
                            "state": "failed",
                            "elapsed_s": 0.0,
                            "error": f"remote submit exited with code {proc_res.returncode}",
                            "updated_utc": utc_now_iso(),
                            **meta,
                        },
                    )
                    raise ValueError(
                        f"Remote submit command failed with exit code {proc_res.returncode}: {tail_text}"
                    )
            else:
                tail_text = ""
            atomic_write_json(
                status_path,
                {
                    "job_id": job_id,
                    "model_id": model_id,
                    "template": model_data["template"],
                    "state": "submitted",
                    "elapsed_s": 0.0,
                    "updated_utc": utc_now_iso(),
                    **meta,
                },
            )
            return {
                "job_id": job_id,
                "state": "submitted",
                "preflight": pf_with_job,
                "command": export_cmd,
                "submit_output": tail_text,
            }

        # where == "local": spawn background worker subprocess (D4)
        atomic_write_json(
            status_path,
            {
                "job_id": job_id,
                "model_id": model_id,
                "template": model_data["template"],
                "state": "queued",
                "elapsed_s": 0.0,
                "updated_utc": utc_now_iso(),
                **meta,
            },
        )
        env = dict(os.environ)
        threads_str = str(int(self.config["threads"]))
        env["OMP_NUM_THREADS"] = threads_str
        env["OPENBLAS_NUM_THREADS"] = threads_str
        env["MKL_NUM_THREADS"] = threads_str

        with open(log_path, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                [sys.executable, "-m", "wakis.mcp_server.worker", rel_job_dir],
                cwd=str(self.root),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        pid_path.write_text(f"{proc.pid}\n", encoding="utf-8")
        self._procs[job_id] = proc

        if wait_s > 0:
            deadline = time.monotonic() + float(wait_s)
            while time.monotonic() < deadline:
                st = self.job_status(job_id)
                if st["state"] not in ("queued", "running"):
                    return {
                        "job_id": job_id,
                        "state": st["state"],
                        "preflight": pf_with_job,
                    }
                time.sleep(0.05)

        st_now = self.job_status(job_id)
        return {
            "job_id": job_id,
            "state": st_now["state"],
            "preflight": pf_with_job,
        }

    def get_job_log(self, job_id: str, max_lines: int | None = None) -> str:
        """Return sanitized log lines for `job_id`."""
        log_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "log.txt")
        if not log_path.is_file():
            return ""
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        sanitized = sanitize_text_paths(raw, self.root)
        if max_lines is not None:
            return "\n".join(sanitized.splitlines()[-max_lines:])
        return sanitized

    def job_status(self, job_id: str) -> dict[str, Any]:
        """
        Return the current status of `job_id`.

        If `state` is `queued` or `running` and the worker PID has exited
        without writing a terminal status, transitions to `failed` ("worker
        exited without writing results").
        """
        status_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "status.json")
        if not status_path.is_file():
            raise ValueError(f"Unknown job_id {job_id!r}.")
        with open(status_path, "r", encoding="utf-8") as fh:
            status = json.load(fh)

        if status.get("state") in ("queued", "running"):
            pid_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "pid")
            pid = 0
            if pid_path.is_file():
                with contextlib.suppress(ValueError, OSError):
                    pid = int(pid_path.read_text(encoding="utf-8").strip())
            alive = _is_pid_alive(pid, self._procs.get(job_id))
            if not alive:
                # Re-read status.json once in case the worker just finished writing it
                with open(status_path, "r", encoding="utf-8") as fh:
                    status = json.load(fh)
                if status.get("state") in ("queued", "running"):
                    status = _dead_worker_status(status)
                    atomic_write_json(status_path, status)

        log_tail = self.get_job_log(job_id, max_lines=20)
        elapsed_val = float(status["elapsed_s"]) if "elapsed_s" in status else 0.0
        result: dict[str, Any] = {
            "job_id": job_id,
            "state": status["state"],
            "elapsed_s": elapsed_val,
            "log_tail": log_tail,
        }
        for opt_key in ("n_steps", "stopped_by", "peak_rss_bytes", "error"):
            if opt_key in status and status[opt_key] is not None:
                result[opt_key] = status[opt_key]
        return result

    def list_jobs(self) -> list[dict[str, Any]]:
        """List all jobs in the workspace."""
        jobs_dir = ws_mod.resolve_inside(self.root, "jobs")
        if not jobs_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for child in sorted(jobs_dir.iterdir()):
            if not child.is_dir():
                continue
            sp = ws_mod.resolve_inside(self.root, "jobs", child.name, "status.json")
            if sp.is_file():
                out.append(self.job_status(child.name))
        return out

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """
        Terminate a running worker subprocess (`SIGTERM`, then `SIGKILL`) after
        verifying its PID and command line.
        """
        status_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "status.json")
        if not status_path.is_file():
            raise ValueError(f"Unknown job_id {job_id!r}.")
        with open(status_path, "r", encoding="utf-8") as fh:
            status = json.load(fh)

        if status.get("state") in ("queued", "running"):
            pid_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "pid")
            if pid_path.is_file():
                pid = int(pid_path.read_text(encoding="utf-8").strip())
                popen_obj = self._procs.get(job_id)
                if _is_pid_alive(pid, popen_obj) and _verify_worker_pid(pid, job_id):
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGTERM)
                    deadline = time.monotonic() + 1.0
                    while time.monotonic() < deadline and _is_pid_alive(pid, popen_obj):
                        time.sleep(0.05)
                    if _is_pid_alive(pid, popen_obj):
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(pid, signal.SIGKILL)
                        _is_pid_alive(pid, popen_obj)
            status["state"] = "cancelled"
            status["updated_utc"] = utc_now_iso()
            atomic_write_json(status_path, status)

        return self.job_status(job_id)

    def get_results(self, job_id: str, max_points: int = 101) -> dict[str, Any]:
        """
        Load `jobs/<job_id>/results.json` and decimate spectra to `max_points` (<= 1001).
        """
        if not _is_int_num(max_points) or not (1 <= int(max_points) <= 1001):
            raise ValueError("Parameter 'max_points' must be an int in [1, 1001].")
        results_path = ws_mod.resolve_inside(self.root, "jobs", job_id, "results.json")
        if not results_path.is_file():
            raise ValueError(f"No results found for job_id {job_id!r}.")
        with open(results_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)

        processed = _postprocess_results(raw)
        warnings_list = list(processed.get("warnings", []))
        if processed.get("stopped_by") == "step_budget" and (
            not warnings_list
            or not warnings_list[0].startswith("spectra not converged")
        ):
            ns = processed["n_steps"]
            tmpl_entry = reg_mod.REGISTRY.get(str(processed.get("template", "")))
            is_fixed = bool(
                getattr(tmpl_entry, "fixed_steps", False)
                or getattr(tmpl_entry, "runner", "simulation") != "simulation"
            )
            if is_fixed:
                warn_msg = (
                    f"spectra not converged: simulation was truncated at the step budget "
                    f"({ns} steps) before completing its scheduled time window."
                )
            else:
                ed = processed["energy_decay"]
                warn_msg = (
                    f"spectra not converged: energy did not decay to {ed:g} "
                    f"within the step budget ({ns} steps)."
                )
            warnings_list.insert(0, warn_msg)

        return {
            "job_id": job_id,
            "template": processed["template"],
            "metrics": processed["metrics"],
            "spectra": _decimate_spectra(processed["spectra"], int(max_points)),
            "stopped_by": processed["stopped_by"],
            "warnings": warnings_list,
            "files": processed["files"],
        }

    def render_plot(self, id: str, kind: str) -> dict[str, Any]:
        """
        Render plot `kind` (`mesh`, `s_parameters`, `impedance`, `spectra`) for
        model or job `id` into the workspace and return `{"path": rel_path}`.
        """
        if kind not in ("mesh", "s_parameters", "impedance", "spectra"):
            raise ValueError(
                f"Invalid plot kind {kind!r}: choose 'mesh', 's_parameters', 'impedance' or 'spectra'."
            )

        model_path = ws_mod.resolve_inside(self.root, "models", id, "model.json")
        job_status_path = ws_mod.resolve_inside(self.root, "jobs", id, "status.json")
        is_model = model_path.is_file()
        is_job = job_status_path.is_file()
        if not is_model and not is_job:
            raise ValueError(f"Unknown model or job id {id!r}.")

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        from .. import figstyle
        from ..templates import analysis

        if kind == "mesh":
            if is_model:
                mdata = self._load_model(id)
                plot_path = ws_mod.resolve_inside(
                    self.root, "models", id, "plots", "mesh.png"
                )
                rel_path = f"models/{id}/plots/mesh.png"
            else:
                jm_path = ws_mod.resolve_inside(self.root, "jobs", id, "model.json")
                with open(jm_path, "r", encoding="utf-8") as fh:
                    mdata = json.load(fh)
                plot_path = ws_mod.resolve_inside(
                    self.root, "jobs", id, "plots", "mesh.png"
                )
                rel_path = f"jobs/{id}/plots/mesh.png"

            axes_mm = [np.asarray(ax, dtype=float) * 1e3 for ax in mdata["axes_m"]]
            x_mm, y_mm, z_mm = axes_mm
            n_pml = int(mdata["n_pml"])
            bc_low = mdata["bc_low"]
            bc_high = mdata["bc_high"]

            with contextlib.redirect_stdout(sys.stderr), figstyle.apply_style():
                fig, (ax_xz, ax_yz) = figstyle.new_figure(
                    ncols=2, nrows=1, width_in=7.0, height_in=3.1
                )
                panels = (
                    (ax_xz, x_mm, 0, "x [mm]", "x-z mesh"),
                    (ax_yz, y_mm, 1, "y [mm]", "y-z mesh"),
                )
                for ax, u_mm, u_idx, xlabel, title in panels:
                    for u_val in u_mm:
                        ax.axvline(
                            float(u_val),
                            color="#94a3b8",
                            lw=0.45,
                            alpha=0.65,
                        )
                    for z_val in z_mm:
                        ax.axhline(
                            float(z_val),
                            color="#94a3b8",
                            lw=0.45,
                            alpha=0.65,
                        )
                    if bc_low[u_idx] == "cpml" and len(u_mm) > n_pml:
                        ax.axvspan(
                            float(u_mm[0]),
                            float(u_mm[n_pml]),
                            color="#cbd5e1",
                            alpha=0.45,
                            label="CPML",
                        )
                    if bc_high[u_idx] == "cpml" and len(u_mm) > n_pml:
                        ax.axvspan(
                            float(u_mm[-1 - n_pml]),
                            float(u_mm[-1]),
                            color="#cbd5e1",
                            alpha=0.45,
                        )
                    if bc_low[2] == "cpml" and len(z_mm) > n_pml:
                        ax.axhspan(
                            float(z_mm[0]),
                            float(z_mm[n_pml]),
                            color="#cbd5e1",
                            alpha=0.45,
                        )
                    if bc_high[2] == "cpml" and len(z_mm) > n_pml:
                        ax.axhspan(
                            float(z_mm[-1 - n_pml]),
                            float(z_mm[-1]),
                            color="#cbd5e1",
                            alpha=0.45,
                        )
                    for st_item in mdata["structures"]:
                        c_u = float(st_item["center_m"][u_idx]) * 1e3
                        c_z = float(st_item["center_m"][2]) * 1e3
                        s_u = float(st_item["size_m"][u_idx]) * 1e3
                        s_z = float(st_item["size_m"][2]) * 1e3
                        is_pec = st_item["material"] == "pec"
                        edge_col = "#D55E00" if is_pec else "#0072B2"
                        if s_u == 0.0 or s_z == 0.0:
                            ax.plot(
                                [c_u - s_u / 2.0, c_u + s_u / 2.0],
                                [c_z - s_z / 2.0, c_z + s_z / 2.0],
                                color=edge_col,
                                lw=2.0,
                            )
                        else:
                            rect = Rectangle(
                                (c_u - s_u / 2.0, c_z - s_z / 2.0),
                                s_u,
                                s_z,
                                facecolor=edge_col if not is_pec else "none",
                                alpha=0.25 if not is_pec else 1.0,
                                edgecolor=edge_col,
                                lw=1.5,
                            )
                            ax.add_patch(rect)
                    ax.set(
                        xlabel=xlabel,
                        ylabel="z [mm]",
                        title=title,
                        xlim=(float(u_mm[0]), float(u_mm[-1])),
                        ylim=(float(z_mm[0]), float(z_mm[-1])),
                    )
                figstyle.save(fig, plot_path, close=True)
                plt.close(fig)
            return {"path": rel_path}

        if not is_job:
            raise ValueError(
                f"Plot kind {kind!r} requires a completed job_id, got model_id {id!r}."
            )
        npz_path = ws_mod.resolve_inside(self.root, "jobs", id, "results.npz")
        jm_path = ws_mod.resolve_inside(self.root, "jobs", id, "model.json")
        plot_path = ws_mod.resolve_inside(self.root, "jobs", id, "plots", f"{kind}.png")
        rel_path = f"jobs/{id}/plots/{kind}.png"
        if not npz_path.is_file() or not jm_path.is_file():
            raise ValueError(f"Results not found for job_id {id!r}.")

        with open(jm_path, "r", encoding="utf-8") as fh:
            mdata = json.load(fh)

        with np.load(npz_path) as npz:
            if "f_hz" not in npz.files:
                raise ValueError(
                    f"Job {id!r} ({mdata['template']}) has no frequency-domain results to plot; "
                    "use get_results for its scalar metrics."
                )
            f_hz = np.asarray(npz["f_hz"], dtype=float)
            keys = set(npz.files)
            with contextlib.redirect_stdout(sys.stderr), figstyle.apply_style():
                if kind == "s_parameters":
                    if "S11" not in keys:
                        raise ValueError(
                            f"Job {id!r} ({mdata['template']}) has no S-parameter data."
                        )
                    s_curves: dict[str, Any] = {"S11": npz["S11"]}
                    if "S21" in keys:
                        s_curves["S21"] = npz["S21"]
                    fig, _ = analysis.plot_s_parameters(f_hz, s_curves)
                elif kind == "impedance":
                    if "Zin" not in keys and "Z" not in keys:
                        raise ValueError(
                            f"Job {id!r} ({mdata['template']}) has no lumped-port impedance data."
                        )
                    z_arr = npz["Zin"] if "Zin" in keys else npz["Z"]
                    z0 = float(mdata["parameters"].get("z0", 0.0))
                    fig, _ = analysis.plot_impedance(f_hz, z_arr, z0=z0)
                else:
                    entry = reg_mod.REGISTRY.get(str(mdata.get("template", "")))
                    spec_curves_decl = (
                        getattr(entry, "spectra_curves", None)
                        if entry is not None
                        else None
                    )
                    spec_ylabel_decl = (
                        getattr(entry, "spectra_ylabel", None)
                        if entry is not None
                        else None
                    )
                    if spec_curves_decl:
                        spec_curves: dict[str, Any] = {}
                        for item in spec_curves_decl:
                            k_npz, lbl = (
                                item if isinstance(item, tuple) else (item, item)
                            )
                            if k_npz in keys:
                                spec_curves[lbl] = npz[k_npz]
                        if not spec_curves:
                            raise ValueError(
                                f"Job {id!r} ({mdata['template']}) has no declared spectra in results.npz."
                            )
                        ylabel = str(spec_ylabel_decl or "Spectrum")
                    elif "R" in keys and "T" in keys:
                        spec_curves = {
                            "R": npz["R"],
                            "T": npz["T"],
                            "R+T": npz["R_plus_T"],
                        }
                        ylabel = "Power fraction"
                    elif "transmission" in keys:
                        spec_curves = {"T": npz["transmission"]}
                        ylabel = "Power fraction"
                    elif "spectrum" in keys:
                        spec_curves = {"|E(f)|": npz["spectrum"]}
                        ylabel = "Normalized |E(f)| [-]"
                    else:
                        raise ValueError(
                            f"Job {id!r} ({mdata['template']}) has no plottable spectra on its frequency axis."
                        )
                    fig, _ = analysis.plot_spectra(f_hz, spec_curves, ylabel=ylabel)
                figstyle.save(fig, plot_path, close=True)
                plt.close(fig)

        return {"path": rel_path}
