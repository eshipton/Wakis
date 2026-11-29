# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Isolated background worker subprocess for Wakis MCP jobs (`python -m wakis.mcp_server.worker <job_dir>`).

Execution order (§4.3):
1. Stdlib only: read `job.json` and `model.json`, set `resource.RLIMIT_CPU` to
   `local_max_wall_s * threads + CPU_MARGIN_S` (5 s margin), start the 0.2 s
   peak-RSS and wall-time watchdog thread, and write `status.json` (`running`).
2. Import Wakis, rebuild the `Simulation` from `model.json` through the
   template registry (never deserializing arbitrary objects), run with
   `max_time = min(default_max_time, max_steps * dt)`, extract results, write
   `results.npz`, `.s1p` (for 1-port lumped-port templates only), and
   `results.json`, then write `status.json` (`done`).
"""

from __future__ import annotations

import datetime
import json
import math
import os
import resource
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

CPU_MARGIN_S: int = 5
WATCHDOG_INTERVAL_S: float = 0.2


def _utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def get_peak_rss_bytes() -> int:
    """Return peak resident set size [bytes] of the current process."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(ru)
    # Linux and BSD report ru_maxrss in KiB
    return int(ru * 1024)


def _atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _set_cpu_rlimit(local_max_wall_s: float, threads: int) -> int:
    """Lower priority (`os.nice(10)`) and set `RLIMIT_CPU` to `ceil(local_max_wall_s * threads) + CPU_MARGIN_S`."""
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass
    soft_target = math.ceil(local_max_wall_s * max(1, threads)) + CPU_MARGIN_S
    try:
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard != resource.RLIM_INFINITY and hard > 0:
            soft_target = min(soft_target, int(hard))
        resource.setrlimit(resource.RLIMIT_CPU, (soft_target, hard))
    except (ValueError, OSError):
        pass
    return soft_target


def _watchdog_loop(
    status_path: Path,
    base_meta: dict[str, Any],
    local_memory_bytes: float,
    local_max_wall_s: float,
    t0: float,
    stop_event: threading.Event,
    ready_event: threading.Event,
    sampled_event: threading.Event,
) -> None:
    """Poll peak RSS and elapsed wall time every 0.2 s; exit(3) on breach."""
    ready_event.wait()
    while not stop_event.is_set():
        peak_rss = get_peak_rss_bytes()
        elapsed = time.monotonic() - t0
        if peak_rss > local_memory_bytes:
            msg = (
                f"Peak RSS {peak_rss} B exceeded local_memory_bytes "
                f"limit {int(local_memory_bytes)} B."
            )
            print(f"watchdog memory_limit: {msg}", file=sys.stderr, flush=True)
            try:
                _atomic_write_json(
                    status_path,
                    {
                        **base_meta,
                        "state": "memory_limit",
                        "elapsed_s": float(elapsed),
                        "peak_rss_bytes": int(peak_rss),
                        "error": msg,
                        "updated_utc": _utc_now_iso(),
                    },
                )
            finally:
                os._exit(3)
        if elapsed > local_max_wall_s:
            msg = (
                f"Wall time {elapsed:.2f} s exceeded local_max_wall_s "
                f"limit {local_max_wall_s:.2f} s."
            )
            print(f"watchdog time_limit: {msg}", file=sys.stderr, flush=True)
            try:
                _atomic_write_json(
                    status_path,
                    {
                        **base_meta,
                        "state": "time_limit",
                        "elapsed_s": float(elapsed),
                        "peak_rss_bytes": int(peak_rss),
                        "error": msg,
                        "updated_utc": _utc_now_iso(),
                    },
                )
            finally:
                os._exit(3)
        sampled_event.set()
        stop_event.wait(WATCHDOG_INTERVAL_S)


def _start_watchdog(
    status_path: Path,
    base_meta: dict[str, Any],
    local_memory_bytes: float,
    local_max_wall_s: float,
    t0: float,
    stop_event: threading.Event,
    ready_event: threading.Event,
    sampled_event: threading.Event,
) -> threading.Thread | None:
    """Start and return the daemon watchdog thread."""
    thread = threading.Thread(
        target=_watchdog_loop,
        args=(
            status_path,
            base_meta,
            local_memory_bytes,
            local_max_wall_s,
            t0,
            stop_event,
            ready_event,
            sampled_event,
        ),
        daemon=True,
        name="wakis-mcp-watchdog",
    )
    thread.start()
    return thread


def _compute_max_time(default_max_time: float, dt: float, max_steps: int) -> float:
    """Return `min(default_max_time, max_steps * dt)` for `Simulation.run`."""
    budget_time = float(max_steps) * float(dt) * (1.0 - 1e-12)
    return min(float(default_max_time), budget_time)


def _analyze_simulation(
    template: str,
    sim: Any,
    model_data: dict[str, Any],
    job_dir: Path,
    rel_job_dir: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """
    Extract template metrics and full spectra, write `results.npz` and
    (for 1-port lumped-port templates) `port1.s1p`.
    """
    import numpy as np

    from ..sparameters import write_touchstone
    from ..templates.analysis import to_db
    from ..templates.antennas import dipole_results, patch_results
    from ..templates.periodic import reflection_transmission
    from ..templates.waveguides import slab_results, waveguide_s_parameters
    from .core import _sanitize_value

    f_hz = np.asarray(sim.frequencies, dtype=float)
    npz_path = job_dir / "results.npz"
    files_dict: dict[str, str] = {"npz": f"{rel_job_dir}/results.npz"}

    def _complex_s_curve(arr: np.ndarray) -> dict[str, list[float]]:
        arr_c = np.asarray(arr, dtype=complex)
        return {
            "re": [float(v) for v in np.real(arr_c)],
            "im": [float(v) for v in np.imag(arr_c)],
            "db": [float(v) for v in to_db(arr_c)],
        }

    def _complex_z_curve(arr: np.ndarray) -> dict[str, list[float]]:
        arr_c = np.asarray(arr, dtype=complex)
        return {
            "re": [float(v) for v in np.real(arr_c)],
            "im": [float(v) for v in np.imag(arr_c)],
        }

    if template == "rectangular_waveguide":
        s11, s21 = waveguide_s_parameters(sim)
        pb = np.abs(s11) ** 2 + np.abs(s21) ** 2
        metrics = {
            "max_abs_s11": float(np.max(np.abs(s11))),
            "min_abs_s21": float(np.min(np.abs(s21))),
            "max_abs_s21": float(np.max(np.abs(s21))),
            "power_balance_min": float(np.min(pb)),
            "power_balance_max": float(np.max(pb)),
        }
        spectra = {
            "f_hz": [float(v) for v in f_hz],
            "S11": _complex_s_curve(s11),
            "S21": _complex_s_curve(s21),
        }
        np.savez(npz_path, f_hz=f_hz, S11=s11, S21=s21, power_balance=pb)
    elif template == "slab_waveguide":
        res = slab_results(sim)
        trans = np.asarray(res["transmission"], dtype=float)
        neff = np.asarray(res["neff"], dtype=float)
        neff_modes = np.asarray(res["neff_modes"], dtype=float)
        mid = f_hz.size // 2
        metrics = {
            "min_transmission": float(np.nanmin(trans)),
            "max_transmission": float(np.nanmax(trans)),
            "neff_center": float(neff[mid]),
            "neff_modes_center": float(neff_modes[mid]),
        }
        spectra = {
            "f_hz": [float(v) for v in f_hz],
            "transmission": [float(v) for v in trans],
            "neff": [float(v) for v in neff],
            "neff_modes": [
                float(v) if math.isfinite(float(v)) else None for v in neff_modes
            ],
        }
        np.savez(
            npz_path,
            f_hz=f_hz,
            transmission=trans,
            neff=neff,
            neff_modes=neff_modes,
        )
    elif template in ("patch_antenna", "dipole_antenna"):
        raw_metrics = (
            patch_results(sim) if template == "patch_antenna" else dipole_results(sim)
        )
        metrics = _sanitize_value(raw_metrics)
        s11 = np.asarray(sim.s11(f_hz), dtype=complex)
        zin = np.asarray(sim.input_impedance(f_hz), dtype=complex)
        spectra = {
            "f_hz": [float(v) for v in f_hz],
            "S11": _complex_s_curve(s11),
            "Zin": _complex_z_curve(zin),
        }
        np.savez(npz_path, f_hz=f_hz, S11=s11, Zin=zin)
        s1p_name = "port1.s1p"
        s1p_path = job_dir / s1p_name
        z0 = float(model_data["parameters"]["z0"])
        write_touchstone(
            str(s1p_path),
            f_hz,
            s11,
            z0=z0,
            comment=f"Wakis MCP {template} ({model_data['model_id']})",
        )
        files_dict["touchstone"] = f"{rel_job_dir}/{s1p_name}"
    elif template in ("dielectric_slab_cell", "patch_array_cell"):
        r_spec, t_spec = reflection_transmission(sim)
        r_arr = np.asarray(r_spec, dtype=float)
        t_arr = np.asarray(t_spec, dtype=float)
        rt_arr = r_arr + t_arr
        metrics = {
            "min_R": float(np.min(r_arr)),
            "max_R": float(np.max(r_arr)),
            "min_T": float(np.min(t_arr)),
            "max_T": float(np.max(t_arr)),
            "power_balance_min": float(np.min(rt_arr)),
            "power_balance_max": float(np.max(rt_arr)),
        }
        spectra = {
            "f_hz": [float(v) for v in f_hz],
            "R": [float(v) for v in r_arr],
            "T": [float(v) for v in t_arr],
            "R_plus_T": [float(v) for v in rt_arr],
        }
        np.savez(npz_path, f_hz=f_hz, R=r_arr, T=t_arr, R_plus_T=rt_arr)
    elif template == "space_charge_wave_bloch_2d":
        from ..templates.tutorial_cases_c import space_charge_wave_results

        res = space_charge_wave_results(sim)
        spectra = _sanitize_value(res["spectra"])
        metrics = _sanitize_value({k: v for k, v in res.items() if k != "spectra"})
        np.savez(
            npz_path,
            f_hz=np.asarray(spectra["f_hz"], dtype=float),
            spectrum=np.asarray(spectra["spectrum"], dtype=float),
        )
    elif template == "sws_beam_wake_2d":
        from ..templates.tutorial_cases_c import sws_wake_results

        res = sws_wake_results(sim)
        spectra = _sanitize_value(res["spectra"])
        metrics = _sanitize_value({k: v for k, v in res.items() if k != "spectra"})
        z_complex = np.asarray(spectra["Z"]["re"], dtype=float) + 1j * np.asarray(
            spectra["Z"]["im"], dtype=float
        )
        np.savez(
            npz_path,
            f_hz=np.asarray(spectra["f_hz"], dtype=float),
            Zin=z_complex,
            Z=z_complex,
            s_m=np.asarray(spectra["s_m"], dtype=float),
            WP=np.asarray(spectra["WP"], dtype=float),
            lambdas=np.asarray(spectra["lambdas"], dtype=float),
            lambdaf_abs=np.asarray(spectra["lambdaf_abs"], dtype=float),
        )
    elif template == "adjoint_bend_gradient_2d":
        from ..templates.tutorial_cases_c import adjoint_bend_results

        res = adjoint_bend_results(sim)
        spectra = _sanitize_value(res["spectra"])
        metrics = _sanitize_value({k: v for k, v in res.items() if k != "spectra"})
        grad_arr = (
            np.asarray(sim.gradient, dtype=float)
            if getattr(sim, "gradient", None) is not None
            else np.asarray(spectra["gradient_flat"], dtype=float)
        )
        np.savez(
            npz_path,
            f_hz=np.asarray(spectra["f_hz"], dtype=float),
            spectrum=np.asarray(spectra["spectrum"], dtype=float),
            gradient=grad_arr,
            gradient_flat=np.asarray(spectra["gradient_flat"], dtype=float),
        )
    else:
        from .registry import get_template_entry

        entry = get_template_entry(template)
        raw = entry.analyzer(sim)
        if isinstance(raw, dict) and "npz" in raw:
            metrics = _sanitize_value(raw["metrics"])
            spectra = _sanitize_value(raw["spectra"])
            np.savez(npz_path, **raw["npz"])
        elif isinstance(raw, dict) and "metrics" in raw:
            metrics = _sanitize_value(raw["metrics"])
            spectra = {"f_hz": [float(v) for v in f_hz]}
            npz_arrays: dict[str, Any] = {"f_hz": f_hz}
            for key, arr in raw.get("spectra", {}).items():
                arr_np = np.asarray(arr)
                npz_arrays[key] = arr_np
                if np.iscomplexobj(arr_np):
                    spectra[key] = _complex_s_curve(arr_np)
                else:
                    spectra[key] = [
                        float(v) if math.isfinite(float(v)) else None
                        for v in np.asarray(arr_np, dtype=float)
                    ]
            np.savez(npz_path, **npz_arrays)
        else:
            raise ValueError(f"Unsupported template {template!r}.")

    return metrics, spectra, files_dict


def run_worker(job_dir_arg: str | Path) -> int:
    """Execute the simulation job in `job_dir_arg`."""
    t0 = time.monotonic()
    job_dir = Path(job_dir_arg).resolve(strict=False)
    job_json_path = job_dir / "job.json"
    model_json_path = job_dir / "model.json"
    status_path = job_dir / "status.json"

    if not job_json_path.is_file() or not model_json_path.is_file():
        print("worker error: missing job.json or model.json", file=sys.stderr)
        return 2

    with open(job_json_path, "r", encoding="utf-8") as fh:
        job_data = json.load(fh)
    with open(model_json_path, "r", encoding="utf-8") as fh:
        model_data = json.load(fh)

    job_id = str(job_data["job_id"])
    rel_job_dir = f"jobs/{job_id}"
    budget = job_data["budget"]
    local_memory_bytes = float(budget["local_memory_bytes"])
    local_max_steps = int(budget["local_max_steps"])
    local_max_wall_s = float(budget["local_max_wall_s"])
    threads = int(budget["threads"])

    base_meta = {
        "job_id": job_id,
        "model_id": str(model_data["model_id"]),
        "template": str(model_data["template"]),
        "wakis_version": job_data.get("wakis_version"),
        "git_sha": job_data.get("git_sha"),
    }

    # 1. Set RLIMIT_CPU first (stdlib only)
    _set_cpu_rlimit(local_max_wall_s, threads)

    # 2. Start watchdog thread
    stop_event = threading.Event()
    ready_event = threading.Event()
    sampled_event = threading.Event()
    worker_mod = sys.modules.get("wakis.mcp_server.worker", sys.modules[__name__])
    start_fn = getattr(worker_mod, "_start_watchdog", _start_watchdog)
    watchdog_thread = start_fn(
        status_path,
        base_meta,
        local_memory_bytes,
        local_max_wall_s,
        t0,
        stop_event,
        ready_event,
        sampled_event,
    )

    # 3. Write status `running` and signal watchdog
    _atomic_write_json(
        status_path,
        {
            **base_meta,
            "state": "running",
            "elapsed_s": float(time.monotonic() - t0),
            "peak_rss_bytes": int(get_peak_rss_bytes()),
            "updated_utc": _utc_now_iso(),
        },
    )
    ready_event.set()
    if watchdog_thread is not None:
        sampled_event.wait(timeout=0.5)

    try:
        # 4. Import Wakis and rebuild Simulation via the registry
        import numpy as np
        from scipy.constants import c as c_light

        from .registry import get_template_entry, validate_parameters

        template_name = str(model_data["template"])
        entry = get_template_entry(template_name)
        _, call_kwargs = validate_parameters(
            template_name,
            model_data.get("parameters", {}),
            allow_gpu=bool(budget.get("allow_gpu", False)),
        )

        sim = entry.builder(**call_kwargs)
        runner = str(getattr(entry, "runner", model_data.get("runner", "simulation")))
        effective_max_steps = int(job_data.get("max_steps", local_max_steps))
        energy_decay = float(job_data["energy_decay"])
        reference = bool(job_data["reference"])

        if runner == "simulation":
            sim.build()

            diagonal = float(
                np.linalg.norm(
                    [
                        sim.grid.xmax - sim.grid.xmin,
                        sim.grid.ymax - sim.grid.ymin,
                        sim.grid.zmax - sim.grid.zmin,
                    ]
                )
            )
            default_max_time = float(sim.pulse.end_time + 300.0 * diagonal / c_light)
            max_time = _compute_max_time(
                default_max_time, float(sim.solver.dt), effective_max_steps
            )

            sim.run(
                energy_decay=energy_decay,
                max_time=max_time,
                reference=reference,
            )

            n_steps = int(sim.n_steps)
            default_nt = int(np.ceil(default_max_time / float(sim.solver.dt)))
            legacy_stopped_by = (
                "step_budget"
                if (
                    n_steps >= sim.Nt_max
                    and sim.Nt_max <= effective_max_steps < default_nt
                )
                or n_steps >= effective_max_steps
                else "energy_decay"
            )
            stopped_by = str(getattr(sim, "stopped_by", legacy_stopped_by))
        elif runner in ("linearized_beam", "wake", "adjoint"):
            default_nt = int(sim.max_steps_default)
            sim.run(
                max_steps=effective_max_steps,
                energy_decay=energy_decay,
                reference=reference,
            )
            n_steps = int(sim.n_steps)
            fallback_stopped_by = (
                "step_budget"
                if effective_max_steps < default_nt and n_steps >= effective_max_steps
                else "fixed_steps"
            )
            stopped_by = str(getattr(sim, "stopped_by", fallback_stopped_by))
            if effective_max_steps < default_nt and n_steps >= effective_max_steps:
                stopped_by = "step_budget"
            sim.stopped_by = stopped_by
        else:
            raise ValueError(
                f"Unsupported runner {runner!r} for template {template_name!r}."
            )

        metrics, spectra, files_dict = _analyze_simulation(
            template_name, sim, model_data, job_dir, rel_job_dir
        )

        warnings_list: list[str] = []
        if stopped_by == "step_budget":
            if getattr(entry, "fixed_steps", False) or runner != "simulation":
                warnings_list.append(
                    f"spectra not converged: simulation was truncated at the step budget "
                    f"({n_steps} steps) before completing its scheduled time window."
                )
            else:
                warnings_list.append(
                    f"spectra not converged: energy did not decay to {energy_decay:g} "
                    f"within the step budget ({n_steps} steps)."
                )
        for w in model_data.get("warnings", ()):
            warnings_list.append(str(w))

        elapsed = float(time.monotonic() - t0)
        peak_rss = int(get_peak_rss_bytes())

        results_payload = {
            **base_meta,
            "stopped_by": stopped_by,
            "n_steps": n_steps,
            "elapsed_s": elapsed,
            "peak_rss_bytes": peak_rss,
            "energy_decay": energy_decay,
            "metrics": metrics,
            "spectra": spectra,
            "warnings": warnings_list,
            "files": files_dict,
            "completed_utc": _utc_now_iso(),
        }
        _atomic_write_json(job_dir / "results.json", results_payload)

        # Ensure watchdog samples peak RSS after the run if active
        if watchdog_thread is not None:
            sampled_event.clear()
            sampled_event.wait(timeout=0.3)

        stop_event.set()
        _atomic_write_json(
            status_path,
            {
                **base_meta,
                "state": "done",
                "elapsed_s": float(time.monotonic() - t0),
                "n_steps": n_steps,
                "stopped_by": stopped_by,
                "peak_rss_bytes": int(get_peak_rss_bytes()),
                "updated_utc": _utc_now_iso(),
            },
        )
        print(
            f"worker done: job_id={job_id} n_steps={n_steps} "
            f"stopped_by={stopped_by} peak_rss_bytes={peak_rss}",
            flush=True,
        )
        return 0

    except MemoryError as exc:
        stop_event.set()
        peak_rss = int(get_peak_rss_bytes())
        msg = f"MemoryError: {type(exc).__name__}"
        _atomic_write_json(
            status_path,
            {
                **base_meta,
                "state": "memory_limit",
                "elapsed_s": float(time.monotonic() - t0),
                "peak_rss_bytes": peak_rss,
                "error": msg,
                "updated_utc": _utc_now_iso(),
            },
        )
        return 3

    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        KeyError,
        ArithmeticError,
        LookupError,
    ) as exc:
        stop_event.set()
        traceback.print_exc(file=sys.stderr)
        peak_rss = int(get_peak_rss_bytes())
        # Sanitize message so no absolute filesystem path leaks into status.json
        raw_msg = str(exc).splitlines()[0] if str(exc) else ""
        root_str = str(job_dir.parent.parent)
        clean_msg = raw_msg.replace(root_str + "/", "").replace(root_str, ".")
        err_summary = (
            f"{type(exc).__name__}: {clean_msg}" if clean_msg else type(exc).__name__
        )
        _atomic_write_json(
            status_path,
            {
                **base_meta,
                "state": "failed",
                "elapsed_s": float(time.monotonic() - t0),
                "peak_rss_bytes": peak_rss,
                "error": err_summary,
                "updated_utc": _utc_now_iso(),
            },
        )
        return 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(
            "Usage: python -m wakis.mcp_server.worker <job_dir>",
            file=sys.stderr,
        )
        return 2
    return run_worker(args[0])


if __name__ == "__main__":
    raise SystemExit(main())
