# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Validation tests for `wakis.mcp_server` (Brief W5-4, C1-C15).
"""

from __future__ import annotations

import getpass
import importlib.util
import inspect
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from wakis.estimate import estimate as estimate_resources
from wakis.mcp_server import (
    DEFAULT_CONFIG,
    REGISTRY,
    WakisMCPCore,
    describe_template,
    list_templates,
    resolve_inside,
)
from wakis.mcp_server.server import (
    TOOL_NAMES,
    create_server,
    extract_plot_result,
    unpack_tool_result,
)
from wakis.mcp_server.workspace import validate_id
from wakis.solverFIT3D import SolverFIT3D
from wakis.templates import (
    rectangular_waveguide,
    slab_waveguide,
    waveguide_s_parameters,
)


# ------------------------------------------------------------------ C1-C3, C5
def test_c1_registry(tmp_path: Path) -> None:
    """
    C1 registry: the six templates of D1 are present (extensions may add more); `describe_template` lists
    every builder parameter; for each template the defaults filled by
    `build_model` equal `inspect.signature` defaults.
    """
    expected_names = {
        "rectangular_waveguide",
        "slab_waveguide",
        "patch_antenna",
        "dipole_antenna",
        "dielectric_slab_cell",
        "patch_array_cell",
    }
    templates = list_templates()
    listed_names = {t["name"] for t in templates}
    print(f"C1 templates={sorted(listed_names)}")
    assert expected_names <= listed_names
    assert expected_names <= set(REGISTRY.keys())
    assert listed_names == set(REGISTRY.keys())
    assert len(templates) >= 6

    core = WakisMCPCore(workspace=tmp_path / "ws")
    for name, entry in REGISTRY.items():
        desc = describe_template(name)
        assert desc["name"] == name
        assert desc["summary"]
        # Original templates are documented in docs/templates.md, tutorial-derived ones in
        # their docs/mcp.md section; either way the referenced file must exist.
        doc_file = desc["validated_in"].split("#", 1)[0]
        assert doc_file in ("docs/templates.md", "docs/mcp.md")
        assert (Path(__file__).resolve().parents[1] / doc_file).is_file()

        sig = inspect.signature(entry.builder)
        sig_params = {
            k: (None if p.default is inspect.Parameter.empty else p.default)
            for k, p in sig.parameters.items()
            if p.kind
            not in (
                inspect.Parameter.VAR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
        }
        desc_param_names = [p["name"] for p in desc["parameters"]]
        assert desc_param_names == list(sig_params.keys())

        built = core.build_model(name, {})
        print(
            f"C1 {name}: params={len(sig_params)}, cells={built['mesh']['cells']}, "
            f"dt_s={built['mesh']['dt_s']:.6e}"
        )
        for p_name, p_default in sig_params.items():
            assert p_name in built["parameters"]
            if p_default is None:
                assert built["parameters"][p_name] is None
            elif isinstance(p_default, float):
                assert built["parameters"][p_name] == pytest.approx(
                    p_default, rel=1e-12
                )
            else:
                assert built["parameters"][p_name] == p_default


def test_c2_validation(tmp_path: Path) -> None:
    """
    C2 validation refuses: unknown parameter, `use_gpu=True` (`allow_gpu`
    false), `dtype`, a list value, NaN/inf, a string material not in the
    library, `n_freqs=5000`; accepts `substrate="fr4"`. Mutation MU6.
    """
    core = WakisMCPCore(workspace=tmp_path / "ws")

    invalid_cases = [
        ("unknown_param", "rectangular_waveguide", {"unknown_xyz": 1.0}),
        ("use_gpu", "rectangular_waveguide", {"use_gpu": True}),
        ("dtype", "rectangular_waveguide", {"dtype": "float32"}),
        ("list_value", "rectangular_waveguide", {"a": [0.02, 0.01]}),
        ("nan_value", "rectangular_waveguide", {"a": float("nan")}),
        ("inf_value", "rectangular_waveguide", {"a": float("inf")}),
        ("bad_material", "patch_antenna", {"substrate": "unobtanium"}),
        ("n_freqs_too_large", "rectangular_waveguide", {"n_freqs": 5000}),
    ]
    for label, tmpl, params in invalid_cases:
        with pytest.raises(ValueError) as exc_info:
            core.build_model(tmpl, params)
        print(f"C2 refused {label}: {exc_info.value}")

    model = core.build_model("patch_antenna", {"substrate": "fr4"})
    print(f"C2 accepted substrate='fr4': model_id={model['model_id']}")
    assert model["parameters"]["substrate"] == "fr4"


def test_c3_mesh_without_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    C3 mesh without allocation: for `rectangular_waveguide()` and
    `slab_waveguide()` (2D), `build_model`'s cells and dt equal those of
    `sim.build()` (`grid.Nx*Ny*Nz`, `solver.dt`, rtol 1e-12) computed in the
    test; and `build_model` does not create a solver.
    """
    core = WakisMCPCore(workspace=tmp_path / "ws")

    # Compute reference values using sim.build() in the test first
    refs = {}
    for name, fn in (
        ("rectangular_waveguide", rectangular_waveguide),
        ("slab_waveguide", slab_waveguide),
    ):
        sim = fn()
        sim.build()
        refs[name] = (
            [int(sim.grid.Nx - 1), int(sim.grid.Ny - 1), int(sim.grid.Nz - 1)],
            int((sim.grid.Nx - 1) * (sim.grid.Ny - 1) * (sim.grid.Nz - 1)),
            float(sim.solver.dt),
        )

    # Monkeypatch SolverFIT3D.__init__ to raise if called during build_model
    def _forbid_solver(*args, **kwargs):
        raise RuntimeError("SolverFIT3D.__init__ must not be called in build_model")

    monkeypatch.setattr(SolverFIT3D, "__init__", _forbid_solver)

    for name, (ref_cells, ref_n_cells, ref_dt) in refs.items():
        built = core.build_model(name, {})
        mesh = built["mesh"]
        print(
            f"C3 {name}: mesh_cells={mesh['cells']} vs ref={ref_cells}, "
            f"dt_s={mesh['dt_s']:.12e} vs ref={ref_dt:.12e}"
        )
        assert mesh["cells"] == ref_cells
        assert mesh["n_cells"] == ref_n_cells
        np.testing.assert_allclose(mesh["dt_s"], ref_dt, rtol=1e-12)


def test_c5_sandbox(tmp_path: Path) -> None:
    """
    C5 sandbox: ids `"../x"`, `"a/b"`, `"/etc"`, `"x\\x00"`, `"A"`, 65-char,
    `".."` refused by every id-taking tool; a job folder replaced by a symlink
    to a directory outside the workspace (containing a valid-looking
    `results.json`) is refused by `get_results`/`job_status`/`render_plot`;
    nothing outside the workspace is created. Mutations MU3, MU4, MU5.
    """
    ws_dir = tmp_path / "ws"
    outside_dir = tmp_path / "outside_target"
    outside_dir.mkdir(parents=True, exist_ok=True)
    for fname, payload in (
        ("status.json", {"state": "done", "elapsed_s": 0.1}),
        (
            "results.json",
            {
                "template": "rectangular_waveguide",
                "metrics": {},
                "spectra": {"f_hz": [1e9]},
                "stopped_by": "energy_decay",
                "warnings": [],
                "files": {},
            },
        ),
        ("model.json", {"model_id": "x", "template": "rectangular_waveguide"}),
    ):
        (outside_dir / fname).write_text(json.dumps(payload), encoding="utf-8")

    core = WakisMCPCore(workspace=ws_dir)

    # Place a decoy file at `<ws_dir>/x/status.json` so plain join of
    # `jobs/../x/status.json` would find a file if `resolve_inside` were a
    # plain join (MU3).
    decoy_dir = ws_dir / "x"
    decoy_dir.mkdir(parents=True, exist_ok=True)
    (decoy_dir / "status.json").write_text(
        json.dumps({"state": "done", "elapsed_s": 0.1}), encoding="utf-8"
    )
    (decoy_dir / "results.json").write_text(
        json.dumps({"template": "rectangular_waveguide"}), encoding="utf-8"
    )
    (decoy_dir / "model.json").write_text(
        json.dumps(
            {
                "model_id": "x",
                "template": "rectangular_waveguide",
                "mesh": {"n_cells": 10, "max_steps_default": 10},
                "cpml": True,
                "parameters": {},
            }
        ),
        encoding="utf-8",
    )

    parent_before = set(os.listdir(tmp_path))

    bad_ids = [
        "../x",
        "a/b",
        "/etc",
        "x\x00",
        "A",
        "a" * 65,
        "..",
    ]
    for bad_id in bad_ids:
        with pytest.raises(ValueError):
            resolve_inside(ws_dir, "jobs", bad_id, "status.json")
        with pytest.raises(ValueError):
            core.build_model("rectangular_waveguide", {}, name=bad_id)
        with pytest.raises(ValueError):
            core.preflight(bad_id)
        with pytest.raises(ValueError):
            core.run(bad_id)
        with pytest.raises(ValueError):
            core.job_status(bad_id)
        with pytest.raises(ValueError):
            core.cancel_job(bad_id)
        with pytest.raises(ValueError):
            core.get_results(bad_id)
        with pytest.raises(ValueError):
            core.render_plot(bad_id, "mesh")
    print(f"C5 refused all {len(bad_ids)} invalid ids across all tools")

    # Clean up the decoy folder inside workspace
    for f in decoy_dir.iterdir():
        f.unlink()
    decoy_dir.rmdir()

    # Symlink escape check (MU4): replace `jobs/symjob` with a symlink to `outside_dir`
    sym_job_id = "symjob-12345678"
    sym_path = ws_dir / "jobs" / sym_job_id
    os.symlink(outside_dir, sym_path)
    try:
        with pytest.raises(ValueError):
            core.get_results(sym_job_id)
        with pytest.raises(ValueError):
            core.job_status(sym_job_id)
        with pytest.raises(ValueError):
            core.render_plot(sym_job_id, "s_parameters")
        print("C5 refused symlinked job folder for get_results/job_status/render_plot")
    finally:
        os.unlink(sym_path)

    parent_after = set(os.listdir(tmp_path))
    assert parent_after == parent_before


# ------------------------------------------------------------------ C4, C6-C9
def test_c4_budget_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    C4 budget refusal: config `local_memory_bytes` below `estimate(...)` of the
    default waveguide -> preflight `refused` with the reason naming host RAM;
    `run(where="local")` also refused (D6) with no `jobs/` entry and no process
    started. Wall-time refusal likewise with `local_max_wall_s` tiny.
    Mutations MU1, MU2.
    """
    ws_dir = tmp_path / "ws"
    probe_core = WakisMCPCore(workspace=ws_dir)
    model = probe_core.build_model("rectangular_waveguide", {})
    model_id = model["model_id"]
    n_cells = model["mesh"]["n_cells"]
    max_steps = model["mesh"]["max_steps_default"]
    est = estimate_resources(n_cells, steps=max_steps, cpml=True)

    popen_calls: list[Any] = []

    def _record_popen(*args: Any, **kwargs: Any) -> Any:
        popen_calls.append((args, kwargs))
        raise AssertionError("subprocess.Popen should not be called on refused run")

    monkeypatch.setattr(subprocess, "Popen", _record_popen)

    # 1. Host RAM budget refusal
    mem_core = WakisMCPCore(
        workspace=ws_dir,
        config_override={"local_memory_bytes": float(est.host_bytes * 0.5)},
    )
    pf_mem = mem_core.preflight(model_id, where="local")
    print(
        f"C4 mem preflight: verdict={pf_mem['verdict']}, "
        f"host_bytes={pf_mem['host_bytes']:.0f}, reasons={pf_mem['reasons']}"
    )
    assert pf_mem["verdict"] == "refused"
    assert any("host RAM" in r for r in pf_mem["reasons"])

    with pytest.raises(ValueError) as exc_mem:
        mem_core.run(model_id, where="local")
    print(f"C4 mem run refused: {exc_mem.value}")
    assert len(popen_calls) == 0
    assert list((ws_dir / "jobs").iterdir()) == []

    # 2. Wall-time budget refusal
    wall_core = WakisMCPCore(
        workspace=ws_dir,
        config_override={"local_max_wall_s": 1e-4},
    )
    pf_wall = wall_core.preflight(model_id, where="local")
    print(
        f"C4 wall preflight: verdict={pf_wall['verdict']}, "
        f"seconds={pf_wall['seconds_upper_bound']:.3f}, reasons={pf_wall['reasons']}"
    )
    assert pf_wall["verdict"] == "refused"
    assert any("wall time" in r.lower() for r in pf_wall["reasons"])

    with pytest.raises(ValueError) as exc_wall:
        wall_core.run(model_id, where="local")
    print(f"C4 wall run refused: {exc_wall.value}")
    assert len(popen_calls) == 0
    assert list((ws_dir / "jobs").iterdir()) == []


def test_c6_remote_gate(tmp_path: Path) -> None:
    """
    C6 remote gate: `run(where="remote")` refused without config; with
    `allow_remote_submit` true and `remote_submit_argv` printing `sys.argv[1:]`,
    the printed argv equals the job id and workspace-relative job dir as
    separate arguments. Export writes `job.json` + `model.json` and returns a
    command with no absolute path outside the workspace. Mutation MU7.
    """
    ws_dir = tmp_path / "ws"
    core_default = WakisMCPCore(workspace=ws_dir)
    model = core_default.build_model("rectangular_waveguide", {})
    model_id = model["model_id"]

    # Identifier regex refuses spaces or semicolons
    for bad_id in ("rwg 123", "rwg;rm -rf"):
        with pytest.raises(ValueError):
            validate_id(bad_id)

    # Without config (`allow_remote_submit=False`), `where="remote"` is refused
    with pytest.raises(ValueError) as exc_remote:
        core_default.run(model_id, where="remote")
    print(f"C6 remote refused by default: {exc_remote.value}")

    # Export writes job.json + model.json and returns workspace-relative command
    exp = core_default.run(model_id, where="export")
    exp_job_id = exp["job_id"]
    print(f"C6 export: job_id={exp_job_id}, command={exp['command']!r}")
    assert exp["state"] == "exported"
    assert (ws_dir / "jobs" / exp_job_id / "job.json").is_file()
    assert (ws_dir / "jobs" / exp_job_id / "model.json").is_file()
    assert str(tmp_path) not in exp["command"]
    assert not any(tok.startswith("/") for tok in exp["command"].split())

    # With allow_remote_submit=True, placeholders are substituted as whole arguments
    core_remote = WakisMCPCore(
        workspace=ws_dir,
        config_override={
            "allow_remote_submit": True,
            "remote_submit_argv": [
                sys.executable,
                "-c",
                "import sys; print(sys.argv[1:])",
                "{job_id}",
                "{job_dir}",
            ],
        },
    )
    sub = core_remote.run(model_id, where="remote")
    sub_job_id = sub["job_id"]
    expected_argv_str = str([sub_job_id, f"jobs/{sub_job_id}"])
    print(f"C6 remote submitted: output={sub['submit_output']!r}")
    assert sub["state"] == "submitted"
    assert sub["submit_output"].strip() == expected_argv_str


def test_c7_worker_death(tmp_path: Path) -> None:
    """
    C7 worker death: start a job, SIGKILL the worker PID -> `job_status`
    becomes `failed`, never `done`. Mutation MU9.
    """
    ws_dir = tmp_path / "ws"
    core = WakisMCPCore(workspace=ws_dir)
    model = core.build_model("rectangular_waveguide", {})
    run_info = core.run(model["model_id"], where="local", wait_s=0)
    job_id = run_info["job_id"]

    pid_file = ws_dir / "jobs" / job_id / "pid"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    os.kill(pid, signal.SIGKILL)

    # Poll briefly for the kernel to mark the process dead
    deadline = time.monotonic() + 2.0
    status = core.job_status(job_id)
    while status["state"] in ("queued", "running") and time.monotonic() < deadline:
        time.sleep(0.05)
        status = core.job_status(job_id)

    print(f"C7 after SIGKILL: state={status['state']}, error={status.get('error')!r}")
    assert status["state"] == "failed"
    assert status["state"] != "done"
    assert "worker exited without writing results" in status.get("error", "")


def test_c8_worker_memory_watchdog(tmp_path: Path) -> None:
    """
    C8 worker memory watchdog: write a job folder with a memory limit of 50e6
    bytes and run the worker directly -> status `memory_limit`, nonzero exit,
    printed peak RSS. Mutation MU11.
    """
    ws_dir = tmp_path / "ws"
    core = WakisMCPCore(workspace=ws_dir)
    model = core.build_model("rectangular_waveguide", {})
    exp = core.run(model["model_id"], where="export")
    job_dir = ws_dir / "jobs" / exp["job_id"]

    job_json_path = job_dir / "job.json"
    job_data = json.loads(job_json_path.read_text(encoding="utf-8"))
    job_data["budget"]["local_memory_bytes"] = 50e6
    job_json_path.write_text(json.dumps(job_data, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "wakis.mcp_server.worker", str(job_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    print(
        f"C8 watchdog: returncode={proc.returncode}, state={status['state']}, "
        f"peak_rss_bytes={status.get('peak_rss_bytes')}"
    )
    assert proc.returncode != 0
    assert status["state"] == "memory_limit"
    assert status["peak_rss_bytes"] > 50e6


@pytest.fixture(scope="module")
def shared_waveguide_workspace(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """
    Module-scoped fixture running `rectangular_waveguide()` once in a clean
    workspace (used by C9, C10, C11, C12). Uses in-process `Client(server)`
    when the `mcp` SDK is installed, or `WakisMCPCore` otherwise.
    """
    ws_dir = tmp_path_factory.mktemp("mcp_shared_ws")
    has_mcp = importlib.util.find_spec("mcp") is not None

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(workspace=ws_dir)
        core = server.wakis_core

        async def _run_mcp_flow() -> dict[str, Any]:
            async with Client(server) as client:
                tools_resp = await client.list_tools()
                tools_list = (
                    tools_resp.tools if hasattr(tools_resp, "tools") else tools_resp
                )
                tool_names = [t.name for t in tools_list]

                m_res = await client.call_tool(
                    "build_model",
                    {"template": "rectangular_waveguide", "parameters": {}},
                )
                model = unpack_tool_result(m_res)
                model_id = model["model_id"]

                pf_res = await client.call_tool(
                    "preflight", {"model_id": model_id, "where": "local"}
                )
                pf = unpack_tool_result(pf_res)

                t0 = time.monotonic()
                r_res = await client.call_tool(
                    "run",
                    {"model_id": model_id, "where": "local", "wait_s": 120.0},
                )
                wall_s = time.monotonic() - t0
                run_res = unpack_tool_result(r_res)
                job_id = run_res["job_id"]

                st_res = await client.call_tool("job_status", {"job_id": job_id})
                status = unpack_tool_result(st_res)

                res_call = await client.call_tool("get_results", {"job_id": job_id})
                results = unpack_tool_result(res_call)

                mesh_plot = await client.call_tool(
                    "render_plot", {"id": model_id, "kind": "mesh"}
                )
                s_plot = await client.call_tool(
                    "render_plot", {"id": job_id, "kind": "s_parameters"}
                )
                return {
                    "ws_dir": ws_dir,
                    "core": core,
                    "used_mcp": True,
                    "tool_names": tool_names,
                    "model": model,
                    "model_id": model_id,
                    "preflight": pf,
                    "run": run_res,
                    "wall_s": wall_s,
                    "job_id": job_id,
                    "status": status,
                    "results": results,
                    "mesh_plot": mesh_plot,
                    "s_plot": s_plot,
                }

        return anyio.run(_run_mcp_flow)

    core = WakisMCPCore(workspace=ws_dir)
    model = core.build_model("rectangular_waveguide", {})
    model_id = model["model_id"]
    pf = core.preflight(model_id, where="local")
    t0 = time.monotonic()
    run_res = core.run(model_id, where="local", wait_s=120.0)
    wall_s = time.monotonic() - t0
    job_id = run_res["job_id"]
    status = core.job_status(job_id)
    results = core.get_results(job_id)
    mesh_plot = core.render_plot(model_id, "mesh")
    s_plot = core.render_plot(job_id, "s_parameters")
    return {
        "ws_dir": ws_dir,
        "core": core,
        "used_mcp": False,
        "tool_names": list(TOOL_NAMES),
        "model": model,
        "model_id": model_id,
        "preflight": pf,
        "run": run_res,
        "wall_s": wall_s,
        "job_id": job_id,
        "status": status,
        "results": results,
        "mesh_plot": mesh_plot,
        "s_plot": s_plot,
    }


def test_c9_privacy(tmp_path: Path, shared_waveguide_workspace: dict[str, Any]) -> None:
    """
    C9 privacy: after C10 (and on a fresh export/run workspace), every JSON
    file in the workspace contains no absolute path, no `socket.gethostname()`,
    and no `getpass.getuser()` when that name has >= 4 characters and is not
    `root`. Mutation MU12.
    """
    local_ws = tmp_path / "privacy_ws"
    local_core = WakisMCPCore(workspace=local_ws)
    m = local_core.build_model("rectangular_waveguide", {})
    local_core.run(m["model_id"], where="export")

    hostname = socket.gethostname()
    username = getpass.getuser()
    check_user = len(username) >= 4 and username != "root"

    json_files = list(shared_waveguide_workspace["ws_dir"].rglob("*.json")) + list(
        local_ws.rglob("*.json")
    )
    assert len(json_files) >= 6

    abs_path_re = re.compile(r'"/[a-zA-Z0-9_.-]+/')
    for jpath in json_files:
        text = jpath.read_text(encoding="utf-8")
        assert str(shared_waveguide_workspace["ws_dir"].resolve()) not in text
        assert str(local_ws.resolve()) not in text
        assert abs_path_re.search(text) is None, (
            f"Absolute path in {jpath.name}: {text}"
        )
        if hostname:
            assert hostname not in text
        if check_user:
            assert username not in text
    print(
        f"C9 checked {len(json_files)} JSON files: zero absolute paths or host/user leaks"
    )


# ------------------------------------------------------------------ C10-C14
def test_c10_end_to_end(shared_waveguide_workspace: dict[str, Any]) -> None:
    """
    C10 end-to-end: `list_tools` names equal the §3 set;
    `build_model("rectangular_waveguide", {})`; `preflight` `ok`;
    `run(wait_s=120)` -> `done` in < 30 s wall; `get_results`: |S21| within
    0.015 of 1 and max|S11| < 5e-3 (`test_027` thresholds, l.136-150);
    `stopped_by == "energy_decay"`; `render_plot` kinds `mesh` and
    `s_parameters` return image content with PNG magic bytes and a
    workspace-relative path.
    """
    ws_dir: Path = shared_waveguide_workspace["ws_dir"]
    pf = shared_waveguide_workspace["preflight"]
    run_res = shared_waveguide_workspace["run"]
    wall_s = float(shared_waveguide_workspace["wall_s"])
    res = shared_waveguide_workspace["results"]

    assert set(shared_waveguide_workspace["tool_names"]) == set(TOOL_NAMES)
    assert pf["verdict"] == "ok"
    assert run_res["state"] == "done"
    assert wall_s < 30.0

    s11_re = np.asarray(res["spectra"]["S11"]["re"], dtype=float)
    s11_im = np.asarray(res["spectra"]["S11"]["im"], dtype=float)
    s21_re = np.asarray(res["spectra"]["S21"]["re"], dtype=float)
    s21_im = np.asarray(res["spectra"]["S21"]["im"], dtype=float)
    s11 = s11_re + 1j * s11_im
    s21 = s21_re + 1j * s21_im

    max_s11 = float(np.max(np.abs(s11)))
    max_s21_dev = float(np.max(np.abs(np.abs(s21) - 1.0)))
    print(
        f"C10 end-to-end: wall_s={wall_s:.2f} s, stopped_by={res['stopped_by']}, "
        f"max|S11|={max_s11:.4e}, max||S21|-1|={max_s21_dev:.4e}"
    )
    np.testing.assert_allclose(np.abs(s21), 1.0, atol=0.015)
    assert max_s11 < 5e-3
    assert res["stopped_by"] == "energy_decay"

    png_magic = b"\x89PNG\r\n\x1a\n"
    for kind, plot_obj in (
        ("mesh", shared_waveguide_workspace["mesh_plot"]),
        ("s_parameters", shared_waveguide_workspace["s_plot"]),
    ):
        png_bytes, rel_path = extract_plot_result(plot_obj, ws_dir)
        print(f"C10 plot {kind}: rel_path={rel_path!r}, bytes={len(png_bytes)}")
        assert png_bytes[:8] == png_magic
        assert not rel_path.startswith("/")
        assert (ws_dir / rel_path).is_file()

    if not shared_waveguide_workspace["used_mcp"]:
        pytest.importorskip("mcp")


def test_c11_direct_api_equality(
    shared_waveguide_workspace: dict[str, Any],
) -> None:
    """
    C11 equality with the direct API: S11, S21 from `get_results` (and full
    arrays from `results.npz`) equal
    `waveguide_s_parameters(rectangular_waveguide().run())` computed in the
    test process, rtol 1e-10. Mutation MU10.
    """
    core: WakisMCPCore = shared_waveguide_workspace["core"]
    job_id: str = shared_waveguide_workspace["job_id"]
    ws_dir: Path = shared_waveguide_workspace["ws_dir"]

    res = core.get_results(job_id, max_points=1001)
    s11_json = np.asarray(res["spectra"]["S11"]["re"]) + 1j * np.asarray(
        res["spectra"]["S11"]["im"]
    )
    s21_json = np.asarray(res["spectra"]["S21"]["re"]) + 1j * np.asarray(
        res["spectra"]["S21"]["im"]
    )

    npz_path = ws_dir / res["files"]["npz"]
    with np.load(npz_path) as npz:
        s11_npz = np.asarray(npz["S11"], dtype=complex)
        s21_npz = np.asarray(npz["S21"], dtype=complex)

    sim_direct = rectangular_waveguide()
    sim_direct.run()
    s11_ref, s21_ref = waveguide_s_parameters(sim_direct)

    rel_s11 = float(np.max(np.abs(s11_json - s11_ref)) / np.max(np.abs(s11_ref)))
    rel_s21 = float(np.max(np.abs(s21_json - s21_ref)) / np.max(np.abs(s21_ref)))
    print(f"C11 direct equality: rel_err_S11={rel_s11:.3e}, rel_err_S21={rel_s21:.3e}")

    np.testing.assert_allclose(s11_json, s11_ref, rtol=1e-10)
    np.testing.assert_allclose(s21_json, s21_ref, rtol=1e-10)
    np.testing.assert_allclose(s11_npz, s11_ref, rtol=1e-10)
    np.testing.assert_allclose(s21_npz, s21_ref, rtol=1e-10)


def test_c12_preflight_honesty(
    shared_waveguide_workspace: dict[str, Any],
) -> None:
    """
    C12 preflight honesty (pre-registered): `peak_rss_bytes` of C10's worker
    <= preflight `host_bytes`; print the ratio. Strict xfail with both values
    if it fails.
    """
    pf = shared_waveguide_workspace["preflight"]
    status = shared_waveguide_workspace["status"]
    host_bytes = float(pf["host_bytes"])
    peak_rss_bytes = float(status["peak_rss_bytes"])
    ratio = peak_rss_bytes / host_bytes
    print(
        f"C12 preflight honesty: peak_rss_bytes={peak_rss_bytes:.0f}, "
        f"host_bytes={host_bytes:.0f}, ratio={ratio:.4f}"
    )
    if peak_rss_bytes > host_bytes:
        pytest.xfail(
            f"C12 pre-registered check failed: peak_rss_bytes={peak_rss_bytes:.0f} "
            f"> host_bytes={host_bytes:.0f} (ratio={ratio:.4f})"
        )
    assert peak_rss_bytes <= host_bytes


def test_c13_step_budget(tmp_path: Path) -> None:
    """
    C13 step budget: config `local_max_steps` = 200 -> job `done` with
    `stopped_by == "step_budget"` and the first warning of `get_results` says
    the spectra are not converged. Mutation MU8.
    """
    ws_dir = tmp_path / "ws"
    has_mcp = importlib.util.find_spec("mcp") is not None

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(
            workspace=ws_dir, config_override={"local_max_steps": 200}
        )

        async def _run_c13() -> tuple[dict[str, Any], dict[str, Any]]:
            async with Client(server) as client:
                m = unpack_tool_result(
                    await client.call_tool(
                        "build_model",
                        {"template": "rectangular_waveguide", "parameters": {}},
                    )
                )
                r = unpack_tool_result(
                    await client.call_tool(
                        "run",
                        {
                            "model_id": m["model_id"],
                            "where": "local",
                            "wait_s": 120.0,
                        },
                    )
                )
                res = unpack_tool_result(
                    await client.call_tool("get_results", {"job_id": r["job_id"]})
                )
                return r, res

        run_res, results = anyio.run(_run_c13)
    else:
        core = WakisMCPCore(workspace=ws_dir, config_override={"local_max_steps": 200})
        m = core.build_model("rectangular_waveguide", {})
        run_res = core.run(m["model_id"], where="local", wait_s=120.0)
        results = core.get_results(run_res["job_id"])

    print(
        f"C13 step_budget: state={run_res['state']}, "
        f"stopped_by={results['stopped_by']}, warnings={results['warnings']}"
    )
    assert run_res["state"] == "done"
    assert results["stopped_by"] == "step_budget"
    assert results["warnings"]
    assert results["warnings"][0].startswith("spectra not converged")


def test_c14_stdio_framing(tmp_path: Path) -> None:
    """
    C14 stdio framing: `Client(StdioServerParameters(command=sys.executable,
    args=["-m", "wakis.mcp_server", "--workspace", str(tmp)],
    env={**os.environ}))`: `list_tools` and `build_model` succeed over real
    JSON-RPC (a stray print to stdout breaks the framing). Mutation MU13.
    """
    ws_dir = tmp_path / "stdio_ws"

    probe_cmd = [
        sys.executable,
        "-c",
        (
            "import sys; "
            "from wakis.mcp_server.core import WakisMCPCore; "
            "c = WakisMCPCore(workspace=sys.argv[1]); "
            "c.build_model('rectangular_waveguide', {})"
        ),
        str(ws_dir),
    ]
    probe = subprocess.run(
        probe_cmd,
        env={**os.environ},
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"C14 subprocess stdout_len={len(probe.stdout)}")
    assert probe.stdout == "", (
        f"Stray stdout bytes during build_model: {probe.stdout!r}"
    )

    ver_proc = subprocess.run(
        [sys.executable, "-m", "wakis.mcp_server", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"C14 cli version={ver_proc.stdout.strip()!r}")
    assert ver_proc.stdout.strip().startswith("wakis-mcp ")

    pytest.importorskip("mcp")
    import anyio
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    async def _run_stdio() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "wakis.mcp_server", "--workspace", str(ws_dir)],
            env={**os.environ},
        )
        async with Client(params) as client:
            tools_resp = await client.list_tools()
            tools_list = (
                tools_resp.tools if hasattr(tools_resp, "tools") else tools_resp
            )
            names = {t.name for t in tools_list}
            assert names == set(TOOL_NAMES)

            bm_res = await client.call_tool(
                "build_model",
                {"template": "rectangular_waveguide", "parameters": {}},
            )
            assert not getattr(bm_res, "is_error", False)
            model = unpack_tool_result(bm_res)
            print(f"C14 stdio JSON-RPC build_model: model_id={model['model_id']}")
            assert model["template"] == "rectangular_waveguide"

    anyio.run(_run_stdio)


# ------------------------------------------------------------------ C15
def test_c15_docs_consistency() -> None:
    """
    C15 docs consistency: the tool table in `docs/mcp.md` names exactly the
    registered tools; both JSON files in `docs/mcp/` parse, the example config
    keys equal the §4.2 keys, and the console script `wakis-mcp` is registered
    (`importlib.metadata.entry_points(group="console_scripts")`).
    """
    import importlib.metadata

    repo_root = Path(__file__).resolve().parent.parent
    mcp_doc = (repo_root / "docs" / "mcp.md").read_text(encoding="utf-8")

    # Extract tool names from the markdown table in `docs/mcp.md`
    table_tools: list[str] = []
    in_tools_section = False
    for line in mcp_doc.splitlines():
        stripped = line.strip()
        if stripped.startswith("### Tools"):
            in_tools_section = True
            continue
        if in_tools_section and stripped.startswith("### "):
            break
        if in_tools_section and stripped.startswith("| `"):
            match = re.match(r"^\|\s*`([a-z0-9_]+)`\s*\|", stripped)
            if match:
                table_tools.append(match.group(1))

    print(f"C15 doc table tools ({len(table_tools)}): {table_tools}")
    assert set(table_tools) == set(TOOL_NAMES)
    assert len(table_tools) == len(TOOL_NAMES)

    # Parse both JSON config files in `docs/mcp/`
    claude_cfg_path = repo_root / "docs" / "mcp" / "claude_code.mcp.json"
    example_cfg_path = repo_root / "docs" / "mcp" / "wakis-mcp.config.example.json"
    claude_cfg = json.loads(claude_cfg_path.read_text(encoding="utf-8"))
    example_cfg = json.loads(example_cfg_path.read_text(encoding="utf-8"))

    assert "mcpServers" in claude_cfg
    assert "wakis" in claude_cfg["mcpServers"]
    assert set(example_cfg.keys()) == set(DEFAULT_CONFIG.keys())
    for k, v in DEFAULT_CONFIG.items():
        assert example_cfg[k] == v

    # Check SKILL.md exists and has YAML front matter + R1-R8
    skill_path = (
        repo_root / "docs" / "mcp" / "skills" / "wakis-design-loop" / "SKILL.md"
    )
    skill_text = skill_path.read_text(encoding="utf-8")
    assert skill_text.startswith("---\nname: wakis-design-loop\n")
    for rule_id in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
        assert rule_id in skill_text

    # Check console_scripts entry point `wakis-mcp`
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    eps = importlib.metadata.entry_points(group="console_scripts")
    ep_map = {ep.name: ep.value for ep in eps}
    print(f"C15 wakis-mcp entry_point={ep_map.get('wakis-mcp')!r}")
    assert "wakis-mcp" in ep_map
    assert ep_map["wakis-mcp"] == "wakis.mcp_server.__main__:main"
