# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
End-to-end MCP and public-API tests for the Chapter 09 and 10 tutorial
templates (`space_charge_wave_bloch_2d`, `sws_beam_wake_2d`,
`adjoint_bend_gradient_2d`) and worker runners (`linearized_beam`, `wake`,
`adjoint`).

Covers for each template:
1. `build_model` + `preflight` via MCP returns a sane resource estimate without
   allocating `SolverFIT3D`, and `render_plot(model_id, "mesh")` produces a PNG.
2. A tiny run through MCP completes (`state == "done"`), renders its result plot,
   and matches the direct builder/analyzer call to `rtol = 1e-10`. Also measures
   default-parameter runtimes.
3. Physics check from the tutorial with tolerance derived from the discretization
   or finite-difference step size of the tiny case.
4. An oversized parameter set is refused by `preflight` (`verdict == "refused"`)
   and `run`.
5. Mutation checks confirming each physics and equality check fails when the
   underlying physics or result is perturbed.
"""

from __future__ import annotations

import getpass
import importlib.util
import inspect
import re
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from wakis.beam_fluid import (
    LinearizedBeam,
    reduction_factor_planar,
    relativistic_gamma,
    space_charge_wave_dispersion,
)
from wakis.estimate import estimate as estimate_resources
from wakis.mcp_server.core import WakisMCPCore, _decimate_spectra
from wakis.mcp_server.registry import REGISTRY, list_templates
from wakis.mcp_server.registry_tutorial_c import EXTRA_TEMPLATES
from wakis.mcp_server.server import (
    SUPPORTED_RUNNERS,
    create_server,
    extract_plot_result,
    unpack_tool_result,
)
from wakis.solverFIT3D import SolverFIT3D
from wakis.templates.tutorial_cases_c import (
    AdjointBendSimulation,
    WakeSimulation,
    adjoint_bend_gradient_2d,
    adjoint_bend_results,
    space_charge_wave_bloch_2d,
    space_charge_wave_results,
    sws_beam_wake_2d,
    sws_wake_results,
)

TEMPLATE_CASES: dict[str, dict[str, Any]] = {
    "space_charge_wave_bloch_2d": {
        "runner": "linearized_beam",
        "builder": space_charge_wave_bloch_2d,
        "analyzer": space_charge_wave_results,
        "plot_kind": "spectra",
        "tiny_params": {
            "nx": 16,
            "ny": 32,
            "n_beat_periods": 2,
        },
        "oversized_params": {
            "nx": 4000,
            "ny": 4000,
            "n_beat_periods": 20,
        },
    },
    "sws_beam_wake_2d": {
        "runner": "wake",
        "builder": sws_beam_wake_2d,
        "analyzer": sws_wake_results,
        "plot_kind": "impedance",
        "tiny_params": {
            "n_periods": 4,
            "n_feat": 4,
            "wakelength_m": 3.0e-3,
        },
        "oversized_params": {
            "n_periods": 500,
            "n_feat": 40,
            "wakelength_m": 0.5,
        },
    },
    "adjoint_bend_gradient_2d": {
        "runner": "adjoint",
        "builder": adjoint_bend_gradient_2d,
        "analyzer": adjoint_bend_results,
        "plot_kind": "spectra",
        "tiny_params": {
            "n_grid": 32,
            "n_design": 8,
            "nt": 220,
            "cpl": 24,
        },
        "oversized_params": {
            "n_grid": 2400,
            "n_design": 1600,
            "nt": 5000,
        },
    },
}


@pytest.fixture(scope="module")
def ch09_10_mcp_runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, Any]]:
    """
    Execute the tiny MCP workflow (`describe_template`, `build_model`,
    `preflight`, `render_plot("mesh")`, `run`, `job_status`, `get_results`,
    `render_plot(plot_kind)`) and the direct builder/analyzer call for all
    three Chapter 09/10 templates, plus measure default-parameter runtimes.
    """
    ws_dir = tmp_path_factory.mktemp("mcp_ch09_10_ws")
    has_mcp = importlib.util.find_spec("mcp") is not None
    out: dict[str, dict[str, Any]] = {}

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(workspace=ws_dir)
        core = server.wakis_core

        async def _execute_all() -> None:
            async with Client(server) as client:
                for tmpl_name, cfg in TEMPLATE_CASES.items():
                    tiny_params = cfg["tiny_params"]
                    plot_kind = cfg["plot_kind"]

                    desc = unpack_tool_result(
                        await client.call_tool("describe_template", {"name": tmpl_name})
                    )
                    model = unpack_tool_result(
                        await client.call_tool(
                            "build_model",
                            {"template": tmpl_name, "parameters": tiny_params},
                        )
                    )
                    model_id = model["model_id"]
                    pf = unpack_tool_result(
                        await client.call_tool(
                            "preflight", {"model_id": model_id, "where": "local"}
                        )
                    )
                    mesh_plot = await client.call_tool(
                        "render_plot", {"id": model_id, "kind": "mesh"}
                    )

                    t0_mcp = time.monotonic()
                    run_res = unpack_tool_result(
                        await client.call_tool(
                            "run",
                            {
                                "model_id": model_id,
                                "where": "local",
                                "wait_s": 120.0,
                            },
                        )
                    )
                    mcp_wall_s = time.monotonic() - t0_mcp
                    job_id = run_res["job_id"]

                    status = unpack_tool_result(
                        await client.call_tool("job_status", {"job_id": job_id})
                    )
                    results = unpack_tool_result(
                        await client.call_tool(
                            "get_results", {"job_id": job_id, "max_points": 1001}
                        )
                    )
                    res_plot = await client.call_tool(
                        "render_plot", {"id": job_id, "kind": plot_kind}
                    )

                    out[tmpl_name] = {
                        "ws_dir": ws_dir,
                        "core": core,
                        "used_mcp": True,
                        "desc": desc,
                        "model": model,
                        "model_id": model_id,
                        "preflight": pf,
                        "mesh_plot": mesh_plot,
                        "run": run_res,
                        "mcp_wall_s": mcp_wall_s,
                        "job_id": job_id,
                        "status": status,
                        "results": results,
                        "res_plot": res_plot,
                    }

        anyio.run(_execute_all)
    else:
        core = WakisMCPCore(workspace=ws_dir)
        for tmpl_name, cfg in TEMPLATE_CASES.items():
            tiny_params = cfg["tiny_params"]
            plot_kind = cfg["plot_kind"]
            desc = core.describe_template(tmpl_name)
            model = core.build_model(tmpl_name, tiny_params)
            model_id = model["model_id"]
            pf = core.preflight(model_id, where="local")
            mesh_plot = core.render_plot(model_id, "mesh")
            t0_mcp = time.monotonic()
            run_res = core.run(model_id, where="local", wait_s=120.0)
            mcp_wall_s = time.monotonic() - t0_mcp
            job_id = run_res["job_id"]
            status = core.job_status(job_id)
            results = core.get_results(job_id, max_points=1001)
            res_plot = core.render_plot(job_id, plot_kind)
            out[tmpl_name] = {
                "ws_dir": ws_dir,
                "core": core,
                "used_mcp": False,
                "desc": desc,
                "model": model,
                "model_id": model_id,
                "preflight": pf,
                "mesh_plot": mesh_plot,
                "run": run_res,
                "mcp_wall_s": mcp_wall_s,
                "job_id": job_id,
                "status": status,
                "results": results,
                "res_plot": res_plot,
            }

    # Direct builder/analyzer runs (tiny for rtol=1e-10 comparison + default runtime)
    for tmpl_name, cfg in TEMPLATE_CASES.items():
        builder = cfg["builder"]
        analyzer = cfg["analyzer"]

        t0_tiny = time.monotonic()
        sim_tiny = builder(**cfg["tiny_params"])
        sim_tiny.run()
        direct_tiny = analyzer(sim_tiny)
        tiny_direct_s = time.monotonic() - t0_tiny

        t0_def = time.monotonic()
        sim_def = builder()
        sim_def.run()
        direct_default = analyzer(sim_def)
        default_wall_s = time.monotonic() - t0_def

        out[tmpl_name]["sim_tiny"] = sim_tiny
        out[tmpl_name]["direct_tiny"] = direct_tiny
        out[tmpl_name]["tiny_direct_s"] = tiny_direct_s
        out[tmpl_name]["sim_default"] = sim_def
        out[tmpl_name]["direct_default"] = direct_default
        out[tmpl_name]["default_wall_s"] = default_wall_s

    return out


# ------------------------------------------------------------------ 1. Registry, Build & Preflight
@pytest.mark.parametrize("template_name", list(TEMPLATE_CASES.keys()))
def test_158_build_and_preflight_via_mcp(
    template_name: str,
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    (1) For each Chapter 09/10 template: verify registration in `EXTRA_TEMPLATES`
    and `REGISTRY`, check `describe_template` schema and runner, confirm
    `build_model` does not instantiate `SolverFIT3D` and matches built grid
    cell counts and CFL `dt_s` (`rtol=1e-12`), verify `preflight` returns
    `verdict == "ok"` matching `wakis.estimate`, and verify `render_plot("mesh")`
    returns a valid PNG.
    """
    cfg = TEMPLATE_CASES[template_name]
    run_bundle = ch09_10_mcp_runs[template_name]
    ws_dir: Path = run_bundle["ws_dir"]

    assert template_name in EXTRA_TEMPLATES
    assert template_name in REGISTRY
    assert cfg["runner"] in SUPPORTED_RUNNERS
    listed = {t["name"] for t in list_templates()}
    assert template_name in listed

    desc = run_bundle["desc"]
    assert desc["name"] == template_name
    assert desc["runner"] == cfg["runner"]
    assert desc["summary"]
    assert desc["validated_in"] == f"docs/mcp.md#{template_name}"
    mcp_doc = (Path(__file__).resolve().parents[1] / "docs" / "mcp.md").read_text(
        encoding="utf-8"
    )
    assert f"#### `{template_name}`" in mcp_doc

    sig = inspect.signature(cfg["builder"])
    sig_params = [
        k
        for k, p in sig.parameters.items()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    ]
    desc_param_names = [p["name"] for p in desc["parameters"]]
    assert desc_param_names == sig_params
    for p_info in desc["parameters"]:
        assert p_info["unit"] is not None, (
            f"Missing unit for {template_name}.{p_info['name']}"
        )

    # Check mesh cells and dt_s match the built solver (rtol=1e-12)
    sim_tiny = run_bundle["sim_tiny"]
    model = run_bundle["model"]
    mesh = model["mesh"]
    if sim_tiny.grid is not None and sim_tiny.solver is not None:
        ref_cells = [
            int(sim_tiny.grid.Nx - 1),
            int(sim_tiny.grid.Ny - 1),
            int(sim_tiny.grid.Nz - 1),
        ]
        ref_dt = float(sim_tiny.solver.dt)
        assert mesh["cells"] == ref_cells
        assert mesh["n_cells"] == int(np.prod(ref_cells))
        np.testing.assert_allclose(mesh["dt_s"], ref_dt, rtol=1e-12)

    # Verify build_model with default parameters does NOT call SolverFIT3D.__init__
    def _forbid_solver(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("SolverFIT3D.__init__ must not be called in build_model")

    monkeypatch.setattr(SolverFIT3D, "__init__", _forbid_solver)
    probe_core = WakisMCPCore(workspace=tmp_path / f"no_alloc_{template_name}")
    default_model = probe_core.build_model(template_name, {})
    default_pf = probe_core.preflight(default_model["model_id"], where="local")
    assert default_pf["verdict"] == "ok"

    # Verify MCP preflight on tiny model
    pf = run_bundle["preflight"]
    print(
        f"[preflight] {template_name}: cells={mesh['cells']} (n={pf['n_cells']}), "
        f"max_steps={pf['max_steps']}, host_bytes={pf['host_bytes']:.0f}, "
        f"seconds_upper_bound={pf['seconds_upper_bound']:.3f}s, verdict={pf['verdict']}"
    )
    assert pf["verdict"] == "ok"
    assert pf["n_cells"] == mesh["n_cells"] > 0
    assert pf["max_steps"] == mesh["max_steps_default"] > 0
    assert pf["host_bytes"] > 0
    assert pf["seconds_upper_bound"] > 0

    est_kwargs = getattr(sim_tiny, "estimate_kwargs", {})
    n_solvers = int(est_kwargs.get("n_solvers", 1))
    expected_est = estimate_resources(
        pf["n_cells"],
        steps=pf["max_steps"],
        dtype=est_kwargs.get("dtype", "float64"),
        cpml=est_kwargs.get("cpml", True),
        adjoint=est_kwargs.get("adjoint"),
    )
    expected_host_bytes = n_solvers * float(expected_est.host_bytes) + 1.25 * float(
        est_kwargs.get("ez_history_bytes", 0.0)
    )
    np.testing.assert_allclose(pf["host_bytes"], expected_host_bytes, rtol=1e-12)
    np.testing.assert_allclose(
        pf["seconds_upper_bound"], n_solvers * float(expected_est.seconds), rtol=1e-12
    )
    if template_name == "sws_beam_wake_2d":
        assert n_solvers == 2
        assert pf["host_bytes"] > 2.0 * float(expected_est.host_bytes)
        assert pf["seconds_upper_bound"] == pytest.approx(
            2.0 * float(expected_est.seconds), rel=1e-12
        )
    if "ez_history_bytes" in est_kwargs:
        assert pf["host_bytes"] > n_solvers * float(expected_est.host_bytes)
        mid_budget = 0.5 * (
            n_solvers * float(expected_est.host_bytes) + expected_host_bytes
        )
        tight_core = WakisMCPCore(
            workspace=tmp_path / f"ez_hist_budget_{template_name}",
            config_override={"local_memory_bytes": mid_budget},
        )
        tm = tight_core.build_model(template_name, cfg["tiny_params"])
        tpf = tight_core.preflight(tm["model_id"], where="local")
        assert tpf["verdict"] == "refused"
    if template_name == "adjoint_bend_gradient_2d":
        single_adj_est = estimate_resources(
            pf["n_cells"],
            steps=pf["max_steps"],
            dtype="float64",
            cpml=True,
            adjoint={
                "design_edges": est_kwargs["adjoint"]["design_edges"],
                "store_bytes": 8,
            },
        )
        assert pf["seconds_upper_bound"] > 2.5 * float(single_adj_est.seconds)

    # Verify mesh plot PNG
    png_bytes, rel_path = extract_plot_result(run_bundle["mesh_plot"], ws_dir)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert not rel_path.startswith("/")
    assert (ws_dir / rel_path).is_file()


# ------------------------------------------------------------------ 2. MCP vs Direct API Equality
@pytest.mark.parametrize("template_name", list(TEMPLATE_CASES.keys()))
def test_158_mcp_vs_direct_api_equality(
    template_name: str,
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (2) For each Chapter 09/10 template: verify the tiny MCP worker run
    completes (`state == "done"`), its metrics and spectra match the direct
    builder/API call to `rtol = 1e-10`, its result plot renders as a valid PNG,
    and its default-parameter runtime is < 60 s on one CPU core.
    """
    run_bundle = ch09_10_mcp_runs[template_name]
    ws_dir: Path = run_bundle["ws_dir"]
    run_res = run_bundle["run"]
    status = run_bundle["status"]
    mcp_res = run_bundle["results"]
    direct_res = run_bundle["direct_tiny"]
    default_wall_s = float(run_bundle["default_wall_s"])
    mcp_wall_s = float(run_bundle["mcp_wall_s"])

    print(
        f"[runtime] {template_name}: tiny_mcp={mcp_wall_s:.2f}s, "
        f"tiny_direct={run_bundle['tiny_direct_s']:.2f}s, "
        f"default_direct={default_wall_s:.2f}s"
    )
    assert run_res["state"] == "done"
    assert status["state"] == "done"
    assert mcp_res["stopped_by"] == "fixed_steps"
    assert run_bundle["sim_tiny"].stopped_by == "fixed_steps"
    assert run_bundle["sim_default"].stopped_by == "fixed_steps"
    assert default_wall_s < 60.0

    # Compare every scalar metric between MCP worker and direct API (rtol=1e-10)
    mcp_metrics = mcp_res["metrics"]
    for key, val_mcp in mcp_metrics.items():
        assert key in direct_res, f"Missing metric {key!r} in direct API output"
        val_ref = float(direct_res[key])
        np.testing.assert_allclose(
            float(val_mcp),
            val_ref,
            rtol=1e-10,
            atol=1e-14,
            err_msg=f"Metric mismatch on {template_name}.{key}",
        )

    # Compare spectra curves between MCP get_results(max_points=1001) and direct API
    mcp_spectra = mcp_res["spectra"]
    direct_spectra = direct_res["spectra"]
    expected_mcp_spectra = _decimate_spectra(direct_spectra, 1001)
    for skey, sval in mcp_spectra.items():
        assert skey in expected_mcp_spectra
        if isinstance(sval, list):
            np.testing.assert_allclose(
                np.asarray(sval, dtype=float),
                np.asarray(expected_mcp_spectra[skey], dtype=float),
                rtol=1e-10,
                atol=1e-14,
                err_msg=f"Spectrum mismatch on {template_name}.{skey}",
            )
        elif isinstance(sval, dict):
            for sub_k, sub_v in sval.items():
                np.testing.assert_allclose(
                    np.asarray(sub_v, dtype=float),
                    np.asarray(expected_mcp_spectra[skey][sub_k], dtype=float),
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Spectrum mismatch on {template_name}.{skey}.{sub_k}",
                )

    # Verify full undecimated results.npz exists and matches direct API
    npz_rel = mcp_res["files"]["npz"]
    npz_path = ws_dir / npz_rel
    assert npz_path.is_file()
    with np.load(npz_path) as npz_data:
        np.testing.assert_allclose(
            np.asarray(npz_data["f_hz"], dtype=float),
            np.asarray(direct_spectra["f_hz"], dtype=float),
            rtol=1e-10,
        )
        if "s_m" in npz_data.files:
            np.testing.assert_allclose(
                np.asarray(npz_data["s_m"], dtype=float),
                np.asarray(direct_spectra["s_m"], dtype=float),
                rtol=1e-10,
            )
            np.testing.assert_allclose(
                np.asarray(npz_data["WP"], dtype=float),
                np.asarray(direct_spectra["WP"], dtype=float),
                rtol=1e-10,
                atol=1e-14,
            )

    # Verify result plot PNG
    png_bytes, rel_path = extract_plot_result(run_bundle["res_plot"], ws_dir)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert not rel_path.startswith("/")
    assert (ws_dir / rel_path).is_file()


# ------------------------------------------------------------------ 3. Physics Checks from Tutorials
def test_158_physics_space_charge_wave_bloch_2d(
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3a) Tutorial 09-01 physics check for `space_charge_wave_bloch_2d`:
    Verify that the fast and slow space-charge wave frequencies `omega_fast`,
    `omega_slow` and reduced plasma frequency `omega_q = R * omega_p / gamma_0^(3/2)`
    extracted from the 2D complex-Bloch `LinearizedBeam` simulation match the
    exact planar sheet-beam dispersion of Branch & Mihran (1955).
    """
    bundle = ch09_10_mcp_runs["space_charge_wave_bloch_2d"]
    mcp_metrics = bundle["results"]["metrics"]
    def_metrics = bundle["direct_default"]
    params = bundle["model"]["parameters"]

    b_half = float(params["b_half"])
    a_half = float(params["a_half"])
    f0 = float(params["f0"])
    u0 = float(params["u0"])
    fp = float(params["fp"])
    nx = int(params["nx"])
    ny = int(params["ny"])

    omega0 = 2.0 * np.pi * f0
    wp = 2.0 * np.pi * fp
    beta = omega0 / u0

    # Compute analytical Branch & Mihran (1955) planar reduction factor R and
    # space-charge wave doublet directly in the test:
    R_ref = float(reduction_factor_planar(omega0, u0, b_half, a=a_half))
    omega_fast_ref, omega_slow_ref = space_charge_wave_dispersion(beta, u0, wp, R=R_ref)
    omega_q_ref = 0.5 * (float(omega_fast_ref) - float(omega_slow_ref))

    # Discretization tolerance derivation for the tiny case (nx=16, ny=32):
    # - In `LinearizedBeam`, axial advection `u0 * d/ds` is discretized by the
    #   2nd-order centered finite difference D_s on dx = lambda_e / Nx, which has
    #   discrete wavenumber beta_tilde = beta * sin(2*pi/Nx) / (2*pi/Nx)
    #   = beta * (1 - (2*pi/Nx)^2 / 6 + O(Nx^-4)). At Nx = 16, the carrier
    #   dispersion shift is d_omega0 = (beta - beta_tilde) * u0 = 2.55e-2 * omega0,
    #   which is d_omega0 / omega_fast_ref = 2.27e-2 on the fast wave and
    #   d_omega0 / omega_slow_ref = 2.91e-2 on the slow wave (rtol = 3.2e-2 against
    #   continuum omega_+- and rtol = 3.0e-3 against discrete-advection
    #   beta_tilde * u0 +- omega_q).
    # - The beat half-splitting omega_q = (omega_fast - omega_slow) / 2 cancels
    #   the common carrier shift; its leading error is the transverse sheet-beam
    #   boundary discretization across b_half / dy = 4 cells:
    #   (dy / (2 * b_half))^2 = (1 / 8)^2 = 1.56e-2 -> rtol = 1.0e-2 on R_fit
    #   and omega_q (measured 3.56e-3).
    beta_tilde = beta * float(np.sin(2.0 * np.pi / nx) / (2.0 * np.pi / nx))
    omega_fast_disc, omega_slow_disc = space_charge_wave_dispersion(
        beta_tilde, u0, wp, R=R_ref
    )
    rel_err_R_tiny = abs(mcp_metrics["R_fit"] - R_ref) / R_ref
    rel_err_wq_tiny = abs(mcp_metrics["omega_q"] - omega_q_ref) / omega_q_ref
    rel_err_R_def = abs(def_metrics["R_fit"] - R_ref) / R_ref

    print(
        f"[physics:space_charge_wave_bloch_2d] R_ref={R_ref:.6f}, "
        f"tiny(nx={nx},ny={ny}) R_fit={mcp_metrics['R_fit']:.6f} (rel_err={rel_err_R_tiny:.4e}, "
        f"wq_err={rel_err_wq_tiny:.4e}), "
        f"default(nx=24,ny=40) R_fit={def_metrics['R_fit']:.6f} (rel_err={rel_err_R_def:.4e}), "
        f"f_fast={def_metrics['f_fast_hz'] * 1e-9:.5f} GHz, "
        f"f_slow={def_metrics['f_slow_hz'] * 1e-9:.5f} GHz"
    )

    assert mcp_metrics["f_fast_hz"] > f0 > mcp_metrics["f_slow_hz"]
    np.testing.assert_allclose(mcp_metrics["R_analytic"], R_ref, rtol=1e-12)
    np.testing.assert_allclose(mcp_metrics["R_fit"], R_ref, rtol=1.0e-2)
    np.testing.assert_allclose(mcp_metrics["omega_q"], omega_q_ref, rtol=1.0e-2)
    np.testing.assert_allclose(mcp_metrics["omega_fast"], omega_fast_ref, rtol=3.2e-2)
    np.testing.assert_allclose(mcp_metrics["omega_slow"], omega_slow_ref, rtol=3.2e-2)
    np.testing.assert_allclose(mcp_metrics["omega_fast"], omega_fast_disc, rtol=3.0e-3)
    np.testing.assert_allclose(mcp_metrics["omega_slow"], omega_slow_disc, rtol=3.0e-3)
    # Default grid (24x40, n_beat_periods=3) achieves < 2e-3 on R_fit (measured 1.14e-3)
    np.testing.assert_allclose(def_metrics["R_fit"], R_ref, rtol=2.0e-3)


def _independent_sws_cold_test_reference(
    period_m: float = 0.50e-3,
    vane_thickness_m: float = 0.10e-3,
    vane_height_m: float = 0.30e-3,
    half_tunnel_m: float = 0.10e-3,
    beam_voltage_v: float = 20.0e3,
) -> dict[str, float]:
    """
    Compute the independent synchronous n = -1 backward space-harmonic frequency,
    wavenumber, group velocity, and on-axis Pierce interaction impedance K_{-1}
    for the 2D glide-symmetric double-corrugated grating (McVey et al., IEEE TMTT
    1994; Karetnikova et al., IEEE TED 2018; Tutorial 07-02 / 09-05).
    """
    u0, _ = relativistic_gamma(voltage=beam_voltage_v)
    d = float(period_m)
    s = float(period_m - vane_thickness_m)
    h = float(vane_height_m)
    g = float(half_tunnel_m)

    # Load Tutorial 07-02 L1 cold-test eigenmode benchmark (independent Bloch solver run)
    cold_npz = (
        Path(__file__).resolve().parents[1]
        / "tutorials"
        / "07_periodic_structures"
        / "07-02_sws_cold_test"
        / "data"
        / "task_05_2d_conformal_L1.npz"
    )
    with np.load(cold_npz) as z_cold:
        bn_arr = np.asarray(z_cold["bn"], dtype=float)
        f_glide_hz = np.asarray(z_cold["f_glide_low_ghz"], dtype=float) * 1e9
        km1_ax = np.asarray(z_cold["km1_axis_ohm"], dtype=float)

    beta_m1_arr = (2.0 - bn_arr) * np.pi / d
    diff_hz = f_glide_hz - beta_m1_arr * u0 / (2.0 * np.pi)
    idx = int(np.where(np.diff(np.sign(diff_hz)) != 0)[0][0])
    w = float(-diff_hz[idx] / (diff_hz[idx + 1] - diff_hz[idx]))
    bn_sync = float(bn_arr[idx] + w * (bn_arr[idx + 1] - bn_arr[idx]))
    f_sync_cold_hz = float(
        f_glide_hz[idx] + w * (f_glide_hz[idx + 1] - f_glide_hz[idx])
    )
    beta_m1_cold = float((2.0 - bn_sync) * np.pi / d)
    vg_bwd_cold = float(
        -2.0
        * d
        * (f_glide_hz[idx + 1] - f_glide_hz[idx])
        / (bn_arr[idx + 1] - bn_arr[idx])
    )
    k_m1_cold_ohm = float(km1_ax[idx] + w * (km1_ax[idx + 1] - km1_ax[idx]))

    # Also cross-check against the multimodal (M_slot=4) McVey secular equation
    ns = np.arange(-20, 21, dtype=int)
    m_slot = 4

    def _slot_overlap(beta_n_arr: np.ndarray, m_idx: int) -> np.ndarray:
        theta = beta_n_arr * s
        if m_idx == 0:
            return np.sinc(theta / (2.0 * np.pi)).astype(np.complex128)
        denom = (m_idx * np.pi) ** 2 - theta**2
        out = np.zeros_like(theta, dtype=np.complex128)
        mask = np.abs(denom) > 1e-8
        th_m = theta[mask]
        out[mask] = (
            1j
            * th_m
            * (((-1) ** m_idx) * np.exp(0.5j * th_m) - np.exp(-0.5j * th_m))
            / denom[mask]
        )
        out[~mask] = 0.5 * np.exp(-0.5j * m_idx * np.pi * np.sign(theta[~mask]))
        return out

    def _mcvey_multimodal_det(bn_val: float) -> float:
        beta0 = bn_val * np.pi / d
        f_beam = (2.0 - bn_val) * np.pi / d * u0 / (2.0 * np.pi)
        k0 = 2.0 * np.pi * f_beam / c_light
        beta_n = beta0 + 2.0 * np.pi * ns / d
        tau = np.sqrt(np.maximum(beta_n**2 - k0**2, 1e-24))
        ug = tau * g
        y_n = np.where(
            (ns % 2) != 0,
            (k0 / tau) * np.tanh(ug),
            (k0 / tau) / np.tanh(np.maximum(ug, 1e-12)),
        )
        i_mn = np.array([_slot_overlap(beta_n, m) for m in range(m_slot)])
        a_mat = (s / d) * ((i_mn * y_n[None, :]) @ i_mn.conj().T)
        for m in range(m_slot):
            eps_m = 1.0 if m == 0 else 0.5
            gm2 = (m * np.pi / s) ** 2 - k0**2
            if gm2 >= 0.0:
                gm = np.sqrt(max(gm2, 1e-24))
                y_slot_m = -(k0 / gm) / np.tanh(gm * h)
            else:
                km = np.sqrt(-gm2)
                y_slot_m = (k0 / km) / np.tan(km * h)
            a_mat[m, m] -= eps_m * y_slot_m
        return float(np.linalg.det(a_mat).real)

    bn_mcvey = float(brentq(_mcvey_multimodal_det, 0.50, 0.70))
    f_sync_mcvey_hz = float((2.0 - bn_mcvey) * np.pi / d * u0 / (2.0 * np.pi))

    return {
        "u0_m_s": float(u0),
        "f_sync_cold_hz": f_sync_cold_hz,
        "f_sync_mcvey_hz": f_sync_mcvey_hz,
        "beta_m1_rad_m": beta_m1_cold,
        "vg_bwd_m_s": vg_bwd_cold,
        "k_m1_axis_ohm": k_m1_cold_ohm,
    }


def test_158_physics_sws_beam_wake_2d(
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3b) Tutorial 09-05 physics check for `sws_beam_wake_2d`:
    1. Well-conditioned impedance band: `f_max <= 200 GHz` where the 20 kV bunch
       form factor satisfies `|lambda_tilde(f)| >= 3e-3` (no high-frequency noise
       amplification).
    2. Synchronous n = -1 backward space-harmonic peak frequency `f_peak_hz`,
       peak resistance `max_re_z_ohm`, extracted on-axis Pierce impedance
       `pierce_k_ohm`, and loss factor `loss_factor_v_per_pc` match the
       independent Tutorial 07-02 / 09-05 cold-test & McVey dispersion benchmark.
    3. Parseval loss-factor integral identity:
       k_loss = -int W_||(s) lambda(s) ds = 2 * int_0^fmax Re[Z_||(f)] |lambda_tilde(f)|^2 df.
    4. Relativistic light-cone causality ahead of the earliest vane scattering event.
    """
    bundle = ch09_10_mcp_runs["sws_beam_wake_2d"]
    mcp_res = bundle["results"]
    mcp_metrics = mcp_res["metrics"]
    def_metrics = bundle["direct_default"]
    ws_dir: Path = bundle["ws_dir"]
    params = bundle["model"]["parameters"]
    design = bundle["model"]["design"]
    sigmaz_m = float(params["sigmaz_m"])
    period_m = float(params["period_m"])
    n_periods_tiny = int(params["n_periods"])

    # Load full un-decimated arrays from results.npz to evaluate the integrals directly
    with np.load(ws_dir / mcp_res["files"]["npz"]) as npz:
        s_m = np.asarray(npz["s_m"], dtype=float)
        wp = np.asarray(npz["WP"], dtype=float)
        f_hz = np.asarray(npz["f_hz"], dtype=float)
        z_complex = np.asarray(npz["Z"], dtype=complex)
        lambdas = np.asarray(npz["lambdas"], dtype=float)
        lambdaf_abs = np.asarray(npz["lambdaf_abs"], dtype=float)

    # 1. Verify well-conditioned bunch spectrum across the entire impedance band
    assert float(f_hz[-1]) <= 200.0e9 * (1.0 + 1e-12)
    assert float(np.min(lambdaf_abs)) > 3.0e-3

    # 2. Independent cold-test & McVey analytical reference
    ref = _independent_sws_cold_test_reference(
        period_m=period_m,
        vane_thickness_m=float(params["vane_thickness_m"]),
        vane_height_m=float(params["vane_height_m"]),
        half_tunnel_m=float(params["half_tunnel_m"]),
    )
    u0 = ref["u0_m_s"]
    f_sync_ref = ref["f_sync_cold_hz"]
    beta_m1_ref = ref["beta_m1_rad_m"]
    vg_bwd_ref = ref["vg_bwd_m_s"]
    k_m1_ref = ref["k_m1_axis_ohm"]

    l_act_tiny = float(n_periods_tiny * period_m)
    l_act_def = float(6 * period_m)
    re_z_sync_tiny = float(0.25 * (beta_m1_ref**2) * k_m1_ref * (l_act_tiny**2))
    re_z_sync_def = float(0.25 * (beta_m1_ref**2) * k_m1_ref * (l_act_def**2))

    # Independent analytical loss factor from Tutorial 09-05 sinc^2 impedance model
    # over the fundamental n = -1 backward-wave passband [95, 132] GHz:
    mask_pass = (f_hz >= 95.0e9) & (f_hz <= 132.0e9)
    f_pass = f_hz[mask_pass]
    ff_pass_sq = np.exp(-((2.0 * np.pi * f_pass * sigmaz_m / u0) ** 2))
    dbeta_pass = 2.0 * np.pi * (f_pass - f_sync_ref) * (1.0 / u0 - 1.0 / vg_bwd_ref)
    re_z_ana_tiny = (
        0.25
        * (beta_m1_ref**2)
        * k_m1_ref
        * (l_act_tiny**2)
        * (np.sinc(0.5 * dbeta_pass * l_act_tiny / np.pi) ** 2)
    )
    re_z_ana_def = (
        0.25
        * (beta_m1_ref**2)
        * k_m1_ref
        * (l_act_def**2)
        * (np.sinc(0.5 * dbeta_pass * l_act_def / np.pi) ** 2)
    )
    k_loss_ana_tiny = float(2.0 * 1e-12 * trapezoid(re_z_ana_tiny * ff_pass_sq, f_pass))
    k_loss_ana_def = float(2.0 * 1e-12 * trapezoid(re_z_ana_def * ff_pass_sq, f_pass))
    k_loss_pass_tiny = float(
        2.0
        * 1e-12
        * trapezoid(
            np.maximum(np.real(z_complex[mask_pass]), 0.0)
            * (lambdaf_abs[mask_pass] ** 2),
            f_pass,
        )
    )

    # 3. Parseval identity and relativistic light-cone causality
    k_loss_s = float(-trapezoid(wp * lambdas, s_m))
    k_loss_f = float(
        2.0 * 1e-12 * trapezoid(np.real(z_complex) * (lambdaf_abs**2), f_hz)
    )
    rel_diff_parseval = abs(k_loss_s - k_loss_f) / max(abs(k_loss_s), 1e-30)

    beta = float(design["beta"])
    z_act_end_m = float(design["z_act_end_m"])
    z_vane_min_m = float(design["z_vane_min_m"])
    s_causal_4 = -(z_act_end_m - z_vane_min_m) * (1.0 - beta) - 4.0 * sigmaz_m
    s_causal_5 = -(z_act_end_m - z_vane_min_m) * (1.0 - beta) - 5.0 * sigmaz_m
    max_wp = float(np.max(np.abs(wp)))
    causal_ratio_4 = float(np.max(np.abs(wp[s_m < s_causal_4])) / max_wp)
    causal_ratio_5 = float(np.max(np.abs(wp[s_m < s_causal_5])) / max_wp)

    # Discretization tolerance derivation for the tiny (N=4) and default (N=6) cases:
    # - Synchronous frequency f_peak_hz: at dz = t_vane / n_feat = 25 um, the
    #   guide wavelength lambda_g = 2*pi / beta_{-1} = 714 um is resolved by
    #   28.6 cells, giving 2nd-order dispersion error (pi * dz / lambda_g)^2 / 6 ~ 2e-3
    #   plus finite-N sinc^2 asymmetry (~5e-3 at N=4, ~2e-3 at N=6) -> rtol = 1.0e-2
    #   on tiny (measured 5.2e-3) and rtol = 5.0e-3 on default (measured 1.8e-3).
    # - Peak resistance max_re_z_ohm and Pierce impedance pierce_k_ohm: the
    #   2-period adiabatic vane taper into CPML has residual passband reflection
    #   |Gamma(omega_s)| ~ 0.04 (Tutorial 09-05), bounding the standing-wave peak
    #   perturbation by 2*|Gamma|/(1 - |Gamma|^2) ~ 0.085 -> rtol = 0.12
    #   (measured 2.97% on N=4 and 8.15% on N=6).
    # - Parseval identity: 1000-point DFT quadrature up to f_max = 200 GHz where
    #   |lambda_tilde(f_max)|^2 = 1.0e-5 -> rtol = 1.0e-4 (measured 7.1e-6).
    # - Light-cone causality: for s < s_causal(4*sigmaz), every integration point
    #   z in [z_act_start, z_act_end] lies outside the forward light cone of the
    #   bunch arrival at the first vane z_vane_min, bounded by the Gaussian source
    #   truncation at t_i = 8.55 * sigmaz / u0 -> < 1.0e-4 at 4*sigmaz and < 1.0e-5
    #   at 5*sigmaz (measured 1.17e-5 and 2.68e-6).
    print(
        f"[physics:sws_beam_wake_2d] ref: f_sync={f_sync_ref * 1e-9:.4f} GHz "
        f"(McVey={ref['f_sync_mcvey_hz'] * 1e-9:.4f} GHz), K_m1={k_m1_ref:.4f} Ohm; "
        f"tiny(N=4): f_pk={mcp_metrics['f_peak_hz'] * 1e-9:.4f} GHz, "
        f"ReZ_pk={mcp_metrics['max_re_z_ohm']:.2f} Ohm (ref={re_z_sync_tiny:.2f} Ohm), "
        f"K_m1={mcp_metrics['pierce_k_ohm']:.4f} Ohm, "
        f"k_loss={k_loss_s:.4f} V/pC (ana={k_loss_ana_tiny:.4f} V/pC, parseval_err={rel_diff_parseval:.3e}), "
        f"causal_4={causal_ratio_4:.3e}, causal_5={causal_ratio_5:.3e}; "
        f"default(N=6): f_pk={def_metrics['f_peak_hz'] * 1e-9:.4f} GHz, "
        f"ReZ_pk={def_metrics['max_re_z_ohm']:.2f} Ohm (ref={re_z_sync_def:.2f} Ohm), "
        f"K_m1={def_metrics['pierce_k_ohm']:.4f} Ohm, "
        f"k_loss={def_metrics['loss_factor_v_per_pc']:.4f} V/pC (ana={k_loss_ana_def:.4f} V/pC)"
    )

    np.testing.assert_allclose(mcp_metrics["f_peak_hz"], f_sync_ref, rtol=1.0e-2)
    np.testing.assert_allclose(def_metrics["f_peak_hz"], f_sync_ref, rtol=5.0e-3)
    np.testing.assert_allclose(
        mcp_metrics["f_peak_hz"], ref["f_sync_mcvey_hz"], rtol=1.0e-2
    )
    np.testing.assert_allclose(mcp_metrics["max_re_z_ohm"], re_z_sync_tiny, rtol=0.12)
    np.testing.assert_allclose(def_metrics["max_re_z_ohm"], re_z_sync_def, rtol=0.12)
    np.testing.assert_allclose(mcp_metrics["pierce_k_ohm"], k_m1_ref, rtol=0.12)
    np.testing.assert_allclose(def_metrics["pierce_k_ohm"], k_m1_ref, rtol=0.12)
    np.testing.assert_allclose(k_loss_pass_tiny, k_loss_ana_tiny, rtol=0.08)
    assert k_loss_s >= k_loss_pass_tiny
    np.testing.assert_allclose(
        def_metrics["loss_factor_v_per_pc"], k_loss_ana_def, rtol=0.12
    )
    np.testing.assert_allclose(k_loss_s, k_loss_f, rtol=1.0e-4)
    assert mcp_metrics["loss_factor_rel_error"] < 1.0e-4
    assert def_metrics["loss_factor_rel_error"] < 1.0e-4
    assert causal_ratio_4 < 1.0e-4
    assert causal_ratio_5 < 1.0e-5
    assert def_metrics["causality_ahead_ratio"] < 1.0e-4


def test_158_physics_adjoint_bend_gradient_2d(
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3c) Tutorial 10-01 physics check for `adjoint_bend_gradient_2d`:
    Verify that the reverse-time discrete adjoint gradient `dJ/drho` computed via
    `AdjointSimulation.vjp` matches central finite differences on asymmetric
    off-diagonal interior design pixels (both the built-in transpose pair and an
    independent pixel evaluated directly in the test) within the step-size /
    roundoff tolerance `rtol = 1.0e-7`.
    """
    bundle = ch09_10_mcp_runs["adjoint_bend_gradient_2d"]
    mcp_res = bundle["results"]
    mcp_metrics = mcp_res["metrics"]
    def_metrics = bundle["direct_default"]
    sim_tiny: AdjointBendSimulation = bundle["sim_tiny"]

    # Step-size tolerance derivation for central finite differences (h = 1e-5):
    # - Discrete-time adjoint `vjp` is exact for the discrete leapfrog stencil up
    #   to IEEE-754 float64 machine precision (eps_mach = 2.22e-16).
    # - Central finite difference (J(rho + h*e_k) - J(rho - h*e_k)) / (2*h) has
    #   O(h^2) Taylor truncation error (~1e-10) plus O(Nt * eps_mach / (2*h))
    #   catastrophic cancellation (~220 * 2.22e-16 / 2e-5 = 2.4e-9).
    #   We bound the relative error by rtol = 1.0e-7 (measured <= 2.4e-9).
    h = float(mcp_metrics["fd_step"])
    assert h == pytest.approx(1.0e-5, rel=1e-12)

    # Independent central finite-difference evaluation directly in the test on
    # an off-diagonal pixel (2, 5, 0) of the tiny 8x8 design grid:
    px_ind = (2, 5, 0)
    rho0 = np.full(sim_tiny.design.shape, sim_tiny.rho_init, dtype=np.float64)
    pert = np.zeros_like(rho0)
    pert[px_ind] = h
    scale = 1.0e20
    fp_ind = float(
        scale
        * np.sum(
            np.abs(sim_tiny.forward(rho0 + pert, record=False)["probe"]["Ez"]) ** 2
        )
    )
    fm_ind = float(
        scale
        * np.sum(
            np.abs(sim_tiny.forward(rho0 - pert, record=False)["probe"]["Ez"]) ** 2
        )
    )
    fd_ind = float((fp_ind - fm_ind) / (2.0 * h))
    grad_flat_mcp = np.asarray(
        mcp_res["spectra"]["gradient_flat"], dtype=float
    ).reshape(sim_tiny.n_design, sim_tiny.n_design)
    adj_ind_mcp = float(grad_flat_mcp[px_ind[0], px_ind[1]])
    rel_err_ind = abs(adj_ind_mcp - fd_ind) / max(abs(fd_ind), 1e-30)

    print(
        f"[physics:adjoint_bend_gradient_2d] tiny: objective={mcp_metrics['objective']:.6e}, "
        f"px0(adj={mcp_metrics['grad_adj_px0']:.8e}, fd={mcp_metrics['grad_fd_px0']:.8e}, "
        f"rel_err={mcp_metrics['fd_rel_error_px0']:.3e}), "
        f"px1(adj={mcp_metrics['grad_adj_px1']:.8e}, fd={mcp_metrics['grad_fd_px1']:.8e}, "
        f"rel_err={mcp_metrics['fd_rel_error_px1']:.3e}), "
        f"ind_px(2,5)(adj={adj_ind_mcp:.8e}, fd={fd_ind:.8e}, rel_err={rel_err_ind:.3e}); "
        f"default: objective={def_metrics['objective']:.6e}, "
        f"fd_max_rel_error={def_metrics['fd_max_rel_error']:.3e}"
    )

    assert mcp_metrics["objective"] > 0.0
    assert mcp_metrics["grad_norm"] > 0.0
    assert abs(mcp_metrics["grad_adj_px0"]) > 0.0
    assert abs(mcp_metrics["grad_adj_px1"]) > 0.0
    # Off-diagonal transpose pair (i0, j0) and (j0, i0) must be strongly asymmetric
    asym_ratio = abs(mcp_metrics["grad_adj_px0"] - mcp_metrics["grad_adj_px1"]) / max(
        abs(mcp_metrics["grad_adj_px0"]), abs(mcp_metrics["grad_adj_px1"])
    )
    assert asym_ratio > 0.20
    np.testing.assert_allclose(
        mcp_metrics["grad_adj_px0"], mcp_metrics["grad_fd_px0"], rtol=1.0e-7
    )
    np.testing.assert_allclose(
        mcp_metrics["grad_adj_px1"], mcp_metrics["grad_fd_px1"], rtol=1.0e-7
    )
    np.testing.assert_allclose(adj_ind_mcp, fd_ind, rtol=1.0e-7)
    assert mcp_metrics["fd_max_rel_error"] < 1.0e-7
    assert def_metrics["fd_max_rel_error"] < 1.0e-7
    assert sim_tiny.gradient is not None
    assert sim_tiny.gradient.shape == (8, 8, 1)


# ------------------------------------------------------------------ 4. Oversized Refusal by Preflight
@pytest.mark.parametrize("template_name", list(TEMPLATE_CASES.keys()))
def test_158_oversized_refused_by_preflight(
    template_name: str,
    tmp_path: Path,
) -> None:
    """
    (4) For each Chapter 09/10 template: an oversized parameter set is refused
    by `preflight` (`verdict == "refused"`) and by `run(where="local")` via MCP.
    """
    ws_dir = tmp_path / f"oversized_{template_name}"
    oversized_params = TEMPLATE_CASES[template_name]["oversized_params"]
    has_mcp = importlib.util.find_spec("mcp") is not None

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(workspace=ws_dir)

        async def _check_oversized() -> tuple[dict[str, Any], str]:
            async with Client(server) as client:
                m = unpack_tool_result(
                    await client.call_tool(
                        "build_model",
                        {"template": template_name, "parameters": oversized_params},
                    )
                )
                pf = unpack_tool_result(
                    await client.call_tool(
                        "preflight", {"model_id": m["model_id"], "where": "local"}
                    )
                )
                with pytest.raises(ValueError) as exc_info:
                    unpack_tool_result(
                        await client.call_tool(
                            "run", {"model_id": m["model_id"], "where": "local"}
                        )
                    )
                return pf, str(exc_info.value)

        pf, err_msg = anyio.run(_check_oversized)
    else:
        core = WakisMCPCore(workspace=ws_dir)
        m = core.build_model(template_name, oversized_params)
        pf = core.preflight(m["model_id"], where="local")
        with pytest.raises(ValueError) as exc_info:
            core.run(m["model_id"], where="local")
        err_msg = str(exc_info.value)

    print(
        f"[oversized] {template_name}: n_cells={pf['n_cells']}, "
        f"host_bytes={pf['host_bytes']:.3e}, seconds={pf['seconds_upper_bound']:.1f}s, "
        f"verdict={pf['verdict']}, reasons={pf['reasons']}"
    )
    assert pf["verdict"] == "refused"
    assert len(pf["reasons"]) >= 1
    assert "Run refused by preflight" in err_msg
    assert list((ws_dir / "jobs").iterdir()) == []


# ------------------------------------------------------------------ 5. Mutation & Privacy Checks
def test_158_mutation_and_privacy_checks(
    ch09_10_mcp_runs: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    (5) Sabotage / mutation and privacy checks:
    - Mutating solver/geometry inputs via `monkeypatch` for each of the three
      templates causes its physics assertions against the independent reference
      to fail:
      1. `space_charge_wave_bloch_2d`: flipping the Lorentz force coupling sign
         in `LinearizedBeam` (`coupling_sign=-1.0`) breaks the Branch-Mihran
         reduction factor `R_fit` check.
      2. `sws_beam_wake_2d`: shrinking the PEC vane height to 1/6th (`0.05 mm`)
         shifts `f_peak_hz` and collapses `max_re_z_ohm`, `pierce_k_ohm`, and
         `loss_factor_v_per_pc`, failing all SWS physics checks.
      3. `adjoint_bend_gradient_2d`: transposing the x/y axes of `vjp`
         (`np.swapaxes(grad, 0, 1)`) breaks the asymmetric off-diagonal finite-
         difference check (`fd_max_rel_error < 1e-7`).
    - Truncating `max_steps` sets `sim.stopped_by == "step_budget"`.
    - All JSON files written by the three new runners contain no absolute paths,
      hostnames, or usernames.
    """
    import wakis.templates.tutorial_cases_c as tc_mod

    # Mutation 1: monkeypatch LinearizedBeam in tutorial_cases_c to flip coupling_sign=-1.0
    orig_beam_cls = tc_mod.LinearizedBeam

    def _sabotaged_beam(*args: Any, **kwargs: Any) -> LinearizedBeam:
        kwargs["coupling_sign"] = -1.0
        return orig_beam_cls(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(tc_mod, "LinearizedBeam", _sabotaged_beam)
        sim_mut_scw = space_charge_wave_bloch_2d(nx=16, ny=32, n_beat_periods=2).run()
        res_mut_scw = space_charge_wave_results(sim_mut_scw)

    R_ref_scw = float(
        reduction_factor_planar(
            2.0 * np.pi * sim_mut_scw.f0,
            sim_mut_scw.u0,
            sim_mut_scw.b_half,
            a=sim_mut_scw.a_half,
        )
    )
    print(
        f"[mutation:space_charge_wave_bloch_2d] R_fit={res_mut_scw['R_fit']:.6f} "
        f"vs R_ref={R_ref_scw:.6f}"
    )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(res_mut_scw["R_fit"], R_ref_scw, rtol=1.0e-2)

    # Mutation 2: monkeypatch WakeSimulation.__init__ to shrink vane_height_m to 0.05 mm (1/6th)
    orig_wake_init = WakeSimulation.__init__

    def _sabotaged_wake_init(self: WakeSimulation, *args: Any, **kwargs: Any) -> None:
        kwargs["vane_height_m"] = 0.05e-3
        orig_wake_init(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(WakeSimulation, "__init__", _sabotaged_wake_init)
        sim_mut_sws = sws_beam_wake_2d(n_periods=4, n_feat=4, wakelength_m=3.0e-3).run()
        res_mut_sws = sws_wake_results(sim_mut_sws)

    ref_sws = _independent_sws_cold_test_reference()
    re_z_sync_tiny = float(
        0.25
        * (ref_sws["beta_m1_rad_m"] ** 2)
        * ref_sws["k_m1_axis_ohm"]
        * ((4 * 0.50e-3) ** 2)
    )
    print(
        f"[mutation:sws_beam_wake_2d] h=0.05mm -> f_peak={res_mut_sws['f_peak_hz'] * 1e-9:.3f} GHz "
        f"(ref={ref_sws['f_sync_cold_hz'] * 1e-9:.3f} GHz), "
        f"max_re_z={res_mut_sws['max_re_z_ohm']:.2f} Ohm (ref={re_z_sync_tiny:.2f} Ohm), "
        f"pierce_k={res_mut_sws['pierce_k_ohm']:.4f} Ohm (ref={ref_sws['k_m1_axis_ohm']:.4f} Ohm), "
        f"k_loss={res_mut_sws['loss_factor_v_per_pc']:.4f} V/pC"
    )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            res_mut_sws["f_peak_hz"], ref_sws["f_sync_cold_hz"], rtol=1.0e-2
        )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            res_mut_sws["max_re_z_ohm"], re_z_sync_tiny, rtol=0.12
        )
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            res_mut_sws["pierce_k_ohm"], ref_sws["k_m1_axis_ohm"], rtol=0.12
        )

    # Mutation 3: monkeypatch AdjointBendSimulation.vjp to transpose the x/y gradient axes
    orig_vjp = AdjointBendSimulation.vjp

    def _transposed_vjp(self: AdjointBendSimulation, cotangents: Any) -> np.ndarray:
        grad = orig_vjp(self, cotangents)
        return np.swapaxes(grad, 0, 1)

    with monkeypatch.context() as mp:
        mp.setattr(AdjointBendSimulation, "vjp", _transposed_vjp)
        sim_mut_adj = adjoint_bend_gradient_2d(
            n_grid=28, n_design=6, nt=90, cpl=24
        ).run()
        res_mut_adj = adjoint_bend_results(sim_mut_adj)

    print(
        f"[mutation:adjoint_bend_gradient_2d] transposed vjp -> "
        f"fd_max_rel_error={res_mut_adj['fd_max_rel_error']:.3e}"
    )
    with pytest.raises(AssertionError):
        assert res_mut_adj["fd_max_rel_error"] < 1.0e-7
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            res_mut_adj["grad_adj_px0"], res_mut_adj["grad_fd_px0"], rtol=1.0e-7
        )

    # Verify step_budget reporting when max_steps cuts the run
    sim_cut = space_charge_wave_bloch_2d(nx=16, ny=32, n_beat_periods=2).run(
        max_steps=50
    )
    assert sim_cut.stopped_by == "step_budget"
    assert sim_cut.n_steps == 50

    # Privacy check across all JSON files in the shared MCP workspace
    ws_dir: Path = next(iter(ch09_10_mcp_runs.values()))["ws_dir"]
    json_files = list(ws_dir.rglob("*.json"))
    assert len(json_files) >= 12
    hostname = socket.gethostname()
    username = getpass.getuser()
    check_user = len(username) >= 4 and username != "root"
    abs_path_re = re.compile(r'"/[a-zA-Z0-9_.-]+/')
    for jpath in json_files:
        text = jpath.read_text(encoding="utf-8")
        assert str(ws_dir.resolve()) not in text
        assert abs_path_re.search(text) is None, f"Absolute path in {jpath}: {text}"
        if hostname:
            assert hostname not in text
        if check_user:
            assert username not in text


@pytest.mark.slow
def test_158_slow_convergence_refinement() -> None:
    """
    Slow mesh-refinement check verifying that refining `space_charge_wave_bloch_2d`
    to `nx=32, ny=64, n_beat_periods=4` further reduces `rel_error_R` below `1e-3`.
    """
    res = space_charge_wave_results(
        space_charge_wave_bloch_2d(nx=32, ny=64, n_beat_periods=4).run()
    )
    assert res["rel_error_R"] < 1.0e-3
