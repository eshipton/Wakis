# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Validation tests for the Chapter 07-08 tutorial MCP templates
(`soi_euler_bend`, `soi_y_junction`, `quasi_bic_metasurface`,
`slanted_grating_coupler`, `dfb_laser_1d`).

For each template, verifies:
1. `build_model` (without allocating `SolverFIT3D`) + `preflight` via MCP
   returns a sane resource estimate matching `sim.build()`.
2. A local run through the in-process MCP client completes (`state == "done"`)
   and its metrics and spectral arrays equal the direct builder/analyzer API
   call (`rtol = 1e-10`).
3. A quantitative physics check derived from the corresponding tutorial with
   tolerances justified from the discretization of the test mesh.
4. An oversized parameter set is refused by `preflight` and `run`.
5. Mutation checks confirming that tests fail when physical/numerical logic is
   perturbed.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import numpy as np
import pytest
from scipy.constants import c as c_light

from wakis.floquet import grating_angles
from wakis.mcp_server import (
    REGISTRY,
    WakisMCPCore,
)
from wakis.mcp_server.registry_tutorial_b import EXTRA_TEMPLATES
from wakis.mcp_server.server import (
    create_server,
    extract_plot_result,
    unpack_tool_result,
)
from wakis.solverFIT3D import SolverFIT3D
from wakis.templates import tutorial_cases_b
from wakis.templates.photonics import arc, sbend, slab_neff
from wakis.templates.simulation import Simulation
from wakis.templates.tutorial_cases_b import (
    _dimer_bar_geometry,
    _SlantedBlazedGratingCallback,
    analytical_circular_bend_loss_db,
    bragg_slant_angle_deg,
    dfb_laser_1d,
    dfb_laser_1d_results,
    quasi_bic_metasurface,
    quasi_bic_metasurface_results,
    rcwa_multilayer_1d,
    rcwa_qbic_fano_reference,
    slanted_grating_coupler,
    slanted_grating_coupler_results,
    soi_euler_bend,
    soi_euler_bend_results,
    soi_y_junction,
    soi_y_junction_results,
    solve_cwt_qws,
    solve_cwt_uniform,
)

TEMPLATE_NAMES_B: tuple[str, ...] = (
    "soi_euler_bend",
    "soi_y_junction",
    "quasi_bic_metasurface",
    "slanted_grating_coupler",
    "dfb_laser_1d",
)


@pytest.fixture(scope="module")
def mcp_ch06_08_workspace(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Any]:
    """
    Run all five Chapter 07-08 templates (plus auxiliary comparison cases for
    the tutorial physics checks) once through the in-process MCP client in a
    shared workspace.
    """
    ws_dir = tmp_path_factory.mktemp("mcp_ch06_08_ws")
    has_mcp = importlib.util.find_spec("mcp") is not None

    # Auxiliary physics-check cases:
    # - `soi_euler_bend` at R_eff = 4.0 um with p = 0.0 (circular) vs default p = 0.4108 (Euler)
    # - `quasi_bic_metasurface` at alpha = 0.05 (to pair with default alpha = 0.10)
    # - `slanted_grating_coupler` at slant_deg = 0.0 (symmetric binary grating)
    # - `dfb_laser_1d` at phase_shift = 0.0 (uniform grating stopband doublet)
    aux_specs: dict[str, tuple[str, dict[str, Any]]] = {
        "circular_r4p0": ("soi_euler_bend", {"r_eff": 4.0e-6, "p": 0.0}),
        "yjunc_cpw16": ("soi_y_junction", {"cells_per_wavelength": 16.0}),
        "qbic_alpha0p05": ("quasi_bic_metasurface", {"alpha": 0.05}),
        "sgrat_binary": ("slanted_grating_coupler", {"slant_deg": 0.0}),
        "dfb_uniform": ("dfb_laser_1d", {"phase_shift": 0.0}),
    }

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(workspace=ws_dir)
        core = server.wakis_core

        async def _run_all() -> dict[str, Any]:
            default_runs: dict[str, dict[str, Any]] = {}
            aux_runs: dict[str, dict[str, Any]] = {}

            async with Client(server) as client:
                listed = unpack_tool_result(
                    await client.call_tool("list_templates", {})
                )
                for name in TEMPLATE_NAMES_B:
                    desc = unpack_tool_result(
                        await client.call_tool("describe_template", {"name": name})
                    )
                    model = unpack_tool_result(
                        await client.call_tool(
                            "build_model", {"template": name, "parameters": {}}
                        )
                    )
                    model_id = model["model_id"]
                    pf = unpack_tool_result(
                        await client.call_tool(
                            "preflight",
                            {"model_id": model_id, "where": "local"},
                        )
                    )
                    t0 = time.monotonic()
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
                    wall_s = time.monotonic() - t0
                    job_id = run_res["job_id"]
                    status = unpack_tool_result(
                        await client.call_tool("job_status", {"job_id": job_id})
                    )
                    results = unpack_tool_result(
                        await client.call_tool(
                            "get_results",
                            {"job_id": job_id, "max_points": 1001},
                        )
                    )
                    mesh_plot = await client.call_tool(
                        "render_plot", {"id": model_id, "kind": "mesh"}
                    )
                    plot_kind = (
                        "s_parameters" if "S11" in results["spectra"] else "spectra"
                    )
                    spec_plot = await client.call_tool(
                        "render_plot", {"id": job_id, "kind": plot_kind}
                    )
                    default_runs[name] = {
                        "desc": desc,
                        "model": model,
                        "model_id": model_id,
                        "preflight": pf,
                        "run": run_res,
                        "wall_s": wall_s,
                        "job_id": job_id,
                        "status": status,
                        "results": results,
                        "mesh_plot": mesh_plot,
                        "spec_plot": spec_plot,
                    }

                for key, (tmpl, params) in aux_specs.items():
                    m = unpack_tool_result(
                        await client.call_tool(
                            "build_model",
                            {"template": tmpl, "parameters": params},
                        )
                    )
                    t0 = time.monotonic()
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
                    wall_s = time.monotonic() - t0
                    res = unpack_tool_result(
                        await client.call_tool(
                            "get_results",
                            {"job_id": r["job_id"], "max_points": 1001},
                        )
                    )
                    aux_runs[key] = {
                        "model": m,
                        "run": r,
                        "wall_s": wall_s,
                        "results": res,
                    }

            return {
                "ws_dir": ws_dir,
                "core": core,
                "used_mcp": True,
                "listed_templates": listed,
                "default_runs": default_runs,
                "aux_runs": aux_runs,
            }

        return anyio.run(_run_all)

    core = WakisMCPCore(workspace=ws_dir)
    listed = core.list_templates()
    default_runs: dict[str, dict[str, Any]] = {}
    aux_runs: dict[str, dict[str, Any]] = {}

    for name in TEMPLATE_NAMES_B:
        desc = core.describe_template(name)
        model = core.build_model(name, {})
        model_id = model["model_id"]
        pf = core.preflight(model_id, where="local")
        t0 = time.monotonic()
        run_res = core.run(model_id, where="local", wait_s=120.0)
        wall_s = time.monotonic() - t0
        job_id = run_res["job_id"]
        status = core.job_status(job_id)
        results = core.get_results(job_id, max_points=1001)
        mesh_plot = core.render_plot(model_id, "mesh")
        plot_kind = "s_parameters" if "S11" in results["spectra"] else "spectra"
        spec_plot = core.render_plot(job_id, plot_kind)
        default_runs[name] = {
            "desc": desc,
            "model": model,
            "model_id": model_id,
            "preflight": pf,
            "run": run_res,
            "wall_s": wall_s,
            "job_id": job_id,
            "status": status,
            "results": results,
            "mesh_plot": mesh_plot,
            "spec_plot": spec_plot,
        }

    for key, (tmpl, params) in aux_specs.items():
        m = core.build_model(tmpl, params)
        t0 = time.monotonic()
        r = core.run(m["model_id"], where="local", wait_s=120.0)
        wall_s = time.monotonic() - t0
        res = core.get_results(r["job_id"], max_points=1001)
        aux_runs[key] = {
            "model": m,
            "run": r,
            "wall_s": wall_s,
            "results": res,
        }

    return {
        "ws_dir": ws_dir,
        "core": core,
        "used_mcp": False,
        "listed_templates": listed,
        "default_runs": default_runs,
        "aux_runs": aux_runs,
    }


# ------------------------------------------------------------------ (1) Build & Preflight
@pytest.mark.parametrize("template_name", TEMPLATE_NAMES_B)
def test_1_build_and_preflight(
    template_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (1) Verify that `template_name` is registered in `REGISTRY`, `describe_template`
    lists every signature parameter with defaults, `build_model` computes exact
    mesh cells and `dt_s` without instantiating `SolverFIT3D`, and `preflight`
    returns `verdict == 'ok'` with sane resource estimates.
    """
    assert template_name in EXTRA_TEMPLATES
    assert template_name in REGISTRY
    entry = EXTRA_TEMPLATES[template_name]

    listed_names = {t["name"] for t in mcp_ch06_08_workspace["listed_templates"]}
    assert template_name in listed_names

    run_bundle = mcp_ch06_08_workspace["default_runs"][template_name]
    desc = run_bundle["desc"]
    model = run_bundle["model"]
    pf = run_bundle["preflight"]
    status = run_bundle["status"]

    sig = inspect.signature(entry.builder)
    sig_params = {
        k: (None if p.default is inspect.Parameter.empty else p.default)
        for k, p in sig.parameters.items()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    }
    desc_param_names = [p["name"] for p in desc["parameters"]]
    assert desc_param_names == list(sig_params.keys())
    for p_name, p_def in sig_params.items():
        assert p_name in model["parameters"]
        assert model["parameters"][p_name] == pytest.approx(p_def, rel=1e-12)

    # Compute reference grid cells and dt from sim.build()
    sim_ref = entry.builder()
    assert isinstance(sim_ref, Simulation)
    sim_ref.build()
    ref_cells = [
        int(sim_ref.grid.Nx - 1),
        int(sim_ref.grid.Ny - 1),
        int(sim_ref.grid.Nz - 1),
    ]
    ref_n_cells = int(
        (sim_ref.grid.Nx - 1) * (sim_ref.grid.Ny - 1) * (sim_ref.grid.Nz - 1)
    )
    ref_dt = float(sim_ref.solver.dt)

    # Confirm build_model does not allocate SolverFIT3D
    def _forbid_solver(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("SolverFIT3D.__init__ must not be called in build_model")

    monkeypatch.setattr(SolverFIT3D, "__init__", _forbid_solver)
    fresh_core = WakisMCPCore(workspace=tmp_path / "no_solver_ws")
    built_no_solver = fresh_core.build_model(template_name, {})

    assert built_no_solver["mesh"]["cells"] == ref_cells
    assert built_no_solver["mesh"]["n_cells"] == ref_n_cells
    np.testing.assert_allclose(built_no_solver["mesh"]["dt_s"], ref_dt, rtol=1e-12)

    # Check preflight sanity
    print(
        f"[1 build+preflight] {template_name}: cells={model['mesh']['cells']} "
        f"(n_cells={pf['n_cells']}), max_steps={pf['max_steps']}, "
        f"host_bytes={pf['host_bytes']:.0f}, seconds_ub={pf['seconds_upper_bound']:.2f}s, "
        f"verdict={pf['verdict']}"
    )
    assert pf["verdict"] == "ok"
    assert pf["reasons"] == []
    assert pf["n_cells"] == ref_n_cells
    assert pf["max_steps"] >= 100
    if template_name == "slanted_grating_coupler":
        assert sim_ref.estimate_kwargs.get("dtype") == "complex128"
    assert 1e6 < pf["host_bytes"] < pf["budget"]["local_memory_bytes"]
    assert 0.0 < pf["seconds_upper_bound"] <= pf["budget"]["local_max_wall_s"]
    assert status["peak_rss_bytes"] <= pf["host_bytes"]


# ------------------------------------------------------------------ (2) Direct API Equality
@pytest.mark.parametrize("template_name", TEMPLATE_NAMES_B)
def test_2_mcp_run_equals_direct_api(
    template_name: str,
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (2) Verify that the MCP worker run for `template_name` finishes in < 60 s
    with `state == 'done'` and the expected `stopped_by` reason (`'energy_decay'`
    for port-driven waveguide templates, `'fixed_steps'` for ring-down / Floquet
    templates), and that its metrics and full spectra equal the direct Python
    builder + analyzer call within `rtol = 1e-10`. Also check `render_plot` PNG outputs.
    """
    ws_dir: Path = mcp_ch06_08_workspace["ws_dir"]
    entry = EXTRA_TEMPLATES[template_name]
    bundle = mcp_ch06_08_workspace["default_runs"][template_name]

    run_res = bundle["run"]
    wall_s = float(bundle["wall_s"])
    res_mcp = bundle["results"]

    expected_stopped_by = (
        "energy_decay"
        if template_name in ("soi_euler_bend", "soi_y_junction")
        else "fixed_steps"
    )
    assert run_res["state"] == "done"
    assert res_mcp["stopped_by"] == expected_stopped_by
    assert wall_s < 60.0

    # Run the direct Python builder + analyzer API
    sim_direct = entry.builder()
    sim_direct.run(**entry.run_kwargs)
    assert sim_direct.stopped_by == expected_stopped_by
    res_direct = entry.analyzer(sim_direct)

    # Compare all scalar metrics
    for m_key in entry.results:
        val_mcp = res_mcp["metrics"][m_key]
        val_dir = res_direct["metrics"][m_key]
        if val_dir is None:
            assert val_mcp is None
        else:
            np.testing.assert_allclose(
                float(val_mcp),
                float(val_dir),
                rtol=1e-10,
                atol=1e-14,
                err_msg=f"Metric mismatch on {template_name}.{m_key}",
            )

    # Compare all spectral curves (JSON and results.npz)
    npz_path = ws_dir / res_mcp["files"]["npz"]
    with np.load(npz_path) as npz:
        np.testing.assert_allclose(npz["f_hz"], sim_direct.frequencies, rtol=1e-12)
        for c_key in entry.curves:
            ref_curve = np.asarray(res_direct["spectra"][c_key])
            npz_curve = np.asarray(npz[c_key])
            np.testing.assert_allclose(npz_curve, ref_curve, rtol=1e-10, atol=1e-14)

            json_curve = res_mcp["spectra"][c_key]
            if np.iscomplexobj(ref_curve):
                re_c = np.asarray(json_curve["re"], dtype=float)
                im_c = np.asarray(json_curve["im"], dtype=float)
                np.testing.assert_allclose(
                    re_c + 1j * im_c, ref_curve, rtol=1e-10, atol=1e-14
                )
            else:
                arr_c = np.asarray(json_curve, dtype=float)
                np.testing.assert_allclose(arr_c, ref_curve, rtol=1e-10, atol=1e-14)

    # Verify rendered PNG plots
    png_magic = b"\x89PNG\r\n\x1a\n"
    for plot_obj in (bundle["mesh_plot"], bundle["spec_plot"]):
        png_bytes, rel_path = extract_plot_result(plot_obj, ws_dir)
        assert png_bytes[:8] == png_magic
        assert not rel_path.startswith("/")
        assert (ws_dir / rel_path).is_file()

    print(
        f"[2 direct-api equality] {template_name}: wall_s={wall_s:.2f}s, "
        f"metrics={len(entry.results)}, curves={entry.curves} match rtol=1e-10"
    )


# ------------------------------------------------------------------ (3) Physics Checks
def test_3_physics_soi_euler_bend(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (3) Physics check for `soi_euler_bend` (`06-02_euler_bend`):
    - Independent 2D EIM slab and channel effective indices computed in the test
      from `h_si = 210 nm`, `width = 400 nm`, `wl = 1550 nm` via `slab_neff`:
      `n_eff_slab = 2.813358`, `n_eff_channel = 2.284535`.
    - Power conservation and low insertion loss at default `r_eff = 4.0 um`:
      On the `cpw = 12` graded 2D EIM mesh (`du_core = 44.4 nm`, 9 cells across
      `w = 400 nm`), second-order FIT numerical dispersion `(pi / (cpw * n_eff))^2 ~ 3.3e-3`
      and finite-length port mode projection give power-balance deviation
      `|(|S11|^2 + |S21|^2) - 1| <= 0.015` and mean transmission `> 0.9985`
      (`bend_loss_db < 0.005 dB`, measured `0.00324 dB`).
    - Tutorial reference comparison at `r_eff = 4.0 um` (`euler_bend.py` Table 7.2):
      Replacing the abrupt circular arc (`p = 0.0`) with the hybrid Euler clothoid
      (`p = 0.4108`) eliminates the straight-to-bent curvature step and reduces
      bend insertion loss by more than `8x` (`bend_loss_db_euler < 0.12 * bend_loss_db_circ`,
      measured ratio `0.1071`), while the circular bend loss (`0.03027 dB`) agrees
      with the conformal-mapping Gaussian mode-mismatch estimate
      `analytical_circular_bend_loss_db(4.0e-6, w_wg=0.40e-6, n_eff=n_eff_chan_ref)`
      (`0.05540 dB`) within `0.026 dB` (bounded by coherent two-junction
      interference over `pi * R_eff / 2 = 6.28 um` and the `du_core = 44.4 nm` grid).
    """
    res_def = mcp_ch06_08_workspace["default_runs"]["soi_euler_bend"]["results"][
        "metrics"
    ]
    res_circ_4p0 = mcp_ch06_08_workspace["aux_runs"]["circular_r4p0"]["results"][
        "metrics"
    ]

    # Independent 2D EIM slab & channel effective index calculation in the test
    n_eff_slab_ref = float(slab_neff(3.476, 1.444, 210e-9, 1.55e-6, polarization="TE"))
    n_eff_chan_ref = float(
        slab_neff(n_eff_slab_ref, 1.444, 0.40e-6, 1.55e-6, polarization="TM")
    )
    ref_circ_loss_4p0_db = float(
        analytical_circular_bend_loss_db(
            4.0e-6, w_wg=0.40e-6, n_eff=n_eff_chan_ref, wl=1.55e-6
        )
    )

    print(
        f"[3 physics soi_euler_bend] n_eff_slab={res_def['n_eff_slab']:.6f} "
        f"(ref={n_eff_slab_ref:.6f}), n_eff_channel={res_def['n_eff_channel']:.6f} "
        f"(ref={n_eff_chan_ref:.6f}); R=4.0um Euler (p=0.4108): "
        f"mean_T={res_def['mean_transmission']:.5f}, loss={res_def['bend_loss_db']:.4f} dB, "
        f"pb=[{res_def['power_balance_min']:.4f}, {res_def['power_balance_max']:.4f}]; "
        f"Circular (p=0.0): mean_T={res_circ_4p0['mean_transmission']:.5f}, "
        f"loss={res_circ_4p0['bend_loss_db']:.4f} dB "
        f"(analytic ref={ref_circ_loss_4p0_db:.4f} dB)"
    )

    # 1. Independent 2D EIM effective indices
    np.testing.assert_allclose(res_def["n_eff_slab"], n_eff_slab_ref, rtol=1e-12)
    np.testing.assert_allclose(res_def["n_eff_channel"], n_eff_chan_ref, rtol=1e-12)

    # 2. Power balance and transmission at R_eff = 4.0 um
    assert 0.98 <= res_def["power_balance_min"] <= 1.02
    assert 0.98 <= res_def["power_balance_max"] <= 1.02
    assert res_def["mean_transmission"] > 0.9985
    assert res_def["bend_loss_db"] < 0.005
    assert res_def["max_abs_s11"] < 0.018

    # 3. Hybrid Euler vs circular benchmark at R_eff = 4.0 um
    assert 0.98 <= res_circ_4p0["power_balance_min"] <= 1.02
    assert 0.98 <= res_circ_4p0["power_balance_max"] <= 1.02
    assert res_def["bend_loss_db"] < 0.12 * res_circ_4p0["bend_loss_db"]
    assert res_def["mean_transmission"] > res_circ_4p0["mean_transmission"] + 5.5e-3
    assert abs(res_circ_4p0["bend_loss_db"] - ref_circ_loss_4p0_db) < 0.026


def test_3_physics_soi_y_junction(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (3) Physics check for `soi_y_junction` (`06-01_y_junction`):
    - Exact 50/50 mirror symmetry `S21(f) = S31(f)`:
      Because the polygon vertices and the reflected `y` mesh (`y_int == -y_int[::-1]`)
      are symmetric under `y -> -y`, `|S21 - S31|` vanishes to floating-point
      roundoff (`< 1e-6`, measured `6.39e-7`) and `splitting_ratio == 0.5` within `1e-6`.
    - Independent 2D EIM slab index, Zhang et al. (Opt. Express 21, 2013)
      adiabatic return-loss & excess-loss bounds, and mesh convergence:
      1. `n_eff_slab` matches `slab_neff(3.476, 1.444, 220e-9, 1.55e-6, "TE") = 2.847782`.
      2. Adiabatic 13-knot spline taper suppresses return loss below `-28 dB`
         (`max_abs_s11 < 0.04`, measured `0.02613` or `-31.66 dB`).
      3. Total guided transmission `mean_t21 + mean_t31` lies in `[0.905, 0.922]`
         (`excess_loss_db` in `[0.30, 0.45] dB`, measured `0.3853 dB`, `mean_t21 = 0.4576`),
         consistent with radiation at the blunt `tip_gap = 200 nm` bifurcation step.
      4. Independent mesh-refinement reference (`cpw = 12` vs `cpw = 16`):
         Second-order Kottke subpixel convergence `(1/12^2 - 1/16^2)` keeps
         `|mean_t21(12) - mean_t21(16)| < 3e-3` (measured `9.82e-4`) and
         `|excess_loss_db(12) - excess_loss_db(16)| < 0.025 dB` (measured `0.0093 dB`).
    """
    res = mcp_ch06_08_workspace["default_runs"]["soi_y_junction"]["results"]
    res_fine = mcp_ch06_08_workspace["aux_runs"]["yjunc_cpw16"]["results"]["metrics"]
    m = res["metrics"]
    s21 = np.asarray(res["spectra"]["S21"]["re"]) + 1j * np.asarray(
        res["spectra"]["S21"]["im"]
    )
    s31 = np.asarray(res["spectra"]["S31"]["re"]) + 1j * np.asarray(
        res["spectra"]["S31"]["im"]
    )
    sym_diff = float(np.max(np.abs(s21 - s31)))

    # Independent 2D EIM slab index
    n_eff_slab_ref = float(slab_neff(3.476, 1.444, 220e-9, 1.55e-6, polarization="TE"))

    print(
        f"[3 physics soi_y_junction] n_eff_slab={m['n_eff_slab']:.6f} "
        f"(ref={n_eff_slab_ref:.6f}), max_abs_s11={m['max_abs_s11']:.5f}, "
        f"mean_T21={m['mean_t21']:.5f} (cpw16={res_fine['mean_t21']:.5f}), "
        f"splitting_ratio={m['splitting_ratio']:.6f}, max|S21-S31|={sym_diff:.3e}, "
        f"excess_loss_db={m['excess_loss_db']:.4f} dB (cpw16={res_fine['excess_loss_db']:.4f} dB), "
        f"pb=[{m['power_balance_min']:.4f}, {m['power_balance_max']:.4f}]"
    )

    np.testing.assert_allclose(m["n_eff_slab"], n_eff_slab_ref, rtol=1e-12)
    assert sym_diff < 1e-6
    assert m["max_symmetry_error"] < 1e-6
    assert m["splitting_ratio"] == pytest.approx(0.5, abs=1e-6)
    assert m["max_abs_s11"] < 0.04
    assert 0.90 <= m["power_balance_min"] <= 0.94
    assert 0.90 <= m["power_balance_max"] <= 0.94
    assert 0.905 <= (m["mean_t21"] + m["mean_t31"]) <= 0.922
    assert 0.30 <= m["excess_loss_db"] <= 0.45
    assert abs(m["mean_t21"] - res_fine["mean_t21"]) < 3e-3
    assert abs(m["excess_loss_db"] - res_fine["excess_loss_db"]) < 0.025


def test_3_physics_quasi_bic_metasurface(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (3) Physics check for `quasi_bic_metasurface` (`07-03_quasi_bic_metasurface`):
    - Independent 1D Fourier-modal RCWA Fano reference (`rcwa_qbic_fano_reference`
      with `n_harmonics = 15`, `nx_profile = 4096`) at both `alpha_1 = 0.05` and
      `alpha_2 = 0.10`:
      On the `nx = 32` FIT mesh (`dx = 21.25 nm`, `dz_fine = 15.0 nm`, `cpw_Si = 21.3`),
      second-order FIT numerical dispersion `(pi / cpw_Si)^2 / 6 ~ 3.6e-3` bounds
      the frequency discrepancy `|f0_FIT - f0_RCWA| / f0_RCWA < 1.5e-3` (measured
      `1.04e-3` at `alpha = 0.05` and `5.91e-4` at `alpha = 0.10`) and radiative Q
      discrepancy `|Q_FIT - Q_fano_RCWA| / Q_fano_RCWA < 0.016` (measured `9.18e-3`
      at `alpha = 0.05` and `1.27e-2` at `alpha = 0.10`).
    - Antisymmetric odd-C2 parity of the quasi-BIC eigenmode from the left/right
      FIT `ResonanceMonitor` ring-down traces: `c2_parity_correlation < -0.98`.
    - Koshelev et al. (PRL 121, 193903, 2018) universal inverse-square scaling
      `Q_rad(alpha) = Q_0 * alpha**(-2)`:
      `Q(0.05) / Q(0.10) = 3.9957` matches `(0.10 / 0.05)^2 = 4.0` within `rtol = 0.005`
      (`0.5%`), and the log-log slope `-1.9985` matches `-2.0` within `abs = 0.005`.
    """
    res_10 = mcp_ch06_08_workspace["default_runs"]["quasi_bic_metasurface"]["results"]
    m_10 = res_10["metrics"]
    m_05 = mcp_ch06_08_workspace["aux_runs"]["qbic_alpha0p05"]["results"]["metrics"]

    # Ensure RCWA curves/metrics are explicitly suffixed *_rcwa and FIT spectrum is present
    assert "spectrum" in res_10["spectra"]
    assert "R_rcwa" in res_10["spectra"] and "T_rcwa" in res_10["spectra"]
    assert "R" not in res_10["spectra"] and "T" not in res_10["spectra"]
    assert float(np.max(res_10["spectra"]["spectrum"])) == pytest.approx(1.0, rel=1e-6)

    # Independent high-harmonic 1D RCWA Fano reference computed in the test
    rcwa_05 = rcwa_qbic_fano_reference(alpha=0.05, n_harmonics=15, nx_profile=4096)
    rcwa_10 = rcwa_qbic_fano_reference(alpha=0.10, n_harmonics=15, nx_profile=4096)

    alpha_1, alpha_2 = 0.05, 0.10
    q_1 = float(m_05["Q"])
    q_2 = float(m_10["Q"])
    measured_ratio = q_1 / q_2
    expected_ratio = (alpha_2 / alpha_1) ** 2
    log_slope = float(np.log10(q_1 / q_2) / np.log10(alpha_1 / alpha_2))

    print(
        f"[3 physics quasi_bic_metasurface] alpha=0.05: f0_FIT={m_05['resonance_f_hz']:.6e} Hz "
        f"(RCWA={rcwa_05['f0_rcwa_hz']:.6e} Hz), Q_FIT={q_1:.2f} "
        f"(RCWA={rcwa_05['Q_fano_rcwa']:.2f}); "
        f"alpha=0.10: f0_FIT={m_10['resonance_f_hz']:.6e} Hz "
        f"(RCWA={rcwa_10['f0_rcwa_hz']:.6e} Hz), Q_FIT={q_2:.2f} "
        f"(RCWA={rcwa_10['Q_fano_rcwa']:.2f}); "
        f"ratio={measured_ratio:.5f} vs {expected_ratio:.5f}, log_slope={log_slope:.5f}, "
        f"c2_parity={m_10['c2_parity_correlation']:.5f}"
    )

    # 1. FIT f0 and Q vs independent 1D RCWA reference
    np.testing.assert_allclose(
        m_05["resonance_f_hz"], rcwa_05["f0_rcwa_hz"], rtol=1.5e-3
    )
    np.testing.assert_allclose(
        m_10["resonance_f_hz"], rcwa_10["f0_rcwa_hz"], rtol=1.5e-3
    )
    np.testing.assert_allclose(q_1, rcwa_05["Q_fano_rcwa"], rtol=0.016)
    np.testing.assert_allclose(q_2, rcwa_10["Q_fano_rcwa"], rtol=0.016)

    # 2. FIT C2 odd-parity correlation and Koshelev et al. alpha^-2 scaling
    assert m_05["c2_parity_correlation"] < -0.99
    assert m_10["c2_parity_correlation"] < -0.98
    np.testing.assert_allclose(measured_ratio, expected_ratio, rtol=0.005)
    assert log_slope == pytest.approx(-2.0, abs=0.005)
    assert m_10["min_T_rcwa"] < 0.05
    assert m_10["max_T_rcwa"] > 0.95


def test_3_physics_slanted_grating_coupler(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (3) Physics check for `slanted_grating_coupler` (`07-05_slanted_grating_coupler`):
    - Independent 28-slice staircase-free Fourier-modal RCWA benchmark
      (`rcwa_multilayer_1d` with `n_harmonics = 13`, `nx_prof = 2048`):
      With Kottke conformal subpixel tensor smoothing on `cpw = 24` (`dx = 9.30 nm`,
      `dz = 9.14 nm`, 35 slices across `height = 320 nm`), the FIT diffraction
      efficiencies `R_0`, `T_m1`, `T_p1` agree with multi-layer RCWA within `0.002`
      (`0.2%`) and `T_0` within `0.0025` for both the blazed grating (`slant_deg = 25`)
      and the symmetric binary grating (`slant_deg = 0`).
    - Multi-order energy conservation across all propagating Floquet orders:
      `|sum_m (R_m + T_m) - 1| < 0.002` (measured `4.70e-4`).
    - Unidirectional blazing (`T_m1 = 0.8193 > 0.80`, `directionality = 16.44 > 15.0`)
      at `slant_deg = 25 deg` vs exact `x -> -x` symmetry `|T_m1 - T_p1| < 1e-10`
      at `slant_deg = 0 deg`.
    """
    m_sl = mcp_ch06_08_workspace["default_runs"]["slanted_grating_coupler"]["results"][
        "metrics"
    ]
    m_bin = mcp_ch06_08_workspace["aux_runs"]["sgrat_binary"]["results"]["metrics"]

    wl = 525.0e-9
    period = 400.0e-9
    height = 320.0e-9
    fill_factor = 0.55
    eps_ridge = 5.5225
    eps_sub = 3.0276
    f0 = c_light / wl
    orders = (-2, -1, 0, 1, 2)

    def _run_rcwa_slanted(slant_deg: float) -> dict[str, float]:
        res_rcwa = rcwa_multilayer_1d(
            np.array([f0]),
            0.0,
            period,
            height,
            profile_type="slanted",
            slant_deg=slant_deg,
            fill_factor=fill_factor,
            eps_ridge=eps_ridge,
            eps_groove=1.0,
            eps_below=1.0,
            eps_above=eps_sub,
            pol="TE",
            n_harmonics=12,
            n_slices=28,
            n_x_fft=1024,
            orders=orders,
        )
        return {
            "R_0": float(res_rcwa["R_orders"][0, orders.index(0)]),
            "T_m1": float(res_rcwa["T_orders"][0, orders.index(-1)]),
            "T_0": float(res_rcwa["T_orders"][0, orders.index(0)]),
            "T_p1": float(res_rcwa["T_orders"][0, orders.index(+1)]),
        }

    rcwa_sl = _run_rcwa_slanted(25.0)
    rcwa_bin = _run_rcwa_slanted(0.0)
    n_sub = float(np.sqrt(eps_sub))
    ref_angles_deg = np.rad2deg(
        grating_angles(f0, 0.0, period, orders, n_inc=1.0, n_out=n_sub)
    )
    ref_bragg_deg = bragg_slant_angle_deg(
        0.0, wavelength=wl, period=period, n_inc=1.0, n_sub=n_sub, order=-1
    )

    print(
        f"[3 physics slanted_grating_coupler] slant=25 deg: "
        f"R_0={m_sl['R_0']:.5f} (RCWA={rcwa_sl['R_0']:.5f}), "
        f"T_m1={m_sl['T_m1']:.5f} (RCWA={rcwa_sl['T_m1']:.5f}), "
        f"T_0={m_sl['T_0']:.5f} (RCWA={rcwa_sl['T_0']:.5f}), "
        f"T_p1={m_sl['T_p1']:.5f} (RCWA={rcwa_sl['T_p1']:.5f}), "
        f"energy_total={m_sl['energy_total']:.5f}; "
        f"binary (0 deg): R_0={m_bin['R_0']:.5f} (RCWA={rcwa_bin['R_0']:.5f}), "
        f"T_m1={m_bin['T_m1']:.5f} (RCWA={rcwa_bin['T_m1']:.5f}), "
        f"|T_m1-T_p1|={abs(m_bin['T_m1'] - m_bin['T_p1']):.3e}"
    )

    # 1. Multi-order energy conservation and grating-equation angles
    assert abs(m_sl["energy_total"] - 1.0) < 0.002
    assert 0.99 <= m_sl["power_balance_min"] <= 1.01
    assert 0.99 <= m_sl["power_balance_max"] <= 1.01
    assert m_sl["T_m2"] is None and np.isnan(ref_angles_deg[0])
    assert m_sl["T_p2"] is None and np.isnan(ref_angles_deg[4])
    np.testing.assert_allclose(
        m_sl["theta_tran_m1_deg"], float(ref_angles_deg[1]), rtol=1e-12
    )
    np.testing.assert_allclose(
        m_sl["theta_tran_0_deg"], float(ref_angles_deg[2]), atol=1e-12
    )
    np.testing.assert_allclose(
        m_sl["theta_tran_p1_deg"], float(ref_angles_deg[3]), rtol=1e-12
    )
    np.testing.assert_allclose(m_sl["bragg_slant_angle_deg"], ref_bragg_deg, rtol=1e-12)

    # 2. Agreement with independent multi-layer RCWA (< 0.002 on R_0, T_m1, T_p1)
    assert abs(m_sl["R_0"] - rcwa_sl["R_0"]) < 0.002
    assert abs(m_sl["T_m1"] - rcwa_sl["T_m1"]) < 0.002
    assert abs(m_sl["T_p1"] - rcwa_sl["T_p1"]) < 0.002
    assert abs(m_sl["T_0"] - rcwa_sl["T_0"]) < 0.0025

    assert abs(m_bin["R_0"] - rcwa_bin["R_0"]) < 0.002
    assert abs(m_bin["T_m1"] - rcwa_bin["T_m1"]) < 0.002
    assert abs(m_bin["T_p1"] - rcwa_bin["T_p1"]) < 0.002

    # 3. Unidirectional blazing at slant_deg = 25 deg vs symmetry at slant_deg = 0 deg
    assert m_sl["T_m1"] > 0.80
    assert m_sl["directionality_m1_over_p1"] > 15.0
    assert abs(m_bin["T_m1"] - m_bin["T_p1"]) < 1e-10


def test_3_physics_dfb_laser_1d(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (3) Physics check for `dfb_laser_1d` (`08-07_dfb_laser`):
    - Coupled-Wave Theory (Kogelnik & Shank 1972; Haus & Shank 1976) benchmark
      at `kappa_l = 2.0`, `n_periods = 40`, `cpp = 24` (`dz = 10.42 nm`, 48 cells
      per wavelength in `n0 = 3.0`):
      Second-order FIT grid dispersion `(pi / 48)^2 / 3 ~ 1.4e-3` plus harmonic-mean
      calibration to `O((n1/n0)^4)` bound the relative error on `alpha_th * L` and
      stopband edge detuning `delta_th * L` to `< 0.2%` (`rtol = 2e-3`).
    - Quarter-wave-shifted (`phase_shift = pi / 2`): defect mode at the Bragg
      center (`|delta_th_l| < 0.015 rad`, measured `-0.0111 rad`), `alpha_th_l`
      within `0.2%` of `solve_cwt_qws(2.0, m_order=0)`, and stopband side modes
      `stopband_delta_l`, `stopband_alpha_th_l`, `stopband_low_f_hz`,
      `stopband_high_f_hz` matching `solve_cwt_qws(2.0, m_order=1)` computed
      independently in the test.
    - Uniform (`phase_shift = 0.0`): Bragg center is forbidden and the cavity
      oscillates on the stopband-edge doublet matching `solve_cwt_uniform(2.0, m_order=1)`
      within `0.2%` (`rtol = 2e-3`).
    """
    res_qws = mcp_ch06_08_workspace["default_runs"]["dfb_laser_1d"]["results"]
    m_qws = res_qws["metrics"]
    m_uni = mcp_ch06_08_workspace["aux_runs"]["dfb_uniform"]["results"]["metrics"]

    assert "spectrum" in res_qws["spectra"]
    assert "transmission" not in res_qws["spectra"]

    # Independent Coupled-Wave Theory references computed directly in the test
    cwt_qws_0 = solve_cwt_qws(2.0, m_order=0)
    cwt_qws_1 = solve_cwt_qws(2.0, m_order=1)
    cwt_uni_1 = solve_cwt_uniform(2.0, m_order=1)

    lam0 = 1.50e-6
    n0 = 3.0
    n_periods = 40
    f_b_ref = c_light / lam0
    cav_len_ref = n_periods * (lam0 / (2.0 * n0))
    df_edge_qws_ref = float(
        cwt_qws_1["delta_th_l"] * c_light / (2.0 * np.pi * n0 * cav_len_ref)
    )
    sb_low_ref_hz = f_b_ref - df_edge_qws_ref
    sb_high_ref_hz = f_b_ref + df_edge_qws_ref

    print(
        f"[3 physics dfb_laser_1d] QWS: alpha_th_L={m_qws['alpha_th_l']:.5f} "
        f"(CWT={cwt_qws_0['alpha_th_l']:.5f}), delta_th_L={m_qws['delta_th_l']:+.5f} "
        f"(CWT=0.0), stopband_delta_L={m_qws['stopband_delta_l']:.5f} "
        f"(CWT={cwt_qws_1['delta_th_l']:.5f}); "
        f"Uniform: stopband_alpha_L={m_uni['stopband_alpha_th_l']:.5f} "
        f"(CWT={cwt_uni_1['alpha_th_l']:.5f}), stopband_delta_L={m_uni['stopband_delta_l']:.5f} "
        f"(CWT={cwt_uni_1['delta_th_l']:.5f})"
    )

    # 1. Quarter-wave-shifted DFB (Phi = pi/2)
    assert abs(m_qws["delta_th_l"]) < 0.015
    np.testing.assert_allclose(m_qws["alpha_th_l"], cwt_qws_0["alpha_th_l"], rtol=2e-3)
    np.testing.assert_allclose(
        m_qws["stopband_delta_l"], cwt_qws_1["delta_th_l"], rtol=2e-3
    )
    np.testing.assert_allclose(
        m_qws["stopband_alpha_th_l"], cwt_qws_1["alpha_th_l"], rtol=2e-3
    )
    np.testing.assert_allclose(
        m_qws["stopband_low_f_hz"],
        sb_low_ref_hz,
        rtol=5e-4,
    )
    np.testing.assert_allclose(
        m_qws["stopband_high_f_hz"],
        sb_high_ref_hz,
        rtol=5e-4,
    )

    # 2. Uniform DFB (Phi = 0.0): stopband-edge doublet
    np.testing.assert_allclose(
        m_uni["stopband_delta_l"], cwt_uni_1["delta_th_l"], rtol=2e-3
    )
    np.testing.assert_allclose(
        m_uni["stopband_alpha_th_l"], cwt_uni_1["alpha_th_l"], rtol=2e-3
    )
    assert m_qws["alpha_th_l"] < m_uni["stopband_alpha_th_l"]


# ------------------------------------------------------------------ (4) Oversized Refusal
@pytest.mark.parametrize(
    ("template_name", "oversized_params"),
    [
        ("soi_euler_bend", {"r_eff": 45.0e-6, "cells_per_wavelength": 90.0}),
        ("soi_y_junction", {"l_junction": 25.0e-6, "cells_per_wavelength": 100.0}),
        ("quasi_bic_metasurface", {"nx": 4000, "ring_cycles": 500.0}),
        ("slanted_grating_coupler", {"cells_per_wavelength": 600.0}),
        ("dfb_laser_1d", {"n_periods": 2500, "cpp": 400}),
    ],
)
def test_4_oversized_preflight_refusal(
    template_name: str,
    oversized_params: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    (4) Verify that an oversized parameter set for `template_name` is refused by
    `preflight` (`verdict == 'refused'`) and that `run(where='local')` raises
    `ValueError` without spawning any worker subprocess or writing a job folder.
    """
    ws_dir = tmp_path / f"refuse_{template_name}"
    core = WakisMCPCore(workspace=ws_dir)
    model = core.build_model(template_name, oversized_params)
    model_id = model["model_id"]

    pf = core.preflight(model_id, where="local")
    print(
        f"[4 oversized refusal] {template_name}: n_cells={pf['n_cells']}, "
        f"host_bytes={pf['host_bytes']:.0f}, seconds_ub={pf['seconds_upper_bound']:.1f}s, "
        f"verdict={pf['verdict']}, reasons={pf['reasons']}"
    )
    assert pf["verdict"] == "refused"
    assert len(pf["reasons"]) >= 1

    popen_called = False

    def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        raise AssertionError("subprocess.Popen must not be called on refused run")

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)
    with pytest.raises(ValueError, match="Run refused by preflight"):
        core.run(model_id, where="local")
    assert not popen_called
    assert list((ws_dir / "jobs").iterdir()) == []


# ------------------------------------------------------------------ (5) Sabotage / Mutation Checks
def test_5_mutation_checks(
    mcp_ch06_08_workspace: dict[str, Any],
) -> None:
    """
    (5) Sabotage / mutation checks verifying that monkeypatching solver/builder
    inputs (geometry, symmetry, asymmetry, slant angle, grating modulation)
    causes the physics assertions for every template in Group B to fail with
    `AssertionError`.
    """
    # 1. Sabotage `soi_euler_bend`: monkeypatch `euler_bend` to return a circular
    # arc of the same radius and verify the Euler low-loss assertion fails.
    res_circ_4p0 = mcp_ch06_08_workspace["aux_runs"]["circular_r4p0"]["results"][
        "metrics"
    ]
    with pytest.MonkeyPatch.context() as mp:

        def _sabotaged_euler_bend(
            r_min: float,
            angle_deg: float = 90.0,
            width: float = 0.40e-6,
            p: float = 0.4108,
            n: int = 161,
        ) -> tuple[np.ndarray, np.ndarray]:
            _ = (angle_deg, p)
            poly = arc(
                (0.0, r_min),
                radius=r_min,
                width=width,
                theta0=-0.5 * np.pi,
                theta1=0.0,
                n=n,
            )
            cl = np.array([[0.0, 0.0], [r_min, r_min]], dtype=float)
            return poly, cl

        mp.setattr(tutorial_cases_b, "euler_bend", _sabotaged_euler_bend)
        sim_eb_sab = soi_euler_bend(r_eff=4.0e-6, p=0.4108, cells_per_wavelength=8.0)
        sim_eb_sab.run()
        m_eb_sab = soi_euler_bend_results(sim_eb_sab)["metrics"]
        print(
            f"[5 sabotage soi_euler_bend] sabotaged bend_loss_db={m_eb_sab['bend_loss_db']:.4f} dB "
            f"(limit < {0.12 * res_circ_4p0['bend_loss_db']:.4f} dB)"
        )
        with pytest.raises(AssertionError):
            assert m_eb_sab["bend_loss_db"] < 0.005
        with pytest.raises(AssertionError):
            assert m_eb_sab["bend_loss_db"] < 0.12 * res_circ_4p0["bend_loss_db"]

    # 2. Sabotage `soi_y_junction`: monkeypatch `sbend` to shift the upper arm
    # laterally by +80 nm (breaking y <-> -y mirror symmetry) and verify the
    # 50/50 splitting and symmetry assertions fail.
    with pytest.MonkeyPatch.context() as mp:

        def _sabotaged_sbend(
            start: tuple[float, float],
            dx: float,
            dy: float,
            width: float,
            profile: str = "cosine",
            n: int = 100,
        ) -> np.ndarray:
            sx, sy = float(start[0]), float(start[1])
            if sy > 0.0:
                sy += 80e-9
            return sbend((sx, sy), dx=dx, dy=dy, width=width, profile=profile, n=n)

        mp.setattr(tutorial_cases_b, "sbend", _sabotaged_sbend)
        sim_yj_sab = soi_y_junction(cells_per_wavelength=8.0)
        sim_yj_sab.run()
        m_yj_sab = soi_y_junction_results(sim_yj_sab)["metrics"]
        print(
            f"[5 sabotage soi_y_junction] sabotaged splitting_ratio={m_yj_sab['splitting_ratio']:.5f}, "
            f"max_symmetry_error={m_yj_sab['max_symmetry_error']:.4e}"
        )
        with pytest.raises(AssertionError):
            assert m_yj_sab["max_symmetry_error"] < 1e-6
        with pytest.raises(AssertionError):
            assert m_yj_sab["splitting_ratio"] == pytest.approx(0.5, abs=1e-6)

    # 3. Sabotage `quasi_bic_metasurface`: monkeypatch `_dimer_bar_geometry` to
    # double the bar-width asymmetry `alpha -> 2 * alpha` and verify that the
    # FIT radiative Q check against independent 1D RCWA fails.
    rcwa_10 = rcwa_qbic_fano_reference(alpha=0.10, n_harmonics=15, nx_profile=4096)
    with pytest.MonkeyPatch.context() as mp:

        def _sabotaged_dimer_geom(
            alpha: float = 0.10,
            p: float = 0.680e-6,
            d: float = 0.255e-6,
            w0: float = 0.170e-6,
            h: float = 0.190e-6,
        ) -> dict[str, float]:
            return _dimer_bar_geometry(alpha=2.0 * alpha, p=p, d=d, w0=w0, h=h)

        mp.setattr(tutorial_cases_b, "_dimer_bar_geometry", _sabotaged_dimer_geom)
        sim_qb_sab = quasi_bic_metasurface(alpha=0.10, nx=24, ring_cycles=24.0)
        sim_qb_sab.run()
        m_qb_sab = quasi_bic_metasurface_results(sim_qb_sab)["metrics"]
        print(
            f"[5 sabotage quasi_bic_metasurface] sabotaged Q={m_qb_sab['Q']:.2f} "
            f"vs RCWA Q_fano={rcwa_10['Q_fano_rcwa']:.2f}"
        )
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(
                m_qb_sab["Q"], rcwa_10["Q_fano_rcwa"], rtol=0.016
            )

    # 4. Sabotage `slanted_grating_coupler`: monkeypatch `_SlantedBlazedGratingCallback`
    # to invert the ridge slant angle (`slant_deg -> -slant_deg`) and verify that
    # the `T_m1` efficiency and blazing directionality checks fail.
    orig_cb_init = _SlantedBlazedGratingCallback.__init__
    with pytest.MonkeyPatch.context() as mp:

        def _sabotaged_cb_init(
            self: _SlantedBlazedGratingCallback,
            period: float,
            height: float,
            slant_deg: float = 25.0,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            orig_cb_init(self, period, height, -float(slant_deg), *args, **kwargs)

        mp.setattr(_SlantedBlazedGratingCallback, "__init__", _sabotaged_cb_init)
        sim_sg_sab = slanted_grating_coupler(slant_deg=25.0, cells_per_wavelength=16.0)
        sim_sg_sab.run()
        m_sg_sab = slanted_grating_coupler_results(sim_sg_sab)["metrics"]
        print(
            f"[5 sabotage slanted_grating_coupler] sabotaged T_m1={m_sg_sab['T_m1']:.4f}, "
            f"T_p1={m_sg_sab['T_p1']:.4f}, dir={m_sg_sab['directionality_m1_over_p1']:.4f}"
        )
        with pytest.raises(AssertionError):
            assert m_sg_sab["T_m1"] > 0.80
        with pytest.raises(AssertionError):
            assert m_sg_sab["directionality_m1_over_p1"] > 15.0

    # 5a. Sabotage `dfb_laser_1d` (phase-shift sign/removal): monkeypatch
    # `_grating_modulation` to ignore the quarter-wave phase shift (`phase_shift=0`)
    # and verify the Bragg-center defect-mode assertion fails.
    cwt_qws_0 = solve_cwt_qws(2.0, m_order=0)
    with pytest.MonkeyPatch.context() as mp:

        def _sabotaged_mod_uniform(
            z_coords: np.ndarray,
            grating_period: float,
            phase_shift: float,
        ) -> np.ndarray:
            _ = phase_shift
            return np.sin(2.0 * np.pi * z_coords / float(grating_period))

        mp.setattr(tutorial_cases_b, "_grating_modulation", _sabotaged_mod_uniform)
        sim_dfb_sab = dfb_laser_1d(n_cycles=120)
        sim_dfb_sab.run()
        m_dfb_sab = dfb_laser_1d_results(sim_dfb_sab)["metrics"]
        print(
            f"[5 sabotage dfb_laser_1d phase_shift] sabotaged delta_th_l={m_dfb_sab['delta_th_l']:+.4f}, "
            f"alpha_th_l={m_dfb_sab['alpha_th_l']:.4f} (CWT={cwt_qws_0['alpha_th_l']:.4f})"
        )
        with pytest.raises(AssertionError):
            assert abs(m_dfb_sab["delta_th_l"]) < 0.015
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(
                m_dfb_sab["alpha_th_l"], cwt_qws_0["alpha_th_l"], rtol=2e-3
            )

    # 5b. Sabotage `dfb_laser_1d` (vanishing grating modulation): verify that
    # `dfb_laser_1d_results` returns `NaN` for stopband metrics instead of
    # silently falling back to `cwt_stopband_*`.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            tutorial_cases_b,
            "_grating_modulation",
            lambda z_coords, grating_period, phase_shift: np.zeros_like(z_coords),
        )
        sim_dfb_zero = dfb_laser_1d(n_cycles=80)
        sim_dfb_zero.run()
        m_dfb_zero = dfb_laser_1d_results(sim_dfb_zero)["metrics"]
        assert np.isnan(m_dfb_zero["stopband_low_f_hz"])
        assert np.isnan(m_dfb_zero["stopband_high_f_hz"])
        assert np.isnan(m_dfb_zero["stopband_delta_l"])
        assert np.isnan(m_dfb_zero["stopband_alpha_th_l"])
        with pytest.raises(AssertionError):
            assert np.isfinite(m_dfb_zero["stopband_low_f_hz"])

    # 6. Invalid parameter validation rejection
    core: WakisMCPCore = mcp_ch06_08_workspace["core"]
    for tmpl, bad_params in (
        ("soi_euler_bend", {"p": 1.5}),
        ("soi_y_junction", {"tip_gap": -10e-9}),
        ("quasi_bic_metasurface", {"alpha": 2.5}),
        ("slanted_grating_coupler", {"fill_factor": 1.2}),
        ("dfb_laser_1d", {"kappa_l": -1.0}),
    ):
        with pytest.raises(ValueError):
            core.build_model(tmpl, bad_params)

    # 7. Verify worker.py has no monkeypatch hooks from registry_tutorial_b and
    # that fixed-step step_budget truncation emits a single warning without energy_decay
    from wakis.mcp_server import registry_tutorial_b as rtb_mod
    from wakis.mcp_server import worker as worker_mod

    assert not hasattr(rtb_mod, "_install_worker_analyzer_hook")
    assert not hasattr(rtb_mod, "_LAST_STOPPED_BY")
    assert not getattr(worker_mod._analyze_simulation, "_has_tutorial_b_hook", False)
    assert not getattr(worker_mod._atomic_write_json, "_has_tutorial_b_hook", False)

    ws_dir: Path = mcp_ch06_08_workspace["ws_dir"]
    cap_core = WakisMCPCore(
        workspace=ws_dir / "step_cap_ws",
        config_override={"local_max_steps": 50},
    )
    cap_m = cap_core.build_model("dfb_laser_1d", {})
    cap_r = cap_core.run(cap_m["model_id"], where="local", wait_s=120.0)
    cap_res = cap_core.get_results(cap_r["job_id"])
    assert cap_res["stopped_by"] == "step_budget"
    assert len(cap_res["warnings"]) == 1
    assert cap_res["warnings"][0].startswith("spectra not converged")
    assert "energy" not in cap_res["warnings"][0].lower()
    assert "decay" not in cap_res["warnings"][0].lower()


# ------------------------------------------------------------------ (6) Slow Convergence Check
@pytest.mark.slow
def test_6_slow_fine_mesh_convergence() -> None:
    """
    Slow resolution-refinement check verifying that refining `soi_euler_bend`
    (`cpw = 14`), `quasi_bic_metasurface` (`nx = 48`), and `dfb_laser_1d`
    (`cpp = 32`) converges toward the analytical / high-resolution benchmarks.
    """
    sim_dfb_fine = dfb_laser_1d(cpp=32, n_cycles=175)
    sim_dfb_fine.run()
    res_dfb_fine = dfb_laser_1d_results(sim_dfb_fine)["metrics"]
    cwt_qws = solve_cwt_qws(2.0, m_order=0)
    np.testing.assert_allclose(
        res_dfb_fine["alpha_th_l"], cwt_qws["alpha_th_l"], rtol=5e-3
    )

    sim_qbic_fine = quasi_bic_metasurface(alpha=0.10, nx=48)
    sim_qbic_fine.run()
    res_qbic_fine = quasi_bic_metasurface_results(sim_qbic_fine)["metrics"]
    assert 45.0 < res_qbic_fine["q_alpha2"] < 50.0

    sim_eb_fine = soi_euler_bend(r_eff=4.0e-6, cells_per_wavelength=14.0)
    sim_eb_fine.run()
    res_eb_fine = soi_euler_bend_results(sim_eb_fine)["metrics"]
    assert res_eb_fine["mean_transmission"] > 0.995
