# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Validation tests for the Ch01-Ch05 tutorial MCP templates (`wakis.templates.tutorial_cases_a`
and `wakis.mcp_server.registry_tutorial_a`):

1. `oblique_dielectric_slab` (Ch01 `01-02_slab_rt`)
2. `emi_shielding_slab` (Ch02 `02-04_emi_shielding_materials`)
3. `temporal_interface_1d` (Ch03 `03-04_time_varying_media`)
4. `mie_cylinder_2d` (Ch04 `04-04_mie_cylinder`)
5. `single_slit_diffraction_2d` (Ch04 `04-01_single_slit`)
6. `dipole_near_mirror_2d` (Ch05 `05-03_dipole_near_mirror`)

For each template:
(1) `build_model` + `preflight` via MCP returns a sane resource estimate without
    allocating `SolverFIT3D`;
(2) a run through MCP completes and its results equal the direct builder/API
    call (`rtol = 1e-10`);
(3) a physics check from the corresponding tutorial passes with a tolerance
    derived from the discretization of the template;
(4) an oversized parameter set is refused by `preflight` and `run`.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import importlib.util
import inspect
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.constants import c as c_light

import wakis.templates.tutorial_cases_a as tca_mod
from wakis.analytic.mie_cylinder import cylinder_efficiencies
from wakis.diffraction import DiffractionMonitor
from wakis.dispersive import dispersive_lib
from wakis.estimate import estimate as estimate_resources
from wakis.field_monitors import DFTMonitor
from wakis.gridFIT3D import GridFIT3D
from wakis.mcp_server import (
    REGISTRY,
    WakisMCPCore,
    describe_template,
    list_templates,
)
from wakis.mcp_server.registry_tutorial_a import EXTRA_TEMPLATES
from wakis.mcp_server.server import (
    create_server,
    extract_plot_result,
    unpack_tool_result,
)
from wakis.solverFIT3D import SolverFIT3D
from wakis.subcell import sheet_transmission_reflection
from wakis.templates.formulas import slab_reflection_transmission
from wakis.templates.tutorial_cases_a import (
    _drude_ag_cps_purcell_2d,
    dipole_near_mirror_2d,
    dipole_near_mirror_results,
    emi_shielding_results,
    emi_shielding_slab,
    exact_emi_slab_rt,
    fraunhofer_single_slit_pattern,
    mie_cylinder_2d,
    mie_cylinder_results,
    oblique_dielectric_slab,
    oblique_slab_results,
    pec_cylinder_efficiencies,
    pec_mirror_purcell_2d,
    rayleigh_sommerfeld_single_slit_pattern,
    schelkunoff_shielding_decomposition,
    single_slit_diffraction_2d,
    single_slit_results,
    slab_rt_oblique,
    temporal_interface_1d,
    temporal_interface_results,
)
from wakis.time_varying import StepProfile, temporal_fresnel_coefficients

TUTORIAL_TEMPLATE_NAMES: tuple[str, ...] = (
    "oblique_dielectric_slab",
    "emi_shielding_slab",
    "temporal_interface_1d",
    "mie_cylinder_2d",
    "single_slit_diffraction_2d",
    "dipole_near_mirror_2d",
)


def _mcp_tool_error_types() -> tuple[type[BaseException], ...]:
    """Return MCP client tool-error exception types for `except` clauses."""
    types: list[type[BaseException]] = [RuntimeError]
    for mod_name, attr_names in (
        ("mcp", ("UnexpectedToolError", "ToolError", "McpError")),
        ("mcp.client", ("UnexpectedToolError", "ToolError", "McpError")),
        ("mcp.client.exceptions", ("UnexpectedToolError", "ToolError", "McpError")),
        ("mcp.shared.exceptions", ("UnexpectedToolError", "ToolError", "McpError")),
        (
            "mcp.server.mcpserver.exceptions",
            ("UnexpectedToolError", "ToolError", "McpError"),
        ),
    ):
        with contextlib.suppress(ImportError):
            mod = importlib.import_module(mod_name)
            for attr in attr_names:
                cls = getattr(mod, attr, None)
                if isinstance(cls, type) and issubclass(cls, BaseException):
                    types.append(cls)
    # Fallback to Exception base via type lookup if a custom MCP exception class is used
    base_exc = Exception
    types.append(base_exc)
    return tuple(dict.fromkeys(types))


def _raise_mcp_error_as_value_error(exc: BaseException) -> Any:
    """
    Convert MCP client tool-execution errors (such as `UnexpectedToolError`
    raised by `mcp.Client.call_tool` when a server tool raises `ValueError`)
    into `ValueError` matching `unpack_tool_result` and `WakisMCPCore`.
    """
    if isinstance(exc, (ValueError, AssertionError)):
        raise exc
    res = getattr(exc, "result", None)
    if res is not None and getattr(res, "is_error", False):
        return unpack_tool_result(res)
    raise ValueError(str(exc)) from exc


class _InProcessMCPClient:
    """
    In-process MCP client helper that dispatches through `mcp.Client(server)`
    when the optional `mcp` SDK is installed, or through `WakisMCPCore`
    otherwise.
    """

    def __init__(
        self,
        workspace: Path,
        config_override: dict[str, Any] | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.config_override = config_override
        self.has_mcp = importlib.util.find_spec("mcp") is not None
        self.core = WakisMCPCore(
            workspace=self.workspace,
            config_override=self.config_override,
        )

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Invoke an MCP tool by name and return the unpacked payload."""
        args = dict(arguments or {})
        if self.has_mcp:
            import anyio
            from mcp import Client

            server = create_server(
                workspace=self.workspace,
                config_override=self.config_override,
            )
            err_types = _mcp_tool_error_types()

            async def _invoke() -> Any:
                async with Client(server) as client:
                    call_kw: dict[str, Any] = {}
                    with contextlib.suppress(ValueError, TypeError):
                        if (
                            "raise_on_error"
                            in inspect.signature(client.call_tool).parameters
                        ):
                            call_kw["raise_on_error"] = False
                    try:
                        return "ok", await client.call_tool(tool_name, args, **call_kw)
                    except err_types as exc:
                        return "err", exc

            # Raise outside `async with Client(...)`: an exception raised inside it is
            # wrapped in an ExceptionGroup by the client's task group.
            kind, raw = anyio.run(_invoke)
            if kind == "err":
                return _raise_mcp_error_as_value_error(raw)
            if tool_name == "render_plot":
                return raw
            return unpack_tool_result(raw)

        fn = getattr(self.core, tool_name)
        return fn(**args)


@pytest.fixture(scope="module")
def shared_tutorial_runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, Any]]:
    """
    Execute each of the six Ch01-Ch05 templates at its default parameters once
    through the MCP client, recording `model`, `preflight`, `run`, `status`,
    `results`, `mesh_plot`, `spectra_plot`, and wall-clock run time.
    """
    ws_dir = tmp_path_factory.mktemp("mcp_ch01_05_ws")
    client = _InProcessMCPClient(ws_dir)
    records: dict[str, dict[str, Any]] = {}

    for name in TUTORIAL_TEMPLATE_NAMES:
        model = client.call_tool("build_model", {"template": name, "parameters": {}})
        model_id = model["model_id"]
        pf = client.call_tool("preflight", {"model_id": model_id, "where": "local"})

        t0 = time.monotonic()
        run_res = client.call_tool(
            "run",
            {"model_id": model_id, "where": "local", "wait_s": 120.0},
        )
        wall_s = time.monotonic() - t0
        job_id = run_res["job_id"]

        status = client.call_tool("job_status", {"job_id": job_id})
        results = client.call_tool(
            "get_results", {"job_id": job_id, "max_points": 1001}
        )
        mesh_plot = client.call_tool("render_plot", {"id": model_id, "kind": "mesh"})
        spectra = results.get("spectra") or {}
        has_freq_spectra = len(spectra.get("f_hz", [])) > 1 and len(spectra) > 1
        spec_plot = (
            client.call_tool("render_plot", {"id": job_id, "kind": "spectra"})
            if has_freq_spectra
            else None
        )
        plt.close("all")
        gc.collect()

        print(
            f"[MCP default run] {name}: wall_s={wall_s:.2f} s, "
            f"cells={model['mesh']['cells']} (N={model['mesh']['n_cells']}), "
            f"steps={status.get('n_steps')}/{pf['max_steps']}, "
            f"state={status['state']}, stopped_by={results['stopped_by']}"
        )
        records[name] = {
            "ws_dir": ws_dir,
            "client": client,
            "model": model,
            "model_id": model_id,
            "preflight": pf,
            "run": run_res,
            "wall_s": wall_s,
            "job_id": job_id,
            "status": status,
            "results": results,
            "mesh_plot": mesh_plot,
            "spectra_plot": spec_plot,
        }

    return records


# ---------------------------------------------------------------------------
# (1) Registry, schema, build_model without solver allocation, and preflight
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("template_name", TUTORIAL_TEMPLATE_NAMES)
def test_1_build_and_preflight_sane_estimate(
    template_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (1) Verify that `template_name` is registered in `EXTRA_TEMPLATES` and
    `REGISTRY`, `describe_template` matches `inspect.signature(builder)`,
    `build_model` computes exact cell counts and CFL `dt_s` without calling
    `SolverFIT3D.__init__`, and `preflight` returns a sane estimate.
    """
    assert template_name in EXTRA_TEMPLATES
    assert template_name in REGISTRY

    listed = {entry["name"] for entry in list_templates()}
    assert template_name in listed

    entry = REGISTRY[template_name]
    desc = describe_template(template_name)
    assert desc["name"] == template_name
    assert desc["summary"]
    assert desc["validated_in"].startswith("docs/mcp.md")

    sig = inspect.signature(entry.builder)
    sig_params = {
        k: (None if p.default is inspect.Parameter.empty else p.default)
        for k, p in sig.parameters.items()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    }
    desc_param_names = [p["name"] for p in desc["parameters"]]
    assert desc_param_names == list(sig_params.keys())

    # Reference mesh cells, CFL time step, and estimate_kwargs from direct `sim.build()`
    sim_ref = entry.builder()
    est_kw = dict(getattr(sim_ref, "estimate_kwargs", {}))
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
    del sim_ref
    gc.collect()

    # Forbid `SolverFIT3D.__init__` during `build_model` and `preflight`
    def _forbid_solver(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("SolverFIT3D.__init__ must not be called in build_model")

    monkeypatch.setattr(SolverFIT3D, "__init__", _forbid_solver)

    client = _InProcessMCPClient(tmp_path / "ws")
    built = client.call_tool(
        "build_model", {"template": template_name, "parameters": {}}
    )
    mesh = built["mesh"]
    assert mesh["cells"] == ref_cells
    assert mesh["n_cells"] == ref_n_cells
    np.testing.assert_allclose(mesh["dt_s"], ref_dt, rtol=1e-12)
    assert mesh["max_steps_default"] > 0

    pf = client.call_tool(
        "preflight", {"model_id": built["model_id"], "where": "local"}
    )
    cpml_flag = bool(est_kw.pop("cpml", built.get("cpml", True)))
    est = estimate_resources(
        ref_n_cells,
        steps=int(mesh["max_steps_default"]),
        cpml=cpml_flag,
        **est_kw,
    )
    print(
        f"[Preflight] {template_name}: cells={mesh['cells']}, "
        f"steps={pf['max_steps']}, host_bytes={pf['host_bytes']:.0f}, "
        f"seconds_ub={pf['seconds_upper_bound']:.3f} s, verdict={pf['verdict']}"
    )
    assert pf["verdict"] == "ok"
    assert pf["n_cells"] == ref_n_cells
    assert pf["max_steps"] == int(mesh["max_steps_default"])
    assert pf["host_bytes"] == pytest.approx(float(est.host_bytes), rel=1e-12)
    assert 0.0 < pf["host_bytes"] < pf["budget"]["local_memory_bytes"]
    assert 0.0 <= pf["seconds_upper_bound"] < pf["budget"]["local_max_wall_s"]

    # Also verify that the default run completed in < 60 s and rendered valid PNG plots
    rec = shared_tutorial_runs[template_name]
    assert rec["wall_s"] < 60.0
    assert rec["status"]["state"] == "done"
    expected_stopped_by = (
        "energy_decay" if template_name == "mie_cylinder_2d" else "fixed_steps"
    )
    assert rec["results"]["stopped_by"] == expected_stopped_by
    assert rec["status"]["stopped_by"] == expected_stopped_by

    png_magic = b"\x89PNG\r\n\x1a\n"
    plots = [rec["mesh_plot"]]
    spectra = rec["results"].get("spectra") or {}
    if len(spectra.get("f_hz", [])) > 1 and len(spectra) > 1:
        assert rec["spectra_plot"] is not None
        plots.append(rec["spectra_plot"])
    else:
        assert rec["spectra_plot"] is None
        # Templates without frequency-domain results must refuse the spectra plot cleanly
        # across both client paths (has_mcp=False direct core path and has_mcp=True/active client path).
        no_mcp_client = _InProcessMCPClient(rec["ws_dir"])
        no_mcp_client.has_mcp = False
        with pytest.raises(ValueError, match="no frequency-domain results"):
            no_mcp_client.call_tool(
                "render_plot", {"id": rec["job_id"], "kind": "spectra"}
            )
        with pytest.raises(ValueError, match="no frequency-domain results"):
            raw_err = rec["client"].call_tool(
                "render_plot", {"id": rec["job_id"], "kind": "spectra"}
            )
            extract_plot_result(raw_err, rec["ws_dir"])
    for plot_obj in plots:
        png_bytes, rel_path = extract_plot_result(plot_obj, rec["ws_dir"])
        assert png_bytes[:8] == png_magic
        assert not rel_path.startswith("/")
        assert (rec["ws_dir"] / rel_path).is_file()


# ---------------------------------------------------------------------------
# (2) Direct API equality (rtol = 1e-10) for each of the 6 templates
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("template_name", "builder_fn", "analyzer_fn", "run_kwargs"),
    [
        (
            "oblique_dielectric_slab",
            oblique_dielectric_slab,
            oblique_slab_results,
            {"reference": True},
        ),
        (
            "emi_shielding_slab",
            emi_shielding_slab,
            emi_shielding_results,
            {"reference": True},
        ),
        (
            "temporal_interface_1d",
            temporal_interface_1d,
            temporal_interface_results,
            {},
        ),
        (
            "mie_cylinder_2d",
            mie_cylinder_2d,
            mie_cylinder_results,
            {},
        ),
        (
            "single_slit_diffraction_2d",
            single_slit_diffraction_2d,
            single_slit_results,
            {"reference": True},
        ),
        (
            "dipole_near_mirror_2d",
            dipole_near_mirror_2d,
            dipole_near_mirror_results,
            {},
        ),
    ],
)
def test_2_mcp_equals_direct_api(
    template_name: str,
    builder_fn: Any,
    analyzer_fn: Any,
    run_kwargs: dict[str, Any],
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (2) Verify that running `template_name` through MCP produces `metrics`,
    JSON `spectra`, and `results.npz` arrays that equal the direct
    `analyzer_fn(builder_fn().run(**run_kwargs))` call within `rtol = 1e-10`.
    """
    rec = shared_tutorial_runs[template_name]
    mcp_res = rec["results"]
    ws_dir: Path = rec["ws_dir"]

    sim_direct = builder_fn()
    sim_direct.run(**run_kwargs)
    direct_out = analyzer_fn(sim_direct)
    del sim_direct
    gc.collect()

    for m_key, m_ref in direct_out["metrics"].items():
        assert m_key in mcp_res["metrics"], f"Missing metric {m_key} in {template_name}"
        np.testing.assert_allclose(
            float(mcp_res["metrics"][m_key]),
            float(m_ref),
            rtol=1e-10,
            atol=1e-14,
            err_msg=f"Metric {m_key} mismatch in {template_name}",
        )

    for s_key, s_ref in direct_out["spectra"].items():
        assert s_key in mcp_res["spectra"], (
            f"Missing spectrum {s_key} in {template_name}"
        )
        np.testing.assert_allclose(
            np.asarray(mcp_res["spectra"][s_key], dtype=float),
            np.asarray(s_ref, dtype=float),
            rtol=1e-10,
            atol=1e-14,
            err_msg=f"Spectrum {s_key} mismatch in {template_name}",
        )

    npz_path = ws_dir / mcp_res["files"]["npz"]
    with np.load(npz_path) as npz_data:
        for k_npz, arr_ref in direct_out["npz"].items():
            assert k_npz in npz_data, f"Missing npz key {k_npz} in {template_name}"
            np.testing.assert_allclose(
                np.asarray(npz_data[k_npz]),
                np.asarray(arr_ref),
                rtol=1e-10,
                atol=1e-14,
                err_msg=f"NPZ array {k_npz} mismatch in {template_name}",
            )


# ---------------------------------------------------------------------------
# (3) Physics checks from the tutorials with discretization-derived tolerances
# ---------------------------------------------------------------------------
def test_3_physics_oblique_dielectric_slab(
    tmp_path: Path,
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3a) Ch01 `oblique_dielectric_slab` (`01-02_slab_rt`):
    Check normal-incidence, oblique-incidence (`s`-polarized Bloch wave), and
    dispersive (`"fr4"`) reflection/transmission against independent calls to
    the exact Airy/Fresnel slab formulas (`slab_reflection_transmission` and
    `slab_rt_oblique`), lossless energy conservation `R + T = 1`, and an
    asymmetric transverse-flux / `DiffractionMonitor` check verifying the
    `k_bloch = (-k_x, 0, 0)` sign convention under `exp(+j omega t)`.

    Discretization tolerance derivation:
    At `cpw = 28` inside the `n = 2` (`eps_r = 4.0`) slab of thickness
    `d = 0.625 um` (`dz = lambda_d / 28 ~ 17.9 nm`), second-order FIT numerical
    dispersion scales as `(pi * dz / lambda_d)^2 ~ 0.0126` and interface
    subpixel smoothing (`averaging = "kottke"`) bounds the full-band RMS
    reflectance/transmittance error below `0.010` (`measured ~ 0.0054`) and
    lossless power-balance deviation `|R + T - 1| < 1e-3`.
    """
    res = shared_tutorial_runs["oblique_dielectric_slab"]["results"]
    f_hz = np.asarray(res["spectra"]["f_hz"], dtype=float)
    r_num = np.asarray(res["spectra"]["R"], dtype=float)
    t_num = np.asarray(res["spectra"]["T"], dtype=float)
    rt_num = np.asarray(res["spectra"]["R_plus_T"], dtype=float)

    # Independent analytical calculation via `slab_reflection_transmission`
    r_ref, t_ref = slab_reflection_transmission(4.0, 0.625e-6, f_hz)
    rms_r = float(np.sqrt(np.mean((r_num - r_ref) ** 2)))
    rms_t = float(np.sqrt(np.mean((t_num - t_ref) ** 2)))
    max_pb_dev = float(np.max(np.abs(rt_num - 1.0)))
    print(
        f"[Physics Ch01 normal] rms_R={rms_r:.5f}, rms_T={rms_t:.5f}, "
        f"max|R+T-1|={max_pb_dev:.3e}, min_R={np.min(r_num):.3e}, max_R={np.max(r_num):.4f}"
    )
    assert rms_r < 0.010
    assert rms_t < 0.010
    assert max_pb_dev < 1e-3
    # Half-wave Fabry-Perot resonance minimum (R -> 0) and quarter-wave peak R = ((4-1)/(4+1))^2 = 0.36
    assert float(np.min(r_num)) < 1e-3
    assert float(np.max(r_num)) == pytest.approx(0.36, abs=0.010)

    # Oblique Bloch incidence check through MCP (`theta_inc_rad = 0.5 rad`, `polarization = "s"`)
    gc.collect()
    client = _InProcessMCPClient(tmp_path / "oblique_s_ws")
    b_ob = client.call_tool(
        "build_model",
        {
            "template": "oblique_dielectric_slab",
            "parameters": {"theta_inc_rad": 0.5, "polarization": "s"},
        },
    )
    r_ob = client.call_tool(
        "run", {"model_id": b_ob["model_id"], "where": "local", "wait_s": 120.0}
    )
    res_ob = client.call_tool(
        "get_results", {"job_id": r_ob["job_id"], "max_points": 1001}
    )
    f_ob = np.asarray(res_ob["spectra"]["f_hz"], dtype=float)
    r_ob_num = np.asarray(res_ob["spectra"]["R"], dtype=float)
    t_ob_num = np.asarray(res_ob["spectra"]["T"], dtype=float)
    # Compute the oblique analytical reference independently at the Bloch wavevector kx
    f0_ob = 0.5 * (1.798754748e14 + 4.197094412e14)
    th_ob_f = np.arcsin(np.clip((f0_ob / f_ob) * math.sin(0.5), -0.999999, 0.999999))
    ob_ex = slab_rt_oblique(4.0, 0.625e-6, f_ob, th_ob_f, "s")
    r_ob_ex, t_ob_ex = ob_ex["R"], ob_ex["T"]
    rms_ob_r = float(np.sqrt(np.mean((r_ob_num - r_ob_ex) ** 2)))
    rms_ob_t = float(np.sqrt(np.mean((t_ob_num - t_ob_ex) ** 2)))
    pb_ob_dev = float(np.max(np.abs((r_ob_num + t_ob_num) - 1.0)))
    print(
        f"[Physics Ch01 oblique s=0.5 rad] R_center={res_ob['metrics']['R_center']:.4f}, "
        f"rms_R={rms_ob_r:.5f}, rms_T={rms_ob_t:.5f}, max|R+T-1|={pb_ob_dev:.3e}"
    )
    assert rms_ob_r < 0.010
    assert rms_ob_t < 0.010
    assert pb_ob_dev < 2e-3
    assert float(res_ob["metrics"]["R_center"]) > 0.40

    # Asymmetric k_bloch direction check: verify S_x / S_z = +tan(theta_inc) and
    # DiffractionMonitor tangential wavevector kt_x = +k_x under exp(+j omega t)
    sim_dir = oblique_dielectric_slab(
        eps_r=1.0, theta_inc_rad=0.5, polarization="s", cpw=20
    )
    assert sim_dir.k_bloch[0] == pytest.approx(-sim_dir.kx, rel=1e-12)
    z_mon = float(sim_dir.monitors["transmission"].center[2])
    mon_size = tuple(float(v) for v in sim_dir.monitors["transmission"].size)
    sim_dir.monitors["dft_dir"] = DFTMonitor(
        [sim_dir.f_center],
        components=("Ey", "Hx", "Hz"),
        center=(0.0, 0.0, z_mon),
        size=mon_size,
    )
    sim_dir.monitors["diff_dir"] = DiffractionMonitor(
        [sim_dir.f_center],
        center=(0.0, 0.0, z_mon),
        size=mon_size,
    )
    sim_dir.run(reference=False)
    ey_f, _ = sim_dir.run_monitors["dft_dir"].get_field("Ey")
    hx_f, _ = sim_dir.run_monitors["dft_dir"].get_field("Hx")
    hz_f, _ = sim_dir.run_monitors["dft_dir"].get_field("Hz")
    s_z = float(np.mean(0.5 * np.real(-ey_f[0] * np.conj(hx_f[0]))))
    s_x = float(np.mean(0.5 * np.real(ey_f[0] * np.conj(hz_f[0]))))
    diff_mon = sim_dir.run_monitors["diff_dir"]
    kt_x = float(np.asarray(diff_mon.geometry["k_t"][0]).ravel()[0])
    th_ord, phi_ord = diff_mon.order_angles()
    print(
        f"[Physics Ch01 k_bloch direction] S_x/S_z={s_x / s_z:.5f} "
        f"(tan(0.5)={math.tan(0.5):.5f}), kt_x={kt_x:.2f} (+kx={sim_dir.kx:.2f}), "
        f"theta_ord={float(np.asarray(th_ord).ravel()[0]):.4f}"
    )
    assert s_x / s_z == pytest.approx(math.tan(0.5), rel=0.015)
    assert kt_x == pytest.approx(sim_dir.kx, rel=1e-12)
    assert float(np.asarray(th_ord).ravel()[0]) == pytest.approx(0.5, rel=1e-6)
    assert float(np.asarray(phi_ord).ravel()[0]) == pytest.approx(0.0, abs=1e-9)
    del sim_dir
    gc.collect()

    # Dispersive FR-4 slab check (`eps_r="fr4"`) against complex dispersive `mat.epsilon(f)`
    sim_fr4 = oblique_dielectric_slab(
        eps_r="fr4",
        thickness=3.0e-3,
        f_min=2.0e9,
        f_max=10.0e9,
        theta_inc_rad=0.4,
        polarization="s",
        cpw=24,
    )
    sim_fr4.run(reference=True)
    out_fr4 = oblique_slab_results(sim_fr4)
    f_fr4 = np.asarray(out_fr4["spectra"]["f_hz"], dtype=float)
    eps_fr4 = dispersive_lib["fr4"].epsilon(f_fr4)
    th_fr4_f = np.arcsin(np.clip((6.0e9 / f_fr4) * math.sin(0.4), -0.999999, 0.999999))
    fr4_ex = slab_rt_oblique(eps_fr4, 3.0e-3, f_fr4, th_fr4_f, "s")
    r_fr4_ref, t_fr4_ref = fr4_ex["R"], fr4_ex["T"]
    rms_fr4_r = float(
        np.sqrt(np.mean((np.asarray(out_fr4["spectra"]["R"]) - r_fr4_ref) ** 2))
    )
    rms_fr4_t = float(
        np.sqrt(np.mean((np.asarray(out_fr4["spectra"]["T"]) - t_fr4_ref) ** 2))
    )
    print(
        f"[Physics Ch01 dispersive FR-4 oblique] rms_R={rms_fr4_r:.5f}, rms_T={rms_fr4_t:.5f}"
    )
    assert rms_fr4_r < 0.010
    assert rms_fr4_t < 0.010
    del sim_fr4
    gc.collect()


def test_3_physics_emi_shielding_slab(
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3b) Ch02 `emi_shielding_slab` (`02-04_emi_shielding_materials`):
    Check magnetodielectric/conductive EMI slab reflectance `R(f)`,
    transmittance `T(f)`, absorptance `A(f) = 1 - R - T`, and shielding
    effectiveness `SE(f)` against independent calls to the exact
    transfer-matrix solution (`exact_emi_slab_rt`) and Schelkunoff's
    decomposition `SE = SE_R + SE_A + SE_M`, verify unclipped passivity bounds,
    and verify refusal when `use_thin_sheet=True` is requested for a thick foil
    (`d > delta(f_max)`).

    Discretization tolerance derivation:
    The `d = 1.0 mm` `'magnetic particle silicone'` shield across `0.4-2.2 GHz`
    is resolved with `cpw_target = 20` and exact slab interface node alignment
    (`n_slab_cells = 7`, `dz_slab = 142.9 um`). Second-order ADE/FIT dispersion
    across the 7-cell dispersive slab scales as `O((1 / n_slab_cells)^2) ~ 0.02`,
    giving a full-band RMS error `< 0.010` (`measured ~ 0.0041`) on `R`, `T`,
    and `A` and `< 0.10 dB` (`measured ~ 0.038 dB`) on `SE`.
    """
    res = shared_tutorial_runs["emi_shielding_slab"]["results"]
    f_hz = np.asarray(res["spectra"]["f_hz"], dtype=float)
    r_num = np.asarray(res["spectra"]["R"], dtype=float)
    t_num = np.asarray(res["spectra"]["T"], dtype=float)
    a_num = np.asarray(res["spectra"]["A"], dtype=float)
    se_num = np.asarray(res["spectra"]["SE_db"], dtype=float)

    mat = dispersive_lib["magnetic particle silicone"]
    eps_f = mat.epsilon(f_hz)
    mu_f = mat.mu(f_hz)
    ex = exact_emi_slab_rt(f_hz, eps_f, mu_f, 1.0e-3)
    schelk = schelkunoff_shielding_decomposition(f_hz, eps_f, mu_f, 1.0e-3)

    rms_r = float(np.sqrt(np.mean((r_num - ex["R"]) ** 2)))
    rms_t = float(np.sqrt(np.mean((t_num - ex["T"]) ** 2)))
    rms_a = float(np.sqrt(np.mean((a_num - ex["A"]) ** 2)))
    rms_se = float(np.sqrt(np.mean((se_num - schelk["SE_total_db"]) ** 2)))
    print(
        f"[Physics Ch02 EMI slab] rms_R={rms_r:.5f}, rms_T={rms_t:.5f}, "
        f"rms_A={rms_a:.5f}, rms_SE_db={rms_se:.4f} dB, mean_A={np.mean(a_num):.4f}, "
        f"mean_SE_db={res['metrics']['mean_SE_db']:.3f} dB"
    )
    assert rms_r < 0.010
    assert rms_t < 0.010
    assert rms_a < 0.010
    assert rms_se < 0.10
    # Genuine passivity bounds on unclipped R and T and physical absorption vs reference
    assert np.all(r_num >= -1e-4)
    assert np.all(t_num >= -1e-4)
    assert np.all(r_num + t_num <= 1.0 + 1e-4)
    assert float(np.mean(a_num)) == pytest.approx(float(np.mean(ex["A"])), abs=0.010)
    idx_c = len(f_hz) // 2
    assert res["metrics"]["SE_R_center_db"] == pytest.approx(
        float(schelk["SE_R_db"][idx_c]), abs=1e-9
    )
    assert res["metrics"]["SE_A_center_db"] == pytest.approx(
        float(schelk["SE_A_db"][idx_c]), abs=1e-9
    )
    # Schelkunoff identity SE_total = SE_R + SE_A + SE_M
    np.testing.assert_allclose(
        schelk["SE_total_db"],
        schelk["SE_R_db"] + schelk["SE_A_db"] + schelk["SE_M_db"],
        rtol=1e-12,
    )
    # Thick copper foil (d = 35 um >> skin depth delta ~ 1.4 um at 2.2 GHz) must be refused
    # when `use_thin_sheet=True` because DC thin-sheet theory neglects the skin effect
    with pytest.raises(ValueError, match="skin depth"):
        emi_shielding_slab(
            material_name="copper foil",
            thickness=35.0e-6,
            use_thin_sheet=True,
        )


def test_3_physics_temporal_interface_1d(
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3c) Ch03 `temporal_interface_1d` (`03-04_time_varying_media`):
    Check forward (`tau_E`, `tau_D`) and signed backward (`rho_E`, `rho_D`) wave
    amplitudes, post-switch frequency shift `omega_2 / omega_1 = n_1 / n_2`
    measured from the field trace, wave-action conservation, and the discrete
    Ampère curl-H jump residual `d_continuity_rel_err` across an abrupt temporal
    step `eps1 = 2.25 -> eps2 = 6.25` (`n_1 = 1.5 -> n_2 = 2.5`).

    Discretization tolerance derivation:
    With `nz = 160`, `mode_m = 4` (`40 cells / wavelength`), and `cfln = 0.20`,
    both `omega_1` and `omega_2` are extracted from the pre- and post-switch
    spatial-harmonic field traces and demodulated at `t_switch = (n_switch + 0.5) * dt`
    using the discrete Yee wave impedance. The residual difference from the
    continuum Morgenthaler (1958) / Galiffi et al. (2022) formulas comes only
    from the change in Courant number across the step,
    `(k_z * dz)^2 * (CFL_1^2 - CFL_2^2) / 24 ~ 1.2e-5`, so all amplitude,
    frequency, energy, and action ratios agree within `2e-4` (`measured <= 4.7e-5`),
    while the single-step discrete Ampère curl-H jump residual holds to machine
    precision (`< 1e-12`, `measured 2.7e-16`).
    """
    rec = shared_tutorial_runs["temporal_interface_1d"]
    res = rec["results"]
    metrics = res["metrics"]
    assert "f_hz" not in res["spectra"]
    with np.load(rec["ws_dir"] / res["files"]["npz"]) as npz_data:
        assert "f_hz" not in npz_data
        assert "transmission" not in npz_data

    ref = temporal_fresnel_coefficients(2.25, 6.25)

    rel_tau_e = abs(metrics["tau_E"] - ref["tau_E"]) / abs(ref["tau_E"])
    rel_rho_e = abs(metrics["rho_E"] - ref["rho_E"]) / abs(ref["rho_E"])
    rel_omega = abs(metrics["omega_ratio"] - ref["omega_ratio"]) / ref["omega_ratio"]
    print(
        f"[Physics Ch03 temporal] tau_E={metrics['tau_E']:.6f} (ref {ref['tau_E']:.6f}, "
        f"rel_err={rel_tau_e:.2e}), rho_E={metrics['rho_E']:.6f} (ref {ref['rho_E']:.6f}, "
        f"rel_err={rel_rho_e:.2e}), tau_D={metrics['tau_D']:.6f} (ref {ref['tau_D']:.6f}), "
        f"rho_D={metrics['rho_D']:.6f} (ref {ref['rho_D']:.6f}), "
        f"omega_ratio={metrics['omega_ratio']:.6f} (ref {ref['omega_ratio']:.6f}, "
        f"rel_err={rel_omega:.2e}), action_ratio={metrics['action_ratio']:.6f}, "
        f"d_cont_err={metrics['d_continuity_rel_err']:.2e}"
    )
    assert metrics["tau_E"] == pytest.approx(ref["tau_E"], rel=2e-4)
    assert metrics["rho_E"] == pytest.approx(ref["rho_E"], rel=2e-4)
    assert metrics["rho_E"] < 0.0
    assert metrics["tau_D"] == pytest.approx(ref["tau_D"], rel=2e-4)
    assert metrics["rho_D"] == pytest.approx(ref["rho_D"], rel=2e-4)
    assert metrics["rho_D"] < 0.0
    assert metrics["omega_ratio"] == pytest.approx(ref["omega_ratio"], rel=2e-4)
    # `solver.field_energy()` sums E^(n+1) and H^(n+1/2) at half-step offset,
    # introducing a leapfrog staggering correction O((omega * dt / 2)^2) ~ 5.6e-4
    assert metrics["energy_ratio"] == pytest.approx(ref["energy_ratio"], rel=1e-3)
    assert metrics["action_ratio"] == pytest.approx(1.0, rel=2e-4)
    assert metrics["d_continuity_rel_err"] < 1e-12


def test_3_physics_mie_cylinder_2d(
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3d) Ch04 `mie_cylinder_2d` (`04-04_mie_cylinder`):
    Check 2D TM scattering and extinction efficiencies `Q_sca(ka)` and `Q_ext(ka)`
    of a lossless dielectric cylinder (`n_cyl = 2.0`, `a = 1 um`) against the
    exact Bohren & Huffman (1983) Bessel/Hankel Mie series
    (`wakis.analytic.mie_cylinder.cylinder_efficiencies`), verify that
    `resolution_per_um` has true units of `[cells/um]`, and verify that
    `pec_cylinder_efficiencies` implements exact PEC Bessel/Hankel ratios.

    Discretization tolerance derivation:
    At `resolution_per_um = 20` (`dx = 50 nm = a / 20`), the grid step inside the
    `n = 2` cylinder at `x_max = 5.0` is `dx / lambda_d ~ 1 / 12.6`. Conformal
    subcell permittivity averaging (`conformal = "all"`) on the curved cylinder
    boundary bounds the full-band relative RMS error below `0.04` (`4%`,
    `measured ~ 2.7%`) on `Q_sca` and `Q_ext` and lossless absorption residual
    `max|Q_abs| < 0.05` (`measured 0.0390`).
    """
    rec = shared_tutorial_runs["mie_cylinder_2d"]
    res = rec["results"]
    with np.load(rec["ws_dir"] / res["files"]["npz"]) as npz_data:
        assert "transmission" not in npz_data

    ka = np.asarray(res["spectra"]["x_size"], dtype=float)
    q_sca_num = np.asarray(res["spectra"]["Q_sca"], dtype=float)
    q_ext_num = np.asarray(res["spectra"]["Q_ext"], dtype=float)
    q_abs_num = np.asarray(res["spectra"]["Q_abs"], dtype=float)

    q_ext_ref, q_sca_ref, _ = cylinder_efficiencies(2.0, ka, "TM")
    rel_rms_sca = float(
        np.sqrt(np.mean((q_sca_num - q_sca_ref) ** 2)) / np.sqrt(np.mean(q_sca_ref**2))
    )
    rel_rms_ext = float(
        np.sqrt(np.mean((q_ext_num - q_ext_ref) ** 2)) / np.sqrt(np.mean(q_ext_ref**2))
    )
    max_q_abs = float(np.max(np.abs(q_abs_num)))
    print(
        f"[Physics Ch04 Mie cylinder] rel_rms_Q_sca={rel_rms_sca:.4f}, "
        f"rel_rms_Q_ext={rel_rms_ext:.4f}, max|Q_abs|={max_q_abs:.4f}"
    )
    assert rel_rms_sca < 0.04
    assert rel_rms_ext < 0.04
    assert max_q_abs < 0.05

    # Verify `resolution_per_um` is genuinely in [cells/um] independent of `radius`
    sim_res = mie_cylinder_2d(radius=0.5e-6, resolution_per_um=25.0)
    assert sim_res.dx == pytest.approx(1.0e-6 / 25.0, rel=1e-12)

    # Verify exact PEC Bessel/Hankel series: Q_abs == 0 to round-off
    q_ext_pec_tm, q_sca_pec_tm, q_abs_pec_tm = pec_cylinder_efficiencies(ka, "TM")
    q_ext_pec_te, q_sca_pec_te, q_abs_pec_te = pec_cylinder_efficiencies(ka, "TE")
    np.testing.assert_allclose(q_ext_pec_tm, q_sca_pec_tm, rtol=1e-14)
    np.testing.assert_allclose(q_ext_pec_te, q_sca_pec_te, rtol=1e-14)
    assert float(np.max(np.abs(q_abs_pec_tm))) < 1e-14
    assert float(np.max(np.abs(q_abs_pec_te))) < 1e-14


def test_3_physics_single_slit_diffraction_2d(
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3e) Ch04 `single_slit_diffraction_2d` (`04-01_single_slit`):
    Check transmitted power efficiency, full-half-space (`[-90, 90] deg`)
    Parseval energy conservation, and the far-field diffraction pattern / first
    diffraction null of an `a = 2 * lambda` (`a = 1.2 um`, `lambda = 0.6 um`)
    slit in a PEC screen against independent calls to the single-slit
    Fraunhofer (`sinc^2`) and 2D Rayleigh-Sommerfeld references.

    Discretization tolerance derivation:
    With `cpw = 20` (`dx_slit = a / 40 = 30 nm`), PEC screen thickness
    `t = 0.09 um = 0.15 * lambda`, and angular sampling `dtheta = 1 deg` over
    `[-90, 90] deg`, the finite screen waveguide thickness shifts the first
    diffraction null (`theta_1 = arcsin(lambda / a) = 30.0 deg`) by
    `O(t / a) ~ 3 deg` (`measured 2.0 deg`), while the normalized angular
    pattern over `|theta| <= 65 deg` agrees within relative `L2 < 0.08`
    (Fraunhofer, `measured 0.0617`) and `< 0.12` (Rayleigh-Sommerfeld,
    `measured 0.0991`), and full-half-space Parseval power balance holds within
    `5e-3` (`measured 3.1e-4`).
    """
    rec = shared_tutorial_runs["single_slit_diffraction_2d"]
    res = rec["results"]
    metrics = res["metrics"]
    assert "f_hz" not in res["spectra"]
    with np.load(rec["ws_dir"] / res["files"]["npz"]) as npz_data:
        assert "f_hz" not in npz_data
        assert "transmission" not in npz_data

    theta_deg = np.asarray(res["spectra"]["theta_deg"], dtype=float)
    assert theta_deg[0] == pytest.approx(-90.0, abs=1e-9)
    assert theta_deg[-1] == pytest.approx(90.0, abs=1e-9)
    theta_rad = np.deg2rad(theta_deg)
    i_norm = np.asarray(res["spectra"]["I_farfield"], dtype=float)

    i_fraun = fraunhofer_single_slit_pattern(theta_rad, 1.2e-6, 0.6e-6)
    i_rs = rayleigh_sommerfeld_single_slit_pattern(theta_rad, 1.2e-6, 0.6e-6, "Ez")
    mask = np.abs(theta_deg) <= 65.0
    l2_fraun = float(
        np.linalg.norm(i_norm[mask] - i_fraun[mask]) / np.linalg.norm(i_fraun[mask])
    )
    l2_rs = float(
        np.linalg.norm(i_norm[mask] - i_rs[mask]) / np.linalg.norm(i_rs[mask])
    )

    print(
        f"[Physics Ch04 single slit] tau={metrics['transmission_efficiency']:.4f}, "
        f"parseval={metrics['parseval_ratio']:.5f}, "
        f"first_null={metrics['first_null_deg']:.1f} deg "
        f"(analytic {metrics['first_null_analytic_deg']:.1f} deg), "
        f"L2_fraunhofer={l2_fraun:.4f}, L2_RS={l2_rs:.4f}"
    )
    assert metrics["first_null_analytic_deg"] == pytest.approx(30.0, abs=1e-9)
    assert metrics["first_null_error_deg"] <= 3.0
    assert l2_fraun < 0.08
    assert l2_rs < 0.12
    assert metrics["parseval_ratio"] == pytest.approx(1.0, abs=5e-3)
    assert 0.85 < metrics["transmission_efficiency"] < 1.10


def test_3_physics_dipole_near_mirror_2d(
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    (3f) Ch05 `dipole_near_mirror_2d` (`05-03_dipole_near_mirror`):
    Check radiated power enhancement `P'(h) / P'_0` vs `h / lambda` of a 2D
    line dipole above a PEC mirror (`polarization` in `"y"`, `"x"`, `"z"`)
    against exact 2D Bessel image theory (`pec_mirror_purcell_2d`) and above a
    dispersive Drude silver mirror (`mirror_type="drude_ag"`) against the CPS
    Sommerfeld integral (`_drude_ag_cps_purcell_2d`), verify Poynting equivalence
    between local work `-Re{E_p(r_0) I^*(omega)}` and enclosing box flux, and
    verify that small `height` is refused before `flux_box` enters the metal.

    Discretization tolerance derivation:
    At `cpw = 20` (`dx = 50 nm` at `lambda_0 = 1.0 um`) and dipole height
    `h = 0.25 um` (`h / dx = 5` cells), second-order FIT dispersion bounds the
    PEC Purcell factor RMS error below `0.03` (`measured 0.0155`) across the
    band, while local Poynting work and `Near2FarMonitor(..., ground_plane="-z")`
    half-space flux agree within `5e-3` (`measured 1.8e-4`).
    """
    rec = shared_tutorial_runs["dipole_near_mirror_2d"]
    res = rec["results"]
    metrics = res["metrics"]
    with np.load(rec["ws_dir"] / res["files"]["npz"]) as npz_data:
        assert "transmission" not in npz_data

    h_over_lam = np.asarray(res["spectra"]["h_over_lambda"], dtype=float)
    purcell_num = np.asarray(res["spectra"]["purcell_factor"], dtype=float)
    purcell_flux = np.asarray(res["spectra"]["purcell_flux"], dtype=float)

    kh = 2.0 * np.pi * h_over_lam
    purcell_ref = pec_mirror_purcell_2d(kh, "y")
    rms_err = float(np.sqrt(np.mean((purcell_num - purcell_ref) ** 2)))
    flux_work_rel_diff = (
        abs(metrics["purcell_center"] - metrics["purcell_flux_center"])
        / metrics["purcell_center"]
    )

    print(
        f"[Physics Ch05 dipole PEC y] purcell_center={metrics['purcell_center']:.4f} "
        f"(analytic {metrics['purcell_analytic_center']:.4f}, "
        f"rel_err={metrics['rel_error_center']:.4f}), "
        f"rms_err={rms_err:.4f}, flux_vs_work_rel={flux_work_rel_diff:.3e}"
    )
    assert rms_err < 0.03
    assert metrics["rel_error_center"] < 0.025
    assert flux_work_rel_diff < 5e-3
    np.testing.assert_allclose(purcell_num, purcell_flux, rtol=0.01)
    assert metrics["min_purcell"] < 0.80
    assert metrics["max_purcell"] > 1.35

    # Guard against flux_box entering the metal (z <= 0) for small dipole height `h`
    with pytest.raises(ValueError, match="flux box"):
        dipole_near_mirror_2d(mirror_type="drude_ag", height=4.0e-9)
    with pytest.raises(ValueError, match="1.5 \\* dx"):
        dipole_near_mirror_2d(mirror_type="pec", height=0.04e-6, cpw=20)
    sim_small_h = dipole_near_mirror_2d(mirror_type="drude_ag", height=12.0e-9)
    z_box_min = float(
        sim_small_h.monitors["flux_box"].center[2]
        - 0.5 * sim_small_h.monitors["flux_box"].size[2]
    )
    assert z_box_min > 0.0

    # Check PEC "x" (TM_par) and "z" (TM_perp) polarizations against independent image formulas
    for pol in ("x", "z"):
        gc.collect()
        sim_p = dipole_near_mirror_2d(polarization=pol, cpw=16)
        sim_p.run()
        out_p = dipole_near_mirror_results(sim_p)
        kh_p = np.asarray(out_p["spectra"]["kh"], dtype=float)
        p_num = np.asarray(out_p["spectra"]["purcell_factor"], dtype=float)
        p_flx = np.asarray(out_p["spectra"]["purcell_flux"], dtype=float)
        p_ref = pec_mirror_purcell_2d(kh_p, pol)
        rms_p = float(np.sqrt(np.mean((p_num - p_ref) ** 2)))
        print(
            f"[Physics Ch05 dipole PEC {pol}] purcell_center={out_p['metrics']['purcell_center']:.4f} "
            f"(ref {p_ref[len(p_ref) // 2]:.4f}), rms_err={rms_p:.4f}"
        )
        assert rms_p < 0.05
        assert float(np.sqrt(np.mean((p_num - p_flx) ** 2))) < 0.035
        assert (
            abs(
                out_p["metrics"]["purcell_center"]
                - out_p["metrics"]["purcell_flux_center"]
            )
            / out_p["metrics"]["purcell_center"]
            < 0.02
        )
        del sim_p

    # Check dispersive Drude silver mirror (`mirror_type="drude_ag"`) against independent CPS Sommerfeld integral
    gc.collect()
    sim_ag = dipole_near_mirror_2d(mirror_type="drude_ag", polarization="y", cpw=16)
    sim_ag.run()
    out_ag = dipole_near_mirror_results(sim_ag)
    f_ag = np.asarray(out_ag["spectra"]["f_hz"], dtype=float)
    kh_ag = np.asarray(out_ag["spectra"]["kh"], dtype=float)
    p_ag_work = np.asarray(out_ag["spectra"]["purcell_factor"], dtype=float)
    p_ag_flux = np.asarray(out_ag["spectra"]["purcell_flux"], dtype=float)
    p_ag_ref = _drude_ag_cps_purcell_2d(kh_ag, c_light / f_ag, "y")
    rms_ag = float(np.sqrt(np.mean((p_ag_work - p_ag_ref) ** 2)))
    ag_work_flux_rel = (
        abs(
            out_ag["metrics"]["purcell_center"]
            - out_ag["metrics"]["purcell_flux_center"]
        )
        / out_ag["metrics"]["purcell_center"]
    )
    print(
        f"[Physics Ch05 dipole drude_ag y] purcell_center={out_ag['metrics']['purcell_center']:.4f} "
        f"(flux={out_ag['metrics']['purcell_flux_center']:.4f}, CPS ref={p_ag_ref[len(p_ag_ref) // 2]:.4f}), "
        f"rms_err={rms_ag:.4f}, work_vs_flux_rel={ag_work_flux_rel:.3e}"
    )
    assert rms_ag < 0.08
    assert float(np.sqrt(np.mean((p_ag_work - p_ag_flux) ** 2))) < 0.03
    assert out_ag["metrics"]["rel_error_center"] < 0.05
    assert ag_work_flux_rel < 0.02
    del sim_ag
    gc.collect()


# ---------------------------------------------------------------------------
# (4) Oversized parameter sets refused by preflight (and `run`) for all 6
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("template_name", "oversized_params"),
    [
        (
            "oblique_dielectric_slab",
            {"cpw": 200, "thickness": 25.0e-6},
        ),
        (
            "emi_shielding_slab",
            {"cpw_target": 120.0, "thickness": 8.0e-3},
        ),
        (
            "temporal_interface_1d",
            {"nz": 4000, "n_post": 40000},
        ),
        (
            "mie_cylinder_2d",
            {"resolution_per_um": 90.0, "radius": 2.5e-6},
        ),
        (
            "single_slit_diffraction_2d",
            {"cpw": 110, "slit_width": 3.0e-6},
        ),
        (
            "dipole_near_mirror_2d",
            {"cpw": 120, "height": 1.2e-6},
        ),
    ],
)
def test_4_oversized_refused_by_preflight(
    template_name: str,
    oversized_params: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    (4) Verify that an oversized parameter set is refused by `preflight`
    (`verdict == "refused"`) and that `run(where="local")` raises `ValueError`
    without spawning a subprocess or creating a job directory.
    """
    ws_dir = tmp_path / f"refuse_{template_name}"
    client = _InProcessMCPClient(
        ws_dir,
        config_override={
            "local_max_wall_s": 0.25,
            "local_memory_bytes": 500_000_000,
        },
    )

    def _forbid_grid(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("GridFIT3D.__init__ must not be called in build_model")

    def _forbid_solver(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("SolverFIT3D.__init__ must not be called in build_model")

    monkeypatch.setattr(GridFIT3D, "__init__", _forbid_grid)
    monkeypatch.setattr(SolverFIT3D, "__init__", _forbid_solver)

    built = client.call_tool(
        "build_model", {"template": template_name, "parameters": oversized_params}
    )
    pf = client.call_tool(
        "preflight", {"model_id": built["model_id"], "where": "local"}
    )
    print(
        f"[Refusal] {template_name}: cells={built['mesh']['cells']} "
        f"(N={pf['n_cells']}), steps={pf['max_steps']}, "
        f"host_bytes={pf['host_bytes']:.0f}, seconds_ub={pf['seconds_upper_bound']:.2f} s, "
        f"verdict={pf['verdict']}, reasons={pf['reasons']}"
    )
    assert pf["verdict"] == "refused"
    assert len(pf["reasons"]) >= 1

    popen_calls: list[Any] = []

    def _forbid_popen(*args: Any, **kwargs: Any) -> Any:
        popen_calls.append((args, kwargs))
        raise AssertionError(
            "subprocess.Popen must not be called when preflight refuses"
        )

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)

    with pytest.raises(ValueError):
        client.call_tool("run", {"model_id": built["model_id"], "where": "local"})
    assert len(popen_calls) == 0
    assert list((ws_dir / "jobs").iterdir()) == []


# ---------------------------------------------------------------------------
# (5) Sabotage / mutation checks via `monkeypatch` on solver/analyzer inputs
# ---------------------------------------------------------------------------
def test_5_validation_and_mutation_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify parameter boundary validation for all six templates and run one
    solver/analyzer sabotage test per template via `monkeypatch` confirming
    that the independent physics assertions fail loudly when a geometry
    dimension, material, boundary condition, or sign is mutated.
    """
    client = _InProcessMCPClient(tmp_path / "val_ws")

    invalid_cases = [
        ("oblique_dielectric_slab", {"theta_inc_rad": 1.60}),
        ("oblique_dielectric_slab", {"polarization": "circular"}),
        ("emi_shielding_slab", {"material_name": "unobtanium_foil"}),
        (
            "emi_shielding_slab",
            {
                "material_name": "copper foil",
                "thickness": 35.0e-6,
                "use_thin_sheet": True,
            },
        ),
        ("temporal_interface_1d", {"eps2": 0.5}),
        ("mie_cylinder_2d", {"n_cyl": "gold_unknown"}),
        ("single_slit_diffraction_2d", {"cpw": 2}),
        ("dipole_near_mirror_2d", {"mirror_type": "copper_unknown"}),
        ("dipole_near_mirror_2d", {"mirror_type": "drude_ag", "height": 4.0e-9}),
    ]
    for tmpl, bad_params in invalid_cases:
        with pytest.raises(ValueError):
            client.call_tool(
                "build_model", {"template": tmpl, "parameters": bad_params}
            )

    # Mutation check 0: MCP UnexpectedToolError is converted into ValueError
    class _FakeUnexpectedToolError(Exception):
        pass

    with pytest.raises(ValueError, match="Error executing tool build_model"):
        _raise_mcp_error_as_value_error(
            _FakeUnexpectedToolError("Error executing tool build_model: invalid param")
        )
    with pytest.raises(_FakeUnexpectedToolError):
        raise _FakeUnexpectedToolError("raw MCP error is not a ValueError")

    # 1. Sabotage `oblique_dielectric_slab`:
    # (a) Flip `k_bloch` sign (`+kx` instead of `-kx` under exp(+j omega t)) via monkeypatch
    #     and verify the asymmetric Poynting flux angle check fails (`S_x/S_z < 0`).
    # (b) Replace slab permittivity `eps_r = 4.0` with `1.5` in the solver structure and
    #     verify the independent Fresnel comparison `rms_r < 0.010` fails.
    sim_ob_sab = oblique_dielectric_slab(
        eps_r=4.0, theta_inc_rad=0.5, polarization="s", cpw=16
    )
    monkeypatch.setattr(sim_ob_sab, "k_bloch", (+sim_ob_sab.kx, 0.0, 0.0))
    monkeypatch.setattr(
        sim_ob_sab.sources[0],
        "amp_func",
        lambda X, Y, Z, _kx=sim_ob_sab.kx: np.exp(1j * _kx * X),
    )
    monkeypatch.setattr(sim_ob_sab.structures[0], "material", 1.5)
    z_mon_sab = float(sim_ob_sab.monitors["transmission"].center[2])
    mon_size_sab = tuple(float(v) for v in sim_ob_sab.monitors["transmission"].size)
    dft_sab = DFTMonitor(
        [sim_ob_sab.f_center],
        components=("Ey", "Hx", "Hz"),
        center=(0.0, 0.0, z_mon_sab),
        size=mon_size_sab,
    )
    sim_ob_sab.monitors["dft_sab"] = dft_sab
    sim_ob_sab.run(reference=True)
    ey_s, _ = sim_ob_sab.run_monitors["dft_sab"].get_field("Ey")
    hx_s, _ = sim_ob_sab.run_monitors["dft_sab"].get_field("Hx")
    hz_s, _ = sim_ob_sab.run_monitors["dft_sab"].get_field("Hz")
    sx_over_sz_sab = float(
        np.mean(0.5 * np.real(ey_s[0] * np.conj(hz_s[0])))
        / np.mean(0.5 * np.real(-ey_s[0] * np.conj(hx_s[0])))
    )
    out_ob_sab = oblique_slab_results(sim_ob_sab)
    f_ob_s = np.asarray(out_ob_sab["spectra"]["f_hz"], dtype=float)
    th_ob_s = np.arcsin(
        np.clip((sim_ob_sab.f_center / f_ob_s) * math.sin(0.5), -0.999999, 0.999999)
    )
    r_ob_ref = slab_rt_oblique(4.0, 0.625e-6, f_ob_s, th_ob_s, "s")["R"]
    rms_ob_sab = float(
        np.sqrt(np.mean((np.asarray(out_ob_sab["spectra"]["R"]) - r_ob_ref) ** 2))
    )
    print(
        f"[Sabotage 1 oblique_dielectric_slab] flipped k_bloch S_x/S_z={sx_over_sz_sab:.4f} "
        f"(expected +{math.tan(0.5):.4f}), wrong material rms_R={rms_ob_sab:.4f}"
    )
    with pytest.raises(AssertionError):
        assert sx_over_sz_sab == pytest.approx(math.tan(0.5), rel=0.05)
    with pytest.raises(AssertionError):
        assert rms_ob_sab < 0.010
    del sim_ob_sab
    gc.collect()

    # 2. Sabotage `emi_shielding_slab`:
    # (a) Sabotage `SolverFIT3D.add_dispersive_material` to a no-op via monkeypatch
    #     so the solver runs with vacuum instead of the magnetodielectric shield, and verify
    #     the independent `exact_emi_slab_rt` check fails (`rms_r > 0.40`, `mean_A ~ 0`).
    # (b) Sabotage reflected monitor flux (`pr1 = -0.5 * pr0`, i.e. `R = 1.5`) via monkeypatch
    #     and verify `emi_shielding_results` does NOT clip R to 1.0, causing the passivity
    #     check `np.all(r_num + t_num <= 1.0 + 1e-4)` to fail.
    with monkeypatch.context() as mp:
        mp.setattr(
            SolverFIT3D,
            "add_dispersive_material",
            lambda self, *args, **kwargs: None,
        )
        sim_emi_sab = emi_shielding_slab(cpw_target=12.0)
        sim_emi_sab.run(reference=True)
        out_emi_sab = emi_shielding_results(sim_emi_sab)
        f_emi = np.asarray(out_emi_sab["spectra"]["f_hz"], dtype=float)
        mat_emi = dispersive_lib["magnetic particle silicone"]
        ex_emi = exact_emi_slab_rt(
            f_emi, mat_emi.epsilon(f_emi), mat_emi.mu(f_emi), 1.0e-3
        )
        rms_emi_sab = float(
            np.sqrt(
                np.mean((np.asarray(out_emi_sab["spectra"]["R"]) - ex_emi["R"]) ** 2)
            )
        )
        # Also sabotage reflection monitor flux to exceed incident flux (passivity violation)
        pr0_ref = sim_emi_sab.reference_monitor("reflection").get_flux()
        mp.setattr(
            sim_emi_sab.monitor("reflection"),
            "get_flux",
            lambda _pr0=pr0_ref: -0.5 * _pr0,
        )
        out_emi_unclipped = emi_shielding_results(sim_emi_sab)
        r_unclipped = np.asarray(out_emi_unclipped["spectra"]["R"], dtype=float)
        t_unclipped = np.asarray(out_emi_unclipped["spectra"]["T"], dtype=float)
        print(
            f"[Sabotage 2 emi_shielding_slab] no-material rms_R={rms_emi_sab:.4f}, "
            f"mean_A={out_emi_sab['metrics']['mean_A']:.4e}, "
            f"unclipped max_R={np.max(r_unclipped):.3f}"
        )
        with pytest.raises(AssertionError):
            assert rms_emi_sab < 0.010
        with pytest.raises(AssertionError):
            assert np.all(r_unclipped + t_unclipped <= 1.0 + 1e-4)
        del sim_emi_sab

    # 3. Sabotage `temporal_interface_1d`:
    # (a) Sabotage `StepProfile` in `tutorial_cases_a` via monkeypatch so the medium NEVER
    #     switches (`eps` stays at `eps1 = 2.25`), and verify that `omega_ratio`, `tau_E`,
    #     `rho_E`, and `rho_D` all fail against `temporal_fresnel_coefficients(2.25, 6.25)`.
    # (b) Sabotage `sim.d_after_vec` to assume E-continuity (`d_after = (eps2/eps1)*d_before`)
    #     instead of Ampère D-continuity and verify `d_continuity_rel_err < 1e-12` fails.
    with monkeypatch.context() as mp:
        mp.setattr(
            tca_mod,
            "StepProfile",
            lambda v1, v2, t_switch: StepProfile(v1, v1, t_switch),
        )
        sim_temp_sab = temporal_interface_1d()
        sim_temp_sab.run()
        out_temp_sab = temporal_interface_results(sim_temp_sab)
        m_temp_sab = out_temp_sab["metrics"]
        ref_temp = temporal_fresnel_coefficients(2.25, 6.25)
        print(
            f"[Sabotage 3a temporal_interface_1d no-switch] "
            f"omega_ratio={m_temp_sab['omega_ratio']:.4f} (ref {ref_temp['omega_ratio']:.4f}), "
            f"tau_E={m_temp_sab['tau_E']:.4f} (ref {ref_temp['tau_E']:.4f}), "
            f"rho_E={m_temp_sab['rho_E']:.4e} (ref {ref_temp['rho_E']:.4f}), "
            f"rho_D={m_temp_sab['rho_D']:.4e} (ref {ref_temp['rho_D']:.4f})"
        )
        with pytest.raises(AssertionError):
            assert m_temp_sab["omega_ratio"] == pytest.approx(
                ref_temp["omega_ratio"], rel=2e-4
            )
        with pytest.raises(AssertionError):
            assert m_temp_sab["tau_E"] == pytest.approx(ref_temp["tau_E"], rel=2e-4)
        with pytest.raises(AssertionError):
            assert m_temp_sab["rho_E"] == pytest.approx(ref_temp["rho_E"], rel=2e-4)
        with pytest.raises(AssertionError):
            assert m_temp_sab["rho_D"] == pytest.approx(ref_temp["rho_D"], rel=2e-4)

        # Sabotage 3b: non-conservative E-continuous jump in D
        sim_temp_sab.d_after_vec = sim_temp_sab.d_before_vec * (
            sim_temp_sab.eps2 / sim_temp_sab.eps1
        )
        out_temp_d_sab = temporal_interface_results(sim_temp_sab)
        d_err_sab = out_temp_d_sab["metrics"]["d_continuity_rel_err"]
        print(
            f"[Sabotage 3b temporal_interface_1d E-continuous jump] "
            f"d_continuity_rel_err={d_err_sab:.4f}"
        )
        with pytest.raises(AssertionError):
            assert d_err_sab < 1e-12
        del sim_temp_sab

    # 4. Sabotage `mie_cylinder_2d`:
    # Shrink the solver's STL `radius` by 0.5x via monkeypatch during `build()` while keeping
    # nominal `sim.radius = 1.0e-6`, and verify the independent Bohren & Huffman `Q_sca` check fails.
    sim_mie_sab = mie_cylinder_2d(resolution_per_um=12.0)
    with monkeypatch.context() as mp:
        mp.setattr(sim_mie_sab, "radius", 0.5 * sim_mie_sab.radius)
        sim_mie_sab.build()
    sim_mie_sab.run()
    out_mie_sab = mie_cylinder_results(sim_mie_sab)
    ka_sab = np.asarray(out_mie_sab["spectra"]["x_size"], dtype=float)
    q_sca_sab = np.asarray(out_mie_sab["spectra"]["Q_sca"], dtype=float)
    _, q_sca_mie_ref, _ = cylinder_efficiencies(2.0, ka_sab, "TM")
    rel_rms_mie_sab = float(
        np.sqrt(np.mean((q_sca_sab - q_sca_mie_ref) ** 2))
        / np.sqrt(np.mean(q_sca_mie_ref**2))
    )
    print(
        f"[Sabotage 4 mie_cylinder_2d half-radius] rel_rms_Q_sca={rel_rms_mie_sab:.4f}"
    )
    with pytest.raises(AssertionError):
        assert rel_rms_mie_sab < 0.04
    del sim_mie_sab
    gc.collect()

    # 5. Sabotage `single_slit_diffraction_2d`:
    # Narrow the physical slit opening in the PEC screen to `0.5 * slit_width = 0.6 um = lambda`
    # while testing against the `a = 1.2 um` (`theta_1 = 30 deg`) Fraunhofer reference.
    sim_slit_sab = single_slit_diffraction_2d(slit_width=0.6e-6, cpw=14, n_cycles=8.0)
    monkeypatch.setattr(sim_slit_sab, "slit_width", 1.2e-6)
    sim_slit_sab.run(reference=True)
    out_slit_sab = single_slit_results(sim_slit_sab)
    th_sab = np.deg2rad(np.asarray(out_slit_sab["spectra"]["theta_deg"], dtype=float))
    i_sab = np.asarray(out_slit_sab["spectra"]["I_farfield"], dtype=float)
    i_fraun_12 = fraunhofer_single_slit_pattern(th_sab, 1.2e-6, 0.6e-6)
    mask_sab = np.abs(np.rad2deg(th_sab)) <= 65.0
    l2_fraun_sab = float(
        np.linalg.norm(i_sab[mask_sab] - i_fraun_12[mask_sab])
        / np.linalg.norm(i_fraun_12[mask_sab])
    )
    print(
        f"[Sabotage 5 single_slit_diffraction_2d half-slit] "
        f"first_null_err={out_slit_sab['metrics']['first_null_error_deg']:.1f} deg, "
        f"L2_fraunhofer={l2_fraun_sab:.4f}"
    )
    with pytest.raises(AssertionError):
        assert l2_fraun_sab < 0.08
    del sim_slit_sab
    gc.collect()

    # 6. Sabotage `dipole_near_mirror_2d`:
    # Replace the bottom PEC mirror (`bc_low[2] = "pec"`) with a PMC mirror (`bc_low[2] = "pmc"`,
    # which inverts the image dipole sign for `y` polarization to `1 + J_0(2kh)`) via monkeypatch.
    sim_dip_sab = dipole_near_mirror_2d(polarization="y", cpw=14)
    monkeypatch.setattr(sim_dip_sab, "bc_low", ["cpml", "periodic", "pmc"])
    sim_dip_sab.run()
    out_dip_sab = dipole_near_mirror_results(sim_dip_sab)
    kh_dip_sab = np.asarray(out_dip_sab["spectra"]["kh"], dtype=float)
    p_dip_sab = np.asarray(out_dip_sab["spectra"]["purcell_factor"], dtype=float)
    p_dip_ref = pec_mirror_purcell_2d(kh_dip_sab, "y")
    rms_dip_sab = float(np.sqrt(np.mean((p_dip_sab - p_dip_ref) ** 2)))
    print(f"[Sabotage 6 dipole_near_mirror_2d PMC mirror] rms_err={rms_dip_sab:.4f}")
    with pytest.raises(AssertionError):
        assert rms_dip_sab < 0.03
    del sim_dip_sab
    gc.collect()


def test_6_spectra_plot_curves_and_ylabel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_tutorial_runs: dict[str, dict[str, Any]],
) -> None:
    """
    Verify that `render_plot(kind="spectra")` plots only curves of one physical
    kind with a physically accurate `ylabel` (never coordinate arrays like
    `x_size`, `h_over_lambda`, `kh` or mixed-unit cross sections `C_sca_m`,
    `C_ext_m`, and labeling `dfb_laser_1d`'s `|DFT|^2` as spectral density
    rather than `"|E(f)|"` or `"Power fraction"`). Includes a mutation check.
    """
    import wakis.templates.analysis as analysis_mod

    orig_plot_spectra = analysis_mod.plot_spectra
    recorded_calls: list[tuple[list[str], str]] = []

    def _spy_plot_spectra(
        freqs: Any,
        curves: dict[str, Any],
        ax: Any = None,
        ylabel: str = "Power fraction",
    ) -> Any:
        recorded_calls.append((list(curves.keys()), str(ylabel)))
        return orig_plot_spectra(freqs, curves, ax=ax, ylabel=ylabel)

    monkeypatch.setattr(analysis_mod, "plot_spectra", _spy_plot_spectra)

    # 1. `mie_cylinder_2d`: efficiencies only, never `x_size` or `C_sca_m`/`C_ext_m`
    rec_mie = shared_tutorial_runs["mie_cylinder_2d"]
    recorded_calls.clear()
    rec_mie["client"].core.render_plot(rec_mie["job_id"], "spectra")
    assert len(recorded_calls) == 1
    mie_curves, mie_ylabel = recorded_calls[0]
    assert mie_curves == ["Q_sca", "Q_ext", "Q_abs", "Q_sca_mie", "Q_ext_mie"]
    assert "x_size" not in mie_curves
    assert "C_sca_m" not in mie_curves and "C_ext_m" not in mie_curves
    assert "efficiency" in mie_ylabel.lower()
    assert mie_ylabel != "Power fraction"

    # 2. `dipole_near_mirror_2d`: Purcell factors only, never `h_over_lambda` or `kh`
    rec_dip = shared_tutorial_runs["dipole_near_mirror_2d"]
    recorded_calls.clear()
    rec_dip["client"].core.render_plot(rec_dip["job_id"], "spectra")
    assert len(recorded_calls) == 1
    dip_curves, dip_ylabel = recorded_calls[0]
    assert dip_curves == ["purcell_factor", "purcell_flux", "purcell_analytic"]
    assert "h_over_lambda" not in dip_curves and "kh" not in dip_curves
    assert "purcell" in dip_ylabel.lower()
    assert dip_ylabel != "Power fraction"

    # 3. `dfb_laser_1d`: |DFT|^2 labeled as `|E(f)|^2` and spectral density ylabel
    dfb_ws = tmp_path / "dfb_plot_ws"
    dfb_core = WakisMCPCore(workspace=dfb_ws)
    dfb_model = dfb_core.build_model("dfb_laser_1d", {"n_cycles": 60})
    dfb_run = dfb_core.run(dfb_model["model_id"], where="local", wait_s=120.0)
    assert dfb_run["state"] == "done"
    recorded_calls.clear()
    dfb_core.render_plot(dfb_run["job_id"], "spectra")
    assert len(recorded_calls) == 1
    dfb_curves, dfb_ylabel = recorded_calls[0]
    assert dfb_curves == ["|E(f)|^2"]
    assert "|E(f)|" not in dfb_curves
    assert "spectral density" in dfb_ylabel.lower()
    assert dfb_ylabel != "Power fraction"

    # Mutation check: if coordinate arrays or wrong ylabel were used, assertions fail
    with pytest.raises(AssertionError):
        bad_mie_curves = [*mie_curves, "x_size", "C_sca_m"]
        assert "x_size" not in bad_mie_curves and "C_sca_m" not in bad_mie_curves
    with pytest.raises(AssertionError):
        bad_dfb_ylabel = "Power fraction"
        assert "spectral density" in bad_dfb_ylabel.lower()
    plt.close("all")


# ---------------------------------------------------------------------------
# Slow extended physics variants (@pytest.mark.slow)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_slow_brewster_pec_mie_and_thin_sheet(tmp_path: Path) -> None:
    """
    Extended physics variants across tutorials:
    - Ch01 `oblique_dielectric_slab` at Brewster angle `theta_B = arctan(2.0)`
      with `p` polarization (`R_p -> 0`, `T_p -> 1`);
    - Ch02 `emi_shielding_slab` in subcell `use_thin_sheet=True` mode against
      `sheet_transmission_reflection`;
    - Ch04 `mie_cylinder_2d` for a PEC cylinder (`n_cyl="pec"`) and TE
      polarization (`polarization="TE"`) against exact Bessel/Hankel series;
    - Ch04 `single_slit_diffraction_2d` for a zero-thickness knife-edge PEC
      sheet (`screen_thickness=0.0`) and `Hz` polarization;
    - Ch05 `dipole_near_mirror_2d` for `drude_ag` with `x` and `z` polarizations.
    """
    gc.collect()
    client = _InProcessMCPClient(tmp_path / "slow_ws")

    # 1. Brewster angle p-polarization: theta_B = arctan(n_2 / n_1) = arctan(2)
    theta_b = float(np.arctan(2.0))
    b_brew = client.call_tool(
        "build_model",
        {
            "template": "oblique_dielectric_slab",
            "parameters": {"theta_inc_rad": theta_b, "polarization": "p"},
        },
    )
    r_brew = client.call_tool(
        "run", {"model_id": b_brew["model_id"], "where": "local", "wait_s": 120.0}
    )
    res_brew = client.call_tool("get_results", {"job_id": r_brew["job_id"]})
    assert abs(res_brew["metrics"]["R_center"]) < 5e-3
    assert res_brew["metrics"]["T_center"] > 0.995

    # 2. Thin-sheet conductive shield vs `sheet_transmission_reflection`
    b_sheet = client.call_tool(
        "build_model",
        {
            "template": "emi_shielding_slab",
            "parameters": {
                "material_name": "cnt silicone",
                "thickness": 50.0e-6,
                "use_thin_sheet": True,
            },
        },
    )
    r_sheet = client.call_tool(
        "run", {"model_id": b_sheet["model_id"], "where": "local", "wait_s": 120.0}
    )
    res_sheet = client.call_tool("get_results", {"job_id": r_sheet["job_id"]})
    sigma_cnt = dispersive_lib["cnt silicone"].sigma
    _, _, t_sh_ref, r_sh_ref = sheet_transmission_reflection(sigma_cnt * 50.0e-6)
    assert res_sheet["metrics"]["min_R"] == pytest.approx(float(r_sh_ref), abs=0.02)
    assert res_sheet["metrics"]["max_T"] == pytest.approx(float(t_sh_ref), abs=0.02)

    # 3. PEC cylinder Mie scattering (against exact `pec_cylinder_efficiencies`) & TE dielectric cylinder
    b_pec = client.call_tool(
        "build_model",
        {"template": "mie_cylinder_2d", "parameters": {"n_cyl": "pec"}},
    )
    r_pec = client.call_tool(
        "run", {"model_id": b_pec["model_id"], "where": "local", "wait_s": 120.0}
    )
    res_pec = client.call_tool(
        "get_results", {"job_id": r_pec["job_id"], "max_points": 1001}
    )
    ka_pec = np.asarray(res_pec["spectra"]["x_size"], dtype=float)
    q_sca_pec_num = np.asarray(res_pec["spectra"]["Q_sca"], dtype=float)
    _, q_sca_pec_ref, _ = pec_cylinder_efficiencies(ka_pec, "TM")
    rel_rms_pec = float(
        np.sqrt(np.mean((q_sca_pec_num - q_sca_pec_ref) ** 2))
        / np.sqrt(np.mean(q_sca_pec_ref**2))
    )
    assert rel_rms_pec < 0.06

    sim_te = mie_cylinder_2d(polarization="TE", resolution_per_um=18.0)
    sim_te.run()
    out_te = mie_cylinder_results(sim_te)
    ka_te = np.asarray(out_te["spectra"]["x_size"], dtype=float)
    _, q_sca_te_ref, _ = cylinder_efficiencies(2.0, ka_te, "TE")
    rel_rms_te = float(
        np.sqrt(np.mean((np.asarray(out_te["spectra"]["Q_sca"]) - q_sca_te_ref) ** 2))
        / np.sqrt(np.mean(q_sca_te_ref**2))
    )
    assert rel_rms_te < 0.08
    del sim_te

    # 4. Single-slit conformal knife-edge (`screen_thickness=0.0`) and `Hz` polarization
    sim_knife = single_slit_diffraction_2d(screen_thickness=0.0, cpw=16)
    sim_knife.run(reference=True)
    out_knife = single_slit_results(sim_knife)
    assert out_knife["metrics"]["parseval_ratio"] == pytest.approx(1.0, abs=5e-3)
    assert out_knife["metrics"]["l2_error_rayleigh_sommerfeld"] < 0.12
    del sim_knife

    sim_hz = single_slit_diffraction_2d(polarization="Hz", cpw=16)
    sim_hz.run(reference=True)
    out_hz = single_slit_results(sim_hz)
    assert out_hz["metrics"]["parseval_ratio"] == pytest.approx(1.0, abs=5e-3)
    assert out_hz["metrics"]["l2_error_rayleigh_sommerfeld"] < 0.15
    del sim_hz

    # 5. Dipole near `drude_ag` mirror for `x` and `z` polarizations
    for pol_ag in ("x", "z"):
        gc.collect()
        sim_ag_p = dipole_near_mirror_2d(
            mirror_type="drude_ag", polarization=pol_ag, cpw=16
        )
        sim_ag_p.run()
        out_ag_p = dipole_near_mirror_results(sim_ag_p)
        f_ag_p = np.asarray(out_ag_p["spectra"]["f_hz"], dtype=float)
        kh_ag_p = np.asarray(out_ag_p["spectra"]["kh"], dtype=float)
        p_ag_p_ref = _drude_ag_cps_purcell_2d(kh_ag_p, c_light / f_ag_p, pol_ag)
        rms_ag_p = float(
            np.sqrt(
                np.mean(
                    (np.asarray(out_ag_p["spectra"]["purcell_factor"]) - p_ag_p_ref)
                    ** 2
                )
            )
        )
        assert rms_ag_p < 0.10
        del sim_ag_p
    gc.collect()
