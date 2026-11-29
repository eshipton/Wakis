# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Scripted MCP design-loop demonstration on a WR-90 inductive iris (§5 and §6 of Brief W5-4).

Usage:
    python examples/mcp_design_loop_demo.py [--quick] --out DIR

Runs the engineering design loop of §5 (R1-R8) without an AI assistant:
1. Lists templates and describes `rectangular_waveguide` (R1).
2. Sweeps `iris_width` across three openings inside the WR-90 broad wall
   `a = 22.86 mm` (`[8.0, 12.0, 16.0] mm`, or `[12.0, 16.0] mm` with `--quick`):
   - `build_model` and `render_plot(kind="mesh")` (R2),
   - `preflight` (R3),
   - `run(where="local", wait_s=120)` and `get_results` (R5-R7),
   - `render_plot(kind="s_parameters")`.
3. Saves the mesh and S-parameter plots into `--out` and prints a summary table
   (`iris_width`, `max|S11|`, power balance range, `job_id`, wall time [s]).
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import time
from pathlib import Path
from typing import Any

from wakis.mcp_server.core import WakisMCPCore
from wakis.mcp_server.server import (
    create_server,
    extract_plot_result,
    unpack_tool_result,
)


class _CoreClientAdapter:
    """In-process fallback adapter matching the `Client(server)` tool interface when `mcp` is absent."""

    def __init__(self, core: WakisMCPCore) -> None:
        self._core = core

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        fn = getattr(self._core, name)
        return fn(**arguments)


async def _execute_loop(
    client: Any,
    ws_dir: Path,
    out_dir: Path,
    iris_widths_m: list[float],
) -> list[dict[str, Any]]:
    # R1: list_templates and describe_template
    templates = unpack_tool_result(await client.call_tool("list_templates", {}))
    desc = unpack_tool_result(
        await client.call_tool("describe_template", {"name": "rectangular_waveguide"})
    )
    assert any(t["name"] == "rectangular_waveguide" for t in templates)
    assert desc["name"] == "rectangular_waveguide"

    rows: list[dict[str, Any]] = []
    for idx, iris_w in enumerate(iris_widths_m):
        # R2: build_model + mesh plot before running
        model = unpack_tool_result(
            await client.call_tool(
                "build_model",
                {
                    "template": "rectangular_waveguide",
                    "parameters": {"iris_width": float(iris_w)},
                },
            )
        )
        model_id = model["model_id"]
        mesh_res = await client.call_tool(
            "render_plot", {"id": model_id, "kind": "mesh"}
        )
        mesh_bytes, mesh_rel = extract_plot_result(mesh_res, ws_dir)
        if idx == 0:
            (out_dir / "wr90_iris_mesh.png").write_bytes(mesh_bytes)

        # R3: preflight before every run
        pf = unpack_tool_result(
            await client.call_tool(
                "preflight", {"model_id": model_id, "where": "local"}
            )
        )
        if pf["verdict"] != "ok":
            raise RuntimeError(f"Preflight refused {model_id}: {pf['reasons']}")

        # Run locally and collect results
        t0 = time.monotonic()
        run_info = unpack_tool_result(
            await client.call_tool(
                "run",
                {"model_id": model_id, "where": "local", "wait_s": 120.0},
            )
        )
        wall_s = time.monotonic() - t0
        job_id = run_info["job_id"]

        res = unpack_tool_result(
            await client.call_tool("get_results", {"job_id": job_id})
        )
        s_res = await client.call_tool(
            "render_plot", {"id": job_id, "kind": "s_parameters"}
        )
        s_bytes, s_rel = extract_plot_result(s_res, ws_dir)
        if idx == 0:
            (out_dir / "wr90_iris_s_parameters.png").write_bytes(s_bytes)

        metrics = res["metrics"]
        rows.append(
            {
                "iris_width_mm": float(iris_w * 1e3),
                "max_abs_s11": float(metrics["max_abs_s11"]),
                "pb_min": float(metrics["power_balance_min"]),
                "pb_max": float(metrics["power_balance_max"]),
                "stopped_by": str(res["stopped_by"]),
                "job_id": job_id,
                "wall_s": float(wall_s),
                "mesh_plot": mesh_rel,
                "s_plot": s_rel,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the Wakis MCP design-loop demo on a WR-90 inductive iris."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run two iris widths (12 mm, 16 mm) instead of three (8 mm, 12 mm, 16 mm).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for workspace and generated plots.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out).resolve(strict=False)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = out_dir / "workspace"

    iris_widths_m = [12e-3, 16e-3] if args.quick else [8e-3, 12e-3, 16e-3]
    has_mcp = importlib.util.find_spec("mcp") is not None

    if has_mcp:
        import anyio
        from mcp import Client

        server = create_server(workspace=ws_dir)

        async def _main_mcp() -> list[dict[str, Any]]:
            async with Client(server) as client:
                return await _execute_loop(
                    client, server.wakis_core.root, out_dir, iris_widths_m
                )

        rows = anyio.run(_main_mcp)
    else:
        import asyncio

        core = WakisMCPCore(workspace=ws_dir)

        async def _main_core() -> list[dict[str, Any]]:
            client = _CoreClientAdapter(core)
            return await _execute_loop(client, core.root, out_dir, iris_widths_m)

        rows = asyncio.run(_main_core())

    header = (
        f"{'iris_width [mm]':>15} | {'max|S11|':>10} | "
        f"{'power_balance [min, max]':>26} | {'stopped_by':>12} | "
        f"{'job_id':<14} | {'wall [s]':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        pb_str = f"[{r['pb_min']:.4f}, {r['pb_max']:.4f}]"
        print(
            f"{r['iris_width_mm']:15.2f} | {r['max_abs_s11']:10.4f} | "
            f"{pb_str:>26} | {r['stopped_by']:>12} | "
            f"{r['job_id']:<14} | {r['wall_s']:8.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
