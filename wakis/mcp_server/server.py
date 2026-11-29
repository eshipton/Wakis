# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Thin Model Context Protocol (MCP) adapter over `WakisMCPCore` (`mcp>=2.3,<3`).

Registers the 11 tools of §3, the four `wakis://` resources, and the
`design_loop` prompt on `mcp.server.mcpserver.MCPServer`. All calls into
Wakis and Matplotlib redirect `sys.stdout` to `sys.stderr` so the JSON-RPC
stdio transport stream stays clean.
"""

from __future__ import annotations

import base64
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import workspace as ws_mod
from .core import DESIGN_LOOP_GUIDE, WakisMCPCore, _is_real_num
from .workspace import sanitize_text_paths

TOOL_NAMES: tuple[str, ...] = (
    "list_templates",
    "describe_template",
    "build_model",
    "preflight",
    "run",
    "job_status",
    "list_jobs",
    "list_models",
    "cancel_job",
    "get_results",
    "render_plot",
)

SUPPORTED_RUNNERS: tuple[str, ...] = (
    "simulation",
    "linearized_beam",
    "wake",
    "adjoint",
)

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "list_templates",
        "describe_template",
        "preflight",
        "job_status",
        "list_jobs",
        "list_models",
        "get_results",
    }
)


def _safe_invoke(core: WakisMCPCore, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Execute `fn(*args, **kwargs)` with `stdout` redirected to `stderr` and
    convert any exception into a sanitized MCP `ToolError` without path leaks.

    MCP SDK 2.x replaces the text of any other exception with a generic
    "Error executing tool"; `ToolError` keeps the message, so clients see why a
    call failed (e.g. the preflight refusal reasons).
    """
    from mcp.server.mcpserver.exceptions import ToolError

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
        msg = sanitize_text_paths(str(exc), core.root)
        raise ToolError(msg) from None


def _tool_decorator(server: Any, *, read_only: bool = False) -> Any:
    """Return `@server.tool(...)` with `ToolAnnotations(readOnlyHint=True)` when supported."""
    if read_only:
        try:
            from mcp.types import ToolAnnotations

            return server.tool(annotations=ToolAnnotations(readOnlyHint=True))
        except (ImportError, TypeError, ValueError):
            return server.tool()
    return server.tool()


def create_server(
    workspace: str | Path | None = None,
    config_path: str | Path | None = None,
    config_override: dict[str, Any] | None = None,
) -> Any:
    """
    Create and return a configured `MCPServer` instance bound to `workspace`.
    """
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.utilities.types import Image

    core = WakisMCPCore(
        workspace=workspace,
        config_path=config_path,
        config_override=config_override,
    )
    server = MCPServer("wakis")
    server.wakis_core = core

    @_tool_decorator(server, read_only=True)
    def list_templates() -> list[dict[str, str]]:
        """List all allowlisted Wakis simulation templates (`name`, `category`, `summary`)."""
        return _safe_invoke(core, core.list_templates)

    @_tool_decorator(server, read_only=True)
    def describe_template(name: str) -> dict[str, Any]:
        """Return parameter schema, units, defaults, and validation notes for template `name`."""
        return _safe_invoke(core, core.describe_template, name)

    @_tool_decorator(server, read_only=False)
    def build_model(
        template: str,
        parameters: dict[str, Any] | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Build a template model without allocating the solver and return mesh and design values."""
        return _safe_invoke(
            core, core.build_model, template, parameters=parameters, name=name
        )

    @_tool_decorator(server, read_only=True)
    def preflight(model_id: str, where: str = "local") -> dict[str, Any]:
        """Estimate peak memory and upper-bound run time for `model_id` against configured budgets."""
        return _safe_invoke(core, core.preflight, model_id, where=where)

    @_tool_decorator(server, read_only=False)
    async def run(
        model_id: str,
        where: str = "local",
        energy_decay: float | None = None,
        wait_s: float = 0.0,
    ) -> dict[str, Any]:
        """Re-preflight `model_id` and launch a worker job (`local`, `export`, or `remote`)."""
        import anyio

        if not _is_real_num(wait_s):
            raise ValueError("Parameter 'wait_s' must be a number in [0, 120].")
        wait_val = float(wait_s)
        if not (0.0 <= wait_val <= 120.0):
            raise ValueError("Parameter 'wait_s' must be in [0, 120].")

        res = _safe_invoke(
            core,
            core.run,
            model_id,
            where=where,
            energy_decay=energy_decay,
            wait_s=0.0,
        )
        if where == "local" and wait_val > 0.0:
            deadline = time.monotonic() + wait_val
            while time.monotonic() < deadline:
                st = _safe_invoke(core, core.job_status, res["job_id"])
                if st["state"] not in ("queued", "running"):
                    res["state"] = st["state"]
                    break
                await anyio.sleep(0.05)
        return res

    @_tool_decorator(server, read_only=True)
    def job_status(job_id: str) -> dict[str, Any]:
        """Return current status, step count, peak RSS, and log tail for `job_id`."""
        return _safe_invoke(core, core.job_status, job_id)

    @_tool_decorator(server, read_only=True)
    def list_jobs() -> list[dict[str, Any]]:
        """List all simulation jobs in the workspace."""
        return _safe_invoke(core, core.list_jobs)

    @_tool_decorator(server, read_only=True)
    def list_models() -> list[dict[str, Any]]:
        """List all built models in the workspace."""
        return _safe_invoke(core, core.list_models)

    @_tool_decorator(server, read_only=False)
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel a running local worker job (`SIGTERM` then `SIGKILL`)."""
        return _safe_invoke(core, core.cancel_job, job_id)

    @_tool_decorator(server, read_only=True)
    def get_results(job_id: str, max_points: int = 101) -> dict[str, Any]:
        """Return engineering metrics and decimated spectra for completed job `job_id`."""
        return _safe_invoke(core, core.get_results, job_id, max_points=max_points)

    @_tool_decorator(server, read_only=False)
    def render_plot(
        id: str, kind: str
    ):  # no return annotation: a list[Any] schema cannot serialize Image
        """Render a PNG plot (`mesh`, `s_parameters`, `impedance`, `spectra`) and return image + path."""
        info = _safe_invoke(core, core.render_plot, id, kind)
        rel_path = info["path"]
        abs_path = ws_mod.resolve_inside(core.root, *rel_path.split("/"))
        png_bytes = abs_path.read_bytes()
        return [Image(data=png_bytes, format="png"), json.dumps({"path": rel_path})]

    @server.resource("wakis://guide/design-loop")
    def resource_design_loop() -> str:
        """Design-loop engineering rules R1-R8."""
        return DESIGN_LOOP_GUIDE

    @server.resource("wakis://templates/{name}")
    def resource_template(name: str) -> str:
        """Template builder docstring and validation notes from `docs/templates.md`."""
        return _safe_invoke(core, core.get_template_resource, name)

    @server.resource("wakis://config")
    def resource_config() -> str:
        """Effective read-only server budget configuration."""
        return json.dumps(core.get_config_dict(), indent=2)

    @server.resource("wakis://jobs/{job_id}/log")
    def resource_job_log(job_id: str) -> str:
        """Sanitized worker log for `job_id`."""
        return _safe_invoke(core, core.get_job_log, job_id)

    @server.prompt()
    def design_loop(goal: str) -> str:
        """Prompt instructing the assistant to follow the Wakis R1-R8 design loop for `goal`."""
        return f"{DESIGN_LOOP_GUIDE}\n## Design Goal\n{goal}\n"

    return server


def unpack_tool_result(result: Any) -> Any:
    """
    Extract the JSON-decoded payload from an MCP `CallToolResult` or direct
    return value.
    """
    if isinstance(result, (dict, list)):
        return result
    if getattr(result, "is_error", False):
        texts = [
            getattr(c, "text", "")
            for c in getattr(result, "content", ())
            if getattr(c, " text", None) or hasattr(c, "text")
        ]
        raise ValueError("; ".join(texts) or "MCP tool returned is_error=True")

    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict):
        if set(sc.keys()) == {"result"} and isinstance(sc["result"], list):
            return sc["result"]
        return sc

    content = getattr(result, "content", None)
    if content is not None:
        parsed_items = []
        for block in content:
            if hasattr(block, "text") and isinstance(block.text, str):
                parsed_items.append(json.loads(block.text))
        if len(parsed_items) == 1:
            return parsed_items[0]
        return parsed_items
    return result


def extract_plot_result(result: Any, ws_root: Path) -> tuple[bytes, str]:
    """
    Extract `(png_bytes, rel_path)` from `render_plot` tool output (either an
    MCP `CallToolResult` or a `WakisMCPCore.render_plot` dict).
    """
    if isinstance(result, dict) and "path" in result:
        rel_path = str(result["path"])
        abs_path = ws_mod.resolve_inside(ws_root, *rel_path.split("/"))
        return abs_path.read_bytes(), rel_path

    if getattr(result, "is_error", False):
        unpack_tool_result(result)

    png_bytes: bytes | None = None
    rel_path_found: str | None = None
    for block in getattr(result, "content", ()):
        btype = getattr(block, "type", None)
        if btype == "image" or hasattr(block, "data"):
            raw_data = block.data
            png_bytes = (
                base64.b64decode(raw_data)
                if isinstance(raw_data, str)
                else bytes(raw_data)
            )
        elif hasattr(block, "text") and isinstance(block.text, str):
            payload = json.loads(block.text)
            if isinstance(payload, dict) and "path" in payload:
                rel_path_found = str(payload["path"])

    if png_bytes is None or rel_path_found is None:
        raise ValueError("render_plot result missing image content or path.")
    return png_bytes, rel_path_found
