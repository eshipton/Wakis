# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
CLI entry point for the Wakis MCP server (`wakis-mcp` / `python -m wakis.mcp_server`).
"""

from __future__ import annotations

import argparse
import json
import sys

from .._version import __version__ as WAKIS_VERSION
from .workspace import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wakis-mcp",
        description="Model Context Protocol (MCP) stdio server for Wakis design templates.",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Workspace directory path (default: $WAKIS_MCP_WORKSPACE or ./wakis-mcp-workspace).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to budget configuration JSON file.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"wakis-mcp {WAKIS_VERSION}",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print effective budget configuration as JSON and exit.",
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ValueError as exc:
        print(f"wakis-mcp config error: {exc}", file=sys.stderr)
        return 2

    if args.print_config:
        print(json.dumps(cfg, indent=2))
        return 0

    py_ver = (sys.version_info.major, sys.version_info.minor)
    if py_ver < (3, 10):
        print(
            'wakis-mcp requires Python >= 3.10; install with: pip install "wakis[mcp]"',
            file=sys.stderr,
        )
        return 2

    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError:
        print(
            'wakis-mcp requires the mcp package; install with: pip install "wakis[mcp]"',
            file=sys.stderr,
        )
        return 2

    from .server import create_server

    server = create_server(workspace=args.workspace, config_path=args.config)
    server.run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
