# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Model Context Protocol (MCP) server package for Wakis design templates.

Exposes the validated template builders of `wakis.templates` through a
sandboxed workspace, resource preflight estimator, background worker
subprocess, and plotting/analysis tools.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_CONFIG",
    "REGISTRY",
    "WakisMCPCore",
    "describe_template",
    "list_templates",
    "load_config",
    "resolve_inside",
]


def __getattr__(name: str) -> Any:
    if name == "WakisMCPCore":
        from .core import WakisMCPCore

        return WakisMCPCore
    if name in ("REGISTRY", "describe_template", "list_templates"):
        from . import registry

        return getattr(registry, name)
    if name in ("DEFAULT_CONFIG", "load_config", "resolve_inside"):
        from . import workspace

        return getattr(workspace, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
