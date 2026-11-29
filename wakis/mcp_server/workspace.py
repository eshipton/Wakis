# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Workspace path sandboxing, atomic JSON persistence, and budget configuration.

Every file access in the MCP server and worker goes through `resolve_inside`,
which validates path components against the identifier regex or a fixed
filename allowlist, rejects symlinks along the path via `os.lstat`, and
requires the resolved target to stay strictly inside the workspace root.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .._version import __version__ as WAKIS_VERSION
from ..estimate import MACHINES

_ID_RE: str = r"^[a-z0-9][a-z0-9_-]{0,63}$"

TOP_DIRS: frozenset[str] = frozenset({"models", "jobs"})
SUB_DIRS: frozenset[str] = frozenset({"plots"})
ALLOWED_FILENAMES: frozenset[str] = frozenset(
    {
        "model.json",
        "job.json",
        "status.json",
        "pid",
        "log.txt",
        "results.json",
        "results.npz",
        "mesh.png",
        "s_parameters.png",
        "impedance.png",
        "spectra.png",
    }
)

# Configuration defaults (§4.2). These are server configuration defaults, not
# benchmark measurements; `local_memory_bytes` matches the project's 2 GB
# memguard cap.
DEFAULT_CONFIG: dict[str, Any] = {
    "local_memory_bytes": 2_000_000_000,
    "local_max_steps": 200_000,
    "local_max_wall_s": 900,
    "max_concurrent_jobs": 1,
    "threads": 1,
    "allow_gpu": False,
    "remote_machine": None,
    "allow_remote_submit": False,
    "remote_submit_argv": None,
}


def validate_id(value: str, label: str = "id") -> str:
    """Validate `value` against the identifier regex `^[a-z0-9][a-z0-9_-]{0,63}$`."""
    if not isinstance(value, str) or "\x00" in value or re.match(_ID_RE, value) is None:
        raise ValueError(
            f"Invalid {label} {value!r}: must match {_ID_RE} "
            "(lowercase alphanumeric, '_', '-', 1..64 chars)."
        )
    return value


def _is_allowed_filename(part: str) -> bool:
    """Return True if `part` is in the fixed file allowlist or `<id>.s1p`."""
    if part in ALLOWED_FILENAMES:
        return True
    if part.endswith(".s1p") and len(part) > 4:
        stem = part[:-4]
        return re.match(_ID_RE, stem) is not None
    return False


def _validate_part(part: str, index: int, total: int) -> None:
    """Validate a single relative path component passed to `resolve_inside`."""
    if not isinstance(part, str) or not part or "\x00" in part:
        raise ValueError(f"Invalid path component {part!r}.")
    if part in (".", ".."):
        raise ValueError(f"Path traversal component {part!r} is not allowed.")
    if index == 0 and part in TOP_DIRS:
        return
    if part in SUB_DIRS:
        return
    if index == total - 1 and _is_allowed_filename(part):
        return
    validate_id(part, label="path component")


def _check_no_symlinks(root_resolved: Path, target_joined: Path) -> None:
    """Refuse symlinks anywhere on `root_resolved` or between root and target."""
    for candidate in (root_resolved, *root_resolved.parents):
        try:
            st = os.lstat(candidate)
        except FileNotFoundError:
            continue
        if os.path.islink(candidate) or (st.st_mode & 0o170000) == 0o120000:
            raise ValueError("Symlinks are not allowed in the workspace path.")

    rel_parts = target_joined.relative_to(root_resolved).parts
    cur = root_resolved
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            continue
        if os.path.islink(cur) or (st.st_mode & 0o170000) == 0o120000:
            raise ValueError(f"Refusing symlink inside workspace: {part!r}.")


def _resolve_and_check(root_path: Path, parts: tuple[str, ...]) -> Path:
    """
    Join `parts` under `root_path`, reject symlinks, resolve, and check containment.
    """
    root_resolved = root_path.resolve(strict=False)
    joined = root_resolved.joinpath(*parts)
    if not joined.is_relative_to(root_resolved):
        raise ValueError("Path escapes the workspace root.")
    _check_no_symlinks(root_resolved, joined)
    resolved = joined.resolve(strict=False)
    if not resolved.is_relative_to(root_resolved):
        raise ValueError("Resolved path escapes the workspace root.")
    return resolved


def resolve_inside(root: str | Path, *parts: str) -> Path:
    """
    Validate and resolve `*parts` strictly inside workspace `root`.

    Parameters
    ----------
    root : str or Path
        Workspace root directory.
    *parts : str
        Relative path components (`models`, `<id>`, `jobs`, allowed filenames).

    Returns
    -------
    Path
        Resolved path guaranteed to lie inside `Path(root).resolve()` with no
        symlinks along the path.
    """
    root_path = Path(root)
    str_parts = tuple(str(p) for p in parts)
    total = len(str_parts)
    for i, part in enumerate(str_parts):
        _validate_part(part, i, total)
    return _resolve_and_check(root_path, str_parts)


def get_workspace_root(workspace: str | Path | None = None) -> Path:
    """Determine the workspace directory from argument, env, or default."""
    if workspace is not None:
        raw = Path(workspace)
    elif os.environ.get("WAKIS_MCP_WORKSPACE"):
        raw = Path(os.environ["WAKIS_MCP_WORKSPACE"])
    else:
        raw = Path("./wakis-mcp-workspace")
    resolved = raw.resolve(strict=False)
    resolved.mkdir(parents=True, exist_ok=True)
    (resolved / "models").mkdir(parents=True, exist_ok=True)
    (resolved / "jobs").mkdir(parents=True, exist_ok=True)
    return resolved


def _is_dict_obj(obj: Any) -> bool:
    """Return True if `obj` is a dict."""
    return isinstance(obj, dict)


def _is_bool_obj(obj: Any) -> bool:
    """Return True if `obj` is a bool."""
    return isinstance(obj, bool)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load and validate the server budget configuration JSON file.

    Unknown keys or invalid value types raise `ValueError`.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config_path is None:
        return cfg

    p = Path(config_path)
    if not p.is_file():
        raise ValueError(f"Config file does not exist: {p.name!r}.")
    with open(p, "r", encoding="utf-8") as fh:
        user_cfg = json.load(fh)
    if not _is_dict_obj(user_cfg):
        raise ValueError("Config file must contain a JSON object.")

    unknown = set(user_cfg.keys()) - set(DEFAULT_CONFIG.keys())
    if unknown:
        raise ValueError(
            f"Unknown config key(s): {sorted(unknown)}. "
            f"Allowed keys: {sorted(DEFAULT_CONFIG)}."
        )

    for key, val in user_cfg.items():
        if key in ("local_memory_bytes", "local_max_wall_s"):
            if (
                _is_bool_obj(val)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(f"Config {key!r} must be a positive finite number.")
            cfg[key] = float(val)
        elif key in ("local_max_steps", "max_concurrent_jobs", "threads"):
            if _is_bool_obj(val) or not isinstance(val, int) or val < 1:
                raise ValueError(f"Config {key!r} must be a positive integer.")
            cfg[key] = int(val)
        elif key in ("allow_gpu", "allow_remote_submit"):
            if not _is_bool_obj(val):
                raise ValueError(f"Config {key!r} must be a boolean.")
            cfg[key] = val
        elif key == "remote_machine":
            if val is not None and (not isinstance(val, str) or val not in MACHINES):
                raise ValueError(
                    f"Config 'remote_machine' must be null or one of {sorted(MACHINES)}."
                )
            cfg[key] = val
        elif key == "remote_submit_argv":
            if val is not None and (
                not isinstance(val, list)
                or not val
                or not all(isinstance(x, str) and x for x in val)
            ):
                raise ValueError(
                    "Config 'remote_submit_argv' must be null or a non-empty list of strings."
                )
            cfg[key] = val

    return cfg


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def package_git_sha() -> str | None:
    """Read the git commit SHA from `.git` if available without running a subprocess."""
    pkg_root = Path(__file__).resolve().parent.parent.parent
    git_entry = pkg_root / ".git"
    try:
        if git_entry.is_file():
            content = git_entry.read_text(encoding="utf-8").strip()
            if content.startswith("gitdir:"):
                git_dir = (pkg_root / content.split(":", 1)[1].strip()).resolve()
            else:
                return None
        elif git_entry.is_dir():
            git_dir = git_entry
        else:
            return None

        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_rel = head.split(":", 1)[1].strip()
            for base in (git_dir, git_dir.parent.parent):
                ref_file = base / ref_rel
                if ref_file.is_file():
                    sha = ref_file.read_text(encoding="utf-8").strip()
                    if re.match(r"^[0-9a-f]{7,40}$", sha):
                        return sha[:8]
            return None
        if re.match(r"^[0-9a-f]{7,40}$", head):
            return head[:8]
    except OSError:
        return None
    return None


def package_metadata() -> dict[str, Any]:
    """Return privacy-safe package version and git SHA metadata."""
    return {
        "wakis_version": WAKIS_VERSION,
        "git_sha": package_git_sha(),
    }


def atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    """Atomically write `data` as UTF-8 JSON to `target` via temp file + `os.replace`."""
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


def sanitize_text_paths(text: str, root: Path) -> str:
    """Replace occurrences of the absolute workspace root path and user home with relative tokens."""
    out = text
    root_str = str(root.resolve(strict=False))
    if root_str:
        out = out.replace(root_str + "/", "").replace(root_str, ".")
    home_str = os.path.expanduser("~")
    if home_str and home_str != "/":
        out = out.replace(home_str, "~")
    return out
