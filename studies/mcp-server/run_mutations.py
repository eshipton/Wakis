# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mutation verification script for `wakis.mcp_server` (§8 of Brief W5-4).

Monkeypatches private helpers of `wakis.mcp_server.*` (and injects a temporary
`sitecustomize.py` first on `PYTHONPATH` for subprocess mutations MU11 and
MU13) and runs the target tests in `tests/test_154_mcp_server.py` in-process
via `pytest.main`. Prints `mutation | target tests | predicted | observed` and
exits with code 1 if any mutation is not caught.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

from wakis.mcp_server import core, registry, worker, workspace

ROOT = Path(__file__).resolve().parent.parent.parent
TEST_FILE = str(ROOT / "tests" / "test_154_mcp_server.py")


def _mu1_budget_always_ok(
    est: Any, config: dict[str, Any], where: str
) -> tuple[str, list[str]]:
    """MU1: Budget comparison always returns ('ok', [])."""
    _ = (est, config, where)
    return "ok", []


def _mu2_skip_run_preflight(self: Any, model_id: str, where: str) -> dict[str, Any]:
    """MU2: `run` skips its own preflight check."""
    _ = where
    return {
        "verdict": "ok",
        "reasons": [],
        "export_command": f"python -m wakis.mcp_server.worker jobs/{model_id}",
    }


def _mu3_plain_join(root: str | Path, *parts: str) -> Path:
    """MU3: `resolve_inside` = plain path join without validation."""
    return Path(root).joinpath(*parts)


def _mu4_containment_before_symlinks(root_path: Path, parts: tuple[str, ...]) -> Path:
    """MU4: Check lexical containment before resolving symlinks."""
    root_abs = Path(os.path.abspath(root_path))
    joined_abs = Path(os.path.abspath(root_abs.joinpath(*parts)))
    if not joined_abs.is_relative_to(root_abs):
        raise ValueError("Path escapes the workspace root.")
    return joined_abs.resolve(strict=False)


def _mu6_allow_unknown_parameters(
    raw_params: dict[str, Any], allowed_names: set[str]
) -> None:
    """MU6: Unknown parameters passed through without raising ValueError."""
    _ = (raw_params, allowed_names)


def _mu7_ignore_remote_gate(config: dict[str, Any], export_cmd: str) -> None:
    """MU7: Remote gate ignores `allow_remote_submit`."""
    _ = (config, export_cmd)


def _mu8_no_step_budget(default_steps: int, local_max_steps: int) -> int:
    """MU8: Step budget not applied (`max_time` uses default steps)."""
    _ = local_max_steps
    return int(default_steps)


def _mu9_dead_worker_done(status: dict[str, Any]) -> dict[str, Any]:
    """MU9: Dead `running` worker reported as `done` instead of `failed`."""
    updated = dict(status)
    updated["state"] = "done"
    return updated


def _mu10_swap_s11_s21(results: dict[str, Any]) -> dict[str, Any]:
    """MU10: Swap S11 and S21 and conjugate S11 in `get_results`."""
    mutated = dict(results)
    spectra = dict(mutated["spectra"])
    if "S11" in spectra and "S21" in spectra:
        s11_orig = dict(spectra["S11"])
        s21_orig = dict(spectra["S21"])
        s21_conj = dict(s21_orig)
        s21_conj["im"] = [-float(v) for v in s21_orig["im"]]
        spectra["S11"] = s21_conj
        spectra["S21"] = s11_orig
    mutated["spectra"] = spectra
    return mutated


def _mu11_no_watchdog(*args: Any, **kwargs: Any) -> None:
    """MU11: Watchdog thread not started."""
    _ = (args, kwargs)


def _mu12_absolute_workspace_path(root: Path, rel_job_dir: str) -> str:
    """MU12: `job.json` stores the absolute workspace path."""
    return str(Path(root).resolve() / rel_job_dir)


_SITECUSTOMIZE_MU11 = """
import wakis.mcp_server.worker as _w
_w._start_watchdog = lambda *a, **kw: None
"""

_SITECUSTOMIZE_MU13 = """
import sys
import wakis.mcp_server.core as _c
_orig_bm = _c.WakisMCPCore.build_model
def _noisy_build_model(self, *args, **kwargs):
    print("MU13_STDOUT_POLLUTION", file=sys.__stdout__, flush=True)
    return _orig_bm(self, *args, **kwargs)
_c.WakisMCPCore.build_model = _noisy_build_model
"""


MUTATIONS: list[tuple[str, tuple[Any, str] | None, Any, list[str], str, str | None]] = [
    (
        "MU1",
        (core, "_check_budget"),
        _mu1_budget_always_ok,
        ["test_c4_budget_refusal"],
        "C4 preflight verdict 'ok' instead of 'refused'",
        None,
    ),
    (
        "MU2",
        (core.WakisMCPCore, "_preflight_for_run"),
        _mu2_skip_run_preflight,
        ["test_c4_budget_refusal"],
        "C4 run(where='local') skips preflight and calls Popen",
        None,
    ),
    (
        "MU3",
        (workspace, "resolve_inside"),
        _mu3_plain_join,
        ["test_c5_sandbox"],
        "C5 resolve_inside('../x') does not raise ValueError",
        None,
    ),
    (
        "MU4",
        (workspace, "_resolve_and_check"),
        _mu4_containment_before_symlinks,
        ["test_c5_sandbox"],
        "C5 symlinked job folder passes lexical containment check",
        None,
    ),
    (
        "MU5",
        (workspace, "_ID_RE"),
        r"^[a-z0-9/][a-z0-9/_-]{0,63}$",
        ["test_c5_sandbox"],
        "C5 id 'a/b' accepted by regex",
        None,
    ),
    (
        "MU6",
        (registry, "_check_unknown_parameters"),
        _mu6_allow_unknown_parameters,
        ["test_c2_validation"],
        "C2 unknown parameter 'unknown_xyz' not refused",
        None,
    ),
    (
        "MU7",
        (core, "_check_remote_allowed"),
        _mu7_ignore_remote_gate,
        ["test_c6_remote_gate"],
        "C6 run(where='remote') not refused when allow_remote_submit=False",
        None,
    ),
    (
        "MU8",
        (core, "_compute_step_budget"),
        _mu8_no_step_budget,
        ["test_c13_step_budget"],
        "C13 runs to energy_decay instead of step_budget",
        None,
    ),
    (
        "MU9",
        (core, "_dead_worker_status"),
        _mu9_dead_worker_done,
        ["test_c7_worker_death"],
        "C7 dead running worker reported as 'done'",
        None,
    ),
    (
        "MU10",
        (core, "_postprocess_results"),
        _mu10_swap_s11_s21,
        ["test_c11_direct_api_equality"],
        "C11 S11/S21 mismatch against direct waveguide_s_parameters",
        None,
    ),
    (
        "MU11",
        (worker, "_start_watchdog"),
        _mu11_no_watchdog,
        ["test_c8_worker_memory_watchdog"],
        "C8 50 MB job completes with state='done' (exit 0) without watchdog",
        _SITECUSTOMIZE_MU11,
    ),
    (
        "MU12",
        (core, "_job_record_workspace_path"),
        _mu12_absolute_workspace_path,
        ["test_c9_privacy"],
        "C9 job.json contains absolute workspace path",
        None,
    ),
    (
        "MU13",
        None,
        None,
        ["test_c14_stdio_framing"],
        "C14 stray print() on build_model pollutes subprocess stdout",
        _SITECUSTOMIZE_MU13,
    ),
]


def _extract_failure_summary(output: str) -> str:
    """Extract a concise one-line failure reason from pytest output."""
    for line in output.splitlines():
        s = line.strip()
        if s.startswith(("E   AssertionError:", "E   Failed:", "E   ValueError:")):
            msg = re.sub(r"^E\s+", "", s)
            return msg[:90]
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("E   "):
            return re.sub(r"^E\s+", "", s)[:90]
    return "non-zero exit"


def main() -> int:
    rows: list[tuple[str, str, str, str]] = []
    all_caught = True

    for mu_id, target_spec, patch_val, tests, predicted, site_code in MUTATIONS:
        orig_val = None
        if target_spec is not None:
            target_obj, attr_name = target_spec
            orig_val = getattr(target_obj, attr_name)
            setattr(target_obj, attr_name, patch_val)

        orig_pythonpath = os.environ.get("PYTHONPATH")
        tmp_site_dir = None
        if site_code is not None:
            tmp_site_dir = tempfile.TemporaryDirectory(prefix=f"wakis_{mu_id}_")
            sc_path = Path(tmp_site_dir.name) / "sitecustomize.py"
            sc_path.write_text(site_code.strip() + "\n", encoding="utf-8")
            parts = [tmp_site_dir.name, str(ROOT)]
            if orig_pythonpath:
                parts.append(orig_pythonpath)
            os.environ["PYTHONPATH"] = os.pathsep.join(parts)

        observed_parts: list[str] = []
        caught_this_mu = True
        try:
            for tname in tests:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    code = int(
                        pytest.main(
                            [
                                f"{TEST_FILE}::{tname}",
                                "-q",
                                "--tb=short",
                                "-p",
                                "no:cacheprovider",
                            ]
                        )
                    )
                out = buf.getvalue()
                if code == 0:
                    caught_this_mu = False
                    observed_parts.append(f"{tname}: SURVIVED (exit 0)")
                else:
                    reason = _extract_failure_summary(out)
                    observed_parts.append(f"{tname}: KILLED ({reason})")
        finally:
            if target_spec is not None:
                target_obj, attr_name = target_spec
                setattr(target_obj, attr_name, orig_val)
            if tmp_site_dir is not None:
                if orig_pythonpath is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = orig_pythonpath
                tmp_site_dir.cleanup()

        if not caught_this_mu:
            all_caught = False
        rows.append(
            (
                mu_id,
                ", ".join(tests),
                predicted,
                "; ".join(observed_parts),
            )
        )

    header = ("mutation", "target tests", "predicted", "observed")
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(4)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*header))
    print(sep)
    for r in rows:
        print(fmt.format(*r))

    if not all_caught:
        print("\nERROR: One or more mutations survived!", file=sys.stderr)
        return 1
    print(f"\nAll {len(rows)} mutations caught.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
