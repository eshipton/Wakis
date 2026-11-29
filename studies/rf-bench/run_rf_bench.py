# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Command-line interface for the cross-solver RF benchmark suite.

Subcommands:
* ``list``: emit one JSON line per ``(case, arm, rung)`` task with preflight.
* ``run``: run ``R`` fresh-process repeats of one ``(case, arm, rung)`` sequentially.
* ``quick``: run coarse rungs of active and control cases in a process pool
  (``timing_valid=False``) and verify ``self_check == 1000``.
* ``merge``: combine per-task JSON records from a directory into a suite JSON.
* ``make-reference``: build an ``rfbench-reference/1`` file from ladder records.
* ``score``: compute an ``rfbench-score/1`` file against a reference in
  ``ladder`` or ``pinned`` mode.
* ``batch-plan``: print Cloud Batch ``bin/batch-run`` commands for the coordinator.
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from wakis.benchmarks.rf.cases import (
    PREDICTIONS,
    SCORED,
    SUITE_VERSION,
    get_rf_case,
    list_rf_cases,
)
from wakis.benchmarks.rf.runner import RF_ARMS, preflight_task, run_task
from wakis.benchmarks.rf.score import (
    dumps,
    make_reference,
    rung_times,
    score_records,
    suite_score,
)


def _active_and_control_cases():
    return list_rf_cases(status="active") + list_rf_cases(status="control")


def _load_records_from_file_or_dir(path):
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.json"))
        out = []
        for f in files:
            data = json.loads(f.read_text())
            if isinstance(data, dict) and data.get("schema") == "rfbench-record/1":
                out.append(data)
            elif isinstance(data, dict) and "records" in data:
                out.extend(data["records"])
        return out
    data = json.loads(p.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "records" in data:
        return list(data["records"])
    if isinstance(data, dict) and data.get("schema") == "rfbench-record/1":
        return [data]
    raise ValueError(f"Cannot load benchmark records from {str(p)!r}.")


def _cmd_list(args):
    arms = args.arms or list(RF_ARMS.keys())
    for c_name in _active_and_control_cases():
        case = get_rf_case(c_name)
        for a_name in arms:
            for r_idx in range(len(case.ladder)):
                pf = preflight_task(case, a_name, r_idx, machine=args.machine)
                row = {
                    "case": c_name,
                    "status": case.status,
                    "arm": a_name,
                    "rung": r_idx,
                    "resolution": pf["resolution"],
                    "preflight": pf,
                }
                print(json.dumps(row, sort_keys=True))
    return 0


def _cmd_run_single(args):
    rec = run_task(
        args.case,
        args.arm,
        args.rung,
        repeat=args.repeat,
        machine=args.machine,
        timing_valid=not args.contended,
        import_s=args.import_s,
    )
    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_file).write_text(dumps(rec) + "\n")
    return 0 if "error" not in rec else 1


def _cmd_run(args):
    case = get_rf_case(args.case)
    if case.status == "staged":
        raise ValueError("staged")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    for rep in range(int(args.repeats)):
        fname = f"{args.case}__{args.arm}__r{args.rung}__rep{rep}.json"
        fpath = out_dir / fname
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            script,
            "_single",
            "--case",
            str(args.case),
            "--arm",
            str(args.arm),
            "--rung",
            str(args.rung),
            "--repeat",
            str(rep),
            "--out-file",
            str(fpath),
        ]
        if args.machine:
            cmd.extend(["--machine", str(args.machine)])
        if args.contended:
            cmd.append("--contended")
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run(cmd, env=env, check=False)
        wall = time.perf_counter() - t0
        if fpath.is_file():
            rec = json.loads(fpath.read_text())
            cost_total = rec.get("cost", {}).get("total_s", 0.0)
            rec["import_s"] = float(max(0.0, wall - float(cost_total)))
            rec["wall_s"] = float(wall)
            fpath.write_text(dumps(rec) + "\n")
        if proc.returncode != 0 and not fpath.is_file():
            return proc.returncode
    return 0


def _quick_worker(task):
    case_name, arm_name, rung = task
    return run_task(
        case_name,
        arm_name,
        rung,
        repeat=0,
        timing_valid=False,
    )


def _cmd_quick(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for c_name in _active_and_control_cases():
        tasks.append((c_name, "wakis-cart-conformal", 0))
        tasks.append((c_name, "wakis-cart-conformal", 1))
        tasks.append((c_name, "wakis-cart-staircase", 0))

    n_jobs = min(max(1, int(args.jobs)), 2)
    if n_jobs == 1:
        records = [_quick_worker(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_jobs, mp_context=ctx, max_tasks_per_child=1
        ) as pool:
            records = list(pool.map(_quick_worker, tasks))

    table = []
    for rec in records:
        fname = f"{rec['case']}__{rec['arm']}__r{rec['rung']}__rep0.json"
        (out_dir / fname).write_text(dumps(rec) + "\n")
        metrics = rec.get("metrics", {})
        cost = rec.get("cost", {})
        table.append(
            {
                "case": rec["case"],
                "arm": rec["arm"],
                "rung": rec["rung"],
                "resolution": rec["resolution"],
                "error": metrics.get("error"),
                "error_unit": metrics.get("error_unit"),
                "gate": metrics.get("gate"),
                "gate_pass": metrics.get("gate_pass"),
                "total_s": cost.get("total_s"),
                "cells": cost.get("cells"),
            }
        )

    # Self-check: score conformal arm's rung-1 times against themselves -> 1000
    r1_times = {}
    for c_name in SCORED:
        c_recs = [
            r
            for r in records
            if r["case"] == c_name
            and r["arm"] == "wakis-cart-conformal"
            and r["rung"] == 1
        ]
        rt = rung_times(c_recs)
        if 1 in rt:
            r1_times[c_name] = rt[1]["time_s"]
    sc = suite_score(r1_times, r1_times, cases=SCORED)
    if sc["score"] is None or abs(sc["score"] - 1000.0) / 1000.0 > 1e-9:
        raise RuntimeError(f"Quick self_check failed: {sc}")

    suite_payload = {
        "schema": "rfbench-suite/1",
        "suite_version": SUITE_VERSION,
        "quick": True,
        "predictions": dict(PREDICTIONS),
        "records": records,
        "table": table,
        "self_check": sc,
    }
    out_file = out_dir / "rf_bench_quick.json"
    out_file.write_text(dumps(suite_payload) + "\n")
    for row in table:
        print(
            f"quick: case={row['case']} arm={row['arm']} rung={row['rung']} "
            f"q={row['resolution']} error={row['error']:.6f} {row['error_unit']} "
            f"gate={row['gate']} pass={row['gate_pass']}"
        )
    print(f"Wrote {out_file} with self_check={sc['score']:.6f}")
    return 0


def _cmd_merge(args):
    records = _load_records_from_file_or_dir(args.indir)
    records.sort(
        key=lambda r: (
            str(r.get("case", "")),
            str(r.get("arm", "")),
            int(r.get("rung", 0)),
            int(r.get("repeat", 0)),
        )
    )
    payload = {
        "schema": "rfbench-suite/1",
        "suite_version": SUITE_VERSION,
        "quick": False,
        "predictions": dict(PREDICTIONS),
        "records": records,
    }
    if any(r.get("synthetic", False) for r in records):
        payload["synthetic"] = True
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps(payload) + "\n")
    return 0


def _cmd_make_reference(args):
    try:
        records = _load_records_from_file_or_dir(args.records)
        ref = make_reference(
            records,
            args.arm,
            allow_synthetic=bool(args.allow_synthetic),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"make-reference error: {exc}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps(ref) + "\n")
    return 0


def _cmd_score(args):
    ref_path = Path(args.reference)
    if not ref_path.is_file():
        print(f"Reference file not found: {ref_path}", file=sys.stderr)
        return 1
    try:
        reference = json.loads(ref_path.read_text())
        records = _load_records_from_file_or_dir(args.records)
        res = score_records(
            records,
            reference,
            args.arm,
            mode=args.mode,
            allow_synthetic=bool(args.allow_synthetic),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"score error: {exc}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps(res) + "\n")
    return 0


_ARM_ABBREV = {
    "wakis-cart-conformal": "wcc",
    "wakis-cart-staircase": "wcs",
}


def _job_name(prefix, case_name, arm_name, rung):
    """Build a valid Batch job name (<= 63 chars, [a-z0-9-])."""
    p_clean = re.sub(r"[^a-z0-9-]+", "-", prefix.lower()).strip("-")
    c_clean = re.sub(r"[^a-z0-9-]+", "-", case_name.lower()).strip("-")
    a_short = _ARM_ABBREV.get(
        arm_name, re.sub(r"[^a-z0-9-]+", "-", arm_name.lower()).strip("-")[:12]
    )
    full = f"{p_clean}-{c_clean}-{re.sub(r'[^a-z0-9-]+', '-', arm_name.lower()).strip('-')}-r{rung}"
    if len(full) <= 63:
        return full
    short = f"{p_clean}-{c_clean}-{a_short}-r{rung}"
    return short[:63].rstrip("-")


def _cmd_batch_plan(args):
    arms = args.arms or list(RF_ARMS.keys())
    for c_name in args.cases if args.cases else _active_and_control_cases():
        case = get_rf_case(c_name)
        if case.status == "staged":
            raise ValueError("staged")
        for a_name in arms:
            for r_idx in range(len(case.ladder)):
                jname = _job_name(args.prefix, c_name, a_name, r_idx)
                line = (
                    f"bin/batch-run {jname} {args.worktree} rfb_out "
                    f"--machine {args.machine} --hours 1 -- "
                    f'bash -c "RFBENCH_MACHINE={args.machine} '
                    f"RFBENCH_PROVISIONING=standard "
                    f"python studies/rf-bench/run_rf_bench.py run "
                    f"--case {c_name} --arm {a_name} --rung {r_idx} "
                    f'--repeats {args.repeats} --out rfb_out"'
                )
                print(line)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Cross-solver RF benchmark suite runner and scoring CLI."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_list = sub.add_parser("list", help="List tasks with preflight estimates.")
    p_list.add_argument("--arms", nargs="*", default=None)
    p_list.add_argument("--machine", default="n2-standard-4")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run repeats of one (case, arm, rung) task.")
    p_run.add_argument("--case", required=True)
    p_run.add_argument("--arm", required=True)
    p_run.add_argument("--rung", type=int, required=True)
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--machine", default=None)
    p_run.add_argument("--contended", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_single = sub.add_parser("_single", help=argparse.SUPPRESS)
    p_single.add_argument("--case", required=True)
    p_single.add_argument("--arm", required=True)
    p_single.add_argument("--rung", type=int, required=True)
    p_single.add_argument("--repeat", type=int, default=0)
    p_single.add_argument("--out-file", required=True)
    p_single.add_argument("--machine", default=None)
    p_single.add_argument("--contended", action="store_true")
    p_single.add_argument("--import-s", type=float, default=0.0)
    p_single.set_defaults(func=_cmd_run_single)

    p_quick = sub.add_parser("quick", help="Run coarse rungs in a process pool.")
    p_quick.add_argument("--out", required=True)
    p_quick.add_argument("--jobs", type=int, default=4)
    p_quick.set_defaults(func=_cmd_quick)

    p_merge = sub.add_parser("merge", help="Merge per-task JSON records.")
    p_merge.add_argument("--indir", required=True)
    p_merge.add_argument("--out", required=True)
    p_merge.set_defaults(func=_cmd_merge)

    p_ref = sub.add_parser(
        "make-reference", help="Create a reference file from ladder records."
    )
    p_ref.add_argument("--records", required=True)
    p_ref.add_argument("--arm", required=True)
    p_ref.add_argument("--out", required=True)
    p_ref.add_argument("--allow-synthetic", action="store_true")
    p_ref.set_defaults(func=_cmd_make_reference)

    p_score = sub.add_parser("score", help="Score an arm against a reference.")
    p_score.add_argument("--records", required=True)
    p_score.add_argument("--reference", required=True)
    p_score.add_argument("--mode", choices=["ladder", "pinned"], default="ladder")
    p_score.add_argument("--arm", required=True)
    p_score.add_argument("--out", required=True)
    p_score.add_argument("--allow-synthetic", action="store_true")
    p_score.set_defaults(func=_cmd_score)

    p_plan = sub.add_parser(
        "batch-plan", help="Print Cloud Batch commands for the coordinator."
    )
    p_plan.add_argument("--arms", nargs="+", required=True)
    p_plan.add_argument("--repeats", type=int, default=3)
    p_plan.add_argument("--worktree", required=True)
    p_plan.add_argument("--prefix", required=True)
    p_plan.add_argument("--machine", default="n2-standard-4")
    p_plan.add_argument("--cases", nargs="*", default=None)
    p_plan.set_defaults(func=_cmd_batch_plan)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
