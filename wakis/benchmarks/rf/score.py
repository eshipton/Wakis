# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Time-to-accuracy, geometric-mean suite score, reference builder and statistical
comparison for the RF benchmark suite (`wakis.benchmarks.rf.score`).

Implements Decisions D3-D6:

* Time counted per run is ``setup_s + solve_s + post_s``.
* Per-rung time is the geometric mean over ``R`` fresh-process repeats, with
  standard error of ``ln t`` equal to ``std(ln t, ddof=1) / sqrt(R)``.
* ``time_to_accuracy`` uses log-log interpolation after the last rung above the
  target (`wakis.benchmarks.metrics.interp_to_target`), never extrapolation.
* ``suite_score`` is ``1000 * exp(mean_c ln(T_ref,c / T_c))`` over the scored
  cases (`SCORED`) when all scored cases reach the gate; otherwise
  ``score = None``, ``complete = False``, and the geometric mean over the valid
  cases is reported separately as ``partial_score``.

References
----------
P. J. Fleming, J. J. Wallace, How not to lie with statistics: the correct way
to summarize benchmark results, Commun. ACM 29(3), 218-221 (1986),
10.1145/5666.5673.
"""

import json
import math

import numpy as np

from .cases import SCORED, SUITE_VERSION, get_rf_case

__all__ = [
    "certified_rung",
    "compare_scores",
    "dumps",
    "interp_to_target",
    "make_reference",
    "pinned_times",
    "rung_times",
    "score_records",
    "suite_score",
    "time_to_accuracy",
    "total_time_s",
]


def total_time_s(record):
    """
    Total counted solver time ``setup_s + solve_s + post_s`` [s] of a record.

    Parameters
    ----------
    record : dict
        Benchmark record containing ``cost['setup_s']``, ``cost['solve_s']``,
        and ``cost['post_s']``.

    Returns
    -------
    float
        Total time [s].
    """
    cost = record["cost"]
    total = float(cost["setup_s"]) + float(cost["solve_s"]) + float(cost["post_s"])
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Invalid non-positive or non-finite total_time_s: {total!r}")
    return total


def rung_times(records):
    """
    Aggregate repeat runs per rung for a single ``(case, arm)`` pair.

    Parameters
    ----------
    records : sequence of dict
        Benchmark records sharing one ``case`` and ``arm``.

    Returns
    -------
    dict
        Mapping ``rung_index -> dict(rung, resolution, time_s, ln_time_se,
        error, gate_pass, n_repeats)`` ordered by increasing resolution.

    Raises
    ------
    ValueError
        If repeat errors on the same rung disagree by more than ``1e-6``
        relative (``'nondeterministic'``).
    """
    grouped = {}
    for rec in records:
        if "metrics" not in rec:
            continue
        rung = int(rec.get("rung", rec["resolution"]))
        grouped.setdefault(rung, []).append(rec)

    items = sorted(
        grouped.items(),
        key=lambda kv: (float(kv[1][0]["resolution"]), kv[0]),
    )
    out = {}
    for rung, recs in items:
        errs = [float(r["metrics"]["error"]) for r in recs]
        e0 = errs[0]
        if len(errs) > 1:
            if all(np.isfinite(e) for e in errs):
                scale = max(abs(e0), 1e-15)
                if max(abs(e - e0) for e in errs) / scale > 1e-6:
                    raise ValueError("nondeterministic")
            elif not all(not np.isfinite(e) for e in errs):
                raise ValueError("nondeterministic")

        ts = [total_time_s(r) for r in recs]
        lnts = [math.log(t) for t in ts]
        n_rep = len(lnts)
        mean_lnt = math.fsum(lnts) / n_rep
        time_s = float(math.exp(mean_lnt))
        if n_rep >= 2:
            var = math.fsum((x - mean_lnt) ** 2 for x in lnts) / (n_rep - 1)
            ln_time_se = float(math.sqrt(var / n_rep))
        else:
            ln_time_se = None

        gate_pass = bool(all(r["metrics"]["gate_pass"] for r in recs))
        out[rung] = {
            "rung": int(rung),
            "resolution": recs[0]["resolution"],
            "time_s": time_s,
            "ln_time_se": ln_time_se,
            "error": float(e0),
            "gate_pass": gate_pass,
            "n_repeats": int(n_rep),
        }
    return out


def certified_rung(records, gate):
    """
    Return the coarsest rung at which and above which ``error <= gate``.

    Parameters
    ----------
    records : sequence of dict
        Records for one ``(case, arm)`` across its resolution ladder.
    gate : float
        Accuracy gate threshold.

    Returns
    -------
    int or None
        Certified rung key (coarsest rung where it and all finer rungs pass),
        or ``None`` if the finest rung does not pass.
    """
    rt = rung_times(records)
    if not rt:
        return None
    rungs = list(rt.values())
    passes = [bool(np.isfinite(r["error"]) and r["error"] <= gate) for r in rungs]
    if not passes[-1]:
        return None
    idx = len(rungs) - 1
    while idx > 0 and passes[idx - 1]:
        idx -= 1
    return int(rungs[idx]["rung"])


def interp_to_target(cost, err, target):
    """
    Log-log interpolation between the bracketing rungs after the last point
    above ``target`` in ladder resolution order.

    Parameters
    ----------
    cost, err : array_like
        Rung times [s] and errors ordered by increasing resolution.
    target : float
        Accuracy gate threshold.

    Returns
    -------
    float
        Interpolated time [s]; ``-cost[0]`` if every rung passes; ``np.nan`` if
        the finest rung does not pass.

    Raises
    ------
    ValueError
        If the required bracketing rung times are not finite and positive.
    """
    cost = np.asarray(cost, dtype=float)
    err = np.asarray(err, dtype=float)
    above = np.flatnonzero(~(np.isfinite(err) & (err <= float(target))))
    if above.size == 0:
        c0 = float(cost[0])
        if not np.isfinite(c0) or c0 <= 0.0:
            raise ValueError("Bracketing rung times must be positive.")
        return -c0
    j = int(above[-1])
    if j == len(cost) - 1:
        return np.nan
    c0, c1 = float(cost[j]), float(cost[j + 1])
    if not (np.isfinite(c0) and np.isfinite(c1) and c0 > 0.0 and c1 > 0.0):
        raise ValueError("Bracketing rung times must be positive.")
    lc0, lc1 = math.log(c0), math.log(c1)
    le0, le1 = math.log(float(err[j])), math.log(max(float(err[j + 1]), 1e-300))
    t = (math.log(float(target)) - le0) / (le1 - le0)
    return float(math.exp(lc0 + t * (lc1 - lc0)))


def time_to_accuracy(records, target):
    """
    Compute time-to-accuracy [s] on a resolution ladder for one ``(case, arm)``.

    Rungs are ordered by resolution. If the ladder never passes ``target``,
    returns ``not_reached`` immediately without checking rung-time ordering.
    When the gate is passed, log-log interpolation is performed only between
    the two bracketing rungs after the last rung above ``target`` via
    ``interp_to_target``.

    Parameters
    ----------
    records : sequence of dict
        Records of one ``(case, arm)`` ladder.
    target : float
        Accuracy threshold.

    Returns
    -------
    dict
        ``{'tta_s': float or None, 'kind': 'interpolated' | 'upper_bound' |
        'not_reached', 'ln_tta_se': float or None}``.

    Raises
    ------
    ValueError
        If the two bracketing rung times are not positive.
    """
    rt = rung_times(records)
    if not rt:
        return {"tta_s": None, "kind": "not_reached", "ln_tta_se": None}
    rungs = sorted(rt.values(), key=lambda r: float(r["resolution"]))
    times = np.array([r["time_s"] for r in rungs], dtype=float)
    errors = np.array([r["error"] for r in rungs], dtype=float)
    ses = [r["ln_time_se"] for r in rungs]

    if not np.any(np.isfinite(errors) & (errors <= float(target))):
        return {"tta_s": None, "kind": "not_reached", "ln_tta_se": None}

    val = interp_to_target(times, errors, float(target))
    if not np.isfinite(val):
        return {"tta_s": None, "kind": "not_reached", "ln_tta_se": None}
    if val < 0.0:
        return {
            "tta_s": float(-val),
            "kind": "upper_bound",
            "ln_tta_se": ses[0],
        }

    above = np.flatnonzero(~(np.isfinite(errors) & (errors <= float(target))))
    j = int(above[-1])
    le0 = math.log(float(errors[j]))
    le1 = math.log(max(float(errors[j + 1]), 1e-300))
    t_weight = (math.log(float(target)) - le0) / (le1 - le0)
    if ses[j] is not None and ses[j + 1] is not None:
        ln_se = float(
            math.hypot((1.0 - t_weight) * float(ses[j]), t_weight * float(ses[j + 1]))
        )
    else:
        ln_se = None
    return {
        "tta_s": float(val),
        "kind": "interpolated",
        "ln_tta_se": ln_se,
    }


def _mean_log_ratio(ratios):
    """Mean of natural logarithms of positive ratios using math.fsum."""
    logs = [math.log(float(r)) for r in ratios]
    return math.fsum(logs) / len(logs)


def suite_score(
    times_s,
    reference_times_s,
    cases=SCORED,
    ln_time_ses=None,
    invalid_reasons=None,
):
    """
    Compute the geometric-mean benchmark score over ``cases``.

    Parameters
    ----------
    times_s : dict
        Mapping ``case -> time_s`` [s] for the evaluated arm.
    reference_times_s : dict
        Mapping ``case -> reference_time_s`` [s].
    cases : sequence of str, optional
        Scored case names. Default is ``SCORED``.
    ln_time_ses : dict, optional
        Mapping ``case -> standard error of ln(time_s)``.
    invalid_reasons : dict, optional
        Pre-populated mapping ``case -> reason`` for invalid cases.

    Returns
    -------
    dict
        ``score`` (float or ``None``), ``complete`` (bool),
        ``partial_score`` (float or ``None``), ``ratios`` (dict),
        ``invalid`` (dict), ``n_cases`` (int), and ``ln_score_se``
        (float or ``None``).
    """
    cases_sorted = sorted(cases)
    ratios = {}
    invalid = dict(invalid_reasons or {})

    for c in cases_sorted:
        if c in invalid:
            continue
        if c not in reference_times_s or reference_times_s[c] is None:
            invalid[c] = "missing reference time"
            continue
        t_ref = float(reference_times_s[c])
        if not np.isfinite(t_ref) or t_ref <= 0.0:
            invalid[c] = "invalid reference time"
            continue
        t_val = times_s.get(c)
        if t_val is None or not np.isfinite(t_val) or float(t_val) <= 0.0:
            invalid[c] = "not_reached"
            continue
        ratios[c] = float(t_ref / float(t_val))

    complete = (
        len(invalid) == 0 and len(ratios) == len(cases_sorted) and len(cases_sorted) > 0
    )
    ordered_ratios = [ratios[c] for c in cases_sorted if c in ratios]

    if complete:
        score = float(1000.0 * math.exp(_mean_log_ratio(ordered_ratios)))
        partial_score = None
    else:
        score = None
        partial_score = (
            float(1000.0 * math.exp(_mean_log_ratio(ordered_ratios)))
            if ordered_ratios
            else None
        )

    ln_score_se = None
    if complete and ln_time_ses is not None:
        ses = [ln_time_ses.get(c) for c in cases_sorted]
        if all(s is not None and np.isfinite(s) for s in ses):
            ln_score_se = float(
                math.sqrt(math.fsum(float(s) ** 2 for s in ses)) / len(cases_sorted)
            )

    return {
        "score": score,
        "complete": complete,
        "partial_score": partial_score,
        "ratios": ratios,
        "invalid": invalid,
        "n_cases": len(cases_sorted),
        "ln_score_se": ln_score_se,
    }


def compare_scores(a, b):
    """
    Compare two suite score dictionaries using the 2-standard-error rule (D5).

    Parameters
    ----------
    a, b : dict
        Score dictionaries with ``score``, ``ln_score_se``, ``suite_version``,
        ``reference``, and ``n_repeats`` (default 3 if omitted).

    Returns
    -------
    dict
        ``{'verdict': 'a' | 'b' | 'UNRESOLVED', 'z': float or None}``.

    Raises
    ------
    ValueError
        If ``a`` and ``b`` do not share ``suite_version`` and ``reference``.
    """
    if a.get("suite_version", SUITE_VERSION) != b.get("suite_version", SUITE_VERSION):
        raise ValueError("Cannot compare scores from different suite_version values.")
    if a.get("reference") != b.get("reference"):
        raise ValueError("Cannot compare scores with different references.")

    sa, sb = a.get("score"), b.get("score")
    if sa is None or sb is None:
        return {"verdict": "UNRESOLVED", "z": None}

    se_a = a.get("ln_score_se")
    se_b = b.get("ln_score_se")
    rep_a = int(a.get("n_repeats", 3))
    rep_b = int(b.get("n_repeats", 3))

    if se_a is None or se_b is None:
        return {"verdict": "UNRESOLVED", "z": None}

    denom = math.hypot(float(se_a), float(se_b))
    diff = math.log(float(sa)) - math.log(float(sb))
    z = float(abs(diff) / denom) if denom > 0.0 else float("inf")

    if rep_a < 3 or rep_b < 3 or z < 2.0:
        return {"verdict": "UNRESOLVED", "z": z}
    return {"verdict": "a" if diff > 0.0 else "b", "z": z}


def _check_records_allowed(records, allow_synthetic):
    """Enforce synthetic and timing_valid rules on a collection of records."""
    for r in records:
        if r.get("synthetic", False) and not allow_synthetic:
            raise ValueError(
                "Refusing synthetic record (pass allow_synthetic=True for dry runs/tests)."
            )
        if not r.get("timing_valid", True) and not allow_synthetic:
            raise ValueError(
                "Refusing record with timing_valid=False (pass allow_synthetic=True for dry runs/tests)."
            )


def make_reference(records, arm, cases=SCORED, allow_synthetic=False):
    """
    Build a ``rfbench-reference/1`` dictionary from ladder records of ``arm``.

    Parameters
    ----------
    records : sequence of dict
        Benchmark records.
    arm : str
        Reference arm name (e.g. ``'wakis-cart-conformal'``).
    cases : sequence of str, optional
        Scored case names. Default is ``SCORED``.
    allow_synthetic : bool, optional
        Allow synthetic or ``timing_valid=False`` records (marks output with
        ``'synthetic': True``). Default is False.

    Returns
    -------
    dict
        Reference dictionary with schema ``'rfbench-reference/1'``.

    Raises
    ------
    ValueError
        If records are synthetic or ``timing_valid=False`` without
        ``allow_synthetic``, come from mixed machines, lack a certified rung,
        or have ``n_repeats < 3``.
    """
    cases_sorted = sorted(cases)
    arm_recs = [
        r for r in records if r.get("arm") == arm and r.get("case") in cases_sorted
    ]
    if not arm_recs:
        raise ValueError(f"No records found for arm {arm!r}.")

    _check_records_allowed(arm_recs, allow_synthetic=allow_synthetic)

    machines = set()
    for r in arm_recs:
        m = r.get("machine") or {}
        machines.add((m.get("machine_type", "unknown"), m.get("cpu", "unknown")))
    if len(machines) != 1:
        raise ValueError(
            f"Reference records must come from a single (machine_type, cpu), got {sorted(machines)}."
        )
    machine_type, cpu = next(iter(machines))
    if (machine_type == "unknown" or cpu == "unknown") and not allow_synthetic:
        raise ValueError("Reference records must have known machine_type and cpu.")

    cases_out = {}
    for c in cases_sorted:
        c_recs = [r for r in arm_recs if r.get("case") == c and "metrics" in r]
        if not c_recs:
            raise ValueError(f"Missing valid records for case {c!r}.")
        case_obj = get_rf_case(c)
        c_rung = certified_rung(c_recs, case_obj.gate)
        if c_rung is None:
            raise ValueError(f"Case {c!r} did not reach gate for arm {arm!r}.")
        rt = rung_times(c_recs)[c_rung]
        if rt["n_repeats"] < 3:
            raise ValueError(
                f"Case {c!r} certified rung {c_rung} has n_repeats={rt['n_repeats']} < 3."
            )
        cases_out[c] = {
            "certified_rung": int(c_rung),
            "resolution": rt["resolution"],
            "time_s": float(rt["time_s"]),
            "ln_time_se": float(rt["ln_time_se"]),
            "error": float(rt["error"]),
            "n_repeats": int(rt["n_repeats"]),
        }

    out = {
        "schema": "rfbench-reference/1",
        "suite_version": SUITE_VERSION,
        "arm": str(arm),
        "machine": {"machine_type": str(machine_type), "cpu": str(cpu)},
        "cases": cases_out,
    }
    if any(
        r.get("synthetic", False) or not r.get("timing_valid", True) for r in arm_recs
    ):
        out["synthetic"] = True
    return out


def pinned_times(records, reference, arm=None, allow_synthetic=False):
    """
    Extract certified-rung times in ``pinned`` mode against a reference file.

    Parameters
    ----------
    records : sequence of dict
        Benchmark records at the certified rungs.
    reference : dict
        Reference dict (schema ``'rfbench-reference/1'``).
    arm : str, optional
        Arm name; defaults to ``reference['arm']``.
    allow_synthetic : bool, optional
        Allow synthetic records. Default is False.

    Returns
    -------
    dict
        ``{'times_s': dict, 'ln_time_ses': dict, 'invalid': dict, 'n_repeats': int}``.
    """
    if reference.get("suite_version") != SUITE_VERSION:
        raise ValueError("Reference suite_version does not match SUITE_VERSION.")
    if reference.get("synthetic", False) and not allow_synthetic:
        raise ValueError("Refusing synthetic reference without allow_synthetic=True.")

    target_arm = arm or reference["arm"]
    arm_recs = [r for r in records if r.get("arm") == target_arm]
    _check_records_allowed(arm_recs, allow_synthetic=allow_synthetic)

    times_s = {}
    ln_time_ses = {}
    invalid = {}
    rep_counts = []

    for c, ref_c in sorted(reference["cases"].items()):
        c_rung = int(ref_c["certified_rung"])
        c_recs = [
            r
            for r in arm_recs
            if r.get("case") == c and int(r.get("rung", -1)) == c_rung
        ]
        if not c_recs:
            c_recs = [
                r
                for r in arm_recs
                if r.get("case") == c and r.get("resolution") == ref_c.get("resolution")
            ]
        if not c_recs:
            invalid[c] = "missing certified rung"
            continue
        if any("metrics" not in r for r in c_recs):
            invalid[c] = "run error"
            continue
        if not all(r["metrics"].get("gate_pass", False) for r in c_recs):
            invalid[c] = "gate failed"
            continue

        rt_all = rung_times(c_recs)
        rt = next(iter(rt_all.values()))
        ref_err = float(ref_c["error"])
        scale = max(abs(ref_err), 1e-15)
        if abs(rt["error"] - ref_err) / scale > 1e-6:
            invalid[c] = "result drift"
            continue

        times_s[c] = float(rt["time_s"])
        ln_time_ses[c] = rt["ln_time_se"]
        rep_counts.append(int(rt["n_repeats"]))

    return {
        "times_s": times_s,
        "ln_time_ses": ln_time_ses,
        "invalid": invalid,
        "n_repeats": min(rep_counts) if rep_counts else 0,
    }


def score_records(
    records,
    reference,
    arm,
    mode="ladder",
    cases=SCORED,
    allow_synthetic=False,
):
    """
    Score ``records`` for ``arm`` against ``reference`` in ``ladder`` or ``pinned`` mode.

    Parameters
    ----------
    records : sequence of dict
        Benchmark records.
    reference : dict
        Reference dict (schema ``'rfbench-reference/1'``).
    arm : str
        Name of the arm to score.
    mode : {'ladder', 'pinned'}, optional
        Time-to-accuracy evaluation mode. Default is ``'ladder'``.
    cases : sequence of str, optional
        Scored case names. Default is ``SCORED``.
    allow_synthetic : bool, optional
        Allow synthetic or ``timing_valid=False`` records/reference. Default is False.

    Returns
    -------
    dict
        Score dictionary with schema ``'rfbench-score/1'``.
    """
    if reference is None or not isinstance(reference, dict):
        raise ValueError("A valid reference dictionary is required.")
    if reference.get("schema") != "rfbench-reference/1":
        raise ValueError(f"Unexpected reference schema: {reference.get('schema')!r}.")
    if reference.get("suite_version") != SUITE_VERSION:
        raise ValueError(
            f"Reference suite_version {reference.get('suite_version')!r} != {SUITE_VERSION!r}."
        )
    if reference.get("synthetic", False) and not allow_synthetic:
        raise ValueError("Refusing synthetic reference without allow_synthetic=True.")

    cases_sorted = sorted(cases)
    arm_recs = [
        r for r in records if r.get("arm") == arm and r.get("case") in cases_sorted
    ]
    if not arm_recs:
        raise ValueError(f"No records found for arm {arm!r}.")
    _check_records_allowed(arm_recs, allow_synthetic=allow_synthetic)

    ref_times = {c: float(reference["cases"][c]["time_s"]) for c in cases_sorted}

    if mode == "pinned":
        pt = pinned_times(arm_recs, reference, arm=arm, allow_synthetic=allow_synthetic)
        times_s = pt["times_s"]
        ln_time_ses = pt["ln_time_ses"]
        invalid = pt["invalid"]
        n_repeats = pt["n_repeats"]
        tta_details = {}
    elif mode == "ladder":
        times_s = {}
        ln_time_ses = {}
        invalid = {}
        rep_counts = []
        tta_details = {}
        for c in cases_sorted:
            c_all = [r for r in arm_recs if r.get("case") == c]
            if not c_all:
                invalid[c] = "missing"
                continue
            if any("error" in r or "metrics" not in r for r in c_all):
                invalid[c] = "run error"
                continue
            c_obj = get_rf_case(c)
            rt = rung_times(c_all)
            if rt:
                rep_counts.append(min(v["n_repeats"] for v in rt.values()))
            if not rt or not any(
                np.isfinite(v["error"]) and v["error"] <= c_obj.gate
                for v in rt.values()
            ):
                tta_details[c] = {
                    "tta_s": None,
                    "kind": "not_reached",
                    "ln_tta_se": None,
                }
                invalid[c] = "gate never passed"
                continue
            tta = time_to_accuracy(c_all, c_obj.gate)
            tta_details[c] = tta
            if tta["tta_s"] is None:
                invalid[c] = "gate never passed"
            else:
                times_s[c] = float(tta["tta_s"])
                ln_time_ses[c] = tta["ln_tta_se"]
        n_repeats = min(rep_counts) if rep_counts else 0
    else:
        raise ValueError(f"mode must be 'ladder' or 'pinned', got {mode!r}.")

    res = suite_score(
        times_s,
        ref_times,
        cases=cases_sorted,
        ln_time_ses=ln_time_ses,
        invalid_reasons=invalid,
    )
    out = {
        "schema": "rfbench-score/1",
        "suite_version": SUITE_VERSION,
        "arm": str(arm),
        "mode": str(mode),
        "reference": {
            "arm": reference["arm"],
            "machine": reference["machine"],
        },
        "score": res["score"],
        "complete": res["complete"],
        "partial_score": res["partial_score"],
        "ln_score_se": res["ln_score_se"],
        "ratios": res["ratios"],
        "times_s": {k: float(times_s[k]) for k in sorted(times_s)},
        "invalid": res["invalid"],
        "n_cases": res["n_cases"],
        "n_repeats": int(n_repeats),
    }
    if tta_details:
        out["time_to_accuracy"] = tta_details
    is_synth = reference.get("synthetic", False) or any(
        r.get("synthetic", False) or not r.get("timing_valid", True) for r in arm_recs
    )
    if is_synth:
        out["synthetic"] = True
    return out


def dumps(obj):
    """
    Deterministic JSON serialisation with sorted keys and no NaN/Inf literals.

    Parameters
    ----------
    obj : Any
        JSON-serialisable object.

    Returns
    -------
    str
        Formatted JSON string.
    """
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=1)
