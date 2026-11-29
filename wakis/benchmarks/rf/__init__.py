# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Cross-solver RF benchmark suite (`wakis.benchmarks.rf`).

Exposes the case registry (`RF_CASES`, `get_rf_case`, `list_rf_cases`),
metrics (`rcs_error_db`, `s_error_abs`, `rcs_from_farfield`, `deembed_s`),
scoring (`suite_score`, `time_to_accuracy`, `make_reference`, `score_records`,
`compare_scores`, `dumps`), external solver adapter (`ExternalArm`), and task
runner (`RF_ARMS`, `machine_info`, `preflight_task`, `run_task`).
"""

from .cases import (
    PREDICTIONS,
    RF_CASES,
    SCORED,
    SUITE_VERSION,
    RFCase,
    get_rf_case,
    list_rf_cases,
)
from .external import ExternalArm
from .metrics import deembed_s, rcs_error_db, rcs_from_farfield, s_error_abs
from .score import (
    certified_rung,
    compare_scores,
    dumps,
    make_reference,
    pinned_times,
    rung_times,
    score_records,
    suite_score,
    time_to_accuracy,
    total_time_s,
)

__all__ = [
    "PREDICTIONS",
    "RF_CASES",
    "SCORED",
    "SUITE_VERSION",
    "ExternalArm",
    "RFCase",
    "certified_rung",
    "compare_scores",
    "deembed_s",
    "dumps",
    "get_rf_case",
    "list_rf_cases",
    "make_reference",
    "pinned_times",
    "rcs_error_db",
    "rcs_from_farfield",
    "rung_times",
    "s_error_abs",
    "score_records",
    "suite_score",
    "time_to_accuracy",
    "total_time_s",
]
