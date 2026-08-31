"""Refuse to measure savings the data cannot support.

Three ways an Option C savings number is worthless before a model is even fit:
the baseline is too short to have seen a full range of operating conditions,
the reporting period is too short to average out hourly noise, or the
reporting period's weather sits outside the envelope the baseline was fitted
over -- in which case the counterfactual is an extrapolation and the "savings"
are whatever the model does off the end of its training data.

The third is the one that bites in practice: it is invisible in the fit
statistics, because the model scores perfectly well on weather it has seen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _extrapolation_fraction(baseline: pd.DataFrame, reporting: pd.DataFrame) -> float:
    """Share of reporting hours demanding degree-days beyond the baseline's range."""
    if reporting.empty or baseline.empty:
        return 1.0
    outside = np.zeros(len(reporting), dtype=bool)
    for column in ("heating_dd", "cooling_dd"):
        outside |= reporting[column].to_numpy() > float(baseline[column].max())
    return float(outside.mean())


def run(context: dict[str, Any]) -> dict[str, Any]:
    params = context["params"]
    baseline: pd.DataFrame = context["baseline"]
    reporting: pd.DataFrame = context["reporting"]

    baseline_days = len(baseline) / 24.0
    reporting_days = len(reporting) / 24.0
    extrapolation = _extrapolation_fraction(baseline, reporting)

    checks = [
        {
            "check": "baseline_length",
            "passed": baseline_days >= params["min_baseline_days"],
            "observed": round(baseline_days, 1),
            "limit": params["min_baseline_days"],
            "detail": "baseline period must be at least this many days of metered history",
        },
        {
            "check": "reporting_length",
            "passed": reporting_days >= params["min_reporting_days"],
            "observed": round(reporting_days, 1),
            "limit": params["min_reporting_days"],
            "detail": "reporting period must be at least this many days after the changepoint",
        },
        {
            "check": "weather_extrapolation",
            "passed": extrapolation <= params["max_extrapolation_frac"],
            "observed": round(extrapolation, 4),
            "limit": params["max_extrapolation_frac"],
            "detail": (
                "share of reporting hours whose heating/cooling degree-hours exceed "
                "anything in the baseline; the counterfactual would be extrapolated"
            ),
        },
    ]

    context = dict(context)
    failed = [c for c in checks if not c["passed"]]
    context["validate"] = {"checks": checks, "passed": not failed}
    if failed:
        context["halt"] = "; ".join(
            f"{c['check']}: {c['observed']} vs limit {c['limit']}" for c in failed
        )
        context["halt_stage"] = "validate"
    return context
