"""Split one building's meter history at the retrofit changepoint.

IPMVP Option C compares metered consumption after a change against a model of
what the building *would* have used. Everything downstream depends on that
split being honest, so this stage also reports how much of the nominal hourly
grid is actually present on each side of the changepoint -- gaps in the
baseline are the usual reason a savings claim later falls apart.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def _coverage(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    span = int(frame["hour"].max() - frame["hour"].min()) + 1
    return float(len(frame)) / float(max(span, 1))


def run(context: dict[str, Any]) -> dict[str, Any]:
    frame: pd.DataFrame = context["frame"]
    if frame.empty:
        raise ValueError("no meter history supplied for this building")

    changepoint = int(context["changepoint_hour"])
    frame = frame.sort_values("hour")
    baseline = frame[frame["hour"] < changepoint]
    reporting = frame[frame["hour"] >= changepoint]

    context = dict(context)
    context["baseline"] = baseline
    context["reporting"] = reporting
    context["ingest"] = {
        "changepoint_hour": changepoint,
        "baseline_hours": len(baseline),
        "reporting_hours": len(reporting),
        "baseline_coverage": round(_coverage(baseline), 4),
        "reporting_coverage": round(_coverage(reporting), 4),
        "reporting_metered_kwh": round(float(reporting["load_kwh"].sum()), 1),
    }
    return context
