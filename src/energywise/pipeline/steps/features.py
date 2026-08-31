"""Degree-day and calendar features, shared with the forecasting model.

Deliberately reuses `models.analyze.add_features` rather than restating the
feature recipe: an M&V baseline that disagrees with the production forecaster
about what "cooling degree hour" means is worse than no M&V at all.
"""

from __future__ import annotations

from typing import Any

from energywise.models.analyze import FEATURES, add_features


def run(context: dict[str, Any]) -> dict[str, Any]:
    context = dict(context)
    baseline = add_features(context["baseline"])
    reporting = add_features(context["reporting"])
    context["baseline"] = baseline
    context["reporting"] = reporting
    context["features"] = {
        "columns": list(FEATURES),
        "baseline_rows": len(baseline),
        "reporting_rows": len(reporting),
        "baseline_temp_c": [
            round(float(baseline["temp_c"].min()), 2),
            round(float(baseline["temp_c"].max()), 2),
        ]
        if len(baseline)
        else None,
        "reporting_temp_c": [
            round(float(reporting["temp_c"].min()), 2),
            round(float(reporting["temp_c"].max()), 2),
        ]
        if len(reporting)
        else None,
    }
    return context
