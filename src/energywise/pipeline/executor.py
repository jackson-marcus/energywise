"""Run the M&V stages and produce a report that can refuse to answer.

The executor is where the graph earns its keep: when a gate stage refuses,
every stage transitively downstream of it is marked `skipped` rather than run,
so the report can never contain a savings figure computed on data that an
earlier stage declared unusable.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from energywise.pipeline.dag import descendants, topological_order
from energywise.pipeline.steps import STEP_RUNNERS
from energywise.settings import get_config

NOT_VERIFIABLE = "not_verifiable"


def changepoint_for(frame: pd.DataFrame, reporting_days: int) -> int:
    """Hour that starts a reporting period of `reporting_days` at the series end."""
    return int(frame["hour"].max()) - reporting_days * 24 + 1


class SavingsVerifier:
    """Whole-building (IPMVP Option C) verification of a retrofit's savings."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or get_config()
        self.params = dict(cfg["mnv"])
        self.lgbm_params = dict(cfg["forecast"]["lgbm"])
        self.price_per_kwh = cfg["recommendations"]["electricity_price_kwh"]

    def run(
        self,
        frame: pd.DataFrame,
        building_id: int | str,
        changepoint_hour: int,
        claimed_annual_kwh: float | None = None,
        claimed_annual_usd: float | None = None,
    ) -> dict[str, Any]:
        context: dict[str, Any] = {
            "frame": frame,
            "building_id": building_id,
            "changepoint_hour": int(changepoint_hour),
            "params": self.params,
            "lgbm_params": self.lgbm_params,
            "price_per_kwh": self.price_per_kwh,
            "claimed_annual_kwh": claimed_annual_kwh,
            "claimed_annual_usd": claimed_annual_usd,
        }

        stages: list[dict[str, Any]] = []
        skipped: set[str] = set()
        refused_at: str | None = None
        reason: str | None = None

        for name in topological_order():
            if name in skipped:
                stages.append({"stage": name, "status": "skipped", "reason": reason})
                continue
            context = STEP_RUNNERS[name](context)
            payload = context.get(name, {})
            if context.get("halt") and context.get("halt_stage") == name:
                refused_at, reason = name, context["halt"]
                skipped |= descendants(name)
                stages.append(
                    {"stage": name, "status": "refused", "reason": reason, "output": payload}
                )
                continue
            stages.append({"stage": name, "status": "ok", "output": payload})

        evaluation = context.get("evaluate") if refused_at is None else None
        return {
            "building_id": building_id,
            "changepoint_hour": int(changepoint_hour),
            "verdict": evaluation["verdict"] if evaluation else NOT_VERIFIABLE,
            "refused_at": refused_at,
            "reason": reason,
            "period": context.get("ingest"),
            "baseline_model": context.get("train"),
            "savings": evaluation,
            "reconciliation": context.get("register"),
            "stages": stages,
        }
