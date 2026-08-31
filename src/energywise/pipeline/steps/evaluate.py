"""Counterfactual consumption, avoided energy, and how much of it is noise.

The savings number on its own is meaningless. What decides whether a retrofit
gets paid for is whether the avoided energy is larger than the baseline
model's own uncertainty over the same window, so both are computed here and
the verdict is the comparison, never the raw figure.

Two intervals are reported. The closed form is the familiar one -- the
standard error of a sum of `m` residuals under independence, inflated for
lag-1 autocorrelation (median 0.43 across this portfolio, worth a factor of
1.59: `scripts/mnv_power.py --only autocorr`). The calibrated one is measured
from the blocked backtest residuals in `train` and does not assume how the
error grows with window length. Where they disagree the calibrated one decides
the verdict, because it is the better calibrated of the two on a placebo test;
the closed form is kept in the payload so the disagreement stays visible.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from energywise.models.analyze import FEATURES
from energywise.pipeline.uncertainty import calibrated_uncertainty


def _ashrae_checks(train: dict, params: dict) -> list[dict]:
    return [
        {
            "check": "cv_rmse",
            "passed": abs(train["cv_rmse"]) <= params["cv_rmse_max"],
            "observed": train["cv_rmse"],
            "limit": params["cv_rmse_max"],
            "detail": "ASHRAE Guideline 14 hourly acceptance for baseline model scatter",
        },
        {
            "check": "nmbe",
            "passed": abs(train["nmbe"]) <= params["nmbe_max"],
            "observed": train["nmbe"],
            "limit": params["nmbe_max"],
            "detail": "ASHRAE Guideline 14 hourly acceptance for baseline model bias",
        },
    ]


def run(context: dict[str, Any]) -> dict[str, Any]:
    params = context["params"]
    train = context["train"]
    context = dict(context)

    checks = _ashrae_checks(train, params)
    failed = [c for c in checks if not c["passed"]]
    if failed:
        context["evaluate"] = {"checks": checks, "passed": False}
        context["halt"] = "; ".join(
            f"{c['check']}: {c['observed']} vs limit {c['limit']}" for c in failed
        )
        context["halt_stage"] = "evaluate"
        return context

    reporting: pd.DataFrame = context["reporting"]
    counterfactual = context["model"].predict(reporting[FEATURES])
    metered_kwh = float(reporting["load_kwh"].sum())
    counterfactual_kwh = float(counterfactual.sum())
    avoided_kwh = counterfactual_kwh - metered_kwh
    m = len(reporting)

    rho = train["residual_lag1_autocorr"]
    inflation = math.sqrt((1.0 + rho) / (1.0 - rho))
    closed_form = params["confidence_t"] * train["rmse_kwh"] * math.sqrt(m) * inflation
    calibrated = calibrated_uncertainty(context["residual_blocks"], m, params["confidence_t"])
    # Some programmes are contractually bound to the ASHRAE closed form even
    # though it is measurably too narrow; `uncertainty_basis` lets a run say so
    # explicitly rather than quietly getting the wrong interval.
    use_closed_form = params.get("uncertainty_basis") == "closed_form" or calibrated is None
    uncertainty_kwh = closed_form if use_closed_form else calibrated["uncertainty_kwh"]

    if avoided_kwh > uncertainty_kwh:
        verdict = "verified_savings"
    elif avoided_kwh < -uncertainty_kwh:
        verdict = "verified_increase"
    else:
        verdict = "indistinguishable_from_noise"

    context["evaluate"] = {
        "checks": checks,
        "passed": True,
        "reporting_hours": m,
        "metered_kwh": round(metered_kwh, 1),
        "counterfactual_kwh": round(counterfactual_kwh, 1),
        "avoided_kwh": round(avoided_kwh, 1),
        "fractional_savings": round(avoided_kwh / max(counterfactual_kwh, 1e-6), 4),
        "uncertainty_kwh": round(uncertainty_kwh, 1),
        "uncertainty_basis": "closed_form" if use_closed_form else "measured_growth_law",
        "uncertainty_kwh_closed_form": round(closed_form, 1),
        "autocorrelation_inflation": round(inflation, 2),
        "error_growth_exponent": 0.5 if calibrated is None else calibrated["growth_exponent"],
        # The smallest true saving this measurement window could ever confirm.
        "min_detectable_fraction": round(uncertainty_kwh / max(counterfactual_kwh, 1e-6), 4),
        "verdict": verdict,
    }
    return context
