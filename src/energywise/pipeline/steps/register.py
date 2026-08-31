"""Register the measured result against what was originally claimed.

`models.analyze` recommends actions with an estimated annual dollar saving
derived from an assumption ("25% of night baseload is avoidable"). This stage
closes that loop: it annualises what was actually measured, compares it with
the claim, and -- for claims too small to resolve yet -- inverts the fitted
error-growth law to say how long the meter has to keep running before the
claim could be confirmed at all.

Savings accumulate linearly in the window length `m`; the uncertainty
envelope grows as `A * m**b` with `b` measured per building. Solving
`r*m = A*m**b` gives `m = (A/r)**(1/(1-b))`. If `b >= 1` the two grow at the
same rate or worse and the answer is honest but unwelcome: metering longer
will never settle this claim, and the retrofit needs sub-metering instead.

Read `days_required_to_verify_claim` as a verdict, not a schedule. The
exponent 1/(1-b) is around 5 at the b ~ 0.8 typical of this portfolio, so the
figure is violently sensitive to the claim size: on building 11 at 60
reporting days, a 24,683 kWh/yr claim resolves in 2.8 days while a 4,000
kWh/yr one comes back at over 38,000. The second number is not a plan, it is
the pipeline saying "never, whole-building".
"""

from __future__ import annotations

from typing import Any

HOURS_PER_YEAR = 8760


def run(context: dict[str, Any]) -> dict[str, Any]:
    evaluation = context["evaluate"]
    price = context["price_per_kwh"]

    m = evaluation["reporting_hours"]
    measured_annual_kwh = evaluation["avoided_kwh"] * HOURS_PER_YEAR / max(m, 1)

    record: dict[str, Any] = {
        "building_id": context["building_id"],
        "verdict": evaluation["verdict"],
        "measured_annual_kwh": round(measured_annual_kwh, 1),
        "measured_annual_usd": round(measured_annual_kwh * price, 2),
        "claimed_annual_kwh": context.get("claimed_annual_kwh"),
        "claimed_annual_usd": context.get("claimed_annual_usd"),
        "realisation_ratio": None,
        "days_required_to_verify_claim": None,
        "claim_resolvable_now": None,
    }

    claimed_annual_kwh = context.get("claimed_annual_kwh")
    if claimed_annual_kwh and claimed_annual_kwh > 0:
        rate = claimed_annual_kwh / HOURS_PER_YEAR
        exponent = evaluation["error_growth_exponent"]
        scale = evaluation["uncertainty_kwh"] / max(m, 1) ** exponent
        if exponent >= 1.0:
            record["days_required_to_verify_claim"] = None
            record["claim_resolvable_now"] = False
            record["note"] = (
                "baseline error grows at least as fast as the claimed saving; "
                "a longer reporting period cannot settle this claim"
            )
        else:
            hours_required = (scale / rate) ** (1.0 / (1.0 - exponent))
            record["days_required_to_verify_claim"] = round(hours_required / 24.0, 1)
            record["claim_resolvable_now"] = bool(m >= hours_required)
        if evaluation["verdict"] == "verified_savings":
            record["realisation_ratio"] = round(measured_annual_kwh / claimed_annual_kwh, 3)

    context = dict(context)
    context["register"] = record
    return context
