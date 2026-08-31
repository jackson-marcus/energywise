"""Measurement & verification: the gates, the arithmetic, and the calibration.

The load-bearing property is negative: on a portfolio where nothing was
retrofitted, the pipeline must mostly decline to report savings. A pipeline
that happily certifies savings on unchanged buildings is worse than none.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from energywise.pipeline.dag import DAG_STEPS, StepSpec, descendants, topological_order
from energywise.pipeline.executor import SavingsVerifier, changepoint_for
from energywise.pipeline.steps import register
from energywise.pipeline.uncertainty import fit_growth_law
from energywise.settings import get_config

REPORTING_DAYS = 30


@pytest.fixture(scope="session")
def mnv_portfolio():
    """A portfolio spanning more than a full year.

    M&V needs the baseline to cover the annual weather cycle; on a six-month
    fixture the extrapolation gate quite correctly refuses every run, because
    the reporting period's cooling degree-hours have no precedent in it.
    """
    from make_meters import generate

    return generate(n_buildings=5, n_days=400, seed=11)


@pytest.fixture(scope="session")
def config():
    cfg = copy.deepcopy(get_config())
    cfg["forecast"]["lgbm"]["n_estimators"] = 80  # keep the suite quick
    return cfg


@pytest.fixture(scope="session")
def verifier(config):
    return SavingsVerifier(config)


def _clean_changepoint(frame: pd.DataFrame, meta: dict, days: int) -> int | None:
    """A changepoint whose reporting window contains no planted anomaly."""
    cp = changepoint_for(frame, days)
    end = int(frame["hour"].max()) + 1
    overlaps = any(
        a["start_hour"] < end and a["start_hour"] + a["length"] > cp for a in meta["anomalies"]
    )
    return None if overlaps else cp


# --------------------------------------------------------------------------
# the graph


def test_validate_gate_sits_after_features_and_guards_everything_downstream():
    order = topological_order()
    assert order.index("features") < order.index("validate") < order.index("train")
    assert descendants("validate") == {"train", "evaluate", "register"}
    assert descendants("register") == set()


def test_a_cycle_is_rejected_rather_than_silently_reordered():
    cyclic = (StepSpec("a", ("b",)), StepSpec("b", ("a",)))
    with pytest.raises(RuntimeError, match="cycle"):
        topological_order(cyclic)


def test_a_dangling_dependency_is_rejected():
    with pytest.raises(ValueError, match="unknown step"):
        topological_order((StepSpec("a", ("nope",)),))


def test_every_gate_in_the_graph_has_something_downstream_to_protect():
    for step in DAG_STEPS:
        if step.is_gate:
            assert descendants(step.name), f"{step.name} is a gate that guards nothing"


# --------------------------------------------------------------------------
# the gates actually stop work


def test_short_reporting_period_refuses_before_a_model_is_fitted(mnv_portfolio, verifier):
    meters, _ = mnv_portfolio
    frame = meters[meters["building_id"] == 1]
    report = verifier.run(frame, 1, changepoint_for(frame, 3))

    assert report["refused_at"] == "validate"
    assert report["verdict"] == "not_verifiable"
    assert report["savings"] is None
    assert report["baseline_model"] is None, "no model should have been fitted"
    statuses = {s["stage"]: s["status"] for s in report["stages"]}
    assert statuses["train"] == statuses["evaluate"] == statuses["register"] == "skipped"
    assert "reporting_length" in report["reason"]


def test_reporting_weather_outside_the_baseline_envelope_refuses(mnv_portfolio, verifier):
    """A baseline fitted on mild weather cannot price a cold reporting period."""
    meters, _ = mnv_portfolio
    frame = meters[meters["building_id"] == 1].sort_values("hour").copy()
    cp = changepoint_for(frame, REPORTING_DAYS)
    frame.loc[frame["hour"] >= cp, "temp_c"] = frame["temp_c"].min() - 15.0

    report = verifier.run(frame, 1, cp)
    assert report["refused_at"] == "validate"
    assert "weather_extrapolation" in report["reason"]
    assert report["savings"] is None


# --------------------------------------------------------------------------
# the measurement itself


def test_unchanged_portfolio_is_mostly_not_certified_as_saving(mnv_portfolio, verifier):
    """The placebo test: nothing was retrofitted, so almost nothing should verify.

    The published interval is a 90% envelope, so the odd false call is
    expected; a third of the portfolio verifying is not. This fixture is small
    enough that the bound is loose -- the sharper version of this experiment
    runs over the full portfolio in `scripts/mnv_power.py --only placebo`,
    where the calibrated interval false-calls 12.8/22.7/26.5% of clean windows
    at 14/30/60 reporting days against 25.5/31.8/35.3% for the closed-form
    `rmse * sqrt(m)` expression. What this test guards is the direction: if
    the interval ever silently reverts to the independent-residual assumption,
    the rate climbs through this bound.
    """
    meters, meta = mnv_portfolio
    called = answered = 0
    for m in meta:
        frame = meters[meters["building_id"] == m["building_id"]]
        cp = _clean_changepoint(frame, m, REPORTING_DAYS)
        if cp is None:
            continue
        report = verifier.run(frame, m["building_id"], cp)
        if report["refused_at"]:
            continue
        answered += 1
        called += report["verdict"] != "indistinguishable_from_noise"

    assert answered >= 2, "fixture produced too few clean placebo windows to judge"
    assert called / answered <= 0.35, (
        f"{called}/{answered} unchanged buildings were certified as changed; "
        "the savings interval is too narrow"
    )


def test_a_planted_cut_moves_the_measurement_by_exactly_the_cut(mnv_portfolio, verifier):
    """A known intervention must show up one-for-one in the avoided energy.

    Asserted as a difference between two runs rather than against the planted
    figure directly. The baseline model carries its own bias over any single
    reporting window -- that bias is what the interval exists to cover -- but
    it is identical in both runs, because cutting load *after* the changepoint
    cannot change a model fitted entirely before it. So it cancels, and what
    is left is pure arithmetic that must hold to rounding.
    """
    meters, meta = mnv_portfolio
    frame = meters[meters["building_id"] == meta[0]["building_id"]].sort_values("hour").copy()
    cp = changepoint_for(frame, REPORTING_DAYS)

    before = verifier.run(frame, 1, cp)
    assert before["savings"] is not None, before["reason"]
    cut = 3.0 * before["savings"]["min_detectable_fraction"]

    reduced = frame.copy()
    mask = reduced["hour"] >= cp
    planted_kwh = float(reduced.loc[mask, "load_kwh"].sum()) * cut
    reduced.loc[mask, "load_kwh"] = reduced.loc[mask, "load_kwh"] * (1.0 - cut)

    after = verifier.run(reduced, 1, cp)
    delta = after["savings"]["avoided_kwh"] - before["savings"]["avoided_kwh"]
    assert delta == pytest.approx(planted_kwh, rel=1e-3)
    assert after["savings"]["counterfactual_kwh"] == before["savings"]["counterfactual_kwh"]
    assert after["verdict"] == "verified_savings"
    assert before["verdict"] != "verified_savings"


def test_calibrated_interval_is_wider_than_the_independent_residual_one(mnv_portfolio, verifier):
    meters, _ = mnv_portfolio
    frame = meters[meters["building_id"] == 1]
    savings = verifier.run(frame, 1, changepoint_for(frame, REPORTING_DAYS))["savings"]

    assert savings["uncertainty_basis"] == "measured_growth_law"
    assert savings["error_growth_exponent"] > 0.5, (
        "baseline error that averaged out like independent noise would sit at 0.5"
    )
    assert savings["uncertainty_kwh"] > savings["uncertainty_kwh_closed_form"]


def test_a_claim_is_resolvable_exactly_when_it_clears_the_interval(mnv_portfolio, verifier):
    """The advertised meaning of `claim_resolvable_now`, and that it is monotone.

    Savings accumulate linearly in the window while the interval grows as
    m**b with b < 1, so a claim is resolvable now precisely when the claimed
    energy over this window already exceeds the interval -- and a smaller
    claim must always need a longer window, never a shorter one.
    """
    meters, _ = mnv_portfolio
    frame = meters[meters["building_id"] == 1]
    report = verifier.run(frame, 1, changepoint_for(frame, REPORTING_DAYS))
    savings = report["savings"]
    assert savings is not None, report["reason"]

    def reconcile(annual_kwh: float) -> dict:
        return register.run(
            {
                "evaluate": savings,
                "building_id": 1,
                "price_per_kwh": 0.15,
                "claimed_annual_kwh": annual_kwh,
                "claimed_annual_usd": annual_kwh * 0.15,
            }
        )["register"]

    hours = savings["reporting_hours"]
    for annual_kwh in (2_000.0, 40_000.0):
        record = reconcile(annual_kwh)
        claimed_over_window = annual_kwh / 8760 * hours
        assert record["claim_resolvable_now"] == (
            claimed_over_window >= savings["uncertainty_kwh"]
        )

    assert (
        reconcile(2_000.0)["days_required_to_verify_claim"]
        > reconcile(40_000.0)["days_required_to_verify_claim"]
    )


# --------------------------------------------------------------------------
# the estimator underneath, against known laws


def test_growth_exponent_is_one_half_for_independent_residuals():
    rng = np.random.default_rng(0)
    blocks = [rng.normal(0, 5.0, 4000) for _ in range(4)]
    _, exponent = fit_growth_law(blocks)
    assert exponent == pytest.approx(0.5, abs=0.03)


def test_growth_exponent_is_one_for_a_persistently_biased_model():
    """A model that sits high on one block and low on the next never averages out."""
    rng = np.random.default_rng(1)
    blocks = [rng.normal(0, 0.2, 4000) + off for off in (-4.0, 2.5, 5.0, -3.0)]
    _, exponent = fit_growth_law(blocks)
    assert exponent == pytest.approx(1.0, abs=0.03)


def test_scale_estimate_needs_blocks_longer_than_the_probe_windows():
    assert fit_growth_law([np.zeros(10)]) is None


def test_cli_plan_marks_which_stages_can_refuse():
    from typer.testing import CliRunner

    from energywise.cli import app

    result = CliRunner().invoke(app, ["plan"])
    assert result.exit_code == 0
    assert "features -> validate* -> train" in result.stdout
    assert "evaluate*" in result.stdout
