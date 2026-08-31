"""Forecast quality, anomaly recovery, baseload logic, recommendations."""

import pandas as pd
import pytest

from energywise.models.analyze import (
    analyze_baseload,
    detect_anomalies,
    forecast_building,
    recommend,
)

LGBM = {"n_estimators": 150, "learning_rate": 0.06, "num_leaves": 31, "verbose": -1}


def test_forecast_beats_naive(portfolio):
    meters, _ = portfolio
    df = meters[meters["building_id"] == 1]
    _, _, mape = forecast_building(df, test_days=30, lgbm_params=LGBM)
    assert mape < 0.25, f"MAPE {mape:.2%} too high"
    assert mape > 0.0


def test_planted_anomalies_recovered(portfolio):
    meters, meta = portfolio
    caught = total = 0
    for m in meta:
        df = meters[meters["building_id"] == m["building_id"]]
        _, test, _ = forecast_building(df, test_days=60, lgbm_params=LGBM)
        events = detect_anomalies(test, z_threshold=3.0, min_run=2)
        window_start = int(test["hour"].min())
        for planted in m["anomalies"]:
            if planted["start_hour"] >= window_start:
                total += 1
                if any(
                    abs(e["start_hour"] - planted["start_hour"]) <= planted["length"] + 6
                    for e in events
                ):
                    caught += 1
    if total:
        assert caught / total >= 0.6, f"anomaly recall {caught}/{total}"


def test_baseload_ratio_flags_wasteful_buildings(portfolio):
    meters, meta = portfolio
    wasteful = [m for m in meta if m["night_waste_kw"] > 0]
    lean = [m for m in meta if m["night_waste_kw"] == 0]
    if wasteful and lean:
        w = analyze_baseload(meters[meters["building_id"] == wasteful[0]["building_id"]])
        le = analyze_baseload(meters[meters["building_id"] == lean[0]["building_id"]])
        assert w["baseload_ratio"] > le["baseload_ratio"]


def test_recommendations_priced_and_sorted(portfolio):
    meters, meta = portfolio
    wasteful = next((m for m in meta if m["night_waste_kw"] > 5), None)
    if wasteful is None:
        return
    df = meters[meters["building_id"] == wasteful["building_id"]]
    recs = recommend(df, analyze_baseload(df))
    assert recs, "wasteful building should get at least one recommendation"
    usd = [r["est_annual_usd"] for r in recs]
    assert usd == sorted(usd, reverse=True)
    assert all(r["est_annual_usd"] > 0 for r in recs)


def _flat_test_frame(spike_hours: int, magnitude: float = 30.0):
    """A forecast that is perfect except for a spike at the very end."""
    n = 100
    load = [100.0] * n
    for i in range(n - spike_hours, n):
        load[i] += magnitude
    return pd.DataFrame({"hour": range(n), "load_kwh": load, "pred": [100.0] * n})


def test_excursion_still_running_at_the_end_of_the_window_is_reported():
    """Regression: the run-detection loop only closed a run when it saw a
    non-flagged hour, so an excursion that was still in progress at the last
    hour of the test window was dropped -- the one an operator most needs."""
    events = detect_anomalies(_flat_test_frame(spike_hours=5), z_threshold=3.0, min_run=2)

    assert len(events) == 1
    assert events[0]["start_hour"] == 95
    assert events[0]["hours"] == 5
    assert events[0]["excess_kwh"] == pytest.approx(150.0)


def test_a_trailing_blip_shorter_than_min_run_is_still_ignored():
    assert detect_anomalies(_flat_test_frame(spike_hours=1), z_threshold=3.0, min_run=2) == []
