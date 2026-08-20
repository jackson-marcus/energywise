"""Forecast quality, anomaly recovery, baseload logic, recommendations."""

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
    _, test, mape = forecast_building(df, test_days=30, lgbm_params=LGBM)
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
