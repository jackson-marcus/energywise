"""Forecast, anomaly detection, baseload analysis, and savings recommendations.

Per building: LGBM hourly-load forecast (weather + calendar features) evaluated
on the last N days; anomalies are sustained forecast-residual excursions;
baseload comes from night/weekend percentiles; recommendations are priced in
kWh and dollars with the assumption stated.

Usage:
    python -m energywise.models.analyze
"""

from __future__ import annotations

import json
import logging
import pickle

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from energywise.settings import get_config, get_settings, resolve_path

logger = logging.getLogger(__name__)

FEATURES = ["temp_c", "hour_of_day", "day_of_week", "heating_dd", "cooling_dd", "is_weekend"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["heating_dd"] = np.clip(15 - out["temp_c"], 0, None)
    out["cooling_dd"] = np.clip(out["temp_c"] - 22, 0, None)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    return out


def forecast_building(df: pd.DataFrame, test_days: int, lgbm_params: dict):
    df = add_features(df).sort_values("hour")
    split = df["hour"].max() - test_days * 24
    train, test = df[df["hour"] <= split], df[df["hour"] > split]
    model = LGBMRegressor(**lgbm_params, random_state=42)
    model.fit(train[FEATURES], train["load_kwh"])
    pred = model.predict(test[FEATURES])
    actual = test["load_kwh"].to_numpy()
    mape = float(np.mean(np.abs(actual - pred) / np.maximum(actual, 1e-6)))
    return model, test.assign(pred=pred), mape


def detect_anomalies(test: pd.DataFrame, z_threshold: float, min_run: int) -> list[dict]:
    residual = test["load_kwh"].to_numpy() - test["pred"].to_numpy()
    sigma = max(float(np.std(residual)), 1e-6)
    z = residual / sigma
    flags = z > z_threshold
    events, run_start = [], None

    def close(start: int, end: int) -> None:
        if end - start < min_run:
            return
        seg = test.iloc[start:end]
        events.append(
            {
                "start_hour": int(seg["hour"].iloc[0]),
                "hours": len(seg),
                "excess_kwh": round(float((seg["load_kwh"] - seg["pred"]).sum()), 1),
                "peak_z": round(float(z[start:end].max()), 2),
            }
        )

    for i, flag in enumerate(flags):
        if flag and run_start is None:
            run_start = i
        elif not flag and run_start is not None:
            close(run_start, i)
            run_start = None
    # An excursion still in progress at the end of the window is the one an
    # operator most needs to see; the previous loop dropped it on the floor.
    if run_start is not None:
        close(run_start, len(flags))
    return events


def analyze_baseload(df: pd.DataFrame) -> dict:
    night = df[(df["hour_of_day"] >= 1) & (df["hour_of_day"] <= 4)]
    occupied = df[(df["hour_of_day"] >= 10) & (df["hour_of_day"] <= 16) & (df["day_of_week"] < 5)]
    return {
        "night_baseload_kw": round(float(night["load_kwh"].median()), 2),
        "occupied_median_kw": round(float(occupied["load_kwh"].median()), 2),
        "baseload_ratio": round(
            float(night["load_kwh"].median() / max(occupied["load_kwh"].median(), 1e-6)), 3
        ),
    }


def recommend(df: pd.DataFrame, baseload: dict) -> list[dict]:
    cfg = get_config()["recommendations"]
    price = cfg["electricity_price_kwh"]
    recs = []

    if baseload["baseload_ratio"] > 0.35:
        avoidable_kw = baseload["night_baseload_kw"] * cfg["baseload_reduction_target"]
        annual_kwh = avoidable_kw * 10 * 365  # ~10 unoccupied hours/day
        recs.append(
            {
                "action": "night_baseload_audit",
                "detail": (
                    f"Night baseload is {baseload['baseload_ratio']:.0%} of occupied load — "
                    "audit always-on equipment (assumes 25% is avoidable)."
                ),
                "est_annual_kwh": round(annual_kwh),
                "est_annual_usd": round(annual_kwh * price),
            }
        )

    weekend = df[df["day_of_week"] >= 5]
    weekday = df[df["day_of_week"] < 5]
    hvac_proxy_we = float(
        (weekend["load_kwh"] - baseload["night_baseload_kw"]).clip(lower=0).mean()
    )
    hvac_proxy_wd = float(
        (weekday["load_kwh"] - baseload["night_baseload_kw"]).clip(lower=0).mean()
    )
    if hvac_proxy_wd > 0 and hvac_proxy_we / hvac_proxy_wd > 0.6:
        annual_kwh = hvac_proxy_we * 0.5 * 104 * 24
        recs.append(
            {
                "action": "weekend_hvac_schedule",
                "detail": (
                    "Weekend load runs at weekday-like levels — HVAC schedule likely "
                    "not set back (assumes half of weekend excess is avoidable)."
                ),
                "est_annual_kwh": round(annual_kwh),
                "est_annual_usd": round(annual_kwh * price),
            }
        )
    return sorted(recs, key=lambda r: -r["est_annual_usd"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = get_config()
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(cfg["eval"]["experiment_name"])

    meters = pd.read_parquet(resolve_path(cfg["data"]["processed_dir"]) / "meters.parquet")
    results, mapes = {}, []
    for building_id, df in meters.groupby("building_id"):
        _, test, mape = forecast_building(df, cfg["forecast"]["test_days"], cfg["forecast"]["lgbm"])
        mapes.append(mape)
        anomalies = detect_anomalies(
            test, cfg["anomaly"]["z_threshold"], cfg["anomaly"]["min_run_hours"]
        )
        baseload = analyze_baseload(df)
        results[int(building_id)] = {
            "mape": round(mape, 4),
            "anomalies": anomalies,
            "baseload": baseload,
            "recommendations": recommend(df, baseload),
        }

    with mlflow.start_run(run_name="portfolio-analysis"):
        mlflow.log_params({"n_buildings": len(results)})
        mlflow.log_metrics(
            {
                "mean_mape": float(np.mean(mapes)),
                "total_anomaly_events": sum(len(r["anomalies"]) for r in results.values()),
                "total_est_annual_usd": sum(
                    rec["est_annual_usd"] for r in results.values() for rec in r["recommendations"]
                ),
            }
        )
    artifacts = resolve_path(cfg["data"]["artifacts_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "analysis.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with open(artifacts / "meta.pkl", "wb") as f:
        pickle.dump({"mean_mape": float(np.mean(mapes))}, f)
    logger.info(
        "mean MAPE %.1f%% | anomaly events %d | est savings $%d/yr",
        100 * float(np.mean(mapes)),
        sum(len(r["anomalies"]) for r in results.values()),
        sum(rec["est_annual_usd"] for r in results.values() for rec in r["recommendations"]),
    )


if __name__ == "__main__":
    main()
