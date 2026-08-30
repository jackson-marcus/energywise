"""API routes: /portfolio, /building/{id}, /health."""

from __future__ import annotations

import functools
import json
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException

from energywise.lambda_arch import (
    BatchLayerProcessor,
    ServingLayer,
    SpeedLayerProcessor,
    StreamTelemetryRecord,
)
from energywise.settings import get_config, resolve_path

logger = logging.getLogger(__name__)
router = APIRouter()


def _realtime_state(bdf: pd.DataFrame, building_id: int, tail_hours: int) -> dict:
    """Route the building through the Lambda serving layer.

    Batch layer computes the historical baseline profile; the speed layer
    replays the recent tail as a live telemetry stream; the serving layer
    merges both into a single low-latency anomaly view.
    """
    batch = BatchLayerProcessor()
    batch.compute_building_batch_view(building_id, bdf)

    speed = SpeedLayerProcessor()
    recent = bdf.sort_values("hour").tail(tail_hours)
    current_hour_of_day = 12
    for row in recent.itertuples(index=False):
        speed.ingest_event(
            StreamTelemetryRecord(
                building_id=building_id,
                timestamp=str(int(row.hour)),
                hour=int(row.hour),
                load_kwh=float(row.load_kwh),
                temp_c=float(row.temp_c),
                day_of_week=int(row.day_of_week),
                hour_of_day=int(row.hour_of_day),
            )
        )
        current_hour_of_day = int(row.hour_of_day)

    serving = ServingLayer(batch_layer=batch, speed_layer=speed)
    return serving.query_building_state(
        building_id, current_hour_of_day=current_hour_of_day
    ).as_dict()


@functools.lru_cache(maxsize=1)
def _analysis() -> dict:
    path = resolve_path(get_config()["data"]["artifacts_dir"]) / "analysis.json"
    if not path.exists():
        raise FileNotFoundError("No analysis; run make_meters.py + models.analyze")
    return json.loads(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _meters() -> pd.DataFrame:
    return pd.read_parquet(resolve_path(get_config()["data"]["processed_dir"]) / "meters.parquet")


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/portfolio")
def portfolio() -> list[dict]:
    try:
        analysis = _analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    out = []
    for bid, r in analysis.items():
        out.append(
            {
                "building_id": int(bid),
                "forecast_mape": r["mape"],
                "n_anomalies": len(r["anomalies"]),
                "baseload_ratio": r["baseload"]["baseload_ratio"],
                "est_annual_usd_savings": sum(
                    rec["est_annual_usd"] for rec in r["recommendations"]
                ),
            }
        )
    return sorted(out, key=lambda r: -r["est_annual_usd_savings"])


@router.get("/building/{building_id}")
def building(building_id: int, tail_hours: int = 24 * 14) -> dict:
    try:
        analysis = _analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    r = analysis.get(str(building_id))
    if r is None:
        raise HTTPException(status_code=404, detail=f"Unknown building {building_id}")
    df = _meters()
    bdf = df[df["building_id"] == building_id]
    series = bdf.tail(tail_hours)
    return {
        "building_id": building_id,
        **r,
        "realtime": _realtime_state(bdf, building_id, tail_hours),
        "series": {
            "hour": series["hour"].tolist(),
            "load_kwh": series["load_kwh"].round(2).tolist(),
            "temp_c": series["temp_c"].tolist(),
        },
    }
