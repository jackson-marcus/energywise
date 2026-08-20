"""API routes: /portfolio, /building/{id}, /health."""

from __future__ import annotations

import functools
import json
import logging

import pandas as pd
from fastapi import APIRouter, HTTPException

from energywise.settings import get_config, resolve_path

logger = logging.getLogger(__name__)
router = APIRouter()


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
    series = df[df["building_id"] == building_id].tail(tail_hours)
    return {
        "building_id": building_id,
        **r,
        "series": {
            "hour": series["hour"].tolist(),
            "load_kwh": series["load_kwh"].round(2).tolist(),
            "temp_c": series["temp_c"].tolist(),
        },
    }
