"""Synthetic hourly smart-meter data for a building portfolio.

Load = baseload + occupancy schedule + HVAC response to outdoor temperature
(heating below 15C, cooling above 22C) + noise. Some buildings carry planted
inefficiencies (night waste, weekend HVAC left on) and a few planted anomaly
windows — all recorded as ground truth.

Usage:
    uv run python scripts/make_meters.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from energywise.settings import get_config, resolve_path

BUILDING_TYPES = ["office", "retail", "warehouse"]


def weather(n_hours: int, rng) -> np.ndarray:
    """Hourly outdoor temperature: annual + diurnal cycles + weather noise."""
    t = np.arange(n_hours)
    annual = 12 - 10 * np.cos(2 * np.pi * (t / 24 - 15) / 365)
    diurnal = 4 * np.sin(2 * np.pi * (t % 24 - 9) / 24)
    noise = np.convolve(rng.normal(0, 2.5, n_hours), np.ones(12) / 12, mode="same")
    return annual + diurnal + noise


def generate(n_buildings: int, n_days: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_hours = n_days * 24
    temp = weather(n_hours, rng)
    hours = np.arange(n_hours)
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7

    frames, meta = [], []
    for b in range(1, n_buildings + 1):
        btype = BUILDING_TYPES[b % len(BUILDING_TYPES)]
        size = float(rng.uniform(0.6, 2.2))
        baseload = 18 * size
        night_waste = float(rng.random() < 0.4) * rng.uniform(6, 14) * size
        weekend_hvac_on = bool(rng.random() < 0.3)

        occupied = (
            (hour_of_day >= 8) & (hour_of_day < 19) & (day_of_week < 5)
            if btype != "retail"
            else (hour_of_day >= 9) & (hour_of_day < 21)
        )
        occupancy_load = np.where(occupied, 45 * size, 0.0)

        hvac_active = occupied | (weekend_hvac_on & (day_of_week >= 5))
        heating = np.clip(15 - temp, 0, None) * 2.2 * size
        cooling = np.clip(temp - 22, 0, None) * 2.8 * size
        hvac = np.where(hvac_active, heating + cooling, 0.15 * (heating + cooling))

        load = baseload + night_waste + occupancy_load + hvac
        load *= rng.lognormal(0, 0.06, n_hours)

        anomalies = []
        for _ in range(rng.integers(1, 3)):
            start = int(rng.integers(24 * 30, n_hours - 48))
            length = int(rng.integers(6, 30))
            load[start : start + length] *= rng.uniform(1.5, 2.2)
            anomalies.append({"start_hour": start, "length": length})

        frames.append(
            pd.DataFrame(
                {
                    "building_id": b,
                    "hour": hours,
                    "temp_c": np.round(temp, 2),
                    "hour_of_day": hour_of_day,
                    "day_of_week": day_of_week,
                    "load_kwh": np.round(load, 3),
                }
            )
        )
        meta.append(
            {
                "building_id": b,
                "type": btype,
                "size_factor": round(size, 2),
                "night_waste_kw": round(night_waste, 2),
                "weekend_hvac_on": weekend_hvac_on,
                "anomalies": anomalies,
            }
        )
    return pd.concat(frames, ignore_index=True), meta


def main() -> None:
    cfg = get_config()["data"]
    df, meta = generate(cfg["n_buildings"], cfg["n_days"], cfg["seed"])
    out = resolve_path(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "meters.parquet", index=False)
    (out / "buildings.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Wrote {len(df):,} meter-hours for {cfg['n_buildings']} buildings -> {out}")


if __name__ == "__main__":
    main()
