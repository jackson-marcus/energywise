"""Unit tests for the Lambda Architecture in EnergyWise."""

from __future__ import annotations

import pandas as pd
import pytest

from energywise.lambda_arch import (
    BatchLayerProcessor,
    ServingLayer,
    SpeedLayerProcessor,
    StreamTelemetryRecord,
)


@pytest.fixture
def sample_telemetry_df() -> pd.DataFrame:
    """Generates 72 hours of sample telemetry for building_1 and building_2."""
    rows = []
    for h in range(72):
        hour_of_day = h % 24
        # building_1: base 100 with midday peak
        load_1 = 60.0 + (30.0 if 8 <= hour_of_day <= 18 else 0.0) + (h % 5)
        # building_2: steady 40.0
        load_2 = 40.0 + (h % 3)

        rows.append(
            {
                "building_id": "bldg_1",
                "hour": h,
                "load_kwh": load_1,
                "temp_c": 18.0 + (5.0 if 10 <= hour_of_day <= 16 else 0.0),
            }
        )
        rows.append(
            {
                "building_id": "bldg_2",
                "hour": h,
                "load_kwh": load_2,
                "temp_c": 18.0,
            }
        )
    return pd.DataFrame(rows)


def test_batch_layer_processor(sample_telemetry_df):
    batch = BatchLayerProcessor()
    view = batch.compute_building_batch_view("bldg_1", sample_telemetry_df)

    assert view.building_id == "bldg_1"
    assert view.historical_hours_covered == 72
    assert len(view.baseline_profile) == 24
    assert view.avg_load_kwh > 50.0
    assert view.baseload_night_p10_kwh > 0.0
    assert batch.get_view("bldg_1") is view


def test_speed_layer_stream_processing():
    speed = SpeedLayerProcessor(window_size=10, z_threshold=2.0)

    # Ingest 5 baseline records
    for i in range(5):
        rec = StreamTelemetryRecord(
            building_id="bldg_1",
            timestamp=f"2026-01-01T{i:02d}:00:00Z",
            hour=i,
            load_kwh=50.0,
            temp_c=20.0,
            day_of_week=1,
            hour_of_day=i,
        )
        view = speed.ingest_event(rec)
        assert not view.is_live_anomaly

    # Ingest a severe spike
    spike_rec = StreamTelemetryRecord(
        building_id="bldg_1",
        timestamp="2026-01-01T06:00:00Z",
        hour=6,
        load_kwh=150.0,
        temp_c=20.0,
        day_of_week=1,
        hour_of_day=6,
    )
    spike_view = speed.ingest_event(spike_rec)
    assert spike_view.is_live_anomaly
    assert spike_view.instantaneous_z_score > 2.0
    assert spike_view.live_excess_kwh > 50.0


def test_serving_layer_merge_normal_state(sample_telemetry_df):
    batch = BatchLayerProcessor()
    batch.compute_building_batch_view("bldg_1", sample_telemetry_df)

    speed = SpeedLayerProcessor()
    # Ingest normal live reading
    speed.ingest_event(
        StreamTelemetryRecord(
            building_id="bldg_1",
            timestamp="2026-01-01T12:00:00Z",
            hour=73,
            load_kwh=92.0,
            temp_c=22.0,
            day_of_week=1,
            hour_of_day=12,
        )
    )

    serving = ServingLayer(batch_layer=batch, speed_layer=speed)
    merged = serving.query_building_state("bldg_1", current_hour_of_day=12)

    assert merged.building_id == "bldg_1"
    assert merged.realtime_load_kwh == 92.0
    assert merged.severity in ["NORMAL", "WARNING"]
    assert "bldg_1" in merged.as_dict()["building_id"]


def test_serving_layer_merge_critical_anomaly(sample_telemetry_df):
    batch = BatchLayerProcessor()
    batch.compute_building_batch_view("bldg_1", sample_telemetry_df)

    speed = SpeedLayerProcessor()
    # Ingest massive unexpected spike
    speed.ingest_event(
        StreamTelemetryRecord(
            building_id="bldg_1",
            timestamp="2026-01-01T02:00:00Z",
            hour=74,
            load_kwh=220.0,
            temp_c=10.0,
            day_of_week=1,
            hour_of_day=2,
        )
    )

    serving = ServingLayer(batch_layer=batch, speed_layer=speed)
    merged = serving.query_building_state("bldg_1", current_hour_of_day=2)

    assert merged.is_anomaly
    assert merged.severity == "CRITICAL"
    assert merged.deviation_pct > 0.5
    assert "HVAC/chiller setback" in merged.recommendation
