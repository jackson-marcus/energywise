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


def test_batch_baseline_profile_recovers_the_occupancy_schedule(sample_telemetry_df):
    """The fixture puts a +30 kWh occupancy block on hours 8-18. The hour-of-day
    profile is the batch layer's whole product, so it has to show up there."""
    batch = BatchLayerProcessor()
    view = batch.compute_building_batch_view("bldg_1", sample_telemetry_df)

    assert view.historical_hours_covered == 72
    assert len(view.baseline_profile) == 24
    occupied = [view.baseline_profile[h] for h in range(8, 19)]
    unoccupied = [view.baseline_profile[h] for h in list(range(0, 8)) + list(range(19, 24))]
    assert min(occupied) - max(unoccupied) == pytest.approx(30.0, abs=5.0)
    # Night p10 must sit at the unoccupied level, not the daily average.
    assert view.baseload_night_p10_kwh < min(occupied)
    assert batch.get_view("bldg_2") is None, "an unprocessed building has no view"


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

    # Hour 12 in the fixture averages 91.0 kWh, so 92.0 is a 1.1% deviation.
    assert merged.batch_baseline_kwh == pytest.approx(91.0)
    assert merged.deviation_pct == pytest.approx(1.0 / 91.0, rel=1e-6)
    assert merged.severity == "NORMAL"
    assert not merged.is_anomaly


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


def test_a_spike_scored_at_ingest_is_still_a_spike_when_the_serving_layer_asks():
    """Regression: the speed layer used to re-derive the score on query.

    It compared the reading against the EWMA *after* that same reading had
    been folded in, which shrinks every z-score by a factor of (1 - alpha) and
    widens the window standard deviation with the spike itself. A reading that
    tripped the threshold on arrival came back clean a moment later, so the
    serving layer graded a live excursion NORMAL.
    """
    speed = SpeedLayerProcessor(window_size=10, ewma_alpha=0.2, z_threshold=2.0)
    for i in range(6):
        speed.ingest_event(
            StreamTelemetryRecord(
                building_id="bldg_1",
                timestamp=f"t{i}",
                hour=i,
                load_kwh=50.0 + (i % 2),
                temp_c=20.0,
                day_of_week=1,
                hour_of_day=i,
            )
        )
    at_ingest = speed.ingest_event(
        StreamTelemetryRecord(
            building_id="bldg_1",
            timestamp="t6",
            hour=6,
            load_kwh=150.0,
            temp_c=20.0,
            day_of_week=1,
            hour_of_day=6,
        )
    )
    assert at_ingest.is_live_anomaly

    on_query = speed.get_latest_view("bldg_1")
    assert on_query == at_ingest
    assert on_query.instantaneous_z_score == at_ingest.instantaneous_z_score
    assert speed.get_latest_view("bldg_2") is None
