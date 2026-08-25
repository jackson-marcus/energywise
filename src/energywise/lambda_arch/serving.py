"""Lambda Architecture - Serving Layer Query & View Merger.

Integrates immutable pre-computed BatchViews with real-time SpeedViews
to respond to real-time analytics queries with low latency and total coverage.
"""

from __future__ import annotations

from datetime import UTC, datetime

from energywise.lambda_arch.batch import BatchLayerProcessor
from energywise.lambda_arch.speed import SpeedLayerProcessor
from energywise.lambda_arch.types import MergedEnergyView


class ServingLayer:
    """Merges batch views and speed views into a unified serving query interface."""

    def __init__(
        self,
        batch_layer: BatchLayerProcessor,
        speed_layer: SpeedLayerProcessor,
    ) -> None:
        self.batch_layer = batch_layer
        self.speed_layer = speed_layer

    def query_building_state(
        self, building_id: str, current_hour_of_day: int = 12
    ) -> MergedEnergyView:
        """Executes a unified Lambda query for a building at the given hour of day."""
        batch_view = self.batch_layer.get_view(building_id)
        speed_view = self.speed_layer.get_latest_view(building_id)

        now_str = datetime.now(UTC).isoformat()

        if batch_view is None and speed_view is None:
            raise KeyError(f"Building '{building_id}' has no active batch or speed views")

        # 1. Determine baseline from batch layer (fallback to speed EWMA or default)
        if batch_view:
            baseline_kwh = batch_view.baseline_profile.get(
                current_hour_of_day, batch_view.avg_load_kwh
            )
            batch_time = batch_view.computed_at
        else:
            baseline_kwh = speed_view.rolling_ewma_kwh if speed_view else 50.0
            batch_time = "N/A (uncomputed)"

        # 2. Determine live load from speed layer (fallback to batch baseline)
        if speed_view:
            live_kwh = speed_view.current_load_kwh
            speed_time = speed_view.latest_timestamp
            is_live_anomaly = speed_view.is_live_anomaly
        else:
            live_kwh = baseline_kwh
            speed_time = "N/A (offline)"
            is_live_anomaly = False

        deviation_kwh = live_kwh - baseline_kwh
        deviation_pct = deviation_kwh / max(baseline_kwh, 1e-4)

        # Severity determination
        if is_live_anomaly or deviation_pct > 0.40:
            severity = "CRITICAL"
            recommendation = (
                f"Immediate HVAC/chiller setback recommended: load ({live_kwh:.1f} kWh) "
                f"exceeds historical baseline ({baseline_kwh:.1f} kWh) by {deviation_pct * 100:.1f}%."
            )
            is_anomaly = True
        elif deviation_pct > 0.20:
            severity = "WARNING"
            recommendation = "Load trending above expected seasonal envelope. Inspect sub-metered lighting and equipment."
            is_anomaly = True
        else:
            severity = "NORMAL"
            recommendation = "Building power draw within normal expected statistical profile."
            is_anomaly = False

        return MergedEnergyView(
            building_id=building_id,
            query_timestamp=now_str,
            batch_baseline_kwh=baseline_kwh,
            realtime_load_kwh=live_kwh,
            load_deviation_kwh=deviation_kwh,
            deviation_pct=deviation_pct,
            is_anomaly=is_anomaly,
            severity=severity,
            source_batch_time=batch_time,
            source_speed_time=speed_time,
            recommendation=recommendation,
        )
