"""Lambda Architecture - Speed Layer Stream Processor.

Provides low-latency, real-time incremental processing of live streaming
telemetry records. Maintains transient rolling buffers and EWMA trackers
to detect instantaneous spikes and load excursions.
"""

from __future__ import annotations

import math
from collections import deque

from energywise.lambda_arch.types import SpeedView, StreamTelemetryRecord


class SpeedLayerProcessor:
    """Processes streaming meter events to maintain low-latency SpeedViews."""

    def __init__(
        self,
        window_size: int = 24,
        ewma_alpha: float = 0.2,
        z_threshold: float = 2.0,
    ) -> None:
        self.window_size = window_size
        self.ewma_alpha = ewma_alpha
        self.z_threshold = z_threshold
        self._buffers: dict[str, deque[StreamTelemetryRecord]] = {}
        self._ewma_state: dict[str, float] = {}
        self._latest_views: dict[str, SpeedView] = {}

    def ingest_event(self, record: StreamTelemetryRecord) -> SpeedView:
        """Ingests a single streaming telemetry event and updates live view."""
        bid = record.building_id
        if bid not in self._buffers:
            self._buffers[bid] = deque(maxlen=self.window_size)
            self._ewma_state[bid] = record.load_kwh

        buf = self._buffers[bid]

        # Prior window statistics (before current reading distortion)
        if len(buf) >= 2:
            prev_loads = [r.load_kwh for r in buf]
            mean_load = sum(prev_loads) / len(prev_loads)
            variance = sum((x - mean_load) ** 2 for x in prev_loads) / len(prev_loads)
            std_load = math.sqrt(variance) if variance > 1e-4 else 1.0
        else:
            std_load = 1.0

        prev_ewma = self._ewma_state[bid]
        instantaneous_z = (record.load_kwh - prev_ewma) / std_load
        is_live_anomaly = instantaneous_z > self.z_threshold
        live_excess = max(0.0, record.load_kwh - prev_ewma) if is_live_anomaly else 0.0

        # Update EWMA and buffer with new record
        current_ewma = self.ewma_alpha * record.load_kwh + (1.0 - self.ewma_alpha) * prev_ewma
        self._ewma_state[bid] = current_ewma
        buf.append(record)

        view = SpeedView(
            building_id=bid,
            latest_timestamp=record.timestamp,
            recent_readings_count=len(buf),
            current_load_kwh=round(record.load_kwh, 2),
            rolling_ewma_kwh=round(current_ewma, 2),
            instantaneous_z_score=round(instantaneous_z, 2),
            is_live_anomaly=is_live_anomaly,
            live_excess_kwh=round(live_excess, 2),
        )
        self._latest_views[bid] = view
        return view

    def get_latest_view(self, building_id: str) -> SpeedView | None:
        """Returns the SpeedView produced when the newest event was ingested.

        This used to recompute the score from the buffer, which quietly
        disagreed with `ingest_event`: it measured the reading against the
        EWMA *after* that same reading had been folded in, shrinking every
        z-score by a factor of (1 - alpha) and widening the window standard
        deviation with the spike itself. A reading that tripped the anomaly
        threshold on arrival could therefore come back clean when the serving
        layer asked about it a moment later. The score is now decided once, at
        ingest, and remembered.
        """
        return self._latest_views.get(building_id)
