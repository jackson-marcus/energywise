"""Lambda Architecture - Batch Layer Processor.

Responsible for exhaustive, high-accuracy processing over the complete
historical immutable log of building meter and weather telemetry.
Generates pre-aggregated BatchView objects.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from energywise.lambda_arch.types import BatchView


class BatchLayerProcessor:
    """Computes immutable master batch views from historical telemetry."""

    def __init__(self) -> None:
        self._batch_views: dict[str, BatchView] = {}

    def compute_building_batch_view(self, building_id: str, df: pd.DataFrame) -> BatchView:
        """Processes historical telemetry dataframe for a given building."""
        bdf = df[df["building_id"] == building_id].copy()
        if bdf.empty:
            raise ValueError(f"No historical records found for building '{building_id}'")

        bdf["hour_of_day"] = bdf["hour"] % 24
        bdf["day_of_week"] = (bdf["hour"] // 24) % 7

        # 1. Hourly baseline profile (mean load per hour of day)
        hourly_means = bdf.groupby("hour_of_day")["load_kwh"].mean().to_dict()
        baseline_profile = {int(h): float(m) for h, m in hourly_means.items()}

        # 2. Night baseload (hours 0-5) 10th percentile
        night_mask = bdf["hour_of_day"].between(0, 5)
        night_loads = bdf.loc[night_mask, "load_kwh"]
        night_p10 = (
            float(np.percentile(night_loads, 10))
            if len(night_loads) > 0
            else float(bdf["load_kwh"].min())
        )

        # 3. Weekend baseload (days 5, 6) 10th percentile
        weekend_mask = bdf["day_of_week"].isin([5, 6])
        weekend_loads = bdf.loc[weekend_mask, "load_kwh"]
        weekend_p10 = (
            float(np.percentile(weekend_loads, 10)) if len(weekend_loads) > 0 else night_p10
        )

        avg_load = float(bdf["load_kwh"].mean())
        std_load = float(max(bdf["load_kwh"].std(), 1e-4))

        view = BatchView(
            building_id=building_id,
            computed_at=datetime.now(UTC).isoformat(),
            historical_hours_covered=len(bdf),
            baseline_profile=baseline_profile,
            baseload_night_p10_kwh=round(night_p10, 2),
            baseload_weekend_p10_kwh=round(weekend_p10, 2),
            avg_load_kwh=round(avg_load, 2),
            std_load_kwh=round(std_load, 2),
        )

        self._batch_views[building_id] = view
        return view

    def get_view(self, building_id: str) -> BatchView | None:
        """Retrieves the latest pre-computed batch view for a building."""
        return self._batch_views.get(building_id)
