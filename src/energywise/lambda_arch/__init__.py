"""Lambda Architecture Package for EnergyWise.

Provides decoupled Batch, Speed, and Serving layers for smart grid
and building telemetry analytics.
"""

from energywise.lambda_arch.batch import BatchLayerProcessor
from energywise.lambda_arch.serving import ServingLayer
from energywise.lambda_arch.speed import SpeedLayerProcessor
from energywise.lambda_arch.types import (
    BatchView,
    MergedEnergyView,
    SpeedView,
    StreamTelemetryRecord,
)

__all__ = [
    "BatchLayerProcessor",
    "BatchView",
    "MergedEnergyView",
    "ServingLayer",
    "SpeedLayerProcessor",
    "SpeedView",
    "StreamTelemetryRecord",
]
