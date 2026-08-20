"""FastAPI application factory."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from energywise import __version__
from energywise.api.routes import router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app() -> FastAPI:
    app = FastAPI(
        title="energywise",
        description="Building energy intelligence: weather-driven load forecasting, always-on baseload detection, consumption anomalies, and ranked savings recommendations with payback estimates.",
        version=__version__,
    )
    app.include_router(router)
    return app


app = create_app()
