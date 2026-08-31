"""M&V stage implementations, keyed by the names used in `pipeline.dag`."""

from . import evaluate, features, ingest, register, train, validate

STEP_RUNNERS = {
    "ingest": ingest.run,
    "features": features.run,
    "validate": validate.run,
    "train": train.run,
    "evaluate": evaluate.run,
    "register": register.run,
}

__all__ = ["STEP_RUNNERS", "evaluate", "features", "ingest", "register", "train", "validate"]
