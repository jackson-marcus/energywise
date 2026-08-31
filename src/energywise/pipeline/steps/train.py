"""Fit the pre-retrofit baseline model and characterise its own error.

The model itself generates the counterfactual. Its *residuals* set the floor
on how small a saving can ever be detected, so they are measured by a blocked
leave-one-out backtest: cut the baseline into contiguous blocks and score each
one with a model fitted on all the others. An in-sample RMSE would declare the
measurement several times more precise than it is.

Leave-one-out rather than walk-forward, on purpose and with a caveat. An
expanding-window backtest trains its first fold on a few weeks and then scores
it on a season that fold has never seen, so most of what it measures is the
error of a model nobody would deploy -- the deployed baseline is fitted on the
whole pre-retrofit history. Every leave-one-out fold sees the full annual
cycle either side of the block it scores, which is the situation the reporting
period is actually judged in. The caveat is that these folds do look forward
inside the baseline, so they are used only to size the error; the
counterfactual itself comes from the single model fitted strictly before the
changepoint.

The residual blocks are kept, not just summarised. Their scatter is only half
the story -- how the *sum* of residuals grows with window length is what
actually decides whether a saving is provable, and that cannot be recovered
from an RMSE (see `pipeline.uncertainty`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from energywise.models.analyze import FEATURES


def _lag1_autocorrelation(blocks: list[np.ndarray]) -> float:
    numerator = denominator = 0.0
    for block in blocks:
        if len(block) < 3:
            continue
        centred = block - block.mean()
        numerator += float(np.dot(centred[:-1], centred[1:]))
        denominator += float(np.dot(centred, centred))
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _fit(frame: pd.DataFrame, lgbm_params: dict) -> LGBMRegressor:
    model = LGBMRegressor(**lgbm_params, random_state=42)
    model.fit(frame[FEATURES], frame["load_kwh"])
    return model


def _blocked_backtest(
    baseline: pd.DataFrame, lgbm_params: dict, n_folds: int
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Out-of-sample residual blocks, one per contiguous held-out block."""
    edges = np.linspace(0, len(baseline), n_folds + 1, dtype=int)
    blocks, scored_rows = [], []
    for i in range(n_folds):
        held = baseline.iloc[edges[i] : edges[i + 1]]
        fit_frame = pd.concat([baseline.iloc[: edges[i]], baseline.iloc[edges[i + 1] :]])
        if len(fit_frame) < 24 or len(held) < 24:
            continue
        residual = held["load_kwh"].to_numpy() - _fit(fit_frame, lgbm_params).predict(held[FEATURES])
        blocks.append(residual)
        scored_rows.append(held)
    return blocks, (pd.concat(scored_rows) if scored_rows else baseline.iloc[:0])


def run(context: dict[str, Any]) -> dict[str, Any]:
    baseline: pd.DataFrame = context["baseline"].sort_values("hour")
    params = context["params"]
    lgbm_params = context["lgbm_params"]

    blocks, scored = _blocked_backtest(baseline, lgbm_params, int(params["backtest_folds"]))
    if not blocks:
        raise ValueError("baseline too short to backtest; the validate gate should have caught this")

    pooled = np.concatenate(blocks)
    mean_load = float(scored["load_kwh"].mean())
    rmse = float(np.sqrt(np.mean(pooled**2)))

    context = dict(context)
    context["model"] = _fit(baseline, lgbm_params)
    context["residual_blocks"] = blocks
    context["train"] = {
        "fit_hours": len(baseline),
        "backtest_folds": len(blocks),
        "scored_on_hours": len(pooled),
        "rmse_kwh": round(rmse, 3),
        "cv_rmse": round(rmse / max(mean_load, 1e-6), 4),
        "nmbe": round(float(pooled.mean()) / max(mean_load, 1e-6), 4),
        "residual_lag1_autocorr": round(float(np.clip(_lag1_autocorrelation(blocks), 0.0, 0.99)), 3),
    }
    return context
