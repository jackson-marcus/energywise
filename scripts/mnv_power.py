"""How small a saving can EnergyWise's M&V actually prove, and is it calibrated?

Every number quoted in the README or in a docstring under `pipeline/` comes
from one of these experiments over the synthetic portfolio.

placebo -- put a changepoint where nothing happened and no planted anomaly
    falls inside the reporting window, so the true saving is exactly zero.
    A 90% envelope should call a change in roughly 10% of runs. Anything much
    higher means the published uncertainty is too small. Run it under both
    `--basis` values to see what the interval choice buys.

intervals -- how much wider the measured interval is than the closed-form
    `rmse*sqrt(m)` one, and the fitted error-growth exponent behind that.

estimator -- the growth-law estimator against a known truth (independent
    noise, exponent exactly 0.5), RMS scale versus an empirical quantile.

autocorr -- lag-1 residual autocorrelation and the closed form's inflation.

power -- read the pipeline's own `min_detectable_fraction` at several
    reporting-window lengths, then apply exactly that reduction to the
    reporting period and check the pipeline does in fact call it.

Usage:
    uv run python scripts/mnv_power.py                       # everything
    uv run python scripts/mnv_power.py --only placebo
    uv run python scripts/mnv_power.py --only placebo --basis closed_form
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from energywise.pipeline.executor import SavingsVerifier, changepoint_for
from energywise.pipeline.uncertainty import (
    MAX_WINDOW_FRACTION_OF_BLOCK,
    MIN_SAMPLES,
    PROBE_WINDOWS,
    window_sum_scale,
)
from energywise.settings import get_config, resolve_path

WINDOWS = (14, 30, 60, 90)
PLACEBOS_PER_BUILDING = 5


def _load():
    cfg = get_config()
    processed = resolve_path(cfg["data"]["processed_dir"])
    meters = pd.read_parquet(processed / "meters.parquet")
    meta = json.loads((processed / "buildings.json").read_text(encoding="utf-8"))
    return cfg, meters, {m["building_id"]: m for m in meta}


def _window_is_clean(meta: dict, start: int, end: int) -> bool:
    return not any(
        a["start_hour"] < end and a["start_hour"] + a["length"] > start
        for a in meta["anomalies"]
    )


def placebo(cfg, meters, meta_by_id, days: int = 30) -> dict:
    """False-positive rate when the true saving is zero."""
    verifier = SavingsVerifier(cfg)
    verdicts: dict[str, int] = {}
    ran = 0
    for bid, frame in meters.groupby("building_id"):
        last = int(frame["hour"].max())
        span = days * 24
        earliest = cfg["mnv"]["min_baseline_days"] * 24
        offsets = [
            earliest + i * (last - span - earliest) // max(PLACEBOS_PER_BUILDING - 1, 1)
            for i in range(PLACEBOS_PER_BUILDING)
        ]
        for cp in offsets:
            if not _window_is_clean(meta_by_id[int(bid)], cp, cp + span):
                continue
            window = frame[frame["hour"] < cp + span]
            report = verifier.run(window, int(bid), cp)
            verdicts[report["verdict"]] = verdicts.get(report["verdict"], 0) + 1
            ran += 1
    # Gate refusals are not errors -- the pipeline declined to answer. Only runs
    # that produced a verdict can be right or wrong about it.
    answered = ran - verdicts.get("not_verifiable", 0)
    called = answered - verdicts.get("indistinguishable_from_noise", 0)
    return {
        "reporting_days": days,
        "clean_placebo_runs": ran,
        "answered": answered,
        "verdicts": verdicts,
        "false_call_rate": round(called / max(answered, 1), 3),
        "nominal_rate_at_90pct_envelope": 0.10,
    }


def power(cfg, meters, meta_by_id) -> dict:
    """Analytic minimum detectable saving per window, plus an applied-cut check."""
    verifier = SavingsVerifier(cfg)
    rows = []
    for days in WINDOWS:
        mdfs, confirmed, attempted = [], 0, 0
        for bid, frame in meters.groupby("building_id"):
            cp = changepoint_for(frame, days)
            base = verifier.run(frame, int(bid), cp)
            if base["savings"] is None:
                continue
            mdf = base["savings"]["min_detectable_fraction"]
            mdfs.append(mdf)
            cut = frame.copy()
            mask = cut["hour"] >= cp
            cut.loc[mask, "load_kwh"] = cut.loc[mask, "load_kwh"] * (1.0 - mdf * 1.5)
            attempted += 1
            if verifier.run(cut, int(bid), cp)["verdict"] == "verified_savings":
                confirmed += 1
        rows.append(
            {
                "reporting_days": days,
                "median_min_detectable_fraction": round(statistics.median(mdfs), 4),
                "max_min_detectable_fraction": round(max(mdfs), 4),
                "applied_cut_confirmed": f"{confirmed}/{attempted}",
            }
        )
    return {"windows": rows}


def autocorrelation(cfg, meters) -> dict:
    verifier = SavingsVerifier(cfg)
    rhos = []
    for bid, frame in meters.groupby("building_id"):
        report = verifier.run(frame, int(bid), changepoint_for(frame, 60))
        if report["baseline_model"]:
            rhos.append(report["baseline_model"]["residual_lag1_autocorr"])
    inflations = [round(((1 + r) / (1 - r)) ** 0.5, 3) for r in rhos]
    return {
        "median_residual_lag1_autocorr": round(statistics.median(rhos), 3),
        "median_uncertainty_inflation": round(statistics.median(inflations), 3),
        "max_uncertainty_inflation": max(inflations),
    }


def intervals(cfg, meters) -> dict:
    """How much wider the measured interval is than the independent-residual one.

    The gap is not a constant: the two agree closely over a short window and
    diverge as it lengthens, which is the whole point -- drift is what the
    closed form leaves out, and drift is what dominates a long window.
    """
    verifier = SavingsVerifier(cfg)
    rows = []
    for days in WINDOWS:
        ratios, exponents = [], []
        for bid, frame in meters.groupby("building_id"):
            savings = verifier.run(frame, int(bid), changepoint_for(frame, days))["savings"]
            if not savings:
                continue
            ratios.append(savings["uncertainty_kwh"] / savings["uncertainty_kwh_closed_form"])
            exponents.append(savings["error_growth_exponent"])
        rows.append(
            {
                "reporting_days": days,
                "median_width_vs_closed_form": round(statistics.median(ratios), 2),
                "width_range": [round(min(ratios), 2), round(max(ratios), 2)],
                "median_growth_exponent": round(statistics.median(exponents), 3),
                "exponent_range": [round(min(exponents), 3), round(max(exponents), 3)],
            }
        )
    return {"windows": rows}


def estimator() -> dict:
    """Why the scale is an RMS and not an empirical quantile.

    Pure independent noise, where the growth exponent is known to be exactly
    0.5. A high quantile of |window sum| needs many *independent* window sums
    to be unbiased, and long windows inside a finite residual block cannot
    supply them, so the quantile estimator saturates at the long end and the
    fitted exponent comes out low. The RMS has no such appetite for samples.
    """
    rng = np.random.default_rng(0)
    blocks = [rng.normal(0.0, 5.0, 4000) for _ in range(4)]

    def fit(scale_of) -> float:
        xs, ys = [], []
        for window in PROBE_WINDOWS:
            scale = scale_of(window)
            if scale and scale > 0:
                xs.append(math.log(window))
                ys.append(math.log(scale))
        return float(np.polyfit(np.asarray(xs), np.asarray(ys), 1)[0])

    def quantile_scale(window: int, q: float = 0.95) -> float | None:
        sums = []
        stride = max(window // 8, 1)
        for block in blocks:
            if len(block) < window * MAX_WINDOW_FRACTION_OF_BLOCK:
                continue
            cumulative = np.concatenate([[0.0], np.cumsum(block)])
            for start in range(0, len(block) - window + 1, stride):
                sums.append(abs(float(cumulative[start + window] - cumulative[start])))
        return float(np.quantile(sums, q)) if len(sums) >= MIN_SAMPLES else None

    return {
        "true_exponent": 0.5,
        "rms_exponent": round(fit(lambda w: window_sum_scale(blocks, w)), 3),
        "quantile_exponent": round(fit(quantile_scale), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["placebo", "power", "autocorr", "intervals", "estimator"],
        default=None,
    )
    parser.add_argument(
        "--basis",
        choices=["calibrated", "closed_form"],
        default=None,
        help="Override mnv.uncertainty_basis to compare the two intervals.",
    )
    args = parser.parse_args()
    cfg, meters, meta_by_id = _load()
    if args.basis:
        cfg = copy.deepcopy(cfg)
        cfg["mnv"]["uncertainty_basis"] = args.basis
    print(f"# uncertainty_basis = {cfg['mnv']['uncertainty_basis']}")

    if args.only in (None, "placebo"):
        for days in (14, 30, 60):
            print("placebo:", json.dumps(placebo(cfg, meters, meta_by_id, days)))
    if args.only in (None, "autocorr"):
        print("autocorr:", json.dumps(autocorrelation(cfg, meters)))
    if args.only in (None, "estimator"):
        print("estimator:", json.dumps(estimator()))
    if args.only in (None, "intervals"):
        print("intervals:", json.dumps(intervals(cfg, meters), indent=1))
    if args.only in (None, "power"):
        print("power:", json.dumps(power(cfg, meters, meta_by_id), indent=1))


if __name__ == "__main__":
    main()
