"""How wide the savings interval really has to be.

The textbook expression for the uncertainty on avoided energy treats the
baseline model's hourly residuals as independent zero-mean noise, so the
standard error of their sum over `m` hours grows as `sqrt(m)`. On this
portfolio that is optimistic, and the error compounds with window length:

    uv run python scripts/mnv_power.py --only intervals

puts the honest interval at a median 2.0x the closed form over a 14-day
reporting period, 3.0x over 30 days and 6.1x over 60. The consequence shows up
in the placebo experiment, which plants a changepoint where nothing happened.
Against a nominal 10% envelope:

    uv run python scripts/mnv_power.py --only placebo                      # 0.128 / 0.227 / 0.265
    uv run python scripts/mnv_power.py --only placebo --basis closed_form  # 0.255 / 0.318 / 0.353

(false-call rate at 14 / 30 / 60 reporting days). Neither is perfectly
calibrated -- a synthetic portfolio with planted waste is not a stationary
noise process -- but the closed form is wrong by more, and wrong in the
direction that certifies savings nobody made.

The reason is that a baseline model does not merely scatter, it *drifts* --
its error over a January week is not the negative of its error over a February
week. Drift makes the error of a window sum grow closer to `m` than to
`sqrt(m)`. Rather than assume either exponent, this module measures it: the
root-mean-square of out-of-sample window sums is computed at several window
lengths, a power law is fitted to it, and that law is evaluated at the window
actually being reported. Measured exponents on this portfolio run 0.47-0.96
(`--only intervals`), and the fitted value is published alongside the interval,
because an exponent near 1.0 is itself the diagnosis: it says the error will
never average out and a longer reporting period will not help.

RMS about zero rather than an empirical high quantile: the quantile needs many
*independent* window sums to be unbiased, and long windows inside a finite
residual block cannot supply them, so it saturates at the long end and biases
the exponent low. On pure noise whose exponent is exactly 0.5, RMS recovers
0.5 and the quantile version 0.468 (`--only estimator`).
"""

from __future__ import annotations

import math

import numpy as np

#: Window lengths (hours) at which the error scale is sampled.
PROBE_WINDOWS = (24, 48, 96, 168, 336, 672, 1344, 2688)
MIN_PROBES = 3
#: Distinct window sums needed before their RMS means anything.
MIN_SAMPLES = 16
#: A probe window longer than a third of a block leaves too few sums to fit.
MAX_WINDOW_FRACTION_OF_BLOCK = 3


def window_sum_scale(blocks: list[np.ndarray], window: int) -> float | None:
    """RMS of the residual sum over sliding windows of `window` hours.

    Taken about zero, not about the pooled mean: a baseline model that sits
    systematically high over a whole block is exactly the failure this is
    meant to price in, and centring would subtract it away.
    """
    sums: list[float] = []
    stride = max(window // 8, 1)
    for block in blocks:
        if len(block) < window * MAX_WINDOW_FRACTION_OF_BLOCK:
            continue
        cumulative = np.concatenate([[0.0], np.cumsum(block)])
        for start in range(0, len(block) - window + 1, stride):
            sums.append(float(cumulative[start + window] - cumulative[start]))
    if len(sums) < MIN_SAMPLES:
        return None
    return float(np.sqrt(np.mean(np.square(sums))))


def fit_growth_law(blocks: list[np.ndarray]) -> tuple[float, float] | None:
    """Least-squares fit of log(scale) = a + b*log(window).

    Returns (a, b), where b is the growth exponent: 0.5 is the independent
    residual assumption, 1.0 means the error is pure drift and never averages
    out no matter how long the meter runs.
    """
    xs, ys = [], []
    for window in PROBE_WINDOWS:
        scale = window_sum_scale(blocks, window)
        if scale and scale > 0:
            xs.append(math.log(window))
            ys.append(math.log(scale))
    if len(xs) < MIN_PROBES:
        return None
    slope, intercept = np.polyfit(np.asarray(xs), np.asarray(ys), 1)
    return float(intercept), float(slope)


def calibrated_uncertainty(
    blocks: list[np.ndarray], hours: int, critical_value: float
) -> dict[str, float] | None:
    """Interval on a sum of `hours` residuals, at the given critical value."""
    law = fit_growth_law(blocks)
    if law is None:
        return None
    intercept, slope = law
    scale = math.exp(intercept + slope * math.log(max(hours, 1)))
    return {"uncertainty_kwh": critical_value * scale, "growth_exponent": round(slope, 3)}
