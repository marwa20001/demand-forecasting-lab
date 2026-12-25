"""Rolling-origin backtesting and accuracy metrics.

A single train/test split gives one noisy number. Rolling origin refits the
model at several cut-off points and averages the errors, which is closer to
how a forecast is used month after month.
"""

from __future__ import annotations

import copy

import numpy as np


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mape(y, f):
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.mean(np.abs((y - f) / y)) * 100)


def mase(y, f, train, period: int):
    """Mean absolute scaled error: MAE relative to in-sample seasonal naive."""
    train = np.asarray(train, float)
    scale = np.mean(np.abs(train[period:] - train[:-period]))
    return mae(y, f) / scale


def rolling_origin(model, y, horizon: int, n_origins: int, period: int):
    """Refit ``model`` at ``n_origins`` cut-offs, each followed by ``horizon`` values.

    Returns per-origin metrics and the stacked forecast errors by step ahead.
    """
    y = np.asarray(y, dtype=float)
    first = len(y) - horizon - (n_origins - 1)
    if first < 2 * period:
        raise ValueError("not enough history for this many origins")
    rows, errors = [], []
    for k in range(n_origins):
        cut = first + k
        train, test = y[:cut], y[cut : cut + horizon]
        m = copy.deepcopy(model).fit(train)
        fc = m.predict(horizon)
        rows.append({"cutoff": cut, "mae": mae(test, fc), "rmse": rmse(test, fc),
                     "mape": mape(test, fc), "mase": mase(test, fc, train, period)})
        errors.append(test - fc)
    summary = {k: float(np.mean([r[k] for r in rows])) for k in ("mae", "rmse", "mape", "mase")}
    return summary, rows, np.array(errors)


def interval_coverage(errors_calib, errors_eval, level: float = 0.8) -> float:
    """Empirical coverage of intervals built from calibration-error quantiles, per step."""
    lo = np.quantile(errors_calib, (1 - level) / 2, axis=0)
    hi = np.quantile(errors_calib, 1 - (1 - level) / 2, axis=0)
    inside = (errors_eval >= lo) & (errors_eval <= hi)
    return float(inside.mean())
