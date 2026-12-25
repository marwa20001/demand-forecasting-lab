"""Forecasting models with one interface: ``fit(y)`` then ``predict(h)``.

``y`` is a 1-D numpy array of past values; ``predict`` returns the next ``h``.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


class Naive:
    name = "Naive"

    def fit(self, y):
        self.last_ = float(y[-1])
        return self

    def predict(self, h):
        return np.full(h, self.last_)


class SeasonalNaive:
    def __init__(self, period: int):
        self.period = period
        self.name = f"Seasonal naive (m={period})"

    def fit(self, y):
        if len(y) < self.period:
            raise ValueError("series shorter than one season")
        self.season_ = np.asarray(y[-self.period:], dtype=float)
        return self

    def predict(self, h):
        return np.resize(self.season_, h)


class Drift:
    name = "Drift"

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.last_ = y[-1]
        self.slope_ = (y[-1] - y[0]) / (len(y) - 1) if len(y) > 1 else 0.0
        return self

    def predict(self, h):
        return self.last_ + self.slope_ * np.arange(1, h + 1)


class HoltWinters:
    """Holt-Winters exponential smoothing (statsmodels), damped additive trend."""

    def __init__(self, period: int, seasonal: str = "mul"):
        self.period, self.seasonal = period, seasonal
        self.name = f"Holt-Winters ({'multiplicative' if seasonal == 'mul' else 'additive'} season)"

    def fit(self, y):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = ExponentialSmoothing(
                np.asarray(y, dtype=float), trend="add", damped_trend=True,
                seasonal=self.seasonal, seasonal_periods=self.period,
            ).fit(optimized=True)
        return self

    def predict(self, h):
        return np.asarray(self.model_.forecast(h))


class LagRegression:
    """Direct regression on lags with log transform and seasonal-difference target.

    Features: the last ``n_lags`` log values and month-of-season dummies.
    Forecasts are produced recursively, feeding predictions back as lags.
    """

    def __init__(self, period: int, n_lags: int | None = None, estimator: str = "ridge"):
        self.period = period
        self.n_lags = n_lags or period + 1
        self.estimator = estimator
        self.name = "Lag regression (" + ("ridge" if estimator == "ridge" else "gradient boosting") + ")"

    def _features(self, hist, t):
        lags = hist[t - self.n_lags : t][::-1]
        season = np.zeros(self.period)
        season[t % self.period] = 1
        return np.concatenate([lags - hist[t - 1], season])  # lags relative to the latest level

    def fit(self, y):
        y = np.log(np.asarray(y, dtype=float))
        if len(y) <= self.n_lags + 2:
            raise ValueError("series too short for the chosen number of lags")
        X = np.array([self._features(y, t) for t in range(self.n_lags, len(y))])
        target = y[self.n_lags:] - y[self.n_lags - 1 : -1]  # one-step log change
        if self.estimator == "ridge":
            self.model_ = Ridge(alpha=1.0)
        else:
            self.model_ = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)
        self.model_.fit(X, target)
        self.hist_ = y.copy()
        return self

    def predict(self, h):
        hist = list(self.hist_)
        for _ in range(h):
            arr = np.array(hist)
            step = self.model_.predict(self._features(arr, len(arr))[None, :])[0]
            hist.append(arr[-1] + step)
        return np.exp(np.array(hist[-h:]))


def default_models(period: int) -> list:
    return [
        Naive(), SeasonalNaive(period), Drift(),
        HoltWinters(period, "add"), HoltWinters(period, "mul"),
        LagRegression(period, estimator="ridge"), LagRegression(period, estimator="gbm"),
    ]
