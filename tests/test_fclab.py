import numpy as np
import pytest

from fclab.backtest import interval_coverage, mae, mape, mase, rmse, rolling_origin
from fclab.models import Drift, HoltWinters, LagRegression, Naive, SeasonalNaive, default_models


def seasonal_series(n=96, period=12, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (100 + 0.8 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / period)) + rng.normal(0, 1.5, n)


def test_metrics():
    assert mae([1, 2], [2, 4]) == 1.5
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)
    train = np.array([1, 2, 3, 4, 5, 6.0])
    assert mase([7, 8], [7, 8], train, 1) == 0


def test_baselines():
    y = np.array([1.0, 2, 3, 4, 5, 6])
    assert Naive().fit(y).predict(3).tolist() == [6, 6, 6]
    assert SeasonalNaive(3).fit(y).predict(5).tolist() == [4, 5, 6, 4, 5]
    assert Drift().fit(y).predict(2).tolist() == [7, 8]
    with pytest.raises(ValueError):
        SeasonalNaive(12).fit(y)


@pytest.mark.parametrize("model", [HoltWinters(12, "add"), HoltWinters(12, "mul"),
                                   LagRegression(12), LagRegression(12, estimator="gbm")])
def test_seasonal_models_beat_naive(model):
    y = seasonal_series()
    train, test = y[:-12], y[-12:]
    assert mae(test, model.fit(train).predict(12)) < mae(test, Naive().fit(train).predict(12))


def test_rolling_origin_uses_only_past():
    class Spy:
        seen = []

        def fit(self, y):
            Spy.seen.append(len(y))
            self.last = y[-1]
            return self

        def predict(self, h):
            return np.full(h, self.last)

    y = seasonal_series(60)
    summary, rows, errors = rolling_origin(Spy(), y, horizon=6, n_origins=4, period=12)
    assert Spy.seen == [51, 52, 53, 54]
    assert errors.shape == (4, 6) and len(rows) == 4 and summary["mae"] > 0
    with pytest.raises(ValueError):
        rolling_origin(Spy(), y[:20], horizon=6, n_origins=4, period=12)


def test_interval_coverage():
    rng = np.random.default_rng(1)
    calib, ev = rng.normal(size=(500, 3)), rng.normal(size=(500, 3))
    assert interval_coverage(calib, ev, 0.8) == pytest.approx(0.8, abs=0.05)


def test_default_models_have_names():
    assert len({m.name for m in default_models(12)}) == 7
