from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.backtest.significance import compare, daily_losses, default_lag, dm_test, long_run_variance


def test_identical_losses_give_no_difference():
    loss = np.array([3.0, 5.0, 4.0, 6.0, 2.0])
    r = dm_test(loss, loss)
    assert r["dm_stat"] == 0.0
    assert r["p_value"] == pytest.approx(1.0)


def test_clearly_better_model_is_significant_and_negative():
    rng = np.random.default_rng(0)
    base = rng.gamma(4.0, 100.0, size=365)
    r = dm_test(base * 0.8, base + rng.normal(0, 5, size=365))
    assert r["dm_stat"] < 0
    assert r["p_value"] < 0.001


def test_pure_noise_difference_is_not_significant():
    rng = np.random.default_rng(1)
    base = rng.gamma(4.0, 100.0, size=365)
    r = dm_test(base + rng.normal(0, 20, 365), base + rng.normal(0, 20, 365))
    assert r["p_value"] > 0.05


def test_zero_lag_variance_is_the_plain_variance():
    d = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
    assert long_run_variance(d, 0) == pytest.approx(d.var())


def test_positive_autocorrelation_widens_the_variance():
    rng = np.random.default_rng(2)
    e = rng.normal(size=400)
    d = np.convolve(e, np.ones(5), mode="valid")  # strongly autocorrelated
    assert long_run_variance(d, default_lag(len(d))) > long_run_variance(d, 0)


def test_too_few_days_is_refused():
    with pytest.raises(ValueError):
        dm_test(np.array([1.0, 2.0]), np.array([1.0, 1.0]))


def _preds(errors_by_day: list[list[float]]) -> pl.DataFrame:
    rows = []
    for i, errs in enumerate(errors_by_day):
        for h, e in enumerate(errs):
            rows.append({"delivery_date": date(2025, 1, 1) + timedelta(days=i), "hour": h,
                         "y": 100.0, "p50": 100.0 + e})
    return pl.DataFrame(rows)


def test_daily_losses_average_absolute_errors_per_day():
    out = daily_losses(_preds([[10, -30], [0, 4]]))
    assert out["loss"].to_list() == [20.0, 2.0]


def test_daily_losses_can_keep_only_some_hours():
    out = daily_losses(_preds([[10, -30], [0, 4]]), hours=[1])
    assert out["loss"].to_list() == [30.0, 4.0]


def test_compare_uses_only_days_both_models_forecast():
    a = _preds([[1, 1], [2, 2], [3, 3], [4, 4]])
    b = _preds([[2, 2], [3, 3], [5, 5]])
    r = compare(a, b)
    assert r["days"] == 3
    assert r["loss_a"] == pytest.approx(2.0)
    assert r["loss_b"] == pytest.approx(10 / 3)
