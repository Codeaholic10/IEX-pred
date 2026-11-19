from dataclasses import dataclass, field
from datetime import date, timedelta

import polars as pl
import pytest

from src.backtest import rolling
from src.backtest.metrics import score
from src.features.build import build_features
from src.models.naive import NaiveForecaster
from tests.test_leakage import START, _synthetic_dataset


@dataclass
class SpyModel:
    """Records what it was trained on; predicts a constant."""
    name: str = "spy"
    seen: list = field(default_factory=list)

    def fit(self, train):
        self.seen.append(train["delivery_date"].max())

    def predict(self, rows):
        return pl.DataFrame({c: [1.0] * rows.height for c in ("p10", "p50", "p90")})


def test_backtest_never_trains_on_the_forecast_window():
    feats = build_features(_synthetic_dataset())
    spy = SpyModel()
    preds = rolling.run(spy, feats, feats, date(2024, 4, 1), date(2024, 4, 14))
    assert spy.seen == [date(2024, 3, 31)]
    assert preds["delivery_date"].min() == date(2024, 4, 1)
    assert preds.height == 14 * 96


def test_day_before_baseline_predicts_yesterdays_price():
    df = _synthetic_dataset()
    feats = build_features(df)
    preds = rolling.run(NaiveForecaster("day_before", "price_lag1d"), feats, feats, date(2024, 4, 1), date(2024, 4, 3))
    day = date(2024, 4, 2)
    got = preds.filter(pl.col("delivery_date") == day).sort("block")["p50"]
    want = df.filter(pl.col("delivery_date") == day - timedelta(days=1)).sort("block")["mcp_rs_mwh"]
    assert got.to_list() == pytest.approx(want.to_list())
    assert (preds["p10"] <= preds["p50"]).all() and (preds["p50"] <= preds["p90"]).all()


def test_score_on_a_perfect_forecast():
    d = date(2024, 1, 1)
    preds = pl.DataFrame({
        "delivery_date": [d, d], "hour": [10, 19], "y": [3000.0, 10000.0],
        "p10": [2500.0, 9000.0], "p50": [3000.0, 10000.0], "p90": [3500.0, 10000.0],
        "price_cap_rs_mwh": [10000.0, 10000.0],
    })
    s = score(preds)
    assert s["mae"] == 0 and s["rmse"] == 0 and s["mae_peak"] == 0 and s["mae_cap_blocks"] == 0
    assert s["coverage_80"] == 1.0 and s["daily_spread_mae"] == 0
    # P10 loss: 0.1*500 and 0.1*1000 -> mean 75. P90 loss: 0.1*500 and 0 -> mean 25. P50: 0.
    assert s["pinball"] == pytest.approx((75 + 0 + 25) / 3)
