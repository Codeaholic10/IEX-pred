"""Leakage tests: a forecast for day D may only use market data up to day D-1.

The approach: build a small synthetic dataset, scramble every market column from
day D onward, rebuild the features, and check that day D's feature rows are
identical. If any feature secretly reads day D's prices, bids or volumes, it changes.
"""

from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.features.build import MARKET_COLS, TARGET, build_features, feature_columns
from src.features.calendar import add_calendar
from src.ingest import weather

N_DAYS = 45
START = date(2024, 3, 1)


def _synthetic_dataset(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = N_DAYS * 96
    t0 = datetime.combine(START, datetime.min.time())
    ts = [t0 + timedelta(minutes=15 * i) for i in range(n)]
    data = {
        "ts": ts,
        "delivery_date": [t.date() for t in ts],
        "mcp_rs_mwh": rng.uniform(1000, 10000, n),
        "purchase_bid_mw": rng.uniform(5000, 20000, n),
        "sell_bid_mw": rng.uniform(5000, 20000, n),
        "mcv_mw": rng.uniform(3000, 9000, n),
        "final_scheduled_volume_mw": rng.uniform(3000, 9000, n),
        "congestion": rng.random(n) > 0.9,
    }
    for source in weather.SOURCES:
        tag = "" if source == "hist" else f"_{source}"
        for site in weather.LOCATIONS:
            for var in weather.VARIABLES.values():
                data[f"{var}_{site}{tag}"] = rng.uniform(0, 40, n)
    return add_calendar(pl.DataFrame(data))


def _scramble_from(df: pl.DataFrame, day: date, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    later = pl.col("delivery_date") >= day
    out = df
    for col in MARKET_COLS:
        if df.schema[col] == pl.Boolean:
            noise = pl.Series(rng.random(df.height) > 0.5)
        else:
            noise = pl.Series(rng.uniform(0, 20000, df.height))
        out = out.with_columns(pl.when(later).then(noise).otherwise(pl.col(col)).alias(col))
    return out


@pytest.mark.parametrize("wx", ["hist", "d1"])
def test_day_d_features_ignore_day_d_market_data(wx):
    df = _synthetic_dataset()
    day = START + timedelta(days=35)
    before = build_features(df, wx).filter(pl.col("delivery_date") == day)
    after = build_features(_scramble_from(df, day), wx).filter(pl.col("delivery_date") == day)

    cols = feature_columns(before)
    assert before.height == 96
    changed = [c for c in cols if not before[c].equals(after[c])]
    assert changed == [], f"features that read day-D market data: {changed}"
    # The target itself must change, or the scramble did nothing.
    assert not before[TARGET].equals(after[TARGET])


def test_no_market_column_is_used_unlagged():
    feats = build_features(_synthetic_dataset())
    assert not set(MARKET_COLS) & set(feature_columns(feats))


def test_price_lag1d_is_previous_day_same_block():
    df = _synthetic_dataset()
    feats = build_features(df)
    day = START + timedelta(days=30)
    lag = feats.filter(pl.col("delivery_date") == day).sort("block")["price_lag1d"]
    prev = df.filter(pl.col("delivery_date") == day - timedelta(days=1)).sort("block")["mcp_rs_mwh"]
    assert lag.to_list() == prev.to_list()


def test_missing_day_is_rejected():
    df = _synthetic_dataset().filter(pl.col("delivery_date") != START + timedelta(days=10))
    with pytest.raises(ValueError, match="missing days"):
        build_features(df)


def _synthetic_news(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    days = [START - timedelta(days=100) + timedelta(days=i) for i in range(100 + N_DAYS)]
    data = {"news_date": days}
    for topic in ("shortage", "heat"):
        data[f"{topic}_share"] = rng.uniform(0, 5, len(days))
        data[f"{topic}_count"] = rng.integers(0, 50, len(days)).astype(float)
    return pl.DataFrame(data)


def _scramble_news_from(news: pl.DataFrame, day: date) -> pl.DataFrame:
    rng = np.random.default_rng(3)
    later = pl.col("news_date") >= day
    return news.with_columns(
        pl.when(later).then(pl.Series(rng.uniform(0, 50, news.height))).otherwise(pl.col(c)).alias(c)
        for c in news.columns if c != "news_date"
    )


def test_day_d_features_use_news_only_up_to_utc_day_d_minus_2():
    df, news = _synthetic_dataset(), _synthetic_news()
    day = START + timedelta(days=35)
    base = build_features(df, news=news).filter(pl.col("delivery_date") == day)
    news_cols = [c for c in base.columns if c.startswith("news_")]
    assert news_cols and base.select(news_cols).null_count().sum_horizontal().item() == 0

    # News from UTC day D-1 onward is not available when bids for D close: no effect.
    late = build_features(df, news=_scramble_news_from(news, day - timedelta(days=1))).filter(pl.col("delivery_date") == day)
    assert all(base[c].equals(late[c]) for c in news_cols)
    # News from UTC day D-2 is available, and is used.
    early = build_features(df, news=_scramble_news_from(news, day - timedelta(days=2))).filter(pl.col("delivery_date") == day)
    assert not all(base[c].equals(early[c]) for c in news_cols)
