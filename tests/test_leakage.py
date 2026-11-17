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
