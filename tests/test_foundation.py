import os
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src import local_cache
from src.models import foundation
from src.models.kronos_run import candles, stamps

START = date(2025, 1, 1)
DAYS = 10


@pytest.fixture
def market() -> pl.DataFrame:
    t0 = datetime.combine(START, datetime.min.time())
    ts = [t0 + timedelta(minutes=15 * i) for i in range(DAYS * 96)]
    return pl.DataFrame({
        "ts": ts,
        "delivery_date": [t.date() for t in ts],
        "block": [i % 96 + 1 for i in range(len(ts))],
        "hour": [t.hour for t in ts],
        "price_cap_rs_mwh": [10_000.0] * len(ts),
        "y": [float(i) for i in range(len(ts))],  # price = row number, easy to trace
        "mcv_mw": [5000.0] * len(ts),
    })


def test_context_ends_at_the_last_block_of_the_previous_day(market):
    day = START + timedelta(days=5)
    ctx = market[foundation.context_window(market, day, 3 * 96)]
    assert ctx.height == 3 * 96
    assert ctx["ts"].max() == datetime.combine(day - timedelta(days=1), datetime.min.time()) + timedelta(hours=23, minutes=45)
    assert ctx["delivery_date"].max() < day  # nothing from the forecast day


def test_context_needs_enough_history(market):
    with pytest.raises(ValueError, match="not enough history"):
        foundation.context_window(market, START + timedelta(days=1), 2 * 96)


def test_assemble_lines_up_forecasts_with_their_blocks(market):
    days = [START + timedelta(days=7), START + timedelta(days=8)]
    p50 = np.array([[1000.0 + b for b in range(96)], [2000.0 + b for b in range(96)]])
    out = foundation.assemble(market, days, p50 - 10, p50, p50 + 10)
    assert out.height == 2 * 96
    row = out.filter((pl.col("delivery_date") == days[1]) & (pl.col("block") == 5)).row(0, named=True)
    assert row["p50"] == 2004.0 and row["p10"] == 1994.0 and row["p90"] == 2014.0
    assert row["y"] == (8 * 96 + 4)  # the actual price of that block


def test_kronos_candles_open_at_the_previous_close(market):
    c = candles(market)
    assert c.shape == (len(market), 6)
    opens, highs, lows, closes = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    assert np.allclose(opens[1:], closes[:-1])
    assert (highs >= np.maximum(opens, closes)).all() and (lows <= np.minimum(opens, closes)).all()
    s = stamps(market)
    assert s.shape == (len(market), 5)
    assert s[0].tolist() == [0, 0, 2, 1, 1]  # 00:00, Wednesday (Mon=0), 1 January


def test_temp_files_and_caches_stay_inside_the_project():
    project = Path(__file__).resolve().parents[1]
    assert local_cache.CACHE == project / ".cache"
    assert Path(tempfile.gettempdir()) == local_cache.TMP
    assert os.environ["TMP"] == os.environ["TEMP"] == str(local_cache.TMP)
    assert all(v in os.environ for v in local_cache.CACHE_VARS)
