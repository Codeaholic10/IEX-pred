import json
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from src.agent import tools
from src.export import to_json
from src.features.build import MARKET_COLS
from src.live import daily
from src.models.lgbm import LGBMQuantile
from tests.test_leakage import N_DAYS, START, _synthetic_dataset

DAY = START + timedelta(days=N_DAYS - 1)  # the last synthetic day plays "tomorrow"


def _prices_and_weather():
    ds = _synthetic_dataset()
    prices = ds.select("ts", "delivery_date", *MARKET_COLS)
    wx = ds.select("ts", *[c for c in ds.columns if c.split("_")[0] in {"temp", "rh", "precip", "cloud", "ghi", "wind10", "wind100"}])
    live = wx.filter(pl.col("ts").dt.date() == DAY).select("ts", *[c for c in wx.columns if c.endswith("_d1")])
    return prices, wx, live.with_columns(pl.lit(99.0).alias("temp_c_delhi_d1"))


def test_tomorrow_gets_empty_market_rows_and_the_live_weather():
    prices, wx, live = _prices_and_weather()
    ds = daily.with_tomorrow(prices, wx, live, DAY)  # prices for DAY exist but must be dropped
    day = ds.filter(pl.col("delivery_date") == DAY)
    assert day.height == 96 and ds["delivery_date"].max() == DAY
    assert day.select(pl.col(MARKET_COLS).null_count()).row(0) == (96,) * len(MARKET_COLS)
    assert (day["temp_c_delhi_d1"] == 99.0).all()
    assert day["block"].to_list() == list(range(1, 97)) and day["price_cap_rs_mwh"].null_count() == 0
    before = ds.filter(pl.col("delivery_date") < DAY)
    assert before["mcp_rs_mwh"].null_count() == 0


def test_tomorrow_needs_all_of_todays_prices():
    prices, wx, live = _prices_and_weather()
    gappy = prices.filter(~((pl.col("delivery_date") == DAY - timedelta(days=1)) & (pl.col("ts").dt.hour() == 23)))
    with pytest.raises(RuntimeError, match="incomplete"):
        daily.with_tomorrow(gappy, wx, live, DAY)


@pytest.fixture(scope="module")
def live_day():
    prices, wx, live = _prices_and_weather()
    ds = daily.with_tomorrow(prices, wx, live, DAY)
    small = LGBMQuantile(n_estimators=20, params={"min_data_in_leaf": 20, "num_threads": 1})
    return ds, tools.prepare(DAY, ds, model=small)


def test_log_replaces_a_rerun_day_and_scores_days_that_have_cleared(tmp_path, live_day):
    ds, d = live_day
    path = tmp_path / "forecasts.csv"
    when = datetime(2026, 12, 5, 3, 30, tzinfo=UTC)
    daily.update_log(path, d, when)
    log = daily.update_log(path, d, when)  # a rerun replaces, not duplicates
    assert log.height == 96 and log["made_at"].unique().to_list() == ["2026-12-05T03:30Z"]

    # Pretend the day before DAY was forecast perfectly: MAE 0, coverage 1.
    prev = DAY - timedelta(days=1)
    actual = ds.filter(pl.col("delivery_date") == prev).select(
        pl.col("block").cast(pl.Int64), pl.col("mcp_rs_mwh").alias("p50"))
    perfect = actual.with_columns(pl.lit(prev).alias("delivery_date"), pl.col("block").cast(pl.Int64).alias("hour"),
                                  (pl.col("p50") - 1).alias("p10"), (pl.col("p50") + 1).alias("p90"),
                                  pl.lit("x").alias("made_at")).select(log.columns)
    scored = daily.score_log(pl.concat([perfect, log]), ds)
    assert scored["delivery_date"].to_list() == [prev]  # DAY has no prices yet
    assert scored["mae"].item() == 0 and scored["coverage"].item() == 1
    assert scored["mae_day_before"].item() > 0


def test_json_files_are_plain_and_complete(tmp_path, live_day):
    ds, d = live_day
    when = datetime(2026, 12, 5, 3, 30, tzinfo=UTC)
    log = daily.update_log(tmp_path / "forecasts.csv", d, when)
    to_json.write_all(tmp_path, d, "line 1\nline 2", ds, daily.score_log(log, ds), when)
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["delivery_date"] == DAY.isoformat() and latest["made_at"] == "2026-12-05T03:30Z"
    assert len(latest["blocks"]) == 96 and len(latest["hours"]) == 24 and latest["brief"] == ["line 1", "line 2"]
    assert latest["blocks"][0]["time"] == "00:00" and latest["blocks"][-1]["time"] == "23:45"
    assert all(b["yesterday"] is not None for b in latest["blocks"])
    track = json.loads((tmp_path / "track.json").read_text())
    assert track["first_day"] == DAY.isoformat() and track["days"] == [] and track["last"] is None
    backtest = json.loads((tmp_path / "backtest.json").read_text())
    assert {r["period"] for r in backtest["leaderboard"]} == {"val", "test"}
    assert {r["period"] for r in backtest["signals"]} == {"val", "test"}


def test_clean_rounds_floats_and_writes_dates():
    assert to_json.clean({"a": 0.75712, "b": float("nan"), "c": [date(2026, 12, 5)],
                          "d": datetime(2026, 12, 5, 3, 30, tzinfo=UTC)}) == {
        "a": 0.757, "b": None, "c": ["2026-12-05"], "d": "2026-12-05T03:30Z"}
    assert to_json.block_time(1) == "00:00" and to_json.block_time(96) == "23:45"
