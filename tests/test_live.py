import json
from datetime import UTC, date, datetime, time, timedelta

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


def _at(day: date, hour: int, minute: int = 0) -> datetime:
    """An IST wall-clock time as an aware UTC datetime."""
    return (datetime.combine(day, time(hour, minute)) - daily.IST).replace(tzinfo=UTC)


def test_bids_close_at_noon_ist_the_day_before():
    assert daily.deadline(date(2026, 12, 8)) == datetime(2026, 12, 7, 6, 30, tzinfo=UTC)


@pytest.mark.parametrize("hour, minute, latest_prices, want", [
    (1, 0, date(2026, 12, 7), date(2026, 12, 8)),     # night: tomorrow's bids are open
    (10, 59, date(2026, 12, 7), date(2026, 12, 8)),   # last start with an hour to spare
    (11, 30, date(2026, 12, 7), None),                # too close to noon; tomorrow's prices not out
    (16, 0, date(2026, 12, 8), date(2026, 12, 9)),    # afternoon: tomorrow's prices are out
    (16, 0, date(2026, 12, 7), None),                 # afternoon, prices published late
    (9, 0, date(2026, 12, 6), None),                  # today's prices missing
])
def test_target_is_the_next_day_still_open_for_bids(hour, minute, latest_prices, want):
    assert daily.target_day(_at(date(2026, 12, 7), hour, minute), latest_prices) == want


def test_last_full_day_needs_all_96_blocks():
    d1, d2 = date(2026, 12, 6), date(2026, 12, 7)
    prices = pl.DataFrame({"delivery_date": [d1] * 96 + [d2] * 40})
    assert daily.last_full_day(prices) == d1


def test_on_time_forecast_replaces_an_earlier_one_but_a_late_one_never_does(tmp_path, live_day):
    _, d = live_day
    path, eve = tmp_path / "forecasts.csv", DAY - timedelta(days=1)
    early, later, late = _at(eve, 8), _at(eve, 10, 30), _at(eve, 13)
    log, kept = daily.update_log(path, d, early)
    assert kept and log.height == 96 and log["on_time"].all()
    log, kept = daily.update_log(path, d, later)  # fresher, still before noon: replaces
    assert kept and log.height == 96 and log["made_at"].unique().to_list() == [later.strftime(daily.STAMP)]
    log, kept = daily.update_log(path, d, late)  # after noon: the on-time one stays
    assert not kept and log["made_at"].unique().to_list() == [later.strftime(daily.STAMP)]
    assert daily.read_log(path)["on_time"].all()


def test_a_late_forecast_is_logged_when_there_is_no_on_time_one(tmp_path, live_day):
    _, d = live_day
    log, kept = daily.update_log(tmp_path / "forecasts.csv", d, _at(DAY - timedelta(days=1), 13))
    assert kept and not log["on_time"].any()


def test_old_logs_get_on_time_from_when_they_were_made(tmp_path):
    path = tmp_path / "forecasts.csv"
    path.write_text("delivery_date,block,hour,p10,p50,p90,made_at\n"
                    "2026-12-06,1,0,1.0,2.0,3.0,2026-12-05T06:30Z\n"   # 12:00 IST on the day before: on time
                    "2026-12-08,1,0,1.0,2.0,3.0,2026-12-07T14:07Z\n")  # 19:37 IST: late
    assert daily.read_log(path)["on_time"].to_list() == [True, False]


def test_scores_days_that_have_cleared(tmp_path, live_day):
    ds, d = live_day
    log, _ = daily.update_log(tmp_path / "forecasts.csv", d, _at(DAY - timedelta(days=1), 9))
    # Pretend the day before DAY was forecast perfectly: MAE 0, coverage 1.
    prev = DAY - timedelta(days=1)
    actual = ds.filter(pl.col("delivery_date") == prev).select(
        pl.col("block").cast(pl.Int64), pl.col("mcp_rs_mwh").alias("p50"))
    perfect = actual.with_columns(pl.lit(prev).alias("delivery_date"), pl.col("block").cast(pl.Int64).alias("hour"),
                                  (pl.col("p50") - 1).alias("p10"), (pl.col("p50") + 1).alias("p90"),
                                  pl.lit("x").alias("made_at"), pl.lit(True).alias("on_time")).select(log.columns)
    scored = daily.score_log(pl.concat([perfect, log]), ds)
    assert scored["delivery_date"].to_list() == [prev]  # DAY has no prices yet
    assert scored["mae"].item() == 0 and scored["coverage"].item() == 1 and scored["on_time"].item()
    assert scored["mae_day_before"].item() > 0


def test_track_summary_counts_on_time_days_only():
    d1, d2 = date(2026, 12, 6), date(2026, 12, 8)
    scored = pl.DataFrame({"delivery_date": [d1, d2], "mae": [100.0, 900.0], "mae_day_before": [200.0, 1000.0],
                           "coverage": [0.8, 0.5], "on_time": [True, False]})
    log = pl.DataFrame({"delivery_date": [d2, d2], "block": [1, 2], "hour": [0, 0], "p10": [1.0, 1.0],
                        "p50": [2.0, 2.0], "p90": [3.0, 3.0], "made_at": ["x", "x"], "on_time": [False, False]})
    dataset = pl.DataFrame({"delivery_date": [d2, d2], "block": [1, 2], "mcp_rs_mwh": [2.0, 2.5]})
    t = to_json.track(log, scored, dataset)
    assert t["summary"]["days"] == 1 and t["summary"]["late_days"] == 1 and t["summary"]["mae"] == 100
    assert [x["on_time"] for x in t["days"]] == [True, False]
    assert t["last"]["date"] == d2 and t["last"]["on_time"] is False and len(t["last"]["blocks"]) == 2


def test_json_files_are_plain_and_complete(tmp_path, live_day):
    ds, d = live_day
    when = _at(DAY - timedelta(days=1), 9)
    log, _ = daily.update_log(tmp_path / "forecasts.csv", d, when)
    to_json.write_all(tmp_path, d, "line 1\nline 2", ds, log, daily.score_log(log, ds), when, daily.deadline(DAY))
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["delivery_date"] == DAY.isoformat() and latest["made_at"] == when.strftime(daily.STAMP)
    assert latest["on_time"] is True and latest["deadline"] == daily.deadline(DAY).strftime(daily.STAMP)
    assert len(latest["blocks"]) == 96 and len(latest["hours"]) == 24 and latest["brief"] == ["line 1", "line 2"]
    assert latest["blocks"][0]["time"] == "00:00" and latest["blocks"][-1]["time"] == "23:45"
    assert all(b["yesterday"] is not None for b in latest["blocks"])
    track = json.loads((tmp_path / "track.json").read_text())
    assert track["first_day"] == DAY.isoformat() and track["days"] == [] and track["last"] is None
    backtest = json.loads((tmp_path / "backtest.json").read_text())
    assert {r["period"] for r in backtest["leaderboard"]} == {"val", "test"}
    assert {r["period"] for r in backtest["signals"]} == {"val", "test"}


def test_without_a_kept_forecast_latest_json_is_left_alone(tmp_path, live_day):
    ds, d = live_day
    (tmp_path / "latest.json").write_text("{}")
    log, _ = daily.update_log(tmp_path / "forecasts.csv", d, _at(DAY - timedelta(days=1), 9))
    to_json.write_all(tmp_path, None, "", ds, log, daily.score_log(log, ds), _at(DAY, 9), daily.deadline(DAY))
    assert (tmp_path / "latest.json").read_text() == "{}" and (tmp_path / "track.json").exists()


def test_clean_rounds_floats_and_writes_dates():
    assert to_json.clean({"a": 0.75712, "b": float("nan"), "c": [date(2026, 12, 5)],
                          "d": datetime(2026, 12, 5, 3, 30, tzinfo=UTC)}) == {
        "a": 0.757, "b": None, "c": ["2026-12-05"], "d": "2026-12-05T03:30Z"}
    assert to_json.block_time(1) == "00:00" and to_json.block_time(96) == "23:45"
