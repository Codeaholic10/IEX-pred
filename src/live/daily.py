"""Live run: forecast the next delivery day whose bids are still open, and publish it.

Bids for delivery day D close at 12:00 IST on D-1, and D-1's own prices come out
on the afternoon of D-2. So a forecast for D can be made any time from that
afternoon until noon on D-1. Each run (several a day from the GitHub Actions
job, .github/workflows/daily.yml, or by hand):

  1. tops up prices (IEX) and weather (Open-Meteo) to tomorrow
  2. picks the target: tomorrow if its bids close more than an hour from now,
     else the day after, provided the prices of the day before it are out
     (a run between about 11:00 and the afternoon release has nothing to do)
  3. adds the target as empty market rows with Open-Meteo's latest weather
     forecast, trains LightGBM on every earlier day and forecasts the target,
     with the signals, battery plan and brief (src/agent)
  4. logs the forecast with the time it was made. One finished before the
     deadline is on time and replaces any earlier forecast for that day; a late
     one never replaces an on-time one, and is left out of the track record.
  5. scores earlier forecasts whose prices have cleared and writes the
     website's JSON files (src/export/to_json.py)

Everything is written to --out; in the GitHub job that is a checkout of the
`live` branch:
  forecasts.csv   every live forecast, one row per block
  latest.json     the newest forecast, signals, battery plan and brief
  track.json      earlier live forecasts against the prices that cleared
  backtest.json   the frozen backtest results

Usage:
  python -m src.live.daily --out web/public/data     # local preview of the site
  python -m src.live.daily --out live --skip-download
"""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import polars as pl

from src.agent import tools
from src.agent.brief import write_brief
from src.export import to_json
from src.features.build import MARKET_COLS
from src.features.dataset import build as build_dataset
from src.ingest import iex, weather

IST = timedelta(hours=5, minutes=30)
BIDS_CLOSE = time(12, 0)  # IST, on the day before delivery
MARGIN = timedelta(hours=1)  # a run takes 10-20 minutes; leave room before the deadline
KEYS = ["delivery_date", "block"]
STAMP = "%Y-%m-%dT%H:%MZ"


def deadline(day: date) -> datetime:
    """When bids for delivery day `day` close, in UTC."""
    return (datetime.combine(day - timedelta(days=1), BIDS_CLOSE) - IST).replace(tzinfo=UTC)


def last_full_day(prices: pl.DataFrame) -> date | None:
    """The latest delivery day with all 96 prices published."""
    full = prices.group_by("delivery_date").len().filter(pl.col("len") == 96)
    return full["delivery_date"].max() if full.height else None


def target_day(now: datetime, latest_prices: date | None) -> date | None:
    """The first delivery day still open for bids at `now` (UTC) plus MARGIN, if
    the prices of the day before it are known; None when nothing can be forecast."""
    day = (now + IST).date() + timedelta(days=1)
    if now + MARGIN > deadline(day):
        day += timedelta(days=1)
    if latest_prices is None or latest_prices < day - timedelta(days=1):
        return None
    return day


def refresh(until: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Top up the raw prices and weather to `until`; return the clean tables."""
    iex.download(iex.FIRST_DAY, until, refresh_recent=2)
    prices = iex.build_clean()
    weather.download(weather.FIRST_DAY, until, recent_days=10)
    return prices, weather.build_clean(weather.FIRST_DAY, until)


def with_tomorrow(prices: pl.DataFrame, wx: pl.DataFrame, live_wx: pl.DataFrame, day: date) -> pl.DataFrame:
    """The modelling dataset up to `day`, with `day` itself as empty market rows.

    Prices from `day` on are dropped even if already published, so a late run
    cannot see the answer. `day` gets `live_wx` as its day-ahead weather.
    """
    prices = prices.filter(pl.col("delivery_date") < day)
    last = prices.filter(pl.col("delivery_date") == day - timedelta(days=1))
    if last.height != 96:
        raise RuntimeError(f"prices for {day - timedelta(days=1)} are incomplete ({last.height}/96 blocks)")
    blank = last.with_columns(
        pl.col("ts") + timedelta(days=1),
        pl.col("delivery_date") + timedelta(days=1),
        *[pl.lit(None, dtype=last.schema[c]).alias(c) for c in MARKET_COLS],
    )
    start = datetime.combine(day, datetime.min.time())
    wx = pl.concat([wx.filter(pl.col("ts") < start), live_wx], how="diagonal_relaxed")
    return build_dataset(pl.concat([prices, blank]), wx)


def _on_time(delivery: pl.Expr, made_at: pl.Expr) -> pl.Expr:
    """True when `made_at` (a STAMP string, UTC) is no later than the bid deadline."""
    made = made_at.str.strptime(pl.Datetime("us"), STAMP)
    close = delivery.cast(pl.Datetime("us")) - pl.duration(days=1) + pl.duration(hours=12) - pl.duration(minutes=330)
    return made <= close


def read_log(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    log = pl.read_csv(path, schema_overrides={"delivery_date": pl.Date, "made_at": pl.String})
    if "on_time" not in log.columns:  # logs written before the column existed
        log = log.with_columns(_on_time(pl.col("delivery_date"), pl.col("made_at")).alias("on_time"))
    return log


def update_log(path: Path, d: tools.Day, made_at: datetime) -> tuple[pl.DataFrame, bool]:
    """Add the forecast for d.day to the CSV log of live forecasts.

    An on-time forecast replaces any earlier one for the day (the latest
    information wins). A late one is only kept if the day has no on-time
    forecast. Returns the log and whether this forecast was kept.
    """
    on_time = made_at <= deadline(d.day)
    new = d.blocks.select(
        *KEYS, "hour", "p10", "p50", "p90",
        pl.lit(made_at.strftime(STAMP)).alias("made_at"), pl.lit(on_time).alias("on_time"),
    ).cast({"block": pl.Int64, "hour": pl.Int64})
    old = read_log(path)
    if old is not None:
        same_day = old.filter(pl.col("delivery_date") == d.day)
        if not on_time and same_day.height and same_day["on_time"].all():
            return old, False
        new = pl.concat([old.filter(pl.col("delivery_date") != d.day), new], how="vertical_relaxed")
    new = new.sort(KEYS)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.write_csv(path, float_precision=1)
    return new, True


def score_log(log: pl.DataFrame, dataset: pl.DataFrame) -> pl.DataFrame:
    """For each logged day whose prices have cleared: MAE, the day-before baseline's MAE,
    band coverage, and whether the forecast was on time."""
    actual = dataset.filter(pl.col("mcp_rs_mwh").is_not_null()).select(
        *KEYS, pl.col("mcp_rs_mwh").alias("y")).cast({"block": pl.Int64})
    before = actual.with_columns(pl.col("delivery_date") + timedelta(days=1)).rename({"y": "y_day_before"})
    y = pl.col("y")
    return (
        log.join(actual, on=KEYS, how="inner").join(before, on=KEYS, how="left")
        .group_by("delivery_date")
        .agg(
            (y - pl.col("p50")).abs().mean().alias("mae"),
            (y - pl.col("y_day_before")).abs().mean().alias("mae_day_before"),
            ((y >= pl.col("p10")) & (y <= pl.col("p90"))).mean().alias("coverage"),
            pl.col("on_time").all().alias("on_time"),
            pl.len().alias("blocks"),
        )
        .filter(pl.col("blocks") == 96)
        .drop("blocks")
        .sort("delivery_date")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("live"))
    parser.add_argument("--date", type=date.fromisoformat, help="delivery day to forecast (default: the next one open for bids)")
    parser.add_argument("--skip-download", action="store_true", help="use the clean tables already on disk")
    args = parser.parse_args()

    started = datetime.now(UTC)
    if args.skip_download:
        prices, wx = pl.read_parquet(iex.CLEAN_PATH), pl.read_parquet(weather.CLEAN_PATH)
    else:
        prices, wx = refresh((started + IST).date() + timedelta(days=1))
    day = args.date or target_day(started, last_full_day(prices))
    if day is None:
        tomorrow = (started + IST).date() + timedelta(days=1)
        print(f"Nothing to forecast at {started + IST:%d %b %H:%M} IST: bids for {tomorrow:%d %b} are closed or "
              f"close within the hour, and {tomorrow:%d %b}'s prices, needed for the day after, are not out yet "
              f"(latest full day: {last_full_day(prices)}).")
        return
    dataset = with_tomorrow(prices, wx, weather.live_forecast(day), day)

    d = tools.prepare(day, dataset)
    brief = write_brief(d)
    made_at = datetime.now(UTC)
    log, kept = update_log(args.out / "forecasts.csv", d, made_at)
    late = "" if made_at <= deadline(day) else " (late: after bids closed)"
    if not kept:
        print(f"Forecast for {day} finished after bids closed; the on-time one stays in the log.")
    to_json.write_all(args.out, d if kept else None, brief, dataset, log, score_log(log, dataset), made_at,
                      deadline(day))
    print(brief)
    print(f"-> {args.out}{late}")


if __name__ == "__main__":
    main()
