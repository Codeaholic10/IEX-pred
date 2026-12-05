"""Daily live run: forecast tomorrow's 96 blocks and publish the numbers.

Meant to run each morning before bids for tomorrow close at 12:00 IST, in the
GitHub Actions job (.github/workflows/daily.yml) or by hand:

  1. top up prices (IEX) and weather (Open-Meteo) to today
  2. add tomorrow: empty market rows and Open-Meteo's latest weather forecast
  3. train LightGBM on every day before tomorrow, forecast tomorrow, and derive
     the signals, battery plan and brief (src/agent)
  4. add the forecast to the live log and score earlier live forecasts
  5. write the website's JSON files (src/export/to_json.py)

Everything is written to --out; in the GitHub job that is a checkout of the
`live` branch:
  forecasts.csv   every live forecast, one row per block
  latest.json     tomorrow's forecast, signals, battery plan and brief
  track.json      earlier live forecasts against the prices that cleared
  backtest.json   the frozen backtest results

Usage:
  python -m src.live.daily --out web/public/data     # local preview of the site
  python -m src.live.daily --out live --skip-download
"""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from src.agent import tools
from src.agent.brief import write_brief
from src.export import to_json
from src.features.build import MARKET_COLS
from src.features.dataset import build as build_dataset
from src.ingest import iex, weather

IST = timedelta(hours=5, minutes=30)
KEYS = ["delivery_date", "block"]


def refresh(today: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Top up the raw prices and weather to `today`; return the clean tables."""
    iex.download(iex.FIRST_DAY, today, refresh_recent=2)
    prices = iex.build_clean()
    weather.download(weather.FIRST_DAY, today, recent_days=10)
    return prices, weather.build_clean(weather.FIRST_DAY, today)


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


def update_log(path: Path, d: tools.Day, made_at: datetime) -> pl.DataFrame:
    """Add (or replace) the forecast for d.day in the CSV log of live forecasts."""
    new = d.blocks.select(
        *KEYS, "hour", "p10", "p50", "p90", pl.lit(made_at.strftime("%Y-%m-%dT%H:%MZ")).alias("made_at")
    ).cast({"block": pl.Int64, "hour": pl.Int64})
    if path.exists():
        old = pl.read_csv(path, schema_overrides={"delivery_date": pl.Date, "made_at": pl.String})
        new = pl.concat([old.filter(pl.col("delivery_date") != d.day), new], how="vertical_relaxed")
    new = new.sort(KEYS)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.write_csv(path, float_precision=1)
    return new


def score_log(log: pl.DataFrame, dataset: pl.DataFrame) -> pl.DataFrame:
    """For each logged day whose prices have cleared: MAE, the day-before baseline's MAE, band coverage."""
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
            pl.len().alias("blocks"),
        )
        .filter(pl.col("blocks") == 96)
        .drop("blocks")
        .sort("delivery_date")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("live"))
    parser.add_argument("--date", type=date.fromisoformat, help="delivery day to forecast (default: tomorrow, IST)")
    parser.add_argument("--skip-download", action="store_true", help="use the clean tables already on disk")
    args = parser.parse_args()

    now = datetime.now(UTC)
    day = args.date or (now + IST).date() + timedelta(days=1)
    if args.skip_download:
        prices, wx = pl.read_parquet(iex.CLEAN_PATH), pl.read_parquet(weather.CLEAN_PATH)
    else:
        prices, wx = refresh(day - timedelta(days=1))
    dataset = with_tomorrow(prices, wx, weather.live_forecast(day), day)

    d = tools.prepare(day, dataset)
    brief = write_brief(d)
    log = update_log(args.out / "forecasts.csv", d, now)
    to_json.write_all(args.out, d, brief, dataset, score_log(log, dataset), now)
    print(brief)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
