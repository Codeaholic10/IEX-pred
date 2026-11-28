"""Model features for each 15-minute block of delivery day D.

The rule that matters: the DAM for day D closes for bids at 12:00 on D-1, so the
forecast is made on the morning of D-1. At that moment the latest known prices
are those of delivery day D-1 (cleared on D-2). So every price, bid and volume
feature uses delivery day D-1 or earlier. Weather for D is a forecast, and the
calendar is known in advance, so both may use day D itself.

`tests/test_leakage.py` checks this rule by scrambling day D's market data and
confirming that day D's features do not change.

Usage:
  from src.features.build import build_features
  feats = build_features(dataset, wx="hist")   # or wx="d1" for day-ahead weather
"""

from __future__ import annotations

from datetime import timedelta
from typing import Literal

import polars as pl

TARGET = "y"  # MCP in Rs/MWh for (delivery_date, block)

# Market columns from day D are only known after day D clears, so they are only
# ever used through lags. Anything listed here must never appear unlagged.
MARKET_COLS = [
    "mcp_rs_mwh",
    "purchase_bid_mw",
    "sell_bid_mw",
    "mcv_mw",
    "final_scheduled_volume_mw",
    "congestion",
]

PRICE_LAG_DAYS = (1, 2, 3, 7, 14)
DEMAND_CITIES = ["delhi", "mumbai", "chennai", "kolkata", "ahmedabad", "hyderabad", "lucknow", "bengaluru"]
ALL_SITES = DEMAND_CITIES + ["bhadla", "bhuj", "tirunelveli"]
SOLAR_SITES = ["bhadla", "bhuj", "ahmedabad"]
WIND_SITES = ["bhuj", "tirunelveli"]
COMFORT_HIGH_C, COMFORT_LOW_C = 24.0, 18.0

CALENDAR_FEATURES = [
    "block", "hour", "weekday", "is_weekend", "month", "day_of_year", "is_monsoon",
    "is_holiday", "is_festival", "days_to_holiday", "days_since_holiday",
    "is_diwali_window", "price_cap_rs_mwh",
]


def _check_contiguous(df: pl.DataFrame) -> None:
    days = df["delivery_date"].unique().sort()
    if days.len() != (days.max() - days.min()).days + 1:
        raise ValueError("dataset has missing days; lags would be misaligned")
    if df.height != days.len() * 96:
        raise ValueError("dataset does not have 96 blocks for every day")


def _market_lags(df: pl.DataFrame) -> pl.DataFrame:
    """Same-block lags and recent statistics, all from day D-1 or earlier."""
    m = df.select("delivery_date", "block", *MARKET_COLS).sort("block", "delivery_date")
    price = pl.col("mcp_rs_mwh")
    past = price.shift(1)  # same block, day D-1 (rows are sorted by block, then day)
    lags = m.select(
        "delivery_date",
        "block",
        *[price.shift(k).over("block").alias(f"price_lag{k}d") for k in PRICE_LAG_DAYS],
        past.rolling_mean(7).over("block").alias("price_mean7d"),
        past.rolling_std(7).over("block").alias("price_std7d"),
        past.rolling_mean(28).over("block").alias("price_mean28d"),
        pl.col("purchase_bid_mw").shift(1).over("block").alias("buy_bid_lag1d"),
        pl.col("sell_bid_mw").shift(1).over("block").alias("sell_bid_lag1d"),
        pl.col("mcv_mw").shift(1).over("block").alias("mcv_lag1d"),
        (pl.col("purchase_bid_mw") / pl.col("sell_bid_mw")).shift(1).over("block").alias("bid_ratio_lag1d"),
        pl.col("purchase_bid_mw").shift(7).over("block").alias("buy_bid_lag7d"),
    )

    # Whole-day statistics of D-1, attached to every block of D.
    daily = (
        df.group_by("delivery_date")
        .agg(
            price.mean().alias("d1_price_mean"),
            price.max().alias("d1_price_max"),
            price.min().alias("d1_price_min"),
            price.std().alias("d1_price_std"),
            (price >= pl.col("price_cap_rs_mwh") - 0.5).mean().alias("d1_cap_share"),
            pl.col("purchase_bid_mw").mean().alias("d1_buy_bid_mean"),
            pl.col("sell_bid_mw").mean().alias("d1_sell_bid_mean"),
        )
        .with_columns(pl.col("delivery_date") + timedelta(days=1))
    )
    return lags.join(daily, on="delivery_date", how="left")


def _weather(df: pl.DataFrame, wx: str) -> pl.DataFrame:
    """Aggregate per-site forecasts into a few national signals for day D."""
    tag = "" if wx == "hist" else f"_{wx}"

    def cols(var: str, sites: list[str]) -> list[pl.Expr]:
        return [pl.col(f"{var}_{s}{tag}") for s in sites]

    temps = cols("temp_c", DEMAND_CITIES)
    w = df.select(
        "ts",
        "delivery_date",
        "block",
        pl.mean_horizontal(temps).alias("wx_temp_mean"),
        pl.max_horizontal(temps).alias("wx_temp_max"),
        pl.mean_horizontal([(t - COMFORT_HIGH_C).clip(lower_bound=0) for t in temps]).alias("wx_cooling_deg"),
        pl.mean_horizontal([(COMFORT_LOW_C - t).clip(lower_bound=0) for t in temps]).alias("wx_heating_deg"),
        pl.mean_horizontal(cols("rh_pct", DEMAND_CITIES)).alias("wx_rh_mean"),
        pl.mean_horizontal(cols("precip_mm", ALL_SITES)).alias("wx_precip_mean"),
        pl.mean_horizontal(cols("cloud_pct", ALL_SITES)).alias("wx_cloud_mean"),
        pl.mean_horizontal(cols("ghi_wm2", ALL_SITES)).alias("wx_ghi_mean"),
        pl.mean_horizontal(cols("ghi_wm2", SOLAR_SITES)).alias("wx_ghi_solar"),
        pl.mean_horizontal(cols("wind100_kmh", WIND_SITES)).alias("wx_wind100_wind"),
    )
    # Day-level view of D and how today's sun compares with the past four weeks
    # at the same block (weather forecasts for earlier days are known too).
    return w.sort("block", "delivery_date").with_columns(
        pl.col("wx_temp_mean").mean().over("delivery_date").alias("wx_temp_day_mean"),
        pl.col("wx_temp_max").max().over("delivery_date").alias("wx_temp_day_max"),
        pl.col("wx_ghi_mean").sum().over("delivery_date").alias("wx_ghi_day_sum"),
        (pl.col("wx_ghi_mean") - pl.col("wx_ghi_mean").shift(1).rolling_mean(28).over("block")).alias("wx_ghi_anom"),
    ).drop("ts")


NEWS_LAG_DAYS = 2  # GDELT days are UTC; UTC day D-1 is unfinished when bids close at 12:00 IST on D-1


def _news(news: pl.DataFrame) -> pl.DataFrame:
    """Per delivery day D: topic shares from UTC day D-2, their 7-day mean, and a spike ratio.

    `news` has one row per calendar day, null on GDELT outage days; the rolling
    means skip those as long as most of the window has data.
    """
    topics = [c.removesuffix("_share") for c in news.columns if c.endswith("_share")]
    n = news.sort("news_date")
    week = lambda t: pl.col(f"{t}_share").rolling_mean(7, min_samples=4)  # noqa: E731
    quarter = lambda t: pl.col(f"{t}_share").rolling_mean(90, min_samples=45)  # noqa: E731
    feats = n.select(
        "news_date",
        *[pl.col(f"{t}_share").alias(f"news_{t}") for t in topics],
        *[week(t).alias(f"news_{t}_7d") for t in topics],
        *[(week(t) / (quarter(t) + 0.1)).alias(f"news_{t}_spike") for t in topics],
    )
    return feats.with_columns((pl.col("news_date") + timedelta(days=NEWS_LAG_DAYS)).alias("delivery_date")).drop("news_date")


def build_features(df: pl.DataFrame, wx: Literal["hist", "d1"] = "hist", news: pl.DataFrame | None = None) -> pl.DataFrame:
    """One row per (delivery_date, block): target `y`, features, and `ts`.

    Rows whose lags are not yet available (the first 28 days) are dropped.
    With wx="d1", days before the day-ahead weather archive begins have null weather.
    With `news` (data/clean/news.parquet), adds news_* features from UTC day D-2 and earlier.
    """
    _check_contiguous(df)
    start = df["delivery_date"].min()
    base = df.select(
        "ts",
        "delivery_date",
        pl.col("mcp_rs_mwh").alias(TARGET),
        *CALENDAR_FEATURES,
        (pl.col("delivery_date") - pl.lit(start)).dt.total_days().cast(pl.Int32).alias("days_since_start"),
    )
    out = (
        base.join(_market_lags(df), on=["delivery_date", "block"], how="left")
        .join(_weather(df, wx), on=["delivery_date", "block"], how="left")
        .with_columns((pl.col("price_lag1d") / pl.col("price_cap_rs_mwh")).alias("price_lag1d_vs_cap"))
        .filter(pl.col("price_mean28d").is_not_null())
        .sort("ts")
    )
    if news is not None:
        out = out.join(_news(news), on="delivery_date", how="left")
    return out


def feature_columns(feats: pl.DataFrame) -> list[str]:
    """Every column a model may use (everything except keys and the target)."""
    return [c for c in feats.columns if c not in {"ts", "delivery_date", TARGET}]
