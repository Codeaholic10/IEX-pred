"""The four tools the daily brief is written from.

Each tool reads a prepared `Day` and returns plain, JSON-ready data. The same
functions feed the fixed-sentence template in brief.py today, and could feed a
tool-calling language model later: TOOLS holds a description and the
parameters of each one.

  get_forecast         tomorrow's hourly P10/P50/P90 next to yesterday's prices
  get_signal           rise / fall / wait per hour, and the battery plan
  get_weather_outlook  tomorrow's weather forecast against the past week
  get_top_features     what pushed LightGBM's forecast up or down (SHAP values)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from src.agent.rules import THRESHOLD, hourly, reference_prices, signals
from src.backtest.battery import plan_day
from src.features.build import TARGET, build_features
from src.models.lgbm import LGBMQuantile, tuned_lgbm

# Plain-English names for the features a reader may see in the brief.
LABELS = {
    "price_lag1d": "yesterday's price for the block",
    "price_lag2d": "the price 2 days ago",
    "price_lag3d": "the price 3 days ago",
    "price_lag7d": "the price a week ago",
    "price_lag14d": "the price 2 weeks ago",
    "price_mean7d": "the block's average over the past week",
    "price_std7d": "how much the block's price swung last week",
    "price_mean28d": "the block's average over the past 4 weeks",
    "price_lag1d_vs_cap": "yesterday's price relative to the cap",
    "buy_bid_lag1d": "yesterday's buy bids",
    "sell_bid_lag1d": "yesterday's sell bids",
    "bid_ratio_lag1d": "yesterday's buy/sell bid ratio",
    "mcv_lag1d": "yesterday's cleared volume",
    "buy_bid_lag7d": "buy bids a week ago",
    "d1_price_mean": "yesterday's average price",
    "d1_price_max": "yesterday's highest price",
    "d1_price_min": "yesterday's lowest price",
    "d1_price_std": "how much prices swung yesterday",
    "d1_cap_share": "the share of yesterday's blocks at the cap",
    "d1_buy_bid_mean": "yesterday's average buy bids",
    "d1_sell_bid_mean": "yesterday's average sell bids",
    "wx_temp_mean": "city temperatures",
    "wx_temp_max": "the hottest city's temperature",
    "wx_cooling_deg": "cooling demand (heat above 24 C)",
    "wx_heating_deg": "heating demand (cold below 18 C)",
    "wx_rh_mean": "humidity",
    "wx_precip_mean": "rain",
    "wx_cloud_mean": "cloud cover",
    "wx_ghi_mean": "sunshine",
    "wx_ghi_solar": "sunshine at the solar parks",
    "wx_wind100_wind": "wind at the wind farms",
    "wx_temp_day_mean": "the day's average temperature",
    "wx_temp_day_max": "the day's top temperature",
    "wx_ghi_day_sum": "the day's total sunshine",
    "wx_ghi_anom": "sunshine against recent weeks",
    "weekday": "the day of the week",
    "is_weekend": "the weekend",
    "month": "the month",
    "day_of_year": "the season",
    "is_monsoon": "the monsoon",
    "is_holiday": "a holiday",
    "is_festival": "a festival",
    "days_to_holiday": "an upcoming holiday",
    "days_since_holiday": "a recent holiday",
    "is_diwali_window": "Diwali",
    "price_cap_rs_mwh": "the price cap",
    "days_since_start": "the long-run trend",
}
# Time of day always matters (evenings are dear); naming it explains nothing.
NOT_DRIVERS = {"block", "hour"}
WEATHER_COLS = {"wx_temp_day_mean": "temp_mean_c", "wx_temp_day_max": "temp_max_c",
                "wx_ghi_day_sum": "sunshine", "wx_cloud_mean": "cloud_pct"}


@dataclass
class Day:
    """Everything the tools need about one delivery day."""

    day: date
    blocks: pl.DataFrame  # 96 rows: block, hour, p10, p50, p90 (and y once known)
    hours: pl.DataFrame  # 24 rows: hourly forecast, ref, move, confidence, signal
    weather: pl.DataFrame  # one row per day, D-7 .. D: day-ahead weather summaries
    rows: pl.DataFrame  # the model's feature rows for day D
    model: LGBMQuantile


def prepare(day: date, dataset: pl.DataFrame, model: LGBMQuantile | None = None,
            threshold: float = THRESHOLD) -> Day:
    """Train on every day before `day`, forecast it, and derive the signals.

    Same setup as the backtest: train on short-range weather, forecast with the
    day-ahead weather a trader has when bidding.
    """
    train = build_features(dataset, wx="hist").filter(pl.col("delivery_date") < day)
    d1 = build_features(dataset, wx="d1")
    rows = d1.filter(pl.col("delivery_date") == day)
    if rows.height != 96:
        raise ValueError(f"no complete feature rows for {day}")
    model = model or tuned_lgbm()
    model.fit(train)
    blocks = pl.concat([rows.select("delivery_date", "block", "hour", TARGET), model.predict(rows)], how="horizontal")
    ref = reference_prices(dataset.filter(pl.col("delivery_date") == day - timedelta(days=1)))
    weather = (
        d1.filter(pl.col("delivery_date").is_between(day - timedelta(days=7), day))
        .group_by("delivery_date").agg(pl.col(c).mean() for c in WEATHER_COLS)
        .sort("delivery_date")
    )
    return Day(day, blocks, signals(hourly(blocks, ref), threshold), weather, rows, model)


def get_forecast(d: Day) -> dict:
    h = d.hours
    return {
        "date": d.day.isoformat(),
        "day_mean_rs": h["p50"].mean(),
        "yesterday_mean_rs": h["ref"].mean(),
        "hours": [
            {"hour": r["hour"], "p10": r["p10"], "p50": r["p50"], "p90": r["p90"], "yesterday": r["ref"]}
            for r in h.iter_rows(named=True)
        ],
    }


def get_signal(d: Day) -> dict:
    charge, discharge, value = plan_day(d.hours.sort("hour")["p50"].to_list())
    return {
        "threshold": THRESHOLD,
        "hours": [
            {"hour": r["hour"], "signal": r["signal"], "confidence": r["confidence"], "move_pct": 100 * r["move"]}
            for r in d.hours.iter_rows(named=True)
        ],
        "battery": {"charge_hours": list(charge), "discharge_hours": list(discharge), "forecast_value_rs": value},
    }


def get_weather_outlook(d: Day) -> dict:
    """Day D's day-ahead weather and its change from the average of the 7 days before."""
    today = d.weather.filter(pl.col("delivery_date") == d.day)
    week = d.weather.filter(pl.col("delivery_date") < d.day)
    out: dict = {"date": d.day.isoformat()}
    for col, name in WEATHER_COLS.items():
        now, before = today[col].item(), week[col].mean()
        out[name] = now
        if now is None or before is None:
            out[f"{name}_vs_last_week"] = None
        elif name == "sunshine":
            out[f"{name}_vs_last_week"] = 100 * (now / before - 1) if before else None  # %
        else:
            out[f"{name}_vs_last_week"] = now - before
    out.pop("sunshine")  # a sum of W/m2 over blocks: only its change means anything
    return out


def get_top_features(d: Day, hours: list[int] | None = None, k: int = 3) -> list[dict]:
    """The k features that moved the P50 forecast most for these hours (default: all).

    Effects are SHAP values in Rs/MWh: how far each feature pushed the forecast
    above (+) or below (-) the model's average block, averaged over the hours.
    """
    rows = d.rows if hours is None else d.rows.filter(pl.col("hour").is_in(hours))
    contrib = d.model.contributions(rows, 0.5)
    values = contrib.to_numpy()
    if d.model.target == "cap_share":  # model units are a share of the cap
        values = values * rows["price_cap_rs_mwh"].to_numpy()[:, None]
    mean = dict(zip(contrib.columns, values.mean(axis=0).tolist()))
    ranked = sorted((f for f in mean if f not in NOT_DRIVERS), key=lambda f: -abs(mean[f]))
    return [{"feature": f, "label": LABELS.get(f, f), "effect_rs_mwh": mean[f]} for f in ranked[:k]]


TOOLS = {
    "get_forecast": {
        "function": get_forecast,
        "description": "Tomorrow's hourly price forecast (P10/P50/P90, Rs/MWh) next to yesterday's prices.",
        "parameters": {},
    },
    "get_signal": {
        "function": get_signal,
        "description": "The agent's rise / fall / wait signal and confidence per hour, and the battery's "
                       "charge and discharge hours. Explain these; never change them.",
        "parameters": {},
    },
    "get_weather_outlook": {
        "function": get_weather_outlook,
        "description": "Tomorrow's day-ahead weather forecast and its change from the past week.",
        "parameters": {},
    },
    "get_top_features": {
        "function": get_top_features,
        "description": "Features that pushed LightGBM's forecast up or down (SHAP, Rs/MWh) for the given hours.",
        "parameters": {
            "hours": {"type": "array", "items": {"type": "integer"}, "description": "hours of day 0-23; default all"},
            "k": {"type": "integer", "description": "how many features; default 3"},
        },
    },
}
