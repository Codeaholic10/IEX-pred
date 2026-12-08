"""Write the JSON files the website (web/) reads in the browser.

  latest.json    tomorrow: the 96-block forecast next to yesterday's prices,
                 hourly signals, battery plan, brief, weather and drivers
  track.json     each live forecast day scored against the prices that cleared,
                 and the most recent scored day block by block
  backtest.json  the frozen backtest results (data/backtests/*.csv)

Written by src/live/daily.py.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from src.agent import tools
from src.agent.rules import THRESHOLD
from src.backtest.rolling import OUT_DIR

TRACK_DAYS = 90


def clean(x):
    """JSON-ready: floats rounded to 3 decimals (NaN -> null), dates as ISO strings.

    Three decimals keep shares such as coverage (0.757) exact enough to show as %.
    """
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 3)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, datetime):
        return x.strftime("%Y-%m-%dT%H:%MZ")
    if isinstance(x, date):
        return x.isoformat()
    return x


def block_time(block: int) -> str:
    """Start time of a 15-minute block: 1 -> 00:00, 96 -> 23:45."""
    return f"{(block - 1) // 4:02d}:{(block - 1) % 4 * 15:02d}"


def latest(d: tools.Day, brief: str, dataset: pl.DataFrame, made_at: datetime, deadline: datetime) -> dict:
    yesterday = dataset.filter(pl.col("delivery_date") == d.day - timedelta(days=1)).select(
        pl.col("block").cast(pl.Int64), pl.col("mcp_rs_mwh").alias("yesterday"))
    blocks = d.blocks.with_columns(pl.col("block").cast(pl.Int64)).join(yesterday, on="block", how="left").sort("block")
    forecast, signal = tools.get_forecast(d), tools.get_signal(d)
    by_hour = {h["hour"]: h for h in forecast["hours"]}
    return {
        "made_at": made_at,
        "deadline": deadline,
        "on_time": made_at <= deadline,
        "delivery_date": d.day,
        "model": "lgbm",
        "brief": brief.splitlines(),
        "day_mean": forecast["day_mean_rs"],
        "yesterday_mean": forecast["yesterday_mean_rs"],
        "blocks": [
            {"block": r["block"], "time": block_time(r["block"]), "p10": r["p10"], "p50": r["p50"],
             "p90": r["p90"], "yesterday": r["yesterday"]}
            for r in blocks.iter_rows(named=True)
        ],
        "hours": [{**h, "p50": by_hour[h["hour"]]["p50"], "yesterday": by_hour[h["hour"]]["yesterday"]}
                  for h in signal["hours"]],
        "threshold": signal["threshold"],
        "battery": signal["battery"],
        "weather": tools.get_weather_outlook(d),
        "drivers": tools.get_top_features(d, k=5),
    }


def track(log: pl.DataFrame, scored: pl.DataFrame, dataset: pl.DataFrame) -> dict:
    """Scored days (each flagged on time or late); the summary counts on-time days only."""
    recent = scored.tail(TRACK_DAYS)
    fair = scored.filter(pl.col("on_time"))
    last = None
    if scored.height:
        day = scored["delivery_date"].max()
        actual = dataset.filter(pl.col("delivery_date") == day).select(
            pl.col("block").cast(pl.Int64), pl.col("mcp_rs_mwh").alias("actual"))
        rows = log.filter(pl.col("delivery_date") == day).join(actual, on="block").sort("block")
        last = {"date": day, "on_time": bool(rows["on_time"].all()), "blocks": [
            {"time": block_time(r["block"]), "p10": r["p10"], "p50": r["p50"], "p90": r["p90"], "actual": r["actual"]}
            for r in rows.iter_rows(named=True)
        ]}
    return {
        "first_day": log["delivery_date"].min() if log.height else None,
        "days": recent.to_dicts(),
        "summary": {
            "days": fair.height,
            "late_days": scored.height - fair.height,
            "mae": fair["mae"].mean() if fair.height else None,
            "mae_day_before": fair["mae_day_before"].mean() if fair.height else None,
            "coverage": fair["coverage"].mean() if fair.height else None,
        },
        "last": last,
    }


def backtest(folder: Path = OUT_DIR) -> dict:
    board = pl.read_csv(folder / "leaderboard.csv").select(
        "model", "period", "mae", "rmse", "mae_peak", "mae_cap_blocks", "smape", "pinball", "coverage_80")
    battery = pl.read_csv(folder / "battery.csv").select(
        "strategy", "period", "profit_rs", "profit_per_day_rs", "capture_pct", "vs_day_before_rs")
    signals = pl.read_csv(folder / "signals.csv").filter(
        (pl.col("model") == "lgbm") & ((pl.col("threshold") - THRESHOLD).abs() < 1e-9))
    return {"leaderboard": board.to_dicts(), "battery": battery.to_dicts(), "signals": signals.to_dicts()}


def write_all(out: Path, d: tools.Day | None, brief: str, dataset: pl.DataFrame, log: pl.DataFrame,
              scored: pl.DataFrame, made_at: datetime, deadline: datetime) -> None:
    """Write the three files; with d=None latest.json is left as it is."""
    out.mkdir(parents=True, exist_ok=True)
    files = {"track.json": track(log, scored, dataset), "backtest.json": backtest()}
    if d is not None:
        files["latest.json"] = latest(d, brief, dataset, made_at, deadline)
    for name, payload in files.items():
        (out / name).write_text(json.dumps(clean(payload), separators=(",", ":")), encoding="utf-8")
