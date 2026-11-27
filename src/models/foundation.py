"""Shared plumbing for zero-shot foundation models (TimesFM, Kronos).

Zero-shot means no training: for each delivery day D the model gets the price
history up to the end of day D-1 (what is known before bids for D close) and
forecasts D's 96 blocks. Predictions use the same format, metrics, leaderboard
and MLflow logging as the other models, so the comparison is like for like.

Model weights are cached under .cache/huggingface in the project (see src/local_cache.py).
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.metrics import score
from src.backtest.rolling import OUT_DIR, PERIODS, update_leaderboard
from src.backtest.tracking import log_run
from src.features.dataset import DATASET_PATH
from src.models.base import tidy

ROOT = Path(__file__).resolve().parents[2]

BLOCKS = 96


def load_market() -> pl.DataFrame:
    """Price, volume and calendar keys, one row per block, sorted and gap-free."""
    df = (
        pl.read_parquet(DATASET_PATH)
        .select("ts", "delivery_date", "block", "hour", "price_cap_rs_mwh",
                pl.col("mcp_rs_mwh").alias("y"), "mcv_mw")
        .sort("ts")
    )
    days = df["delivery_date"].n_unique()
    if df.height != days * BLOCKS:
        raise ValueError("market data must have 96 blocks for every day")
    return df


def forecast_days(df: pl.DataFrame, period: str) -> list[date]:
    start, end = PERIODS[period]
    end = min(end, df["delivery_date"].max())
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def day_start_index(df: pl.DataFrame, day: date) -> int:
    """Row index of block 1 of `day` (data is contiguous, 96 rows a day)."""
    first = df["delivery_date"].min()
    return (day - first).days * BLOCKS


def context_window(df: pl.DataFrame, day: date, length: int) -> slice:
    """Rows strictly before `day`: the most recent `length` blocks up to D-1 23:45."""
    end = day_start_index(df, day)
    if end < length:
        raise ValueError(f"not enough history before {day} for a context of {length}")
    return slice(end - length, end)


def assemble(df: pl.DataFrame, days: list[date], p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> pl.DataFrame:
    """Rows for the forecast days with predictions attached; arrays are (days, 96)."""
    idx = np.concatenate([np.arange(day_start_index(df, d), day_start_index(df, d) + BLOCKS) for d in days])
    rows = df[idx]
    pred = pl.DataFrame({"p10": p10.reshape(-1), "p50": p50.reshape(-1), "p90": p90.reshape(-1)})
    return pl.concat([rows.drop("mcv_mw"), tidy(pred, rows)], how="horizontal")


def finish(name: str, period: str, preds: pl.DataFrame, params: dict, started: float) -> dict:
    """Save predictions, score them, update the leaderboard and MLflow."""
    preds = preds.with_columns(pl.lit(name).alias("model"))
    (OUT_DIR / "preds").mkdir(parents=True, exist_ok=True)
    preds.write_parquet(OUT_DIR / "preds" / f"{name}_{period}.parquet")
    s = score(preds)
    update_leaderboard([{"model": name, "period": period, **s, "seconds": round(time.time() - started, 1)}])
    log_run("backtests", f"{name} {period}", {"model": name, "period": period, **params}, s)
    print(f"{name} [{period}]: MAE {s['mae']:.0f}, peak {s['mae_peak']:.0f}, "
          f"coverage {s['coverage_80']:.0%}, pinball {s['pinball']:.0f} ({time.time() - started:.0f}s)")
    return s
