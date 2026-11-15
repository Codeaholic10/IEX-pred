"""Join prices, weather and calendar into one table on the 15-minute timestamp.

  data/clean/iex_dam.parquet  +  data/clean/weather.parquet  +  calendar
      -> data/clean/dataset.parquet   (one row per IEX block)

This is the base table for modelling. It still holds same-day prices and bids,
so lagged features (Week 3) must be built from it carefully: every price-based
feature must come from day D-1 or earlier.

Usage:
  python -m src.features.dataset
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.features.calendar import add_calendar
from src.ingest import iex, weather

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "data" / "clean" / "dataset.parquet"


def build(prices: pl.DataFrame, wx: pl.DataFrame) -> pl.DataFrame:
    df = prices.join(wx, on="ts", how="left")
    return add_calendar(df).sort("ts")


def validate(df: pl.DataFrame, prices: pl.DataFrame) -> list[str]:
    problems = []
    if df.height != prices.height:
        problems.append(f"row count changed in the join: {prices.height} -> {df.height}")
    if df["ts"].is_duplicated().any():
        problems.append("duplicate timestamps after the join")

    hist_cols = [c for c in df.columns if c.split("_")[0] in {"temp", "rh", "precip", "cloud", "ghi", "wind10", "wind100"}
                 and not c.endswith("_d1")]
    d1_cols = [c for c in df.columns if c.endswith("_d1")]
    hist_null = df.select(pl.sum_horizontal(pl.col(hist_cols).is_null())).to_series().gt(0).sum()
    if hist_null:
        problems.append(f"{hist_null} blocks missing hist weather")
    d1_start = weather.SOURCES["d1"]["first_day"]
    d1_null = (
        df.filter(pl.col("delivery_date") >= d1_start)
        .select(pl.sum_horizontal(pl.col(d1_cols).is_null()))
        .to_series()
        .gt(0)
        .sum()
    )
    if d1_null:
        problems.append(f"{d1_null} blocks from {d1_start} missing d1 weather")
    return problems


def main() -> None:
    prices = pl.read_parquet(iex.CLEAN_PATH)
    wx = pl.read_parquet(weather.CLEAN_PATH)
    df = build(prices, wx)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(DATASET_PATH)
    print(f"dataset: {df.height:,} rows x {df.width} columns -> {DATASET_PATH}")
    problems = validate(df, prices)
    if problems:
        print("Data problems:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("Validation passed: one row per block, weather complete.")


if __name__ == "__main__":
    main()
