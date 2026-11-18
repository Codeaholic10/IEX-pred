"""Naive baselines. Every real model has to beat these to be worth anything.

  day_before   tomorrow's block = today's same block           (price_lag1d)
  last_week    tomorrow's block = same block, same weekday last week (price_lag7d)
  mean_7d      tomorrow's block = average of that block over the last 7 days

Each baseline also gives a P10-P90 band: the point forecast plus the 10th and
90th percentile of its own past errors for that hour of day (last 8 weeks of the
training data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import polars as pl

from src.features.build import TARGET
from src.models.base import tidy

ERROR_WINDOW_DAYS = 56


@dataclass
class NaiveForecaster:
    name: str
    column: str
    _err_q: pl.DataFrame | None = field(default=None, repr=False)

    def fit(self, train: pl.DataFrame) -> None:
        recent = train.filter(pl.col("delivery_date") > train["delivery_date"].max() - timedelta(days=ERROR_WINDOW_DAYS))
        self._err_q = (
            recent.with_columns((pl.col(TARGET) - pl.col(self.column)).alias("err"))
            .group_by("hour")
            .agg(pl.col("err").quantile(0.1).alias("e10"), pl.col("err").quantile(0.9).alias("e90"))
        )

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        if self._err_q is None:
            raise RuntimeError(f"{self.name}: call fit() first")
        joined = rows.select("hour", self.column).with_row_index("_i").join(self._err_q, on="hour", how="left").sort("_i")
        pred = joined.select(
            (pl.col(self.column) + pl.col("e10")).alias("p10"),
            pl.col(self.column).alias("p50"),
            (pl.col(self.column) + pl.col("e90")).alias("p90"),
        )
        return tidy(pred, rows)


def baselines() -> list[NaiveForecaster]:
    return [
        NaiveForecaster("day_before", "price_lag1d"),
        NaiveForecaster("last_week", "price_lag7d"),
        NaiveForecaster("mean_7d", "price_mean7d"),
    ]
