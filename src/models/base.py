"""The interface every forecaster follows, so the backtest can run any of them."""

from __future__ import annotations

from typing import Protocol

import polars as pl

QUANTILES = (0.1, 0.5, 0.9)
PRED_COLS = ("p10", "p50", "p90")


class Forecaster(Protocol):
    name: str

    def fit(self, train: pl.DataFrame) -> None:
        """Learn from feature rows (with target `y`) dated before the forecast window."""

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        """Return columns p10, p50, p90 (Rs/MWh), one row per input row, same order."""


def tidy(pred: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Clip to [0, cap] and make sure p10 <= p50 <= p90."""
    cap = rows["price_cap_rs_mwh"]
    clipped = pred.select(pl.col(c).clip(0, cap) for c in PRED_COLS)
    q = clipped.select(
        pl.min_horizontal(PRED_COLS).alias("p10"),
        pl.col("p50"),
        pl.max_horizontal(PRED_COLS).alias("p90"),
    )
    return q.with_columns(pl.col("p50").clip(pl.col("p10"), pl.col("p90")))
