"""Forecast accuracy metrics. Prices are in Rs/MWh throughout.

  mae, rmse        point accuracy of P50
  mae_peak         MAE for 18:00-23:00, where most money and most cap hits are
  mae_cap_blocks   MAE on blocks that actually cleared at the cap
  smape            symmetric % error (MAPE breaks on near-zero prices)
  pinball          average quantile loss over P10/P50/P90 (lower is better)
  coverage_80      share of actual prices inside P10-P90 (target: 0.80)
  daily_spread_mae error in each day's max-minus-min price (what a battery trades)
"""

from __future__ import annotations

import polars as pl

from src.models.base import QUANTILES

PEAK_HOURS = range(18, 24)


def _pinball(y: pl.Expr, q_pred: pl.Expr, q: float) -> pl.Expr:
    diff = y - q_pred
    return pl.max_horizontal(q * diff, (q - 1) * diff)


def score(preds: pl.DataFrame) -> dict[str, float]:
    """preds needs: delivery_date, hour, y, p10, p50, p90, price_cap_rs_mwh."""
    y, p50 = pl.col("y"), pl.col("p50")
    err = (y - p50).abs()
    at_cap = y >= pl.col("price_cap_rs_mwh") - 0.5
    overall = preds.select(
        err.mean().alias("mae"),
        ((y - p50) ** 2).mean().sqrt().alias("rmse"),
        err.filter(pl.col("hour").is_in(list(PEAK_HOURS))).mean().alias("mae_peak"),
        err.filter(at_cap).mean().alias("mae_cap_blocks"),
        (200 * err / (y.abs() + p50.abs()).clip(lower_bound=1)).mean().alias("smape"),
        pl.mean_horizontal(
            [_pinball(y, pl.col(c), q).mean() for c, q in zip(("p10", "p50", "p90"), QUANTILES)]
        ).alias("pinball"),
        ((y >= pl.col("p10")) & (y <= pl.col("p90"))).mean().alias("coverage_80"),
    ).row(0, named=True)

    spread = preds.group_by("delivery_date").agg(
        (y.max() - y.min()).alias("true"), (p50.max() - p50.min()).alias("pred")
    )
    overall["daily_spread_mae"] = spread.select((pl.col("true") - pl.col("pred")).abs().mean()).item()
    overall["days"] = preds["delivery_date"].n_unique()
    return overall
