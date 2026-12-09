"""Diebold-Mariano test: is one model's lower error more than luck?

The two models' forecasts are compared day by day. Each day's loss is the mean
absolute error over that day's blocks, so the 96 blocks of one auction count as
one observation rather than 96 correlated ones. The test asks whether the mean
of the daily loss difference d = loss_a - loss_b is zero.

Errors cluster (a volatile week is hard for every model), so the variance of
mean(d) uses a Newey-West estimate with Bartlett weights, and the statistic gets
the Harvey-Leybourne-Newbold small-sample correction and a t(n-1) reference.
A negative statistic means model A had the lower error.

Usage:
  python -m src.backtest.significance                        # val
  python -m src.backtest.significance --period test --allow-test
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import polars as pl
from scipy import stats

from src.backtest.metrics import PEAK_HOURS
from src.backtest.rolling import OUT_DIR, PERIODS

SIGNIFICANCE_PATH = OUT_DIR / "significance.csv"

PAIRS = {
    "val": [("lgbm", "timesfm3_ctx90"), ("lgbm", "day_before"), ("timesfm3_ctx90", "day_before")],
    "test": [("lgbm", "timesfm3_ctx90"), ("lgbm", "day_before"), ("timesfm3_ctx90", "day_before")],
}
LOSSES = {"mae": None, "mae_peak": PEAK_HOURS}


def default_lag(n: int) -> int:
    """Newey-West rule of thumb: floor(4 * (n / 100) ** (2 / 9))."""
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def long_run_variance(d: np.ndarray, max_lag: int) -> float:
    """Newey-West variance of d's mean times n (Bartlett-weighted autocovariances)."""
    n = len(d)
    x = d - d.mean()
    var = float(x @ x) / n
    for k in range(1, min(max_lag, n - 1) + 1):
        weight = 1 - k / (max_lag + 1)
        var += 2 * weight * float(x[k:] @ x[:-k]) / n
    return var


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, max_lag: int | None = None) -> dict[str, float]:
    """Two-sided DM test on paired daily losses. Negative stat: A is better."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    n = len(d)
    if n < 3:
        raise ValueError("need at least 3 paired days")
    lag = default_lag(n) if max_lag is None else max_lag
    var = long_run_variance(d, lag)
    if var <= 0:  # identical losses, or a constant gap: nothing to test
        stat = 0.0 if d.mean() == 0 else math.copysign(math.inf, d.mean())
    else:
        stat = d.mean() / math.sqrt(var / n)
        stat *= math.sqrt((n - 1) / n)  # Harvey-Leybourne-Newbold, one-step horizon
    p = float(2 * stats.t.sf(abs(stat), df=n - 1))
    return {"days": n, "mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": p, "lag": lag}


def daily_losses(preds: pl.DataFrame, hours=None) -> pl.DataFrame:
    """Mean absolute P50 error per delivery day, optionally over some hours only."""
    if hours is not None:
        preds = preds.filter(pl.col("hour").is_in(list(hours)))
    return (
        preds.group_by("delivery_date")
        .agg((pl.col("y") - pl.col("p50")).abs().mean().alias("loss"))
        .sort("delivery_date")
    )


def compare(preds_a: pl.DataFrame, preds_b: pl.DataFrame, hours=None) -> dict[str, float]:
    """DM test of A against B on the days both models forecast."""
    joined = daily_losses(preds_a, hours).join(
        daily_losses(preds_b, hours), on="delivery_date", suffix="_b"
    )
    out = dm_test(joined["loss"].to_numpy(), joined["loss_b"].to_numpy())
    out["loss_a"] = float(joined["loss"].mean())
    out["loss_b"] = float(joined["loss_b"].mean())
    return out


def run(period: str) -> pl.DataFrame:
    rows = []
    for a, b in PAIRS[period]:
        pa = pl.read_parquet(OUT_DIR / "preds" / f"{a}_{period}.parquet")
        pb = pl.read_parquet(OUT_DIR / "preds" / f"{b}_{period}.parquet")
        for loss, hours in LOSSES.items():
            r = compare(pa, pb, hours)
            rows.append({"period": period, "model_a": a, "model_b": b, "loss": loss, **r})
    cols = ["period", "model_a", "model_b", "loss", "days", "loss_a", "loss_b",
            "mean_diff", "dm_stat", "p_value", "lag"]
    return pl.DataFrame(rows).select(cols)


def save(results: pl.DataFrame) -> pl.DataFrame:
    """Replace this period's rows in significance.csv, keeping the other period."""
    if SIGNIFICANCE_PATH.exists():
        old = pl.read_csv(SIGNIFICANCE_PATH)
        old = old.filter(~pl.col("period").is_in(results["period"].unique().to_list()))
        results = pl.concat([old, results], how="vertical_relaxed")
    order = {p: i for i, p in enumerate(PERIODS)}
    results = results.sort(pl.col("period").replace_strict(order), maintain_order=True)
    # p-values can be tiny: keep two significant figures instead of fixed decimals
    p_text = pl.col("p_value").map_elements(lambda p: f"{p:.2g}", return_dtype=pl.String)
    results.with_columns(p_text).write_csv(SIGNIFICANCE_PATH, float_precision=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=list(PERIODS), default="val")
    parser.add_argument("--allow-test", action="store_true", help="required to read the locked test period")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked; pass --allow-test for the final run")

    results = run(args.period)
    save(results)
    with pl.Config(tbl_rows=20, tbl_cols=20, float_precision=3, tbl_formatting="ASCII_MARKDOWN",
                   tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(results.drop("period"))


if __name__ == "__main__":
    main()
