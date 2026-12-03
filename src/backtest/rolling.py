"""Rolling-origin backtest: replay history as if forecasting each day for real.

For each month in the evaluation period, the model is trained only on days
before that month, then forecasts every block of every day in it. Training data
therefore never includes the day being forecast, or any later day.

Weather: models train on short-range forecasts (`hist`, long history) and are
scored with day-ahead forecasts (`d1`), the ones a trader actually has.

Periods:
  val   2024-12-01 .. 2025-11-30   use freely for model choice and tuning
  test  2025-12-01 .. 2026-11-30   scored once, in the final run (Week 6); results frozen

Usage:
  python -m src.backtest.rolling                         # all models on val
  python -m src.backtest.rolling --models day_before,lgbm
  python -m src.backtest.rolling --period test --allow-test
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import polars as pl

from src.backtest.metrics import score
from src.features.build import TARGET, build_features
from src.features.dataset import DATASET_PATH
from src.ingest.iex import month_ranges
from src.backtest.tracking import log_run
from src.models.base import PRED_COLS, Forecaster
from src.models.lgbm import tuned_lgbm
from src.models.naive import baselines

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "backtests"
LEADERBOARD_PATH = OUT_DIR / "leaderboard.csv"

PERIODS = {
    "val": (date(2024, 12, 1), date(2025, 11, 30)),
    "test": (date(2025, 12, 1), date(2026, 11, 30)),
}
KEEP = ["ts", "delivery_date", "block", "hour", "price_cap_rs_mwh", TARGET]


def run(
    model: Forecaster,
    train_feats: pl.DataFrame,
    test_feats: pl.DataFrame,
    start: date,
    end: date,
) -> pl.DataFrame:
    """Refit once per month; return one row per forecast block with y, p10, p50, p90."""
    end = min(end, test_feats["delivery_date"].max())
    out = []
    for a, b in month_ranges(start, end):
        train = train_feats.filter(pl.col("delivery_date") < a)
        rows = test_feats.filter(pl.col("delivery_date").is_between(a, b))
        if rows.is_empty():
            continue
        if train["delivery_date"].max() >= a:  # belt and braces
            raise AssertionError("training data overlaps the forecast window")
        model.fit(train)
        pred = model.predict(rows)
        if pred.height != rows.height:
            raise AssertionError(f"{model.name} returned {pred.height} rows for {rows.height}")
        out.append(pl.concat([rows.select(KEEP), pred.select(PRED_COLS)], how="horizontal"))
    return pl.concat(out).with_columns(pl.lit(model.name).alias("model"))


def update_leaderboard(rows: list[dict]) -> pl.DataFrame:
    new = pl.DataFrame(rows)
    keys = ["model", "period"]
    if LEADERBOARD_PATH.exists():
        old = pl.read_csv(LEADERBOARD_PATH)
        old = old.join(new.select(keys), on=keys, how="anti")
        new = pl.concat([old, new], how="diagonal_relaxed")
    new = new.sort("period", "mae")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new.write_csv(LEADERBOARD_PATH)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=list(PERIODS), default="val")
    parser.add_argument("--allow-test", action="store_true", help="required to score the locked test period")
    parser.add_argument("--models", default="all", help="comma-separated names, or 'all'")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked until the final run; pass --allow-test if you mean it")

    dataset = pl.read_parquet(DATASET_PATH)
    train_feats = build_features(dataset, wx="hist")
    test_feats = build_features(dataset, wx="d1")
    start, end = PERIODS[args.period]

    models: list[Forecaster] = [*baselines(), tuned_lgbm()]
    if args.models != "all":
        wanted = set(args.models.split(","))
        models = [m for m in models if m.name in wanted]

    (OUT_DIR / "preds").mkdir(parents=True, exist_ok=True)
    results = []
    for model in models:
        t0 = time.time()
        preds = run(model, train_feats, test_feats, start, end)
        preds.write_parquet(OUT_DIR / "preds" / f"{model.name}_{args.period}.parquet")
        s = score(preds)
        results.append({"model": model.name, "period": args.period, **s,
                        "seconds": round(time.time() - t0, 1)})
        log_run("backtests", f"{model.name} {args.period}", {"model": model.name, "period": args.period}, s)
        print(f"{model.name}: MAE {s['mae']:.0f} ({time.time() - t0:.0f}s)", flush=True)

    board = update_leaderboard(results)
    with pl.Config(tbl_rows=50, tbl_cols=20, float_precision=3, tbl_width_chars=200):
        print(board.filter(pl.col("period") == args.period))


if __name__ == "__main__":
    main()
