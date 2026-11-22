"""Tune the LightGBM forecaster on the validation year (never on the test year).

Each candidate is scored by a full rolling backtest of its P50 model (monthly
refits, day-ahead weather), so tuning sees exactly what the final model will face.

Search, in two stages to keep it cheap:
  A. target scale x recency weighting (full grid)
  B. tree settings, changed one at a time from the best of stage A

Every run is logged to MLflow (experiment "lgbm-tuning") and to
data/backtests/tuning.csv. Copy the winner into TUNED in src/models/lgbm.py.

Usage:
  python -m src.models.tune
"""

from __future__ import annotations

import itertools
import time

import polars as pl

from src.backtest.metrics import score
from src.backtest.rolling import OUT_DIR, PERIODS, run
from src.backtest.tracking import log_run
from src.features.build import build_features
from src.features.dataset import DATASET_PATH
from src.models.lgbm import LGBMQuantile

TUNING_PATH = OUT_DIR / "tuning.csv"

STAGE_A = [
    {"target": t, "half_life_days": h}
    for t, h in itertools.product(["raw", "cap_share"], [None, 365, 180])
]
STAGE_B = [
    {"params": {"num_leaves": 31}},
    {"params": {"num_leaves": 127}},
    {"params": {"min_data_in_leaf": 30}},
    {"params": {"min_data_in_leaf": 300}},
    {"params": {"feature_fraction": 0.6}},
    {"params": {"learning_rate": 0.03}, "n_estimators": 1000},
    {"n_estimators": 300},
]


def evaluate(config: dict, train_feats: pl.DataFrame, test_feats: pl.DataFrame) -> dict:
    start, end = PERIODS["val"]
    model = LGBMQuantile(quantiles=(0.5,), **config)
    t0 = time.time()
    s = score(run(model, train_feats, test_feats, start, end))
    flat = {
        "target": model.target,
        "half_life_days": model.half_life_days,
        "n_estimators": model.n_estimators,
        **{f"p_{k}": v for k, v in model.params.items()},
    }
    metrics = {k: s[k] for k in ("mae", "rmse", "mae_peak", "mae_cap_blocks", "smape", "daily_spread_mae")}
    log_run("lgbm-tuning", " ".join(f"{k}={v}" for k, v in flat.items()), flat, metrics)
    row = {**flat, **metrics, "seconds": round(time.time() - t0, 1)}
    print(f"  mae {row['mae']:7.1f}  peak {row['mae_peak']:7.1f}  ({row['seconds']}s)  {flat}", flush=True)
    return row


def main() -> None:
    dataset = pl.read_parquet(DATASET_PATH)
    train_feats, test_feats = build_features(dataset, "hist"), build_features(dataset, "d1")

    print("Stage A: target scale x recency weighting")
    rows = [evaluate(c, train_feats, test_feats) for c in STAGE_A]
    best_a = min(zip(rows, STAGE_A), key=lambda r: r[0]["mae"])[1]

    print(f"Stage B: tree settings around {best_a}")
    for change in STAGE_B:
        config = {**best_a, **change, "params": {**best_a.get("params", {}), **change.get("params", {})}}
        rows.append(evaluate(config, train_feats, test_feats))

    table = pl.DataFrame(rows, strict=False).sort("mae")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.write_csv(TUNING_PATH)
    with pl.Config(tbl_rows=30, tbl_cols=20, float_precision=1, tbl_width_chars=220):
        print(table)


if __name__ == "__main__":
    main()
