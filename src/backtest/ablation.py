"""Ablations: what is each input group worth to LightGBM?

Each variant changes one thing from the tuned LightGBM and is scored by the same
rolling backtest on the validation year (P50 only, since this is about accuracy):

  full              tuned LightGBM as on the leaderboard (train hist / test d1 weather)
  no_weather        every wx_* feature removed
  better_weather    tested with short-range weather instead of day-ahead (best case:
                    shows what more accurate weather forecasts would be worth)
  plus_news         adds GDELT news features (needs data/clean/news.parquet)
  no_bids           yesterday's bid and volume features removed (for comparison)

Results: data/backtests/ablations.csv and MLflow experiment "ablations".

Usage:
  python -m src.backtest.ablation
  python -m src.backtest.ablation --only no_weather,plus_news
"""

from __future__ import annotations

import argparse
import time

import polars as pl

from src.backtest.metrics import score
from src.backtest.rolling import OUT_DIR, PERIODS, run
from src.backtest.tracking import log_run
from src.features.build import build_features
from src.features.dataset import DATASET_PATH
from src.ingest import news as news_ingest
from src.models.lgbm import TUNED, LGBMQuantile

ABLATIONS_PATH = OUT_DIR / "ablations.csv"
METRICS = ("mae", "rmse", "mae_peak", "mae_cap_blocks", "smape", "daily_spread_mae")


def variants(feats: dict[str, pl.DataFrame]) -> dict[str, tuple[dict, pl.DataFrame, pl.DataFrame]]:
    """name -> (model overrides, train features, test features)."""
    wx_cols = tuple(c for c in feats["hist"].columns if c.startswith("wx_"))
    bid_cols = tuple(c for c in feats["hist"].columns if "bid" in c or c.startswith("mcv"))
    out = {
        "full": ({}, feats["hist"], feats["d1"]),
        "no_weather": ({"exclude": wx_cols}, feats["hist"], feats["d1"]),
        "better_weather": ({}, feats["hist"], feats["hist"]),
        "no_bids": ({"exclude": bid_cols}, feats["hist"], feats["d1"]),
    }
    if "hist_news" in feats:
        out["plus_news"] = ({}, feats["hist_news"], feats["d1_news"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help="comma-separated variant names")
    args = parser.parse_args()

    dataset = pl.read_parquet(DATASET_PATH)
    feats = {"hist": build_features(dataset, "hist"), "d1": build_features(dataset, "d1")}
    if news_ingest.CLEAN_PATH.exists():
        news = pl.read_parquet(news_ingest.CLEAN_PATH)
        feats["hist_news"] = build_features(dataset, "hist", news=news)
        feats["d1_news"] = build_features(dataset, "d1", news=news)
    else:
        print("no news table; run `python -m src.ingest.news` to include plus_news")

    chosen = variants(feats)
    if args.only:
        chosen = {k: v for k, v in chosen.items() if k in set(args.only.split(","))}

    rows = []
    start, end = PERIODS["val"]
    for name, (overrides, train, test) in chosen.items():
        t0 = time.time()
        model = LGBMQuantile(name=name, **{**TUNED, "calibrate_days": None, "quantiles": (0.5,), **overrides})
        s = score(run(model, train, test, start, end))
        row = {"variant": name, **{k: s[k] for k in METRICS}, "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        log_run("ablations", name, {"variant": name}, {k: s[k] for k in METRICS})
        print(f"  {name:15s} MAE {s['mae']:6.1f}  peak {s['mae_peak']:6.1f}  ({row['seconds']}s)", flush=True)

    new = pl.DataFrame(rows)
    if ABLATIONS_PATH.exists():
        old = pl.read_csv(ABLATIONS_PATH).join(new.select("variant"), on="variant", how="anti")
        new = pl.concat([old, new], how="diagonal_relaxed")
    full_mae = new.filter(pl.col("variant") == "full")["mae"]
    if full_mae.len():
        pct = ((pl.col("mae") / full_mae.item() - 1) * 100).round(1)
        new = new.with_columns(pl.when(pct == 0).then(0.0).otherwise(pct).alias("mae_vs_full_pct"))  # no "-0.0"
    new.sort("mae").write_csv(ABLATIONS_PATH)
    with pl.Config(tbl_rows=20, float_precision=1, tbl_width_chars=160):
        print(new.sort("mae"))


if __name__ == "__main__":
    main()
