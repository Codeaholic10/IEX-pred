"""Trading signals from a day-ahead forecast: rise, fall or wait, for each hour.

The agent decides with fixed rules, never with a language model, so every
decision can be tested and the backtest measures the forecast, not the wording.
For each hour of delivery day D (its four 15-minute blocks averaged):

  ref         D-1's price for that hour: the latest cleared price when bids close
  move        P50 / ref - 1
  confidence  high when the P10-P90 band lies wholly above ref (or wholly below);
              low when the band includes "no change"
  signal      rise / fall when |move| > THRESHOLD and confidence is high;
              otherwise wait ("no strong signal")

The daily battery plan (which hours to charge and discharge) is in
src/backtest/battery.py.

Usage:
  python -m src.agent.rules                       # threshold grid on val
  python -m src.agent.rules --period test --allow-test
"""

from __future__ import annotations

import argparse
from datetime import timedelta

import polars as pl

from src.backtest.rolling import OUT_DIR, PERIODS
from src.features.dataset import DATASET_PATH

# Chosen on the validation year by `pick_threshold`. The confidence rule already
# filters hard (the whole P10-P90 band must clear yesterday's price), so the total
# realised edge peaks with no threshold at all and falls only slowly: 0% gives 4.5
# signals a day at an 84% hit rate, 10% gives 3.8 a day at 89% and keeps 96% of the
# total. The agent takes the cleaner set.
THRESHOLD = 0.10
GRID = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
TOLERANCE = 0.05  # give up at most 5% of the best total edge for fewer, surer signals
MIN_REF = 100.0  # Rs/MWh; keeps the % move finite on near-zero prices
SIGNALS_PATH = OUT_DIR / "signals.csv"


def reference_prices(dataset: pl.DataFrame) -> pl.DataFrame:
    """Per (delivery_date D, hour): D-1's average price for that hour, as `ref`."""
    return (
        dataset.group_by("delivery_date", "hour")
        .agg(pl.col("mcp_rs_mwh").mean().alias("ref"))
        .with_columns(pl.col("delivery_date") + timedelta(days=1))
    )


def hourly(preds: pl.DataFrame, ref: pl.DataFrame) -> pl.DataFrame:
    """Average the 96 block forecasts into 24 hours and attach yesterday's price.

    `preds` needs delivery_date, hour, p10, p50, p90 and, for scoring, y.
    """
    cols = [c for c in ("y", "p10", "p50", "p90") if c in preds.columns]
    return (
        preds.group_by("delivery_date", "hour")
        .agg(pl.col(c).mean() for c in cols)
        .join(ref, on=["delivery_date", "hour"], how="left")
        .sort("delivery_date", "hour")
    )


def signals(hours: pl.DataFrame, threshold: float = THRESHOLD) -> pl.DataFrame:
    """Add move, confidence and signal (rise / fall / wait) to hourly forecasts."""
    ref = pl.col("ref")
    above, below = pl.col("p10") > ref, pl.col("p90") < ref
    move = (pl.col("p50") - ref) / ref.clip(lower_bound=MIN_REF)
    return hours.with_columns(move.alias("move")).with_columns(
        pl.when(above | below).then(pl.lit("high")).otherwise(pl.lit("low")).alias("confidence"),
        pl.when((pl.col("move") > threshold) & above).then(pl.lit("rise"))
        .when((pl.col("move") < -threshold) & below).then(pl.lit("fall"))
        .otherwise(pl.lit("wait")).alias("signal"),
    )


def evaluate(sig: pl.DataFrame) -> dict[str, float]:
    """How the signals did against the prices that cleared.

      signals_per_day       rise/fall hours per day (out of 24)
      hit_rate              share of signals where the price moved that way
      mean_edge_rs_mwh      average realised move in the signalled direction
      total_edge_rs_mwh     the same, summed: what 1 MW on every signal would gain
      directional_accuracy  share of all hours where P50 got the direction of the
                            move from yesterday right (hours with no move skipped)
    """
    realised = (
        pl.when(pl.col("signal") == "rise").then(pl.col("y") - pl.col("ref"))
        .when(pl.col("signal") == "fall").then(pl.col("ref") - pl.col("y"))
    )
    acted = sig.with_columns(realised.alias("edge")).filter(pl.col("signal") != "wait")
    moved = sig.filter((pl.col("y") != pl.col("ref")) & (pl.col("p50") != pl.col("ref")))
    same_way = ((pl.col("p50") - pl.col("ref")).sign() == (pl.col("y") - pl.col("ref")).sign()).mean()
    days = sig["delivery_date"].n_unique()
    return {
        "signals_per_day": acted.height / days,
        "rise_share": (acted["signal"] == "rise").mean() if acted.height else 0.0,
        "hit_rate": (acted["edge"] > 0).mean() if acted.height else 0.0,
        "mean_edge_rs_mwh": acted["edge"].mean() if acted.height else 0.0,
        "total_edge_rs_mwh": acted["edge"].sum(),
        "directional_accuracy": moved.select(same_way).item() if moved.height else 0.0,
        "days": days,
    }


def pick_threshold(rows: list[dict], tolerance: float = TOLERANCE) -> float:
    """The highest threshold whose total edge is within `tolerance` of the best one."""
    best = max(r["total_edge_rs_mwh"] for r in rows)
    return max(r["threshold"] for r in rows if r["total_edge_rs_mwh"] >= (1 - tolerance) * best)


def save(rows: list[dict]) -> pl.DataFrame:
    new = pl.DataFrame(rows)
    keys = ["model", "period", "threshold"]
    if SIGNALS_PATH.exists():
        old = pl.read_csv(SIGNALS_PATH)
        new = pl.concat([old.join(new.select(keys), on=keys, how="anti"), new], how="diagonal_relaxed")
    new = new.sort("period", "model", "threshold", descending=[True, False, False])
    new.write_csv(SIGNALS_PATH, float_precision=4)
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=list(PERIODS), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--model", default="lgbm", help="whose forecasts to trade on")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked until the final run; pass --allow-test if you mean it")

    preds = pl.read_parquet(OUT_DIR / "preds" / f"{args.model}_{args.period}.parquet")
    hours = hourly(preds, reference_prices(pl.read_parquet(DATASET_PATH)))
    # Tune on val only; the test year uses the threshold chosen there.
    grid = GRID if args.period == "val" else [THRESHOLD]
    rows = [{"model": args.model, "period": args.period, "threshold": t, **evaluate(signals(hours, t))} for t in grid]
    table = save(rows).filter((pl.col("model") == args.model) & (pl.col("period") == args.period))
    with pl.Config(tbl_rows=30, tbl_cols=12, float_precision=3, tbl_width_chars=200):
        print(table)
    if args.period == "val":
        print(f"pick_threshold: {pick_threshold(rows):.2f} (THRESHOLD in this file: {THRESHOLD:.2f})")


if __name__ == "__main__":
    main()
