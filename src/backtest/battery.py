"""Battery arbitrage backtest: is the forecast worth money?

A 1 MWh battery that charges and discharges at up to 0.5 MW, and gets back 90%
of the energy it stores (round trip), runs at most one cycle a day. It starts
each day empty. From a price forecast for tomorrow it plans the most profitable
cycle (2 hours of charging, then 2 hours of discharging) and trades only if the
forecast says the cycle pays after losses. It is settled at the prices that
actually cleared:

  profit (Rs) = 0.45 MWh x discharge-hour prices - 0.5 MWh x charge-hour prices

Strategies (each plans the next day from a different price curve):
  perfect         the actual prices: the most this battery could have earned
  lgbm            LightGBM's P50 forecast
  timesfm3_ctx90  TimesFM 3.0's P50 (when its forecasts exist for the period)
  day_before      yesterday's prices (seasonal naive): the baseline to beat
  fixed           no forecast: charge 13:00-15:00, discharge 19:00-21:00, every day

Usage:
  python -m src.backtest.battery
  python -m src.backtest.battery --period test --allow-test
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import polars as pl

from src.backtest.rolling import OUT_DIR, PERIODS

POWER_MW = 0.5
CAPACITY_MWH = 1.0
EFFICIENCY = 0.9  # round trip: 1 MWh bought gives 0.9 MWh sold
STEPS = round(CAPACITY_MWH / POWER_MW)  # hours to fill the battery (2)
BUY_MWH = POWER_MW  # energy bought per charging hour
SELL_MWH = POWER_MW * EFFICIENCY  # energy sold per discharging hour
FIXED_PLAN = ((13, 14), (19, 20))
MODELS = ("lgbm", "timesfm3_ctx90", "day_before")
BATTERY_PATH = OUT_DIR / "battery.csv"


def plan_day(prices: Sequence[float]) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    """Best single cycle for 24 hourly prices: (charge hours, discharge hours, value in Rs).

    Dynamic programming over (charge level, charging hours used). The battery can
    only discharge what it has charged, and charges for at most STEPS hours a day
    (one cycle). Doing nothing is worth 0, so a cycle is planned only if it pays.
    """
    # state (level, used) -> (value, actions so far); actions: +1 charge, -1 discharge, 0 idle
    states: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {(0, 0): (0.0, ())}
    for p in prices:
        nxt: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (level, used), (value, acts) in states.items():
            options = [((level, used), value, 0)]  # idle first: it wins ties
            if level < STEPS and used < STEPS:
                options.append(((level + 1, used + 1), value - BUY_MWH * p, 1))
            if level > 0:
                options.append(((level - 1, used), value + SELL_MWH * p, -1))
            for key, v, a in options:
                if key not in nxt or v > nxt[key][0]:
                    nxt[key] = (v, acts + (a,))
        states = nxt
    value, acts = max(states.values(), key=lambda s: s[0])
    if value <= 0:
        return (), (), 0.0
    return (tuple(h for h, a in enumerate(acts) if a == 1),
            tuple(h for h, a in enumerate(acts) if a == -1), value)


def cycle_value(prices: Sequence[float], charge: Sequence[int], discharge: Sequence[int]) -> float:
    """Rs earned by charging and discharging in the given hours at these prices."""
    return SELL_MWH * sum(prices[h] for h in discharge) - BUY_MWH * sum(prices[h] for h in charge)


def hourly_curves(preds: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """One row per day: actual hourly prices `y` and each model's hourly P50, as lists of 24."""
    first = next(iter(preds.values()))
    out = first.group_by("delivery_date", "hour").agg(pl.col("y").mean())
    for name, p in preds.items():
        out = out.join(p.group_by("delivery_date", "hour").agg(pl.col("p50").mean().alias(name)),
                       on=["delivery_date", "hour"], how="inner")
    return (out.sort("delivery_date", "hour").group_by("delivery_date", maintain_order=True)
            .agg(pl.all().exclude("delivery_date", "hour"), pl.len().alias("hours"))
            .filter(pl.col("hours") == 24).drop("hours"))


def simulate(curves: pl.DataFrame, models: Sequence[str]) -> pl.DataFrame:
    """Plan and settle every day for every strategy; one row per (strategy, day)."""
    rows = []
    for day in curves.iter_rows(named=True):
        actual = day["y"]
        plans = {"perfect": plan_day(actual), **{m: plan_day(day[m]) for m in models},
                 "fixed": (*FIXED_PLAN, cycle_value(actual, *FIXED_PLAN))}
        for strategy, (charge, discharge, planned) in plans.items():
            rows.append({
                "strategy": strategy, "delivery_date": day["delivery_date"],
                "charge_hours": list(charge), "discharge_hours": list(discharge),
                "planned_rs": planned, "profit_rs": cycle_value(actual, charge, discharge),
            })
    return pl.DataFrame(rows)


def summarise(daily: pl.DataFrame) -> pl.DataFrame:
    """Totals per strategy, the share of perfect-foresight profit, and the gain over day_before."""
    traded = pl.col("charge_hours").list.len() > 0
    out = daily.group_by("strategy").agg(
        pl.col("profit_rs").sum().alias("profit_rs"),
        pl.col("profit_rs").mean().alias("profit_per_day_rs"),
        traded.sum().alias("days_traded"),
        (pl.col("profit_rs") > 0).filter(traded).mean().alias("win_rate"),
        pl.len().alias("days"),
    )
    total = dict(zip(out["strategy"], out["profit_rs"]))
    return out.with_columns(
        (pl.col("profit_rs") / total["perfect"] * 100).alias("capture_pct"),
        (pl.col("profit_rs") - total["day_before"]).alias("vs_day_before_rs"),
    ).sort("profit_rs", descending=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--period", choices=list(PERIODS), default="val")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked until the final run; pass --allow-test if you mean it")

    files = {m: OUT_DIR / "preds" / f"{m}_{args.period}.parquet" for m in MODELS}
    preds = {m: pl.read_parquet(f) for m, f in files.items() if f.exists()}
    missing = {"lgbm", "day_before"} - set(preds)
    if missing:
        raise SystemExit(f"run the {args.period} backtest first; missing forecasts: {sorted(missing)}")

    daily = simulate(hourly_curves(preds), list(preds))
    daily.write_parquet(OUT_DIR / "preds" / f"battery_{args.period}.parquet")
    summary = summarise(daily).with_columns(pl.lit(args.period).alias("period"))

    keys = ["strategy", "period"]
    if BATTERY_PATH.exists():
        old = pl.read_csv(BATTERY_PATH)
        summary = pl.concat([old.join(summary.select(keys), on=keys, how="anti"), summary], how="diagonal_relaxed")
    summary = summary.select("strategy", "period", pl.exclude("strategy", "period")).sort(
        "period", "profit_rs", descending=[True, True])
    summary.write_csv(BATTERY_PATH, float_precision=3)
    with pl.Config(tbl_rows=20, tbl_cols=12, float_precision=1, tbl_width_chars=200, thousands_separator=True):
        print(summary.filter(pl.col("period") == args.period))


if __name__ == "__main__":
    main()
