from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.backtest.battery import BUY_MWH, SELL_MWH, cycle_value, hourly_curves, plan_day, simulate, summarise


def _flat(v: float = 3000.0) -> list[float]:
    return [v] * 24


def _feasible(charge, discharge) -> bool:
    """The battery never discharges more than it has charged so far."""
    level = 0
    for h in range(24):
        level += (h in charge) - (h in discharge)
        if level < 0:
            return False
    return True


def test_plan_charges_in_cheap_hours_and_discharges_later_in_dear_ones():
    p = _flat()
    p[13] = p[14] = 1000.0
    p[19] = p[20] = 9000.0
    charge, discharge, value = plan_day(p)
    assert charge == (13, 14) and discharge == (19, 20)
    assert value == pytest.approx(SELL_MWH * 18000 - BUY_MWH * 2000)  # 8,100 - 1,000


def test_battery_cannot_discharge_before_it_has_charged():
    p = _flat()
    p[0] = p[1] = 9000.0  # the dearest hours come first, while the battery is empty
    p[13] = p[14] = 1000.0
    charge, discharge, _ = plan_day(p)
    assert charge == (13, 14) and min(discharge) > 14 and _feasible(charge, discharge)


def test_no_trade_when_the_spread_does_not_cover_the_losses():
    p = _flat()
    p[19] = p[20] = 3300.0  # 0.45 x 6,600 = 2,970 < 0.5 x 6,000
    assert plan_day(p) == ((), (), 0.0)


def test_at_most_one_cycle_a_day():
    p = [1000.0, 9000.0] * 12  # cheap and dear hours alternate all day
    charge, discharge, value = plan_day(p)
    assert len(charge) == 2 and len(discharge) == 2 and _feasible(charge, discharge)
    assert value == pytest.approx(SELL_MWH * 18000 - BUY_MWH * 2000)


def test_cycle_value_settles_at_the_given_prices():
    p = list(range(24))
    assert cycle_value(p, (1, 2), (20, 21)) == pytest.approx(0.45 * 41 - 0.5 * 3)


def test_perfect_foresight_is_the_ceiling_for_every_strategy():
    rng = np.random.default_rng(0)
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(10)]
    y = rng.uniform(1000, 10000, (10, 96))
    grid = {"delivery_date": [d for d in days for _ in range(96)], "hour": [b // 4 for b in range(96)] * 10}
    preds = {
        "lgbm": pl.DataFrame({**grid, "y": y.ravel(), "p50": (y + rng.normal(0, 1500, y.shape)).ravel()}),
        "day_before": pl.DataFrame({**grid, "y": y.ravel(), "p50": rng.uniform(1000, 10000, y.size)}),
    }
    daily = simulate(hourly_curves(preds), ["lgbm", "day_before"])
    assert set(daily["strategy"]) == {"perfect", "lgbm", "day_before", "fixed"}
    best = daily.filter(pl.col("strategy") == "perfect").select("delivery_date", pl.col("profit_rs").alias("best"))
    assert (daily.join(best, on="delivery_date")["profit_rs"] <= best.join(daily, on="delivery_date")["best"] + 1e-6).all()

    summary = summarise(daily)
    pct = dict(zip(summary["strategy"], summary["capture_pct"]))
    assert pct["perfect"] == pytest.approx(100) and all(v <= 100 + 1e-9 for v in pct.values())
    assert summary.filter(pl.col("strategy") == "day_before")["vs_day_before_rs"].item() == 0
