from datetime import date, timedelta

import polars as pl
import pytest

from src.agent.rules import evaluate, hourly, pick_threshold, reference_prices, signals

D = date(2025, 6, 1)


def _hours(rows):
    """rows: (hour, yesterday's price, p10, p50, p90, actual price)."""
    return pl.DataFrame([{"delivery_date": D, "hour": h, "ref": r, "p10": a, "p50": b, "p90": c, "y": y}
                         for h, r, a, b, c, y in rows])


CASES = [
    (18, 5000.0, 5600.0, 6000.0, 7000.0, 6500.0),  # +20%, whole band above yesterday -> rise
    (19, 5000.0, 4800.0, 6000.0, 7000.0, 6500.0),  # +20%, but the band includes 5000  -> wait
    (13, 4000.0, 2000.0, 2500.0, 3000.0, 3500.0),  # -37.5%, whole band below         -> fall
    (14, 4000.0, 4100.0, 4200.0, 4500.0, 3900.0),  # +5%: band above, move too small  -> wait
]


def test_signal_needs_a_big_move_and_a_band_clear_of_yesterdays_price():
    sig = signals(_hours(CASES), threshold=0.10)
    assert sig["signal"].to_list() == ["rise", "wait", "fall", "wait"]
    assert sig["confidence"].to_list() == ["high", "low", "high", "high"]
    assert sig["move"].to_list() == pytest.approx([0.2, 0.2, -0.375, 0.05])


def test_evaluate_scores_signals_against_the_prices_that_cleared():
    e = evaluate(signals(_hours(CASES), threshold=0.10))
    # rise at 18: 6500 - 5000 = +1500; fall at 13: 4000 - 3500 = +500. Both right.
    assert e["signals_per_day"] == 2 and e["hit_rate"] == 1.0 and e["rise_share"] == 0.5
    assert e["mean_edge_rs_mwh"] == pytest.approx(1000) and e["total_edge_rs_mwh"] == pytest.approx(2000)
    # P50 called the direction right at 18, 19 and 13, wrong at 14 (forecast up, price fell).
    assert e["directional_accuracy"] == pytest.approx(0.75)


def test_reference_is_yesterdays_average_for_the_hour():
    ds = pl.DataFrame({"delivery_date": [D] * 8, "hour": [0] * 4 + [1] * 4,
                       "mcp_rs_mwh": [100.0, 200.0, 300.0, 400.0] + [1000.0] * 4})
    ref = reference_prices(ds).sort("hour")
    assert ref["delivery_date"].to_list() == [D + timedelta(days=1)] * 2
    assert ref["ref"].to_list() == [250.0, 1000.0]


def test_hourly_averages_the_blocks_of_each_hour():
    preds = pl.DataFrame({"delivery_date": [D] * 4, "hour": [7, 7, 8, 8], "y": [1.0, 3.0, 5.0, 7.0],
                          "p10": [0.0] * 4, "p50": [2.0, 4.0, 6.0, 8.0], "p90": [9.0] * 4})
    ref = pl.DataFrame({"delivery_date": [D, D], "hour": [7, 8], "ref": [10.0, 20.0]})
    h = hourly(preds, ref)
    assert h["p50"].to_list() == [3.0, 7.0] and h["y"].to_list() == [2.0, 6.0] and h["ref"].to_list() == [10.0, 20.0]


def test_pick_threshold_takes_the_highest_within_tolerance():
    rows = [{"threshold": 0.0, "total_edge_rs_mwh": 100.0}, {"threshold": 0.1, "total_edge_rs_mwh": 96.0},
            {"threshold": 0.2, "total_edge_rs_mwh": 80.0}]
    assert pick_threshold(rows, tolerance=0.05) == 0.1
    assert pick_threshold(rows, tolerance=0.0) == 0.0
