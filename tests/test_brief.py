import json
from datetime import date, timedelta

import polars as pl
import pytest

from src.agent import tools
from src.agent.brief import _runs, _span, write_brief
from src.agent.rules import signals
from src.models.lgbm import LGBMQuantile
from tests.test_leakage import START, _synthetic_dataset

D = date(2025, 6, 12)


class FakeModel:
    """Stands in for LightGBM: fixed SHAP values for every block."""

    target = "raw"

    def contributions(self, rows, quantile=0.5):
        n = rows.height
        return pl.DataFrame({"hour": [900.0] * n, "wx_temp_max": [800.0] * n, "price_lag1d": [-300.0] * n})


def _day() -> tools.Day:
    """Flat 4,000 except a cheap 13:00-15:00 and a dear 18:00-21:00; yesterday was 4,000 all day."""
    p50 = {13: 2000.0, 14: 2000.0, 18: 5000.0, 19: 5500.0, 20: 5500.0}
    band = {13: (1500.0, 3000.0), 14: (1500.0, 3000.0), 18: (4600.0, 5600.0), 19: (4600.0, 6000.0),
            20: (4600.0, 6000.0)}
    hours = pl.DataFrame([
        {"delivery_date": D, "hour": h, "ref": 4000.0, "p50": p50.get(h, 4000.0),
         "p10": band.get(h, (3500.0, 4500.0))[0], "p90": band.get(h, (3500.0, 4500.0))[1]}
        for h in range(24)
    ])
    weather = pl.DataFrame({
        "delivery_date": [D - timedelta(days=1), D],
        "wx_temp_day_mean": [30.0, 32.0], "wx_temp_day_max": [38.0, 41.0],
        "wx_ghi_day_sum": [1000.0, 900.0], "wx_cloud_mean": [20.0, 30.0],
    })
    rows = pl.DataFrame({"hour": list(range(24)) * 4})
    return tools.Day(D, blocks=pl.DataFrame(), hours=signals(hours, 0.10), weather=weather, rows=rows,
                     model=FakeModel())


def test_template_brief_reads_the_tools():
    assert write_brief(_day(), "template").splitlines() == [
        "Thu 12 Jun 2025: prices forecast to average Rs 4,000/MWh, +0% on yesterday "
        "(lowest Rs 2,000 at 13:00, highest Rs 5,500 at 19:00).",
        "Signals, high confidence: fall 13:00-15:00 (about -50%); rise 18:00-21:00 (about +33%). "
        "No strong signal in the other hours.",
        "Battery: charge 13:00-15:00 (about Rs 2,000), discharge 19:00-21:00 (about Rs 5,500); "
        "forecast gain Rs 2,950 on the 1 MWh cycle.",
        "Drivers (signalled hours, against an average block): the hottest city's temperature (+Rs 800), "
        "yesterday's price for the block (-Rs 300). Weather: top temperature 41 C (+3.0 C on last week), "
        "sunshine -10% on last week.",
    ]


def test_brief_says_so_when_there_is_no_signal_and_no_trade():
    d = _day()
    flat = d.hours.with_columns(pl.lit(4000.0).alias("p50"), pl.lit(3500.0).alias("p10"), pl.lit(4500.0).alias("p90"))
    d.hours = signals(flat.drop("move", "confidence", "signal"), 0.10)
    lines = write_brief(d).splitlines()
    assert lines[1].startswith("No strong signal")
    assert lines[2].startswith("Battery: sit out")
    assert lines[3].startswith("Drivers (the day")


def test_unknown_writer_is_rejected():
    with pytest.raises(ValueError, match="unknown brief writer"):
        write_brief(_day(), "nope")


def test_hour_runs_and_spans():
    assert _runs([22, 18, 19, 20]) == [(18, 21), (22, 23)]
    assert _span(22, 24) == "22:00-00:00"


def test_prepare_and_every_tool_on_real_features():
    ds = _synthetic_dataset()
    day = START + timedelta(days=40)
    small = LGBMQuantile(n_estimators=20, params={"min_data_in_leaf": 20, "num_threads": 1})
    d = tools.prepare(day, ds, model=small)
    assert d.blocks.height == 96 and d.hours.height == 24
    assert d.hours["ref"].null_count() == 0
    for name, tool in tools.TOOLS.items():
        json.dumps(tool["function"](d))  # plain Python types only, ready for an LLM later
    assert len(tools.get_top_features(d, [18, 19], k=3)) == 3
    assert len(write_brief(d).splitlines()) == 4
