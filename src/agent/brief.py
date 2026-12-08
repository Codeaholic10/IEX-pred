"""Daily brief: four lines that explain the agent's signals in plain words.

The brief explains the signals; it never changes them. It is written only from
the four tools in src/agent/tools.py.

Writers (choose with --writer, or BRIEF_WRITER in the environment):
  template  fixed sentences filled in from the tools. Needs no API key and no
            model, so it also runs in the daily GitHub Actions job. The default.

Another writer (a local model, or an LLM API once there is a key in .env) is a
function that takes a Day and returns text, added to WRITERS. It should get its
facts from the same tools (TOOLS in tools.py describes each one), so it cannot
contradict the signals.

Usage:
  python -m src.agent.brief --date 2025-06-12
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from datetime import date

import polars as pl

from src.agent.tools import Day, get_forecast, get_signal, get_top_features, get_weather_outlook, prepare
from src.backtest.battery import EFFICIENCY
from src.features.dataset import DATASET_PATH


def _rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def _signed_rs(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}Rs {abs(x):,.0f}"


def _runs(hours: list[int]) -> list[tuple[int, int]]:
    """Consecutive hours as (first, last + 1): [18, 19, 20, 22] -> [(18, 21), (22, 23)]."""
    runs: list[tuple[int, int]] = []
    for h in sorted(hours):
        if runs and runs[-1][1] == h:
            runs[-1] = (runs[-1][0], h + 1)
        else:
            runs.append((h, h + 1))
    return runs


def _span(a: int, b: int) -> str:
    return f"{a:02d}:00-{b % 24:02d}:00"


def _spans(hours: list[int]) -> str:
    return ", ".join(_span(a, b) for a, b in _runs(hours))


def template_brief(d: Day) -> str:
    f, s, w = get_forecast(d), get_signal(d), get_weather_outlook(d)
    p50 = {h["hour"]: h["p50"] for h in f["hours"]}
    lines = []

    # 1. The day at a glance.
    lo, hi = min(p50, key=p50.get), max(p50, key=p50.get)
    change = round(f["day_mean_rs"] / f["yesterday_mean_rs"] - 1, 2) + 0.0  # + 0.0 turns -0.0 into 0.0
    lines.append(
        f"{d.day:%a %d %b %Y}: prices forecast to average {_rs(f['day_mean_rs'])}/MWh, {change:+.0%} on yesterday "
        f"(lowest {_rs(p50[lo])} at {lo:02d}:00, highest {_rs(p50[hi])} at {hi:02d}:00)."
    )

    # 2. Signals, as runs of consecutive hours.
    parts = []
    for kind in ("rise", "fall"):
        hrs = [h for h in s["hours"] if h["signal"] == kind]
        for a, b in _runs([h["hour"] for h in hrs]):
            move = sum(h["move_pct"] for h in hrs if a <= h["hour"] < b) / (b - a)
            parts.append((a, f"{kind} {_span(a, b)} (about {move:+.0f}%)"))
    if parts:
        lines.append("Signals, high confidence: " + "; ".join(p for _, p in sorted(parts))
                     + ". No strong signal in the other hours.")
    else:
        lines.append("No strong signal: in every hour the forecast band includes yesterday's price.")

    # 3. The battery plan.
    b = s["battery"]
    if b["charge_hours"]:
        buy = sum(p50[h] for h in b["charge_hours"]) / len(b["charge_hours"])
        sell = sum(p50[h] for h in b["discharge_hours"]) / len(b["discharge_hours"])
        lines.append(
            f"Battery: charge {_spans(b['charge_hours'])} (about {_rs(buy)}), discharge "
            f"{_spans(b['discharge_hours'])} (about {_rs(sell)}); forecast gain {_rs(b['forecast_value_rs'])} "
            f"on the 1 MWh cycle."
        )
    else:
        lines.append(f"Battery: sit out; the forecast spread does not cover the {1 - EFFICIENCY:.0%} storage loss.")

    # 4. What drives it, for the hours that matter most.
    signalled = [h["hour"] for h in s["hours"] if h["signal"] != "wait"]
    hours, scope = ((signalled, "signalled hours") if signalled else
                    (b["discharge_hours"], "discharge hours") if b["discharge_hours"] else (None, "the day"))
    drivers = ", ".join(f"{t['label']} ({_signed_rs(t['effect_rs_mwh'])})" for t in get_top_features(d, hours, k=2))
    weather = []
    if w["temp_max_c"] is not None:
        delta = w["temp_max_c_vs_last_week"]
        weather.append(f"top temperature {w['temp_max_c']:.0f} C"
                       + (f" ({delta:+.1f} C on last week)" if delta is not None else ""))
    if w["sunshine_vs_last_week"] is not None:
        weather.append(f"sunshine {w['sunshine_vs_last_week']:+.0f}% on last week")
    lines.append(f"Drivers ({scope}, against an average block): {drivers}."
                 + (f" Weather: {', '.join(weather)}." if weather else ""))
    return "\n".join(lines)


WRITERS: dict[str, Callable[[Day], str]] = {"template": template_brief}


def write_brief(d: Day, writer: str | None = None) -> str:
    name = writer or os.environ.get("BRIEF_WRITER") or "template"
    if name not in WRITERS:
        raise ValueError(f"unknown brief writer {name!r}; available: {sorted(WRITERS)}")
    return WRITERS[name](d)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=date.fromisoformat, help="delivery date (default: the last day in the data)")
    parser.add_argument("--writer", choices=sorted(WRITERS), default=None)
    args = parser.parse_args()
    try:  # BRIEF_WRITER may be set in .env
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    dataset = pl.read_parquet(DATASET_PATH)
    day = args.date or dataset["delivery_date"].max()
    d = prepare(day, dataset)
    print(write_brief(d, args.writer))
    if d.blocks["y"].null_count() == 0:  # a past day: show what happened
        actual = d.hours["y"].mean()
        print(f"\n(Actual average: {_rs(actual)}/MWh against a forecast of {_rs(d.hours['p50'].mean())}.)")


if __name__ == "__main__":
    main()
