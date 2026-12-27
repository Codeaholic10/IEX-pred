"""Download archived weather forecasts from Open-Meteo for big demand centres and
renewable sites, and resample them onto the 15-minute IEX block grid.

Why forecasts and not observed weather: on the real day we only have a forecast,
so the model must learn from forecasts too.

Two sources, stored side by side:
  hist  Historical Forecast API: the first hours of each model run stitched together.
        Covers the whole price history (from 2022), but its lead time is short
        (0-6 h), so it is a little more accurate than what a trader has at D-1.
  d1    Previous Runs API, "previous_day1": the forecast made 24 h before each hour.
        This is what a trader really has when bidding. Complete from 2024-02-17.

Train on `hist` for long history; evaluate on `d1` to measure the honesty gap.

For the live forecast of tomorrow (src/live/daily.py), `live_forecast` takes
Open-Meteo's latest run instead: in the morning the Previous Runs API does not
yet have the 24-hour-old forecast for tomorrow's later hours.

Layers:
  data/raw/weather/{source}/{location}/{year}.json   hourly data, UTC, as returned
  data/clean/weather.parquet                          one row per 15-min block (IST)

Usage:
  python -m src.ingest.weather                 # everything up to tomorrow
  python -m src.ingest.weather --start 2025-01-01
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "weather"
CLEAN_PATH = ROOT / "data" / "clean" / "weather.parquet"

FIRST_DAY = date(2022, 4, 1)  # matches the first IEX 15-min day

# name -> (lat, lon). Demand centres first, then solar and wind sites.
LOCATIONS: dict[str, tuple[float, float]] = {
    "delhi": (28.61, 77.21),
    "mumbai": (19.08, 72.88),
    "chennai": (13.08, 80.27),
    "kolkata": (22.57, 88.36),
    "ahmedabad": (23.02, 72.57),
    "hyderabad": (17.39, 78.49),
    "lucknow": (26.85, 80.95),
    "bengaluru": (12.97, 77.59),
    "bhadla": (27.54, 71.92),  # Rajasthan solar park
    "bhuj": (23.25, 69.67),  # Kutch wind and solar
    "tirunelveli": (8.73, 77.70),  # Tamil Nadu wind belt
}

# Open-Meteo variable -> short column name
VARIABLES: dict[str, str] = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "rh_pct",
    "precipitation": "precip_mm",
    "cloud_cover": "cloud_pct",
    "shortwave_radiation": "ghi_wm2",
    "wind_speed_10m": "wind10_kmh",
    "wind_speed_100m": "wind100_kmh",
}
# These are totals or means over the hour *before* the timestamp; the rest are
# values at the timestamp.
PRECEDING_HOUR_VARS = {"precipitation", "shortwave_radiation"}

SOURCES = {
    "hist": {
        "url": "https://historical-forecast-api.open-meteo.com/v1/forecast",
        "suffix": "",
        "first_day": FIRST_DAY,
    },
    "d1": {
        "url": "https://previous-runs-api.open-meteo.com/v1/forecast",
        "suffix": "_previous_day1",
        "first_day": date(2024, 2, 17),  # first day every variable is filled
    },
}

LIVE_URL = "https://api.open-meteo.com/v1/forecast"
# Serves the same latest forecast from another server, for when LIVE_URL is down.
LIVE_BACKUP_URL = SOURCES["hist"]["url"]

IST_OFFSET = timedelta(hours=5, minutes=30)
REQUEST_PAUSE_S = 1.5
MAX_RETRIES = 4


# ---------------------------------------------------------------- download


def _get_hourly(url: str, lat: float, lon: float, start: date, end: date, suffix: str = "") -> dict:
    """Open-Meteo's hourly dict (UTC) for start..end, keys renamed to plain variable names."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(v + suffix for v in VARIABLES),
        "timezone": "GMT",
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, params=params, timeout=120)
            resp.raise_for_status()
            hourly = resp.json()["hourly"]
            return {k.removesuffix(suffix) if suffix else k: v for k, v in hourly.items()}
        except (requests.RequestException, KeyError) as exc:
            if attempt == MAX_RETRIES:
                raise
            wait = REQUEST_PAUSE_S * 4**attempt
            print(f"  request failed ({exc}); retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch(source: str, lat: float, lon: float, start: date, end: date) -> dict:
    """Return Open-Meteo's hourly dict (UTC) for start..end, keys renamed to plain variable names."""
    cfg = SOURCES[source]
    return _get_hourly(cfg["url"], lat, lon, start, end, cfg["suffix"])


def merge_hourly(old: dict, new: dict) -> dict:
    """Combine two hourly dicts by time; where both have an hour, `new` wins."""
    keys = list(old)
    out = {k: list(old[k]) for k in keys}
    index = {t: i for i, t in enumerate(out["time"])}
    for j, t in enumerate(new["time"]):
        if t not in index:
            index[t] = len(out["time"])
            for k in keys:
                out[k].append(None)
        for k in keys:
            out[k][index[t]] = new[k][j] if k in new else None
    order = sorted(range(len(out["time"])), key=lambda i: out["time"][i])
    return {k: [out[k][i] for i in order] for k in keys}


def year_ranges(start: date, end: date) -> list[tuple[int, date, date]]:
    """UTC request ranges per calendar year. Each starts a day early so that IST
    midnight (18:30 UTC the day before) is covered."""
    out = []
    for year in range(start.year, end.year + 1):
        a = max(start, date(year, 1, 1)) - timedelta(days=1)
        b = min(end, date(year, 12, 31))
        out.append((year, a, b))
    return out


def download(start: date, end: date, sources: list[str] | None = None, recent_days: int | None = None) -> None:
    """Save raw yearly files. Past years on disk are skipped; the latest year is re-downloaded.

    With `recent_days`, a latest-year file already on disk is topped up instead:
    only its last `recent_days` days onward are fetched and merged in. The daily
    job uses this to stay well inside Open-Meteo's rate limits.
    """
    for source in sources or list(SOURCES):
        src_start = max(start, SOURCES[source]["first_day"])
        if src_start > end:
            continue
        for name, (lat, lon) in LOCATIONS.items():
            folder = RAW_DIR / source / name
            folder.mkdir(parents=True, exist_ok=True)
            for year, a, b in year_ranges(src_start, end):
                path = folder / f"{year}.json"
                if path.exists() and year < end.year:
                    continue
                old = json.loads(path.read_text(encoding="utf-8")) if path.exists() and recent_days else None
                if old and old["time"]:
                    last = date.fromisoformat(old["time"][-1][:10])
                    a = max(a, min(last, b) - timedelta(days=recent_days))
                print(f"{source:4s} {name:12s} {a} .. {b}")
                new = fetch(source, lat, lon, a, b)
                path.write_text(json.dumps(merge_hourly(old, new) if old else new), encoding="utf-8")
                time.sleep(REQUEST_PAUSE_S)


def live_forecast(day: date) -> pl.DataFrame:
    """Open-Meteo's latest forecast for `day`'s 96 blocks (IST), in the `_d1` columns.

    If LIVE_URL still fails after its retries, this site and the remaining ones
    are fetched from LIVE_BACKUP_URL.
    """
    out = None
    url = LIVE_URL
    for name, (lat, lon) in LOCATIONS.items():
        # IST midnight is 18:30 UTC the day before, so ask for both UTC days.
        first = day - timedelta(days=1)
        try:
            hourly = _get_hourly(url, lat, lon, first, day)
        except (requests.RequestException, KeyError) as exc:
            if url == LIVE_BACKUP_URL:
                raise
            print(f"  live forecast server failed ({exc}); switching to the backup")
            url = LIVE_BACKUP_URL
            hourly = _get_hourly(url, lat, lon, first, day)
        blocks = (
            to_blocks(hourly)
            .filter(pl.col("ts").dt.date() == day)
            .rename({v: f"{VARIABLES[v]}_{name}_d1" for v in VARIABLES})
        )
        out = blocks if out is None else out.join(blocks, on="ts", how="inner")
        time.sleep(REQUEST_PAUSE_S)
    if out is None or out.height != 96:
        raise RuntimeError(f"live forecast for {day} has {0 if out is None else out.height} blocks, not 96")
    return out


# ------------------------------------------------------------------- clean


def to_blocks(hourly: dict) -> pl.DataFrame:
    """Turn one location's hourly UTC dict into 15-min IST rows.

    Values at a timestamp (temperature, wind, ...) are interpolated linearly.
    Values over the preceding hour (rain, radiation) are spread evenly over the
    four blocks of that hour.
    """
    df = (
        pl.DataFrame({k: v for k, v in hourly.items() if k == "time" or k in VARIABLES})
        .with_columns(
            (pl.col("time").str.strptime(pl.Datetime("us"), "%Y-%m-%dT%H:%M") + IST_OFFSET).alias("ts")
        )
        .drop("time")
        .with_columns(pl.col(v).cast(pl.Float64) for v in VARIABLES)
        .unique("ts", keep="last")
        .sort("ts")
    )
    grid = pl.DataFrame(
        {"ts": pl.datetime_range(df["ts"].min() - timedelta(hours=1), df["ts"].max(), "15m", eager=True)}
    )

    instant = [v for v in VARIABLES if v not in PRECEDING_HOUR_VARS]
    point = grid.join(df.select("ts", *instant), on="ts", how="left").with_columns(
        pl.col(v).interpolate() for v in instant
    )
    # Shift interval values to the start of the hour they describe, then fill
    # the next three 15-min blocks with the same value.
    interval = (
        df.select(pl.col("ts") - timedelta(hours=1), *PRECEDING_HOUR_VARS)
        .pipe(lambda d: grid.join(d, on="ts", how="left"))
        .with_columns(pl.col(v).forward_fill(limit=3) for v in PRECEDING_HOUR_VARS)
    )
    # Keep only blocks where both kinds are known: interpolation needs an hour on
    # each side, and the block at the last timestamp has no "next hour" yet.
    first, last = df["ts"].min(), df["ts"].max() - timedelta(minutes=15)
    return (
        point.join(interval, on="ts")
        .filter(pl.col("ts").is_between(first, last))
        .select("ts", *VARIABLES)
    )


def build_clean(start: date = FIRST_DAY, end: date | None = None) -> pl.DataFrame:
    """Combine all raw files into one wide table: ts + {var}_{location} [+ _d1]."""
    end = end or _tomorrow_ist()
    grid = pl.DataFrame(
        {"ts": pl.datetime_range(datetime.combine(start, datetime.min.time()),
                                 datetime.combine(end, datetime.min.time()) + timedelta(hours=23, minutes=45),
                                 "15m", eager=True)}
    )
    out = grid
    for source in SOURCES:
        tag = "" if source == "hist" else f"_{source}"
        for name in LOCATIONS:
            files = sorted((RAW_DIR / source / name).glob("*.json"))
            if not files:
                continue
            parts = [to_blocks(json.loads(f.read_text(encoding="utf-8"))) for f in files]
            blocks = pl.concat(parts).unique("ts", keep="last")
            blocks = blocks.rename({v: f"{VARIABLES[v]}_{name}{tag}" for v in VARIABLES})
            out = out.join(blocks, on="ts", how="left")
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(CLEAN_PATH)
    return out


# ------------------------------------------------------------------ checks


def validate(df: pl.DataFrame) -> list[str]:
    """Report gaps per source. Missing d1 values before its first day are expected."""
    problems = []
    if df["ts"].is_duplicated().any():
        problems.append("duplicate timestamps")
    for source, cfg in SOURCES.items():
        tag = "" if source == "hist" else f"_{source}"
        cols = [c for c in df.columns if c != "ts" and (c.endswith(tag) if tag else not c.endswith("_d1"))]
        if not cols:
            problems.append(f"{source}: no columns")
            continue
        window = df.filter(pl.col("ts") >= datetime.combine(cfg["first_day"], datetime.min.time()))
        nulls = window.select(pl.sum_horizontal(pl.col(cols).is_null()).alias("n")).filter(pl.col("n") > 0)
        if nulls.height:
            bad = window.filter(pl.sum_horizontal(pl.col(cols).is_null()) > 0)["ts"]
            problems.append(
                f"{source}: {bad.len()} blocks with missing values ({bad.min()} .. {bad.max()})"
            )
    return problems


def _tomorrow_ist() -> date:
    return (datetime.utcnow() + IST_OFFSET).date() + timedelta(days=1)


# --------------------------------------------------------------------- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    parser.add_argument("--end", type=date.fromisoformat, default=None, help="default: tomorrow, IST")
    parser.add_argument("--source", choices=list(SOURCES), action="append", help="default: all")
    args = parser.parse_args()

    end = args.end or _tomorrow_ist()
    download(max(args.start, FIRST_DAY), end, args.source)
    df = build_clean(FIRST_DAY, end)
    print(f"weather table: {df.height:,} blocks x {df.width - 1} columns -> {CLEAN_PATH}")
    problems = validate(df)
    if problems:
        print("Data problems:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("Validation passed.")


if __name__ == "__main__":
    main()
