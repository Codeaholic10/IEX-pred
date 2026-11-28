"""Daily Indian news intensity on power-market topics, from the GDELT DOC 2.0 API.

For each topic, GDELT returns how many monitored Indian news articles per day
matched the query, and how many articles it monitored that day in total. The
share (matches / total) is used, because GDELT's total coverage changes a lot
over time.

Topics:
  shortage  power cuts, shortages, load shedding, outages
  heat      heatwaves
  coal      coal shortages and stocks
  demand    electricity demand

Timing: GDELT days are UTC. Bids for delivery day D close at 12:00 IST on D-1,
when UTC day D-1 is only half over, so features for day D use news up to the
end of UTC day D-2 (see src/features/build.py).

Layers:
  data/raw/news/{topic}/{year}.json   GDELT timeline as returned
  data/clean/news.parquet             one row per UTC day: {topic}_share, {topic}_count
                                      (null on GDELT outage days)

Usage:
  python -m src.ingest.news
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "news"
CLEAN_PATH = ROOT / "data" / "clean" / "news.parquet"

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
FIRST_DAY = date(2022, 1, 1)
TOPICS = {
    "shortage": '("power cut" OR "power shortage" OR "load shedding" OR "power outage")',
    "heat": '("heatwave" OR "heat wave")',
    "coal": '("coal shortage" OR "coal stock" OR "coal supply")',
    "demand": '"electricity demand"',  # broader phrasings ("peak demand", "power demand") kept hitting 429s
}
PAUSE_S = 20  # GDELT asks for at most one request every 5 seconds, and throttles harder in practice
MAX_RETRIES = 12
HEADERS = {"User-Agent": "iex-forecast research script"}


def fetch(query: str, start: date, end: date) -> list[dict]:
    """Daily [{date, value, norm}] for start..end (inclusive), retrying politely on 429."""
    params = {
        "query": f"{query} sourcecountry:india",
        "mode": "timelinevolraw",
        "format": "json",
        "startdatetime": start.strftime("%Y%m%d000000"),
        "enddatetime": end.strftime("%Y%m%d235959"),
    }
    for attempt in range(1, MAX_RETRIES + 1):
        resp = requests.get(URL, params=params, headers=HEADERS, timeout=120)
        if resp.status_code == 200 and resp.text.lstrip().startswith("{"):
            timeline = resp.json().get("timeline") or [{"data": []}]
            return timeline[0]["data"]
        wait = min(60 * attempt, 300)
        print(f"  GDELT said {resp.status_code}: {resp.text[:60]!r}; waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"GDELT kept refusing {start}..{end}")


def download(start: date, end: date) -> None:
    """One file per topic per calendar year; past years and up-to-date files on disk are skipped."""
    for topic, query in TOPICS.items():
        folder = RAW_DIR / topic
        folder.mkdir(parents=True, exist_ok=True)
        for year in range(start.year, end.year + 1):
            path = folder / f"{year}.json"
            fresh = path.exists() and date.fromtimestamp(path.stat().st_mtime) > end  # written after `end`
            if path.exists() and (year < end.year or fresh):
                continue
            a, b = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
            print(f"{topic:9s} {a} .. {b}", flush=True)
            path.write_text(json.dumps(fetch(query, a, b)), encoding="utf-8")
            time.sleep(PAUSE_S)


def build_clean() -> pl.DataFrame:
    frames = []
    for topic in TOPICS:
        files = sorted((RAW_DIR / topic).glob("*.json"))
        if not files:
            print(f"  no data for {topic!r} yet; left out")
            continue
        rows = [r for f in files for r in json.loads(f.read_text(encoding="utf-8"))]
        t = (
            pl.DataFrame(rows, schema={"date": pl.Utf8, "value": pl.Float64, "norm": pl.Float64})
            .select(
                pl.col("date").str.slice(0, 8).str.strptime(pl.Date, "%Y%m%d").alias("news_date"),
                pl.col("value").alias(f"{topic}_count"),
                (pl.col("value") / pl.col("norm").clip(lower_bound=1) * 1e4).alias(f"{topic}_share"),  # per 10k articles
            )
            .unique("news_date", keep="last")
        )
        frames.append(t)
    out = frames[0]
    for t in frames[1:]:
        out = out.join(t, on="news_date", how="full", coalesce=True)
    # GDELT has outage days with no data at all. Keep every calendar day, with nulls
    # for those (an outage is not "zero news"), so rolling windows stay in days.
    days = pl.date_range(out["news_date"].min(), out["news_date"].max(), "1d", eager=True)
    out = pl.DataFrame({"news_date": days}).join(out, on="news_date", how="left")
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(CLEAN_PATH)
    return out


MAX_GAP_SHARE = 0.10  # more outage days than this and the features are not worth much


def gap_days(df: pl.DataFrame) -> pl.Series:
    """Days on which GDELT returned nothing for any topic."""
    shares = [c for c in df.columns if c.endswith("_share")]
    return df.filter(pl.all_horizontal(pl.col(shares).is_null()))["news_date"]


def validate(df: pl.DataFrame) -> list[str]:
    problems = []
    if df["news_date"].is_duplicated().any():
        problems.append("duplicate days")
    gaps = gap_days(df)
    if gaps.len() > MAX_GAP_SHARE * df.height:
        problems.append(f"{gaps.len()} of {df.height} days have no GDELT data")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    args = parser.parse_args()
    end = datetime.now(UTC).date() - timedelta(days=1)
    download(args.start, end)
    df = build_clean()
    print(f"news table: {df.height} days ({df['news_date'].min()} .. {df['news_date'].max()}) -> {CLEAN_PATH}")
    print(f"  {gap_days(df).len()} GDELT outage days kept as nulls")
    for p in validate(df) or ["Validation passed."]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
