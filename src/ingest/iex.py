"""Download IEX Day-Ahead Market (DAM) 15-minute data.

Source: the DAM "Market Snapshot" page on iexindia.com. The page is server-rendered
and embeds every row of the requested date range as JSON, so one request per
calendar month returns that month's 96 blocks per day.

15-minute data exists from delivery date 2022-04-01 onwards.

Layers:
  data/raw/iex_dam/YYYY-MM.json   records exactly as the site returned them
  data/clean/iex_dam.parquet      typed table, one row per 15-min block

Usage:
  python -m src.ingest.iex                      # full history up to tomorrow
  python -m src.ingest.iex --start 2025-01-01   # from a given date
  python -m src.ingest.iex --refresh-recent 2   # re-download the last 2 months
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import requests

URL = "https://www.iexindia.com/market-data/day-ahead-market/market-snapshot"
FIRST_DAY = date(2022, 4, 1)  # first delivery day with 15-min blocks
BLOCKS_PER_DAY = 96

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "iex_dam"
CLEAN_PATH = ROOT / "data" / "clean" / "iex_dam.parquet"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
}
REQUEST_PAUSE_S = 3.0  # be polite: one request every few seconds
MAX_RETRIES = 4

# One embedded block record, e.g.
# {\"date\":\"01-04-2022\",\"period\":\"00:00 - 00:15\",\"purchase_bid\":\"17593.10\",...}
# Summary rows ("Max (MW)", "Avg (MW)", ...) are skipped because their period is not a time range.
_RECORD_RE = re.compile(
    r'\{\\"date\\":\\"\d{2}-\d{2}-\d{4}\\",\\"period\\":\\"\d{2}:\d{2} - \d{2}:\d{2}\\"[^{}]*\}'
)


# ---------------------------------------------------------------- download


def fetch_range(start: date, end: date, session: requests.Session | None = None) -> str:
    """Return the page HTML for delivery dates start..end (inclusive, at most ~31 days)."""
    params = {
        "interval": "ONE_FOURTH_HOUR",
        "dp": "SELECT_RANGE",
        "showGraph": "false",
        "fromDate": start.strftime("%d-%m-%Y"),
        "toDate": end.strftime("%d-%m-%Y"),
    }
    http = session or requests.Session()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = http.get(URL, params=params, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            if attempt == MAX_RETRIES:
                raise
            wait = REQUEST_PAUSE_S * 2**attempt
            print(f"  request failed ({exc}); retrying in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def parse_records(html: str) -> list[dict]:
    """Extract the per-block records embedded in the page, deduplicated, in page order."""
    seen: set[tuple[str, str]] = set()
    records = []
    for match in _RECORD_RE.finditer(html):
        rec = json.loads(match.group(0).replace('\\"', '"'))
        key = (rec["date"], rec["period"])
        if key not in seen:
            seen.add(key)
            records.append(rec)
    return records


def month_ranges(start: date, end: date) -> list[tuple[date, date]]:
    """Split start..end into calendar-month chunks."""
    chunks = []
    cur = start
    while cur <= end:
        next_month = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        chunk_end = min(end, next_month - timedelta(days=1))
        chunks.append((cur, chunk_end))
        cur = next_month
    return chunks


def download(start: date, end: date, refresh_recent: int = 1) -> None:
    """Save raw monthly JSON files for start..end.

    Months already on disk are skipped, except the last `refresh_recent` months,
    which are re-downloaded because they may have been incomplete last time.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    chunks = month_ranges(start, end)
    refresh_from = len(chunks) - refresh_recent
    session = requests.Session()
    for i, (a, b) in enumerate(chunks):
        path = RAW_DIR / f"{a:%Y-%m}.json"
        if path.exists() and i < refresh_from:
            continue
        print(f"Downloading {a} .. {b}")
        records = parse_records(fetch_range(a, b, session))
        if not records:
            print(f"  no records for {a:%Y-%m} (not published yet?)")
            continue
        path.write_text(json.dumps(records), encoding="utf-8")
        days = len({r["date"] for r in records})
        print(f"  saved {len(records)} blocks over {days} days -> {path.name}")
        time.sleep(REQUEST_PAUSE_S)


# ------------------------------------------------------------------- clean


def _to_float(col: str) -> pl.Expr:
    return pl.col(col).str.replace_all(",", "").cast(pl.Float64, strict=False)


def build_clean() -> pl.DataFrame:
    """Combine all raw month files into one typed table and write it as Parquet."""
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No raw files in {RAW_DIR}; run the download first.")
    rows = [rec for f in files for rec in json.loads(f.read_text(encoding="utf-8"))]
    raw = pl.DataFrame(rows, schema={k: pl.Utf8 for k in rows[0]}, strict=False)

    df = (
        raw.with_columns(
            pl.col("date").str.strptime(pl.Date, "%d-%m-%Y").alias("delivery_date"),
            pl.col("period").str.slice(0, 5).alias("start_hhmm"),
        )
        .with_columns(
            (
                pl.col("start_hhmm").str.slice(0, 2).cast(pl.Int32) * 4
                + pl.col("start_hhmm").str.slice(3, 2).cast(pl.Int32) // 15
                + 1
            ).alias("block"),
        )
        .with_columns(
            # Block start time in IST (naive timestamps are IST throughout the project).
            (
                pl.col("delivery_date").cast(pl.Datetime("us"))
                + pl.duration(minutes=(pl.col("block") - 1) * 15)
            ).alias("ts"),
            _to_float("purchase_bid").alias("purchase_bid_mw"),
            _to_float("sell_bid").alias("sell_bid_mw"),
            _to_float("mcv").alias("mcv_mw"),
            _to_float("final_scheduled_volume").alias("final_scheduled_volume_mw"),
            _to_float("mcp").alias("mcp_rs_mwh"),
            (pl.col("congestion").fill_null("") == "YES").alias("congestion"),
        )
        .select(
            "ts",
            "delivery_date",
            "block",
            "purchase_bid_mw",
            "sell_bid_mw",
            "mcv_mw",
            "final_scheduled_volume_mw",
            "mcp_rs_mwh",
            "congestion",
        )
        .unique(subset=["ts"], keep="last")
        .sort("ts")
    )
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(CLEAN_PATH)
    return df


# ------------------------------------------------------------------ checks


def validate(df: pl.DataFrame) -> list[str]:
    """Return a list of data problems (an empty list means the data is clean)."""
    problems = []
    if df["ts"].is_duplicated().any():
        problems.append(f"{df['ts'].is_duplicated().sum()} duplicate timestamps")

    per_day = df.group_by("delivery_date").len()
    short = per_day.filter(pl.col("len") != BLOCKS_PER_DAY).sort("delivery_date")
    if short.height:
        problems.append(f"{short.height} days without exactly 96 blocks: {short.head(10).to_dicts()}")

    first, last = df["delivery_date"].min(), df["delivery_date"].max()
    expected = pl.date_range(first, last, "1d", eager=True)
    missing = expected.filter(~expected.is_in(per_day["delivery_date"].implode()))
    if missing.len():
        problems.append(f"{missing.len()} missing days, e.g. {missing.head(10).to_list()}")

    for col in ["purchase_bid_mw", "sell_bid_mw", "mcv_mw", "mcp_rs_mwh"]:
        nulls = df[col].null_count()
        if nulls:
            problems.append(f"{nulls} null values in {col}")
    if (df["mcp_rs_mwh"] < 0).any():
        problems.append("negative prices found")
    return problems


def summary(df: pl.DataFrame) -> str:
    days = df["delivery_date"].n_unique()
    return (
        f"{df.height:,} blocks over {days:,} days "
        f"({df['delivery_date'].min()} to {df['delivery_date'].max()}); "
        f"MCP Rs/MWh min {df['mcp_rs_mwh'].min():,.0f}, "
        f"mean {df['mcp_rs_mwh'].mean():,.0f}, max {df['mcp_rs_mwh'].max():,.0f}"
    )


# --------------------------------------------------------------------- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=FIRST_DAY)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="last delivery date (default: tomorrow, IST)",
    )
    parser.add_argument("--refresh-recent", type=int, default=1, help="months to re-download")
    args = parser.parse_args()

    # Tomorrow in IST: the DAM for day D clears on day D-1, so tomorrow may already exist.
    end = args.end or (datetime.utcnow() + timedelta(hours=5, minutes=30)).date() + timedelta(days=1)
    download(max(args.start, FIRST_DAY), end, args.refresh_recent)

    df = build_clean()
    print(summary(df))
    problems = validate(df)
    if problems:
        print("Data problems:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("Validation passed: no gaps, no duplicates, 96 blocks every day.")


if __name__ == "__main__":
    main()
