"""Calendar features for each 15-minute block.

Everything here is known in advance, so there is no leakage risk.

Holiday dates come from the `holidays` package (India):
  - public: gazetted national holidays (Republic Day, Holi, Diwali, Eid, ...)
  - festivals: a selection of optional holidays that move power demand regionally
    (Pongal, Ganesh Chaturthi, Onam, Durga Puja, Chhath, ...)
"""

from __future__ import annotations

from datetime import date

import holidays
import polars as pl

# Optional holidays kept as "festivals" (matched by substring of the holiday name).
FESTIVAL_KEYS = (
    "Makar Sankranti",
    "Pongal",
    "Holika Dahan",
    "Ganesh Chaturthi",
    "Onam",
    "Dussehra (",  # Durga Puja days: Saptami, Mahashtami, Mahanavami
    "Naraka Chaturdashi",
    "Govardhan Puja",
    "Bhai Duj",
    "Chhath",
)

# DAM price cap by delivery date (Rs/MWh). See README "Data notes" for sources.
PRICE_CAPS: list[tuple[date, float]] = [
    (date(2000, 1, 1), 20_000.0),
    (date(2022, 4, 3), 12_000.0),
    (date(2023, 4, 4), 10_000.0),
]

MONSOON_MONTHS = (6, 7, 8, 9)
NEAR_HOLIDAY_CLIP = 7  # days


def price_cap(d: date) -> float:
    """DAM price cap in force for delivery date d."""
    return next(cap for start, cap in reversed(PRICE_CAPS) if start <= d)


def holiday_table(years: range) -> tuple[pl.DataFrame, list[date]]:
    """One row per date that is a public holiday and/or a festival, plus Diwali dates."""
    public = holidays.India(years=years)
    optional = holidays.India(years=years, categories=("optional",))
    rows: dict[date, dict] = {}
    for d, name in public.items():
        rows[d] = {"date": d, "is_holiday": True, "is_festival": False, "holiday_name": name}
    for d, name in optional.items():
        if any(key in name for key in FESTIVAL_KEYS):
            row = rows.setdefault(d, {"date": d, "is_holiday": False, "is_festival": False, "holiday_name": ""})
            row["is_festival"] = True
            row["holiday_name"] = "; ".join(filter(None, [row["holiday_name"], name]))
    diwali = sorted(d for d, name in public.items() if "Diwali" in name)
    table = pl.DataFrame(sorted(rows.values(), key=lambda r: r["date"]),
                         schema={"date": pl.Date, "is_holiday": pl.Boolean,
                                 "is_festival": pl.Boolean, "holiday_name": pl.Utf8})
    return table, diwali


def _signed_distance(days: pl.Series, events: list[date]) -> tuple[list[int], list[int]]:
    """Days until the next event and days since the previous one, clipped."""
    until, since = [], []
    ev = sorted(events)
    for d in days.to_list():
        nxt = next((e for e in ev if e >= d), None)
        prv = next((e for e in reversed(ev) if e <= d), None)
        until.append(min((nxt - d).days, NEAR_HOLIDAY_CLIP) if nxt else NEAR_HOLIDAY_CLIP)
        since.append(min((d - prv).days, NEAR_HOLIDAY_CLIP) if prv else NEAR_HOLIDAY_CLIP)
    return until, since


def add_calendar(df: pl.DataFrame) -> pl.DataFrame:
    """Add calendar columns to a frame with `ts` (block start, IST)."""
    dates = df.select(pl.col("ts").dt.date().unique().sort().alias("date"))["date"]
    years = range(dates.min().year - 1, dates.max().year + 2)
    hol, diwali = holiday_table(years)

    day = pl.DataFrame({"date": dates}).join(hol, on="date", how="left").with_columns(
        pl.col("is_holiday").fill_null(False),
        pl.col("is_festival").fill_null(False),
        pl.col("holiday_name").fill_null(""),
    )
    special = hol.filter(pl.col("is_holiday") | pl.col("is_festival"))["date"].to_list()
    until, since = _signed_distance(day["date"], special)
    diwali_offset = [
        min((abs((d - w).days), (d - w).days) for w in diwali)[1] for d in day["date"].to_list()
    ]
    caps = [price_cap(d) for d in day["date"].to_list()]
    day = day.with_columns(
        pl.Series("days_to_holiday", until, pl.Int8),
        pl.Series("days_since_holiday", since, pl.Int8),
        # Diwali week: industry slows down from two days before to a few days after.
        pl.Series("is_diwali_window", [-2 <= o <= 4 for o in diwali_offset]),
        pl.Series("price_cap_rs_mwh", caps, pl.Float64),
    )

    return (
        df.with_columns(pl.col("ts").dt.date().alias("_date"))
        .join(day.rename({"date": "_date"}), on="_date", how="left")
        .with_columns(
            (pl.col("ts").dt.hour() * 4 + pl.col("ts").dt.minute() // 15 + 1).cast(pl.Int8).alias("block"),
            pl.col("ts").dt.hour().cast(pl.Int8).alias("hour"),
            (pl.col("ts").dt.weekday() - 1).cast(pl.Int8).alias("weekday"),  # 0 = Monday
            (pl.col("ts").dt.weekday() >= 6).alias("is_weekend"),
            pl.col("ts").dt.month().cast(pl.Int8).alias("month"),
            pl.col("ts").dt.ordinal_day().cast(pl.Int16).alias("day_of_year"),
            pl.col("ts").dt.month().is_in(MONSOON_MONTHS).alias("is_monsoon"),
        )
        .drop("_date")
    )
