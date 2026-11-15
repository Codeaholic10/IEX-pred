from datetime import date, datetime, timedelta

import polars as pl

from src.features.calendar import add_calendar, price_cap


def _blocks(day: date) -> pl.DataFrame:
    start = datetime.combine(day, datetime.min.time())
    return pl.DataFrame({"ts": [start + timedelta(minutes=15 * i) for i in range(96)]})


def test_price_cap_switch_dates():
    assert price_cap(date(2022, 4, 2)) == 20_000
    assert price_cap(date(2022, 4, 3)) == 12_000
    assert price_cap(date(2023, 4, 3)) == 12_000
    assert price_cap(date(2023, 4, 4)) == 10_000


def test_block_hour_weekday_and_flags():
    df = add_calendar(_blocks(date(2024, 8, 15)))  # Thursday, Independence Day, monsoon
    first, last = df.row(0, named=True), df.row(-1, named=True)
    assert (first["block"], last["block"]) == (1, 96)
    assert (first["hour"], last["hour"]) == (0, 23)
    assert first["weekday"] == 3 and not first["is_weekend"]
    assert first["is_holiday"] and first["is_monsoon"]
    assert first["days_to_holiday"] == 0 and first["days_since_holiday"] == 0


def test_festival_and_diwali_window():
    # Diwali 2024 was 31 Oct; Chhath 7 Nov is an optional holiday kept as a festival.
    days = [date(2024, 10, 28), date(2024, 10, 29), date(2024, 11, 4), date(2024, 11, 5), date(2024, 11, 7)]
    df = add_calendar(pl.concat([_blocks(d) for d in days])).group_by(pl.col("ts").dt.date()).first().sort("ts")
    assert df["is_diwali_window"].to_list() == [False, True, True, False, False]
    chhath = df.row(-1, named=True)
    assert chhath["is_festival"] and not chhath["is_holiday"]
    assert "Chhath" in chhath["holiday_name"]
