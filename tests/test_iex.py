import json
from datetime import date

import polars as pl
import pytest

from src.ingest import iex


def _record(day: str, start_min: int, mcp: str = "3500.00") -> dict:
    a, b = start_min, start_min + 15
    period = f"{a // 60:02d}:{a % 60:02d} - {b // 60:02d}:{b % 60:02d}"
    return {
        "date": day,
        "period": period,
        "purchase_bid": "14000.10",
        "sell_bid": "15000.20",
        "mcv": "7000.30",
        "final_scheduled_volume": "7000.30",
        "mcp": mcp,
        "congestion": "NO",
    }


def _embed(records: list[dict]) -> str:
    """Mimic how the page embeds records: JSON with escaped quotes inside a script string."""
    body = ",".join(json.dumps(r, separators=(",", ":")).replace('"', '\\"') for r in records)
    summary = '{\\"date\\":\\"01-04-2022\\",\\"period\\":\\"Avg (MW)\\",\\"mcp\\":\\"1.00\\"}'
    header = '{\\"label\\":\\"Purchase Bid \\",\\"key\\":\\"purchase_bid\\"}'
    return f"<script>self.__next_f.push([1,\"[{header},{body},{summary},{body}]\"])</script>"


def _full_day(day: str) -> list[dict]:
    return [_record(day, m) for m in range(0, 24 * 60, 15)]


def test_parse_records_skips_summary_rows_and_duplicates():
    recs = _full_day("01-04-2022")
    parsed = iex.parse_records(_embed(recs))
    assert len(parsed) == 96
    assert parsed[0]["period"] == "00:00 - 00:15"
    assert parsed[-1]["period"] == "23:45 - 24:00"


def test_month_ranges_split_on_calendar_months():
    chunks = iex.month_ranges(date(2022, 4, 15), date(2022, 6, 3))
    assert chunks == [
        (date(2022, 4, 15), date(2022, 4, 30)),
        (date(2022, 5, 1), date(2022, 5, 31)),
        (date(2022, 6, 1), date(2022, 6, 3)),
    ]


@pytest.fixture
def tmp_layers(tmp_path, monkeypatch):
    monkeypatch.setattr(iex, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(iex, "CLEAN_PATH", tmp_path / "clean" / "iex_dam.parquet")
    (tmp_path / "raw").mkdir()
    return tmp_path


def test_build_clean_types_blocks_and_timestamps(tmp_layers):
    recs = _full_day("01-04-2022") + _full_day("02-04-2022")
    (tmp_layers / "raw" / "2022-04.json").write_text(json.dumps(recs))
    df = iex.build_clean()

    assert df.height == 192
    assert df["block"].min() == 1 and df["block"].max() == 96
    first, last = df.row(0, named=True), df.row(-1, named=True)
    assert str(first["ts"]) == "2022-04-01 00:00:00"
    assert str(last["ts"]) == "2022-04-02 23:45:00"
    assert df.schema["mcp_rs_mwh"] == pl.Float64
    assert iex.validate(df) == []


def test_validate_flags_missing_blocks_and_days(tmp_layers):
    recs = _full_day("01-04-2022")[:-1] + _full_day("03-04-2022")  # 95 blocks, then a skipped day
    (tmp_layers / "raw" / "2022-04.json").write_text(json.dumps(recs))
    problems = iex.validate(iex.build_clean())
    assert any("without exactly 96 blocks" in p for p in problems)
    assert any("missing days" in p for p in problems)
