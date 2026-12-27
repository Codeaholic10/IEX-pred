import json
from datetime import date, datetime, timedelta

import polars as pl
import pytest
import requests

from src.ingest import weather


def _hourly(start_utc: str, hours: int, temp=None, ghi=None) -> dict:
    t0 = datetime.fromisoformat(start_utc)
    times = [(t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)]
    out = {"time": times}
    for v in weather.VARIABLES:
        out[v] = [float(h) for h in range(hours)]
    if temp is not None:
        out["temperature_2m"] = temp
    if ghi is not None:
        out["shortwave_radiation"] = ghi
    return out


def test_year_ranges_start_a_day_early_for_ist_midnight():
    assert weather.year_ranges(date(2022, 4, 1), date(2023, 2, 1)) == [
        (2022, date(2022, 3, 31), date(2022, 12, 31)),
        (2023, date(2022, 12, 31), date(2023, 2, 1)),
    ]


def test_to_blocks_converts_utc_to_ist_and_interpolates_point_values():
    # 18:00 UTC = 23:30 IST
    df = weather.to_blocks(_hourly("2022-03-31T18:00", 4, temp=[10.0, 14.0, 18.0, 22.0]))
    row = {r["ts"]: r for r in df.iter_rows(named=True)}
    assert df["ts"].min() == datetime(2022, 3, 31, 23, 30)
    # Hourly values now sit at 23:30, 00:30, 01:30 IST; 00:00 is halfway between the first two.
    assert row[datetime(2022, 4, 1, 0, 0)]["temperature_2m"] == pytest.approx(12.0)
    assert row[datetime(2022, 4, 1, 0, 30)]["temperature_2m"] == pytest.approx(14.0)
    assert row[datetime(2022, 4, 1, 0, 45)]["temperature_2m"] == pytest.approx(15.0)


def test_to_blocks_spreads_preceding_hour_values_backwards():
    # The 19:00 UTC radiation value (=100) covers 18:00-19:00 UTC = 23:30-00:30 IST.
    df = weather.to_blocks(_hourly("2022-03-31T18:00", 4, ghi=[0.0, 100.0, 200.0, 300.0]))
    row = {r["ts"]: r["shortwave_radiation"] for r in df.iter_rows(named=True)}
    for minute in (30, 45):
        assert row[datetime(2022, 3, 31, 23, minute)] == 100.0
    for minute in (0, 15):
        assert row[datetime(2022, 4, 1, 0, minute)] == 100.0
    assert row[datetime(2022, 4, 1, 0, 30)] == 200.0
    assert df.null_count().sum_horizontal().item() == 0


def test_build_clean_joins_sources_and_locations(tmp_path, monkeypatch):
    monkeypatch.setattr(weather, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(weather, "CLEAN_PATH", tmp_path / "weather.parquet")
    monkeypatch.setattr(weather, "LOCATIONS", {"delhi": (0, 0), "bhuj": (0, 0)})
    for source in weather.SOURCES:
        for name in ("delhi", "bhuj"):
            folder = tmp_path / "raw" / source / name
            folder.mkdir(parents=True)
            # Two overlapping yearly files, like the real download.
            (folder / "2022.json").write_text(json.dumps(_hourly("2022-03-31T00:00", 30)))
            (folder / "2023.json").write_text(json.dumps(_hourly("2022-04-01T00:00", 30)))

    df = weather.build_clean(date(2022, 4, 1), date(2022, 4, 1))
    assert df.height == 96
    assert "temp_c_delhi" in df.columns and "temp_c_bhuj_d1" in df.columns
    assert df.width == 1 + 2 * 2 * len(weather.VARIABLES)
    assert df["ts"].is_duplicated().sum() == 0
    assert df.null_count().sum_horizontal().item() == 0


def _flat(times: list[str], value: float) -> dict:
    return {"time": times, **{v: [value] * len(times) for v in weather.VARIABLES}}


def test_merge_hourly_lets_new_values_win_and_keeps_time_order():
    old = {"time": ["2026-01-01T00:00", "2026-01-01T01:00"], "temperature_2m": [1, 2]}
    new = {"time": ["2026-01-01T01:00", "2026-01-01T02:00"], "temperature_2m": [20, 30]}
    assert weather.merge_hourly(old, new) == {
        "time": ["2026-01-01T00:00", "2026-01-01T01:00", "2026-01-01T02:00"], "temperature_2m": [1, 20, 30]}


def test_download_tops_up_only_the_recent_days(tmp_path, monkeypatch):
    monkeypatch.setattr(weather, "RAW_DIR", tmp_path)
    monkeypatch.setattr(weather, "LOCATIONS", {"delhi": (28.6, 77.2)})
    monkeypatch.setattr(weather, "REQUEST_PAUSE_S", 0)
    path = tmp_path / "hist" / "delhi" / "2026.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_flat(["2026-11-20T00:00", "2026-11-29T23:00"], 1.0)))
    asked = []

    def fake_fetch(source, lat, lon, a, b):
        asked.append((a, b))
        return _flat(["2026-11-29T23:00", "2026-12-04T00:00"], 2.0)

    monkeypatch.setattr(weather, "fetch", fake_fetch)
    weather.download(date(2026, 1, 1), date(2026, 12, 4), sources=["hist"], recent_days=10)
    assert asked == [(date(2026, 11, 19), date(2026, 12, 4))]  # 10 days before the last stored day
    saved = json.loads(path.read_text())
    assert saved["time"] == ["2026-11-20T00:00", "2026-11-29T23:00", "2026-12-04T00:00"]
    assert saved["temperature_2m"] == [1.0, 2.0, 2.0]


def test_live_forecast_returns_the_days_96_blocks_as_d1_columns(monkeypatch):
    monkeypatch.setattr(weather, "LOCATIONS", {"delhi": (28.6, 77.2), "bhuj": (23.2, 69.7)})
    monkeypatch.setattr(weather, "REQUEST_PAUSE_S", 0)
    day = date(2026, 12, 4)
    times = [f"{t:%Y-%m-%dT%H:%M}" for t in (datetime(2026, 12, 3) + timedelta(hours=h) for h in range(48))]
    monkeypatch.setattr(weather, "_get_hourly", lambda url, lat, lon, a, b: _flat(times, 25.0))
    live = weather.live_forecast(day)
    assert live.height == 96 and live["ts"].dt.date().unique().to_list() == [day]
    assert {"temp_c_delhi_d1", "ghi_wm2_bhuj_d1"} <= set(live.columns)
    assert live["temp_c_delhi_d1"].null_count() == 0


def test_live_forecast_switches_to_the_backup_server_and_stays_there(monkeypatch):
    monkeypatch.setattr(weather, "LOCATIONS", {"delhi": (28.6, 77.2), "bhuj": (23.2, 69.7)})
    monkeypatch.setattr(weather, "REQUEST_PAUSE_S", 0)
    times = [f"{t:%Y-%m-%dT%H:%M}" for t in (datetime(2026, 12, 3) + timedelta(hours=h) for h in range(48))]
    asked = []

    def fake_get(url, lat, lon, a, b):
        asked.append(url)
        if url == weather.LIVE_URL:
            raise requests.HTTPError("503")
        return _flat(times, 25.0)

    monkeypatch.setattr(weather, "_get_hourly", fake_get)
    assert weather.live_forecast(date(2026, 12, 4)).height == 96
    assert asked == [weather.LIVE_URL, weather.LIVE_BACKUP_URL, weather.LIVE_BACKUP_URL]


def test_live_forecast_fails_when_both_servers_do(monkeypatch):
    def down(*args):
        raise requests.HTTPError("503")

    monkeypatch.setattr(weather, "_get_hourly", down)
    with pytest.raises(requests.HTTPError):
        weather.live_forecast(date(2026, 12, 4))
