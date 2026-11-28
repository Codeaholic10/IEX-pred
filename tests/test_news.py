import json
from datetime import date, timedelta

import polars as pl

from src.features.build import NEWS_LAG_DAYS, _news
from src.ingest import news


def _write_raw(folder, topic, days, skip):
    rows = [{"date": d.strftime("%Y%m%dT000000Z"), "value": 5, "norm": 10000} for d in days if d not in skip]
    (folder / topic).mkdir(parents=True, exist_ok=True)
    (folder / topic / f"{days[0].year}.json").write_text(json.dumps(rows), encoding="utf-8")


def test_outage_days_are_kept_as_nulls_not_zeros(tmp_path, monkeypatch):
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(30)]
    outage = {days[10], days[11]}
    monkeypatch.setattr(news, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(news, "CLEAN_PATH", tmp_path / "news.parquet")
    for topic in news.TOPICS:
        _write_raw(tmp_path / "raw", topic, days, outage)

    df = news.build_clean()
    assert df.height == 30 and df["news_date"].is_sorted()
    gap = df.filter(pl.col("news_date").is_in(sorted(outage)))
    assert gap.select(pl.selectors.ends_with("_share")).null_count().sum_horizontal().item() == 2 * len(news.TOPICS)
    assert news.gap_days(df).to_list() == sorted(outage)
    assert df.filter(~pl.col("news_date").is_in(sorted(outage)))["heat_share"].to_list() == [5.0] * 28  # 5 per 10k

    # A two-day outage does not break the 7-day mean.
    feats = _news(df)
    after = feats.filter(pl.col("delivery_date") == days[12] + timedelta(days=NEWS_LAG_DAYS))
    assert after["news_heat_7d"].item() == 5.0
