# IEX Price Forecasting + Trader Agent

Forecast all 96 fifteen-minute blocks of tomorrow's IEX Day-Ahead Market (DAM) price,
turn the forecast into buy/sell/wait signals, and measure the profit with a battery
backtest.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

TimesFM and Kronos run in Google Colab on a GPU: see `requirements-colab.txt`.

## Get the data

```powershell
python -m src.ingest.iex
```

This downloads every month of DAM data since 2022-04-01 (the first day with
15-minute blocks), one request per month with a pause between requests. It saves:

| Path | What |
|---|---|
| `data/raw/iex_dam/YYYY-MM.json` | Records exactly as the site returned them |
| `data/clean/iex_dam.parquet` | One row per 15-min block, typed |

Re-running only re-downloads the latest month. Clean table columns:
`ts` (block start, IST), `delivery_date`, `block` (1-96), `purchase_bid_mw`,
`sell_bid_mw`, `mcv_mw`, `final_scheduled_volume_mw`, `mcp_rs_mwh`, `congestion`.

```powershell
python -m src.ingest.weather     # archived weather forecasts (Open-Meteo, no key)
python -m src.features.dataset   # join prices + weather + calendar
```

Weather covers 11 sites: 8 demand cities (Delhi, Mumbai, Chennai, Kolkata,
Ahmedabad, Hyderabad, Lucknow, Bengaluru) and 3 renewable sites (Bhadla solar,
Bhuj, Tirunelveli wind). Variables: temperature, humidity, rain, cloud cover,
solar radiation, wind at 10 m and 100 m. Hourly values are moved to IST and
resampled to 15-minute blocks.

There are two kinds of forecast, kept side by side:

| Columns | Source | Lead time | From |
|---|---|---|---|
| `temp_c_delhi`, ... | Open-Meteo Historical Forecast API | 0-6 h (short range) | 2022-04-01 |
| `temp_c_delhi_d1`, ... | Open-Meteo Previous Runs API (`previous_day1`) | ~24 h (what a trader has when bidding) | 2024-02-17 |

The short-range columns give the full history for training; the `_d1` columns are
the honest ones to evaluate with.

| Path | What |
|---|---|
| `data/raw/weather/{hist,d1}/{site}/{year}.json` | Hourly data in UTC, as returned |
| `data/clean/weather.parquet` | One row per 15-min block, `{variable}_{site}[_d1]` |
| `data/clean/dataset.parquet` | Prices + weather + calendar, one row per block |

Calendar columns (`src/features/calendar.py`): `hour`, `weekday` (0 = Mon),
`is_weekend`, `month`, `day_of_year`, `is_monsoon` (Jun-Sep), `is_holiday`
(national), `is_festival` (regional festivals such as Pongal, Onam, Durga Puja,
Chhath), `holiday_name`, `days_to_holiday`, `days_since_holiday` (capped at 7),
`is_diwali_window` (2 days before to 4 days after Diwali), `price_cap_rs_mwh`.

## Tests

```powershell
python -m pytest -q
```

## Layout

```
data/            raw/ and clean/ Parquet (git-ignored)
src/ingest/      iex.py, weather.py (done), news.py
src/features/    calendar.py, dataset.py (done), build.py
src/models/      naive.py, lgbm.py, timesfm_run.py, kronos_run.py
src/backtest/    rolling.py, battery.py
src/agent/       rules.py, tools.py, brief.py
src/export/      to_json.py (writes the website's JSON files)
web/             Next.js site
notebooks/       EDA and results
```

## Data notes

- The DAM price cap has changed over time (CERC suo motu orders, checked against the data):

  | Cap (Rs/MWh) | Applies to delivery dates | Source |
  |---|---|---|
  | 20,000 | up to 2022-04-02 | Default exchange bid range |
  | 12,000 | 2022-04-03 to 2023-04-03 | CERC order 4/SM/2022 (1 Apr 2022) |
  | 10,000 | 2023-04-04 onwards | CERC order 04/SM/2023 (31 Mar 2023, effective 4 Apr 2023) |

  The order for the 12,000 cap is dated 1 Apr 2022, but DAM prices hit 20,000 on
  2022-04-01 and 15,000 on 2022-04-02. No price goes above 12,000 from 2022-04-03 on,
  so that is the first delivery date the cap is used for. The separate HP-DAM segment
  (cap 20,000 since April 2023) is a different market and is not in this data.
- Current history: every day since 2022-04-01, 96 blocks a day, no gaps.
- Key patterns (see `notebooks/01_eda.ipynb`): cheapest block about 13:00 and
  dearest about 19:00; 18% of blocks clear at the cap; Sundays about 18% cheaper.
- The DAM for day D clears on day D-1, so every price feature must lag by at least one day.
