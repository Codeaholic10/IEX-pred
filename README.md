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

### GPU setup (TimesFM, Kronos)

The foundation models run locally on an NVIDIA GPU (an RTX 3050 laptop card with
4 GB is enough). Everything they need lives inside the project folder, so the
system drive is never touched:

- `.venv/` holds the libraries (torch with CUDA, timesfm, einops),
- `.cache/` holds model weights, pip downloads and temp files
  (`src/local_cache.py` points `HF_HOME`, `TORCH_HOME`, `TMP` and the other
  cache variables there whenever `src` is imported),
- `external/Kronos/` holds the Kronos code.

All three are git-ignored. To install, from the project folder:

```powershell
$env:TMP = "$PWD\.cache\tmp"; $env:TEMP = $env:TMP; $env:PIP_CACHE_DIR = "$PWD\.cache\pip"
New-Item -ItemType Directory -Force $env:TMP | Out-Null
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements-gpu.txt
git clone --depth 1 https://github.com/shiyu-coder/Kronos.git external/Kronos
```

Model weights (TimesFM 2.5: 0.9 GB, TimesFM 3.0: 1.3 GB, Kronos: 0.1 GB) download
into `.cache/huggingface` on first use.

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

## Features and backtest

```powershell
python -m src.backtest.rolling                 # score all models on the validation year
python -m src.models.tune                      # LightGBM tuning search (about 25 min)
```

`src/features/build.py` turns the dataset into model features for each block of
delivery day D. Bids for D close at 12:00 on D-1, so **every price, bid and volume
feature comes from day D-1 or earlier**: same-block price 1, 2, 3, 7 and 14 days back,
7- and 28-day averages, D-1's daily mean, max, min and cap share, and D-1's bids.
Weather (a forecast) and calendar are allowed to use day D. `tests/test_leakage.py`
scrambles day D's market data and checks that day D's features do not change.

The rolling backtest (`src/backtest/rolling.py`) refits once a month on data before
that month only, then forecasts every block in it. Models train on short-range
weather (`hist`) and are scored with day-ahead weather (`_d1`).

| Period | Dates | Use |
|---|---|---|
| `val` | 2024-12-01 to 2025-11-30 | Model choice and tuning |
| `test` | 2025-12-01 to 2026-11-30 | Locked until the final run (`--allow-test`) |

### Leaderboard (`val`, Rs/MWh; the average price was 3,991)

| Model | What it predicts | MAE | RMSE | Peak MAE (18-24h) | sMAPE | Pinball | P10-P90 coverage |
|---|---|---|---|---|---|---|---|
| **`lgbm`** | **LightGBM quantile models** | **493** | **924** | **714** | **15.6%** | **165** | 78% |
| `timesfm3_ctx90` | TimesFM 3.0, zero-shot, 90 days of history | 548 | 1,028 | 828 | 16.5% | 182 | 75% |
| `timesfm3` | TimesFM 3.0, zero-shot, 28 days of history | 584 | 1,083 | 926 | 17.2% | 194 | 74% |
| `timesfm25_ctx90` | TimesFM 2.5, zero-shot, 90 days of history | 611 | 1,061 | 981 | 17.6% | 208 | 80% |
| `timesfm25` | TimesFM 2.5, zero-shot, 28 days of history | 627 | 1,086 | 991 | 18.1% | 213 | 77% |
| `day_before` | same block yesterday | 657 | 1,329 | 1,114 | 20.0% | 246 | 77% |
| `mean_7d` | same block, 7-day average | 758 | 1,281 | 1,270 | 20.7% | 268 | 75% |
| `last_week` | same block, same weekday last week | 899 | 1,640 | 1,313 | 25.9% | 334 | 74% |

LightGBM cuts the average error by 25% and the evening-peak error by 36% against
"tomorrow = today". Details and charts: `notebooks/02_lgbm.ipynb`.
The best foundation model, TimesFM 3.0, beats every baseline without any training
(17% below "tomorrow = today") but stays 11% behind LightGBM, which also sees the
weather, yesterday's bids and the calendar.

### LightGBM (`src/models/lgbm.py`)

- Three models trained with the pinball loss, one each for P10, P50 and P90.
- Tuned on `val` only (`src/models/tune.py`, results in `data/backtests/tuning.csv`).
  All 13 settings landed within MAE 493-518; the winner uses `min_data_in_leaf=300`.
  Training on price / cap or weighting recent days did not help.
- **Calibrated band.** Raw quantile models put only 59% of prices inside P10-P90.
  Each month the band is widened by conformal calibration: P10/P90 are refit without
  the last 365 training days, and the per-hour shift that would have put 10% of those
  days' prices on each side is added. Coverage: 78%. Most remaining misses are
  midday prices jumping above P90.
- **What drives it (SHAP):** past prices 66% of impact, calendar 16%, yesterday's
  bids 12%, weather 7%.

### Foundation models (`src/models/timesfm_run.py`, `src/models/kronos_run.py`)

Zero-shot: no training on IEX data. For each day D the model gets only the price
series up to D-1 23:45 and forecasts the 96 blocks; P10/P50/P90 come from its
quantile head. Same days, metrics and leaderboard as above. On the local GPU
(see GPU setup) a full year of forecasts takes about 4 minutes.

```powershell
python -m src.models.timesfm_run --model timesfm3 --context-days 90 --name timesfm3_ctx90
python -m src.models.timesfm_run --model timesfm25 --context-days 90 --name timesfm25_ctx90
```

- More history helps both versions: 90 days of context beat 28 (TimesFM 3.0: 584 -> 548).
- TimesFM 3.0 beats 2.5 on every error metric, most of all on cap-price blocks
  (MAE 763 vs 1,242).
- **Licenses:** TimesFM 2.5 weights are Apache-2.0. TimesFM 3.0 weights are for
  non-commercial research only, so 3.0 is a comparison here; the live site can
  only use 2.5.
- **Kronos** (a foundation model for stock-price candles) was only spot-checked.
  On 1-7 Dec 2024 Kronos-small scored MAE 1,393, against 517 for "same block
  yesterday" and 353 for LightGBM: its sampled paths lose the midday solar dip
  and the evening peak within a few hours. A full year takes over two hours on a
  4 GB laptop GPU and kept crashing it, so Kronos is not on the leaderboard.

### Ablations (`src/backtest/ablation.py`)

What is each input group worth to LightGBM? Each variant changes one thing and
reruns the same `val` backtest (P50 only). Results: `data/backtests/ablations.csv`.

```powershell
python -m src.ingest.news           # GDELT news, needed for plus_news (slow: GDELT rate-limits)
python -m src.backtest.ablation
```

| Variant | Change | MAE | vs full | Peak MAE | Cap-block MAE |
|---|---|---|---|---|---|
| `better_weather` | tested on short-range instead of day-ahead weather | 488.6 | -0.9% | 712 | 620 |
| `plus_news` | adds daily Indian news coverage of power topics | 492.8 | -0.1% | 723 | 644 |
| `full` | tuned LightGBM, as on the leaderboard | 493.2 | | 714 | 633 |
| `no_bids` | yesterday's bid and volume features removed | 495.1 | +0.4% | 712 | 716 |
| `no_weather` | every weather feature removed | 497.5 | +0.9% | 721 | 634 |

- Weather is worth about 1% of MAE: past prices already carry most of what it says.
  Perfect day-ahead forecasts would gain about as much again.
- Bids matter most when the price hits the cap: without them, cap-block error rises 13%.
- **News adds nothing.** `src/ingest/news.py` pulls the daily share of Indian news
  articles on power cuts, heatwaves, coal and electricity demand from the GDELT
  API (2022 onward; GDELT outage days stay blank). Lagged to UTC day D-2, the last
  full day before bids close, it moves MAE by 0.1% and makes the peak and
  cap-block errors slightly worse. Heatwave and power-cut news peak every
  April-June, a seasonal pattern the calendar and recent prices already carry.
  News stays out of the main model.

Results go to `data/backtests/leaderboard.csv`; per-block predictions to
`data/backtests/preds/` (git-ignored). Every tuning and backtest run is also
logged to MLflow:

```powershell
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Tests

```powershell
python -m pytest -q
```

## Layout

```
data/            raw/ and clean/ Parquet (git-ignored)
src/ingest/      iex.py, weather.py, news.py (done)
src/features/    calendar.py, dataset.py, build.py (done)
src/models/      base.py, naive.py, lgbm.py, tune.py, foundation.py, timesfm_run.py, kronos_run.py (done)
src/backtest/    rolling.py, metrics.py, tracking.py, ablation.py (done), battery.py
src/local_cache.py  sends model weights, pip downloads and temp files to .cache/
src/agent/       rules.py, tools.py, brief.py
src/export/      to_json.py (writes the website's JSON files)
web/             Next.js site
notebooks/       EDA and results
.cache/          model weights, caches, temp files (git-ignored)
external/        Kronos code (git-ignored)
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
- Current history: 163,392 blocks over 1,702 days (2022-04-01 to 2026-11-27), no gaps.
- Key patterns (see `notebooks/01_eda.ipynb`): cheapest block about 13:00 and
  dearest about 19:00; 18% of blocks clear at the cap; Sundays about 18% cheaper.
- The DAM for day D clears on day D-1, so every price feature must lag by at least one day.
