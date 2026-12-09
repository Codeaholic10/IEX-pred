# IEX Price Forecasting + Trader Agent

[![Daily forecast](https://github.com/Codeaholic10/IEX-pred/actions/workflows/daily.yml/badge.svg)](https://github.com/Codeaholic10/IEX-pred/actions/workflows/daily.yml)

Forecasts all 96 fifteen-minute blocks of the next day's price on the Indian Energy
Exchange (IEX) Day-Ahead Market, with an 80% uncertainty band; turns the forecast
into rise / fall / wait signals and a battery plan; and publishes it several times
a day, before bids close.

**Live site: [iex-pred.vercel.app](https://iex-pred.vercel.app)** ·
**Write-up: [docs/writeup.md](docs/writeup.md)**

## Results at a glance

The test year (Dec 2025 to Nov 2026) was locked until every choice had been made
on the validation year, then scored once. Prices in Rs/MWh; the year averaged 4,908
and a quarter of all blocks cleared at the 10,000 cap.

| | LightGBM | TimesFM 3.0 (zero-shot) | "Tomorrow = today" |
|---|---|---|---|
| Average error (MAE) | **514** | 602 | 639 |
| Evening-peak error, 18-24h | **532** | 684 | 793 |
| Prices inside the P10-P90 band (target 80%) | **80%** | 76% | 76% |
| Battery profit, share of perfect foresight | **98.6%** | 97.9% | 98.2% |

- LightGBM is 20% more accurate than "same block yesterday" overall and 33% on the
  evening peak, where the money is. Google's TimesFM, used without any training on
  IEX data, lands in between. A Diebold-Mariano test puts both of LightGBM's leads
  far beyond chance (p < 0.001).
- The agent's rise / fall signals were right 93% of the time (3.3 a day).
- A 1 MWh battery trading on the forecast earned 98.6% of what perfect foresight
  would have, Rs 10,408 a year more than trading on yesterday's prices. The daily
  price shape is so regular that even yesterday's curve gets 98%, so for a simple
  battery a better forecast is worth little.

## How it works

```mermaid
flowchart LR
    P["IEX prices and bids<br/>(15-min, since Apr 2022)"] --> F
    W["Open-Meteo weather forecasts<br/>(11 cities and solar/wind sites)"] --> F
    C["Calendar, holidays,<br/>price cap"] --> F
    F["Features for day D<br/>(market data from D-1 or earlier)"] --> M
    M["LightGBM P10 / P50 / P90<br/>with a conformal band"] --> S["Rules: rise / fall / wait"]
    M --> B["Battery plan:<br/>one cycle a day"]
    S --> R["Template brief"]
    B --> R
    R --> J["GitHub Actions, 5 runs a day<br/>JSON on the live branch"]
    J --> V["Next.js site on Vercel"]
```

- **Honest by construction.** Bids for day D close at noon on D-1, so every price,
  bid and volume feature comes from D-1 or earlier, and a test scrambles day D's
  market data to prove it. The backtest is scored with the 24-hour-old weather
  forecast a trader would really have, not the observed weather.
- **Rolling backtest.** Models are retrained every month on earlier days only, over
  a validation year for every choice and a test year scored once at the end.
- **What the inputs are worth.** Past prices carry most of the signal. Weather is
  worth about 1% of error, yesterday's bids matter most on cap-price blocks (13%),
  and daily news coverage of power cuts and heatwaves adds nothing.
- **Decisions, not just numbers.** Fixed rules turn the forecast into signals and a
  battery plan, and a four-line brief explains them from SHAP values and the weather
  outlook. Words never change a decision, so the backtest measures the forecast.
- **Live.** A GitHub Actions job retrains and forecasts the next day still open for
  bids, five times a day, and commits the results to the `live` branch. The site
  reads them in the browser, so it updates without redeploying. Forecasts finished
  after the deadline are marked late and kept out of the track record.

## Limitations

- The battery strategy is deliberately simple (one 2-hour cycle a day, settled at
  hourly averages) and ignores fees, degradation and the battery's own effect on
  the price.
- The brief is fixed sentences filled in from the tools. A language model could
  write it instead, but it would add cost and nothing to the decisions.
- The live track record starts in December 2026, so it is still short; the test
  year is the main evidence.
- TimesFM 3.0's weights are for non-commercial research only. The live job uses
  LightGBM alone.
- Data comes from IEX's public market snapshot and Open-Meteo's free API; a change
  on either side can break the daily job until the scraper is updated.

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
| `test` | 2025-12-01 to 2026-11-30 | Scored once, in the final run (`--allow-test`); results frozen |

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
  non-commercial research only, so 3.0 is a comparison here; the live job uses
  LightGBM alone.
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

## Trader agent

```powershell
python -m src.agent.rules                       # signal threshold grid on val
python -m src.backtest.battery                  # battery backtest on val
python -m src.agent.brief --date 2025-06-12     # the brief for one day (under a minute)
```

The agent sits after the models and never feeds back into them. It decides with
fixed rules and uses words only to explain them, so the backtest measures the
forecast, not the wording.

**Signals** (`src/agent/rules.py`). For each hour of day D, LightGBM's forecast is
compared with yesterday's price for that hour, the latest one known when bids close:

- **rise / fall** when P50 is more than 10% above / below yesterday's price *and*
  the whole P10-P90 band lies on that side of it (high confidence);
- **wait** ("no strong signal") otherwise.

The 10% was tuned on `val` (`data/backtests/signals.csv`). The band rule already
does most of the filtering: with no threshold at all the signals are right 84% of
the time and earn the most in total; 10% keeps 96% of that total with fewer, surer
signals. On `val` that is 3.8 signals a day, 89% of them right, with an average
move of Rs 1,488/MWh in the signalled direction. Over all hours, P50 gets the
direction of the change from yesterday right 66% of the time.

**Battery backtest** (`src/backtest/battery.py`). A 1 MWh battery, 0.5 MW in and
out, 90% round-trip efficiency, at most one cycle a day, empty at the start of each
day. From each strategy's price curve for tomorrow it plans the best cycle (2 hours
charging, then 2 hours discharging), trades only if that curve says the cycle pays
after losses, and is settled at the prices that actually cleared.
Results: `data/backtests/battery.csv`.

| Strategy | Plans tomorrow with | `val` Rs/day | `val` share of perfect | `test` Rs/day | `test` share of perfect |
|---|---|---|---|---|---|
| `perfect` | the actual prices (the ceiling) | 6,120 | 100% | 6,518 | 100% |
| **`lgbm`** | **LightGBM's P50** | **6,006** | **98.1%** | **6,428** | **98.6%** |
| `day_before` | yesterday's prices | 5,940 | 97.1% | 6,399 | 98.2% |
| `timesfm3_ctx90` | TimesFM 3.0's P50 | 5,954 | 97.3% | 6,383 | 97.9% |
| `fixed` | nothing: charge 13-15h, discharge 19-21h | 4,311 | 70.4% | 5,185 | 79.5% |

- Any plan made from a price curve earns 97-99% of the most possible. Cheap solar
  middays and dear evenings repeat so reliably that even yesterday's curve picks
  nearly the right hours. A fixed schedule loses 20-30%, because the cheapest and
  dearest hours move with the seasons.
- LightGBM beats yesterday's curve in both years: Rs 24,060 more per MWh of battery
  on `val` and Rs 10,408 more on `test`, closing 37% and 24% of the gap to perfect
  foresight. TimesFM's plans were about as good as yesterday's prices (slightly
  better on `val`, slightly worse on `test`).

**Daily brief** (`src/agent/brief.py`). Four lines written from four tools in
`src/agent/tools.py`: `get_forecast`, `get_signal`, `get_weather_outlook` and
`get_top_features` (LightGBM SHAP values for the hours that matter). It explains
the signals and never changes them. For 12 Jun 2025:

```
Thu 12 Jun 2025: prices forecast to average Rs 5,075/MWh, -5% on yesterday (lowest Rs 1,680 at 10:00, highest Rs 9,982 at 23:00).
Signals, high confidence: fall 11:00-13:00 (about -13%). No strong signal in the other hours.
Battery: charge 10:00-12:00 (about Rs 1,699), discharge 22:00-00:00 (about Rs 9,978); forecast gain Rs 7,281 on the 1 MWh cycle.
Drivers (signalled hours, against an average block): yesterday's price for the block (-Rs 1,613), the block's average over the past week (-Rs 409). Weather: top temperature 41 C (+0.8 C on last week), sunshine -13% on last week.
```

The brief uses fixed sentences (`BRIEF_WRITER=template`, the default), so it needs
no API key or model and runs anywhere, including the daily GitHub Actions job.
A local model or an LLM API can be added as another writer later; `TOOLS` in
`tools.py` already describes each tool and its parameters for tool calling.

## Final test year (frozen)

Dec 2025 to Nov 2026, scored once (`--allow-test`) after every choice had been
fixed on `val`: features, tuning, the signal threshold and the battery rules. The
average price was 4,908 Rs/MWh (3,991 on `val`) and 26% of blocks cleared at the
cap (12% on `val`): a dearer, more volatile year than the one used for tuning.
Results: `data/backtests/leaderboard.csv`, `signals.csv` and `battery.csv`.

```powershell
python -m src.backtest.rolling --period test --allow-test
python -m src.models.timesfm_run --model timesfm3 --context-days 90 --name timesfm3_ctx90 --period test --allow-test
python -m src.agent.rules --period test --allow-test
python -m src.backtest.battery --period test --allow-test
```

| Model | MAE | RMSE | Peak MAE (18-24h) | Cap-block MAE | sMAPE | Pinball | P10-P90 coverage |
|---|---|---|---|---|---|---|---|
| **`lgbm`** | **514** | **1,079** | **532** | **465** | **14.0%** | **175** | 80% |
| `timesfm3_ctx90` | 602 | 1,217 | 684 | 521 | 16.1% | 201 | 76% |
| `day_before` | 639 | 1,377 | 793 | 550 | 17.8% | 257 | 76% |
| `mean_7d` | 945 | 1,618 | 1,072 | 1,133 | 22.6% | 337 | 75% |
| `last_week` | 1,244 | 2,264 | 1,273 | 1,445 | 29.8% | 443 | 74% |

- **LightGBM holds up on unseen data:** 20% below "tomorrow = today" on average
  (25% on `val`) and 33% below on the evening peak (36% on `val`). The calibrated
  P10-P90 band covers 80% of prices, on target.
- **TimesFM 3.0** (zero-shot) again lands in between: 6% better than "tomorrow =
  today", 17% behind LightGBM.
- **Signals:** 3.3 a day, 93% of them right, with an average move of Rs 1,454/MWh
  in the signalled direction. Over all hours P50 gets the direction of the change
  from yesterday right 68% of the time.
- **Battery:** trading on LightGBM earns 98.6% of the perfect-foresight profit,
  Rs 10,408 a year per MWh of battery more than trading on yesterday's prices.

### Is the gap real? (`src/backtest/significance.py`)

A Diebold-Mariano test checks that each lead is more than a lucky year. Each
day's loss is the mean absolute error over its blocks, so one auction counts as one
observation, not 96 correlated ones. The variance allows for errors clustering in
volatile weeks (Newey-West, 5 lags), with the Harvey-Leybourne-Newbold small-sample
correction. Results: `data/backtests/significance.csv`.

```powershell
python -m src.backtest.significance --period test --allow-test
```

| Test year | Gap in MAE | DM statistic | p-value | Gap in peak MAE | p-value |
|---|---|---|---|---|---|
| LightGBM vs TimesFM 3.0 | -88 | -6.2 | 2e-9 | -152 | 4e-5 |
| LightGBM vs "tomorrow = today" | -125 | -6.9 | 3e-11 | -261 | 3e-9 |
| TimesFM 3.0 vs "tomorrow = today" | -38 | -2.3 | 0.02 | -109 | 0.003 |

LightGBM's lead over both is far beyond chance, overall and on the evening peak,
and the same holds on `val`. TimesFM's edge over "tomorrow = today" is real but
much thinner (p = 0.02).

## Live forecast and website

Bids for delivery day D close at 12:00 IST on D-1, and D-1's own prices come out
on the afternoon of D-2, so a forecast for D can be made from that afternoon until
noon. The `Daily forecast` GitHub Actions job (`.github/workflows/daily.yml`) runs
`src/live/daily.py` five times a day (16:17, 20:47, 02:17, 05:47 and 08:17 IST),
because GitHub often starts scheduled runs hours late: its first two runs began
9-10 hours after their slot. Each run:

1. tops up IEX prices and Open-Meteo weather (raw downloads are cached between
   runs, so a normal run fetches a few days of data);
2. picks the next delivery day still open for bids with an hour to spare, as long
   as the prices of the day before it are out; a run between about 11:00 and the
   afternoon price release has nothing to do and stops;
3. adds that day as empty market rows with Open-Meteo's latest weather forecast,
   retrains LightGBM on every earlier day, forecasts the 96 blocks, and writes the
   signals, battery plan and brief;
4. logs the forecast in `forecasts.csv` with the time it finished. A forecast
   finished before the deadline is *on time* and replaces any earlier one for that
   day, so the freshest weather wins; a late one never replaces an on-time one;
5. scores earlier forecasts whose prices have cleared, writes `latest.json`,
   `track.json` and `backtest.json`, and commits them to the `live` branch. `main`
   never gets bot commits.

The track record counts on-time forecasts only; late ones are listed but kept out
of the averages. The job needs no secrets (the brief is the template writer) and
can also be started by hand from the Actions tab (`Run workflow`).

**Website** (`web/`, Next.js). Three pages: *Tomorrow* (the 96-block forecast
with its P10-P90 band against yesterday's prices, the brief, hourly signals, the
battery plan, drivers and weather), *Track record* (live forecasts against the
prices that cleared) and *Backtest* (the frozen results). It is a static site:
the pages fetch the JSON files from the `live` branch in the browser, so the
numbers update after every run without redeploying.

Hosting on Vercel, once: *Add New Project* → import `Codeaholic10/IEX-pred` →
set **Root Directory** to `web` → Deploy. No environment variables are needed.
`web/vercel.json` stops Vercel from building the data-only `live` branch.

Local preview (Node 22; keep npm's cache in the project):

```powershell
python -m src.live.daily --out web/public/data     # forecast tomorrow into the site's folder
cd web
$env:npm_config_cache = "$PWD\..\.cache\npm"
npm install
$env:NEXT_PUBLIC_DATA_URL = "/data"
npm run dev                                         # http://localhost:3000
```

TimesFM is not in the daily job: it needs a GPU to be quick, and the 3.0
weights are for non-commercial research only.

## Tests

```powershell
python -m pytest -q
```

## Layout

```
data/              raw/ and clean/ Parquet (git-ignored); backtests/ results (CSV)
src/ingest/        iex.py (prices), weather.py (Open-Meteo), news.py (GDELT)
src/features/      calendar.py, dataset.py (the joined table), build.py (model features)
src/models/        naive.py (baselines), lgbm.py, tune.py, foundation.py, timesfm_run.py, kronos_run.py
src/backtest/      rolling.py, metrics.py, significance.py (Diebold-Mariano), tracking.py (MLflow),
                   ablation.py, battery.py
src/agent/         rules.py (signals), tools.py, brief.py
src/live/          daily.py: the live forecast
src/export/        to_json.py: the website's JSON files
src/local_cache.py sends model weights, pip downloads and temp files to .cache/
web/               Next.js site
.github/workflows/ daily.yml: the forecast job
notebooks/         01_eda.ipynb, 02_lgbm.ipynb
docs/              writeup.md
.cache/            model weights, caches, temp files (git-ignored)
external/          Kronos code (git-ignored)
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
- Current history: 163,680 blocks over 1,705 days (2022-04-01 to 2026-11-30), no gaps.
- Key patterns (see `notebooks/01_eda.ipynb`): cheapest block about 13:00 and
  dearest about 19:00; 18% of blocks clear at the cap; Sundays about 18% cheaper.
- The DAM for day D clears on day D-1, so every price feature must lag by at least one day.
