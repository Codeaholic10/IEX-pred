# IEX Price Forecasting + Trader Agent

Forecast all 96 fifteen-minute blocks of tomorrow's IEX Day-Ahead Market (DAM) price,
turn the forecast into buy/sell/wait signals, and measure the profit with a battery
backtest. The full plan is in `IEX_Price_Forecasting_Project_Plan.pdf`.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # add your API key later (week 6)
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

## Tests

```powershell
python -m pytest -q
```

## Layout

```
data/            raw/ and clean/ Parquet (git-ignored)
src/ingest/      iex.py (done), weather.py, news.py
src/features/    build.py, tests/
src/models/      naive.py, lgbm.py, timesfm_run.py, kronos_run.py
src/backtest/    rolling.py, battery.py
src/agent/       rules.py, tools.py, brief.py
src/export/      to_json.py (writes the website's JSON files)
web/             Next.js site
notebooks/       EDA and results
```

## Data notes

- The price cap has changed over time. Monthly maximum prices in the data show
  Rs 20,000/MWh in April 2022, Rs 12,000 from May 2022 to March 2023, and Rs 10,000
  from April 2023 on. Confirm the exact switch dates before building the cap-hit feature.
- Current history: every day since 2022-04-01, 96 blocks a day, no gaps.
- The DAM for day D clears on day D-1, so every price feature must lag by at least one day.
