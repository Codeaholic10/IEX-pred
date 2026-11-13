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
- The DAM for day D clears on day D-1, so every price feature must lag by at least one day.
