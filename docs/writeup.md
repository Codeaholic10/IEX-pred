# Forecasting India's day-ahead power price, and what the forecast is worth

Every day the Indian Energy Exchange (IEX) runs a Day-Ahead Market: buyers and
sellers bid for electricity delivered tomorrow, and the market clears one price for
each of tomorrow's 96 fifteen-minute blocks. Bids for day D close at noon on D-1.
This project forecasts those 96 prices before the deadline, attaches an honest
uncertainty band, turns the forecast into decisions, and checks whether the
decisions would have made money. It runs live at
[iex-pred.vercel.app](https://iex-pred.vercel.app).

## The market in one picture

Three years of prices show a very regular shape. Middays are cheap, because solar
floods the grid; evenings are dear, because the sun sets while demand stays high.
About 18% of all blocks clear at the price cap, which has been Rs 10,000/MWh since
April 2023. Sundays are about 18% cheaper than weekdays. The hard part of the
problem is not the shape but the level: how high the evening goes, and whether it
hits the cap.

## Data

- **Prices and bids:** every 15-minute block since 1 April 2022 (the first day of
  15-minute trading), scraped from IEX's public market snapshot: 163,680 blocks
  over 1,705 days, with no gaps.
- **Weather:** forecasts, not observations, from Open-Meteo for eight demand cities
  and three solar and wind sites. On the real day a trader only has a forecast, so
  the model must be scored on forecasts too. Two versions are kept: short-range
  forecasts for the long training history, and the forecast made 24 hours ahead
  (what a trader has when bidding) for scoring.
- **Calendar:** national holidays, regional festivals, the Diwali week, the monsoon
  months and the price cap in force on each day.
- **News**, tried and dropped: the daily share of Indian news coverage about power
  cuts, heatwaves, coal and demand, from GDELT.

## Keeping the backtest honest

Two mistakes make electricity forecasts look better than they are: using
information that would not have existed yet, and tuning on the period used for
the final score. Three rules guard against them.

1. **No leakage.** Bids for D close at noon on D-1, when the latest known prices
   are D-1's (they cleared on D-2). Every price, bid and volume feature therefore
   comes from D-1 or earlier. A test scrambles all of day D's market data and
   checks that day D's features do not change.
2. **Rolling refits.** The backtest replays history month by month: the model is
   retrained on earlier days only, then forecasts every block of the month.
3. **A locked test year.** Every choice (features, tuning, the signal threshold,
   the battery rules) was made on a validation year (Dec 2024 to Nov 2025). The
   test year (Dec 2025 to Nov 2026) was scored once, at the end. It turned out to be
   a harder year: the average price rose from Rs 3,991 to Rs 4,908, and the share of
   blocks at the cap doubled from 12% to 26%.

## Models

- **Baselines.** "Same block yesterday", "same block last week" and a 7-day
  average. The first is surprisingly strong and is the bar to beat.
- **LightGBM.** Three quantile models (P10, P50 and P90) on 49 features. Raw
  quantile models are overconfident: only 59% of validation prices fell inside
  their P10-P90 band, against the 80% it should hold. Conformal calibration fixes
  this. Each month the model is refit without its last year of training data,
  and the band is widened, hour by hour, by however much would have put 10% of that
  year's prices on each side.
- **Foundation models, zero-shot.** Google's TimesFM 2.5 and 3.0 see only the
  price history and are never trained on IEX data. Kronos, a model for stock-price
  candles, was spot-checked on one week and lost the daily shape within hours
  (error 1,393 against 353 for LightGBM). A full year would have taken over two
  hours on a 4 GB laptop GPU and kept crashing it, so it went no further.

## Results

| Test year, Rs/MWh | LightGBM | TimesFM 3.0 | "Tomorrow = today" |
|---|---|---|---|
| Average error (MAE) | **514** | 602 | 639 |
| Evening-peak error, 18-24h | **532** | 684 | 793 |
| Prices inside P10-P90 (target 80%) | **80%** | 76% | 76% |

LightGBM cut the average error by 20% and the evening-peak error by 33%, close to
its validation results (25% and 36%) even though the test year was harsher. Its
calibrated band held exactly 80% of prices. TimesFM 3.0 beat every baseline
without seeing a single IEX-specific feature, but it stayed 17% behind LightGBM,
which also knows the weather, the calendar and yesterday's bids.

A year of good results can still be luck, so a Diebold-Mariano test compared the
models day by day. LightGBM's lead over both rivals is far beyond chance (p below
one in ten thousand, even on the evening peak alone). TimesFM's lead over "tomorrow = today" holds too, but only just (p = 0.02).

## What the inputs are worth

Ablations reran the validation backtest with one change each:

- **Weather is worth about 1% of error.** Recent prices already carry most of what
  the weather says. Perfect day-ahead weather would gain about another 1%.
- **Yesterday's bids matter at the cap.** Without them, the error on cap-price
  blocks rose 13%, though the average barely moved.
- **News adds nothing.** Heatwave and power-cut coverage peaks every April to June,
  a seasonal pattern the calendar and recent prices already carry.
- **SHAP** splits the model's attention roughly as past prices 66%, calendar 16%,
  bids 12% and weather 7%.

## From forecast to decisions

A forecast is only useful if it changes what someone does. The agent decides with
fixed rules and uses words only to explain them, so the backtest measures the
forecast, not the wording.

- **Signals.** For each hour, "rise" or "fall" when the P50 forecast is more than
  10% away from yesterday's price *and* the whole P10-P90 band lies on that side;
  otherwise "no strong signal". On the test year the agent flagged 3.3 hours a day
  and was right 93% of the time, with an average move of Rs 1,454/MWh.
- **A battery.** A 1 MWh battery that charges or discharges at up to 0.5 MW, loses
  10% of what it stores, and runs one cycle a day. Each day it plans its cycle from
  a price curve and is paid at the prices that actually clear.

| Battery, test year | Profit per day | Share of perfect foresight |
|---|---|---|
| Perfect foresight | Rs 6,518 | 100% |
| **LightGBM forecast** | **Rs 6,428** | **98.6%** |
| Yesterday's prices | Rs 6,399 | 98.2% |
| Fixed schedule (charge 13-15h, discharge 19-21h) | Rs 5,185 | 79.5% |

This was the most useful surprise of the project. The daily shape is so regular
that planning from yesterday's prices already earns 98% of the maximum, so a
better forecast adds only Rs 10,408 a year per MWh of battery. It closes about a
quarter of the remaining gap. A fixed clock-based schedule, by contrast, gives up a
fifth of the profit, because the cheapest and dearest hours move with the seasons.
For a simple battery the value is in looking at prices at all; forecast accuracy
matters more for trades that depend on the price level, such as a bid that has to
clear, or for the cap-price evenings where LightGBM's lead is largest.

- **A brief.** Four lines written from four tools (the forecast, the signals, the
  weather outlook and the SHAP drivers). They are fixed sentences, so the brief
  needs no API key and cannot contradict the signals. The tools already carry
  descriptions and parameters, so a language model could write the brief later.

## Going live

A GitHub Actions job tops up the data, retrains LightGBM on every earlier day,
forecasts the next delivery day still open for bids, and commits the numbers to a
data-only `live` branch. A Next.js site on Vercel reads them in the browser, so it
updates without redeploying.

The first live week taught one lesson about clocks. The job was scheduled for 09:00
IST, three hours before the deadline, but GitHub started its first two runs 9 and 10
hours late, after bids had closed. The fix makes the job deadline-aware instead of
trusting the schedule. It runs five times a day. Each run forecasts whichever day
is still open for bids, using only data published before its deadline. A fresher
on-time forecast replaces an older one. Any forecast finished after the
deadline is marked late and kept out of the track record.

## Limitations and next steps

- The battery is deliberately simple: hourly settlement, one cycle a day, no fees,
  no degradation, and no effect of its own trades on the price.
- The live track record is days old; the frozen test year is the real evidence.
- The scrapers depend on IEX's public page and Open-Meteo's free API.
- Natural next steps: bid curves rather than point prices, more batteries and
  cycles, the high-price HP-DAM segment, and a probabilistic score of the live band
  as the track record grows.
