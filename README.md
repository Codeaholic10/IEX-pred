# Live forecasts

This branch holds only data. Every morning the `Daily forecast` GitHub Actions
job (`.github/workflows/daily.yml` on `main`) forecasts tomorrow's IEX
Day-Ahead Market prices and commits them here:

- `forecasts.csv`: every live forecast so far, one row per 15-minute block
- `latest.json`: tomorrow's forecast, signals, battery plan and brief
- `track.json`: earlier live forecasts scored against the prices that cleared
- `backtest.json`: the frozen backtest results

The website reads these files directly. Do not edit them by hand.
