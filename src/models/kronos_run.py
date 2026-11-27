"""Kronos zero-shot forecasts of the 96 DAM blocks, one day at a time.

Kronos is a foundation model for financial candlesticks (K-lines), so each
15-minute block is turned into a candle:
  open = previous block's price, close = this block's price,
  high/low = max/min of the two, volume = cleared MW, amount = MW x price.

Kronos samples its forecast token by token. Each day is sampled `samples` times
as separate paths, and P10/P50/P90 are taken across those paths.

Kronos has no pip package: clone https://github.com/shiyu-coder/Kronos into
external/Kronos (git-ignored) and install `einops`.

  kronos_small  Kronos-small (24.7M params, context 512 = 5.3 days)
  kronos_mini   Kronos-mini  (4.1M params, context 2048 = 21 days)

Result (week 5): a spot check only. On 1-7 Dec 2024 Kronos-small scored MAE 1,393
and Kronos-mini 2,608, against 517 for "same block yesterday" and 353 for LightGBM.
Its sampled paths lose the midday solar dip and the evening peak within a few
hours and drift back to the context average. A full validation year takes over
two hours on a 4 GB laptop GPU and kept crashing it, so Kronos is left off the
leaderboard. Use --limit-days for checks like that one.

Usage:
  python -m src.models.kronos_run                       # Kronos-small on val
  python -m src.models.kronos_run --model kronos_mini
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import polars as pl

from src.backtest.metrics import score
from src.models.foundation import ROOT, BLOCKS, assemble, context_window, finish, forecast_days, load_market

KRONOS_DIR = ROOT / "external" / "Kronos"
VARIANTS = {
    "kronos_small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "kronos_mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
}
CLIP = 5.0


def candles(df: pl.DataFrame) -> np.ndarray:
    """(rows, 6) array: open, high, low, close, volume, amount."""
    c = df.select(
        pl.col("y").shift(1).fill_null(pl.col("y")).alias("open"),
        pl.col("y").alias("close"),
        pl.col("mcv_mw").alias("volume"),
    ).with_columns(
        pl.max_horizontal("open", "close").alias("high"),
        pl.min_horizontal("open", "close").alias("low"),
        (pl.col("volume") * pl.col("close")).alias("amount"),
    )
    return c.select("open", "high", "low", "close", "volume", "amount").to_numpy().astype(np.float32)


def stamps(df: pl.DataFrame) -> np.ndarray:
    """(rows, 5) time features in Kronos's order: minute, hour, weekday (Mon=0), day, month."""
    t = pl.col("ts")
    return df.select(
        t.dt.minute().alias("minute"), t.dt.hour().alias("hour"), (t.dt.weekday() - 1).alias("weekday"),
        t.dt.day().alias("day"), t.dt.month().alias("month"),
    ).to_numpy().astype(np.float32)


def sample_paths(model_id: str, tokenizer_id: str, max_context: int, x: np.ndarray, xs: np.ndarray,
                 ys: np.ndarray, samples: int, top_p: float, temperature: float) -> np.ndarray:
    """Return close-price paths of shape (series, samples, horizon) in Rs/MWh."""
    import torch

    sys.path.insert(0, str(KRONOS_DIR))
    from model import Kronos, KronosTokenizer
    from model.kronos import auto_regressive_inference

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if not hasattr(sample_paths, "_cache"):
        tok = KronosTokenizer.from_pretrained(tokenizer_id).to(device).eval()
        net = Kronos.from_pretrained(model_id).to(device).eval()
        sample_paths._cache = (tok, net)
    tok, net = sample_paths._cache

    # Normalise each series by its own context, as KronosPredictor does.
    mean, std = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True) + 1e-5
    xn = np.clip((x - mean) / std, -CLIP, CLIP)
    rep = lambda a: np.repeat(a, samples, axis=0)  # noqa: E731 - one row per sampled path
    out = auto_regressive_inference(
        tok, net,
        torch.from_numpy(rep(xn)).to(device), torch.from_numpy(rep(xs)).to(device),
        torch.from_numpy(rep(ys)).to(device),
        max_context, ys.shape[1], CLIP, temperature, 0, top_p, 1, False,
    )[:, -ys.shape[1]:, :]
    out = out.reshape(x.shape[0], samples, ys.shape[1], 6) * std[:, None] + mean[:, None]
    return out[..., 3]  # close


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(VARIANTS), default="kronos_small")
    parser.add_argument("--period", choices=["val", "test"], default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--days-per-batch", type=int, default=4)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--limit-days", type=int, help="only the first N days (for a quick check)")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked until the final run; pass --allow-test if you mean it")

    started = time.time()
    model_id, tokenizer_id, max_context = VARIANTS[args.model]
    df = load_market()
    days = forecast_days(df, args.period)[: args.limit_days]
    feats, times = candles(df), stamps(df)

    paths = []
    for i in range(0, len(days), args.days_per_batch):
        chunk = days[i : i + args.days_per_batch]
        ctx = [context_window(df, d, max_context) for d in chunk]
        tgt = [slice(c.stop, c.stop + BLOCKS) for c in ctx]
        paths.append(sample_paths(
            model_id, tokenizer_id, max_context,
            np.stack([feats[c] for c in ctx]), np.stack([times[c] for c in ctx]), np.stack([times[t] for t in tgt]),
            args.samples, args.top_p, args.temperature,
        ))
        print(f"  {chunk[-1]}  ({time.time() - started:.0f}s)", flush=True)
    p = np.concatenate(paths)  # (days, samples, 96)
    q10, q50, q90 = (np.quantile(p, q, axis=1) for q in (0.1, 0.5, 0.9))

    preds = assemble(df, days, q10, q50, q90)
    if args.limit_days:  # quick check: print, don't touch the leaderboard
        s = score(preds)
        print({k: round(v, 3) for k, v in s.items()})
        return
    finish(args.model, args.period, preds,
           {"samples": args.samples, "top_p": args.top_p, "temperature": args.temperature,
            "context_blocks": max_context, "zero_shot": True}, started)


if __name__ == "__main__":
    main()
