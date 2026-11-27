"""TimesFM zero-shot forecasts of the 96 DAM blocks, one day at a time.

  timesfm25  TimesFM 2.5 (200M, Apache-2.0 weights): the one usable in the live site
  timesfm3   TimesFM 3.0 (non-commercial, non-production weights): research comparison only

Each forecast sees only the price series up to D-1 23:45 (context_days of history).
P10/P50/P90 come straight from the model's quantile head.

Usage:
  python -m src.models.timesfm_run                       # TimesFM 2.5 on val
  python -m src.models.timesfm_run --model timesfm3
  python -m src.models.timesfm_run --context-days 56
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from src.models.foundation import BLOCKS, assemble, context_window, finish, forecast_days, load_market

HORIZON = BLOCKS


def forecast_timesfm25(prices: np.ndarray, contexts: list[slice], batch: int) -> tuple[np.ndarray, ...]:
    import timesfm

    length = contexts[0].stop - contexts[0].start
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=False)
    model.compile(timesfm.ForecastConfig(
        max_context=length,
        max_horizon=HORIZON,
        normalize_inputs=True,
        per_core_batch_size=batch,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    ))
    _, q = model.forecast(horizon=HORIZON, inputs=[prices[c] for c in contexts])
    # q[..., 0] is the mean, q[..., 1:10] the deciles 0.1 .. 0.9
    return q[:, :HORIZON, 1], q[:, :HORIZON, 5], q[:, :HORIZON, 9]


def forecast_timesfm3(prices: np.ndarray, contexts: list[slice], batch: int) -> tuple[np.ndarray, ...]:
    import torch
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch",
                                          per_core_batch_size=batch, device=device))
    outs = list(model.predict_batch([prices[c].astype(np.float32) for c in contexts], horizon=HORIZON,
                                    return_quantiles=True, use_symmetric_averaging=False))
    q = np.stack([o.quantiles for o in outs])  # (days, 96, 9): deciles 0.1 .. 0.9
    return q[..., 0], q[..., 4], q[..., 8]


RUNNERS = {"timesfm25": forecast_timesfm25, "timesfm3": forecast_timesfm3}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(RUNNERS), default="timesfm25")
    parser.add_argument("--period", choices=["val", "test"], default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--context-days", type=int, default=28)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", help="leaderboard name (default: the model name)")
    args = parser.parse_args()
    if args.period == "test" and not args.allow_test:
        parser.error("the test period is locked until the final run; pass --allow-test if you mean it")

    started = time.time()
    df = load_market()
    days = forecast_days(df, args.period)
    contexts = [context_window(df, d, args.context_days * BLOCKS) for d in days]
    p10, p50, p90 = RUNNERS[args.model](df["y"].to_numpy().astype(np.float32), contexts, args.batch)
    preds = assemble(df, days, np.asarray(p10), np.asarray(p50), np.asarray(p90))
    finish(args.name or args.model, args.period, preds,
           {"context_days": args.context_days, "zero_shot": True}, started)


if __name__ == "__main__":
    main()
