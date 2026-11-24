"""LightGBM quantile forecaster: one model each for P10, P50 and P90.

Each model is trained with the pinball (quantile) loss for its quantile, so P50
aims at the median price and P10/P90 bracket it. Quantile models are overconfident
out of sample, so with calibrate_days set the P10-P90 band is widened per hour of
day by conformal calibration on the most recent training days (see _calibrate).

Two options tried during tuning (see TUNED at the bottom for what won):
  - target="cap_share" trains on price / price cap (0..1) instead of Rs/MWh. The cap
    changed from 12,000 to 10,000 in April 2023, so this puts old and new data on
    the same scale; predictions are multiplied back by the cap of the forecast day.
  - half_life_days weights recent days more (solar capacity keeps growing, so the
    market of three years ago is less like tomorrow's). None = equal weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.build import TARGET, feature_columns
from src.models.base import PRED_COLS, QUANTILES, tidy

BASE_PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,  # all cores
    "seed": 7,
}


def to_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return df.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy()


@dataclass
class LGBMQuantile:
    name: str = "lgbm"
    params: dict = field(default_factory=dict)
    n_estimators: int = 600
    target: Literal["raw", "cap_share"] = "cap_share"
    half_life_days: float | None = None
    quantiles: tuple[float, ...] = QUANTILES
    exclude: tuple[str, ...] = ()
    calibrate_days: int | None = None
    models: dict[float, lgb.Booster] = field(default_factory=dict, repr=False)
    features: list[str] = field(default_factory=list, repr=False)
    band_adjust: pl.DataFrame | None = field(default=None, repr=False)

    def _y(self, df: pl.DataFrame) -> np.ndarray:
        y = df[TARGET].to_numpy()
        return y / df["price_cap_rs_mwh"].to_numpy() if self.target == "cap_share" else y

    def _weights(self, df: pl.DataFrame) -> np.ndarray | None:
        if not self.half_life_days:
            return None
        age = (df["delivery_date"].max() - df["delivery_date"]).dt.total_days().to_numpy()
        return 0.5 ** (age / self.half_life_days)

    def _train(self, df: pl.DataFrame, quantiles: tuple[float, ...]) -> dict[float, lgb.Booster]:
        data = lgb.Dataset(to_matrix(df, self.features), self._y(df), weight=self._weights(df),
                           feature_name=self.features, free_raw_data=False)
        return {
            q: lgb.train({**BASE_PARAMS, **self.params, "alpha": q}, data, num_boost_round=self.n_estimators)
            for q in quantiles
        }

    def _raw(self, models: dict[float, lgb.Booster], rows: pl.DataFrame) -> dict[float, np.ndarray]:
        X = to_matrix(rows, self.features)
        scale = rows["price_cap_rs_mwh"].to_numpy() if self.target == "cap_share" else 1.0
        return {q: m.predict(X) * scale for q, m in models.items()}

    def _calibrate(self, train: pl.DataFrame) -> pl.DataFrame | None:
        """Conformal widening of the P10-P90 band (asymmetric, per hour of day).

        Fit P10/P90 on all but the last `calibrate_days` of the training data, see how
        far actual prices land outside the band on those held-out days, and store the
        shift that would have made 10% fall below P10 and 10% above P90.
        """
        cut = train["delivery_date"].max() - timedelta(days=self.calibrate_days)
        fit_part, held_out = train.filter(pl.col("delivery_date") <= cut), train.filter(pl.col("delivery_date") > cut)
        if fit_part["delivery_date"].n_unique() < self.calibrate_days:
            return None  # too little history to hold any back
        raw = self._raw(self._train(fit_part, (0.1, 0.9)), held_out)
        return (
            held_out.select("hour", TARGET)
            .with_columns(
                (pl.Series(raw[0.1]) - pl.col(TARGET)).alias("below"),  # > 0 means y fell under P10
                (pl.col(TARGET) - pl.Series(raw[0.9])).alias("above"),  # > 0 means y rose over P90
            )
            .group_by("hour")
            .agg(pl.col("below").quantile(0.9).alias("lo_shift"), pl.col("above").quantile(0.9).alias("hi_shift"))
        )

    def fit(self, train: pl.DataFrame) -> None:
        self.features = [c for c in feature_columns(train) if c not in self.exclude]
        has_band = {0.1, 0.9} <= set(self.quantiles)
        self.band_adjust = self._calibrate(train) if self.calibrate_days and has_band else None
        self.models = self._train(train, self.quantiles)

    def predict(self, rows: pl.DataFrame) -> pl.DataFrame:
        if not self.models:
            raise RuntimeError(f"{self.name}: call fit() first")
        raw = self._raw(self.models, rows)
        mid = raw.get(0.5, next(iter(raw.values())))
        # When tuning with P50 only, the band collapses onto P50.
        pred = pl.DataFrame({col: raw.get(q, mid) for col, q in zip(PRED_COLS, QUANTILES)})
        if self.band_adjust is not None:
            shift = rows.select("hour").join(self.band_adjust, on="hour", how="left").fill_null(0.0)
            pred = pred.with_columns(pl.col("p10") - shift["lo_shift"], pl.col("p90") + shift["hi_shift"])
        return tidy(pred, rows)

    def contributions(self, rows: pl.DataFrame, quantile: float = 0.5) -> pl.DataFrame:
        """TreeSHAP values of the given quantile model (in model units), one column per feature."""
        contrib = self.models[quantile].predict(to_matrix(rows, self.features), pred_contrib=True)
        return pl.DataFrame(contrib[:, :-1], schema=self.features)


# Best settings from `python -m src.models.tune` on the validation year
# (results in data/backtests/tuning.csv). P50 MAE 493 vs 496 for the defaults:
# all 13 candidates landed within 493-518, so the features matter far more than
# these knobs. Neither the cap-share target nor recency weighting helped.
TUNED: dict = {
    "target": "raw",
    "half_life_days": None,
    "n_estimators": 600,
    "params": {"min_data_in_leaf": 300},
    # Raw quantile models covered only 59% of prices inside P10-P90 on val (target
    # 80%). Conformal calibration on the last 60 days lifted that to 74%; on the
    # last 365 days (every season represented) to 78%, with a better pinball loss.
    "calibrate_days": 365,
}


def tuned_lgbm() -> LGBMQuantile:
    return LGBMQuantile(name="lgbm", **TUNED)
