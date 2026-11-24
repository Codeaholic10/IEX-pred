from datetime import date

import numpy as np
import polars as pl
import pytest

from src.backtest import rolling
from src.features.build import build_features
from src.models.lgbm import LGBMQuantile, to_matrix
from tests.test_leakage import _synthetic_dataset


@pytest.fixture(scope="module")
def feats():
    return build_features(_synthetic_dataset())


def _small(**kw) -> LGBMQuantile:
    return LGBMQuantile(n_estimators=20, params={"min_data_in_leaf": 20, "num_threads": 1}, **kw)


def test_predictions_are_ordered_and_within_cap(feats):
    preds = rolling.run(_small(), feats, feats, date(2024, 4, 1), date(2024, 4, 14))
    assert preds.height == 14 * 96
    assert (preds["p10"] <= preds["p50"]).all() and (preds["p50"] <= preds["p90"]).all()
    assert (preds["p10"] >= 0).all() and (preds["p90"] <= preds["price_cap_rs_mwh"]).all()


def test_cap_share_model_predicts_a_fraction_that_is_scaled_back(feats):
    train = feats.filter(pl.col("delivery_date") < date(2024, 4, 1))
    rows = feats.filter(pl.col("delivery_date") == date(2024, 4, 2))
    model = _small(quantiles=(0.5,))
    model.fit(train)
    raw = model.models[0.5].predict(to_matrix(rows, model.features))
    assert raw.max() < 1.5  # trained on price / cap, not Rs/MWh
    cap = rows["price_cap_rs_mwh"].to_numpy()
    assert np.allclose(model.predict(rows)["p50"].to_numpy(), np.clip(raw * cap, 0, cap))


def test_recency_weights_halve_every_half_life(feats):
    model = _small(half_life_days=10)
    w = model._weights(feats)
    newest = feats["delivery_date"] == feats["delivery_date"].max()
    ten_days = (feats["delivery_date"].max() - feats["delivery_date"]).dt.total_days() == 10
    assert np.allclose(w[newest.to_numpy()], 1.0)
    assert np.allclose(w[ten_days.to_numpy()], 0.5)


def test_shap_contributions_add_up_to_the_prediction(feats):
    train = feats.filter(pl.col("delivery_date") < date(2024, 4, 1))
    rows = feats.filter(pl.col("delivery_date") == date(2024, 4, 2))
    model = _small(quantiles=(0.5,))
    model.fit(train)
    contrib = model.models[0.5].predict(to_matrix(rows, model.features), pred_contrib=True)
    raw = model.models[0.5].predict(to_matrix(rows, model.features))
    assert np.allclose(contrib.sum(axis=1), raw)
    assert model.contributions(rows).columns == model.features


def test_calibration_measures_how_far_prices_land_outside_the_band(feats, monkeypatch):
    model = _small(calibrate_days=5)
    model.features = ["hour"]
    # Pretend the held-out P10 sits 50 above every price and P90 sits 30 below it.
    monkeypatch.setattr(model, "_train", lambda df, qs: {})
    monkeypatch.setattr(model, "_raw", lambda models, rows: {0.1: rows["y"].to_numpy() + 50,
                                                             0.9: rows["y"].to_numpy() - 30})
    adj = model._calibrate(feats.filter(pl.col("delivery_date") < date(2024, 4, 10)))
    assert adj.height == 24
    assert np.allclose(adj["lo_shift"].to_numpy(), 50)  # widen P10 down by 50
    assert np.allclose(adj["hi_shift"].to_numpy(), 30)  # widen P90 up by 30


def test_band_shift_is_applied_per_hour(feats):
    train = feats.filter(pl.col("delivery_date") < date(2024, 4, 10))
    rows = feats.filter(pl.col("delivery_date") >= date(2024, 4, 10))
    model = _small()
    model.fit(train)
    before = model.predict(rows)
    model.band_adjust = pl.DataFrame({"hour": list(range(24)), "lo_shift": [100.0] * 24, "hi_shift": [200.0] * 24},
                                     schema_overrides={"hour": pl.Int8})
    after = model.predict(rows)
    cap = rows["price_cap_rs_mwh"]
    assert np.allclose(after["p10"].to_numpy(), (before["p10"] - 100).clip(0, None).to_numpy())
    assert np.allclose(after["p90"].to_numpy(), np.minimum(before["p90"].to_numpy() + 200, cap.to_numpy()))
    assert after["p50"].equals(before["p50"])


def test_calibration_is_skipped_without_enough_history(feats):
    model = _small(calibrate_days=60)
    model.fit(feats.filter(pl.col("delivery_date") < date(2024, 4, 10)))
    assert model.band_adjust is None
