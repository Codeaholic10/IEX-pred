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
