import math

import numpy as np
import pandas as pd
import pytest
from helpers import population

from credit_scorecard.binning import fit_binning
from credit_scorecard.reject import AcceptsOnly
from credit_scorecard.scorecard import Scorecard
from credit_scorecard.simulate import FEATURES


@pytest.fixture(scope="module")
def model_and_data():
    pop = population("mnar", 1)
    obs = pop.observed()
    return AcceptsOnly().fit(obs), pop.frame.loc[:, list(FEATURES)]


def one_feature_scorecard(intercept):
    x = pd.DataFrame({"x": np.repeat(np.arange(1.0, 11.0), 100)})
    y = np.concatenate([[1.0] * k + [0.0] * (100 - k) for k in range(5, 55, 5)])
    table = fit_binning(x, y, min_iv=0.0)
    return Scorecard(binning=table, coef=[0.0], intercept=intercept), x


def test_pdo_600_points_is_fifty_to_one_odds():
    card, x = one_feature_scorecard(-math.log(50.0))
    assert card.predict_pd(x)[0] == pytest.approx(1 / 51)
    assert card.score(x)[0] == pytest.approx(600.0, abs=1e-9)


def test_doubling_the_odds_adds_exactly_twenty_points():
    base, x = one_feature_scorecard(-math.log(50.0))
    doubled, _ = one_feature_scorecard(-math.log(100.0))
    halved, _ = one_feature_scorecard(-math.log(25.0))
    assert doubled.score(x)[0] - base.score(x)[0] == pytest.approx(20.0, abs=1e-9)
    assert halved.score(x)[0] - base.score(x)[0] == pytest.approx(-20.0, abs=1e-9)


def test_points_table_total_reproduces_score_within_rounding_bound(model_and_data):
    model, frame = model_and_data
    sample = frame.sample(100, random_state=0)
    gap = np.abs(model.points_score(sample) - model.score(sample))
    assert gap.max() <= model.rounding_bound()
    assert model.rounding_bound() == 0.5 * len(model.features)
    assert gap.mean() < model.rounding_bound()


def test_points_are_integers(model_and_data):
    model, _ = model_and_data
    for pts in model.points().values():
        assert all(isinstance(v, int) for v in pts)


def test_coefficients_are_negative_on_good_over_bad_woe(model_and_data):
    model, _ = model_and_data
    assert all(c < 0 for c in model.coef)


def test_months_at_address_is_not_in_the_model(model_and_data):
    model, _ = model_and_data
    assert "months_at_address" not in model.features
    assert "bureau_score" in model.features


def test_predicted_pd_in_unit_interval_and_orders_like_score(model_and_data):
    model, frame = model_and_data
    pd_hat = model.predict_pd(frame)
    assert ((pd_hat > 0) & (pd_hat < 1)).all()
    assert np.corrcoef(pd_hat, model.score(frame))[0, 1] < -0.9


def best_bin_applicant(model, frame):
    row = {}
    for name in model.features:
        fb = model.binning.features[name]
        pts = model.points()[name][: fb.n_bins]
        best = int(np.argmax(pts))
        idx = fb.bin_index(frame[name])
        row[name] = frame[name][idx == best].iloc[0]
    return row


def test_reason_code_for_applicant_weak_only_on_utilisation(model_and_data):
    model, frame = model_and_data
    row = best_bin_applicant(model, frame)
    fb = model.binning.features["revolving_utilisation"]
    worst = int(np.argmin(model.points()["revolving_utilisation"][: fb.n_bins]))
    row["revolving_utilisation"] = frame["revolving_utilisation"][
        fb.bin_index(frame["revolving_utilisation"]) == worst
    ].iloc[0]
    codes = model.reason_codes(row)
    assert [c.feature for c in codes] == ["revolving_utilisation"]
    assert codes[0].shortfall > 0
    assert codes[0].best_points - codes[0].points == codes[0].shortfall


def test_reason_codes_are_ranked_capped_and_deterministic(model_and_data):
    model, frame = model_and_data
    worst = {}
    for name in model.features:
        fb = model.binning.features[name]
        idx = int(np.argmin(model.points()[name][: fb.n_bins]))
        worst[name] = frame[name][fb.bin_index(frame[name]) == idx].iloc[0]
    first = model.reason_codes(worst)
    again = model.reason_codes(dict(worst))
    assert first == again
    assert len(first) == 4
    keys = [(-c.shortfall, c.feature) for c in first]
    assert keys == sorted(keys)


def test_reason_codes_empty_when_every_feature_is_best(model_and_data):
    model, frame = model_and_data
    assert model.reason_codes(best_bin_applicant(model, frame)) == []


def test_model_json_round_trip_scores_identically(model_and_data, tmp_path):
    model, frame = model_and_data
    path = tmp_path / "model.json"
    model.save(path)
    back = Scorecard.load(path)
    np.testing.assert_allclose(back.score(frame), model.score(frame), atol=1e-12)
    assert back.points() == model.points()


def test_fit_without_any_feature_above_min_iv_raises():
    frame = pd.DataFrame({"x": np.arange(100.0)})
    y = np.tile([0.0, 1.0], 50)
    table = fit_binning(frame, y, min_iv=10.0)
    with pytest.raises(ValueError, match="IV filter"):
        Scorecard.fit(frame, y, binning=table)


def test_points_table_has_a_row_per_bin_and_a_missing_row_when_seen(model_and_data):
    model, _ = model_and_data
    table = model.points_table()
    assert set(table["feature"]) == set(model.features)
    assert list(table.columns) == ["feature", "bin", "good", "bad", "woe", "points"]
    fb = model.binning.features["bureau_score"]
    assert (table["feature"] == "bureau_score").sum() == fb.n_bins
