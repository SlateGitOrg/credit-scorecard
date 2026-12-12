import math

import numpy as np
import pandas as pd
import pytest
from helpers import population

from credit_scorecard.binning import (
    fit_binning,
    pool_bins,
    weighted_quantile_cuts,
    weighted_spearman_sign,
    woe_iv,
)
from credit_scorecard.simulate import FEATURES

# 1,000 rows: values 1..10, 100 rows each, with these bad counts per value. Values 2 and 3
# and values 5 and 6 and values 7 and 8 violate (or tie) the increasing bad rate and pool.
BAD_PER_VALUE = [10, 30, 20, 40, 50, 50, 70, 60, 90, 100]


def fixture_frame():
    x, y = [], []
    for value, bad in enumerate(BAD_PER_VALUE, start=1):
        x += [float(value)] * 100
        y += [1.0] * bad + [0.0] * (100 - bad)
    return pd.DataFrame({"x": x}), np.array(y)


def test_fixture_bins_woe_and_iv_match_hand_computation():
    frame, y = fixture_frame()
    table = fit_binning(frame, y, min_iv=0.0)
    fb = table.features["x"]
    # PAVA pools {2,3}, {5,6}, {7,8}; cuts open a bin at the listed value.
    assert fb.cuts == [2.0, 4.0, 5.0, 7.0, 9.0, 10.0]
    assert fb.bad[:7] == [10, 50, 40, 100, 130, 90, 100]
    assert fb.good[:7] == [90, 150, 60, 100, 70, 10, 0]

    good_total, bad_total, k = 480.0, 520.0, 7
    exp_woe, exp_iv = [], 0.0
    for g, b in zip(fb.good[:7], fb.bad[:7], strict=True):
        dg = (g + 0.5) / (good_total + 0.5 * k)
        db = (b + 0.5) / (bad_total + 0.5 * k)
        w = math.log(dg / db)
        exp_woe.append(w)
        exp_iv += (dg - db) * w
    assert fb.woe[:7] == pytest.approx(exp_woe, abs=1e-9)
    assert fb.iv == pytest.approx(exp_iv, abs=1e-9)
    # One bin spelled out by hand: bin 0 has 90 good and 10 bad.
    first = math.log((90.5 / 483.5) / (10.5 / 523.5))
    assert fb.woe[0] == pytest.approx(first, abs=1e-12)
    assert fb.woe[0] == pytest.approx(2.2335, abs=1e-4)


def test_fixture_bins_are_monotone_and_large_enough():
    frame, y = fixture_frame()
    fb = fit_binning(frame, y, min_iv=0.0).features["x"]
    rates = fb.bad_rates()
    assert np.all(np.diff(rates) > 0)
    sizes = np.array(fb.good[: fb.n_bins]) + np.array(fb.bad[: fb.n_bins])
    assert sizes.min() >= 0.05 * 1000


def test_small_bins_merge_into_nearest_rate_neighbour():
    # Four initial bins; the second is tiny and sits closer in rate to the first.
    good = np.array([80.0, 9.0, 60.0, 40.0])
    bad = np.array([10.0, 2.0, 30.0, 40.0])
    ranges = pool_bins(good, bad, min_weight=20.0, direction=1)
    assert ranges == [(0, 1), (2, 2), (3, 3)]


def test_pool_adjacent_violators_strict_direction():
    good = np.array([50.0, 50.0, 50.0, 50.0])
    bad = np.array([10.0, 10.0, 20.0, 15.0])
    assert pool_bins(good, bad, 0.0, 1) == [(0, 1), (2, 3)]
    assert pool_bins(good, bad, 0.0, -1) == [(0, 3)]
    assert pool_bins(good, bad, 0.0, None) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_woe_iv_symmetry_and_smoothing():
    woe, iv = woe_iv(np.array([50.0, 50.0]), np.array([50.0, 50.0]))
    assert woe == pytest.approx([0.0, 0.0])
    assert iv == pytest.approx(0.0)
    woe, _ = woe_iv(np.array([100.0, 0.0]), np.array([0.0, 100.0]))
    assert np.isfinite(woe).all() and woe[0] > 0 > woe[1]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_effective_feature_is_strictly_monotone(seed):
    obs = population("mnar", seed).observed()
    acc = obs.accepts
    table = fit_binning(acc.loc[:, list(FEATURES)], acc["bad"].to_numpy())
    checked = 0
    for name in table.kept:
        fb = table.features[name]
        if fb.kind != "numeric" or fb.n_bins < 2:
            continue
        rates = fb.bad_rates()
        assert np.all(np.diff(rates) > 0) or np.all(np.diff(rates) < 0), name
        sizes = np.array(fb.good[: fb.n_bins]) + np.array(fb.bad[: fb.n_bins])
        assert sizes.min() >= 0.05 * len(acc) - 1e-9, name
        checked += 1
    assert checked >= 4
    # Risk direction is the documented one.
    bureau = table.features["bureau_score"].bad_rates()
    assert np.all(np.diff(bureau) < 0)
    util = table.features["revolving_utilisation"].bad_rates()
    assert np.all(np.diff(util) > 0)


@pytest.mark.parametrize("seed", range(1, 11))
def test_iv_filter_drops_months_at_address(seed):
    # The accepts hold only about 300 bad accounts, so the raw IV of this pure-noise feature
    # reaches 0.02 to 0.03 in some seeds (3, 8, 13, 15, 17). The filter subtracts the expected
    # noise IV, (k - 1) (1 / G + 1 / B), so it is dropped in every seed tested. That is an
    # empirical result, not a guarantee: seed 24 of the first 30 still keeps it.
    acc = population("mnar", seed).observed().accepts
    table = fit_binning(acc.loc[:, list(FEATURES)], acc["bad"].to_numpy())
    assert "months_at_address" in table.dropped


def test_adjusted_iv_subtracts_the_expected_noise_iv():
    good = np.array([60.0, 50.0, 40.0])
    bad = np.array([5.0, 6.0, 9.0])
    frame = pd.DataFrame({"x": np.repeat([0.0, 1.0, 2.0], (65, 56, 49))})
    y = np.concatenate([[0.0] * 60 + [1.0] * 5, [0.0] * 50 + [1.0] * 6, [0.0] * 40 + [1.0] * 9])
    fb = fit_binning(frame, y, min_iv=0.0, min_share=0.0).features["x"]
    assert fb.iv_bias == pytest.approx(2 * (1 / good.sum() + 1 / bad.sum()), abs=1e-12)
    assert fb.adjusted_iv == pytest.approx(max(0.0, fb.iv - fb.iv_bias), abs=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bureau_score_has_the_highest_iv(seed):
    acc = population("mnar", seed).observed().accepts
    table = fit_binning(acc.loc[:, list(FEATURES)], acc["bad"].to_numpy())
    assert max(table.iv, key=table.iv.get) == "bureau_score"
    assert "bureau_score" in table.kept


def test_missing_values_get_their_own_bin():
    acc = population("mnar", 1).observed().accepts
    fb = fit_binning(acc.loc[:, list(FEATURES)], acc["bad"].to_numpy()).features[
        "months_at_address"
    ]
    assert fb.has_missing
    idx = fb.bin_index(pd.Series([np.nan, 24.0]))
    assert idx[0] == fb.missing_index and idx[1] != fb.missing_index
    assert fb.labels()[-1] == "Missing"


def test_missing_bin_is_neutral_when_training_has_no_missing():
    frame, y = fixture_frame()
    fb = fit_binning(frame, y, min_iv=0.0).features["x"]
    assert not fb.has_missing
    assert fb.woe_values(pd.Series([np.nan]))[0] == 0.0


def test_categorical_bins_are_ordered_by_bad_rate():
    acc = population("mnar", 1).observed().accepts
    fb = fit_binning(acc.loc[:, list(FEATURES)], acc["bad"].to_numpy()).features["employment_type"]
    assert fb.groups[0] == ["salaried"]
    assert sorted(c for g in fb.groups for c in g) == ["contract", "salaried", "self_employed"]
    assert fb.bin_index(pd.Series(["never_seen"]))[0] == fb.missing_index
    assert np.all(np.diff(fb.bad_rates()) > 0)


def test_integer_weights_equal_duplicated_rows():
    frame, y = fixture_frame()
    rng = np.random.default_rng(0)
    w = rng.integers(1, 4, len(y)).astype(float)
    weighted = fit_binning(frame, y, w, min_iv=0.0).features["x"]
    dup = np.repeat(np.arange(len(y)), w.astype(int))
    plain = fit_binning(frame.iloc[dup].reset_index(drop=True), y[dup], min_iv=0.0).features["x"]
    assert weighted.cuts == plain.cuts
    assert weighted.woe == pytest.approx(plain.woe, abs=1e-12)


def test_constant_feature_has_one_bin_and_zero_iv():
    frame = pd.DataFrame({"c": np.ones(200)})
    y = np.tile([0.0, 0.0, 0.0, 1.0], 50)
    table = fit_binning(frame, y)
    assert table.features["c"].n_bins == 1
    assert table.iv["c"] == 0.0
    assert table.kept == []


def test_weighted_quantile_cuts_drop_the_minimum():
    x = np.array([0.0] * 60 + [1.0] * 30 + [2.0] * 10)
    cuts = weighted_quantile_cuts(x, np.ones(100), 20)
    assert list(cuts) == [1.0, 2.0]


def test_spearman_sign():
    x = np.arange(10, dtype=float)
    w = np.ones(10)
    assert weighted_spearman_sign(x, x, w) == 1
    assert weighted_spearman_sign(x, -x, w) == -1


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        fit_binning(pd.DataFrame({"x": [1.0, 2.0]}), np.array([0.0]))


def test_spearman_sign_uses_the_weights_in_the_ranks():
    # Weighted mid-ranks of x are 0.5, 1.5, 12, 32, 42.5, 53, so the single bad row (x = 3)
    # sits at 32 against a weighted mean of 31.5: a positive sign. Ranking x by position
    # while weighting only the covariance gives -1 on the same data.
    x = np.arange(6.0)
    y = np.array([0, 0, 0, 1, 0, 0], dtype=float)
    w = np.array([1, 1, 20, 20, 1, 20], dtype=float)
    assert weighted_spearman_sign(x, y, w) == 1
