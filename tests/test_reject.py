import numpy as np
import pandas as pd
import pytest
from helpers import population

from credit_scorecard.evaluate import evaluate
from credit_scorecard.reject import (
    AcceptsOnly,
    Fuzzy,
    Parcel,
    TestCellIPW,
    ipw_sample,
    make_strategy,
)
from credit_scorecard.simulate import Observed

EXACT = "newton-cholesky"


@pytest.mark.parametrize("scenario", ["mar", "mnar"])
def test_fuzzy_augmentation_is_a_fixed_point_of_the_accepts_fit(scenario):
    obs = population(scenario, 1).observed()
    base = AcceptsOnly(tol=1e-10, solver=EXACT).fit(obs)
    fuzzy = Fuzzy(tol=1e-10, solver=EXACT).fit(obs)
    assert fuzzy.features == base.features
    np.testing.assert_allclose(fuzzy.coef, base.coef, atol=1e-6)
    assert fuzzy.intercept == pytest.approx(base.intercept, abs=1e-6)


def test_fuzzy_with_the_default_lbfgs_solver_stays_within_solver_accuracy():
    obs = population("mnar", 1).observed()
    base = AcceptsOnly().fit(obs)
    fuzzy = Fuzzy().fit(obs)
    np.testing.assert_allclose(fuzzy.coef, base.coef, atol=1e-4)


def test_fuzzy_keeps_the_accepts_woe_table():
    obs = population("mnar", 2).observed()
    base = AcceptsOnly().fit(obs)
    fuzzy = Fuzzy().fit(obs)
    for name in base.features:
        assert fuzzy.binning.features[name].woe == base.binning.features[name].woe


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_mnar_accepts_only_is_optimistic_and_test_cell_ipw_recovers_the_truth(seed):
    pop = population("mnar", seed)
    obs = pop.observed()
    plain = evaluate(AcceptsOnly().fit(obs), pop).cutoffs.set_index("approval_rate")
    ipw = evaluate(TestCellIPW().fit(obs), pop).cutoffs.set_index("approval_rate")
    assert plain.loc[0.75, "error_pp"] <= -1.0
    assert abs(ipw.loc[0.75, "error_pp"]) < abs(plain.loc[0.75, "error_pp"])


def test_mnar_test_cell_ipw_mean_absolute_error_below_one_point():
    errors = []
    for seed in (1, 2, 3, 4, 5):
        pop = population("mnar", seed)
        ev = evaluate(TestCellIPW().fit(pop.observed()), pop)
        errors.append(abs(ev.cutoffs.set_index("approval_rate").loc[0.75, "error_pp"]))
    assert np.mean(errors) < 1.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_mnar_accepts_only_error_is_larger_than_mar_accepts_only_error(seed):
    def error(scenario):
        pop = population(scenario, seed)
        ev = evaluate(AcceptsOnly().fit(pop.observed()), pop)
        return ev.cutoffs.set_index("approval_rate").loc[0.75, "error_pp"]

    # The accepts-only model is optimistic under MAR as well; selection on the unrecorded
    # signal makes it clearly worse. The test checks the sign and the gap, not the cause.
    assert error("mar") < 0
    assert error("mnar") < error("mar") - 0.3


@pytest.mark.parametrize("scenario", ["mar", "mnar"])
def test_test_cell_ipw_error_is_small_in_both_scenarios(scenario):
    pop = population(scenario, 1)
    ev = evaluate(TestCellIPW().fit(pop.observed()), pop).cutoffs.set_index("approval_rate")
    assert abs(ev.loc[0.75, "error_pp"]) < 1.5


def test_ipw_weights_sum_to_the_ttd_size():
    obs = population("mnar", 1).observed()
    frame, y, w = ipw_sample(obs)
    assert abs(w.sum() - len(obs.frame)) / len(obs.frame) < 0.05
    assert len(frame) == len(y) == len(w)
    assert set(np.unique(w)) == {1.0, 20.0}
    assert (w == 1.0).sum() == len(obs.accepts)
    assert (w == 20.0).sum() == len(obs.test_cell)


def test_cell_rate_zero_raises_naming_the_test_cell():
    obs = population("mnar", 1).observed()
    with pytest.raises(ValueError, match="test cell"):
        ipw_sample(Observed(frame=obs.frame, cell_rate=0.0))
    with pytest.raises(ValueError, match="test cell"):
        TestCellIPW().fit(Observed(frame=obs.frame, cell_rate=0.0))


def test_missing_test_cell_rows_raise():
    obs = population("mnar", 1).observed()
    frame = obs.frame.copy()
    frame["test_cell"] = False
    with pytest.raises(ValueError, match="test cell"):
        ipw_sample(Observed(frame=frame, cell_rate=0.05))


def test_only_test_cell_ipw_reads_test_cell_outcomes():
    obs = population("mnar", 1).observed()
    frame = obs.frame.copy()
    frame.loc[frame["test_cell"], "bad"] = np.nan
    blind = Observed(frame=frame, cell_rate=0.05)
    for strategy in (AcceptsOnly(), Fuzzy(), Parcel(seed=3)):
        a = strategy.fit(obs)
        b = strategy.fit(blind)
        np.testing.assert_allclose(a.coef, b.coef, atol=1e-12)
    assert (
        TestCellIPW().fit(obs).coef
        != TestCellIPW()
        .fit(
            Observed(
                frame=obs.frame.assign(bad=np.where(obs.frame["test_cell"], 0.0, obs.frame["bad"])),
                cell_rate=0.05,
            )
        )
        .coef
    )


def test_parcel_is_seeded_and_inflates_predicted_risk():
    pop = population("mnar", 1)
    obs = pop.observed()
    a = Parcel(seed=11).fit(obs)
    b = Parcel(seed=11).fit(obs)
    c = Parcel(seed=12).fit(obs)
    assert a.coef == b.coef and a.intercept == b.intercept
    assert a.coef != c.coef
    plain = evaluate(AcceptsOnly().fit(obs), pop).cutoffs.set_index("approval_rate")
    parcel = evaluate(a, pop).cutoffs.set_index("approval_rate")
    assert parcel.loc[0.75, "predicted_bad_rate"] > plain.loc[0.75, "predicted_bad_rate"]


def test_parcel_rejects_non_positive_inflation():
    with pytest.raises(ValueError, match="inflation"):
        Parcel(inflation=0.0)


def test_strategies_share_one_interface():
    obs = population("mar", 1).observed()
    for name in ("accepts_only", "fuzzy", "parcel", "test_cell_ipw"):
        strategy = make_strategy(name)
        assert strategy.name == name
        assert isinstance(strategy.fit(obs).intercept, float)
    with pytest.raises(ValueError, match="unknown strategy"):
        make_strategy("nope")


def test_accepts_only_uses_policy_accepts_alone():
    obs = population("mnar", 1).observed()
    frame = obs.frame.copy()
    shuffled = pd.concat([frame[frame["policy_accept"]], frame[~frame["policy_accept"]]])
    a = AcceptsOnly().fit(obs)
    b = AcceptsOnly().fit(Observed(frame=shuffled, cell_rate=0.05))
    np.testing.assert_allclose(a.coef, b.coef, atol=1e-12)


def test_parcel_survives_tied_scores_from_a_two_feature_scorecard():
    # Few kept features means tied scores and repeated quantile edges; no band may be empty.
    obs = population("mnar", 2, 6000).observed()
    assert Parcel(seed=1).fit(obs).features
