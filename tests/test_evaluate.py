import numpy as np
import pytest
from helpers import population

from credit_scorecard.evaluate import (
    cutoff_table,
    decile_table,
    evaluate,
    ks_statistic,
    run_comparison,
    swap_set_table,
)
from credit_scorecard.reject import TestCellIPW


def fixture_arrays():
    pd_hat = (np.arange(20) + 1) / 100.0
    rng = np.random.default_rng(3)
    order = rng.permutation(20)
    bad = np.zeros(20)
    for v in (0.05, 0.12, 0.18, 0.19, 0.20):
        bad[int(round(v * 100)) - 1] = 1.0
    return pd_hat[order], bad[order]


def test_cutoff_table_matches_hand_computation():
    pd_hat, bad = fixture_arrays()
    table = cutoff_table(pd_hat, bad).set_index("approval_rate")
    assert table.loc[0.55, "approved"] == 11
    assert table.loc[0.55, "predicted_bad_rate"] == pytest.approx(0.06)
    assert table.loc[0.55, "true_bad_rate"] == pytest.approx(1 / 11)
    assert table.loc[0.65, "predicted_bad_rate"] == pytest.approx(0.07)
    assert table.loc[0.65, "true_bad_rate"] == pytest.approx(2 / 13)
    assert table.loc[0.75, "predicted_bad_rate"] == pytest.approx(0.08)
    assert table.loc[0.75, "true_bad_rate"] == pytest.approx(2 / 15)
    assert table.loc[0.75, "error_pp"] == pytest.approx((0.08 - 2 / 15) * 100)


def test_decile_table_partitions_the_population():
    pd_hat, bad = fixture_arrays()
    table = decile_table(pd_hat, bad)
    assert list(table["n"]) == [2] * 10
    assert table.loc[0, "predicted_bad_rate"] == pytest.approx(0.195)
    assert table.loc[0, "actual_bad_rate"] == pytest.approx(1.0)
    assert table.loc[9, "predicted_bad_rate"] == pytest.approx(0.015)


def test_ks_is_one_for_perfect_separation_and_zero_for_constant_scores():
    bad = np.array([0.0] * 50 + [1.0] * 50)
    pd_hat = np.array([0.1] * 50 + [0.9] * 50)
    assert ks_statistic(pd_hat, bad) == pytest.approx(1.0)
    shuffled = np.tile([0.0, 1.0], 50)
    assert ks_statistic(np.full(100, 0.5), shuffled) == pytest.approx(0.0)


def test_swap_sets_balance_exactly_and_use_hidden_outcomes():
    pop = population("mnar", 1)
    model = TestCellIPW().fit(pop.observed())
    pd_hat = model.predict_pd(pop.frame.loc[:, list(model.binning.features)])
    table = swap_set_table(pd_hat, pop.bad, pop.policy_accept).set_index("set")
    old, new = table.loc["incumbent_approvals", "n"], table.loc["new_approvals", "n"]
    assert old == new == pop.policy_accept.sum()
    assert new == old - table.loc["swap_outs", "n"] + table.loc["swap_ins", "n"]
    assert table.loc["kept", "n"] + table.loc["swap_outs", "n"] == old
    assert table.loc["swap_ins", "n"] > 0
    # Recompute the swap-in bad rate from the hidden truth.
    order = np.argsort(pd_hat, kind="stable")
    approved = np.zeros(pop.n, dtype=bool)
    approved[order[:old]] = True
    swap_in = approved & ~pop.policy_accept
    assert table.loc["swap_ins", "true_bad_rate"] == pytest.approx(pop.bad[swap_in].mean())


def test_incumbent_that_saw_the_hidden_signal_beats_a_model_that_did_not():
    pop = population("mnar", 2)
    swaps = evaluate(TestCellIPW().fit(pop.observed()), pop).swaps.set_index("set")
    assert swaps.loc["swap_outs", "true_bad_rate"] < swaps.loc["swap_ins", "true_bad_rate"]


def test_evaluation_metrics_are_consistent():
    pop = population("mnar", 1)
    ev = evaluate(TestCellIPW().fit(pop.observed()), pop)
    assert ev.gini == pytest.approx(2 * ev.auc - 1)
    assert 0.4 < ev.gini < 0.8
    assert 0.3 < ev.ks < 0.7
    assert ev.deciles["n"].sum() == pop.n
    assert ev.deciles["actual_bad_rate"].iloc[0] > ev.deciles["actual_bad_rate"].iloc[-1]


def test_run_comparison_has_one_row_per_seed_strategy_cutoff():
    df = run_comparison("mar", [1, 2], n=3_000, strategies=["accepts_only", "fuzzy"])
    assert len(df) == 2 * 2 * 3
    assert set(df["strategy"]) == {"accepts_only", "fuzzy"}
