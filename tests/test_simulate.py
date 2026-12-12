import numpy as np
import pandas as pd
import pytest
from helpers import population

from credit_scorecard.simulate import (
    FEATURES,
    OBSERVED_COLUMNS,
    read_observed,
    simulate,
    write_csv,
)


def test_shape_and_vintages():
    pop = population("mnar", 1)
    assert pop.n == 30_000
    assert pop.frame["vintage"].nunique() == 24
    assert set(pop.frame["employment_type"]) == {"salaried", "self_employed", "contract"}


def test_overall_bad_rate_is_about_nine_percent():
    for seed in (1, 2, 3):
        assert abs(population("mnar", seed).bad.mean() - 0.09) < 0.012


def test_missing_months_at_address_about_five_percent():
    share = population("mnar", 1).frame["months_at_address"].isna().mean()
    assert 0.04 < share < 0.06


def test_feature_ranges():
    frame = population("mnar", 1).frame
    assert frame["bureau_score"].between(300, 850).all()
    assert frame["revolving_utilisation"].between(0, 1.2).all()
    assert frame["delinquencies_24m"].min() >= 0
    assert frame["income_band"].isin(range(1, 7)).all()


def test_same_seed_is_identical_and_other_seed_differs():
    a = simulate("mnar", 7, 2_000).frame
    b = simulate("mnar", 7, 2_000).frame
    c = simulate("mnar", 8, 2_000).frame
    pd.testing.assert_frame_equal(a, b)
    assert not a["bureau_score"].equals(c["bureau_score"])


def test_policy_approval_rate_and_test_cell_share():
    for scenario in ("mar", "mnar"):
        pop = population(scenario, 1)
        frame = pop.frame
        assert abs(frame["policy_accept"].mean() - 0.55) < 0.001
        declines = (~frame["policy_accept"]).sum()
        cell = frame["test_cell"].sum()
        assert cell == round(0.05 * declines)
        assert not (frame["test_cell"] & frame["policy_accept"]).any()


def test_observed_view_hides_decline_outcomes_except_test_cell():
    pop = population("mnar", 1)
    obs = pop.observed()
    frame = obs.frame
    visible = frame["policy_accept"] | frame["test_cell"]
    assert frame.loc[visible, "bad"].notna().all()
    assert frame.loc[~visible, "bad"].isna().all()
    assert list(frame.columns) == list(OBSERVED_COLUMNS)
    assert "u" not in frame.columns and "p_bad" not in frame.columns
    assert obs.cell_rate == 0.05


def test_mnar_policy_selects_on_unrecorded_signal_and_mar_does_not():
    mnar = population("mnar", 1).frame
    mar = population("mar", 1).frame
    gap_mnar = (
        mnar.loc[mnar["policy_accept"], "u"].mean() - mnar.loc[~mnar["policy_accept"], "u"].mean()
    )
    gap_mar = mar.loc[mar["policy_accept"], "u"].mean() - mar.loc[~mar["policy_accept"], "u"].mean()
    assert gap_mnar > 0.4
    assert abs(gap_mar) < 0.05


def test_unrecorded_signal_lowers_default_risk():
    frame = population("mnar", 1).frame
    assert np.corrcoef(frame["u"], frame["p_bad"])[0, 1] < -0.2


def test_invalid_arguments():
    with pytest.raises(ValueError, match="scenario"):
        simulate("nope")
    with pytest.raises(ValueError, match="cell_rate"):
        simulate("mnar", cell_rate=0.0)


def test_csv_round_trip(tmp_path):
    obs = simulate("mar", 3, 1_500).observed()
    path = tmp_path / "observed.csv"
    write_csv(obs.frame, path)
    back = read_observed(path)
    assert list(back.frame.columns) == list(OBSERVED_COLUMNS)
    assert back.frame["policy_accept"].sum() == obs.frame["policy_accept"].sum()
    np.testing.assert_allclose(
        back.frame["bureau_score"].to_numpy(), obs.frame["bureau_score"].to_numpy()
    )
    assert back.frame["bad"].isna().sum() == obs.frame["bad"].isna().sum()


def test_read_observed_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"bureau_score": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        read_observed(path)


def test_features_constant_matches_columns():
    assert all(f in population("mnar", 1).frame.columns for f in FEATURES)
