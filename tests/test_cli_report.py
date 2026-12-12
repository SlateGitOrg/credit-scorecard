import pandas as pd
import pytest
from helpers import clean

from credit_scorecard.cli import main
from credit_scorecard.report import format_markdown, format_table, summarise, write_report


def run(capsys, *argv):
    code = main(list(argv))
    return code, clean(capsys.readouterr().out)


def per_seed_frame():
    rows = []
    for seed in (1, 2):
        for strategy, err in (("accepts_only", -3.0), ("test_cell_ipw", 0.5)):
            for rate, pred, true in (
                (0.55, 0.02, 0.03),
                (0.65, 0.03, 0.04),
                (0.75, 0.04, 0.04 - err / 100),
            ):
                rows.append(
                    {
                        "seed": seed,
                        "strategy": strategy,
                        "approval_rate": rate,
                        "approved": 100,
                        "predicted_bad_rate": pred,
                        "true_bad_rate": true,
                        "error_pp": err if rate == 0.75 else 0.0,
                        "gini": 0.5,
                        "auc": 0.75,
                        "ks": 0.4,
                    }
                )
    return pd.DataFrame(rows)


def test_summarise_means_over_seeds_in_strategy_order():
    summary = summarise(per_seed_frame())
    assert list(summary["strategy"]) == ["accepts_only", "test_cell_ipw"]
    assert summary.loc[0, "error_75_pp"] == pytest.approx(-3.0)
    assert summary.loc[0, "abs_error_75_pp"] == pytest.approx(3.0)
    assert summary.loc[1, "gini"] == pytest.approx(0.5)


def test_format_table_one_row_per_strategy():
    text = format_table(summarise(per_seed_frame()))
    lines = text.splitlines()
    assert len(lines) == 2 + 2
    assert lines[2].startswith("accepts_only") and lines[3].startswith("test_cell_ipw")
    assert "-3.00" in lines[2]


def test_markdown_lists_seeds_and_rows():
    md = format_markdown(summarise(per_seed_frame()), "mnar", [1, 2])
    assert "Seeds: 1, 2" in md
    assert md.count("| accepts_only |") == 1


def test_write_report_outputs_three_files(tmp_path):
    paths = write_report(per_seed_frame(), tmp_path, "mnar", [1, 2])
    assert [p.name for p in paths] == ["comparison.md", "comparison.csv", "per_seed.csv"]
    assert all(p.exists() for p in paths)


def test_simulate_fit_scorecard_explain_pipeline(tmp_path, capsys):
    out = tmp_path / "sim"
    code, text = run(
        capsys, "simulate", "--scenario", "mnar", "--seed", "4", "--n", "4000", "--out", str(out)
    )
    assert code == 0 and "applicants=4000" in text
    assert (out / "observed.csv").exists() and (out / "truth.csv").exists()

    model = tmp_path / "model.json"
    code, text = run(
        capsys,
        "fit",
        "--data",
        str(out / "observed.csv"),
        "--strategy",
        "test_cell_ipw",
        "--out",
        str(model),
    )
    assert code == 0 and "kept=" in text and "dropped=" in text

    code, text = run(capsys, "scorecard", "--model", str(model), "--rows", "3")
    assert code == 0 and "600 points = 50:1 good:bad" in text and "bureau_score" in text

    code, text = run(
        capsys,
        "explain",
        "--model",
        str(model),
        "--applicants",
        str(out / "observed.csv"),
        "--id",
        "10",
    )
    assert code == 0 and text.startswith("applicant 10: score") and "reason codes:" in text


def test_simulate_output_is_byte_identical_for_the_same_seed(tmp_path, capsys):
    for name in ("a", "b"):
        main(["simulate", "--seed", "9", "--n", "2000", "--out", str(tmp_path / name)])
    capsys.readouterr()
    for fname in ("observed.csv", "truth.csv"):
        assert (tmp_path / "a" / fname).read_bytes() == (tmp_path / "b" / fname).read_bytes()


def test_compare_prints_one_row_per_strategy(capsys):
    code, text = run(capsys, "compare", "--scenario", "mnar", "--seeds", "2", "--n", "6000")
    assert code == 0
    for name in ("accepts_only", "fuzzy", "parcel", "test_cell_ipw"):
        assert text.count(name) == 1
    assert "seeds=2" in text


def test_compare_report_files_are_byte_identical_across_runs(tmp_path, capsys):
    for name in ("a", "b"):
        main(
            [
                "compare",
                "--scenario",
                "mar",
                "--seeds",
                "1",
                "--n",
                "5000",
                "--out",
                str(tmp_path / name),
            ]
        )
    capsys.readouterr()
    for fname in (
        "comparison.md",
        "comparison.csv",
        "per_seed.csv",
        "deciles.csv",
        "swap_sets.csv",
    ):
        assert (tmp_path / "a" / fname).read_bytes() == (tmp_path / "b" / fname).read_bytes()


def test_explain_reports_unknown_applicant(tmp_path, capsys):
    out = tmp_path / "sim"
    main(["simulate", "--n", "2000", "--out", str(out)])
    code = main(["explain", "--applicants", str(out / "observed.csv"), "--id", "999999"])
    assert code == 2
    assert "no applicant" in capsys.readouterr().err


@pytest.mark.parametrize("row_id", ["0", "-1", "9999"])
def test_explain_without_applicant_id_rejects_out_of_range_rows(tmp_path, capsys, row_id):
    out = tmp_path / "sim"
    main(["simulate", "--n", "2000", "--out", str(out)])
    frame = pd.read_csv(out / "observed.csv").drop(columns=["applicant_id"]).head(5)
    path = tmp_path / "plain.csv"
    frame.to_csv(path, index=False)
    capsys.readouterr()
    code = main(["explain", "--applicants", str(path), "--id", row_id])
    assert code == 2
    assert "outside the 5 rows" in capsys.readouterr().err


def test_compare_out_writes_decile_and_swap_set_tables(tmp_path, capsys):
    main(["compare", "--scenario", "mnar", "--seeds", "1", "--n", "5000", "--out", str(tmp_path)])
    capsys.readouterr()
    deciles = pd.read_csv(tmp_path / "deciles.csv")
    swaps = pd.read_csv(tmp_path / "swap_sets.csv")
    assert len(deciles) == 10 * 4
    assert set(swaps["set"]) == {
        "incumbent_approvals",
        "new_approvals",
        "kept",
        "swap_ins",
        "swap_outs",
    }
    assert set(swaps["strategy"]) == set(deciles["strategy"])


def test_explain_reports_missing_columns(tmp_path, capsys):
    path = tmp_path / "a.csv"
    pd.DataFrame({"applicant_id": [1], "bureau_score": [700]}).to_csv(path, index=False)
    assert main(["explain", "--applicants", str(path)]) == 2
    assert "missing columns" in capsys.readouterr().err


def test_committed_sample_matches_the_generator(tmp_path):
    from pathlib import Path

    from credit_scorecard.simulate import FEATURES, simulate, write_csv

    sample = Path(__file__).resolve().parent.parent / "examples" / "applicants_sample.csv"
    frame = simulate("mnar", 1).frame.loc[:, ["applicant_id", *FEATURES]].head(200)
    regenerated = tmp_path / "regen.csv"
    write_csv(frame, regenerated)
    assert sample.read_bytes() == regenerated.read_bytes()
    assert len(pd.read_csv(sample)) == 200
