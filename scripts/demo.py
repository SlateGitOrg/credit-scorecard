"""End-to-end demo on the mnar scenario: bias of the accepts-only model, then the comparison."""

from credit_scorecard.evaluate import evaluate, run_comparison
from credit_scorecard.reject import AcceptsOnly, TestCellIPW
from credit_scorecard.report import format_table, summarise
from credit_scorecard.simulate import simulate

SEEDS = [1, 2, 3, 4, 5]


def main() -> None:
    pop = simulate("mnar", 1)
    obs = pop.observed().frame
    print(
        f"seed 1: {pop.n} applicants, true bad rate {pop.bad.mean():.2%}, "
        f"policy approves {pop.policy_accept.mean():.0%}, test cell {int(obs['test_cell'].sum())}"
    )
    accepted = obs[obs["policy_accept"]]
    print(f"observed bad rate among policy accepts: {accepted['bad'].mean():.2%}")
    for strategy in (AcceptsOnly(), TestCellIPW()):
        cut = evaluate(strategy.fit(pop.observed()), pop).cutoffs.set_index("approval_rate")
        row = cut.loc[0.75]
        print(
            f"{strategy.name:<14} 75% cut-off: predicted {row['predicted_bad_rate']:.2%}, "
            f"true {row['true_bad_rate']:.2%}"
        )
    print()
    print(format_table(summarise(run_comparison("mnar", SEEDS))))


if __name__ == "__main__":
    main()
