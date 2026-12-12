# credit-scorecard

[![CI](https://github.com/SlateGitOrg/credit-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/credit-scorecard/actions/workflows/ci.yml)

![credit-scorecard](assets/hero.png)

A credit application scorecard (monotone weight-of-evidence binning, logistic regression, points scaled to 600 at 50:1 odds) plus four reject-inference strategies: accepts-only, fuzzy augmentation, parcelling and inverse-probability weighting of a random-accept test cell. A seeded simulator keeps the outcome of every declined applicant, so each strategy is scored on the number a credit committee actually decides with: the bad rate the model predicts for the applicants a new cut-off admits, against the true bad rate of those applicants. All data is synthetic.

## The problem

Consumer lenders rebuild their application scorecard from accepted applicants only, because nobody observes whether a declined applicant would have repaid. When the old policy also used information that is not in the modelling data (an underwriter override, a verified-income check), the accepts-only model is optimistic in exactly the score band a looser cut-off would admit, so the committee approves a cut-off on a bad rate that turns out much higher in production. The usual fix, fuzzy augmentation, re-weights the same biased model and adds no information. Here it returns the accepts-only coefficients unchanged (see Design decisions).

## How it works

```mermaid
flowchart LR
    A["Simulated through-the-door<br/>applicants, full outcomes"] --> B["Incumbent policy<br/>mar or mnar, 55% approved"]
    B --> C["Observed view<br/>outcomes of declines hidden,<br/>5% random-accept test cell"]
    C --> D["Monotone binning<br/>WoE and IV"]
    D --> E["Reject inference<br/>accepts_only, fuzzy,<br/>parcel, test_cell_ipw"]
    E --> F["Logistic fit and<br/>PDO scaling"]
    F --> G["Evaluation against the<br/>hidden outcomes of declines"]
    A -. "hidden truth" .-> G
```

- `credit_scorecard.simulate`: 30,000 applicants over 24 vintages, about 9% bad. The default logit is linear in the documented coefficients on eight features plus an unrecorded signal `u ~ N(0, 1)` with coefficient -0.9. The incumbent accepts when `old_score + 0.8 * u > cut` in `mnar` (`old_score` alone in `mar`), with the cut set for 55% approval. A random 5% of the declines is admitted as the test cell.
- `credit_scorecard.binning`: 20 weighted quantile bins, pool-adjacent-violators on the bad rate in the direction of the weighted Spearman sign (weighted mid-ranks of the feature against the outcome), merging of bins under 5% of the weight, a separate bin for missing values, WoE with 0.5 Laplace smoothing, IV per feature, features whose IV less its small-sample noise level `(k - 1)(1/G + 1/B)` is under 0.02 dropped.
- `credit_scorecard.scorecard`: L2 logistic regression on WoE, PDO scaling (600 points at 50:1, 20 points to double the odds), an integer points table, `score()` and `reason_codes()`.
- `credit_scorecard.reject`: the four strategies behind `fit(observed) -> Scorecard`.
- `credit_scorecard.evaluate`: AUC, Gini, KS, a decile table, the cut-off table at 55, 65 and 75% approval, and swap sets against the incumbent, all on the hidden outcomes.
- `credit_scorecard.report`: the comparison as an aligned table, Markdown and CSV. With `--out`, `compare` also writes `per_seed.csv` (KS per seed and strategy), `deciles.csv` and `swap_sets.csv`.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"   # pytest and ruff

credit-scorecard compare --scenario mnar --seeds 5        # all strategies, seeds 1..5
credit-scorecard compare --scenario mnar --seeds 5 --out out/   # also writes Markdown and CSV (incl. deciles, swap sets)
credit-scorecard scorecard --scenario mnar --seed 1 --rows 14   # points table
credit-scorecard explain --applicants examples/applicants_sample.csv --id 2

# step by step, with files
credit-scorecard simulate --scenario mnar --seed 1 --out out/sim
credit-scorecard fit --data out/sim/observed.csv --strategy test_cell_ipw --out out/model.json
credit-scorecard scorecard --model out/model.json --rows 10
credit-scorecard explain --model out/model.json --applicants examples/applicants_sample.csv --id 7

python scripts/demo.py
pytest -q
```

`observed.csv` holds what the lender sees (outcomes blank for declines outside the test cell); `truth.csv` holds the hidden outcome, the unrecorded signal `u` and the true default probability.

## Example output

`credit-scorecard compare --scenario mnar --seeds 5` (means over seeds 1 to 5; `pred@N` is the bad rate the model predicts for the applicants it approves at N% approval, `true@N` is the bad rate of those same applicants):

```text
scenario=mnar seeds=5 applicants=30000
strategy       pred@55  true@55  pred@65  true@65  pred@75  true@75  err@75 (pp)  |err|@75 (pp)   Gini
-------------  -------  -------  -------  -------  -------  -------  -----------  -------------  -----
accepts_only     1.29%    3.03%    1.49%    3.89%    1.70%    4.97%        -3.26           3.26  0.537
fuzzy            1.29%    3.03%    1.49%    3.89%    1.70%    4.97%        -3.26           3.26  0.537
parcel           1.78%    2.79%    2.12%    3.43%    2.51%    4.33%        -1.82           1.82  0.586
test_cell_ipw    2.11%    2.80%    2.75%    3.40%    3.65%    4.22%        -0.58           0.62  0.589
```

The accepts-only model tells the committee that a 75% approval cut-off runs at 1.70% bad; the applicants it admits actually run at 4.97%. The test cell, weighted by 1 / 0.05, predicts 3.65% against a true 4.22%.

`credit-scorecard scorecard --scenario mnar --seed 1 --rows 14` (strategy `test_cell_ipw`; `good` and `bad` are weighted counts):

```text
base 600 points = 50:1 good:bad, 20 points to double the odds
              feature              bin   good    bad     woe  points
         bureau_score            < 574 1745.0 1209.0 -1.6880      40
         bureau_score       [574, 611) 2396.0  634.0 -0.7259      62
         bureau_score       [611, 637) 2470.0  503.0 -0.4643      68
         bureau_score       [637, 648) 1286.0  240.0 -0.3779      70
         bureau_score       [648, 659) 1382.0  122.0  0.3687      86
         bureau_score       [659, 678) 2667.0  201.0  0.5282      90
         bureau_score       [678, 718) 5703.0  244.0  1.0948     103
         bureau_score       [718, 759) 4502.0  181.0  1.1563     104
         bureau_score       [759, 779) 1457.0   56.0  1.1954     105
         bureau_score           >= 779 2989.0   13.0  3.3453     153
revolving_utilisation         < 0.0967 2953.0   46.0  2.0959     119
revolving_utilisation [0.0967, 0.2991) 5651.0  326.0  0.7959      94
revolving_utilisation [0.2991, 0.4104) 4224.0  293.0  0.6114      90
revolving_utilisation [0.4104, 0.5983) 6675.0  814.0  0.0483      79
```

`credit-scorecard explain --applicants examples/applicants_sample.csv --id 2`:

```text
applicant 2: score 581.4 (table total 581), predicted bad rate 3.67%
  bureau_score             [678, 718)              103 points
  revolving_utilisation    [0.4104, 0.5983)         79 points
  debt_to_income           [0.1677, 0.2328)         87 points
  delinquencies_24m        < 1                      79 points
  enquiries_6m             [2, 3)                   77 points
  employment_type          salaried                 81 points
  income_band              [2, 4)                   75 points
reason codes:
  1. bureau_score (50 points below the best bin)
  2. revolving_utilisation (40 points below the best bin)
  3. income_band (23 points below the best bin)
  4. debt_to_income (12 points below the best bin)
```

## Design decisions

- **Fuzzy augmentation is a fixed point, not a fix.** With the WoE table kept from the accepts fit, each decline enters once as bad (weight `p`) and once as good (weight `1 - p`) where `p` is the accepts model's own prediction. Those rows add `p(1 - p) - (1 - p)p = 0` to the gradient at the accepts optimum, so the strictly convex fit stays where it was. A test confirms the coefficients agree to 1e-6 in both scenarios. The cost of this honesty is that the strategy is a no-op in the table above; the benefit is that the failure of the usual fix is demonstrated instead of assumed.
- **Only a randomised cell recovers the truth under selection on an unrecorded signal.** Feature-based strategies can only re-use the recorded features, and the incumbent also used `u`. The test cell is a random sample of the declines, so weighting it by `1 / cell_rate` stands in for all declines whatever the policy used. The price is real: the cell consists of applicants lent to against the policy (5% of the declines here), and its estimate is noisier. The test suite requires a smaller absolute error than accepts-only on each of seeds 1 to 5 and a mean absolute error under 1 percentage point.
- **Parcelling is a heuristic.** Declines get a bad status drawn at their score band's accepts bad rate times 2.0 (a band with no accepts, which tied scores can cause, falls back to the overall accepts bad rate). The factor is a judgement, the draw is seeded, and the band rates come from the accepts, so it moves towards the truth only as far as the inflation factor happens to.
- **Accepts-only is optimistic even without the hidden signal.** The `mar` scenario, where the policy uses recorded features only, still under-predicts at 75% approval, and selection on `u` makes it measurably worse; a test compares the two scenarios on seeds 1 to 3. The tests check the sign and the size of the gap, not why the `mar` error exists. A model that cannot see `u` also cannot beat an incumbent that does: in `mnar` the swap-outs have a lower true bad rate than the swap-ins. `compare --out` writes `swap_sets.csv`; for `test_cell_ipw` over seeds 1 to 5 the swap-outs average 3.18% bad against 8.19% for the swap-ins, and the swap-outs are lower for every strategy on every one of those seeds. The suite asserts it for `test_cell_ipw` on seed 2.
- **WoE with smoothing, strict monotonicity by pooling.** Bins are merged until the bad rate is strictly monotone and every bin holds at least 5% of the weighted rows. This costs resolution in the tails (a single `< 574` bureau bin) and buys a table a credit committee can read. The 0.5 smoothing keeps WoE finite for empty cells and shows up in the hand-computed binning test.
- **Solver accuracy.** The default fit uses scikit-learn's lbfgs. Its stopping rule limits coefficient accuracy to a few 1e-6, so the exact fixed-point test runs the same fit with `newton-cholesky` and a 1e-10 tolerance.
- **The IV filter subtracts the noise level.** The accepts hold only about 300 bad accounts, so the raw IV of the pure-noise feature `months_at_address` reaches 0.02 to 0.03 in some seeds (3, 8, 13, 15, 17 of the first 20). The filter uses `IV - (k - 1)(1/G + 1/B)`, the expected IV of a feature unrelated to the outcome; the raw IV is still what is stored and reported. The suite asserts the feature is dropped on every one of seeds 1 to 10. That is an empirical result, not a guarantee: of seeds 1 to 30 it survives the filter only in seed 24. The price is a stricter filter for weak real features (`debt_to_income`, `employment_type`) on small samples, which are now dropped in some seeds where the raw IV kept them. Weighted fits (`test_cell_ipw`) use the weighted counts for G and B, so their correction is small.

## Testing

103 tests pass in about 40 seconds (`103 passed`), with warnings treated as errors.

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
ruff check . && ruff format --check .
```

CI installs the exact versions in `uv.lock` (`uv sync --locked --extra dev`), because the seed 1 to 5 thresholds and the byte comparison of `examples/applicants_sample.csv` depend on numpy and scikit-learn numerics. With a plain `pip install` the same tests run against whatever versions pip resolves.

Coverage by theme: hand-computed binning, WoE and IV fixtures (1e-9), strict monotonicity on seeds 1 to 3, PDO scaling and the points-table rounding bound, reason codes, the fuzzy fixed point, MNAR bias and test-cell recovery on seeds 1 to 5, IPW weights and the missing-test-cell error, swap-set identities, the decile and swap-set CSV files, hand-computed cut-off, decile and KS tables, and byte-identical CSV output for a fixed seed.

## Project layout

```text
src/credit_scorecard/
  simulate.py    seeded TTD population, incumbent policy, test cell, observed view
  binning.py     monotone binning, WoE, IV
  scorecard.py   logistic fit, PDO scaling, points table, reason codes
  reject.py      accepts_only, fuzzy, parcel, test_cell_ipw
  evaluate.py    AUC, Gini, KS, deciles, cut-off and swap-set tables
  report.py      table, Markdown and CSV output (comparison, per-seed, deciles, swap sets)
  cli.py         simulate, fit, compare, scorecard, explain
scripts/         demo.py, make_sample.py
examples/        applicants_sample.csv (200 applicants)
tests/
```

## License

MIT
