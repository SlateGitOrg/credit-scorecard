"""Command line interface: simulate, fit, compare, scorecard, explain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from credit_scorecard.evaluate import run_detailed_comparison
from credit_scorecard.reject import STRATEGIES, make_strategy
from credit_scorecard.report import format_table, summarise, write_report
from credit_scorecard.scorecard import Scorecard
from credit_scorecard.simulate import (
    CELL_RATE,
    DEFAULT_N,
    FEATURES,
    SCENARIOS,
    read_observed,
    simulate,
    write_csv,
)

DEFAULT_STRATEGY = "test_cell_ipw"


def _fit_strategy(name: str, observed, seed: int) -> Scorecard:
    extra = {"seed": seed} if name == "parcel" else {}
    return make_strategy(name, **extra).fit(observed)


def _cmd_simulate(args: argparse.Namespace) -> int:
    pop = simulate(args.scenario, args.seed, args.n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(pop.observed().frame, out / "observed.csv")
    write_csv(pop.truth(), out / "truth.csv")
    obs = pop.observed().frame
    print(
        f"scenario={args.scenario} seed={args.seed} applicants={pop.n} "
        f"policy_accepts={int(pop.policy_accept.sum())} "
        f"test_cell={int(obs['test_cell'].sum())} bad_rate={pop.bad.mean():.4f}"
    )
    print(f"wrote {out / 'observed.csv'} and {out / 'truth.csv'}")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    observed = read_observed(args.data, cell_rate=args.cell_rate)
    model = _fit_strategy(args.strategy, observed, args.seed)
    model.save(args.out)
    print(f"strategy={args.strategy} kept={','.join(model.features)}")
    print(f"dropped={','.join(model.binning.dropped) or '-'}")
    print(f"wrote {args.out}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    seeds = list(range(1, args.seeds + 1))
    result = run_detailed_comparison(args.scenario, seeds, n=args.n)
    per_seed = result.per_seed
    summary = summarise(per_seed)
    print(f"scenario={args.scenario} seeds={args.seeds} applicants={args.n or DEFAULT_N}")
    print(format_table(summary))
    if args.out:
        for path in write_report(
            per_seed, args.out, args.scenario, seeds, result.deciles, result.swaps
        ):
            print(f"wrote {path}")
    return 0


def _load_or_fit(args: argparse.Namespace) -> Scorecard:
    if getattr(args, "model", None):
        return Scorecard.load(args.model)
    pop = simulate(args.scenario, args.seed)
    return _fit_strategy(args.strategy, pop.observed(), args.seed)


def _cmd_scorecard(args: argparse.Namespace) -> int:
    model = _load_or_fit(args)
    table = model.points_table()
    if args.rows:
        table = table.head(args.rows)
    print(
        f"base {model.base_score:g} points = {model.base_odds:g}:1 good:bad, "
        f"{model.pdo:g} points to double the odds"
    )
    print(table.to_string(index=False))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    model = _load_or_fit(args)
    frame = pd.read_csv(args.applicants)
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        print(f"error: applicant file is missing columns: {', '.join(missing)}", file=sys.stderr)
        return 2
    if "applicant_id" in frame.columns:
        match = frame[frame["applicant_id"] == args.id]
        if match.empty:
            print(f"error: no applicant with applicant_id {args.id}", file=sys.stderr)
            return 2
        row = match.iloc[[0]]
    else:
        if not 1 <= args.id <= len(frame):
            print(
                f"error: --id {args.id} is outside the {len(frame)} rows of the applicant file "
                "(1-based row number when there is no applicant_id column)",
                file=sys.stderr,
            )
            return 2
        row = frame.iloc[[args.id - 1]]
    applicant = row.iloc[0]
    score = float(model.score(row)[0])
    pd_hat = float(model.predict_pd(row)[0])
    print(
        f"applicant {args.id}: score {score:.1f} (table total {model.points_score(row)[0]:.0f}), "
        f"predicted bad rate {pd_hat * 100:.2f}%"
    )
    table = model.points()
    for name in model.features:
        fb = model.binning.features[name]
        idx = int(fb.bin_index(row[name])[0])
        print(f"  {name:<24} {fb.labels()[idx]:<22} {table[name][idx]:>4} points")
    codes = model.reason_codes(applicant)
    print("reason codes:")
    if not codes:
        print("  none (every feature is in its best bin)")
    for i, code in enumerate(codes, 1):
        print(f"  {i}. {code.feature} ({code.shortfall} points below the best bin)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-scorecard",
        description="Credit scorecard with reject inference scored against hidden outcomes.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_scenario(p: argparse.ArgumentParser) -> None:
        p.add_argument("--scenario", choices=SCENARIOS, default="mnar")
        p.add_argument("--seed", type=int, default=1)

    p = sub.add_parser("simulate", help="write observed.csv and truth.csv for one seed")
    add_scenario(p)
    p.add_argument("--n", type=int, default=DEFAULT_N, help="applicants (default %(default)s)")
    p.add_argument("--out", required=True, help="output directory")
    p.set_defaults(func=_cmd_simulate)

    p = sub.add_parser("fit", help="fit a reject-inference strategy on an observed.csv")
    p.add_argument("--data", required=True, help="observed.csv from `simulate`")
    p.add_argument("--strategy", choices=sorted(STRATEGIES), default=DEFAULT_STRATEGY)
    p.add_argument("--cell-rate", type=float, default=CELL_RATE)
    p.add_argument("--seed", type=int, default=1, help="seed for the parcel draw")
    p.add_argument("--out", required=True, help="model JSON to write")
    p.set_defaults(func=_cmd_fit)

    p = sub.add_parser("compare", help="compare all strategies over seeds 1..N")
    p.add_argument("--scenario", choices=SCENARIOS, default="mnar")
    p.add_argument("--seeds", type=int, default=5, help="number of seeds (default %(default)s)")
    p.add_argument("--n", type=int, default=None, help="applicants per seed")
    p.add_argument(
        "--out",
        default=None,
        help="directory for Markdown and CSV output (comparison, per_seed, deciles, swap_sets)",
    )
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("scorecard", help="print the points table")
    add_scenario(p)
    p.add_argument("--strategy", choices=sorted(STRATEGIES), default=DEFAULT_STRATEGY)
    p.add_argument("--model", default=None, help="saved model JSON (skips simulation)")
    p.add_argument("--rows", type=int, default=None, help="show only the first N rows")
    p.set_defaults(func=_cmd_scorecard)

    p = sub.add_parser("explain", help="score one applicant and list reason codes")
    add_scenario(p)
    p.add_argument("--strategy", choices=sorted(STRATEGIES), default=DEFAULT_STRATEGY)
    p.add_argument("--model", default=None, help="saved model JSON (skips simulation)")
    p.add_argument("--applicants", required=True, help="CSV with the feature columns")
    p.add_argument("--id", type=int, default=1, help="applicant_id (or 1-based row)")
    p.set_defaults(func=_cmd_explain)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
