"""Evaluation on the hidden through-the-door outcomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_scorecard.reject import STRATEGIES, make_strategy
from credit_scorecard.scorecard import Scorecard
from credit_scorecard.simulate import FEATURES, Population, simulate

CUTOFF_RATES = (0.55, 0.65, 0.75)


def _risk_order(pd_hat: np.ndarray) -> np.ndarray:
    """Applicant positions from lowest to highest predicted PD, ties by position."""
    return np.argsort(pd_hat, kind="stable")


def ks_statistic(pd_hat: np.ndarray, bad: np.ndarray) -> float:
    """Maximum gap between the cumulative bad and good distributions along the risk order.

    The gap is read only between distinct predicted values, so tied scores cannot create one.
    """
    order = np.argsort(-pd_hat, kind="stable")
    b = bad[order]
    cum_bad = np.cumsum(b) / b.sum()
    cum_good = np.cumsum(1.0 - b) / (1.0 - b).sum()
    sorted_pd = pd_hat[order]
    group_end = np.append(sorted_pd[1:] != sorted_pd[:-1], True)
    return float(np.max(np.abs(cum_bad - cum_good)[group_end]))


def decile_table(pd_hat: np.ndarray, bad: np.ndarray) -> pd.DataFrame:
    """Predicted and actual bad rate per score decile (decile 1 = riskiest)."""
    order = np.argsort(-pd_hat, kind="stable")
    n = len(order)
    rows = []
    for d in range(10):
        part = order[d * n // 10 : (d + 1) * n // 10]
        rows.append(
            {
                "decile": d + 1,
                "n": len(part),
                "predicted_bad_rate": float(pd_hat[part].mean()),
                "actual_bad_rate": float(bad[part].mean()),
            }
        )
    return pd.DataFrame(rows)


def cutoff_table(
    pd_hat: np.ndarray, bad: np.ndarray, rates: tuple[float, ...] = CUTOFF_RATES
) -> pd.DataFrame:
    """For each TTD approval rate: the model's predicted bad rate of the approved vs the truth."""
    order = _risk_order(pd_hat)
    rows = []
    for rate in rates:
        k = int(round(rate * len(order)))
        approved = order[:k]
        predicted = float(pd_hat[approved].mean())
        actual = float(bad[approved].mean())
        rows.append(
            {
                "approval_rate": rate,
                "approved": k,
                "predicted_bad_rate": predicted,
                "true_bad_rate": actual,
                "error_pp": (predicted - actual) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def swap_set_table(
    pd_hat: np.ndarray, bad: np.ndarray, incumbent_accept: np.ndarray
) -> pd.DataFrame:
    """Swap sets versus the incumbent at the incumbent's approval volume.

    ``new approvals = incumbent approvals - swap-outs + swap-ins`` holds exactly. True bad
    rates come from the hidden outcomes.
    """
    k = int(incumbent_accept.sum())
    new = np.zeros(len(pd_hat), dtype=bool)
    new[_risk_order(pd_hat)[:k]] = True
    sets = {
        "incumbent_approvals": incumbent_accept,
        "new_approvals": new,
        "kept": incumbent_accept & new,
        "swap_ins": new & ~incumbent_accept,
        "swap_outs": incumbent_accept & ~new,
    }
    rows = [
        {
            "set": name,
            "n": int(mask.sum()),
            "true_bad_rate": float(bad[mask].mean()) if mask.any() else float("nan"),
        }
        for name, mask in sets.items()
    ]
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Evaluation:
    auc: float
    gini: float
    ks: float
    deciles: pd.DataFrame
    cutoffs: pd.DataFrame
    swaps: pd.DataFrame


def evaluate(model: Scorecard, population: Population) -> Evaluation:
    """Score a model on the full TTD population against hidden outcomes."""
    frame = population.frame.loc[:, list(FEATURES)]
    pd_hat = model.predict_pd(frame)
    bad = population.bad
    auc = float(roc_auc_score(bad, pd_hat))
    return Evaluation(
        auc=auc,
        gini=2.0 * auc - 1.0,
        ks=ks_statistic(pd_hat, bad),
        deciles=decile_table(pd_hat, bad),
        cutoffs=cutoff_table(pd_hat, bad),
        swaps=swap_set_table(pd_hat, bad, population.policy_accept),
    )


@dataclass(frozen=True)
class Comparison:
    """Everything one comparison run measures, one row per (seed, strategy, ...)."""

    per_seed: pd.DataFrame
    deciles: pd.DataFrame
    swaps: pd.DataFrame


def run_detailed_comparison(
    scenario: str,
    seeds: list[int],
    n: int | None = None,
    strategies: list[str] | None = None,
) -> Comparison:
    """Cut-off rows plus the decile and swap-set tables of every (seed, strategy) fit."""
    names = list(STRATEGIES) if strategies is None else strategies
    rows, decile_rows, swap_rows = [], [], []
    for seed in seeds:
        kwargs = {} if n is None else {"n": n}
        population = simulate(scenario, seed, **kwargs)
        observed = population.observed()
        for name in names:
            extra = {"seed": seed} if name == "parcel" else {}
            model = make_strategy(name, **extra).fit(observed)
            ev = evaluate(model, population)
            for rec in ev.cutoffs.to_dict("records"):
                rows.append(
                    {
                        "seed": seed,
                        "strategy": name,
                        **rec,
                        "gini": ev.gini,
                        "auc": ev.auc,
                        "ks": ev.ks,
                    }
                )
            decile_rows.append(ev.deciles.assign(seed=seed, strategy=name))
            swap_rows.append(ev.swaps.assign(seed=seed, strategy=name))

    def stack(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame()
        frame = pd.concat(parts, ignore_index=True)
        lead = ["seed", "strategy"]
        return frame[lead + [c for c in frame.columns if c not in lead]]

    return Comparison(pd.DataFrame(rows), stack(decile_rows), stack(swap_rows))


def run_comparison(
    scenario: str,
    seeds: list[int],
    n: int | None = None,
    strategies: list[str] | None = None,
) -> pd.DataFrame:
    """One row per (seed, strategy, cut-off) with predicted and true bad rates and Gini."""
    return run_detailed_comparison(scenario, seeds, n, strategies).per_seed
