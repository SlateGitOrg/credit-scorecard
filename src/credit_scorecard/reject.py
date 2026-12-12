"""Reject-inference strategies behind one interface: ``fit(observed) -> Scorecard``.

Only policy accepts carry labels in the modelling data. The test-cell outcomes are used by
``test_cell_ipw`` alone; the other three strategies treat every policy decline, test cell
included, as an unlabelled applicant.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from credit_scorecard.binning import fit_binning
from credit_scorecard.scorecard import SOLVER, SOLVER_TOL, Scorecard
from credit_scorecard.simulate import FEATURES, Observed

DEFAULT_INFLATION = 2.0
PARCEL_BANDS = 10


class RejectInference(Protocol):
    name: str

    def fit(self, observed: Observed) -> Scorecard: ...


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(FEATURES)].reset_index(drop=True)


class AcceptsOnly:
    """Fit on policy accepts and ignore every decline."""

    name = "accepts_only"

    def __init__(self, tol: float = SOLVER_TOL, solver: str = SOLVER):
        self.tol = tol
        self.solver = solver

    def fit(self, observed: Observed) -> Scorecard:
        acc = observed.accepts
        return Scorecard.fit(
            _features(acc), acc["bad"].to_numpy(dtype=float), tol=self.tol, solver=self.solver
        )


class Fuzzy:
    """Fuzzy augmentation: each decline enters twice, as good and as bad.

    Weights are the accepts model's ``1 - pd`` and ``pd``; the WoE table stays the accepts
    table. The added rows contribute ``pd * (1 - pd) - (1 - pd) * pd = 0`` to the gradient at
    the accepts optimum, so the coefficients do not move.
    """

    name = "fuzzy"

    def __init__(self, tol: float = SOLVER_TOL, solver: str = SOLVER):
        self.tol = tol
        self.solver = solver

    def fit(self, observed: Observed) -> Scorecard:
        acc, dec = observed.accepts, observed.declines
        base = AcceptsOnly(self.tol, self.solver).fit(observed)
        x_acc, x_dec = _features(acc), _features(dec)
        p = base.predict_pd(x_dec)
        frame = pd.concat([x_acc, x_dec, x_dec], ignore_index=True)
        y = np.concatenate(
            [acc["bad"].to_numpy(dtype=float), np.ones(len(dec)), np.zeros(len(dec))]
        )
        w = np.concatenate([np.ones(len(acc)), p, 1.0 - p])
        return Scorecard.fit(
            frame, y, weights=w, binning=base.binning, tol=self.tol, solver=self.solver
        )


class Parcel:
    """Parcelling: declines get a bad status drawn at their score band's inflated bad rate."""

    name = "parcel"

    def __init__(
        self,
        inflation: float = DEFAULT_INFLATION,
        seed: int = 0,
        bands: int = PARCEL_BANDS,
        tol: float = SOLVER_TOL,
        solver: str = SOLVER,
    ):
        if inflation <= 0:
            raise ValueError("inflation must be positive")
        self.inflation = inflation
        self.seed = seed
        self.bands = bands
        self.tol = tol
        self.solver = solver

    def fit(self, observed: Observed) -> Scorecard:
        acc, dec = observed.accepts, observed.declines
        base = AcceptsOnly(self.tol, self.solver).fit(observed)
        x_acc, x_dec = _features(acc), _features(dec)
        y_acc = acc["bad"].to_numpy(dtype=float)
        s_acc, s_dec = base.score(x_acc), base.score(x_dec)
        # A scorecard with few kept features has tied scores, so quantile edges can repeat;
        # repeated edges would leave empty bands, so keep each edge once.
        edges = np.unique(np.quantile(s_acc, np.arange(1, self.bands) / self.bands))
        band_acc = np.searchsorted(edges, s_acc, side="right")
        band_dec = np.searchsorted(edges, s_dec, side="right")
        rates = np.array(
            [
                y_acc[band_acc == b].mean() if (band_acc == b).any() else y_acc.mean()
                for b in range(len(edges) + 1)
            ]
        )
        p_dec = np.minimum(1.0, rates[band_dec] * self.inflation)
        rng = np.random.default_rng(self.seed)
        y_dec = (rng.random(len(dec)) < p_dec).astype(float)
        frame = pd.concat([x_acc, x_dec], ignore_index=True)
        return Scorecard.fit(
            frame, np.concatenate([y_acc, y_dec]), tol=self.tol, solver=self.solver
        )


def ipw_sample(observed: Observed) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Accepts (weight 1) plus test-cell declines (weight ``1 / cell_rate``).

    Returns ``(features, y, weights)``. Other declines are dropped. Raises ``ValueError`` when
    the test cell is missing.
    """
    cell = observed.test_cell
    if not 0.0 < observed.cell_rate <= 1.0:
        raise ValueError(
            f"test cell missing: cell rate is {observed.cell_rate}, it must be in (0, 1]"
        )
    if len(cell) == 0:
        raise ValueError("test cell missing: no applicant is flagged test_cell")
    acc = observed.accepts
    frame = pd.concat([_features(acc), _features(cell)], ignore_index=True)
    y = np.concatenate([acc["bad"].to_numpy(dtype=float), cell["bad"].to_numpy(dtype=float)])
    w = np.concatenate([np.ones(len(acc)), np.full(len(cell), 1.0 / observed.cell_rate)])
    return frame, y, w


class TestCellIPW:
    """Inverse-probability weighting of the random-accept test cell.

    The cell is a random sample of the declines, so weighting it by ``1 / cell_rate`` stands
    in for all declines whatever the policy used, recorded or not. Binning is refit on the
    weighted sample.
    """

    __test__ = False
    name = "test_cell_ipw"

    def __init__(self, tol: float = SOLVER_TOL, solver: str = SOLVER):
        self.tol = tol
        self.solver = solver

    def fit(self, observed: Observed) -> Scorecard:
        frame, y, w = ipw_sample(observed)
        binning = fit_binning(frame, y, w)
        return Scorecard.fit(frame, y, weights=w, binning=binning, tol=self.tol, solver=self.solver)


STRATEGIES: dict[str, type] = {
    "accepts_only": AcceptsOnly,
    "fuzzy": Fuzzy,
    "parcel": Parcel,
    "test_cell_ipw": TestCellIPW,
}


def make_strategy(name: str, **kwargs) -> RejectInference:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; expected one of {sorted(STRATEGIES)}")
    return STRATEGIES[name](**kwargs)
