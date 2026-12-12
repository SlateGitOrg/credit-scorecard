"""WoE logistic regression, PDO scaling, points table and reason codes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_scorecard.binning import BinningTable, fit_binning

BASE_SCORE = 600.0
BASE_ODDS = 50.0
PDO = 20.0
L2_ALPHA = 0.1
SOLVER_TOL = 1e-8
SOLVER = "lbfgs"
MAX_REASONS = 4


@dataclass(frozen=True)
class ReasonCode:
    feature: str
    points: int
    best_points: int
    shortfall: int


@dataclass
class Scorecard:
    """Logistic regression on WoE features, scaled so 600 points are 50:1 good:bad odds.

    The model predicts the bad probability. With WoE defined as ``ln(dist_good / dist_bad)``
    the fitted coefficients are negative. Scaling: ``score = offset + factor * ln(good/bad)``
    with ``factor = pdo / ln 2`` and ``offset = 600 - factor * ln 50``, so 20 more points
    double the odds. The integer points table splits intercept and offset evenly over the
    features; each rounded entry is off by at most 0.5, so the table total differs from
    :meth:`score` by at most ``0.5 * len(features)`` points.
    """

    binning: BinningTable
    coef: list[float]
    intercept: float
    base_score: float = BASE_SCORE
    base_odds: float = BASE_ODDS
    pdo: float = PDO

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        binning: BinningTable | None = None,
        alpha: float = L2_ALPHA,
        tol: float = SOLVER_TOL,
        solver: str = SOLVER,
    ) -> Scorecard:
        """Fit binning (unless a fixed table is given) and the logistic model.

        ``weights`` apply to both the binning counts and the logistic loss. The L2 penalty
        ``alpha`` is a fixed weak value (equivalent to ``C = 10``) and does not scale with the
        weights.
        """
        y = np.asarray(y, dtype=float)
        if binning is None:
            binning = fit_binning(frame, y, weights)
        if not binning.kept:
            raise ValueError("no feature passes the IV filter; cannot fit a scorecard")
        x = binning.transform(frame)
        model = LogisticRegression(alpha=alpha, solver=solver, max_iter=5000, tol=tol)
        model.fit(x, y, sample_weight=weights)
        return cls(
            binning=binning,
            coef=[float(v) for v in model.coef_[0]],
            intercept=float(model.intercept_[0]),
        )

    @property
    def features(self) -> list[str]:
        return self.binning.kept

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2.0)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)

    def _logit(self, frame: pd.DataFrame) -> np.ndarray:
        return self.binning.transform(frame) @ np.asarray(self.coef) + self.intercept

    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted probability of default."""
        return 1.0 / (1.0 + np.exp(-self._logit(frame)))

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Unrounded score: ``offset + factor * ln(good/bad odds)``."""
        return self.offset - self.factor * self._logit(frame)

    def points(self) -> dict[str, list[int]]:
        """Integer points per bin (last entry is the missing bin) for every kept feature."""
        n = len(self.features)
        base = (self.offset - self.factor * self.intercept) / n
        out: dict[str, list[int]] = {}
        for name, coef in zip(self.features, self.coef, strict=True):
            woe = np.asarray(self.binning.features[name].woe)
            out[name] = [int(v) for v in np.rint(base - self.factor * coef * woe)]
        return out

    def points_score(self, frame: pd.DataFrame) -> np.ndarray:
        """Sum of table points per row; within ``0.5 * len(features)`` of :meth:`score`."""
        table = self.points()
        total = np.zeros(len(frame))
        for name in self.features:
            idx = self.binning.features[name].bin_index(frame[name])
            total += np.asarray(table[name])[idx]
        return total

    def rounding_bound(self) -> float:
        return 0.5 * len(self.features)

    def points_table(self) -> pd.DataFrame:
        """One row per feature bin: feature, bin, good, bad, WoE, points."""
        table = self.points()
        rows = []
        for name in self.features:
            fb = self.binning.features[name]
            labels = fb.labels()
            last = len(labels) if fb.has_missing else len(labels) - 1
            for i in range(last):
                rows.append(
                    {
                        "feature": name,
                        "bin": labels[i],
                        "good": round(fb.good[i], 1),
                        "bad": round(fb.bad[i], 1),
                        "woe": round(fb.woe[i], 4),
                        "points": table[name][i],
                    }
                )
        return pd.DataFrame(rows)

    def reason_codes(self, applicant: pd.Series | dict[str, Any], n: int = MAX_REASONS):
        """Top ``n`` features by points shortfall against the feature's best bin.

        Only features with a positive shortfall are returned. Ties are broken by feature name.
        """
        row = pd.DataFrame([dict(applicant)])
        table = self.points()
        found = []
        for name in self.features:
            idx = int(self.binning.features[name].bin_index(row[name])[0])
            pts = table[name][idx]
            best = max(table[name][: self.binning.features[name].n_bins])
            if best - pts > 0:
                found.append(ReasonCode(name, pts, best, best - pts))
        found.sort(key=lambda r: (-r.shortfall, r.feature))
        return found[:n]

    def to_dict(self) -> dict:
        return {
            "binning": self.binning.to_dict(),
            "coef": self.coef,
            "intercept": self.intercept,
            "base_score": self.base_score,
            "base_odds": self.base_odds,
            "pdo": self.pdo,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Scorecard:
        return cls(
            binning=BinningTable.from_dict(data["binning"]),
            coef=list(data["coef"]),
            intercept=data["intercept"],
            base_score=data["base_score"],
            base_odds=data["base_odds"],
            pdo=data["pdo"],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Scorecard:
        return cls.from_dict(json.loads(Path(path).read_text()))
