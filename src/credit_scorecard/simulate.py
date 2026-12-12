"""Seeded through-the-door (TTD) population with an incumbent policy and hidden outcomes.

The generator keeps the outcome of every applicant. The *observed* view, which is all a
modeller would have in production, hides the outcome of every policy decline except the
applicants admitted through the random-accept test cell.

Default logit (all coefficients documented here, intercept calibrated to the target rate)::

    logit(p_bad) = b0 - 0.012 * (bureau_score - 680)
                      + 1.6   * (revolving_utilisation - 0.45)
                      + 2.0   * (debt_to_income - 0.30)
                      + 0.35  * delinquencies_24m
                      + 0.12  * enquiries_6m
                      + {salaried: 0, self_employed: 0.30, contract: 0.45}
                      - 0.12  * (income_band - 3)
                      - 0.9   * u                      u ~ N(0, 1), never recorded
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SCENARIOS = ("mar", "mnar")
NUMERIC_FEATURES = (
    "bureau_score",
    "revolving_utilisation",
    "debt_to_income",
    "delinquencies_24m",
    "enquiries_6m",
    "income_band",
    "months_at_address",
)
CATEGORICAL_FEATURES = ("employment_type",)
FEATURES = (
    "bureau_score",
    "revolving_utilisation",
    "debt_to_income",
    "delinquencies_24m",
    "enquiries_6m",
    "employment_type",
    "income_band",
    "months_at_address",
)
EMPLOYMENT_TYPES = ("salaried", "self_employed", "contract")
EMPLOYMENT_EFFECT = {"salaried": 0.0, "self_employed": 0.30, "contract": 0.45}

DEFAULT_N = 30_000
VINTAGES = 24
TARGET_BAD_RATE = 0.09
TARGET_APPROVAL_RATE = 0.55
CELL_RATE = 0.05
U_COEFFICIENT = -0.9
POLICY_U_WEIGHT = 0.8

OBSERVED_COLUMNS = (
    "applicant_id",
    "vintage",
    *FEATURES,
    "policy_accept",
    "test_cell",
    "bad",
)


@dataclass(frozen=True)
class Observed:
    """What the lender can see: outcomes only for policy accepts and the test cell."""

    frame: pd.DataFrame
    cell_rate: float
    scenario: str = "mnar"

    @property
    def accepts(self) -> pd.DataFrame:
        return self.frame[self.frame["policy_accept"].astype(bool)]

    @property
    def declines(self) -> pd.DataFrame:
        return self.frame[~self.frame["policy_accept"].astype(bool)]

    @property
    def test_cell(self) -> pd.DataFrame:
        return self.frame[self.frame["test_cell"].astype(bool)]


@dataclass(frozen=True)
class Population:
    """The full through-the-door population, including hidden outcomes."""

    frame: pd.DataFrame
    scenario: str
    seed: int
    cell_rate: float

    @property
    def n(self) -> int:
        return len(self.frame)

    @property
    def bad(self) -> np.ndarray:
        return self.frame["bad"].to_numpy(dtype=float)

    @property
    def policy_accept(self) -> np.ndarray:
        return self.frame["policy_accept"].to_numpy(dtype=bool)

    def observed(self) -> Observed:
        visible = self.frame["policy_accept"].to_numpy(dtype=bool) | self.frame[
            "test_cell"
        ].to_numpy(dtype=bool)
        frame = self.frame.loc[:, list(OBSERVED_COLUMNS)].copy()
        frame["bad"] = np.where(visible, frame["bad"], np.nan)
        return Observed(frame=frame, cell_rate=self.cell_rate, scenario=self.scenario)

    def truth(self) -> pd.DataFrame:
        return self.frame.loc[:, ["applicant_id", "u", "p_bad", "bad"]].copy()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_intercept(linear: np.ndarray, target: float) -> float:
    lo, hi = -10.0, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _sigmoid(linear + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def generate_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw applicant features from a latent credit-quality factor ``z``."""
    z = rng.normal(size=n)
    bureau = np.clip(np.rint(680 + 70 * z + rng.normal(0, 35, n)), 300, 850)
    util = np.clip(0.45 - 0.12 * z + rng.normal(0, 0.25, n), 0.0, 1.2)
    dti = np.clip(0.30 - 0.03 * z + rng.normal(0, 0.10, n), 0.02, 0.90)
    delinq = rng.poisson(np.exp(-0.9 - 0.45 * z))
    enquiries = rng.poisson(np.exp(0.15 - 0.20 * z))
    employment = rng.choice(EMPLOYMENT_TYPES, size=n, p=[0.70, 0.18, 0.12])
    income_raw = 3.5 + 0.35 * z + rng.normal(0, 1.1, n) - 0.3 * (employment != "salaried")
    income_band = np.clip(np.rint(income_raw), 1, 6)
    months = np.rint(rng.lognormal(mean=3.6, sigma=0.9, size=n)).clip(1, 480)
    months = np.where(rng.random(n) < 0.05, np.nan, months)
    return pd.DataFrame(
        {
            "bureau_score": bureau,
            "revolving_utilisation": np.round(util, 4),
            "debt_to_income": np.round(dti, 4),
            "delinquencies_24m": delinq.astype(float),
            "enquiries_6m": enquiries.astype(float),
            "employment_type": employment,
            "income_band": income_band,
            "months_at_address": months,
        }
    )


def _linear_risk(features: pd.DataFrame) -> np.ndarray:
    employment = features["employment_type"].map(EMPLOYMENT_EFFECT).to_numpy(dtype=float)
    return (
        -0.012 * (features["bureau_score"].to_numpy() - 680.0)
        + 1.6 * (features["revolving_utilisation"].to_numpy() - 0.45)
        + 2.0 * (features["debt_to_income"].to_numpy() - 0.30)
        + 0.35 * features["delinquencies_24m"].to_numpy()
        + 0.12 * features["enquiries_6m"].to_numpy()
        + employment
        - 0.12 * (features["income_band"].to_numpy() - 3.0)
    )


def _old_score(features: pd.DataFrame) -> np.ndarray:
    """The incumbent's score: recorded features only, scaled to unit variance."""
    raw = (
        0.8 * _zscore(features["bureau_score"].to_numpy())
        - 0.5 * _zscore(features["revolving_utilisation"].to_numpy())
        - 0.3 * _zscore(features["debt_to_income"].to_numpy())
        - 0.3 * _zscore(features["delinquencies_24m"].to_numpy())
    )
    return raw / raw.std()


def simulate(
    scenario: str = "mnar",
    seed: int = 1,
    n: int = DEFAULT_N,
    cell_rate: float = CELL_RATE,
) -> Population:
    """Generate a TTD population, apply the incumbent policy and draw the test cell."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    if not 0.0 < cell_rate < 1.0:
        raise ValueError("cell_rate must be in (0, 1)")
    rng = np.random.default_rng(seed)
    features = generate_features(n, rng)
    u = rng.normal(size=n)
    linear = _linear_risk(features) + U_COEFFICIENT * u
    p_bad = _sigmoid(linear + _calibrate_intercept(linear, TARGET_BAD_RATE))
    bad = (rng.random(n) < p_bad).astype(float)

    policy_score = _old_score(features)
    if scenario == "mnar":
        policy_score = policy_score + POLICY_U_WEIGHT * u
    cut = np.quantile(policy_score, 1.0 - TARGET_APPROVAL_RATE)
    accept = policy_score > cut

    decline_idx = np.flatnonzero(~accept)
    cell_size = int(round(cell_rate * len(decline_idx)))
    cell_idx = rng.choice(decline_idx, size=cell_size, replace=False)
    test_cell = np.zeros(n, dtype=bool)
    test_cell[cell_idx] = True

    frame = features.copy()
    frame.insert(0, "vintage", rng.integers(1, VINTAGES + 1, size=n))
    frame.insert(0, "applicant_id", np.arange(1, n + 1))
    frame["policy_accept"] = accept
    frame["test_cell"] = test_cell
    frame["bad"] = bad
    frame["u"] = u
    frame["p_bad"] = p_bad
    return Population(frame=frame, scenario=scenario, seed=seed, cell_rate=cell_rate)


def write_csv(frame: pd.DataFrame, path) -> None:
    """Write a frame as CSV with fixed float formatting and unix newlines."""
    out = frame.copy()
    for col in ("policy_accept", "test_cell"):
        if col in out.columns:
            out[col] = out[col].astype(int)
    out.to_csv(path, index=False, float_format="%.6g", lineterminator="\n")


def read_observed(path, cell_rate: float = CELL_RATE, scenario: str = "mnar") -> Observed:
    """Load an observed CSV written by :func:`write_csv`."""
    frame = pd.read_csv(path)
    missing = [c for c in OBSERVED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"observed file is missing columns: {', '.join(missing)}")
    frame["policy_accept"] = frame["policy_accept"].astype(bool)
    frame["test_cell"] = frame["test_cell"].astype(bool)
    return Observed(
        frame=frame.loc[:, list(OBSERVED_COLUMNS)], cell_rate=cell_rate, scenario=scenario
    )
