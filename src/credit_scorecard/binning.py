"""Monotone optimal binning, weight of evidence (WoE) and information value (IV).

Numeric features start from 20 weighted quantile bins. Adjacent bins are merged with
pool-adjacent-violators on the bad rate, in the direction given by the sign of the (weighted)
Spearman correlation, and small bins (under ``min_share`` of the total weight) are merged into
the neighbour with the closest bad rate, until the bad rate is strictly monotone and every bin
is large enough. Missing values get their own bin. Categorical features get one bin per
category, ordered by bad rate, with small bins merged the same way.

WoE uses Laplace smoothing: for ``k`` bins (including a missing bin when present)

    dist_good_i = (good_i + 0.5) / (G + 0.5 k)      dist_bad_i = (bad_i + 0.5) / (B + 0.5 k)
    WoE_i = ln(dist_good_i / dist_bad_i)            IV = sum_i (dist_good_i - dist_bad_i) WoE_i

A positive WoE means the bin is better than average (a lower bad rate).

IV is biased upwards on small samples: a feature with no relationship to the outcome still
has an expected IV of about ``(k - 1) (1 / G + 1 / B)``. With only a few hundred bad accounts
that is 0.01 to 0.02, enough for pure noise to clear the 0.02 filter in some draws. The filter
therefore compares ``max(0, IV - (k - 1) (1 / G + 1 / B))`` with the threshold; the raw IV is
what is stored and reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

N_INITIAL_BINS = 20
MIN_BIN_SHARE = 0.05
MIN_IV = 0.02
SMOOTHING = 0.5


def woe_iv(good: np.ndarray, bad: np.ndarray) -> tuple[np.ndarray, float]:
    """Smoothed WoE per bin and the feature's IV, from (weighted) good and bad counts."""
    good = np.asarray(good, dtype=float)
    bad = np.asarray(bad, dtype=float)
    k = len(good)
    dist_good = (good + SMOOTHING) / (good.sum() + SMOOTHING * k)
    dist_bad = (bad + SMOOTHING) / (bad.sum() + SMOOTHING * k)
    woe = np.log(dist_good / dist_bad)
    return woe, float(np.sum((dist_good - dist_bad) * woe))


@dataclass
class FeatureBins:
    """Bins, counts and WoE for one feature. The last WoE entry is the missing bin."""

    name: str
    kind: str
    cuts: list[float] = field(default_factory=list)
    groups: list[list[str]] = field(default_factory=list)
    good: list[float] = field(default_factory=list)
    bad: list[float] = field(default_factory=list)
    woe: list[float] = field(default_factory=list)
    has_missing: bool = False
    iv: float = 0.0
    iv_bias: float = 0.0

    @property
    def adjusted_iv(self) -> float:
        """IV less its expected value for a feature unrelated to the outcome (never below 0)."""
        return max(0.0, self.iv - self.iv_bias)

    @property
    def n_bins(self) -> int:
        """Number of value bins, excluding the missing bin."""
        return len(self.cuts) + 1 if self.kind == "numeric" else len(self.groups)

    @property
    def missing_index(self) -> int:
        return self.n_bins

    def bin_index(self, values: pd.Series) -> np.ndarray:
        """Bin number per row; unseen categories and NaN map to the missing bin."""
        if self.kind == "numeric":
            x = values.to_numpy(dtype=float)
            idx = np.searchsorted(np.asarray(self.cuts, dtype=float), x, side="right")
            return np.where(np.isnan(x), self.missing_index, idx)
        lookup = {cat: i for i, cats in enumerate(self.groups) for cat in cats}
        return np.array([lookup.get(v, self.missing_index) for v in values], dtype=int)

    def woe_values(self, values: pd.Series) -> np.ndarray:
        return np.asarray(self.woe, dtype=float)[self.bin_index(values)]

    def labels(self) -> list[str]:
        """Human-readable label per bin, ending with ``Missing`` for the missing bin."""
        if self.kind == "numeric":
            c = self.cuts
            if not c:
                out = ["all values"]
            else:
                out = [f"< {c[0]:g}"]
                out += [f"[{c[i]:g}, {c[i + 1]:g})" for i in range(len(c) - 1)]
                out.append(f">= {c[-1]:g}")
        else:
            out = [" | ".join(g) for g in self.groups]
        return [*out, "Missing"]

    def bad_rates(self) -> np.ndarray:
        good = np.asarray(self.good[: self.n_bins])
        bad = np.asarray(self.bad[: self.n_bins])
        return bad / (good + bad)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "cuts": self.cuts,
            "groups": self.groups,
            "good": self.good,
            "bad": self.bad,
            "woe": self.woe,
            "has_missing": self.has_missing,
            "iv": self.iv,
            "iv_bias": self.iv_bias,
        }

    @classmethod
    def from_dict(cls, data: dict) -> FeatureBins:
        return cls(**data)


@dataclass
class BinningTable:
    """Binning for every candidate feature, with the IV filter applied."""

    features: dict[str, FeatureBins]
    iv: dict[str, float]
    min_iv: float = MIN_IV

    @property
    def kept(self) -> list[str]:
        return [n for n in self.features if self.features[n].adjusted_iv >= self.min_iv]

    @property
    def dropped(self) -> list[str]:
        return [n for n in self.features if self.features[n].adjusted_iv < self.min_iv]

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """WoE matrix for the kept features, one column per feature in ``kept`` order."""
        return np.column_stack([self.features[n].woe_values(frame[n]) for n in self.kept])

    def to_dict(self) -> dict:
        return {
            "min_iv": self.min_iv,
            "iv": self.iv,
            "features": [f.to_dict() for f in self.features.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> BinningTable:
        feats = {f["name"]: FeatureBins.from_dict(f) for f in data["features"]}
        return cls(features=feats, iv=dict(data["iv"]), min_iv=data["min_iv"])


def weighted_quantile_cuts(x: np.ndarray, w: np.ndarray, n_bins: int) -> np.ndarray:
    """Distinct cut points at the weighted ``i / n_bins`` quantiles (values present in ``x``).

    A cut ``c`` opens a new bin at ``x >= c``. Cuts at or below the minimum are dropped, so
    no bin is empty.
    """
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cum = np.cumsum(ws) / ws.sum()
    qs = np.arange(1, n_bins) / n_bins
    idx = np.searchsorted(cum, qs - 1e-12, side="left")
    cuts = np.unique(xs[np.minimum(idx, len(xs) - 1)])
    return cuts[cuts > xs[0]]


def _weighted_midranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mid-rank of each value: the weight strictly below it plus half its tie weight."""
    values, inverse = np.unique(x, return_inverse=True)
    tie_weight = np.bincount(inverse, weights=w, minlength=len(values))
    below = np.cumsum(tie_weight) - tie_weight
    return (below + tie_weight / 2.0)[inverse]


def weighted_spearman_sign(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> int:
    """Sign (+1 or -1) of the weighted rank correlation between ``x`` and ``y``.

    ``x`` is replaced by its weighted mid-rank (the share of the total weight below it), so a
    row with weight 20 moves the ranks of the others twenty times as far as a row with weight 1.
    """
    rx = _weighted_midranks(x, w)
    mx = np.average(rx, weights=w)
    my = np.average(y, weights=w)
    cov = np.sum(w * (rx - mx) * (y - my))
    return 1 if cov >= 0 else -1


def _rate(block: list[float]) -> float:
    return block[1] / (block[0] + block[1])


def _merge(a: list[float], b: list[float]) -> list[float]:
    return [a[0] + b[0], a[1] + b[1], a[2], b[3]]


def pool_bins(
    good: np.ndarray,
    bad: np.ndarray,
    min_weight: float,
    direction: int | None,
) -> list[tuple[int, int]]:
    """Merge adjacent initial bins; returns inclusive ``(first, last)`` index ranges.

    ``direction`` is +1 for a bad rate that must strictly increase, -1 for strictly decrease,
    ``None`` for no monotonicity constraint (only the minimum size applies).
    """
    blocks = [[float(g), float(b), i, i] for i, (g, b) in enumerate(zip(good, bad, strict=True))]
    while True:
        if direction is not None:
            stack: list[list[float]] = []
            for block in blocks:
                stack.append(block)
                while len(stack) > 1 and (
                    (stack[-2][1] / (stack[-2][0] + stack[-2][1]) - _rate(stack[-1])) * direction
                    >= 0
                ):
                    top = stack.pop()
                    stack[-1] = _merge(stack[-1], top)
            blocks = stack
        small = [i for i, b in enumerate(blocks) if b[0] + b[1] < min_weight]
        if not small or len(blocks) == 1:
            break
        i = min(small, key=lambda j: (blocks[j][0] + blocks[j][1], j))
        if i == 0:
            j = 1
        elif i == len(blocks) - 1:
            j = i - 1
        else:
            left = abs(_rate(blocks[i]) - _rate(blocks[i - 1]))
            right = abs(_rate(blocks[i]) - _rate(blocks[i + 1]))
            j = i - 1 if left <= right else i + 1
        lo, hi = sorted((i, j))
        blocks[lo : hi + 1] = [_merge(blocks[lo], blocks[hi])]
    return [(int(b[2]), int(b[3])) for b in blocks]


def _bin_numeric(
    name: str,
    values: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    n_initial: int,
    min_share: float,
) -> FeatureBins:
    missing = np.isnan(values)
    x, yy, ww = values[~missing], y[~missing], w[~missing]
    total = float(w.sum())
    fb = FeatureBins(name=name, kind="numeric", has_missing=bool(w[missing].sum() > 0))
    if len(x) == 0:
        return _finish(fb, np.array([0.0]), np.array([0.0]), w, y, missing)
    initial = weighted_quantile_cuts(x, ww, n_initial)
    idx = np.searchsorted(initial, x, side="right")
    m = len(initial) + 1
    good = np.bincount(idx, weights=ww * (yy == 0), minlength=m)
    bad = np.bincount(idx, weights=ww * (yy == 1), minlength=m)
    direction = weighted_spearman_sign(x, yy, ww)
    ranges = pool_bins(good, bad, min_share * total, direction)
    fb.cuts = [float(initial[hi]) for _, hi in ranges[:-1]]
    g = np.array([good[lo : hi + 1].sum() for lo, hi in ranges])
    b = np.array([bad[lo : hi + 1].sum() for lo, hi in ranges])
    return _finish(fb, g, b, w, y, missing)


def _bin_categorical(
    name: str,
    values: pd.Series,
    y: np.ndarray,
    w: np.ndarray,
    min_share: float,
) -> FeatureBins:
    missing = values.isna().to_numpy()
    fb = FeatureBins(name=name, kind="categorical", has_missing=bool(w[missing].sum() > 0))
    cats = sorted(values[~missing].unique())
    cv = values.to_numpy()
    stats = []
    for c in cats:
        sel = cv == c
        stats.append((c, float(w[sel & (y == 0)].sum()), float(w[sel & (y == 1)].sum())))
    stats.sort(key=lambda s: (s[2] / (s[1] + s[2]), s[0]))
    good = np.array([s[1] for s in stats])
    bad = np.array([s[2] for s in stats])
    ranges = pool_bins(good, bad, min_share * float(w.sum()), None)
    fb.groups = [[stats[i][0] for i in range(lo, hi + 1)] for lo, hi in ranges]
    g = np.array([good[lo : hi + 1].sum() for lo, hi in ranges])
    b = np.array([bad[lo : hi + 1].sum() for lo, hi in ranges])
    return _finish(fb, g, b, w, y, missing)


def _finish(
    fb: FeatureBins,
    good: np.ndarray,
    bad: np.ndarray,
    w: np.ndarray,
    y: np.ndarray,
    missing: np.ndarray,
) -> FeatureBins:
    g, b = list(good), list(bad)
    if fb.has_missing:
        g.append(float(w[missing & (y == 0)].sum()))
        b.append(float(w[missing & (y == 1)].sum()))
    bias = 0.0
    if len(g) < 2:
        woe, iv = np.zeros(len(g)), 0.0
    else:
        woe, iv = woe_iv(np.array(g), np.array(b))
        if sum(g) > 0 and sum(b) > 0:
            bias = float((len(g) - 1) * (1 / sum(g) + 1 / sum(b)))
    woe_list = [float(v) for v in woe]
    if not fb.has_missing:
        woe_list.append(0.0)
    fb.good = [float(v) for v in good] + ([g[-1]] if fb.has_missing else [0.0])
    fb.bad = [float(v) for v in bad] + ([b[-1]] if fb.has_missing else [0.0])
    fb.woe = woe_list
    fb.iv = iv
    fb.iv_bias = bias
    return fb


def fit_binning(
    frame: pd.DataFrame,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    features: tuple[str, ...] | list[str] | None = None,
    min_iv: float = MIN_IV,
    n_initial: int = N_INITIAL_BINS,
    min_share: float = MIN_BIN_SHARE,
) -> BinningTable:
    """Bin every feature, compute WoE and IV, and mark features under ``min_iv`` as dropped."""
    y = np.asarray(y, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if len(frame) != len(y) or len(w) != len(y):
        raise ValueError("frame, y and weights must have the same length")
    names = list(frame.columns if features is None else features)
    out: dict[str, FeatureBins] = {}
    for name in names:
        col = frame[name]
        if pd.api.types.is_numeric_dtype(col):
            out[name] = _bin_numeric(name, col.to_numpy(dtype=float), y, w, n_initial, min_share)
        else:
            out[name] = _bin_categorical(name, col, y, w, min_share)
    return BinningTable(features=out, iv={n: out[n].iv for n in names}, min_iv=min_iv)
