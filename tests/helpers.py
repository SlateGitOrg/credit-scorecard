"""Shared test helpers: cached populations and CLI output normalisation."""

from __future__ import annotations

import re
from functools import cache

from credit_scorecard.simulate import Population, simulate

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


@cache
def population(scenario: str, seed: int, n: int = 30_000) -> Population:
    return simulate(scenario, seed, n)


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()
