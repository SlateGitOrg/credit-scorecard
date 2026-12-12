"""Comparison summary as an aligned text table, Markdown and CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from credit_scorecard.reject import STRATEGIES

RATES = (0.55, 0.65, 0.75)
SUMMARY_COLUMNS = (
    "strategy",
    *(f"{kind}_{int(r * 100)}" for r in RATES for kind in ("pred", "true")),
    "error_75_pp",
    "abs_error_75_pp",
    "gini",
)


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds, one row per strategy in the canonical strategy order."""
    rows = []
    order = [s for s in STRATEGIES if s in set(per_seed["strategy"])]
    for name in order:
        part = per_seed[per_seed["strategy"] == name]
        row: dict[str, object] = {"strategy": name}
        for rate in RATES:
            cell = part[part["approval_rate"].round(2) == rate]
            row[f"pred_{int(rate * 100)}"] = float(cell["predicted_bad_rate"].mean())
            row[f"true_{int(rate * 100)}"] = float(cell["true_bad_rate"].mean())
        top = part[part["approval_rate"].round(2) == RATES[-1]]
        row["error_75_pp"] = float(top["error_pp"].mean())
        row["abs_error_75_pp"] = float(top["error_pp"].abs().mean())
        row["gini"] = float(part.groupby("seed")["gini"].first().mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _display(summary: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    header = ["strategy"]
    for r in RATES:
        header += [f"pred@{int(r * 100)}", f"true@{int(r * 100)}"]
    header += ["err@75 (pp)", "|err|@75 (pp)", "Gini"]
    body = []
    for rec in summary.to_dict("records"):
        cells = [str(rec["strategy"])]
        for r in RATES:
            cells += [_pct(rec[f"pred_{int(r * 100)}"]), _pct(rec[f"true_{int(r * 100)}"])]
        cells += [
            f"{rec['error_75_pp']:+.2f}",
            f"{rec['abs_error_75_pp']:.2f}",
            f"{rec['gini']:.3f}",
        ]
        body.append(cells)
    return header, body


def format_table(summary: pd.DataFrame) -> str:
    """Aligned plain-text table, one row per strategy."""
    header, body = _display(summary)
    widths = [max(len(r[i]) for r in [header, *body]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = [c.rjust(w) for c, w in zip(cells[1:], widths[1:], strict=True)]
        return "  ".join([first, *rest])

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(header), rule, *(line(r) for r in body)])


def format_markdown(summary: pd.DataFrame, scenario: str, seeds: list[int]) -> str:
    header, body = _display(summary)
    lines = [
        f"# Reject inference comparison: {scenario}",
        "",
        f"Seeds: {', '.join(str(s) for s in seeds)} (means over seeds). Rates are over the "
        "hidden through-the-door outcomes; `pred@N` is the bad rate a model predicts for the "
        "applicants it approves at an N% approval rate and `true@N` is the bad rate of those "
        "same applicants.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
        *("| " + " | ".join(r) + " |" for r in body),
        "",
    ]
    return "\n".join(lines)


def write_report(
    per_seed: pd.DataFrame,
    out_dir: str | Path,
    scenario: str,
    seeds: list[int],
    deciles: pd.DataFrame | None = None,
    swaps: pd.DataFrame | None = None,
) -> list[Path]:
    """Write the comparison files and return their paths.

    Always ``comparison.md``, ``comparison.csv`` and ``per_seed.csv`` (which holds the KS per
    seed and strategy). With ``deciles`` and ``swaps`` also ``deciles.csv`` (predicted vs actual
    bad rate per score decile) and ``swap_sets.csv`` (true bad rate of the kept, swap-in and
    swap-out sets against the incumbent).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarise(per_seed)
    paths = [out / "comparison.md", out / "comparison.csv", out / "per_seed.csv"]
    paths[0].write_text(format_markdown(summary, scenario, seeds), newline="\n")
    summary.to_csv(paths[1], index=False, float_format="%.6f", lineterminator="\n")
    per_seed.to_csv(paths[2], index=False, float_format="%.6f", lineterminator="\n")
    for name, frame in (("deciles.csv", deciles), ("swap_sets.csv", swaps)):
        if frame is not None:
            path = out / name
            frame.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
            paths.append(path)
    return paths
