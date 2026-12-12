"""Regenerate examples/applicants_sample.csv: 200 applicants from the mnar scenario, seed 1."""

from pathlib import Path

from credit_scorecard.simulate import FEATURES, simulate, write_csv

OUT = Path(__file__).resolve().parent.parent / "examples" / "applicants_sample.csv"

if __name__ == "__main__":
    frame = simulate("mnar", 1).frame.loc[:, ["applicant_id", *FEATURES]].head(200)
    OUT.parent.mkdir(exist_ok=True)
    write_csv(frame, OUT)
    print(f"wrote {OUT.name} ({len(frame)} rows)")
