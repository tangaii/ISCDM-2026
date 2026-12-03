"""Read user-supplied cohort exclusions from local recovery configuration."""
from __future__ import annotations

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[3]
EXCLUSION_FILE = Path(__file__).resolve().parents[1] / "recovery/private_cohort_exclusions.json"


def excluded_case_ids() -> set[str]:
    if not EXCLUSION_FILE.is_file():
        raise FileNotFoundError(
            f"create the private cohort exclusion file at {EXCLUSION_FILE}; "
            "it must stay outside public source control"
        )
    payload = json.loads(EXCLUSION_FILE.read_text(encoding="utf-8"))
    values = payload.get("excluded_case_ids")
    if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
        raise ValueError("private cohort exclusions must be a list of non-empty strings")
    return set(values)


def selected_rows(split: str | None = None) -> list[dict[str, str]]:
    import csv

    excluded = excluded_case_ids()
    with (PROJECT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream)
                if row["id"] not in excluded and (split is None or row["split"] == split)]
