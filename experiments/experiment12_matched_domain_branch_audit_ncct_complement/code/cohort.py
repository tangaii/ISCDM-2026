"""Experiment-10 fixed case identities with the two verified duplicates excluded."""
import csv
from pathlib import Path
PROJECT = Path('/model/ISCDM-2026')
EXCLUDED = {'CT202202080242', 'CT202208040959'}
def excluded_case_ids(): return set(EXCLUDED)
def selected_rows(split=None):
    with (PROJECT / 'selected_cases.csv').open(encoding='utf-8-sig', newline='') as stream:
        return [row for row in csv.DictReader(stream)
                if row['id'] not in EXCLUDED and (split is None or row['split'] == split)]
