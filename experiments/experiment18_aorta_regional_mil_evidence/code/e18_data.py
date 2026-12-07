"""Read-only adapter to the audited E15 Train158/Val40 input pipeline."""
from __future__ import annotations

import sys

from e18_settings import E07, E10, E15

# E15 data preparation resolves its audited settings, folds, geometry and views
# from these frozen upstream source directories.
for path in (E15 / 'code', E10 / 'code/classifier', E07 / 'vendor/flexict'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import data as _data

samples = _data.samples
cohort = _data.cohort
case_input = _data.case_input
raw_pair = _data.raw_pair
flip_axes = _data.flip_axes

