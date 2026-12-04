# Experiment 10 — V5 cross-generator joint optimization

This directory contains the independent execution, evaluation, and selection artifacts for ISICDM-2026 Challenge 4 experiment 10. The third-party V5 source is pinned at `f67509964336207797cf3bbd5a1b903d8751e50e`. Its three frozen weights were verified against the requested SHA256 hashes. Local runtime adapters under `code/v5/` redirect outputs into this experiment directory and preserve the upstream inference implementations.

The fixed experiment cohort comes from the experiment-09 `selected_cases.csv` identities with the two verified duplicate pairs excluded. `configs/case_manifest.csv` records Train158, Val40, and old Test200. New Test80 is not accessed.

V5 is a frozen transfer trained on the upstream Train160 lineage. New experiment-10 classifier and refiner training, when run, uses Train158 unless explicitly identified as Dev198.

The server has the TotalSegmentator 2.11.0 package already staged under experiment07 and Task297/Task298 weights locally. Experiment10 references these read-only and never reinstalls PyTorch.
