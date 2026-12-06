# Experiment 15 — Global-Preserved Aortic Learning

Independent experiment directory for GPAL. Historical experiments remain read-only references. V5 is frozen. E15 reads the exact E14 Train158, Val40, fold, NCCT/sCTA cache, Aorta token-weight, Teacher and approved classifier artifacts. `new_Test80` is outside the E15 data adapter and is never enumerated.

## Frozen protocol

`configs/protocol.json` specifies the five primary groups, the G6-A and G6-B frozen-base routes, full and OOF budgets, the fixed 2x2 Teacher/global-supervision comparison, bounded residual, deployment threshold, resource limits and deterministic selection rules. `configs/folds.json` is the exact E14 split. `configs/protocol.sha256` binds the frozen protocol.

## Main groups

- G1 reuses the E14 G2 full classifiers and trains the new five-fold OOF members.
- G2 adds matched real-CTA Teacher supervision.
- G3 adds direct supervision on the same global logit used at inference.
- G4 combines the G2 and G3 mechanisms.
- G5 uses G4 with a bounded local residual at tau 2.
- G6-A freezes E14 G1 global members and learns a local probability member with matched OOF.
- G6-B freezes the three System C members and is a Val40 plus post-freeze old_Test200 engineering exploration without OOF.

## Commands

Run on the audited server runtime from this directory. The scheduler uses one admission lock, cgroup memory counters and both PPU telemetry streams.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python -B code/audit.py
python -B code/preflight.py
python -B code/resource_runner.py all
python -B code/evaluate.py val
python -B code/oof.py
python -B code/analysis.py development
python -B code/selection.py
python -B code/production_inference.py audit
```

`old_Test200` is read only after a complete freeze. Each stage updates `run_state.json`, its focused result file and `/model/ISCDM-2026/总结`. Missing work stays `PARTIAL`, `NOT_RUN` or `DEFERRED`. Historical freeze systems E12 System C, E13 G4 and E14 G4 remain untouched.
