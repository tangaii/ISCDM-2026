# Experiment 19

E19 completed the authorized descriptive old_Test200 review of the frozen E16 G2, E18 G5 and E18 G8 candidates after the E13-E18 storage audit and cleanup.

- Status: `COMPLETE_WITH_LIMITATIONS`
- Cohort: old_Test200, 200 cases, 100 positive and 100 negative
- E16 G2: verified historical System C and E15 G1 probabilities, fixed 0.5/0.5 blend
- E18 G5/G8: four actual full-member inference runs, 800 member-case forwards total
- Threshold: 0.5, FP64 probability fusion, no training, TTA, threshold search or new_Test80 access
- E17 frozen deployment configuration remains unchanged

The original E16 `HISTORICAL_SAFETY_GATE_NOT_AUTHORIZED` record is preserved. The current run authorization covers descriptive evaluation only and does not authorize candidate selection or deployment changes. See `report.md` and `results/authorization_audit.json`.
