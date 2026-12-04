# Experiment 10 NCCT-only inference

The entrypoint accepts one NCCT file or a directory, supports device selection and shard/merge execution, writes native sCTA NIfTI files and patient-level diagnosis probabilities, and validates all configured weight identities and lineage metadata.

```bash
E=/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization
PYTHONPATH=$E/code/classifier:$E/code/v5 \
python $E/code/final_inference.py \
  --config $E/final_selection/system_B_shared.json \
  --input-dir /path/to/ncct_directory \
  --output-dir $E/final_selection/inference_output \
  --device cuda:0 --shard 0 --shards 1
```

For two-device sharding run the command with `--device cuda:0 --shard 0 --shards 2` and with `--device cuda:1 --shard 1 --shards 2`, then merge with `--merge-shards --shards 2`. `system_A_independent.json` and `system_C_historical.json` are alternate hash-locked configurations. The entrypoint uses NCCT only and does not read true CTA, labels, reference masks, old CSV files, or NewTest80. The 3-case live probe was run with the same V5 generation path and the previous V5 seed1208 classifier. The primary frozen seed2026 classifier has separate full Val40 and old-Test200 evaluations, while an endpoint probe with this exact updated config was not rerun after the resource guard stopped high-memory jobs.
