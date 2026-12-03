# Current NCCT-to-CTA inference

The frozen system is G1 CTA-GAN followed by the G4-A 3D residual refiner and the matched G4 DeltaFusion full-scan MIL classifier. G4-only classification was selected on Val40 from the fixed five-weight G1/G4 probability comparison. The threshold is 0.5. G4-B is retained as a separate aorta-prior generation candidate because its matched Test200 classifier was weaker.

The checkpoints in this directory are byte-identical copies of the verified run checkpoints. `system_config.json` records their SHA256 hashes. `classifier_g1_best.pt` preserves the previous G1 fallback for comparison.

## Run on one device

From the experiment directory, activate the saved environment and run:

```bash
PYTHONPATH=code:vendor/flexict:envs/madunet_pkgs \
  envs/madunet/bin/python final_selection/infer_ncct_only.py \
  --input-dir /path/to/new_test/plain \
  --output-dir /path/to/inference_output \
  --device cuda:0
```

The generator, refiner and classifier default to the checkpoints in `final_selection/`. The input is NCCT only. Each completed case produces a full-space `.nii.gz` synthetic CTA and a patient-level probability in `predictions_shard_000.csv`.

## Split across both PPUs

Run the command twice with the same output directory. Set `--device cuda:0 --shard-index 0 --shard-count 2` for one process, then `--device cuda:1 --shard-index 1 --shard-count 2` for the other. Start each process through `code/safe_runner.py` with its own task ID, 16 GiB CPU budget and matching PPU assignment. Resource limits remain global across both tasks.

## Package results

After both shard status files report `COMPLETE`, run:

```bash
PYTHONPATH=envs/madunet_pkgs envs/madunet/bin/python code/package_submission.py \
  --input-dir /path/to/new_test/plain \
  --inference-dir /path/to/inference_output \
  --output-dir /path/to/submission_package
```

This writes `synthetic_cta.zip` and `predictions.csv`. The exact organizer schema is still `OFFICIAL_SCHEMA_UNVERIFIED`. Test80 is not available and has not been processed.
