# Frozen NCCT-only systems

The current complete candidate combines the epoch-12 train158 3D-mADUNet generator, a train158 3D residual refiner, and a FlexiCT-3D DeltaFusion classifier trained on sCTA from that exact refined generator. Its immutable model identity and protocol are recorded in `frozen_config_g3a.json` and `model_manifest_g3a_candidate.json`.

On fixed val40, the refined generator reached MAE 65.3957 HU, PSNR 27.8965 dB, and SSIM 0.827022. The matched classifier reached AUROC, AUPRC, accuracy, sensitivity, and specificity of 1.0000. These are internal fixed-split results, not five-fold OOF or external test estimates. The frozen model completed test/plain-only inference for 200 inputs. The local integrity validator passed all 200 input IDs, prediction rows, output NIfTI files, geometry fields, finite HU values, and legal probabilities. The official submission schema remains unverified.

Two runnable fallback candidates remain available. `frozen_config.json` selects G1 3D-mADUNet + matched DeltaFusion. `frozen_config_p0_recovery.json` selects the rebuilt CTA-GAN system. All configs require an NCCT-only input and record the matching generator and classifier SHAs.

Run one NCCT file from the project root with the PPU environment.

```bash
.envs/madunet/bin/python experiments/experiment07_recovery_3d_generation/final_selection/infer_ncct_only.py \
  --config experiments/experiment07_recovery_3d_generation/final_selection/frozen_config_g3a.json \
  --plain-file '训练验证/val/plain/<case-id>_plain_0000.nii.gz' \
  --output-dir experiments/experiment07_recovery_3d_generation/final_selection/single_case \
  --device cuda:0
```

Run an unsharded directory batch with `--plain-dir '训练验证/val/plain'`. Add `--expected-count 40` when the directory is expected to contain exactly 40 cases. The output includes one source-geometry sCTA NIfTI per input and `batch_predictions.csv`.

For dual-PPU test inference, run shard index 0 on `cuda:0` and shard index 1 on `cuda:1`, both with `--num-shards 2`, `--expected-count 200`, and the same output directory. Merge the two prediction CSVs with `--merge --expected-count 200`. The merger checks unique IDs, probabilities, labels, inference times, and output NIfTI count. Per-case inference checks finite HU values and source shape, affine, qform, and sform.

DeltaFusion uses `clip((sCTA_HU - NCCT_HU) / 2000, -2, 2)` consistently during cache generation, training, validation, and inference. The official challenge submission schema has not been verified, so the current status remains `OFFICIAL_SCHEMA_UNVERIFIED`.
