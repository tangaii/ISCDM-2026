# Frozen NCCT-only system

The current complete candidate combines the train158 3D-mADUNet generator with the FlexiCT-3D DeltaFusion classifier trained on sCTA from that exact generator. The selected generator checkpoint is epoch 12 from a 20-epoch training run. The matched classifier selected epoch 17 from a 20-epoch run. Both models were selected using the fixed val40 cohort, with test data excluded from model selection.

The generator reached MAE 66.1914 HU, PSNR 27.8256 dB, and SSIM 0.823758 on val40. The end-to-end classifier reached AUROC 1.0000, AUPRC 1.0000, accuracy 0.9750, sensitivity 0.9500, and specificity 1.0000 on val40. These are internal fixed-split results, not five-fold OOF or external test estimates. Checkpoint SHAs and protocol are recorded in `frozen_config.json` and `model_manifest.json`.

Run one NCCT file from the project root with the PPU environment.

```bash
.envs/madunet/bin/python experiments/experiment07_recovery_3d_generation/final_selection/infer_ncct_only.py \
  --config experiments/experiment07_recovery_3d_generation/final_selection/frozen_config.json \
  --plain-file '训练验证/val/plain/<case-id>_plain_0000.nii.gz' \
  --output-dir experiments/experiment07_recovery_3d_generation/final_selection/single_case \
  --device cuda:0
```

Run an unsharded directory batch with `--plain-dir '训练验证/val/plain'`. Add `--expected-count 40` when the directory is expected to contain exactly 40 cases. The output includes one source-geometry sCTA NIfTI per input and `batch_predictions.csv`.

For dual-PPU test inference, run shard index 0 on `cuda:0` and shard index 1 on `cuda:1`, both with `--num-shards 2`, `--expected-count 200`, and the same output directory. Merge the two prediction CSVs with `--merge --expected-count 200`. The merger checks unique IDs, probabilities, labels, inference times, and output NIfTI count. Per-case inference checks finite HU values and source shape, affine, qform, and sform.

DeltaFusion uses `clip((sCTA_HU - NCCT_HU) / 2000, -2, 2)` consistently during cache generation, training, validation, and inference. The official challenge submission schema has not been verified, so the current status remains `OFFICIAL_SCHEMA_UNVERIFIED`.
