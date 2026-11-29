# G2 FlexiCT-3D

This arm fine-tunes the official FlexiCT-3D encoder from the paper
"Universal CT Representations from Anatomy to Disease Phenotype through
Stage-wise Pretraining" for NCCT-only aortic dissection classification.

- Repository commit: `fd74ac06a31813fe02805674e96f811e9b2a5c43`
- Official checkpoint: `weights/FlexiCT-3D.pth`, loaded strictly before the task head
- Formal checkpoint: `checkpoints/G2_FlexiCT3D_seed0_best.pt`
- Formal run: PPU 1 via `CUDA_VISIBLE_DEVICES=1`, logical `cuda:0`, batch 4, 32 epochs, best epoch 20, 904.8 s
- Validation: `runs/seed0/metrics.json` and `runs/seed0/val_case_probabilities.csv`

The training entry point is `train_dissection.py`. It reads only the train and
val rows from `selected_cases.csv` and never uses CTA for classification. The
input is RAS-canonical NCCT resampled to 1.5 mm and centered to `(224,160,160)`.

The independent test-time contract is exercised by `infer_ncct.py`. It reads
only `训练验证/val/plain`, loads the formal checkpoint, and writes
`runs/seed0/independent_val_plain_inference.csv` and `.json`. The independent
probabilities match the training entry point for all 40 cases exactly.

The fixed 0.5 validation result is AUROC/ACC/SEN/SPE/F1 `1.0` with confusion
matrix `[20,0,0,20]`. The alternate threshold `0.822189` was selected from
in-sample train probabilities from the selected checkpoint. It is not OOF and
is not an independent calibration estimate. Device metadata and label are
imbalanced in this 40-case single-site validation set, so external performance
may be substantially lower.
