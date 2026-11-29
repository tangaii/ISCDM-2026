# BEST_READY_TO_SUBMIT

Current complete candidate: official CTA-GAN generator plus official FlexiCT-3D
NCCT-only classifier.

The completed generation comparison is G1 CTA-GAN, G3 AEGIS-ADAPTED, G4
CMTGF-ADAPTED, and G5 LCTfound-ADAPTED. Their common 40-case generation
results are respectively `69.8875/27.3378/0.810845`,
`78.6600/27.4657/0.795956`, `80.2268/26.8564/0.766672`, and
`79.5709/27.9774/0.799362` for MAE/PSNR/SSIM. G1 remains the selected
generator because it has the lowest MAE and highest SSIM. G3+FlexiCT and
G5+FlexiCT are defined candidate pipelines, but their additional generated-CTA
classifier training was not run in this experiment and must not be assigned
classification metrics.

Checkpoints:

- Generator: `../G1_CTA_GAN/formal_run/checkpoints/best.pt`
- Classifier: `../G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt`

Single-case NCCT-only inference:

```bash
python /model/ISCDM-2026/experiments/experiment02_paper_backbones/final_selection/infer_ncct_to_cta.py \
  --ncct /path/to/case_plain.nii.gz \
  --out-cta /path/to/case_synthetic_cta.nii.gz \
  --out-json /path/to/case_prediction.json \
  --device cuda:0
```

The 40-case validation run is recorded in
`val_end_to_end/metrics.json`. Prediction reads NCCT only. Paired CTA is read
after prediction solely for validation scoring. The G2 fixed-threshold result
is AUROC/ACC/SEN/SPE/F1 `1.0/1.0/1.0/1.0/1.0` on 40 single-site cases, so this
candidate requires external and acquisition-stratified validation before an
official submission.
