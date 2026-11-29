# Experiment 02: paper backbones

Date: 2026-11-28  
Root: `/model/ISCDM-2026/experiments/experiment02_paper_backbones`

## Protocol

The run used only the 160 `train` and 40 `val` rows in `selected_cases.csv`.
No test row, test label, or external test image was read. The shared evaluator
canonicalizes volumes to RAS for computation, clips metric inputs to `[-1000,
3000]` HU, and computes local 3-D SSIM with a `7x7x7` window. Identity NCCT is
the fixed generation baseline. Classification reports fixed threshold 0.5 and
an in-sample train-only Youden-J threshold separately.

## Group records

| Group | Paper model and actual adaptation | PPU and run | Status |
|---|---|---|---|
| G1 CTA-GAN | Official Radiology 2023 `HdGan.Generator`, discriminator, registration network, and spatial transformer. Paired NIfTI loading, RAS handling, HU normalization, slice sampling, and volume reconstruction were adapted. Official generator initialization was loaded. | PPU 0, batch 2, 6 epochs, best epoch 2, 2680.0 s | `COMPLETE` |
| G2 FlexiCT | Official FlexiCT-3D encoder loaded strictly from the author's checkpoint, with an NCCT-only binary task head. Physical-space resampling to 1.5 mm and `(224,160,160)` was used. | PPU 1, batch 4, 32 completed epochs, best epoch 20, 904.8 s | `COMPLETE` |
| G3 AEGIS | Official MHL, CADE, and MMF source retained. The 8.6 GB CADE checkpoint, local CLIP snapshot, and MMF checkpoint were loaded and exercised through a one-case NCCT-only multi-view probe. Project NIfTI adapter, formal fine-tuning, and full-volume validation were not completed. | PPU 0 compatibility probe only; no formal training process | `PARTIAL` |
| G4 CMTGF-ADAPTED | Official 3-D `unet_128`, 3-D PatchGAN, and ResNet-10 classifier retained in the joint generator-classifier framework. Missing true/false lumen voxel annotations required omitting only the unavailable lumen head and loss. | PPU 1, batch 1, 40 epochs, about 75 min including final full-volume scoring, best epoch 4 | `COMPLETE` |
| G5 LCTfound | Official cold-diffusion enhancement UNet and author checkpoint aligned. Paper-method audit found that virtual CTA used the Janspiry Palette conditional-diffusion implementation, which is absent from the checked LCTfound commit. The official `Network` probe produced finite `[1,1,256,256]` output. No paired-NIfTI CTA training or 40-case validation was completed. | PPU 0 component probe, 4.15 s; resource probe batch 1/2/4 at 256x256 took 1.595/1.631/1.755 s | `PARTIAL` |

## Unified results

| Method | MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity NCCT | 71.1176 | 27.1004 | 0.802015 | N/A | N/A | N/A | N/A | N/A |
| G1 CTA-GAN | 69.8875 | 27.3378 | 0.810845 | N/A | N/A | N/A | N/A | N/A |
| G2 FlexiCT NCCT-only | N/A | N/A | N/A | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| G3 AEGIS | NOT_RUN | NOT_RUN | NOT_RUN | N/A | N/A | N/A | N/A | N/A |
| G4 CMTGF-ADAPTED | 80.2268 | 26.8564 | 0.766672 | 0.8550 | 0.7250 | 0.4500 | 1.0000 | 0.6207 |
| G5 LCTfound | NOT_RUN | NOT_RUN | NOT_RUN | N/A | N/A | N/A | N/A | N/A |

G4 fixed-threshold confusion matrix is `TN=20, FP=0, FN=11, TP=9`. Its
training-set Youden threshold is `0.4518102`, giving validation
`ACC=0.7250`, `SEN=0.7000`, `SPE=0.7500`, and `F1=0.7179`. G2's train-only
Youden threshold is `0.8221891`, giving `ACC=0.9750`, `SEN=0.9500`,
`SPE=1.0000`, and `F1=0.9744`.

The machine-readable comparison is
`final_selection/comparison.json`. Per-case files are retained only as the
small CSV probability and metric records under each completed group.

## Comparison with Experiment 01

Experiment 01 reported seed-0 AUROC `0.7525` for both G0 NCCT-only and G3-A
sCTA-only under its own classification protocol. G2 FlexiCT reaches AUROC
`1.0000` on the same 40-case split and fixed threshold, an absolute increase
of `0.2475`. G4 reaches AUROC `0.8550`, an absolute increase of `0.1025`.
The experiment-01 generation baseline was MAE `121.2368`, PSNR `25.8821`, and
SSIM `0.938223`, which used a different local SSIM/voxel protocol and is not
directly comparable to this report's generation numbers. Under this report's
identity baseline, G1 improves MAE by `1.2301` HU, PSNR by `0.2374` dB, and SSIM
by `0.008830`.

The perfect G2 validation separation is not treated as stable external
performance. The audit found acquisition equipment, spacing, and scan-coverage
associations with the label. The validation set is only 40 single-site cases.

G1 is complete under the requested formal-run status because it produced a
checkpoint and a full 40-case validation result. Its six-epoch early-stopped
run is a limitation on convergence and is retained in the G1 README and
training log.

## Final candidate and inference

The best completed generation model is G1 CTA-GAN. The best completed
classification model is G2 FlexiCT-3D NCCT-only. The runnable complete system
is G1 CTA-GAN plus G2 FlexiCT, evaluated end to end on all 40 validation cases
with MAE `69.8875`, PSNR `27.3378`, SSIM `0.810845`, and fixed-threshold
classification metrics all equal to `1.0`.

Checkpoint paths:

- G1: `G1_CTA_GAN/formal_run/checkpoints/best.pt`
- G2: `G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt`
- G4: `G4_CMTGF/checkpoints/G4_CMTGF_ADAPTED_seed0_best.pt`

NCCT-only inference command:

```bash
python final_selection/infer_ncct_to_cta.py \
  --ncct /path/to/case_plain.nii.gz \
  --out-cta /path/to/case_synthetic_cta.nii.gz \
  --out-json /path/to/case_prediction.json \
  --device cuda:0
```

The entry point reads only the NCCT during prediction, restores the synthetic
CTA to the input shape and affine, checks finite values and intensity range,
and writes the case probability. `final_selection/val_end_to_end/metrics.json`
contains the completed 40-case end-to-end verification.

## Outstanding work

G3 remains PARTIAL because the official CADE and MMF components are compatible
and have been exercised, but the author-local slice preprocessing/training
entry points still need a project-owned paired-NIfTI adapter, a measured
full-resolution multi-view run, and volume reconstruction before formal
fine-tuning and 40-case scoring. The successful probe used one validation NCCT,
an `8x16x16` volume, and one DDIM step, so it is excluded from all metrics.
For G5, the paper's
virtual CTA method uses the Janspiry Palette conditional diffusion code with
paired NCCT/CTA data and a `[-200,200]` HU window. That Palette path and its
CTA sampler are absent from the checked LCTfound commit. The official
`patch_cold_diffusion.py` Network is a component probe and does not supply the
missing CTA target/noise schedule or reverse sampler. G5 remains PARTIAL with
all CTA metrics NOT_RUN rather than claiming a newly invented training
protocol as a paper reproduction. A second seed and an acquisition-stratified
external validation are higher-value follow-ups for the G2 candidate.


## Final status review (2026-11-29)

This section supersedes the provisional G3 and G5 records above. The formal run uses only the 160 `train` and 40 `val` rows from `selected_cases.csv`. The common generation scorer uses canonical RAS patient-space volumes, HU clipping to `[-1000,3000]`, and local 3-D SSIM with a `7x7x7` window. Paired CTA is read only by the validation scorer.

| Group | Official source and retained model | Training and validation | MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G1 CTA-GAN | Radiology 2023, `ying-fu/CTA-GAN`, `a4e58a6` | PPU 0, 6 epochs, best 2, 2680.0 s | 69.8875 | 27.3378 | 0.810845 | N/A | N/A | N/A | N/A | N/A | COMPLETE |
| G2 FlexiCT | npj Digital Medicine 2026, `ricklisz/FlexiCT`, `fd74ac0`, official FlexiCT-3D loaded | PPU 1, 32 epochs, best 20, 904.8 s | N/A | N/A | N/A | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | COMPLETE |
| G3 AEGIS-ADAPTED | IEEE TCSVT, `jiahaoxia-list/AEGIS`, `8fad3be2f4b4ca9983b614b0936d9d99f38ac25d`, official MHL/CADE/MMF retained | PPU 0 training plus PPU 0/1 validation shards, 12 epochs, best 7, 12668.6 s completed-epoch training time, 15267.7 s wall span including recovery | 78.6600 | 27.4657 | 0.795956 | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |
| G4 CMTGF-ADAPTED | IEEE JBHI 2022, `yXiangXiong/CMTGF`, `569124b`, official joint framework retained | PPU 1, 40 epochs, best 4, 2903 s | 80.2268 | 26.8564 | 0.766672 | 0.8550 | 0.7250 | 0.4500 | 1.0000 | 0.6207 | COMPLETE |
| G5 LCTfound-ADAPTED | Nature Communications 2025, `gingerbread000/LCTfound`, `1040f3c`, official enhancement UNet loaded | PPU 1, 8 epochs, best 7, 557.8 s plus 3950.4 s inference | 79.5709 | 27.9774 | 0.799362 | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |

The Identity NCCT baseline is MAE `71.1176`, PSNR `27.1004`, and SSIM `0.802015`. G1 improves it by `1.2301` HU, `0.2374` dB, and `0.008830` under this shared protocol. G2 seed 1 is supplemental and gives fixed-threshold AUROC `1.0000`, ACC `0.9750`, SEN `1.0000`, SPE `0.9500`, and F1 `0.9756`. The G2 perfect separation remains subject to the recorded equipment, spacing, and scan-coverage confounding audit.

The best completed generator by the primary generation metrics is selected from G1, G3, and G5 after inspecting this table. The best classifier is G2 FlexiCT NCCT-only. The only fully executed end-to-end NCCT-only system is CTA-GAN plus FlexiCT, recorded in `final_selection/val_end_to_end/metrics.json`. G3 and G5 generated CTA plus FlexiCT classifier combinations were not run because their patient-level generated volumes were not retained.

The reproducible single-case entry point is:

```bash
python /model/ISCDM-2026/experiments/experiment02_paper_backbones/final_selection/infer_ncct_to_cta.py \
  --ncct /path/to/case_plain.nii.gz \
  --out-cta /path/to/case_synthetic_cta.nii.gz \
  --out-json /path/to/case_prediction.json \
  --device cuda:0
```

The Challenge 4 submission schema and official score weights were not found in a verifiable local or public specification during this run.
