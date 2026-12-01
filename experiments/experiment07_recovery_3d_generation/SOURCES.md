# Experiment 07 source provenance

Pinned sources observed on 2026-12-01 UTC. Historical code was recovered from ISCDM-2026 `main` at `88a90c00497d83898e4d301ead0cb2c19711e1ea`. The new vendor repositories below were fetched into this experiment directory.

| Component | Official repository | Commit | Use and status |
|---|---|---|---|
| CTA-GAN | https://github.com/ying-fu/CTA-GAN | `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c` | Official generator, discriminator, registration and initial weights strictly loaded. Local training adaptation follows recovered E05 code. |
| FlexiCT | https://github.com/ricklisz/FlexiCT | `fd74ac06a31813fe02805674e96f811e9b2a5c43` | Official 3D backbone. Official FlexiCT-3D weight was downloaded from the README-linked Google Drive file `1Y599UnO4ab-vJCVhn5eOI8fECoHVWRyv`, SHA256 `640aa0a33c006d89bfdfbd0150b13e37f298b83b938ca02985fae6a06e8ef1c1`; strict load and PPU1 forward passed. |
| 3D-mADUNet | https://github.com/juhha/3D-mADUNet | `7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a` | WACV 2025 repository; source is vendored. Paper PDF SHA256 is `20df8a10f96a40643411ed62d364b97a1aca12ef62f3298f6420c05625c460e6`. CT-to-CTA adaptation and training status will be recorded separately. |
| nnU-Net Translation | https://github.com/alonguefosse/nnUNet_translation | `f329264466eff8dc359bb4fd360a6fc5f3e7409e` | Official source is vendored for isolated environment and paired regression setup. Training status will be recorded separately. |
| TotalSegmentator | https://github.com/wasserth/TotalSegmentator | `88060518cc3d556fbcf1894d05f1d1e65de52277` | Historical E06 source is preserved under `experiments/experiment06_paper_guided_innovation/vendor/TotalSegmentator`. No new segmentation weight is claimed as loaded. |
| 2S-CEDiff | https://openaccess.thecvf.com/content/WACV2026/html/Wu_2S-CEDiff_A_Two-Stage_Diffusion_Framework_for_Generating_High-Fidelity_Contrast-Enhanced_CT_Images_from_Non-Contrast_Scans_WACV_2026_paper.html | WACV 2026, official paper PDF SHA256 `f408827fa20a3f0e13e12e76fc3c4bbc9cdda06eaeae6c189bb2660a9a462bf4` | G3-A takes inspiration from two-stage generation and 3D consistency. It is a new 3D residual-refinement adaptation, not an official 2S-CEDiff reproduction. |

The official CTA-GAN and FlexiCT public weights are initializations. Any new E07 checkpoint receives its own training ID, configuration, training log, SHA256 and backup record. G3-A is a completed train158/val40 3D residual-refinement adaptation with full-volume val40 generation metrics recorded in `report.md`. Historical E05/E06 model weights were not present in the recovered GitHub commit tree.
