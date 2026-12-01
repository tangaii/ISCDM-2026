# Experiment 06 source provenance

All upstream repositories below were cloned on 2026-12-01 and pinned to the
listed commit before the local `.git` directories were removed from this
experiment bundle. The source trees remain under `vendor/` for inspection.

| Component | Repository | Commit | Paper or mechanism reference | Role in E06 | Adaptation status |
|---|---|---|---|---|---|
| CTA-GAN | [Source](https://github.com/ying-fu/CTA-GAN), `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c` | `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c` | Upstream publication reference is in its README | Generator and discriminator modules | Direct CTA-GAN module use. E06 adds paired augmentation and enhancement-change weighted loss in `code/train_gan.py`. |
| DiffCTA | No official source verified | N/A | [Biomedical Signal Processing and Control, 2026](https://www.sciencedirect.com/science/article/pii/S1746809425011565) | Rationale for enhancement-focused loss | Mechanism-inspired adaptation only. E06 does not claim an official DiffCTA implementation. |
| AortaDiff | [Source](https://github.com/yuxuanou623/AortaDiff), `3ef89ac1d2aaee6c2035f4bf0a2fa5e1b224bf4a` | `3ef89ac1d2aaee6c2035f4bf0a2fa5e1b224bf4a` | [WACV 2026 paper](https://arxiv.org/abs/2510.01498) | Conditional score UNet and Gaussian diffusion pilot | `AortaDiff-ADAPTED`. The official lumen/thrombus heads are disabled because the challenge data have no such labels. |
| PIAD | [Source](https://github.com/Yukui-1999/PIAD), `9bef9eb789ec7c63b7631ced351c5bce2e73701f` | `9bef9eb789ec7c63b7631ced351c5bce2e73701f` | [MICCAI 2024 paper](https://papers.miccai.org/miccai-2024/606-Paper0345.html) | Published 3D generator/classifier module compatibility pilot | `PIAD-ADAPTED`. CFD and true/false-lumen supervision are disabled because those labels are unavailable. |
| FlexiCT | [Source](https://github.com/ricklisz/FlexiCT), `fd74ac06a31813fe02805674e96f811e9b2a5c43` | `fd74ac06a31813fe02805674e96f811e9b2a5c43` | [Teacher-KD paper](https://pubmed.ncbi.nlm.nih.gov/41558163/) | Official FlexiCT-3D diagnostic backbone | Direct backbone use in fold-isolated controls. Teacher-KD is an innovation adaptation based on the paper idea, not an official reproduction. |
| TotalSegmentator | [Source](https://github.com/wasserth/TotalSegmentator), `88060518cc3d556fbcf1894d05f1d1e65de52277` | `88060518cc3d556fbcf1894d05f1d1e65de52277` | [Project repository](https://github.com/wasserth/TotalSegmentator) | Aorta pseudo-mask generation | Official package and weights were installed and run on development cases. The output is an aorta mask, never a lumen/thrombus or dissection label. |

The CTA-GAN and AortaDiff repositories did not contain a top-level license
file in the checked-out trees. FlexiCT includes `LICENSE`, PIAD and CTA-GAN
retain their repository documentation, and TotalSegmentator includes
`LICENSE`. Redistribution and publication of the upstream code must follow
the respective repository terms.

## Historical checkpoints used

The E06 frozen fallback retains the validated E05 checkpoints because the new
generator and classifier must be selected as a matched pair. Their SHA256
values are recorded in `final_selection/frozen_config.json` and are checked
at inference startup. The E06 G1 candidate checkpoint and the AortaDiff/PIAD
pilot checkpoints are recorded in their run JSON files.

## Challenge source status

The public Challenge 4 page was opened during this run but did not expose a
machine-readable submission schema or official metric implementation.
`configs/protocol.json` and `final_selection/frozen_config.json` therefore
retain `OFFICIAL_SCHEMA_UNVERIFIED`.
