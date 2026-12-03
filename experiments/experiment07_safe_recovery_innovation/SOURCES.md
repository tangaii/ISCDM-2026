# Experiment 07 sources and provenance

| Component | Source | Pinned revision or file | Use |
|---|---|---|---|
| CTA-GAN | [official repository](https://github.com/ying-fu/CTA-GAN) | `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c` | G1 generator, discriminator, registration network |
| CTA-GAN generator weights | Official project download | `generator_official.pth`, SHA256 `e50e461f2b73d347dd22a0a93e6e416f5d629d0d2879fa7ffcf1c93171232059` | Initialization for G1 continuation |
| CTA-GAN discriminator weights | Official project download | `discriminator_official.pth`, SHA256 `879010d47d7f91029c8b6a5dcc349aa82a6c32bbd29977f4905ae41302bf59cc` | Initialization for G1 continuation |
| CTA-GAN registration weights | Official project download | `registration_official.pth`, SHA256 `b84982739bf05684e1ad3f45d4663b1a8790d6964180b840ccfcaf23247d9ed0` | Initialization for G1 continuation |
| FlexiCT | [official repository](https://github.com/ricklisz/FlexiCT) | source snapshot under `vendor/flexict` | Frozen 3D encoder for full-scan feature extraction |
| FlexiCT-3D weights | [official model card](https://huggingface.co/ricklisz123/FlexiCT-3D) | revision `c1193169378523b7aa560c8fa620857f1808cf4e`; SHA256 `973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47` | Frozen encoder initialization |
| 3D-mADUNet | [official repository](https://github.com/juhha/3D-mADUNet) | `7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a` | G2 paper source review |
| nnUNet Translation | [official repository](https://github.com/alonguefosse/nnUNet_translation) | `f329264466eff8dc359bb4fd360a6fc5f3e7409e` | G3 paper source review |
| TotalSegmentator | [official repository](https://github.com/wasserth/TotalSegmentator) | `88060518cc3d556fbcf1894d05f1d1e65de52277`; package `2.11.0` | Development-only aorta proxy reference and optional NCCT prior; not official true/false lumen labels |
| GitHub recovery | [project repository](https://github.com/tangaii/ISCDM-2026) | `88a90c00497d83898e4d301ead0cb2c19711e1ea` | E03-E06 code, reports, small results and `总结` |

Historical E05/E06 large model checkpoints were absent from the recovered project snapshot and current container. G1 was trained anew from the official CTA-GAN weights. This checkpoint is not represented as an E05/E06 historical checkpoint.
