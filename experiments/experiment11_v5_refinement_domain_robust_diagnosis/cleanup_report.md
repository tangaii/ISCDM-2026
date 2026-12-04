# E07–E10 大文件清理

北京时间 2026-12-04T21:04:02+08:00 至 2026-12-04T21:04:32+08:00。仅执行已登记单文件 unlink。检查了历史源码、冻结配置、训练完成记录、跨实验符号链接、链接计数、进程打开文件和映射。唯一在运行的历史任务为 E07 资源守护进程 [(381872, 'experiments/experiment07_safe_recovery_innovation/code/resource_guard.py')]，其日志和注册目录未纳入清理。

| 实验 | 清理前 GiB | 清理后 GiB | 目录净释放 GiB | 删除文件分配 GiB |
|---|---:|---:|---:|---:|
| E07 | 169.142 | 167.996 | 1.145 | 1.145 |
| E08 | 54.880 | 46.509 | 8.371 | 8.371 |
| E09 | 53.069 | 37.675 | 15.393 | 15.393 |
| E10 | 82.476 | 76.013 | 6.463 | 6.463 |

文件系统使用 2675.534 → 2644.163 GiB，可用 609.461 → 640.832 GiB。同期实际可用空间增加 31.371 GiB。删除 28 个文件，删除文件分配块合计 31.372 GiB。目录净释放合计 31.372 GiB。

| 已删除文件 | 已分配 GiB | 删除依据 |
|---|---:|---|
| `experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/latest.pt` | 0.181 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan/latest.pt` | 0.039 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/latest.pt` | 0.039 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment07_safe_recovery_innovation/runs/G6_final/G4A_val40_inference/work/.CT202302150655_ctagan_native.npy.1995585.tmp.npy` | 0.091 | 未提交原子临时文件，保留 Val40 其他输出及记录 |
| `experiment07_safe_recovery_innovation/runs/G6_final/final_default_package_probe/synthetic_cta.zip` | 0.052 | 同一正式入口探针的原始 sCTA 与预测记录保留，ZIP 成员 CRC32 和大小匹配 experiment07_safe_recovery_innovation/runs/G6_final/matched_classifier_average_probe/scta/2229573_scta.nii.gz |
| `experiment07_safe_recovery_innovation/runs/G6_final/g4_entrypoint_probe/work/CT201707310619_plain_0000_ctagan_native.npy` | 0.743 | 旧入口单例中断的工作底图，独立 v2 探针影像已保留 |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/A_G1/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/B_G4A/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/C_G4B/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/classifier_G3A/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G6_final/Dev198_G4B/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment08_aorta_fidelity_robust_diagnosis/runs/G6_final/entrypoint_probe_package/synthetic_cta.zip` | 0.293 | 正式入口探针的原始 sCTA 与预测记录保留，ZIP 成员 CRC32 和大小匹配 experiment08_aorta_fidelity_robust_diagnosis/runs/G6_final/entrypoint_probe_output/scta/E08_probe_001_scta.nii.gz |
| `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-C/latest.pt` | 0.039 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-C/native_val/.coarse_native.npy` | 0.813 | 评价源码每次重建的本地 scratch，保留正式评价和权重 |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed1208/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed2026/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed503/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed1208/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed2026/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G4_training_budget/Dev198_750/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G4_training_budget/Train158_600/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment09_aorta_refinement_ensemble/runs/G5_multiwindow/G5-B/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment10_v5_cross_generator_joint_optimization/runs/G1_fusion/G3A_test/..10308867.work.npy.3110071.tmp.npy` | 0.000 | 被停止的原空间补生成留下的未提交原子临时文件 |
| `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed1208/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed2026/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed503/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |
| `experiment10_v5_cross_generator_joint_optimization/runs/G5_Dev198_600/latest.pt` | 1.616 | 已归档训练的续训状态，保留 best.pt、固定候选和 training.json |

## 关键保护依赖

保留所有正式 best、固定步数研究候选、冻结配置、源码、患者级预测和评价。共享缓存和可追溯原空间影像继续只读使用。E07 历史全卷生成组仍被 E08/E09 缓存重建代码引用，E09 有效 G3-A 验收影像也保留。

- `experiment07_safe_recovery_innovation/runs/G0_recovery/aorta_roi_cache`
- `experiment07_safe_recovery_innovation/runs/G0_recovery/aorta_roi_reference`
- `experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt`
- `experiment07_safe_recovery_innovation/runs/G2_madunet/cache`
- `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/coarse_cache`
- `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/aorta_prior_cache`
- `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan/best.pt`
- `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`
- `experiment07_safe_recovery_innovation/recovery/official_weights`
- `experiment07_safe_recovery_innovation/envs/totalsegmentator_pkgs`
- `experiment07_safe_recovery_innovation/vendor/flexict`
- `experiment07_safe_recovery_innovation/vendor/CTA-GAN-upstream`
- `experiment07_safe_recovery_innovation/runs/G6_final/G1_test200_inference`
- `experiment07_safe_recovery_innovation/runs/G6_final/G4_test200_inference`
- `experiment07_safe_recovery_innovation/runs/G6_final/g4b_test200_inference`
- `experiment07_safe_recovery_innovation/final_selection`
- `experiment08_aorta_fidelity_robust_diagnosis/runs/G0_preparation/classifier_1p5mm`
- `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt`
- `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement`
- `experiment08_aorta_fidelity_robust_diagnosis/final_selection`
- `experiment09_aorta_refinement_ensemble/runs/G0_preparation/classifier_1p5mm`
- `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-C/best.pt`
- `experiment09_aorta_refinement_ensemble/runs/G6_final/inference_verification_final`
- `experiment09_aorta_refinement_ensemble/runs/G6_final/inference_verification_ensemble`
- `experiment09_aorta_refinement_ensemble/runs/G6_final/inference_verification`
- `experiment09_aorta_refinement_ensemble/final_selection`
- `experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4`
- `experiment10_v5_cross_generator_joint_optimization/runs/G0_preparation/classifier_1p5mm`
- `experiment10_v5_cross_generator_joint_optimization/runs/G1_generation`
- `experiment10_v5_cross_generator_joint_optimization/runs/G0_check`
- `experiment10_v5_cross_generator_joint_optimization/final_selection`
- `experiment10_v5_cross_generator_joint_optimization/runs/G5_aorta_delta/train_seed503/candidate_0600.pt`

- 无缺失的显式保护路径。

### 保留的大型目录

| 实验 | 目录用途 | 实际分配 GiB |
|---|---|---:|
| E07 | G2 配对缓存 | 10.565 |
| E07 | G4 粗生成缓存 | 5.283 |
| E07 | 旧 Test200 G1 原空间底图及推理记录 | 21.962 |
| E08 | 共享 NCCT 及历史分类视图 | 43.381 |
| E09 | 修正物理空间协议的分类视图 | 17.011 |
| E10 | 有生成身份记录的原空间结果、先验与运行文件 | 52.810 |
| E10 | V5 分类视图 | 8.505 |

## 清理前后相同的 SHA256

- `65ce2486a6c1d8037d3d3508c1a1276cfbbd63572663865826faa92ea13fffa4`  `experiment07_safe_recovery_innovation/final_selection/classifier_best.pt`
- `c7377ea4103caf2c7ddfc1b71d6fd374a72c5ae9890162fc9e2d99a6c01e89b1`  `experiment07_safe_recovery_innovation/final_selection/classifier_g1_best.pt`
- `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521`  `experiment07_safe_recovery_innovation/final_selection/generator_best.pt`
- `20b85bda62f8117595b6d4b8e8cff18ca72220ec18ee7d39d21417e766ad3379`  `experiment07_safe_recovery_innovation/final_selection/refiner_best.pt`
- `4d9030fc12e44a96c15cd4e4d57f683554d65209debe3c74a714f2863f3cc03c`  `experiment07_safe_recovery_innovation/final_selection/system_config.json`
- `879010d47d7f91029c8b6a5dcc349aa82a6c32bbd29977f4905ae41302bf59cc`  `experiment07_safe_recovery_innovation/recovery/official_weights/cta_gan/discriminator_official.pth`
- `e50e461f2b73d347dd22a0a93e6e416f5d629d0d2879fa7ffcf1c93171232059`  `experiment07_safe_recovery_innovation/recovery/official_weights/cta_gan/generator_official.pth`
- `b84982739bf05684e1ad3f45d4663b1a8790d6964180b840ccfcaf23247d9ed0`  `experiment07_safe_recovery_innovation/recovery/official_weights/cta_gan/registration_official.pth`
- `973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47`  `experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors`
- `1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac`  `experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth`
- `3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270`  `experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth`
- `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521`  `experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt`
- `8cd375c2fed8c44301b3039ce264f2d69ea29dc3c12399d52228575d5c39e839`  `experiment07_safe_recovery_innovation/runs/G2_madunet/training/best.pt`
- `8cd375c2fed8c44301b3039ce264f2d69ea29dc3c12399d52228575d5c39e839`  `experiment07_safe_recovery_innovation/runs/G2_madunet/training/best_pre_resume_epoch1.pt`
- `20b85bda62f8117595b6d4b8e8cff18ca72220ec18ee7d39d21417e766ad3379`  `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan/best.pt`
- `7d0636f87185c3ada67a55e674a5eca537ea6f60d17e07ebcc6b156c7356a672`  `experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`
- `6ff44a75be233b0a67a50b5065c4d6d54d17e24a4224fdae73be31eb612d92b0`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers/fusion_central/best.pt`
- `dd708e06eb8fb3719b9858f3affd6aafe56bad9016120e0554790003f6f36e7a`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers/fusion_mil/best.pt`
- `c7377ea4103caf2c7ddfc1b71d6fd374a72c5ae9890162fc9e2d99a6c01e89b1`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers/fusion_mil_robust/best.pt`
- `96dd48b1675a76cef9d51198ebe9cd1e6e6777801c04950adfbed7d555342f2a`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers/ncct_central/best.pt`
- `8251fb98bf74273ddd1b7eb4751955caa814a035e40a6384adc7e5a03fcb8ee2`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers/scta_mil/best.pt`
- `65ce2486a6c1d8037d3d3508c1a1276cfbbd63572663865826faa92ea13fffa4`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers_g4/fusion_mil_robust/best.pt`
- `c03b152d8c59a4c159892a06bb881281379a217a98e7365b1501a5e33626f6a2`  `experiment07_safe_recovery_innovation/runs/G5_diagnosis/classifiers_g4b/fusion_mil_robust/best.pt`
- `4dfc924ba5e99432dac2b59d2d97fd547547a9eab9c824f75b9f9b1a28ed8560`  `experiment08_aorta_fidelity_robust_diagnosis/final_selection/system_config.json`
- `7201eafa02bac4b915f5c5cffafebc8295f850f3be3aebc0cfa98dea2e6f7723`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/A_G1/best.pt`
- `d903ecda80b46929cabe066a55a538f5a79fa83fe4aeac9c689f4142bcbd1b25`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/B_G4A/best.pt`
- `df7610ac744ebf0ef927cb68b4d6d5259a2373c06d57607bdf428fea53e947f7`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/C_G4B/best.pt`
- `abea1e922291d0af95fb0dab2fabe968ce466063c4e8d7faee31b89818b34ee0`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt`
- `4607ff90e80bba729c1b4f7ff06dc25abf7af4db3a39b33a0c8e5a4aa38b8402`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/B/best.pt`
- `ac55f7f0e7522726c8849b790c5ff1b76e6e70b69421be339ee62cc96a5ef9b6`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/classifier_G3A/best.pt`
- `2cef77126fb8d3bc354c00d03a8d1d2d0c8ff5b18c8f8bdc542123ccc1ecb64d`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G4_local_global/fusion_C/best.pt`
- `cc597c14e91c466ca344b35e6ad30468dc4c426b1ec57857a4519c49d802449e`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G4_local_global/fusion_C_final/best.pt`
- `2cae17b8861fe398ac95ccf20cb0630a203393c141618912ae0e6ae5a06fde87`  `experiment08_aorta_fidelity_robust_diagnosis/runs/G6_final/Dev198_G4B/best.pt`
- `88158980914b010cd1ca52bf4e2fde82e043d3c0e590cd79bc4cabb551e31a92`  `experiment09_aorta_refinement_ensemble/final_selection/system_config.json`
- `4eb5735d9c4cb582dae83cdfbf56b6cac6e01468dde3b17a5af01e3db71d9c62`  `experiment09_aorta_refinement_ensemble/final_selection/system_config_3seed_ensemble.json`
- `e522bc9822095f2cb011b37844188ff89aa2ea9cc5063e81913a8d2f3f682256`  `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-A/best.pt`
- `f22a365aa6e38193b1f076c7e7e551172f5a3fbf038061aba9f6d903a5cb4bc8`  `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-B/best.pt`
- `5acf9f7b9e449cf699b63f45ed4af06b8cd72c8cb882cf083409256291a29535`  `experiment09_aorta_refinement_ensemble/runs/G2_generator_refinement/G2-C/best.pt`
- `45ca4efbf65e7bdaad6d33dc56fdb712829151a1636c2f2e8081decc7c979861`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed1208/best.pt`
- `5554eb624977d226e55e8c3df0f5f16031531f5d28a15e50eb64be1ca29fd1cc`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed2026/best.pt`
- `c01b9c19593ef9dd187ddfc4d93eb892ccdf1b289696836c095ef84f4dfbe63d`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/G2C-seed503/best.pt`
- `87db2255b897f137aa5b9e368fbe31e0a0ccca03b2481b9922560cb7699f149c`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed1208/best.pt`
- `ee202014bd74bf9f910edd629675f2459f75f5a6a3516f52ca5007b41028b85f`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed2026/best.pt`
- `8a29caeb070d4ca2cfcf78ac1ae912b9965608d6a56a1fd16cf4134ab379ccfa`  `experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt`
- `63af0c4d2afab572b5227cdaac21b27f46d45d7c7ed7287b016d891f3e83bb8c`  `experiment09_aorta_refinement_ensemble/runs/G4_training_budget/Dev198_750/best.pt`
- `f7feca55c0ef1fa78e8596c2a4abf15136cbbe4b858057a7f7fdeb1900d21d52`  `experiment09_aorta_refinement_ensemble/runs/G4_training_budget/Train158_600/best.pt`
- `1f1afb3c674d69ff5808c44453e64f9d23f6e042435def4481c5dd9e5863cf08`  `experiment09_aorta_refinement_ensemble/runs/G5_multiwindow/G5-B/best.pt`
- `99ed09d81bad6313865a50e595900b4be2024cc256a05a32043e66728a48ef57`  `experiment10_v5_cross_generator_joint_optimization/final_selection/system_A_independent.json`
- `17757a391764e69a7cf5753806f8b264c1340548c6d60c7800c2a53fc0f1181d`  `experiment10_v5_cross_generator_joint_optimization/final_selection/system_B_shared.json`
- `9b238e570ca96a2bab46b762069d2f5d7684f8f26114fcbce3759f63e3f5b915`  `experiment10_v5_cross_generator_joint_optimization/final_selection/system_C_historical.json`
- `492a5c07e7d02a9f96effe2bb21d017a25151ead00df025f6fa453cc0e8b8603`  `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed1208/best.pt`
- `a0f03ca61d466290fadb79602bf8e4c9ed04171e0ae06a8b4ce7bb7906b18597`  `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed2026/best.pt`
- `3912315a506d3e33fe285c3e851418cba3fc337c86fa5b189abebef2b6371353`  `experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed503/best.pt`
- `df9d3eb76a729794ee4dba2a04c09abf368dc3593ab6fb36cea91d590cc71b98`  `experiment10_v5_cross_generator_joint_optimization/runs/G5_Dev198_600/best.pt`
- `21c0c82288e52b48bfa2390f511499285e956f8a7ec3b9aa35eab84b99f2244b`  `experiment10_v5_cross_generator_joint_optimization/runs/G5_aorta_delta/train_seed503/best.pt`
- `ba119816e08ed7abbbca6495dbea33994a786c0624f14817d5e573ba35fce3cb`  `experiment10_v5_cross_generator_joint_optimization/runs/G5_aorta_delta/train_seed503/candidate_0600.pt`
- `fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263`  `experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt`
- `35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce`  `experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_improved_v2/generator_best.pt`
- `a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233`  `experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_structure_v4/generator_blend.pt`

清理开始时容器 cgroup 内存为 167.858 GiB，E11 正式资源记录另见本实验运行记录。
