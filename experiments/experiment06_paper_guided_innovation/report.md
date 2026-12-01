# ISICDM 2026 Challenge 4 实验06

## STATUS

**PARTIAL**

实验目的：在统一的 batch=1、RAS 和 HU 协议下，引入 CTA-GAN、AortaDiff、PIAD、FlexiCT 和 CTA 教师蒸馏的真实代码或明确适配，改善 NCCT 到 synthetic CTA 及主动脉夹层预测，并保留可运行的 NCCT-only 系统。

实验结论：E06 的 contrast-aware CTA-GAN 4 epoch 适配在 val40 上超过 E05 G1-B 的生成指标，但新的折外分类 pilot 没有提供替换 E05 G2-B 的证据，因此冻结的比赛系统仍为 E05 G1-B 生成器加 E05 G2-B DeltaFusion 分类器，AortaDiff、PIAD 和教师蒸馏暂不进入正式系统。

## 数据边界与统一协议

本轮只把 train/val 的 158/40 个有效配对病例用于开发，排除 `CT202202080242` 和 `CT202208040959`。固定五折清单复用实验03，患者 ID 没有重新随机划分。所有生成缓存、验证和 NCCT-only 推理均使用 slice batch=1。正式推理入口只读取 NCCT。test/plain 仅在冻结后用于候选推理文件生成，本轮不读取 test/enhance 和 test label，也不据此调参。

可复用的 native、classifier 和折外缓存位于实验目录的 `.cache/`，缓存元数据带有 fingerprint 和 SHA256，内容范围仅覆盖开发病例。test NIfTI 不写入训练缓存。

生成评价使用 canonical RAS、HU clip `[-1000,3000]`、PSNR fixed range 4000、`7x7x7` 3D SSIM 和病例等权平均，同时保留未裁剪 HU MAE。分类主阈值为 0.5，并报告 AUROC、AUPRC、ACC、SEN、SPE、F1、Brier、LogLoss、ECE 和混淆矩阵。

## G0 基础修复与主动脉伪标签

`code/audit_dev.py` 基于 E05 字节级审计建立了 E06 train/val 审计，范围记录为 `test_read=false`。HU 审计见 `runs/G0_foundation/hu_range_clipping_audit.json`。开发病例合计 35,134,373,888 个体素。plain 的 HU 范围为 -2537 至 4860，`<=-1000` 比例 0.252560，`>3000` 比例 0.00000982。enhance 的范围为 -3106 至 8380，`<=-1000` 比例 0.251455，`>3000` 比例 0.00001683。边界值是数据的真实分布，不在评价中删去。

使用 TotalSegmentator 官方源码和 Task291 权重在 20 个 train/val 样例运行 aorta 分割。20/20 mask 非空，体素数 696,578 至 2,493,712，canonical shape 和 affine 与对应 NCCT、CTA 全部一致。`mask_geometry_qc.json` 显示 18/20 例 z 向连续，2 例各有单层间隙，因此它们只作为部分可用的主动脉伪标签候选，未被强制用于全体 ROI loss。普通 aorta mask 没有被解释为真假腔标签。

历史问题已在 E06 代码中修复。NCCT 和 sCTA 先同步做空间、层厚、强度和噪声变换，再计算 `delta=sCTA-NCCT`。DataLoader 使用 `persistent_workers=False`，每个 epoch 更新确定性种子。NIfTI 读取统一 canonical RAS，保存时恢复原 shape、affine、qform 和 sform。`code/contract_checks.py` 已真实通过同步 delta 和 NIfTI 几何检查。

## G0—G5 统一结果表

| 实验组 | 论文基座与具体做法 | 输入 | 数据划分与样本量 | MAE | PSNR | SSIM | AUROC | ACC | SEN | SPE | F1 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G0 | 数据审计、batch=1 协议修复、TotalSegmentator aorta 伪标签质检 | NCCT/CTA 开发配对 | train/val，158/40，mask 质检20 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_LIMITATIONS |
| G1 | CTA-GAN 官方模块，加入增强差异加权监督和同步配对增强 | NCCT → sCTA | val40，训练158，4 epoch | 67.2611 | 27.6615 | 0.821483 | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_LIMITATIONS，未替换正式系统 |
| G2 | AortaDiff 官方 UNet 与 Gaussian diffusion，AortaDiff-ADAPTED 单病例前反向 pilot | NCCT → CTA | 1 个 train 病例、1 个切片 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | PILOT_COMPLETE，未完成体积评价 |
| G3 | PIAD 官方 `UNetClassifier`，PIAD-ADAPTED，CFD 与真假腔分支禁用 | NCCT → 患者标签 | 1 个 train 病例、1 次更新 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | PILOT_COMPLETE，未完成联合训练 |
| G4 | 官方 FlexiCT-3D，真实 CTA teacher、NCCT+sCTA student、KD 与 feature loss | NCCT+sCTA，训练阶段 teacher 看真实 CTA | G1 折内生成器、固定 fold1/2，held63，4+4 epoch | N/A | N/A | N/A | 0.6527 | 0.5873 | 0.5484 | 0.6250 | 0.5667 | NO_GO，teacher-KD pilot |
| G5 | 冻结 E05 G1-B + E05 G2-B，NCCT-only 正式入口 | NCCT only | 冻结配置，正式候选待 schema 核验 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_LIMITATIONS |

G4 主结果来自 G1 outer-train-only 生成器的折外 sCTA，完整 R0–R3 指标和配对 bootstrap 见 `runs/G1_fold_safe_cv_kd/pooled_two_fold_metrics.json`。held63 上 NCCT-only AUROC 0.7056，sCTA-only 0.7147，NCCT+sCTA 0.7127，teacher-KD 0.6527。NCCT+sCTA 相对 NCCT-only 的 AUROC 差为 +0.0071，95% CI [-0.0284, 0.0465]。KD 相对融合差值为 -0.0600，95% CI [-0.1908, 0.0675]。病例数仅 63 且只完成固定 fold1/2 的四 epoch pilot，不支持宣称 sCTA 提高诊断性能，也不支持将 KD 加入最终系统。

另完成一组以 E05 折内生成缓存训练的 FlexiCT teacher-KD pilot，指标单独保留在 `runs/G4_cta_teacher_kd/pooled_two_fold_metrics.json`。该组不是 G1 新生成器的匹配比较，不能与主结果混写。

用 E06 两个 outer-train-only 生成器得到的新 sCTA 做的独立 63 例 pilot 为 NCCT-only 0.7056、sCTA-only 0.7147、NCCT+sCTA 0.7127。sCTA-only 与 NCCT-only 的配对 AUROC 差 +0.0091，95% CI [-0.0946, 0.1105]。它还没有接近 E05 完整五折 G2-B 的 0.9085，不过这是不同样本量的短程两折 pilot，不能直接作为性能退化的结论，也不支持把旧分类器直接套在新生成器上。

## G1 生成器结果

PPU0 使用 E05 G1-B 权重初始化，train158、batch=8、BF16、4 epoch，训练 2,028.26 秒，峰值 2.66 GiB。统一 val40、batch=1 结果如下。

| 模型 | MAE | PSNR | SSIM | proxy MAE | 未裁剪 MAE | 未裁剪 PSNR |
|---|---:|---:|---:|---:|---:|---:|
| E03 G2-B reference | 68.3740 | 27.5245 | 0.815706 | 96.3596 | 117.7556 | 25.3615 |
| E05 G1-B | 67.5910 | 27.6266 | 0.820050 | 94.7318 | N/A | N/A |
| E06 G1 direct | 67.2611 | 27.6615 | 0.821483 | 94.0582 | 116.4901 | 25.4721 |

E06 相对 E03 的 paired delta 为 MAE -1.1130 HU，95% CI [-1.6147,-0.6115]，PSNR +0.1369 dB，SSIM +0.005778。相对 E05 G1-B 的同病例 paired delta 为 MAE -0.3300 HU，95% CI [-0.5491,-0.0919]，PSNR +0.0349 dB，SSIM +0.001433。残差恢复为 MAE 68.8623、PSNR 27.3888、SSIM 0.815179，停止采用 direct 路径。

G1 的增强区域加权项使用真实 train 配对的 `CTA-NCCT` 强度差异，ROI 权重本轮为 0，因为 20 例伪标签质检不足以支持全体训练。该实现是基于 DiffCTA 机制的创新适配，不是 DiffCTA 官方源码复现。E06 新生成器虽然生成指标更好，但只有两个 outer-train-only 分类 pilot，未完成五折诊断重训，因此没有替换 G5 生成器。

主动脉 ROI 体素 MAE 的全 volume 补算曾在两张 PPU 上启动，但 PPU-SMI 显示进程持续为 0% PPU 利用率且仅占用约230 MiB，实际退化为 CPU 路径，已停止。报告不把未完成的 ROI 数值当作结果。当前可复用的 ROI 证据是 20 例 mask 的几何与 z 连续性 QC，以及统一评价中的中央 120 mm 几何代理指标。

## G2 AortaDiff-ADAPTED

源码来自 AortaDiff commit `3ef89ac1d2aaee6c2035f4bf0a2fa5e1b224bf4a`。官方 UNet 和 Gaussian diffusion 在 PPU1 进行了真实前向、反向和 checkpoint 保存，采用 cosine schedule、1000 steps，1 个开发病例的 256×256 轴向切片 loss 为 1.312868，耗时 2.24 秒。官方 lumen/thrombus 监督头禁用，没有伪造缺失标签。尚未完成 3D volume sampling、val40 MAE/PSNR/SSIM 或诊断对照，状态为 pilot，不能宣称复现 WACV 2026 完整结果。

## G3 PIAD-ADAPTED

源码来自 PIAD commit `9bef9eb789ec7c63b7631ced351c5bce2e73701f`。官方 `model/net.py::UNetClassifier` 在 PPU0 使用真实开发病例标签进行一次 3D 前向、反向和 checkpoint 保存，输入为 `[1,1,32,128,128]`，loss 0.433000，耗时 11.56 秒。CFD、真假腔分割和物理辅助监督全部禁用，没有伪造 CFD 或真假腔标签。尚未完成 PIAD 的联合生成—诊断训练，状态为 pilot，不能宣称复现 MICCAI 2024 完整结果。

## G4 CTA teacher distillation

源码使用官方 FlexiCT commit `fd74ac06a31813fe02805674e96f811e9b2a5c43`。每折 teacher 只读取 outer-train 的真实 CTA，held 病例没有进入 teacher cache。student 只读取 NCCT+sCTA，训练与验证的 domain augmentation 对 NCCT、sCTA、delta 同步。主结果使用 G1 outer-train-only 生成器，fold1/2 各完成 teacher4 epoch、student4 epoch，分别在 PPU0 和 PPU1 运行，teacher-KD checkpoint SHA256 见 `runs/G1_fold_safe_cv_kd/fold*/metrics.json`。R0、R1、R2、R3 的完整指标、Brier、LogLoss、ECE、TN/FP/FN/TP 和配对 bootstrap 位于 `runs/G1_fold_safe_cv_kd/pooled_two_fold_metrics.json`。以旧 E05 折内生成缓存复跑的次要结果仍保留在 `runs/G4_cta_teacher_kd/pooled_two_fold_metrics.json`。主结果中 KD 的 AUROC 和召回未形成稳定提升，因此 G4 NO_GO 作为最终分类器。

## 双 PPU 执行记录

| 任务 | 物理 PPU | 真实工作 | 训练或推理时间 | 峰值显存 |
|---|---:|---|---:|---:|
| G1 train158 dense CTA-GAN | PPU0 | 4 epoch，batch8，BF16 | 2028.26 s | 2.66 GiB |
| G4 teacher-KD fold1/2 | PPU1/PPU0 | 各 teacher4 + student4 epoch，分别评估旧 E05 sCTA 和新 G1 折内 sCTA | 约 288 s/折 | 约 3.1 GiB |
| G1 fold-safe generator fold1 | PPU0 | outer-train127，4 epoch | 约 300 s | 2.66 GiB |
| G1 fold-safe generator fold2 | PPU1 | outer-train126，4 epoch | 约 300 s | 2.66 GiB |
| G1 fold-safe classifier controls | PPU0/PPU1 | fold1/2 sCTA-only 与 fusion | 约 1 min/任务 | 3.06/4.17 GiB |
| G2 AortaDiff pilot | PPU1 | 官方 UNet 前反向 | 2.24 s | 记录于 pilot |
| G3 PIAD pilot | PPU0 | 官方分类器前反向 | 11.56 s | 记录于 pilot |

双卡进程通过 `CUDA_VISIBLE_DEVICES=0/1` 指定，进程内 `cuda:0` 代表对应物理 PPU。无意义的显存填充没有使用。

## 最终选择与推理

当前开发集生成候选的最佳指标为 E06 `runs/G1_dense_ctagan/best.pt`，SHA256 `fea40b8bfaacd01fb05c8309e4102ecc5e92ba04b78a9c5b1a2891bc3b2c312e`。当前最佳诊断仍是实验05 G2-B NCCT+sCTA DeltaFusion，158 例完整五折 OOF AUROC 0.9085、ACC 0.8418、SEN 0.8462、SPE 0.8375、F1 0.8408。当前最佳完整比赛系统保留实验05已验证配对，因为 E06 新生成器尚未完成相同五折分类重训。

冻结配置为 `final_selection/frozen_config.json`。正式入口为 `final_selection/infer_ncct_only.py`，支持单病例 `--input-file` 与双 PPU batch shard，输入只需 NCCT，输出 synthetic CTA NIfTI、患者级概率和固定阈值 0.5 的 predicted label。冻结 checkpoint 如下。

- generator `final_selection/weights/generator_final.pt`，SHA256 `c2fb7b13eb6efbe6cd3680f583b2ef7cc94e368ca93b12f3249cd8b0134dda7b`
- fusion classifier `final_selection/weights/classifier_fusion_final.pt`，SHA256 `1f227866b2018ec5b6cbb4903aa54bbc0e37673cd9d9e58f67c43ee2f7081ece`
- sCTA-only fallback `final_selection/weights/classifier_scta_fallback.pt`，SHA256 `4250752f11c8910285de1c30d5e5c9dd0cab43f2dfffc2f01f9b377562d03e85`

E05 的 NCCT-only 候选推理已在冻结配置下对 test/plain 200 例完成，生成 200 个 sCTA 和 200 行患者概率，见 `final_selection/submission/scta/`。两卡输出各处理100例，PPU0 用时1005.83秒、PPU1用时931.28秒，峰值显存均约1.14 GiB。完整性复核为200个唯一ID、200个NIfTI、shape/affine不匹配0例、非有限体素0个，概率范围约 `1.0e-12–1.0`。`predictions.csv` SHA256 为 `38e1666621c6e8fec5658bbe203f7acaad98666a51b91174a42136780b5b9e92`。同一 train 单病例分别在两卡推理，概率差和 sCTA 最大绝对差均为0。该候选没有读取 test/enhance 或 test label，也未计算 test 诊断或生成指标。

官方提交 schema、官方指标实现和综合权重尚未从公开页面核实，冻结配置保留 `OFFICIAL_SCHEMA_UNVERIFIED`。E05 历史外部 test200 结果仍单独记录为 MAE 68.6401、PSNR 27.3903、SSIM 0.823811、AUROC 0.89645、ACC 0.815、SEN 0.790、SPE 0.840、F1 0.8103。本轮没有用这些历史外部数值选择 E06 模型，也没有在本轮重新读取 test enhance 或 label。

## 来源与限制

论文源码和 commit、许可证说明见 `vendor/SOURCES.md`，checkpoint SHA256 和 TotalSegmentator Task291 权重 SHA256 见 `runs/provenance.json`。CTA-GAN、AortaDiff、PIAD、FlexiCT 和 TotalSegmentator 的直接源码或模块关系均在该文件说明。DiffCTA 和 2026 年教师蒸馏论文没有被描述为官方源码复现。

主要未完成事项包括 AortaDiff 的完整 3D 生成评价、PIAD 的真实可用辅助监督、G4 五折 teacher-KD、E06 新生成器的五折分类重训和官方提交 schema 核验。若这些步骤不能在提交前完成，使用冻结的 E05 系统作为回退。
