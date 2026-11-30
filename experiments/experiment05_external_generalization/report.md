# 实验05：外部泛化、密集 sCTA 生成与诊断验证

更新时间：2026-12-01 UTC。本文档对应已经完成的 G0-G5 运行，不把 test 结果用于模型选择。

## 1. 目标、数据边界和评价协议

目标是建立只读取 NCCT 的推理系统，生成 synthetic CTA，并输出患者级主动脉夹层概率。训练和开发使用 train160、val40。G0 发现 train 中 `CT202202080242` 和 `CT202208040959` 的 plain/enhance 文件分别为完全相同文件，二者从训练、阈值和模型选择中排除，因此正式开发队列为 198 例，其中 train158、val40。test200 在预测文件冻结前不读取 enhance 和 label，也不参与拟合、checkpoint 选择、阈值选择、损失权重、超参数或结构选择。

生成评价沿用 E03/E04 统一协议。影像转 canonical RAS，HU clip 为 `[-1000,3000]`，PSNR data range 为 4000，SSIM 为 `7x7x7` 局部 3D SSIM，按病例等权平均，真实 enhance CTA 作为 GT。主动脉 proxy ROI 是中央 120 mm 的几何框，不是 ground-truth 分割。分类评价为患者级，主结果使用固定阈值 0.5，开发 OOF Youden 阈值单独报告。官方页面链接为 [ISICDM 2026 Challenge 4](https://www.imagecomputing.org/isicdm2026/#/Challenge/Four)，截至 2026-11-30 未能从公开页面核验详细提交 schema、官方指标实现、综合权重和本地 test 文件是否与官方盲测完全相同。

## 2. G0 数据审计

运行代码为 `code/audit.py`，结果为 `runs/G0_audit/audit.json` 和 `runs/G0_audit/report.md`。

| split | 病例 | 合格 plain/enhance 配对 | z 间距均值/中位数 mm | z>=2.5 mm | SI 覆盖中位数 mm | 体素数中位数 |
|---|---:|---:|---:|---:|---:|---:|
| train | 160 | 158 | 0.5525 / 0.4500 | 0 | 358.4 | 196,739,072 |
| val | 40 | 40 | 0.6387 / 0.5000 | 1 | 357.2 | 177,471,488 |
| test | 200 | 200 | 1.5764 / 1.2500 | 53 | 357.8 | 77,987,840 |

800 个 NIfTI 全部可读取，固定后缀解析病例 ID 后与 CSV、Excel 一一对应。每对 shape、affine、direction、spacing、slope/intercept 一致，无 NaN/Inf，train、val、test 的 patient_group 无交集。train/val 均为广西病例。设备分布为 train Philips96、SIEMENS39、TOSHIBA25，val Philips21、SIEMENS10、TOSHIBA9，test GE88、SIEMENS45、Philips33、TOSHIBA32、NMS1、UIH1。test 包含 9 家医院，train/val 只有广西医院。test z 间距明显更厚，且出现 train 没有的 GE 设备。test 体素数中位数约为 train 的 40%，SI 覆盖中位数接近，说明主要差异来自层数和 z 采样。全量审计未发现需要停止相关病例推理的几何错误。

## 3. G1_Dense_NativeRes_CTAGAN

执行设备为 PPU0。沿用 Radiology 2023 CTA-GAN 的 Generator、Discriminator、registration、smoothness、direct reconstruction 和 focus weighted L1。以 E03 G2-B `best_slice.pt` 初始化，`slice_step=16`，每病例均衡采样 48 片，加入同步平移、翻转和配对强度扰动，BF16 AMP，训练 12 epoch。G1-A 不重训，仅比较高频残差恢复。G1-B 继续训练并比较直接恢复与残差恢复。40 例 val 均用完整体积评价。

| 候选 | MAE | PSNR | SSIM | proxy MAE | 判定 |
|---|---:|---:|---:|---:|---|
| E03 G2-B 直接恢复 | 68.3739 | 27.5245 | 0.815706 | 96.3598 | 基线 |
| G1-A 残差恢复 | 69.8595 | 27.2618 | 0.809970 | 98.3406 | NO_GO |
| G1-B 密集训练直接恢复 | 67.5910 | 27.6266 | 0.820050 | 94.7318 | GO |
| G1-B 密集训练残差恢复 | 69.0836 | 27.3668 | 0.814046 | 96.8548 | NO_GO |

G1-B 相对 E03 G2-B 的 MAE 降低 0.7829 HU，配对 bootstrap 95% CI 为 0.3054 至 1.2901 HU，PSNR 增加 0.1020 dB，SSIM 增加 0.004344。G1-A 相对直接恢复 MAE 增加 1.4855 HU，残差路径停止。Best 权重为 `runs/G1_dense_ctagan/best.pt`，SHA256 为 `25eeb8f69ebdacbdc27639ae449023843dd18286ba5c43382ce8bab00bd1f6e5`。训练耗时 3633.14 秒，峰值 7.47 GiB，完整 val 评价墙钟 665.20 秒。

## 4. G2_DomainRobust_FlexiCT

执行设备为 PPU1，并按折与 PPU0 并行。复用官方 FlexiCT-3D 主干，sCTA-only 使用 `SctaClassifier`，融合使用共享编码器、轻量 gated delta 分支和 `delta=sCTA-NCCT`。增强包括基于物理 spacing 的 z 重采样、抗混叠平均池化、低通模糊、HU 扰动、噪声，以及双模态严格同步的空间变换。先完成两个固定折 pilot，未触发预设的下降停止规则，再完成五折。每折分类器重新初始化，五折病例为 158 例，排除上述两个重复配对。

| 模型 | n | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | LogLoss | ECE | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G2-A sCTA-only | 158 | 0.8995 | 0.8896 | 0.8291 | 0.8205 | 0.8375 | 0.8258 | 0.1567 | 1.0367 | 0.1571 | 67/13/14/64 |
| G2-B NCCT+sCTA | 158 | 0.9085 | 0.8981 | 0.8418 | 0.8462 | 0.8375 | 0.8408 | 0.1489 | 1.1373 | 0.1460 | 67/13/12/66 |
| E04 R0 NCCT-only | 158 | 0.8868 | 0.8850 | 0.8038 | 0.8590 | 0.7500 | 0.8121 | 0.1608 | 0.6269 | 0.1316 | 60/20/11/67 |
| E04 R1 sCTA-only | 158 | 0.8655 | 0.8675 | 0.7911 | 0.8462 | 0.7375 | 0.8000 | 0.1822 | 0.7932 | 0.1670 | 59/21/12/66 |
| E04 R2 NCCT+sCTA | 158 | 0.8853 | 0.8788 | 0.8228 | 0.8590 | 0.7875 | 0.8272 | 0.1561 | 0.8918 | 0.1514 | 63/17/11/67 |

G2-B 相对匹配 E04 R2 的 AUROC 增加 0.0232，配对 bootstrap CI 为 -0.0023 至 0.0508。G2-A 相对 E04 R1 增加 0.0340。开发 OOF 得到的融合阈值为 0.812048，不能视为 test 选阈值。分类器 checkpoint、每折预测、设备和 spacing 分层结果见 `runs/G2_domain_flexict/`。五折分类训练单折约 662 至 698 秒，sCTA-only 单折约 217 至 228 秒，已记录在各折 metrics JSON。G2 的完整 OOF 结果为 GO，作为 G5 分类器来源。

## 5. G3_AortaFocused_Generation

执行了少量主动脉定位可行性核查，并检查 TotalSegmentator 官方代码和资源。当前服务器没有可复现的模型权重，现有数据也没有可靠 voxel mask。没有读取 test enhance 或 test label，没有使用不可靠 mask 训练 ROI loss。结果为 NO_GO，原因记录在 `runs/G3_aorta_generation/decision.json`。不保留大规模无效 ROI 权重。

## 6. G4_Generator_Diagnosis_OOF

按实验03固定的五折病例划分，在 158 个合格开发病例上做两阶段折外评价。每折 outer-test 只提供 NCCT，生成器只用 outer-train 的配对病例适配 8 epoch，分类器每折重新初始化，分类器 outer-test 不用于 checkpoint 或阈值。G4 生成训练在 PPU0、PPU1 按 fold 并行，单折约 510 至 555 秒，融合分类单折约 663 至 690 秒，峰值显存约 8.36 GiB，sCTA-only 峰值约 5.14 GiB。

| 模型 | n | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | LogLoss | ECE | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G4-C1 sCTA-only | 158 | 0.8804 | 0.8660 | 0.8038 | 0.7949 | 0.8125 | 0.8000 | 0.1801 | 1.2222 | 0.1862 | NO_GO 作为 G5 分类器 |
| G4-C2 NCCT+sCTA | 158 | 0.8869 | 0.8713 | 0.8354 | 0.8333 | 0.8375 | 0.8333 | 0.1502 | 1.3224 | 0.1623 | NO_GO 作为 G5 分类器 |
| E04 R2 NCCT+sCTA | 158 | 0.8853 | 0.8788 | 0.8228 | 0.8590 | 0.7875 | 0.8272 | 0.1561 | 0.8918 | 0.1514 | 参考 |

G4-C2 相对 E04 R2 的 AUROC 差为 +0.0017，bootstrap CI 为 -0.0230 至 0.0257。它相对 G2-B 低 0.0216，因此 G4 未取代 G2-B。官方 CTA-GAN 初始化权重的患者级预训练清单不可核验，G4 能保证 outer-test 不进入本轮适配，但不能证明公开初始化完全没有患者重叠，报告保留该谱系限制。

## 7. G5_Final_External_Test

G4 选择结果冻结后，使用 198 个开发病例按固定配置训练最终模型。生成器从 G1-B best 继续固定 4 epoch，分类器使用 G2-B 的 DeltaFusionClassifier 固定 20 epoch，另训练 sCTA-only fallback。生成器权重为 `final_selection/weights/generator_final.pt`，分类器权重为 `final_selection/weights/classifier_fusion_final.pt`，fallback 为 `final_selection/weights/classifier_scta_fallback.pt`。冻结配置为 `final_selection/frozen_config.json`，SHA256 为 `6c9cfad1177af49e6481644d93ce90f64bf60a41252e395536eae89d289d708d`。

正式入口 `final_selection/infer_ncct_only.py` 只枚举 `训练验证/test/plain/*_plain_0000.nii.gz`，生成 sCTA 后输出融合概率。为保证跨批次确定性，冻结前做了 batch24、batch1、双 PPU 和单病例复核，发现生成器 slice batch 对数值有影响，因此最终固定 batch1。两卡各处理 100 例，PPU0 用时 1003.20 秒，PPU1 用时 926.23 秒，峰值显存均为 1.14 GiB。最终 predictions CSV 固定后，独立评价程序才读取 test/enhance 和 label。

### 外部 test 评价

200 例全部有有限概率和对应 sCTA。test 生成质量为 MAE 68.6401 HU、PSNR 27.3903 dB、SSIM 0.823811，proxy MAE 86.7768 HU、proxy PSNR 28.6968 dB、proxy SSIM 0.692807。固定阈值 0.5 的分类结果为 AUROC 0.89645，AUPRC 0.88098，ACC 0.815，SEN 0.790，SPE 0.840，F1 0.8103，Brier 0.16972，LogLoss 1.49032，ECE 0.16746，TN/FP/FN/TP 为 84/16/21/79，AUROC bootstrap 95% CI 为 0.84932 至 0.93821。开发 OOF 阈值 0.812048 仅作补充时得到 ACC 0.820、SEN 0.770、SPE 0.870，不能据此声称 test 校准。

外部分层显示 GE n=88 的 AUROC 0.8388，SIEMENS n=45 为 0.8502，Philips n=33 为 0.9722，TOSHIBA n=32 为 0.9885。按 z spacing，`<0.8` mm n=36 的 AUROC 为 0.9965，`0.8-<1.5` mm n=110 为 0.8410，`1.5-<2.5` mm n=1 记 N/A，`>=2.5` mm n=53 为 0.9085。医院分层中福建协和 n=55 的 AUROC 为 0.6829，清远 n=33 为 0.8478，广东人民 n=36 为 1.0000，其余小样本组只作描述。完整分层表和每例生成指标在 `runs/G5_final_external/external_metrics.json` 与 `per_case.csv`。

## 8. G0-G5 统一结果表

| 实验组 | 方法 | 数据集 | n | MAE | PSNR | SSIM | AUROC | ACC | SEN | SPE | F1 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G0 | 配对、几何、强度和域偏移审计 | train/val/test | 400 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_LIMITATIONS |
| G1 | E03 G2-B 密集直接恢复 | val | 40 | 67.5910 | 27.6266 | 0.820050 | N/A | N/A | N/A | N/A | N/A | GO |
| G1-A | 高频残差恢复 | val | 40 | 69.8595 | 27.2618 | 0.809970 | N/A | N/A | N/A | N/A | N/A | NO_GO |
| G2-A | FlexiCT sCTA-only 域增强 | OOF | 158 | N/A | N/A | N/A | 0.8995 | 0.8291 | 0.8205 | 0.8375 | 0.8258 | GO |
| G2-B | FlexiCT NCCT+sCTA DeltaFusion 域增强 | OOF | 158 | N/A | N/A | N/A | 0.9085 | 0.8418 | 0.8462 | 0.8375 | 0.8408 | GO，进入 G5 |
| G3 | 主动脉 ROI 自动 mask 与加权生成 | 开发可行性 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NO_GO |
| G4-C1 | 折内适配生成器加 sCTA-only | OOF | 158 | N/A | N/A | N/A | 0.8804 | 0.8038 | 0.7949 | 0.8125 | 0.8000 | NO_GO 作为最终分类器 |
| G4-C2 | 折内适配生成器加 NCCT+sCTA | OOF | 158 | N/A | N/A | N/A | 0.8869 | 0.8354 | 0.8333 | 0.8375 | 0.8333 | NO_GO 作为最终分类器 |
| G5 | 冻结 G1-B 生成加 G2-B 融合分类 | test 外部评价 | 200 | 68.6401 | 27.3903 | 0.823811 | 0.8965 | 0.8150 | 0.7900 | 0.8400 | 0.8103 | COMPLETE_WITH_LIMITATIONS |

## 9. 与实验02、03、04的比较

生成方面，E02 Identity 为 71.1176/27.1004/0.802015，E03 G2-B 为 68.3740/27.5245/0.815706，E04 G2-C 为 68.3531/27.5276/0.815752。G1-B val 为 67.5910/27.6266/0.820050，相对 E03 G2-B 的 MAE、PSNR、SSIM 改善分别为 0.7829 HU、0.1020 dB、0.004344。G5 test 的 MAE 比 E03 val 高 1.0491 HU，PSNR 低 0.1343 dB，SSIM 高 0.008105，说明外部域差异不能用开发集单点指标替代。

分类方面，E03 NCCT-only 五折 AUROC 为 0.8893，E04 R1 sCTA-only 为 0.8683，E04 R2 NCCT+sCTA 为 0.8880。G2-A 为 0.8995，较 E04 R1 增加 0.0340。G2-B 为 0.9085，较 E04 R2 增加 0.0232，较匹配 E04 R0 增加 0.0217，均为开发 OOF 改善。G4-C2 为 0.8869，未超过 G2-B。最终冻结系统在 test 的 AUROC 为 0.89645，较 G2-B OOF 低 0.0120，较 E04 R2 同病例 OOF 高 0.0112。外部 GE 和福建协和子组明显低于整体，域鲁棒性仍有限。

## 10. 最佳模型和最终比赛系统

最佳生成器为 `final_selection/weights/generator_final.pt`，SHA256 为 `c2fb7b13eb6efbe6cd3680f583b2ef7cc94e368ca93b12f3249cd8b0134dda7b`。其 G1-B 开发 val 指标为 MAE 67.5910、PSNR 27.6266、SSIM 0.820050，正式 test 指标为 MAE 68.6401、PSNR 27.3903、SSIM 0.823811。

最佳分类器为 `final_selection/weights/classifier_fusion_final.pt`，SHA256 为 `1f227866b2018ec5b6cbb4903aa54bbc0e37673cd9d9e58f67c43ee2f7081ece`。G2-B 五折 OOF 指标为 AUROC 0.9085、ACC 0.8418、SEN 0.8462、SPE 0.8375、F1 0.8408。其外部 test 指标为 AUROC 0.89645、ACC 0.815、SEN 0.790、SPE 0.840、F1 0.8103。sCTA-only fallback 为 `final_selection/weights/classifier_scta_fallback.pt`，SHA256 为 `4250752f11c8910285de1c30d5e5c9dd0cab43f2dfffc2f01f9b377562d03e85`。

最终流程是 `单个 NCCT NIfTI -> canonical RAS/HU clip -> CTA-GAN G1-B -> 完整 sCTA -> NCCT 与 sCTA 同步 FlexiCT 预处理 -> DeltaFusionClassifier -> 概率和固定阈值结果`。入口不读取 test/enhance、label、医院或设备编码。

## 11. 提交产物和限制

提交目录为 `final_selection/submission/scta/`，包含 200 个 synthetic CTA 和 `predictions.csv`。CSV 有 200 个唯一病例 ID，所有状态为 COMPLETE，概率均在 `[0,1]`，SHA256 为 `5dfa4232dc3bbb884ca0b587063ce576241f85b7c62b9f0b9276e0c852c8c97c`。双 PPU 同病例 sCTA 最大绝对差和概率差均为 0，单病例和批量入口一致，输出重读后 shape、affine、有限值和 HU 范围检查通过。`final_selection/frozen_config.json` 的 SHA256 为 `6c9cfad1177af49e6481644d93ce90f64bf60a41252e395536eae89d289d708d`。

官方提交 schema 未公开核验，当前产物状态是 `OFFICIAL_SCHEMA_UNVERIFIED`，不能声称已经通过官方上传检查。G4 的 CTA-GAN 初始化患者谱系不可核验。G3 没有可靠主动脉 mask，未实施 ROI 训练。test 是本地独立冻结后评价集，文件身份与官方盲测身份仍待组委会确认。外部结果已经读取 test enhance 和 label，之后没有重新训练、调阈值或改结构。

## 12. 复现和文件索引

- 审计：`runs/G0_audit/audit.json`、`runs/G0_audit/report.md`
- G1：`runs/G1_dense_ctagan/training.json`、`selection.json`、`check_epoch12/metrics.json`
- G2：`runs/G2_domain_flexict/oof_summary.json`、`oof_predictions_*.csv`
- G3：`runs/G3_aorta_generation/decision.json`
- G4：`runs/G4_fold_safe_cv/oof_summary.json`、`oof_comparison.csv`
- G5：`runs/G5_final_external/external_metrics.json`、`per_case.csv`
- 冻结配置与推理：`final_selection/frozen_config.json`、`infer_ncct_only.py`、`verify_inference_consistency.py`

实验目录没有上传原始 NIfTI、合成 CTA 大文件、模型 checkpoint、巨型缓存或嵌套 Git 仓库。可重建缓存留在服务器，最终权重和提交产物保留在本机。
