# 实验 04：SCTA diagnostic optimization

日期：2026-11-30。状态：COMPLETE_WITH_LIMITATIONS。

## 一句话目的

在不把训练集 CTA 上游信息带入折外评价的前提下，审计生成 CTA、测试 sCTA 是否真正参与夹层诊断、评价全主动脉覆盖和边缘细化，并交付可由单个 NCCT 驱动的完整推理系统。

## 数据边界和官方协议

训练集 160 例、内部验证 40 例用于本实验。外部 test 影像不可读，test 标签和 test 元数据统计没有参与训练、调参、校准、选择或评价。官方生成指标的精确提交协议、六项指标权重、提交 schema 和推理限制仍未核实，因此本报告只使用已审计的 MAE、PSNR、SSIM、AUROC、Sensitivity、Specificity，并单独报告辅助指标。

CTA-GAN 的公开论文和官方代码记录在 [Radiology 论文](https://pubs.rsna.org/doi/10.1148/radiol.230681) 与 [官方仓库](https://github.com/ying-fu/CTA-GAN)。公开初始化权重没有患者级训练清单，所以 G1 的外部病例不重叠无法由本项目独立证明。

## G0 DATA_AND_METRIC_AUDIT

完成 400 个 train/val NIfTI 的逐文件审计。ID、patient_group、配对几何、shape、spacing、orientation、NIfTI 缩放、NaN/Inf 和强度检查通过。FlexiCT 中心裁剪容量 336 mm，metadata 主动脉跨度超过该容量的 train/val 例数为 110/160 和 26/40，触发 G2 门控。完整记录见 [`G0 audit`](runs/G0_audit/audit_full.json)。状态 COMPLETE。 既有 G1 cache 只有病例 ID 和生成器 SHA256，没有源数据、预处理或代码 fingerprint，因此当前只能作为本次运行的审计记录。

## G1 FOLD_SAFE_SCTA_DIAGNOSTIC_CV

固定实验 03 五折，五折合并 160 例 OOF。R0 为 E03 NCCT-only OOF，R1 为 sCTA-only，R2 为 NCCT+sCTA。每折生成器只用当前 128 例 outer-train 适配，outer-test CTA 未读取。结果为真实运行的一阶段折内适配，但不具备已证明的外部初始化病例谱系，也没有重复污染的 E02 checkpoint。状态 COMPLETE_WITH_LIMITATIONS。

| 模型 | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R0 NCCT-only | 0.8893 | 0.8902 | 0.8063 | 0.8625 | 0.7500 | 0.8166 | 0.1588 | 0.6190 | 0.1299 | 60/20/11/69 |
| R1 sCTA-only | 0.8683 | 0.8726 | 0.7938 | 0.8500 | 0.7375 | 0.8047 | 0.1799 | 0.7833 | 0.1649 | 59/21/12/68 |
| R2 NCCT+sCTA | 0.8880 | 0.8849 | 0.8250 | 0.8625 | 0.7875 | 0.8313 | 0.1542 | 0.8807 | 0.1495 | 63/17/11/69 |

R2-R0 原始 AUROC 差 `-0.00133`，配对 bootstrap 95% CI `[-0.02698,0.02374]`。R1-R0 为 `-0.02102`，R2-R1 为 `+0.01969`。R2 没有在严格本地折外结果上超过 R0。

## G2 FULL_AORTA_FUSION

G0 的覆盖信号满足预设门控。G2 在前两折 pilot 使用共享官方编码器和病例级 masked attention pooling。相对匹配 R2，fold1 AUROC `0.7969` 对 `0.8672`，fold2 `0.9063` 对 `0.9609`，Brier 两折均上升。按预注册停止规则停止剩余折，状态 NO_GO_AFTER_PILOT。

## G3 CTAGAN_EDGE_REFINEMENT

G2-C 是唯一新增候选，只加入固定权重边缘一致性损失。40 例 val 为 MAE `68.3531`、PSNR `27.5276`、SSIM `0.815752`。相对 G2-B 的差值为 `-0.02082 HU`、`+0.00304 dB`、`+0.0000462`，三项同时改善 18/40。没有可靠主动脉 mask，未报告真实 ROI 指标。状态 COMPLETE_WITH_LIMITATIONS，最终保留 G2-B。

## G4 FINAL_SELECTION_AND_INFERENCE

最终系统为 E03 G2-B 生成器加 E03 G4 NCCT+sCTA FusionClassifier。40 例完整 NCCT-only 入口评价为 AUROC `0.9975`、Sensitivity `0.9500`、Specificity `0.9500`，AUPRC `0.9976`、ACC `0.9500`、F1 `0.9500`、Brier `0.02050`、Log Loss `0.06319`、ECE `0.04626`，TN/FP/FN/TP=`19/1/1/19`。这是已使用过的内部验证集，不是外部测试。 新入口相对历史批量结果的逐病例概率最大差为 0.00511，来自 float32 sigmoid 数值路径修正，固定阈值预测和 AUROC 未改变。

单病例和 40 例批量入口均只输入 NCCT，内部生成并保存 sCTA，再把 NCCT 和 sCTA 同时送入分类器。物理 PPU0/PPU1 单病例输出概率一致，sCTA 梯度和受控扰动响应非零。状态 COMPLETE_WITH_LIMITATIONS，官方提交 schema 未核实。

## 生成候选统一结果

| Model | Split | MAE | PSNR | SSIM | ROI 指标 | Improved Cases | Status |
|---|---|---:|---:|---:|---|---|---|
| Identity NCCT | val40 | 71.1176 | 27.1004 | 0.802015 | 未报告 | N/A | COMPLETE |
| E02 CTA-GAN | val40 | 69.9392 | 27.3327 | 0.810692 | 未报告 | N/A | COMPLETE |
| E03 G2-B | val40 | 68.3740 | 27.5245 | 0.815706 | 未报告 | 基线 | SELECTED |
| E04 G2-C | val40 | 68.3531 | 27.5276 | 0.815752 | 未报告 | 24/22/27，三项 18/40 | NO_GO_REPLACEMENT |

## 设备分层

G1 五折 OOF 的设备数量为 Philips 96/63 阳性、Siemens 39/14、Toshiba 25/3。G1 R2 的 AUROC/SEN/SPE 分别为 Philips `0.8466/0.9365/0.6061`、Siemens `0.8857/0.6429/0.9200`、Toshiba `0.8939/0.3333/0.9091`。G4 40 例验证的设备数量为 Philips 21/15 阳性、Siemens 10/2、Toshiba 9/3，G4 AUROC/SEN/SPE 为 Philips `0.9889/0.9333/0.8333`、Siemens `1.0000/1.0000/1.0000`、Toshiba `1.0000/1.0000/1.0000`。小样本设备结果只作为分层描述。

## 双 PPU

G1 fold1、2、3、5 和 G4 PPU1 分片使用 `CUDA_VISIBLE_DEVICES=1`，G1 fold4、G3、G4 PPU0 分片使用 `CUDA_VISIBLE_DEVICES=0`。G4 40 例被拆成两个 20 例任务同时执行，两卡 PPU-SMI 均观察到 100% 利用率。资源记录见 [`resource_summary.json`](runs/G4_final/verified_batch_val/resource_summary.json)。

## 最终选择和限制

- 最佳生成器：E03 G2-B。
- 最佳诊断模型：E03 G4 NCCT+sCTA 融合。
- 最佳完整比赛系统：NCCT → G2-B sCTA → NCCT+sCTA FusionClassifier。
- G1 完整两阶段 E02→E03 折内重放没有执行，原因是 E02 checkpoint 已使用全部 160 例，公开初始化权重又缺少病例训练清单。当前 G1 结果按 COMPLETE_WITH_LIMITATIONS 交付。
- 40 例 val 被多个历史实验使用，G4 结果只能作为内部验证。没有外部 test 影像，未进行外部评价。
- 没有可靠主动脉 mask，不能把全图指标称作主动脉结构重建指标。
- 官方比赛权重和文件 schema 未核实，内部 JSON 不能直接当官方提交文件。

下一步最值得做的是取得官方初始化权重的患者级谱系或官方不重叠权重，重跑完整两阶段 fold-safe 生成器，再用同一五折分类评价确认 R2 的真实增益。
