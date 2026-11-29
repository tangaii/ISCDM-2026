# ISICDM 2026 Challenge 4 实验 03

## 1. STATUS

`COMPLETE_WITH_LIMITATIONS`

G0、G1 seed0 五折 OOF、G2-A、G2-B、G3 和 G4 均完成了真实运行。G1 seed1 按预先定义的停止规则没有启动，因为 seed0 的 160 例 OOF AUROC 为 0.8893，低于继续第二随机种子的 0.90 门槛。G3 和 G4 在原始 40 例内部验证集上完成，尚未有独立 OOF 结果。Challenge 4 页面公开任务和指标已核实，提交权重、完整文件 schema、时间和运行限制仍标记为 `OFFICIAL_SCHEMA_UNVERIFIED`。

## 2. 实验目的

实验 03 用于审计实验 02 的 FlexiCT-3D 满分验证结果，使用患者级五折 OOF 测量 NCCT-only 泛化，继续优化官方 CTA-GAN，并验证 synthetic CTA 单模态和 NCCT 加 synthetic CTA 融合是否提供稳定的夹层诊断增量。

本实验只使用 `selected_cases.csv` 的 160 例 train 和 40 例 val。CSV 中的 200 例 test 记录没有进入训练、调参、阈值选择或评价。真实 CTA 只在生成质量评价和 G2 训练的配对监督中读取，G3、G4 生成分类输入只来自 NCCT。

## 3. G0—G4 方法

| 组别 | 方法 | 状态 |
|---|---|---|
| G0 | 审计 ID、patient_group、文件指纹、低成本跨划分相似度、标签和概率流程、输入张量、元数据对照、阈值、校准及设备分层 | PASS，内部验证泛化仍为 WARNING |
| G1 | 官方 FlexiCT-3D，固定 seed=0 患者级五折，外层测试折只在固定 20 epoch 后预测，所有折重新加载官方预训练权重 | COMPLETE，OOF 泛化结果低于预设继续门槛 |
| G2-A | 官方 CTA-GAN E02 `best.pt` 继续训练 8 epoch，保留 GAN、registration、smoothness，加入直接 CTA L1 | COMPLETE，完整指标改善 |
| G2-B | 与 G2-A 同一 E02 初始权重和训练预算，加入增强变化代理加权 L1，`delta` 截断并排除空气背景 | COMPLETE，完整指标最佳 |
| G3 | 固定 G2-B 生成器产生的 sCTA，官方 FlexiCT-3D 20 epoch，sCTA-only | COMPLETE，40 例内部验证 |
| G4 | 同一 sCTA 与 NCCT 双分支共享 FlexiCT 编码器，拼接两个 cls token 后用轻量分类头 | COMPLETE，40 例内部验证，双分支梯度检查 PASS |

## 4. 论文和官方代码来源

- CTA-GAN 使用 `ying-fu/CTA-GAN` 官方代码，commit `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`。保留 HdGan Generator、Discriminator、Reg 和 Transformer_2D。
- FlexiCT 使用 `ricklisz/FlexiCT` 官方代码，commit `fd74ac06a31813fe02805674e96f811e9b2a5c43`。官方预训练权重 SHA256 为 `640aa0a33c006d89bfdfbd0150b13e37f298b83b938ca02985fae6a06e8ef1c1`。
- 复制到实验 03 的官方文件及 SHA256 记录见 `configs/source_file_hashes.json`。来源和适配说明见 `configs/official_sources.json`。
- 官方 Challenge 4 页面确认任务包含 NCCT 到 CTA 生成和主动脉夹层患者级概率预测，公开评价指标包含 MAE、PSNR、SSIM、AUROC、敏感度和特异度，并要求测试时只提供 NCCT。页面公开内容没有核实提交权重、文件命名、时间限制和综合权重，记录在 `configs/official_challenge_schema.json`。来源为 [ISICDM 2026 Challenge 页面](https://www.imagecomputing.org/isicdm2026/#/Challenge)。

## 5. 具体改动

- G1 复用 E02 的 RAS canonical、HU clipping、1.5 mm spacing、`(224,160,160)`、z-score、数据增强、AdamW 参数组和 32 epoch cosine 调度轨迹，正式外层预算固定为前 20 epoch。
- G2-A 在原始损失上加入 `10 * L1(G(NCCT), CTA)`。
- G2-B 使用 `w = 1 + 2 * clip((abs(CTA-NCCT)-40)/160, 0, 1)`，对 `delta` 截断到 320 HU，并用非空气代理区域抑制背景权重。该权重是增强变化代理，不是主动脉分割掩膜。
- G3/G4 的 synthetic CTA 缓存使用 G2-B 从 NCCT 生成的结果，固定目标空间和 float16 中间格式。分类完成后清理大体积临时缓存，保留缓存 manifest 和预处理配置。
- G4 训练结束后对一批验证输入执行反向传播，NCCT 输入梯度 L2 为 `0.3537204`，sCTA 输入梯度 L2 为 `0.4220360`，两条分支均有梯度贡献。

## 6. 双 PPU 执行安排和真实时间

所有 CUDA 进程使用 `CUDA_VISIBLE_DEVICES` 绑定物理 PPU，程序内部使用 `cuda:0`。运行记录中的 PID、设备和 bf16 状态写入各组 `config.json` 或 `metrics.json`。

| 物理 PPU | 运行 | 实际耗时 |
|---|---|---:|
| PPU0 | G2-A 8 epoch | 2202.4 s |
| PPU0 | G2-A train/val sCTA 缓存 | 1957.4 s |
| PPU0 | G3 sCTA-only 20 epoch | 462.1 s |
| PPU1 | G1 seed0 五折训练 | 682.3 s，五折分别 141.5、133.7、138.6、135.0、133.5 s |
| PPU1 | E02 CTA-GAN 40 例统一复核 | 完成，旧评估脚本没有单独写入 wall time |
| PPU1 | G2-B 8 epoch | 2309.2 s |
| PPU1 | G2-B 40 例完整评价 | 完成，旧评估脚本没有单独写入 wall time |
| PPU1 | G4 NCCT+sCTA 20 epoch及梯度检查 | 2177.4 s |

初始调度按要求让 CPU 审计、PPU1 G1 和 PPU0 G2-A 同时开始。正式训练阶段两张 PPU 都保持实际计算负载。评估和缓存阶段存在短暂切换间隔，没有发现长时间空闲导致的训练中断。最终检查没有残留实验 03 进程，PPU 显存进程表为空。

## 7. G0 审计结果

审计文件为 `runs/G0_audit/audit.json` 和 `runs/G0_audit/report.md`。

- train/val 病例 ID 交集为 0，patient_group 交集为 0，train 和 val 影像文件均存在。
- 完全重复和抽样文件指纹匹配为 0。最高抽样体积余弦相似度为 0.8557，属于低成本相似度筛查证据，没有达到重复病例结论标准。
- FlexiCT 分类器的 `forward` 只接收 `volume`。源代码没有把 label、patient_group、split、病例 ID 或真实 CTA 拼接进模型输入。标签只用于损失计算。
- 实验 02 seed0 和 seed1 概率文件重算结果与历史结果一致。seed0 独立 NCCT 推理的 40 个 ID、标签和概率逐病例一致，最大概率差为 0。
- 实验 02 seed1 日志实际完成 32 epoch，历史汇总中的 20 epoch 是记录错误。纠正记录保存在 `runs/G0_audit/e02_record_correction.json`，没有修改实验 02 历史文件。
- train-only 元数据 LogisticRegression 在 40 例 val 的 AUROC 为 0.7425，AUPRC 为 0.7385，ACC 为 0.7500。使用的特征为设备、spacing、扫描覆盖、年龄、性别和 shape，排除了 ID、patient_group、label、质量和配准结果字段。采集参数存在可测捷径信号，但不足以解释历史图像分类器的满分。
- 固定阈值 0.5 是主结果。train-only Youden 阈值 seed0 为 0.8222，val ACC、SEN、SPE、F1 为 0.9750、0.9500、1.0000、0.9744。seed1 阈值为 0.8470，分别为 0.9500、0.9000、1.0000、0.9474。

G0 对实现泄漏检查给出 `PASS`。40 例 AUROC=1.0 仍只能解释为内部验证满分，不能作为外部泛化证据。

## 8. G1 FlexiCT 严格五折 OOF

固定折清单为 `configs/g1_folds_seed0.json`，160 例每例只属于一个外层测试折。每折约 128 例训练和 32 例测试，固定 20 epoch，不使用外层测试折 early stopping、checkpoint 选择或阈值选择。每折从 `FlexiCT-3D.pth` 重新初始化。

### 每折结果

| 折 | AUROC | ACC | SEN | SPE | F1 | TN/FP/FN/TP |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.8594 | 0.7188 | 0.6250 | 0.8125 | 0.6897 | 13/3/6/10 |
| 2 | 0.9180 | 0.8125 | 0.8750 | 0.7500 | 0.8235 | 12/4/2/14 |
| 3 | 0.9453 | 0.8750 | 1.0000 | 0.7500 | 0.8889 | 12/4/0/16 |
| 4 | 0.8203 | 0.7813 | 0.8750 | 0.6875 | 0.8000 | 11/5/2/14 |
| 5 | 0.9141 | 0.8438 | 0.9375 | 0.7500 | 0.8571 | 12/4/1/15 |

### 160 例 OOF 总体

| AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | TN/FP/FN/TP | Bootstrap AUROC 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.8893 | 0.8902 | 0.8063 | 0.8625 | 0.7500 | 0.8166 | 0.1588 | 0.6190 | 0.1299 | 60/20/11/69 | [0.8419, 0.9356] |

固定阈值错误 31/160。设备分层 OOF AUROC 为 Philips `0.8716`、Siemens `0.8571`、Toshiba `0.7576`。各设备组均包含阳性和阴性病例，因此不能由单一设备标签完全解释。年龄 70—80 岁组 AUROC 为 0.6984，提示病例构成和采集差异仍需后续独立数据检验。

由于 OOF AUROC 为 0.8893，未达到预先登记的 0.90 继续条件，G1 seed1 五折没有启动。该停止决定避免把同一问题重复计算，并不否定已经完成的 seed0 五折结果。

### 五折模型在 40 例 val 的集成评价

五个折模型只在全部训练完成后对原始 40 例 val 推理，未用 val 选择 checkpoint。平均概率的固定阈值结果为 AUROC `0.9950`、AUPRC `0.9955`、ACC `0.9750`、SEN `0.9500`、SPE `1.0000`、F1 `0.9744`、Brier `0.0288`、Log Loss `0.1094`、ECE `0.0594`，混淆矩阵 `20/0/1/19`。它低于 E02 seed0 的 40 例固定阈值结果，不能抵消 160 例 OOF 的泛化警示。

## 9. G2 CTA-GAN 生成质量

全部指标使用实验 02 `common/metrics.py` 协议，canonical RAS、HU clipping `[-1000,3000]`、PSNR data range 4000 和 3-D local SSIM。每项先逐病例计算，再对 40 例取均值。没有使用官方主动脉 ROI。

| 模型 | MAE HU | PSNR dB | SSIM | MAE 改善例数 vs Identity | MAE 改善例数 vs E02 | SSIM 改善例数 vs Identity | SSIM 改善例数 vs E02 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Identity NCCT | 71.1176 | 27.1004 | 0.802015 | — | — | — | — | COMPLETE |
| E02 CTA-GAN，E03 统一复核 | 69.9392 | 27.3327 | 0.810692 | 27 | — | 28 | — | COMPLETE |
| E03 G2-A | 68.9671 | 27.4492 | 0.813880 | 29 | 36 | 32 | 38 | COMPLETE |
| E03 G2-B | **68.3740** | **27.5245** | **0.815706** | 30 | 39 | 34 | 40 | COMPLETE，Selected Generator |

相对 E02，G2-A 的平均 MAE、PSNR、SSIM 差异为 `-0.9721 HU`、`+0.1165 dB`、`+0.003188`。G2-B 的差异为 `-1.5652 HU`、`+0.1919 dB`、`+0.005014`。G2-B 阳性 20 例 MAE 为 69.4662 HU，SSIM 为 0.815785，阴性 20 例 MAE 为 67.2817 HU，SSIM 为 0.815627，改善方向没有只集中于一个标签组。

G2-A 和 G2-B 的初始权重均为 E02 `G1_CTA_GAN/formal_run/checkpoints/best.pt`。G2-B 没有使用 G2-A 的最终权重。六个固定可视化病例为 3 个阴性和 3 个阳性，图像位于各候选 `full_val/visualizations`。生成器最终选择 G2-B，checkpoint 为 `runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt`，SHA256 记录在 `final_selection/checksums.json`。

## 10. G3 sCTA-only 和 G4 NCCT+sCTA

两组均使用 G2-B 从 NCCT 生成的 sCTA，固定 20 epoch，原始 40 例 val 只在训练完成后评价。结果是内部验证结果，不能与 G1 的 160 例 OOF 当作同一测试集排名。

| 模型 | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | TN/FP/FN/TP | Bootstrap AUROC 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E02 FlexiCT seed0，NCCT-only | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0064 | 0.0361 | 0.0321 | 20/0/0/20 | — |
| E02 FlexiCT seed1，NCCT-only | 1.0000 | 1.0000 | 0.9750 | 1.0000 | 0.9500 | 0.9756 | 0.0150 | 0.0530 | 0.0397 | 19/1/0/20 | — |
| E03 G1 五折 ensemble | 0.9950 | 0.9955 | 0.9750 | 0.9500 | 1.0000 | 0.9744 | 0.0288 | 0.1094 | 0.0594 | 20/0/1/19 | [0.9774, 1.0000] |
| E03 G3 sCTA-only | 0.9875 | 0.9875 | 0.9500 | 0.9500 | 0.9500 | 0.9500 | 0.0461 | 0.1600 | 0.0501 | 19/1/1/19 | [0.9565, 1.0000] |
| E03 G4 NCCT+sCTA | **0.9975** | **0.9976** | 0.9500 | 0.9500 | 0.9500 | 0.9500 | **0.0210** | **0.0643** | **0.0467** | 19/1/1/19 | [0.9850, 1.0000] |

G3 说明生成 CTA 本身在这 40 例内部验证中具有诊断信号，但其 AUROC、ACC 和校准均没有超过 E02 NCCT-only。G4 比 G3 的 AUROC、Brier 和 Log Loss 更好，但仍低于 E02 seed0 的 40 例结果，固定阈值错误病例也没有减少。G4 的双分支梯度检查通过，证明 sCTA 分支确实参与了损失和输出。当前没有足够的独立 OOF 证据把 G3 或 G4 作为生产分类器。

## 11. 统一结果表

### 生成任务

| 方法 | 数据划分 | MAE | PSNR | SSIM | 训练时间 | 完整推理时间记录 | 状态 |
|---|---|---:|---:|---:|---:|---|---|
| Identity | 40 例 val | 71.1176 | 27.1004 | 0.802015 | — | 已完成 | COMPLETE |
| E02 CTA-GAN | 40 例 val，E03 协议复核 | 69.9392 | 27.3327 | 0.810692 | E02 历史 2680.0 s | 已完成 | COMPLETE |
| E03 G2-A | 160 train 微调，40 val | 68.9671 | 27.4492 | 0.813880 | 2202.4 s | 已完成 | COMPLETE |
| E03 G2-B | 160 train 微调，40 val | **68.3740** | **27.5245** | **0.815706** | 2309.2 s | 已完成 | COMPLETE |
| E03 Selected Generator | G2-B | 68.3740 | 27.5245 | 0.815706 | 2309.2 s | 单病例入口已验证 | COMPLETE |

### 分类任务

| 方法 | 数据划分 | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | 混淆矩阵 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E01 NCCT baseline | E01 40 例内部 val | 0.7525 | — | — | — | — | — | — | — | — | 未留存完整校准项 | 历史结果 |
| E02 FlexiCT seed0 | E02 40 例内部 val | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0064 | 0.0361 | 0.0321 | 20/0/0/20 | COMPLETE |
| E02 FlexiCT seed1 | E02 40 例内部 val | 1.0000 | 1.0000 | 0.9750 | 1.0000 | 0.9500 | 0.9756 | 0.0150 | 0.0530 | 0.0397 | 19/1/0/20 | COMPLETE |
| E03 G1 seed0 | 160 例 OOF | 0.8893 | 0.8902 | 0.8063 | 0.8625 | 0.7500 | 0.8166 | 0.1588 | 0.6190 | 0.1299 | 60/20/11/69 | COMPLETE |
| E03 G1 seed1 | 160 例 OOF | — | — | — | — | — | — | — | — | — | 未启动，按停止规则 | NO_GO_BY_STOP_RULE |
| E03 G1 ensemble | E02 40 例内部 val | 0.9950 | 0.9955 | 0.9750 | 0.9500 | 1.0000 | 0.9744 | 0.0288 | 0.1094 | 0.0594 | 20/0/1/19 | COMPLETE |
| E03 G3 sCTA-only | E03 40 例内部 val | 0.9875 | 0.9875 | 0.9500 | 0.9500 | 0.9500 | 0.9500 | 0.0461 | 0.1600 | 0.0501 | 19/1/1/19 | COMPLETE，探索性 |
| E03 G4 NCCT+sCTA | E03 40 例内部 val | 0.9975 | 0.9976 | 0.9500 | 0.9500 | 0.9500 | 0.9500 | 0.0210 | 0.0643 | 0.0467 | 19/1/1/19 | COMPLETE，探索性 |

OOF 和 40 例内部 val 在表中明确分开，不能直接解释为同一测试集上的模型排名。

## 12. 最佳模型选择

### 生成模型

- 名称：E03 G2-B CTA-GAN direct plus focus refinement
- checkpoint：`runs/G2_ctagan_refine/G2-B/checkpoints/best_slice.pt`
- MAE：68.3740 HU
- PSNR：27.5245 dB
- SSIM：0.815706
- 数据划分：40 例 val，统一 E03 生成评价协议

### 分类模型

- 名称：E02 FlexiCT-3D NCCT-only seed0
- checkpoint：`/model/ISCDM-2026/experiments/experiment02_paper_backbones/G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt`
- AUROC：1.0000
- ACC：1.0000
- SEN：1.0000
- SPE：1.0000
- F1：1.0000
- 数据划分：40 例内部 val。该选择同时受 G1 160 例 OOF AUROC 0.8893 的泛化结果约束。

G2-B 生成器和 E02 NCCT-only 分类器组成当前可运行的并行候选。G3/G4 保留为已完成的探索性结果，暂不替换 NCCT-only 主分类器。

## 13. 最终推理命令

默认加载 E03 G2-B 生成器和 E02 seed0 FlexiCT 分类器。入口只读取单个 NCCT NIfTI，不读取真实 CTA、标签、病例 CSV 或验证集 ID。

```bash
python /model/ISCDM-2026/experiments/experiment03_aorta_generalization/final_selection/infer_ncct_to_cta.py \
  --ncct /path/to/case_plain_0000.nii.gz \
  --out-cta /path/to/case_synthetic_cta.nii.gz \
  --out-json /path/to/case_prediction.json \
  --device cuda:0
```

单病例验证已经完成。输入为 `CT201707310619` 时，输出 shape 为 `[512,512,761]`，affine 保持一致，CTA 数值有限，分类概率为 `0.1422319`。验证 JSON 为 `runs/final_inference_check/default.json`。

## 14. 重要 checkpoint 和 SHA256

完整路径和 SHA256 见 `final_selection/checksums.json`。必要的大模型权重保留在服务器实验目录，没有复制到 Git。

## 15. 逐组结论和 GO/NO-GO

- G0：实现泄漏审计 PASS。内部 40 例满分没有被证据解释为外部泛化，采集元数据捷径信号记录为 WARNING。
- G1：seed0 五折 OOF COMPLETE，AUROC 0.8893。它没有达到预设 0.90 继续门槛，因此 seed1 NO_GO_BY_STOP_RULE。当前分类泛化主基座仍保留 E02 NCCT-only，同时把 G1 OOF 作为风险边界。
- G2-A：GO，完整指标优于 E02。
- G2-B：GO，MAE、PSNR、SSIM 和逐病例改善数量均优于 E02 和 G2-A，选为生成器。
- G3：COMPLETE，sCTA 有诊断信号，但没有超过 E02 NCCT-only，暂不作为主分类器。
- G4：COMPLETE，sCTA 分支真实参与输出，校准优于 G3，但 40 例上仍低于 E02 seed0，暂不作为主分类器。

## 16. 未解决问题

1. G1 OOF 只执行了 seed0，第二种子因预设停止规则没有执行，分类泛化的不确定性仍需外部或新的患者级数据检验。
2. G3 和 G4 目前只在原始 40 例内部 val 上评价，不能据此宣称 sCTA 的外部增量价值。
3. 官方 Challenge 4 的综合权重、提交文件 schema、提交时间和推理限制未从公开页面完整核实，`official_challenge_schema.json` 保留了未核实字段。
4. 生成质量评价没有官方主动脉 ROI，当前结果是整卷指标。增强变化代理区域没有被称为真实主动脉掩膜。

## 17. 下一步建议

1. 获取官方提交 schema 和隐藏测试接口后，先用 G2-B 加 E02 NCCT-only 入口做一次端到端提交前检查。
2. 在新的患者级或多中心数据上优先复验 FlexiCT OOF 风险和设备分层，避免继续围绕 40 例满分内部验证调参。
3. 若有新增患者数据，再对 G4 做固定折 OOF，重点检验 Log Loss、Brier 和错误病例是否稳定改善。

## 18. GitHub 更新情况

实验 03 的必要代码、配置、指标、少量可视化和更新后的 `总结` 已提交并推送到 `https://github.com/tangaii/ISCDM-2026`。实验主提交为 `c2cff8a34bb362e118f3397bb7921b7c2bdf7253`。服务器 checkpoint、原始 NIfTI 和临时缓存没有上传。

