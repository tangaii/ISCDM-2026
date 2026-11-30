# G1 FOLD_SAFE_SCTA_DIAGNOSTIC_CV

状态：COMPLETE_WITH_LIMITATIONS

## 目的

在固定实验 03 五折划分上测量加入生成 CTA 后的折外病例级夹层分类表现。R0 直接复用实验 03 NCCT-only OOF，R1 使用 sCTA，R2 使用 NCCT 加 sCTA 融合。

## 运行边界

五折各使用 128 例 outer-train 和 32 例 outer-test，seed=0，分类器 20 epoch，固定阈值 0.5。每折生成器从官方 CTA-GAN Generator 初始化，并只用该折 128 例训练病例适配 2 epoch。生成缓存代码只读取 NCCT，outer-test CTA 没有打开，outer-test 没有参与早停、checkpoint 选择或超参数选择。五折清单 SHA256 为 `4754da1451b4c039c7eb45129a82617c5c763616abd8abcb966cf49adf8a51fe`。

可复核的本地折隔离成立。官方初始化权重没有患者级训练清单，无法证明它与本项目病例完全不重叠。历史 E02 checkpoint 已使用全部 160 例训练集，因此没有拿它作为任一折初始化。当前结果是折内隔离的一阶段适配 OOF，不能写成完整谱系已证明的无泄漏生成到诊断 OOF。完整说明见 [`lineage_audit.json`](lineage_audit.json)。官方仓库和代码版本为 [CTA-GAN](https://github.com/ying-fu/CTA-GAN)，commit `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`。

## 五折总体 OOF 结果

| 模型 | 输入 | N | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | TN/FP/FN/TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R0 | NCCT-only | 160 | 0.8893 | 0.8902 | 0.8063 | 0.8625 | 0.7500 | 0.8166 | 0.1588 | 0.6190 | 0.1299 | 60/20/11/69 |
| R1 | sCTA-only | 160 | 0.8683 | 0.8726 | 0.7938 | 0.8500 | 0.7375 | 0.8047 | 0.1799 | 0.7833 | 0.1649 | 59/21/12/68 |
| R2 | NCCT+sCTA | 160 | 0.8880 | 0.8849 | 0.8250 | 0.8625 | 0.7875 | 0.8313 | 0.1542 | 0.8807 | 0.1495 | 63/17/11/69 |

AUROC bootstrap 95% CI 为 R0 `[0.8391, 0.9340]`、R1 `[0.8105, 0.9167]`、R2 `[0.8351, 0.9333]`。R2 相对 R0 的原始 AUROC 差为 `-0.00133`，配对 bootstrap CI `[-0.02698, 0.02374]`。R1 相对 R0 为 `-0.02102`，CI `[-0.05563, 0.01033]`。R2 相对 R1 为 `+0.01969`，CI `[-0.00236, 0.04412]`。原始 Brier 差分别为 R2-R0 `-0.00464`、R1-R0 `+0.02113`、R2-R1 `-0.02576`，审计后的点估计和 CI 在 [`paired_comparisons_audited.json`](paired_comparisons_audited.json)。

R2 的准确率和特异度略高于 R0，但 OOF AUROC 没有提高，不能根据已使用过的 40 例 val 结果宣称融合优于 NCCT-only。R1 单独使用 sCTA 低于 R0。

## 设备和层厚

| 设备 | N | 阳性 | 阴性 | R0 AUROC/SEN/SPE | R1 AUROC/SEN/SPE | R2 AUROC/SEN/SPE |
|---|---:|---:|---:|---|---|---|
| Philips | 96 | 63 | 33 | 0.8716/0.9365/0.5152 | 0.8254/0.9365/0.4848 | 0.8466/0.9365/0.6061 |
| SIEMENS | 39 | 14 | 25 | 0.8571/0.7143/0.9200 | 0.8371/0.6429/0.8800 | 0.8857/0.6429/0.9200 |
| TOSHIBA | 25 | 3 | 22 | 0.7576/0.0000/0.9091 | 0.9091/0.0000/0.9545 | 0.8939/0.3333/0.9091 |

TOSHIBA 只有 3 例阳性，R0/R1 的 SEN=0 对应 FN=3，R2 的 SEN=0.3333 对应 FN=2，不能把该小样本百分比解释为稳定设备结论。层厚分层和完整错误交集保留在 `summary.json` 与 `error_analysis.json`。

## GO/NO-GO

- R1：NO_GO 作为替代 R0 的折外模型，AUROC 和 Brier 均更差。
- R2：NO_GO 作为已证明优于 R0 的诊断模型。保留作为最终完整系统候选，因为它实际使用 sCTA，40 例 val 结果接近 E03 G4。
- G1：COMPLETE_WITH_LIMITATIONS。真实五折和 160 例逐病例 OOF 已完成，外部初始化病例谱系限制必须随结果一起报告。
