# G4 FINAL_SELECTION_AND_INFERENCE

状态：COMPLETE_WITH_LIMITATIONS

## 选择

最终生成器为 E03 G2-B CTA-GAN，checkpoint SHA256 `0002ae3baed21740e198a6c914ad7ac43fff56f6e586aa8e34b0b14d3858976a`。G2-C 的全图改善过小，未替换 G2-B。

最终诊断模型为 E03 G4 NCCT+sCTA FusionClassifier，checkpoint SHA256 `e068bf8cb819c42490ff57bcce4f19eb613ef65fd654cfe8f3e28089edf7fadf`。模型显式读取原始 NCCT 和生成 sCTA 两个分支。官方 FlexiCT 主干 SHA256 为 `640aa0a33c006d89bfdfbd0150b13e37f298b83b938ca02985fae6a06e8ef1c1`。

G2 多窗口融合在前两折的 AUROC 相对匹配 R2 分别下降 `0.07031` 和 `0.05469`，Brier 分别上升 `0.03528` 和 `0.03479`，按预注册规则 NO_GO。

## 40 例完整入口评价

推理程序只读取 NCCT 目录，真实 CTA、label 和 split 表在推理阶段没有读取。标签在 40 个 JSON 写出后才用于离线评价。

| Model | Input | Split | N | AUROC | AUPRC | ACC | SEN | SPE | F1 | Brier | Log Loss | ECE | TN/FP/FN/TP | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E03 G4 fusion | NCCT→G2-B sCTA + NCCT | fixed val | 40 | 0.9975 | 0.9976 | 0.9500 | 0.9500 | 0.9500 | 0.9500 | 0.02050 | 0.06319 | 0.04626 | 19/1/1/19 | COMPLETE |

AUROC bootstrap 95% CI 为 `[0.985, 1.000]`。平均单例推理 24.83 秒，总推理 993.31 秒。 新入口相对历史批量缓存的逐病例概率最大绝对差为 0.00511，来自将 sigmoid 移到 autocast 外的 float32 数值路径修正，固定阈值预测和 AUROC 没有改变。PPU0 分片 20 例用时 523.62 秒，PPU1 分片 20 例用时 469.71 秒。结果文件见 [`verified_batch_val/val_evaluation.json`](verified_batch_val/val_evaluation.json) 和 [`verified_batch_val/val_predictions_with_labels_for_evaluation.csv`](verified_batch_val/val_predictions_with_labels_for_evaluation.csv)。

## 设备分层

| 设备 | N | 阳性 | 阴性 | AUROC | SEN | SPE | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Philips | 21 | 15 | 6 | 0.9889 | 0.9333 | 0.8333 | 1 | 1 |
| SIEMENS | 10 | 2 | 8 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| TOSHIBA | 9 | 3 | 6 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |

## 入口验证

- NCCT-only 单病例入口在物理 PPU0 和 PPU1 各运行一次。两卡概率均为 `0.50190735`，概率差为 0，sCTA 梯度 L2 分别为 `6.8522` 和 `6.8507`，受控 sCTA 加 0.25 的 logit 变化均为 `-0.0099487`。
- 两卡输出 synthetic CTA 均有限，shape `[512,512,761]` 与输入一致，affine 一致，方向 `LAS`，HU 范围 `[-1024,2368.67]`。
- 40 例批量分为两片并行运行，JSON 中明确记录 `CUDA_VISIBLE_DEVICES=0` 或 `1`。入口的 sCTA 依赖探针通过。输入依赖只证明分类器读取了 sCTA，不能单独证明临床性能提高。

## 命令

```bash
CUDA_VISIBLE_DEVICES=0 python /model/ISCDM-2026/experiments/experiment04_scta_diagnostic_optimization/final_selection/infer_ncct_to_cta.py \
  --ncct /path/to/case_plain_0000.nii.gz \
  --out-cta /path/to/synthetic_cta.nii.gz \
  --out-json /path/to/prediction.json \
  --device cuda:0
```

官方提交 schema、六项指标权重、推理时限和容器要求仍未找到可核验说明。最终入口是内部标准化输出，不代表官方提交文件格式。
