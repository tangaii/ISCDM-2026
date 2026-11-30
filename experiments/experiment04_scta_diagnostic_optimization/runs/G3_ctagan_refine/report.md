# G3 CTAGAN_EDGE_REFINEMENT

状态：COMPLETE_WITH_LIMITATIONS

## 方法

只新增一个注册候选 G2-C。它从实验 03 G2-B 的相同初始化、160 例 train、seed=103、batch=8 和训练协议开始，在 direct L1 与 enhancement-change weighted L1 外加入固定 `lambda_edge=0.10` 的 2-D 梯度边缘一致性项。G2-B 和 G2-C 没有共用结果文件或覆盖 checkpoint。

G2-C 在 PPU0 使用 bf16 AMP 完成正式训练和 40 例 val 评价。生成评价统一为 canonical RAS、HU 截断 [-1000,3000]、PSNR data_range=4000、7x7x7 局部 3-D SSIM、病例等权平均。

## 40 例生成结果

| Model | Split | MAE | PSNR | SSIM | ROI-MAE | ROI-PSNR | ROI-SSIM | 改善病例 | Status |
|---|---|---:|---:|---:|---|---|---|---|---|
| Identity NCCT | val40 | 71.1176 | 27.1004 | 0.802015 | 未报告 | 未报告 | 未报告 | N/A | COMPLETE |
| E02 CTA-GAN | val40 | 69.9392 | 27.3327 | 0.810692 | 未报告 | 未报告 | 未报告 | N/A | COMPLETE |
| E03 G2-B | val40 | 68.3740 | 27.5245 | 0.815706 | 未报告 | 未报告 | 未报告 | 基线 | SELECTED BASE |
| E04 G2-C | val40 | 68.3531 | 27.5276 | 0.815752 | 未报告 | 未报告 | 未报告 | MAE 24/40，PSNR 22/40，SSIM 27/40，三项同时 18/40 | NO_GO_REPLACEMENT |

G2-C 相对 G2-B 的均值差为 MAE `-0.02082 HU`、PSNR `+0.00304 dB`、SSIM `+0.0000462`。提升幅度很小，且并非多数病例三项同时改善。没有可靠的逐体素主动脉 mask，不能报告真实主动脉 ROI 指标。保留了六例固定高信息量可视化，位置在 `G2-C/full_val/visualizations/`，可与 E03 G2-B 同病例复核。

## 决策

统一全图指标只显示微小改善，无法证明关键血管结构稳定改善。G2-C 标记 NO_GO，最终生成器保留 E03 G2-B。G2-C checkpoint 和逐病例 CSV 仍保留以便审计。
