# BEST_READY_TO_SUBMIT

状态：`COMPLETE_WITH_LIMITATIONS`。该标记表示推理入口已经运行验证，分类泛化尚未达到可靠冻结标准。

## 当前可运行回退候选

- 生成器：`../runs/G1_residual_gen/best.pt`
- 分类器：`../runs/G3_scta_cls/best.pt`
- 分类模式：`scta`
- 统一入口：`../code/predict.py`
- checkpoint 校验：`../runs/checksums.sha256`
- 验证评估：`../runs/val_g3_full/evaluation.json`

## 运行方式

```bash
cd /model/ISCDM-2026/experiments/experiment01_challenge4_aegis_baselines
PYTHONPATH=code python code/predict.py \
  --input /path/to/ncct_dir \
  --generator runs/G1_residual_gen/best.pt \
  --classifier runs/G3_scta_cls/best.pt \
  --classifier-mode scta \
  --output submission/output \
  --device cuda:0
```

输入仅为 NCCT NIfTI。每个病例输出完整合成 CTA 和病例级夹层概率。推理程序不会读取真实 CTA、标签或 test 元数据。

## 已验证结果

40 例 val/plain 只作为输入完成端到端推理。生成输出与对应 val/enhance 的 shape、affine 全部匹配。独立协议下 MAE 为 121.2368 HU，PSNR 为 25.8821 dB，SSIM 为 0.938223，seed=0 AUROC 为 0.7525。固定 0.5 阈值下 SEN 为 1.0，SPE 为 0.0。

额外 seed=1 完整验证的生成指标相同，分类 AUROC 为 0.6975，固定 0.5 阈值下 SEN 为 1.0、SPE 为 0.0。seed=1 的缓存 G0 和 G3-A 最佳 AUROC 均为 0.7000。seed=0 下 G3-A 相对 G0 的优势没有在第二个随机种子复现，因此当前候选不具备稳定分类增益证据。

## 提交限制

本机没有 200 例 test NIfTI，官方上传 schema 与综合评分权重也未完成核验。该目录提供可运行的通用输出适配器，正式上传前需要按官网模板转换 `predictions.csv` 和生成影像文件名。
