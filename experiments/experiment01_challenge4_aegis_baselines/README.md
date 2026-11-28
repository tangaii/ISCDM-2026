# ISICDM 2026 Challenge 4 基线实验 01

本实验目录是一个可独立复现的 train/val-only NCCT→sCTA 生成与主动脉夹层分类系统。所有新增代码、配置、checkpoint、日志和评估结果均位于本目录。实验整体状态为 `COMPLETE_WITH_LIMITATIONS`。

## 目录

- `code/`：审计、预处理、训练、推理和独立评估入口
- `configs/baselines.json`：固定数据与训练协议
- `cache/`：200 例 train/val 预处理缓存
- `cache_scta/`：由 G1 best 生成的 200 例 sCTA 分类缓存
- `runs/`：日志、checkpoint、指标和审计记录；大体积患者级验证 NIfTI 在独立评估后已清理
- `runs/data_checksums.sha256`：本地 400 个 train/val NIfTI 与两份结构化源文件的逐文件校验
- `runs/code_checksums.sha256`：实验代码与配置的 SHA256 指纹
- `submission/BEST_READY_TO_SUBMIT.md`：最终候选清单
- `report.md`：完整技术交接
- `references/AEGIS/`：AEGIS commit 的只读研究参考，不参与本轮训练

## 环境

PPU SDK 2.0.0，driver 1.5.1-1d747a，PyTorch 2.9.0+ppu2.0.0。两张 PPU-ZW810E 均通过 Conv3D、Attention、AMP 和 NCCL 检查。不要用普通 NVIDIA wheel 替换当前 PPU PyTorch。

## 复现训练

```bash
cd /model/ISCDM-2026/experiments/experiment01_challenge4_aegis_baselines
PYTHONPATH=code python code/preprocess.py --out cache --shape 96,128,128
PYTHONPATH=code python code/train_cls.py --cache cache --out runs/G0_ncct_cls --device cuda:0 --epochs 20 --batch-size 2 --seed 0
PYTHONPATH=code python code/train_gen.py --cache cache --out runs/G1_residual_gen --device cuda:1 --epochs 10 --batch-size 16 --seed 0
```

G0 与 G1 可在两张 PPU 上并行运行。G3 需要先用 G1 best 生成 `cache_scta`，再运行：

```bash
PYTHONPATH=code python code/generate_scta_cache.py --cache cache --generator runs/G1_residual_gen/best.pt --out cache_scta --device cuda:0 --shard-index 0 --shards 2
PYTHONPATH=code python code/generate_scta_cache.py --cache cache --generator runs/G1_residual_gen/best.pt --out cache_scta --device cuda:1 --shard-index 1 --shards 2
PYTHONPATH=code python code/train_cls.py --cache cache --scta-cache cache_scta --input-mode scta --out runs/G3_scta_cls --device cuda:0 --epochs 20 --batch-size 2 --seed 0
PYTHONPATH=code python code/train_cls.py --cache cache --scta-cache cache_scta --input-mode ncct_scta --out runs/G3_fusion_cls --device cuda:1 --epochs 20 --batch-size 2 --seed 0
```

每个训练目录保存 `latest.pt`、`best.pt` 和指标 JSON。G0、G1、G3 的实际结果见 `report.md`。

G0 和 G3-A 的额外 seed=1 稳定性对照命令如下：

```bash
PYTHONPATH=code python code/train_cls.py --cache cache --out runs/G0_seed1 --device cuda:0 --epochs 20 --batch-size 2 --seed 1
PYTHONPATH=code python code/train_cls.py --cache cache --scta-cache cache_scta --input-mode scta --out runs/G3_scta_seed1 --device cuda:1 --epochs 20 --batch-size 2 --seed 1
```

项目目录没有 Git 元数据，无法提供 Git commit。代码/配置指纹、原始数据校验及其本地来源信息用于核对本次快照。

## 最终推理

当前可运行回退候选使用 G1 生成器和 seed=0 G3-A sCTA 分类器。完整推理入口只读取 NCCT NIfTI，不读取真实 CTA 或标签：

```bash
PYTHONPATH=code python code/predict.py \
  --input /path/to/ncct_dir \
  --generator runs/G1_residual_gen/best.pt \
  --classifier runs/G3_scta_cls/best.pt \
  --classifier-mode scta \
  --output submission/output \
  --device cuda:0
```

每个输入病例输出完整 `_scta.nii.gz` 和 `predictions.csv`。推理完成后，验证评估才允许读取 `val/enhance` 和验证标签：

```bash
PYTHONPATH=code python code/evaluate_outputs.py \
  --predictions submission/output/predictions.csv \
  --output runs/val_g3_full/evaluation_recomputed.json
```

官方 test 影像与提交 schema 当前不在本机。`submission/BEST_READY_TO_SUBMIT.md` 记录了适配器限制、checkpoint 校验和模拟测试结果。

## 结果摘要

- G0 NCCT-only 缓存验证 AUROC 0.7525。
- G1 完整体数据 MAE 121.2368 HU、PSNR 25.8821 dB、SSIM 0.938223。
- G3-A 完整 NCCT-only 推理 AUROC 0.7525，固定 0.5 阈值下 SEN 1.0、SPE 0。
- seed=1 对照中 G0/G3-A 缓存 AUROC 均为 0.7000，G3-A 完整推理 AUROC 为 0.6975，未复现 seed=0 的微小分类增益。
- G3-B 融合 AUROC 0.6525，判定为最终选择 NO-GO。
- AEGIS 依赖和 PPU 兼容性未在移植预算内满足，判定 NO-GO。

`BEST_READY_TO_SUBMIT` 目前表示推理代码可运行且通过空间恢复检查。分类器在不同随机种子间波动明显，固定阈值下特异度为 0，因此该系统仍是有明显限制的回退候选。
