# ISICDM 2026 Challenge 4 实验 01 技术交接

## 1. 最终状态

实验目录：`experiments/experiment01_challenge4_aegis_baselines/`

总体状态：`COMPLETE_WITH_LIMITATIONS`

本轮完成了 train/val 数据审计、PPU 算子与双卡通信检查、G0 NCCT 分类、G1 2.5D 生成、G3 sCTA 分类与融合对照、两个随机种子的分类稳定性对照、40 例完整验证和可运行推理入口。AEGIS 适配按预设移植预算判定 `NO_GO`。G1+G3-A 保留为当前可运行候选，但 seed=1 未复现 seed=0 的分类水平，尚无稳定分类增益证据。官方 test 影像、提交 schema 和综合评分权重仍未在本机得到确认。

## 2. 数据审计

- 读取范围严格限定为 `selected_cases.csv` 中 `split=train` 或 `split=val`。实验代码拒绝其他 split，训练、缓存、推理和评估均未加载 test 行用于建模或选择。
- 本地共 200 个病例、400 个 NIfTI 文件，train 160 对、val 40 对。病例 ID 唯一，plain/enhance 配对完整。
- 400 个 NIfTI 头文件均可读，数据类型为 int16，平面尺寸为 512×512，配对 shape 与 affine 相同，未发现非有限 affine 或缺失文件。
- 完整缓存读取 200 对影像，无压缩损坏或非有限值。缓存统一为 RAS 方向、裁剪 `[-1000,3000]`、重采样为 Z,Y,X=`96×128×128`、float16。
- train 与 val 的 `patient_group` 无交集。train/val 标签均为 80/80 和 20/20。设备和标签计数保存在 `runs/data_audit.json`。
- 头内 slope/intercept 由 nibabel 读取为 NaN，data proxy 使用 identity scaling。当前强度处理按本地存储值的 HU-like 协议执行，需在正式提交前向数据提供方确认。
- 没有真腔、假腔或主动脉分割掩膜。CSV 的 `mask_dice` 没有进入模型输入或损失。
- 数据源为服务器本地 `/model/ISCDM-2026/训练验证/{train,val}/{plain,enhance}` 和根目录 CSV/XLSX，数据快照日期记为 2026-11-28。提供方未给出可核对的数据集版本号，原始文件没有复制到实验目录。
- `runs/data_checksums.sha256` 包含 400 个本地 train/val NIfTI 及 `selected_cases.csv`、标签工作簿的 SHA256，402 项复核通过。恢复缓存需要原始服务器数据和 `code/preprocess.py`，不提供外部下载源。

## 3. 环境与双 PPU 调度

- PPU SDK `2.0.0`，driver `1.5.1-1d747a`，PyTorch `2.9.0+ppu2.0.0`，CUDA runtime `12.9`。
- PPU 0 和 PPU 1 均为 PPU-ZW810E、96 GiB。Conv3D 前后向、Attention、FP16 autocast 和 NCCL 双进程 all-reduce 均通过。
- PPU 0 运行 seed=0 G0 训练约 42.29 秒、G3-A 约 49.36 秒，随后运行 seed=1 G0 约 52.07 秒。
- PPU 1 运行 G1 训练约 154.22 秒、G3-B 融合约 99.09 秒，随后运行 seed=1 G3-A 约 47.84 秒。
- seed=0 G3 端到端验证两卡各处理 20 例，平均 20.526 秒/例、总计 821.039 秒。seed=1 G3-A 两卡各处理 20 例，平均 21.765 秒/例、总计 870.601 秒。推理时 `ppu-smi` 记录单卡约 356 MiB 显存占用。训练过程未持续采样峰值显存，因此不推断训练峰值。
- 没有升级驱动，也没有替换 PPU 适配版 PyTorch。一次公共 pip 解析曾试图升级 NumPy/SciPy，已恢复 NumPy 1.26.0、SciPy 1.11.3。

## 4. 实验方法与状态

### G0：NCCT 直接分类

输入缓存 NCCT，使用轻量 3D 分类网络 `AortaClassifier3D(base=12)`，BCEWithLogitsLoss、AdamW、seed=0、20 epochs、固定阈值 0.5，从零训练。最佳 checkpoint 按验证 AUROC 选择。训练完成，状态为 `COMPLETE_WITH_LIMITATIONS`。最佳 epoch 为 9。

### G1：快速 CTA 生成

输入相邻三层 NCCT，使用 `ResidualUNet2p5D(base=16)` 预测 `(CTA-NCCT)/4000` 对比图，再叠加回 NCCT。使用 SmoothL1、AdamW、seed=0、10 epochs。最佳 checkpoint 按切片级验证 MAE 选择，epoch 4。训练完成，状态为 `COMPLETE_WITH_LIMITATIONS`。

切片级最佳记录为 MAE 70.55595 HU、PSNR 27.89537 dB、SSIM 0.931435。完整原始体数据端到端评估是最终参考，见结果表。

### G2：AEGIS

已在实验目录保存 AEGIS 浅克隆，commit 为 `8fad3be2f4b4ca9983b614b0936d9d99f38ac25d`。作者实现依赖 Stable Diffusion v1.5、CLIP 和 CUDA/NVIDIA 生态，代码含硬编码 CUDA 路径。本环境为 PPU PyTorch 2.9，缺少合法确认的外部权重，未替换 PPU 环境，也未下载比赛数据到外部服务。按移植预算停止，状态为 `NO_GO`。未把论文原始指标写入本项目实测结果。

### G3-A：生成 CTA 分类

使用 G1 生成的 sCTA 缓存训练单分支 3D 分类器。正式推理入口重新由 NCCT 生成 sCTA，再将生成 CTA输入分类器。训练完成，状态为 `COMPLETE_WITH_LIMITATIONS`，最佳 epoch 为 5。

### G3-B：NCCT+sCTA 融合

使用两通道 NCCT 与生成 CTA 输入同一 3D 分类结构。训练完成，状态为 `COMPLETE_WITH_LIMITATIONS`，但作为最终候选判定 `NO_GO`。

### G4：高价值泛化改进

本轮没有增加层厚、设备强度增强或 ROI 融合，状态记为 `NO_GO`。当前没有经过设备/层厚分层后足以支持特定改进的证据。

### G5：稳定性与最终选择

完成 G0 与 G3-A 的 seed=1 重训，并对 G3-A 执行 40 例完整推理。seed=1 分类结果没有复现 seed=0 的 AUROC，故稳定性检查已完成但结果有限，状态为 `COMPLETE_WITH_LIMITATIONS`。没有进行模型集成。

## 5. 本项目实测结果

生成指标来自 40 例完整体数据，使用本地协议。MAE 在裁剪后的 HU-like 存储值上计算，PSNR 峰值为 4000，SSIM 为全体积统计。分类阈值固定为 0.5，AUROC 使用病例级概率的 rank 计算。官方未公开综合评分权重，因此没有计算自定义综合分。

| 组别 | MAE↓ | PSNR↑ | SSIM↑ | AUROC↑ | SEN↑ | SPE↑ | F1 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| G0 NCCT-only，缓存验证 | N/A | N/A | N/A | 0.7525 | 1.0000 | 0.0000 | 0.6667 | COMPLETE_WITH_LIMITATIONS |
| G0 NCCT-only，seed=1 缓存验证 | N/A | N/A | N/A | 0.7000 | 1.0000 | 0.0000 | 0.6667 | COMPLETE_WITH_LIMITATIONS |
| G0+G1，完整端到端记录 | 121.2368 | 25.8821 | 0.938223 | 0.7475 | 1.0000 | 0.0000 | 0.6667 | COMPLETE_WITH_LIMITATIONS |
| G1 2.5D 生成器，完整体数据 | 121.2368 | 25.8821 | 0.938223 | N/A | N/A | N/A | N/A | COMPLETE_WITH_LIMITATIONS |
| G3-A sCTA-only，完整端到端 | 121.2368 | 25.8821 | 0.938223 | 0.7525 | 1.0000 | 0.0000 | 0.6667 | COMPLETE_WITH_LIMITATIONS |
| G3-A sCTA-only，seed=1 完整端到端 | 121.2368 | 25.8821 | 0.938223 | 0.6975 | 1.0000 | 0.0000 | 0.6667 | COMPLETE_WITH_LIMITATIONS |
| G3-B NCCT+sCTA 融合，缓存分类 | N/A | N/A | N/A | 0.6525 | 0.8500 | 0.2000 | 0.6415 | COMPLETE_WITH_LIMITATIONS，选择 NO-GO |
| G2 AEGIS | N/A | N/A | N/A | N/A | N/A | N/A | N/A | NO_GO |

seed=0 下 G3-A 的缓存 AUROC 为 0.7550，完整 NIfTI 推理后为 0.7525。seed=1 下 G0 和 G3-A 的缓存最佳 AUROC 均为 0.7000，G3-A 完整入口为 0.6975。seed=0 完整入口中 G3-A 比 G0 高 0.0050，但该差异没有在 seed=1 复现，因此不视为稳定收益。两个 G3-A 全卷运行都在固定阈值 0.5 下将 40 例全部判为阳性，概率校准和泛化仍不足。

独立评估结果保存在 `runs/val_g3_full/evaluation.json`，重算结果保存在 `runs/val_g3_full/evaluation_recheck.json`。两份文件的指标一致，重算文件只省略了运行元数据。G0 的完整入口记录保存在 `runs/G0_ncct_cls/end_to_end_evaluation.json`。40 例验证产生的患者级 sCTA NIfTI、预测 CSV 和旧 smoke 文件已在独立评估完成后删除，避免保留可再生的大体积中间结果。

## 6. 最终候选与推理入口

当前可运行回退候选标记：`BEST_READY_TO_SUBMIT`。该标记表示推理入口和数据空间恢复已通过验证，不表示分类性能已证明稳定。

- 生成器：`runs/G1_residual_gen/best.pt`，最佳 epoch 4。
- 分类器：`runs/G3_scta_cls/best.pt`，最佳 epoch 5。
- 分类输入：`--classifier-mode scta`。分类器只接收由 NCCT 即时生成的 sCTA，不读取真实 CTA 和标签。
- 统一入口：`code/predict.py`。
- 生成输出：输入病例对应的完整 `_scta.nii.gz`，恢复输入原始 shape、方向和 affine。
- 分类输出：`predictions.csv` 中的 `probability_dissection` 和单例推理时间。
- 模拟测试：seed=0 和 seed=1 均仅给 val/plain 完成 40 例推理，输出 shape/affine 与输入病例全部匹配。患者级输出在评估后清理，只保留汇总 JSON。
- 推理命令示例：

```bash
PYTHONPATH=code python code/predict.py \
  --input /path/to/ncct_dir \
  --generator runs/G1_residual_gen/best.pt \
  --classifier runs/G3_scta_cls/best.pt \
  --classifier-mode scta \
  --output submission/output \
  --device cuda:0
```

提交清单和限制写在 `submission/BEST_READY_TO_SUBMIT.md`。官方 test 影像当前缺失，官方上传文件格式仍需赛事方确认，因此该目录是可运行的通用适配器和验证就绪产物，不声称已经完成官方上传。

## 7. 可复现信息

- seed：0。
- Git：项目路径没有 `.git` 仓库，无法提供 Git commit。代码和配置 SHA256 记录于 `runs/code_checksums.sha256`。
- 原始数据：本地快照路径、无上游版本号；逐文件与结构化文件校验见 `runs/data_checksums.sha256`。
- 固定缓存：`cache/manifest.json`，200 例，96×128×128，float16。
- sCTA 分类缓存：`cache_scta/`，由 G1 best 生成，200 例。
- 代码入口：`code/preprocess.py`、`code/train_cls.py`、`code/train_gen.py`、`code/generate_scta_cache.py`、`code/predict.py`、`code/evaluate_outputs.py`。
- 运行配置：`configs/baselines.json`。
- checkpoint SHA256：见 `runs/checksums.sha256`。
- AEGIS 来源：`https://github.com/jiahaoxia-list/AEGIS`，commit 见上文。未使用 AEGIS 权重。
- 其他参考来源：`https://github.com/ying-fu/CTA-GAN`、`https://github.com/Tencent/MedicalNet`。本轮未使用其代码或权重。

## 8. 仍需解决的风险

1. 验证集只有 40 例。seed=0 的 G3-A AUROC 0.7525 在 seed=1 降至 0.6975，最佳 AUROC 的随机种子波动较大，不能据此宣称生成 CTA 稳定改善分类。
2. 当前固定 0.5 阈值导致 SEN=1、SPE=0。正式指标若使用独立阈值协议，需要按官方规则确认，并且阈值只能从训练集内部估计。
3. 平扫和增强头中的 slope/intercept 语义需要数据提供方确认。当前报告使用 identity scaling 的可追溯协议。
4. 当前生成评估为全体积指标，没有官方主动脉 ROI 指标和公开实现，不能声称与官网逐字一致。
5. 本地没有 200 例 test NIfTI，无法做真正外部提交前的病例级推理和设备域偏移检查。
6. 未使用 MedicalNet、AEGIS 或其他外部预训练权重，原因是赛事许可和 PPU 兼容性未能在本轮确认。

## 9. 选择结论

当前可运行回退系统采用 G1 生成器和 seed=0 G3-A sCTA 分类器。它通过完整 NCCT-only 推理路径，单次验证 AUROC 为 0.7525。seed=1 的完整入口 AUROC 为 0.6975，且 seed=1 缓存对照中 G3-A 没有超过 G0，说明当前分类器稳定性不足。G3-B 融合 AUROC 为 0.6525，未选用。该候选只适合作为继续开发和提交格式适配的起点，不能据当前证据认定为稳健的竞赛最终模型。
