# 实验08：主动脉高保真生成与端到端鲁棒诊断

更新时间为 2026-12-03 10:27 UTC。所有 Test200 数值都是比赛方允许的开发调优评价，不能当作独立盲测泛化结果。官方主动脉真腔、假腔 ROI 及最终评分代码尚未公布，本文沿用 E07 固定代理 ROI 协议。新 Test80 未上传，本轮未处理。

## 1. STATUS

`COMPLETE_WITH_LIMITATIONS`

G0 至 G6 的高价值正式任务已完成，最终推理入口和打包探针通过。限制来自官方评价协议和提交 schema 尚未发布，G4-C 有限解冻、G3-B 后续预算和新 Test80 均未执行。

## 2. 一句话实验目的

修复 E07 中冻结 FlexiCT、简化 DeltaFusion、缓存谱系不一致和 2 mm 重复平滑问题，并用端到端诊断、原始空间恢复和主动脉 ROI 监督提升生成与分类的联合性能。

## 3. 一句话实验结论

E05 风格的可训练 DeltaFusion 和配对增强有效，G3-A 等预算继续训练获得本轮最佳独立生成 ROI，G2-B 与 G3-B 未超过基座，最终冻结为 E07 G4-B 全图恢复加 E08 G1-C 端到端分类，旧 Test200 达到 AUROC 0.91725、ACC 0.860、SEN 0.850、SPE 0.870、F1 0.85859。

## 4. 关键代码修复

- `code/delta_fusion.py` 恢复 `delta_projection`、`delta_gate` 和共享 FlexiCT 编码器。NCCT、sCTA 和 delta 经过同一个患者级门控融合，FlexiCT 编码器参与反向传播。
- `code/views.py`、`code/prepare_classifier.py` 和 `code/train_classifier.py` 统一使用原始 NCCT HU、实际 1.5 mm 目标空间、物理中心裁剪 `224x160x160`、HU 截断和 padding 规则。生成器推理保持 batch=1。
- 配对增强先同步几何变换，再施加物理层厚、抗混叠、相关 HU 扰动和噪声，最后重新计算 `delta=(sCTA_HU-NCCT_HU)/2000`。padding 区域 delta 固定为零，未对预先计算的 delta 单独加偏置。
- 分类主干采用 BF16、有效 batch 4、backbone LR `8e-6`、head LR `2e-4`、AdamW、weight decay `0.05`、seed 503、Train158 及 20 epoch。G1 三个生成谱系分别使用独立缓存，C 分支对应 E07 G4-B refiner。
- G2 在 `code/generation.py` 实现 HU 空间的原始空间残差恢复。`F_native=C_native+U(F_low-C_low)`，并对 shape、affine、NaN、Inf 和输出 HU 做核验。
- G3 的 B 分支实现归一化独立 ROI L1、增强加权监督和按物理 spacing 的 ROI 梯度项。空 ROI patch 跳过 ROI 项，不产生 NaN。G3-A 保留 E07 目标作为等预算对照。
- G4 的 staged 融合头读取同一 G4-B 生成谱系的全扫描特征，冻结已微调的局部分支。首个冗余特征哈希版本已停止，`fusion_C_final` 完成 25 epoch、3950 个患者级更新。
- `final_selection/infer_ncct_only.py` 只读取 NCCT、冻结权重和 `system_config.json`。它不读取真实 CTA、标签、参考 ROI 或历史预测 CSV，输出原始 HU NIfTI、概率、类别和状态。
- E08 复制并局部适配 E07 `resource_guard.py`、`safe_runner.py`。当前 E08 守护使用 `configs/resource_limits.json`，cgroup v1 真实硬上限仍为 168 GiB。新守护在旧 E08 守护退出前已经写入心跳，随后旧 E08 守护被停止，未出现无守护窗口。E07 PID 381872 的历史守护未修改。
- 资源自检验证了当前阈值边界、进程组释放、checkpoint 恢复和子进程释放。阈值自检输出位于 `runs/G0_preparation/resource_guard_self_test_v2.json`。

## 5. 完整结果表

核心分类列依次为 AUROC、ACC、SEN、SPE、F1。生成列依次为 ROI MAE HU、ROI PSNR dB、ROI SSIM。`N/A` 表示该实验不包含对应任务。

### G0 准备与一致性检查

| 实验组 | 方法或产物 | 样本 | epoch / steps | ROI MAE / PSNR / SSIM | 分类指标 | 运行时间 | 状态 |
|---|---|---:|---:|---|---|---:|---|
| G0 | 共享 NCCT 和生成器谱系隔离的 1.5 mm 缓存；FlexiCT BF16 反传与 shape/affine/HU/delta 输入一致性检查 | Train158、Val40、Test200 | 非训练准备 | N/A | N/A | A train/val 2093.88 s；B/C train/val 1321.24 s；Test A/B/C 1951.01 s | COMPLETE |

### Val40 分类

| 实验组 | 方法与输入谱系 | 初始化 | 样本 | epoch / steps | ROI MAE / PSNR / SSIM | AUROC / ACC / SEN / SPE / F1 | 训练或运行时间 | 状态 |
|---|---|---|---:|---:|---|---|---:|---|
| G1-A | CTA-GAN coarse + E05 trainable DeltaFusion | FlexiCT 官方预训练 | 158 | 20 / 800 | N/A | 0.99875 / 0.975 / 0.950 / 1.000 / 0.97436 | 319.31 s | COMPLETE |
| G1-B | G4-A full + E05 trainable DeltaFusion | FlexiCT 官方预训练 | 158 | 20 / 800 | N/A | 1.00000 / 0.975 / 0.950 / 1.000 / 0.97436 | 347.70 s | COMPLETE |
| G1-C | G4-B full + E05 trainable DeltaFusion | FlexiCT 官方预训练 | 158 | 20 / 800 | N/A | 0.99250 / 0.925 / 0.950 / 0.900 / 0.92683 | 335.46 s | COMPLETE |
| G3-A classifier | G3-A refiner matched DeltaFusion | FlexiCT 官方预训练 | 158 | 20 / 800 | N/A | 0.99250 / 0.950 / 1.000 / 0.900 / 0.95238 | 2395.7 s 缓存 + 314.69 s 训练 | COMPLETE |
| G4-B staged | G1-C local + G4-B global Attention MIL head | 局部分支冻结，MIL 头随机初始化 | 158 | 25 / 3950 | N/A | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 29.99 s | COMPLETE |
| G5-C calibrated | G1-C，Val40 拟合的 Platt logistic 校准，阈值 0.638252 | G1-C best epoch 15 | 分类器 Train158，校准 Val40 | 无新增训练 | N/A | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 低于 2 s | COMPLETE |
| G5-G3A calibrated | G3-A 匹配分类器，Val40 拟合的 Platt logistic 校准，阈值 0.641818 | G3-A best epoch 15 | 分类器 Train158，校准 Val40 | 无新增训练 | N/A | 0.99250 / 0.975 / 1.000 / 0.950 / 0.97561 | 低于 2 s | COMPLETE |
| G5 blend | G1-C 与 G4-B staged，预设 0.25/0.75、0.5/0.5、0.75/0.25 | 已训练候选 | 基分类器 Train158，选权重 Val40 | 无新增训练 | N/A | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 低于 2 s | NO_GO |
| G6 Dev198 | G4-B + G1-C 结构，Train158+Val40 重训 | FlexiCT 官方预训练 | 198 | 20 / 1000 | N/A | Val40 不再独立 | 379.43 s | COMPLETE，未选 |

### 旧 Test200 分类

| 实验组 | 方法 | 样本 / epoch / steps | AUROC / ACC / SEN / SPE / F1，固定 0.5 | AUPRC / Brier / LogLoss / ECE | 时间 | 状态 |
|---|---|---:|---|---|---:|---|
| G1-A | CTA-GAN coarse + DeltaFusion | 200 / 20 / 800 | 0.91675 / 0.810 / 0.730 / 0.890 / 0.79348 | 0.91126 / 0.16854 / 1.31638 / 0.17419 | 约 54 s | COMPLETE |
| G1-B | G4-A full + DeltaFusion | 200 / 20 / 800 | 0.92525 / 0.820 / 0.760 / 0.880 / 0.80851 | 0.92203 / 0.15979 / 1.20574 / 0.16825 | 约 54 s | COMPLETE |
| G1-C | G4-B full + DeltaFusion | 200 / 20 / 800 | 0.91720 / 0.855 / 0.860 / 0.850 / 0.85572 | 0.91261 / 0.13185 / 0.90813 / 0.12976 | 约 54 s | COMPLETE |
| G3-A classifier | G3-A refiner matched DeltaFusion | 200 / 20 / 800 | 0.92170 / 0.850 / 0.850 / 0.850 / 0.85000 | 0.91794 / 0.13667 / 0.91844 / 0.12809 | 15.07 s | COMPLETE |
| G4-B staged | G1-C local + global MIL head | 200 / 25 / 3950 | 0.90830 / 0.840 / 0.810 / 0.870 / 0.83505 | 0.90661 / 0.14549 / 0.89254 / 0.14420 | 977.3 s | NO_GO |
| G5 blend | G1-C 与 G4-B staged，0.5/0.5 作为并列 Val 方案 | 200 / 无新增训练 | 0.91630 / 0.840 / 0.820 / 0.860 / 0.83673 | 0.91252 / 0.13206 / 0.78975 / 0.12947 | 低于 2 s | NO_GO |
| G5-C calibrated | G1-C 正斜率 logit 校准，冻结 Val40 阈值 0.638252 | 200 / 无新增训练 | 0.91725 / 0.860 / 0.850 / 0.870 / 0.85859 | 0.91309 / 0.12808 / 0.66711 / 0.12286 | 低于 2 s | COMPLETE，SELECTED |
| G5-G3A calibrated | G3-A 匹配分类器校准，冻结 Val40 阈值 0.641818 | 200 / 无新增训练 | 0.92170 / 0.855 / 0.830 / 0.880 / 0.85128 | 0.91794 / 0.13078 / 0.63385 / 0.11862 | 低于 2 s | COMPLETE，未选 |
| G6 Dev198 | G4-B + DeltaFusion，198 例重训 | 200 / 20 / 1000 | 0.92275 / 0.825 / 0.790 / 0.860 / 0.81865 | 0.91109 / 0.16144 / 1.36382 / 0.16545 | 15.07 s | COMPLETE，未选 |

G5-C 的固定 0.5 结果为 0.91725 / 0.850 / 0.850 / 0.850 / 0.85000。正斜率校准基本保持排序，阈值只在开发协议内固定，不能改善单调模型的理论 AUROC。G1-C 原始固定 0.5 结果保留为主对照。

### Val40 生成

| 实验组 | 方法 | 初始化或恢复方式 | 样本 / epoch / steps | ROI MAE / PSNR / SSIM | 辅助误差 | 时间 | 状态 |
|---|---|---|---:|---|---|---:|---|
| G1-A | CTA-GAN coarse | E07 CTA-GAN，生成器未重训 | 40 / N/A / N/A | 继承 E07 G1，145.484 / 27.763 / 0.6513，E08 未重复计算 | N/A | 复用 | COMPLETE |
| G1-B | G4-A full | E07 G4-A refiner | 40 / N/A / N/A | 继承 E07 G4-A，134.996 / 28.582 / 0.6793，E08 未重复计算 | N/A | 复用 | COMPLETE |
| G1-C、G2-A | G4-B full native output | E07 G4-B refiner，原始空间 full 恢复 | 40 / N/A / N/A | 132.7838 / 28.8649 / 0.680615 | edge 19.0938，非 ROI 采样 MAE 68.4315 | 1151.31 s | COMPLETE |
| G2-B | G4-B native residual restoration | 同一 coarse 与 refiner，HU 空间 `C_native+U(R_low)` | 40 / N/A / N/A | 133.7152 / 28.7491 / 0.675303 | edge 20.8968，非 ROI 采样 MAE 68.1907 | 1151.32 s | NO_GO |
| G3-A | E07 G4-B 等预算继续训练 | E07 G4-B best，旧目标和旧采样 | 40 / 5 / 1580 patch | 131.8388 / 28.9647 / 0.682589 | edge 19.4218，非 ROI 采样 MAE 68.1831 | 503.13 s | COMPLETE |
| G3-B | 独立 ROI L1、增强加权和 ROI 梯度 | E07 G4-B best，同步 5 epoch、1580 patch | 40 / 5 / 1580 patch | 137.2495 / 28.4321 / 0.668768 | edge 19.4181，非 ROI 采样 MAE 70.1676 | 501.19 s | NO_GO |

### 旧 Test200 生成

| 实验组 | 方法 | 样本 / epoch / steps | ROI MAE / PSNR / SSIM | 全图 MAE / PSNR / SSIM | 时间 | 状态 |
|---|---|---:|---|---|---:|---|
| G1-A | E07 CTA-GAN coarse，复用相同权重和同协议指标 | 200 / N/A / N/A | 124.803 / 28.761 / 0.7015 | N/A | 复用 E07 | COMPLETE |
| G1-B | E07 G4-A full，复用相同权重和同协议指标 | 200 / N/A / N/A | 119.414 / 29.382 / 0.7223 | N/A | 复用 E07 | COMPLETE |
| G4-B native | E07 G4-B full，E08 统一原始空间评价 | 200 / N/A / N/A | 117.8168 / 29.6931 / 0.730785 | 67.2490 / 27.8315 / 0.827339 | 1774.62 s | COMPLETE |
| G3-A | E07 G4-B 初始化的等预算继续训练 | 200 / 5 / 1580 patch | 116.2982 / 29.8291 / 0.734164 | N/A，未保留完整 raw volume | 2186.14 s | COMPLETE，最佳独立 ROI |
| G2-B | native residual restoration | 200 / N/A / N/A | N/A，Val40 已判 NO_GO | N/A | 未执行 | DEFERRED |
| G3-B | 独立 ROI 监督 | 200 / 5 / 1580 patch | N/A，Val40 已判 NO_GO | N/A | 未执行 | DEFERRED |

G3-A 相对同一 E08 G4-B native Test200 结果下降 MAE 1.5186 HU，增加 PSNR 0.1360 dB，增加 SSIM 0.003379。由于 G3-A 的 Test200 推理阶段只保留了 ROI 评价结果，没有留下全部原始空间 NIfTI，未为它重复生成全图指标，也没有把它直接冒充最终提交生成器。

## 6. 与历史 E05 及 E07 比较

- E07 G4-B 旧 Test200 ROI 为 117.817 / 29.693 / 0.7308。E08 对同一生成权重、同一病例和统一原始空间输出得到 117.8168 / 29.6931 / 0.730785，差异在报告精度内，说明评价路径一致。
- E08 G3-A 进一步得到 116.2982 / 29.8291 / 0.734164。它是本轮生成 ROI 最佳候选，但 G3-A 的全图补充指标和最终匹配提交链路没有完整冻结。
- E07 G1 生成 ROI 为 124.803 / 28.761 / 0.7015，E07 G4-A 为 119.414 / 29.382 / 0.7223。E08 G4-B 保持 E07 的生成优势，G3-A 又进一步下降 MAE。
- E05 历史最佳分类为 AUROC 0.89645、ACC 0.815、SEN 0.790、SPE 0.840、F1 0.8103。E08 G1-C 固定 0.5 相对它增加 0.02075、0.040、0.070、0.010、0.04542。最终 G5-C 冻结阈值相对它增加 0.02080、0.045、0.060、0.030、0.04829。
- E07 G4-B 匹配分类为 AUROC 0.8393、ACC 0.720、SEN 0.530、SPE 0.910、F1 0.6543。E08 G1-C 端到端微调后 AUROC、ACC、SEN 和 F1 明显增加，SPE 下降 0.060。该变化与可训练 FlexiCT 和恢复的 Delta 门控共同相关，不能单独归因给生成器。
- E05 和 E07 的部分全图评价空间不同，历史全图数值不用于严格提升宣称。本文将 E08 原始空间 G4-B 全图指标作为补充，ROI 指标作为主要对照。

## 7. 各创新模块的真实贡献

- 端到端 DeltaFusion。G1-A、G1-B、G1-C 都完成 20 epoch，FlexiCT 编码器权重发生更新。三者 Test200 AUROC 分别为 0.91675、0.92525、0.91720。G1-B 的 AUROC 最高，G1-C 的 SEN、ACC 和 F1 更均衡，最终选择 G1-C。
- 原始空间残差恢复。G2-B 在 Val40 的 MAE、PSNR、SSIM 均低于 G2-A，标记 NO_GO。它没有被用于最终系统。
- 独立主动脉 ROI 监督。G3-B 同时改变了 ROI 监督和 70% ROI 邻域采样，Val40 低于 G3-A，不能宣称该损失单项有效。G3-A 只代表等预算继续训练和原目标，得到独立生成提升。
- 局部与全局融合。G4-B staged head 的 Val40 指标达到 0.9925 / 0.95 / 0.95 / 0.95 / 0.95，但 Test200 降为 0.9083 / 0.84 / 0.81 / 0.87 / 0.83505，未采用。该实验是分阶段冻结局部主干的患者级融合，不是联合端到端微调。
- G4 局部分支特征来自已在 Train158 拟合的 G1-C 模型，融合头不是 OOF 特征训练，Val40 表现可能乐观。没有宣称严格 OOF 融合性能。
- 概率与阈值。G5-C 校准将 Brier 从 0.13185 降至 0.12808、LogLoss 从 0.90813 降至 0.66711、ECE 从 0.12976 降至 0.12286。Val40 固定阈值确定为 0.638252，Test200 仅作开发报告。5-fold 阈值诊断的 G1-C 中位数为 0.575、范围 0.30 至 0.80，提示阈值仍有不确定性。
- Dev198 重训。G6 的 AUROC 达到 0.92275，但 SEN 0.790、F1 0.81865，校准也弱于 Train158 版本，因此保留 Train158 G1-C 作为最终分类器。

## 8. 双 PPU 并行效率和资源策略

- cgroup v1 有效硬上限为 180388626432 bytes，即 168.00 GiB。补充指令将 E08 软控制线改为 110 GiB 正常、125 GiB 预警、130 GiB 禁止新增、135 GiB 主动释放、140 GiB 紧急控制。恢复条件为低于 110 GiB 并稳定 30 秒。140 GiB 是主动控制上限，不是 OOM 不发生的保证。
- E08 的 `resource_guard.py`、`safe_runner.py` 和 `resource_limits.json` 均已局部更新。新守护 PID 为 2612178，输出为 `runs/G0_preparation/resource_monitor_v2.csv`。旧 E08 守护在新守护心跳有效后退出，未出现保护空窗。E07 守护保持独立运行且未改动。
- 自检结果为 `success=true`，验证了进程组终止、子进程释放、checkpoint 恢复以及 110、125、130、135、140 GiB 边界动作。新增配置允许最多 4 个正式任务、每张 PPU 最多 2 个任务、最多 1 个全体积预处理任务，PPU 预算上限为实测容量的 82%。线程仍为 OMP、MKL、OpenBLAS、ITK 各 2，DataLoader 默认 0 worker、无 pinned memory、无 persistent worker。
- E08 全程 cgroup 当前内存峰值为 69781929984 bytes，即 64.99 GiB，占 168 GiB 的 38.68%。监控字段的独立峰值为匿名内存 12.84 GiB、文件页缓存 54.18 GiB、共享内存 0.026 GiB。新策略切换后的 v2 监控峰值为 57.90 GiB。旧E08监控记录6个短暂 `growth_warning` 样本，没有触发进程组终止、125 GiB以上内存阈值或OOM。failcnt、oom、oom_kill、under_oom 均为 0，没有新的容器重启证据。
- `ppu-smi` 报告每张卡 98304 MiB。全程 PPU0 峰值约 26.83 GiB，PPU1 峰值约 43.54 GiB，两个设备在正式训练或生成阶段均出现 100% 利用率采样。
- 全程 cgroup CPU 使用峰值为 41.61% 的 24 核配额；峰值磁盘占用约 69.1%，剩余约 1.15 TB。训练阶段 PPU 有 100% 利用率采样，缓存或评价阶段通过有限队列逐病例处理，没有观测到因 worker 扩增而造成的 CPU 饱和。没有单独的 DataLoader 等待或设备空转追踪指标，因此不把利用率采样解读为不存在短时数据等待。
- 已注册任务的实际最大并发为 3 个，按设备最大并发为 PPU0 2 个、PPU1 2 个。补充策略切换后剩余工作主要是轻量评价、校准和单病例入口核验，没有为填满设备而重复启动低价值重型任务，因此没有可归因于新策略的整体吞吐量增益测量。已测有效吞吐包括 G3-A 398 例缓存约 598.1 例/小时、G3-A Test200 ROI 约 329.4 例/小时、G4-B 全图 Test200 约 405.7 例/小时。
- 一次全卷积 staged 特征实现因重复哈希过慢停止，修复缓存签名后 `fusion_C_final` 正式完成。没有发生 OOM，也没有改变生成器 batch=1 协议。

## 9. 最佳生成器

独立 ROI 指标最佳为 G3-A 继续训练精修器。

- 权重：`runs/G3_roi_refinement/A/best.pt`
- 初始化：E07 G4-B 主动脉先验精修器
- 训练：Train158，5 epoch，1580 patch steps，patch `64x96x96`，batch 1，LR `1e-4`
- Test200 ROI：MAE 116.2982 HU、PSNR 29.8291 dB、SSIM 0.734164
- 文件大小：14,008,117 bytes
- SHA256：`abea1e922291d0af95fb0dab2fabe968ce466063c4e8d7faee31b89818b34ee0`

完整比赛系统采用已完成全图原始空间核验的 E07 G4-B 生成链路。其 Test200 ROI 为 117.8168 / 29.6931 / 0.730785，全图为 67.2490 / 27.8315 / 0.827339。

## 10. 最佳分类器

最终冻结分类器为 G1-C 的 E05 风格端到端 DeltaFusion。

- 权重：`runs/G1_end_to_end/C_G4B/best.pt`
- 训练：Train158，20 epoch，800 steps，best epoch 15，BF16，有效 batch 4
- Test200 固定 0.5：0.91720 / 0.855 / 0.860 / 0.850 / 0.85572
- Test200 校准后冻结阈值：0.91725 / 0.860 / 0.850 / 0.870 / 0.85859
- 校准：slope `0.7106772659054785`，intercept `-0.04850338779903138`，阈值 `0.6382523927052367`
- 文件大小：578,396,832 bytes
- SHA256：`df7610ac744ebf0ef927cb68b4d6d5259a2373c06d57607bdf428fea53e947f7`

## 11. 最佳完整比赛系统

冻结名称为 `E08-G4B-native-G1C-logit-calibrated`。流程为 E07 CTA-GAN coarse、E07 G4-B 主动脉先验 refiner 的 full 原始空间恢复、E08 G1-C 1.5 mm 端到端 DeltaFusion、Val40 拟合的 logit 校准和统一阈值。最终系统没有使用 G4 staged 融合头，也没有使用 G2-B 残差恢复。

匹配权重和配置如下。

- 生成器：`../experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt`
- 精修器：`../experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`
- 分类器：`runs/G1_end_to_end/C_G4B/best.pt`
- 冻结配置：`final_selection/system_config.json`
- Test200 ROI：117.8168 HU、29.6931 dB、0.730785
- Test200 全图：67.2490 HU、27.8315 dB、0.827339
- Test200 分类固定阈值：AUROC 0.91720、ACC 0.855、SEN 0.860、SPE 0.850、F1 0.85572
- Test200 分类冻结阈值：AUROC 0.91725、ACC 0.860、SEN 0.850、SPE 0.870、F1 0.85859
- 入口探针使用任意命名的 `E08_probe_001.nii.gz`，输入和输出均为 `512x512x430`，affine 匹配，输出 HU 范围为 `[-1000, 2011.1504]`，推理耗时 24.15 s，概率 0.0123803，类别 0。

## 12. 手动备份清单

用户负责备份以下必要文件。

- `runs/G1_end_to_end/C_G4B/best.pt`，578,396,832 bytes，最终分类器
- `../experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt`，45,489,475 bytes，SHA256 `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521`
- `../experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`，14,007,029 bytes，SHA256 `7d0636f87185c3ada67a55e674a5eca537ea6f60d17e07ebcc6b156c7356a672`
- `final_selection/system_config.json`，冻结谱系、校准和阈值
- `final_selection/infer_ncct_only.py` 和 `final_selection/package_submission.py`
- `configs/dependencies.txt`，记录测试环境及只读E07依赖。最终推理需要E07 `code/`、`vendor/flexict/`源码路径和可用的PyTorch PPU运行时。G3训练复现另需E07 `envs/madunet_pkgs/`。
- `runs/G3_roi_refinement/A/best.pt`，14,008,117 bytes，独立 ROI 最佳生成候选
- `runs/G3_roi_refinement/classifier_G3A/best.pt`，578,396,768 bytes，G3-A 匹配分类备选
- 训练复现依赖 `../experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors`，576,020,060 bytes，SHA256 `973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47`
- 运行期间E08守护 PID 2612178 在最后一次采样后收到 SIGINT 并正常退出；E07守护进程仍运行且未修改。

最终分类器、CTA-GAN、G4-B refiner 和 FlexiCT 权重已做一次 SHA256 完整性核验。没有执行自动异地备份、GitHub 推送或恢复演练。

## 13. 尚未完成及下一步建议

- 官方 ROI、HU 截断、归一化和提交 schema 仍未知。提交前需要按官方 schema 调整打包文件名和字段。
- 新 Test80 尚未上传，本轮没有生成新 Test80 正式结果。
- G4-C 有限主干解冻未启动。G4-B staged 分支 Test200 低于 G1-C，暂不建议在当前窗口追加重型训练。
- G3-B 在 Val40 低于基座，G2-B 在 Val40 低于 full 恢复，均已保留结果并标记 NO_GO。
- G3-A 具有最佳独立 ROI，但缺少完整 Test200 原始空间全图评价。若后续时间允许，应在不改变缓存谱系的前提下补齐 G3-A 的全图和匹配提交核验，再决定是否替换生成分支。
- 阈值使用 Val40 固定协议，Test200 结果只用于允许的开发调优，不宣称盲测泛化。

## 正式推理和打包命令

```bash
python experiments/experiment08_aorta_fidelity_robust_diagnosis/final_selection/infer_ncct_only.py \
  --input-dir <NCCT_DIR> \
  --output-dir <OUTPUT_DIR> \
  --config experiments/experiment08_aorta_fidelity_robust_diagnosis/final_selection/system_config.json \
  --device cuda:0

python experiments/experiment08_aorta_fidelity_robust_diagnosis/final_selection/package_submission.py \
  --input-dir <NCCT_DIR> \
  --inference-dir <OUTPUT_DIR> \
  --output-dir <PACKAGE_DIR>
```

官方提交 schema 未发布前，以上 ZIP 仅表示本地打包接口。入口不会读取真实 CTA、标签、Test200 ROI 或历史预测 CSV。
