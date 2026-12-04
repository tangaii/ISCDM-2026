# ISICDM-2026 Challenge 4 实验 11 报告

## A. STATUS

整体状态 **COMPLETE_WITH_LIMITATIONS**。执行开始 **2026-12-04T21:01:24+08:00**，正式工作自 **2026-12-04T21:08:07+08:00**。
收尾时刻 **2026-12-05T03:46:38+08:00**（北京时间）。硬截止为 2026-12-05 09:00。
核心实验在硬截止前完成。

| 项目 | 状态 |
|---|---|
| cleanup | COMPLETE |
| G0-A | COMPLETE |
| G0-B | COMPLETE |
| G0-C | COMPLETE |
| G0-D | COMPLETE |
| G0-E | COMPLETE |
| G2-A | COMPLETE |
| G1-A | COMPLETE |
| Historical-G3-A | COMPLETE |
| G1-B | COMPLETE |
| G1-D | COMPLETE |
| G1-C | COMPLETE |
| G4-C | COMPLETE |
| G4-D | COMPLETE |
| G4-A | COMPLETE |
| G4-B | COMPLETE |
| G2-B-503 | COMPLETE |
| G2-B-1208 | NOT_STARTED |
| G2-C-503 | COMPLETE |
| G2-C-1208 | COMPLETE |
| G2-D-503 | COMPLETE |
| G2-D-1208 | COMPLETE |
| G2-E-503 | COMPLETE |
| G2-E-1208 | NOT_STARTED |
| G4-match-503 | COMPLETE |
| G4-match-1208 | NOT_STARTED |
| G3-A | COMPLETE |
| G3-B | COMPLETE |
| G3-C | COMPLETE |
| G3-D | COMPLETE |
| G3-E | COMPLETE |
| G3-F | COMPLETE |
| G4-matching | COMPLETE |
| G5 | COMPLETE |

## B. 历史大型文件清理

| 实验 | 清理前 GiB | 清理后 GiB | 释放 GiB | 主要清理内容 |
|---|---:|---:|---:|---|
| E07 | 169.142 | 167.996 | 1.145 | 训练状态、重复探针压缩包和中断临时体积 |
| E08 | 54.880 | 46.509 | 8.371 | 已完成训练的冗余续训状态 |
| E09 | 53.069 | 37.675 | 15.393 | 已完成训练的冗余续训状态 |
| E10 | 82.476 | 76.013 | 6.463 | 已完成训练的冗余续训状态 |

删除 28 个确认无后续依赖的单文件。磁盘可用 609.461 → 640.832 GiB，实际增加 31.371 GiB。59 项保护文件清理前后 SHA256 一致。保留 E07 评估 ROI、历史原空间底图、E08 共享 NCCT 以及 E09 corrected G3-A、E10 V5 缓存。保留依赖或无法确认用途的大文件详见逐文件记录。 [cleanup_report.md](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/cleanup_report.md)

## C. 实验目的

用同一 V5 原始局部精修器比较三种损失，并用同一病例的 V5 和 corrected G3-A 训练诊断模型，检验生成保真度和诊断跨域稳定性。

## D. 实验结论

生成最佳为 G4-D，旧 Test200 ROI MAE 106.225 HU（对冻结 V5 -1.518 HU）。旧 Test200 分类 AUROC 提高到 0.92880（G3-B）。

## E. 全部生成实验结果

各指标单元格按 MAE（HU）、PSNR（dB）、SSIM 顺序。局部训练耗时含逐轮验证，括号内为验证秒数。完整评价秒数为同一流中所有候选共用的病例时间，候选之间共享影像解码、底图和参考。

| 实验组 | 方法 | 轮数 / 更新 / 最佳轮 | Val40 ROI | Val40 全图 | 旧 Test200 ROI | 旧 Test200 全图 | 旧 Test200 4 mm ROI | Δ Test ROI 对冻结 V5 | 训练（验证） / 完整 Val / Test 秒 | 晋级 |
|---|---|---|---|---|---|---|---|---|---|---|
| G1-A | V5 冻结 | 0 / 0 / — | 125.474 / 29.604 / 0.714809 | 64.662 / 27.710 / 0.821596 | 107.742 / 30.837 / 0.767310 | 63.588 / 27.865 / 0.832024 | 97.138 / 30.942 / 0.752675 | 0.000 / 0.000 / 0.000000 | 0.0 (0.0) / 1,548.4 / 7,190.6 | GO |
| G1-B | 原损失续训 | 12 / 360 / 1 | 125.163 / 29.638 / 0.713999 | 64.662 / 27.710 / 0.821594 | 107.552 / 30.874 / 0.766813 | 63.587 / 27.865 / 0.832029 | 97.240 / 30.956 / 0.752446 | -0.190 / 0.037 / -0.000497 | 142.4 (1,201.7) / 1,548.4 / 7,190.6 | GO |
| G1-C | 原损失 + MSE | 12 / 360 / 1 | 125.811 / 29.526 / 0.714130 | 64.682 / 27.709 / 0.821545 | — | — | — | — | 144.5 (1,200.7) / 1,548.4 / — | NO_GO_PERFORMANCE |
| G1-D | 三轴梯度 + MSE | 12 / 360 / 1 | 125.797 / 29.528 / 0.714160 | 64.682 / 27.709 / 0.821545 | — | — | — | — | 138.1 (1,193.6) / 1,548.4 / — | NO_GO_PERFORMANCE |
| G4-A | 同 G1-A | 0 / 0 / — | 125.474 / 29.604 / 0.714809 | 64.662 / 27.710 / 0.821596 | 107.742 / 30.837 / 0.767310 | 63.588 / 27.865 / 0.832024 | 97.138 / 30.942 / 0.752675 | 0.000 / 0.000 / 0.000000 | 0.0 (0.0) / 1,548.4 / 7,190.6 | GO |
| G4-B | 最佳 G1 局部精修（G1-B） | 12 / 360 / 1 | 125.163 / 29.638 / 0.713999 | 64.662 / 27.710 / 0.821594 | 107.552 / 30.874 / 0.766813 | 63.587 / 27.865 / 0.832029 | 97.240 / 30.956 / 0.752446 | -0.190 / 0.037 / -0.000497 | 1,344.2 (1,201.7) / 1,548.4 / 7,190.6 | GO |
| G4-C | 90% V5 + 10% G3-A | 0 / 0 / — | 124.964 / 29.658 / 0.717405 | 64.071 / 27.791 / 0.823768 | — | — | — | — | 0.0 (0.0) / 1,165.1 / — | VAL_ONLY |
| G4-D | 75% V5 + 25% G3-A | 0 / 0 / — | 124.620 / 29.687 / 0.718958 | 63.512 / 27.898 / 0.826152 | 106.225 / 30.979 / 0.773456 | 62.731 / 28.008 / 0.836102 | 95.245 / 31.132 / 0.758804 | -1.518 / 0.143 / 0.006147 | 0.0 (0.0) / 1,165.1 / 7,190.6 | GO |
| Historical-G3-A | E08/E09 G3-A 保底 | — | 131.839 / 28.965 / 0.682589 | — | 116.298 / 29.829 / 0.734164 | 66.878 / 27.820 / 0.828048 | 103.008 / 30.221 / 0.721266 | 8.556 / -1.007 / -0.033146 | 0.0 (0.0) / — / — | baseline |

| 正式旧 Test200 候选 → 冻结 V5 | ΔMAE [95% CI] | ΔPSNR [95% CI] | ΔSSIM [95% CI] |
|---|---|---|---|
| G1-B | -0.190 [-0.508, +0.116] | +0.037 [+0.016, +0.060] | -0.000497 [-0.000974, -0.000018] |
| G4-D | -1.518 [-2.595, -0.573] | +0.143 [+0.073, +0.216] | +0.006147 [+0.004362, +0.008036] |

G1-B Val40 相对冻结 V5为 -0.310 / 0.034 / -0.000811。G1-C Val40 相对冻结 V5为 0.337 / -0.078 / -0.000680。G1-D Val40 相对冻结 V5为 0.323 / -0.077 / -0.000649。G4-C Val40 相对冻结 V5为 -0.510 / 0.054 / 0.002596。G4-D Val40 相对冻结 V5为 -0.854 / 0.083 / 0.004148。
每组使用同一 Best epoch13 初始化、同一采样计划、同一增强随机流。监督在原始 V5 主动脉邻域，选优按 Val40 原空间整数 HU 投影后 ROI MAE。增益候选限于 0.75、1.0、1.25。全量旧 Test200 最多选两组精修和一种融合，工程容差取 PSNR 0.10 dB 与 SSIM 0.002。
完整原空间评价以本轮复测的冻结 V5 为同队列晋级基准；历史 E10 锁定指标仍在汇总 JSON 中保留。
[生成结果与逐病例置信区间](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/results/generation/summary.json)

若局部精修组未晋级旧 Test200，其 Val40 指标和完整训练预算仍在表中。

## F. 全部分类实验结果

五元组顺序为 AUROC、ACC、SEN、SPE、F1。Val40 与旧 Test200 固定 0.5 列采用原始概率。冻结列采用 Val40 拟合或历史固定校准。耗时单位为秒。训练人数指每个成员独立训练人数。

| 候选 | 方法 | 训练域 → 推理域 | 人数 | seed | 更新 / Best | Val40 固定 0.5 | Val40 冻结 | Test200 固定 0.5 | Test200 冻结 | 冻结阈值 | 训练流程 / 验证 / Test 秒 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E09-503 | 历史匹配基线 | G3-A → G3-A | 158 | 503 | 800 / 600 | 0.99750 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92625 / 0.840 / 0.850 / 0.830 / 0.84158 | 0.92625 / 0.850 / 0.850 / 0.850 / 0.85000 | 0.5991497 | 414.2 / — / 21.2 |
| E10-503 | 历史匹配基线 | V5 → V5 | 158 | 503 | 800 / 600 | 0.99750 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92815 / 0.850 / 0.860 / 0.840 / 0.85149 | 0.92815 / 0.845 / 0.830 / 0.860 / 0.84264 | 0.6641469 | 331.1 / — / 17.0 |
| E10-1208 | 历史匹配基线 | V5 → V5 | 158 | 1208 | 800 / 800 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.92615 / 0.865 / 0.850 / 0.880 / 0.86294 | 0.92615 / 0.865 / 0.850 / 0.880 / 0.86294 | 0.5000000 | 324.0 / — / 24.3 |
| E10-2026 | 历史匹配基线 | V5 → V5 | 158 | 2026 | 800 / 400 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92020 / 0.840 / 0.870 / 0.810 / 0.84466 | 0.92020 / 0.840 / 0.870 / 0.810 / 0.84466 | 0.5000000 | 320.4 / — / 19.2 |
| G2-B-503 | 生成域交替 | V5+G3-A → V5 | 158 | 503 | 800 / 600 | 0.99000 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.99000 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.90715 / 0.835 / 0.870 / 0.800 / 0.84058 | 0.90715 / 0.825 / 0.820 / 0.830 / 0.82412 | 0.5000000 | 405.8 / 18.9 / 24.9 |
| G2-C-503 | 双域 BCE | V5+G3-A → V5 | 158 | 503 | 800 / 600 | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.91845 / 0.850 / 0.840 / 0.860 / 0.84848 | 0.91845 / 0.850 / 0.840 / 0.860 / 0.84848 | 0.5000000 | 437.5 / 15.9 / 22.9 |
| G2-C-1208 | 双域 BCE | V5+G3-A → V5 | 158 | 1208 | 800 / 800 | 1.00000 / 0.975 / 0.950 / 1.000 / 0.97436 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.91105 / 0.835 / 0.800 / 0.870 / 0.82902 | 0.91105 / 0.835 / 0.840 / 0.830 / 0.83582 | 0.1721747 | 444.2 / 13.2 / 21.5 |
| G2-D-503 | 双域 BCE + JS | V5+G3-A → V5 | 158 | 503 | 800 / 600 | 0.99750 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92025 / 0.845 / 0.880 / 0.810 / 0.85024 | 0.92025 / 0.845 / 0.880 / 0.810 / 0.85024 | 0.3403087 | 539.0 / 17.4 / 24.0 |
| G2-D-1208 | 双域 BCE + JS | V5+G3-A → V5 | 158 | 1208 | 800 / 600 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.90890 / 0.810 / 0.720 / 0.900 / 0.79121 | 0.90890 / 0.810 / 0.720 / 0.900 / 0.79121 | 0.5000000 | 435.7 / 14.8 / 28.2 |
| G2-E-503 | NCCT-only | NCCT → NCCT | 158 | 503 | 800 / 400 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.91210 / 0.860 / 0.860 / 0.860 / 0.86000 | 0.91210 / 0.860 / 0.860 / 0.860 / 0.86000 | 0.5838069 | 152.1 / 4.2 / 9.4 |
| G4-match-503 | 最优新增生成域匹配 | V5-G3A-fusion → V5-G3A-fusion | 158 | 503 | 800 / 600 | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.92205 / 0.845 / 0.820 / 0.870 / 0.84103 | 0.92205 / 0.845 / 0.820 / 0.870 / 0.84103 | 0.5000000 | 298.8 / 9.3 / 16.2 |
| E09-503-historical | 历史匹配基线 | G3-A → G3-A | 158 | 503 | 800 / 600 | 0.99750 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92625 / 0.840 / 0.850 / 0.830 / 0.84158 | 0.92625 / 0.860 / 0.850 / 0.870 / 0.85859 | 0.6514916 | 414.2 / — / 21.2 |
| E10-1208-historical | 历史匹配基线 | V5 → V5 | 158 | 1208 | 800 / 800 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.99500 / 0.975 / 0.950 / 1.000 / 0.97436 | 0.92615 / 0.865 / 0.850 / 0.880 / 0.86294 | 0.92615 / 0.870 / 0.870 / 0.870 / 0.87000 | 0.5000000 | 324.0 / — / 24.3 |
| E10-2026-historical | 历史匹配基线 | V5 → V5 | 158 | 2026 | 800 / 400 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.99750 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92020 / 0.840 / 0.870 / 0.810 / 0.84466 | 0.92020 / 0.840 / 0.870 / 0.810 / 0.84466 | 0.5000000 | 320.4 / — / 19.2 |
| G3-A | E10 三 seed 概率等权 | V5、V5、V5 → V5 | 158 / 158 / 158 | 503/1208/2026 | 800 / 600 / 800 / 800 / 800 / 400 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.92420 / 0.870 / 0.890 / 0.850 / 0.87255 | 0.92420 / 0.865 / 0.860 / 0.870 / 0.86432 | 0.6260661 | 预测复用 |
| G3-A-historical-raw | E10 三 seed 原始概率和固定 0.5 | V5、V5、V5 → V5 | 158 / 158 / 158 | 503/1208/2026 | 800 / 600 / 800 / 800 / 800 / 400 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 0.92420 / 0.870 / 0.890 / 0.850 / 0.87255 | 0.92420 / 0.870 / 0.890 / 0.850 / 0.87255 | 0.5000000 | 预测复用 |
| G3-B | E09 503 + V5 503 logit 等权 | G3-A、V5 → G3-A+V5 | 158 / 158 | 503/503 | 800 / 600 / 800 / 600 | 1.00000 / 0.950 / 1.000 / 0.900 / 0.95238 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.92880 / 0.855 / 0.880 / 0.830 / 0.85854 | 0.92880 / 0.865 / 0.850 / 0.880 / 0.86294 | 0.7247312 | 预测复用 |
| E10-Val-preselected-heterogeneous | E09 503 + V5 2026 logit 等权 | G3-A、V5 → G3-A+V5 | 158 / 158 | 503/2026 | 800 / 600 / 800 / 400 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.92830 / 0.855 / 0.880 / 0.830 / 0.85854 | 0.92830 / 0.855 / 0.870 / 0.840 / 0.85714 | 0.8183278 | 预测复用 |
| G3-C | 最佳跨域 + V5 503 概率等权 | V5+G3-A、V5 → V5 | 158 / 158 | 1208/503 | 800 / 800 / 800 / 600 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.92240 / 0.850 / 0.840 / 0.860 / 0.84848 | 0.92240 / 0.835 / 0.810 / 0.860 / 0.83077 | 0.5793094 | 预测复用 |
| G3-D | 最佳跨域 + V5 503 logit 等权 | V5+G3-A、V5 → V5 | 158 / 158 | 1208/503 | 800 / 800 / 800 / 600 | 1.00000 / 0.975 / 1.000 / 0.950 / 0.97561 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.92165 / 0.850 / 0.840 / 0.860 / 0.84848 | 0.92165 / 0.850 / 0.840 / 0.860 / 0.84848 | 0.7985883 | 预测复用 |
| G3-E | 最佳跨域 + NCCT-only 概率等权 | V5+G3-A、NCCT → V5+NCCT | 158 / 158 | 1208/503 | 800 / 800 / 800 / 400 | 1.00000 / 0.975 / 0.950 / 1.000 / 0.97436 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.91330 / 0.840 / 0.820 / 0.860 / 0.83673 | 0.91330 / 0.855 / 0.870 / 0.840 / 0.85714 | 0.1968877 | 预测复用 |
| G3-F | 最佳跨域 + V5 503 + NCCT-only 概率等权 | V5+G3-A、V5、NCCT → V5+NCCT | 158 / 158 / 158 | 1208/503/503 | 800 / 800 / 800 / 600 / 800 / 400 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 1.00000 / 1.000 / 1.000 / 1.000 / 1.00000 | 0.91970 / 0.860 / 0.860 / 0.860 / 0.86000 | 0.91970 / 0.860 / 0.860 / 0.860 / 0.86000 | 0.5000000 | 预测复用 |

| 候选 | 校准 | Test200 原始 AUPRC / Brier / LogLoss / ECE | Test200 冻结 AUPRC / Brier / LogLoss / ECE | Test200 冻结 TN / FP / FN / TP |
|---|---|---|---|---|
| E09-503 | platt | 0.92132 / 0.13446 / 0.85740 / 0.13601 | 0.92132 / 0.13362 / 0.80886 / 0.13676 | 85 / 15 / 15 / 85 |
| E10-503 | platt | 0.91926 / 0.13018 / 0.91135 / 0.13460 | 0.91926 / 0.12654 / 0.55083 / 0.13174 | 86 / 14 / 17 / 83 |
| E10-1208 | raw | 0.92512 / 0.13337 / 1.01191 / 0.14553 | 0.92512 / 0.13337 / 1.01191 / 0.14553 | 88 / 12 / 15 / 85 |
| E10-2026 | raw | 0.91270 / 0.13851 / 0.68182 / 0.12996 | 0.91270 / 0.13851 / 0.68182 / 0.12996 | 81 / 19 / 13 / 87 |
| G2-B-503 | platt | 0.89346 / 0.15025 / 0.98414 / 0.14951 | 0.89346 / 0.13933 / 0.53429 / 0.12403 | 83 / 17 / 18 / 82 |
| G2-C-503 | temperature | 0.91506 / 0.14542 / 0.99916 / 0.15442 | 0.91506 / 0.13745 / 0.61551 / 0.14222 | 86 / 14 / 16 / 84 |
| G2-C-1208 | raw | 0.90116 / 0.15402 / 1.27094 / 0.15524 | 0.90116 / 0.15402 / 1.27094 / 0.15524 | 83 / 17 / 16 / 84 |
| G2-D-503 | raw | 0.91478 / 0.14306 / 1.02219 / 0.14677 | 0.91478 / 0.14306 / 1.02219 / 0.14677 | 81 / 19 / 12 / 88 |
| G2-D-1208 | raw | 0.90680 / 0.17522 / 1.25730 / 0.18478 | 0.90680 / 0.17522 / 1.25730 / 0.18478 | 90 / 10 / 28 / 72 |
| G2-E-503 | temperature | 0.91472 / 0.12390 / 0.52790 / 0.11121 | 0.91472 / 0.13422 / 1.39181 / 0.13699 | 86 / 14 / 14 / 86 |
| G4-match-503 | temperature | 0.91275 / 0.14019 / 0.89625 / 0.15459 | 0.91275 / 0.12636 / 0.47137 / 0.10738 | 87 / 13 / 18 / 82 |
| E09-503-historical | historical_platt | 0.92132 / 0.13446 / 0.85740 / 0.13601 | 0.92132 / 0.13361 / 0.80832 / 0.13674 | 87 / 13 / 15 / 85 |
| E10-1208-historical | historical_platt | 0.92512 / 0.13337 / 1.01191 / 0.14553 | 0.92512 / 0.12053 / 0.55658 / 0.12831 | 87 / 13 / 13 / 87 |
| E10-2026-historical | historical_platt | 0.91270 / 0.13851 / 0.68182 / 0.12996 | 0.91270 / 0.13959 / 0.79262 / 0.13094 | 81 / 19 / 13 / 87 |
| G3-A | platt | 0.92227 / 0.11920 / 0.61462 / 0.11168 | 0.92227 / 0.12115 / 0.93648 / 0.11979 | 87 / 13 / 14 / 86 |
| G3-A-historical-raw | historical_raw | 0.92227 / 0.11920 / 0.61462 / 0.11168 | 0.92227 / 0.11920 / 0.61462 / 0.11168 | 85 / 15 / 11 / 89 |
| G3-B | platt | 0.92116 / 0.12523 / 0.84616 / 0.13321 | 0.92116 / 0.12097 / 0.60469 / 0.11744 | 88 / 12 / 15 / 85 |
| E10-Val-preselected-heterogeneous | raw | 0.92518 / 0.13373 / 0.73709 / 0.12964 | 0.92518 / 0.13373 / 0.73709 / 0.12964 | 84 / 16 / 13 / 87 |
| G3-C | raw | 0.91357 / 0.13193 / 0.89154 / 0.13557 | 0.91357 / 0.13193 / 0.89154 / 0.13557 | 86 / 14 / 19 / 81 |
| G3-D | raw | 0.91223 / 0.13561 / 1.03577 / 0.13434 | 0.91223 / 0.13561 / 1.03577 / 0.13434 | 86 / 14 / 16 / 84 |
| G3-E | temperature | 0.91475 / 0.12918 / 0.56359 / 0.12685 | 0.91475 / 0.13798 / 0.91416 / 0.14265 | 84 / 16 / 13 / 87 |
| G3-F | temperature | 0.91763 / 0.12396 / 0.53810 / 0.11816 | 0.91763 / 0.13706 / 1.37268 / 0.14269 | 86 / 14 / 14 / 86 |

| 新模型 | 训练期 backbone 调用 / 影像编码数 | PPU 峰值 GiB（allocated / reserved） | G3-A 旧 Test200 固定 0.5 | Val40 / 旧 Test200 平均绝对概率差 | 旧 Test200 均值 JS / 阈值分歧人数 |
|---|---|---|---|---|---|
| G2-B-503 | 1600 / 6320 | 8.612 / 10.158 | 0.91280 / 0.845 / 0.850 / 0.840 / 0.84577 | 0.006980 / 0.050083 | 0.019370 / 10 |
| G2-C-503 | 2400 / 9480 | 11.966 / 14.041 | 0.92410 / 0.835 / 0.800 / 0.870 / 0.82902 | 0.022249 / 0.049967 | 0.019599 / 11 |
| G2-C-1208 | 2400 / 9480 | 11.969 / 13.473 | 0.91480 / 0.845 / 0.820 / 0.870 / 0.84103 | 0.022075 / 0.051269 | 0.020265 / 12 |
| G2-D-503 | 2400 / 9480 | 11.966 / 14.041 | 0.91980 / 0.855 / 0.860 / 0.850 / 0.85572 | 0.010944 / 0.052220 | 0.021895 / 10 |
| G2-D-1208 | 2400 / 9480 | 11.969 / 13.473 | 0.91315 / 0.795 / 0.690 / 0.900 / 0.77095 | 0.008643 / 0.037480 | 0.012152 / 9 |
| G2-E-503 | 800 / 3160 | 5.227 / 6.203 | — | — / — | — |
| G4-match-503 | 1600 / 6320 | 8.612 / 10.158 | — | — / — | — |

G2-B 每例在 20 轮内分别进入两个生成域 10 次。G2-C/D 共享 NCCT 编码及增强流，以独立 sCTA 编码和各自 Delta 得到两个 logit。JS 在 float32 log 空间计算。G2-E 的病例预测只由 NCCT 得出。
首轮跨域方案按 Val40 固定训练评分决定第二 seed，G2-C 与 G2-D 首轮差值为 0.003，所以两组都走满第二 seed 的 800 次更新。有限 G3 集成的跨域成员按完成正式预测模型的 Val40 固定训练评分选取。E09+V5 seed2026 是 E10 Val40 预选异构候选，E09+V5 seed503 是 E10 保存的旧 Test200 探索候选。
[分类全部校准及诊断结果](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/results/diagnosis/summary.json)

| 跨域模型 | G3-A Val40 固定 0.5 | G3-A Test200 固定 0.5 | V5 与 G3-A Test200 AUROC 差 | 训练 JS epoch 1 → 20 |
|---|---|---|---:|---|
| G2-B-503 | 0.98500 / 0.950 / 1.000 / 0.900 / 0.95238 | 0.91280 / 0.845 / 0.850 / 0.840 / 0.84577 | -0.00565 | — |
| G2-C-503 | 0.98750 / 0.925 / 0.900 / 0.950 / 0.92308 | 0.92410 / 0.835 / 0.800 / 0.870 / 0.82902 | -0.00565 | 0.002708 → 0.002618 |
| G2-D-503 | 0.99250 / 0.950 / 0.950 / 0.950 / 0.95000 | 0.91980 / 0.855 / 0.860 / 0.850 / 0.85572 | +0.00045 | 0.002829 → 0.002029 |
| G2-C-1208 | 0.99750 / 0.950 / 0.900 / 1.000 / 0.94737 | 0.91480 / 0.845 / 0.820 / 0.870 / 0.84103 | -0.00375 | 0.003507 → 0.004103 |
| G2-D-1208 | 0.99500 / 0.950 / 0.900 / 1.000 / 0.94737 | 0.91315 / 0.795 / 0.690 / 0.900 / 0.77095 | -0.00425 | 0.003373 → 0.006799 |

## G. 患者级配对分析

2000 次 Bootstrap，差值方向为候选减基线。AUROC 用分层患者重抽样，ACC 用成对患者重抽样。McNemar 使用双侧精确检验。以下为原始固定 0.5 与正式冻结阈值。

| 候选 → 基线 | 操作点 | ΔAUROC [95% CI] | ΔACC [95% CI] | McNemar p | Pearson / Spearman | 候选独对 / 基线独对 / 共同错 |
|---|---|---|---|---|---|---|
| G2-C-503 → G2-B-503 | fixed_0_5 | +0.01130 [-0.00340, +0.02651] | +0.01500 [-0.01500, +0.04500] | 0.5078 | 0.9404 / 0.9726 | 6 / 3 / 27 |
| G2-C-503 → G2-B-503 | val_frozen | +0.01130 [-0.00340, +0.02651] | +0.02500 [-0.00500, +0.05500] | 0.1797 | 0.9596 / 0.9726 | 7 / 2 / 28 |
| G2-D-503 → G2-C-503 | fixed_0_5 | +0.00180 [-0.01005, +0.01425] | -0.00500 [-0.03500, +0.02500] | 1.0000 | 0.9332 / 0.9826 | 4 / 5 / 26 |
| G2-D-503 → G2-C-503 | val_frozen | +0.00180 [-0.01005, +0.01425] | -0.00500 [-0.03500, +0.02500] | 1.0000 | 0.9368 / 0.9826 | 4 / 5 / 26 |
| G2-D-1208 → G2-C-1208 | fixed_0_5 | -0.00215 [-0.01585, +0.01125] | -0.02500 [-0.06500, +0.01000] | 0.3018 | 0.9003 / 0.9804 | 5 / 10 / 28 |
| G2-D-1208 → G2-C-1208 | val_frozen | -0.00215 [-0.01585, +0.01125] | -0.02500 [-0.07000, +0.02000] | 0.3833 | 0.9003 / 0.9804 | 8 / 13 / 25 |
| G3-C → G3-A-historical-raw | fixed_0_5 | -0.00180 [-0.01410, +0.00940] | -0.02000 [-0.04500, +0.00000] | 0.2188 | 0.9770 / 0.9746 | 1 / 5 / 25 |
| G3-C → G3-A-historical-raw | val_frozen | -0.00180 [-0.01410, +0.00940] | -0.03500 [-0.07000, -0.01000] | 0.0391 | 0.9770 / 0.9746 | 1 / 8 / 25 |
| G3-E → G3-A-historical-raw | fixed_0_5 | -0.01090 [-0.02690, +0.00350] | -0.03000 [-0.06000, -0.00500] | 0.0703 | 0.9635 / 0.9673 | 1 / 7 / 25 |
| G3-E → G3-A-historical-raw | val_frozen | -0.01090 [-0.02690, +0.00350] | -0.01500 [-0.04000, +0.00500] | 0.3750 | 0.9575 / 0.9673 | 1 / 4 / 25 |
| G3-F → G3-C | fixed_0_5 | -0.00270 [-0.01390, +0.00790] | +0.01000 [-0.01000, +0.03000] | 0.6250 | 0.9942 / 0.9714 | 3 / 1 / 27 |
| G3-F → G3-C | val_frozen | -0.00270 [-0.01390, +0.00790] | +0.02500 [+0.00500, +0.05000] | 0.0625 | 0.9857 / 0.9714 | 5 / 0 / 28 |
| G3-F → G3-A-historical-raw | fixed_0_5 | -0.00450 [-0.01780, +0.00740] | -0.01000 [-0.03000, +0.01000] | 0.6250 | 0.9791 / 0.9720 | 1 / 3 / 25 |
| G3-F → G3-A-historical-raw | val_frozen | -0.00450 [-0.01780, +0.00740] | -0.01000 [-0.03000, +0.01000] | 0.6250 | 0.9676 / 0.9720 | 1 / 3 / 25 |
| G3-B → G3-A-historical-raw | fixed_0_5 | +0.00460 [-0.00855, +0.01785] | -0.01500 [-0.03500, +0.00000] | 0.2500 | 0.9741 / 0.9756 | 0 / 3 / 26 |
| G3-B → G3-A-historical-raw | val_frozen | +0.00460 [-0.00855, +0.01785] | -0.00500 [-0.03012, +0.02000] | 1.0000 | 0.9734 / 0.9756 | 3 / 4 / 23 |
| G3-F → E10-1208-historical | fixed_0_5 | -0.00645 [-0.02315, +0.00945] | -0.00500 [-0.03512, +0.02500] | 1.0000 | 0.9307 / 0.9565 | 5 / 6 / 22 |
| G3-F → E10-1208-historical | val_frozen | -0.00645 [-0.02315, +0.00945] | -0.01000 [-0.04500, +0.02000] | 0.7539 | 0.9296 / 0.9565 | 4 / 6 / 22 |
| E10-1208-historical → G3-B | fixed_0_5 | -0.00265 [-0.01755, +0.01330] | +0.01000 [-0.02512, +0.04500] | 0.7905 | 0.9011 / 0.9643 | 8 / 6 / 21 |
| E10-1208-historical → G3-B | val_frozen | -0.00265 [-0.01755, +0.01330] | +0.00500 [-0.03500, +0.04500] | 1.0000 | 0.9304 / 0.9643 | 8 / 7 / 19 |

旧 Test200 V5 域里，seed503 双域 BCE 对交替训练的 AUROC 差为 +0.01130 [-0.00340, +0.02651]。加 JS 的 AUROC 差 seed503 为 +0.00180 [-0.01005, +0.01425]，seed1208 为 -0.00215 [-0.01585, +0.01125]。两域平均概率差在 seed503 略升，在 seed1208 下降。
加入 NCCT-only 成员得到 G3-F。对 G3-C，旧 Test200 冻结阈值下前者独对 5 例，后者独对 0 例，ACC 差 +0.02500 [+0.00500, +0.05000]，McNemar 双侧 p=0.0625，AUROC 差 -0.00270 [-0.01390, +0.00790]。

[全部正式开发配对统计](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/results/diagnosis/paired_statistics.json)

## H. 双卡资源利用及运行效率

清理检查加实际删除约 3 分 8 秒，删除阶段 30 秒。正式工作至本次记录 398.5 分钟。从资源监控开始至收尾，全周期 cgroup 瞬时峰值 149.652 GiB，文件页缓存峰值 147.416 GiB，匿名内存峰值 19.286 GiB。该峰值出现在正式重负载准入前的 G0 阶段，超过 130 GiB 目标；守护回收继承页缓存后，正式阶段 cgroup 峰值为 107.643 GiB，文件缓存 100.148 GiB，匿名内存 19.286 GiB，内核计数 0.000 GiB（cgroup v1 暴露值），容器限制 168 GiB。正式工作前继承的页缓存使守护首段峰值达到 149.652 GiB，按文件建议回收后再准入。
PPU0/PPU1 采样峰值 27.983/37.521 GiB。最高并发 6 个（卡 0 最多 3，卡 1 最多 3，重型体积流最多 1）。OOM 0，failcnt 增量 0。定向页缓存回收 7 次，正式期 6 次，正式预警层级跃升 0 次，守护停止正式任务 0 次；监控累计告警计数为 {'reclaims': 7, 'warnings': 1, 'blocks': 1, 'stops': 1, 'emergency': 1}。E11 独立目录已分配 62.349 GiB。
130 GiB 正式期上限满足。E10 至少观察到 153.9 GiB cgroup 使用，PPU 峰值约 9.91/38.50 GiB。E11 并行运行分类与共享生成缓存，V2/V4 和先验仅按病例处理，主要耗时来自整图 NIfTI 解码、先验及局部 HU 复原、CPU 原空间评价。分类预算和每组耗时见 F。任务记录包含 V5 共享缓存和评价流的起止时间。 [资源采样](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/operations/resource.csv) [资源守护事件](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/operations/resource_events.jsonl)

资源守护采样覆盖正式训练、生成评价及首份完整终稿写入。随后依据全周期资源峰值更新整体状态为 COMPLETE_WITH_LIMITATIONS，仅重写报告和项目总结。最后一次采样 2026-12-05T03:40:56+08:00。
- G1-cache-native-context 耗时 1,773.5 秒。2026-12-04T21:29:47.882245+08:00 — 2026-12-04T21:59:21.411649+08:00。
- G1-cache-memoized 耗时 1,864.6 秒。2026-12-04T21:59:22.663204+08:00 — 2026-12-04T22:30:27.271701+08:00。
- G4-val-finite-fusion 耗时 1,175.9 秒。2026-12-04T23:37:29.544935+08:00 — 2026-12-04T23:57:05.416014+08:00。
- G1-full-Val40 耗时 1,556.3 秒。2026-12-04T23:57:05.743680+08:00 — 2026-12-05T00:23:02.029170+08:00。
- G1-G4-full-Test200 耗时 7,201.7 秒。2026-12-05T00:23:02.330420+08:00 — 2026-12-05T02:23:04.051690+08:00。
- G4-match-cache-Train158-Val40 耗时 1,752.0 秒。2026-12-05T02:36:49.414329+08:00 — 2026-12-05T03:06:01.402841+08:00。
- G4-match-cache-Test200 耗时 1,433.0 秒。2026-12-05T03:07:02.649515+08:00 — 2026-12-05T03:30:55.629411+08:00。

## I. 最终最优系统

- 独立生成最优 G4-D。匹配单分类器 G4-match-503，输入生成域 V5-G3A-fusion。
- Val40 预冻结最优 G3-F，可部署共享集成最优 G3-F。
- 旧 Test200 开发 AUROC 最高 G3-B，本地综合得分最高 E10-1208-historical，冻结概率 Brier 最低 G3-A-historical-raw。
- 最终推荐 System C，分类候选 G3-A-historical-raw。在有限旧 Test200 开发比较中，推荐晋级需保持预设本地综合分并将 AUROC 下降限制在 0.001 以内，使用 Val40 冻结的参数。
- 历史保底为 E09 G3-A + seed503，独立生成单独使用的 System D 未建立。 [历史保底配置](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/historical_e09.json)

- 系统 A 使用 V5-G3A-fusion，single，temperature，slope 0.455257949708，intercept 0，阈值 0.5。 [system_A.json](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/system_A.json)
- 系统 B 使用 V5，probability_mean，temperature，slope 2.83429745259，intercept 0，阈值 0.5。 [system_B.json](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/system_B.json)
- 系统 C 使用 V5，probability_mean，raw，slope 1，intercept 0，阈值 0.5。 [system_C_v5_three_seed.json](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/system_C_v5_three_seed.json)
- 系统 historical 使用 G3-A，single，platt，slope 0.951245333135，intercept -0.845855420901，阈值 0.651491607684。 [historical_e09.json](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/historical_e09.json)

推荐配置 SHA256 `a65667befddd38acd614f47b314a3a9e19ab84ab7e75928f57d8b75a209b78dc`。

| 权重角色 | 实际文件 | SHA256 |
|---|---|---|
| classifier_0 | [experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G4-match/seed503/best.pt](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G4-match/seed503/best.pt) | `c8fd51d9b98f0c9d97ea83a863ca4df203bc259ddaa13c580c3a2a48eae0a1bc` |
| flexict | [experiments/experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors](/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors) | `973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47` |
| g1 | [experiments/experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt](/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt) | `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521` |
| g3a_refiner | [experiments/experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt](/model/ISCDM-2026/experiments/experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt) | `abea1e922291d0af95fb0dab2fabe968ce466063c4e8d7faee31b89818b34ee0` |
| totalseg_crop | [experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth](/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth) | `3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270` |
| totalseg_fast | [experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth](/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth) | `1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac` |
| v2 | [experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_improved_v2/generator_best.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_improved_v2/generator_best.pt) | `35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce` |
| v4 | [experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_structure_v4/generator_blend.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_structure_v4/generator_blend.pt) | `a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233` |
| v5_refiner | [experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt) | `fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263` |
| classifier_0 | [experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G2-C/seed1208/best.pt](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G2-C/seed1208/best.pt) | `a2ae5550a6064136b84907510a4066b8a2405722bc15ab636112f38509d789f4` |
| classifier_0, classifier_1 | [experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed503/best.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed503/best.pt) | `3912315a506d3e33fe285c3e851418cba3fc337c86fa5b189abebef2b6371353` |
| classifier_2 | [experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G2-E/seed503/best.pt](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G2-E/seed503/best.pt) | `549dd0528c3c5d108d7c5407ae7e689bc86c80495e53f4a651a78b6563054955` |
| classifier_1 | [experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed1208/best.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed1208/best.pt) | `492a5c07e7d02a9f96effe2bb21d017a25151ead00df025f6fa453cc0e8b8603` |
| classifier_2 | [experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed2026/best.pt](/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed2026/best.pt) | `a0f03ca61d466290fadb79602bf8e4c9ed04171e0ae06a8b4ce7bb7906b18597` |
| classifier_0 | [experiments/experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt](/model/ISCDM-2026/experiments/experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt) | `8a29caeb070d4ca2cfcf78ac1ae912b9965608d6a56a1fd16cf4134ab379ccfa` |

正向入口只需要 NCCT 数据和上述权重。组装完成后直接使用以下命令。

```bash
cd '/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis'
CONFIG='/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/final_selection/system_C_v5_three_seed.json'
INPUT="/绝对路径/待预测NCCT"
OUTPUT="/绝对路径/E11输出"
python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --device cuda:0 --shards 2 --shard 0 &
PPU0_PID=$!
python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --device cuda:1 --shards 2 --shard 1 &
PPU1_PID=$!
wait "$PPU0_PID" && wait "$PPU1_PID" && python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --shards 2 --merge
```

单病例把 `--input-dir` 换成 `--input /绝对路径/病例.nii.gz` 并省略分片参数。输出位于 `scta/` 和 `diagnosis_predictions.csv`。重复运行相同分片会校验并复用已提交病例。

[实际推荐配置 NCCT-only 验收](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/results/G5_recommended_probe.json)

推荐配置实际从 NCCT 出发验收 4 例，覆盖普通、厚层、长扫描及夹层阳性。分片合并、断点复用、错误配置和缺分片的拒绝记录均可核对。 [验收记录](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/runs/G5/acceptance.json)


## J. 审计与限制

- 修复项目根路径，冻结配置严格校验实际加载路径、每项权重 SHA256 及必要源码 SHA256。入口支持 float64 原始概率等权、完整队列分片合并及病例级断点，合并检查模型和病例输出身份。
- E08 NCCT 的实际裁剪顺序经张量回放确认可用。E09 corrected G3-A 复用 corrected 1.5 mm 数据。V5 有 22 例旧 sidecar 缺少同时生成证据，经原始三权重链重放后分类张量全等。先验绑定 NCCT 内容、TotalSegmentator 2.11.0、Dataset297/298 权重和分割实现。原始 V2/V4 局部训练缓存缺失，已按原链统一补建。
- V5 首例在重放时出现完整 HU 数组哈希差异。G4 匹配缓存因此改用 E10 带可信源文件、V2/V4/V5 权重、生成协议、输出哈希和几何身份的原空间结果；并逐例核对源影像身份及与已审计分类物理视图逐位一致，Train158、Val40、旧 Test200 均完成。新生成域迁移分析的候选别名来源筛选也已修正并完整重跑。
- G3-A 历史保底的 Val40 复用 E07 低网格。独立 NCCT-only 探针的 Val40 logit 可复现，实测旧输入差异见探针记录。选用 V5 链路的配置不依赖历史 G3-A 入口。 [历史保底核验](/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/results/G0_e09_probe.json)
- 上游冻结 V5 采用 Train160 谱系。E11 新增训练固定 Train158，并维持历史两例重复配对的排除。Val40 仅用于选优与校准。旧 Test200 是开发队列。本地 E07 主动脉参考掩膜为代理 ROI，综合分类评分为本地指标。
- 当前官方 Challenge Four 页面抓取未提供可读取的规则正文。sCTA 提交格式、官方指标聚合权重、生成与分类是否必须共用同一内部生成链及独立链路权限均待赛题方确认。本轮冻结优先采用同一生成链路。 [官方赛题 4](https://www.imagecomputing.org/isicdm2026/#/Challenge/Four)

## K. 总结更新

E11 在独立目录中实施。历史关键权重及必要缓存完整，新 Test80 保持隔离。表中空缺对应无正式记录的指标。实际数据来自对应模型及运行记录。项目总结已随最终报告追加。 [总结](/model/ISCDM-2026/总结)

- Val40 原空间复测的冻结 V5 SSIM 为 0.714809303，E10 历史锁定值为 0.714809303，差值 +0.000000000。MAE、PSNR 与历史记录一致。候选晋级采用本轮同队列原空间冻结 V5 作为基准。
- 旧 Test200 原空间复测的冻结 V5 SSIM 为 0.767309893，E10 历史锁定值为 0.767309893，差值 +0.000000000。MAE、PSNR 与历史记录一致。候选晋级采用本轮同队列原空间冻结 V5 作为基准。