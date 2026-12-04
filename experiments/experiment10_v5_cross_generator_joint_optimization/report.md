# ISICDM-2026 Challenge 4 实验10报告

## A. STATUS

实验10在独立目录完成核心冻结V5生成复现、统一评价、V5匹配DeltaFusion三种完整Train158训练、跨生成谱系集成、有限校准分析、Dev198-600对照以及最终NCCT-only推理入口。截止记录为北京时间2026-12-04 20:01，早于硬截止21:00。新Test80未访问。

| 组别 | 状态 | 说明 |
|---|---|---|
| G0 | COMPLETE | V5提交、三份权重SHA256、TotalSegmentator复用、双卡代表性推理检查完成 |
| G1 | COMPLETE_WITH_LIMITATIONS | V4和V5完整生成评价完成，G1-D/E/F/G未启动正式融合评价 |
| G2 | COMPLETE | 三个V5 seed均完成Train158、20 epoch、800 updates及Val40/Test200患者级评价，另有跨谱系迁移对照 |
| G3 | COMPLETE | G3-C/D/E按预先有限规则完成概率、Platt、logit融合、Bootstrap和McNemar分析 |
| G4 | NOT_STARTED | 未启动正式精修训练，避免在生成I/O已触发资源保护后产生不完整候选 |
| G5 | COMPLETE_WITH_LIMITATIONS | Dev198-600完成，主动脉加权DeltaFusion完成600 updates并保存Val40结果，旧Test200评价因资源保护未启动 |
| G6 | COMPLETE_WITH_LIMITATIONS | 三套冻结配置和哈希锁定入口完成。3例端到端探针使用更新前seed1208配置，更新后的seed2026主配置已通过SHA256检查，但未重跑探针 |

**一句话实验目的** 研究冻结师弟V5高保真生成、跨生成器诊断谱系、V5匹配DeltaFusion、主动脉感知Delta池化及有限联合选优能否同时提升主动脉增强CT生成质量和夹层诊断鲁棒性。

**一句话实验结论** V5在统一E07协议下超过历史生成基线，V5匹配分类在AUROC上达到0.92815，异构G3-E达到0.92830并显示真实病例互补，但主动脉加权DeltaFusion和局部精修尚未形成可提交的完整Test200证据，因此冻结V5生成与V5 seed2026匹配分类作为可运行主系统，同时保留seed1208均衡开发候选和E09 G3-A seed503历史保底。

## B. 数据、谱系与评价协议

固定病例清单为Train158、Val40、Dev198和旧Test200。两例历史重复配对病例继续排除。师弟V5权重记录为上游Train160迁移谱系。新训练均使用Train158，Dev198对照单独标记。旧Test200只用于开发排序和最终核验，未拟合校准器或阈值。新Test80未读取任何文件。

生成评价复用服务器E07实现，Canonical RAS、原始空间、固定约2 mm网格、共同真实CTA参考ROI、线性图像插值、最近邻掩膜插值、[-1000,3000] HU、4000 HU动态范围、7×7×7三维SSIM和患者等权均已绑定到结果文件。分类预处理为 `e09-native-crop-then-resample-1p5mm-center-hu-f32-v2`，先原始空间物理裁剪再重采样到224×160×160，Delta在增强后重新计算。 V5 NCCT先验沿用TotalSegmentator 2.11.0，task=total、roi_subset=["aorta"]、fast=True、no_derived_masks=True，复用本机Task297/Task298权重。正式V5推理使用BF16、channels-last，紧凑生成batch=96、原始空间重建batch=24。

## C. 权重核验

V5仓库提交为 `f67509964336207797cf3bbd5a1b903d8751e50e`。三份二进制哈希均核验通过。

| 权重 | SHA256 |
|---|---|
| `generator_best.pt` | `35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce` |
| `generator_blend.pt` | `a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233` |
| `refiner_best.pt` | `fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263` |

V5权重相对实验目录的路径分别为 `vendor/ISICDM-2026-Challenge-4/runs/cta_improved_v2/generator_best.pt`、`vendor/ISICDM-2026-Challenge-4/runs/cta_structure_v4/generator_blend.pt` 和 `vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt`。V5保留上游Train160谱系，Best epoch=13、gain=1.0。上游V3为0.25×V1+0.75×V3-adapted，V4为0.75×V3+0.25×V4-adapted，展开权重为0.1875×V1+0.5625×V3-adapted+0.25×V4-adapted，V2作为独立辅助底图。

## D. 全部生成实验结果

指标顺序为ROI MAE HU、ROI PSNR dB、ROI SSIM。全图列为MAE、PSNR、SSIM。历史结果使用原实验的同一E07评价实现。`—`表示该组没有启动正式评价，不填造指标。

| 实验组 | 方法、底图和辅助图 | 训练轮次/步数 | Val40 ROI | 旧Test200 ROI | 旧Test200全图 | 状态 |
|---|---|---:|---|---|---|---|
| G1-A | E08 G3-A冻结底图 | 冻结 | 131.839 / 28.965 / .682589 | 116.298 / 29.829 / .734164 | 66.878 / 27.820 / .828048 | COMPLETE历史对照 |
| G1-B | 师弟V4冻结融合底图 | 冻结 | 129.570 / 29.490 / .689210 | 121.120 / 30.081 / .724309 | 63.684 / 27.861 / .831564 | COMPLETE |
| G1-C | 师弟完整V5冻结 | 上游Train160冻结 | **125.474 / 29.604 / .714809** | **107.742 / 30.837 / .767310** | **63.588 / 27.865 / .832024** | COMPLETE，GO |
| G1-D | 90% V5 + 10% G3-A，原始HU域 | — | — | — | — | NOT_STARTED，NO_GO |
| G1-E | 75% V5 + 25% G3-A，原始HU域 | — | — | — | — | NOT_STARTED，NO_GO |
| G1-F | 90% V5 + 10% G2-C，原始HU域 | — | — | — | — | NOT_STARTED，NO_GO |
| G1-G | 75% V5 + 25% G2-C，原始HU域 | — | — | — | — | NOT_STARTED，NO_GO |
| G2-C历史 | E09 G2-C冻结生成结果 | 历史冻结 | 128.206 / 29.470 / .697613 | 117.993 / 30.069 / .737756 | 65.432 / 28.031 / .831313 | COMPLETE历史对照 |
| G4-A | V5冻结控制组 | 冻结 | 与G1-C相同 | 与G1-C相同 | 与G1-C相同 | COMPLETE控制 |
| G4-B | V5底图，V5辅助图，零差值精修 | — | — | — | — | NOT_STARTED |
| G4-C | V5底图，G3-A辅助差值精修 | — | — | — | — | NOT_STARTED |
| G4-D | G3-A底图，V5辅助差值精修 | — | — | — | — | NOT_STARTED |
| G4-E | G3-A底图，G2-C辅助差值精修 | — | — | — | — | NOT_STARTED |

V4完整评价的4 mm扩张ROI在Val40为113.887 HU / 29.809 dB / .686249，旧Test200为105.815 HU / 30.349 dB / .714915。V5没有另外计算4 mm扩张ROI敏感性指标。V5三项主ROI指标均优于V4和历史生成器，因此没有在V5已经明确占优的情况下继续生成四个大体积融合候选。G3-A原生补生成尝试在Val40部分病例阶段被资源守护停止，临时文件已清理，未将部分结果作为实验指标。

结果文件：`results/G1_V5_val/summary.json`、`results/G1_V5_test/summary.json`、`results/G1_V4/val/summary.json`、`results/G1_V4/test/summary.json`。

## E. 全部分类实验结果

主指标顺序为AUROC、ACC、SEN、SPE、F1。Val40和旧Test200主指标均为原始固定0.5概率结果，第三列为只用Val40拟合的校准及冻结阈值结果。旧Test200用于开发排序，不是独立盲测。`—`表示没有启动或没有完成该评价。

| 组别 | 生成谱系、训练集、seed | 训练耗时秒 | 实际步数/Best | Val40固定0.5 | Test200固定0.5 | Test200 Val冻结阈值 | 状态 |
|---|---|---:|---:|---|---|---|---|
| G2-A | E09 corrected G3-A，Train158，503历史 | 414.2 | 800 / 600 | .99750/.950/1/.900/.95238 | .92625/.840/.850/.830/.84158 | .92625/.860/.850/.870/.85859，阈值 .651492 | COMPLETE历史对照 |
| G2-B | V5输入 + E09 G3-A seed503，未训练迁移 | 0 | 0 / — | .99750/.950/1/.900/.95238 | .91930/.855/.870/.840/.85714 | .91930/.845/.830/.860/.84264，阈值 .710062 | COMPLETE对照 |
| G2-C | V5，Train158，503 | 331.1 | 800 / 600 | .99750/.950/1/.900/.95238 | **.92815/.850/.860/.840/.85149** | .92815/.845/.820/.870/.84103，阈值 .742397 | COMPLETE |
| G2-D | V5，Train158，1208 | 324.0 | 800 / 800 | .99500/.975/.950/1/.97436 | .92615/.865/.850/.880/.86294 | **.92615/.870/.870/.870/.87000**，阈值 .500000 | COMPLETE |
| G2-E | V5，Train158，2026 | 320.4 | 800 / 400 | .99750/.975/1/.950/.97561 | .92020/.840/.870/.810/.84466 | .92020/.840/.870/.810/.84466，阈值 .500000 | COMPLETE |
| G2-F | V5三seed原始概率等权 | 无新增训练 | 0 / 3个完整模型 | 1.00000/.975/1/.950/.97561 | .92420/.870/.890/.850/.87255 | .92420/.865/.860/.870/.86432，阈值 .617942 | COMPLETE |
| G3-A | E09 corrected G3-A seed503 | 无新增训练 | 0 / 复用G2-A | .99750/.950/1/.900/.95238 | 同G2-A | 同G2-A | COMPLETE |
| G3-B | V5最佳Val单模型 seed2026 | 无新增训练 | 0 / 复用G2-E | .99750/.975/1/.950/.97561 | 同G2-E | 同G2-E | COMPLETE |
| G3-C | G3-A + V5原始概率等权 | 无新增训练 | 0 / 复用预测 | 1.00000/.975/1/.950/.97561 | .92800/.855/.880/.830/.85854 | .92800/.845/.830/.860/.84264，阈值 .815855 | COMPLETE |
| G3-D | 两模型独立正斜率Platt后概率等权 | 无新增训练 | 0 / 复用预测 | 1.00000/.975/1/.950/.97561 | .92730/.850/.870/.830/.85294 | .92730/.850/.830/.870/.84694，阈值 .760362 | COMPLETE |
| G3-E | 原始logit等权后sigmoid | 无新增训练 | 0 / 复用预测 | 1.00000/.975/1/.950/.97561 | **.92830/.855/.880/.830/.85854** | .92830/.855/.850/.860/.85427，阈值 .891999 | COMPLETE，AUROC最高 |
| G5-A | V5 + 原DeltaFusion，Train158，503 | 0新增，复用G2-C | 600 / 600 | .99750/.950/1/.900/.95238 | 同G2-C | 同G2-C | COMPLETE复用 |
| G5-B | V5 + NCCT主动脉感知Delta，Train158，503 | ≥273.6，600步后未写最终计时 | 600 / 600 | .98875/.925/.950/.900/.92683 | — | — | COMPLETE_WITH_LIMITATIONS |
| G5-C | V5 + 原DeltaFusion，Dev198，503 | 229.6 | 600 / 600 | 不作为独立Val | .92360/.850/.860/.840/.85149 | 未拟合新阈值 | COMPLETE_WITH_LIMITATIONS |
| G5-D | Dev198，750 updates | — | — | — | — | — | NOT_STARTED |
| G5-E | 主动脉感知Delta + Dev198 | — | — | — | — | — | NOT_STARTED |

Test200原始固定0.5概率的辅助指标如下，顺序为AUPRC、Brier、LogLoss、ECE。校准前后完整结果和Val40校准参数保存在 `results/calibration_comparison.json` 以及各组 `calibration/selection.json`。

| 组别 | Test200原始辅助指标 | G5-B Val40辅助指标 | 训练时间记录 |
|---|---|---|---:|
| G2-A/G3-A | .921335 / .134458 / .857427 / .136007 | — | 414.2 s历史 |
| G2-B | .907380 / .136954 / .835891 / .135609 | — | 未训练 |
| G2-C/G5-A | .919261 / .130176 / .911354 / .134603 | — | 331.1 s，G5-A复用600步 |
| G2-D | .925123 / .133368 / 1.011913 / .145531 | — | 324.0 s |
| G2-E/G3-B | .912704 / .138508 / .681819 / .129957 | — | 320.4 s |
| G2-F | .922274 / .119204 / .614618 / .111678 | — | 无新增训练 |
| G3-C | .928755 / .129050 / .619309 / .119011 | — | 无新增训练 |
| G3-D | .927059 / .128595 / .667445 / .114150 | — | 无新增训练 |
| G3-E | .925176 / .133728 / .737093 / .129637 | — | 无新增训练 |
| G5-B | — | .989167 / .059426 / .321393 / .071273 | ≥273.6 s，完整600步计时未写入 |
| G5-C | .909086 / .139046 / .981786 / .146131 | — | 229.6 s |

Test200固定0.5混淆矩阵按TN/FP/FN/TP列示。Val40校准冻结阈值下的混淆矩阵保存在对应患者级预测JSON中。

| 组别 | Test200固定0.5混淆矩阵 TN/FP/FN/TP |
|---|---|
| G2-A/G3-A | 83/17/15/85 |
| G2-B | 84/16/13/87 |
| G2-C/G5-A | 84/16/14/86 |
| G2-D | 88/12/15/85 |
| G2-E/G3-B | 81/19/13/87 |
| G2-F | 85/15/11/89 |
| G3-C | 83/17/12/88 |
| G3-D | 87/13/13/87 |
| G3-E | 83/17/12/88 |
| G5-B | 未完成Test200评价，Val40为18/2/1/19 |
| G5-C | 84/16/14/86 |

G2-C、G2-D、G2-E均从官方FlexiCT-3D预训练基座初始化并完整更新主干，训练记录确认encoder参数发生变化。G5-B的固定600-update checkpoint为 `runs/G5_aorta_delta/train_seed503/candidate_0600.pt`，Val40结果为 `runs/G5_aorta_delta/train_seed503/val_metrics_0600.json`。G5-C的Dev198训练包含Val40，因此其旧Test200结果不称为独立验证。G3-C/D/E的患者级ID连接、Bootstrap 2000次和McNemar结果保存在 `results/G3_heterogeneous_best_val/heterogeneous_ensembles.json`。

## F. 关键机制分析

1. **V5统一协议复现**。V5旧Test200 ROI MAE为107.742 HU，较E08 G3-A 116.298 HU降低8.556 HU，PSNR和SSIM也同步提高，V5生成优势在我们的统一参考ROI下成立。
2. **V5对DeltaFusion的影响**。V5 seed503固定0.5 AUROC为0.92815，较E09 G3-A .92625提高0.00190。分类均衡指标没有全面提高，seed1208经Val拟合Platt后旧Test开发结果为ACC/SEN/SPE/F1均.870。
3. **跨谱系互补性**。G3-A和V5患者级概率相关系数为.935640。两模型分别有6例独有正确病例，共同错误26例，说明互补性来自真实患者预测。G3-E AUROC .92830，2000次配对Bootstrap与G3-A的AUROC差95%区间为[-.01000,.00630]，McNemar双侧p=.453125，未支持显著优越。
4. **G4-B/G4-C**。正式精修没有启动，没有把控制变量或跨生成差值贡献写成正面结论。原因是G1融合补生成已经出现大体积I/O和文件缓存持续增长，继续启动正式G4训练无法在截止前完成完整Val40和旧Test200协议。
5. **V5二次局部精修**。没有正式G4 checkpoint，不能宣称有效或无效。
6. **主动脉加权Delta池化**。G5-B在Val40达到.98875 AUROC、.925 ACC、.95 SEN、.90 SPE和.9268 F1，较同一600步原DeltaFusion G5-A的Val .9975/.95/1/.90/.9524下降，当前Val结果不支持替换原DeltaFusion。旧Test200未完成。
7. **Dev198相同更新预算**。G5-C的Dev198-600训练完成，旧Test200 AUROC .92360，低于Train158候选。由于Dev198包含Val40，该结果不是独立验证。
8. **校准**。正斜率Platt对V5 seed2026的Val Brier/LogLoss/ECE从.01764/.05654/.03881降至.01673/.04957/.03382，对V5 seed1208旧Test开发概率则改善为.12053/.55658/.12831。校准不保证所有模型都改善，三seed集成的旧Test LogLoss和ECE反而上升，因此最终配置只保留Val预冻结校准参数。

## G. 双PPU资源与运行效率

- 实验起点为北京时间13:39:38，报告冻结时间为20:01:46，总墙钟约6小时22分钟。E10资源监控覆盖18:12至19:31，正式记录在 `runs/G0_preparation/resource_monitor_v2.csv`。
- 主要双卡V5生成、V4评价和分类任务采用病例分片。最高正式重任务并发为3个，其中双卡生成或评价加1个CPU预处理。单卡重任务并发为1。
- 资源监控观察到PPU0峰值约9.91 GiB，PPU1峰值约38.50 GiB。V5分类训练峰值保留显存约9.48 GiB。
- 监控覆盖期内采样到的cgroup峰值为151.529 GiB，其中文件缓存峰值148.954 GiB、匿名内存峰值12.709 GiB。监控停止后约19:42的独立读数为165.2 GB，即约153.9 GiB，因此已观察到的cgroup峰值至少为153.9 GiB，准确运行峰值因监控停止而未知。实际内存使用超过120 GiB预算至少33.9 GiB，主要由文件缓存占用。资源守护触发多次停止和阻断事件，但未能将总cgroup使用压在120 GiB以内。OOM failcnt和oom_kill均为0。主要增长来自原始NIfTI及生成输出I/O，已停止新增高内存任务并清理未完成临时体积。
- 资源守护累计记录了紧急停止、停止缓存扩张和阻断大输出事件。没有发生训练数值NaN或模型权重损坏。
- 报告冻结时 `/model` 文件系统约3.4 TiB总量、2.7 TiB已用、约611 GiB可用，实验10目录约83 GiB。
- V5 Test200统一评价约975秒，V4 Test200双卡分片约2036秒患者级累计计算时间，V5分类缓存构建记录Train158/Val40各约2886秒、旧Test200约1800秒，三次V5分类完整训练约320至331秒，Dev198-600约230秒。主要瓶颈是原始空间大体积NIfTI读写和文件缓存，而不是分类前向计算。

## H. 最终冻结系统

### H.1 独立选优系统A

当前可运行冻结版本为V5生成加V5 seed2026匹配DeltaFusion。生成与诊断分别选优后，当前最优生成器为V5，Val40预冻结分类模型为seed2026，旧Test200 AUROC最高的匹配单模型为seed503。配置为 `final_selection/system_A_independent.json`。

### H.2 共享生成链路系统B

使用同一V5生成器产生提交sCTA和分类输入，分类器为V5匹配seed2026。V5基础ROI指标为旧Test200 MAE 107.742 HU、PSNR 30.837 dB、SSIM .767310。配置为 `final_selection/system_B_shared.json`。其3例NCCT-only探针生成的sCTA、affine、qform、sform、HU有限性、分类logit与缓存分类输入一致，探针记录在 `final_selection/probe_output/inference_record.json`。探针运行时使用的是先前seed1208配置，随后主配置按Val40规则更新为seed2026。

### H.3 历史保底系统C

E09 G3-A + seed503，冻结校准斜率 `.9512453331353672`、截距 `-.8458554209008654`、阈值 `.6514916076843313`，配置为 `final_selection/system_C_historical.json`。历史权重只读复用，没有修改E09文件。

### H.4 分类候选排名

- 旧Test200开发AUROC最高：G3-E，.92830。
- 固定0.5综合均衡开发候选：G3-E与G3-C均ACC .855、SEN .880、SPE .830、F1 .8585，G3-E AUROC略高。
- V5匹配单模型中校准后均衡候选：seed1208，.92615/.870/.870/.870/.870。
- Val40预冻结单模型最高：V5 seed2026，Val综合分数 .986091。系统A/B按Val40预先规定的综合分数冻结seed2026。seed1208作为旧Test有限开发中均衡度较好的次级候选保留，没有继续搜索。

### H.5 权重清单

- 独立生成与共享链路均使用 V5 `generator_best.pt`、`generator_blend.pt` 和 `refiner_best.pt`，三份SHA256见本报告C节及两个最终配置。
- 系统A/B分类器为 `runs/G2_V5_DeltaFusion/seed2026/best.pt`，SHA256为 `a0f03ca61d466290fadb79602bf8e4c9ed04171e0ae06a8b4ce7bb7906b18597`。
- 系统C分类器为 `experiments/experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt`，SHA256为 `8a29caeb070d4ca2cfcf78ac1ae912b9965608d6a56a1fd16cf4134ab379ccfa`。
- G5-B研究checkpoint为 `runs/G5_aorta_delta/train_seed503/candidate_0600.pt`，G5-C checkpoint为 `runs/G5_Dev198_600/best.pt`。两者均未进入最终冻结系统。

### H.6 推理命令

单病例或目录批量推理：

```bash
E=/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization
PYTHONPATH=$E/code/classifier:$E/code/v5 \
python $E/code/final_inference.py \
  --config $E/final_selection/system_B_shared.json \
  --input-dir /path/to/ncct_directory \
  --output-dir $E/final_selection/inference_output \
  --device cuda:0 --shard 0 --shards 1
```

双卡分片分别使用 `--device cuda:0 --shard 0 --shards 2` 和 `--device cuda:1 --shard 1 --shards 2`，合并时使用同一配置和 `--merge-shards --shards 2`。入口不读取真实CTA、真实标签、评价ROI或旧CSV。

## I. 审计、限制与未完成事项

- G1-D/E/F/G、G4-B/C/D/E没有正式指标，状态保持NOT_STARTED或NO_GO。
- G5-B已完成规定600次更新并保存固定checkpoint及Val40结果，旧Test200未完成，不能作为最终分类冠军结论。
- G5-C使用Dev198，Val40已参与梯度更新，结果不称为独立验证。
- NCCT主动脉先验覆盖率、阳性/阴性分层和空先验比例没有完成全Test200统计。Train158及Val40掩膜缓存就绪，Test200先验准备未完成，因而未报告该敏感性分析。
- G3-E需要两个生成谱系的患者级预测，已完成开发分析，但当前正式入口冻结的是单一V5匹配分类链路，没有把未完成的G3-A实时双生成包装成最终提交配置。
- 一次G0早期探针因环境变量缺失失败，随后补入TotalSegmentator包路径并成功完成第二次3病例探针。失败记录保留在任务日志，没有计入结果。
- 资源监控的cgroup文件缓存峰值超过主动120 GiB预算并触发保护。OOM计数为0，未覆盖历史实验文件。E10不再启动新重任务。
- 没有访问新Test80，没有使用真实CTA或参考掩膜构造推理输入，没有删除E01-E09正式权重、缓存和结果。

实验10未达到全部冲刺值。最佳生成候选V5旧Test200 ROI MAE/PSNR/SSIM为107.742/30.837/.767310，对应目标105.000/31.000/.770000。开发最高AUROC为.92830，对应目标.94000，分类综合指标亦未全部达到预设冲刺值。

## J. 文件与总结更新

实验10所有必要文件位于本独立目录 `experiment10_v5_cross_generator_joint_optimization/`，包括 `code/`、`configs/`、`vendor/`、`runs/`、`results/`、`final_selection/`、`report.md` 和 `run_state.json`。最终配置哈希、训练checkpoint、患者级CSV、生成评价和运行日志相互对应。原 `/model/ISCDM-2026/总结` 已追加本实验10摘要。未估算、伪造或混淆任何未完成组的指标。
