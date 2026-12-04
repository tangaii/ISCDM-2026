# 实验09：G3-A强化三维精修与多模型端到端鲁棒诊断

## 1. STATUS

**COMPLETE_WITH_LIMITATIONS**

| 组别 | 状态 | 结果 |
|---|---|---|
| G0 | COMPLETE / GO | 完成缓存协议核验、裁剪顺序修复、随机流隔离、评价临时文件隔离和最终身份配置 |
| G1 | COMPLETE / GO | 完成E08 G4-B保底、E08 G3-A全图补评、4 mm敏感性分析和配对统计 |
| G2-A | COMPLETE_WITH_LIMITATIONS / NO_GO | 15 epoch、4740 updates和Val40原始空间评价完成，未晋级Test200完整生成 |
| G2-B | COMPLETE_WITH_LIMITATIONS / NO_GO | 15 epoch、4740 updates和Val40原始空间评价完成，未晋级Test200完整生成 |
| G2-C | COMPLETE / GO（研究候选） | 15 epoch、4740 updates、398例分类缓存和Test200完整生成评价完成 |
| G3 | COMPLETE / GO | E09修正协议下3个seed、等权集成及G2-C匹配3个seed全部完成 |
| G4 | COMPLETE_WITH_LIMITATIONS / GO（开发分析） | Train158 600步、Dev198 600/750步和固定预测五折校准完成，Dev198校准属于开发性分析 |
| G5 | COMPLETE_WITH_LIMITATIONS / NO_GO | 398例多窗口缓存、10 epoch患者级训练、Val40/Test200评价完成，诊断指标未超过单窗口基座 |
| G6 | COMPLETE_WITH_LIMITATIONS / GO（最终冻结） | 统一校准、配对统计、双配置冻结和11例实时NCCT-only核验完成 |

## 2. 实验目的

在E08 G3-A三维精修基座上，修复物理裁剪协议，正式比较原损失继续训练、温和ROI监督和困难区域采样，并用端到端DeltaFusion多seed及患者级多窗口训练完成生成—诊断联合选优。

## 3. 一句话结论

E08 G3-A仍是旧Test200代理ROI的最佳独立生成器，E09 corrected G3-A seed=503达到AUROC **0.92625**、Val40冻结阈值Test200 ACC **0.860**、SEN **0.850**、SPE **0.870**、F1 **0.85859**。三seed等权集成提高固定阈值ACC/F1但AUROC降至0.91380，G5多窗口模型进一步降至AUROC 0.91385，因此主系统冻结为G3-A＋seed503，三seed集合作为均衡性备选。

## 4. 关键代码问题及修复结果

- **分类缓存裁剪顺序确实存在差异。** E08对完整原始空间影像先重采样再裁剪，E09统一为物理原生裁剪后重采样。12例代表性Test200病例的旧—新有效区域平均绝对差为14.443 HU，范围5.994—23.744 HU，平均76.49%的有效体素差异超过1 HU。旧E08分类缓存和旧G3-A匹配分类器因此标记为历史协议，E09 G3-A分类器在修正缓存上重新训练。
- views.VERSION固定为 e09-native-crop-then-resample-1p5mm-center-hu-f32-v2，缓存元数据记录协议、生成器和精修器SHA256。
- train_refiner.py从G3-A真实Best继续训练，使用阶段偏移种子，采样随机流和增强随机流分离。G2-A/B采样与增强随机流匹配，G2-C只改变困难区域采样。
- evaluate_generation.py使用分片独立目录、临时文件和断点配置，断点绑定权重、恢复模式、协议、病例清单和分片信息。
- verify_inference_cache.py支持单seed及三seed分支核验。
- 最终推理入口增加分类器权重SHA256校验。实时推理核验11例覆盖不同spacing、体积、阳性、阴性和阈值附近病例。
- G5用E07 Test200原始空间coarse归档补齐缺失的测试coarse输入，按E09谱系构建398例物理窗口缓存。单窗口病例复用中心缓存，长扫描病例使用两个重叠窗口，训练标签只作用于患者级聚合输出。

## 5. 完整生成结果

主指标顺序为ROI MAE HU、ROI PSNR dB、ROI SSIM。G2-A/B的Test200未启动完整生成，避免把未晋级候选扩展到398例。

| 实验组 | 方法与初始化 | epoch / updates | Val40 ROI | Test200 ROI | Test200全图 | 状态 |
|---|---|---:|---|---|---|---|
| G1-A | E08 G4-B native | 历史 | N/A | 117.817 / 29.693 / .730785 | 67.249 / 27.832 / .827339 | 保底 |
| G1-B | E08 G3-A native | 继承 | 131.839 / 28.965 / .682589 | **116.298 / 29.829 / .734164** | **66.878 / 27.820 / .828048** | 最佳独立生成器 |
| G2-A | G3-A＋原损失继续训练 | 15 / 4740 | 129.199 / 29.305 / .694139 | 未晋级 | 未晋级 | NO_GO |
| G2-B | G2-A＋0.15 ROI损失 | 15 / 4740 | 129.034 / 29.304 / .694816 | 未晋级 | 未晋级 | NO_GO |
| G2-C | 困难区域感知采样 | 15 / 4740 | 128.206 / 29.470 / .697613 | 117.993 / 30.069 / .737756 | 65.432 / 28.031 / .831313 | Val有效，Test ROI未超G3-A |

G2-A/B/C快速2 mm Val40 ROI MAE分别为126.149、126.013、125.080 HU。G2-C相对E09 G3-A在Test200的配对差为MAE +1.695 HU，PSNR +0.240 dB，SSIM +0.003592。2000次患者级Bootstrap的MAE差95% CI为[-0.405, 3.825] HU，PSNR差95% CI为[0.084, 0.390] dB。G2-C改善了全图、边缘和PSNR，但主ROI MAE没有改善，未替换G3-A。

G3-A相对G4-B的2000次患者级Bootstrap结果为MAE -1.519 HU，95% CI[-1.969,-1.072]，PSNR +0.136 dB，95% CI[0.103,0.171]，SSIM +0.003379，95% CI[0.002237,0.004518]。4 mm扩张ROI敏感性分析使用预先固定半径，未用于主模型选择。

## 6. 完整分类结果

Test200核心指标顺序为AUROC、ACC、SEN、SPE、F1。固定0.5和Val40冻结校准阈值分开列出。

| 实验组 | 匹配生成器 | seed / 数据 | 固定0.5 | 校准阈值及Test200结果 |
|---|---|---|---|---|
| E08 G1-B | G4-A，历史v1缓存 | — /158 | .92525/.820/.760/.880/.80851 | 0.500: .92525/.820/.770/.870/.81053 |
| E08 G1-C | G4-B，历史v1缓存 | — /158 | .91720/.855/.860/.850/.85572 | 0.638252: .91725/.860/.850/.870/.85859 |
| E09 G3-A | G3-A corrected v2 | 503 /158 | .92625/.840/.850/.830/.84158 | **0.651492: .92625/.860/.850/.870/.85859** |
| G5-A单窗口对照 | G3-A corrected v2 | 503 /158 | .92625/.840/.850/.830/.84158 | 0.651492: .92625/.860/.850/.870/.85859 |
| E09 G3-A | G3-A corrected v2 | 1208 /158 | .92255/.810/.750/.870/.79787 | 0.212058: .92255/.850/.870/.830/.85294 |
| E09 G3-A | G3-A corrected v2 | 2026 /158 | .91405/.840/.850/.830/.84158 | 0.258558: .91405/.810/.880/.740/.82243 |
| G3-D | G3-A corrected v2 | 503/1208/2026等权 | .91380/.865/.860/.870/.86432 | 0.655752: .91380/.865/.850/.880/.86294 |
| G2-C seed | G2-C v2 | 503 /158 | .91400/.850/.880/.820/.85437 | 0.500: .91395/.850/.850/.850/.85000 |
| G2-C seed | G2-C v2 | 1208 /158 | .91360/.775/.640/.910/.73988 | 0.287587: .91360/.825/.760/.890/.81283 |
| G2-C seed | G2-C v2 | 2026 /158 | .92090/.830/.780/.880/.82105 | 0.353789: .92090/.840/.820/.860/.83673 |
| G2-C-D | G2-C v2，等权 | 503/1208/2026等权 | .92120/.840/.800/.880/.83333 | 0.500: .92120/.845/.810/.880/.83938 |
| G4-A | G2-C v2 | Train158 /600 | .90925/.835/.770/.900/.82353 | 0.500: .90925/.850/.820/.880/.84536 |
| G4-B | G2-C v2 | Dev198 /600 | .92730/.835/.790/.880/.82723 | 固定预测五折OOF: .92160/.835/.800/.870/.82902 |
| G4-C | G2-C v2 | Dev198 /750 | .91740/.785/.660/.910/.75429 | 固定预测五折OOF: .91385/.815/.750/.880/.80214 |
| G5-B | G3-A corrected v2，多窗口患者级attention | 2509 /158 | .91385/.795/.720/.870/.77838 | 0.500: .91550/.805/.750/.860/.79365 |

Dev198使用了Val40进行深度训练，因此其固定预测五折结果只作为开发性校准稳定性分析。Dev198-600的全拟合表观Test AUROC为0.9272，不能作为独立确认结果。Dev198-750全拟合表观Test AUROC为0.91735。

主系统的辅助概率指标如下。E09 seed503固定0.5的Brier/LogLoss/ECE为0.13446/0.85743/0.13601，Val40校准阈值对应0.13361/0.80832/0.13674。G3-D集成固定0.5为0.12368/0.45653/0.10680，冻结阈值为0.13063/0.72336/0.13358。E08 G1-C冻结阈值为0.12808/0.66711/0.12286。AUROC使用原始患者级logit及提交概率同时检查，seed503两者均为0.92625，G2-C seed503概率AUC为0.91400、原始logit AUC为0.91395。

### Val40模型筛选指标

Val40结果用于模型选择，Dev198在该集合上训练后不再列作独立验证。

| 候选 | 协议/生成器 | AUROC / ACC / SEN / SPE / F1 |
|---|---|---|
| E08 G1-B | 历史v1 / G4-A | 1.0000 / .975 / .950 / 1.000 / .97436 |
| E08 G1-C | 历史v1 / G4-B | .9925 / .925 / .950 / .900 / .92683 |
| E08 G3-A旧匹配分类器 | 历史v1 / G3-A，协议不匹配 | .9925 / .950 / 1.000 / .900 / .95238 |
| E09 G3-A seed503 | corrected v2 / G3-A | .9975 / .950 / 1.000 / .900 / .95238 |
| G5-A单窗口对照 | corrected v2 / G3-A seed503 | .9975 / .950 / 1.000 / .900 / .95238 |
| E09 G3-A seed1208 | corrected v2 / G3-A | .9975 / .950 / .900 / 1.000 / .94737 |
| E09 G3-A seed2026 | corrected v2 / G3-A | .9900 / .925 / .900 / .950 / .92308 |
| E09 G3-A等权集成 | corrected v2 / G3-A | 1.0000 / .975 / 1.000 / .950 / .97561 |
| G2-C seed503 | corrected v2 / G2-C | .9975 / .975 / 1.000 / .950 / .97561 |
| G2-C seed1208 | corrected v2 / G2-C | 1.0000 / .900 / .800 / 1.000 / .88889 |
| G2-C seed2026 | corrected v2 / G2-C | .9975 / .975 / .950 / 1.000 / .97436 |
| G2-C等权集成 | corrected v2 / G2-C | 1.0000 / .975 / .950 / 1.000 / .97436 |
| Train158-600 | corrected v2 / G2-C | .9875 / .950 / .900 / 1.000 / .94737 |
| G5-B多窗口 | corrected v2 / G3-A | .9950 / .950 / .900 / 1.000 / .94737 |
| Dev198-600/750 | Val40进入训练集 | 未作为held-out Val40报告 |

G5-B Test200固定0.5为.91385/.795/.720/.870/.77838，正斜率Platt校准后概率AUC为.91550，冻结阈值0.5结果为.91550/.805/.750/.860/.79365。原始logit AUC为.91550。2000次患者配对Bootstrap相对G5-A seed503的AUROC差为-.01234，95% CI[-.03356,.00656]，ACC差为-.04530，95% CI[-.09000,-.00500]。48个双窗口病例上的AUC为.9830，152个单窗口病例上为.8979。按z层厚分层，较厚组(n=55)G5-A/G5-B AUC为.9477/.9360，较薄组(n=145)为.9200/.9062。窗口数与层厚分层均为探索性分析，不改变预先指定的全队列主评价。

### 分类训练预算、耗时与辅助指标

训练时间为训练脚本实测秒数。Dev198-600为共享Dev198训练轨迹在600步的候选，Dev198-750对应750步候选。

| 模型 | 训练人数 | 完整预算 | Best或保存步 | 训练秒 | Test200 AUPRC / Brier / LogLoss / ECE |
|---|---:|---:|---:|---:|---|
| E09 G3-A seed503 | 158 | 20 ep / 800 | Best 15 ep / 600 | 414.2 | .921335 / .134458 / .857427 / .136007 |
| E09 G3-A seed1208 | 158 | 20 ep / 800 | Best 20 ep / 800 | 326.1 | .916471 / .162657 / 1.126798 / .167701 |
| E09 G3-A seed2026 | 158 | 20 ep / 800 | Best 5 ep / 200 | 414.4 | .919978 / .122215 / .400957 / .082910 |
| E09 G3-A等权集成 | 158×3 | 3条已计时轨迹 | 等权平均 | 无新增训练 | .916087 / .123681 / .456525 / .106804 |
| G2-C seed503 | 158 | 20 ep / 800 | Best 15 ep / 600 | 426.3 | .905312 / .137918 / .863150 / .133632 |
| G2-C seed1208 | 158 | 20 ep / 800 | Best 15 ep / 600 | 343.7 | .913614 / .195095 / 1.245650 / .200477 |
| G2-C seed2026 | 158 | 20 ep / 800 | Best 15 ep / 600 | 348.9 | .914697 / .147117 / .811285 / .133650 |
| G2-C等权集成 | 158×3 | 3条已计时轨迹 | 等权平均 | 无新增训练 | .916732 / .130057 / .583282 / .108669 |
| Train158-600 | 158 | 15 ep / 600 | Val Best 5 ep / 200 | 340.6 | .906616 / .127329 / .450846 / .098569 |
| Dev198-600 | 198 | 共享轨迹到750步 | 保存600步 | 约253.8 | .917176 / .148754 / .939660 / .152350 |
| Dev198-750 | 198 | 15 ep / 750 | 保存750步 | 318.7 | .910669 / .194019 / 1.651779 / .200666 |
| G5-B多窗口 | 158 | 10 ep / 400 | epoch 10 / 400 | 311.0 | .906333 / .155974 / .739810 / .158806 |

E09 G3-A的真实Test200概率AUC/原始logit AUC分别为seed503 .92625/.92625、seed1208 .92255/.92255、seed2026 .91405/.91405。G2-C三seed分别为.91400/.91395、.91360/.91360、.92090/.92090。Dev198-600为.92730/.92720，Dev198-750为.91740/.91735。集成AUROC对等权平均概率计算。

### 生成验证及推理耗时

| 候选 | 训练耗时 | 验证/缓存/Test200耗时 |
|---|---:|---:|
| E08 G3-A既有权重 | 不重训 | Test200原始空间生成评价2679.9秒 |
| G2-A | 874.9秒 | Val40原始空间792.1秒 |
| G2-B | 874.7秒 | Val40原始空间394.9秒 |
| G2-C | 709.3秒 | Val40原始空间803.4秒，398例缓存及Test200评价3768.7秒 |

4 mm扩张ROI Test200敏感性结果为E09 G3-A 103.008 HU / 30.221 dB / .721266，G2-C 102.609 HU / 30.469 dB / .722619。G3-A与G2-C边缘MAE分别为18.044和16.975 HU。G2-C Val40全图为65.190 / 28.054 / .822786。


## 7. 配对分类比较

- E09 corrected G3-A seed503相对E08 G1-C的**固定0.5** AUROC差为+0.00898，2000次Bootstrap 95% CI[-0.00272,0.02136]。ACC差为-0.01494，95% CI[-0.045,0.015]。seed503正确而G1-C错误3例，反向6例。按各自Val40冻结阈值比较时，两者ACC/SEN/SPE/F1均为.860/.850/.870/.85859，AUROC为.92625对.91725。
- 相对E08 G3-A旧匹配分类器，固定0.5结果由.92170/.850/.850/.850/.85000变为.92625/.840/.850/.830/.84158，变化为AUROC +.00455、ACC -.010、SEN 0、SPE -.020、F1 -.00842。按各自Val40冻结阈值，结果由.92170/.855/.830/.880/.85128变为.92625/.860/.850/.870/.85859，变化为AUROC +.00455、ACC +.005、SEN +.020、SPE -.010、F1 +.00731。
- 三seed集成相对seed503的AUROC差为-0.01256，95% CI[-0.02633,0.00030]，ACC差为+0.02509，95% CI[0,0.050]。集成正确而seed503错误6例，反向1例。
- 三seed概率相关系数为0.892、0.932和0.879，存在互补性，但等权集成的排序性能低于最佳seed。

## 8. 生成创新分析

- 原损失充分继续训练G2-A没有形成Test200主ROI改善证据。
- 独立ROI损失G2-B只改变损失，Val40略优于G2-A，但正式Val三项仍低于G3-A，未晋级。
- 困难区域采样G2-C改善Val40、全图和边缘指标，Test200 ROI PSNR和SSIM改善，ROI MAE为117.993 HU，仍高于G3-A的116.298 HU。G2-C标记为有局部收益但NO_GO作为主生成器。

## 9. 分类创新分析

- 三个E09 G3-A seed均完成20 epoch、800 updates，编码器权重漂移非零，说明共享FlexiCT主干真实参与更新。
- seed503是校准后整体最均衡且AUROC最高的单模型。
- 三seed等权集成提高固定0.5 ACC、SEN和F1，但AUROC下降，保留为均衡性备选。
- G2-C匹配分类器没有把G2-C的生成局部收益转化为诊断收益，三seed集成AUROC为0.9212，低于corrected G3-A seed503。
- Train158 600步优于Dev198 750步，Dev198 600步的原始概率AUC达到0.9273，但五折OOF校准为0.9216，不能据此替换Val40独立校准的主系统。
- G5-B由seed503最佳权重初始化，训练Train158十轮、400次患者级优化更新，最佳epoch 10。Val40为.995/.950/.900/1.000/.94737，Test200的概率AUC/原始logit AUC为.91385/.91550，固定0.5 ACC/SEN/SPE/F1为.795/.720/.870/.77838，Val40校准后为.805/.750/.860/.79365。长扫描双窗口子集AUC .9830，单窗口子集AUC .8979。总体性能未超单窗口模型，G5-B标记NO_GO，权重及患者预测保留。

## 10. 双PPU资源及效率

正式计算阶段约为2026-12-03 21:01至2026-12-04 01:31（北京时间），用时约4小时30分钟。随后完成报告、配置核验和E09守护进程收尾，最终文件状态在约02:13冻结，整个E09工作窗口约5小时12分钟。CPU cgroup有效硬上限168 GiB，主动控制上限120 GiB，任务准入中的 aggregate_cpu_budget_gib 已从E08的64 GiB修正为90 GiB。

- cgroup采样实际峰值：92.99 GiB，低于100 GiB预警线和120 GiB主动上限。该峰值出现在G5缓存及训练阶段，高于P0阶段的78.21 GiB。
- PPU0显存峰值57.02 GiB，PPU1显存峰值51.26 GiB。
- 最大注册并发6个任务，PPU0和PPU1各最多3个。该数值为实测并发峰值，不代表六个重型训练同时运行。
- 无OOM、无oom_kill、无failcnt、无新增容器重启。
- 监控记录17次growth_warning及8次低优先级持续增长控制，未发生OOM。保护任务按进程组停止或断点续跑，E07独立守护范围未受影响。
- E09注册表在完成时无活动任务，随后停止E09自己的resource_guard；仍运行的PID 381872属于E07独立registry，未操作。
- G3-A分类缓存398例耗时约1971秒。G3-A Test200生成评价耗时约2680秒。G2-C 398例缓存与Test200评价合计约3769秒。G5窗口缓存398例耗时584秒，多窗口训练311秒，Val/Test推理15/27秒。生成评价仍是主要瓶颈，常规分类训练单组约326—426秒。
- 未做同配置串行/并行配对基准，因此不报告整体加速倍数。

## 11. 最佳生成器

E09报告中的最佳独立生成器为E08 G3-A：

- CTA-GAN：experiments/experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt
- FlexiCT官方预训练权重：experiments/experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors
- G3-A精修器：experiments/experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt
- Test200 ROI：116.298 / 29.829 / .734164
- Test200全图：66.878 / 27.820 / .828048
- 原始精修器SHA256：abea1e922291d0af95fb0dab2fabe968ce466063c4e8d7faee31b89818b34ee0

## 12. 最佳分类器

E09 corrected G3-A seed503：

- 权重：experiments/experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt
- 匹配生成器：E08 G3-A
- 训练：Train158、20 epoch、800 updates，内部Best为第15 epoch、600 updates
- 固定0.5：AUROC .92625、ACC .840、SEN .850、SPE .830、F1 .84158
- Val40冻结校准阈值0.6514916076843313：AUROC .92625、ACC .860、SEN .850、SPE .870、F1 .85859
- Platt参数：slope .9512453331353672，intercept -.8458554209008654
- 权重SHA256：8a29caeb070d4ca2cfcf78ac1ae912b9965608d6a56a1fd16cf4134ab379ccfa

## 13. 最佳完整比赛系统

主候选冻结为E09 corrected G3-A seed503：

- 配置：experiments/experiment09_aorta_refinement_ensemble/final_selection/system_config.json
- 生成：固定CTA-GAN→NCCT＋coarse sCTA三维残差精修→完整原始空间恢复
- 分类：1.5 mm物理配对NCCT/sCTA、HU Delta、共享可训练FlexiCT和DeltaFusion
- 校准：raw model logit上的正斜率Platt，slope .9512453331353672，intercept -.8458554209008654
- 冻结阈值：0.6514916076843313
- Test200：AUROC .92625、ACC .860、SEN .850、SPE .870、F1 .85859
- 历史保底：E08 G4-B native＋G1-C，配置仍在E08目录，Test200冻结阈值结果.91725/.860/.850/.870/.85859。
- 三seed集成备选：final_selection/system_config_3seed_ensemble.json，三个分支等权1/3，Test200冻结阈值结果.91380/.865/.850/.880/.86294。该配置的实时推理核验确认三个分支均实际参与。

## 14. 最终真实推理命令

主候选单病例：

    python experiments/experiment09_aorta_refinement_ensemble/final_selection/infer_ncct_only.py \
      --ncct /path/to/any_case.nii.gz \
      --output-dir experiments/experiment09_aorta_refinement_ensemble/runs/G6_final/inference \
      --config experiments/experiment09_aorta_refinement_ensemble/final_selection/system_config.json \
      --device cuda:0

三seed等权备选：

    python experiments/experiment09_aorta_refinement_ensemble/final_selection/infer_ncct_only.py \
      --input-dir /path/to/ncct_dir \
      --output-dir experiments/experiment09_aorta_refinement_ensemble/runs/G6_final/inference_ensemble \
      --config experiments/experiment09_aorta_refinement_ensemble/final_selection/system_config_3seed_ensemble.json \
      --device cuda:0 --shard-index 0 --shard-count 1

11例实时核验中，单seed与缓存的NIfTI shape、affine、HU、Delta、logit和概率均一致。三seed集成核验中，NIfTI空间/HU和Delta均一致，最大分支logit绝对差0，最大原始概率差9.93e-9。

## 15. 用户手动备份的必要权重及文件

- CTA-GAN：experiments/experiment07_safe_recovery_innovation/runs/G1_baseline/ctagan_official_continuation/best.pt
- 最佳G3-A精修器：experiments/experiment08_aorta_fidelity_robust_diagnosis/runs/G3_roi_refinement/A/best.pt
- 主分类器：experiments/experiment09_aorta_refinement_ensemble/runs/G3_diagnosis_ensemble/seed503/best.pt
- 三seed备选：E09 seed1208/best.pt、seed2026/best.pt
- G2-C研究候选：runs/G2_generator_refinement/G2-C/best.pt及runs/G3_diagnosis_ensemble/G2C-seed503/best.pt
- G5-B研究候选：runs/G5_multiwindow/G5-B/best.pt，依赖runs/G0_preparation/G5_multiwindow及E09 corrected G3-A seed503
- E08保底精修器：experiments/experiment07_safe_recovery_innovation/runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt
- E08保底分类器：experiments/experiment08_aorta_fidelity_robust_diagnosis/runs/G1_end_to_end/C_G4B/best.pt
- 冻结配置及推理入口：E09 final_selection/system_config.json、system_config_3seed_ensemble.json、infer_ncct_only.py

本轮未自动备份、未上传GitHub、未频繁执行大型权重哈希。

## 16. 未完成事项及下一步建议

- G5多窗口正式训练和评价完成，标记NO_GO，不纳入最终系统。
- 新Test80未上传，未处理。
- 官方真腔/假腔ROI、HU参数和提交schema未公布，因此本报告所有生成指标均为固定TotalSegmentator代理ROI本地评价。
- G2-A/B没有执行Test200完整生成扩展，依据Val40原始空间结果和资源预算提前淘汰。
- 不自动启动实验10。后续如继续，应先评估是否值得使用G5多窗口，不能把本地代理ROI结果当作官方评分。

## 17. 文件及状态

- 主报告：experiments/experiment09_aorta_refinement_ensemble/report.md
- 运行状态：experiments/experiment09_aorta_refinement_ensemble/run_state.json
- 配对统计：results/paired_bootstrap_G3A_vs_G4B.json、paired_bootstrap_G2C_vs_G3A.json、paired_bootstrap_G3seed503_vs_G1C.json
- 缓存协议差异：results/cache_alignment_test.json
- 实时推理核验：results/inference_cache_verification.json、results/inference_cache_verification_ensemble.json
- G5多窗口训练及预测：runs/G5_multiwindow/G5-B、results/predictions_G5B_calibrated.csv、results/paired_bootstrap_G5B_vs_seed503.json
- 提交打包与校验：code/package_submission.py，已用11例推理输出验证病例集合、NIfTI shape、affine、HU和预测阈值一致性
