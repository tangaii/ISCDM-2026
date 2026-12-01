# 实验07：灾后模型重建与三维生成诊断优化

更新时间：2026-12-02 UTC。状态：**IN_PROGRESS**。本报告区分 GitHub 恢复的历史资产、本轮新训练 checkpoint 和新实验结果。历史实验01—06的结论不作修改。

## STATUS

灾后数据审计、历史代码和历史test预测恢复完成。P0 CTA-GAN + 匹配 DeltaFusion 已完成 train158/val40 训练并通过双 PPU 完整体积验证，形成可运行的 NCCT-only 回退系统。G1 3D-mADUNet 已完成20轮训练、完整 val40 生成评价和双 PPU val40 端到端推理。G1 epoch12 + 匹配 DeltaFusion 已冻结为当前完整候选，200例 test/plain 推理和输出完整性核验已完成。G2 nnU-Net Translation 正在完成严格 train158/val40 配对预处理。G3-A 已完成12轮训练、best/latest checkpoint外部备份和val40全体积评价，正在生成与G3-A严格匹配的分类缓存，尚无匹配分类器结果。G4五折诊断对照尚未开始。

## 灾后恢复范围

项目目录实际存在原始 train/val/test NIfTI、`selected_cases.csv` 和标签 Excel。重新审计 800/800 份 NIfTI 均可读取，400例 plain/enhance 文件配对完整。train 中发现两例 plain/enhance 均重复，按实验05既有排除规则剔除后使用 train158/val40；test 为200例。原始影像和表格未被覆盖。数据 shape、spacing、orientation、affine、qform/sform、HU值、有限值、文件配对和 SHA256 明细保存在本地 `runs/G0_audit/audit.json`，不上传公开仓库。

历史代码从独立临时克隆恢复。恢复来源是 GitHub `main` 在本次检查时的 HEAD `88a90c00497d83898e4d301ead0cb2c19711e1ea`。E03、E04、E05、E06 的源码、配置、报告和相关历史文件保存在 `recovery/historical_code/`。本轮没有从 GitHub 找回 E05/E06 大型模型 checkpoint。历史test预测CSV已单独保存在 `recovery/historical_predictions/`。

## 历史test200预测核验

E05 `predictions.csv` SHA256 为 `5dfa4232dc3bbb884ca0b587063ce576241f85b7c62b9f0b9276e0c852c8c97c`。E06 `predictions.csv` SHA256 为 `38e1666621c6e8fec5658bbe203f7acaad98666a51b91174a42136780b5b9e92`。两份文件均有200个唯一病例ID，逐例概率相同。新上传的200份 `test/plain` 文件名和 ID 对应，两份历史表内的 `plain_sha256` 均200/200匹配，状态为 `HISTORICAL_FROZEN_PREDICTIONS_RECOVERED`。这只恢复了历史模型的输出记录，没有恢复历史模型权重。本轮没有用 `test/enhance` 或test标签选择模型。

## G0—G5 统一结果表

除 G0 外，生成评价均为完整 val40，使用 canonical RAS、HU clip `[-1000,3000]`、PSNR range 4000、局部7×7×7 3D SSIM、病例等权。分类指标为固定阈值0.5的患者级 train158/val40 内部评价；它们不等价于固定五折 OOF。

| 组别 | 方法与训练范围 | 评价样本 | MAE HU | PSNR dB | SSIM | AUROC | AUPRC | ACC | SEN | SPE | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G0 | 数据、代码、设备和历史输出恢复审计 | train/val/test 共800份影像 | — | — | — | — | — | — | — | — | COMPLETE_WITH_LIMITATIONS |
| P0-G | CTA-GAN官方模块及官方初始化，train158训练12轮 | val40 | 69.5009 | 27.4503 | 0.814027 | — | — | — | — | — | COMPLETE |
| P0-R0 | FlexiCT-3D NCCT-only，train158训练20轮 | val40 | — | — | — | 1.0000 | 1.0000 | 0.9500 | 0.9000 | 1.0000 | COMPLETE，内部验证 |
| P0-R2 | 同一P0生成器sCTA缓存的DeltaFusion，train158训练20轮 | val40 | — | — | — | 0.9775 | 0.9811 | 0.9250 | 0.9500 | 0.9000 | COMPLETE，内部验证 |
| G1-G | 官方3D-mADUNet结构，从头训练，96³真实3D patch，train158训练20轮，选epoch12 | val40 | 66.1914 | 27.8256 | 0.823758 | — | — | — | — | — | 生成评价COMPLETE |
| G1-R2 | 与G1 epoch12生成器严格匹配的FlexiCT-3D DeltaFusion，train158训练20轮，best epoch17 | val40端到端 | — | — | — | 1.0000 | 1.0000 | 0.9750 | 0.9500 | 1.0000 | COMPLETE，固定内部验证 |
| G2-G | nnU-Net Translation 3d_fullres残差U-Net，train158，独立nnU-Net环境 | val40 | — | — | — | — | — | — | — | — | 配对预处理进行中，未开始GPU训练 |
| G3-A-G | G1 epoch12 sCTA + NCCT的3D残差精修，无mask，96³ patch，train158训练12轮，best epoch11 | val40全体积 | 65.3957 | 27.8965 | 0.827022 | — | — | — | — | — | COMPLETE，分类器待训练 |
| G3-A-R2 | 与G3-A严格匹配的FlexiCT-3D DeltaFusion，train158训练待开始 | val40 | — | — | — | — | — | — | — | — | 分类缓存构建中 |
| G4 | 固定五折R0/R1/R2/R3诊断对照 | 固定158例OOF | — | — | — | — | — | — | — | — | NOT_STARTED |
| G5-P0 | 新训练CTA-GAN + 匹配DeltaFusion，双卡输出完整sCTA和概率 | val40 | 69.5009 | 27.4503 | 0.814027 | 0.9775 | 0.9811 | 0.9250 | 0.9500 | 0.9000 | 可运行回退系统COMPLETE |
| G5-G1 | 新训练3D-mADUNet + 匹配DeltaFusion，双卡输出完整sCTA和概率 | val40 | 66.1914 | 27.8256 | 0.823758 | 1.0000 | 1.0000 | 0.9750 | 0.9500 | 1.0000 | COMPLETE，固定内部验证 |

P0-R0 的 Brier/LogLoss/ECE 为0.01946/0.06164/0.04603，TN/FP/FN/TP为20/0/2/18。P0-R2 为0.06649/0.21782/0.08279，TN/FP/FN/TP为18/2/1/19。G1-R2 从合并后的40例端到端概率重新计算，Brier/LogLoss/ECE为0.01902/0.05718/0.03744，TN/FP/FN/TP为20/0/1/19。G1-R2 的模型选择依据是固定val40 BCE最小值，best epoch17。

G1 generator训练完整 checkpoint SHA256 为 `f0251ede513e711e941af197f42eef017132192b301fe8999724c26f6a805819`，选中的epoch12 generator训练 checkpoint SHA256 为 `c3d16258dc8b69fb9667157bffbba31ef83eefc8b7d596dd52fa8c30c8b048c5`。供安全推理加载的纯tensor generator SHA256 为 `62a808e2310803d3bef5e42f009b77bbccc38f300fd02fa7f36f00b53183f298`。G1 DeltaFusion best训练 checkpoint SHA256 为 `10ea459cf90b80856af80dbf13aad32add459b3adb727b4d9e415ac57d68bbc8`，纯tensor推理 checkpoint SHA256 为 `212e2166c91682d1e09ef60e12a7c2a4eff9060ac9292999386d790642a6d04a`。推理checkpoint只保留模型张量，便于使用 PyTorch `weights_only=True` 加载；训练原始checkpoint另行保留。G3-A best epoch11 SHA256 为 `62b2d21ae51916ad0ab48421e82cd014163c7452589b140542f808034c6ecec0`，epoch12 latest SHA256 为 `8715cdfa351883c06012ced3ff3eff4088ada62dae48352aad27b97d5efbffa1`。

## 历史结果对照与本轮变化

E05历史val40为 MAE/PSNR/SSIM `67.5910/27.6266/0.820050`，E06为 `67.2611/27.6615/0.821483`。本轮P0 CTA-GAN为`69.5009/27.4503/0.814027`，生成质量低于两组历史结果。G1 epoch12相对E05改善1.3996 HU、0.1990 dB、0.003708 SSIM；相对E06改善1.0697 HU、0.1641 dB、0.002275 SSIM，评价协议相同。G3-A相对G1改善0.7957 HU、0.0709 dB、0.003264 SSIM，仍需匹配分类器的端到端val40评价后才能判断是否成为完整候选。G1-R2 val40 AUROC 1.0是train158/val40内部结果，尚无五折OOF证据，不能与E05五折OOF AUROC 0.9085直接比较。

### G1 val40端到端复核

两张PPU各推理20例，输出40份完整sCTA NIfTI和40行唯一病例预测。每份输出在保存后重读并核对shape、affine、qform/sform、有限HU值和范围。PPU0 shard用时963.1秒、PPU1 shard用时852.9秒，峰值分配显存各11.27 GiB。将同一val NCCT分别放到两张PPU推理，float32 sCTA数组SHA256相同，患者概率完全一致。合并CSV SHA256为 `e3d841925dce1f71cf4497e9a5aeebfda7c13c5547107af580cc148b1da04454`，完整val分类指标写入 `runs/G5_final_selection/G1_val40/metrics.json`。推理入口另以单份val/plain NIfTI验证 `--plain-file` 模式，输出1份sCTA和1行概率记录，用时58.6秒。代码同时提供未分片目录批量模式和可配置数量的PPU分片模式。

### 冻结G1候选test/plain推理

模型冻结后仅读取`训练验证/test/plain`完成200例NCCT-only推理，PPU0和PPU1各处理100例，分别用时2593.2秒和2392.9秒，峰值分配显存约11.27 GiB。输出200份完整sCTA NIfTI及200行预测，病例ID与输入完全一一对应；逐例核验概率、标签、状态、耗时、shape、affine、qform/sform，推理时检查的有限值和HU范围均通过。新test/plain与历史E05、E06预测记录中的plain SHA256各200/200匹配。另以同一test/plain病例执行双卡复算，sCTA最大绝对差0 HU，概率差0。合并预测CSV SHA256为`4632af234736a405d76e638f05fdd0dc648ef271a3e235d463a86f5aa12cee85`，完整性摘要保存在`recovery/test200_inference_validation.json`。没有读取test/enhance或test标签。该预测尚未核验官方提交schema。

## 双PPU真实运行记录

服务器识别两张 PPU-ZW810E，每张98,304 MiB显存。环境为Python3.12、`torch 2.9.0+ppu2.0.0`。已在PPU执行真实3D卷积前向/反向和BF16训练。G1训练使用PPU0、96³ patch、每病例2个训练patch、seed707，完成20轮。G1-R2在PPU1完成20轮训练。G3-A在PPU0完成12轮训练和PPU1完整val40全体积评价。G3-A匹配分类缓存在PPU1构建，输入为固定G1缓存和已冻结G3 refiner，范围严格为train158/val40。冻结G1候选test/plain推理曾在PPU0/PPU1分片并行完成，单例双卡输出一致。G3首版缓存形状审计发现重复spacing重采样，训练在生成checkpoint前被检查中止，旧缓存保留。修正后`E07_G1_madunet_full_v2`缓存198例已完成，并逐例核验源缓存SHA、生成器SHA和缓存SHA。G2在隔离的`.envs/nnunet`环境构建严格train158/val40配对全分辨率数据，未替换主实验依赖。

## 代码、权重和模型来源

- CTA-GAN官方源码固定在 `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`，官方初始化权重严格加载，SHA256 `65517c917bcd1a6cc42c3040cdebf3fe59993e4302b4ccf682588b081277e7cb`。
- FlexiCT官方源码固定在 `fd74ac06a31813fe02805674e96f811e9b2a5c43`，FlexiCT-3D初始化权重严格加载，SHA256 `640aa0a33c006d89bfdfbd0150b13e37f298b83b938ca02985fae6a06e8ef1c1`。
- 3D-mADUNet官方源码固定在 `7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a`，保留AttentionDenseUNet、多分辨率输入、深监督、3D判别器和原论文GAN训练机制，适配NCCT到CTA配对翻译。官方README中的Google Drive权重文件夹已分别用cookies和无cookies尝试清单读取，`gdown`均返回“Cannot retrieve the public link of the file”，提示文件可能未开放链接权限或访问受限。Git克隆内仅有空checkpoint目录，没有权重文件。G1因此从随机初始化训练，不声称使用官方预训练权重，也没有恢复历史比赛权重。
- nnU-Net Translation官方源码固定在 `f329264466eff8dc359bb4fd360a6fc5f3e7409e`，当前按其3d_fullres残差U-Net规划训练。
- G3-A借鉴2S-CEDiff两阶段生成和3D一致性思路。2S-CEDiff论文没有核实到可直接复现的完整官方代码。本轮G3-A属于3D残差精修创新适配，不称为官方复现。没有可靠主动脉mask，因此不训练G3-B。

## 回退系统和推理入口

当前冻结候选为G1 epoch12 3D-mADUNet + best epoch17匹配DeltaFusion，模型身份记录在`final_selection/frozen_config.json`和`model_manifest.json`。配置明确记录G1未加载官方预训练权重，尝试获取的README官方Drive文件夹未能列出文件。P0回退配置另存为`final_selection/frozen_config_p0_recovery.json`，两套checkpoint均保留。推理入口`final_selection/infer_ncct_only.py`支持单NCCT、目录批量和多卡分片，只读取plain NCCT，输出整份sCTA NIfTI、概率、0/1标签、推理时间、模型SHA256和输入NCCT SHA256。

## checkpoint外部备份

checkpoint独立备份位置为私有Google Drive目录，未向外共享。CTA-GAN官方初始化、P0完整训练checkpoint、P0 generator、G1 generator epoch12/20和G1训练latest checkpoint已经完成SHA256回读核验。G1 DeltaFusion纯tensor推理权重6片备份及1.73GB训练checkpoint 17片备份均已上传；训练checkpoint的全部17片已下载并重组，SHA256与本地源文件完全相同。G3-A best epoch11与latest epoch12 checkpoint均已下载回读，SHA256匹配。P0分类器和NCCT-only分类器存在分片清单及抽样回读记录。本地`/data`对象存储挂载写入失败，未作为已验证备份。

GitHub只保存源码、配置、报告、轻量结果和`总结`，不保存NIfTI、合成CTA、患者病例清单、训练缓存或大型checkpoint。历史test CSV留在本地恢复目录，不推送公开仓库。

## 官方提交schema与test隔离

官方公开页面目前不足以核验Challenge 4提交schema，因此`official_schema`保持`OFFICIAL_SCHEMA_UNVERIFIED`。本报告不声称本地输出已通过官方格式验收。历史CSV与test plain SHA核验仅用于灾后资产恢复。新模型选择和val指标不读取test增强CTA或标签。冻结G1候选的200例推理只读取`训练验证/test/plain`，已完成生成和完整性验证。全程不读取test增强CTA或标签。

## 后续执行状态

- 完成G1候选200例双卡推理、合并与输出数量和geometry检查。
- 完成G3-A匹配DeltaFusion训练和val40端到端评价，再决定是否保留为完整系统候选。
- 等G2严格预处理完成后，在PPU1启动nnU-Net Translation正式训练并评价全部40例。
- 根据生成质量和匹配分类器证据选择一个完整系统，冻结config、manifest和权重SHA。
- G1冻结候选200例推理已完成。若G3-A成为最终候选，使用其匹配分类器重新冻结并对test/plain重新推理。
- 按剩余时间推进固定五折诊断对照。没有完成全部外折时只报告真实完成的范围，不外推为正式OOF结果。
- 更新本报告、《总结》和GitHub分支状态。官方提交schema若仍不可访问，持续保留`OFFICIAL_SCHEMA_UNVERIFIED`。
