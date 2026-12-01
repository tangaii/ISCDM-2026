# 实验07：灾后模型重建与三维生成诊断优化

更新时间：2026-12-02 UTC。状态：**IN_PROGRESS**。本报告区分 GitHub 恢复的历史资产、本轮新训练 checkpoint 和新实验结果。历史实验01—06的结论不作修改。

## STATUS

灾后数据审计、历史代码和历史test预测恢复完成。P0 CTA-GAN + 匹配 DeltaFusion 已完成 train158/val40 训练并形成可运行回退系统。G1 3D-mADUNet 已完成20轮训练、val40生成评价和端到端验证。G3-A 3D残差精修及严格匹配的DeltaFusion分类器均已完成 train158/val40 训练与双PPU全体积验证，当前冻结为生成指标领先的完整候选。G3-A 已完成test/plain双PPU推理及200例输出核验。G2 nnU-Net Translation的严格train158/val40配对数组准备已完成，官方3d_fullres残差U-Net已在PPU1开始40轮正式训练。G4固定五折已开始，目前仅完成R0第1折，不构成OOF结果。

## 灾后恢复范围

项目目录实际存在原始 train/val/test NIfTI、`selected_cases.csv` 和标签 Excel。重新审计 800/800 份 NIfTI 均可读取，400例 plain/enhance 文件配对完整。train 中发现两例 plain/enhance 均重复，按实验05既有排除规则剔除后使用 train158/val40；test 为200例。原始影像和表格未被覆盖。数据 shape、spacing、orientation、affine、qform/sform、HU值、有限值、文件配对和 SHA256 明细保存在本地 `runs/G0_audit/audit.json`，不上传公开仓库。

历史代码从独立临时克隆恢复。恢复来源是 GitHub `main` 在本次检查时的 HEAD `88a90c00497d83898e4d301ead0cb2c19711e1ea`。E03、E04、E05、E06 的源码、配置、报告和相关历史文件保存在 `recovery/historical_code/`。本轮没有从 GitHub 找回 E05/E06 大型模型 checkpoint。历史test预测CSV已单独保存在 `recovery/historical_predictions/`，不推送到公开仓库。

本次公开仓库检查发现远端分支为`main`和`experiment07-recovery`，没有标签。Releases页面没有发布记录。Actions页面没有显示可下载artifact或历史运行；GitHub REST API返回匿名请求速率限制，因此未能通过API确认artifact清单。仓库树中没有`.gitattributes`或Git LFS指针文件，当前环境未安装`git-lfs`。本轮没有发现可恢复的大型历史checkpoint或其他已配置的公开备份位置。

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
| G2-G | nnU-Net Translation 3d_fullres残差U-Net，train158训练、val40验证，隔离nnU-Net环境，40轮预算 | val40 | — | — | — | — | — | — | — | — | PPU1正式训练进行中，第18/40轮；尚无完整val40生成指标 |
| G1-G-recovery | 官方3D-mADUNet结构，从随机初始化复训，96³ patch，train158，seed708，12轮预算 | val40 | — | — | — | — | — | — | — | — | PPU0进行中，第2轮完成；best/latest与结束验证待定 |
| G3-A-G | G1 epoch12 sCTA + NCCT的3D残差精修，无mask，96³ patch，train158训练12轮，best epoch11 | val40全体积 | 65.3957 | 27.8965 | 0.827022 | — | — | — | — | — | COMPLETE |
| G3-A-R2 | 与G3-A精确匹配的FlexiCT-3D DeltaFusion，train158训练20轮，best epoch17 | val40端到端 | — | — | — | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | COMPLETE，固定内部验证 |
| G4-R0-F1 | NCCT-only FlexiCT-3D，固定折1 train127训练20轮、held31评价 | held31 | — | — | — | 0.8833 | 0.8857 | 0.7742 | 0.6667 | 0.8750 | 单折PARTIAL，不是OOF汇总 |
| G4 | 固定五折R0/R1/R2/R3诊断对照 | 固定158例OOF | — | — | — | — | — | — | — | — | PARTIAL，仅R0折1完成 |
| G5-P0 | 新训练CTA-GAN + 匹配DeltaFusion，双卡输出完整sCTA和概率 | val40 | 69.5009 | 27.4503 | 0.814027 | 0.9775 | 0.9811 | 0.9250 | 0.9500 | 0.9000 | 可运行回退系统COMPLETE |
| G5-G1 | 新训练3D-mADUNet + 匹配DeltaFusion，双卡输出完整sCTA和概率 | val40 | 66.1914 | 27.8256 | 0.823758 | 1.0000 | 1.0000 | 0.9750 | 0.9500 | 1.0000 | COMPLETE，固定内部验证 |
| G5-G3A | G1 + G3-A残差精修 + 严格匹配DeltaFusion，双PPU端到端 | val40 | 65.3957 | 27.8965 | 0.827022 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | COMPLETE，冻结候选，内部验证 |

P0-R0 的 Brier/LogLoss/ECE 为0.01946/0.06164/0.04603，TN/FP/FN/TP为20/0/2/18。P0-R2 为0.06649/0.21782/0.08279，TN/FP/FN/TP为18/2/1/19。G1-R2 的 Brier/LogLoss/ECE 为0.01902/0.05718/0.03744，TN/FP/FN/TP为20/0/1/19，best epoch17。G3-A-R2 从双PPU合并后的40例端到端概率重新计算，Brier/LogLoss/ECE为0.001440/0.011241/0.010430，TN/FP/FN/TP为20/0/0/20；checkpoint由train158训练、固定val40 BCE选为epoch17。该内部结果尚无五折OOF校准证据。

G4-R0折1的31例 held 指标为Brier/LogLoss/ECE 0.22140/1.69031/0.22840，TN/FP/FN/TP为14/2/5/10，分类checkpoint SHA256为`d01b3a9c4f005af0cab202821ef4ddca184ddfe1e2a4f162f1b472d43fa827d5`。该结果仅覆盖固定第1折R0，暂不能代表R0五折，也不能与实验05的五折OOF AUROC比较。

G1 generator训练完整 checkpoint SHA256 为 `f0251ede513e711e941af197f42eef017132192b301fe8999724c26f6a805819`，选中的epoch12 generator训练 checkpoint SHA256 为 `c3d16258dc8b69fb9667157bffbba31ef83eefc8b7d596dd52fa8c30c8b048c5`。供安全推理加载的纯tensor generator SHA256 为 `62a808e2310803d3bef5e42f009b77bbccc38f300fd02fa7f36f00b53183f298`。G1 DeltaFusion best训练 checkpoint SHA256 为 `10ea459cf90b80856af80dbf13aad32add459b3adb727b4d9e415ac57d68bbc8`，纯tensor推理 checkpoint SHA256 为 `212e2166c91682d1e09ef60e12a7c2a4eff9060ac9292999386d790642a6d04a`。推理checkpoint只保留模型张量，便于使用 PyTorch `weights_only=True` 加载；训练原始checkpoint另行保留。G3-A best epoch11 SHA256 为 `62b2d21ae51916ad0ab48421e82cd014163c7452589b140542f808034c6ecec0`，epoch12 latest SHA256 为 `8715cdfa351883c06012ced3ff3eff4088ada62dae48352aad27b97d5efbffa1`。

## 历史结果对照与本轮变化

E05历史val40为 MAE/PSNR/SSIM `67.5910/27.6266/0.820050`，E06为 `67.2611/27.6615/0.821483`。本轮P0 CTA-GAN为`69.5009/27.4503/0.814027`，生成质量低于两组历史结果。G1 epoch12相对E05改善1.3996 HU、0.1990 dB、0.003708 SSIM；相对E06改善1.0697 HU、0.1641 dB、0.002275 SSIM，评价协议相同。G3-A相对G1继续改善0.7957 HU、0.0709 dB、0.003264 SSIM，且其匹配分类器在固定val40上AUROC、AUPRC、ACC、SEN、SPE均为1.0。该诊断结果是train158/val40内部验证，尚无固定五折OOF证据，不能与E05五折OOF AUROC 0.9085直接比较。

### G1 val40端到端复核

两张PPU各推理20例，输出40份完整sCTA NIfTI和40行唯一病例预测。每份输出在保存后重读并核对shape、affine、qform/sform、有限HU值和范围。PPU0 shard用时963.1秒、PPU1 shard用时852.9秒，峰值分配显存各11.27 GiB。将同一val NCCT分别放到两张PPU推理，float32 sCTA数组SHA256相同，患者概率完全一致。合并CSV SHA256为 `e3d841925dce1f71cf4497e9a5aeebfda7c13c5547107af580cc148b1da04454`，完整val分类指标写入 `runs/G5_final_selection/G1_val40/metrics.json`。推理入口另以单份val/plain NIfTI验证 `--plain-file` 模式，输出1份sCTA和1行概率记录，用时58.6秒。代码同时提供未分片目录批量模式和可配置数量的PPU分片模式。

### 冻结G1候选test/plain推理

模型冻结后仅读取`训练验证/test/plain`完成200例NCCT-only推理，PPU0和PPU1各处理100例，分别用时2593.2秒和2392.9秒，峰值分配显存约11.27 GiB。输出200份完整sCTA NIfTI及200行预测，病例ID与输入完全一一对应；逐例核验概率、标签、状态、耗时、shape、affine、qform/sform，推理时检查的有限值和HU范围均通过。新test/plain与历史E05、E06预测记录中的plain SHA256各200/200匹配。另以同一test/plain病例执行双卡复算，sCTA最大绝对差0 HU，概率差0。合并预测CSV SHA256为`4632af234736a405d76e638f05fdd0dc648ef271a3e235d463a86f5aa12cee85`，完整性摘要保存在`recovery/test200_inference_validation.json`。没有读取test/enhance或test标签。该预测尚未核验官方提交schema。

### 冻结G3-A候选test/plain推理

冻结G3-A候选后只读取`训练验证/test/plain`完成200例NCCT-only双PPU分片推理，PPU0处理100例用时2868.6秒，PPU1处理100例用时2729.2秒，峰值显存各11.59 GiB。输出200份完整sCTA NIfTI和200行预测。验证逐例核对唯一ID与输入覆盖、概率和标签、输出shape/affine/qform/sform、重读后的有限值及HU范围；200/200通过。输入plain SHA与历史E05、E06记录各200/200匹配。预测CSV SHA256为`cca7cb12d607a5aab9bd25e18857fb211eeb4c1ede577b087404c35d05b8af89`，验证摘要位于`recovery/e07_g3a_madunet_refinement_deltafusion_train158_val40_20261202_test200_validation.json`。该工作是冻结模型后的完整性推理，不读取test/enhance或标签，也不代表官方schema已验证。

## 双PPU真实运行记录

服务器识别两张 PPU-ZW810E，每张98,304 MiB显存。环境为Python3.12、`torch 2.9.0+ppu2.0.0`。已在PPU执行真实3D卷积前向/反向和BF16训练。G1主训练使用PPU0、96³ patch、每病例2个训练patch、seed707，完成20轮；第二组G1从随机初始化恢复复训使用PPU0、seed708、12轮预算，目前第2轮完成。G1-R2在PPU1完成20轮训练。G3-A在PPU0完成12轮训练和PPU1完整val40全体积评价。冻结G3-A候选test/plain推理在PPU0/PPU1各处理100例并完成200例核验。G3首版缓存形状审计发现重复spacing重采样，训练在生成checkpoint前被检查中止，旧缓存保留。修正后`E07_G1_madunet_full_v2`缓存198例已完成，并逐例核验源缓存SHA、生成器SHA和缓存SHA。G2在隔离的`.envs/nnunet`环境使用严格train158/val40配对3d_fullres数组开始PPU1训练，当前第18/40轮，验证loss相较初期下降。两卡此时均为100%利用率。官方nnU-Net Translation smoke test的MRCT、AFP与推理测试通过。

## 代码、权重和模型来源

- CTA-GAN官方源码固定在 `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`，官方初始化权重严格加载，SHA256 `65517c917bcd1a6cc42c3040cdebf3fe59993e4302b4ccf682588b081277e7cb`。
- FlexiCT官方源码固定在 `fd74ac06a31813fe02805674e96f811e9b2a5c43`，FlexiCT-3D初始化权重严格加载，SHA256 `640aa0a33c006d89bfdfbd0150b13e37f298b83b938ca02985fae6a06e8ef1c1`。
- 3D-mADUNet官方源码固定在 `7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a`，保留AttentionDenseUNet、多分辨率输入、深监督、3D判别器和原论文GAN训练机制，适配NCCT到CTA配对翻译。官方README中的Google Drive权重文件夹已分别用cookies和无cookies尝试清单读取，`gdown`均返回“Cannot retrieve the public link of the file”，提示文件可能未开放链接权限或访问受限。Git克隆内仅有空checkpoint目录，没有权重文件。G1因此从随机初始化训练，不声称使用官方预训练权重，也没有恢复历史比赛权重。
- nnU-Net Translation官方源码固定在 `f329264466eff8dc359bb4fd360a6fc5f3e7409e`，当前按其3d_fullres残差U-Net规划训练。
- G3-A借鉴2S-CEDiff两阶段生成和3D一致性思路。2S-CEDiff论文没有核实到可直接复现的完整官方代码。本轮G3-A属于3D残差精修创新适配，不称为官方复现。没有可靠主动脉mask，因此不训练G3-B。

### G3-A val40端到端复核

PPU0和PPU1各处理20例，输出40份G3-A精修sCTA及40行唯一预测，推理耗时约1026秒和939秒，峰值分配显存各约11.59 GiB。合并预测CSV SHA256为`f2c2d7a07d374da175a9ff74d2e680787c7846ea7058a44589913d31bb15afb1`，指标为AUROC/AUPRC/ACC/SEN/SPE/F1均1.0，Brier/LogLoss/ECE为0.001440/0.011241/0.010430。每例由同一冻结G3-A生成器产生的sCTA缓存训练DeltaFusion，HU差值在训练、验证和推理均定义为`clip((sCTA_raw_HU-NCCT_raw_HU)/2000,-2,2)`。这是固定val40内部结果，不是OOF估计。

## 回退系统和推理入口

当前冻结候选为G1 epoch12 3D-mADUNet + G3-A残差精修 + 与refined sCTA严格匹配的DeltaFusion，模型身份记录在`final_selection/frozen_config_g3a.json`及`model_manifest_g3a_candidate.json`。G3-A未加载可得的官方预训练权重，其refiner属于基于2S-CEDiff思路的创新适配。G1独立候选和P0回退候选的配置及权重仍保留。推理入口`final_selection/infer_ncct_only.py`支持单NCCT、目录批量和多卡分片，只读取plain NCCT，输出整份sCTA NIfTI、概率、0/1标签、推理时间、模型SHA256和输入NCCT SHA256。

## checkpoint外部备份

checkpoint独立备份位置为私有Google Drive目录，未向外共享。CTA-GAN官方初始化、P0完整训练checkpoint、P0 generator、G1 generator epoch12/20和G1训练latest checkpoint已经完成SHA256回读核验。G1 DeltaFusion纯tensor推理权重及训练checkpoint已上传，训练checkpoint分片完成重组SHA核验。G3-A refiner best/latest训练checkpoint已下载回读且SHA256匹配。G3-A DeltaFusion训练best/latest checkpoint共34片、推理权重6片均已上传并校验远端大小；推理权重6片完整下载重组SHA已验证，训练checkpoint抽样分片回读匹配。中途恢复的G1 seed708 epoch2完整checkpoint已上传并下载回读，SHA256均为`50e30cc2c6effad8b251472299196e13baac0080b3bc7151f270dbbb528e73ff`。G2 nnU-Net epoch10 latest checkpoint按6片上传，整文件SHA256 `681a29484b6267c5352432580ee5e01d385d298a35c800218d4711143b0229a7`，首片下载回读SHA匹配；尚未从Drive完整下载重组该中途checkpoint。分片及Drive文件ID记录在`recovery/G2_nnunet_external_backup_manifest.json`，G1恢复点在`recovery/G1_madunet_recovery_external_backup_manifest.json`。本地`/data`对象存储挂载写入失败，未作为已验证备份。

GitHub只保存源码、配置、报告、轻量结果和`总结`，不保存NIfTI、合成CTA、患者病例清单、训练缓存或大型checkpoint。历史test CSV留在本地恢复目录，不推送公开仓库。

## 官方提交schema与test隔离

已检查ISICDM 2026官网`https://www.imagecomputing.org/isicdm2026/`，页面没有可读的Challenge 4提交细则。当前无法确认提交schema、能否单独提交诊断概率、是否要求合成CTA与诊断来自同一模型流程，也无法从该页面核实12月9日提交截止日期及时区。因此`official_schema`保持`OFFICIAL_SCHEMA_UNVERIFIED`，本地输出不声称已通过官方格式验收。历史CSV与test plain SHA核验仅用于灾后资产恢复。新模型选择和val指标不读取test增强CTA或标签。G1和G3-A候选的200例推理均已完成核验。全程不读取test增强CTA或标签。

## 后续执行状态

- 完成G3-A候选200例双卡推理、合并和NIfTI geometry、ID、概率及历史plain SHA检查。
- G2严格预处理和PPU1正式训练已启动，第18/40轮；训练结束后执行val40全体积预测与生成评价，并备份最终best及恢复checkpoint。
- G1 seed708恢复复训在PPU0执行，第2/12轮已完成；逐轮最新checkpoint保留本地并在关键轮次更新私有备份。
- 完成G4固定五折R0/R1/R2所需的其余折；当前仅有R0折1单折结果。
- 根据G2真实val40生成结果和完整系统比较，保留最终候选。
- 按剩余时间推进固定五折诊断对照。没有完成全部外折时只报告真实完成的范围，不外推为正式OOF结果。
- 更新本报告、《总结》和GitHub分支状态。官方提交schema若仍不可访问，持续保留`OFFICIAL_SCHEMA_UNVERIFIED`。
