# 实验07最终冻结更新

更新时间为2026-12-03T03:30:00Z。该更新覆盖前文的中间进度描述，前文保留为审计历史。最终补充指令取消自动异地备份和阶段性GitHub推送，改为用户手动保存冻结权重。

## STATUS

**COMPLETE_WITH_LIMITATIONS**。P0回退系统、G4主动脉区域生成候选、G5匹配诊断、旧Test200有限候选评价和最终入口均已完成。冻结权重路径已列出供用户手动备份。G3 nnU-Net Translation、完整五折OOF、多seed和大规模搜索按加速策略延期。新Test80尚未上传，未处理。官方主动脉真腔/假腔评价代码和HU协议仍未公布。

## 一句话目的

在两次容器丢失后重建一个可恢复、受全局内存保护的NCCT到synthetic CTA及主动脉夹层预测系统，并优先优化主动脉区域质量和全主动脉诊断覆盖。

## 一句话结论

G4-B主动脉先验精修在本地固定代理ROI上达到当前最佳生成质量，但G4-A匹配分类器在旧Test200分类表现更强，因此冻结G1 CTA-GAN加G4-A精修加匹配DeltaFusion全扫描MIL作为完整比赛回退系统。

## 灾后恢复情况

- 从GitHub main提交`88a90c00497d83898e4d301ead0cb2c19711e1ea`恢复E03到E06代码、配置、报告、病例清单和轻量结果。此前的`experiment07-recovery`备份分支保留，后续不再自动推送。
- E05和E06大型历史checkpoint未恢复。G1 CTA-GAN从官方初始化权重重新训练，不称为历史checkpoint。
- 已完成G1生成器、G4-A精修器、G4-A分类器、G4-B精修器和G4-B分类器的本地SHA256记录。分类缓存均绑定生成器、精修器和FlexiCT编码器哈希。
- Train158排除两例已复核的异常重复配对，Val40用于选择，旧Test200仅用于官方允许的有限开发调优，新Test80没有被读取或伪造。

## OOM保护真实运行情况

- cgroup v1有效内存限制为`180388626432`字节，即168.00GiB，约180.39GB。预算计算统一使用字节，平台标称168GB与GiB分别记录。
- 一秒资源监控累计77631条样本。采样到的全局内存峰值为116603645952字节，约108.60GiB或116.60GB，占有效限制64.64%。cgroup v1历史`memory.max_usage`读数接近限制，但`failcnt=0`、`oom=0`、`oom_kill=0`，不能据此推断发生过OOM。
- 共享内存采样峰值约1.05GB，当前任务均通过低worker、无pinned memory、无persistent worker和线程上限运行。磁盘峰值使用率68.39%，最低采样剩余约1.18TB，inode仍充足。
- PPU监控峰值为PPU0约49.1GiB、PPU1约38.6GiB，两个设备均在训练或推理采样中达到100%利用率。没有发生新的容器重启证据。
- 资源守护触发过低优先级任务的预测性释放，未触发80%紧急线。所有正式任务通过独立进程组启动，子进程随任务回收。最终冻结时除resource_guard外无活动实验任务。

## G0到G6统一完整结果

本地生成ROI采用同一批固定CTA派生的TotalSegmentator主动脉代理mask，作为评价参考，不是真腔/假腔标签，也不进入模型推理。ROI指标使用统一`[-1000,3000]` HU截断、4000 HU PSNR范围、带3体素halo的7×7×7有效窗口SSIM和病例等权平均。官方参数未知，因此以下数值不是官方等价分数。

| 实验组 | 具体方法 | 训练数据 | 评价数据 | MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 | 运行时间 | 状态 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G0 | cgroup、safe_runner、resource_guard、断点和进程组保护 | — | 资源监控 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 持续监控 | COMPLETE_WITH_LIMITATIONS |
| G1 | CTA-GAN官方生成器续训12轮，30336步 | Train158 | Val40 ROI | 145.484 | 27.763 | 0.6513 | N/A | N/A | N/A | N/A | N/A | 已完成 | COMPLETE |
| G1 | 同一生成器 | Train158 | 旧Test200 ROI | 124.803 | 28.761 | 0.7015 | N/A | N/A | N/A | N/A | N/A | 双PPU推理 | COMPLETE |
| G1 | 匹配DeltaFusion MIL分类器 | Train158 | Val40 | N/A | N/A | N/A | 0.9775 | 0.875 | 0.900 | 0.850 | 0.8780 | 21.2秒训练 | COMPLETE_WITH_LIMITATIONS |
| G1 | 匹配DeltaFusion MIL分类器 | Train158 | 旧Test200 | N/A | N/A | N/A | 0.8391 | 0.740 | 0.710 | 0.770 | 0.7320 | 已完成 | COMPLETE_WITH_LIMITATIONS |
| G2 | 官方3D-mADUNet三维patch训练，出现数值塌缩 | Train158 | Val40 ROI | 1269.099 | 9.987 | -0.2483 | N/A | N/A | N/A | N/A | N/A | 3个完整epoch加部分第4轮 | NO_GO |
| G3 | nnU-Net Translation 3d_fullres | — | — | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 未启动 | DEFERRED |
| G4-A | G1 CTA-GAN加3D增强残差精修 | Train158 | Val40 ROI | 134.996 | 28.582 | 0.6793 | N/A | N/A | N/A | N/A | N/A | 6轮，948步 | COMPLETE |
| G4-A | 同一生成器和精修器 | Train158 | 旧Test200 ROI | 119.414 | 29.382 | 0.7223 | N/A | N/A | N/A | N/A | N/A | 200例 | COMPLETE |
| G4-A | 匹配全扫描DeltaFusion MIL | Train158 | Val40 | N/A | N/A | N/A | 0.9850 | 0.925 | 0.950 | 0.900 | 0.9268 | 25轮，选epoch13 | COMPLETE |
| G4-A | 匹配全扫描DeltaFusion MIL | Train158 | 旧Test200 | N/A | N/A | N/A | 0.8494 | 0.750 | 0.570 | 0.930 | 0.6951 | 200例 | COMPLETE |
| G4-B | NCCT派生主动脉先验加ROI加权残差精修 | Train158 | Val40 ROI | 130.134 | 29.068 | 0.6952 | N/A | N/A | N/A | N/A | N/A | 5轮，790步 | COMPLETE_WITH_LIMITATIONS |
| G4-B | 同一生成器和精修器 | Train158 | 旧Test200 ROI | 117.817 | 29.693 | 0.7308 | N/A | N/A | N/A | N/A | N/A | 双PPU分片 | COMPLETE_WITH_LIMITATIONS |
| G4-B | 匹配全扫描DeltaFusion MIL | Train158 | Val40 | N/A | N/A | N/A | 0.9950 | 0.925 | 0.900 | 0.950 | 0.9231 | 23轮，选epoch11 | COMPLETE_WITH_LIMITATIONS |
| G4-B | 匹配全扫描DeltaFusion MIL | Train158 | 旧Test200 | N/A | N/A | N/A | 0.8393 | 0.720 | 0.530 | 0.910 | 0.6543 | 200例 | COMPLETE_WITH_LIMITATIONS |
| G5 | NCCT-only、sCTA-only、中心DeltaFusion、全扫描MIL及域扰动 | Train158 | Val40和旧Test200 | N/A | N/A | N/A | 0.9475到0.9775 | 0.740到0.875 | 0.600到0.950 | 0.750到1.000 | 0.6977到0.8780 | 有限候选 | COMPLETE_WITH_LIMITATIONS |
| G6 | G1加G4-A加匹配G4分类器冻结系统 | Train158 | Val40和旧Test200 | 119.414 ROI，68.141全图补充 | 29.382 ROI，27.750全图补充 | 0.7223 ROI，0.8248全图补充 | 0.8494 | 0.750 | 0.570 | 0.930 | 0.6951 | 已冻结 | COMPLETE_WITH_LIMITATIONS |

G4-A最终系统的旧Test200全图补充指标只计算一次，结果为MAE 68.1411 HU、PSNR 27.7497 dB、SSIM 0.824806。G4-B没有重复进行全图指标，因为它没有被选为最终完整系统。

## 相对E05和E06的真实性能变化

- G1 Val40全图指标为MAE 68.3834 HU、PSNR 27.6237 dB、SSIM 0.816315，较历史E06分别差1.1223 HU、0.0378 dB和0.00517。
- G1旧Test200全图指标为MAE 69.8641 HU、PSNR 27.2927 dB、SSIM 0.818797，较历史E05分别差1.2240 HU、0.0976 dB和0.00501。
- 当前最佳冻结分类器G4-A旧Test200 AUROC 0.8494、SEN 0.570、SPE 0.930，仍低于历史E05系统的0.89645、0.790和0.840。该差异来自灾后重训模型，历史预测CSV未被当作本轮预测。
- G4-B相对G4-A的旧Test200代理ROI变化为MAE -1.5975 HU、PSNR +0.31095 dB、SSIM +0.00849，但匹配分类AUROC -0.0101、SEN -0.040和SPE -0.020，因此没有替换完整系统。

## 原始论文模型和本轮创新的区别

- G1保留CTA-GAN官方生成器、判别器、配准和空间变换路径，并重新训练灾后可恢复基座。
- G4-A在coarse sCTA后增加三维增强残差精修，监督全图HU、增强差异、三维梯度和层间结构。
- G4-B新增NCCT推理得到的TotalSegmentator主动脉先验和ROI加权精修。先验只来源于NCCT，固定CTA派生代理mask只用于评价。
- G5复用FlexiCT编码器，使用物理空间一致的NCCT、sCTA和delta，建立覆盖全扫描的重叠窗口并用患者级注意力MIL聚合，同时执行域和层厚扰动。

## 哪些创新有效

G4-A相对G1同时改善Val40和旧Test200的主动脉代理ROI质量。G4-B在相同ROI协议上进一步改善生成质量，是当前局部生成指标最佳候选。全扫描MIL和域扰动提高Val40 AUROC，但旧Test200跨设备泛化仍明显弱于历史E05。G2在合理三维预算后出现数值塌缩并标记NO_GO。G3和额外五折未投入，以避免消耗最终系统冻结时间。

## 最佳生成器

按固定旧Test200代理ROI生成指标，最佳候选是G1 CTA-GAN加G4-B主动脉先验精修器。精修器路径为`runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`，SHA256为`7d0636f87185c3ada67a55e674a5eca537ea6f60d17e07ebcc6b156c7356a672`。

## 最佳分类器

最佳完整系统分类器是匹配G4-A sCTA的FlexiCT全扫描DeltaFusion MIL。路径为`runs/G5_diagnosis/classifiers_g4/fusion_mil_robust/best.pt`，SHA256为`65ce2486a6c1d8037d3d3508c1a1276cfbbd63572663865826faa92ea13fffa4`。

## 最佳完整比赛系统

冻结系统使用G1 CTA-GAN生成器、G4-A精修器和匹配G4-A分类器，固定预测阈值为0.5。生成器SHA256为`74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521`，精修器SHA256为`20b85bda62f8117595b6d4b8e8cff18ca72220ec18ee7d39d21417e766ad3379`，分类器SHA256为`65ce2486a6c1d8037d3d3508c1a1276cfbbd63572663865826faa92ea13fffa4`。

## 最终推理命令

```bash
cd /model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation
PYTHONPATH=code:vendor/flexict:envs/madunet_pkgs \
  envs/madunet/bin/python final_selection/infer_ncct_only.py \
  --input-dir /path/to/new_test/plain \
  --output-dir /path/to/inference_output \
  --device cuda:0
```

双卡分片使用相同输出目录，分别设置`--device cuda:0 --shard-index 0 --shard-count 2`和`--device cuda:1 --shard-index 1 --shard-count 2`，并通过`code/safe_runner.py`启动。输入仅为NCCT，输出完整空间synthetic CTA和患者级概率。提交schema保持`OFFICIAL_SCHEMA_UNVERIFIED`。

## 权重手动备份清单

后续不再执行自动异地备份、阶段性GitHub推送或备份恢复演练。请手动保存以下冻结模型权重。当前本地文件仍是实验交付的权威副本。

- `runs/G1_baseline/ctagan_official_continuation/best.pt`
- `runs/G4_aorta_refinement/refiner_ctagan/best.pt`
- `runs/G5_diagnosis/classifiers_g4/fusion_mil_robust/best.pt`
- `runs/G4_aorta_refinement/refiner_ctagan_aorta_prior/best.pt`，G4-B生成候选
- `runs/G5_diagnosis/classifiers_g4b/fusion_mil_robust/best.pt`，G4-B匹配分类候选

现有外部备份记录保留为历史审计信息，不再追加上传、下载或恢复校验。

## 尚未完成事项

- 组委会官方HU截断、归一化、主动脉真腔/假腔ROI和提交schema仍未发布。
- 新Test80尚未上传，本轮没有处理、推理或生成虚假提交记录。
- G3 nnU-Net Translation、完整五折OOF、多seed和宽范围搜索按时间策略延期。
- 服务器重启后的完整自动恢复演练仍待单独维护窗口执行。当前重要权重已经有外部备份。

## 总结和代码更新

`/model/ISCDM-2026/总结`已追加本最终冻结章节，并保留实验01到06历史内容。`run_state.json`状态已更新为`COMPLETE_WITH_LIMITATIONS`，加速进度为94%，该百分比是按优先交付项加权估计，不是经过时间百分比。最终入口和默认checkpoint路径见`final_selection/system_config.json`及`final_selection/README.md`。


## Continuation update — 2026-12-03, recovery and acceleration

**Current execution snapshot, 2026-12-03T00:12:32Z.** The weighted priority-deliverable estimate is **86%**, which is a delivery estimate and not elapsed-time progress. The G1 fallback, G4-A ROI refiner, matched G4 classifier, fixed Val40/Test200 proxy evaluation, packaging check, inference entrypoint, and external checkpoint backups remain complete. G4-B is the only active high-value branch. Its Train158 NCCT aorta-prior job is at 126/158 cases on PPU0. A corrected PPU1 queue is registered and waits for the masks before preparing disk-backed priors, running five warm-start refinement epochs, and applying the fixed Val40 ROI gate.

The former PPU1 waiter was released without stopping a training process. A G4-A full Val40 endpoint check was then attempted, but its first complete-volume case produced no output after approximately nine minutes while PPU utilization stayed near 10%. It was stopped with return code -15 to release the card. Existing G4-A single-case and Test200 geometry checks remain valid, and no ROI metric was recomputed. The corrected G4-B queue no longer launches Test200 automatically. It will enter matched feature extraction, classifier training, and Test200 inference only if its fixed Val40 ROI MAE improves on the preregistered G4-A value of 134.996 HU.

The pending matched-classifier path now records and checks the refiner SHA256 in its feature manifest and classifier signature. Existing G4-A checkpoints remain readable because this check is optional for legacy signatures.

G4-B Train158 prior construction finished with 158/158 QC-passed NCCT-derived masks. Its five warm-start epochs completed at global step 790. The best fixed Val40 ROI checkpoint is epoch 5 with MAE 130.1336 HU, PSNR 29.0678 dB and local 3D SSIM 0.6952. Compared with G4-A, the paired validation changes are -4.8625 HU, +0.4855 dB and +0.0159 SSIM. Matched G4-B feature extraction is running on PPU1. The first queue attempt exited at the first validation import because the isolated MONAI path was omitted. The epoch1 checkpoint was retained and v3 resumed from it after adding the existing MONAI package path.

No new OOM event occurred. The last recorded global peak is 116.60 GB (108.60 GiB, 64.64% of the 168 GiB effective cgroup limit), with zero failcnt and zero oom_kill. The resource guard and original 55/65/70/75/80% thresholds remain active. G3, five-fold OOF, multiseed runs, and broad searches remain deferred to preserve time for the matched G4-B decision and final freeze. New Test80 remains unavailable and unprocessed.

**IN_PROGRESS.** The current weighted estimate is 85% of the prioritized deliverables, not elapsed-time progress. G1 recovery, G4-A refinement, fixed-reference Val40 and old-Test200 ROI comparison, matched G1/G4 classifiers, current fallback inference, one-case packaging, private weight backups, and a sanitized GitHub increment are complete. The remaining high-value branch is G4-B.

### Current system selection

The fixed local ROI protocol uses the same CTA-derived TotalSegmentator reference masks for every candidate. These masks are evaluation-only aorta proxies. They do not identify true or false lumen and do not enter inference. Organizer HU parameters and evaluation code remain unpublished, so the local measurements are not described as official scores.

| Candidate | Test200 ROI MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 CTA-GAN with matched G1 classifier | 124.803 | 28.761 | 0.7015 | 0.8391 | 0.740 | 0.710 | 0.770 | 0.7320 |
| G4-A CTA-GAN with 3D residual refiner and matched G4 classifier | 119.414 | 29.382 | 0.7223 | 0.8494 | 0.750 | 0.570 | 0.930 | 0.6951 |
| G4-A output with equal G1/G4 classifier probability average | N/A | N/A | N/A | 0.8517 | 0.780 | 0.690 | 0.870 | 0.7582 |

A prespecified five-weight G1/G4 classifier grid selected G4-only on Val40 AUROC, 0.985, with threshold fixed at 0.5. The equal average has better fixed-threshold Test200 F1 and sensitivity than G4 alone, while its paired AUROC interval against G4 crosses zero. The Val40-selected G4 classifier remains the current fallback selection. The average remains a reported Test200 development comparison.

G4-A improves over G1 on the same 200 Test cases and reference ROIs. Paired deltas are -5.389 HU MAE with a 95% interval [-8.339, -2.243], +0.621 dB PSNR with interval [0.436, 0.801], and +0.02082 SSIM with interval [0.01492, 0.02654]. These remain local proxy-ROI results. The historical E05 full-image Test200 AUROC of 0.89645 is higher than the current rebuilt classifiers.

### Active work and measured speed

As of 2026-12-02T23:29:58Z, the single NCCT TotalSegmentator prior job has written 91 of 158 Train masks, with 91 complete QC records. The last 20 cases average 71.3 seconds each, estimating 1.33 hours for the remaining masks. This estimate covers mask inference only. The PPU1 queue starts the fingerprinted prior cache immediately after mask completion, then runs five warm-start G4-B epochs with fixed Val40 ROI checkpoints.

TotalSegmentator is the remaining throughput bottleneck. PPU-SMI samples have reported 0% utilization on both cards and about 285 MiB allocated on PPU0, while the task uses roughly one CPU core. The single full-volume preprocessing limit remains active; PPU1 is reserved for the immediate G4-B cache/train handoff. Latest cgroup use is 61.3 GB of 180.4 GB (34.0%). The recorded peak remains 108.60 GiB (64.6%). Memory events are {'failcnt': 0, 'oom_kill': 0, 'under_oom': 0}. Disk use is 66.7% with 1.24 TB free. The existing global guard thresholds are unchanged.

### Recovery and handoff progress

The default final-selection entry point now loads the G4-A generator, refiner, and matched classifier from `final_selection/`. A real one-case NCCT run completed on CPU in 145.2 seconds with matching shape and affine. The resulting CTA and fixed submission CSV schema passed ZIP integrity, geometry, and HU-byte checks. The exact organizer schema is still `OFFICIAL_SCHEMA_UNVERIFIED`. On this PPU system the measured CPU smoke time is not representative of production PPU latency.

A sanitized 24-file code, configuration and aggregate-results snapshot is pushed to branch `experiment07-recovery` at commit `d10bc9021fbb92395e5168dc16da67d16010ab5d`. The branch head was amended with a lease check after I found a source-image fingerprint in the first package record. That fingerprint is no longer in the branch’s reachable history. The current snapshot contains no case IDs, image fingerprints, images, caches, or weights. Four core checkpoints have verified private Drive backups by remote byte size and SHA256.

The official Test80 is not uploaded and has not been processed. G2 3D-mADUNet remains NO_GO after four Train158 epochs and a numerically collapsed Val40 result. G3 nnU-Net Translation stays deferred while G4-B and final freeze work remain.

Earlier timestamped sections below are retained as history. This continuation update supersedes their interim task counts, ROI status, final-selection status, and queue assignments.

---

## STATUS — acceleration update (2026-12-02T21:54:47Z)

**IN_PROGRESS, estimated 82% of the prioritized deliverables.** The original safe-recovery experiment is continuing. G1 fixed-reference ROI evaluation and G4-A fixed-reference ROI evaluation are complete on the same 200 Test cases and the same 200 QC-passed CTA-derived TotalSegmentator masks. The masks are local aorta proxies for comparison only. They are not official true/false lumen labels and are not passed to model inference. The organizer's HU protocol and evaluator remain unpublished.

### Current results

| Candidate | Test200 aorta ROI MAE (HU) | PSNR (dB) | SSIM | AUROC | ACC | SEN | SPE | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 CTA-GAN + G1 matched classifier | 124.803 | 28.761 | 0.7015 | 0.8391 | 0.740 | 0.710 | 0.770 | 0.7320 |
| G4-A CTA-GAN + 3D residual refiner + matched classifier | 119.414 | 29.382 | 0.7223 | 0.8494 | 0.750 | 0.570 | 0.930 | 0.6951 |
| Fixed equal average of the G1 and G4 matched classifier probabilities, G4 sCTA output | N/A | N/A | N/A | 0.8517 | 0.780 | 0.690 | 0.870 | 0.7582 |

On the paired 200-case ROI comparison, G4-A minus G1 is -5.389 HU MAE, 0.621 dB PSNR and 0.0208 SSIM. Each paired bootstrap 95% interval excludes zero. G4-A is the current generation choice, pending G4-B validation. The fixed probability average gives the best observed fixed-0.5 F1 in this finite candidate comparison; its AUROC advantage over G4 alone is small and its paired interval crosses zero.

### Bottleneck, acceleration and resources

The 200-case reference masks and G1/G4 ROI evaluation are complete, so repeated mask construction and repeated whole-volume ROI SSIM have been removed from the remaining queue. The active high-value work is G4-B: derive aorta priors from Train158 NCCT, validate and cache them on disk, then warm-start five ROI-weighted residual-refinement epochs from the saved G4-A best checkpoint. The prior task is 12/158 cases at this snapshot. Its matching training queue is already registered on PPU1. PPU0 runs the single TotalSegmentator preprocessing task and the CPU evaluator has completed. No second whole-volume preprocessing task was started.

The effective cgroup limit is 180.39 GB (168.00 GiB). Observed global memory peak is 116.60 GB (108.60 GiB, 64.64% of the limit); the latest usage is 57.91 GB (32.1%). Anonymous and page-cache peaks are 20.24 GiB and 103.52 GiB. Latest cgroup OOM-kill count is 0; current fail count is 0. The resource guard remains active with its original 55/65/70/75/80% thresholds.

### Training decisions and recovery

G2 official 3D-mADUNet is **NO_GO** after three complete epochs and a partial fourth epoch at global step 632. Val40 aorta ROI MAE stayed at 1269.099 HU, PSNR 9.987 dB and SSIM -0.2483 across three validation nodes. Probe outputs were saturated below the normalized CTA range and discriminator logits became numerically extreme. The task stopped gracefully after a checkpoint. This was a numerical-collapse decision, not an OOM stop. Checkpoint, logs and decision record are retained. G3 nnU-Net Translation is deferred as lower priority while the competitive matched system and G4-B are completed.

Four core G1/G4 generator, refiner and matched-classifier checkpoints have private Drive backups with remote byte-size and SHA256 verification; the G4 classifier also passed a strict load and finite forward test. The container has not undergone a restart restore drill. New Test80 remains unavailable and unprocessed.

Earlier timestamped report entries remain below as execution history and may describe intermediate states. This section supersedes their stale queue counts.

---

## Acceleration update (2026-12-02T18:56:55Z)

**IN_PROGRESS.** G4 training is complete with best epoch 4 at update 632. On fixed Val40 aorta proxy masks it records ROI MAE 134.996 HU, PSNR 28.582 dB and SSIM 0.6793, improving on the G1 baseline. The matched G4 FlexiCT DeltaFusion MIL head is trained on Train158, selected at epoch 13 after 25 epochs in 21.2 seconds. Its Val40 AUROC is 0.9850, ACC 0.925, SEN 0.950, SPE 0.900 and F1 0.927. OldTest200 performance remains pending.

PPU0 is generating the matched G4 system on oldTest200 from NCCT only. It has completed 11/200 cases at a 18.2 second early mean, which estimates 0.96 hours remaining at the observed rate. PPU1 continues building fixed CTA-derived reference aorta proxies. 48/200 masks pass QC, 0 have failed and 152 remain. These are local aorta proxies, not official true-lumen or false-lumen labels.

The G4 inference entrypoint passed a 761-slice Val case with matching input/output shape and affine. Its probability differed from the cached validation path by 0.000372. One FP16-to-FP32 conversion omission was corrected before the oldTest200 run. The large probe output was 618 MB for this unusually deep volume. The current candidate alone is retained for oldTest200, with about 1.19 TiB free on disk.

The previous serial reference-mask queue averaged 80.9 seconds end to end per completed case, with 55.6 seconds inside TotalSegmentator. It was divided into disjoint case shards after preserving completed files. PPU0's shard is paused after a completed case while the more valuable G4 system inference runs. It will resume afterward. An initial two-thread resampling change caused `BrokenProcessPool` on two cases. The change was reverted to the already working single-thread setting and both cases passed QC on retry. No OOM event occurred.

At 2026-12-02T18:56:55Z, cgroup v1 use was 62.00 GB of 180.39 GB (34.37%). The monitored high-water mark was 180.39 GB (168.00 GiB, 100.00%). `memory.failcnt`, `oom` and `oom_kill` were zero. Disk use was 64.95% with 1.19 TiB free. At the latest direct PPU sample, PPU0 used 10.0 GiB at 58% while PPU1 ran the low-utilization segmentation pipeline.

G2 remains **NO_GO** after its first meaningful 158-step epoch. G3 nnU-Net Translation has not started and is deferred until the G4 oldTest200 system evaluation is complete. NewTest80 is still unavailable and untouched. The official HU and ROI evaluation code have not been released, so local proxy metrics are not called official-equivalent.

Earlier timestamped snapshots below are retained as an audit trail. This section supersedes their interim G4 and Test200 status statements.

---

**IN_PROGRESS** as of 2026-12-02T16:53:44Z. Existing G1/R0-R4 results and complete G2 caches are retained. G4 coarse CTA-GAN cache is 150/158 train and 0/40 Val. G0 fixed Val40 reference masks have 30/40 QC-pass cases. Current cgroup memory is 55.5% with zero OOM events. The PPU resampler passed real-volume equivalence.

## STATUS

**IN_PROGRESS** as of 2026-12-02T16:16:02Z. G1 CTA-GAN and R0–R4 classifier results remain complete. G2 train158 and Val40 caches remain complete and audited. PPU0 has 41/158 G4 CTA-GAN coarse-cache train cases saved, with a 92.3-second mean and about 4.0 hours estimated for the remaining train/Val cache at the current rate. PPU1 has 6/40 fixed Val40 CTA-derived reference masks through QC after repairing Task298 lookup initialization. G2 formal training waits for the complete fixed Val40 ROI cache. No new OOM event is present.

## Purpose

Rebuild a recoverable NCCT-to-synthetic-CTA and dissection-classification system after two container losses, then compare safe 3D generation and long-range diagnosis candidates under the permitted train158/val40/old-Test200 protocol.

## Current conclusion

The guard has run for more than five hours without cgroup OOM events or crossing the 55% normal-memory target. Current CTA-GAN generation does not reach the historical E05/E06 generation metrics. The full-scan domain-robust classifier improves val40 AUROC over central-window baselines, while its old Test200 AUROC remains 0.8391, below the historical 0.89645. The current evidence does not support freezing this model as the winning competition system.

## Disaster recovery

- Restored E03–E06 code, reports, selected case manifests, and small results from project GitHub main commit `88a90c00497d83898e4d301ead0cb2c19711e1ea` into isolated recovery storage.
- Discovered newer branch `experiment07-recovery` at `4421459e69ed56fef1fe40e20d93451aea0579b8`. Its existing report contains prior E07 3D-mADUNet, residual-refinement, classifier, and nnU-Net work. These remote-reported results are tracked separately from the models trained and evaluated in this current container.
- E05/E06 large historical checkpoints were absent from the restored GitHub tree. The current CTA-GAN checkpoint was retrained from the pinned official CTA-GAN initialization. It is not labeled as an E05/E06 checkpoint.
- The existing Drive backup folder is private and has been confirmed as not shared. The authenticated Drive connector can list and upload files, but this runtime does not expose a local materialized path for downloaded binary file references. Existing remote weights therefore could not be restored into the local model loader during this run.
- Existing local historical prediction CSVs were retained in recovery storage. They were not used as predictions from the new current-container model.
- The two previously excluded duplicate train pairs were rechecked. The pair hash audit is under `runs/G0_recovery/duplicate_pair_hashes.json`.

## G0 resource protection

The cgroup is v1. The effective memory limit is `180388626432` bytes, equal to 168 GiB or about 180.4 GB. This agrees with the platform 168 GiB allocation. The host values displayed by `free -h` and `nproc` were 1.5 TiB and 256, so the cgroup and CPU quota were used for the container budget. The enforced CPU quota is 24 cores. PPU inventory reports two PPU-ZW810E cards, each with 98,304 MiB (96 GiB) device memory. `/dev/shm` is a tmpfs backed by the same container memory budget.

The one-second resource monitor has 29,267 samples from `2026-12-02T04:10:33Z` through `2026-12-02T12:39:20Z` in the latest log check. Observed peak cgroup memory was 95,595,327,488 bytes, or 89.0 GiB / 95.6 GB / 52.99% of the effective limit. Current use was 51.64 GB / 48.08 GiB / 28.63%. Peak anonymous memory was 12.43 GiB. Peak file cache was 85.97 GiB. Peak shared memory use was 17.1 MiB. PPU monitor peaks were 3.48 GiB on PPU0 and 1.29 GiB on PPU1. Both devices reached 100% sampled utilization during their short training probes, with 26 samples showing both active simultaneously. The PPU step probe for the 3D-mADUNet patch used 3.23 GiB allocated memory and completed forward/backward in 13.60 seconds.

`memory.failcnt`, `oom`, and `oom_kill` all stayed at zero in the monitored interval. There was one early sustained-growth stop of a lower-priority PPU0 probe after a 2.95 GiB rise over 20.4 seconds. It did not produce an OOM. The predictive stop rule was adjusted to require reaching at least the 65% warning region or a projected arrival at the 75% stop line within 120 seconds. The guard self-test confirmed process-group termination, child release, and checkpoint resume without deliberately exhausting memory.

Peak overlay use was 62.8%, with at least 1,383,498,760,192 bytes free in the sampled interval. The configured storage stop lines are 70%, 75%, and 80%, with a 50 GiB minimum free-space reserve. Inodes remained available. `/data` is an object-storage FUSE mount. Its persistent-write behavior was not established and it is not counted as the verified backup location.

The safe runner records task IDs, command, PPU, CPU-memory budget, process group, checkpoint path, and task state. Each PPU permits one formal task. The aggregate task CPU budget is capped at 64 GiB. A three-task mix is permitted for two PPU tasks plus one preprocessor. Full-volume preprocessors are globally limited to one. A second val cache task briefly started before the scheduler correction, then exited with `RESOURCE_GUARD_STOPPED` after writing five valid cases. No train cache or original image was changed or deleted. DataLoader workers default to zero, pinned memory and persistent workers are disabled, BLAS/OpenMP/ITK threads are set to two, and prefetch is one only when a worker is enabled.

### Resource measurements

| Measurement | Observed value | Interpretation |
|---|---:|---|
| Effective cgroup limit | 180,388,626,432 B | 168 GiB = 180.4 GB |
| Peak cgroup use | 95,595,327,488 B | 89.0 GiB = 95.6 GB, 52.99% |
| Peak anonymous memory | 12.43 GiB | Sampled cgroup statistic |
| Peak file cache | 85.97 GiB | Included in cgroup use |
| Peak shared memory | 17.1 MiB | Shared memory counts within cgroup limit |
| PPU0 peak allocated | 3.48 GiB | One task per card |
| PPU1 peak allocated | 1.29 GiB | Short PPU probe and inference |
| Peak disk use | 62.80% | Minimum sampled free space about 1.26 TiB |
| Peak inode use | — | No inode protection line approached |
| OOM / OOM-kill events | 0 / 0 | cgroup counters remained zero |
| Guard process stops | 1 | Early conservative growth stop, no OOM |
| Verified container restarts | Unknown | Host-side restart logs are unavailable |

## Data protocol

Train is 158 paired train cases after the two historical duplicate pairs are excluded. Val has 40 paired cases. Old Test has 200 paired cases and may be used for model adjustment, cross-device quality analysis, and classification evaluation under the competition organizer's confirmation. It remains a development evaluation set. New Test80 has not been uploaded and was not processed. No new-Test predictions or submission records were created.

All generation metrics use canonical RAS orientation, HU clipping `[-1000,3000]`, fixed PSNR range 4000, a 7×7×7 local 3D SSIM window, and case-equal means. Full-volume MAE and PSNR are accumulated in chunks. SSIM uses halos across chunk boundaries. A small-volume comparison of the chunked metric path is recorded in `runs/G0_recovery/metric_equivalence.json`.

## Official evaluation protocol update (2026-12-02)

The organizer clarified that the primary generation scores are MAE, PSNR and SSIM inside its aortic region, including true and false lumen. Whole-image metrics are supplementary. The organizer's HU clipping, fixed normalization, PSNR range, ROI mask and evaluation code are not yet published. None of the local metrics below are represented as official-equivalent scores.

The current `selected_cases.csv` contains historical aorta span and registration-quality fields, including `mask_dice`, but it does not provide a usable voxel-level ROI mask in this recovery workspace. Those fields are not true/false lumen labels and are not model inputs. TotalSegmentator 2.11.0 and nnU-Net dependencies are installed under the experiment's isolated `envs/totalsegmentator_pkgs` path. The large-case Val40 reference proxy passed geometry, z-span, continuity, connected-component and volume checks. 6/40 Val40 masks have now passed QC with the same TotalSegmentator 2.11.0 protocol. An earlier queue failed to resolve Task298 because nnU-Net cached its result path before TotalSegmentator initialized it. The queue was stopped, the setup order was corrected, Dataset298 lookup was verified, and the per-case job resumed. Failed records are being retried only when they lack a valid mask. These CTA-derived masks are evaluation references only. Any inference prior is separately generated from NCCT.

The fixed local development protocol is in `configs/official_evaluation_protocol.json`. It uses RAS, a case-specific NCCT-derived 2 mm isotropic grid, HU clipping `[-1000,3000]`, normalization `(HU + 1000)/4000`, PSNR dynamic range 4000, equal case weights, and 7×7×7 SSIM. ROI MAE/PSNR use reference-mask voxels. ROI SSIM averages valid 3-D SSIM windows whose centers fall inside the reference mask, with full image context retained in each window and halo-aware chunking. ROI exterior voxels are excluded from aggregation rather than set to zero. All candidate models must use the same mask per case. Only the baseline and eventual best full system need supplementary whole-image evaluation. Existing G1 full-image measurements remain reusable as supplementary local results.

G2's next formal training configuration now requires the fixed Val40 ROI cache. It runs complete NCCT-volume inference before reading the evaluation mask, monitors ROI MAE/PSNR/SSIM after each epoch, and selects the best checkpoint by val40 ROI MAE. The model never receives the CTA-derived mask. Old-Test200 ROI evaluation will follow only for candidates that pass the Val40 quality and resource gates. New Test80 remains absent and untouched.

The user-set internal freeze is end of day 2026-12-07. The official final deadline supplied by the user is 2026-12-09 12:00, with timezone unspecified. December 8 is reserved for new-Test80 inference after upload, packaging the NIfTI ZIP and class/probability CSV or Excel, reproducing the run, and preparing defense slides. The current official schema is still marked `OFFICIAL_SCHEMA_UNVERIFIED`.

The generation output range and NIfTI save range are separate from the NCCT classifier input clip. Classifier `delta` is computed from raw HU in the common aligned physical grid as `clip((sCTA_HU - NCCT_HU)/2000, -2, 2)` after geometric augmentation. It is the same in train, validation, test, and inference. FlexiCT windows cover the full scan after physical resampling to 2 mm along Z, with 192 mm windows and 96 mm overlap. The encoder is frozen and window vectors are cached to disk, so the classifier training is not end-to-end through FlexiCT.

The supplied `selected_cases.csv` order and target metadata are read by the post-inference evaluator. Test predictions are frozen in `test_predictions_blind.csv` before its evaluator reads labels or subgroup fields. Test/plain alone creates test features. Test/enhance is accessed only by the separate generation-metric evaluation for the already completed G1 generator.

## G0–G6 results

`N/A` means the group has no completed matching measurement. A completed status is not inferred from a partial pilot.

| Group | Method and paper base | Training data | Evaluation data | MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 | Runtime | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G0 | cgroup v1 resource guard, PPU inventory, duplicate and metric checks | — | container resource run | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 5 h 20 m sampled | COMPLETE_WITH_LIMITATIONS |
| G1-G | CTA-GAN official generator/discriminator, 12 epoch continuation from official initialization | train158, 30,336 updates | val40 | 68.3834 | 27.6237 | 0.816315 | N/A | N/A | N/A | N/A | N/A | 1,906.9 s training; 1,883.4 s evaluation | COMPLETE |
| G1-G | Same generator and evaluation protocol | train158 | old Test200 | 69.8641 | 27.2927 | 0.818797 | N/A | N/A | N/A | N/A | N/A | 4,203.2 s evaluation | COMPLETE |
| G5-R0 | NCCT-only central FlexiCT-3D feature classifier | train158, best epoch27 within 39 epochs | val40 | N/A | N/A | N/A | 0.9475 | 0.8500 | 0.9500 | 0.7500 | 0.8636 | 31.5 s head training | COMPLETE_WITH_LIMITATIONS |
| G5-R0 | NCCT-only central feature classifier | train158 | old Test200 | N/A | N/A | N/A | 0.8094 | 0.7400 | 0.6000 | 0.8800 | 0.6977 | 200-case inference and evaluation, recorded in safe-runner log | COMPLETE_WITH_LIMITATIONS |
| G5-R1 | CTA-GAN sCTA-only full-scan FlexiCT MIL | train158, best epoch3 within 15 epochs | val40 | N/A | N/A | N/A | 0.9750 | 0.8500 | 0.7000 | 1.0000 | 0.8235 | 15.4 s head training | COMPLETE_WITH_LIMITATIONS |
| G5-R1 | sCTA-only full-scan MIL | train158 | old Test200 | N/A | N/A | N/A | 0.8395 | 0.7450 | 0.5600 | 0.9300 | 0.6871 | shared 200-case blind feature generation, one classifier pass | COMPLETE_WITH_LIMITATIONS |
| G5-R2 | NCCT+sCTA DeltaFusion central-window baseline | train158, best epoch9 within 21 epochs | val40 | N/A | N/A | N/A | 0.9475 | 0.8250 | 0.8000 | 0.8500 | 0.8205 | 22.8 s head training | COMPLETE_WITH_LIMITATIONS |
| G5-R2 | Same central-window classifier | train158 | old Test200 | N/A | N/A | N/A | 0.8409 | 0.7550 | 0.6100 | 0.9000 | 0.7135 | shared 200-case blind feature generation, one classifier pass | COMPLETE_WITH_LIMITATIONS |
| G5-R3 | NCCT+sCTA full-scan attention MIL | train158, best epoch5 within 17 epochs | val40 | N/A | N/A | N/A | 0.9625 | 0.8750 | 0.9000 | 0.8500 | 0.8780 | 17.1 s head training | COMPLETE_WITH_LIMITATIONS |
| G5-R3 | Same full-scan MIL classifier | train158 | old Test200 | N/A | N/A | N/A | 0.8357 | 0.7400 | 0.6000 | 0.8800 | 0.6977 | shared 200-case blind feature generation, one classifier pass | COMPLETE_WITH_LIMITATIONS |
| G5-R4 | Full-scan DeltaFusion MIL with domain-variant feature sampling | train158, best epoch7 within 19 epochs, frozen encoder | val40 | N/A | N/A | N/A | 0.9775 | 0.8750 | 0.9000 | 0.8500 | 0.8780 | 17.0 s head training | COMPLETE_WITH_LIMITATIONS |
| G5-R4 | Same frozen R4 checkpoint | train158 | old Test200 | N/A | N/A | N/A | 0.8391 | 0.7400 | 0.7100 | 0.7700 | 0.7320 | shared 200-case blind feature generation, one classifier pass | COMPLETE_WITH_LIMITATIONS |
| G2 | Official 3D-mADUNet paired 3D GAN, 2 mm antialiased disk cache | train158 and val40 | largest-case real optimizer probe | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 13.60 s for one batch-1 64×96×96 forward/backward step; 3.23 GiB allocated | PILOT_COMPLETE; train158 and val40 caches audited |
| G2 | Same 3D-mADUNet; checkpoint monitor changed to fixed-reference ROI metrics | train158 | val40 and old Test200 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Waiting for fixed Val40 reference ROI cache; formal training not started | PENDING |
| G3 | nnU-Net Translation 3d_fullres residual U-Net | — | — | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No current-container training | PENDING |
| G4 | G1 CTA-GAN coarse sCTA cache for a 3D residual refiner | train158, val40 | cache generation | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 15/198 cases; mean 94.5 s/case | PARTIAL |
| G6 | Single-case end-to-end NCCT → CTA-GAN sCTA → frozen R4 probability, geometry checked | train158 and val40 candidate | one val NCCT | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 34.3 s, one 833-slice case | PILOT_COMPLETE |

Additional G5 old Test200 metrics at threshold 0.5 are recorded in `runs/G5_diagnosis/test200_evaluation/summary.json`, including AUROC, AUPRC, Brier, log-loss, ECE, confusion counts, and equipment/hospital/slice-spacing subgroups. R4 metrics are AUROC 0.8391, AUPRC 0.8585, Brier 0.2327, log-loss 1.5119, ECE 0.2347, TN/FP/FN/TP 77/23/29/71. A single Youden J threshold was selected on val40 and fixed for old Test200. For R2 the threshold is 0.00810, with val40 sensitivity/specificity 0.95/0.80 and old Test200 sensitivity/specificity 0.73/0.78. For R4 the threshold is 0.09523, with val40 sensitivity/specificity 1.00/0.85 and old Test200 sensitivity/specificity 0.74/0.75. This is explicitly threshold-adjusted old-Test200 tuning performance, not independent test performance. The score-ranking AUROC is unchanged by threshold adjustment.

R4 fixed-threshold subgroup results follow. AUROC is undefined where a subgroup contains a single class. Small hospital subgroups have wide uncertainty.

| Subgroup | n | AUROC | ACC | SEN | SPE |
|---|---:|---:|---:|---:|---:|
| GE MEDICAL SYSTEMS | 88 | 0.7505 | 0.6477 | 0.5926 | 0.7353 |
| Philips | 33 | 0.9120 | 0.9091 | 0.9583 | 0.7778 |
| SIEMENS | 45 | 0.8279 | 0.6667 | 0.6842 | 0.6538 |
| TOSHIBA | 32 | 1.0000 | 0.9063 | 1.0000 | 0.8966 |
| 福建协和 | 55 | 0.6818 | 0.6545 | 0.6818 | 0.5455 |
| 清远 | 33 | 0.8957 | 0.7273 | 0.7000 | 0.7391 |
| 广东人民 | 36 | 0.9564 | 0.9167 | 0.9600 | 0.8182 |
| 惠州 | 7 | 0.3333 | 0.2857 | 0.0000 | 0.5000 |
| 福建省立 | 9 | 0.5500 | 0.4444 | 0.2500 | 0.6000 |
| 附二院 | 20 | 0.8267 | 0.7500 | 0.6000 | 0.8000 |
| 附四院 | 20 | 1.0000 | 0.8500 | 1.0000 | 0.8421 |
| 钦州 | 15 | 0.8393 | 0.8000 | 0.6250 | 1.0000 |
| z spacing < 0.8 mm | 36 | 0.9757 | 0.9444 | 0.9167 | 1.0000 |
| z spacing 0.8–<1.5 mm | 110 | 0.7595 | 0.6545 | 0.6250 | 0.6957 |
| z spacing ≥2.5 mm | 53 | 0.9268 | 0.7736 | 0.7500 | 0.7805 |

NMS and UIH each have one case. The spacing 1.5–<2.5 mm subgroup has one case. AUROC and class-specific sensitivity/specificity are undefined for those one-class groups.

## Relative change against E05 and E06

Current G1 val40 generation compared with E05 `67.5910 / 27.6266 / 0.820050` has MAE 0.7924 HU worse, PSNR 0.0029 dB higher, and SSIM 0.003735 lower. Compared with E06 `67.2611 / 27.6615 / 0.821483`, MAE is 1.1223 HU worse, PSNR is 0.0378 dB lower, and SSIM is 0.005168 lower.

Current G1 old Test200 generation compared with E05 `68.6401 / 27.3903 / 0.823811` has MAE 1.2240 HU worse, PSNR 0.0976 dB lower, and SSIM 0.005014 lower. G5 R4 old Test200 AUROC 0.8391 is 0.0574 below E05's 0.89645. R4 sensitivity 0.7100 is 0.0800 below E05's 0.7900, and specificity 0.7700 is 0.0700 below E05's 0.8400. G5 R2 has the highest current old-Test200 AUROC among the five finite candidates at 0.8409, with sensitivity 0.6100 and specificity 0.9000.

## Paper implementations and current innovations

- CTA-GAN uses the official architecture at pinned source commit `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`, initialized from the downloaded project generator and discriminator weights. The current continuation is a newly trained model.
- FlexiCT uses the official pretrained FlexiCT-3D encoder. The encoder is frozen and reused to encode overlapping whole-scan windows. R3 attention MIL aggregates window vectors at patient level. R4 adds synchronized blur, HU gain/offset, and noise variants to the training feature set, and recomputes delta after those changes. This is a feature-head training pipeline and is not end-to-end through the encoder.
- G2 uses official 3D-mADUNet source at `7990f4039a6c6a16260d1b8ed6168d89cc8dfd5a`, with a genuine 3D generator/discriminator, multiresolution/deep supervision and adversarial plus multiscale L1 losses. The paper's VGG perceptual branch was omitted because the downloaded weight checksum failed validation. Formal 10-epoch training awaits the full paired cache.
- G3 source is pinned in `SOURCES.md`, but the current isolated 3d_fullres training setup has not been launched in this container.
- G4 residual refinement is not yet implemented in this current run. A remote branch report describes a previous G1 plus residual-refiner candidate based on 2S-CEDiff ideas. It has not been loaded here for independent evaluation. There is no verified aorta segmentation mask in this current run, so no mask-weighted model is reported.
- The G5 long-range windows address the historical 336 mm center-crop coverage limitation. The val40 improvement from R2 to R3/R4 does not carry through to old Test200 AUROC. The old-Test200 results show that this innovation has not improved cross-site classification performance yet.

## Selected candidates and usable fallback

Current standalone generator candidate: the newly retrained CTA-GAN checkpoint at `runs/G1_baseline/ctagan_official_continuation/best.pt`, SHA256 `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521`. It is a running fallback with complete val40 and old-Test200 generation metrics. It underperforms the historical E05/E06 generation models.

Current val40 classifier leader: R4 at `runs/G5_diagnosis/classifiers/fusion_mil_robust/best.pt`, SHA256 `c7377ea4103caf2c7ddfc1b71d6fd374a72c5ae9890162fc9e2d99a6c01e89b1`. Its old Test200 results are materially lower than the historical E05 system. The R2 central-window classifier has slightly higher old-Test200 AUROC, while R4 has higher sensitivity among the current candidates. Neither establishes a winning final classifier.

The runnable fallback is CTA-GAN plus its matching full-scan FlexiCT DeltaFusion R4 head. The inference entrypoint has completed a geometry-checked single-case run. Full val40 inference through the final entrypoint and official schema validation remain pending. `OFFICIAL_SCHEMA_UNVERIFIED` is carried in its output.

## Final inference command

Single NCCT:

```bash
python experiments/experiment07_safe_recovery_innovation/final_selection/infer_ncct_only.py \
  --ncct /path/to/scan.nii.gz \
  --output-dir /path/to/output \
  --device cuda:0
```

Directory or PPU shard:

```bash
python experiments/experiment07_safe_recovery_innovation/final_selection/infer_ncct_only.py \
  --input-dir /path/to/new_test/plain \
  --output-dir /path/to/output \
  --device cuda:0 \
  --shard-index 0 --shard-count 2
```

The pipeline reads NCCT only, writes the complete sCTA, probability, 0/1 prediction, status, elapsed time, and model hashes. It restores the input NIfTI's shape, affine, qform and sform. The official submission schema remains unverified.

## Model and code backup

The current CTA-GAN best checkpoint and R4 classifier best checkpoint are in the private, unshared Google Drive folder. Both remote files were streamed back to temporary local files and their byte counts and SHA256 values exactly matched the local checkpoints. The downloaded files were deleted after verification. The model weights were not loaded from those downloaded copies, and recovery after a container restart was not exercised. The `/data` mount identifies as OSSFS but writes fail with `EIO`, so it is not used as a backup destination. IDs, sizes, and hashes are in `recovery/current_drive_backup_manifest.json`.

| Model | Local SHA256 | Local / Drive bytes | Drive file ID | Remote size |
|---|---|---:|---|---|
| CTA-GAN generator best | `74036f39dcdd9cee6f173e6776cbb3dd2d8be1126897f13499ea5db722628521` | 45,489,475 / 45,489,475 | Private Drive, not shared | Match |
| R4 classifier best | `c7377ea4103caf2c7ddfc1b71d6fd374a72c5ae9890162fc9e2d99a6c01e89b1` | 6,771,352 / 6,771,352 | Private Drive, not shared | Match |

No raw NIfTI, test labels, per-case prediction exports, or generated volume cache is included in the proposed GitHub backup. Current experiment code, configuration, report, state, source pins, and anonymized aggregate measurements are eligible for incremental GitHub backup.

## Remaining work

- Complete and audit train158 and val40 disk caches for G2. Build and QC the fixed Val40 CTA-derived reference ROI, then run genuine 3D training with full-volume ROI checkpoint monitoring.
- Review whether G2 provides a measurable val40 gain before deciding whether to build its matched full-scan classifier cache.
- Decide whether the current schedule and resources support G3 nnU-Net Translation training and G4 residual refinement after G2. Record each as COMPLETE, PARTIAL, RESOURCE_GUARD_STOPPED, NO_GO, or FAILED from observed execution.
- Run full val40 end-to-end evaluation through the final inference entrypoint for the selected generator/classifier pair and preserve only the selected candidate outputs.
- Evaluate selected candidates on old-Test200 reference ROIs and retain full-image scores only for G1 and the final system. Freeze the complete system by end of day December 7, validate the inference entrypoint and submission packaging, and perform incremental backups as training stages finish.
- Update `run_state.json`, append the official protocol and submission requirements to project `总结`, and create a whitelisted incremental GitHub backup.
- New Test80 is not uploaded, so it remains unprocessed.


## Continuation update (2026-12-02T14:25:00Z)

The official ROI protocol and schedule remain active. G2 train158 disk cache is complete and Val40 disk cache is at 30/40, running as the only full-volume preprocessing job. Current cgroup memory is 31.16% of the 168 GiB effective limit; the combined observed peak remains 180.39 GB (168.00 GiB, 100.00%). Latest `memory.events` reports `oom_kill=0`, current disk use is 64.65% with 1224.5 GiB free. The independent OSSFS write probe failed with EIO. The two existing private Drive checkpoints now have verified remote byte-for-byte SHA256 readback. TotalSegmentator inference has not started while G2's single full-volume cache job is active.


## Acceleration continuation update (2026-12-02T15:23:16Z)

G2's 158 train and 40 validation disk caches passed the sequential audit. All 198 cache arrays contain finite values, share the same RAS orientation, 2 mm spacing, HU window and normalized layout. Their six recorded train-side preprocessing source hashes differ because the builder file changed during the earlier staged cache creation. The semantic preprocessing fields are identical across all 158 records, and all 40 validation records share one source hash. This variation is retained in the audit record rather than hidden.

The measured bottleneck changed after cache completion. The former CPU resampling queue is finished. The active G4 preparation now generates G1 CTA-GAN outputs one patient at a time and writes them on the shared 2 mm grid. Eight of 198 train and validation cases have durable per-case outputs. Their mean wall time is 92.8 seconds, projecting about 4.8 hours for the remaining cache at the observed rate. The process uses one PPU and peaks near 6 GiB RSS. Sampled PPU utilization remains low during batch-1 2D inference, so the fixed inference batch is retained to preserve the already verified inference protocol. No alternative batch output is mixed into this cache.

PPU1 is assigned to the TotalSegmentator reference-mask queue. The 3 mm Task 297 checkpoint is present and its download completed. The 6 mm Task 298 crop checkpoint download is in progress. Once both weights are present, the pilot will generate and quality-check one large Val case, then the same process will continue over Val40. The script disables usage telemetry in its private TotalSegmentator configuration.

The current global memory sample is 34.5% of the 168 GiB cgroup allocation. `failcnt`, `oom` and `oom_kill` remain zero. The cgroup's lifetime `max_usage_in_bytes` reads 180388630528 bytes, 4096 bytes above the configured limit, which conflicts with the separate monitor's 95.60 GB sampled high-water mark. This value is recorded as ambiguous; there is no OOM counter or host-side restart log confirming an OOM. Disk use is 64.71% with 1.19 TiB free.

The acceleration changes are reuse of the completed G2 cache and audits, skipping repeated full-image metrics, using a single resumable G1 coarse-cache stream, and deferring G3, OOF, multiseed and broad search. ROI-only G2 evaluation is implemented. Formal G2 training awaits the fixed Val40 reference masks. At the G2 step-probe rate, ten 158-patient training epochs require about 6.0 hours of optimizer time before ROI validation passes. End-to-end ETA remains provisional until TotalSegmentator and G2 Val inference have real timings.

The current rough deliverable estimate is 43%. It counts the G1 and G5 systems complete, with G2 cache ready and the ROI/mADUNet, G4 refiner, matched candidate evaluation and final freeze still pending. This estimate is not a performance score. New Test80 remains unuploaded and unprocessed.


## ROI pilot recovery and dual-PPU schedule (2026-12-02T15:29:50Z)

The large Val case's TotalSegmentator mask was generated once. Its first QC attempt failed after inference because the wrapper received a relative output root and tried to relativize it against the absolute experiment path. I fixed path normalization and changed the wrapper to reuse an existing mask when QC is retried. The same generated mask then passed QC without rerunning segmentation. It covers 369.3 mm against a 371.1 mm case metadata span, forms one 26-connected component, and has no missing slices inside its z extent. This is a coarse aorta proxy only, not a true-lumen or false-lumen annotation.

TotalSegmentator Task 297 (3 mm) and Task 298 (6 mm crop) weights are now downloaded locally and remain under the isolated experiment weights path. The remaining Val40 reference mask queue is active on PPU1. PPU0 continues the per-case G1 sCTA 2 mm coarse cache. 15 train cases have been saved, with a 94.5-second mean measured case runtime. The current sampled global memory is 39.8% of the cgroup limit, with zero cgroup failcnt or OOM events.

The earlier pilot's wrapper status is retained as a recovered execution error. The model output was not discarded or regenerated. Final ROI status depends on the complete Val40 mask quality summary.


### 实验07续接：调度提速、ROI掩膜路径修复与吞吐量核验（2026-12-02T16:16:02Z）

PPU0继续G4 CTA-GAN粗sCTA缓存，当前train已保存41/158例，Val40尚未开始，已完成train病例平均耗时92.3秒。按当前速度，剩余train和Val缓存估算约4.0小时。任务按病例原子保存并通过输入、缓存和输出SHA256校验续跑，没有重新生成已完成的病例。

PPU1的固定Val40参考ROI队列目前6/40例通过质检，当前队列已推进到第6/40例。先前27例失败是nnUNet路径在TotalSegmentator配置前被导入缓存造成的，并非模型权重缺失。现已在导入nnUNet前调用setup_nnunet，确认Task298能被nnU-Net解析，并将文件列表Pool改为串行，重采样和保存线程保持1。前次失败记录会按病例恢复覆盖，已通过的mask不会重跑。

一次8层PPU小样本批次一致性核验显示CTA-GAN batch=8对batch=1最大体素差39.17 HU，均值差0.236 HU，且该小样本batch=8用时更长。batch=2最大差44.48 HU，均值差0.250 HU。batch=2单次耗时样本过短，吞吐数字不用于决策。两个候选均未通过1 HU最大差和0.05 HU均值差门槛，因此G4缓存保留batch=1，历史已完成缓存不受影响。

最新监控时CPU容器内存为77.65 GB（72.32 GiB），占168 GiB有效cgroup上限的43.05%。单秒采样峰值为85.53 GB（79.66 GiB，47.42%）。匿名内存10.29 GB，文件页缓存67.20 GB，共享内存18.11 MB。磁盘使用率64.74%，剩余1.312 TB。failcnt和oom_kill均为0。cgroup v1 lifetime max_usage仍显示上限加4096字节，按歧义高水位保留，不作为确认OOM证据。当前PPU-SMI在数据预处理采样点两卡利用率均为0%，显存约224 MiB和285 MiB；该采样不能代表训练step利用率，下一次训练期间再记录。

当前进度估算更新为44%。已完成基座和分类结果未重跑，G3、五折OOF、多seed和大范围搜索继续延后。后续顺序为完成Val40固定ROI、投影ROI网格、启动G4精修及G2正式3D训练，并仅对Val筛选通过的候选运行旧Test200 ROI和匹配分类评价。新Test80未上传，本轮未处理。

## 加速执行记录（2026-12-02T16:53:44Z）

保留既有模型、缓存、指标和结果。G1与R0–R4没有重复训练，G2 train158/Val40预处理缓存已通过审计。G4从第47例的断点继续，原有47例CPU SciPy缓存全部保留。

对一个大体积NCCT在相同RAS、相同2mm输出网格上对照SciPy与PPU重采样，CPU为6.50秒，PPU为2.35秒，提速2.76倍；最大差异0.0106 HU，平均差异0.000086 HU。结果保存于`runs/G4_aorta_refinement/resample_equivalence/real_volume_result.json`。已完成的新PPU缓存病例中位生成时间为10.32秒，原CPU缓存病例中位为95.35秒。新缓存元数据记录`torch_ppu_equivalent_v1`，旧缓存保持`scipy_ndimage_cpu_v1`。

当前G4 train缓存150/158，Val缓存0/40。G0固定Val40参考mask有30/40例通过当前QC，其他病例仍在顺序处理。py-spy采样显示TotalSegmentator的`resample_img` NumPy填充是G0阶段可见的CPU工作。PPU0在G4运行期间曾达到66%利用率；PPU1在该CPU重采样片段采样为0%。当前容器内存比例55.5%，监控期间峰值59.9%，`oom_kill=0`、`failcnt=0`。当前磁盘使用率64.8%。

批量2和8的CTA-GAN推理已被数值差异检查拒绝，保持batch=1。Val40完整参考ROI完成后，下一项启动匹配训练；旧Test200只对Val筛选通过的候选评价。内部截止时间仍为12月7日结束前。新Test80尚未上传，本轮未处理。


## 2026-12-02 加速执行实测更新（2026-12-02T20:19:05Z）

进度估算为 **73%**，以优先交付完整回退系统、G4生成改进、匹配分类、固定ROI、恢复入口和最终冻结为权重。该数字不表示计划中的每个论文实验都完成。

G4系统已从200例NCCT完成200/200完整sCTA及概率推理，shape和affine逐例核验通过。固定阈值0.5分类结果为AUROC 0.8494、ACC 0.750、SEN 0.570、SPE 0.930、F1 0.6951。与G1生成器匹配R4旧Test200 AUROC配对bootstrap差值为+0.0103，95%区间跨0，尚不能认定分类性能确定性提升。G4固定参考主动脉代理ROI指标已逐例写盘，目前126/200。

当前PPU0 G1基线重新走最终入口已完成158/200。PPU1参考ROI QC通过126/200。资源监控覆盖54186个样本，容器有效上限180.39 GB（168 GiB），观测峰值108.60 GiB（64.64%）；最新使用31.65%。匿名内存峰值20.24 GiB，页缓存峰值103.52 GiB，共享内存峰值0.98 GiB。cgroup OOM kill计数为0。资源守护按页缓存增长趋势多次停止低优先级任务，未记录OOM。

性能采样在G1 NIfTI.gz输出时发现gzip压缩是明显CPU瓶颈。后续推理输出已改为先写临时未压缩NIfTI，再用2线程pigz快速压缩，保留原子替换和相同NIfTI内容。当前已启动的G1队列保持运行，未重启；读取完成的病例会回收干净页缓存。ROI评价也在病例完成后回收已读文件页缓存。

G2此前1个有效epoch后被过早标为NO_GO。为遵守正式3D训练要求，现已保留原始best/latest权重并将其改为恢复训练候选，待PPU0释放后从latest续训并按固定Val40主动脉ROI选择checkpoint。G3 Translation推迟到核心系统和G2结果明确后，不中断任何运行任务。
