# 实验17 FIRE 正式报告

**Frozen Inference Reliability Evaluation**

最终控制代码加入一次有限分类重试后，于 2026-12-06 21:15 CST 重新绑定依赖并冻结配置。随后在当前控制代码下双卡重跑完整 Val40，最终入口身份验证、真实三成员前向及独立 `--verify-only` 检查均通过。工程状态为 `COMPLETE_WITH_LIMITATIONS`。内部生产链路为 `INTERNAL_PIPELINE_READY`。官方比赛提交状态为 `SUBMISSION_NOT_READY`，原因是最新官方提交合同和比赛队列授权尚未确认。正式部署保持 V5 + System C，训练任务数为 0。

## 范围和隔离

本轮只使用明确授权的 Val40 开发队列。统一入口要求固定清单、精确原始路径、输入 SHA256、配置身份和依赖身份。路径检查在解析前拒绝未批准符号链接，并在解析后再次核验允许根目录。`old_Test200` 没有新增访问，`new_Test80` 没有访问，比赛队列没有访问。

调用方提供的 E16 提交 `a786634f573e491eb976a9a44249f667c99d7079` 已由 GitHub 返回并核对提交元数据，其提交说明为 “Add experiment 16 global-anchored complementary ensemble” ([提交记录](https://github.com/tangaii/ISCDM-2026/commit/a786634f573e491eb976a9a44249f667c99d7079))。服务器工作区没有 `.git` 元数据，故不能证明当前文件镜像与该提交树完全相同。本轮以实际服务器文件 SHA256 清单和权重 SHA256 为运行身份；`results/audit.json` 将该 Git SHA 明确记录为调用方提供的引用，`workspace_git_head` 为 null。

早期有一个孤立的预验收目录 `runs/G2_val40_reference_cta_failed` 走到了错误的参考 CTA 输入路径，控制层将其排除并标记为失败。最终 G2 在当前依赖身份下重新执行，正式结果只来自修复后的 E17 入口。该目录不参与任何通过结论。

## 表1：正式依赖身份

权重、E11 计算代码和 E17 控制层的完整清单见 `configs/dependencies.json`，共 42 个上游代码条目和 9 个 E17 代码条目。下表列出部署直接使用的成员、生成权重和关键入口。

| 名称 | 真实路径 | SHA256 | 核验 |
|---|---|---|---|
| E10 System C seed503 | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed503/best.pt` | `3912315a506d3e33fe285c3e851418cba3fc337c86fa5b189abebef2b6371353` | PASS, read-only |
| E10 System C seed1208 | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed1208/best.pt` | `492a5c07e7d02a9f96effe2bb21d017a25151ead00df025f6fa453cc0e8b8603` | PASS, read-only |
| E10 System C seed2026 | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/runs/G2_V5_DeltaFusion/seed2026/best.pt` | `a0f03ca61d466290fadb79602bf8e4c9ed04171e0ae06a8b4ce7bb7906b18597` | PASS, read-only |
| V2 generator | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_improved_v2/generator_best.pt` | `35e6a60597f5e318cfd6c5b3595a07ef96890b7161953c65be7573218ff273ce` | PASS, read-only |
| V4 generator | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_structure_v4/generator_blend.pt` | `a85aa1e0f5ca1dadf276b1e604eace9f036e339a724f6e3a0cf431d5fddd5233` | PASS, read-only |
| V5 refiner | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/vendor/ISICDM-2026-Challenge-4/runs/cta_aorta_v5/refiner_best.pt` | `fa624f411eb47c52983eb9eaf50b50132289e39331c18c82e9c0247dd7712263` | PASS, read-only |
| TotalSegmentator fast | `/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth` | `1e38e40356adc2706a662e365405a97f862d62a7da65f6bf81d025aee1b979ac` | PASS, read-only |
| TotalSegmentator crop | `/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/totalsegmentator/Dataset298_TotalSegmentator_total_6mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth` | `3489323a4b759506ab46b489eb78b72142f2143aea6e6d828604d754bd7a9270` | PASS, read-only |
| FlexiCT init | `/model/ISCDM-2026/experiments/experiment07_safe_recovery_innovation/recovery/official_weights/flexict/FlexiCT-3D.safetensors` | `973b7046328e65fb13899896903c60aba0abb5e0031238e533bfa61989ae7a47` | PASS, read-only |
| E11 final_inference.py | `/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/final_inference.py` | `2e9c3f1c18f2db1e592cd866057feb0fc2e85a0c1b063488ebcf42619fc4f3e5` | PASS |
| E11 generation_v5.py | `/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/generation_v5.py` | `0cd840abb759a75526050a59d805a3f69b37569a79abaf9aa2a43daef1092350` | PASS |
| E11 diagnosis.py | `/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/diagnosis.py` | `126877495d4c3e0cef5457b05fe2b24ea1cc47d16cbdef347699deef6857705f` | PASS |
| E11 runtime.py | `/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/runtime.py` | `6912a210f2c792699821e53187535f7a3ba6eb3a90e171a0eca84a1c1a587b40` | PASS |
| E11 ops.py | `/model/ISCDM-2026/experiments/experiment11_v5_refinement_domain_robust_diagnosis/code/ops.py` | `1d4b0beab6ce008169c94c692ad4693ea2ffc65ed866c29b74da1adeeed49cf8` | PASS |
| E10 delta_fusion.py | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/code/classifier/delta_fusion.py` | `3d5b4a57a630df52e6ec4f5083cd819475eca8e17446376393437094d7273504` | PASS |
| E10 views.py | `/model/ISCDM-2026/experiments/experiment10_v5_cross_generator_joint_optimization/code/classifier/views.py` | `88f74281b1843ea6d2d4e518088741e344267d423b3941fed5becfac1eaa1446` | PASS |
| E17 production_inference.py | `/model/ISCDM-2026/experiments/experiment17_frozen_inference_reliability/code/production_inference.py` | `b3ddd588adb29d9c5180829143e9418ce30777b66b8db38c3cc0494bb049127c` | PASS |
| E17 failure_injection.py | `/model/ISCDM-2026/experiments/experiment17_frozen_inference_reliability/code/failure_injection.py` | `9944fad72975555943847570fd61df49509cac84f3d2e6dbaaf7f2dcd42e5d61` | PASS |

E12 正式配置 SHA256 为 `a65667befddd38acd614f47b314a3a9e19ab84ab7e75928f57d8b75a209b78dc`。E16 冻结配置 SHA256 为 `a2534fdf84c058913e0502194cf60e30bbb7a7cc35fb8f89cd60255df05a7e60`，其决定仍为 `NO_GO_REPLACEMENT`，推荐 System C。当前 E17 依赖清单 SHA256 为 `9f12fda9989258199ea1016e66192c9ad20628fbed0ba4fcd92e48a759b5b789`。

## 实际生产入口

`code/production_inference.py` 直接导入 E11 `final_inference.py`，实际调用 `Generator`、`load_classifiers` 和 `classify`。从原始 NCCT 的完整模式执行 TotalSegmentator、V5、原始空间 NIfTI 写出、三成员分类和 FP64 概率融合。分类模式只接受身份核验过的 V5 制品。每个 GPU 工作进程初始化一次生成器和三个分类成员，随后连续处理分片病例。病例 receipt、分片状态和最终 CSV 通过原子写入及合并前复算保护。

V5 协议冻结为 `aorta-v5-residual-3d-2mm-v1`、BF16、compact batch 96、native reconstruction batch 24、channels-last 3D、gain 1.0。System C 概率固定为 `mean(fp64(sigmoid(member_logit)))`，阈值固定为 0.5。

最终配置复核使用 `configs/final_system.json` 真实加载三成员并执行 [redacted] 分类前向，概率为 `0.9985436319407164`，预测为 1。该次前向使用已授权且内容核验的 V5 制品，运行目录为 `runs/final_system_forward7`，记录在 `results/final_config_forward.json`。冻结配置身份复核、合并和只读 `--verify-only` 检查于 21:17 CST 通过。

## 表2：G1 新旧入口匹配复算

容差在比较前固定为 logit 和概率绝对误差 `1e-6`。E11 直接前向与 E17 receipt 中的真实成员前向逐项一致，历史概率没有作为输入。

| 病例 | NCCT 身份 | V5 身份 | NCCT/sCTA 预处理 | 裁剪范围 | 最大 logit 差 | 最终概率差 | E17 概率 | 类别 | 结论 |
|---|---|---|---|---|---:|---:|---:|---:|---|
| [redacted] | `4e9884089599…` | `cc1ed87a4df5…` | PASS | PASS | 0 | 0 | 0.00764381424392765 | 0 | PASS |
| [redacted] | `34c24e670d67…` | `87b112d7f439…` | PASS | PASS | 0 | 0 | 0.999027745162581 | 1 | PASS |

G1 结果文件为 `results/parity.json`，成员 logit、成员概率、集成概率和类别全部 PASS，最大差为 0。

## 表3：G2 完整 Val40 分类复算

E17 实际完成 40 例、120 次成员级前向和 40 次集成。输入是通过身份核验的原始空间 V5 NIfTI，最终概率重新由本轮成员 logit 计算。

| 指标 | 历史 System C | E17 真实复算 |
|---|---:|---:|
| n | 40 | 40 |
| AUROC | 1.000000 | 1.000000 |
| ACC | 0.975000 | 0.975000 |
| BA | 0.975000 | 0.975000 |
| SEN | 1.000000 | 1.000000 |
| SPE | 0.950000 | 0.950000 |
| F1 | 0.9756097561 | 0.9756097561 |
| Brier | 0.01760833230 | 0.01760833270 |
| LogLoss | 0.05704542591 | 0.05704542785 |
| ECE | 0.02496341101 | 0.02496341394 |
| TN / FP / FN / TP | 19 / 1 / 0 / 20 | 19 / 1 / 0 / 20 |

逐病例概率绝对差最大值为 `3.480370258657217e-08`，均值为 `7.70578691767075e-09`，P95 为 `2.834825881259384e-08`。超过预注册 `1e-4` 的病例数为 0，类别变化数为 0。证据为 `results/val40_recheck.json`。

## 表4：主动脉固定裁剪覆盖

覆盖来自通过身份核验的 40 例 2 mm 主动脉先验，分子和分母在同一物理网格上计算。

| 有效病例 | 均值 | 最小值 | P10 | P25 | 中位数 | P75 | P90 | 最大值 | 裁剪外最大比例 | 空先验 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 0.958778 | 0.816144 | 0.888170 | 0.936465 | 0.974165 | 1.000000 | 1.000000 | 1.000000 | 0.183856 | 0 |

34/40 个病例的主动脉触及分类裁剪边界。最低覆盖病例为 [redacted]，覆盖约 0.816144，裁剪外比例约 0.183856。这确认固定裁剪存在覆盖不足风险，本轮没有修改裁剪尺寸、层距、模型、阈值或融合规则。

按原始 z 层距分层，z≤0.5 mm 的 24 例覆盖均值/中位数/最小值为 0.959833/0.975357/0.828974，z>0.5 mm 的 16 例为 0.957196/0.970882/0.816144。按原始物理体积四分位分组，Q1、Q2、Q3、Q4 的覆盖均值分别为 0.994569、0.950478、0.950816、0.939250，Q4 最低值为 0.828974。

## 表5：G3 四例独立完整冷启动

每例都在空的 E17 输出目录中重新执行 TotalSegmentator、先验构建、V2/V4/V5 生成、NIfTI 重读和 System C 三成员前向。选择只依据预冻结物理属性，不使用标签、预测结果或置信度。

| 病例 | 选择理由 | 原始 z 层距 mm | 原始 shape | 重分割 | 重生成 | 先验体素 | 生成 s | 分类 s | HU 对历史制品 | 最终概率 | 结论 |
|---|---|---:|---|---|---|---:|---:|---:|---|---:|---|
| [redacted] | Case_B_large_native_spacing | 1.000 | [512, 512, 418] | yes | yes | 87010 | 25.78 | 4.28 | 0 changed, MAE 0 | 0.998543631940716 | PASS |
| [redacted] | Case_D_lowest_classifier_crop_coverage | 0.800 | [512, 512, 499] | yes | yes | 42827 | 25.87 | 5.74 | 0 changed, MAE 0 | 0.999979199577302 | PASS |
| [redacted] | Case_A_small_native_spacing | 0.300 | [512, 512, 921] | yes | yes | 27196 | 21.91 | 6.82 | 0 changed, MAE 0 | 2.50815388357615e-05 | PASS |
| [redacted] | Case_C_largest_physical_volume | 0.450 | [512, 512, 801] | yes | yes | 50744 | 19.59 | 5.27 | 0 changed, MAE 0 | 0.999998903402262 | PASS |

4/4 receipt 标记 `built_fresh_for_ncct=true`，TotalSegmentator 调用 4 次，V5 调用 4 次。新生成 NIfTI 均为 int16，slope 1，intercept 0，qform/sform code 1，shape、affine 和原始空间均通过验证。与兼容历史 V5 制品比较时 4/4 的 HU 数组逐体素一致，changed voxels 为 0，MAE、最大差、P95 和 P99 均为 0。NIfTI 压缩文件 SHA 可以不同，因为文件封装元数据可能不同。

## 表6：G4 故障注入和恢复

前半来自实际 `code/integrity.py` 合并控制矩阵。后半来自 `code/failure_injection.py` 对隔离 Val40 派生清单执行的生产入口故障注入。故障由受控测试钩子在真实控制路径边界触发，模型权重与历史影像保持只读。

| 故障类型 | 实际行为 | 发布 CSV | 结论 |
|---|---|---|---|
| `ok` | accepted | yes | PASS |
| `tampered_receipt` | rejected | no | PASS |
| `missing_member` | rejected | no | PASS |
| `nonfinite_logit` | rejected | no | PASS |
| `partial_shard` | rejected | no | PASS |
| `missing_shard` | rejected | no | PASS |
| `assignment_mismatch` | rejected | no | PASS |
| `overlapping_shards` | rejected | no | PASS |
| `stale_csv` | rejected | no | PASS |
| `job_mismatch` | rejected | no | PASS |
| `input_sha_mismatch` | rejected | no | PASS |
| `unauthorized_queue` | rejected | no | PASS |
| `empty_prior_blocks_publication` | rejected | no | PASS |
| `verify_only_is_read_only` | accepted | no | PASS |
| `injection_disabled_by_default` | rejected | no | PASS |
| TotalSegmentator 调用异常 | 调用边界连续失败 2 次，最终 `FAILED_GENERATION` | no | PASS |
| V5 组件异常 | V5 组件入口连续失败 2 次，最终 `FAILED_GENERATION` | no | PASS |
| System C 第三成员权重加载异常 | 严格加载失败，未写病例结果 | no | PASS |
| 分类前向瞬时异常 | 第一次抛错，第二次真实前向成功，p=`0.9985436319407164` | yes | PASS |
| 分类前向持续异常 | 两次失败后 `FAILED_CLASSIFICATION` | no | PASS |
| 已生成 NIfTI 字节被修改后 `--resume` | SHA 不符，拒绝复用且没有重新生成 | no | PASS |
| ZIP 未压缩条目被破坏 | 独立 `testzip()` 返回损坏条目名 | N/A | PASS |

实际中断恢复在 V5 NIfTI 和 generation receipt 写入后、分类前触发。恢复过程重新核验二者 SHA、inode 和 mtime，不重新执行 TotalSegmentator 或 V5，只完成分类。恢复前后 artifact 和 receipt 保持不变，最终概率为 `0.9985436319407164`，恢复进程模型初始化 1 次。`results/recovery_run.json` 和 `results/recovery_acceptance.json` 均为 PASS。

空先验会被记录为 `GENERATION_DEGRADED_EMPTY_PRIOR`，并阻止该 fresh 结果进入最终发布。本次分割异常钩子在真实 TotalSegmentator 调用边界拦截函数并连续触发两次，V5 异常钩子在 V5 组件入口触发两次。它们验证了控制层重试、失败标记和不发布行为，没有模拟真实 nnUNet 或 V5 网络内部的硬件/算子故障。分类瞬时与持续异常、缺失第三成员、NIfTI 篡改恢复和损坏 ZIP 均通过隔离运行实际验证。缺失成员、非有限 logit、篡改 receipt、修改输入、配置变化、重复分片、缺失分片和残留 CSV 也均被拒绝。

| 故障场景 | 状态 | 说明 |
|---|---|---|
| TotalSegmentator 调用边界异常后重试 | PASS | 注入异常两次，`FAILED_GENERATION`，无影像、收据或 CSV |
| V5 组件入口异常后重试 | PASS | 注入异常两次，`FAILED_GENERATION`，无影像、收据或 CSV |
| System C 权重加载和分类前向异常 | PASS | 第三成员加载失败被拒绝；瞬时前向重试成功；持续前向失败两次后不发布 |
| 已写出的 NIfTI 被篡改后恢复 | PASS | 隔离运行中改动一字节，`--resume` 拒绝，未重生成且无 CSV |
| 空先验的真实 TotalSegmentator 输出 | NOT_RUN | Val40 与 G3 均无空先验，未构造真实空掩膜输出 |
| ZIP 条目损坏后的独立拒绝 | PASS | 对隔离 ZIP 的 stored 条目改动一字节，`testzip()` 识别损坏项 |
| nnUNet/V5 网络内部算子故障 | NOT_RUN | 注入点在 TotalSegmentator 调用边界和 V5 组件入口，不模拟网络内部硬件故障 |
| System C 分类 ROI 异常 | NOT_APPLICABLE | 冻结 System C 使用全局分类路径，不依赖局部分类 ROI |

因此 G4 的 PASS 范围包含生产合并控制矩阵、真实中断恢复及表内通过的受控故障注入。真实分割空掩膜、网络内部故障和四进程资源压力仍需后续验证。

## 表7：G5 模拟提交包

| 检查项 | 实际值 | 结论 |
|---|---:|---|
| 病例数 | 40 | PASS |
| NIfTI 数量 | 40 | PASS |
| CSV 预测行 | 40 | PASS |
| 重复 / 缺失 / 多余病例 | 0 / 0 / 0 | PASS |
| 非有限概率 | 0 | PASS |
| 概率越界 | 0 | PASS |
| 阈值逻辑错误 | 0 | PASS |
| CSV 字段 | `case_id,predicted_label,probability` | PASS |
| NIfTI shape/affine/HU | 40/40 | PASS |
| ZIP CRC 损坏条目 | 0 | PASS |
| 归档 SHA256 | `ce9548208d192ce3ea216cf6b556c2d4251882b44f85f78d313dbcb0913ce134` | PASS |
| 归档大小 | 7410511839 bytes | PASS |
| 官方提交合同 | NOT_CONFIRMED | 未确认 |

`runs/G5_submission/simulated_val40_submission.zip` 是唯一保留的模拟归档。程序在构建后重新打开 ZIP，独立流式读取40个 NIfTI，检查 CRC、CSV 顺序、路径安全、NIfTI 可读性、空间信息、HU 编码以及源文件 SHA256。内部合同已核验，不能据此宣称官方比赛合同已核验。

## 表8：双卡资源和效率

| 队列 | 开始 | 结束 | 总秒数 | cgroup 峰值 GiB | anon 峰值 GiB | file 峰值 GiB | 最低磁盘 GiB | PPU 峰值 MiB | OOM | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| G2 Val40 | 2026-12-06T18:54:41+08:00 | 2026-12-06T18:57:33+08:00 | 174.2 | 126.17 | 9.72 | 117.01 | 728.8 | {'0': 2684, '1': 2684} | 0→0 | PASS |
| G3 cold start | 2026-12-06T18:48:34+08:00 | 2026-12-06T18:50:20+08:00 | 108.3 | 120.59 | 10.22 | 110.49 | 729.0 | {'0': 8481, '1': 8539} | 0→0 | PASS |
| G4 recovery | 2026-12-06T18:58:59+08:00 | 2026-12-06T19:01:26+08:00 | 148.9 | 116.03 | 5.89 | 110.42 | 742.8 | {'0': 8369, '1': 18} | 0→0 | PASS |
| G5 package | 2026-12-06T19:04:07+08:00 | 2026-12-06T19:22:35+08:00 | 1110.5 | 123.48 | 2.58 | 121.07 | 721.8 | {'0': 2, '1': 2} | 0→0 | PASS |

G2 和 G3 使用双卡各一个常驻工作进程。观察到的全局最高峰值为 G5 CPU 打包校验的 123.48 GiB，低于 130 GiB 预算，OOM Kill 为 0，failcnt 为 0。G3 两张卡峰值为 8481 MiB 和 8539 MiB，利用率均达到 100%。没有盲目扩展到四进程，因为文件页缓存峰值已接近预算，现有双进程配置已经充分使用双卡并通过真实队列。

| 任务 | 模型初始化策略 | 冷启动/分类耗时 |
|---|---|---|
| G2 Val40 | 每卡一个进程，进程内模型常驻，连续分类20例 | 174.2 s 资源监控窗口 |
| G2 最终控制代码复核 | 每卡一个进程、每进程模型初始化1次，重新分类完整40例 | 223.4 s；cgroup 峰值 119.02 GiB；PPU 利用率 100%/98%；OOM 0 |
| G3 四例 | 每卡一个进程，连续冷启动2例 | 108.3 s 资源监控窗口 |
| G4 恢复 | 单进程重启后复用已验证 V5，仅分类 | 0.14 s 生成阶段复用，分类约5.3 s |
| G5 包校验 | CPU 流式打包和独立读取 | 1110.5 s，未占用 GPU |

## 表9：G6 E16 G2 科研候选

G6 对完整 Val40 实际执行 E14 G2 两个原始局部成员各 40 次前向，共 80 次。NCCT 与 V5 分类视图来自 E14 已审计缓存，40 例视图数组 SHA256 均与 E17 G2 真实入口 receipt 一致。seed503 和 seed1208 的实际概率分别与 E15 G1 已存复算结果逐例完全一致，最大差均为 0。G2 按冻结公式 `0.5 * p_system_c + 0.5 * mean(p_seed503, p_seed1208)` 复算，复用 E17 G2 的 System C 真实概率，不重新生成 V5、不重复执行 System C。

| 指标 | E16 历史 G2 | E17 实际复算 | 绝对差 |
|---|---:|---:|---:|
| AUROC | 1.000000 | 1.000000 | 0 |
| ACC / BA / SEN / SPE | 1.000000 | 1.000000 | 0 |
| F1 | 1.000000 | 1.000000 | 0 |
| Brier | 0.0174469180851 | 0.0174469181256 | 4.05e-11 |
| LogLoss | 0.0769085411093 | 0.0769085419250 | 8.16e-10 |
| ECE | 0.0654439607375 | 0.0654439614906 | 7.53e-10 |
| TN / FP / FN / TP | 20 / 0 / 0 / 20 | 20 / 0 / 0 / 20 | 0 |

候选逐病例最大概率差为 `1.7401851293286086e-08`。另对 158 例 OOF 完整性、病例、fold、患者组和标签进行复核，E15 两成员 316 条 OOF 成员记录的 checkpoint、配置、训练/留出病例身份均通过，E16 G2 公式最大误差为 0。已有 clean 前向与正式 OOF 的概率差为 0，E15 316 条、System C 474 条均匹配。没有重训 OOF，也没有重新运行扰动 stress 条件。证据见 `results/research_candidate_replay.json`，SHA256 为 `cbf2d89ec03d82c004e938f13f6e0873851c06a20b68cabf112853046299126e`。该分析脚本位于 G6 独立运行目录，不属于冻结生产依赖清单。

E14 G2 seed503 权重 SHA256 为 `c808b5073e4f484d54bcd062f50d27e8984edd1f12334a919b16d848c1d7121c`，配置 SHA256 为 `cd9349d2f4fee15953e5d4da408691ef08850ca6cfcc7a126a625339fceba0ca`。seed1208 权重 SHA256 为 `90f02f79e93f3b865d2910b3f60311df4a3577a2dc79cd58aea1374ff14e7ebf`，配置 SHA256 为 `14d7605b57c55539ea62941287971ec5aa399580c8fbde94cc77306ee8474cc5`。两者对应 E15 G1 局部残差成员，均按原始权重严格加载。

E16 G2 仍为 `RESEARCH_CANDIDATE`，部署决定仍为 `NO_GO_REPLACEMENT`。没有使用 Val40 的 100% 准确率替换正式系统，也没有访问 old_Test200 做新增选优。

## 表10：最终生产系统验收

| 项目 | 状态 |
|---|---|
| 正式部署模型 | System C，E10 seed503/1208/2026 |
| 正式生成器 | V5，E11 原始生成链路 |
| 权重身份 | 9 个正式生成/分类相关权重全部匹配 |
| 真实生产入口 | `code/production_inference.py`，最终配置身份核验与真实分类前向均 PASS |
| G1 数值等价 | PASS，2/2 |
| G2 Val40 真实分类 | PASS，最终控制代码下重算 40/40，120 member forwards，2/2 常驻双卡 worker |
| G3 完整冷启动 | PASS，4/4 |
| G4 双卡分片、恢复及受控故障注入 | PASS |
| G5 模拟提交包 | PASS，40/40 |
| 官方提交合同 | NOT_CONFIRMED |
| 最终配置 SHA256 | `3b3040604155a7c4775b049f64373853e5676bb254ddf328116cad79d63ae6ff` |
| 依赖清单 SHA256 | `9f12fda9989258199ea1016e66192c9ad20628fbed0ba4fcd92e48a759b5b789` |
| 工程状态 | COMPLETE_WITH_LIMITATIONS |
| 内部生产状态 | INTERNAL_PIPELINE_READY |
| 比赛提交状态 | SUBMISSION_NOT_READY |

## 已核验的正式命令

以下命令均在本轮实际运行或以最终冻结配置完成身份核验，工作目录为 E17 根目录。

```bash
python code/audit.py
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'code'); import production_inference as p; p.verify_freeze(Path('configs/final_system.json')); print('final freeze PASS')"
python -u code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/manual_single_case --device cuda:0 --shard-index 0 --num-shards 1
python -u code/production_inference.py --mode classification --manifest configs/acceptance_manifest.json --config configs/production_system.json --output-dir runs/G2_val40 --device cuda:0 --shard-index 0 --num-shards 2
python code/production_inference.py --mode classification --manifest configs/acceptance_manifest.json --config configs/production_system.json --output-dir runs/G2_val40 --device cuda:0 --num-shards 2 --merge
python code/production_inference.py --mode fresh --manifest configs/cold_start_manifest.json --config configs/production_system.json --output-dir runs/G3_cold_start/fresh --device cuda:0 --num-shards 2 --verify-only
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'code'); import production_inference as p; p.verify_freeze(Path('configs/final_system.json')); print('final freeze PASS')"
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --shard-index 0 --num-shards 1
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --num-shards 1 --merge
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --num-shards 1 --verify-only
python code/integrity.py
python code/submission_package.py
python -c 'import zipfile; p="runs/G5_submission/simulated_val40_submission.zip"; z=zipfile.ZipFile(p); assert z.testzip() is None; print(len(z.namelist()), "archive entries verified")'
python runs/G6_research_replay/replay.py
python code/failure_injection.py
python -B -c 'import sys; from pathlib import Path; sys.path.insert(0, "code"); import analysis; analysis.PREDICTIONS=Path("runs/G2_val40_final_retry/predictions.csv"); result=analysis.analyze_val40(); print(result["status"], result["e17"])'
```

双卡第二个 worker 使用相同命令，将 `cuda:0` 改为 `cuda:1`、将 `--shard-index 0` 改为 `--shard-index 1`。G4 受控中断和恢复命令见 README。未来比赛命令模板见 README。模板当前不能执行，必须先获得新的明确授权、官方模板和冻结比赛队列，并更新授权校验实现。

## 28 个正式问题的回答

1. **是否修复 E16 生产入口不完整。** 是，入口现在从授权原始 NCCT 经过真实 V5、真实三成员前向到原子输出。
2. **是否复用 E11 内核。** 是，直接调用 E11 `Generator`、`load_classifiers` 和 `classify`。
3. **System C 三个权重是否不变。** 是，三份 SHA256 与正式身份完全匹配。
4. **V5 链路是否不变。** 是，E11 代码、V2、V4、V5 和 TotalSegmentator 身份全部匹配，四例 HU 数组与历史制品逐体素一致。
5. **新旧入口是否数值一致。** 是，G1 两例三成员 logit、概率和最终概率最大差均为 0。
6. **Val40 是否重新执行真实分类前向。** 是，120 次成员前向和40次集成均为本轮执行。
7. **结果是否与历史 System C 一致。** 是，指标相同，概率差最大 `3.48e-08`，类别变化 0。
8. **是否发现覆盖风险。** 是，最低覆盖 `0.816144`，最大裁剪外比例 `0.183856`，本轮不修改协议。
9. **四例是否重新分割。** 是，4 次 fresh TotalSegmentator receipt。
10. **四例是否重新生成 V5。** 是，4 次 fresh V5 receipt。
11. **空间和 HU 是否合规。** 是，原始 shape、affine、qform/sform、int16、slope/intercept 均通过。
12. **新旧体素是否一致。** 是，4例实际 HU 数组 changed voxels 为0。
13. **是否模型常驻。** 是，工作进程初始化一次并连续处理分片病例。
14. **双卡是否稳定。** 是，G2/G3 双卡通过。四进程扩展未执行，保留资源安全余量。
15. **是否验证生成后中断恢复。** 是，真实受控中断后复用 NIfTI 和 receipt 完成分类。
16. **是否拒绝不完整和重复分片。** 是，缺失、部分、分配不符和重叠均被拒绝。
17. **是否拒绝被修改输入和输出。** 输入 SHA、篡改 receipt、缺失成员、非有限 logit、配置和分片身份已实际拒绝。NIfTI 修改后恢复也被拒绝，未发布结果。
18. **是否区分空先验和真实失败。** 是，空先验状态会阻止发布。TotalSegmentator 调用边界与 V5 组件入口故障均在隔离运行中重试两次后转为 `FAILED_GENERATION`。真实空掩膜及网络内部算子故障没有构造。
19. **是否防止不完整 CSV 发布。** 是，PARTIAL、FAILED、残留 CSV 和不匹配 job 均不能发布。
20. **是否构建40例模拟包。** 是，40例 ZIP 通过内部合同和独立读取。
21. **是否完成独立归档验证。** 是，CRC、CSV、路径、NIfTI 空间、HU 和 SHA256 均复核。隔离 ZIP 的损坏条目负向注入也通过。
22. **官方提交合同是否确认。** 否，记录为 `NOT_CONFIRMED`。
23. **E16 G2 是否复现并晋级。** G6 在授权 Val40 上完成 80 次真实局部成员前向并复现候选结果，158 例 OOF 身份和已有 clean 前向通过审计。没有重新运行扰动 stress 条件或重训 OOF。E16 G2 仍为科研候选，不晋级。
24. **是否利用双卡。** 是，G2 和 G3 双卡并行，PPU 利用率和资源证据已记录。
25. **最终 System C 入口是否可运行。** 是，最终配置身份复核通过。更新后的入口对 [redacted] 执行真实三成员分类前向，概率为 `0.9985436319407164`，类别为 1；随后 `--verify-only` 独立检查已完成病例和 CSV 身份，没有改变产物。
26. **是否达到 SUBMISSION_READY。** 否，内部链路就绪，但官方合同和比赛授权缺失。
27. **正式比赛前限制。** 需要确认官方提交模板、取得比赛队列明确授权、更新当前只接受 Val40 的授权校验、生成新的队列绑定清单，并在正式队列上重新做资源准入。真实空先验、网络内部故障、四进程压力测试和 G6 扰动 stress 重放尚未完成。
28. **隔离是否遵守。** 是，old_Test200 和 new_Test80 在本轮没有新增访问。

## 结论

E17 已将冻结的 V5 和 System C 收敛为可从授权原始 NCCT 运行、可恢复、可审计并能生成完整内部模拟提交包的生产链路。G0—G6 已完成本轮协议规定的工作，其中 G6 是 Val40 候选复算与既有 OOF/clean 记录审计，不包含重新训练或 stress 前向。G4 故障注入实际覆盖生成控制边界、分类加载/前向、输出篡改恢复和损坏归档识别。正式部署继续使用 System C。工程状态为 `COMPLETE_WITH_LIMITATIONS`，内部状态为 `INTERNAL_PIPELINE_READY`，比赛提交状态为 `SUBMISSION_NOT_READY`。最终冻结文件为 `configs/final_system.json`，SHA256 为 `3b3040604155a7c4775b049f64373853e5676bb254ddf328116cad79d63ae6ff`。官方提交合同未确认、比赛数据未授权，真实空先验、网络内部故障、四 worker 压力和 G6 扰动 stress 重放未完成。
