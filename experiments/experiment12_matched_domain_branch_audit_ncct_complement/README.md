# 实验12 · 同域分支与 NCCT 互补性

本轮已在 2026-12-05 21:00 北京时间硬截止前结束，正式系统冻结为 System C。固定阈值为 0.5，三个 E10 分类成员的 V5 概率等权。Val40 用于候选排序，旧 Test200 用于历史开发比较。新 Test80 保持隔离。

- [实验报告](report.md)、[执行状态](run_state.json)与[清理审计](cleanup_report.md)记录本轮结果和限项。
- [协议](configs/protocol.json)、[最终系统](configs/final_system.json)与[溯源](provenance.json)记录输入来源、代码和权重身份。两例固定病例执行了已验 V5 缓存、实时分类和合并。 [E11 正式推理入口](../experiment11_v5_refinement_domain_robust_diagnosis/code/final_inference.py) · [E12 验收脚本](code/acceptance.py)
- [训练记录](runs/G2-E/seed1208/training.json)、[恢复证据](runs/G2-E/seed1208/training_verification.json)和[权重校验](runs/G2-E/seed1208/best.sha256)对应已完成的 800 步。复核应从保留的 best.pt 开始。E11 训练入口在找不到 latest.pt 时会启动训练，已完成的 seed1208 应使用保留的模型和预测。
