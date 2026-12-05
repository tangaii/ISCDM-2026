# 实验13 AAER

该目录记录固定 Train158、Val40 和历史 old_Test200 上的正式研究。训练采用官方 FlexiCT-3D、双种子、600 次更新和固定 0.5 阈值。实验的训练、数据分隔及预设晋级条件见 [protocol.json](configs/protocol.json)，执行状态以 [run_state.json](run_state.json) 和每个运行的实际产物为准。

System C 使用 E12 已冻结的原入口和三模型等权概率。实验以 E10 的授权病例清单绑定 Train158、Val40 及 old_Test200，测试隔离队列不在读取范围内。

## 产物

- [报告](report.md) 汇总正式诊断、机制、配对比较、资源和部署选择。
- [数据审计](results/audit.json) 绑定训练和验证的原始 NIfTI、分类视图和主动脉掩膜。真实 CTA 和历史队列分别有审计文件。
- [训练验收](results/verified_runs.json) 按组和 seed 记录完成步数、最佳权重 SHA256、独立重载和恢复核验。正式权重一律来自第 600 步。
- [最终系统配置](configs/final_system.json) 包含部署选项和 E12 System C 回退入口。

## 推理

在 BF16 PPU 上运行。将示例的 NCCT 与输出路径换为本次获授权的文件和目录。对 AAER 可以重复指定输入，分类结果写入输出目录的 `diagnosis_predictions.csv`。固定验收在授权 Val40 复用已审计原生 V5，验收回执见 `results/inference_acceptance.json`。

~~~bash
CUDA_VISIBLE_DEVICES=0 python -B code/inference.py \
  --config configs/final_system.json \
  --input /path/to/authorized_ncct.nii.gz \
  --output-dir /path/to/output
~~~

System C 支持通过其冻结配置中记录的 E11 正式入口执行批量推理。
