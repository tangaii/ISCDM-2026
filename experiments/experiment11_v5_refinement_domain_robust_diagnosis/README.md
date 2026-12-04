# ISICDM 2026 Challenge 4 实验 11

在 V5 原始 V2/V4 生成链局部继续精修，在相同物理 NCCT 视野下比较跨生成域 DeltaFusion、NCCT-only 和有限的患者级融合。

- 历史源文件、保护范围和逐文件清理证据见 [cleanup_report.md](cleanup_report.md)。
- 最终结果、状态、配对统计和推理命令见 [report.md](report.md) 与 [run_state.json](run_state.json)。
- 正式数据预算、统计规则与必要输入见 [configs/protocol.json](configs/protocol.json)。
- 训练及正式评价产物位于 `runs/` 和 `results/`。生成训练用同一份 `runs/G1_shared`，分类使用 G0 按病例核验的只读缓存或单份补建缓存。
- 冻结入口为 `code/final_inference.py`。运行前核对 `final_selection/selection.json` 中的推荐配置及其真实探针记录。入口支持单个 NIfTI、目录、双卡分片、病例续推和校验合并。

上游 V5 已包含 Train160 谱系。E11 优化使用固定 Train158，Val40 提供验证、选优和校准。旧 Test200 用于开发评价。实验队列限定为 Train158、Val40 和旧 Test200。
