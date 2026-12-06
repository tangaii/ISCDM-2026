# E16 — Global-Anchored Complementary Ensemble（GACE）

状态：`COMPLETE_WITH_LIMITATIONS`。唯一内部研究候选为 `G2`，最终部署决定为 `NO_GO_REPLACEMENT`，保留成熟 `System C`。

本轮固定 V5 生成缓存，完成 System C 三 seed 的 5 折匹配 OOF 重建，新增 15 个正式折内任务和 7200 次更新，并完成 G1-G6 的 OOF、Val40、模拟成像扰动、互补性、配对统计、候选冻结和生产入口验收。old_Test200 仅获描述性权限，未用于开发选择或部署否决。new_Test80 未访问。

- [冻结协议](configs/protocol.json)
- [候选冻结规则](configs/candidate_freeze.json)
- [冻结患者折](configs/folds.json)
- [依赖谱系](configs/dependencies.json)
- [最终系统配置](configs/final_system.json)
- [最终报告](report.md)
- [运行状态](run_state.json)

复现入口：`python code/audit.py`、`python code/resource_runner.py`、`python code/ensemble.py`、`python code/robustness.py`、`python code/robustness_metrics.py`、`python code/selection.py`、`python code/production_inference.py --mode replay-system-c`、`python code/acceptance.py`。
