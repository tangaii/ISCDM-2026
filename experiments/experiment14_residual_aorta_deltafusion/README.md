# 实验14 R-DeltaFusion

Residual Aorta-Aware DeltaFusion（R-DeltaFusion）在 E10 的 1792 维诊断路径上学习主动脉局部残差。六组全量训练与分类器级五折 OOF 共用冻结 V5。本轮研究入口只允许两例预先冻结的 Val40 原始 NCCT，new_Test80 全程隔离。

## 结果索引

- [正式报告](report.md) 汇总 Val40、OOF、Platt、历史比较、消融与部署验收。
- [执行状态](run_state.json) 记录阶段与结果摘要。
- [正式协议](configs/protocol.json)、[五折](configs/folds.json)、[候选冻结](configs/candidate_freeze.json)、[部署冻结](configs/final_system.json) 和 [历史评价授权](configs/historical_evaluation_freeze.json) 确定复现边界。
- [开发审计](results/audit.json)、[初始化与数值验收](results/model_preflight.json)、[公开代码版本核验](results/upstream_git_reference.json) 记录数据与上游身份。
- [服务器运行时](results/runtime.json) 和 [历史参照权重](results/reference_checkpoints.json) 记录 PPU 软件栈和九个参照成员的身份。
- [Val40](results/val_metrics.json)、[OOF](results/oof_metrics.json)、[校准](results/calibration.json)、[机制](results/val_mechanisms.json)、[冷启动](results/inference_acceptance.json)、[最终决策](results/final_selection.json)、[历史评价](results/old_test_metrics.json)、[配对统计](results/paired_statistics.json)、[摘要清单](results/artifact_manifest.json) 记录可核验结果。
- 各 seed 的固定步 `best.pt`、`best.sha256`、`config.json` 和逐病例预测保存在 `runs/G{1..6}/seed{503,1208}`。折内学生和 Teacher 在 `runs/OOF/fold{1..5}`。

## 正式执行命令

在同一服务器镜像、PPU 运行时和只读审核谱系下运行。正式快照中的审计、候选和部署冻结用于查验，完整重训使用一套起初为空的 E14 运行制品，沿用冻结协议和原始依赖路径。已完成调度可以凭现有收据跳过完成任务。

```bash
cd /model/ISCDM-2026/experiments/experiment14_residual_aorta_deltafusion
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
(cd configs && sha256sum -c protocol.sha256)
python -B code/audit.py
CUDA_VISIBLE_DEVICES=0 python -B code/preflight.py
python -B code/deployment_audit.py prepare
python -B code/resource_runner.py full
python -B code/operations.py val
python -B code/evaluate.py val-index
python -B code/resource_runner.py oof
python -B code/operations.py oof-replay
python -B code/oof.py
python -B code/calibration.py
python -B code/analysis.py development-pairs
python -B code/selection.py prepare
python -B code/operations.py cold
python -B code/deployment_audit.py prepare-resume
python -B code/operations.py cold-resume
python -B code/deployment_audit.py verify
python -B code/selection.py finish
python -B code/operations.py final-replay
python -B code/deployment_audit.py final-index
python -B code/audit.py --historical
python -B code/operations.py historical
python -B code/analysis.py historical-index
python -B code/operations.py mechanisms
python -B code/analysis.py mechanism-index
python -B code/report.py --finalize
```

`--historical` 及历史评价入口均要求完整冻结清单。研究截止和正式训练步数由协议固定。生成器、分割器、分类器初始化和历史权重经 SHA256 核验。冷启动在调度器下按两卡分片运行。对本次任务，完整冷启动产物已归档，复核使用验收记录或同配置的 `--resume`。

## 原始 NCCT 入口

临时验收输出为 `runs/acceptance/inference`。如需调用已冻结配置，使用属于该配置的独立输出目录。示例使用正式验收配置与既有病例队列，`--resume` 检查输入、配置、队列和已完成生成制品身份。

```bash
base="$PWD/runs/acceptance"
cfg="$PWD/configs/acceptance_system.json"
CUDA_VISIBLE_DEVICES=0 python -B code/inference.py --input-dir "$base/inputs" --output-dir "$base/inference" --config "$cfg" --device cuda:0 --shard-index 0 --num-shards 2 --resume &
CUDA_VISIBLE_DEVICES=1 python -B code/inference.py --input-dir "$base/inputs" --output-dir "$base/inference" --config "$cfg" --device cuda:0 --shard-index 1 --num-shards 2 --resume &
wait
python -B code/inference.py --input-dir "$base/inputs" --output-dir "$base/inference" --config "$cfg" --num-shards 2 --merge
```

单病例以 `--ncct` 指向获准的原始 NIfTI。脚本校验模型配置绑定、V5 和先验、每个权重、输入身份与分片归属。合并产物提供 `diagnosis_predictions.csv`、`inference_record.json` 和各病例 NIfTI。V5 使用固定有限重试，失败写入 `FAILED_GENERATION`。有效 V5 上的无效分类先验按冻结策略回退。实际概率与回退证据可查验 `results/inference_acceptance.json`，泛化范围见正式报告。
