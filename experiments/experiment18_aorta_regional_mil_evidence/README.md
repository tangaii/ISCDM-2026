# 实验18 ARME++

主动脉感知的区域级与多粒度证据学习。研究从整主动脉平均池化转向轴向区域非线性建模、解剖占据先验引导的门控MIL、Patch级MIL及两级Patch到区域的分层MIL。

训练与候选选择规则在正式训练前冻结于 `configs/protocol.json`、`configs/oof_plan.json` 和 `configs/selection_protocol.json`。输入只读复用已审计的Train158、Val40、FlexiCT-3D和V5制品。old_Test200本轮不新增访问，new_Test80保持隔离。

E18训练脚本和模型定义独立于历史实验目录。预处理与既有患者清单通过带SHA256身份记录的只读E15依赖调用。部署系统继续固定为E17验收的V5 + System C。


## 最终结果

E18完成96个新增训练任务和48,000次正式更新。唯一按预设OOF和鲁棒性排序的G8研究候选未通过Val40准确率和特异度门槛，研究晋级为NO_GO。G5没有在观察Val40后递补。正式部署继续使用E17冻结的V5 + System C。完整指标见 report.md，PPT科研摘要见 results/ppt_key_findings.md。
