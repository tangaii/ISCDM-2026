# G2 FULL_AORTA_FUSION

状态：NO_GO_AFTER_PILOT。G0 发现 110/160 训练病例和 26/40 验证病例的主动脉跨度超过 336 mm，因此启动预注册的两折 pilot。

方案使用全 Z 多窗口、官方 FlexiCT 冻结特征编码器和病例级 masked-attention MIL。病例标签只用于病例级训练。两折均使用 G1 固定外层折及对应 fold-safe sCTA。

Pilot 与同折 R2 的指标、差值和错误病例见 `pilot_summary.json`。两折没有形成一致的积极诊断信号，按停止规则结束，不扩展至剩余三折。
