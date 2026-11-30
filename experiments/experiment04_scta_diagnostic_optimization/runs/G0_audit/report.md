# G0 DATA_AND_METRIC_AUDIT

状态：COMPLETE

## 数据和配对

- 只读取 train160 和 val40 的 NCCT/CTA。test 影像没有读取，test 标签和 test 汇总没有进入训练、调参、校准、选择或评价。
- 400 个 train/val NIfTI 文件逐一完成 SHA256 和 NIfTI 审计。train/val ID 唯一，ID 交集为 0，patient_group 交集为 0。配对 affine、shape、spacing、orientation、缩放参数和有限值检查没有错误。
- `preprocess_ncct` 与 `preprocess_canonical_array` 抽样最大绝对差为 0。生成评价在 canonical RAS、HU 截断 [-1000,3000]、PSNR data_range=4000、7x7x7 局部 3-D SSIM 下按病例等权平均。

## 覆盖和设备

- FlexiCT 中心裁剪纵向容量为 336.0 mm。train 中 110/160 例的 metadata 主动脉跨度超过该容量，val 中 26/40 例超过。train/val NIfTI affine 计算的 SI 扫描覆盖中位数分别为 358.40 和 357.23 mm。
- 这些主动脉跨度来自 `selected_cases.csv` metadata，缺少逐体素主动脉 mask，不能把超过 336 mm 直接解释为已证实的解剖漏截。该信号足以触发 G2 覆盖门控。
- train 设备为 Philips 96、Siemens 39、Toshiba 25。val 设备为 Philips 21、Siemens 10、Toshiba 9，阳性数量分别为 15、2、3。

## checkpoint 和入口

- E02 全训练 CTA-GAN checkpoint、E03 G2-B、E04 G2-C、官方 Generator、官方 FlexiCT 和 E03 G4 fusion 的存在性与 SHA256 已写入 `audit_full.json`。
- E02/E03 全训练生成器不能作为严格 OOF 的 fold 初始化。G1 改用官方 Generator 初始化并只用当前 outer-train 训练，但官方权重没有患者级训练名单，外部病例不重叠无法被本项目独立证明。
- E04 入口使用 `FusionClassifier` 的 NCCT 和 sCTA 两个输入分支。入口不读取真实 CTA、label 或 split 表。
- 既有 G1 cache metadata 记录了病例 ID 和生成器 checkpoint SHA256，但没有源 NIfTI 内容 hash、预处理配置 fingerprint 或代码 fingerprint。它们可作为本次已完成运行的证据，不能在配置或代码变化后自动视为安全可复用缓存。

完整机器审计见 [`audit_full.json`](audit_full.json)。
