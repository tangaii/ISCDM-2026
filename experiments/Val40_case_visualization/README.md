# Val40成功与困难病例可视化分析

本目录保存冻结 V5＋E16 G2 系统在正式 Val40 上的病例级定量分析、机制核验和答辩图件。分析未执行训练、参数搜索、阈值调整或模型替换，也未读取其他测试队列。

## 冻结身份与数据来源

- 分类病例及标签按 E07 正式 Val40 划分逻辑核验，共 40 例，主动脉夹层和非主动脉夹层各 20 例。
- V5 生成影像及病例级生成指标复用 experiment10 的正式 `output_dev` 与 `results/G1_V5_val`。生成指标与固定 E07 评价结果均值一致，ROI MAE 为 125.473866 HU，ROI PSNR 为 29.604369 dB，ROI SSIM 为 0.714809。
- 分类成员概率复用 E16 Val40 逐例预测和 E17 冻结重放记录。分类按三成员全局概率均值、两成员主动脉局部概率均值，再按 0.5/0.5 融合，阈值固定为 0.5。Val40 最终分类为 TP=20、TN=20、FP=0、FN=0。
- 最终配置、权重身份、生成结果、E07 ROI缓存、病例网格和概率融合结果均在 `results/audit.json` 中记录。正式提交目录在本轮保持只读。

## 评价与可视化协议

生成 ROI 指标使用原有 E07 固定参考主动脉 ROI、2 mm 物理网格和 −1000 至 3000 HU 截断。模型输入的 TotalSegmentator 主动脉硬掩膜只用于图中轮廓及分类 Patch 占据计算，不替代 E07 评价 ROI。

病例切片图将 NCCT、真实 CTA 和 sCTA 按官方评价器投影至相同 E07 物理空间。切片采用 ROI 体素不少于 100 的候选集，代表切片选取 ROI MAE 最接近该病例中位数的层面，机制切片选取候选集内 MAE 最高的层面。机制切片只代表局部误差示例。图像统一使用 WW/WL 800/200 HU。误差图来自截断后 CTA 与 sCTA 的逐体素绝对差，所有图统一使用 0 至全体 40 例 ROI 误差 P99，即 419.947456 HU 的色标上限。

分类概率图的三条概率均表示主动脉夹层阳性概率。局部 Logit 图独立展示 E15 G1 两个成员内部的 `global logit + effective local residual logit = final logit`。该内部残差分解与 E16 G2 的两个分支之间概率融合是不同计算层级，不能互相替代。局部 Patch 权重由真实主动脉硬掩膜经过分类模型空间投影和 Patch 占据计算得到，不代表 Grad-CAM、注意力或病灶定位。

## 病例选择

所有 40 例先完成指标与预测核验，再按三个 ROI 生成指标的方向调整百分位排名均值选择病例。成功组包括生成质量靠前的阳性病例 S01 和阴性病例 S02，以及展示分支互补纠错的 S03。S03 的生成综合排名分为 0.592，不在前 25%，其入选依据是全局分支给出错误方向概率而局部分支提供正确方向证据。

困难组包括阳性病例生成困难例 F01、阴性病例生成困难例 F02，以及分支意见不一致的 F03。F03 的生成指标较好，入选用于展示诊断分歧，不作为生成失败案例。六个案例互不重复，最终分类均正确。PPT 组合图为保持医学影像可读性，每页展示两个代表病例。第三个成功与困难病例保留在单例图及分析表中。

## 结果文件

- `results/val40_case_metrics.csv` 保存 40 例生成指标、五个分类成员概率、两分支概率、最终概率、正确类别置信度、边界距离、分歧程度、病例切片统计及关联分析输入。
- `results/selected_cases.csv` 保存六例匿名展示编号、筛选排名、原始指标、分支概率、选择理由和切片位置。
- `results/case_analysis.csv` 保存逐例生成表现、诊断机制、证据范围及答辩结论。
- `results/case_slice_metrics.csv` 保存 E07 参考 ROI 内逐病例逐层指标。`results/case_id_map_internal.csv` 保存内部身份映射，应按受控病例数据保管。
- `results/selected_slice_audit.csv` 记录展示层面的物理位置、ROI大小、层面误差和选择理由。
- `results/local_residual_logits.json` 保存六例两个局部成员的真实前向 Logit 分解、掩膜哈希和轴位 Patch 占据权重。
- `results/association_analysis.json` 保存生成质量与真实类别置信度的 Spearman 相关性。
- `figures/success_cases.png`、`figures/difficult_cases.png` 及对应 SVG 是两页组合图。正式宽屏 PNG 位于 `PPT/`，分辨率均为 3840×2160。
- `figures/individual/` 中六张 PNG 均为 3000×2000。`figures/supplementary/` 保存冠状位和 Patch 权重机制 SVG。
- `PPT/答辩分析文案.md` 包含两页中文讲稿与病例说明。

图件及讲稿只出现匿名 S/F 编号。CSV 的内部映射仅供本地审计使用，不应上传公开仓库或与影像分开发送。

## 字体与复现

服务器缺少宋体和 Times New Roman。中文使用随目录提供并附 OFL 许可证的 Noto Sans CJK SC，英文及数字使用 Liberation Serif。替代字体记录在 `code/assets/FONT_NOTICE.txt`。

从项目根目录执行以下命令可复核病例指标、筛选结果并重建图件：

```bash
python experiments/Val40_case_visualization/code/collect_case_metrics.py
python experiments/Val40_case_visualization/code/select_cases.py
python experiments/Val40_case_visualization/code/visualize_cases.py
```

脚本依赖项目的冻结模型包、experiment10/16/17 正式病例级记录、E07 ROI缓存、NiBabel、NumPy、Pandas、SciPy、Matplotlib、PyTorch 和已验证的双卡 CUDA 运行时。运行只在缺少选中病例局部 Logit 记录时执行必要的冻结成员前向，不会训练或更新模型。

## 解释范围与限制

Val40 是 40 例验证集，结果用于病例展示和描述性机制分析。全体最终分类正确，因此困难案例表示生成保真度不足、概率离阈值较近或分支分歧，不代表漏诊或误诊。生成质量与分类置信度的相关性是小样本探索性结果，不支持因果解释。病例图未作真腔、假腔或内膜片的临床标注，相关结构判断需临床专家确认。

