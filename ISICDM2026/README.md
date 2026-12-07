# ISICDM-2026 Challenge 4 复现说明

## 一、方法简介

最终系统为 **V5＋E16 G2：主动脉解剖先验引导的增强CTA生成与全局—局部互补诊断系统**。

V5先以2.5D模型生成全局增强CTA，再用主动脉先验引导的3D网络进行局部残差精修。诊断分支包括三个FlexiCT DeltaFusion全局成员（System C）和两个主动脉ROI局部残差成员（E15 G1）。各成员分别将Logit转换为概率，System C内部取三成员平均，E15 G1内部取两成员平均，两个分支再固定各占50%融合。分类阈值为0.5。

## 二、目录结构

```text
code/          生成、分类、几何预处理、分片合并、打包及验收源码
weights/       10份正式模型文件
configs/       冻结系统与推理协议
environment/   已验证运行时信息及离线TotalSegmentator依赖
scripts/       单卡、双卡及结果核验入口
audit/         权重、输入、复现和提交验收记录
submission/    本目录保存的官方提交文件
runtime/       每次复现的病例凭证、日志和资源记录
```

10份模型文件包括3份生成器权重、5份分类器权重，以及TotalSegmentator 3 mm和6 mm两个任务模型。分类器完整Checkpoint包含FlexiCT主干，可严格加载，无需额外的初始预训练权重。

## 三、运行环境

| 依赖 | 已验证版本 |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.9.0+ppu2.0.0 |
| CUDA Runtime | 12.9 |
| NumPy | 1.26.0 |
| SciPy | 1.11.3 |
| NiBabel | 5.5.0 |
| TotalSegmentator | 2.11.0 |
| nnUNetv2 | 2.6.2 |
| SimpleITK | 2.5.2 |

实际验证环境为双卡 PPU-ZW810E。请先安装与设备驱动匹配的PPU SDK及其PyTorch 2.9.0+ppu2.0.0运行时，再安装其余Python依赖：

```bash
python -m pip install -r requirements.txt
```

TotalSegmentator及nnU-Net推理依赖已随包提供，两个任务模型及必要配置也已包含。推理脚本使用包内离线依赖，不需要下载模型。普通NVIDIA GPU和其他操作系统尚未实测。代码运行还要求PyTorch加速器接口、CUDA兼容运行时及BF16支持，不能据此视作已通过这些环境的验证。

## 四、输入数据

输入为三维平扫CT NIfTI文件，文件名以`_plain_0000.nii.gz`结尾。病例编号保留该后缀之前的原始字符串。

```text
test-main/
├── case001_plain_0000.nii.gz
├── case002_plain_0000.nii.gz
└── ...
```

正式复现会逐例核对冻结Test80清单中的SHA256、图像尺寸、affine、qform、sform、间距、数据类型和NIfTI缩放信息。不需要真实增强CTA、诊断标签或人工分割标注。

## 五、单卡正式复现

从本目录运行以下命令，输入病例必须与冻结Test80清单完全一致：

```bash
bash scripts/run_inference.sh \
    /path/to/test-main \
    runtime/reproduction_single \
    cuda:0
```

脚本执行80例V5生成、五成员分类、固定E16 G2融合、打包和完整验收。结果写入`runtime/reproduction_single/`，不会覆盖本目录的既有`submission/`正式结果。中断后可使用相同命令恢复经过身份核验的病例。

最多4例的开发冷启动需显式指定`--dev`。此模式只运行推理，不生成正式ZIP和CSV：

```bash
bash scripts/run_inference.sh \
    /path/to/dev-ncct \
    runtime/development_check \
    cuda:0 \
    --dev
```

## 六、双卡正式复现

```bash
bash scripts/run_dual_gpu.sh \
    /path/to/test-main \
    runtime/reproduction_dual
```

脚本按冻结清单将病例确定性地分为两个不重叠分片，各由一张卡上的持久进程处理。两个进程分别写入分片汇总。只有两个进程均成功退出后，主进程才会核对两片病例ID、完整病例凭证及分片CSV，并确认病例集合恰好等于Test80清单，再生成全局汇总、ZIP和CSV。分片失败时不会发布成功汇总，已通过核验的病例制品可供后续恢复。

## 七、输出文件

每次正式运行的结果位于其输出目录下的`submission/`：

```text
synthetic_CTA.zip
predictions.csv
```

ZIP内含80份`{case_id}_enhance.nii.gz`。影像保留原始NCCT的空间几何及实际int16 HU值。CSV包含一行表头和80条病例记录：

```csv
case_id,predicted_label,probability
```

其中`predicted_label`为0或1，`probability`为主动脉夹层预测概率。

## 八、结果核验

核验一次新复现的输出：

```bash
bash scripts/verify.sh \
    runtime/reproduction_dual \
    /path/to/test-main \
    runtime/reproduction_dual/submission
```

核验本次正式归档结果时，原始凭证采用早期版本格式，需显式允许兼容模式：

```bash
bash scripts/verify.sh \
    runtime/formal80 \
    /path/to/test-main \
    submission \
    --allow-legacy
```

验收会核对冻结模型及协议身份、病例和输入身份、五个成员权重SHA256、成员Logit及概率、FP64固定融合公式、类别阈值、ZIP中影像SHA256与空间/HU信息，以及CSV和ZIP病例集合。归档状态下可直接从ZIP读取影像验收，无需恢复解压NIfTI、先验缓存或再次运行分类器。

## 九、复现范围

Test80仅用于本次冻结系统推理，未使用测试标签，未进行测试集调参或校准。官方测试指标由主办方统一计算。本包已经在双卡PPU-ZW810E环境完成验证，普通NVIDIA GPU及其他操作系统尚未实际验证。
