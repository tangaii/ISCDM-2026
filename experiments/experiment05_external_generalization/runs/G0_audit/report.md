# G0 影像与域偏移审计

状态 **COMPLETE_WITH_LIMITATIONS**。完整解码 800/800 个 NIfTI，唯一 ID 400 个，跨划分 patient_group 0 个。逐文件影像头、强度统计、文件哈希和排除原因见 audit.json。

| 划分 | CSV 病例 | 合格配对 | Z 间距均值 mm | Z 间距中位数 mm | Z≥2.5 mm | SI 覆盖中位数 mm |
|---|---:|---:|---:|---:|---:|---:|
| train | 160 | 158 | 0.5525 | 0.4500 | 0 | 358.4 |
| val | 40 | 40 | 0.6387 | 0.5000 | 1 | 357.2 |
| test | 200 | 200 | 1.5764 | 1.2500 | 53 | 357.8 |

层间距取 canonical RAS 的 NIfTI 头。SI 覆盖由 affine 测算。设备和医院来自数据清单。

- train 设备 [2] Philips 96，[3] SIEMENS 39，[4] TOSHIBA 25。医院 [4] 广西 160。
- val 设备 [2] Philips 21，[4] TOSHIBA 9，[3] SIEMENS 10。医院 [4] 广西 40。
- test 设备 [0] GE MEDICAL SYSTEMS 88，[4] TOSHIBA 32，[1] NMS 1，[3] SIEMENS 45，[2] Philips 33，[5] UIH 1。医院 [0] 北京安贞 5，[1] 福建协和 55，[2] 清远 33，[3] 广东人民 36，[5] 惠州 7，[6] 福建省立 9，[7] 附二院 20，[8] 附四院 20，[9] 钦州 15。

强度分布使用完整体积 HU 极值和均值，以及确定性网格抽样的 p01、p05、p50、p95、p99。各病例及三组汇总均保存在 audit.json。

## 暂停推理的病例

- train/CT202202080242。exact duplicate compressed file: plain，exact duplicate compressed file: enhance。
- train/CT202208040959。exact duplicate compressed file: plain，exact duplicate compressed file: enhance。
