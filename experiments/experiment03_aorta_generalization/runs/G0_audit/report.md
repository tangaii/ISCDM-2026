# G0 数据与性能可信度审计

STATUS: **PASS**

本次只使用 `selected_cases.csv` 的 160 train 和 40 val 进行审计，200 test 行被记录但未读入建模。审计耗时 617.0 秒。

- train/val ID 交集：0
- train/val patient_group 交集：0
- 文件缺失记录：0
- 跨划分精确或采样指纹匹配：0
- metadata-only LogisticRegression AUROC：0.7424999999999999

## 历史 G2 概率复算

- seed0_val: {"n": 40, "positive_n": 20, "threshold": 0.5, "auroc": 1.0, "auprc": 1.0000000000000002, "accuracy": 1.0, "sensitivity": 1.0, "specificity": 1.0, "f1": 1.0, "balanced_accuracy": 1.0, "brier_score": 0.006415274949950511, "log_loss": 0.03609643329634152, "ece_10bin": 0.032140320306447714, "confusion_matrix_tn_fp_fn_tp": [20, 0, 0, 20]}
- seed1_val: {"n": 40, "positive_n": 20, "threshold": 0.5, "auroc": 1.0, "auprc": 1.0, "accuracy": 0.975, "sensitivity": 1.0, "specificity": 0.95, "f1": 0.975609756097561, "balanced_accuracy": 0.975, "brier_score": 0.014989307428486523, "log_loss": 0.05303110247070251, "ece_10bin": 0.039656259880734956, "confusion_matrix_tn_fp_fn_tp": [19, 1, 0, 20]}
- seed0_independent_val: {"n": 40, "positive_n": 20, "threshold": 0.5, "auroc": 1.0, "auprc": 1.0000000000000002, "accuracy": 1.0, "sensitivity": 1.0, "specificity": 1.0, "f1": 1.0, "balanced_accuracy": 1.0, "brier_score": 0.006415274949950511, "log_loss": 0.03609643329634152, "ece_10bin": 0.032140320306447714, "confusion_matrix_tn_fp_fn_tp": [20, 0, 0, 20]}
- seed1_independent_val: MISSING
- seed0_train: {"n": 160, "positive_n": 80, "threshold": 0.5, "auroc": 0.99875, "auprc": 0.9987776356710955, "accuracy": 0.975, "sensitivity": 0.9875, "specificity": 0.9625, "f1": 0.9753086419753086, "balanced_accuracy": 0.9750000000000001, "brier_score": 0.018538505690713424, "log_loss": 0.05451939390791766, "ece_10bin": 0.022667995861980293, "confusion_matrix_tn_fp_fn_tp": [77, 3, 1, 79]}
- seed1_train: {"n": 160, "positive_n": 80, "threshold": 0.5, "auroc": 0.99515625, "auprc": 0.9958212393164217, "accuracy": 0.975, "sensitivity": 0.9875, "specificity": 0.9625, "f1": 0.9753086419753086, "balanced_accuracy": 0.9750000000000001, "brier_score": 0.02689295860191121, "log_loss": 0.10111061261951707, "ece_10bin": 0.026715763497655594, "confusion_matrix_tn_fp_fn_tp": [77, 3, 1, 79]}

## 解释

历史 FlexiCT 的分类器 forward 签名为 `forward(self, volume)`，训练标签只进入损失计算。输入路径为 NCCT plain 文件，独立推理概率与历史验证 CSV 的一致性见 `audit.json`。

AUROC=1.0 经过了实现层面的复核，但在没有独立外部测试集的情况下，审计结论不能把它写成外部泛化已被证明。设备、扫描覆盖和层间距等元数据仍需作为潜在捷径因素观察。

## 分层结果

设备、层间距、扫描覆盖、年龄和性别分层结果保存在 `audit.json`。单一标签子组的 AUROC 写为 null。
