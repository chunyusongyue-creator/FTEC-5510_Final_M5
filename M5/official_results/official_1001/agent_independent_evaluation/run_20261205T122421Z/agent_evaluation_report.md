# Agent 独立判断能力评价（20261205T122421Z）

- run_id: official_1001；Agent: Old V1 Legacy；optimization: opt2；config_hash: 9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c
- 仅使用 Agent 的 reference_label 与真实标签；不使用模拟人工、反馈抽样或 ML 模型。

## 数据完整性

- D1: 候选 588，缺失 0，多余 0，重复 0，状态 COMPLETE
- D2: 候选 603，缺失 0，多余 0，重复 0，状态 COMPLETE
- D3: 候选 601，缺失 601，多余 0，重复 0，状态 NOT_RUN

## 混淆矩阵

| dataset | ground_truth | n | NORMAL | FRAUD | UNCERTAIN | TECHNICAL_FAILURE | NOT_RUN |
|---|---|---|---|---|---|---|---|
| D1 | 0 | 453 | 277 | 65 | 92 | 19 | 0 |
| D1 | 1 | 135 | 55 | 49 | 23 | 8 | 0 |
| D2 | 0 | 447 | 271 | 71 | 85 | 20 | 0 |
| D2 | 1 | 156 | 63 | 51 | 29 | 13 | 0 |
| D3 | 0 | 443 | 0 | 0 | 0 | 0 | 443 |
| D3 | 1 | 158 | 0 | 0 | 0 | 0 | 158 |
| ALL_INVESTIGATED | 0 | 900 | 548 | 136 | 177 | 39 | 0 |
| ALL_INVESTIGATED | 1 | 291 | 118 | 100 | 52 | 21 | 0 |

## 指标

| Dataset | Total | Valid | Failed | Missing | TP | TN | FP | FN | UNCERTAIN | Correct | Wrong | Overall_Accuracy | Conditional_Accuracy | Recall | Specificity | FPR | Fraud_Misjudged_as_NORMAL_Rate | Precision | F1 | Coverage | Technical_Success_Rate | Conditional_Recall | Conditional_FPR | Conditional_F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 588 | 561 | 27 | 0 | 49.0000 | 277.0000 | 65.0000 | 55.0000 | 115.0000 | 326.0000 | 120.0000 | 0.5544 | 0.7309 | 0.3630 | 0.6115 | 0.1435 | 0.4074 | 0.4298 | 0.3936 | 0.7585 | 0.9541 | 0.4712 | 0.1901 | 0.4495 |
| D2 | 603 | 570 | 33 | 0 | 51.0000 | 271.0000 | 71.0000 | 63.0000 | 114.0000 | 322.0000 | 134.0000 | 0.5340 | 0.7061 | 0.3269 | 0.6063 | 0.1588 | 0.4038 | 0.4180 | 0.3669 | 0.7562 | 0.9453 | 0.4474 | 0.2076 | 0.4322 |
| D3 | 601 | 0 | 0 | 601 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| ALL_INVESTIGATED | 1191 | 1131 | 60 | 0 | 100.0000 | 548.0000 | 136.0000 | 118.0000 | 229.0000 | 648.0000 | 254.0000 | 0.5441 | 0.7184 | 0.3436 | 0.6089 | 0.1511 | 0.4055 | 0.4237 | 0.3795 | 0.7573 | 0.9496 | 0.4587 | 0.1988 | 0.4405 |

## 结论

- D1→D2：Overall 0.554→0.534，Recall 0.363→0.327，FPR 0.143→0.159，Coverage 0.759→0.756
- 两集表现方向一致但召回偏低、FPR 偏高，Agent 倾向保守放行建议（NORMAL 占多数）。

## 局限

- D3 尚未调查，指标为 NA，未用 ML 预测替代。
- UNCERTAIN 与技术失败均未计入有效决策；Overall Accuracy 分母仍为全部候选交易。
- 未做显著性检验；样本量下差异只能作方向性解读。