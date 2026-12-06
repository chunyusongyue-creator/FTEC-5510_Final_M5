# V1 vs V2 配对评价（开发样本 100 笔）

- 样本：C:\Users\Lenovo\Desktop\F5510\M5\official_results\official_1001\agent_v2_development\run_20261205T124801Z\05_Development_Sample_IDs.json
- 已完成 V2 调查：100/100
- 已完成 V1 调查：100/100

| 模型 | n | Overall Acc | Cond Acc | Overall Recall | Overall FPR | Coverage | UNC | Fail | 欺诈判NORMAL |
|---|---|---|---|---|---|---|---|---|---|
| V1_legacy | 100 | 0.58 | 0.7073170731707317 | 0.4583333333333333 | 0.21052631578947367 | 0.82 | 16 | 2 | 8 |
| V2_evidence_fusion | 100 | 0.39 | 0.5571428571428572 | 0.5416666666666666 | 0.34210526315789475 | 0.7 | 30 | 0 | 5 |