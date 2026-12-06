# Final Results Summary — Bank Continual Learning V2

**Official source:** `M5/bank_continual_learning_v2/FINAL_VALIDATION.json`, `M5/bank_continual_learning_v2/results/`, and the verified 390-model tree.
**Status:** COMPLETE. No new experiment in this organization task.

## 1. Version

| Item | Official value |
|---|---|
| Formal Agent | Frozen V1 Legacy Opt2 |
| Formal Agent investigations | D1 588 + D2 603 = 1,191 |
| Formal tool calls | 5,955 |
| Formal model calls / tokens | 2,383 / 13,358,876 |
| ML initial train / calibration / validation | 14,400 / 3,600 / 6,000 |
| D1 / D2 / D3 | 6,000 each |
| D3 fraud | 197 |
| Continual-learning tasks | 390 logical models (330 core + 60 ablation; G1 reused 30) |
| Sensitivity | 27 parameter combinations × 5 seeds |
| Main parameters | H=0.80, A=0.70, B=0.10 |
| Fixed review budget | 715 |
| Supplementary Agent cases | 3 (not part of official evaluation) |

## 2. Original / G0

From `M6_DELIVERY_V2/01_Error_Analysis/Original_G0_Comparison.csv` (D3, frozen threshold):

| Model | AUC | AP | Brier | Accuracy | Recall | Precision | F1 | FPR | Budget coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original_ML | 0.954864 | 0.626803 | 0.018701 | 0.960833 | 0.649746 | 0.435374 | 0.521385 | 0.028606 | 0.822335 |
| G0_Financial_Enhanced | 0.951104 | 0.635750 | 0.018318 | 0.916833 | 0.802030 | 0.255663 | 0.387730 | 0.079269 | 0.827411 |

Interpretation: financial enhancement raises recall/coverage but lowers accuracy/precision/F1 and raises FPR in this comparison. It is a trade-off, not uniform improvement.

## 3. Five-seed mean, R2 (main 80/70/10)

From `Five_Seed_Statistics.csv` (recalibrated threshold; mean ± SD). Per-seed actual rows are in `Main_Experiment_80_70_10.csv`; do not present the mean as a single-seed value:

| Group | AUC | AP | Brier | Accuracy | Recall | Precision | F1 | FPR | Budget coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G1 Traditional R2 | 0.956190 ± 0.002205 | 0.646609 ± 0.009605 | 0.018031 ± 0.000258 | 0.921000 ± 0.001728 | 0.809137 ± 0.009221 | 0.267600 ± 0.003700 | 0.402157 ± 0.003644 | 0.075202 ± 0.002034 | 0.826396 ± 0.005561 |
| G2 AI-Assisted R2 | 0.955530 ± 0.002072 | 0.644403 ± 0.006946 | 0.018088 ± 0.000191 | 0.919333 ± 0.004098 | 0.802030 ± 0.008026 | 0.262362 ± 0.011211 | 0.395298 ± 0.013310 | 0.076684 ± 0.004120 | 0.820305 ± 0.012741 |
| G3 Grey-Oracle R2 | 0.956058 ± 0.001585 | 0.650527 ± 0.001787 | 0.017877 ± 0.000047 | 0.919433 ± 0.002263 | 0.815228 ± 0.022010 | 0.264386 ± 0.006745 | 0.399239 ± 0.009237 | 0.077029 ± 0.002482 | 0.823350 ± 0.019790 |

**Conclusion:** G2 does **not** stably outperform G1. R2 G2 AUC/F1/recall are slightly lower than G1; differences are small and seed-dependent. Do not claim stable AI benefit.

## 4. Feedback quality and cumulative training (main 80/70/10)

From `Feedback_Quality.csv` and `Training_Composition.csv`; feedback counts are mean across seeds:

| Group | R1 cumulative / wrong | R2 cumulative / wrong | R2 wrong rate |
|---|---:|---:|---:|
| G1 | 4,104.0 / 13.0 | 8,249.4 / 27.2 | 0.33% |
| G2 | 4,124.6 / 9.8 | 8,293.8 / 20.4 | 0.25% |
| G3 | 4,171.8 / 2.0 | 8,386.8 / 4.0 | 0.05% |

`Training_Composition.csv` mean `n_train`: G0 14,400; G1-R1 18,504.3, G1-R2 22,648.7; G2-R1 18,518.4, G2-R2 22,675.5; G3-R1 18,573.3, G3-R2 22,787.5.  
G2 reduces simulated label errors versus G1, but this does not translate into stable ML superiority. Label pollution is simulated, not a deployed bank label-validation system.

## 5. Agent formal results

| Metric | Value |
|---|---:|
| Correct | 648 |
| Wrong | 254 |
| UNCERTAIN | 229 |
| FAILED | 60 |
| Overall accuracy | 54.41% |
| Conditional accuracy | 71.84% |
| Decided coverage | 75.73% |
| Failure rate | 5.04% |
| Uncertain rate | 19.23% |

These are **Reference Label Accuracy**, not strict Structured Safety Verdict accuracy. The historical JSON does not retain structured verdict/override/cited IDs.

## 6. Agent dual output

- Raw LLM: `model_verdict`.
- Structured Safety: `m5_agent._final()` `verdict`.
- Reference: `runner.reference()`, using `model_verdict` and allowing `insufficient_verified_exclusionary_evidence` to preserve raw.
- G2 reads `reference_label`, not structured verdict.
- Three supplementary cases: A FRAUD/FRAUD; B UNCERTAIN/NORMAL; C UNCERTAIN/NORMAL.

## 7. Fixed 715 budget

`FINAL_VALIDATION.json`: all 390 tasks after repair have budget_n=715; 390 independent checks pass. Before repair min 689/max 715; after min=max=715. Main-table budget coverage is the fraud coverage at 715 reviews, not an unconstrained threshold metric. Fixed-threshold results are kept separately in `Fixed_Threshold_Results.csv`; they are not mixed with the main recalibrated table.

## 8. Scope

- 390 logical models: 30 G1 + 270 G2 + 30 G3 + 60 ablation; G1 30 reused from M3.
- G3 is a **grey-zone Oracle reference group**, not an all-transaction Ground Truth override. Its PASS/mandatory-review feedback mechanism corresponds to the other continual-learning groups; it does not make every new label correct.
- D3 has ML evaluation; **D3 has no full Agent investigation**.
- Three new cases are supplementary; no new accuracy estimate.
- No API call, training, or formal result modification in this organization task.
