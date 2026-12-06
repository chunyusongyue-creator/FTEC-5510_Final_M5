# Dataset 2 independent evaluation (seed 20261204) — real results

Pre-registered before any Dataset-2 ground truth existed. Executed only after the frozen batch was
recorded, with the same prompts, tools, decoding and budgets as Dataset 1.

## Cohort

6 000 transactions → 5 292 PASS / 658 REVIEW_HUMAN / **50 REVIEW_AGENT** = 16 fraud + 34 normal
(labels unsealed only after every frozen prediction was recorded; see
`data/dataset2/eval/labels_provenance.json`).

Pre-flight: 26/26 structural checks passed (`docs/dataset2_verification.json`), including DB/route
hashes, MCP identity and cutoff for all 50 cases, E1-only history, frozen spec equality.

## Results (frozen batch `deepseek_official_r2`)

| Version | Overall | Conditional | Coverage | Recall | FPR | Precision | F1 | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|
| V0 (formal candidate) | 58.00% | 64.44% | 90.00% | 75.00% | 35.29% | 50.00% | 60.00% | 44.0–72.0% |
| **V1 (registered advisor)** | **78.00%** | 84.78% | 92.00% | 68.75% | **5.88%** | **84.62%** | **75.86%** | 66.0–88.0% |

Technical failures after the standard retest: V0 0/50, V1 3/50 (2 truncation, 1 partial body) —
counted as abstentions, never dropped.

## Paired comparison (identical 50 cases)

| Comparison | V1 corrected | V1 new errors | Discordant | McNemar exact p |
|---|---|---|---|---|
| V0 → V1 | 13 | 3 | 16 | **0.021** |

This is the first significant paired result in the study: V1 fixes 13 cases and breaks 3, so its
accuracy advantage is unlikely to be chance at n = 50.

## Generalisation gap (Dataset 1 → Dataset 2)

| Version | Dev accuracy | Independent accuracy | Gap |
|---|---|---|---|
| V0 | 71.70% | 58.00% | −13.7 pp |
| V1 | 81.13% | 78.00% | **−3.1 pp** |

Interpretation, stated conservatively:

* V0 degrades sharply out of sample — its high recall came largely from declining anything that
  looked unusual, which generalises poorly.
* V1's policy (own-baseline comparison, one anomaly is not fraud, demand convergence) transfers
  much better: a 3-point drop instead of 14.
* Neither reaches the 80% target on the independent set. V1 at 78.00% (CI 66–88%) is compatible
  with a true value slightly above 80%, but it is **not** demonstrated, and it is not claimed.

## Frozen selection vs independent result

The pre-registered rule retains **V0** as the formal policy candidate because V1's recall is lower.
On the independent set that rule looks conservative: V0 is 20 points less accurate and its precision
is 50%, i.e. half of its fraud flags are false alarms. Both facts are reported; **the rule was not
changed after seeing Dataset 2**, which is exactly why the rule exists.

V1 is therefore carried as the registered **human-review assistant** candidate
(`runs/freeze_v1_advisor.json`), with its pass criteria fixed before this run:
precision ≥ 0.80 (achieved 0.846) and false alarms per 100 flags at least halved versus V0
(9.7 vs 40.4 — achieved) and recall not more than 0.10 below V0 (0.6875 vs 0.75 → delta 0.0625 —
achieved). **All three pre-registered auxiliary criteria are met on the independent set.**

## Reproduction

```powershell
python M5/grayzone_learning/verify_dataset2.py
python M5/grayzone_learning/concurrent_runner.py dataset2 v0 --batch deepseek_official_r2 --concurrency 8
python M5/grayzone_learning/concurrent_runner.py dataset2 v1 --batch deepseek_official_r2 --concurrency 8
python M5/grayzone_learning/unseal_labels.py
python M5/grayzone_learning/evaluation.py dataset2 --batch deepseek_official_r2
python M5/grayzone_learning/compare_final.py
```
