# Agent optimisation — final results

Two questions, answered separately: which version is the **formal policy candidate**, and which is
the better **human-review assistant**. The pre-registered rule decides the first; the second was
registered in advance in `runs/freeze_v1_advisor.json`.

## Frozen batch results (Dataset 1, n = 53, after the standard technical retest)

| Version | Overall | Cond. | Coverage | Recall | FPR | Precision | F1 | Failures |
|---|---|---|---|---|---|---|---|---|
| V0 original | 71.70% | 73.08% | 98.11% | 95.45% | 41.94% | 61.76% | 75.00% | 0 |
| **V1 policy** | **81.13%** | 91.49% | 88.68% | 81.82% | 9.68% | 85.71% | **83.72%** | 4 |
| V2 adversarial | 73.58% | 82.98% | 88.68% | 63.64% | 3.23% | 93.33% | 75.68% | 4 |

Paired (Dataset 1): V1 corrected 8, broke 3, McNemar p = 0.227 (not significant at n = 53).

## What each version does

* **V0** — original prompt. Declines anything that looks unusual: highest recall, worst precision.
  All 13 false positives are a single anomaly (new payee / amount above median / a few payments to
  *different* payees) treated as proof. Its 95% recall is bought with a 42% false-positive rate.
* **V1** — observation-first policy: keep `p` and `total_score` as screening context, establish the
  customer's own baseline, treat a single anomaly as insufficient, and demand convergence of
  independent dimensions (concentration on the same beneficiary, window total vs the customer's own
  normal total). Effect: false positives 13 → 3, recall 95% → 82%, F1 75 → 84.
* **V2** — V1 plus a two-call contract and mandatory counter-evidence / missing-information /
  risk-summary fields. Highest precision (93%) but the extra required fields and the adversarial
  check cost both coverage and recall; it is the weakest of the three on this data.

## Freeze decision (pre-registered, unchanged)

Eligibility requires `recall ≥ V0` **and** `fpr ≤ V0`; then max overall accuracy, then coverage.

* V1: recall 81.82% < 95.45% → not eligible.
* V2: recall 63.64% < 95.45% → not eligible.
* **best = v0**; V1 admitted as `auxiliary` (registered human-review assistant).

This is deliberately conservative: the rule forbids buying accuracy by giving up fraud detection.

## The case for V1 as a human-review assistant

| Version | Fraud flags | Of which false | False alarms / 100 flags | Fraud cases with no opinion |
|---|---|---|---|---|
| V0 | 34 | 13 | 40.4 | 1 |
| V1 | 21 | 3 | **9.7** | 5 |
| V2 | 20 | 1 | 5.0 | 8 |

A reviewer using V1 works 4× fewer false alarms than with V0 and gets a higher F1, at the cost of
more "no opinion" cases. Its registered success criteria were all met on Dataset 2
(precision 0.846 ≥ 0.80; 9.7 vs 40.4 false alarms per 100; recall delta 0.0625 ≤ 0.10).

## What was deliberately not done

* No prompt edits during or after Dataset 2; no thresholds tuned to the independent set.
* No new Reviewer/Planner modules added on top: the error analysis said the remaining gap is
  coverage/latency, not missing machinery.
* No per-transaction special-casing, no use of ground truth or generator internals in any prompt
  (`leakage_check.py --strict` passes).

## Reproduce

```powershell
python M5/grayzone_learning/concurrent_runner.py dataset1 v0 --batch deepseek_official_r2
python M5/grayzone_learning/concurrent_runner.py dataset1 v1 --batch deepseek_official_r2
python M5/grayzone_learning/concurrent_runner.py dataset1 v2 --batch deepseek_official_r2
python M5/grayzone_learning/evaluation.py dataset1 --batch deepseek_official_r2
python M5/grayzone_learning/freeze_select.py v0 v1 v2 --batch deepseek_official_r2
```
