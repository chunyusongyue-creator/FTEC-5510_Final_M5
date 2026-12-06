# Human review protocol and current status

Status: **PENDING — no human has reviewed anything.** No label, confidence, duration or
reviewer id in the workbooks was produced, estimated or simulated by an LLM.

## Deliverables

| File | Contains | Ground truth |
|---|---|---|
| `results/GrayZone_Full_Evaluation.xlsx` | researcher audit workbook, all gray cases of both datasets, scores, probabilities, routing, every agent version, evidence, GT, error analysis | **yes** — never shown to reviewers |
| `results/Human_Only_Review.xlsx` | blank review form, dataset1 (53) + dataset2 (50) sheets | no |
| `results/AI_Assisted_Human_Review.xlsx` | same cases, same base data, plus the frozen agent advisory when it exists | no |

Both forms contain the identical transaction id set per dataset (asserted in the test suite),
randomised row order with a fixed per-arm seed, and no `ground_truth`, `y_true`,
`is_fraud_synthetic` or `scenario_truth` column.

## Design

* Two arms, same cases, **different reviewers per case** (the design forbids one person seeing
  the same transaction in both arms, to avoid recall contamination).
* Equal data access: both arms see the transaction fields, rule score and sub-scores, calibrated
  probability, thresholds, route reason, and all five E1 history tool outputs. The AI arm
  additionally sees the frozen agent's label, cited evidence ids, counter-evidence ids and a
  ≤25-word summary.
* Reviewers must not receive the audit workbook. The advisory is explicitly labelled as an
  opinion that never authorises approving or declining a payment.
* Each reviewer records: reviewer id, label (FRAUD / NORMAL / UNCERTAIN), confidence 0–1,
  duration in ms, free-text reasoning.

## Why Dataset 2 is the right arm to run

Dataset 1 was used to design the prompts, so human-assistance benefit measured there would be
optimistic. The independent measurement is Dataset 2 with the frozen agent — which
unfortunately still needs the agent's predictions to exist (currently blocked by API credit,
see `DATASET2_INDEPENDENT_EVALUATION.md`). The human-only arm of Dataset 2 could be run
immediately, since it needs no agent output.

## Import and evaluation

```powershell
# after two different reviewers return the two workbooks, saved as review_h.xlsx / review_ai.xlsx
python M5/grayzone_learning/review.py import dataset2 M5/grayzone_learning/results/review_h.xlsx ^
                                                    M5/grayzone_learning/results/review_ai.xlsx
```

`review.py` refuses: unfinished rows, duplicate reviewer responses, a reviewer who appears in
both arms for the same case, a missing or changed frozen advisory, a form that contains ground
truth, and any id set that is not exactly the gray-zone cohort. It seals the raw responses
(`responses.json` with both file hashes) **before** loading labels, then reports:

* human-only vs AI-assisted accuracy, recall, FPR, precision, F1 (same denominators as the agent
  evaluation), UNCERTAIN rate, mean review duration,
* accuracy and recall deltas in percentage points,
* the paired case-level table.

It does not retrain anything, and it does not modify M3.

## Explicit non-claims

* No claim that AI assistance improves human accuracy — that requires the data above.
* No LLM was used to impersonate a reviewer; there is no `SIMULATED` arm in this delivery.
* Human labels will not be corrected against ground truth at any point.
