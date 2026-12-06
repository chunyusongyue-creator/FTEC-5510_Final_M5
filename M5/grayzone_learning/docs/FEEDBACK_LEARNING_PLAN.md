# Feedback-learning interface (prepared only — no training performed)

Scope: this delivery defines and validates the *data interface* for later gray-zone feedback
learning. It does not retrain M3, does not modify the frozen model, and produces no G1/G2
model. The interface is implemented in `review.py` and is exercised only when real human labels
exist.

## Planned groups

| Group | Fit data | Gray-zone feedback |
|---|---|---|
| G0 | M3 v2 fit data (frozen) | none — this is the current model |
| G1 | same fit data | human-only review labels |
| G2 | same fit data | AI-assisted human review labels |

Constraints encoded in the pipeline:

* G1 and G2 use the **same transaction ids** — `sample_feedback` draws one id list and writes it
  to both arms.
* **Same feedback count**: `n = len(eligible) * pct // 100` with the identical selection for both
  arms, so no arm gets more supervision.
* **Same configuration, iterations, validation and test splits** — only the label source differs.
* Only REVIEW_AGENT transactions are eligible; PASS and REVIEW_HUMAN never enter the pool.
* Both arms must be decisive: a case is dropped if *either* arm answered UNCERTAIN
  (`training_eligible` flag), so ambiguity is not silently assigned to one arm.
* Ratios supported: **25% / 50% / 100%** of the eligible pool.
* Selection is random with a recorded seed (20261205), **not** filtered by correctness — picking
  only cases the agent got right would inflate G2.
* Labels are never corrected against ground truth afterwards.

## Outputs (produced only after `review.py import`)

```
results/reviews/<dataset>/responses.json        sealed raw answers + both workbook hashes
results/reviews/<dataset>/metrics.json          human vs AI-assisted metrics and deltas
results/reviews/<dataset>/pool.jsonl            per-case paired labels + reviewer ids
results/reviews/<dataset>/feedback_human_<pct>.csv     transaction_id, feedback_label, source
results/reviews/<dataset>/feedback_assisted_<pct>.csv  same ids, other label source
results/reviews/<dataset>/feedback_<pct>.json   seed, counts, id list, "no training performed"
```

## Current state

`results/reviews/**` does not exist: no participant has returned a workbook, so there is nothing
to import. Both review forms are `PENDING`. No feedback CSV has been fabricated.

## When this becomes a real experiment

1. Collect the two blinded workbooks (different reviewers per case).
2. `review.py import <dataset> <human.xlsx> <assisted.xlsx>`.
3. `review.py sample <dataset> 25|50|100`.
4. Only then fit G1/G2 offline with identical hyper-parameters and iterate M3 as a *separate*
   study — explicitly out of scope here, and requiring a new independent evaluation set.
