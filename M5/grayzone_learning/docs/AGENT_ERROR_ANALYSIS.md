# Real error analysis — frozen batch (`deepseek_official_r2`)

Analysis only, written after the runs. Ground truth is used solely to classify errors; it never
entered any agent input, prompt, tool or skill. Per-case rows: `results/GrayZone_Full_Evaluation.xlsx`
(sheets `Error_Analysis`, `Failure_Audit`, `Retest_Log`); raw traces:
`runs/deepseek_official_r2/dataset1/<version>/rows/<tid>.json`.

## 1. Confusion (Dataset 1, after the standard technical retest)

| Version | TP | TN | FP | FN (decisive) | Fraud abstained | Normal abstained | Accuracy | Recall | FPR |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 21 | 17 | 13 | 1 | 0 | 1 | 71.70% | 95.45% | 41.94% |
| V1 | 18 | 25 | 3 | 1 | 3 | 3 | 81.13% | 81.82% | 9.68% |
| V2 | 14 | 25 | 1 | 7 | 1 | 5 | 73.58% | 63.64% | 3.23% |

Technical failures still outstanding: V0 0, V1 4, V2 4 (all transport/truncation, counted as
abstentions; none retried again because the retest pass already ran once).

## 2. V0's dominant defect — one anomaly treated as fraud

All 13 false positives share one shape: an ordinary payment with exactly one unusual attribute.

| Pattern | Cases | Signature |
|---|---|---|
| "new payee ⇒ fraud" | 6 | `is_first_payee=T`, payee age 1–7 days, sometimes `partial_match`; amounts often *below* the customer's median (0.83×, 0.94×, 0.94×) |
| "amount above median ⇒ fraud" | 4 | 1.65×, 1.73×, 2.03×, 2.96× on a single payment, no supporting velocity |
| "busy hour ⇒ fraud" | 4 | 4 payments in the window but to *different* payees (same-payee concentration 1–2) |

Concentration is the discriminator V0 ignores: its false positives have `same_payee_count_window`
of 1–2, while every fraud it catches has 8–12. On this cohort `txn_count_window` separates the
classes with AUC 0.955 and `same_payee_count_window` with 0.859, whereas `is_first_payee` points the
*other* way (AUC 0.226 — fraud here is usually an *established* payee).

## 3. What a true positive looks like

An orchestrated outflow: 8–12 payments inside the window, essentially all to the same beneficiary,
window total far above the customer's own normal total. V0 and V1 both catch these reliably (V1
keeps 18 of 22), which is why V1's recall loss is concentrated in the ambiguous middle rather than
in the clear pattern.

## 4. The systematic false negative (every version)

**e00072940** — true FRAUD, `p_b` 0.80, one payment, established GB payee ("family", on file since
2025-11), amount 1.08× the customer's median, but `is_cross_border=true`,
`corridor_novelty` 0.95 and `beneficiary_bank_risk` 0.97. All three versions answered NORMAL with
~0.58 confidence: every observable says "usual payee, usual amount", and the discriminating signal
lives in bank/corridor attributes that the five E1 tools return but the prompts never weight. This
is an information/attribution limit, not a prompt bug — it is the first thing a future version
should address.

## 5. V2's recall problem is abstention, not misjudgement

V2 made the fewest false positives (1) but abstained on 5 frauds and missed 7 decisively — including
e00071193, the clearest burst in the cohort (p 0.89, 9 payments, 9 to the same payee). Asking for
mandatory counter-evidence plus a two-call contract made it cautious to a fault: it demands an
exculpatory observation before declining, which is the wrong direction for this population. That is
why V2 is *not* the human-advisor candidate — V1 is.

## 6. Dataset 2 behaviour (independent, 50 cases)

| Version | TP | TN | FP | FN | Fraud abstained | Accuracy | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 12 | 17 | 12 | 4 | 0 | 58.00% | 75.00% | 35.29% | 50.00% |
| V1 | 11 | 28 | 2 | 5 | 0 | 78.00% | 68.75% | 5.88% | 84.62% |

The same failure mode transfers: V0 keeps flagging ordinary one-off payments (12 false positives,
half of its flags), V1 keeps the false-positive rate near 6% at the cost of five missed frauds.
V1 fixes 13 cases and breaks 3 versus V0 (McNemar p = 0.021).

## 7. Harness failures are not judgement

| Batch / version | Technical failures | Composition | Retested |
|---|---|---|---|
| r2 V0 | 3 → 0 | 1 duplicate-tool request, 1 timeout, 1 corrupt body | yes (all recovered) |
| r2 V1 | 6 → 4 | 2 corrupt body, 3 timeout, 1 truncation | yes (2 recovered) |
| r2 V2 | 10 → 4 | 3 truncation, 2 timeout, 2 connection reset, 2 corrupt body, 1 hallucinated id | yes (6 recovered) |
| r2 dataset2 V0 | 6 → 0 | 4 timeout, 1 duplicate tool, 1 hallucinated id | yes |
| r2 dataset2 V1 | 7 → 3 | 4 timeout, 2 truncation, 1 corrupt body | yes |

Every one is recorded with `failure_reason` and counted as an abstention in the headline
denominator. The retest never touched a wrong verdict or a deliberate abstention.

## 8. Remaining, non-case-specific improvements

1. Weight the bank/corridor risk attributes the tools already return — the single reproducible
   false negative is exactly there.
2. Keep the investigation inside the budget (2 model calls, batched tools); V2's extra round-trip
   is the main reason its coverage collapsed.
3. Do not reintroduce "new payee" or "amount vs median" as decline reasons: they *are* the false
   positive population, in both datasets.
