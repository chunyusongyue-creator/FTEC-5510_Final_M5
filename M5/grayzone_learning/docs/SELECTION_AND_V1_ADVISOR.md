# Selection decision and the V1 human-advisor analysis

Two different questions are answered separately, on purpose:

1. **Which version is the formal risk-policy candidate?** — decided by the pre-registered rule,
   unchanged, on first-execution metrics.
2. **Which version is the better *human-review assistant*?** — an exploratory question, with its
   purpose and metrics registered in `runs/freeze_v1_advisor.json` **before** any Dataset-2 result
   exists.

Mixing the two would let a version be picked after seeing the independent test, which is exactly
what the protocol forbids.

## 1. Formal selection (pre-registered rule, re-applied)

Rule: a candidate is eligible only if `fraud_recall ≥ V0` **and** `fpr ≤ V0`; then take the
highest overall accuracy, then coverage.

| Version | Recall | FPR | Overall | Eligible |
|---|---|---|---|---|
| V0 | 90.91% | 32.26% | 67.92% | yes (baseline) |
| V1 | 68.18% | 3.23% | 79.25% | **no** — recall below V0 |
| V2 | 72.73% | 6.45% | 75.47% | **no** — recall below V0 |

`runs/dataset1/selection_decision.json` records `eligible = ["v0"]`, `best = "v0"`.

**The rule was not relaxed.** It also has not been turned into a formal freeze, because the
execution is incomplete: 22 technical failures are still owed a retest, and freezing now would both
lock the development set and record a selection made on partially missing data. The previous
freeze file is preserved in `runs/freeze_history/` with the written reason.

## 2. Paired comparison on Dataset 1 (first execution)

| Comparison | Corrected | New errors | Discordant | McNemar exact p | Δ accuracy | Δ recall | Δ FPR |
|---|---|---|---|---|---|---|---|
| V0 → V1 | 11 | 5 | 16 | 0.210 | +11.3 pp | −22.7 pp | −29.0 pp |
| V0 → V2 | 9 | 5 | 14 | 0.424 | +7.6 pp | −18.2 pp | −25.8 pp |

Neither improvement is statistically distinguishable from noise at n = 53 (bootstrap 95% intervals
overlap heavily: V0 54.5–78.9%, V1 66.5–88.0%). This is reported rather than dressed up: 53 cases
cannot resolve a 10-point difference.

## 3. V1 as a human-review assistant (exploratory, registered)

A fraud analyst uses the advisory differently from an automatic gate. What matters is how much of
the analyst's attention the advisory consumes and how often it is wrong when it does raise a flag.

| Version | Fraud flags raised | Of which false alarms | False alarms per 100 reviews | Fraud cases with no opinion | Missed fraud |
|---|---|---|---|---|---|
| V0 | 30 | 10 | **33.3** | 1 | 1 |
| V1 | 16 | 1 | **6.3** | 6 | 1 |
| V2 | 18 | 2 | **11.1** | 5 | 1 |

Reading of this table, stated carefully:

* V1 cuts the false-alarm burden by ~81% (33.3 → 6.3 per 100 advisories) while still raising a flag
  on 15 of the 22 frauds it actually got to judge. On the 47 cases that reached the model it was
  89.4% accurate.
* Its weakness is *coverage*: because more cases end as no-opinion (mostly harness losses), an
  analyst using V1 would have to work 6 fraud cases without any advisory, versus 1 under V0. For a
  human-assistance product this is a real cost, not a footnote.
* Precision ≠ safety: a high-precision advisory that abstains on frauds does not reduce risk by
  itself; it only reduces noise.

**Registered auxiliary decision rule** (in `runs/freeze_v1_advisor.json`, written before any
Dataset-2 outcome): V1 is reported as a suitable human-assistance candidate only if, on Dataset 2,
precision ≥ 0.80 **and** false alarms per 100 reviews are at least halved versus V0 **and** recall
is not more than 0.10 below V0. Otherwise it is reported as unsuitable and V0 remains the only
candidate for both roles.

V1's prompt hash is pinned in that file (`b4cd7828…`), so any later edit to the advisory prompt is
detectable and would invalidate the registration.

## 4. What is still unknown

The single most consequential open question is whether V1's six `HTTP 402` cases would have been
judged correctly. If they had, V1 could plausibly clear the recall gate; if not, the current
selection stands on complete evidence. **Neither is claimed.** `retest.py` is the tool that
settles it, and it refuses to run without credit.
