# Dataset 1 evaluation (development set) — frozen batch

Development set: every optimisation decision was made on these numbers, so they are **not** an
independent generalisation estimate. Per-case data: `results/GrayZone_Full_Evaluation.xlsx`.

## Cohort

6 000 transactions → 5 351 PASS / 596 REVIEW_HUMAN / 53 REVIEW_AGENT (22 fraud, 31 normal).
Only the 53 gray-zone cases were investigated; PASS and REVIEW_HUMAN never reached the agent.

## Results (after the standard technical retest)

| Version | Overall | Cond. | Coverage | Recall | FPR | Precision | F1 | Bal. acc. | UNCERTAIN |
|---|---|---|---|---|---|---|---|---|---|
| V0 | 71.70% | 73.08% | 98.11% | 95.45% | 41.94% | 61.76% | 75.00% | 68.27% | 1 (1.9%) |
| **V1** | **81.13%** | 91.49% | 88.68% | 81.82% | **9.68%** | 85.71% | **83.72%** | 81.23% | 6 (11.3%) |
| V2 | 73.58% | 82.98% | 88.68% | 63.64% | 3.23% | 93.33% | 75.68% | 72.14% | 6 (11.3%) |

Paired comparisons on the same 53 cases (V0 as reference): V1 corrected 8 and broke 3 (McNemar
p = 0.227); V2 corrected 5 and broke 10.

## The 80% target

**Reached by V1 on the development set (81.13%)**, not by the frozen formal candidate V0 (71.70%).
Both facts are reported; the target is a research goal, not an acceptance threshold, and the formal
candidate is chosen by the pre-registered recall/FPR rule, not by accuracy alone.

## Where the differences come from

* V0 → V1: false positives 13 → 3 (single-anomaly declines removed), true positives 21 → 18, so
  accuracy +9.4 pp and F1 +8.7 pp.
* V1 → V2: false positives 3 → 1, but decisive frauds 18 → 14 because the mandatory
  counter-evidence contract drives abstention on ambiguous-but-real frauds. Coverage and recall both
  fall; F1 falls to 75.68%.
* The one fraud every version misses (e00072940) is a single payment to an established cross-border
  payee whose risk sits in bank/corridor attributes the prompts never weight.

## Cost and latency (measured)

| Version | LLM calls | Tool calls | Prompt tok. | Completion tok. | Mean latency | p95 | p99 |
|---|---|---|---|---|---|---|---|
| V0 | 108 | 264 | 674 212 | 47 616 | 7.6 s | 10.9 s | 12.5 s |
| V1 | 106 | 265 | 707 288 | 46 172 | 9.0 s | 20.2 s | 36.7 s |
| V2 | 117 | 180 | 604 634 | 66 451 | 10.9 s | 20.9 s | 33.8 s |

Wall clock for the 53-case pass (concurrent scheduler, 8–14 workers): V0 ≈ 10 s, V1 ≈ 40 s,
V2 ≈ 41 s; average queue wait 0 ms, 1.3 s and 9.3 s respectively. These are the numbers behind the
"~9× faster than serial" claim — the serial pass took ~12 minutes per version.

Monetary cost: **N/A** — the provider exposes no billing endpoint here and no price is invented.

## Interpretation

The gray zone contains two populations: an orchestrated-outflow fraud pattern that any version
detects, and a large mass of ordinary one-off payments that merely look unusual. V0's weakness is
entirely the second population. V1 removes most of that noise without inventing any new error
population — and that is precisely the property that made it the better *human-advisor* candidate
even though the formal rule keeps V0.
