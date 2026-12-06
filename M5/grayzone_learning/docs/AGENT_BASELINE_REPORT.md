# Agent baseline — V0 on the frozen batch

Every number here is a real `deepseek-flash` API measurement on the 53 REVIEW_AGENT transactions of
Dataset 1 in the frozen batch `deepseek_official_r2`. No mock, no fake LLM, no legacy 54% figure.

## Run identity

| Item | Value |
|---|---|
| Batch | `deepseek_official_r2` (official endpoint, current code revision) |
| Provider / model | `api.deepseek.com` / `deepseek-flash` |
| Decoding | temperature 0.0, top_p 1.0, max_tokens 1600 |
| Budgets | max_steps 3, max_tool_calls 5, max_llm_calls 5, per-transaction latency 20 000 ms |
| Tools | five E1 history tools only; no verification/E2/E3 tool enabled |
| Scheduler | concurrent (thread pool, adaptive 8–14 workers) |
| Cases | 53 (22 fraud, 31 normal) |
| Records | `runs/deepseek_official_r2/dataset1/v0/` |

## Headline metrics (after the standard technical retest)

| Metric | Value | Counts |
|---|---|---|
| Overall accuracy | **71.70%** | 38 / 53 |
| Conditional accuracy | 73.08% | 38 / 52 decisive |
| Decisive coverage | 98.11% | 52 / 53 |
| Fraud recall | **95.45%** | 21 / 22 |
| FPR | **41.94%** | 13 / 31 |
| Precision / F1 | 61.76% / 75.00% | — |
| Technical failures | 0 (3 in the first pass, all recovered by retest) | — |
| LLM calls / tool calls | 108 / 264 | — |
| Tokens | 674 212 prompt + 47 616 completion | — |
| Latency | mean 7.6 s, p50 7.1 s, p95 10.9 s, p99 12.5 s | 53 cases in ≈10 s wall clock |

Confusion: FRAUD→FRAUD 21, FRAUD→NORMAL 1, NORMAL→NORMAL 17, NORMAL→FRAUD 13,
NORMAL→UNCERTAIN 1.

## What the number means

V0 is a high-recall, low-precision investigator: it catches 21 of 22 frauds, but it also flags 13 of
31 normal payments — 42% of normal cases in the gray zone end up with a fraud advisory, and only
62% of its flags are correct. That is a reviewer-workload problem more than a risk problem: nothing
it says can auto-decline (the M4 fusion layer still sends everything to human review).

Reaching 80% overall would need 43/53 correct, i.e. removing 7 of those 13 false positives without
losing a fraud. V1 does exactly that trade (13 → 3 false positives) and lands at 81.13%, which is
why it reached the target while V0 alone does not.

## Why this differs from the earlier `deepseek_official` batch

The first batch (same provider and model, earlier code revision, 20 s budget, serial scheduler)
measured 67.92% with 3 unresolved technical failures. The frozen batch re-ran everything from zero
under the current code with the standard retest, so the two are **not** interchangeable and only the
frozen batch is reported as the baseline.

## Reproduction

```powershell
python M5/grayzone_learning/concurrent_runner.py dataset1 v0 --batch deepseek_official_r2 --concurrency 8
python M5/grayzone_learning/evaluation.py dataset1 --batch deepseek_official_r2
```
