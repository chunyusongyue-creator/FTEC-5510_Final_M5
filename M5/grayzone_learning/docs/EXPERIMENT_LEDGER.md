# Experiment ledger — every real API attempt, including the discarded ones

The study was resumed in one session against a live endpoint. Several attempts were discarded
when a *measurement defect* was found before any comparison existed. Nothing was silently
overwritten: every discarded run is preserved byte-for-byte under `runs/_archive/` with a
`NOTE.json` stating why, and none of it is used in any reported metric.

| # | Attempt | Cases | LLM calls | Prompt tok. | Completion tok. | Outcome | Kept? |
|---|---|---|---|---|---|---|---|
| 1 | `max_tokens` 700 smoke | 6 | 12 | 56 840 | 3 229 | 2/6 final answers truncated mid-JSON by hidden reasoning tokens | archived |
| 2 | transport-failure run | 5 | 6 | 1 032 | 417 | 5/5 `ConnectionError`, no agent decision at all | archived |
| 3 | V0 pilot | 53 | 114 | 670 546 | 48 962 | 66.04% overall; 6 rows unusable (5 anonymous corrupt HTTP bodies, 1 answer discarded at the 20 s boundary) → transport layer rewritten to classify/retry body corruption | archived |
| 4 | **V0 definitive** | 53 | 110 | 677 499 | 54 979 | **67.92% overall, recall 90.91%, FPR 32.26%** | **scored** |
| 5 | V1 draft (serial tools) | 32 | ~80 | — | — | 18/18 correct on completed cases, but 14/32 lost to latency: the prompt encouraged one-tool-at-a-time calls under a 20 s budget | archived |
| 6 | **V1 final** | 53 | 101 | 637 472 | 39 670 | **79.25% overall, recall 68.18%, FPR 3.23%**; 6 rows are provider `HTTP 402` | **scored** |
| 7 | V2 draft (verbose) | 14 | ~40 | — | — | 6/14 had no verdict (timeouts/truncation) because the prompt invited a second look | archived |
| 8 | **V2 final** | 53 | 118 | 574 732 | 63 085 | **75.47% overall, recall 72.73%, FPR 6.45%** | **scored** |

Totals across **all** real calls ever made in this session (scored + discarded):

```
LLM calls            461
prompt tokens        2 618 121
completion tokens      210 342
total tokens         2 828 463
```

Monetary cost: **N/A**. The provider does not expose per-key billing here and the account
balance is exhausted; the token counts above are exact and measured, but no price is invented.

## Why the discarded attempts matter

They are the audit trail for two changes that a reader would otherwise have to take on trust:

1. `max_tokens` 700 → 1600 (all versions, both datasets), because `deepseek-flash` reasoning
   tokens consume the cap and truncated otherwise-valid final answers.
2. `runner.Planner` now (a) retries connection resets and non-JSON bodies up to three times,
   (b) never retries HTTP status errors, (c) records the rejected raw text, and (d) reports
   `finish_reason=length` explicitly instead of a generic "invalid JSON".

Both are transport/measurement fixes applied identically to every version; neither changes the
prompt policy, the evidence rules, the tools, the budgets or the router. The clarification was
made **before** any baseline existed, so no result was re-scored afterwards.

## Sequence of the frozen artefacts

```
runs/dataset1/{v0,v1,v2}/manifest.json   written once per version, immutable, pin input/DB hashes + spec
runs/dataset1/{v0,v1,v2}/metrics.json    first-execution evaluation (never overwritten)
runs/dataset1/{v0,v1,v2}/metrics_primary.json / metrics_after_retest.json / metrics_valid_llm_only.json
runs/dataset1/selection_decision.json    pre-registered rule re-applied + paired tests
runs/freeze_v1_advisor.json              V1 registered as human-advisor candidate (prompt hash pinned)
runs/freeze_history/                     withdrawn freeze + written reason (evidence kept)
runs/dataset1/*/failed_attempts/         superseded rows moved aside by --retry-failed
runs/dataset1/*/retest/                  retest attempts (empty: none executed)
runs/_archive/                           every discarded attempt + NOTE.json
```

## Session 2 (failure audit, unfreeze, retest tooling) — real API calls: 0

| Action | Result |
|---|---|
| Balance / connectivity probe (2 keys tested) | key `…8d45`: authenticates, `is_available:false`, balance `-0.00`, chat `402 insufficient_balance_error`; key `…8333`: `401 authentication_error` (unusable). Recorded in `docs/api_availability_latest.json` |
| Failure audit of V0/V1/V2 | 22 technical failures + 3 legitimate abstentions + 16 judgement errors, separated (`docs/FAILURE_AUDIT.md`) |
| Withdraw incomplete freeze | archived to `runs/freeze_history/` with hash + reason; Dataset 2 confirmed unpolluted |
| `retest.py` V1 pre-flight | refused: `BLOCKED … HTTP 402`. 0 rows written, originals untouched |
| Metric split + selection re-analysis | `metrics_primary/after_retest/valid_llm_only`, `selection_decision.json` (best = v0, rule unchanged) |
| V1 advisor pre-registration | written before any Dataset-2 result; prompt hash pinned |
| Dataset-2 pre-flight | 26/26 checks passed |

No LLM call was made in this session, so the cumulative totals above are unchanged.

## Session 3 — provider switch, concurrency, frozen batch (final)

| Step | What happened | Outcome |
|---|---|---|
| Integrity repair | Root `.env` was edited by the user (CodeDuo, then reverted to official). Recorded as a **credential revision** (revision 3) with every previous hash kept; no project baseline was rebuilt, no wildcard added. A stray `M4/__pycache__` was produced by running M4 tests and deleted. | `clean: true`, 346 outside files 0 changed |
| M5 backup relocated | `M5/backup_20261204_215010` → `M5/grayzone_learning/_backups/20261204_215010_runs_snapshot` with a 314-file SHA-256 manifest | content preserved |
| CodeDuo attempt | Provider resolved to `api.codeduo.ai` / `deepseek-v4.1-flash`; 5-case smoke OK; V0 53 + V1 53 complete, V2 53 with 25 failures after the provider degraded; the CodeDuo key was then removed from `.env` | incomplete batch, archived, never merged |
| Concurrency | `concurrent_runner.py` added: 10 initial workers, adaptive 2–24, per-transaction agent/MCP/trace isolation, atomic per-row writes, queue time measured separately, fatal 401/402/404 stops dispatch | 53 cases in 61–112 s per version (≈9× faster) |
| Frozen batch | Fresh `deepseek_official_r2` batch (official endpoint, deepseek-flash, same prompts/budgets) with V0/V1/V2 × 53 + standard technical retest | V0 71.70% / V1 81.13% / V2 73.58% |
| Freeze | Pre-registered rule re-applied on post-retest metrics | `best = v0`, `auxiliary = [v1]` |
| Dataset 2 | 50 cases × V0 and V1, then the standard retest, then labels unsealed with provenance | V0 58.00% vs V1 78.00%, McNemar p = 0.021 |
| Leakage check | `leakage_check.py --strict` | clean |

Cumulative real usage (all batches, retests and discarded pilots): **1555 LLM calls,
8 749 575 prompt tokens, 716 207 completion tokens**.
