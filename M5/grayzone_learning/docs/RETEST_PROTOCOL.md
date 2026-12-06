# Unified retest protocol (executable, currently blocked by credit)

Implemented in `retest.py`, with the protocol fixed **before** any retest is executed. Nothing in
this document is retro-fitted to a result.

## Scope gate

A row is retested only if `audit_failures.classify()` returns `technical = True` **and**
`retest_allowed = True`. By construction that excludes:

* judgement errors (`completed_judgement` with a wrong verdict) — never retested;
* deliberate abstentions (`agent_abstention`) — never retested, because re-rolling until the model
  commits would bias recall upward;
* `HTTP 401/403` — a credential/configuration fault, not a per-case technical failure.

Current pool: **22 rows** (V0 3, V1 9, V2 10). Dry-run confirms the plan without any API call:

```powershell
python M5/grayzone_learning/retest.py dataset1 v0 --dry-run   # 3 rows
python M5/grayzone_learning/retest.py dataset1 v1 --dry-run   # 9 rows
python M5/grayzone_learning/retest.py dataset1 v2 --dry-run   # 10 rows
```

## Configuration lock

`assert_config_unchanged()` refuses to run unless the live spec (prompt hashes, model, endpoint,
temperature, top_p, max_tokens, latency budget, code hashes) is **byte-identical** to the
`manifest.json` of the original run, and the input file hash is unchanged. Consequences:

* no prompt edit, no model swap, no parameter tweak, no per-transaction special-casing;
* if someone raises `max_tokens` before retesting, the tool aborts — a higher cap would be a
  *new experiment* and must be recorded and reported separately, not merged into this one.

## Retry policy (fixed)

| Parameter | Value |
|---|---|
| Attempts per row | 2 |
| Attempt timeout | the same 20 000 ms per-transaction budget as the original run |
| Transport retries inside an attempt | unchanged from the measured implementation (3, only for connection resets / non-JSON bodies; HTTP status errors are never retried) |
| Selection rule | the **first** attempt that yields a decisive advisory with cited evidence |
| If no attempt succeeds | the row is recorded as `STILL_FAILED` and stays an abstention in the denominator |
| Provider credit/auth rejection | aborts the whole retest immediately (`BLOCKED`), originals untouched |

## Provenance

Originals are never overwritten. Each retest writes
`runs/dataset1/<version>/retest/rows/<tid>.json` containing every attempt (label, error, model
calls, latency, token usage, full agent trace), the selected attempt, and the selection reason,
plus `retest/protocol.json` and `retest/manifest.json`. The report sheet is `Retest_Log`.

## Reporting split (already implemented)

`evaluation.py` writes three metric bundles per version and never overwrites `metrics.json`:

| File | Denominator |
|---|---|
| `metrics_primary.json` | first execution; every failure and abstention counted as non-correct |
| `metrics_after_retest.json` | technical failures replaced by their retest outcome where one exists |
| `metrics_valid_llm_only.json` | sensitivity view excluding provider-outage rows only (never used for selection) |

## Current status

`retest.py` was executed for V1 and refused at pre-flight:

```
BLOCKED: credential ****8d45 returned HTTP 402 insufficient_balance_error
         - top up the account before retesting. No retest performed; originals untouched.
```

`GET /user/balance` → `is_available: false`, `total_balance: "-0.00"`.
Attempts recorded: **0/22**. No retest result exists, and none is simulated.

## When credit is available

```powershell
$env:M5_LLM_API_KEY='<funded key>'   # see the credential note in NEXT.md
$env:M5_LLM_BASE_URL='https://api.deepseek.com'; $env:M5_LLM_MODEL='deepseek-flash'
foreach ($v in 'v0','v1','v2') {
  powershell -NoProfile -File M5/grayzone_learning/scratch/supervise.ps1 -Dataset dataset1 -Version $v -Chunk 4 -StallSeconds 110 -MaxIterations 8 -Retest   # or: python …/retest.py dataset1 $v
}
python M5/grayzone_learning/evaluation.py dataset1
python M5/grayzone_learning/freeze_select.py v0 v1 v2     # only after all three are complete
```

Expected spend: 22 rows × ≤2 attempts × ≤3 LLM calls ≈ 130 calls worst case, similar to one full
version run.
