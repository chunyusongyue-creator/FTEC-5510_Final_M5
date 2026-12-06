# Original-file integrity report

Purpose: prove that everything outside `M5/` — and the original M5 top-level sources — is
byte-identical to the baseline snapshot taken before this study resumed.

## Result (`docs/integrity_latest.json`, exit code 0, `clean: true`)

```
verified_utc                    2026-12-04T13:22:xx+00:00
baseline_created_utc            2026-12-04T00:40:12+00:00

outside_m5
  files_in_baseline             346
  files_now                     347
  changed                       0
  removed                       0
  added                         1   -> project_root::.env  (allowlisted, see below)
  added_disallowed              0
  allowed_modified              0
  clean                         true

m5_original_sources
  files_in_baseline             23
  files_now                     23
  added / removed / changed     0 / 0 / 0
  clean                         true
```

Coverage: every file under the repository root except `M5/**`, plus the complete
`M3_v2_DELIVERY` tree (so M3 cannot be altered silently), plus a separate hash of the 23
original M5 top-level sources (`m5_agent.py`, `m5_llm.py`, `m5_tools.py`, `m5_mcp_client.py`,
`router.py`, the original tests, etc.). M1, M2, M4, MCP, `M3_v2_DELIVERY` and the root files
therefore show **zero** modifications, deletions or additions.

## The one allowlisted file

`C:\Users\Lenovo\Desktop\F5510\.env` is a **user-supplied credential file**, created at
2026-12-04 13:03 local — i.e. after the baseline snapshot existed, outside `M5/`, and before
this session performed any work. It holds the DeepSeek key/model/base-URL the user asked the
study to use.

It is not project content and it cannot be removed without destroying the user's configuration,
so it is handled explicitly rather than ignored:

* `docs/INTEGRITY_ALLOWLIST.json` pins its first-seen SHA-256 (`ac4c78d8…`) with a written
  reason;
* the verifier reports it under `added_allowed` and keeps `clean: true`;
* any later *modification* of that file would appear as `allowed_modified` and fail the check;
* the study only ever reads it (never writes, copies or commits it), and no key is printed,
  logged, exported to a workbook or stored in any run record.

`M5/.env.example` (template) and `M5/grayzone_learning/**` are the only writable areas used.

## How to re-verify

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python M5/grayzone_learning/integrity.py verify --out M5/grayzone_learning/docs/integrity_latest.json
```

Exit code 0 means clean. The baseline is deliberately **not** re-snapshotted: re-snapshotting
would erase the evidence that the frozen inputs never moved.
