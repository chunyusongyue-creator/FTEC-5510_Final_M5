# Code audit — M5 gray-zone study (final)

Scope: what each module in `M5/grayzone_learning` does, how they call each other, and where the
label / decision / batch / budget boundaries are enforced. M1, M2, M3 v2, M4, MCP and the original
M5 sources are read-only dependencies.

## Module map

| File | Responsibility | Writes |
|---|---|---|
| `common.py` | frozen paths, JSON/JSONL IO, SHA-256, agent-input whitelist, seeds, `.env` parsing | nothing |
| `adapters/m1_source.py` | regenerate a 6 000-row holdout from the frozen M1 generator (seed-only change); verify M1 `FREEZE.json`; Rule v1.2 evaluation | `data/<ds>/m1/**` |
| `prepare.py` | dataset assembly: M1 features → frozen M3 v2 scoring + native LightGBM `pred_contrib` → M4 router → REVIEW_AGENT extraction → agent input → independent MCP SQLite → 5-tool verification | `data/<ds>/**` |
| `runner.py` | provider/batch resolution, one-transaction investigation, checkpointing, evaluation, freeze gate, comparison | `runs/**` |
| `concurrent_runner.py` | **thread-pool scheduler** for the same investigation: adaptive concurrency, per-transaction isolation, atomic persistence, fatal-error stop, `--retry-technical` | `runs/<batch>/**` |
| `batch_paths.py` | batch namespace helpers + human-readable batch labels, used by the exporter | nothing |
| `evaluation.py` | first-execution vs post-retest metric splits, valid-LLM-only sensitivity view, McNemar vs primary | `runs/<batch>/<ds>/metrics_*.json` |
| `freeze_select.py` | pre-registered selection rule (recall/FPR gate, then accuracy, then coverage) + auxiliary candidate registration | `runs/freeze.json` |
| `compare_final.py` | paired McNemar + bootstrap CIs + Dataset 1→2 generalisation gap | `runs/<batch>/paired_final.json` |
| `export.py` | researcher workbook (10 sheets) + two label-free review forms | `results/*.xlsx` |
| `review.py` | import real participant answers, human-vs-assisted metrics, 25/50/100% feedback pools | `results/reviews/**` |
| `audit_failures.py` | classify every non-decisive outcome (technical vs abstention vs judgement) | `docs/failure_audit.*` |
| `retest.py` | prompt-locked retest of technical failures only (2 attempts, first decisive wins) | `runs/<ds>/<v>/retest/**` |
| `verify_dataset2.py` | 26 pre-flight checks (hashes, routes, MCP identity/cutoff, sealing, frozen spec) | `docs/dataset2_verification.json` |
| `unseal_labels.py` | batch-aware ground-truth unseal gate with provenance | `data/dataset2/eval/**` |
| `leakage_check.py` | static check that no prompt/skill contains ids, labels, seeds or generator internals | nothing |
| `integrity.py` | SHA-256 verify outside M5 + original M5 sources + narrowly allowlisted credential revisions | `docs/*MANIFEST*.json`, `INTEGRITY_ALLOWLIST.json` |
| `tmpcompat.py` | pytest-only shim for the host's broken `tempfile.mkdtemp` ACL | nothing |

## Call graph (real run)

```
concurrent_runner.py  (or runner.py for a single serial pass)
  ├─ settings()        provider/base/model with a documented priority, batch = host+model
  ├─ live_spec()       budgets + decoding + provider + declared batch overrides
  ├─ validate_inputs() integrity, manifest hashes, re-route every case (must be REVIEW_AGENT)
  ├─ per transaction (own thread)
  │    ├─ thread-local MCP session → m5_mcp_client.make_handlers(hist.db)
  │    ├─ Planner.decide()  → OpenAI-compatible POST (prompt + optional V1/V2 layer)
  │    ├─ InvestigationAgent.investigate()  (frozen M5 agent; budgets enforced there)
  │    ├─ reference()  → E1 advisory label
  │    └─ fuse()       → M4 formal decision (unchanged)
  └─ atomic persist runs/<batch>/<ds>/<v>/rows/<tid>.json

evaluation.py   → metrics_primary / metrics_after_retest / metrics_valid_llm_only
freeze_select.py→ runs/freeze.json (best, auxiliary, specs, hashes)
compare_final.py→ paired tests + generalisation gap
export.py       → 10-sheet workbook + 2 review forms
```

## Enforced boundaries

* **Only REVIEW_AGENT is investigated** — `validate_inputs` re-routes with the frozen router and
  raises on any other state; PASS / REVIEW_HUMAN never reach the agent.
* **Ground truth never enters the agent** — key whitelist + recursive `guard_keys` on payload and on
  every tool result; Dataset-2 labels unsealed only after all frozen predictions.
* **Advisory ≠ payment decision** — `reference()` produces the opinion, `router.fuse()` the formal
  decision; E1 evidence can never authorise a PASS.
* **Batches never mix** — output path is `runs/<batch>/...`; the manifest pins provider, model,
  endpoint, budgets and prompt hashes; a mismatching manifest refuses to resume.
* **Point-in-time only** — every tool observation asserts `as_of_utc == decision_time`.
* **Budgets frozen per batch** — 3 steps, 5 tool calls, 5 LLM calls; the latency budget is 20 s for
  the official batch and a declared 45 s override for the CodeDuo batch (recorded in each manifest).
* **Concurrency cannot change the investigation** — only scheduling changes; each transaction keeps
  its own agent, session, evidence store and trace, and queue time is measured separately.

## Known non-ideal points

1. `runner.py` owns transport, evaluation and the freeze gate, and the freeze hash covers the whole
   file, so any post-measurement edit blocks freezing. Selection was therefore moved to
   `freeze_select.py` and the measured bytes restored.
2. Harness failures (token cap, latency, connection resets) still enter the headline denominator by
   design; they are reported separately as abstentions and are retested once.
3. The exporter recomputes a valid-LLM-only view for transparency; it is never used for selection.
