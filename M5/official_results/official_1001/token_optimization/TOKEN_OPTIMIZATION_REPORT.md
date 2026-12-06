# Token optimisation (official_1001)

**Baseline (opt0, real logs)**: 10 successful tasks, 35 API calls, 178,155 total tokens
(cumulative, includes technical failures and retries; not a per-success mean).
Per-request prompt/cache fields were not fully recorded → those cells stay NA.

**Optimization (opt1, offline estimate)**: the score context is deduplicated inside each request
(`transaction`, `p_b`, `total_score` are already carried by the state), and the request is
serialised with a stable key order. All financial facts (total score, S1–S8, rule hits, interaction
bonus, missing reasons, ids, country, history count) remain present exactly once.
Offline pairs: baseline 3317.7 → optimized 3233.0
estimated prompt tokens per task (0.0255 reduction, **estimated only**).

**Prompt cache**: the finalisation prompt is appended to the system message, changing the prefix on
the last turn; this is recorded as a known limitation. It was NOT moved to the user message because
that would change instruction semantics without evidence.

**Safety**: tool whitelist, fail-closed MCP, time limits, per-transaction budget, V0/V1 policies and
the 116-feature D model are untouched. Real measurement (`--mode real`) is left to the operator.
