# Agent Decision Demo Cases

**Supplementary Demonstration Cases — Not Part of Official Evaluation**

Three real V1 Opt2 Agent runs selected from the frozen 1,191 formal investigations. No ML training, no formal Agent overwrite, no new tools, no V2 evidence fusion.

Each case includes actual initial context, LLM requests/responses, raw tool results, structured observations, Opt2 final context, evidence mapping, Python validation, human-review recommendation and offline-only ground truth.

Behavior statistics are marked `NOT_IN_ORIGINAL_CONTEXT` because Legacy V1 Opt2 does not call `v1_stats`; the post-hoc existing-code summary is explicitly separated.

Natural-language Agent reasoning was not stored in the formal JSON; the `Post-hoc Evidence Explanation` is deterministic post-hoc analysis, not hidden reasoning.

Actual API requests and tokens are in `01_Run_Manifest.json` and `09_Execution_Log.txt`.
