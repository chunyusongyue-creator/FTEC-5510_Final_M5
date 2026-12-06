# GitHub Upload — Required

**Do not upload `.env`, API keys, caches or private credentials.** This is a recommendation list; nothing was committed.

## Code required for offline reproduction

| Path | Why |
|---|---|
| `M1/7_Member1_Final_Handoff/code/policy_v1.2/rules.py`, `config.json`, `FREEZE.json` | S1–S8 rules, routing, frozen policy |
| `M1/7_Member1_Final_Handoff/code/generator_snapshot/` | synthetic data generation logic |
| `M3_v2_DELIVERY/` code: `delivery.py`, `feature_runtime.py`, model/encoder/calibration/threshold assets | initial ML scoring |
| `M5/bank_continual_learning_v2/bcl_v2.py`, `feedback.py`, `validate.py`, `verify_models.py`, `recompute_metrics.py`, `final_validation.py` | continual-learning experiment, validation, metrics |
| `M5/bank_continual_learning_v2/export_results.py`, `export_m3_v2.py`, `build_m6_v2.py` | result/Excel/M6 export |
| `M5/m5_agent.py`, `m5_tools.py`, `m5_mcp_client.py`, `m5_llm.py` | Agent loop, tools, prompts |
| `M5/grayzone_learning/` core (`common.py`, `runner.py`, `prepare.py`, `integrity.py`) | Agent runtime, evaluation, data integrity |
| `M5/grayzone_learning/configs/gz_config.json` | model/decoding/budget config |
| `M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt` | formal V1 Legacy prompt |
| `M5/d_final_feedback/df_common.py`, `investigate.py`, `token_opt.py`, `v1_stats.py` | formal Agent investigation, Opt2, post-hoc stats |
| `M5/official_datasets/new_d1|new_d2|new_d3/` `m1/data/` small configs and split definitions | data layout; large CSVs via Release/LFS |
| `MCP/` server code and schema (no credentials) | five-tool MCP interface |
| `README.md` / `00_START_HERE` docs | run instructions and version scope |

## Required external assets (Release/LFS, not normal Git)

- Synthetic datasets: 14,400 train, 3,600 calibration, 6,000 validation, D1/D2/D3 6,000 each.
- 390 model artifacts (or at least formal G1/G2/G3 R2 + ablation).
- 1,191 frozen Agent JSONs and score contexts.
- M3/M6/Research ZIPs.

## Minimal GitHub repo

A code-only repo can run unit/offline tests and regenerate models if data is generated from M1 seeds. Exact result reproduction requires the external data/models/Agent records listed above.
