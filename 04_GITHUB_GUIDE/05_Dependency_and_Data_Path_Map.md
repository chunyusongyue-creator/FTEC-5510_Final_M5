# Dependency and Data Path Map

| Layer | Code/data | Depends on |
|---|---|---|
| M1 data/policy | `M1/7_Member1_Final_Handoff/code/` + generated data | frozen generator seed/config, policy v1.2 |
| M3 initial ML | `M3_v2_DELIVERY/` | M1 data, feature runtime, booster/encoder/calibration/threshold |
| M5 ML | `M5/bank_continual_learning_v2/bcl_v2.py` | M3 initial model, M1 data, D3 splits |
| M5 Agent | `M5/m5_agent.py`, `m5_tools.py`, `m5_mcp_client.py`, `m5_llm.py` | `M5/grayzone_learning/configs/gz_config.json`, prompts, MCP, score contexts |
| M5 formal Agent | `M5/d_final_feedback/investigate.py` | `official_results/official_1001/D1/D2_agent_candidates.csv`, MCP history DB, `.env` |
| M5 feedback | `M5/bank_continual_learning_v2/feedback.py` | frozen Agent `reference_label`, D1/D2 sampling config |
| M6 | `M5/bank_continual_learning_v2/build_m6_v2.py` | formal metrics, predictions, Agent results |
| Demo | (historical) `demo/` if present | old static data; not current formal delivery |

## Path invariants

- Code expects project root with `M5/`, `M1/`, `M3_v2_DELIVERY/`, `MCP/`.
- Do not flatten or rename these directories; relative imports and data paths may break.
- M3/M6/Research ZIPs are delivery artifacts, not runtime dependencies.
- M5 models: `M5/bank_continual_learning_v2/models/`.
- Formal Agent JSONs: `M5/official_results/official_1001/D{1,2}_opt2_v1_score_results/`.
- Score contexts: `D{1,2}_score_context.jsonl`.
- History DBs: `M5/official_datasets/new_d{1,2}/hist.db`.
