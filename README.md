# FTEC-5510 Final M5 — Minimal Reproducible Release

## 1. Project objective and contributions

FTEC5510 studies AI-assisted fraud investigation and **simulated** human feedback for continual learning on synthetic banking transactions. The project combines:

- S1–S8 financial-risk scenario rules and M1 synthetic data generation;
- M3 LightGBM screening, feature encoding, probability calibration and routing;
- an MCP five-tool investigation service;
- a frozen V1 Legacy Opt2 Agent with structured evidence and dual output;
- G1/G2/G3 feedback simulation, 390 logical continual-learning models, 27 parameter combinations × 5 seeds, and a fixed 715-review budget;
- three supplementary real Agent investigations (not part of official evaluation).

Main empirical result: AI-assisted feedback improves **simulated feedback-label quality** but does **not stably outperform** traditional human feedback in ML metrics. See `docs/Final_Results_Summary_CN_EN.md`.

## 2. Team modules vs M5 contribution

| Module | Owner/role | This release |
|---|---|---|
| M1 | team data generation and S1–S8 policy | included for reproduction; ownership/permission to publish must be confirmed |
| M2 | financial risk scoring/policy | included as shared policy code/data; ownership review required |
| M3 | ML screening/calibration | included (initial model and code) |
| M4 | routing/fusion | included |
| M5 | **this work**: Agent investigation, Opt2 context engineering, dual output, continual-learning V2 | included |
| M6 | business evaluation | only key result CSVs/docs included; full M6 ZIP is not duplicated |

If any M1–M4/MCP material is not cleared for public release, mark it private or replace it with a data-generation recipe; do not publish team-owned material without permission.

## 3. Repository structure

```text
M1/7_Member1_Final_Handoff/     synthetic data, S1–S8 policy, generator, results
M2/shared_M1_policy/            financial policy/rules
M3_v2_DELIVERY/                 initial ML model, encoder, calibration, thresholds
M3_score_v3/                    D-model artefacts used by feedback code
M4/                             routing/fusion code
MCP/                            five-tool MCP server/schema (DB is external)
M5/                             Agent, tools, prompts, Opt2, feedback, validation
M5/official_results/official_1001/   1,191 frozen Agent JSONs, candidates, score contexts, predictions
M5/official_datasets/           D1/D2/D3 data + hist.db (restored from Release asset)
M5/m3_score_followup/routes_v1/ D1 route inputs required by learn.py
M5/grayzone_learning/           V0/V1/V2 development code, prompts, configs
M6_Key_Results/                 FP/FN, Original/G0, final metrics, equal-budget summary
results/                        Excel, 15 charts, slides
docs/                           three cases, dual output, S1–S8, limitations
03_AGENT_TECHNICAL_DOCUMENTATION/
04_GITHUB_GUIDE/
release_assets/                 D1-D3 data + MCP history ZIPs + SHA256 (included in repo)
```

## 4. Python and dependencies

Tested with **Python 3.12.10 (Windows 64-bit)**:

```text
numpy==2.5.2
pandas==3.0.5
scikit-learn==1.9.1
lightgbm==4.7.0
matplotlib==3.11.2
openpyxl==3.1.5
python-pptx==1.0.2
requests==2.34.2
pytest==9.1.1
scipy==1.18.1
```

`requirements.txt` is provided. M3’s frozen build used slightly different pins; use a clean virtual environment for strict reproduction.

## 5. Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No API key is needed for offline tests or ML reproduction. For optional online Agent runs:

```bash
copy .env.example .env
# edit .env with your own key; never commit .env
```

## 6. Data and S1–S8

The repository includes M1 synthetic data, M3 models, and the large D1/D2/D3/MCP assets as ordinary repository files in `release_assets/` (both are below GitHub 100 MB per-file limit):

1. Extract `release_assets/F5510_External_D1_D2_D3_Data.zip` at the repository root → restores `M5/official_datasets/new_d1`, `new_d2`, `new_d3`.
2. Extract `release_assets/F5510_MCP_History.zip` at the repository root → restores `MCP/data/bank_history.sqlite3` and manifests.
3. Verify SHA256 from `release_assets/RELEASE_ASSETS_SHA256.csv`.

No separate Release download is required; one repository clone is sufficient.

Official S1–S8 definitions are in `M1/7_Member1_Final_Handoff/README.md` §4.2 and `code/policy_v1.2/rules.py`:

- S1 amount deviation
- S2 short-window anomaly
- S3 beneficiary relationship
- S4 device/session
- S5 fund flow
- S6 cross-border path
- S7 induced payment
- S8 profile deviation

`scenario_truth` is offline evaluation only; it is not Agent input.

## 7. End-to-end flow

```text
transaction → M2 financial rules + M3 LightGBM/calibration → PASS / REVIEW_HUMAN / REVIEW_AGENT
REVIEW_AGENT → five MCP tools (recent, beneficiary, device, velocity, amount deviation)
→ structured evidence/evidence IDs → Legacy V1 + Opt2 compression/dedupe
→ LLM structured assessment → Python evidence/safety gate
→ Structured Safety Verdict + Research Reference Label
→ human review advisory → simulated feedback → G1/G2/G3 R1/R2
```

The Agent uses `deepseek-flash`, temperature 0.0, top_p 1.0, max_tokens 1600, and config hash `9cda27d4…` for the formal 1,191 runs.

## 8. Model definitions

- **Original_ML**: base ML comparator; frozen D3 predictions.
- **G0**: financial-feature-enhanced, frozen initial ML (no new feedback).
- **G1**: traditional human feedback only.
- **G2**: AI-reference-assisted human feedback (uses `reference_label`, not structured verdict).
- **G3**: grey-zone Oracle reference group; not an all-transaction Ground-Truth override; PASS/mandatory review mapping corresponds to the other groups.

## 9. Formal scale and results

- Formal Agent: **1,191** investigations (D1 588 + D2 603), 5,955 tool calls.
- Formal ML: **390 logical models** (30 G1 + 270 G2 + 30 G3 + 60 ablation; G1 30 reused), 27 parameter combinations × 5 seeds, main 80/70/10, fixed review budget **715**.
- D3: 6,000 transactions, 197 fraud; ML evaluation only, no full D3 Agent investigation.
- Agent accuracy **54.41%** overall / **71.84%** conditional is **Reference Label Accuracy**, not strict Safety Verdict accuracy.
- G2 does not stably beat G1; see `docs/Final_Results_Summary_CN_EN.md`.

Key outputs:

- `results/F5510_V2_Research_Data.xlsx` — 16 sheets
- `results/Charts/` — 15 charts
- `results/Slides/F5510_V2_Key_Data.pptx` — existing deck
- `results/M5_Agent_Evidence_Addendum.pptx` — two Agent slides
- `M6_Key_Results/` — FP/FN, Original/G0, final metrics
- `M5/bank_continual_learning_v2/FINAL_VALIDATION.json` — 390/390, 715 budget

## 10. Three supplementary cases

`M5/Agent_Decision_Demo_Cases/` and `docs/F5510_Agent_Decision_Demo_Cases.zip`:

- A `v1p2-s20261212-e00071151`: FRAUD / FRAUD
- B `v1p2-s20261212-e00068021`: Structured UNCERTAIN / Reference NORMAL
- C `v1p2-s20261211-e00071940`: Structured UNCERTAIN / Reference NORMAL

Six API requests and 15 tool calls were consumed when these were generated; **do not re-run** them for official evaluation. They are `Supplementary Demonstration Cases — Not Part of Official Evaluation`.

## 11. Dual output

- `Structured Safety Verdict`: `M5/m5_agent.py` `InvestigationAgent._final()`.
- `Research Reference Label`: `M5/grayzone_learning/runner.py` `reference()`.
- `reference()` uses `model_verdict` and permits `insufficient_verified_exclusionary_evidence` to preserve the raw label; therefore `supports_pass` / `inconclusive` / `NORMAL` is possible.
- G2 reads `reference_label` (NORMAL=0, FRAUD=1); UNCERTAIN/FAILED are not explicit AI advice.
- Historical 1,191 JSONs do not retain structured verdict/override/cited IDs; strict Safety Verdict accuracy and historical degradation counts cannot be recovered.
- `behavior_statistics = NOT_IN_ORIGINAL_CONTEXT`; tool-level velocity/amount statistics remain real evidence.

## 12. Reproduction

### A. No-API offline tests (no model weights required)

```bash
python -B M5/test_decline_gate.py
python -B M5/test_m5.py
python -B M5/test_verification_evidence.py
python -B M5/test_sqlite_mcp.py
```

`test_sqlite_mcp.py` requires the MCP history Release asset. Do not assume all tests pass until run in your environment.

### B. No-API formal research reproduction (requires data; no 390-model attachment)

```bash
python -B M5/bank_continual_learning_v2/bcl_v2.py --g1-only
python -B M5/bank_continual_learning_v2/bcl_v2.py --main-only --resume
python -B M5/bank_continual_learning_v2/bcl_v2.py --ablation-only --resume
```

This retrains G1/G2/G3 and ablation models from data and frozen Agent labels. It is expensive and was **not run** in this packaging step.

Model-dependent validation (optional):

```bash
python -B M5/bank_continual_learning_v2/verify_models.py --g1-only
python -B M5/bank_continual_learning_v2/final_validation.py
```

These require the 390 trained model tree and may require the M3/M6 ZIP layout; the 390 model weights are **not included** in this repository. Treat them as `OPTIONAL_MODEL_ATTACHMENT`; do not claim they were run.

### C. Optional online Agent investigation (requires your API key)

```bash
python -B M5/d_final_feedback/investigate.py --round 1 --agent v1 --token-opt opt2 --v1-profile legacy --limit 1
```

This calls the LLM. Online output may differ from the frozen 1,191 records. Do not use it to overwrite formal results.

### D. View existing results (no training/API)

Open:

- `results/F5510_V2_Research_Data.xlsx`
- `results/Charts/`
- `results/Slides/`
- `docs/Agent_Evidence_and_Decision_Analysis/`
- `M5/Agent_Decision_Demo_Cases/`

## 13. Research limitations

- Simulated human review and simulated label QA; not real bank employee data or a deployed system.
- AI advice is not payment authorization; human review remains required.
- E1 tools cannot prove fraud exclusion; Python can downgrade a `supports_pass`.
- D3 has no full Agent investigation.
- Historical structured verdict/override/cited IDs are absent.
- M1–M4/MCP ownership and synthetic-data publication permission must be confirmed before public release.
- The two data ZIPs are included in `release_assets/` and are below the 100 MB per-file limit; one repository clone is sufficient.

## 14. Security

Never commit `.env`, API keys, Authorization headers, caches, or team-private data. See `04_GITHUB_GUIDE/03_GitHub_Do_Not_Upload.md`.
