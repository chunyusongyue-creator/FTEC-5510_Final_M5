# GitHub — DO NOT Upload

- `.env`, `.env.*` with real values
- `M5/.env`, root `.env`, any file containing `DEEPSEEK_API_KEY`, `M5_LLM_API_KEY`, `Authorization: Bearer`, `sk-...`
- Raw LLM request/response logs containing headers or credentials
- `.pytest_cache/`, `__pycache__/`, `.tmp_pip*/`, `.wheels/`, virtual environments
- Large historical delivery ZIPs duplicated in the repo
- `99_HISTORY_ARCHIVE/` (local archive only)
- Unauthorized real bank/customer data
- Team members' original materials without permission: `M1/`, `M2/`, `M3_score_v3/`, `M4/`, `Team_materials/` (review ownership first)
- Model weights/datasets beyond GitHub limits without LFS/Release
- Any `.mcp.json` that contains credentials

## Before publishing

1. Run a secret scan for `sk-`, `Bearer`, `DEEPSEEK_API_KEY`, `M5_LLM_API_KEY`.
2. Remove `__pycache__`, `.pytest_cache`, `.tmp_pip*`, `.wheels`.
3. Confirm team ownership/licensing for M1–M4 and MCP.
4. Replace `.env` with `.env.example` containing only placeholders.
