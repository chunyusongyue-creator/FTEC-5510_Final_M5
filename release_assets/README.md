# External Release Assets

These ZIPs are included in the repository under `release_assets/` (both are below GitHub's 100 MB per-file limit). Extract them at the repository root.

| File | Bytes | SHA256 | Extract to |
|---|---:|---|---|
| `F5510_External_D1_D2_D3_Data.zip` | 55,745,896 | `6bffd9188a133e15cdc5ae5176ab1e2258ca46e0465cba319ebfefcc9d551522` | repository root → `M5/official_datasets/new_d1|new_d2|new_d3` |
| `F5510_MCP_History.zip` | 17,231,458 | `34d486d30bfec3e633fd40ee1c0665c3b9e7cbd92c1b6af82abd78b37478763c` | repository root → `MCP/data/bank_history.sqlite3` + manifests |

`RELEASE_ASSETS_SHA256.csv` contains the machine-readable list.

**Not provided:** the 390 trained continual-learning model weights. They are intentionally excluded. Reproduce them with `bcl_v2.py` (section B in README) or supply an optional model attachment. `verify_models.py` / `final_validation.py` that require those weights are therefore `OPTIONAL_MODEL_ATTACHMENT` and were not run.
