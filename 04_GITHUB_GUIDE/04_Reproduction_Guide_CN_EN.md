# Reproduction Guide (CN/EN)

Run from project root. **Do not run online Agent commands unless you intend to call the LLM API.** Exact formal results require the frozen data/models/Agent records.

## A. Offline engineering reproduction (no API)

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib openpyxl python-pptx requests
python -B M5/bank_continual_learning_v2/validate.py --pre
python -B M5/bank_continual_learning_v2/verify_models.py --g1-only
python -B M5/bank_continual_learning_v2/recompute_metrics.py
python -B M5/bank_continual_learning_v2/final_validation.py
```

Expected: validation checks PASS; 390/390 logical models; 715 budget; no API calls. Requires `M5/bank_continual_learning_v2/models/` and results/inputs. If those are absent, tests cannot reproduce formal numbers.

## B. Formal ML/continual-learning reproduction (no API)

Use a **copy** of the project, never overwrite formal outputs:

```bash
python -B M5/bank_continual_learning_v2/bcl_v2.py --g1-only
python -B M5/bank_continual_learning_v2/bcl_v2.py --main-only --resume
python -B M5/bank_continual_learning_v2/bcl_v2.py --ablation-only --resume
```

Requires M1 synthetic data, M3 initial model, fixed seeds, `gz_config`/thresholds. Expected: 30 G1, 270 G2, 30 G3, 60 ablation logical models; 715 fixed review budget. This is expensive; not run in this organization task.

## C. Online Agent reproduction (API required)

Create `.env` with placeholders (never commit):

```text
DEEPSEEK_API_KEY=<your-key>
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

Then one transaction:

```bash
python -B M5/d_final_feedback/investigate.py --round 1 --agent v1 --token-opt opt2 --v1-profile legacy --limit 1
```

- This calls the LLM; only run if authorized.
- Online output may differ from frozen 1,191 records.
- The formal run used `deepseek-flash`, temperature 0.0, top_p 1.0, max_tokens 1600, config hash `9cda27d4…`.
- Never claim exact reproducibility of historical LLM outputs.

## D. Three supplementary cases

Use the saved records in `M5/Agent_Decision_Demo_Cases/` or the ZIP; do not re-call the API. The runner requires the API if re-executed; the analysis itself is offline.
