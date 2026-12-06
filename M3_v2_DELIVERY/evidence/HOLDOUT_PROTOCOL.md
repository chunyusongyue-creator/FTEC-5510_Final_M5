# M3 v2 Holdout Preparation Protocol

## Frozen choices

- Holdout seed: `20261203`, fixed before generation and not selected by observed outcomes.
- Generator: the original verified `member1-v1.2` snapshot at `5510 final/最终版/7_Member1_Final_Handoff/code/generator_snapshot`.
- Policy/data contract: original frozen `teammate-v1.2-final`; its policy files and formal-data manifest are hash-checked before generation. This preparation does not change the policy.
- Configuration: byte-identical frozen default configuration except `seed`; the default config SHA256 is recorded in `data/holdout/PREPARATION_MANIFEST.json`.
- Scope: generate independent entities, event history, initial/enriched features, provenance, and labels using the original generator and feature reconstruction only. No model evaluation, metric calculation, quality report, hyperparameter selection, or training is run. Frozen Rule v1.2 inputs are computed without labels, using the explicit policy_v1.2 implementation and decision configuration; policy_application in the manifest records their hashes.

## Run

From `/Users/mac/Desktop/5510`:

```bash
python3 M3_v2/scripts/prepare_holdout.py
```

The script validates every hash listed in the generator snapshot and v1.2 policy freeze, plus the formal data manifest binding. It has a fixed output at `M3_v2/data/holdout`; it refuses to overwrite an existing output. The output is first written to a temporary sibling and renamed into place only after preparation completes. To reproduce, archive/remove the existing holdout under the project's controlled procedures and rerun the exact command; this script itself will not delete it.

## Layout and label handling

- `data/train/` and `data/validation/`: base features, context features, and matching labels for development/calibration.
- `data/test/`: test base/context features; no test labels alongside feature files.
- `sealed_labels/test/labels.csv`: test answers, segregated from feature folders. This is a workflow boundary only, not encryption or access control. Do not open, join, summarize, or use these labels until `frozen_selection.json` exists and the parent evaluation process is authorized.
- `results/train/A_v1.2_initial_decisions.csv` and `results/test/A_v1.2_initial_decisions.csv`: frozen Rule v1.2 per-row score, missing reasons, and action; generated without joining labels or calculating performance metrics.
- `history/`: generated account, beneficiary, device, event, and feature-provenance records.
- `config_used.json`: exact generation configuration.
- `PREPARATION_MANIFEST.json`: input source hashes, seed, preparation claims, runtime, and output-file hashes (excluding the manifest itself).

Do not inspect new holdout performance or train against any holdout split during preparation. The preparation manifest intentionally contains no outcome metrics or class/scenario counts. Frozen Rule v1.2 decisions are exported as input artifacts for the downstream experiment, not compared with labels in this preparation step.

## Feature-availability metadata finding

No generator change is required for availability times. The original generator emits `context_available_at_utc` and `warning_available_at_utc` per event, and `build_features` uses those times to mask late customer context from Initial while preserving it in Enriched. It also exports `feature_provenance.csv` with per-transaction availability/evidence timestamps. Preserve the Initial-vs-Enriched distinction downstream; the enriched view is not an Initial-time input.

## Interpretation and limitations

This is an independently seeded synthetic sample from the same frozen simulator, not a new real-world cohort or external validation. Changing only the seed does not establish robustness to distribution shift, generator misspecification, deployment data quality, or operational latency. Directory separation is not cryptographic protection. No training or performance evaluation is part of this preparation step.
