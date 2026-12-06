# Data audit — both datasets, as actually built

## Sources and invariants

| Item | Dataset 1 | Dataset 2 |
|---|---|---|
| Seed | 20261203 | **20261204** (pre-registered) |
| Role | development / optimisation | independent test (never used for tuning) |
| Generator | frozen M1 snapshot, seed-only change, `FREEZE.json` re-verified (18 entries) | same |
| M1 source files | 19, all SHA-256 verified against `DATASET_MANIFEST.json` | 19, all verified |
| M3 model | `M3-V2-INITIAL-1`, 70 frozen hashes, no retraining, no threshold change | same |
| Router | M4 rules unchanged: T_low 0.1700167392413466, T_high 1.0, 30-point rule threshold, cold-start ≥20 history, missing-field and control checks | same |
| Transactions | 6 000 | 6 000 |
| PASS | 5 351 | 5 292 |
| REVIEW_HUMAN | 596 | 658 |
| REVIEW_AGENT (gray) | **53** | **50** |
| Gray share | 0.88% | 0.83% |
| Composition | 22 fraud / 31 normal | sealed (not read) |
| Fixture parity | byte-identical to `fixtures/holdout` (inputs, routes, `p_b`, `total_score`) | not applicable (new draw) |

Dataset 1 is not merely "same seed": `prepare.py` asserts the 6 000 input rows equal the frozen
M3 fixtures column-by-column, and that every route and probability matches, before anything
else runs. Dataset 2 has no fixture to match by construction; instead it is verified by seed
(`s20261204-` prefix in every transaction id), by the manifest hash of all 19 source files, and
by the route distribution being produced by the same frozen code path.

## Artifacts per dataset (`data/<dataset>/`)

| File | Content | Label risk |
|---|---|---|
| `m1/**` | regenerated M1 holdout (train/validation/test + history) with 19-file manifest | contains `labels.csv` under `data/test/`, used **only** by the evaluation loader |
| `routes.csv` | 6 000 rows: route state, step, reason, `p_b`, `total_score`, rule action | no fraud label |
| `gray.jsonl` | 53 / 50 gray-zone rows: all observed fields, rule sub-scores, rule hits, raw + calibrated probability, thresholds, distance to T_low, route reason, top-8 raw-logit contributions | no fraud label |
| `rules.jsonl` | per-rule score detail for every gray-zone case | no fraud label |
| `agent.jsonl` | **the only agent input**: transaction id, amount, currency, device/beneficiary ids, timestamp, `p`, `total_score`, missing/cold flags, empty tool context | verified label-free by key whitelist |
| `history.jsonl` | the five E1 tool outputs for each gray case, at the decision cutoff | E1 only, `verified=false` |
| `hist.db` + `.manifest.json` | independent read-only SQLite built from that dataset's own history | no truth tables (checked) |
| `summary.json` | counts, hashes of every derived artifact, fixture-parity flag | counts only |
| `eval/labels.csv` | Dataset 1 only; **absent for Dataset 2** until predictions are complete | evaluation-only |

## MCP / history verification

Dataset 1: 53 targets × 5 tools = **265 queries, all succeeded**; every response's `as_of_utc`
equals the transaction's decision time; every returned event timestamp is strictly earlier; all
evidence is `E1` / `verified=false`. Identity check per case: the SQLite event row's account,
beneficiary, device and decision time must equal the gray-zone row's, so an id collision could
not silently join the wrong history.

Dataset 2: same procedure, **50 targets × 5 = 250 queries, all succeeded**, DB hash
`3a6370f1…` recorded in its `summary.json`.

## Probability attribution

The ML explanation column uses native LightGBM `pred_contrib` (raw logit contributions), not
SHAP, not a calibrated-probability decomposition and not a causal claim. Each gray row stores
the top 8 absolute contributions with feature names taken from the encoder's own column
expansion.

## Deliberate limitations

* The synthetic generator's fraud mechanism is never read by the agent, and no feature that
  encodes the generator's internal scenario is exposed.
* History is simulated; the report labels it E1 everywhere and never calls it bank-verified.
* Dataset-2 composition (fraud/normal split) is intentionally unknown: reporting it would
  require reading sealed labels.
