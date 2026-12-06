# M3 v2 integration report

## What was integrated

`prepare.py` consumes the frozen delivery exactly as shipped. Nothing in `M3_v2_DELIVERY` was
modified (verified by hash), and the model was not retrained.

| Element | Source | Use |
|---|---|---|
| `delivery.py` `validate_input()` / `features()` / `score_frame()` | `M3_v2_DELIVERY` | canonical feature build and scoring |
| `model/booster.txt` (LightGBM) | `M3_v2_DELIVERY` | raw score **and** native `pred_contrib` |
| `model/encoder.json` | `M3_v2_DELIVERY` | categorical expansion; also supplies feature names for contributions |
| `thresholds.json` (`thresholds.B`, `approved_controls`) | `M3_v2_DELIVERY` | router configuration, T_low / T_high |
| `MANIFEST.json` (70 hashes) | `M3_v2_DELIVERY` | delivery-integrity check |

The adapter is loaded by file path (`importlib`) rather than installed, so M3's own
`vendor_m5` path manipulation never leaks into this process.

## Probability semantics used

Two numbers are kept strictly separate in every row and every workbook:

* `raw_probability` — the model's uncalibrated output;
* `p_b` — the **calibrated enhanced probability** actually used by the router
  (`delivery.score_frame(...).p_b`).

`p_bplus` is **not** used or invented anywhere: it is a post-decision field and is in the
forbidden-key list for agent input. No calibrated-probability contribution is reported; the
feature-contribution column is explicitly raw-logit.

## Router consumption

`M5/router.py` (frozen copy of the M4 policy) is called with
`RouterConfig(**thresholds.B, approved_controls=…)`. Routing decisions are reproduced, not
re-invented: Dataset 1's 6 000 routes and probabilities match
`fixtures/holdout/expected_routes.csv` and `probs.csv` exactly (`max |Δp_b| < 1e-12`), and the
`REVIEW_AGENT` id set is re-checked inside `runner.validate_inputs` before any LLM call.

## Dataset-1 verification result

```
rows                     6 000
inputs vs fixture        identical (column-by-column)
routes vs fixture        identical, all 6 000
max |p_b − fixture|      0.0  (< 1e-12)
total_score              identical
PASS / HUMAN / AGENT     5 351 / 596 / 53
gray composition         22 fraud, 31 normal
```

## Dataset-2 use of the same frozen model

Same code path, same thresholds, seed 20261204: 5 292 PASS / 658 REVIEW_HUMAN / **50
REVIEW_AGENT**, and 250/250 MCP history queries matched transaction identity and cutoff. There
is no fixture for Dataset 2 by construction, so verification relies on seed provenance, the
19-file source manifest, and the frozen route code path.

## Non-claims

* No `p_bplus`, no synthetic second-stage probability, no retrained calibrator.
* No claim that a LightGBM logit contribution is a causal explanation, and no claim that it is a
  decomposition of the calibrated probability.
