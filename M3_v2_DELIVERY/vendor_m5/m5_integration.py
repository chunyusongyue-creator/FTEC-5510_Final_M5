"""Full E2E adapter: inject EXISTING Member 1 / Member 3 functions, no duplicate ML/rules.

Expected callables:
  feature_fn(row) -> dict of features (M1)
  rule_fn(row_plus_features) -> dict including total_score / flags (M1)
  calibrated_score_fn(row_plus_features_and_rules) -> dict including p,
        is_calibrated=True and calibration_provenance (M3)

These three callbacks execute on each transaction, measured as a single E2E path.
Do not instantiate a new LightGBM or modify M3 calibration in M5 code.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Callable, Mapping


@dataclass
class UpstreamChain:
    feature_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    rule_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    calibrated_score_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]

    def __call__(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        combined = dict(raw)
        times = {}
        for name, fn in [('feature', self.feature_fn), ('rule', self.rule_fn),
                         ('ml', self.calibrated_score_fn)]:
            t = perf_counter_ns()
            result = fn(combined)
            elapsed = round((perf_counter_ns() - t) / 1e6, 3)
            if not isinstance(result, Mapping):
                raise ValueError(f'{name} callback returned non-dict')
            combined.update(result)
            times[f'{name}_latency_ms'] = elapsed
        return {'row': combined, 'stage_latencies_ms': times}
