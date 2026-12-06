"""Token optimisation for the official agent experiments.

Three pieces, all offline-safe:
  * `optimized_plan()`  builds the same investigation state with duplicated payload removed
                        (same facts, sent once per request) and stable key ordering.
  * `usage_record()`    normalises one provider usage block into a full accounting row.
  * cost               loaded from a configurable price table (no hard-coded prices).

Version tags: `opt1` (deduplicated context). The baseline is untouched (`opt0`).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402

VERSION = 'opt1'
BASELINE_VERSION = 'opt0'
EST_CHARS_PER_TOKEN = 3.8
DUP_FIELDS = ('transaction_id', 'transaction', 'p_b', 'total_score')


def load_cost_table() -> dict:
    p = HERE / 'configs' / 'pricing.json'
    if not p.exists():
        return {'status': 'NA', 'note': 'no verified price table; monetary cost not reported'}
    return C.readj(p)


def estimate_tokens(text: str) -> int:
    return int(round(len(text) / EST_CHARS_PER_TOKEN))


def request_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def dedupe_score_context(ctx: dict) -> dict:
    """Keep every fact, drop only what the same request already carries verbatim.

    `transaction` duplicates state['transaction'] (amount/currency/timestamp), and `p_b`
    duplicates its `p`. The remaining extras (country, history count, ids) are not present
    anywhere else, so they move into `context`, not removed.
    """
    t = ctx.get('transaction') or {}
    return {
        'total_score': ctx.get('total_score'),
        'scene_scores': ctx.get('scene_scores'),
        'rule_hits': ctx.get('rule_hits'),
        'interaction_ids': ctx.get('interaction_ids'),
        'interaction_bonus': ctx.get('interaction_bonus'),
        'missing_reasons': ctx.get('missing_reasons'),
        'context': {k: t.get(k) for k in ('country', 'history_txn_count',
                                          'beneficiary_id', 'device_id') if t.get(k) is not None},
    }


def build_state(base_state: dict, ctx: dict, optimized: bool) -> dict:
    """The exact object handed to the planner for one turn."""
    st = dict(base_state)
    st['score_context'] = dedupe_score_context(ctx) if optimized else ctx
    return st


def usage_record(usage: dict | None, *, run_id: str, dataset: str, round_no: int | None,
                 system: str | None, transaction_id: str, agent_version: str,
                 optimization_version: str, stage: str, model: str, provider: str,
                 latency_ms: float, tool_calls: int, status: str, error_type: str | None = None,
                 retry_count: int = 0) -> dict:
    u = usage or {}
    pt = u.get('prompt_tokens')
    ct = u.get('completion_tokens')
    hit = u.get('prompt_cache_hit_tokens')
    miss = u.get('prompt_cache_miss_tokens')
    reasoning = (u.get('completion_tokens_details') or {}).get('reasoning_tokens')
    total = u.get('total_tokens')
    ratio = (hit / pt) if (hit is not None and pt) else None
    return dict(run_id=run_id, dataset=dataset, round=round_no, system=system,
                transaction_id=transaction_id, agent_version=agent_version,
                optimization_version=optimization_version,
                request_id=f'{transaction_id}:{agent_version}:{stage}',
                attempt_id=f'{transaction_id}:{agent_version}:{stage}:{retry_count}',
                model_name=model, provider=provider, request_stage=stage,
                prompt_tokens=pt if pt is not None else 'NA',
                completion_tokens=ct if ct is not None else 'NA',
                reasoning_tokens=reasoning if reasoning is not None else 'NA',
                total_tokens=total if total is not None else 'NA',
                prompt_cache_hit_tokens=hit if hit is not None else 'NA',
                prompt_cache_miss_tokens=miss if miss is not None else 'NA',
                cached_input_ratio=round(ratio, 6) if ratio is not None else 'NA',
                latency_ms=round(latency_ms, 1), tool_calls=tool_calls,
                request_status=status, error_type=error_type, retry_count=retry_count,
                timestamp=C.utc_now() if hasattr(C, 'utc_now') else None)


def summarise(rows: list[dict]) -> dict:
    """Numeric summary; NA rows are excluded from means, never treated as zero."""
    def nums(key):
        return [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    out = {}
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens',
                'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens', 'latency_ms'):
        v = sorted(nums(key))
        if not v:
            out[key] = dict(n=0, mean='NA')
            continue
        pct = lambda q: v[min(len(v) - 1, int(q * (len(v) - 1)))]
        out[key] = dict(n=len(v), mean=round(sum(v) / len(v), 1), median=round(pct(.5), 1),
                        p90=round(pct(.9), 1), p95=round(pct(.95), 1), max=v[-1])
    return out


# ---------------------------------------------------------------- opt2: lossless table packing
def _is_records(obj) -> bool:
    return (isinstance(obj, list) and len(obj) > 1 and all(isinstance(r, dict) for r in obj)
            and len({tuple(r.keys()) for r in obj}) == 1)


def table_pack(obj):
    """Recursively replace lists of same-schema dicts with {columns, rows}; lossless."""
    if _is_records(obj):
        cols = list(obj[0].keys())
        return {'columns': cols, 'rows': [[table_pack(r[c]) for c in cols] for r in obj]}
    if isinstance(obj, dict):
        return {k: table_pack(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [table_pack(v) for v in obj]
    return obj


def table_unpack(obj):
    """Inverse of table_pack; used to prove the representation is lossless."""
    if isinstance(obj, dict) and set(obj) == {'columns', 'rows'} and isinstance(obj['rows'], list):
        return [{c: table_unpack(v) for c, v in zip(obj['columns'], row)} for row in obj['rows']]
    if isinstance(obj, dict):
        return {k: table_unpack(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [table_unpack(v) for v in obj]
    return obj


def pack_observations(observations: list, level: str) -> list:
    """level: opt0 verbatim, opt1 verbatim (dedupe lives in the state builder), opt2 table-packed."""
    if level != 'opt2':
        return observations
    out = []
    for ob in observations:
        ob2 = dict(ob)
        if 'data' in ob2:
            ob2['data'] = table_pack(ob2['data'])
        out.append(ob2)
    return out


def task_turns(state: dict, agent: str, level: str) -> list[tuple[str, dict, int]]:
    """(stage, payload-dict, extra-system-tokens) for each real API turn of one investigation."""
    import m5_llm
    fin = estimate_tokens(m5_llm.FINALIZATION_PROMPT)
    planning = dict(state)
    if level == 'opt2':
        planning['observations'] = pack_observations(state.get('observations', []), 'opt2')
    first = ('plan_1', planning, 0)
    second = ('plan_2', dict(planning), 0)
    final = ('finalize', dict(planning), fin)
    return [first, second, final]
