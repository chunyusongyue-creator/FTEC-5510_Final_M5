"""Read-only error analysis for real grey-zone runs (researcher side only).

Never feeds labels to the agent: this module is imported only by analysis tooling.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DOCS, RUNS, dataset_dir, read_json, read_jsonl, write_json  # noqa: E402


def load(dataset: str, version: str, root: Path | None = None) -> list[dict]:
    base = (root or (RUNS / dataset / version)) / 'rows'
    return [read_json(p) for p in sorted(base.glob('*.json'))]


def truth(dataset: str) -> dict[str, int]:
    p = dataset_dir(dataset) / 'eval/labels.csv'
    with p.open() as f:
        return {r['transaction_id']: int(r['is_fraud_synthetic']) for r in csv.DictReader(f)}


def grey(dataset: str) -> dict[str, dict]:
    return {r['transaction_id']: r for r in read_jsonl(dataset_dir(dataset) / 'gray.jsonl')}


def describe(dataset: str, version: str, rows: list[dict]) -> dict:
    y, g = truth(dataset), grey(dataset)
    out = []
    for r in rows:
        t = r['transaction_id']
        a = r['agent']
        cited = a.get('cited_evidence_ids') or []
        ev = {e.get('field'): e.get('value') for e in a.get('evidence') or []}
        obs = {k: v for k, v in g[t].items() if k in
               ('p_b', 'total_score', 'distance_to_low', 'route_reason', 'rule_hits',
                'amount', 'device_age_days', 'beneficiary_age_days', 'is_first_payee',
                'amount_vs_customer_median', 'limit_proximity', 'txn_count_window',
                'session_risk', 'login_fail_count_1h',
                'ip_country_novel', 'auth_method_novel', 'recent_payee_change',
                'payee_network_risk', 'is_cross_border', 'corridor_novelty',
                'amount_percentile_customer', 'beneficiary_bank_risk', 'category_novelty',
                'time_novelty', 'instruction_urgency', 'payee_name_match_status',
                'history_txn_count', 'retry_count', 'balance_ratio')}
        raw_turn = a['llm_turns'][-1] if a['llm_turns'] else {}
        out.append(dict(
            transaction_id=t, gt='FRAUD' if y[t] else 'NORMAL',
            reference=r['reference_label'], raw=r['raw_label'],
            formal=r['formal_validated_label'], confidence=a.get('confidence'),
            error=a.get('error'), tools=a.get('tool_calls'),
            llm_calls=a.get('model_calls'), latency_ms=a.get('agent_latency_ms'),
            cited=cited, cited_values={k: ev.get(k) for k in
                                       [c.split('.', 1)[-1] for c in cited]},
            p_b=obs.get('p_b'), total_score=obs.get('total_score'),
            route_reason=obs.get('route_reason'), rule_hits=obs.get('rule_hits'),
            observed=obs, raw_answer=(raw_turn.get('raw_content') or '')[:4000],
        ))
    return dict(dataset=dataset, version=version, n=len(out), cases=out)


def summary(d: dict) -> dict:
    c = d['cases']
    conf = Counter((x['gt'], x['reference']) for x in c)
    return dict(n=len(c), confusion={f'{k[0]}->{k[1]}': v for k, v in sorted(conf.items())},
                errors=sum(x['error'] is not None for x in c),
                tool_call_counts=Counter(len(x['tools'] or []) for x in c))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('version')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--root', type=Path, help='alternative run root, e.g. an archived pass')
    ap.add_argument('--show', choices=['all', 'wrong', 'none'], default='none')
    a = ap.parse_args()
    d = describe(a.dataset, a.version, load(a.dataset, a.version, a.root))
    print(json.dumps(summary(d), ensure_ascii=False, indent=2))
    for x in d['cases']:
        if a.show == 'wrong' and x['gt'] == x['reference']:
            continue
        if a.show == 'none':
            continue
        print(json.dumps({k: x[k] for k in ('transaction_id', 'gt', 'reference', 'confidence',
                                           'p_b', 'total_score', 'error', 'tools')}, ensure_ascii=False))
        print('   observed:', json.dumps(x['observed'], ensure_ascii=False)[:800])
        print('   cited:', json.dumps(x['cited_values'], ensure_ascii=False)[:600])
        print('   answer:', x['raw_answer'][:800].replace('\n', ' '))
    if a.out:
        write_json(a.out, d)
    return 0


if __name__ == '__main__':
    sys.exit(main())
