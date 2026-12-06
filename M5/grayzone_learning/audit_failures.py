"""Classify every recorded outcome per transaction and version, and emit the failure audit.

Rules (fixed before looking at any retest outcome):

* A transaction is a TECHNICAL FAILURE only when no usable agent conclusion was produced
  because the harness, transport, provider or the agent's own output contract failed.
* A wrong verdict on a completed investigation is a JUDGEMENT ERROR, never a technical
  failure, and is never retested.
* A deliberate ``inconclusive`` with no error is an ABSTENTION, not a failure, and is never
  retested: retesting it would mean re-rolling the model until it commits.

Output: docs/failure_audit.csv (one row per failed transaction/version) plus a JSON summary.
"""
from __future__ import annotations

import csv
import glob
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import DOCS, dataset_dir, read_json, read_jsonl, write_json  # noqa: E402
from runner import VERSIONS  # noqa: E402

# Ordered: first matching pattern wins. (category, retest_allowed, rationale)
RULES: list[tuple[str, str, bool, str]] = [
    ('provider_outage_402', r'HTTP 402', True,
     'Account credit exhausted; the request never reached the model. Safe to retest once funded.'),
    ('provider_outage_429', r'HTTP 429', True,
     'Rate limited by the provider; no model decision was produced.'),
    ('provider_auth_401_403', r'HTTP (401|403)', False,
     'Credential/permission problem. Retesting without fixing configuration would just repeat it.'),
    ('provider_5xx', r'HTTP 5\d\d', True, 'Provider server error; no model decision was produced.'),
    ('connection_error', r'ConnectionError', True, 'TCP/TLS connection dropped before a response.'),
    ('connection_reset', r'ConnectionReset|ConnectionAborted', True, 'Connection reset by the peer.'),
    ('api_timeout', r'TimeoutError|ReadTimeout|ConnectTimeout', True,
     'The 20 s latency budget expired before an answer; no conclusion exists.'),
    ('transport_corruption', r'Corrupt response body', True,
     'HTTP body was truncated by the caller-side deadline and was not parseable JSON.'),
    ('token_truncation', r'truncated by max_tokens', True,
     'The answer hit the max_tokens cap before closing the JSON object.'),
    ('json_contract_failure', r'Invalid JSON content', True,
     'Model replied with text that is not a JSON object; no conclusion exists.'),
    ('tool_contract_failure', r'duplicate or unauthorized tool|did not provide tools|unknown action', True,
     "The agent requested a tool outside the enabled whitelist (no verification tools in this run). "
     'No conclusion exists; the prompt is not changed for the retest.'),
    ('evidence_validation_failure', r'hallucinated evidence ID', True,
     'The final answer cited an evidence id that was never observed and was rejected by the guard. '
     'No conclusion exists.'),
    ('counter_evidence_schema_failure', r'Invalid counter-evidence|missing-information schema', True,
     'V2-only schema guard rejected the final answer; no conclusion exists.'),
]


def classify(row: dict) -> dict:
    a = row['agent']
    err = str(a.get('error') or '')
    verdict = a.get('model_verdict')
    reference = row['reference_label']
    if not err:
        if reference == 'UNCERTAIN':
            return dict(category='agent_abstention', technical=False, retest_allowed=False,
                        reached_model=True, has_conclusion=False,
                        rationale='Deliberate inconclusive verdict with cited evidence; a legitimate '
                                  'research outcome, not a failure. Retesting would re-roll until the '
                                  'model commits and would bias recall upward.')
        return dict(category='completed_judgement', technical=False, retest_allowed=False,
                    reached_model=True, has_conclusion=True,
                    rationale='Investigation completed and produced a decisive advisory.')
    for name, pattern, allowed, why in RULES:
        if re.search(pattern, err):
            return dict(category=name, technical=True, retest_allowed=allowed,
                        reached_model=bool(a.get('model_calls')) and name not in
                        {'provider_outage_402', 'provider_outage_429', 'provider_auth_401_403',
                         'provider_5xx', 'connection_error', 'connection_reset'},
                        has_conclusion=False, rationale=why)
    return dict(category='unclassified_technical', technical=True, retest_allowed=False,
                reached_model=bool(a.get('model_calls')), has_conclusion=False,
                rationale='Not in the pre-declared taxonomy; left for manual review.')


def is_correct(row: dict, truth: dict[str, int]) -> bool:
    expected = 'FRAUD' if truth[row['transaction_id']] else 'NORMAL'
    return row['reference_label'] == expected


def main() -> int:
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'dataset1'
    truth = {r['transaction_id']: int(r['is_fraud_synthetic'])
             for r in csv.DictReader((dataset_dir(dataset) / 'eval/labels.csv').open(encoding='utf-8'))}
    gray = {r['transaction_id']: r for r in read_jsonl(dataset_dir(dataset) / 'gray.jsonl')}
    out, summary = [], {}
    for v in VERSIONS:
        rows = [read_json(p) for p in sorted(glob.glob(str(runs_rows(dataset, v))))]
        if not rows:
            continue
        cats: dict[str, int] = {}
        for row in rows:
            c = classify(row)
            cats[c['category']] = cats.get(c['category'], 0) + 1
            if c['category'] == 'completed_judgement':
                continue
            tid = row['transaction_id']
            out.append(dict(
                dataset=dataset, transaction_id=tid, version=v,
                ground_truth='FRAUD' if truth[tid] else 'NORMAL',
                category=c['category'], technical_failure=c['technical'],
                retest_allowed=c['retest_allowed'], reached_model=c['reached_model'],
                has_conclusion=c['has_conclusion'],
                error_text=str(row['agent'].get('error') or '')[:200],
                model_calls=row['agent']['model_calls'],
                tool_calls=len(row['agent']['tool_calls']),
                latency_ms=row['agent']['agent_latency_ms'],
                finalize_outcome=row['agent'].get('finalize_outcome'),
                recorded_verdict=row['reference_label'],
                p_b=gray[tid]['p_b'], route_reason=gray[tid]['route_reason'],
                rationale=c['rationale'],
            ))
        summary[v] = dict(rows=len(rows), categories=cats,
                          technical=sum(c['technical'] for c in
                                        [classify(r) for r in rows]),
                          retestable=sum(c['retest_allowed'] for c in
                                         [classify(r) for r in rows]),
                          judgement_errors=sum(1 for r in rows
                                               if not r['agent'].get('error')
                                               and r['reference_label'] != 'UNCERTAIN'
                                               and not is_correct(r, truth)),
                          abstentions=cats.get('agent_abstention', 0))
    path = DOCS / 'failure_audit.csv'
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    write_json(DOCS / 'failure_audit.json', dict(dataset=dataset, summary=summary, rows=out))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('audit rows written:', len(out), '->', path)
    return 0


def runs_rows(dataset: str, version: str) -> Path:
    return HERE / 'runs' / dataset / version / 'rows' / '*.json'


if __name__ == '__main__':
    sys.exit(main())
