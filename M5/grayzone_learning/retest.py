"""Retest ONLY technical failures, under the identical prompt/model/budget configuration.

Design guarantees
-----------------
1. A row is retested only if `audit_failures` classified it as a *technical* failure with
   `retest_allowed = true`. Judgement errors and deliberate abstentions are refused by
   construction, so this tool cannot be used to re-roll an unfavourable verdict.
2. The configuration is locked: the tool aborts unless the live spec hashes equal the hashes
   recorded in the original run manifest. No prompt, model, temperature, token cap, budget or
   tool set may differ between the original attempt and its retest.
3. Originals are never overwritten. Each retest writes
   `runs/<ds>/<v>/retest/rows/<tid>.json` containing every attempt, the selected attempt and the
   reason for the selection; the original row stays in `runs/<ds>/<v>/rows/`.
4. The protocol is fixed here, before execution: at most MAX_ATTEMPTS attempts per row, each with
   the same 20 s per-transaction budget; the first attempt that yields a conclusion is selected;
   if none do, the retest is recorded as still failed.
5. Provider credit/auth errors abort the whole retest immediately instead of being recorded as
   per-case failures.

Usage
    python retest.py dataset1 v1 --dry-run      # plan only, no API call
    python retest.py dataset1 v1               # execute the retestable rows
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import RUNS, dataset_dir, read_json, read_jsonl, sha256_file, utc_now, write_json  # noqa: E402
from runner import (Planner, code_hashes, config_router, guard_keys, reference,  # noqa: E402
                    records, settings, spec, verdict_label)
from audit_failures import classify  # noqa: E402
from m5_agent import AgentConfig, InvestigationAgent  # noqa: E402
from m5_mcp_client import make_handlers  # noqa: E402
from m5_tools import DEFAULT_TOOLS, ToolRegistry  # noqa: E402
from router import State, fuse, route  # noqa: E402

MAX_ATTEMPTS = 2
PROTOCOL = {
    'version': 'RETEST-PROTOCOL-1',
    'scope': 'technical failures only (audit_failures.classify: technical and retest_allowed)',
    'max_attempts_per_row': MAX_ATTEMPTS,
    'selection_rule': 'first attempt that returns a usable conclusion with cited evidence; '
                      'otherwise the row stays a recorded technical failure',
    'configuration': 'identical to the original run manifest (prompt, model, temperature, '
                     'top_p, max_tokens, budgets, tool whitelist); enforced by hash equality',
    'excluded': 'judgement errors, deliberate inconclusive verdicts, and rows that already produced '
                'a decisive conclusion are never retested',
}


def retestable(dataset: str, version: str) -> list[dict]:
    rows = records(dataset, version)
    out = []
    for row in rows:
        c = classify(row)
        if c['technical'] and c['retest_allowed']:
            out.append(dict(transaction_id=row['transaction_id'], category=c['category'],
                            error=str(row['agent'].get('error') or '')[:160],
                            rationale=c['rationale']))
    return out


def assert_config_unchanged(dataset: str, version: str) -> dict:
    manifest = read_json(RUNS / dataset / version / 'manifest.json')
    live = spec(version, manifest['spec']['endpoint'], manifest['spec']['model'])
    if live != manifest['spec']:
        raise SystemExit('REFUSED: live configuration differs from the measured run '
                         '(prompt/model/params/budgets changed). A retest must reuse the exact '
                         'original configuration; a changed configuration is a new experiment.')
    if manifest['input_hash'] != sha256_file(dataset_dir(dataset) / 'agent.jsonl'):
        raise SystemExit('REFUSED: input file changed since the measured run')
    return manifest


def preflight_auth(key: str, base: str) -> None:
    """Cheapest possible check that the resolved credential can actually serve a request.

    Stops immediately with an actionable message instead of burning the retest budget on
    identical rejections. ``.env`` in this project contains two DEEPSEEK_API_KEY lines; only one
    of them authenticates against api.deepseek.com, so this check also reports which one was used
    (by suffix only, never the key itself).
    """
    import requests
    url = base.rstrip('/') + '/chat/completions'
    try:
        r = requests.post(url, json={'model': 'deepseek-flash', 'max_tokens': 8,
                                     'messages': [{'role': 'user', 'content': 'reply ok'}]},
                          headers={'Authorization': 'Bearer ' + key}, timeout=30)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f'BLOCKED: cannot reach {base} ({type(exc).__name__}). No retest performed.') from None
    if r.status_code == 200:
        print(f'preflight: credential ****{key[-4:]} accepted')
        return
    code = ''
    try:
        code = str(r.json().get('error', {}).get('code', ''))
    except Exception:  # noqa: BLE001
        pass
    hint = (' - the active DEEPSEEK_API_KEY line in .env is rejected; export M5_LLM_API_KEY with '
            'the credential that authenticates (see docs/api_availability_latest.json)'
            if r.status_code in (401, 403) else
            ' - top up the account before retesting')
    raise SystemExit(f'BLOCKED: credential ****{key[-4:]} returned HTTP {r.status_code} {code}{hint}. '
                     'No retest performed; originals untouched.')


def run_attempt(planner: Planner, agent_row: dict) -> dict:
    root = Path(agent_row['_root'])
    tid = agent_row['transaction_id']
    trace = []
    handlers = make_handlers(root / 'hist.db', split='test')

    def wrap(name):
        def call(context):
            if context.get('transaction_id') != tid:
                raise ValueError('Tool target mismatch')
            payload = handlers[name](context)
            guard_keys(payload)
            trace.append(dict(tool=name, payload=payload))
            return payload
        return call

    reg = ToolRegistry(handlers={k: wrap(k) for k in DEFAULT_TOOLS})
    agent = InvestigationAgent(planner, reg, AgentConfig(max_steps=3, max_tool_calls=5,
                                                         latency_budget_ms=planner.spec['latency_budget_ms']))
    answer = agent.investigate(agent_row['agent_input'])
    return dict(agent=answer, tool_trace=trace, retries=planner.transport_retries)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=['dataset1', 'dataset2'])
    ap.add_argument('version', choices=['v0', 'v1', 'v2'])
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)

    manifest = assert_config_unchanged(a.dataset, a.version)
    plan = retestable(a.dataset, a.version)
    print(json.dumps({'dataset': a.dataset, 'version': a.version,
                      'config_locked_to_manifest': True,
                      'prompt_hashes': {k: v[:12] for k, v in manifest['spec']['hashes'].items()},
                      'retestable_rows': len(plan), 'plan': plan}, indent=2, ensure_ascii=False))
    if a.dry_run or not plan:
        print('DRY RUN: nothing executed, no API call made.' if a.dry_run else 'Nothing to retest.')
        return 0

    key, base, model = settings()
    preflight_auth(key, base)
    sp = manifest['spec']
    root = dataset_dir(a.dataset)
    outdir = RUNS / a.dataset / a.version / 'retest'
    (outdir / 'rows').mkdir(parents=True, exist_ok=True)
    write_json(outdir / 'protocol.json', dict(PROTOCOL, dataset=a.dataset, version=a.version,
                                              started=utc_now(), spec=sp))
    by_id = {r['transaction_id']: r for r in read_jsonl(root / 'agent.jsonl')}
    d = route(by_id[plan[0]['transaction_id']]['agent_input'], config_router())
    for item in plan:
        tid = item['transaction_id']
        target = outdir / 'rows' / f'{tid}.json'
        if target.exists():
            print(f'{tid}: already retested, skipping')
            continue
        item_row = dict(by_id[tid], _root=str(root))
        attempts = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            planner = Planner(key, sp)
            try:
                res = run_attempt(planner, item_row)
                ans = res['agent']
                ref = reference(ans)
                attempts.append(dict(attempt=attempt, recorded_at=utc_now(),
                                     reference_label=ref,
                                     raw_label=verdict_label(ans.get('model_verdict')),
                                     error=ans.get('error'),
                                     model_calls=ans['model_calls'],
                                     tool_calls=ans['tool_calls'],
                                     latency_ms=ans['agent_latency_ms'],
                                     usage=[t.get('usage') for t in ans['llm_turns']],
                                     agent=ans, tool_trace=res['tool_trace'],
                                     transport_retries=res['retries']))
            except Exception as exc:  # noqa: BLE001
                attempts.append(dict(attempt=attempt, recorded_at=utc_now(), error=repr(exc),
                                     reference_label='UNCERTAIN'))
            err = str(attempts[-1].get('error') or '')
            if re.search(r'HTTP (401|402|403)', err):
                write_json(outdir / 'rows' / f'{tid}.json',
                           dict(transaction_id=tid, dataset=a.dataset, version=a.version,
                                original_category=item['category'], attempts=attempts,
                                selected_attempt=None, outcome='ABORTED_PROVIDER_CREDIT',
                                protocol=PROTOCOL['version']))
                raise SystemExit(f'BLOCKED: provider rejected the request ({err}). '
                                 'Retest aborted; originals untouched.')
            if attempts[-1].get('reference_label') in ('FRAUD', 'NORMAL') and not err:
                break
            time.sleep(0.5)
        selected = next((x['attempt'] for x in attempts
                         if x.get('reference_label') in ('FRAUD', 'NORMAL') and not x.get('error')),
                        None)
        write_json(outdir / 'rows' / f'{tid}.json', dict(
            transaction_id=tid, dataset=a.dataset, version=a.version,
            original_category=item['category'], original_error=item['error'],
            attempts=attempts, selected_attempt=selected,
            outcome=('CONCLUDED' if selected else 'STILL_FAILED'),
            selection_reason=('first attempt producing a decisive advisory with cited evidence'
                              if selected else 'no attempt produced a usable conclusion'),
            protocol=PROTOCOL['version'], recorded_at=utc_now()))
        print(f'{tid}: {attempts[-1].get("reference_label")} '
              f'(attempts={len(attempts)}, selected={selected})', flush=True)
    write_json(outdir / 'manifest.json', dict(dataset=a.dataset, version=a.version,
                                              completed=utc_now(), protocol=PROTOCOL,
                                              spec=sp, rows=len(plan)))
    print('Retest complete. Originals preserved; run evaluation.py to combine.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
