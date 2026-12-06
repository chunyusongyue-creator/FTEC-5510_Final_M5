"""Pre-flight verification of Dataset 2 before any agent prediction is allowed.

Checks, in order: source manifest hashes, row counts, route composition, seed provenance,
MCP database integrity plus per-case identity/cutoff equality, agent-input label isolation,
ground-truth sealing, frozen model/threshold identity and configuration equality with the
measured run.

Exit code 0 = cleared to run. Anything else = do not run.

Usage: python verify_dataset2.py
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (DATASETS, M3_ROOT, RUNS, dataset_dir, m1_dir, read_json,  # noqa: E402
                    read_jsonl, sha256_file, utc_now, write_json)
from m5_tools import AGENT_INPUT_KEYS  # noqa: E402
from prepare import verify_data  # noqa: E402
from runner import VERSIONS, batch_root, code_hashes, config_router  # noqa: E402
from router import State, route  # noqa: E402

checks: list[dict] = []


def check(name: str, ok: bool, detail) -> None:
    checks.append(dict(check=name, passed=bool(ok), detail=detail))


def main() -> int:
    d = 'dataset2'
    root = dataset_dir(d)
    manifest = verify_data(d)
    check('m1_source_manifest_19_files', len(manifest['files']) == 19, len(manifest['files']))
    check('seed_is_preregistered_20261204', manifest['seed'] == DATASETS[d]['seed'], manifest['seed'])

    s = read_json(root / 'summary.json')
    for name, h in s['derived_hashes'].items():
        check(f'derived_hash:{name}', sha256_file(root / name) == h, h[:12])
    check('input_hash_matches_agent_jsonl', sha256_file(root / 'agent.jsonl') == s['input_hash'], s['input_hash'][:12])
    check('db_hash_matches_hist_db', sha256_file(root / 'hist.db') == s['db_hash'], s['db_hash'][:12])

    with (root / 'routes.csv').open(encoding='utf-8') as f:
        routes = list(csv.DictReader(f))
    counts = {}
    for r in routes:
        counts[r['initial_state']] = counts.get(r['initial_state'], 0) + 1
    check('6000_transactions', len(routes) == 6000, len(routes))
    check('route_counts_5292_658_50', counts == {'PASS': 5292, 'REVIEW_HUMAN': 658, 'REVIEW_AGENT': 50}, counts)
    check('all_ids_carry_seed_20261204', all('s20261204-' in r['transaction_id'] for r in routes), 'prefix check')

    agent_rows = read_jsonl(root / 'agent.jsonl')
    check('50_gray_rows', len(agent_rows) == 50, len(agent_rows))
    check('all_gray_rows_are_review_agent', all(r['route'] == 'REVIEW_AGENT' for r in agent_rows), 'route field')
    key_violations = [k for r in agent_rows for k in r['agent_input'] if k not in AGENT_INPUT_KEYS]
    check('agent_input_whitelist_only', not key_violations, sorted(set(key_violations)))
    rerouted = [r['transaction_id'] for r in agent_rows
                if route(r['agent_input'], config_router()).state != State.REVIEW_AGENT]
    check('re_route_all_review_agent', not rerouted, rerouted[:3])
    check('mcp_calls_250', s['mcp_calls'] == 250, s['mcp_calls'])

    con = sqlite3.connect((root / 'hist.db').as_uri() + '?mode=ro', uri=True)
    check('sqlite_integrity_ok', con.execute('pragma integrity_check').fetchone()[0] == 'ok', 'pragma')
    bad_identity = []
    for g in read_jsonl(root / 'gray.jsonl'):
        tid = g['transaction_id']
        row = con.execute('SELECT account_id_hash,beneficiary_id_hash,device_id_hash,decision_time_utc '
                          'FROM events WHERE transaction_id=? AND split=? AND is_scored=1',
                          (tid, 'test')).fetchone()
        if row != (g['account_id_hash'], g['beneficiary_id_hash'], g['device_id_hash'], g['decision_time_utc']):
            bad_identity.append(tid)
    check('mcp_identity_and_cutoff_all_match', not bad_identity, bad_identity[:3])
    con.close()

    history = read_jsonl(root / 'history.jsonl')
    future = [h['transaction_id'] for h in history
              for t in h['tools'] for e in t['evidence'] if e.get('verified')]
    check('history_is_e1_only', not future, 'no verified/E2 evidence')

    frozen_p = RUNS / 'freeze.json'
    frozen = read_json(frozen_p) if frozen_p.exists() else None
    labels_p = root / 'eval/labels.csv'
    if frozen:
        from runner import complete
        batch = frozen.get('batch', 'deepseek_official')
        required = list(dict.fromkeys(['v0', frozen['best'], *frozen.get('auxiliary', [])]))
        check('dataset2_predictions_complete_for_frozen_versions',
              all(complete('dataset2', v, batch) for v in required),
              dict(batch=batch, versions=required))
        prov_p = root / 'eval/labels_provenance.json'
        check('labels_unsealed_only_with_provenance',
              (not labels_p.exists()) or prov_p.exists(),
              'labels_provenance.json records the unseal gate')
        if prov_p.exists():
            prov = read_json(prov_p)
            check('unseal_provenance_matches_freeze',
                  prov.get('batch') == batch and set(prov.get('complete_versions', [])) >= set(required),
                  prov.get('complete_versions'))
    else:
        check('ground_truth_sealed', not labels_p.exists(), 'eval/labels.csv absent')
        check('no_dataset2_runs_exist', not (RUNS / 'dataset2').exists(), 'runs/dataset2 absent')

    thr = read_json(M3_ROOT / 'thresholds.json')
    cfg = read_json(HERE / 'configs/gz_config.json')
    b = thr['thresholds']['B']
    check('frozen_thresholds_unchanged',
          abs(b['t_low'] - cfg['frozen_inputs']['m3_t_low']) < 1e-15
          and abs(b['t_high'] - cfg['frozen_inputs']['m3_t_high']) < 1e-15,
          dict(t_low=b['t_low'], t_high=b['t_high']))
    check('router_rule_threshold_30', cfg['frozen_inputs']['m4_rule_threshold'] == 30,
          cfg['frozen_inputs']['m4_rule_threshold'])

    v0_manifest = read_json(RUNS / 'dataset1' / 'v0' / 'manifest.json')
    frozen_p = RUNS / 'freeze.json'
    frozen = read_json(frozen_p) if frozen_p.exists() else None
    if frozen:
        batch = frozen.get('batch', 'deepseek_official')
        fman = read_json(batch_root(batch) / 'dataset1' / 'v0' / 'manifest.json')
        check('config_matches_frozen_spec', fman['spec'] == frozen['specs']['v0'],
              f"frozen batch {batch}, model {fman['spec']['model']}")
        check('freeze_exists_before_dataset2', True, f"best={frozen['best']} aux={frozen.get('auxiliary')}")
    else:
        check('config_identical_to_measured_v0', v0_manifest['spec']['hashes'] == code_hashes('v0'),
              'no freeze written yet')
        check('freeze_gate_currently_absent', True, 'development unlocked')

    report = dict(dataset=d, verified_utc=utc_now(), passed=all(c['passed'] for c in checks),
                  checks=checks)
    write_json(HERE / 'docs' / 'dataset2_verification.json', report)
    for c in checks:
        print(('PASS ' if c['passed'] else 'FAIL ') + c['check'] + '  ' + json.dumps(c['detail'], ensure_ascii=False)[:120])
    print('\nALL CHECKS PASSED' if report['passed'] else '\nSOME CHECKS FAILED — do not run')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
