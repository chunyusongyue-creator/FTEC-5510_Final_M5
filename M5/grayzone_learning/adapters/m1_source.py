"""Regenerate a 6,000-transaction holdout from the frozen M1 generator.

The M1 generator/config/policy files are never modified: their SHA-256 values are
checked against ``FREEZE.json`` before use, and the only configuration change is
``seed`` (the change explicitly allowed by the M1 freeze note).

The generated material stays in ``M5/grayzone_learning/data/<dataset>/m1`` and is
consumed by the unchanged ``m5_adapters.assemble_m1_m3`` loader.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from common import (
    M1_ROOT, M1_DATASET_VERSION, M1_POLICY_VERSION, DATASETS, DATA,
    read_json, sha256_file, utc_now, write_json,
)

SNAPSHOT = M1_ROOT / 'code' / 'generator_snapshot'
POLICY = M1_ROOT / 'code' / 'policy_v1.2'
PROVENANCE = M1_ROOT / 'code' / 'provenance'
SPLITS = ('train', 'validation', 'test')


class AdapterError(RuntimeError):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise AdapterError(message)


def verify_frozen() -> dict[str, Any]:
    """Verify the frozen generator/policy hashes and the formal data manifest."""
    generator_lock = read_json(SNAPSHOT / 'FREEZE.json')
    policy_lock = read_json(POLICY / 'FREEZE.json')
    verified = {}
    for name, expected in generator_lock['sha256'].items():
        actual = sha256_file(SNAPSHOT / name)
        _require(actual == expected, f'M1 generator file changed: {name}')
        verified['generator/' + name] = actual
    for name, expected in policy_lock['sha256'].items():
        actual = sha256_file(POLICY / name)
        _require(actual == expected, f'M1 policy file changed: {name}')
        verified['policy/' + name] = actual
    manifest_path = PROVENANCE / 'FORMAL_DATA_MANIFEST.json'
    _require(sha256_file(manifest_path) == policy_lock['formal_data_manifest_sha256'],
             'M1 formal data manifest hash mismatch')
    _require(generator_lock['generator_version'] == M1_DATASET_VERSION,
             'unexpected M1 generator version')
    return {
        'generator_version': generator_lock['generator_version'],
        'policy_version': policy_lock['policy_version'],
        'prior_experiment_seeds': generator_lock.get('prior_experiment_seeds', []),
        'new_formal_seed': generator_lock.get('new_formal_seed'),
        'files_verified': len(verified),
        'hashes': verified,
    }


def _policy_evaluate():
    """Load ``evaluate`` from the frozen Rule Policy v1.2 file, unmodified."""
    namespace = {'__name__': 'm1_frozen_policy_v1_2'}
    code = (POLICY / 'rules.py').read_bytes()
    exec(compile(code, str(POLICY / 'rules.py'), 'exec'), namespace)  # noqa: S102
    return namespace['evaluate']


def _decision_config(snapshot_config: dict, policy_config: dict) -> dict:
    cfg = dict(snapshot_config)
    cfg['rules'] = policy_config['rules']
    cfg['policy_version'] = policy_config['policy_version']
    return cfg


def generate_dataset(dataset_id: str, *, overwrite: bool = False) -> dict[str, Any]:
    """Generate the M1-compatible layout for one dataset id (dataset1/dataset2)."""
    _require(dataset_id in DATASETS, f'unknown dataset: {dataset_id}')
    seed = DATASETS[dataset_id]['seed']
    out = DATA / dataset_id / 'm1'
    manifest_path = out / 'DATASET_MANIFEST.json'
    if manifest_path.is_file() and not overwrite:
        manifest = read_json(manifest_path)
        _require(manifest['seed'] == seed, 'existing dataset seed mismatch')
        return manifest
    if out.exists() and overwrite:
        shutil.rmtree(out)
    frozen = verify_frozen()
    _require(seed not in frozen['prior_experiment_seeds'],
             f'seed {seed} already used as an M1 development experiment seed')

    snapshot_config = read_json(SNAPSHOT / 'config' / 'default.json')
    policy_config = read_json(POLICY / 'config.json')
    config = dict(snapshot_config)
    changed = []
    if config.get('seed') != seed:
        config['seed'] = seed
        changed.append('seed')
    _require(changed in ([], ['seed']), 'only the seed may change')
    decision_config = _decision_config(config, policy_config)

    if str(SNAPSHOT / 'src') not in sys.path:
        sys.path.insert(0, str(SNAPSHOT / 'src'))
    from payment_risk.features import build_features  # noqa: E402
    from payment_risk.generator import generate  # noqa: E402
    from payment_risk.io import write_csv, write_json  # noqa: E402

    accounts, beneficiaries, devices, events, labels = generate(config)
    initial, enriched, provenance = build_features(accounts, beneficiaries, devices, events, config)
    evaluate = _policy_evaluate()

    # NOTE: ``tempfile.mkdtemp`` was replaced by an equivalent explicit unique directory.
    # Under the constrained Windows workspace, directories created by mkdtemp inherit an ACL
    # that denies this process any further write/scan inside them (WinError 5 on the first
    # nested file), which made dataset generation impossible. The semantics are unchanged:
    # a fresh, empty, uniquely named working directory under data/, removed in the finally
    # block below. No M1 file, configuration value or generated byte is affected.
    tmp = Path(DATA) / f'.{dataset_id}-{uuid.uuid4().hex[:12]}'
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        for name, rows in (('accounts', accounts), ('beneficiaries', beneficiaries),
                           ('devices', devices), ('raw_events', events),
                           ('feature_provenance', provenance)):
            write_csv(tmp / 'history' / f'{name}.csv', rows)
        counts = {}
        for split in SPLITS:
            base = [row for row in initial if row['split'] == split]
            context = [row for row in enriched if row['split'] == split]
            write_csv(tmp / 'data' / split / 'base_features.csv', base)
            write_csv(tmp / 'data' / split / 'context_features.csv', context)
            write_csv(tmp / 'data' / split / 'labels.csv',
                      [labels[row['transaction_id']] for row in base])
            counts[split] = len(base)
        # Frozen Rule v1.2 decisions are computed for every split so the frozen
        # router can consume the exact M1 rule action/score for each transaction.
        for split in SPLITS:
            base = [row for row in initial if row['split'] == split]
            decisions = []
            for row in base:
                result = evaluate(row, decision_config)
                decisions.append({
                    'transaction_id': row['transaction_id'],
                    'total_score': result['total_score'],
                    'missing_reasons': ';'.join(result['missing_reasons']),
                    'action': result['action'],
                })
            write_csv(tmp / 'results' / split / 'A_v1.2_initial_decisions.csv', decisions)
        write_json(tmp / 'config_used.json', config)
        write_json(tmp / 'decision_config_used.json', decision_config)
        files = {}
        for path in sorted(tmp.rglob('*')):
            if path.is_file():
                files[path.relative_to(tmp).as_posix()] = sha256_file(path)
        manifest = {
            'dataset_id': dataset_id,
            'role': DATASETS[dataset_id]['role'],
            'seed': seed,
            'created_utc': utc_now(),
            'source': 'frozen M1 generator_snapshot (read-only) + frozen Rule Policy v1.2',
            'generator_version': frozen['generator_version'],
            'policy_version': frozen['policy_version'],
            'config_changes_from_frozen': changed,
            'training_performed': False,
            'm3_scoring_performed': False,
            'evaluation_performed': False,
            'split_counts': counts,
            'labels_location': 'data/<split>/labels.csv (evaluation-only)',
            'files': files,
        }
        write_json(tmp / 'DATASET_MANIFEST.json', manifest)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return read_json(out / 'DATASET_MANIFEST.json')


def load_split(dataset_id: str, split: str = 'test') -> dict[str, dict]:
    """Return ``{transaction_id: {base, context, label, rule}}`` for one split."""
    out = DATA / dataset_id / 'm1'
    _require((out / 'DATASET_MANIFEST.json').is_file(),
             f'{dataset_id} not prepared; run adapters.m1_source.generate_dataset')

    def index(path: Path, key: str = 'transaction_id') -> dict[str, dict]:
        import csv
        rows = {}
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                rows[row[key]] = row
        return rows

    base = index(out / 'data' / split / 'base_features.csv')
    ctx = index(out / 'data' / split / 'context_features.csv')
    labels = index(out / 'data' / split / 'labels.csv')
    rules = index(out / 'results' / split / 'A_v1.2_initial_decisions.csv')
    _require(set(base) == set(ctx) == set(labels) == set(rules),
             f'{dataset_id}/{split} file ID sets differ')
    return {txid: {'base': base[txid], 'context': ctx[txid],
                   'label': labels[txid], 'rule': rules[txid]} for txid in base}


def history_dir(dataset_id: str) -> Path:
    return DATA / dataset_id / 'm1' / 'history'


__all__ = ['verify_frozen', 'generate_dataset', 'load_split', 'history_dir', 'AdapterError']
