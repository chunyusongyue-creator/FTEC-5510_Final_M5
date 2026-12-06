#!/usr/bin/env python3
"""Prepare a new, fixed-seed M3 holdout without evaluation or training."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

SEED = 20261203
DEFAULT_BUNDLE = Path('/Users/mac/Desktop/5510/5510 final/最终版/7_Member1_Final_Handoff')
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'data' / 'holdout'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hashes(root, lock, keys):
    verified = {}
    for name in keys:
        expected = lock['sha256'][name]
        actual = sha256(root / name)
        if actual != expected:
            raise ValueError(f'冻结文件hash不匹配，停止：{name}')
        verified[name] = actual
    return verified


def prepare(bundle=DEFAULT_BUNDLE, output=DEFAULT_OUTPUT):
    bundle = Path(bundle).resolve()
    output = Path(output).resolve()
    snapshot = bundle / 'code' / 'generator_snapshot'
    policy = bundle / 'code' / 'policy_v1.2'
    generator_lock = json.loads((snapshot / 'FREEZE.json').read_text(encoding='utf-8'))
    policy_lock = json.loads((policy / 'FREEZE.json').read_text(encoding='utf-8'))
    generator_hashes = verify_hashes(snapshot, generator_lock, generator_lock['sha256'])
    policy_hashes = verify_hashes(policy, policy_lock, policy_lock['sha256'])
    # Verify the frozen v1.2 policy/data binding, not merely its source files.
    manifest_path = bundle / 'code' / 'provenance' / 'FORMAL_DATA_MANIFEST.json'
    if sha256(manifest_path) != policy_lock['formal_data_manifest_sha256']:
        raise ValueError('原正式数据manifest hash不匹配，停止。')

    config_path = snapshot / 'config' / 'default.json'
    config_hash = sha256(config_path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    policy_config_path = policy / 'config.json'
    policy_config = json.loads(policy_config_path.read_text(encoding='utf-8'))
    decision_config = dict(config)
    decision_config['rules'] = policy_config['rules']
    decision_config['policy_version'] = policy_config['policy_version']
    if SEED in generator_lock.get('prior_experiment_seeds', []) or SEED == generator_lock.get('new_formal_seed'):
        raise ValueError('预先指定seed与已记录seed冲突。')
    config['seed'] = SEED

    if output.exists():
        raise FileExistsError(f'holdout输出已存在；拒绝覆盖或重抽：{output}')
    if not output.parent.is_dir():
        raise FileNotFoundError(f'输出父目录不存在：{output.parent}')

    # Generate/features come from the verified snapshot; decisions use the separately frozen v1.2 policy.
    sys.path.insert(0, str(snapshot / 'src'))
    from payment_risk.generator import generate
    from payment_risk.features import build_features
    from payment_risk.io import write_csv, write_json
    policy_namespace = {'__name__': 'm3_v2_frozen_policy_v1_2'}
    exec(compile((policy / 'rules.py').read_bytes(), str(policy / 'rules.py'), 'exec'), policy_namespace)
    evaluate = policy_namespace['evaluate']

    temp = output.parent / f'.{output.name}.preparing-{SEED}'
    if temp.exists():
        raise FileExistsError(f'准备目录已存在；需人工核查后再运行：{temp}')
    temp.mkdir()
    try:
        accounts, beneficiaries, devices, events, labels = generate(config)
        initial, enriched, provenance = build_features(accounts, beneficiaries, devices, events, config)
        for name, rows in [('accounts', accounts), ('beneficiaries', beneficiaries),
                           ('devices', devices), ('raw_events', events),
                           ('feature_provenance', provenance)]:
            write_csv(temp / 'history' / f'{name}.csv', rows)
        for split in ['train', 'validation', 'test']:
            base = [row for row in initial if row['split'] == split]
            context = [row for row in enriched if row['split'] == split]
            destination = temp / 'data' / split
            write_csv(destination / 'base_features.csv', base)
            write_csv(destination / 'context_features.csv', context)
            label_destination = temp / ('sealed_labels/test' if split == 'test' else f'data/{split}')
            write_csv(label_destination / 'labels.csv',
                      [labels[row['transaction_id']] for row in base])
            if split in {'train', 'test'}:
                decisions = []
                for row in base:
                    result = evaluate(row, decision_config)
                    decisions.append({
                        'transaction_id': row['transaction_id'],
                        'total_score': result['total_score'],
                        'missing_reasons': ';'.join(result['missing_reasons']),
                        'action': result['action'],
                    })
                write_csv(temp / 'results' / split / 'A_v1.2_initial_decisions.csv', decisions)
        write_json(temp / 'config_used.json', config)
        write_json(temp / 'decision_config_used.json', decision_config)
        inputs = {
            'generator_snapshot_files': generator_hashes,
            'config_default_json_sha256': config_hash,
            'policy_v1_2_files': policy_hashes,
            'formal_data_manifest_sha256': sha256(manifest_path),
        }
        write_json(temp / 'PREPARATION_MANIFEST.json', {
            'purpose': 'independent synthetic holdout preparation only',
            'seed': SEED,
            'generator_version': generator_lock['generator_version'],
            'policy_version': policy_lock['policy_version'],
            'config_changes_from_frozen': ['seed'],
            'inputs_sha256': inputs,
            'generator_seed_changed_only': True,
            'training_performed': False,
            'frozen_rule_decisions_generated': True,
            'performance_evaluation_or_metrics_performed': False,
            'test_performance_viewed_or_summarized': False,
            'test_labels_location': 'sealed_labels/test/labels.csv',
            'separation_notice': 'Directory separation is workflow hygiene, not access control or encryption.',
            'python': sys.version,
            'platform': platform.platform(),
            'output_sha256': {str(path.relative_to(temp)): sha256(path)
                              for path in sorted(temp.rglob('*')) if path.is_file()},
        })
        # Atomic rename prevents a partly-prepared output from looking complete.
        temp.rename(output)
        refresh_frozen_decisions(bundle, output)
    except Exception:
        shutil.rmtree(temp)
        raise
    print(f'Holdout prepared at {output}; seed={SEED}. No training or performance evaluation performed.')
    return output


def refresh_frozen_decisions(bundle=DEFAULT_BUNDLE, output=DEFAULT_OUTPUT):
    """Recompute frozen v1.2 rule rows only; never read labels or calculate metrics."""
    bundle = Path(bundle).resolve()
    output = Path(output).resolve()
    policy = bundle / 'code' / 'policy_v1.2'
    lock = json.loads((policy / 'FREEZE.json').read_text(encoding='utf-8'))
    policy_hashes = verify_hashes(policy, lock, lock['sha256'])
    base_config = json.loads((output / 'config_used.json').read_text(encoding='utf-8'))
    policy_config = json.loads((policy / 'config.json').read_text(encoding='utf-8'))
    decision_config = dict(base_config)
    decision_config['rules'] = policy_config['rules']
    decision_config['policy_version'] = policy_config['policy_version']
    namespace = {'__name__': 'm3_v2_frozen_policy_v1_2'}
    exec(compile((policy / 'rules.py').read_bytes(), str(policy / 'rules.py'), 'exec'), namespace)
    evaluate = namespace['evaluate']

    sys.path.insert(0, str((bundle / 'code' / 'generator_snapshot' / 'src')))
    from payment_risk.io import write_csv, write_json
    refreshed = {}
    for split in ('train', 'test'):
        source = output / 'data' / split / 'base_features.csv'
        destination = output / 'results' / split / 'A_v1.2_initial_decisions.csv'
        from payment_risk.scenario_audit import load_csv
        rows = load_csv(source)
        decisions = []
        for row in rows:
            result = evaluate(row, decision_config)
            decisions.append({'transaction_id': row['transaction_id'],
                              'total_score': result['total_score'],
                              'missing_reasons': ';'.join(result['missing_reasons']),
                              'action': result['action']})
        write_csv(destination, decisions)
        refreshed[str(destination.relative_to(output))] = sha256(destination)

    manifest_path = output / 'PREPARATION_MANIFEST.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['policy_version'] = policy_config['policy_version']
    manifest['policy_application'] = {
        'implementation': 'original code/policy_v1.2/rules.py',
        'implementation_sha256': policy_hashes['rules.py'],
        'config': 'original code/policy_v1.2/config.json rules and policy_version applied to decision-only config',
        'config_sha256': policy_hashes['config.json'],
        'feature_config_unchanged': True,
        'decision_config_changes': ['policy_version', 'rules'],
        'decision_files_recomputed': sorted(refreshed),
        'labels_read_or_joined': False,
        'metrics_calculated': False,
    }
    manifest['test_labels_location'] = 'sealed_labels/test/labels.csv'
    manifest['output_sha256'] = {str(path.relative_to(output)): sha256(path)
                                 for path in sorted(output.rglob('*'))
                                 if path.is_file() and path != manifest_path}
    write_json(manifest_path, manifest)
    print('Frozen Rule v1.2 train/test decisions refreshed; labels and performance metrics were not accessed.')
    return refreshed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() != DEFAULT_OUTPUT.resolve():
        parser.error('为保持固定交付位置，不支持更改 --output。')
    prepare(args.bundle, args.output)
