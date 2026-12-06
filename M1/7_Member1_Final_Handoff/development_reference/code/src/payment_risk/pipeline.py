"""One-command generation, quality gates, models, analyses and artifact export."""
import copy
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from .generator import generate
from .features import build_features
from .rules import evaluate
from .evaluation import metrics, cluster_bootstrap, repeat_summary
from .quality import inspect_data
from .models import train_controls
from .reporting import write_results
from .tools import InvestigationTools
from .documentation import export_documentation
from .scenario_audit import audit
from .io import ROOT, write_csv, write_json, digest


def run(config, output, skip_models=False):
    output = Path(output)
    data, results = output / 'data', output / 'results'
    data.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    write_json(output / 'config_used.json', config)
    print('1/6 生成账户、历史、场景与独立标签…', flush=True)
    accounts, beneficiaries, devices, events, labels = generate(config)
    print(f'  {len(events)} 条事件，{len(labels)} 笔待评分交易', flush=True)
    print('2/6 按决策时点计算特征…', flush=True)
    initial, enriched, provenance = build_features(accounts, beneficiaries, devices, events, config)
    for name, rows in [('accounts', accounts), ('beneficiaries', beneficiaries), ('devices', devices),
                       ('raw_events', events), ('features_initial', initial), ('features_enriched', enriched),
                       ('labels', list(labels.values())), ('feature_provenance', provenance)]:
        write_csv(data / f'{name}.csv', rows)
    for split in ['train', 'validation', 'test']:
        subset = [r for r in initial if r['split'] == split]
        subset_context = [r for r in enriched if r['split'] == split]
        write_csv(data / split / 'base_features.csv', subset)
        write_csv(data / split / 'context_features.csv', subset_context)
        write_csv(data / split / 'labels.csv', [labels[r['transaction_id']] for r in subset])
    print('3/6 运行数据质量与防泄漏检查…', flush=True)
    quality = inspect_data(accounts, beneficiaries, devices, events, initial, enriched, labels, provenance, config, results)
    print('4/6 执行规则基线及阈值敏感性…', flush=True)
    rule_outputs, rule_metrics, rule_primary = {}, {}, {}
    for name, rows in [('A_initial', initial), ('A_enriched', enriched)]:
        decisions = [evaluate(r, config) for r in rows]
        rule_outputs[name] = decisions
        with (results / f'{name}_rule_traces.jsonl').open('w', encoding='utf-8') as file:
            for d in decisions:
                file.write(json.dumps(d, ensure_ascii=False) + '\n')
        write_csv(results / f'{name}_decisions.csv', [
            {'transaction_id': d['transaction_id'], 'total_score': d['total_score'], 'action': d['action'],
             **d['scene_scores'], 'interaction_ids': ';'.join(d['interaction_ids']),
             'rule_ids': ';'.join(h['rule_id'] for h in d['rule_hits']),
             'missing_reasons': ';'.join(d['missing_reasons']), 'policy_version': d['policy_version']} for d in decisions])
        chosen = [(r, d) for r, d in zip(rows, decisions) if r['split'] == 'test']
        y = [labels[r['transaction_id']]['is_fraud_synthetic'] for r, _ in chosen]
        predicted = [d['action'] != 'PASS' for _, d in chosen]
        rule_primary[name] = predicted
        rule_metrics[name] = metrics(y, predicted, [d['total_score'] / 100 for _, d in chosen])
    write_json(results / 'rule_metrics.json', rule_metrics)
    audit(enriched, labels, rule_outputs['A_enriched'], results, config['dataset_version'])
    export_documentation(initial, enriched, labels, rule_outputs['A_initial'], output / 'dictionary')
    sensitivity = []
    # Policy exploration on validation ONLY. Test performance of the original policy remains frozen.
    for threshold in [10, 20, 30, 40, 50, 60, 80, 100]:
        for missing_policy in ['review_critical', 'score_only']:
            for bonus in [0, 10]:
                y, pred = [], []
                for row, d in zip(initial, rule_outputs['A_initial']):
                    if row['split'] != 'validation':
                        continue
                    total = min(config['rules']['global_cap'], sum(d['scene_scores'].values()) + (bonus if d['interaction_ids'] else 0))
                    pred.append(total >= threshold or (bool(d['missing_reasons']) and missing_policy == 'review_critical'))
                    y.append(labels[row['transaction_id']]['is_fraud_synthetic'])
                sensitivity.append({'review_threshold': threshold, 'missing_policy': missing_policy, 'interaction_bonus': bonus,
                                    'split': 'validation', **metrics(y, pred)})
    write_csv(results / 'rule_sensitivity_validation.csv', sensitivity)
    # Actual tool responses from an existing S7 case; no LLM or made-up timing.
    demo_id = next((r['transaction_id'] for r in initial if labels[r['transaction_id']]['scenario_truth'] == 'S7'), initial[0]['transaction_id'])
    tools = InvestigationTools(events, initial, enriched)
    row = tools.initial[demo_id]
    write_json(results / 'tool_response_example.json', {
        'transaction_id': demo_id, 'initial_time': row['decision_time_utc'],
        'recent_transactions': tools.recent_transactions(row['account_id_hash'], row['decision_time_utc']),
        'beneficiary_history': tools.beneficiary_history(demo_id), 'device_history': tools.device_history(demo_id),
        'flow_context': tools.flow_context(demo_id),
        'customer_interaction_initial': tools.customer_interaction(demo_id, row['decision_time_utc']),
        'customer_interaction_after_query': tools.customer_interaction(demo_id, tools.enriched[demo_id]['evidence_time_utc'])})
    primary = None
    if not skip_models:
        print('5/6 训练基础 ML 与 B+（同一算法、不同信息）…', flush=True)
        primary, runs = train_controls(initial, enriched, labels, config, results)
        print('6/6 账户分组置信区间、错误分析与图表…', flush=True)
        test_rows = primary['B']['rows']
        y = [labels[r['transaction_id']]['is_fraud_synthetic'] for r in test_rows]
        predictions = {**rule_primary, **{name: value['predicted'] for name, value in primary.items()}}
        confidence = cluster_bootstrap(y, predictions, [r['account_id_hash'] for r in test_rows], config['bootstrap_repetitions'], config['seed'])
        write_json(results / 'bootstrap_confidence.json', confidence)
        write_results(results, initial, labels, primary, rule_metrics, confidence, config, quality)
    manifest = {'dataset_version': config['dataset_version'], 'policy_version': config['policy_version'],
                'seed': config['seed'], 'config': config, 'python': sys.version, 'platform': platform.platform(),
                'scored_transactions': len(initial), 'raw_events': len(events), 'account_count': len(accounts),
                'split_counts': dict(Counter(r['split'] for r in initial)),
                'fraud_counts': dict(Counter(labels[r['transaction_id']]['is_fraud_synthetic'] for r in initial)),
                'split_protocol': 'disjoint entities and funding motifs, chronological evaluation periods; each entity has its own earlier unlabeled history',
                'label_protocol': 'latent mechanism before observable events; labels stored separately; no rule threshold assigns fraud truth',
                'action_truth': 'UNSPECIFIED: not inferred from fraud; group policy needed',
                'gray_zone_truth': 'UNSPECIFIED: model uncertainty is not an independently observed truth',
                'data_sha256': {str(p.relative_to(output)): digest(p) for p in sorted(data.rglob('*.csv'))},
                'code_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'src').rglob('*.py'))},
                'entrypoint_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sorted(ROOT.glob('*.py'))},
                'source_document_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'references').glob('*')) if p.is_file()},
                'run_note': 'output CSV file byte order is deterministic for the same config and source; runtime timings are not deterministic'}
    try:
        from importlib.metadata import version
        manifest['packages'] = {p: version(p) for p in ['numpy', 'scikit-learn', 'matplotlib', 'scipy']}
    except ImportError:
        pass
    write_json(output / 'DATASET_MANIFEST.json', manifest)
    print(f'完成：{output}', flush=True)
    return primary, rule_metrics


def repeat(config, output, dataset_seeds):
    rows = []
    for seed in dataset_seeds:
        cfg = copy.deepcopy(config)
        cfg['seed'] = seed
        cfg['model_seeds'] = [config['model_seeds'][0]]
        cfg['bootstrap_repetitions'] = min(config['bootstrap_repetitions'], 300)
        primary, rules = run(cfg, Path(output) / f'dataset_seed_{seed}')
        for name, value in primary.items():
            rows.append({'dataset_seed': seed, 'model': name, **value['metrics']})
        for name, value in rules.items():
            rows.append({'dataset_seed': seed, 'model': name, **value})
    keys = sorted(set().union(*(r.keys() for r in rows)))
    write_csv(Path(output) / 'independent_dataset_run_metrics.csv', [{k: r.get(k) for k in keys} for r in rows])
    write_csv(Path(output) / 'independent_dataset_summary.csv', repeat_summary(rows))
    write_json(Path(output) / 'repeat_protocol.json', {'dataset_seeds': dataset_seeds, 'model_seeds': [config['model_seeds'][0]],
               'scope': 'independent synthetic datasets under one parameterized simulator; t-interval on run mean, not production uncertainty'})
    return rows
