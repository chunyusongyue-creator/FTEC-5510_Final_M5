"""Analyze real all-model experiment logs from Member 5; no placeholder measurements."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def validate(rows):
    required = {'dataset_version', 'run_id', 'model', 'transaction_id', 'account_id_hash', 'y_true', 'action', 'latency_ms'}
    if not rows:
        raise ValueError('没有实验数据；请让 Member 5 填入真实的全量测试日志。')
    if required - set(rows[0]):
        raise ValueError(f'缺少列：{sorted(required - set(rows[0]))}')
    keys, truths, entities, cohort = set(), {}, {}, defaultdict(lambda: defaultdict(set))
    for row in rows:
        if any(row[k] == '' for k in required):
            raise ValueError('必填字段不能为空，latency_ms 必须是真实测量值。')
        if row['action'] not in {'PASS', 'REVIEW', 'DECLINE'} or row['y_true'] not in {'0', '1'}:
            raise ValueError('action 或 y_true 取值不正确。')
        latency = float(row['latency_ms'])
        if not math.isfinite(latency) or latency < 0:
            raise ValueError('延迟必须是非负有限数。')
        key = tuple(row[k] for k in ['dataset_version', 'run_id', 'model', 'transaction_id'])
        if key in keys:
            raise ValueError(f'存在重复交易日志：{key}')
        keys.add(key)
        truth_key = (row['dataset_version'], row['transaction_id'])
        if truth_key in truths and truths[truth_key] != row['y_true']:
            raise ValueError('同一交易在不同模型/运行中标准答案不一致。')
        truths[truth_key] = row['y_true']
        if truth_key in entities and entities[truth_key] != row['account_id_hash']:
            raise ValueError('同一交易在不同模型/运行中的账户标识不一致。')
        entities[truth_key] = row['account_id_hash']
        cohort[(row['dataset_version'], row['run_id'])][row['model']].add(row['transaction_id'])
        for field in ['agent_invoked', 'fallback']:
            if row.get(field, '') not in {'', '0', '1'}:
                raise ValueError(f'{field} 应为0或1，未测量则留空。')
        if row.get('cost', ''):
            if not math.isfinite(float(row['cost'])) or float(row['cost']) < 0:
                raise ValueError('cost 应为非负有限数。')
    for value in cohort.values():
        sets = list(value.values())
        if any(s != sets[0] for s in sets[1:]):
            raise ValueError('同一运行中模型测试交易不一致；必须包含全量测试交易，不能只交 Agent 子集。')


def main():
    import numpy as np
    from scipy.stats import t
    from payment_risk.io import safe_output, write_csv, write_json
    from payment_risk.evaluation import metrics, cluster_bootstrap
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='outputs/team_analysis')
    args = parser.parse_args()
    with Path(args.input).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    validate(rows)
    output = safe_output(args.output)
    groups = defaultdict(list)
    for row in rows:
        groups[(row['dataset_version'], row['run_id'], row['model'])].append(row)
    results = []
    for (dataset, run_id, model), part in sorted(groups.items()):
        y = np.array([int(r['y_true']) for r in part])
        referred = np.array([r['action'] != 'PASS' for r in part])
        latency = np.array([float(r['latency_ms']) for r in part])
        result = {'dataset_version': dataset, 'run_id': run_id, 'model': model, **metrics(y, referred),
                  'latency_mean_ms': float(latency.mean()), 'latency_sd_ms': float(latency.std(ddof=1)) if len(latency) > 1 else None,
                  'latency_p50_ms': float(np.quantile(latency, .5)), 'latency_p95_ms': float(np.quantile(latency, .95)),
                  'latency_p99_ms': float(np.quantile(latency, .99)),
                  'review_only_rate': float(np.mean([r['action'] == 'REVIEW' for r in part])),
                  'decline_rate': float(np.mean([r['action'] == 'DECLINE' for r in part])),
                  'false_decline_rate': float(np.sum((y == 0) & np.array([r['action'] == 'DECLINE' for r in part])) / np.sum(y == 0)) if np.sum(y == 0) else None}
        for field, target in [('agent_invoked', 'agent_invocation_rate'), ('fallback', 'fallback_rate')]:
            result[target] = float(np.mean([int(r[field]) for r in part])) if all(r.get(field, '') != '' for r in part) else None
        result['cost_per_1000'] = sum(float(r['cost']) for r in part) / len(part) * 1000 if all(r.get('cost', '') != '' for r in part) else None
        # Generic metrics.review_rate counts all non-PASS actions; preserve explicit naming here.
        result['referral_or_decline_rate'] = result.pop('review_rate')
        results.append(result)
    write_csv(output / 'run_metrics.csv', results)
    summary = []
    for dataset, model in sorted({(r['dataset_version'], r['model']) for r in results}):
        group = [r for r in results if r['dataset_version'] == dataset and r['model'] == model]
        for metric in results[0]:
            if metric in {'dataset_version', 'model', 'run_id'}:
                continue
            vals = [r[metric] for r in group if r[metric] is not None]
            if not vals:
                continue
            n = len(vals)
            mean = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if n > 1 else None
            margin = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
            summary.append({'dataset_version': dataset, 'model': model, 'metric': metric, 'runs': n, 'mean': mean,
                            'sample_sd': sd, 'ci_low': mean - margin if margin is not None else None,
                            'ci_high': mean + margin if margin is not None else None})
    write_csv(output / 'mean_sd_95ci.csv', summary)
    # Conditional test-sample intervals on the first actual run, with paired model cohorts.
    for dataset in sorted({r['dataset_version'] for r in rows}):
        first_run = sorted({r['run_id'] for r in rows if r['dataset_version'] == dataset})[0]
        selected = [r for r in rows if r['dataset_version'] == dataset and r['run_id'] == first_run]
        names = sorted({r['model'] for r in selected})
        model_rows = {name: sorted([r for r in selected if r['model'] == name], key=lambda r: r['transaction_id']) for name in names}
        reference = model_rows[names[0]]
        confidence = cluster_bootstrap([int(r['y_true']) for r in reference],
                                      {name: [r['action'] != 'PASS' for r in model_rows[name]] for name in names},
                                      [r['account_id_hash'] for r in reference], 1000)
        confidence['scope'] = 'fixed supplied test cohort and first actual run; not independent dataset uncertainty'
        safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in dataset)
        write_json(output / f'bootstrap_{safe_name}.json', confidence)
    write_json(output / 'analysis_scope.json', {'input': str(Path(args.input).resolve()),
               'notes': ['Repeated-run t intervals require genuinely independent run variation; identical reruns do not create new evidence.',
                         'Percentiles are calculated per run, then summarized across runs.',
                         'No throughput is inferred without elapsed experiment duration/concurrency logs.',
                         'Cost currency and latency boundaries must be specified by Member 5.',
                         'Missing optional measurements remain null, never fabricated as zero.']})
    print(f'分析完成：{output}')


if __name__ == '__main__':
    main()
