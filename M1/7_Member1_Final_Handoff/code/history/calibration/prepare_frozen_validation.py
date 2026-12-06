"""Prepare fresh frozen-config data; evaluate original policy on validation only.

No test scoring, threshold search, model training, or automatic policy changes.
"""
import argparse
import copy
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FREEZE = ROOT / 'frozen/v1.2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_freeze():
    lock = json.loads((FREEZE / 'FREEZE.json').read_text())
    for name, expected in lock['sha256'].items():
        if sha(FREEZE / name) != expected:
            raise ValueError(f'冻结文件发生变化，停止运行：{name}')
    return lock


def formal_config(config, seed):
    if seed in {5510, 5511, 5512}:
        raise ValueError('请选择未用于开发/重复实验的新seed。')
    result = copy.deepcopy(config)
    result['seed'] = seed
    return result


def evaluate_validation(rows, labels, config, evaluator):
    # Fail closed: even accidentally passing a test/train row must not score it.
    if not rows or any(r.get('split') != 'validation' for r in rows):
        raise ValueError('本阶段只能评估validation，禁止传入train/test。')
    if {r['transaction_id'] for r in rows} != set(labels):
        raise ValueError('仅允许与验证付款逐笔对应的答案。')
    return [evaluator(row, config) for row in rows]


def prepare(seed):
    lock = verify_freeze()
    # Import the saved snapshot, never the mutable working-tree package.
    sys.path.insert(0, str(FREEZE / 'src'))
    from payment_risk.generator import generate
    from payment_risk.features import build_features
    from payment_risk.quality import inspect_data
    from payment_risk.rules import evaluate
    from payment_risk.evaluation import metrics
    from payment_risk.scenario_audit import audit
    from payment_risk.io import write_csv, write_json

    config = formal_config(json.loads((FREEZE / 'config/default.json').read_text()), seed)
    output = ROOT / f'outputs/formal_seed_{seed}'
    if output.exists():
        raise FileExistsError(f'已有输出，不覆盖也不重新抽数据：{output}')
    output.mkdir(parents=True)
    # The sealed directory is a workflow boundary, not encryption/access control.
    sealed = output / 'sealed_do_not_use_for_calibration'
    review = output / 'validation_review'
    write_json(output / 'config_used.json', config)
    print('生成冻结设置下的新数据；本阶段只计算validation规则结果…', flush=True)
    accounts, payees, devices, events, labels = generate(config)
    initial, enriched, provenance = build_features(accounts, payees, devices, events, config)
    for name, rows in [('accounts', accounts), ('beneficiaries', payees), ('devices', devices),
                       ('raw_events', events), ('feature_provenance', provenance)]:
        write_csv(sealed / 'history' / f'{name}.csv', rows)
    for split in ['train', 'validation', 'test']:
        base = [r for r in initial if r['split'] == split]
        context = [r for r in enriched if r['split'] == split]
        destination = review / 'data' if split == 'validation' else sealed / split
        write_csv(destination / 'base_features.csv', base)
        write_csv(destination / 'context_features.csv', context)
        write_csv(destination / 'labels.csv', [labels[r['transaction_id']] for r in base])
    # Whole-dataset checks are mechanical integrity checks, not rule evaluation.
    # Their per-test class/scenario breakdown stays sealed and is not summarized.
    quality = inspect_data(accounts, payees, devices, events, initial, enriched,
                           labels, provenance, config, sealed / 'integrity_checks')
    write_json(review / 'results/data_integrity.json', {
        'all_passed': quality['all_passed'], 'checks': quality['checks'],
        'note': 'Mechanical integrity only; test rule outcomes were not calculated.'})
    validation_ids = {r['transaction_id'] for r in initial if r['split'] == 'validation'}
    val_labels = {key: labels[key] for key in validation_ids}
    summary, scene_rows, errors = [], [], []
    for name, all_rows in [('A_initial', initial), ('A_enriched', enriched)]:
        rows = [r for r in all_rows if r['split'] == 'validation']
        decisions = evaluate_validation(rows, val_labels, config, evaluate)
        traces = review / f'results/{name}_rule_traces.jsonl'
        traces.parent.mkdir(parents=True, exist_ok=True)
        traces.write_text(''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in decisions))
        exported = []
        for row, d in zip(rows, decisions):
            truth = val_labels[row['transaction_id']]['is_fraud_synthetic']
            item = {'transaction_id': d['transaction_id'], 'split': 'validation',
                    'scenario_for_audit_only': val_labels[row['transaction_id']]['scenario_truth'],
                    'truth_for_audit_only': truth, 'total_score': d['total_score'],
                    'action': d['action'], **d['scene_scores'],
                    'rule_ids': ';'.join(h['rule_id'] for h in d['rule_hits']),
                    'interaction_ids': ';'.join(d['interaction_ids']),
                    'missing_reasons': ';'.join(d['missing_reasons']),
                    'policy_version': d['policy_version']}
            exported.append(item)
            if bool(truth) != (d['action'] != 'PASS'):
                errors.append({'method': name, 'error': 'missed_fraud' if truth else 'normal_sent_to_review', **item})
        write_csv(review / f'results/{name}_decisions.csv', exported)
        y = [val_labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows]
        pred = [d['action'] != 'PASS' for d in decisions]
        summary.append({'method': name, 'split': 'validation',
                        **metrics(y, pred, [d['total_score'] / 100 for d in decisions])})
        for scene in ['NONE'] + [f'S{i}' for i in range(1, 9)]:
            indices = [i for i, r in enumerate(rows) if val_labels[r['transaction_id']]['scenario_truth'] == scene]
            scene_rows.append({'method': name, 'scenario': scene, 'split': 'validation',
                               **metrics([y[i] for i in indices], [pred[i] for i in indices])})
        if name == 'A_enriched':
            audit(rows, val_labels, decisions, review / 'results', config['dataset_version'])
    # audit()'s old sample filename is test-only: omit the empty file here.
    (review / 'results/round2_review_sample_NOT_MODEL_INPUT.csv').unlink()
    write_csv(review / 'results/rule_summary_validation.csv', summary)
    write_csv(review / 'results/scenario_results_validation.csv', scene_rows)
    write_csv(review / 'results/error_cases_validation.csv', errors)
    manifest = {'dataset_version': config['dataset_version'], 'seed': seed,
                'status': 'generator/config frozen; original rules; calibration not started',
                'source_freeze': lock, 'config': config,
                'config_changes_from_frozen': ['seed'],
                'evaluation_split': 'validation', 'test_rule_evaluation_performed': False,
                'test_held_for': 'Final evaluation after rule calibration is confirmed and frozen',
                'test_protection': 'Workflow separation, not encryption; excluded from review package',
                'split_counts': dict(Counter(r['split'] for r in initial)),
                'quality_checks_passed': len(quality['checks']),
                'python': sys.version, 'platform': platform.platform(),
                'sha256': {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}}
    write_json(output / 'FORMAL_DATA_MANIFEST.json', manifest)
    write_json(review / 'manifest.json', {k: v for k, v in manifest.items() if k != 'sha256'} | {
        'sha256': {str(p.relative_to(review)): sha(p) for p in sorted(review.rglob('*')) if p.is_file()}})
    lines = ['# 冻结后新数据：原规则验证结果', '',
             f'生成方式版本：v1.2；新seed：{seed}。生成设置仅更换seed，规则保持原Rule-Based Policy v1.1实现。', '',
             '本包供规则调整讨论使用，仅含6,000笔validation付款及原规则结果。seed=5510的旧资料继续作为开发/审核资料。', '',
             '| 判断方式 | 欺诈笔数 | 发现的欺诈 | 漏掉的欺诈 | 正常付款误送调查 | 总调查笔数 |',
             '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['method']} | {r['fraud_count']} | {r['tp']} | {r['fn']} | {r['fp']} | {r['tp'] + r['fp']} |")
    lines += ['', 'A_initial只使用初次付款时已知信息；A_enriched额外使用客户在+5/+8秒后提供的回应，历史付款信息保持不变。REVIEW是送调查，不能当作确认欺诈。', '',
              '## 优先看什么', '',
              '- results/rule_summary_validation.csv：整体结果。',
              '- results/scenario_results_validation.csv：八类场景分别发现和漏掉多少。',
              '- results/A_initial_decisions.csv、A_enriched_decisions.csv：逐笔得分、动作和命中规则。',
              '- results/*_rule_traces.jsonl：每个命中规则的实际依据。',
              '- results/error_cases_validation.csv：全部误送调查和漏判例子。',
              '- results/scenario_audit.csv：场景分布；其中split均为validation。',
              '- data/：验证付款和单独保存的答案，按transaction_id关联。答案及审计列不能作为判断输入。',
              '- frozen_code/：冻结的生成代码、设置、规则及文件指纹。', '',
              '## 需要队友完成', '',
              '先基于validation讨论S1/S2重叠、S2/S8的20分与30分门槛等规则问题，记录每次调整及原因。当前没有自动搜索阈值，也没有替队友调整规则。', '',
              '规则调整确定并冻结后，才在已保留的test上作最终评价；如果最终评价后继续改规则，不能再把同一批test当作独立最终考试。', '',
              'test数据已单独保存，本包不含test记录、答案、逐笔判断或效果统计。生成过程中仅进行了数据完整性检查，没有调用规则计算test结果。', '',
              '## 复现', '',
              '安装frozen_code/requirements-lock.txt中的依赖后，执行 `python frozen_code/prepare_frozen_validation.py --seed ' + str(seed) + '`。',
              '程序从frozen_code/frozen/v1.2读取并校验冻结文件，生成相同的新数据，只评估validation；若输出已存在会停止以防覆盖。', '',
              '本轮没有训练新的学习程序，也没有进行test最终评价。冻结表示不再根据这批数据回头修改生成方式，不等于真实银行验证已经完成。']
    (review / 'README.md').write_text('\n'.join(lines) + '\n')
    print(f'完成：{review}；test规则计算次数为0。', flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261107)
    prepare(parser.parse_args().seed)
