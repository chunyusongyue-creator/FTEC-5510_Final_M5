"""Compare candidate 1 with saved original decisions on validation only."""
import argparse
import csv
import json
import sys
from pathlib import Path
from prepare_frozen_validation import verify_freeze, evaluate_validation, sha, FREEZE, ROOT
from candidates.rule_candidate_1_r3_synced import evaluate as candidate


def run(source, output):
    verify_freeze()
    sys.path.insert(0, str(FREEZE / 'src'))
    from payment_risk.rules import evaluate as original
    from payment_risk.scenario_audit import load_csv
    from payment_risk.evaluation import metrics
    from payment_risk.io import write_csv, write_json
    config = json.loads((FREEZE / 'config/default.json').read_text())
    manifest = json.loads((source / 'manifest.json').read_text())
    assert manifest['seed'] == 20261107
    assert manifest['evaluation_split'] == 'validation'
    assert manifest['config']['rules'] == config['rules']
    config = manifest['config']
    # Verify reviewed data and baseline files before using them.
    required = ['data/base_features.csv', 'data/context_features.csv', 'data/labels.csv']
    required += [f'results/{name}_{suffix}' for name in ['A_initial', 'A_enriched']
                 for suffix in ['decisions.csv', 'rule_traces.jsonl']]
    for name in required:
        assert sha(source / name) == manifest['sha256'][name], name
    labels = {r['transaction_id']: r for r in load_csv(source / 'data/labels.csv')}
    if output.exists():
        raise FileExistsError(f'已有结果，不覆盖：{output}')
    output.mkdir(parents=True)
    summaries, changed, scene_results, rule_counts = [], [], [], []
    for view, file in [('initial', 'base_features'), ('enriched', 'context_features')]:
        rows = load_csv(source / f'data/{file}.csv')
        before = evaluate_validation(rows, labels, config, original)
        saved = [json.loads(line) for line in (source / f'results/A_{view}_rule_traces.jsonl').read_text().splitlines()]
        assert before == saved, f'原规则重跑与保存结果不一致：{view}'
        after = evaluate_validation(rows, labels, config, candidate)
        exported = []
        for row, old, new in zip(rows, before, after):
            # Per-row proof: unrelated scenes and all individual rules unchanged.
            assert all(old['scene_scores'][s] == new['scene_scores'][s] for s in ['S1','S3','S4','S5','S6','S7'])
            old_other = [h for h in old['rule_hits'] if h['rule_id'] not in {'S2-R1','S2-R3','S8-R1'}]
            new_other = [h for h in new['rule_hits'] if h['rule_id'] not in {'S2-R1','S2-R3','S8-R1'}]
            assert old_other == new_other
            assert old['interaction_ids'] == new['interaction_ids']
            key = row['transaction_id']
            item = {'transaction_id': key, 'split': 'validation',
                    'scenario_for_audit_only': labels[key]['scenario_truth'],
                    'truth_for_audit_only': labels[key]['is_fraud_synthetic'],
                    'total_score': new['total_score'], 'action': new['action'],
                    **new['scene_scores'], 'rule_ids': ';'.join(h['rule_id'] for h in new['rule_hits']),
                    'missing_reasons': ';'.join(new['missing_reasons']),
                    'policy_version': 'A_calibrated_candidate_1_r3_synced_unfrozen',
                    'base_policy_version': new['policy_version']}
            exported.append(item)
            if old['total_score'] != new['total_score'] or old['action'] != new['action']:
                changed.append({'view': view, **item, 'original_score': old['total_score'],
                                'original_action': old['action'],
                                'original_rule_ids': ';'.join(h['rule_id'] for h in old['rule_hits']),
                                **{k: row.get(k) for k in ['txn_count_window','txn_count_p95','sum_amount_window','sum_amount_p95','category_novelty','time_novelty']}})
        write_csv(output / f'A_calibrated_{view}_decisions.csv', exported)
        with (output / f'A_calibrated_{view}_rule_traces.jsonl').open('w') as f:
            for d in after:
                f.write(json.dumps({**d, 'base_policy_version': d['policy_version'],
                                    'policy_version': 'A_calibrated_candidate_1_r3_synced_unfrozen'}, ensure_ascii=False) + '\n')
        y = [labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows]
        for name, decisions in [('original', before), ('candidate_1_r3_synced', after)]:
            pred = [d['action'] != 'PASS' for d in decisions]
            summaries.append({'version': name, 'view': view, 'split': 'validation',
                              **metrics(y, pred, [d['total_score']/100 for d in decisions])})
            for scene in ['NONE']+[f'S{i}' for i in range(1,9)]:
                ix=[i for i,r in enumerate(rows) if labels[r['transaction_id']]['scenario_truth']==scene]
                scene_results.append({'version':name,'view':view,'split':'validation','scenario':scene,
                    **metrics([y[i] for i in ix],[pred[i] for i in ix])})
            for rule in sorted({h['rule_id'] for d in before+after for h in d['rule_hits']}):
                hits=[i for i,d in enumerate(decisions) if any(h['rule_id']==rule for h in d['rule_hits'])]
                rule_counts.append({'version':name,'view':view,'split':'validation','rule':rule,
                                    'n_hits':len(hits),'fraud_hits':sum(y[i] for i in hits),
                                    'benign_hits':len(hits)-sum(y[i] for i in hits)})
    write_csv(output / 'comparison_validation.csv', summaries)
    write_csv(output / 'scenario_comparison_validation.csv', scene_results)
    write_csv(output / 'rule_hit_comparison_validation.csv', rule_counts)
    write_csv(output / 'changed_cases_validation.csv', changed)
    write_json(output / 'candidate_manifest.json', {
        'candidate':'A_calibrated_candidate_1_r3_synced_unfrozen','seed':20261107,'split':'validation',
        'status':'awaiting validation review; not frozen; no test evaluation',
        'test_evaluated':False,'source_manifest_sha256':sha(source/'manifest.json'),
        'candidate_code_sha256':sha(ROOT/'candidates/rule_candidate_1_r3_synced.py'),
        'original_code_sha256':sha(FREEZE/'src/payment_risk/rules.py'),
        'original_config_sha256':sha(FREEZE/'config/default.json'),
        'checks':{'baseline_replay_identical':True,'unrelated_rules_identical':True,
                  'interaction_ids_identical':True,'validation_only':True},
        'scope_note':'S2-R3 now depends on revised S2-R1 OR S2-R2; all other candidate 1 behavior retained.',
        'results_sha256':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}})
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='outputs/formal_seed_20261107/validation_review')
    parser.add_argument('--output',default='outputs/calibration_candidate_1_r3_synced_validation')
    args=parser.parse_args()
    run((ROOT/args.input).resolve(),(ROOT/args.output).resolve())
