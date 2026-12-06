"""Scenario-specific generator diagnostics, separate from model training inputs."""
import csv
from collections import defaultdict
from pathlib import Path
from .features import quantile
from .io import write_csv


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in row.items():
            if value == '':
                row[key] = None
            elif value in ['True', 'False']:
                row[key] = value == 'True'
            else:
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
    return rows


def audit(features, labels, decisions, output, dataset_version):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    label_map = labels if isinstance(labels, dict) else {l['transaction_id']: l for l in labels}
    decision_map = {d['transaction_id']: d for d in decisions}
    groups, cases = defaultdict(list), []
    fields = ['amount_vs_customer_median', 'txn_count_window', 'sum_amount_window', 'limit_proximity',
              'session_risk', 'login_fail_count_1h', 'in_out_ratio', 'funds_latency_sec',
              'source_counterparty_count', 'new_payee_count', 'corridor_novelty',
              'amount_vs_corridor', 'beneficiary_bank_risk', 'category_novelty', 'time_novelty', 'payee_network_risk']
    for f in features:
        l, d = label_map[f['transaction_id']], decision_map[f['transaction_id']]
        mode = l.get('generation_mode', 'legacy_uncontrolled')
        if 'rule_hits' in d:
            rule_ids = {x['rule_id'] for x in d['rule_hits']}
            scene_scores = d['scene_scores']
        else:
            rule_ids = set((d.get('rule_ids') or '').split(';'))
            scene_scores = {s: d[s] for s in [f'S{i}' for i in range(1, 9)]}
        row = {**f, '_label': l, '_mode': mode, '_rules': rule_ids, '_scene_scores': scene_scores}
        for m in ['all', mode]:
            groups[(f['split'], l['scenario_truth'], int(l['is_fraud_synthetic']), m)].append(row)
    summary = []
    for (split, scene, fraud, mode), rows in sorted(groups.items()):
        n = len(rows)
        r = {'dataset_version': dataset_version, 'split': split, 'scenario': scene,
             'is_fraud_synthetic': fraud, 'generation_mode': mode, 'n': n}
        for field in fields:
            values = [x[field] for x in rows if x.get(field) is not None]
            for q, suffix in [(.25, 'q25'), (.5, 'median'), (.75, 'q75')]:
                r[field + '_' + suffix] = quantile(values, q)
            r[field + '_missing_rate'] = 1 - len(values) / n
        for field in ['is_first_payee', 'device_change_flag', 'auth_method_novel', 'ip_country_novel', 'recent_payee_change']:
            r[field + '_rate'] = sum(bool(x.get(field)) for x in rows) / n
        r['above_profile_range_rate'] = sum(x.get('amount', 0) >= x.get('normal_amount_upper', float('inf')) for x in rows) / n
        for status in ['match', 'partial_match', 'mismatch', 'unable_to_confirm']:
            r['payee_name_' + status + '_rate'] = sum(x.get('payee_name_match_status') == status for x in rows) / n
        r['S3_high_score_rate'] = sum(x['_scene_scores']['S3'] >= 30 for x in rows) / n
        for s in [f'S{i}' for i in range(1, 9)]:
            r[s + '_hit_rate'] = sum(x['_scene_scores'][s] > 0 for x in rows) / n
        for rule in ['S2-R3', 'S3-R1', 'S3-R2', 'S3-R3', 'S4-R2', 'S5-R1', 'S5-R2', 'S6-R1', 'S6-R2', 'S8-R1', 'S8-R2']:
            r[rule + '_hit_rate'] = sum(rule in x['_rules'] for x in rows) / n
        summary.append(r)
        if split == 'test' and mode != 'all':
            # A deliberately small, labeled review sample. Never an ML training input.
            for x in rows[:8]:
                l = x['_label']
                cases.append({'transaction_id': x['transaction_id'], 'scenario_for_review_only': scene,
                              'truth_for_review_only': fraud, 'generation_mode_for_review_only': mode,
                              'subtype_for_review_only': l.get('episode_subtype', l.get('benign_context') or l.get('fraud_mechanism')),
                              'is_first_payee': x['is_first_payee'], 'amount': x['amount'],
                              'payee_name_match_status': x['payee_name_match_status'],
                              'recent_payee_change': x['recent_payee_change'],
                              'S3_score': x['_scene_scores']['S3'],
                              **{k: x.get(k) for k in fields},
                              'A_enriched_score': decision_map[x['transaction_id']]['total_score'],
                              'A_enriched_action': decision_map[x['transaction_id']]['action'],
                              'rule_ids': ';'.join(sorted(x['_rules']))})
    write_csv(output / 'scenario_audit.csv', summary)
    write_csv(output / 'round2_review_sample_NOT_MODEL_INPUT.csv', cases)
    return summary


def audit_saved(source, output, version):
    source = Path(source)
    return audit(load_csv(source / 'data/features_enriched.csv'), load_csv(source / 'data/labels.csv'),
                 load_csv(source / 'results/A_enriched_decisions.csv'), output, version)


def compare_saved(before_csv, after_csv, output):
    """Distribution diagnostics only; versions are not a paired model experiment."""
    def index(path):
        return {(r['scenario'], int(r['is_fraud_synthetic'])): r for r in load_csv(path)
                if r['split'] == 'test' and r['generation_mode'] == 'all'}
    before, after = index(before_csv), index(after_csv)
    fields = ['is_first_payee_rate', 'S1_hit_rate', 'S3_hit_rate', 'session_risk_median',
              'funds_latency_sec_median', 'new_payee_count_median', 'corridor_novelty_median',
              'amount_vs_corridor_missing_rate', 'S2-R3_hit_rate', 'S5-R2_hit_rate', 'S6-R2_hit_rate', 'S8-R2_hit_rate',
              'payee_name_mismatch_rate', 'recent_payee_change_rate', 'payee_network_risk_median', 'S3_high_score_rate']
    rows = []
    for key in sorted(set(before) & set(after)):
        for field in fields:
            old, new = before[key], after[key]
            rows.append({'scenario': key[0], 'is_fraud_synthetic': key[1], 'metric': field,
                         'before_version': old['dataset_version'], 'after_version': new['dataset_version'],
                         'before_n': int(old['n']), 'after_n': int(new['n']),
                         'before': old.get(field), 'after': new.get(field),
                         'note': 'generator distribution audit, not evidence of real-world model improvement'})
    write_csv(output, rows)
    return rows
