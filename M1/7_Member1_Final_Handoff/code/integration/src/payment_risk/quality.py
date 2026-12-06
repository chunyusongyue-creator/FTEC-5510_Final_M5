"""Executable data-contract checks, distributions, and leakage evidence."""
from collections import Counter, defaultdict
from pathlib import Path
from .features import MODEL_FEATURES, FORBIDDEN
from .io import write_csv, write_json


def inspect_data(accounts, beneficiaries, devices, events, initial, enriched, labels, provenance, config, output):
    checks, warnings = [], []

    def check(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    check('unique_event_ids', len({e['transaction_id'] for e in events}) == len(events), f'{len(events)} events')
    check('scored_row_count', len(initial) == config['transactions'] == len(enriched) == len(labels), str(len(initial)))
    check('label_feature_allowlist_disjoint', not set(MODEL_FEATURES) & FORBIDDEN, 'Explicit allowlist; IDs/splits/labels excluded')
    check('feature_files_have_no_truth', all(not set(r) & (FORBIDDEN - {'transaction_id', 'account_id_hash', 'customer_id_hash', 'beneficiary_id_hash', 'device_id_hash', 'split'}) for r in initial + enriched), 'Join keys are metadata, never model inputs')
    check('historical_information_available', all(not p['history_max_available_at_utc'] or p['history_max_available_at_utc'] <= p['initial_decision_time_utc'] for p in provenance), 'Provenance maximum at or before decision')
    check('positive_amounts', all(e['amount'] > 0 for e in events if e['event_kind'] in ['payment', 'inflow']), 'Credits and payments strictly positive')
    payee_map = {p['beneficiary_id_hash']: p for p in beneficiaries}
    device_map = {d['device_id_hash']: d for d in devices}
    check('relationships_exist_at_payment', all(payee_map[e['beneficiary_id_hash']]['created_at_utc'] <= e['event_time_utc'] for e in events if e['event_kind'] == 'payment'), 'Supporting flow legs cannot predate payee creation')
    check('devices_exist_at_payment', all(device_map[e['device_id_hash']]['first_seen_utc'] <= e['event_time_utc'] for e in events if e['event_kind'] == 'payment'), 'Device registration does not come from the future')
    check('no_overdraft_at_decision', all(r['available_balance'] >= r['amount'] - .01 for r in initial), 'Visible credits fund simulated executed requests')
    check('single_currency', {e['currency'] for e in events} == {config['currency']}, 'No mixed-currency sums')
    for rows, entity in [(accounts, 'account_id_hash'), (accounts, 'customer_id_hash'), (beneficiaries, 'beneficiary_id_hash'), (devices, 'device_id_hash')]:
        sets = {s: {r[entity] for r in rows if r['split'] == s} for s in ['train', 'validation', 'test']}
        check(f'{entity}_split_isolation', all(not sets[a] & sets[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]), 'No shared entities across splits')
    sources = defaultdict(set)
    for e in events:
        if e['event_kind'] == 'inflow':
            sources[e['split']].add(e['source_counterparty_id'])
    check('fund_source_split_isolation', all(not sources[a] & sources[b] for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]), 'No shared source nodes across splits')
    ranges = {s: [r['event_time_utc'] for r in initial if r['split'] == s] for s in ['train', 'validation', 'test']}
    check('evaluation_period_order', max(ranges['train']) < min(ranges['validation']) and max(ranges['validation']) < min(ranges['test']), 'Evaluation times ordered; per-split prehistory is earlier local context')
    check('bounded_scores', all(r[k] is None or 0 <= r[k] <= 1 for r in enriched for k in ['payee_network_risk', 'beneficiary_bank_risk', 'session_risk', 'corridor_novelty', 'category_novelty', 'time_novelty']), 'All defined 0–1 fields within range')
    check('first_payee_history_consistent', all(not r['is_first_payee'] or r['payee_prior_txn_count_30d'] == 0 for r in initial), 'First-ever relationship has zero recent successful payments')
    check('projected_flow_consistent', all(abs(r['projected_outflow_sum_window'] - r['outflow_sum_window'] - r['amount']) < .02 for r in initial), 'Pending request counted once in projected exposure')
    raw_map = {e['transaction_id']: e for e in events}
    check('late_customer_evidence_masked', all((raw_map[r['transaction_id']]['context_available_at_utc'] <= r['decision_time_utc'] or r['customer_contact_context'] is None) and (raw_map[r['transaction_id']]['warning_available_at_utc'] <= r['decision_time_utc'] or r['customer_warning_response'] is None) for r in initial), 'Initial snapshot cannot see late customer responses')
    check('hard_controls_disabled', not config['rules']['approved_hard_controls'], 'Candidate controls have no automatic rejection effect')
    bank_risks = defaultdict(set)
    for payee in beneficiaries:
        bank_risks[payee['beneficiary_bank_id']].add(payee['bank_risk'])
    check('consistent_exogenous_bank_properties', all(len(v) == 1 for v in bank_risks.values()), 'Same pre-generated bank retains its risk across payees and episodes')
    check('audit_modes_explicit', all(l['generation_mode'] in {'ordinary', 'clean_single_scene', 'multi_signal'} for l in labels.values()), 'Generation strata are audit-only labels')
    check('intrinsic_overlap_explicit', all(l['generation_mode'] == 'multi_signal' for l in labels.values() if l['episode_subtype'] in {'structuring_limit_avoidance', 'above_profile_range'}), 'Structuring and above-profile exposure are not claimed to be pure one-signal cases')
    distribution = []
    for s in ['train', 'validation', 'test']:
        for scene in ['NONE'] + [f'S{i}' for i in range(1, 9)]:
            subset = [labels[r['transaction_id']] for r in initial if r['split'] == s and labels[r['transaction_id']]['scenario_truth'] == scene]
            positives = sum(x['is_fraud_synthetic'] for x in subset)
            distribution.append({'split': s, 'scenario': scene, 'n': len(subset), 'fraud': positives,
                                 'benign': len(subset) - positives, 'fraud_rate': positives / len(subset) if subset else None})
            if scene != 'NONE' and s == 'test' and positives < 20:
                warnings.append(f'{scene} test positives={positives}; per-scenario estimates may be imprecise.')
    check('all_scenarios_both_classes', all(any(l['scenario_truth'] == s and l['is_fraud_synthetic'] == y for l in labels.values()) for s in [f'S{i}' for i in range(1, 9)] for y in [0, 1]), 'All S1–S8 have fraud and benign lookalikes')
    missing = [{'feature': k, 'missing_count': sum(r.get(k) is None for r in enriched),
                'missing_rate': sum(r.get(k) is None for r in enriched) / len(enriched)} for k in MODEL_FEATURES]
    quality = {'checks': checks, 'all_passed': all(c['passed'] for c in checks), 'warnings': warnings,
               'evaluation_rows': len(initial), 'raw_event_rows': len(events), 'accounts': len(accounts),
               'class_counts': dict(Counter(x['is_fraud_synthetic'] for x in labels.values())),
               'cold_profile_rate': sum(r['history_txn_count'] < config['rules']['profile_min_history'] for r in initial) / len(initial),
               'known_limitations': [
                   'Synthetic labels are known latent simulation roles, not observed bank adjudications.',
                   'S5 is a bounded star/flow motif with external source/payee nodes, not a fully general interbank graph.',
                   'S5 latency is age of latest observed inflow; no claim of exact identification of fungible funds.',
                   'HKD-only first version; no currency conversion or corridor FX modelling.',
                   'P95 history windows are event-anchored with a configurable count floor of 3.',
                   'Agent/production E2E latency, cost and final fusion decisions are not measured here.',
                   'Decision actions do not feed back into generated histories; this is an offline counterfactual replay.',
                   'Clean means no deliberately injected unrelated dimension; cold start and historical background can still produce other rule hits.',
                   'v1.1 generator distributions are experimental priors, not empirically fitted bank behavior. Data were redesigned after v1.0 test inspection, so new results are development-stage.',
               ]}
    output = Path(output)
    write_json(output / 'data_quality.json', quality)
    write_csv(output / 'scenario_distribution.csv', distribution)
    write_csv(output / 'missingness.csv', missing)
    lines = ['# 数据质量报告', '', f"自动检查：{'全部通过' if quality['all_passed'] else '存在失败'}（{sum(c['passed'] for c in checks)}/{len(checks)}）", '',
             f'账户 {len(accounts)} 个；待评分交易 {len(initial)} 笔；历史及支持事件合计 {len(events)} 条。', '',
             '| 检查 | 结果 | 说明 |', '|---|---|---|']
    lines += [f"| {c['check']} | {'通过' if c['passed'] else '失败'} | {c['detail']} |" for c in checks]
    lines += ['', '注意事项：', ''] + [f'- {s}' for s in warnings + quality['known_limitations']]
    (output / 'DATA_QUALITY_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    if not quality['all_passed']:
        raise AssertionError('数据质量检查未通过，请查看 data_quality.json。')
    return quality
