"""Final Rule Policy v1.2: approved R1/R3 sync, S8=30, score-only routing."""


def evaluate(f, config):
    p = config['rules']
    scenes = {f'S{i}': 0 for i in range(1, 9)}
    hits = []

    def ge(key, threshold):
        return f.get(key) is not None and f[key] >= threshold

    def le(key, threshold):
        return f.get(key) is not None and f[key] <= threshold

    def hit(rule, score, evidence):
        scene = rule.split('-')[0]
        scenes[scene] = min(p['scene_cap'], max(scenes[scene], score))
        hits.append({'rule_id': rule, 'score': score, 'severity': {10: 'Low', 20: 'Medium', 30: 'High'}[score], 'parameter_version': config['policy_version'], 'evidence': {k: f.get(k) for k in evidence}})

    sufficient = ge('history_txn_count', p['profile_min_history'])
    deviation = sufficient and (ge('amount_vs_customer_median', p['amount_deviation_medium']) or ge('amount_percentile_customer', p['quantile_amount_medium']))
    if deviation:
        hit('S1-R1', 20, ['amount_vs_customer_median', 'amount_percentile_customer', 'history_txn_count'])
    if sufficient and ge('amount_vs_customer_median', p['amount_deviation_extreme']) and ge('amount_percentile_customer', p['quantile_amount_extreme']):
        hit('S1-R2', 30, ['amount_vs_customer_median', 'amount_percentile_customer'])
    if deviation and ge('balance_ratio', p['balance_ratio_high']):
        hit('S1-R3', 30, ['balance_ratio', 'amount_vs_customer_median'])

    velocity = ((f.get('txn_count_p95') is not None and ge('txn_count_window', f['txn_count_p95'])) or
                (f.get('sum_amount_p95') is not None and ge('sum_amount_window', f['sum_amount_p95'])))
    repeat = le('inter_arrival_sec', p['inter_arrival_short']) and ge('same_payee_count_window', p['same_payee_repeat_min']) and not f.get('verified_network_retry', False)
    # R3 depends on the revised R1 or R2, as confirmed in candidate review.
    velocity_r1 = ((f.get('txn_count_p95') is not None and ge('txn_count_window', f['txn_count_p95'])) or
                   (f.get('sum_amount_p95') is not None and ge('sum_amount_window', f['sum_amount_p95']) and ge('txn_count_window', 2)))
    if velocity_r1:
        hit('S2-R1', 20, ['txn_count_window', 'sum_amount_window', 'txn_count_p95', 'sum_amount_p95'])
    if repeat:
        hit('S2-R2', 20, ['inter_arrival_sec', 'same_payee_count_window', 'retry_count'])
    if (velocity_r1 or repeat) and f.get('round_amount_flag') is True and ge('limit_proximity', p['limit_proximity_high']):
        hit('S2-R3', 30, ['round_amount_flag', 'limit_proximity'])

    # Medium requires first-payee AND young relationship AND low prior count (explicit reading).
    if f.get('is_first_payee') is True:
        score = 20 if le('beneficiary_age_days', p['new_beneficiary_days']) and le('payee_prior_txn_count_30d', p['prior_txn_low_count']) else 10
        hit('S3-R1', score, ['is_first_payee', 'beneficiary_age_days', 'payee_prior_txn_count_30d'])
    if f.get('payee_name_match_status') in ['partial_match', 'mismatch']:
        hit('S3-R2', 30 if f['payee_name_match_status'] == 'mismatch' else 20, ['payee_name_match_status'])
    if (f.get('is_first_payee') is True or le('beneficiary_age_days', p['new_beneficiary_days'])) and (f.get('recent_payee_change') is True or ge('payee_network_risk', p['payee_network_risk_high'])):
        hit('S3-R3', 30, ['is_first_payee', 'beneficiary_age_days', 'recent_payee_change', 'payee_network_risk'])

    if (f.get('device_change_flag') is True or le('device_age_days', p['new_device_days'])) and ge('session_risk', p['session_risk_medium']):
        hit('S4-R1', 20, ['device_change_flag', 'device_age_days', 'session_risk'])
    fail = ge('login_fail_count_1h', p['login_fail_high'])
    novel = f.get('auth_method_novel') is True
    r2 = 0
    if (fail and f.get('sca_result') == 'fail') or (novel and ge('session_risk', p['session_risk_medium'])):
        r2 = 20
    if (fail and f.get('sca_result') == 'success') or (fail and novel) or ((fail or novel) and ge('session_risk', p['session_risk_high'])):
        r2 = 30
    if r2:
        hit('S4-R2', r2, ['login_fail_count_1h', 'auth_method_novel', 'sca_result', 'session_risk'])
    if ge('geo_distance_km', p['geo_distance_high']) and (f.get('device_change_flag') is True or ge('session_risk', p['session_risk_medium'])):
        hit('S4-R3', 30 if f.get('ip_country_novel') is True else 20, ['geo_distance_km', 'device_change_flag', 'session_risk', 'ip_country_novel'])

    fastflow = le('funds_latency_sec', p['funds_latency_short']) and ge('in_out_ratio', p['in_out_ratio_high'])
    if fastflow:
        hit('S5-R1', 20, ['funds_latency_sec', 'in_out_ratio', 'inflow_sum_window', 'projected_outflow_sum_window'])
    if fastflow and ge('source_counterparty_count', p['source_count_high']) and ge('new_payee_count', p['new_payee_count_high']):
        hit('S5-R2', 30, ['source_counterparty_count', 'new_payee_count', 'funds_latency_sec', 'in_out_ratio'])

    if f.get('is_cross_border') is True and ge('corridor_novelty', p['corridor_novelty_low']):
        hit('S6-R1', 20 if ge('corridor_novelty', p['corridor_novelty_high']) else 10, ['is_cross_border', 'corridor_novelty'])
    # Explicit cross-border applicability guard; domestic corridor does not activate S6-R2.
    if f.get('is_cross_border') is True and ge('amount_vs_corridor', p['amount_vs_corridor_medium']) and ge('beneficiary_bank_risk', p['beneficiary_bank_risk_medium']):
        score = 30 if ge('amount_vs_corridor', p['amount_vs_corridor_high']) and ge('beneficiary_bank_risk', p['beneficiary_bank_risk_high']) else 20
        hit('S6-R2', score, ['amount_vs_corridor', 'beneficiary_bank_risk', 'is_cross_border'])

    suspicious = f.get('customer_contact_context') in {'remote_guidance', 'impersonation_claim', 'pressure_or_threat'}
    urgent = f.get('instruction_urgency') == 'high'
    if f.get('sca_result') == 'success' and urgent and suspicious:
        hit('S7-R1', 30, ['sca_result', 'instruction_urgency', 'customer_contact_context'])
    if f.get('customer_warning_response') in {'uncertain', 'pressured', 'insists_to_continue'} and (urgent or suspicious):
        hit('S7-R2', 30, ['customer_warning_response', 'instruction_urgency', 'customer_contact_context'])

    if sufficient and ge('category_novelty', p['category_novelty_high']) and ge('time_novelty', p['time_novelty_high']):
        hit('S8-R1', 30, ['category_novelty', 'time_novelty', 'history_txn_count'])
    if sufficient and ge('amount_vs_customer_median', p['profile_amount_medium']) and f.get('normal_amount_upper') is not None and ge('amount', f['normal_amount_upper']):
        hit('S8-R2', 30 if ge('amount_vs_customer_median', p['profile_amount_high']) else 20,
            ['amount', 'normal_amount_upper', 'amount_vs_customer_median', 'customer_segment', 'stated_income_or_turnover_band'])

    interactions = []
    for name, condition in [('INT-01', scenes['S1'] >= 20 and scenes['S3'] >= 20),
                            ('INT-02', scenes['S3'] >= 20 and scenes['S7'] >= 30),
                            ('INT-03', scenes['S5'] >= 20 and scenes['S8'] >= 20)]:
        if name in p['approved_interactions'] and condition:
            interactions.append(name)
    bonus = p['interaction_bonus'] if interactions else 0
    total = min(p['global_cap'], sum(scenes.values()) + bonus)
    missing = [key for key in ['amount', 'customer_segment', 'available_balance'] if f.get(key) is None]
    if not sufficient:
        missing.append('insufficient_customer_history')
    if f.get('payee_name_match_status') == 'unable_to_confirm':
        missing.append('payee_name_unconfirmed')
    approved = [key for key in p['approved_hard_controls'] if f.get(key) is True]
    review_missing = bool(missing) and p['missing_context_policy'] == 'review_critical'
    action = 'DECLINE' if approved else 'REVIEW' if total >= p['review_threshold'] or review_missing else 'PASS'
    return {'transaction_id': f.get('transaction_id', ''), 'scene_scores': scenes, 'total_score': total,
            'interaction_ids': interactions, 'interaction_bonus': bonus, 'rule_hits': hits,
            'action': action, 'missing_reasons': missing, 'hard_control_hits': approved,
            'policy_version': config['policy_version'],
            'unavailable_customer_evidence': [k for k in ['customer_contact_context', 'customer_warning_response'] if f.get(k) is None],
            'uncertainty': bool(missing) or any(f.get(k) is None for k in ['customer_contact_context', 'customer_warning_response'])}
