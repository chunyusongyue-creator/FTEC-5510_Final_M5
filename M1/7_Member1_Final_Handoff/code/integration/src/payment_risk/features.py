"""Point-in-time feature reconstruction with separate initial/enriched views."""
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

BASE_NUMERIC = [
    'amount', 'amount_vs_customer_median', 'amount_percentile_customer',
    'history_txn_count', 'account_age_days', 'balance_ratio',
    'txn_count_window', 'sum_amount_window', 'txn_count_p95', 'sum_amount_p95',
    'inter_arrival_sec', 'same_payee_count_window', 'retry_count',
    'limit_proximity', 'round_amount_flag', 'is_first_payee',
    'device_age_days', 'device_change_flag', 'login_fail_count_1h', 'is_cross_border',
]
BASE_CATEGORICAL = ['customer_segment', 'sca_result', 'auth_method', 'channel']
CONTEXT_NUMERIC = [
    'beneficiary_age_days', 'payee_prior_txn_count_30d', 'recent_payee_change',
    'payee_network_risk', 'beneficiary_bank_risk', 'session_risk', 'geo_distance_km',
    'auth_method_novel', 'ip_country_novel', 'inflow_sum_window', 'outflow_sum_window',
    'projected_outflow_sum_window', 'in_out_ratio', 'source_counterparty_count',
    'funds_latency_sec', 'new_payee_count', 'corridor_novelty', 'amount_vs_corridor',
    'category_novelty', 'time_novelty', 'normal_amount_upper',
]
CONTEXT_CATEGORICAL = ['payee_name_match_status', 'payee_category', 'stated_income_or_turnover_band',
                       'instruction_urgency', 'customer_contact_context', 'customer_warning_response', 'corridor']
MODEL_FEATURES = BASE_NUMERIC + BASE_CATEGORICAL + CONTEXT_NUMERIC + CONTEXT_CATEGORICAL
FORBIDDEN = {'scenario_id', 'scenario_truth', 'fraud_mechanism', 'authorized_by_customer',
             'generation_mode', 'episode_subtype', 'injected_signals',
             'scam_type', 'mule_role', 'flow_chain_id', 'is_fraud_synthetic', 'training_label',
             'action_truth', 'gray_zone_truth', 'label_confidence', 'seed_id', 'benign_context',
             'support_event_ids', 'transaction_id', 'account_id_hash', 'customer_id_hash',
             'beneficiary_id_hash', 'device_id_hash', 'split', 'status'}


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def distance(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat, dlon = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dlat / 2)**2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2)**2
    return 6371 * 2 * math.asin(min(1, math.sqrt(h)))


def build_features(accounts, beneficiaries, devices, events, config):
    rules = config['rules']
    amap = {a['account_id_hash']: a for a in accounts}
    pmap = {p['beneficiary_id_hash']: p for p in beneficiaries}
    dmap = {d['device_id_hash']: d for d in devices}
    by_account = defaultdict(list)
    for e in events:
        by_account[e['account_id_hash']].append(e)
    initial, enriched, provenance = [], [], []
    for aid, stream in by_account.items():
        a = amap[aid]
        stream.sort(key=lambda e: (e['event_time_utc'], e['transaction_id']))
        prior = []
        for e in stream:
            now = datetime.fromisoformat(e['decision_time_utc'])
            # A prior request is known immediately; its cash movement is known only after settlement.
            available = [p for p in prior if p['available_at_utc'] <= e['decision_time_utc']]
            settled = [p for p in available if p['settled_at_utc'] <= e['decision_time_utc'] and p['status'] == 'settled']
            payments = [p for p in settled if p['event_kind'] == 'payment']
            if not e['is_scored']:
                prior.append(e)
                continue
            since = now - timedelta(days=rules['profile_lookback_days'])
            history = [p for p in payments if datetime.fromisoformat(p['event_time_utc']) >= since]
            velocity_since = iso_time(now - timedelta(minutes=rules['velocity_minutes']))
            flow_since = iso_time(now - timedelta(minutes=rules['flow_minutes']))
            window = [p for p in payments if p['event_time_utc'] >= velocity_since]
            flow = [p for p in settled if p['event_time_utc'] >= flow_since]
            p = pmap[e['beneficiary_id_hash']]
            d = dmap[e['device_id_hash']]
            known_payees = {x['beneficiary_id_hash'] for x in payments}
            known_devices = {x['device_id_hash'] for x in payments}
            median = statistics.median([x['amount'] for x in history]) if history else None
            historical_amounts = [x['amount'] for x in history]
            # Historical event-anchored windows, inclusive of their anchor. Never current/future data.
            hist_counts, hist_sums = [], []
            for idx, old in enumerate(history):
                cutoff = iso_time(datetime.fromisoformat(old['event_time_utc']) - timedelta(minutes=rules['velocity_minutes']))
                old_window = [h for h in history[:idx + 1] if h['event_time_utc'] >= cutoff]
                hist_counts.append(len(old_window))
                hist_sums.append(sum(h['amount'] for h in old_window))
            # Configured segment fallback; fixed priors are independent of validation/test outcomes.
            segment_median = config['segments'][a['customer_segment']]['median']
            baseline_count = max(rules['velocity_count_floor'], quantile(hist_counts, .95) or 0)
            baseline_sum = quantile(hist_sums, .95) if len(history) >= rules['profile_min_history'] else segment_median * 8
            inflows = [x for x in flow if x['event_kind'] == 'inflow']
            outflows = [x for x in flow if x['event_kind'] == 'payment']
            inflow_sum = sum(x['amount'] for x in inflows)
            outflow_sum = sum(x['amount'] for x in outflows)
            # Current pending payment is intentionally included only in projected exposure.
            ratio = (outflow_sum + e['amount']) / inflow_sum if inflow_sum > 0 else None
            first_payee = e['beneficiary_id_hash'] not in known_payees
            prior_same = [x for x in history if x['beneficiary_id_hash'] == e['beneficiary_id_hash']]
            prior_intent = [x for x in available if x['event_kind'] == 'payment' and x['payment_intent_id'] == e['payment_intent_id'] and x['event_time_utc'] >= velocity_since]
            balances = a['opening_balance'] + sum(x['amount'] if x['event_kind'] == 'inflow' else -x['amount'] if x['event_kind'] == 'payment' else 0 for x in settled)
            last = payments[-1] if payments else None
            geo = distance(e['latitude'], e['longitude'], last['latitude'], last['longitude']) if last else None
            novel_auth = e['auth_method'] not in {x['auth_method'] for x in history} if history else None
            novel_ip = e['ip_country'] not in {x['ip_country'] for x in history} if history else None
            failed_logins = sum(x['event_kind'] == 'auth_failure' and x['event_time_utc'] >= iso_time(now - timedelta(hours=1)) for x in available)
            device_age = (now - datetime.fromisoformat(d['first_seen_utc'])).total_seconds() / 86400
            session_risk = min(1, .25 * (e['device_id_hash'] not in known_devices) + .2 * bool(novel_auth) + .2 * bool(novel_ip) + .25 * min(failed_logins / 3, 1) + .1 * (geo is not None and geo >= rules['geo_distance_high']))
            corridor = a['payer_country'] + '->' + p['country']
            corridor_hist = [x for x in history if pmap[x['beneficiary_id_hash']]['country'] == p['country']]
            corridor_median = statistics.median(x['amount'] for x in corridor_hist) if corridor_hist else None
            category_counts = Counter(pmap[x['beneficiary_id_hash']]['category'] for x in history)
            local = now.astimezone(ZoneInfo(a['local_timezone']))
            time_bin = local.hour // 4
            time_counts = Counter(datetime.fromisoformat(x['event_time_utc']).astimezone(ZoneInfo(a['local_timezone'])).hour // 4 for x in history)
            new_window = {x['beneficiary_id_hash'] for x in outflows if (now - datetime.fromisoformat(pmap[x['beneficiary_id_hash']]['created_at_utc'])).total_seconds() <= rules['new_beneficiary_days'] * 86400}
            if first_payee or (now - datetime.fromisoformat(p['created_at_utc'])).days <= rules['new_beneficiary_days']:
                new_window.add(e['beneficiary_id_hash'])
            f = {
                'transaction_id': e['transaction_id'], 'account_id_hash': aid, 'customer_id_hash': a['customer_id_hash'],
                'split': a['split'], 'event_time_utc': e['event_time_utc'], 'decision_time_utc': e['decision_time_utc'],
                'amount': e['amount'], 'currency': e['currency'], 'payment_rail': 'synthetic_instant', 'channel': 'mobile',
                'customer_segment': a['customer_segment'], 'history_txn_count': len(history),
                'account_age_days': (now - datetime.fromisoformat(a['created_at_utc'])).days,
                'available_balance': round(balances, 2), 'balance_ratio': e['amount'] / balances if balances > 0 else None,
                'amount_vs_customer_median': e['amount'] / median if median and median > 0 else None,
                'amount_percentile_customer': sum(v <= e['amount'] for v in historical_amounts) / len(history) if history else None,
                'txn_count_window': len(window) + 1, 'sum_amount_window': round(sum(x['amount'] for x in window) + e['amount'], 2),
                'txn_count_p95': baseline_count, 'sum_amount_p95': baseline_sum,
                'inter_arrival_sec': (now - datetime.fromisoformat(last['event_time_utc'])).total_seconds() if last else None,
                'same_payee_count_window': sum(x['beneficiary_id_hash'] == e['beneficiary_id_hash'] for x in window) + 1,
                'round_amount_flag': abs(e['amount'] / rules['round_amount_unit'] - round(e['amount'] / rules['round_amount_unit'])) < 1e-8,
                'retry_count': len(prior_intent), 'verified_network_retry': any(x['status'] == 'network_failed' for x in prior_intent),
                'applicable_txn_limit': a['applicable_txn_limit'], 'limit_proximity': e['amount'] / a['applicable_txn_limit'],
                'beneficiary_id_hash': e['beneficiary_id_hash'], 'beneficiary_age_days': (now - datetime.fromisoformat(p['created_at_utc'])).total_seconds() / 86400,
                'is_first_payee': first_payee, 'payee_prior_txn_count_30d': len(prior_same),
                'payee_name_match_status': p['name_match_status'],
                'recent_payee_change': 0 <= (now - datetime.fromisoformat(p['last_details_change_utc'])).days <= 7,
                'payee_network_risk': p['prior_network_alerts'] / p['prior_network_links'],
                'beneficiary_bank_risk': p['bank_risk'], 'payment_purpose': e['payment_purpose'], 'payee_category': p['category'],
                'device_id_hash': e['device_id_hash'], 'device_age_days': device_age,
                'device_change_flag': e['device_id_hash'] not in known_devices,
                'ip_country': e['ip_country'], 'geo_distance_km': geo, 'login_fail_count_1h': failed_logins,
                'auth_method': e['auth_method'], 'auth_method_novel': novel_auth, 'ip_country_novel': novel_ip,
                'sca_result': e['sca_result'], 'session_risk': session_risk,
                'inflow_sum_window': round(inflow_sum, 2), 'outflow_sum_window': round(outflow_sum, 2),
                'projected_outflow_sum_window': round(outflow_sum + e['amount'], 2), 'in_out_ratio': ratio,
                'source_counterparty_count': len({x['source_counterparty_id'] for x in inflows}),
                # Deterministic observable proxy: age of latest settled inflow, not secret fund tracing.
                'funds_latency_sec': (now - datetime.fromisoformat(inflows[-1]['event_time_utc'])).total_seconds() if inflows else None,
                'new_payee_count': len(new_window), 'payer_country': a['payer_country'], 'payee_country': p['country'],
                'corridor': corridor, 'is_cross_border': a['payer_country'] != p['country'],
                'corridor_novelty': 1 - len(corridor_hist) / len(history) if history else None,
                'amount_vs_corridor': e['amount'] / corridor_median if corridor_median else None,
                'stated_income_or_turnover_band': a['stated_income_or_turnover_band'], 'normal_amount_upper': a['normal_amount_upper'],
                'category_novelty': 1 - category_counts[p['category']] / len(history) if history else None,
                'txn_time_local': local.isoformat(), 'time_novelty': 1 - time_counts[time_bin] / len(history) if history else None,
                'instruction_urgency': e['instruction_urgency'], 'customer_contact_context': e['customer_contact_context'],
                'customer_warning_response': e['customer_warning_response'],
                'sanctions_match': e['sanctions_match'], 'confirmed_fraud_list_match': e['confirmed_fraud_list_match'],
                'account_blocked': e['account_blocked'], 'evidence_time_utc': e['decision_time_utc'],
            }
            late_context = e['context_available_at_utc'] > e['decision_time_utc']
            late_warning = e['warning_available_at_utc'] > e['decision_time_utc']
            enriched_f = dict(f)
            enriched_f['evidence_time_utc'] = max(e['decision_time_utc'], e['context_available_at_utc'], e['warning_available_at_utc'])
            # Historical aggregates remain frozen at initial decision. No later payment is added.
            if late_context:
                f['customer_contact_context'] = None
            if late_warning:
                f['customer_warning_response'] = None
            enriched.append(enriched_f)
            initial.append(f)
            provenance.append({'transaction_id': e['transaction_id'], 'history_max_available_at_utc': max((x['available_at_utc'] for x in available), default=''),
                               'initial_decision_time_utc': e['decision_time_utc'],
                               'context_available_at_utc': e['context_available_at_utc'], 'warning_available_at_utc': e['warning_available_at_utc'],
                               'enriched_evidence_time_utc': enriched_f['evidence_time_utc'], 'history_txn_count': len(history)})
            prior.append(e)
    return initial, enriched, provenance


def iso_time(t):
    return t.isoformat(timespec='milliseconds')
