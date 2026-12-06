"""Latent episodes -> observable events. Policy thresholds never assign labels.

Only Python's seeded Random is used; features are subsequently reconstructed
from timestamped events, not sampled as independent risk-score columns.
"""
import math
import random
from datetime import datetime, timedelta

COUNTRIES = ['HK', 'CN', 'SG', 'GB', 'US']
CATEGORIES = ['family', 'retail', 'education', 'supplier', 'services']
CONTEXTS = ['normal', 'unknown_contact', 'remote_guidance', 'impersonation_claim', 'pressure_or_threat']
WARNINGS = ['no_concern', 'uncertain', 'pressured', 'insists_to_continue', 'cancelled', 'not_shown']


def iso(t):
    return t.isoformat(timespec='milliseconds')


def generate(config):
    rng = random.Random(config['seed'])
    generation = config['generation']
    dataset_tag = config['dataset_version'].replace('member1-', '').replace('.', 'p')
    start = datetime.fromisoformat(config['start_date'])
    accounts, events, labels, beneficiaries, devices = [], [], {}, {}, {}
    next_id = 0
    segments = list(config['segments'])
    split_names = ['train', 'validation', 'test']
    catalogs = {}
    # Exogenous bank properties are drawn before any episode/truth. Episodes select
    # counterparties from this existing pool; risk is never assigned from a label.
    banks = {split: [{'id': f'{split}-{dataset_tag}-bank-{i}',
                      'risk': rng.betavariate(9, 1.5) if i % 4 == 0 else rng.betavariate(2, 7)}
                     for i in range(24)] for split in split_names}
    n = config['accounts']
    if n < 15 or config['transactions'] < n:
        raise ValueError('至少需要15个账户，交易数不得少于账户数。')
    n_train = int(n * config['split_ratios'][0])
    n_val = int(n * config['split_ratios'][1])

    def add_event(account, t, kind='payment', **kwargs):
        nonlocal next_id
        next_id += 1
        event = {
            'transaction_id': f"{dataset_tag}-s{config['seed']}-e{next_id:08d}",
            'account_id_hash': account['account_id_hash'],
            'event_time_utc': iso(t), 'available_at_utc': iso(t),
            'decision_time_utc': iso(t), 'settled_at_utc': iso(t + timedelta(seconds=15)),
            'event_kind': kind, 'split': account['split'],
            'is_scored': False, 'amount': 0.0, 'currency': config['currency'],
            'beneficiary_id_hash': '', 'source_counterparty_id': '',
            'device_id_hash': '', 'ip_country': 'HK', 'latitude': 22.3, 'longitude': 114.2,
            'auth_method': 'app_approval', 'sca_result': 'success',
            'payment_intent_id': '', 'attempt_number': 1,
            'payment_purpose': 'routine', 'instruction_urgency': 'low',
            'customer_contact_context': 'normal', 'customer_warning_response': 'not_shown',
            'context_available_at_utc': iso(t), 'warning_available_at_utc': iso(t),
            'status': 'settled', 'sanctions_match': False,
            'confirmed_fraud_list_match': False, 'account_blocked': False,
        }
        event.update(kwargs)
        events.append(event)
        return event

    def new_payee(account, t, suffix, familiar=False, country=None, category=None, bank=None):
        key = f"{account['account_id_hash']}-payee-{suffix}"
        if key not in beneficiaries:
            category = category or (account['usual_category'] if familiar or rng.random() < .5 else rng.choice(CATEGORIES))
            country = country or ('HK' if familiar or rng.random() < .8 else rng.choice(COUNTRIES[1:]))
            bank = bank or rng.choice(banks[account['split']])
            beneficiaries[key] = {
                'beneficiary_id_hash': key, 'owner_account_id_hash': account['account_id_hash'],
                'split': account['split'], 'created_at_utc': iso(t - timedelta(days=rng.randint(0, 7) if not familiar else 180)),
                'country': country, 'category': category,
                # External bank property and prior public-network observations exist before payment.
                'beneficiary_bank_id': bank['id'], 'bank_risk': bank['risk'],
                'prior_network_links': rng.randint(2, 40),
                'prior_network_alerts': 0,
                'name_match_status': 'match' if familiar else rng.choices(['match', 'partial_match', 'mismatch', 'unable_to_confirm'], [.91, .05, .025, .015])[0],
                'last_details_change_utc': iso(t - timedelta(days=90 if familiar else rng.randint(0, 120))),
            }
            p = beneficiaries[key]
            p['prior_network_alerts'] = sum(rng.random() < .12 for _ in range(p['prior_network_links']))
        return key

    def device(account, t, suffix, familiar=False):
        key = f"{account['account_id_hash']}-device-{suffix}"
        devices.setdefault(key, {'device_id_hash': key, 'owner_account_id_hash': account['account_id_hash'],
                                'split': account['split'], 'first_seen_utc': iso(t - timedelta(days=120) if familiar else t)})
        return key

    def payment(account, t, **changes):
        key = rng.choice(catalogs[account['account_id_hash']]['domestic'])
        kwargs = dict(amount=round(rng.lognormvariate(math.log(account['typical_amount']), .75), 2),
                      beneficiary_id_hash=key, device_id_hash=device(account, t, 'usual', True))
        kwargs.update(changes)
        kwargs['payment_intent_id'] = kwargs.get('payment_intent_id', f"intent-{next_id + 1}")
        return add_event(account, t, **kwargs)

    def funding(account, t, amount, source):
        return add_event(account, t, kind='inflow', amount=round(amount, 2), source_counterparty_id=source)

    # Disjoint customers, payees, devices and fund-source entities across splits.
    # Each split has its own earlier unlabeled history; evaluation periods are chronological.
    for i in range(n):
        split_idx = 0 if i < n_train else 1 if i < n_train + n_val else 2
        split = split_names[split_idx]
        evaluation_start = start + timedelta(days=60 * split_idx + config['warmup_days'])
        segment = rng.choices(segments, [config['segments'][s]['probability'] for s in segments])[0]
        band = rng.choices(['low', 'medium', 'high'], [.3, .5, .2])[0]
        a = {'account_id_hash': f"{split}-{dataset_tag}-s{config['seed']}-a{i:05d}",
             'customer_id_hash': f"{split}-{dataset_tag}-s{config['seed']}-c{i:05d}", 'split': split,
             'created_at_utc': iso(evaluation_start - timedelta(days=180)),
             'evaluation_start_utc': iso(evaluation_start), 'payer_country': 'HK',
             'local_timezone': config['local_timezone'], 'customer_segment': segment,
             'stated_income_or_turnover_band': band,
             'typical_amount': round(config['segments'][segment]['median'] * {'low': .5, 'medium': 1, 'high': 2}[band] * rng.uniform(.6, 1.6), 2),
             'normal_amount_upper': config['segments'][segment]['normal_upper_by_band'][band],
             'applicable_txn_limit': config['segments'][segment]['limit'],
             'opening_balance': config['segments'][segment]['limit'] * 2.0,
             'usual_category': rng.choice(CATEGORIES)}
        accounts.append(a)
        catalog_time = evaluation_start - timedelta(days=35)
        domestic = [new_payee(a, catalog_time, f'known-{k}', True) for k in range(5)]
        common_country = rng.choice(['SG', 'CN'])
        common = new_payee(a, catalog_time, 'known-remittance', True, country=common_country,
                           bank=min(banks[split], key=lambda b: b['risk']))
        rare = [new_payee(a, catalog_time, f'known-rare-{k}', True, country='GB', bank=b)
                for k, b in enumerate([min(banks[split], key=lambda b: b['risk']), max(banks[split], key=lambda b: b['risk'])])]
        alternatives = [c for c in CATEGORIES if c != a['usual_category']][:2]
        profile = [new_payee(a, catalog_time, f'known-category-{k}', True, category=c)
                   for k, c in enumerate(alternatives)]
        catalogs[a['account_id_hash']] = {'domestic': domestic, 'common_corridor': common,
                                         'rare_corridor': rare, 'profile': profile}
        cold = rng.random() < config['cold_start_rate']
        a['is_cold_start_generation'] = cold  # audit/account metadata, excluded from all model inputs
        history_n = rng.randrange(0, 6) if cold else config['history_per_account']
        for j in range(history_n):
            # At least 20 observations in the final 30 days for most accounts.
            t = evaluation_start - timedelta(days=28 - 27 * j / max(history_n, 1))
            t = t.replace(hour=rng.choice([2, 3, 4, 5]), minute=rng.randrange(60))
            if history_n >= 20 and j >= history_n - 4:
                key = (rare + profile)[j - (history_n - 4)]
            elif j % 10 < 5:
                key = common
            else:
                key = domestic[(j - 5) % len(domestic)]
            # Rare-corridor history is genuinely present, with small customary amounts.
            # This allows corridor deviation without making every S6 amount a customer outlier.
            amount = round(a['typical_amount'] * rng.lognormvariate(math.log(.3), .2), 2) if key in rare else round(rng.lognormvariate(math.log(a['typical_amount']), .65), 2)
            payment(a, t, beneficiary_id_hash=key, amount=amount)

    base_per_account, remainder = divmod(config['transactions'], n)
    for i, a in enumerate(accounts):
        origin = datetime.fromisoformat(a['evaluation_start_utc'])
        count = base_per_account + (i < remainder)
        for j in range(count):
            # One episode per slot, with supporting events preceding its scored payment.
            t = origin + timedelta(days=config['evaluation_days'] * (j + .5) / count)
            t = t.replace(hour=2 + j % 3, minute=rng.randint(20, 40), second=rng.randrange(60))
            fraud = rng.random() < config['fraud_rate']
            hard_negative = not fraud and rng.random() < config['hard_negative_rate']
            scene = rng.choices(range(1, 9), config['scenario_weights'])[0] if fraud or hard_negative else 0
            mode = 'multi_signal' if scene and rng.random() < generation['multi_signal_rate'] else 'clean_single_scene' if scene else 'ordinary'
            injected = []
            subtype = 'routine'
            catalog = catalogs[a['account_id_hash']]
            reason = 'routine'
            changes = {}
            support = []
            # Both fraud and legitimate mechanisms have overlapping observable distributions.
            if scene == 1:
                changes['amount'] = round(a['typical_amount'] * rng.lognormvariate(math.log(7 if fraud else 5), .65), 2)
                reason = 'funds_theft' if fraud else rng.choice(['tuition', 'car_purchase', 'tax'])
            elif scene == 2:
                payee = rng.choice(catalog['domestic'])
                retry = not fraud and rng.random() < .5
                structuring = fraud and rng.random() < generation['s2_fraud_structuring_rate']
                if structuring:
                    burst_amount = round(a['applicable_txn_limit'] * rng.uniform(.9, .99) / 100) * 100
                    mode = 'multi_signal'
                    injected.append('intrinsic_large_amount_near_limit')
                    subtype = 'structuring_limit_avoidance'
                else:
                    burst_amount = round(a['typical_amount'] * rng.uniform(.6, 1.5), 2)
                    subtype = 'rapid_repetition' if fraud else 'network_retry' if retry else 'legitimate_batch'
                intent = f"{a['account_id_hash']}-batch-{j}"
                burst_n = rng.randint(7, 11) if fraud and not structuring else rng.randint(3, 6)
                for k in range(burst_n):
                    st = t - timedelta(seconds=(burst_n - k) * 22)
                    e = payment(a, st, amount=burst_amount, beneficiary_id_hash=payee,
                                payment_intent_id=intent if retry else f"{intent}-{k}",
                                status='network_failed' if retry else 'settled', attempt_number=k + 1)
                    support.append(e)
                changes.update(amount=burst_amount, beneficiary_id_hash=payee, payment_intent_id=intent,
                               attempt_number=len(support) + 1 if retry else 1)
                reason = subtype
            elif scene == 3:
                payee = new_payee(a, t, f"new-{j}")
                changes['beneficiary_id_hash'] = payee
                # Match outcomes are imperfect observations in both mechanisms.
                # Round-two review: modest, configurable name-match separation.
                # Both latent classes retain every outcome; no score assigns truth.
                weights = generation['s3_fraud_name_match_weights' if fraud else 's3_benign_name_match_weights']
                beneficiaries[payee]['name_match_status'] = rng.choices(['match', 'partial_match', 'mismatch'], weights)[0]
                reason = 'fraudulent_beneficiary' if fraud else 'new_supplier_or_landlord'
            elif scene == 4:
                changes['amount'] = round(a['typical_amount'] * rng.uniform(.7, 1.4), 2)
                combined = rng.random() < generation['s4_fraud_combined_anomaly_rate' if fraud else 's4_benign_combined_anomaly_rate']
                if combined:
                    changes.update(device_id_hash=device(a, t, f'new-{j}'), auth_method=rng.choice(['sms_otp', 'biometric']),
                                   ip_country=rng.choice(['GB', 'US']), latitude=51.5, longitude=-.1)
                    failures = rng.randint(3, 6) if fraud else rng.randint(1, 4)
                    subtype = 'combined_session_anomalies'
                elif rng.random() < .5:
                    changes.update(device_id_hash=device(a, t, f'new-{j}'))
                    failures = rng.randint(0, 2)
                    subtype = 'device_change_only'
                else:
                    changes.update(ip_country=rng.choice(['GB', 'US']), latitude=51.5, longitude=-.1)
                    failures = rng.randint(0, 1)
                    subtype = 'location_change_only'
                for k in range(failures):
                    add_event(a, t - timedelta(seconds=30 * (k + 1)), kind='auth_failure')
                if changes.get('ip_country') == 'US':
                    changes.update(latitude=40.7, longitude=-74.0)
                reason = 'unauthorized_compromise' if fraud else 'travel_or_device_replacement'
            elif scene == 5:
                fast = rng.random() < generation['s5_fraud_fast_flow_rate' if fraud else 's5_benign_fast_flow_rate']
                many = rng.random() < generation['s5_fraud_many_sources_rate' if fraud else 's5_benign_many_sources_rate']
                new_support = rng.random() < generation['s5_fraud_new_support_payees_rate' if fraud else 's5_benign_new_support_payees_rate']
                # The scored leg stays near the customer's usual amount. Multi-entity
                # flow signals are generated by the preceding legs, not a forced S1/S3 hit.
                current_amount = round(a['typical_amount'] * rng.uniform(.6, 1.4), 2)
                fraction = rng.uniform(.82, .98) if fraud and rng.random() < .85 else rng.uniform(.55, .98)
                legs = 3
                total_in = current_amount * (legs + 1) / fraction
                sources = rng.randint(3, 5) if many else rng.randint(1, 2)
                latest_credit_age = rng.randint(120, 260) if fast else rng.randint(600, 1400)
                for k in range(sources):
                    support.append(funding(a, t - timedelta(seconds=latest_credit_age + (sources - 1 - k) * 15), total_in / sources, f"{a['split']}-{dataset_tag}-source-{i}-{j}-{k}"))
                for k in range(legs):
                    payee = new_payee(a, t - timedelta(minutes=5), f'flow-{j}-{k}', country='HK', category=a['usual_category']) if new_support else catalog['domestic'][k]
                    support.append(payment(a, t - timedelta(seconds=90 - k * 25), amount=current_amount, beneficiary_id_hash=payee))
                changes.update(amount=current_amount, beneficiary_id_hash=rng.choice(catalog['domestic']))
                subtype = 'fast_flow' if fast else 'delayed_flow'
                reason = 'mule_transit' if fraud else 'merchant_settlement'
            elif scene == 6:
                rare = rng.random() < generation['s6_fraud_rare_corridor_rate' if fraud else 's6_benign_rare_corridor_rate']
                if rare:
                    weight = generation['s6_fraud_high_bank_selection_weight' if fraud else 's6_benign_high_bank_selection_weight']
                    payee = rng.choices(catalog['rare_corridor'], [math.exp(weight * beneficiaries[k]['bank_risk']) for k in catalog['rare_corridor']])[0]
                else:
                    payee = catalog['common_corridor']
                changes.update(beneficiary_id_hash=payee, amount=round(a['typical_amount'] * rng.uniform(.7, 1.5), 2))
                subtype = 'rare_corridor' if rare else 'usual_corridor'
                reason = 'fraudulent_cross_border_path' if fraud else 'family_or_trade_remittance'
            elif scene == 7:
                changes.update(amount=round(a['typical_amount'] * rng.uniform(.7, 1.4), 2),
                               instruction_urgency=rng.choices(['low', 'medium', 'high'], [.05, .15, .8] if fraud else [.1, .25, .65])[0],
                               customer_contact_context=rng.choices(CONTEXTS, [.1, .15, .3, .25, .2] if fraud else [.55, .2, .15, .05, .05])[0],
                               customer_warning_response=rng.choices(WARNINGS, [.15, .2, .25, .3, 0, .1] if fraud else [.45, .1, .05, .2, 0, .2])[0],
                               beneficiary_id_hash=rng.choice(catalog['domestic']))
                # Usually only available after an investigation/customer-interaction step.
                changes['context_available_at_utc'] = iso(t + timedelta(seconds=5))
                changes['warning_available_at_utc'] = iso(t + timedelta(seconds=8))
                reason = 'authorized_push_payment_scam' if fraud else 'legitimate_urgent_payment'
            elif scene == 8:
                above_range = rng.random() < generation['s8_fraud_above_profile_range_rate' if fraud else 's8_benign_above_profile_range_rate']
                joint = rng.random() < generation['s8_fraud_joint_profile_shift_rate' if fraud else 's8_benign_joint_profile_shift_rate']
                category_change = joint or rng.random() < .5
                time_change = joint or not category_change
                payee = rng.choice(catalog['profile']) if category_change else rng.choice(catalog['domestic'])
                if time_change:
                    t = t.replace(hour=rng.choice([17, 18, 19, 20]))
                if above_range:
                    amount = round(a['normal_amount_upper'] * rng.uniform(1.05, 1.8), 2)
                    mode = 'multi_signal'
                    injected.append('intrinsic_profile_amount_exposure')
                    subtype = 'above_profile_range'
                else:
                    amount = round(a['typical_amount'] * rng.uniform(.8, 1.8), 2)
                    subtype = 'joint_category_time_shift' if joint else 'single_profile_shift'
                changes.update(beneficiary_id_hash=payee, amount=amount)
                reason = 'account_misuse' if fraud else 'seasonal_business_growth'

            if scene and subtype == 'routine':
                subtype = reason

            # Intentional extras are restricted to the multi-signal stratum. Structural
            # overlaps (limit avoidance / above-profile amounts) are explicitly labeled.
            if scene and mode == 'multi_signal':
                # Network retries retain an established payee and ordinary amount even
                # in this stratum; network noise alone must not become synthetic theft.
                protected_retry = scene == 2 and subtype == 'network_retry'
                if not protected_retry and scene != 3 and rng.random() < generation['multi_new_payee_rate']:
                    old = beneficiaries[changes.get('beneficiary_id_hash', catalog['domestic'][0])]
                    bank = next(b for b in banks[a['split']] if b['id'] == old['beneficiary_bank_id'])
                    changes['beneficiary_id_hash'] = new_payee(a, t, f'extra-{j}', country=old['country'], category=old['category'], bank=bank)
                    injected.append('new_payee')
                if not protected_retry and scene not in [1, 2] and subtype != 'above_profile_range' and rng.random() < generation['multi_amount_shift_rate']:
                    changes['amount'] = round(a['typical_amount'] * rng.lognormvariate(math.log(5), .35), 2)
                    injected.append('amount_shift')
            if scene and mode == 'multi_signal' and not injected:
                mode = 'clean_single_scene'

            if 'amount' in changes:
                changes['amount'] = round(changes['amount'] * config['stress_amount_scale'], 2)
            # No unobservable scenario code is passed to the feature pipeline or risk-score function.
            e = payment(a, t, **changes)
            e['is_scored'] = True
            e['payment_purpose'] = 'customer_supplied'  # no secret mechanism text in online fields
            for field in ['customer_contact_context', 'customer_warning_response']:
                if rng.random() < config['context_missing_rate']:
                    e[field] = None
            truth = int(fraud)
            observed = 1 - truth if rng.random() < config['label_noise_rate'] else truth
            label = {'transaction_id': e['transaction_id'], 'scenario_truth': f'S{scene}' if scene else 'NONE',
                     'generation_mode': mode, 'episode_subtype': subtype,
                     'injected_signals': ';'.join(injected),
                     'is_fraud_synthetic': truth, 'training_label': observed,
                     'fraud_mechanism': reason if fraud else 'none',
                     'authorized_by_customer': not (fraud and scene == 4),
                     'scam_type': 'APP' if fraud and scene == 7 else '',
                     'mule_role': 'transit' if fraud and scene == 5 else '',
                     'flow_chain_id': f"chain-{e['transaction_id']}" if scene == 5 else '',
                     'benign_context': reason if not fraud else '',
                     'action_truth': 'UNSPECIFIED', 'gray_zone_truth': 'UNSPECIFIED',
                     'label_confidence': 1.0, 'seed_id': config['seed'],
                     'support_event_ids': ';'.join(s['transaction_id'] for s in support)}
            labels[e['transaction_id']] = label

    events.sort(key=lambda x: (x['event_time_utc'], x['transaction_id']))
    # Replay ledger: prevent negative balances using explicit external funding events.
    # These are ordinary observed credits, not hidden balance mutations.
    balances = {a['account_id_hash']: a['opening_balance'] for a in accounts}
    topups = []
    account_map = {a['account_id_hash']: a for a in accounts}
    for e in events:
        aid = e['account_id_hash']
        if e['event_kind'] == 'inflow':
            balances[aid] += e['amount']
        elif e['event_kind'] == 'payment' and e['status'] == 'settled':
            if balances[aid] < e['amount']:
                amount = max(account_map[aid]['opening_balance'], e['amount'] * 1.2)
                # A separate liquidity credit must not manufacture an instant S5
                # flow motif for every large S2/S8 request. It is booked well outside
                # the 30-minute flow window, remains visible in the event ledger,
                # and has no access to the fraud label.
                credit_time = datetime.fromisoformat(e['event_time_utc']) - timedelta(hours=6)
                credit = {'transaction_id': f"topup-{e['transaction_id']}", 'account_id_hash': aid,
                          'event_time_utc': iso(credit_time), 'available_at_utc': iso(credit_time),
                          'decision_time_utc': iso(credit_time), 'settled_at_utc': iso(credit_time + timedelta(seconds=1)),
                          'event_kind': 'inflow', 'split': e['split'], 'is_scored': False,
                          'status': 'settled',
                          'amount': round(amount, 2), 'currency': config['currency'],
                          'source_counterparty_id': f"{aid}-external-funding"}
                topups.append(credit)
                balances[aid] += credit['amount']
            balances[aid] -= e['amount']
    # Uniform raw-event schema, including credits inserted during ledger replay.
    template = dict(events[0])
    for e in topups:
        merged = {k: '' for k in template}
        merged.update(e)
        events.append(merged)
    events.sort(key=lambda x: (x['event_time_utc'], x['transaction_id']))
    return accounts, list(beneficiaries.values()), list(devices.values()), events, labels
