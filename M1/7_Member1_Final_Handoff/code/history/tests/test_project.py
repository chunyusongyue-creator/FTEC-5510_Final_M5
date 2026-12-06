import copy
import json
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from payment_risk.generator import generate
from payment_risk.features import build_features, MODEL_FEATURES, FORBIDDEN
from payment_risk.rules import evaluate
from payment_risk.evaluation import choose_threshold, cluster_bootstrap, metrics
from payment_risk.tools import InvestigationTools


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'config/default.json').read_text())
        self.f = {'transaction_id': 'test', 'history_txn_count': 40, 'amount': 100,
                  'customer_segment': 'Retail', 'available_balance': 1000,
                  'payee_name_match_status': 'match'}

    def test_scene_dedup_and_high_score_no_decline(self):
        self.f.update(amount_vs_customer_median=6, amount_percentile_customer=1, balance_ratio=.8)
        r = evaluate(self.f, self.config)
        self.assertEqual(r['scene_scores']['S1'], 30)
        self.assertEqual(r['total_score'], 30)
        self.assertEqual(r['action'], 'REVIEW')

    def test_exact_action_boundary(self):
        self.f.update(payee_name_match_status='mismatch')
        for threshold, expected in [(31, 'PASS'), (30, 'REVIEW')]:
            self.config['rules']['review_threshold'] = threshold
            self.assertEqual(evaluate(self.f, self.config)['action'], expected)

    def test_29_30_boundary(self):
        self.config['rules']['scene_cap'] = 29
        self.f['payee_name_match_status'] = 'mismatch'
        self.assertEqual(evaluate(self.f, self.config)['action'], 'PASS')
        self.config['rules']['scene_cap'] = 30
        self.assertEqual(evaluate(self.f, self.config)['action'], 'REVIEW')

    def test_candidate_control_off_until_approved(self):
        self.f['account_blocked'] = True
        self.assertEqual(evaluate(self.f, self.config)['action'], 'PASS')
        self.config['rules']['approved_hard_controls'] = ['account_blocked']
        self.assertEqual(evaluate(self.f, self.config)['action'], 'DECLINE')

    def test_no_history_not_anomaly_score(self):
        self.f.update(history_txn_count=0, amount_vs_customer_median=50, amount_percentile_customer=1)
        r = evaluate(self.f, self.config)
        self.assertEqual(r['total_score'], 0)
        self.assertEqual(r['action'], 'REVIEW')

    def test_network_retry_does_not_trigger_repeat_rule(self):
        self.f.update(inter_arrival_sec=10, same_payee_count_window=4, verified_network_retry=True)
        self.assertNotIn('S2-R2', [h['rule_id'] for h in evaluate(self.f, self.config)['rule_hits']])

    def test_interaction_at_most_once_and_global_cap(self):
        self.f.update(amount_vs_customer_median=6, amount_percentile_customer=1,
                      is_first_payee=True, beneficiary_age_days=1, payee_prior_txn_count_30d=0,
                      payee_name_match_status='mismatch', sca_result='success', instruction_urgency='high',
                      customer_contact_context='remote_guidance', funds_latency_sec=20, in_out_ratio=.9,
                      source_counterparty_count=4, new_payee_count=4, category_novelty=.9, time_novelty=.9)
        r = evaluate(self.f, self.config)
        self.assertEqual(len(r['interaction_ids']), 3)
        self.assertEqual(r['interaction_bonus'], 10)
        self.assertEqual(r['total_score'], 100)
        self.assertEqual(r['action'], 'REVIEW')

    def test_undefined_flow_is_not_zero_or_risk(self):
        self.f.update(in_out_ratio=None, funds_latency_sec=None)
        self.assertEqual(evaluate(self.f, self.config)['scene_scores']['S5'], 0)

    def test_domestic_transaction_cannot_trigger_cross_border_rule(self):
        self.f.update(is_cross_border=False, amount_vs_corridor=10, beneficiary_bank_risk=1)
        self.assertEqual(evaluate(self.f, self.config)['scene_scores']['S6'], 0)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / 'config/default.json').read_text())
        cls.config.update(accounts=30, transactions=600, fraud_rate=.15, history_per_account=25)
        cls.data = generate(cls.config)
        cls.features = build_features(*cls.data[:4], cls.config)

    def test_seed_reproducibility(self):
        self.assertEqual(self.data, generate(self.config))

    def test_policy_thresholds_do_not_assign_generator_truth(self):
        changed = copy.deepcopy(self.config)
        changed['rules']['review_threshold'] = 99
        changed['rules']['amount_deviation_medium'] = 999
        changed['rules']['payee_network_risk_high'] = 0
        self.assertEqual(self.data, generate(changed))

    def test_bank_properties_are_consistent_across_payees(self):
        bank_risks = {}
        for payee in self.data[1]:
            key = payee['beneficiary_bank_id']
            if key in bank_risks:
                self.assertEqual(payee['bank_risk'], bank_risks[key])
            bank_risks[key] = payee['bank_risk']

    def test_support_payments_do_not_predate_payee_registration(self):
        payees = {p['beneficiary_id_hash']: p for p in self.data[1]}
        devices = {d['device_id_hash']: d for d in self.data[2]}
        for event in self.data[3]:
            if event['event_kind'] == 'payment':
                self.assertLessEqual(payees[event['beneficiary_id_hash']]['created_at_utc'], event['event_time_utc'])
                self.assertLessEqual(devices[event['device_id_hash']]['first_seen_utc'], event['event_time_utc'])

    def test_clean_non_payee_scenarios_do_not_force_first_payee(self):
        rows, labels = self.features[0], self.data[4]
        checked = 0
        for row in rows:
            label = labels[row['transaction_id']]
            if label['scenario_truth'] in {'S5', 'S6', 'S7', 'S8'} and label['generation_mode'] == 'clean_single_scene' and row['history_txn_count'] >= 20:
                checked += 1
                self.assertFalse(row['is_first_payee'])
        self.assertGreater(checked, 0)

    def test_network_retries_keep_ordinary_amount_and_same_intent(self):
        events = {e['transaction_id']: e for e in self.data[3]}
        accounts = {a['account_id_hash']: a for a in self.data[0]}
        checked = 0
        for label in self.data[4].values():
            if label['episode_subtype'] != 'network_retry':
                continue
            checked += 1
            event = events[label['transaction_id']]
            self.assertLessEqual(event['amount'], accounts[event['account_id_hash']]['typical_amount'] * 1.5 + .01)
            for key in label['support_event_ids'].split(';'):
                self.assertEqual(events[key]['payment_intent_id'], event['payment_intent_id'])
                self.assertEqual(events[key]['status'], 'network_failed')
        self.assertGreater(checked, 0)

    def test_liquidity_credits_do_not_create_instant_current_flow(self):
        events = {e['transaction_id']: e for e in self.data[3]}
        for event in events.values():
            if event['transaction_id'].startswith('topup-'):
                related = events[event['transaction_id'][6:]]
                delta = datetime.fromisoformat(related['event_time_utc']) - datetime.fromisoformat(event['event_time_utc'])
                self.assertGreaterEqual(delta.total_seconds(), 3600)

    def test_structuring_and_profile_exposure_mark_intrinsic_overlap(self):
        checked = 0
        for label in self.data[4].values():
            if label['episode_subtype'] in {'structuring_limit_avoidance', 'above_profile_range'}:
                checked += 1
                self.assertEqual(label['generation_mode'], 'multi_signal')
                self.assertIn('intrinsic_', label['injected_signals'])
        self.assertGreater(checked, 0)

    def test_ground_truth_not_needed_for_features(self):
        before = copy.deepcopy(self.features)
        changed = copy.deepcopy(self.data[4])
        for label in changed.values():
            label['is_fraud_synthetic'] = 1 - label['is_fraud_synthetic']
        self.assertEqual(before, build_features(*self.data[:4], self.config))
        self.assertFalse(set(MODEL_FEATURES) & FORBIDDEN)

    def test_future_event_cannot_change_earlier_features(self):
        accounts, payees, devices, events, _ = self.data
        modified = copy.deepcopy(events)
        future = copy.deepcopy(next(x for x in events if x['event_kind'] == 'payment'))
        future.update(transaction_id='future-poison', event_time_utc='2030-01-01T00:00:00.000+00:00',
                      available_at_utc='2030-01-01T00:00:00.000+00:00', decision_time_utc='2030-01-01T00:00:00.000+00:00',
                      settled_at_utc='2030-01-01T00:00:01.000+00:00', amount=1e12, is_scored=False)
        modified.append(future)
        self.assertEqual(self.features, build_features(accounts, payees, devices, modified, self.config))

    def test_split_entities_do_not_overlap(self):
        for rows, key in [(self.data[0], 'account_id_hash'), (self.data[1], 'beneficiary_id_hash'), (self.data[2], 'device_id_hash')]:
            sets = {s: {r[key] for r in rows if r['split'] == s} for s in ['train', 'validation', 'test']}
            self.assertFalse(sets['train'] & sets['test'])
            self.assertFalse(sets['train'] & sets['validation'])

    def test_delayed_context_and_tool_gate(self):
        initial, enriched, _ = self.features
        index = {x['transaction_id']: x for x in enriched}
        tools = InvestigationTools(self.data[3], initial, enriched)
        count = 0
        for row in initial:
            late = index[row['transaction_id']]
            if late['evidence_time_utc'] > row['decision_time_utc']:
                count += 1
                self.assertIsNone(row['customer_warning_response'])
                self.assertEqual(tools.customer_interaction(row['transaction_id'], row['decision_time_utc'])['status'], 'not_yet_available')
        self.assertGreater(count, 0)

    def test_features_respect_projected_flow_identity(self):
        for row in self.features[0]:
            self.assertAlmostEqual(row['projected_outflow_sum_window'], row['outflow_sum_window'] + row['amount'], places=2)
            self.assertGreaterEqual(row['available_balance'] + .01, row['amount'])


class StatisticsTests(unittest.TestCase):
    def test_team_log_rejects_inconsistent_cohort(self):
        sys.path.insert(0, str(ROOT))
        from analyze_team_results import validate
        base = {'dataset_version': 'v1', 'run_id': 'r1', 'model': 'B', 'transaction_id': 't1',
                'account_id_hash': 'a1', 'y_true': '1', 'action': 'REVIEW', 'latency_ms': '10'}
        other = dict(base, model='C', transaction_id='t2')
        with self.assertRaises(ValueError):
            validate([base, other])

    def test_team_log_rejects_unknown_latency(self):
        sys.path.insert(0, str(ROOT))
        from analyze_team_results import validate
        row = {'dataset_version': 'v1', 'run_id': 'r1', 'model': 'B', 'transaction_id': 't1',
               'account_id_hash': 'a1', 'y_true': '1', 'action': 'REVIEW', 'latency_ms': ''}
        with self.assertRaises(ValueError):
            validate([row])

    def test_encoder_fits_only_training_medians_and_vocabulary(self):
        from payment_risk.models import Encoder
        encoder = Encoder()
        encoder.fit_transform([{'amount': 10, 'customer_segment': 'Retail'}, {'amount': 20, 'customer_segment': 'Retail'}])
        encoder.transform([{'amount': 1e9, 'customer_segment': 'future_category'}])
        self.assertEqual(encoder.medians['amount'], 15)
        self.assertNotIn('customer_segment=future_category', encoder.vectorizer.get_feature_names_out())

    def test_undefined_precision_is_not_fabricated(self):
        m = metrics([0, 1], [0, 0])
        self.assertIsNone(m['precision'])
        self.assertEqual(m['recall'], 0)

    def test_threshold_is_selected_from_validation(self):
        threshold, m = choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], max_fpr=0)
        self.assertGreater(threshold, .2)
        self.assertEqual(m['recall'], 1)

    def test_identical_paired_models_have_zero_difference_interval(self):
        result = cluster_bootstrap([0, 1, 0, 1], {'B': [0, 1, 1, 0], 'B_plus': [0, 1, 1, 0]}, ['a', 'a', 'b', 'b'], 100)
        self.assertEqual(result['B_plus_minus_B']['recall']['low'], 0)
        self.assertEqual(result['B_plus_minus_B']['recall']['high'], 0)


if __name__ == '__main__':
    unittest.main()
