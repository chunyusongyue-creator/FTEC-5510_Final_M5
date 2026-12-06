"""Regression checks for the first-round review, using independent test fixtures.

These controlled fixtures test the simulator, not model performance. They are
never added to the training/test data or used to choose model thresholds.
"""
import copy
import json
import statistics
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from payment_risk.generator import generate
from payment_risk.features import build_features
from payment_risk.rules import evaluate
from payment_risk.tools import InvestigationTools


class ReviewRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / 'config/default.json').read_text())
        cls.fixtures = {}
        # One scored episode per account isolates the intended mechanism from
        # previous risk episodes. Two fixed seeds make this reproducible.
        for scene in [2, 3, 4, 5, 6, 7, 8]:
            cls.fixtures[scene] = []
            for seed in [8101, 8102]:
                cfg = copy.deepcopy(cls.config)
                cfg.update(seed=seed, accounts=120, transactions=120,
                           fraud_rate=.5, hard_negative_rate=1,
                           cold_start_rate=0, context_missing_rate=0)
                cfg['generation']['multi_signal_rate'] = 0
                cfg['scenario_weights'] = [int(i == scene) for i in range(1, 9)]
                data = generate(cfg)
                initial, enriched, _ = build_features(*data[:4], cfg)
                cls.fixtures[scene].append((cfg, data, initial, enriched))

    def rows(self, scene, truth):
        return [r for _, data, _, enriched in self.fixtures[scene]
                for r in enriched if data[4][r['transaction_id']]['is_fraud_synthetic'] == truth]

    def hit_rate(self, scene, truth, rule):
        rows = self.rows(scene, truth)
        self.assertGreater(len(rows), 50)
        return sum(any(h['rule_id'] == rule for h in evaluate(r, self.config)['rule_hits'])
                   for r in rows) / len(rows)

    def test_clean_scenes_use_existing_payees_and_no_injected_extras(self):
        for scene in [5, 6, 7, 8]:
            for _, data, _, enriched in self.fixtures[scene]:
                for row in enriched:
                    label = data[4][row['transaction_id']]
                    if label['generation_mode'] == 'clean_single_scene':
                        self.assertFalse(row['is_first_payee'])
                        self.assertEqual(label['injected_signals'], '')

    def test_s2_retry_and_batch_are_ordinary_but_structuring_reaches_r3(self):
        seen = set()
        for cfg, data, _, enriched in self.fixtures[2]:
            accounts = {a['account_id_hash']: a for a in data[0]}
            for row in enriched:
                label = data[4][row['transaction_id']]
                subtype = label['episode_subtype']
                seen.add(subtype)
                hits = {h['rule_id'] for h in evaluate(row, cfg)['rule_hits']}
                if subtype in {'network_retry', 'legitimate_batch'}:
                    self.assertFalse(row['is_first_payee'])
                    self.assertLessEqual(row['amount'], 1.5 * accounts[row['account_id_hash']]['typical_amount'] + .01)
                if subtype == 'network_retry':
                    self.assertTrue(row['verified_network_retry'])
                    self.assertEqual(row['txn_count_window'], 1)
                    self.assertNotIn('S2-R2', hits)
                if subtype == 'structuring_limit_avoidance':
                    self.assertIn('S2-R3', hits)
        self.assertTrue({'network_retry', 'legitimate_batch', 'structuring_limit_avoidance'} <= seen)

    def test_s4_combined_anomalies_are_more_common_in_fraud_with_overlap(self):
        benign, fraud = self.rows(4, 0), self.rows(4, 1)
        self.assertGreater(statistics.mean(r['session_risk'] for r in fraud),
                           statistics.mean(r['session_risk'] for r in benign) + .15)
        for truth in [0, 1]:
            subtypes = [l['episode_subtype'] for _, data, _, _ in self.fixtures[4]
                        for l in data[4].values() if l['is_fraud_synthetic'] == truth]
            self.assertIn('combined_session_anomalies', subtypes)
            self.assertTrue(any(s != 'combined_session_anomalies' for s in subtypes))

    def test_s3_name_match_separation_preserves_overlap(self):
        rates = {}
        for truth in [0, 1]:
            rows = self.rows(3, truth)
            statuses = [r['payee_name_match_status'] for r in rows]
            self.assertEqual(set(statuses), {'match', 'partial_match', 'mismatch'})
            rates[truth] = statuses.count('mismatch') / len(statuses)
        self.assertGreater(rates[1], rates[0] + .2)
        self.assertGreater(self.hit_rate(3, 1, 'S3-R2'), self.hit_rate(3, 0, 'S3-R2'))

    def test_s3_adjustment_changes_only_name_match_observations(self):
        cfg = copy.deepcopy(self.config)
        cfg.update(accounts=60, transactions=1200, fraud_rate=.3)
        updated = generate(cfg)
        cfg['generation']['s3_fraud_name_match_weights'] = [.35, .25, .4]
        previous = generate(cfg)
        for index in [0, 2, 3, 4]:
            self.assertEqual(updated[index], previous[index])
        changes = 0
        for new, old in zip(updated[1], previous[1]):
            if new['name_match_status'] != old['name_match_status']:
                changes += 1
            self.assertEqual({k: v for k, v in new.items() if k != 'name_match_status'},
                             {k: v for k, v in old.items() if k != 'name_match_status'})
        self.assertGreater(changes, 0)

    def test_s5_observed_flow_distributions_and_rule_coverage(self):
        benign, fraud = self.rows(5, 0), self.rows(5, 1)
        self.assertLess(statistics.median(r['funds_latency_sec'] for r in fraud),
                        statistics.median(r['funds_latency_sec'] for r in benign))
        for key in ['source_counterparty_count', 'new_payee_count', 'in_out_ratio']:
            self.assertGreater(statistics.mean(r[key] for r in fraud),
                               statistics.mean(r[key] for r in benign))
        self.assertGreater(self.hit_rate(5, 1, 'S5-R2'), self.hit_rate(5, 0, 'S5-R2') + .15)
        # Fast and delayed flow must remain possible in both classes.
        for rows in [benign, fraud]:
            self.assertTrue(any(r['funds_latency_sec'] <= 300 for r in rows))
            self.assertTrue(any(r['funds_latency_sec'] > 300 for r in rows))

    def test_s6_existing_corridors_allow_ratios_and_r2_coverage(self):
        benign, fraud = self.rows(6, 0), self.rows(6, 1)
        for rows in [benign, fraud]:
            self.assertTrue(all(r['amount_vs_corridor'] is not None for r in rows))
            self.assertTrue(any(r['corridor_novelty'] < .8 for r in rows))
            self.assertTrue(any(r['corridor_novelty'] >= .8 for r in rows))
        for key in ['corridor_novelty', 'beneficiary_bank_risk', 'amount_vs_corridor']:
            self.assertGreater(statistics.mean(r[key] for r in fraud),
                               statistics.mean(r[key] for r in benign))
        self.assertGreater(self.hit_rate(6, 1, 'S6-R2'), self.hit_rate(6, 0, 'S6-R2') + .15)

    def test_s8_joint_shift_and_above_profile_r2_are_observable(self):
        self.assertGreater(self.hit_rate(8, 1, 'S8-R1'), self.hit_rate(8, 0, 'S8-R1') + .15)
        self.assertGreater(self.hit_rate(8, 1, 'S8-R2'), self.hit_rate(8, 0, 'S8-R2') + .15)
        for cfg, data, _, enriched in self.fixtures[8]:
            for row in enriched:
                if data[4][row['transaction_id']]['episode_subtype'] == 'above_profile_range':
                    self.assertGreater(row['amount'], row['normal_amount_upper'])
                    self.assertIn('S8-R2', {h['rule_id'] for h in evaluate(row, cfg)['rule_hits']})

    def test_s7_evidence_time_boundaries_and_frozen_history(self):
        for cfg, data, initial, enriched in self.fixtures[7]:
            tool = InvestigationTools(data[3], initial, enriched)
            raw = {e['transaction_id']: e for e in data[3]}
            for early, late in zip(initial, enriched):
                event = raw[early['transaction_id']]
                t = datetime.fromisoformat(early['decision_time_utc'])
                self.assertEqual(datetime.fromisoformat(event['context_available_at_utc']), t + timedelta(seconds=5))
                self.assertEqual(datetime.fromisoformat(event['warning_available_at_utc']), t + timedelta(seconds=8))
                self.assertIsNone(early['customer_contact_context'])
                self.assertIsNone(early['customer_warning_response'])
                self.assertEqual(evaluate(early, cfg)['scene_scores']['S7'], 0)
                for seconds in [0, 5, 7.999]:
                    self.assertEqual(tool.customer_interaction(early['transaction_id'],
                        (t + timedelta(seconds=seconds)).isoformat(timespec='milliseconds'))['status'], 'not_yet_available')
                released = tool.customer_interaction(early['transaction_id'], late['evidence_time_utc'])
                self.assertEqual(released['customer_warning_response'], event['customer_warning_response'])
                for key in early.keys() - {'customer_contact_context', 'customer_warning_response', 'evidence_time_utc'}:
                    self.assertEqual(early[key], late[key])


if __name__ == '__main__':
    unittest.main()
