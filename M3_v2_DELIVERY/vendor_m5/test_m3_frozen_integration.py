"""对正式冻结 M1/M3/M5 的联调回归；不调用外网、无需 LightGBM。"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import unittest

from m5_adapters import assemble_m1_m3
from m5_experiments import _row_for_mode, run_mode
from m5_agent import InvestigationAgent
from router import route, RouterConfig, State

ROOT = Path(__file__).resolve().parent.parent
M1 = ROOT / '最终版' / '7_Member1_Final_Handoff'
M3 = ROOT / '02_给M5_集成实现'


class TestOfficialFrozen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (M3 / '模型与概率/thresholds.json').open(encoding='utf-8') as f:
            cls.freeze = json.load(f)
        cls.b = cls.freeze['thresholds']['B']['t_low']
        cls.bp = cls.freeze['thresholds']['B+']['t_low']
        cls.rows = assemble_m1_m3(M1, M3 / '模型与概率/predictions/test_probs.csv',
                                  split='test', calibrated_provenance='M3-FREEZE-1')

    def test_01_hash_and_modules_unmodified(self):
        for rel, expected in self.freeze['data_sha256'].items():
            with self.subTest(rel=rel):
                self.assertEqual(hashlib.sha256((M1 / 'data' / rel).read_bytes()).hexdigest(), expected)
        for basename in ('router.py', 'models.py'):
            self.assertEqual((M3 / basename).read_bytes(), (ROOT / 'M5' / basename).read_bytes())

    def test_02_no_future_probability_for_c(self):
        self.assertEqual(len(self.rows), 6000)
        for r in self.rows:
            self.assertEqual(r['p'], r['p_b'])
            self.assertEqual(_row_for_mode(r, 'C')['p'], r['p_b'])
            self.assertEqual(_row_for_mode(r, 'B+')['p'], r['p_bplus'])
            self.assertEqual(r['evidence_context']['tools']['recent_transactions']['source'],
                             'M1_initial_base_features_E1')
            self.assertNotIn('customer_warning_response',
                             json.dumps(r['evidence_context'], ensure_ascii=False))

    def test_03_frozen_m3_bplus_routes_identical(self):
        cfg = RouterConfig(t_low=self.bp, t_high=1.0)
        ref = {}
        with (M3 / '模型与概率/predictions/test_probs.csv').open(encoding='utf-8') as f:
            for p in csv.DictReader(f):
                d = route({'p': float(p['p_bplus']),
                           'total_score': int(p['total_score']),
                           'missing_key_fields': p['missing_key_fields'] == '1'}, cfg)
                ref[p['transaction_id']] = d.state
        cnt = Counter()
        for r in self.rows:
            d = route(dict(r, p=r['p_bplus']), cfg)
            self.assertEqual(d.state, ref[r['transaction_id']])
            cnt[d.state.value] += 1
        self.assertEqual(dict(cnt), {'PASS': 5336, 'REVIEW_HUMAN': 603, 'REVIEW_AGENT': 61})

    def test_04_initial_c_and_b_have_same_disabled_result(self):
        b, _ = run_mode(self.rows, 'B', InvestigationAgent(None), t_low_b=self.b,
                        t_low_bplus=self.bp)
        c, _ = run_mode(self.rows, 'C', InvestigationAgent(None), t_low_b=self.b,
                        t_low_bplus=self.bp)
        self.assertEqual([x['decision_state'] for x in b],
                         [x['decision_state'] for x in c])
        self.assertTrue(any(x['agent_invoked'] for x in c))
        self.assertTrue(all(x['agent_model_calls'] == 0 for x in c))


if __name__ == '__main__':
    unittest.main()
