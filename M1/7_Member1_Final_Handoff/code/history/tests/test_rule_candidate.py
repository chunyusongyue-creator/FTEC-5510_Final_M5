import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'frozen/v1.2/src'))
from payment_risk.rules import evaluate as original
from candidates.rule_candidate_1 import evaluate as candidate


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'frozen/v1.2/config/default.json').read_text())
        self.row={'transaction_id':'fixture','history_txn_count':30,'amount':100,
                  'customer_segment':'Retail','available_balance':1000,
                  'payee_name_match_status':'match','txn_count_p95':3,
                  'sum_amount_p95':500,'txn_count_window':1,'sum_amount_window':600}

    def hits(self,evaluator):
        return {h['rule_id'] for h in evaluator(self.row,self.config)['rule_hits']}

    def test_single_large_payment_loses_only_s2_r1(self):
        self.assertIn('S2-R1',self.hits(original))
        self.assertNotIn('S2-R1',self.hits(candidate))
        self.assertEqual(original(self.row,self.config)['action'],'PASS')

    def test_amount_window_branch_requires_two_payments_at_boundary(self):
        self.row.update(txn_count_window=2,sum_amount_window=500)
        self.assertIn('S2-R1',self.hits(candidate))
        self.row['sum_amount_window']=499
        self.assertNotIn('S2-R1',self.hits(candidate))

    def test_count_branch_keeps_original_threshold(self):
        self.row.update(txn_count_window=3,sum_amount_window=100)
        self.assertIn('S2-R1',self.hits(candidate))

    def test_s8_trigger_same_but_20_becomes_30(self):
        self.row.update(txn_count_window=1,sum_amount_window=100,
                        category_novelty=.7,time_novelty=.7)
        self.assertEqual(original(self.row,self.config)['scene_scores']['S8'],20)
        self.assertEqual(candidate(self.row,self.config)['scene_scores']['S8'],30)
        self.assertEqual(candidate(self.row,self.config)['action'],'REVIEW')
        self.row['time_novelty']=.699
        self.assertNotIn('S8-R1',self.hits(candidate))
        self.row.update(time_novelty=.7,history_txn_count=19)
        self.assertNotIn('S8-R1',self.hits(candidate))

    def test_s2_r3_is_not_changed_by_r1_only_request(self):
        self.row.update(round_amount_flag=True,limit_proximity=.95)
        self.assertIn('S2-R3',self.hits(original))
        self.assertIn('S2-R3',self.hits(candidate))


if __name__=='__main__':
    unittest.main()
