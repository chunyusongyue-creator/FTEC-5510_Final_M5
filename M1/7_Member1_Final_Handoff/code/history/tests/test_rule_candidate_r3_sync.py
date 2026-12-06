import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from candidates.rule_candidate_1 import evaluate as previous
from candidates.rule_candidate_1_r3_synced import evaluate as revised


class R3SyncTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'frozen/v1.2/config/default.json').read_text())
        self.row={'transaction_id':'boundary','history_txn_count':30,'amount':100,
                  'customer_segment':'Retail','available_balance':1000,
                  'payee_name_match_status':'match','txn_count_p95':3,
                  'sum_amount_p95':500,'txn_count_window':1,'sum_amount_window':600,
                  'round_amount_flag':True,'limit_proximity':.9}

    def hits(self,fn=revised):
        return {h['rule_id'] for h in fn(self.row,self.config)['rule_hits']}

    def test_single_large_round_payment_no_longer_qualifies_for_r3(self):
        self.assertIn('S2-R3',self.hits(previous))
        self.assertNotIn('S2-R1',self.hits())
        self.assertNotIn('S2-R2',self.hits())
        self.assertNotIn('S2-R3',self.hits())

    def test_r1_amount_branch_with_two_payments_qualifies_for_r3(self):
        self.row['txn_count_window']=2
        self.assertTrue({'S2-R1','S2-R3'} <= self.hits())

    def test_r1_count_branch_qualifies_for_r3(self):
        self.row.update(txn_count_window=3,sum_amount_window=100)
        self.assertTrue({'S2-R1','S2-R3'} <= self.hits())

    def test_r2_alone_can_qualify_for_r3(self):
        self.row.update(sum_amount_window=100,txn_count_window=2,
                        inter_arrival_sec=10,same_payee_count_window=3)
        self.assertNotIn('S2-R1',self.hits())
        self.assertTrue({'S2-R2','S2-R3'} <= self.hits())

    def test_round_and_limit_conditions_still_required(self):
        self.row['txn_count_window']=2
        for field,value in [('round_amount_flag',False),('limit_proximity',.899)]:
            original=self.row[field]
            self.row[field]=value
            self.assertIn('S2-R1',self.hits())
            self.assertNotIn('S2-R3',self.hits())
            self.row[field]=original

    def test_no_other_rule_changes_across_boundary_grid(self):
        for count in [1,2,3,4]:
            for amount in [499,500,600]:
                self.row.update(txn_count_window=count,sum_amount_window=amount,
                                category_novelty=.7,time_novelty=.7)
                a,b=previous(self.row,self.config),revised(self.row,self.config)
                self.assertEqual([h for h in a['rule_hits'] if h['rule_id']!='S2-R3'],
                                 [h for h in b['rule_hits'] if h['rule_id']!='S2-R3'])


if __name__=='__main__':
    unittest.main()
