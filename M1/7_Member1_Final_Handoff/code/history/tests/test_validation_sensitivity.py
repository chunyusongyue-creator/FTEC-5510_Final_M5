import copy
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_validation_sensitivity import experiments
from candidates.rule_candidate_1_r3_synced import evaluate


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.base=json.loads((ROOT/'frozen/v1.2/config/default.json').read_text())
        self.row={'transaction_id':'fixture','history_txn_count':25,'amount':100,
                  'customer_segment':'Retail','available_balance':1000,'payee_name_match_status':'match'}

    def test_exact_bounded_global_grid(self):
        rows=[cfg['rules'] for _,group,cfg in experiments(self.base) if group=='global']
        self.assertEqual(len(rows),12)
        self.assertEqual(len({(r['review_threshold'],r['interaction_bonus'],r['missing_context_policy']) for r in rows}),12)
        for r in rows:
            changed={k for k in r if r[k]!=self.base['rules'][k]}
            self.assertTrue(changed<={'review_threshold','interaction_bonus','missing_context_policy'})

    def test_history_is_single_factor_only(self):
        rows=[cfg['rules'] for _,group,cfg in experiments(self.base) if group=='history_gate_only']
        self.assertEqual([r['profile_min_history'] for r in rows],[10,20,30])
        for r in rows:
            self.assertEqual({k:v for k,v in r.items() if k!='profile_min_history'},
                             {k:v for k,v in self.base['rules'].items() if k!='profile_min_history'})

    def test_original_config_immutable_and_defaults_repeat(self):
        original=copy.deepcopy(self.base)
        runs=experiments(self.base)
        self.assertEqual(self.base,original)
        self.assertEqual(sum(cfg==self.base for _,_,cfg in runs),2)

    def test_history_gate_changes_rule_eligibility_without_changing_row(self):
        self.row.update(history_txn_count=15,amount_vs_customer_median=6,amount_percentile_customer=1)
        row=copy.deepcopy(self.row)
        low=copy.deepcopy(self.base);low['rules']['profile_min_history']=10
        self.assertEqual(evaluate(self.row,low)['scene_scores']['S1'],30)
        self.assertEqual(evaluate(self.row,self.base)['scene_scores']['S1'],0)
        self.assertEqual(self.row,row)

    def test_missing_override_policy_has_real_effect(self):
        self.row['history_txn_count']=0
        score_only=copy.deepcopy(self.base);score_only['rules']['missing_context_policy']='score_only'
        self.assertEqual(evaluate(self.row,self.base)['action'],'REVIEW')
        self.assertEqual(evaluate(self.row,score_only)['action'],'PASS')

    def test_review_threshold_boundary_uses_same_scores(self):
        self.row.update(amount_vs_customer_median=3,amount_percentile_customer=.96)
        results=[]
        for threshold in [20,30,40]:
            cfg=copy.deepcopy(self.base);cfg['rules']['review_threshold']=threshold
            results.append(evaluate(self.row,cfg))
        self.assertEqual([r['total_score'] for r in results],[20,20,20])
        self.assertEqual([r['action'] for r in results],['REVIEW','PASS','PASS'])
