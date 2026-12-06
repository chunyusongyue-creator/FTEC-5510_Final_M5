import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import finalize_rule_policy as workflow


class FinalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.evaluate,self.config=workflow.load_policy(workflow.PREPARED)
        self.row={'transaction_id':'fixture','history_txn_count':30,'amount':100,
                  'customer_segment':'Retail','available_balance':1000,'payee_name_match_status':'match'}

    def test_final_four_parameters(self):
        self.assertEqual({k:self.config['rules'][k] for k in ['review_threshold','interaction_bonus','profile_min_history','missing_context_policy']},
                         {'review_threshold':30,'interaction_bonus':10,'profile_min_history':20,'missing_context_policy':'score_only'})

    def test_missing_history_records_uncertainty_without_automatic_review(self):
        self.row['history_txn_count']=0
        r=self.evaluate(self.row,self.config)
        self.assertEqual(r['action'],'PASS')
        self.assertIn('insufficient_customer_history',r['missing_reasons'])
        self.assertTrue(r['uncertainty'])

    def test_high_score_is_review_with_versioned_severity(self):
        self.row['payee_name_match_status']='mismatch'
        r=self.evaluate(self.row,self.config)
        self.assertEqual(r['action'],'REVIEW')
        self.assertEqual(r['total_score'],30)
        self.assertEqual(r['rule_hits'][0]['severity'],'High')
        self.assertEqual(r['rule_hits'][0]['parameter_version'],'teammate-v1.2-final')

    def test_test_evaluation_requires_verified_freeze_before_reading_inputs(self):
        with patch.object(workflow,'verify_final',side_effect=ValueError('not frozen')):
            with self.assertRaisesRegex(ValueError,'not frozen'):
                workflow.evaluate_split('test',Path('nonexistent'),Path('nonexistent_output'))

    def test_frozen_rule_tampering_is_rejected(self):
        (ROOT/'.cache').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache') as name:
            d=Path(name);f=d/'final';f.mkdir();data=d/'data';data.mkdir()
            (f/'rules.py').write_text('original')
            (data/'FORMAL_DATA_MANIFEST.json').write_text('{}')
            (f/'FREEZE.json').write_text(json.dumps({'sha256':{'rules.py':workflow.sha(f/'rules.py')},
                'formal_data_manifest_sha256':workflow.sha(data/'FORMAL_DATA_MANIFEST.json'),'validation_sha256':{}}))
            with patch.object(workflow,'FINAL',f),patch.object(workflow,'DATA',data):
                workflow.verify_final()
                (f/'rules.py').write_text('changed')
                with self.assertRaisesRegex(ValueError,'最终规则发生改变'):
                    workflow.verify_final()


if __name__=='__main__':unittest.main()
