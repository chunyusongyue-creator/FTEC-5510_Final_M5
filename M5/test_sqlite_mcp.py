"""MCP source integrity, temporal isolation, split isolation and fail-closed tests."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
import unittest

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'MCP'))
from store import HistoryStore, StoreError, TOOLS
from m5_mcp_client import make_handlers
from m5_tools import ToolRegistry
from m5_agent import InvestigationAgent
from m5_pipeline import DecisionPipeline
from m5_adapters import assemble_m1_m3
from router import RouterConfig, route, State

DB=ROOT/'MCP/data/bank_history.sqlite3'
TX='v1p2-s20261107-e00060395'


class TestSyntheticSQLiteMCP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=HistoryStore(DB,'validation')

    @classmethod
    def tearDownClass(cls):cls.store.close()

    def test_only_allowlisted_source_columns_and_no_labels(self):
        con=sqlite3.connect(f'file:{DB.resolve().as_posix()}?mode=ro',uri=True)
        names={x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({'accounts','beneficiaries','devices','events','metadata'}.issubset(names))
        self.assertTrue({'device_auth_events','beneficiary_verifications',
                         'customer_confirmations'}.issubset(names))
        allcols=[x[1].lower() for name in names for x in con.execute(f'PRAGMA table_info({name})')]
        for forbidden in ('is_fraud','training_label','truth_for_evaluation',
                          'customer_warning_response','customer_contact_context',
                          'fraud_mechanism','p_bplus','p_b','y_true','generator_truth'):
            self.assertNotIn(forbidden,allcols)
        self.assertEqual(con.execute('SELECT COUNT(*) FROM events').fetchone()[0],75614)
        con.close()

    def test_one_readonly_query_per_whitelisted_tool(self):
        for name in TOOLS:
            obj=self.store.call(name,TX)
            self.assertEqual(obj['verified'],False)
            self.assertEqual(obj['strength'],'E1')
            self.assertEqual(obj['exclusions'],[])
            self.assertTrue(obj['data']['as_of_utc'])
            self.assertNotIn('y_true',json.dumps(obj))

    def test_reject_other_split_and_unknown_tool(self):
        with self.assertRaises(StoreError):
            self.store.call('velocity','v1p2-s20261107-e00071824')  # Test ID
        with self.assertRaises(StoreError):
            self.store.call('raw_sql',TX)
        with self.assertRaises(StoreError):
            self.store.call('velocity',TX+"' OR 1=1 --")

    def test_no_history_after_transaction_decision(self):
        for name,key in [('recent_transactions','recent_events'),
                         ('device_history','prior_device_events'),
                         ('beneficiary_history','prior_payee_events')]:
            evidence=self.store.call(name,TX)['data']
            cutoff=evidence['as_of_utc']
            for row in evidence[key]:
                self.assertLess(row['event_time_utc'],cutoff)
                orig=self.store._one('SELECT available_at_utc,split FROM events WHERE transaction_id=?',
                                     (row['transaction_id'],))
                self.assertLessEqual(orig['available_at_utc'],cutoff)
                self.assertEqual(orig['split'],'validation')

    def test_tool_registry_over_mcp_stdio(self):
        reg=ToolRegistry(make_handlers(DB,'validation'))
        for name in TOOLS:
            obs=reg.run(name,{'transaction_id':TX})
            self.assertFalse(obs.missing)
            self.assertEqual(obs.exclusions,[])
            self.assertTrue(all(x['strength']=='E1' and not x['verified'] for x in obs.evidence))

    def test_llm_investigation_mock_through_mcp_cannot_auto_pass(self):
        class Planner:
            def __init__(self):self.calls=0
            def decide(self,state,timeout_s):
                self.calls+=1
                if self.calls==1:
                    return {'action':'call_tool','tool':'velocity'}
                return {'action':'finish','verdict':'supports_pass',
                        'evidence_ids':['velocity.previous_1h_payment_count'],
                        'exclusion_ids':[],'confidence':0.99}
        rows=assemble_m1_m3(ROOT/'M1/7_Member1_Final_Handoff',
                            ROOT/'M3_v2_DELIVERY/probabilities/val_probs.csv',
                            split='validation',calibrated_provenance='M3-V2-INITIAL-1')
        config=RouterConfig(t_low=.1700167392413466)
        row=next(r for r in rows if route(dict(r,p=r['p_b']),config).state==State.REVIEW_AGENT)
        result=DecisionPipeline(config,InvestigationAgent(Planner(),
               ToolRegistry(make_handlers(DB,'validation')))).process(row,mode='C')
        self.assertEqual(result.trace['initial_state'],'REVIEW_AGENT')
        self.assertEqual(result.trace['agent_tools_called'],['velocity'])
        self.assertTrue(result.trace['agent_llm_completed'])
        self.assertEqual(result.decision.state,State.REVIEW_HUMAN)
        self.assertEqual(result.trace['agent_verdict'],'inconclusive')
        self.assertEqual(result.trace['agent_model_verdict'],'supports_pass')
        self.assertEqual(result.trace['agent_verdict_override_reason'],
                         'insufficient_verified_exclusionary_evidence')
        self.assertEqual(result.trace['agent_strength'],'E1')
        self.assertEqual(result.trace['agent_model_calls'],2)
        # MCP 证据必须真的到达 trace，并保留来源/时点/等级；E1 不能升级。
        self.assertTrue(result.trace['agent_evidence'])
        for ev in result.trace['agent_evidence']:
            self.assertEqual(ev['source'],'M1_frozen_synthetic_history_SQLite_MCP')
            self.assertFalse(ev['verified'])
            self.assertEqual(ev['strength'],'E1')
            self.assertTrue(ev['observed_at'])
            self.assertEqual(ev['source_tool'],'velocity')
        self.assertTrue(result.trace['agent_tool_timing'])
        self.assertEqual(result.trace['agent_tool_timing'][0]['tool'],'velocity')
        self.assertFalse(result.trace['agent_evidence_sufficient'])

    def test_no_write_allowed(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.store.con.execute('DELETE FROM events')

if __name__=='__main__':unittest.main()
