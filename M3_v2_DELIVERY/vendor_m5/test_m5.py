"""M5 end-to-end unit tests, no external API or bank data. Run: python -m unittest -v test_m5"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from router import RouterConfig, State
from m5_agent import AgentConfig, InvestigationAgent
from m5_demo import ScriptedPlanner, demo_records
from m5_experiments import run_mode, summarize_traces, write_run
from m5_pipeline import DecisionPipeline, validate_input
from m5_integration import UpstreamChain
from m5_tools import ToolRegistry, ToolError, parse_context, public_transaction


class ExplodingPlanner:
    def decide(self, state, timeout_s):
        raise TimeoutError('simulated socket timeout')


class HallucinatingPlanner:
    def decide(self, state, timeout_s):
        return {'action': 'finish', 'verdict': 'supports_pass',
                'evidence_ids': ['fake_id'], 'exclusion_ids': ['fake_exclusion']}


class E1OnlyPlanner:
    def decide(self, state, timeout_s):
        if not state['observations']:
            return {'action': 'call_tool', 'tool': 'beneficiary_history'}
        return {'action': 'finish', 'verdict': 'supports_pass',
                'evidence_ids': ['beneficiary_history.age'], 'exclusion_ids': []}


class LabelSpyPlanner:
    def decide(self, state, timeout_s):
        assert 'y_true' not in json.dumps(state)
        assert 'is_fraud' not in json.dumps(state)
        return {'action': 'finish', 'verdict': 'inconclusive',
                'evidence_ids': [], 'exclusion_ids': []}


class TestM5(unittest.TestCase):
    def setUp(self):
        self.rows = demo_records()
        self.agent = InvestigationAgent(ScriptedPlanner())
        self.pipeline = DecisionPipeline(RouterConfig(.126206, 1.0), self.agent)

    def named(self, txid):
        return next(r for r in self.rows if r['transaction_id'] == txid)

    def test_01_demo_fast_path(self):
        r = self.pipeline.process(self.named('DEMO-LOW-1'))
        self.assertEqual(r.decision.state, State.PASS)
        self.assertFalse(r.trace['agent_invoked'])

    def test_02_rule_hit_never_agent(self):
        r = self.pipeline.process(self.named('DEMO-RULE-30'))
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)
        self.assertFalse(r.trace['agent_invoked'])

    def test_03_shadow_never_agent(self):
        r = self.pipeline.process(self.named('DEMO-SHADOW'))
        self.assertFalse(r.trace['agent_invoked'])
        self.assertEqual(r.decision.step, '1b')

    def test_04_cold_never_agent(self):
        r = self.pipeline.process(self.named('DEMO-COLD'))
        self.assertFalse(r.trace['agent_invoked'])

    def test_05_missing_never_agent(self):
        r = self.pipeline.process(self.named('DEMO-MISSING'))
        self.assertFalse(r.trace['agent_invoked'])

    def test_06_verified_exclusion_pass(self):
        r = self.pipeline.process(self.named('DEMO-GRAY-NORMAL'))
        self.assertEqual(r.decision.state, State.PASS)
        self.assertEqual(r.trace['route_reason'], 'agent_excludes')
        self.assertTrue(r.trace['agent_exclusion_evidence'])
        self.assertLessEqual(len(r.trace['agent_tools_called']), 5)
        self.assertLessEqual(r.trace['agent_steps_used'], 3)

    def test_07_risk_e3_never_decline(self):
        r = self.pipeline.process(self.named('DEMO-GRAY-RISK'))
        self.assertEqual(r.trace['agent_verdict'], 'supports_decline')
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_08_no_evidence_never_pass(self):
        r = self.pipeline.process(self.named('DEMO-GRAY-EMPTY'))
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)
        self.assertNotEqual(r.trace['agent_verdict'], 'supports_pass')

    def test_09_tool_failure_fallback(self):
        r = self.pipeline.process(self.named('DEMO-GRAY-TOOL-FAIL'))
        self.assertEqual(r.trace['agent_verdict'], 'failed')
        self.assertTrue(r.trace['fallback'])
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_10_model_failure_fallback(self):
        p = DecisionPipeline(RouterConfig(.126206), InvestigationAgent(ExplodingPlanner()))
        r = p.process(self.named('DEMO-GRAY-NORMAL'))
        self.assertTrue(r.trace['fallback'])
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_11_missing_p_fail_closed(self):
        row = dict(self.named('DEMO-LOW-1')); row.pop('p'); row.pop('p_b')
        r = self.pipeline.process(row)
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)
        self.assertEqual(r.decision.step, 'preflight')

    def test_12_uncalibrated_p_fail_closed(self):
        row = dict(self.named('DEMO-LOW-1')); row['is_calibrated'] = False
        r = self.pipeline.process(row)
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_13_invalid_p_fail_closed(self):
        row = dict(self.named('DEMO-LOW-1')); row['p'] = float('nan')
        self.assertEqual(self.pipeline.process(row).decision.state, State.REVIEW_HUMAN)

    def test_14_unknown_tool_rejected(self):
        with self.assertRaises(ToolError):
            ToolRegistry().run('delete_user', {'tools': {}})

    def test_15_hallucination_rejected(self):
        agent = InvestigationAgent(HallucinatingPlanner())
        p = DecisionPipeline(RouterConfig(.126206), agent)
        r = p.process(self.named('DEMO-GRAY-NORMAL'))
        self.assertEqual(r.trace['agent_verdict'], 'failed')
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_16_e1_cannot_pass(self):
        row = dict(self.named('DEMO-GRAY-NORMAL'))
        row['evidence_context'] = {'tools': {'beneficiary_history': {'data': {'age': 300},
                                     'verified': False, 'strength': 'E3'}}}
        p = DecisionPipeline(RouterConfig(.126206), InvestigationAgent(E1OnlyPlanner()))
        r = p.process(row)
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_17_no_label_leak(self):
        p = DecisionPipeline(RouterConfig(.126206), InvestigationAgent(LabelSpyPlanner()))
        self.assertEqual(p.process(self.named('DEMO-GRAY-NORMAL')).decision.state, State.REVIEW_HUMAN)

    def test_18_limit_validation(self):
        with self.assertRaises(ValueError): AgentConfig(max_steps=4)
        with self.assertRaises(ValueError): AgentConfig(max_tool_calls=6)

    def test_19_trace_and_metrics(self):
        traces, report = run_mode(self.rows, 'C', self.agent, warmup=0)
        self.assertEqual(len(traces), len(self.rows))
        self.assertIn('e2e_latency_ms', traces[0])
        self.assertIn('gray_zone_escalation_rate', report)
        self.assertIn('p99_ms', report['latency']['agent_latency_ms'])
        self.assertIsNone(report['estimated_cost_per_1000_transactions_usd'])

    def test_20_outputs(self):
        traces, report = run_mode(self.rows, 'C', self.agent, warmup=0)
        with tempfile.TemporaryDirectory() as tmp:
            write_run(Path(tmp), traces, report, {'kind': 'unit_test'})
            for f in ('transactions.jsonl', 'transactions.csv', 'metrics.json', 'M5_RUN_MANIFEST.json'):
                self.assertTrue((Path(tmp)/f).is_file(), f)

    def test_21_baseline_b_never_calls_agent(self):
        traces, _ = run_mode(self.rows, 'B', InvestigationAgent(ExplodingPlanner()))
        self.assertFalse(any(r['agent_invoked'] for r in traces))

    def test_22_baseline_a_requires_true_input(self):
        row = dict(self.rows[0]); row.pop('rule_based_decision')
        with self.assertRaises(ValueError): run_mode([row], 'A', self.agent)

    def test_23_baseline_bplus_requires_score(self):
        row = dict(self.rows[0]); row.pop('p_bplus')
        with self.assertRaises(ValueError): run_mode([row], 'B+', self.agent)

    def test_24_unknown_y_no_model(self):
        row = dict(self.named('DEMO-GRAY-NORMAL')); row['y_true'] = 1
        r = self.pipeline.process(row)
        self.assertEqual(r.decision.state, State.PASS)

    def test_25_no_llm_fail_safe(self):
        p = DecisionPipeline(RouterConfig(.126206), InvestigationAgent(None))
        r = p.process(self.named('DEMO-GRAY-NORMAL'))
        self.assertTrue(r.trace['fallback'])
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)

    def test_26_full_chain_latency(self):
        chain = UpstreamChain(
            feature_fn=lambda row: {'history_txn_count': 100},
            rule_fn=lambda row: {'total_score': 0, 'missing_key_fields': False, 'cold_start': False},
            calibrated_score_fn=lambda row: {'p': .01, 'is_calibrated': True, 'calibration_provenance': 'TEST_ONLY'},
        )
        p = DecisionPipeline(RouterConfig(.126206), self.agent, upstream_provider=chain)
        r = p.process({'transaction_id': 'FULL-TEST'})
        self.assertEqual(r.decision.state, State.PASS)
        self.assertIsNotNone(r.trace['upstream_latency_ms'])
        self.assertEqual(r.trace['latency_scope'], 'FULL_FEATURE_RULE_ML_ROUTER_AGENT_FUSION')

    def test_27_future_evidence_blocked(self):
        row = dict(self.named('DEMO-GRAY-NORMAL'))
        row['timestamp'] = '2026-01-01T00:00:00Z'
        r = self.pipeline.process(row)
        self.assertEqual(r.decision.state, State.REVIEW_HUMAN)
        self.assertTrue(r.trace['fallback'])
        self.assertIn('future-looking', r.trace['agent_error'])

    def test_28_unverified_source_cannot_upgrade(self):
        registry = ToolRegistry()
        res = registry.run('beneficiary_history', {'tools': {'beneficiary_history': {
            'data': {'beneficiary_age_days': 365}, 'strength': 'E3', 'verified': True,
            'exclusions': [{'type': 'established', 'field': 'beneficiary_age_days', 'value': 365}],
        }}})
        self.assertEqual(res.evidence[0]['strength'], 'E1')
        self.assertEqual(res.exclusions, [])

    def test_29_m1_adapter_explicit_join(self):
        from m5_adapters import assemble_m1_m3
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('test',):
                (root / 'data'/split).mkdir(parents=True)
                (root / 'results'/split).mkdir(parents=True)
            def writecsv(path, rows):
                with path.open('w', encoding='utf-8', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            writecsv(root/'data/test/base_features.csv', [{'transaction_id':'TX1', 'history_txn_count':35,
                                                              'missing_key_fields':'False', 'amount': 123.0, 'currency':'HKD'}])
            writecsv(root/'data/test/context_features.csv', [{'transaction_id':'TX1', 'device_age':50}])
            writecsv(root/'data/test/labels.csv', [{'transaction_id':'TX1', 'label':'1'}])
            writecsv(root/'results/test/A_v1.2_initial_decisions.csv',
                     [{'transaction_id':'TX1', 'total_score':'4', 'decision_state':'REVIEW'}])
            writecsv(root/'pred.csv', [{'transaction_id':'TX1', 'p_b':'0.05', 'p_bplus':'0.2',
                                               'total_score':'4', 'rule_action':'REVIEW', 'missing_key_fields':'0'}])
            records = assemble_m1_m3(root, root/'pred.csv', split='test', calibrated_provenance='test-calibrated')
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['p'], .05)  # C 必须从 Initial 的 p_b 开始
            self.assertEqual(records[0]['y_true'], 1)
            self.assertEqual(records[0]['rule_based_decision'], 'REVIEW')
            self.assertEqual(self.pipeline.process(records[0]).decision.state, State.PASS)

    def test_30_m1_missing_prediction_rejected(self):
        from m5_adapters import _index
        with self.assertRaises(ValueError):
            _index([{'transaction_id':'X'}, {'transaction_id':'X'}], 'test')

    def test_31_human_budget_demo_failure_detectable(self):
        from m5_experiments import run_mode
        a, ar = run_mode(self.rows, 'A', self.agent)
        c, cr = run_mode(self.rows, 'C', self.agent)
        self.assertGreater(cr['review_rate'] - ar['review_rate'], .01)
        self.assertIsNone(ar['latency']['e2e_latency_ms']['mean_ms'])

    def test_32_real_backend_http_json_contract_mocked(self):
        from m5_llm import OpenAICompatiblePlanner
        from unittest.mock import patch
        from io import BytesIO
        class FakeResponse:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, size):
                return json.dumps({'choices': [{'message': {'content':
                       '{"action":"finish","verdict":"inconclusive", "evidence_ids":[],"exclusion_ids":[]}'}}]}).encode()
        planner = OpenAICompatiblePlanner('fake_key', 'https://example.org/v1', 'fake_model')
        with patch('m5_llm.urlopen', return_value=FakeResponse()) as mock:
            response = planner.decide({'hello': 'world'}, 1.0)
            self.assertEqual(response['verdict'], 'inconclusive')
            req = mock.call_args.args[0]
            self.assertEqual(req.full_url, 'https://example.org/v1/chat/completions')
            sent = json.loads(req.data.decode())
            self.assertEqual(sent['model'], 'fake_model')

    def test_33_missing_fields_in_agent_output(self):
        row = self.named('DEMO-GRAY-EMPTY')
        out = self.agent.investigate(row)
        self.assertIn('beneficiary_history:no_data', out['missing_fields'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
