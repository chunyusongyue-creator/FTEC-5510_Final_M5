"""M5 Agent 结论可评价性回归：原始判断、结构化 Verdict、finalize 与标签隔离。

这些测试全部离线，不调用真实 API；HTTP 测试使用 mock。
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from m5_agent import InvestigationAgent
from m5_demo import demo_records
from m5_llm import ModelError, OpenAICompatiblePlanner
from m5_pipeline import DecisionPipeline
from m5_tools import agent_input
from router import RouterConfig, State

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def gray_row():
    rows = demo_records()
    row = dict(next(r for r in rows if r['transaction_id'] == 'DEMO-GRAY-NORMAL'))
    row['evidence_context'] = {'tools': {'beneficiary_history': {
        'data': {'beneficiary_age_days': 3},
        'source': 'M1_initial_base_features_E1', 'verified': False, 'strength': 'E1',
    }}}
    return row


def one_tool_planner(verdict, evidence_ids, exclusion_ids=None):
    class Planner:
        def __init__(self):
            self.calls = 0

        def decide(self, state, timeout_s):
            self.calls += 1
            if not state.get('observations'):
                return {'action': 'call_tool', 'tool': 'beneficiary_history'}
            return {'action': 'finish', 'verdict': verdict,
                    'evidence_ids': list(evidence_ids),
                    'exclusion_ids': list(exclusion_ids or []), 'confidence': .6}
    return Planner()


class TestAgentConclusionAudit(unittest.TestCase):
    def _run(self, planner, row=None):
        row = row or gray_row()
        return DecisionPipeline(RouterConfig(.126206), InvestigationAgent(planner)).process(row)

    def test_supports_decline_e1_is_preserved(self):
        planner = one_tool_planner('supports_decline',
                                   ['beneficiary_history.beneficiary_age_days'])
        out = self._run(planner)
        t = out.trace
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)
        self.assertEqual(t['agent_model_verdict'], 'supports_decline')
        self.assertEqual(t['agent_verdict'], 'supports_decline')
        self.assertIsNone(t['agent_verdict_override_reason'])
        self.assertEqual(t['agent_strength'], 'E1')
        self.assertTrue(t['agent_evidence_sufficient'])
        self.assertEqual(t['agent_evidence_count'], 1)
        self.assertEqual(t['route_reason'], 'agent_supports_decline_insufficient')
        self.assertEqual(t['agent_inconclusive_reason'], None)

    def test_supports_pass_e1_downgraded_but_raw_verdict_preserved(self):
        planner = one_tool_planner('supports_pass',
                                   ['beneficiary_history.beneficiary_age_days'])
        out = self._run(planner)
        t = out.trace
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)
        self.assertEqual(t['agent_model_verdict'], 'supports_pass')
        self.assertEqual(t['agent_verdict'], 'inconclusive')
        self.assertEqual(t['agent_verdict_override_reason'],
                         'insufficient_verified_exclusionary_evidence')
        self.assertEqual(t['agent_inconclusive_reason'],
                         'supports_pass_blocked_by_evidence_policy')
        self.assertFalse(t['agent_evidence_sufficient'])
        self.assertTrue(t['agent_evidence'])
        self.assertEqual(t['route_reason'], 'agent_inconclusive_or_failed')
        self.assertEqual(t['fallback'], False)

    def test_inconclusive_is_legal_and_reason_recorded(self):
        planner = one_tool_planner('inconclusive',
                                   ['beneficiary_history.beneficiary_age_days'])
        out = self._run(planner)
        t = out.trace
        self.assertEqual(t['agent_model_verdict'], 'inconclusive')
        self.assertEqual(t['agent_verdict'], 'inconclusive')
        self.assertEqual(t['agent_inconclusive_reason'], 'model_requested_inconclusive')
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)

    def test_decisive_without_cited_evidence_is_downgraded(self):
        class Planner:
            def decide(self, state, timeout_s):
                return {'action': 'finish', 'verdict': 'supports_decline',
                        'evidence_ids': [], 'exclusion_ids': []}
        out = self._run(Planner())
        t = out.trace
        self.assertEqual(t['agent_model_verdict'], 'supports_decline')
        self.assertEqual(t['agent_verdict'], 'inconclusive')
        self.assertEqual(t['agent_verdict_override_reason'], 'decisive_without_cited_evidence')
        self.assertEqual(t['agent_inconclusive_reason'], 'decisive_without_cited_evidence')

    def test_finalize_turn_is_forced_and_verdict_kept(self):
        class Planner:
            def __init__(self):
                self.calls = 0

            def decide(self, state, timeout_s):
                self.calls += 1
                if state.get('stage') == 'finalize_only':
                    assert state.get('must_finish') is True
                    assert state.get('remaining_tool_calls') == 0
                    assert state.get('remaining_steps') == 0
                    assert 'FINALIZATION TURN' in state.get('final_instruction', '')
                    ids = [ev['id'] for obs in state['observations']
                           for ev in obs.get('evidence', [])]
                    return {'action': 'finish', 'verdict': 'supports_decline',
                            'evidence_ids': ids[:1], 'exclusion_ids': [], 'confidence': .55}
                if state.get('steps_used') == 0:
                    return {'action': 'call_tools',
                            'tools': ['beneficiary_history', 'device_history', 'velocity']}
                return {'action': 'call_tools',
                        'tools': ['amount_deviation', 'recent_transactions']}
        planner = Planner()
        out = self._run(planner)
        t = out.trace
        self.assertEqual(planner.calls, 3)
        self.assertEqual(t['agent_model_calls'], 3)
        self.assertEqual(t['agent_steps_used'], 2)
        self.assertEqual(t['agent_tools_called'][0], 'beneficiary_history')
        self.assertEqual(len(t['agent_tools_called']), 5)
        self.assertEqual(t['agent_finalize_outcome'], 'finish')
        self.assertEqual(t['agent_termination_reason'], 'model_finalized_after_budget')
        self.assertEqual(t['agent_model_verdict'], 'supports_decline')
        self.assertEqual(t['agent_verdict'], 'supports_decline')
        self.assertTrue(t['agent_evidence_sufficient'])

    def test_stubborn_model_still_fails_closed_after_finalize_retry(self):
        class Planner:
            def __init__(self):
                self.calls = 0

            def decide(self, state, timeout_s):
                self.calls += 1
                if not state.get('observations'):
                    return {'action': 'call_tools',
                            'tools': ['beneficiary_history', 'device_history', 'velocity',
                                      'amount_deviation', 'recent_transactions']}
                return {'action': 'call_tools', 'tools': ['velocity']}
        planner = Planner()
        out = self._run(planner)
        t = out.trace
        self.assertEqual(planner.calls, 3)  # 1 plan + 2 finalize attempts
        self.assertEqual(t['agent_verdict'], 'inconclusive')
        self.assertEqual(t['agent_finalize_outcome'], 'rejected:call_tools')
        self.assertEqual(t['agent_inconclusive_reason'], 'finalize_not_finished')
        self.assertEqual(t['agent_termination_reason'], 'finalize_not_finished')
        self.assertIsNone(t['agent_error'])
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)

    def test_agent_input_has_no_labels_or_bplus(self):
        row = gray_row()
        row['y_true'] = 1
        row['p_bplus'] = 0.99
        row['is_fraud_synthetic'] = 1
        clean = agent_input(row)
        text = json.dumps(clean, ensure_ascii=False)
        for forbidden in ('y_true', 'p_bplus', 'is_fraud_synthetic', 'training_label'):
            self.assertNotIn(forbidden, text)
        self.assertIn('evidence_context', clean)

        class Spy:
            def decide(self, state, timeout_s):
                text = json.dumps(state, ensure_ascii=False)
                assert 'y_true' not in text
                assert 'p_bplus' not in text
                assert 'is_fraud_synthetic' not in text
                return {'action': 'finish', 'verdict': 'inconclusive',
                        'evidence_ids': [], 'exclusion_ids': []}
        out = self._run(Spy(), row)
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, n):
        return json.dumps({'choices': [{'message': {'content': json.dumps(self.payload)},
                                        'finish_reason': 'stop'}],
                           'usage': {'total_tokens': 10},
                           'model': 'mock'}).encode()


class TestRawModelCapture(unittest.TestCase):
    def test_raw_content_and_finalization_prompt_are_captured(self):
        sent = []

        def fake_urlopen(req, timeout):
            sent.append(json.loads(req.data.decode('utf-8')))
            return FakeResponse({'action': 'finish', 'verdict': 'supports_pass',
                                 'evidence_ids': ['x'], 'exclusion_ids': []})

        planner = OpenAICompatiblePlanner('dummy', 'https://example.invalid/v1', 'mock')
        with patch('m5_llm.urlopen', side_effect=fake_urlopen):
            answer = planner.decide({'must_finish': True, 'stage': 'finalize_only'}, 1.0)
        self.assertEqual(answer['verdict'], 'supports_pass')
        self.assertIn('supports_pass', answer['_m5_raw_content'])
        self.assertEqual(answer['_m5_finish_reason'], 'stop')
        self.assertIn('FINALIZATION TURN', sent[0]['messages'][0]['content'])
        # 第二次 finalize 使用更强的“最后机会”提示
        with patch('m5_llm.urlopen', side_effect=fake_urlopen):
            planner.decide({'must_finish': True, 'stage': 'finalize_only',
                            'finalize_attempt': 2}, 1.0)
        self.assertIn('last chance', sent[1]['messages'][0]['content'])
        # 密钥不出现在请求体或返回审计字段中
        self.assertNotIn('dummy', json.dumps(sent[0]))

    def test_pipeline_persists_raw_model_content_without_key(self):
        bodies = []

        def fake_urlopen(req, timeout):
            bodies.append(json.loads(req.data.decode('utf-8')))
            payload = ({'action': 'call_tool', 'tool': 'beneficiary_history'}
                       if len(bodies) == 1 else
                       {'action': 'finish', 'verdict': 'supports_decline',
                        'evidence_ids': ['beneficiary_history.beneficiary_age_days'],
                        'exclusion_ids': [], 'confidence': .7})
            return FakeResponse(payload)

        planner = OpenAICompatiblePlanner('dummy-secret', 'https://example.invalid/v1', 'mock')
        with patch('m5_llm.urlopen', side_effect=fake_urlopen):
            out = DecisionPipeline(RouterConfig(.126206),
                                   InvestigationAgent(planner)).process(gray_row())
        t = out.trace
        self.assertEqual(t['agent_model_calls'], 2)
        self.assertEqual(t['agent_model_verdict'], 'supports_decline')
        self.assertEqual(t['agent_verdict'], 'supports_decline')
        self.assertEqual(len(t['agent_llm_turns']), 2)
        self.assertEqual(t['agent_llm_turns'][0]['stage'], 'plan_or_finish')
        self.assertIn('call_tool', t['agent_llm_turns'][0]['raw_content'])
        self.assertIn('supports_decline', t['agent_llm_turns'][1]['raw_content'])
        self.assertNotIn('dummy-secret', json.dumps(t['agent_llm_turns'], ensure_ascii=False))

    def test_http_failure_keeps_fail_closed_fallback(self):
        from urllib.error import URLError
        planner = OpenAICompatiblePlanner('dummy', 'https://example.invalid/v1', 'mock')
        with patch('m5_llm.urlopen', side_effect=URLError('network down')):
            with self.assertRaises(ModelError):
                planner.decide({}, 1.0)
            out = DecisionPipeline(RouterConfig(.126206),
                                   InvestigationAgent(planner)).process(gray_row())
        self.assertEqual(out.decision.state, State.REVIEW_HUMAN)
        self.assertEqual(out.trace['agent_verdict'], 'failed')
        self.assertTrue(out.trace['fallback'])
        self.assertIn('URLError', out.trace['agent_error'])
        self.assertEqual(out.trace['agent_model_calls'], 1)

    def test_invalid_json_keeps_raw_text_in_model_error(self):
        class BadResponse(FakeResponse):
            def read(self, n):
                return json.dumps({'choices': [{'message': {'content': 'not-json-at-all'}}]}).encode()
        with patch('m5_llm.urlopen', return_value=BadResponse({})):
            with self.assertRaises(ModelError) as ctx:
                OpenAICompatiblePlanner('dummy', 'https://example.invalid/v1', 'mock').decide({}, 1.0)
        self.assertIn('not-json-at-all', ctx.exception.raw_content)


class TestQualityReportSeparation(unittest.TestCase):
    def _row(self, txid, y, model_verdict, verdict, reason=None, override=None):
        return {
            'transaction_id': txid, 'mode': 'C', 'initial_state': 'REVIEW_AGENT',
            'decision_state': 'REVIEW_HUMAN', 'route_reason': 'agent_inconclusive_or_failed',
            'agent_invoked': True, 'agent_llm_completed': True,
            'agent_verdict': verdict, 'agent_model_verdict': model_verdict,
            'agent_verdict_override_reason': override,
            'agent_inconclusive_reason': reason,
            'agent_evidence_sufficient': verdict == 'supports_decline',
            'agent_strength': 'E1', 'agent_exclusion_evidence': [],
            'agent_model_calls': 2, 'agent_tools_called': ['beneficiary_history'],
            'agent_latency_ms': 10.0, 'llm_latency_ms': 8.0, 'tool_latency_ms': 2.0,
            'y_true': y,
        }

    def test_report_reports_agent_judgment_and_final_disposition_separately(self):
        import agent_quality
        rows = [
            self._row('f1', 1, 'supports_decline', 'supports_decline'),
            self._row('f2', 1, 'supports_pass', 'inconclusive',
                      'supports_pass_blocked_by_evidence_policy',
                      'insufficient_verified_exclusionary_evidence'),
            self._row('n1', 0, 'supports_pass', 'inconclusive',
                      'supports_pass_blocked_by_evidence_policy',
                      'insufficient_verified_exclusionary_evidence'),
            self._row('n2', 0, 'inconclusive', 'inconclusive', 'model_requested_inconclusive'),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            (run / 'C').mkdir(parents=True)
            trace = run / 'C' / 'transactions.jsonl'
            trace.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
            with redirect_stdout(io.StringIO()):
                res = agent_quality.report_from_trace(trace)
        self.assertEqual(res['sample_n'], 4)
        self.assertEqual(res['synthetic_fraud_n'], 2)
        self.assertEqual(res['decisive_verdict_n'], 1)          # 结构化明确结论
        self.assertEqual(res['model_decisive_verdict_n'], 3)    # 原始模型明确结论
        self.assertAlmostEqual(res['decisive_coverage'], .25)
        self.assertAlmostEqual(res['model_decisive_coverage'], .75)
        self.assertAlmostEqual(res['accuracy_among_decisive_verdicts'], 1.0)
        self.assertAlmostEqual(res['model_accuracy_among_decisive_verdicts'], 2 / 3)
        self.assertEqual(res['agent_inconclusive_reason_counts'],
                         {'supports_pass_blocked_by_evidence_policy': 2,
                          'model_requested_inconclusive': 1})
        self.assertEqual(res['agent_policy_override_n'], 2)
        self.assertAlmostEqual(res['final_recall'], 1.0)
        self.assertAlmostEqual(res['final_fpr'], 1.0)
        self.assertAlmostEqual(res['final_precision'], .5)
        self.assertAlmostEqual(res['review_rate'], 1.0)
        self.assertAlmostEqual(res['pass_rate'], 0.0)
        self.assertEqual(res['fraud_pass_n_DANGEROUS'], 0)
        self.assertEqual(res['normal_pass_n'], 0)

    def test_legacy_trace_does_not_invent_raw_verdict(self):
        import agent_quality
        row = self._row('old1', 0, None, 'inconclusive')
        row.pop('agent_model_verdict')
        row.pop('agent_inconclusive_reason')
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'legacy'
            (run / 'C').mkdir(parents=True)
            trace = run / 'C' / 'transactions.jsonl'
            trace.write_text(json.dumps(row) + '\n', encoding='utf-8')
            with redirect_stdout(io.StringIO()):
                res = agent_quality.report_from_trace(trace)
        self.assertEqual(res['agent_model_verdict_counts'], {'legacy_unknown': 1})
        self.assertEqual(res['model_decisive_verdict_n'], 0)
        self.assertEqual(res['decisive_verdict_n'], 0)
        self.assertEqual(res['agent_model_verdict_unknown_n'], 1)
        self.assertEqual(res['agent_inconclusive_reason_counts'],
                         {'legacy_trace_no_reason': 1})


if __name__ == '__main__':
    unittest.main(verbosity=2)
