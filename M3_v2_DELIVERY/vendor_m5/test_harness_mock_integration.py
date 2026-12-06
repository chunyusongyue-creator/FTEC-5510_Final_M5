"""模拟 HTTP 成功响应的全流程集成测试；不能当成真实 API 联通性证据。"""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
import unittest

from m5_adapters import assemble_m1_m3
from m5_agent import InvestigationAgent
from m5_llm import OpenAICompatiblePlanner
from m5_pipeline import DecisionPipeline
from router import RouterConfig, route, State

ROOT = Path(__file__).resolve().parent.parent


class FakeResponse:
    status = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, n):
        return json.dumps({'choices': [{'message': {'content': json.dumps(self.payload)}}]}).encode()


class TestHTTPMockedIntegration(unittest.TestCase):
    def test_official_gray_real_planner_http_mock_still_fail_closed_on_e1(self):
        m1 = ROOT / '最终版/7_Member1_Final_Handoff'
        pred = ROOT / '02_给M5_集成实现/模型与概率/predictions/val_probs.csv'
        rows = assemble_m1_m3(m1, pred, split='validation', calibrated_provenance='M3-FREEZE-1')
        th = json.loads((ROOT / '02_给M5_集成实现/模型与概率/thresholds.json').read_text(encoding='utf-8'))
        cfg = RouterConfig(t_low=th['thresholds']['B']['t_low'])
        row = next(r for r in rows if route(dict(r, p=r['p_b']), cfg).state is State.REVIEW_AGENT)
        response_plan = {'action': 'call_tool', 'tool': 'beneficiary_history'}
        response_finish = {'action': 'finish', 'verdict': 'inconclusive',
                           'evidence_ids': [], 'exclusion_ids': [], 'confidence': 0.1}
        sent_bodies = []

        def mocked_urlopen(req, timeout):
            body = json.loads(req.data.decode('utf-8'))
            sent_bodies.append(body)
            return FakeResponse(response_plan if len(sent_bodies) == 1 else response_finish)

        planner = OpenAICompatiblePlanner('dummy-mock-key', 'https://example.invalid/v1', 'mock-model')
        with patch('m5_llm.urlopen', side_effect=mocked_urlopen):
            result = DecisionPipeline(cfg, InvestigationAgent(planner)).process(row, mode='C')
        self.assertEqual(result.decision.state, State.REVIEW_HUMAN)
        self.assertEqual(result.trace['initial_state'], 'REVIEW_AGENT')
        self.assertEqual(result.trace['agent_model_calls'], 2)
        self.assertTrue(result.trace['agent_llm_completed'])
        self.assertEqual(result.trace['agent_verdict'], 'inconclusive')
        self.assertEqual(result.trace['agent_tools_called'], ['beneficiary_history'])
        self.assertEqual(result.trace['p_calibrated'], row['p_b'])
        text = json.dumps(sent_bodies)
        for hidden in ('is_fraud_synthetic', 'training_label', 'y_true', 'customer_warning_response', 'p_bplus'):
            self.assertNotIn(hidden, text)


if __name__ == '__main__':
    unittest.main()
