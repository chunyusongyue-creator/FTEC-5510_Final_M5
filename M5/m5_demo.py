"""仅用于离线验收的人工构造示例，不代表 M1 真实数据或模型成绩。"""
from __future__ import annotations
from typing import Any


def _snapshot(data: dict[str, Any], *, strength: str = 'E2',
              exclusions: list[dict[str, Any]] | None = None,
              high_priority: bool = False) -> dict[str, Any]:
    return {'data': data, 'source': 'DEMO_verified_mock',
            'observed_at': '2026-11-01T10:00:00Z', 'verified': True,
            'strength': strength, 'exclusions': exclusions or [],
            'high_priority': high_priority}


def demo_records() -> list[dict[str, Any]]:
    common = {'total_score': 0, 'missing_key_fields': False,
              'cold_start': False, 'is_calibrated': True,
              'account_blocked': False, 'sanctions_match': False,
              'confirmed_fraud_list_match': False}
    def tx(txid: str, p: float, label: int, **extra: Any) -> dict[str, Any]:
        return dict(common, transaction_id=txid, p=p, p_b=p, p_bplus=p,
                    y_true=label, rule_based_decision=('REVIEW_HUMAN' if p > .15 else 'PASS'),
                    amount=300, currency='USD', transaction_type='TRANSFER', **extra)
    normal = {'tools': {
        'beneficiary_history': _snapshot({'beneficiary_age_days': 365, 'prior_success_count': 36},
            exclusions=[{'type': 'established_beneficiary', 'field': 'beneficiary_age_days', 'value': 365}]),
        'device_history': _snapshot({'device_age_days': 420, 'recognized_device': True}),
    }}
    suspicious = {'tools': {
        'beneficiary_history': _snapshot({'beneficiary_age_days': 0, 'prior_success_count': 0},
                                          strength='E3', high_priority=True),
        'device_history': _snapshot({'device_age_days': 0, 'recognized_device': False}),
    }}
    empty = {'tools': {}}
    failure = {'tools': {'beneficiary_history': {'error': 'simulated upstream unavailable'}}}
    return [
        tx('DEMO-LOW-1', .004, 0),
        tx('DEMO-GRAY-NORMAL', .20, 0, evidence_context=normal),
        tx('DEMO-GRAY-RISK', .31, 1, evidence_context=suspicious),
        tx('DEMO-GRAY-EMPTY', .22, 0, evidence_context=empty),
        tx('DEMO-GRAY-TOOL-FAIL', .25, 1, evidence_context=failure),
        tx('DEMO-RULE-30', .25, 1, total_score=30),
        tx('DEMO-SHADOW', .30, 1, account_blocked=True),
        tx('DEMO-MISSING', .15, 1, missing_key_fields=True),
        tx('DEMO-COLD', .15, 0, cold_start=True),
        tx('DEMO-LOW-2', .007, 0),
    ]


class ScriptedPlanner:
    """仅用于单元测试/演示，不是 LLM，不应用于正式 Model C 的研究结果。"""
    def decide(self, state: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        obs = state.get('observations', [])
        if state.get('stage') != 'finalize_only' and not obs:
            return {'action': 'call_tools', 'tools': ['beneficiary_history', 'device_history']}
        ev_ids = [item['id'] for o in obs for item in o.get('evidence', [])]
        ex_ids = [item['id'] for o in obs for item in o.get('exclusions', [])]
        high = any(o.get('high_priority') for o in obs)
        verified = [item for o in obs for item in o.get('evidence', []) if item.get('verified')]
        if high:
            return {'action': 'finish', 'verdict': 'supports_decline',
                    'evidence_ids': ev_ids, 'exclusion_ids': [], 'confidence': .84}
        if verified and ex_ids:
            return {'action': 'finish', 'verdict': 'supports_pass',
                    'evidence_ids': ev_ids, 'exclusion_ids': ex_ids, 'confidence': .79}
        if state.get('stage') != 'finalize_only' and state.get('remaining_steps', 0) > 0:
            return {'action': 'call_tools', 'tools': ['velocity']}
        return {'action': 'finish', 'verdict': 'inconclusive',
                'evidence_ids': ev_ids, 'exclusion_ids': [], 'confidence': .1}
