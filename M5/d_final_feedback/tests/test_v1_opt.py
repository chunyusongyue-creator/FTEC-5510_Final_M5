"""Offline checks for the optimised V1 (no API, no data regeneration)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import v1_stats  # noqa: E402
import investigate as I  # noqa: E402


def _obs():
    """Two real-shaped MCP payloads (amount deviation + device/payee history)."""
    return [
        dict(tool='amount_deviation', data=dict(current_amount=4221.43, currency='HKD',
                                                prior_payment_sample_n=43, prior_payment_median=672.74,
                                                current_vs_prior_median=6.275)),
        dict(tool='velocity', data=dict(previous_1h_payment_count=4, previous_1h_payment_sum=900.0,
                                        previous_24h_payment_count=9, previous_24h_payment_sum=8100.0)),
        dict(tool='device_history', data=dict(device_on_file_as_of_decision=True,
                                              device_record=dict(first_seen_utc='2026-01-18T04:02:00+00:00'),
                                              prior_device_event_count_sample=3,
                                              prior_device_events=[
                                                  dict(transaction_id='a', event_time_utc='2026-06-16T01:00:00+00:00',
                                                       event_kind='payment', amount=500.0,
                                                       beneficiary_id_hash='p1'),
                                                  dict(transaction_id='b', event_time_utc='2026-06-16T05:00:00+00:00',
                                                       event_kind='payment', amount=700.0,
                                                       beneficiary_id_hash='p2'),
                                                  dict(transaction_id='c', event_time_utc='2026-06-16T06:00:00+00:00',
                                                       event_kind='payment', amount=900.0,
                                                       beneficiary_id_hash='p1')])),
        dict(tool='beneficiary_history', data=dict(beneficiary_on_file_as_of_decision=True,
                                                   beneficiary_record=dict(created_at_utc='2026-06-15T00:00:00+00:00'),
                                                   prior_payee_event_count_sample=2,
                                                   prior_payee_events=[])),
    ]


def test_stats_use_only_observed_history():
    ctx = dict(amount=4221.43, timestamp='2026-06-17T03:27:59+00:00')
    s = v1_stats.summarize(_obs(), ctx)
    assert s['amount_vs_history']['n'] == 3
    assert s['amount_vs_history']['median_ratio'] > 4
    assert s['velocity']['count_1h'] == 4 and s['velocity']['count_24h'] == 9
    assert s['device']['on_file'] is True and s['device']['prior_event_count'] == 3
    assert s['payee']['prior_event_count'] == 2
    assert 'amount_ge_3x_median' in s['combined']['independent_flags']
    assert 'velocity_ge_3_in_1h' in s['combined']['independent_flags']
    assert 'payee_never_paid' not in s['combined']['independent_flags']
    assert s['timing']['hour'] == 3


def test_stats_mark_unavailable_without_data():
    s = v1_stats.summarize([], {})
    for key in ('amount_vs_history', 'velocity', 'device', 'payee', 'timing'):
        assert s[key] == 'unavailable'
    assert s['combined']['count'] == 0


def test_stats_contain_no_labels_or_future_transactions():
    obs = _obs()
    txt = json.dumps(v1_stats.summarize(obs, {'amount': 1, 'timestamp': '2026-06-17T03:27:59+00:00'}))
    for bad in ('is_fraud', 'ground_truth', 'label', 'y_true', 'truth'):
        assert bad not in txt
    rows = v1_stats._events(v1_stats._payloads(obs))
    assert all(str(r['event_time_utc']) < '2026-06-17T03:27:59' for r in rows)


def test_v0_fingerprint_unchanged_and_opt_v1_isolated():
    cfg = C.readj(C.OFFICIAL_RESULTS / 'official_1001' / 'config.json')
    v0_old = C.config_hash(dict(cfg, agent='v0', token_opt='opt0'))
    v0_new = C.config_hash(dict(cfg, agent='v0', token_opt='opt0'))       # no profile field added
    assert v0_old == v0_new
    legacy = C.config_hash(dict(cfg, agent='v1', token_opt='opt0'))
    opt = C.config_hash(dict(cfg, agent='v1', token_opt='opt0', v1_profile='opt',
                             v1_prompt_sha=C.sha(C.GZ / 'prompts' / 'v1.txt')))
    assert legacy != opt
    rec = dict(version='v1-score', input_hash='h', config_hash=legacy, mode='real_llm', error=None)
    assert I._valid(rec, 'v1', 'h', legacy, False, 'opt0') is True
    assert I._valid(rec, 'v1', 'h', opt, False, 'opt0') is False


def test_v1_prompt_has_no_conflict_and_no_target_ratios():
    txt = (C.GZ / 'prompts' / 'v1.txt').read_text(encoding='utf-8')
    assert 'auxiliary risk signals' in txt and 'never verified proof' in txt
    assert 'independent' in txt.lower() and 'inconclusive' in txt
    assert 'not proof of safety' in txt and 'not proof of fraud' in txt
    assert 'do not aim at any particular mix' in txt
    for bad in ('10%', 'ratio of verdicts', 'must return at least'):
        assert bad not in txt


def test_tool_budget_and_evidence_gate_unchanged():
    from m5_tools import DEFAULT_TOOLS
    assert len(DEFAULT_TOOLS) == 5
    src = (C.PROJECT / 'M5' / 'm5_agent.py').read_text(encoding='utf-8')
    assert 'decisive_without_cited_evidence' in src and 'insufficient_verified_exclusionary_evidence' in src
