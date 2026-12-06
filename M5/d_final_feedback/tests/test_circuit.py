"""Deterministic offline tests: circuit breaker, atomic budget, resume with pending."""
import json
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import df_common as C  # noqa: E402
import investigate as I  # noqa: E402


def test_three_auth_failures_open_the_breaker(tmp_path=None):
    b = I.CircuitBreaker(None)
    exc = RuntimeError('ModelError: HTTP 403: {"error":"forbidden"}')
    for _ in range(2):
        b.record(403, exc)
    assert not b.open
    b.record(403, exc)
    assert b.open and b.consecutive == 3
    assert b.snapshot()['events'][-1]['http_status'] == 403


def test_success_resets_consecutive_counter():
    b = I.CircuitBreaker(None)
    b.record(401, RuntimeError('HTTP 401'))
    b.record(401, RuntimeError('HTTP 401'))
    b.record_success()
    b.record(401, RuntimeError('HTTP 401'))
    assert not b.open and b.consecutive == 1


def test_transient_status_detected_and_backoff_capped():
    b = I.CircuitBreaker(None, max_backoff_s=8.0)
    assert b.status_of(RuntimeError('HTTP 429: slow down')) == 429
    assert b.status_of(RuntimeError('HTTP 503')) == 503
    assert b.status_of(RuntimeError('HTTP 500')) is None
    assert b.backoff(0, None) <= 8 and b.backoff(10, 120) <= 8.0


def test_secrets_are_redacted_in_breaker_log():
    b = I.CircuitBreaker(None)
    b.record(403, RuntimeError('HTTP 403: Bearer sk-abc123 secret'))
    assert 'sk-abc123' not in b.snapshot()['events'][-1]['detail']


def test_open_breaker_marks_every_task_pending(tmp_path=None):
    """End-to-end: a persisted open breaker means no task is even attempted."""
    import shutil
    out = C.RESULTS / '_pytest_breaker'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    C.dumpj(out / 'config.json', {})
    (out / 'D1_agent_candidates.csv').write_text(
        'transaction_id\nT1\nT2\nT3\n', encoding='utf-8')
    lines = []
    for i in (1, 2, 3):
        lines.append(json.dumps(dict(transaction_id=f'T{i}', p_b=0.1, total_score=30,
                                     scene_scores={}, rule_hits=[], interaction_ids=[],
                                     interaction_bonus=0, missing_reasons=[],
                                     transaction=dict(amount=1, currency='USD',
                                                      timestamp='2026-01-01T00:00:00+00:00',
                                                      beneficiary_id='b', device_id='d',
                                                      country='US', history_txn_count=30))))
    (out / 'D1_score_context.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    C.dumpj(out / 'circuit_breaker.json', dict(open=True, consecutive_auth_failures=3,
                                               threshold=3, events=[dict(kind='open',
                                                                         http_status=403)]))
    I.main(['--run-id', '_pytest_breaker', '--agent', 'both', '--concurrency', '2', '--fake'])
    st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
    stats = st['investigate_stats']['run']
    assert stats.get('pending', 0) >= 1 and stats['done'] == 0   # stops admitting at once
    assert st['investigate_stats'].get('circuit_breaker', {}).get('open') is True
    br = json.loads((out / 'circuit_breaker.json').read_text(encoding='utf-8'))
    assert br['open'] is True and br['consecutive_auth_failures'] >= 3
    assert st.get('investigate') != 'done'
    assert not list(out.glob('*_score_results/*.json')), 'no result files may be written'
    shutil.rmtree(out, ignore_errors=True)


def test_budget_persist_is_atomic_under_concurrency():
    import shutil
    out = C.OFFICIAL_RESULTS / '_pytest_budget_io'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    path = out / 'budget_state.json'
    C.dumpj(path, dict(calls=795, tokens=970575))      # real accumulated values must survive
    b = I.Budget(1_000_000, 20_000_000, path)
    assert b.calls == 795 and b.tokens == 970575

    def worker():
        for _ in range(10):
            if b.reserve():
                b.settle(10)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    st = json.loads(path.read_text(encoding='utf-8'))
    assert st['calls'] == b.calls == 855
    assert st['tokens'] == b.tokens == 971175
    assert not list(out.glob('*.tmp')), 'temporary files must not be left behind'
    shutil.rmtree(out, ignore_errors=True)
