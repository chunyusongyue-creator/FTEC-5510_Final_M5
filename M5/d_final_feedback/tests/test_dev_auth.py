"""Offline proof that the dev entry sends a real bearer token and honours the breaker."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import dev_sample as D  # noqa: E402
import investigate as I  # noqa: E402


def test_spec_reuses_runner_settings_and_returns_the_key(monkeypatch):
    gz = I._gz()
    seen = {}

    def fake_settings():
        seen['called'] = True
        return 'test-key-not-real', 'https://example.invalid', 'test-model'

    monkeypatch.setattr(gz, 'settings', fake_settings)
    spec, key = D._spec('v2')
    assert seen['called'] is True
    assert key == 'test-key-not-real'
    assert spec['v2_prompt_path'].endswith('v2_evidence_fusion.txt')
    assert spec['version'] == 'v2'
    assert 'v1_prompt_path' not in spec


def test_no_credential_fails_closed(monkeypatch):
    gz = I._gz()
    monkeypatch.setattr(gz, 'settings', lambda: ('', '', ''))
    try:
        D._spec('v2')
        raise AssertionError('must refuse without a credential')
    except SystemExit as exc:
        assert 'credential' in str(exc)


def test_authorization_header_carries_the_key(monkeypatch):
    gz = I._gz()
    monkeypatch.setattr(gz, 'settings', lambda: ('k-abc', 'https://example.invalid', 'm'))
    spec, key = D._spec('v2')
    captured = {}
    body = {'choices': [{'message': {'content': json.dumps(
        {'action': 'finish', 'verdict': 'inconclusive', 'evidence_ids': [],
         'exclusion_ids': [], 'confidence': 0.5})}, 'finish_reason': 'stop'}],
        'usage': {'total_tokens': 10}, 'model': 'm'}

    class Resp:
        status_code = 200
        text = json.dumps(body)

    def fake_post(url, **kw):
        captured['headers'] = kw.get('headers')
        return Resp()

    monkeypatch.setattr(gz.requests, 'post', fake_post)
    budget = I.Budget(5, 1_000_000)
    ctx = {'p_b': 0.2, 'total_score': 20,
           'transaction': {'amount': 1, 'currency': 'HKD',
                           'timestamp': '2026-01-01T00:00:00+00:00',
                           'history_txn_count': 30}}
    agent, trace, box, planner = I.build_agent('v2', key, spec, ctx, {}, budget,
                                               False, 'opt2', 'legacy')
    try:
        planner.decide({'transaction_id': 'T', 'observations': []}, 20)
    except Exception:            # verdict validation is irrelevant here: only the header matters
        pass
    assert captured['headers']['Authorization'] == 'Bearer k-abc'


def test_three_401s_open_the_breaker():
    b = I.CircuitBreaker(None)
    exc = RuntimeError('ModelError: HTTP 401: {"error":"invalid key"}')
    for _ in range(2):
        b.record(401, exc)
    assert not b.open
    b.record(401, exc)
    assert b.open and b.consecutive == 3


def test_breaker_blocks_dev_tasks_without_calling(monkeypatch):
    """With an open breaker the dev loop must mark tasks pending, not send requests."""
    out = I.C.Budget if False else None  # noqa: F841
    import df_common as C
    saved = D.DEV_ROOT
    tmp = C.RESULTS / '_t_devbreaker'
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    monkeypatch.setattr(D, 'DEV_ROOT', tmp)
    monkeypatch.setattr(D, 'RUN', C.OFFICIAL_RESULTS / 'official_1001')
    C.dumpj(tmp / 'DEV_results' / 'dev_circuit_breaker.json',
            dict(open=True, consecutive_auth_failures=3, threshold=3, events=[]))
    try:
        D.run('v2', 1, True, False, 5000, 25_000_000,
              D.DEFAULT_SAMPLE)
    finally:
        status = json.loads((tmp / 'DEV_results' / 'dev_run_status.json').read_text(encoding='utf-8'))
        shutil.rmtree(tmp, ignore_errors=True)
    assert status['stats'].get('pending', 0) >= 1
    assert status['stats']['done'] == 0
    assert status['circuit_breaker']['open'] is True
