"""investigate: real (or fake) V0-score / V1-score investigations over the D1 candidates.

Concurrency, budget reservation, resume and caching are enforced here; the frozen agent, tools
and MCP layer are reused unchanged. The only addition to the agent input is the shared score
context (identical for both versions), injected at the planner boundary so the frozen agent
module is untouched.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import uuid
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402
import token_opt as T_OPT  # noqa: E402
import v1_stats as V1_STATS  # noqa: E402

_GZ_LOCK = threading.Lock()
_GZ_CACHE: dict[str, object] = {}
EST_TOKENS = 13000


def _gz():
    """Load the legacy gray-zone runner exactly once, with its own `common` module.

    The legacy runner starts with `from df_common import *`. Because this package also ships a
    `common`, executing it naively would bind the new module and leave ``M5_ROOT`` undefined.
    We therefore register the *legacy* common under the name ``common`` only for the duration of
    that one exec (guarded by a lock), then restore ``sys.modules`` so this package keeps its own
    ``common``. The runner's globals keep the legacy names it copied, so later calls are safe.
    """
    with _GZ_LOCK:
        mod = _GZ_CACHE.get('runner')
        if mod is not None:
            return mod
        spec_c = importlib.util.spec_from_file_location('df_gz_common', C.GZ / 'common.py')
        gz_common = importlib.util.module_from_spec(spec_c)
        spec_c.loader.exec_module(gz_common)
        saved = sys.modules.get('common')
        sys.modules['common'] = gz_common
        try:
            spec = importlib.util.spec_from_file_location('df_gz_runner', C.GZ / 'runner.py')
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
        finally:
            if saved is None:
                sys.modules.pop('common', None)
            else:
                sys.modules['common'] = saved
        if not hasattr(runner, 'M5_ROOT'):
            raise RuntimeError('legacy runner loaded without M5_ROOT; isolation failed')
        _GZ_CACHE['runner'] = runner
        return runner


class Budget:
    """Hard caps on real API calls and tokens, with in-flight reservation and on-disk state."""

    def __init__(self, max_calls: int, max_tokens: int, state_path: Path | None = None):
        self.lock = threading.Lock()
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.state_path = state_path
        self.calls = 0
        self.tokens = 0
        self.reserved_tokens = 0
        self.stopped = False
        if state_path and state_path.exists():
            st = json.loads(state_path.read_text(encoding='utf-8'))
            self.calls = int(st.get('calls', 0))
            self.tokens = int(st.get('tokens', 0))

    def _persist(self) -> None:
        """Unique temp file + atomic replace; Windows sharing violations are retried briefly."""
        if not self.state_path:
            return
        payload = json.dumps(dict(calls=self.calls, tokens=self.tokens))
        last = None
        for attempt in range(6):
            tmp = self.state_path.with_name(f'{self.state_path.name}.{uuid.uuid4().hex}.tmp')
            try:
                tmp.write_text(payload, encoding='utf-8')
                os.replace(tmp, self.state_path)
                self.persist_failures = 0
                return
            except OSError as exc:                     # WinError 5 / sharing violation
                last = exc
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(0.02 * (2 ** attempt))
        self.persist_failures = getattr(self, 'persist_failures', 0) + 1
        if self.persist_failures >= 3:
            self.stopped = True                        # cannot account safely -> stop new calls
            self.stop_reason = f'budget persistence failed: {type(last).__name__}'

    def reserve(self) -> bool:
        with self.lock:
            if (self.stopped or self.calls + 1 > self.max_calls
                    or self.tokens + self.reserved_tokens + EST_TOKENS > self.max_tokens):
                self.stopped = True
                self.stop_reason = getattr(self, 'stop_reason', 'budget exhausted')
                return False
            self.calls += 1
            self.reserved_tokens += EST_TOKENS
            return True

    def settle(self, used_tokens: int) -> None:
        with self.lock:
            self.reserved_tokens = max(0, self.reserved_tokens - EST_TOKENS)
            self.tokens += max(0, int(used_tokens or 0))
            self._persist()


AUTH_HTTP = (401, 402, 403)
TRANSIENT_HTTP = (429, 503)


class CircuitBreaker:
    """Stops admitting new requests after repeated account/permission rejections.

    401/402/403 -> counts consecutive authorization failures; 3 in a row opens the breaker.
    429/503     -> bounded exponential backoff honouring Retry-After (capped), limited attempts.
    Once open, no further request is sent; untouched tasks stay `pending`.
    """

    def __init__(self, state_path: Path | None = None, threshold: int = 3,
                 max_backoff_s: float = 30.0, max_retries: int = 2):
        self.lock = threading.Lock()
        self.state_path = state_path
        self.threshold = threshold
        self.max_backoff_s = max_backoff_s
        self.max_retries = max_retries
        self.consecutive = 0
        self.open = False
        self.events: list[dict] = []
        if state_path and state_path.exists():
            try:
                prev = json.loads(state_path.read_text(encoding='utf-8'))
                self.open = bool(prev.get('open'))
                self.consecutive = int(prev.get('consecutive_auth_failures', 0))
                self.events = list(prev.get('events', []))[-50:]
            except (OSError, ValueError):
                pass

    def record_success(self) -> None:
        with self.lock:
            self.consecutive = 0

    @staticmethod
    def status_of(exc: BaseException) -> int | None:
        msg = str(exc)
        for code in ('401', '402', '403', '429', '503'):
            if f'HTTP {code}' in msg:
                return int(code)
        return None

    @staticmethod
    def sanitise(exc: BaseException) -> str:
        msg = str(exc).replace('\n', ' ')
        for token in ('Bearer ', 'sk-'):
            if token in msg:
                msg = msg.split(token)[0] + '<redacted>'
        return msg[:200]

    def record(self, code: int | None, exc: BaseException) -> None:
        with self.lock:
            if code in AUTH_HTTP:
                self.consecutive += 1
                if self.consecutive >= self.threshold and not self.open:
                    self.open = True
                    self._log('open', code, exc)
                    return
            self._log('refused' if code in AUTH_HTTP else 'transient', code, exc)

    def _log(self, kind: str, code: int | None, exc: BaseException) -> None:
        self.events.append(dict(kind=kind, http_status=code, at_utc=C.utc_now() if hasattr(C, 'utc_now') else None,
                                detail=self.sanitise(exc)))
        if self.state_path:
            try:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                self.state_path.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2),
                                           encoding='utf-8')
            except OSError:
                pass

    def snapshot(self) -> dict:
        return dict(open=self.open, consecutive_auth_failures=self.consecutive,
                    threshold=self.threshold, events=self.events[-50:])

    def backoff(self, attempt: int, retry_after: float | None) -> float:
        wait = min(self.max_backoff_s, 0.5 * (2 ** attempt))
        if retry_after:
            wait = min(self.max_backoff_s, max(wait, retry_after))
        return wait


class FakePlanner:
    """Offline planner for tests: deterministic, never touches the network."""

    def __init__(self, verdict='supports_pass'):
        self.verdict = verdict
        self.last_usage = 0

    def decide(self, state, timeout_s):
        obs = [e['id'] for ob in state.get('observations', []) for e in ob.get('evidence', [])]
        if state.get('must_finish') or obs:
            return dict(action='finish', verdict=self.verdict,
                        evidence_ids=obs[:3] or ['score_context.total_score'],
                        exclusion_ids=[], confidence=0.6)
        return dict(action='call_tools', tools=['amount_deviation'])


def build_agent(version: str, key: str, spec: dict, ctx: dict, handlers, budget: Budget,
                fake: bool, token_opt: str = 'opt0', v1_profile: str = 'legacy'):
    """Construct the frozen agent for one version. V0/V1 differ only by the prompt layer."""
    gz = _gz()
    from m5_agent import AgentConfig, InvestigationAgent
    from m5_tools import DEFAULT_TOOLS, ToolRegistry

    opt_level = token_opt
    trace: list[dict] = []
    box = {'tid': None}

    def _apply(st):
        if version == 'v1' and v1_profile == 'opt' and st.get('observations'):
            st['behavior_stats'] = V1_STATS.summarize(st['observations'], ctx)
        if opt_level == 'opt0':
            st['score_context'] = ctx
        else:
            st['score_context'] = T_OPT.dedupe_score_context(ctx)
            if opt_level == 'opt2':
                st['observations'] = T_OPT.pack_observations(st.get('observations', []), 'opt2')
        return st

    def wrap(name):
        def call(context):
            if context.get('transaction_id') != box['tid']:
                raise ValueError('tool target mismatch')
            payload = handlers[name](context)
            trace.append(dict(tool=name, payload=payload))
            return payload
        return call

    if fake:
        class FakeWithCtx(FakePlanner):
            def decide(self, state, timeout_s):
                return super().decide(_apply(dict(state)), timeout_s)
        planner = FakeWithCtx()
    else:
        class ScorePlanner(gz.Planner):
            def decide(self, state, timeout_s):
                if not budget.reserve():
                    raise RuntimeError('BUDGET_EXHAUSTED')
                st = _apply(dict(state))
                out = None                     # explicit lifecycle: no use before assignment
                try:
                    out = super().decide(st, timeout_s)
                except BaseException:
                    # the request was still sent and charged: settle the reserved budget, then
                    # re-raise the original error so the failure keeps its real classification
                    self.last_usage = 0
                    budget.settle(0)
                    raise
                usage = out.get('_m5_usage') if isinstance(out, dict) else None
                used = int((usage or {}).get('total_tokens') or 0)
                self.last_usage = used
                budget.settle(used)
                return out
        planner = ScorePlanner(key, spec)
        planner.last_usage = 0
    reg = ToolRegistry(handlers={k: wrap(k) for k in DEFAULT_TOOLS})
    agent = InvestigationAgent(planner, reg, AgentConfig(
        max_steps=3, max_tool_calls=5, latency_budget_ms=spec['latency_budget_ms']))
    return agent, trace, box, planner


def _valid(rec: dict, version: str, input_hash: str, config_hash: str, fake: bool,
           token_opt: str = 'opt0') -> bool:
    """A cached row is reusable only if it is a finished answer from the same configuration."""
    if not isinstance(rec, dict):
        return False
    if rec.get('version') != f'{version}-score':
        return False
    if rec.get('input_hash') != input_hash or rec.get('config_hash') != config_hash:
        return False
    if rec.get('mode') != ('fake_llm' if fake else 'real_llm'):
        return False
    if rec.get('optimization_version', 'opt0') != token_opt:
        return False
    return not rec.get('error')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='d_final_1001')
    ap.add_argument('--agent', choices=['v0', 'v1', 'v2', 'both'], default='both')
    ap.add_argument('--concurrency', type=int, default=20)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--resume', action='store_true', default=True)
    ap.add_argument('--max-api-calls', type=int, default=3600)
    ap.add_argument('--max-tokens', type=int, default=16000000)
    ap.add_argument('--fake', action='store_true', help='offline FakeLLM (tests only)')
    ap.add_argument('--round', type=int, default=None, help='official round (1 or 2) -> D<n> files')
    ap.add_argument('--dataset', default=None, help='official dataset name for the MCP history DB')
    ap.add_argument('--system', default=None, help='pre-registered system tag (SYS_<tag> files)')
    ap.add_argument('--v1-gate', choices=['off', 'on'], default='off',
                    help='reliability gate for the optimised V1 (off until validated)')
    ap.add_argument('--v1-profile', choices=['legacy', 'opt'], default='legacy',
                    help='legacy = frozen V1 text (old caches valid); opt = optimised V1')
    ap.add_argument('--token-opt', choices=['opt0', 'opt1', 'opt2'], default='opt0',
                    help='request construction version; opt0 is the frozen baseline')
    ap.add_argument('--smoke', type=int, default=None, help='investigate N paired transactions')
    a = ap.parse_args(argv)
    out = C.run_dir(a.run_id)
    if not (out / 'config.json').exists():
        raise SystemExit('run prepare first')
    cfg = C.readj(out / 'config.json')
    # Round/System selector: D1..D3 shared pools, or a pre-registered system-specific pool.
    if getattr(a, 'system', None):
        stem, res_stem = f'SYS_{a.system}', f'SYS_{a.system}'
    elif a.round:
        stem, res_stem = f'D{a.round}', f'D{a.round}'
    else:
        stem, res_stem = 'D1', ''
    cand_file = out / f'{stem}_agent_candidates.csv'
    ctx_file = out / f'{stem}_score_context.jsonl'
    if stem == 'D1' and not cand_file.exists():
        cand_file, ctx_file = out / 'D1_candidates.csv', out / 'D1_score_context.jsonl'
    if not cand_file.exists() or not ctx_file.exists():
        raise SystemExit(f'missing {cand_file.name}/{ctx_file.name}: run the prepare stage for it first')
    ctx = {}
    for line in ctx_file.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        ctx[r['transaction_id']] = r
    import pandas as pd
    cand = pd.read_csv(cand_file)
    all_ids = cand.transaction_id.tolist()
    ids = all_ids
    if a.smoke:
        a.limit = a.smoke
    if a.limit:
        ids = ids[:a.limit]
    if a.token_opt != 'opt0':
        res_stem = f'{res_stem}_{a.token_opt}' if res_stem else a.token_opt
    if a.fake:
        res_stem = f'FAKE_{res_stem}' if res_stem else 'FAKE'
    versions = ['v0', 'v1'] if a.agent == 'both' else [a.agent]
    input_hash = C.sha(cand_file)
    bstate = out / ('budget_state_fake.json' if a.fake else 'budget_state.json')
    budget = Budget(a.max_api_calls, a.max_tokens, bstate)
    breaker = CircuitBreaker(out / 'circuit_breaker.json')
    usage_path = out / 'api_usage.jsonl'
    lock = threading.Lock()
    fail_dir = out / 'failed_attempts'

    def run_one(task):
        tid, version = task
        if breaker.open or getattr(budget, 'stopped', False):
            return 'pending', tid, version
        vstem = 'v2' if version == 'v2' else (
            f'{version}_v1opt' if (version == 'v1' and a.v1_profile == 'opt') else version)
        target = out / (f'{res_stem}_{vstem}_score_results' if res_stem else f'{vstem}_score_results') / f'{tid}.json'
        v2_prompt = C.GZ / 'prompts' / 'v2_evidence_fusion.txt'
        if version == 'v2':
            cfg_hash = C.config_hash(dict(cfg, agent='v2', token_opt=a.token_opt,
                                          v2_prompt_sha=C.sha(v2_prompt), v2_gate='evidence_fusion_1'))
        use_opt_v1 = (version == 'v1' and a.v1_profile == 'opt')
        prompt_file = (C.GZ / 'prompts' / ('v1.txt' if use_opt_v1 else 'v1_legacy_2026-12-05.txt'))
        if use_opt_v1:
            cfg_hash = C.config_hash(dict(cfg, agent=version, token_opt=a.token_opt,
                                          v1_profile='opt', v1_prompt_sha=C.sha(prompt_file),
                                          v1_gate=a.v1_gate))
        else:
            # legacy keeps the historical hash formula so old V1 rows stay valid
            cfg_hash = C.config_hash(dict(cfg, agent=version, token_opt=a.token_opt))
        if a.resume and target.exists():
            try:
                old = json.loads(target.read_text(encoding='utf-8'))
            except Exception:  # noqa: BLE001
                old = None
            if old is not None and _valid(old, version, input_hash, cfg_hash, a.fake, a.token_opt):
                return 'cached', tid, version
            if old is not None:
                with lock:
                    fail_dir.mkdir(parents=True, exist_ok=True)
                    (fail_dir / f'{target.stem}.{int(time.time())}.json').write_text(
                        json.dumps(old, ensure_ascii=False), encoding='utf-8')
        item_ctx = dict(ctx[tid])
        rec = dict(transaction_id=tid, version=f'{version}-score', reference_label='UNCERTAIN',
                   raw_label=None, model_calls=0, tool_calls=0, agent_latency_ms=0.0,
                   error=None, mode='fake_llm' if a.fake else 'real_llm',
                   optimization_version=a.token_opt,
                   agent_version=version,
                   input_hash=input_hash, config_hash=cfg_hash, tokens=0)
        try:
            if a.fake:
                rec.update(reference_label='NORMAL', raw_label='supports_pass', model_calls=1, tool_calls=1)
            else:
                gz = _gz()
                key, base, model = gz.settings()
                spec = gz.live_spec(version, base, model)
                spec['latency_budget_ms'] = 120000
                if version == 'v2':
                    spec['v2_prompt_path'] = str(v2_prompt)
                else:
                    spec['v1_prompt_path'] = str(prompt_file)
                from m5_mcp_client import make_handlers
                # dataset must follow the round/system: the DB holds only its own seed's ids,
                # so falling back to dataset1 makes every query fail closed.
                ds_name = a.dataset or ({1: 'new_d1', 2: 'new_d2', 3: 'new_d3'}.get(a.round)
                                        or ('new_d3' if a.system else 'dataset1'))
                db = ((C.PROJECT / 'M5' / 'official_datasets' / ds_name / 'hist.db')
                      if ds_name.startswith('new_') else (C.GZ / 'data/dataset1/hist.db'))
                h = make_handlers(db, split='test')
                agent, trace, box, planner = build_agent(version, key, spec, item_ctx, h, budget,
                                                         False, a.token_opt, a.v1_profile)
                box['tid'] = tid
                t = item_ctx['transaction']
                row = dict(transaction_id=tid, evidence_context={'tools': {}},
                           amount=t['amount'], currency=t['currency'], timestamp=t['timestamp'],
                           p=item_ctx['p_b'], total_score=item_ctx['total_score'],
                           missing_key_fields=bool(item_ctx['missing_reasons']),
                           cold_start=t['history_txn_count'] < 20)
                ans = agent.investigate(row)
                if version == 'v2':
                    p_mark = float(item_ctx.get('p_b') or 0.0)
                    s_mark = float(item_ctx.get('total_score') or 0.0)
                    verdict_mark = gz.verdict_label(ans.get('model_verdict'))
                    rec['audit'] = dict(
                        risk_conflict_detected=bool(
                            (p_mark >= 0.5 and verdict_mark == 'NORMAL') or
                            (s_mark >= 30 and verdict_mark == 'NORMAL') or
                            (p_mark < 0.5 and verdict_mark == 'FRAUD' and s_mark < 30)),
                        risk_conflict_resolved=(verdict_mark in ('FRAUD', 'NORMAL')),
                        supporting_fraud_evidence=bool(ans.get('cited_evidence_ids')),
                        supporting_normal_evidence=bool(ans.get('cited_exclusion_ids')),
                        p_b=p_mark, total_score=s_mark, note='audit only; verdict never altered')
                if not ans.get('error'):
                    breaker.record_success()
                rec.update(reference_label=gz.reference(ans),
                           raw_label=gz.verdict_label(ans.get('model_verdict')),
                           model_calls=ans['model_calls'], tool_calls=ans['tool_calls'],
                           agent_latency_ms=ans['agent_latency_ms'], error=ans.get('error'),
                           tokens=int(getattr(planner, 'last_usage', 0) or 0),
                           tool_trace=trace)
        except Exception as exc:  # noqa: BLE001
            code = CircuitBreaker.status_of(exc)
            rec['http_status'] = code
            rec['error'] = f'{type(exc).__name__}: {str(exc)[:160]}'
            if code in TRANSIENT_HTTP:
                attempt = 0
                while attempt < breaker.max_retries and not breaker.open:
                    wait = breaker.backoff(attempt, None)
                    time.sleep(min(wait, 2.0))          # deterministic cap for offline tests
                    breaker.record(code, exc)
                    attempt += 1
                rec['retry_count'] = attempt
            else:
                breaker.record(code, exc)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')
        tmp.replace(target)
        with lock:
            with usage_path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(transaction_id=tid, version=version,
                                        calls=rec['model_calls'], tokens=rec['tokens'],
                                        latency_ms=rec['agent_latency_ms'], error=rec['error']),
                                   ensure_ascii=False) + '\n')
        return ('failed' if rec['error'] else 'done'), tid, version

    tasks = [(tid, v) for tid in ids for v in versions]
    t0 = time.time()
    stats = {'done': 0, 'cached': 0, 'failed': 0, 'pending': 0}
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for i, (status, tid, ver) in enumerate(pool.map(run_one, tasks), 1):
            stats[status] = stats.get(status, 0) + 1
            if i % 25 == 0 or i == len(tasks):
                print(json.dumps(dict(progress=f'{i}/{len(tasks)}', concurrency=a.concurrency,
                                      calls=budget.calls, tokens=budget.tokens,
                                      elapsed_s=round(time.time() - t0, 1), **stats)), flush=True)
            if (budget.stopped or breaker.open) and status not in ('cached',):
                print(json.dumps(dict(stop='circuit_breaker' if breaker.open else 'budget',
                                      reason=getattr(budget, 'stop_reason', None),
                                      consecutive_auth=breaker.consecutive)), flush=True)
                break

    # Terminal state is judged over the FULL candidate set, never over this invocation's slice.
    complete = 0
    for tid in all_ids:
        for v in versions:
            p = out / (f'{res_stem}_{v}_score_results' if res_stem else f'{v}_score_results') / f'{tid}.json'
            if not p.exists():
                continue
            try:
                rec = json.loads(p.read_text(encoding='utf-8'))
            except Exception:  # noqa: BLE001
                continue
            if _valid(rec, v, input_hash,
                      C.config_hash(dict(cfg, agent=v, token_opt=a.token_opt)), a.fake, a.token_opt):
                complete += 1
    expected = len(all_ids) * len(versions)
    st = C.readj(out / 'status.json') if (out / 'status.json').exists() else {}
    key = 'investigate_fake' if a.fake else 'investigate'
    st[key] = 'done' if complete == expected else 'partial'   # fake never touches 'investigate'
    st['investigate_stats'] = dict(complete=complete, expected=expected, run=stats,
                                   circuit_breaker=breaker.snapshot(),
                                   budget=dict(calls=budget.calls, tokens=budget.tokens),
                                   agents=versions, limited=bool(a.limit or a.smoke), fake=a.fake)
    C.dumpj(out / 'status.json', st)
    shown = st.get('investigate_fake' if a.fake else 'investigate')
    C.dumpj(out / 'circuit_breaker.json', breaker.snapshot())
    print(json.dumps(dict(complete=complete, expected=expected, status=shown,
                          breaker_open=breaker.open, pending=stats.get('pending', 0),
                          calls=budget.calls, tokens=budget.tokens), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
