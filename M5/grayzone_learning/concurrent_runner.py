"""Concurrent, adaptive, resumable execution of gray-zone investigations.

Why this exists
---------------
The 53 gray-zone transactions have no business dependency on each other, but the serial runner
waited for each one before starting the next, so wall-clock time was ~53 x (latency + overhead).
This module keeps the *investigation* exactly as it was (same agent, prompt, tools, budgets,
evidence policy, M4 fusion) and only changes the scheduling: transactions run in parallel, each
in its own thread with its own agent context, tool session and trace.

Guarantees
----------
* One process only. The serial runner must not be running at the same time; a lock file enforces it.
* Per transaction: independent Planner, ToolRegistry, MCP session (one subprocess per worker
  thread, created lazily and reused), evidence store, tool trace and time budget. No state is
  shared between transactions.
* The 45 s per-transaction budget still applies to *investigation* time only. Queue waiting time is
  measured separately (`queue_ms`) and never charged to the agent.
* A global semaphore caps in-flight LLM requests, so raising concurrency cannot multiply requests
  beyond the configured ceiling.
* Results are written atomically one file per transaction (`tmp` + `os.replace`), so a crash or a
  concurrent write can never corrupt a record or duplicate one. Completed rows are never re-run.
* Adaptive concurrency: starts at --concurrency, rises while everything succeeds, backs off on
  429 / connection resets / timeouts, and stops dispatching immediately on 401/402/404.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (RUNS, dataset_dir, load_config, read_json, read_jsonl,  # noqa: E402
                    sha256_file, utc_now, write_json)
from runner import (Planner, batch_root, check_freeze, code_hashes, config_router,  # noqa: E402
                    guard_keys, live_spec, records, reference, settings, verdict_label)
from m5_agent import AgentConfig, InvestigationAgent  # noqa: E402
from m5_mcp_client import make_handlers  # noqa: E402
from m5_tools import DEFAULT_TOOLS, ToolRegistry  # noqa: E402
from router import State, fuse, route  # noqa: E402

STOP_EVENTS = (401, 402, 403, 404)          # never retry dispatch
BACKOFF_CODES = (429, 500, 502, 503, 504)
_thread_local = threading.local()


class Stats:
    def __init__(self, total: int):
        self.lock = threading.Lock()
        self.total = total
        self.done = 0
        self.ok = 0
        self.fail = 0
        self.latencies: list[float] = []
        self.queues: list[float] = []
        self.errors: dict[str, int] = {}
        self.started = time.monotonic()
        self.stop_reason: str | None = None

    def record(self, latency_ms: float, queue_ms: float, error: str | None) -> None:
        with self.lock:
            self.done += 1
            self.latencies.append(latency_ms)
            self.queues.append(queue_ms)
            if error:
                self.fail += 1
                key = error.split('(')[0].strip()[:60]
                self.errors[key] = self.errors.get(key, 0) + 1
            else:
                self.ok += 1

    def snapshot(self, concurrency: int) -> dict:
        with self.lock:
            elapsed = max(1e-6, time.monotonic() - self.started)
            rate = self.done / elapsed * 60
            remaining = self.total - self.done
            eta = remaining / max(1e-6, self.done / elapsed) if self.done else None
            lat = sorted(self.latencies)
            q = sorted(self.queues)
            return dict(total=self.total, done=self.done, remaining=remaining,
                        concurrency=concurrency, ok=self.ok, fail=self.fail,
                        avg_latency_ms=round(sum(lat) / len(lat), 1) if lat else None,
                        p95_latency_ms=round(lat[int(.95 * (len(lat) - 1))], 1) if lat else None,
                        avg_queue_ms=round(sum(q) / len(q), 1) if q else None,
                        throughput_per_min=round(rate, 2),
                        eta_s=round(eta, 1) if eta else None,
                        errors=dict(self.errors), stop_reason=self.stop_reason,
                        elapsed_s=round(elapsed, 1))


class Adaptive:
    """Grows concurrency cautiously while the provider is healthy; backs off on pressure signals.

    Tuned after the first V1 pass ramped 10 -> 24 in ~8 s and then collapsed to 2, producing
    connection errors that were really caused by our own burst. Growth is now slow (+2, after four
    clean windows), shrinkage is gentle (-2) and pressure decays instead of resetting instantly.
    """

    def __init__(self, start: int, lo: int, hi: int):
        self.value = start
        self.lo, self.hi = lo, hi
        self.lock = threading.Lock()
        self.last_window_done = 0
        self.last_window_fail = 0
        self.pressure = 0
        self.healthy_windows = 0

    def observe(self, done: int, fail: int, pressure_signals: int) -> str:
        with self.lock:
            d_done = done - self.last_window_done
            d_fail = fail - self.last_window_fail
            self.last_window_done, self.last_window_fail = done, fail
            if pressure_signals or d_fail:
                self.pressure += 1 + min(d_fail, 2)
                self.healthy_windows = 0
                if self.pressure >= 3 and self.value > self.lo:
                    before = self.value
                    self.value = max(self.lo, self.value - 2)
                    self.pressure = 1
                    return f'backoff {before} -> {self.value}'
                return f'hold {self.value} (pressure)'
            if d_done:
                self.pressure = max(0, self.pressure - 1)
                self.healthy_windows += 1
                if self.healthy_windows >= 4 and self.value < self.hi:
                    before = self.value
                    self.value = min(self.hi, self.value + 2)
                    self.healthy_windows = 0
                    return f'ramp {before} -> {self.value}'
            return f'hold {self.value}'


def handlers_for(root: Path):
    """One MCP session per worker thread (each spawns its own read-only server process)."""
    h = getattr(_thread_local, 'handlers', None)
    if h is None:
        h = make_handlers(root / 'hist.db', split='test')
        _thread_local.handlers = h
    return h


def investigate_one(item: dict, ctx: dict) -> dict:
    """Run one transaction end-to-end in this thread; returns the record to persist."""
    tid = item['transaction_id']
    root = ctx['root']
    key, sp = ctx['key'], ctx['spec']
    t_start = time.monotonic()
    queue_ms = round((t_start - item['_enqueued']) * 1000, 1)
    trace: list[dict] = []
    handlers = handlers_for(root)

    def wrap(name):
        def call(context):
            if context.get('transaction_id') != tid:
                raise ValueError('Tool target mismatch')
            payload = handlers[name](context)
            guard_keys(payload)
            trace.append(dict(tool=name, payload=payload))
            return payload
        return call

    planner = Planner(key, sp)
    reg = ToolRegistry(handlers={k: wrap(k) for k in DEFAULT_TOOLS})
    agent = InvestigationAgent(planner, reg, AgentConfig(
        max_steps=3, max_tool_calls=5, latency_budget_ms=sp['latency_budget_ms']))
    a = item['agent_input']
    d = route(a, config_router())
    if d.state != State.REVIEW_AGENT:
        raise RuntimeError('refusing non gray route')
    answer = agent.investigate(a)
    ref = reference(answer)
    formal = fuse(d, answer)
    return dict(transaction_id=tid, dataset=ctx['dataset'], version=ctx['version'],
                mode='real_llm', reference_label=ref,
                reference_scope='E1 advisory only, not independently verified truth or payment permission',
                raw_label=verdict_label(answer.get('model_verdict')),
                formal_validated_label=verdict_label(answer.get('verdict')),
                agent=answer, advisory_details=planner.last, tool_trace=trace,
                transport_retries=planner.transport_retries,
                formal_decision=formal.as_row(), recorded_at=utc_now(),
                execution=dict(queue_ms=queue_ms, wall_ms=round((time.monotonic() - t_start) * 1000, 1),
                               concurrency=ctx['concurrency_at_dispatch']))


def persist(path: Path, payload: dict) -> None:
    """Atomic, unique file per transaction: no partial JSON, no duplicate/overwritten record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str),
                   encoding='utf-8')
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=['dataset1', 'dataset2'])
    ap.add_argument('version', choices=['v0', 'v1', 'v2'])
    ap.add_argument('--concurrency', type=int, default=10)
    ap.add_argument('--max-concurrency', type=int, default=24)
    ap.add_argument('--min-concurrency', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None, help='cap number of new transactions this run')
    ap.add_argument('--retry-technical', action='store_true',
                    help='also re-run rows whose only problem was a technical failure (judgement '
                         'errors and deliberate abstentions are never included)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--batch', default=None,
                    help='explicit batch directory under runs/; required to start a new batch when '
                         'the provider-derived name already holds a differently configured run')
    ap.add_argument('--no-adapt', action='store_true', help='keep the initial concurrency fixed')
    a = ap.parse_args(argv)
    if not (1 <= a.min_concurrency <= a.concurrency <= a.max_concurrency <= 53):
        raise SystemExit('require 1 <= min <= concurrency <= max <= 53')

    key, base, model = settings()
    batch = a.batch or settings.batch
    sp = live_spec(a.version, base, model, settings.provider, batch)
    sp['credential_source'] = settings.source

    if a.dataset == 'dataset2':
        frozen = check_freeze()
        allowed = {'v0', frozen['best'], *frozen.get('auxiliary', [])}
        if a.version not in allowed:
            raise SystemExit(f'Only frozen V0, best ({frozen["best"]}) and registered auxiliary '
                             f'({frozen.get("auxiliary", [])}) versions are allowed on Dataset 2')
        if a.version in frozen['specs'] and sp != frozen['specs'][a.version]:
            raise SystemExit('REFUSED: configuration differs from the frozen spec for this version')

    rows = read_jsonl(dataset_dir(a.dataset) / 'agent.jsonl')
    outdir = batch_root(batch) / a.dataset / a.version
    manifest = dict(spec=sp, dataset=a.dataset, batch=batch, provider=settings.provider,
                    input_hash=sha256_file(dataset_dir(a.dataset) / 'agent.jsonl'),
                    db_hash=sha256_file(dataset_dir(a.dataset) / 'hist.db'), mode='real_llm',
                    scheduler='concurrent')
    p = outdir / 'manifest.json'
    if p.exists() and read_json(p) != manifest:
        raise SystemExit('REFUSED: checkpoint manifest differs (different model/prompt/budget). '
                         'Do not mix experiments.')
    done = {r['transaction_id'] for r in records(a.dataset, a.version, batch)}
    retry_ids: set[str] = set()
    if a.retry_technical:
        from audit_failures import classify
        for r in records(a.dataset, a.version, batch):
            c = classify(r)
            if c['technical'] and c['retest_allowed']:
                retry_ids.add(r['transaction_id'])
        # Archive the superseded attempt before overwriting, so nothing is silently replaced.
        arch = outdir / 'retest' / 'attempts'
        arch.mkdir(parents=True, exist_ok=True)
        for tid in sorted(retry_ids):
            src = outdir / 'rows' / f'{tid}.json'
            if src.exists():
                src.replace(arch / f'{tid}.{utc_now().replace(":", "")}.json')
        done -= retry_ids
    todo = [r for r in rows if r['transaction_id'] not in done]
    if a.limit is not None:
        todo = todo[:a.limit]
    print(json.dumps({'batch': batch, 'provider': settings.provider, 'model': model,
                      'total': len(rows), 'already_done': len(done), 'to_run': len(todo),
                      'concurrency': a.concurrency, 'max_concurrency': a.max_concurrency,
                      'dry_run': a.dry_run}, ensure_ascii=False))
    if a.dry_run or not todo:
        print('DRY RUN / nothing to do; no API call made.')
        return 0

    lock = outdir / '.running.lock'
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'rows').mkdir(parents=True, exist_ok=True)
    if lock.exists():
        raise SystemExit(f'REFUSED: another run holds {lock}. Wait for it to finish, or remove the '
                         'file only after confirming no process is running.')
    lock.write_text(json.dumps({'pid': os.getpid(), 'started': utc_now()}), encoding='utf-8')
    if not p.exists():
        write_json(p, manifest)

    stats = Stats(len(todo))
    adaptive = Adaptive(a.concurrency, a.min_concurrency, a.max_concurrency)
    stop = threading.Event()
    now = time.monotonic()
    work = [dict(r, _enqueued=now) for r in todo]
    window = {'pressure': 0}

    def run_item(item):
        if stop.is_set():
            return item['transaction_id'], None, 'STOPPED'
        try:
            rec = investigate_one(item, dict(root=dataset_dir(a.dataset), key=key, spec=sp,
                                             dataset=a.dataset, version=a.version,
                                             concurrency_at_dispatch=adaptive.value))
        except Exception as exc:  # noqa: BLE001  isolate one transaction's failure
            return item['transaction_id'], None, f'{type(exc).__name__}: {str(exc)[:180]}'
        err = str(rec['agent'].get('error') or '')
        import re as _re
        if any(_re.search(rf'HTTP {c}\b', err) for c in STOP_EVENTS):
            with stats.lock:
                stats.stop_reason = f'fatal provider error: {err[:120]}'
            stop.set()
        if any(_re.search(rf'HTTP {c}\b', err) for c in BACKOFF_CODES):
            window['pressure'] += 1
        if 'ConnectionError' in err or 'ReadTimeout' in err or 'ConnectionReset' in err:
            window['pressure'] += 1
        persist(outdir / 'rows' / f"{item['transaction_id']}.json", rec)
        return item['transaction_id'], rec, None

    with ThreadPoolExecutor(max_workers=a.max_concurrency, thread_name_prefix='gz') as pool:
        pending = []
        cursor = 0
        last_report = 0.0
        try:
            while cursor < len(work) or pending:
                # dispatch up to the current adaptive concurrency
                while (cursor < len(work) and not stop.is_set()
                       and len(pending) < adaptive.value):
                    pending.append(pool.submit(run_item, work[cursor]))
                    cursor += 1
                if not pending:
                    break
                finished = [f for f in pending if f.done()]
                for f in finished:
                    pending.remove(f)
                    tid, rec, err = f.result()
                    if err == 'STOPPED':
                        continue
                    if rec is None:
                        stats.record(0, 0, err)
                    else:
                        stats.record(rec['agent']['agent_latency_ms'],
                                     rec['execution']['queue_ms'],
                                     rec['agent'].get('error'))
                now = time.monotonic()
                if now - last_report >= 2.0:
                    last_report = now
                    snap = stats.snapshot(adaptive.value)
                    print(json.dumps(snap, ensure_ascii=False), flush=True)
                    write_json(outdir / 'progress.json', snap)
                    if not a.no_adapt and not stop.is_set():
                        change = adaptive.observe(snap['done'], snap['fail'], window['pressure'])
                        window['pressure'] = 0
                        if 'ramp' in change or 'backoff' in change:
                            print(f'[adaptive] {change}', flush=True)
                if stop.is_set() and not pending:
                    break
                time.sleep(0.05)
        finally:
            final = stats.snapshot(adaptive.value)
            final['finished_utc'] = utc_now()
            final['scheduler'] = 'concurrent'
            final['initial_concurrency'] = a.concurrency
            final['max_concurrency_used'] = a.max_concurrency
            write_json(outdir / 'progress.json', final)
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
    snap = read_json(outdir / 'progress.json')
    print(json.dumps({k: snap[k] for k in ('total', 'done', 'ok', 'fail', 'avg_latency_ms',
                                           'avg_queue_ms', 'throughput_per_min', 'elapsed_s',
                                           'stop_reason')}, ensure_ascii=False, indent=2))
    if snap.get('stop_reason'):
        print('STOPPED: ' + snap['stop_reason'])
        return 2
    print('All requested transactions processed.' if snap['done'] >= snap['total']
          else 'PARTIAL: resume with the same command.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
