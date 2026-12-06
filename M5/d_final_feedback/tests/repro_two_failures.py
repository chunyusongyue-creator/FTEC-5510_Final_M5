"""Deterministic offline repro of the two failures (no LLM, no network)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / 'M5'))
sys.path.insert(0, str(ROOT / 'M5' / 'd_final_feedback'))
sys.dont_write_bytecode = True

import requests  # noqa: E402
import investigate as I  # noqa: E402
import df_common as C  # noqa: E402
from m5_agent import AgentConfig, InvestigationAgent  # noqa: E402
from m5_tools import DEFAULT_TOOLS, ToolRegistry  # noqa: E402

OUT = ROOT / 'M5' / 'official_results' / 'official_1001'
ctx = {}
for line in (OUT / 'D1_score_context.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(line)
    ctx[r['transaction_id']] = r
tid = 'v1p2-s20261211-e00074486'
item = ctx[tid]
results = {}

# --- 1) V1 planner: a transport failure must surface as the original ModelError, not UnboundLocalError
class Boom:
    def __init__(self):
        import requests
        self.calls = 0

    def post(self, *a, **k):
        self.calls += 1
        raise requests.ConnectionError('simulated drop')


gz = I._gz()
spec = dict(version='v1', model='mock', endpoint='https://example.invalid', temperature=0.0,
            top_p=1.0, max_tokens=1600, max_llm_calls=5, latency_budget_ms=120000, hashes={})
budget = I.Budget(5, 1_000_000)
orig_post = requests.post
requests.post = Boom().post
try:
    agent, trace, box, planner = I.build_agent('v1', 'test', spec, item, {}, budget, False)
    box['tid'] = tid
    try:
        planner.decide({'observations': [], 'must_finish': False}, 30)
        results['v1_transport'] = 'NO_ERROR_RAISED'
    except Exception as exc:  # noqa: BLE001
        results['v1_transport'] = f'{type(exc).__name__}: {str(exc)[:60]}'
finally:
    requests.post = orig_post
results['v1_not_unboundlocal'] = 'UnboundLocal' not in results['v1_transport']
results['budget_calls_after_error'] = budget.calls
results['budget_tokens_after_error'] = budget.tokens

# --- 2) V0: duplicate / unauthorized tool guard is the frozen agent's own check (unchanged)
class DupPlanner:
    def __init__(self):
        self.n = 0

    def decide(self, state, timeout_s):
        self.n += 1
        if state.get('observations'):
            # unauthorized (verification tools are not enabled) -> frozen agent must refuse
            return {'action': 'call_tools', 'tools': ['get_beneficiary_verification']}
        return {'action': 'call_tools', 'tools': ['beneficiary_history']}


reg = ToolRegistry(handlers={k: (lambda c: {'as_of_utc': '2026-01-01T00:00:00+00:00'})
                             for k in DEFAULT_TOOLS})
agent = InvestigationAgent(DupPlanner(), reg, AgentConfig(max_steps=3, max_tool_calls=5,
                                                          latency_budget_ms=20000))
row = dict(transaction_id=tid, amount=item['transaction']['amount'],
           currency=item['transaction']['currency'], timestamp=item['transaction']['timestamp'],
           p=item['p_b'], total_score=item['total_score'], missing_key_fields=False, cold_start=False,
           evidence_context={'tools': {}})
out = agent.investigate(row)
results['v0_duplicate_guard'] = out.get('error')
results['v0_guard_is_frozen_agent'] = 'duplicate or unauthorized tool' in str(out.get('error'))

# --- 3) cache classification: only the two failures are retried
st = json.loads((OUT / 'status.json').read_text(encoding='utf-8'))
cfg = C.readj(OUT / 'config.json')
ih = C.sha(OUT / 'D1_agent_candidates.csv')
retry, keep = [], []
for v in ('v0', 'v1'):
    for f in sorted((OUT / f'D1_{v}_score_results').glob('*.json')):
        rec = json.loads(f.read_text(encoding='utf-8'))
        ok = I._valid(rec, v, ih, C.config_hash(dict(cfg, agent=v)), False)
        (keep if ok else retry).append(f.stem)
results['valid_cached'] = len(keep)
results['will_retry'] = retry
print(json.dumps(results, ensure_ascii=False, indent=1))
print('PASS' if (results['v1_not_unboundlocal'] and results['v0_guard_is_frozen_agent']
                and results['budget_calls_after_error'] == 1
                and len(keep) == 8 and len(retry) == 2 and set(retry) == {tid}) else 'FAIL')
