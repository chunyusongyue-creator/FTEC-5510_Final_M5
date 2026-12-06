"""Real offline integration check of the official pipeline (no API, temp run id, FakeLLM).

Runs the actual CLI entry points, real files, real data and the real MCP DB.
Usage: python M5/d_final_feedback/tests/integration_official.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
RUN = ROOT / 'M5' / 'd_final_feedback' / 'run.py'
RUN_ID = '_integration_official'
OUT = ROOT / 'M5' / 'official_results' / RUN_ID
results = []


def step(name: str, args: list[str], expect: int = 0, timeout: int = 900):
    cmd = [sys.executable, '-B', str(RUN)] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    ok = (p.returncode == expect)
    results.append(dict(stage=name, ok=ok, rc=p.returncode, secs=round(time.time() - t0, 1),
                        tail=(p.stdout or p.stderr or '').strip().splitlines()[-1:] ))
    print(f'{"PASS" if ok else "FAIL"} {name} rc={p.returncode} {round(time.time()-t0,1)}s')
    if not ok:
        print((p.stdout or '')[-1500:])
        print((p.stderr or '')[-1500:])
    return ok


def main() -> int:
    shutil.rmtree(OUT, ignore_errors=True)
    files = {}

    def exists(name):
        files[name] = (OUT / name).exists()
        return files[name]

    ok = True
    ok &= step('generate-skip(use existing data)', ['prepare-r1', '--run-id', RUN_ID])
    ok &= exists('config.json') and exists('D1_agent_candidates.csv') and exists('D1_score_context.jsonl')

    ok &= step('investigate-r1-fake-5', ['investigate', '--run-id', RUN_ID, '--round', '1',
                                         '--agent', 'both', '--limit', '5', '--concurrency', '4', '--fake'])
    fake_dir = OUT / 'FAKE_D1_v1_score_results'
    ok &= fake_dir.exists() and len(list(fake_dir.glob('*.json'))) == 5
    st = json.loads((OUT / 'status.json').read_text(encoding='utf-8'))
    ok &= st.get('investigate_fake') == 'partial' and st.get('investigate') is None

    ok &= step('evaluate-agent-r1-blocked-on-partial', ['evaluate-agent', '--run-id', RUN_ID, '--round', '1'],
               expect=1)
    ok &= step('learn-r1-blocked-on-partial', ['learn-r1', '--run-id', RUN_ID], expect=1)

    # simulate real investigations for the same 5 ids (integration only, inside the temp run)
    cand = (OUT / 'D1_agent_candidates.csv').read_text(encoding='utf-8').splitlines()[1:6]
    for line in cand:
        tid = line.split(',')[0]
        for v in ('v0', 'v1'):
            d = OUT / f'D1_{v}_score_results'
            d.mkdir(parents=True, exist_ok=True)
            (d / f'{tid}.json').write_text(json.dumps(dict(
                transaction_id=tid, version=f'{v}-score', reference_label='NORMAL',
                raw_label='supports_pass', model_calls=1, tool_calls=1, agent_latency_ms=5.0,
                error=None, mode='real_llm', tokens=10, input_hash='itest', config_hash='itest')),
                encoding='utf-8')
    # real trainer on a small fixture: real LightGBM + real encoder + real calibration path
    import df_common as C
    import learn as LL
    tr = LL.Trainer()
    extra = tr.val.head(200).copy()
    extra.drop(columns=['subset'], errors='ignore', inplace=True)
    fx_rules = {tid: tr.rules_va[tid] for tid in extra.transaction_id}
    res = tr.train_predict(extra, fx_rules)
    mpath = OUT / 'models' / '_itest_trainer'
    mpath.mkdir(parents=True, exist_ok=True)
    res['model'].booster_.save_model(str(mpath / 'booster.txt'))
    import lightgbm as lgb
    reloaded = lgb.Booster(model_file=str(mpath / 'booster.txt'))
    probe = reloaded.predict(res['encoder'].transform(
        C.d_design(extra, fx_rules, tr.rule_ids, tr.inter_ids)[0]))
    trainer_ok = bool(len(probe) == len(extra)) and float(res['t_low']) > 0
    results.append(dict(stage='trainer-fixture-smoke', ok=trainer_ok, rc=0, secs=0.0, tail=[]))
    print(('PASS' if trainer_ok else 'FAIL') + ' trainer-fixture-smoke')
    ok &= trainer_ok

    ok &= step('learn-r1-quick-still-blocked', ['learn-r1', '--run-id', RUN_ID, '--quick'], expect=1)

    ok &= step('prepare-r2', ['prepare-r2', '--run-id', RUN_ID])
    ok &= exists('D2_agent_candidates.csv') and exists('D2_score_context.jsonl')

    ok &= step('learn-r2-blocked-without-r2-investigation', ['learn-r2', '--run-id', RUN_ID], expect=1)

    ok &= step('prepare-d3-blocked-before-learn-r2', ['prepare-d3', '--run-id', RUN_ID], expect=1)

    ok &= step('final-test-blocked', ['final-test', '--run-id', RUN_ID], expect=1)
    ok &= step('m3-report-blocked', ['m3-report', '--run-id', RUN_ID], expect=1)
    ok &= step('prepare-sys-blocked', ['prepare-sys', '--run-id', RUN_ID, '--system', 'D0_v1'], expect=1)

    summary = dict(run_id=RUN_ID, passed=sum(1 for r in results if r['ok']), total=len(results),
                   stages=results, files=files)
    (OUT / 'integration_report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                 encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('passed', 'total')}, ensure_ascii=False))
    return 0 if summary['passed'] == summary['total'] else 1


if __name__ == '__main__':
    sys.exit(main())
