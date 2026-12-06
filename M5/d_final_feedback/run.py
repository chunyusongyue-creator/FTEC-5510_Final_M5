"""Single entry point: prepare / investigate / evaluate / learn / report.

    python M5/d_final_feedback/run.py prepare
    python M5/d_final_feedback/run.py investigate --agent both --concurrency 20 --limit 5
    python M5/d_final_feedback/run.py evaluate
    python M5/d_final_feedback/run.py learn
    python M5/d_final_feedback/run.py report

Stage dependencies are enforced: investigate needs a prepared candidate set; learn needs a
finished (or explicitly allowed) investigation; report only reads saved outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402

STAGES = ('prepare', 'investigate', 'evaluate', 'learn', 'report',
          'generate', 'prepare-r1', 'evaluate-agent', 'learn-r1',
          'prepare-r2', 'learn-r2', 'final-test', 'm3-report',
          'dev-investigate', 'dev-evaluate',
          'prepare-d3', 'prepare-sys', 'final-systems', 'agent-cross-dataset',
          'token-baseline', 'token-benchmark', 'token-report')


def _stage(name: str):
    """Load a stage module by file path (a same-named module exists in grayzone_learning)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'dff_{name}', HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f'dff_{name}'] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('--run-id', default='d_final_1001')
    ap.add_argument('--agent', choices=['v0', 'v1', 'v2', 'both'], default='both')
    ap.add_argument('--concurrency', type=int, default=20)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--smoke', type=int, default=None)
    ap.add_argument('--resume', action='store_true', default=True)
    ap.add_argument('--max-api-calls', type=int, default=3600)
    ap.add_argument('--max-tokens', type=int, default=16000000)
    ap.add_argument('--fake', action='store_true')
    ap.add_argument('--round', type=int, choices=[1, 2], default=None)
    ap.add_argument('--dataset', default=None, help='official dataset name, e.g. new_d1')
    ap.add_argument('--system', default=None, help='pre-registered system tag for prepare-sys/investigate')
    ap.add_argument('--quick', action='store_true', help='integration mode: one group/ratio only')
    ap.add_argument('--accept-technical-failures', action='store_true',
                    help='confirm that recorded terminal technical failures are accepted as '
                         'human-fallback records before feedback training')
    ap.add_argument('--v1-profile', choices=['legacy', 'opt'], default='legacy',
                    help='V1 prompt/statistics profile for investigate/evaluate')
    ap.add_argument('--token-opt', choices=['opt0', 'opt1', 'opt2'], default='opt0',
                    help='request construction version for investigate/evaluate')
    ap.add_argument('--sample-ids', default='', help='frozen development sample json')
    ap.add_argument('--dev-concurrency', type=int, default=3,
                    help='concurrency for the fixed development sample (default 3)')
    ap.add_argument('--dry-run', action='store_true', help='plan only, zero API calls')
    ap.add_argument('--evaluate', action='store_true', help='paired V1/V2 evaluation only')
    ap.add_argument('--mode', choices=['offline', 'real'], default='offline',
                    help='token-benchmark mode (real is operator-only)')
    a, extra = ap.parse_known_args(argv)
    official_stages = {'generate', 'prepare-r1', 'prepare-r2', 'prepare-d3', 'learn-r1',
                       'learn-r2', 'final-test', 'm3-report', 'prepare-sys',
                       'final-systems', 'agent-cross-dataset'}
    if a.stage in official_stages:
        C.RESULTS = C.OFFICIAL_RESULTS          # one root for the whole official pipeline
    elif a.stage in ('investigate', 'evaluate-agent', 'evaluate') and (a.round or a.system):
        C.RESULTS = C.OFFICIAL_RESULTS          # official rounds/systems share that root
    elif a.stage in ('learn', 'report'):
        C.RESULTS = C.OFFICIAL_RESULTS
    out = C.run_dir(a.run_id)

    if a.stage in ('generate',):
        return _stage('official').generate(a.run_id)
    if a.stage in ('prepare','investigate','evaluate','learn','report') and not (out / 'config.json').exists():
        raise SystemExit('run prepare first')

    if a.stage == 'prepare':
        return _stage('prepare').main(['--run-id', a.run_id])
    if a.stage == 'instantiate':
        pass
    if a.stage == 'investigate':
        args = ['--run-id', a.run_id, '--agent', a.agent,
                '--concurrency', str(a.dev_concurrency),
                '--max-api-calls', str(a.max_api_calls), '--max-tokens', str(a.max_tokens)]
        if a.limit:
            args += ['--limit', str(a.limit)]
        if a.smoke:
            args += ['--smoke', str(a.smoke)]
        if a.fake:
            args += ['--fake']
        if a.round:
            args += ['--round', str(a.round)]
        if a.dataset:
            args += ['--dataset', a.dataset]
        if a.system:
            args += ['--system', a.system]
        if a.token_opt != 'opt0':
            args += ['--token-opt', a.token_opt]
        if a.v1_profile != 'legacy':
            args += ['--v1-profile', a.v1_profile]
        return _stage('investigate').main(args)
    if a.stage == 'evaluate':
        return _stage('evaluate').main(['--run-id', a.run_id])
    if a.stage == 'learn':
        return _stage('learn').main(['--run-id', a.run_id])
    if a.stage == 'report':
        return _stage('report').main(['--run-id', a.run_id])
    off = _stage('official')
    dt = a.dataset or {1: 'new_d1', 2: 'new_d2', 3: 'new_d3'}.get(a.round or 1)
    if a.stage == 'prepare-r1':
        return off.prepare_round(a.run_id, 1, dt)
    if a.stage == 'prepare-r2':
        return off.prepare_round(a.run_id, 2, 'new_d2')
    if a.stage == 'prepare-d3':
        st = json.loads((out / 'status.json').read_text(encoding='utf-8'))
        if 'learn_r2' not in st:
            raise SystemExit('prepare-d3 requires both feedback rounds frozen (learn-r2 done)')
        return off.prepare_round(a.run_id, 3, 'new_d3')
    if a.stage == 'learn-r1':
        return off.learn_round(a.run_id, 1, 'D1', 'new_d2', None, a.quick,
                               a.accept_technical_failures)
    if a.stage == 'learn-r2':
        return off.learn_round(a.run_id, 2, 'D2', 'new_d3', ('D1', None), a.quick,
                               a.accept_technical_failures)
    if a.stage == 'final-test':
        return off.final_test(a.run_id)
    if a.stage == 'm3-report':
        return off.m3_report(a.run_id)
    if a.stage in ('dev-investigate', 'dev-evaluate'):
        dev = _stage('dev_sample')
        args = ['--run-id', a.run_id, '--agent', a.agent,
                '--concurrency', str(a.dev_concurrency),
                '--max-api-calls', str(a.max_api_calls), '--max-tokens', str(a.max_tokens)]
        if a.sample_ids:
            args += ['--sample-ids', a.sample_ids]
        if a.stage == 'dev-evaluate':
            args += ['--evaluate']
        elif a.dry_run:
            args += ['--dry-run']
        return dev.main(args)
    if a.stage.startswith('token-'):
        tb = _stage('token_bench')
        stage = {'token-baseline': 'baseline', 'token-benchmark': 'benchmark',
                 'token-report': 'report'}[a.stage]
        args = [stage, '--run-id', a.run_id]
        if stage == 'benchmark':
            args += ['--mode', a.mode, '--limit', str(a.limit or 5)]
        return tb.main(args)
    sysmod = _stage('official_systems')
    if a.stage == 'prepare-sys':
        if not a.system:
            raise SystemExit('--system is required for prepare-sys')
        return sysmod.prepare_system(a.run_id, a.system)
    if a.stage == 'final-systems':
        return sysmod.final_system_eval(a.run_id)
    if a.stage == 'agent-cross-dataset':
        return sysmod.agent_cross_dataset(a.run_id)
    if a.stage == 'evaluate-agent':
        args = ['--run-id', a.run_id]
        if a.round:
            args += ['--round', str(a.round)]
        if a.token_opt != 'opt0':
            args += ['--token-opt', a.token_opt]
        if a.v1_profile != 'legacy':
            args += ['--v1-profile', a.v1_profile]
        return _stage('evaluate').main(args)
    raise SystemExit(f'unknown stage {a.stage}')


if __name__ == '__main__':
    sys.exit(main())
