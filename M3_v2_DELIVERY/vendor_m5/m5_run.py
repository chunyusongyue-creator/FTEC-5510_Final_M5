"""M5 命令行：演示、正式接入、受控实验矩阵。Python 3.10+，标准库即可。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import hashlib
import sys

from m5_adapters import read_csv, read_jsonl, assemble_m1_m3
from m5_agent import AgentConfig, InvestigationAgent
from m5_demo import demo_records, ScriptedPlanner
from m5_experiments import run_mode, write_run
from m5_llm import OpenAICompatiblePlanner
from m5_tools import DEFAULT_TOOLS, VERIFICATION_TOOLS, ToolRegistry, parse_context


def _arguments() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='FTEC5510 M5 selective agent/integration experiments')
    ap.add_argument('--demo', action='store_true', help='使用纯模拟 fixture，不是正式结果')
    ap.add_argument('--input', help='标准化输入 CSV/JSONL；非 demo 必填（或使用 --m1-root）')
    ap.add_argument('--m1-root', help='Member 1 冻结交付根路径')
    ap.add_argument('--m3-predictions', help='Member 3 已校准预测 CSV (p_b, p_bplus)')
    ap.add_argument('--snapshots', help='可选：已核实调查上下文 JSONL (transaction_id, tools)')
    ap.add_argument('--evidence-backend', choices=('snapshot','mcp'), default='snapshot',
                    help='snapshot=旧 E1 工具；mcp=冻结 SQLite 只读历史查询')
    ap.add_argument('--verification-policy', choices=('off','observe','simulated_m4_approved'),
                    default='off',
                    help='off=C1 E1-only；observe=C2 新核验证据仍为 E1；'
                         'simulated_m4_approved=显式实验室模式，单独标注，不是生产策略')
    ap.add_argument('--mcp-db', help='MCP SQLite 文件；默认 sibling MCP/data/bank_history.sqlite3')
    ap.add_argument('--calibration-provenance', help='M3 校准 manifest/版本标识')
    ap.add_argument('--split', default='test', choices=('validation', 'test'))
    ap.add_argument('--agent', choices=('real', 'disabled', 'scripted'), default='disabled')
    ap.add_argument('--modes', default='B,C', help='逗号分隔 A,B,B+,C；无对应官方输入则跳过 A/B+')
    ap.add_argument('--out', default='m5_runs/demo', help='输出目录')
    ap.add_argument('--experiment-note', default='standard', help='记录实验用途；API_SMOKE 不可当正式统计')
    ap.add_argument('--t-low-b', type=float, default=.129458)
    ap.add_argument('--t-low-bplus', type=float, default=.126206)
    ap.add_argument('--t-high', type=float, default=1.0)
    ap.add_argument('--max-steps', type=int, default=3)
    ap.add_argument('--max-tool-calls', type=int, default=5)
    ap.add_argument('--budget-ms', type=float, default=8000)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--matrix', action='store_true', help='阈值 / 深度 / 工具消融 / timeout stress 对照')
    ap.add_argument('--assumed-llm-call-cost-usd', type=float)
    ap.add_argument('--assumed-tool-call-cost-usd', type=float)
    return ap.parse_args()


def _load(args: argparse.Namespace) -> list[dict]:
    if args.demo:
        return demo_records()
    if args.m1_root:
        if not (args.m3_predictions and args.calibration_provenance):
            raise ValueError('--m1-root 还要求 --m3-predictions 和 --calibration-provenance')
        return assemble_m1_m3(args.m1_root, args.m3_predictions, split=args.split,
                              calibrated_provenance=args.calibration_provenance,
                              snapshots=args.snapshots)
    if args.input:
        return read_jsonl(args.input) if Path(args.input).suffix.lower() == '.jsonl' else read_csv(args.input)
    raise ValueError('需要 --demo、--input 或 --m1-root')


def _make_agent(args: argparse.Namespace, *, config: AgentConfig | None = None,
                tool_subset: set[str] | None = None, inject_failure: bool = False):
    if args.agent == 'real':
        planner = OpenAICompatiblePlanner.from_env()
        if planner is None:
            raise ValueError('real Agent 需要 M5_LLM_API_KEY / M5_LLM_BASE_URL / M5_LLM_MODEL')
    elif args.agent == 'scripted':
        if not args.demo:
            raise ValueError('scripted 只允许 --demo，禁止伪装成正式模型实验')
        planner = ScriptedPlanner()
    else:
        planner = None
    policy = getattr(args, 'verification_policy', 'off')
    if policy != 'off' and args.evidence_backend != 'mcp':
        raise ValueError('--verification-policy 只允许与 --evidence-backend mcp 一起使用')
    handlers = {}
    allowed_tools = DEFAULT_TOOLS
    if args.evidence_backend == 'mcp':
        if args.demo:
            raise ValueError('MCP cannot run on demo fixtures: requires frozen scored transaction IDs')
        from m5_mcp_client import make_handlers
        db = args.mcp_db or (Path(__file__).resolve().parent.parent / 'MCP/data/bank_history.sqlite3')
        handlers = make_handlers(db, args.split,
                                 include_verification=(policy != 'off'),
                                 verification_policy=policy)
        allowed_tools = DEFAULT_TOOLS + ((VERIFICATION_TOOLS) if policy != 'off' else ())
    if tool_subset is not None:
        def disabled(tool):
            def read(context):
                if tool not in tool_subset:
                    return {}
                return (context.get('tools') or {}).get(tool, {})
            return read
        # Ablation suppresses selected original E1 tools; verification tools stay
        # available only when the C2 policy explicitly enabled them.
        old_handlers = handlers.copy()
        handlers = {t: (old_handlers[t] if t in old_handlers and t in tool_subset else
                        disabled(t) if t not in tool_subset else
                        lambda context, tool=t: (context.get('tools') or {}).get(tool, {}))
                    for t in DEFAULT_TOOLS}
        for t in allowed_tools:
            if t in old_handlers:
                handlers[t] = old_handlers[t]
    if inject_failure:
        handlers['beneficiary_history'] = lambda context: {'error': 'injected tool failure'}
    return InvestigationAgent(planner, ToolRegistry(
        handlers, allowed_tools=allowed_tools, policy=policy), config or AgentConfig(
        max_steps=args.max_steps, max_tool_calls=args.max_tool_calls,
        latency_budget_ms=args.budget_ms))


def _input_hashes(args: argparse.Namespace) -> dict[str, str]:
    """冻结输入来源哈希；只记录路径+SHA256，不记录任何 API 密钥。"""
    paths = []
    for v in (args.input, args.m3_predictions, args.snapshots, args.mcp_db):
        if v:
            paths.append(Path(v))
    if args.m1_root:
        root = Path(args.m1_root)
        for name in ('base_features.csv', 'context_features.csv', 'labels.csv'):
            paths.append(root / 'data' / args.split / name)
        paths.append(root / 'results' / args.split / 'A_v1.2_initial_decisions.csv')
    out = {}
    for path in paths:
        if path.is_file():
            h = hashlib.sha256()
            with path.open('rb') as f:
                for buf in iter(lambda: f.read(1024*1024), b''):
                    h.update(buf)
            out[str(path)] = h.hexdigest()
    return out


def _run(args: argparse.Namespace, records: list[dict], out: Path,
         *, agent: InvestigationAgent | None = None, modes: list[str] | None = None,
         t_low_b: float | None = None,
         note: str = 'standard') -> dict:
    if agent is None:
        agent = _make_agent(args)
    modes = modes or [x.strip().upper() for x in args.modes.split(',') if x.strip()]
    if not modes:
        raise ValueError('modes 不能为空')
    summaries = {}
    for mode in modes:
        if mode == 'A' and any(not r.get('rule_based_decision') for r in records):
            print('SKIP A: 缺少 Member1 的 rule_based_decision（不伪造）')
            continue
        if mode == 'B+' and any('p_bplus' not in r for r in records):
            print('SKIP B+: 缺少 Member3 的 p_bplus（不伪造）')
            continue
        traces, report = run_mode(records, mode, agent,
                                  t_low_b=t_low_b if t_low_b is not None else args.t_low_b,
                                  t_low_bplus=args.t_low_bplus,
                                  t_high=args.t_high, warmup=args.warmup,
                                  cost_llm=args.assumed_llm_call_cost_usd,
                                  cost_tool=args.assumed_tool_call_cost_usd)
        report['data_kind'] = ('SYNTHETIC_DEMO_ONLY' if args.demo else
                               'SELECTED_AGENT_SMOKE_NONREPRESENTATIVE' if note.startswith('API_SMOKE')
                               else 'EXTERNAL_SUPPLIED')
        report['agent_kind'] = ('SCRIPTED_MOCK_NOT_REAL_AGENT' if args.agent == 'scripted'
                               else 'REAL_LLM' if args.agent == 'real' else 'NO_LLM_FAIL_SAFE')
        report['experiment_note'] = note
        write_run(out / mode.replace('+', 'plus'), traces, report, metadata={
            'data_kind': report['data_kind'], 'agent_kind': report['agent_kind'],
            'input': str(args.input or args.m1_root or 'DEMO'),
            'calibration_provenance': args.calibration_provenance,
            'm3_predictions': args.m3_predictions, 'split': args.split,
            'max_steps': agent.config.max_steps, 'max_tool_calls': agent.config.max_tool_calls,
            'agent_latency_budget_ms': agent.config.latency_budget_ms,
            'experiment_note': note, 'concurrency': 1,
            'evidence_backend': args.evidence_backend,
            'verification_policy': getattr(args, 'verification_policy', 'off'),
            'verification_experiment': (
                'C1_E1_ONLY' if getattr(args, 'verification_policy', 'off') == 'off'
                else 'C2_E1_PLUS_VERIFICATION_OBSERVE'
                if getattr(args, 'verification_policy', 'off') == 'observe'
                else 'C2_SIMULATED_M4_APPROVAL_SEPARATE_NOT_PRODUCTION'),
            'mcp_db': str(Path(args.mcp_db).resolve()) if args.mcp_db else (
                str((Path(__file__).resolve().parent.parent / 'MCP/data/bank_history.sqlite3').resolve())
                if args.evidence_backend == 'mcp' else None),
            'input_sha256': _input_hashes(args),
        })
        summaries[mode] = report
        print(f'{mode}: n={report["n"]} recall={report["recall"]} FPR={report["fpr"]} '
              f'review={report["review_rate"]} agent_rate={report["agent_invocation_rate"]} '
              f'escalation={report["gray_zone_escalation_rate"]} '
              f'p95_ms={report["latency"]["e2e_latency_ms"]["p95_ms"]}')
    # M4 §6.2 人工预算：C 的 REVIEW_HUMAN 比例 <= M1 Rule Baseline + 1.0pp。
    # 没有正式 Model A 时不假定达标，预算结果为 UNVERIFIED。
    budget = {'status': 'UNVERIFIED_M1_BASELINE_MISSING', 'allowed_delta_pp': 1.0}
    if 'A' in summaries and 'C' in summaries:
        baseline = summaries['A']['review_rate']
        actual = summaries['C']['review_rate']
        delta = round((actual - baseline) * 100, 4) if baseline is not None and actual is not None else None
        budget = {'status': ('PASS' if delta is not None and delta <= 1.0 else 'FAIL'),
                  'allowed_delta_pp': 1.0, 'observed_delta_pp': delta,
                  'm1_rule_review_rate': baseline, 'c_review_rate': actual}
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'M5_HUMAN_BUDGET.json').open('w', encoding='utf-8') as f:
        json.dump(budget, f, indent=2, ensure_ascii=False)
    with (out / 'M5_EXPERIMENT_SUMMARY.json').open('w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    return summaries


def _matrix(args: argparse.Namespace, records: list[dict], out: Path) -> None:
    """实验备选项只生成原始结果；测试集不允许据此选择阈值。"""
    if args.split == 'test' and not args.demo:
        raise ValueError('矩阵调参与敏感性测试请用 validation；冻结后才能独立评估 test')
    matrix = []
    # C 使用 p_b，敏感性阈值需对应 B 的校准概率。
    for low in (.08, .12945793688164728, .16):
        sub = out / 'threshold' / f'tlow_{low}'
        d = _run(args, records, sub, modes=['C'], t_low_b=low, note='threshold_sensitivity')
        matrix.append({'experiment': 'threshold', 't_low': low,
                       'result': d.get('C', {})})
    # 调查深度与 Early Exit
    for depth in (1, 2, 3):
        cfg = AgentConfig(max_steps=depth, max_tool_calls=args.max_tool_calls,
                          latency_budget_ms=args.budget_ms)
        d = _run(args, records, out / 'depth' / str(depth),
                 agent=_make_agent(args, config=cfg), modes=['C'], note='depth_early_exit')
        matrix.append({'experiment': 'depth', 'depth': depth, 'result': d.get('C', {})})
    # 工具消融（上下文增益 / 推理增益应在相同概率与数据版本下比较）
    from m5_tools import DEFAULT_TOOLS
    for excluded in DEFAULT_TOOLS:
        kept = set(DEFAULT_TOOLS) - {excluded}
        d = _run(args, records, out / 'ablation' / excluded,
                 agent=_make_agent(args, tool_subset=kept), modes=['C'], note='tool_ablation')
        matrix.append({'experiment': 'ablation', 'removed_tool': excluded, 'result': d.get('C', {})})
    # Fault-injection stress：通过参数化故障，不改动组员路由/融合与原始数据。
    d = _run(args, records, out / 'stress' / 'tool_failure',
             agent=_make_agent(args, inject_failure=True), modes=['C'], note='injected_tool_failure')
    matrix.append({'experiment': 'stress', 'failure': 'tool_failure', 'result': d.get('C', {})})
    d = _run(args, records, out / 'stress' / 'model_unavailable',
             agent=InvestigationAgent(None), modes=['C'], note='injected_model_unavailable')
    matrix.append({'experiment': 'stress', 'failure': 'model_unavailable', 'result': d.get('C', {})})
    class TimeoutPlanner:
        def decide(self, state, timeout_s):
            raise TimeoutError('injected model timeout')
    d = _run(args, records, out / 'stress' / 'model_timeout',
             agent=InvestigationAgent(TimeoutPlanner()), modes=['C'], note='injected_model_timeout')
    matrix.append({'experiment': 'stress', 'failure': 'model_timeout', 'result': d.get('C', {})})
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'M5_MATRIX.json').open('w', encoding='utf-8') as f:
        json.dump(matrix, f, indent=2, ensure_ascii=False)


def main() -> int:
    try:
        args = _arguments()
        records = _load(args)
        if not records:
            raise ValueError('no input records')
        if args.agent == 'scripted' and not args.demo:
            raise ValueError('scripted 只能在 demo 模式用')
        if args.assumed_llm_call_cost_usd is not None and args.assumed_llm_call_cost_usd < 0:
            raise ValueError('estimated LLM cost must be nonnegative')
        if args.assumed_tool_call_cost_usd is not None and args.assumed_tool_call_cost_usd < 0:
            raise ValueError('estimated Tool cost must be nonnegative')
        print(f'Input rows: {len(records)}; input_kind={"DEMO" if args.demo else "EXTERNAL"}')
        out = Path(args.out)
        if args.matrix:
            _matrix(args, records, out)
        else:
            _run(args, records, out, note=args.experiment_note)
        print(f'Artifacts written to: {out.resolve()}')
        return 0
    except Exception as exc:
        print(f'M5 RUN ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
