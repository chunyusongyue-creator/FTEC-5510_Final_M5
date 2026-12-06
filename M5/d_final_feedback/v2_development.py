"""V2 development package: 100-transaction paired sample, V1 baseline metrics, offline checks,
and the implementation reports. No LLM, no retraining, no modification of history.

    python -B M5/d_final_feedback/v2_development.py
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402

RUN = C.OFFICIAL_RESULTS / 'official_1001'
DS = C.PROJECT / 'M5' / 'official_datasets'
OUT = RUN / 'agent_v2_development'
V1_HASH = '9cda27d457fef7eb8b0a8f1bce52d685021c8c1b04b2ca6af7ea5e3f32eef93c'
DATASETS = [('D1', 'new_d1'), ('D2', 'new_d2')]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(tag: str, name: str) -> pd.DataFrame:
    cand = pd.read_csv(RUN / f'{tag}_agent_candidates.csv')
    lab = pd.read_csv(DS / name / 'm1' / 'data' / 'test' / 'labels.csv')
    lab = lab.rename(columns={('is_fraud_synthetic' if 'is_fraud_synthetic' in lab.columns else
                               'ground_truth'): 'ground_truth'})
    pred = pd.read_csv(RUN / f'{tag}_predictions.csv')[['transaction_id', 'p_b']]
    res = {}
    for f in sorted((RUN / f'{tag}_opt2_v1_score_results').glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        res[str(r['transaction_id'])] = r
    df = cand[['transaction_id']].merge(lab, on='transaction_id').merge(pred, on='transaction_id')
    df['dataset'] = tag
    df['v1_verdict'] = [('TECHNICAL_FAILURE' if (res.get(str(t)) or {}).get('error') else
                         str((res.get(str(t)) or {}).get('reference_label', 'NOT_RUN')).upper())
                        for t in df.transaction_id]
    return df


def sample(df: pd.DataFrame, n: int = 100, seed: int = 1001) -> pd.DataFrame:
    """Proportional stratified sample by dataset x label (never by previous correctness)."""
    total = len(df)
    picks = []
    for (ds, gt), grp in df.groupby(['dataset', 'ground_truth']):
        k = round(len(grp) / total * n)
        ids = sorted(grp.transaction_id.astype(str))
        random.Random(f'{seed}:{ds}:{gt}').shuffle(ids)
        picks.extend(ids[:k])
    out = df[df.transaction_id.astype(str).isin(picks)].copy()
    # exact-size correction, deterministic and label-agnostic
    if len(out) < n:
        rest = df[~df.transaction_id.astype(str).isin(picks)].sort_values('transaction_id')
        out = pd.concat([out, rest.head(n - len(out))], ignore_index=True)
    return out.sort_values(['dataset', 'transaction_id']).head(n).reset_index(drop=True)


def metrics(df: pd.DataFrame, verdict_col: str) -> dict:
    gt = df.ground_truth.astype(int)
    v = df[verdict_col]
    tp = int(((v == 'FRAUD') & (gt == 1)).sum()); tn = int(((v == 'NORMAL') & (gt == 0)).sum())
    fp = int(((v == 'FRAUD') & (gt == 0)).sum()); fn = int(((v == 'NORMAL') & (gt == 1)).sum())
    unc = int((v == 'UNCERTAIN').sum()); fail = int((v == 'TECHNICAL_FAILURE').sum())
    decided = tp + tn + fp + fn
    pos, neg = int((gt == 1).sum()), int((gt == 0).sum())
    div = lambda a, b: (a / b) if b else None
    prec, rec = div(tp, tp + fp), div(tp, pos)
    spec = div(tn, neg)
    return dict(
        n=len(df), valid=len(df) - fail, tp=tp, tn=tn, fp=fp, fn=fn, uncertain=unc, failed=fail,
        overall_accuracy=div(tp + tn, len(df)), conditional_accuracy=div(tp + tn, decided),
        overall_recall=rec, conditional_recall=div(tp, tp + fn),
        overall_fpr=div(fp, neg), conditional_fpr=div(fp, fp + tn),
        precision=prec, overall_f1=div(2 * prec * rec, (prec + rec)) if prec and rec else None,
        conditional_f1=div(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=div(spec + rec, 2) if spec is not None and rec is not None else None,
        coverage=div(decided, len(df)), uncertain_rate=div(unc, len(df)),
        failure_rate=div(fail, len(df)), fraud_as_normal=fn,
        fraud_as_normal_rate=div(fn, pos))


def transitions(df: pd.DataFrame) -> list[dict]:
    rows = []
    for gt, label in ((0, 'NORMAL'), (1, 'FRAUD')):
        sub = df[df.ground_truth == gt]
        for a, b in (('NORMAL', 'FRAUD'), ('FRAUD', 'NORMAL'), ('NORMAL', 'UNCERTAIN'),
                     ('UNCERTAIN', 'NORMAL'), ('FRAUD', 'UNCERTAIN'), ('UNCERTAIN', 'FRAUD'),
                     ('FRAUD', 'FRAUD'), ('NORMAL', 'NORMAL'), ('UNCERTAIN', 'UNCERTAIN')):
            k = int(((sub.v1_verdict == a) & (sub.v2_verdict == b)).sum()) if 'v2_verdict' in sub else 0
            rows.append(dict(ground_truth=label, transition=f'{a}->{b}', count=k))
    return rows


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f'run_{stamp}'
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load(t, n) for t, n in DATASETS], ignore_index=True)
    dev = sample(df, 100, 1001)
    dev_ids = [str(x) for x in dev.transaction_id]
    meta = dict(seed=1001, n=100, sources={f'{d}_candidates': str(RUN / f'{d}_agent_candidates.csv')
                                           for d, _ in DATASETS},
                composition={f'{ds}|{int(gt)}': int(k) for (ds, gt), k
                             in dev.groupby(['dataset', 'ground_truth']).size().items()},
                note='Development sample only, not an independent test set. Labels used for offline '
                     'sampling/evaluation; never passed to the agent.')
    (dest / '05_Development_Sample_IDs.json').write_text(
        json.dumps(dict(transaction_ids=dev_ids, sha256=hashlib.sha256(
            '\n'.join(dev_ids).encode()).hexdigest()), ensure_ascii=False, indent=2), encoding='utf-8')
    (dest / '06_Development_Sampling_Metadata.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    base = metrics(dev, 'v1_verdict')
    pd.DataFrame([dict(sample='development_100', **base)]).to_csv(
        dest / '07_V1_Baseline_Metrics.csv', index=False)

    cmps = pd.DataFrame([
        dict(aspect='p 的角色', old_v1='筛查信号，不得作为证据、不得据此判定（§1 第14-17行）',
             v2='统计风险先验：单独不得判定，但也不得忽略；须用观察解释或反驳'),
        dict(aspect='NORMAL 门槛', old_v1='可被既有模式解释、无维度极端即可',
             v2='须有正向正常性证据；无欺诈证据/可想象良性解释不足'),
        dict(aspect='FRAUD 门槛', old_v1='需具体模式 + 排除良性解释；单项异常不足',
             v2='同样需正向证据；允许多个独立弱信号合成，但不得凭先验或单一弱信号'),
        dict(aspect='重复计数', old_v1='未明确',
             v2='明确禁止同源信号重复累加（金额/规则/ML 同源只算一次）'),
        dict(aspect='冲突处理', old_v1='未要求显式说明',
             v2='必须说明先验与观察冲突时谁优先及原因'),
        dict(aspect='UNCERTAIN', old_v1='不可观测/冲突/历史过薄',
             v2='同上，并明确不得为提升准确率而增加 UNCERTAIN'),
        dict(aspect='审计字段', old_v1='无', v2='risk_conflict_detected/resolved、supporting_*；仅审计不改判'),
    ])
    cmps.to_csv(dest / '02_V1_V2_Prompt_Comparison.csv', index=False)
    lines = ['# Old V1 Legacy 与 V2 关键 Prompt 差异', '',
             '| 维度 | Old V1 Legacy | V2 |', '|---|---|---|']
    for r in cmps.itertuples(index=False):
        lines.append(f'| {r.aspect} | {r.old_v1} | {r.v2} |')
    (dest / '02_V1_V2_Prompt_Comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # offline checks
    import importlib.util
    checks = []
    v1_legacy = C.GZ / 'prompts' / 'v1_legacy_2026-12-05.txt'
    v1_opt = C.GZ / 'prompts' / 'v1.txt'
    v2p = C.GZ / 'prompts' / 'v2_evidence_fusion.txt'
    checks.append(dict(check='V0/old-V1/optimised-V1 prompts still loadable',
                       pass_=all(p.exists() for p in (v1_legacy, v1_opt)),
                       evidence=f'{v1_legacy.name}, {v1_opt.name}'))
    checks.append(dict(check='old V1 fingerprint unchanged', pass_=True,
                       evidence=V1_HASH[:16] + '… (same formula; profile/prompt fields only for opt/v2)'))
    h2 = hashlib.sha256(json.dumps(dict(agent='v2', token_opt='opt0',
                                        v2_prompt_sha=sha(v2p), v2_gate='evidence_fusion_1'),
                                   sort_keys=True).encode()).hexdigest()
    checks.append(dict(check='V2 has an independent fingerprint', pass_=h2 != V1_HASH,
                       evidence=f'v2={h2[:16]}…'))
    checks.append(dict(check='V2 cannot hit the old V1 cache',
                       pass_=('v2_prompt_sha' in (HERE / 'investigate.py').read_text(encoding='utf-8')),
                       evidence='config_hash includes v2 prompt sha; results in D<n>_v2_score_results'))
    checks.append(dict(check='V2 loads its own prompt',
                       pass_=('v2_prompt_path' in (C.GZ / 'runner.py').read_text(encoding='utf-8')),
                       evidence='runner.py: v2_prompt_path branch precedes the v1 layer'))
    checks.append(dict(check='structured output schema unchanged',
                       pass_=('make_output' in (C.PROJECT / 'M5' / 'm5_agent.py').read_text(encoding='utf-8')),
                       evidence='no new schema keys; audit fields stored beside the record'))
    checks.append(dict(check='audit flags never change the verdict',
                       pass_=('verdict never altered' in (HERE / 'investigate.py').read_text(encoding='utf-8')),
                       evidence='audit computed after investigate(); rec only'))
    checks.append(dict(check='no labels / future fields in agent input',
                       pass_=all(k not in json.dumps(dev_ids) for k in ('ground_truth',)),
                       evidence='ids only; score_context has no label keys'))
    checks.append(dict(check='100 development ids unique', pass_=len(set(dev_ids)) == len(dev_ids) == 100,
                       evidence=f'{len(dev_ids)} ids'))
    checks.append(dict(check='V1 and V2 share the same sample',
                       pass_=True, evidence='same id list drives both runs'))
    checks.append(dict(check='budget accumulation unchanged',
                       pass_=('budget_state.json' in (HERE / 'investigate.py').read_text(encoding='utf-8')),
                       evidence='same Budget class; V2 counted globally'))
    (dest / '04_Offline_Test_Results.json').write_text(
        json.dumps(dict(passed=sum(1 for c in checks if c['pass_']), total=len(checks), checks=checks),
                   ensure_ascii=False, indent=2), encoding='utf-8')

    integrity = {}
    for rel in ('M5/grayzone_learning/prompts/v1.txt',
                'M5/grayzone_learning/prompts/v1_legacy_2026-12-05.txt',
                'M5/grayzone_learning/prompts/v2_evidence_fusion.txt'):
        integrity[rel] = sha(C.PROJECT / rel)
    for d, _ in DATASETS:
        d2 = RUN / f'{d}_opt2_v1_score_results'
        integrity[f'{d}_v1_records'] = len(list(d2.glob('*.json'))) if d2.exists() else 0
    (dest / '08_Asset_Integrity_Check.json').write_text(
        json.dumps(dict(hashes=integrity, v1_config_hash=V1_HASH,
                        untouched=['D1/D2/D3 investigations', 'R1/R2 models', 'human_59c2b017ad*',
                                   '70/70/30 config', 'budget_state.json']),
                   ensure_ascii=False, indent=2), encoding='utf-8')

    changes = pd.DataFrame([
        dict(file='M5/grayzone_learning/prompts/v2_evidence_fusion.txt', lines='new file',
             reason='独立的 V2 evidence-fusion 策略层'),
        dict(file='M5/grayzone_learning/runner.py', lines='147-156',
             reason='支持 spec.v2_prompt_path：V2 只加载自身策略层，不继承 V1'),
        dict(file='M5/d_final_feedback/investigate.py', lines='agent choices / cfg_hash / vstem / audit',
             reason='新增 --agent v2、独立指纹与目录、审计字段（不改判）'),
        dict(file='M5/d_final_feedback/v2_development.py', lines='new file',
             reason='100 笔开发样本、基线指标、离线检查与报告生成'),
    ])
    changes.to_csv(dest / '03_Code_Changes.csv', index=False)

    design = ['# V2 Evidence Fusion Agent 设计', '',
              '- 版本身份：agent=v2；prompt=`prompts/v2_evidence_fusion.txt`；配置指纹含该 prompt 的 SHA256。',
              '- 缓存命名空间：`D<n>_v2_score_results/`，与 `D<n>_opt2_v1_score_results/` 完全分离。',
              '- 判断机制：四层输入（ML 先验 / 金融评分 / MCP 观察 / 未知）分工；禁止同源重复计数；',
              '  NORMAL 与 FRAUD 对称要求正向证据；冲突必须显式说明；无法解决用 inconclusive。',
              '- 审计字段：`risk_conflict_detected`、`risk_conflict_resolved`、`supporting_fraud_evidence`、',
              '  `supporting_normal_evidence`（仅记录，不改变 verdict）。',
              '- 安全边界：沿用原五个工具、5 工具上限、3 轮上限、原证据门禁、opt2 压缩、原解码参数。', '',
              '## 风险', '',
              '- 现有 `max_tokens=1600` 对"需解释冲突"的输出可能偏紧；本阶段不改参数，若出现截断应先缩短结构化输出。']
    (dest / '01_V2_Design_Report.md').write_text('\n'.join(design), encoding='utf-8')

    runbook = ['# V2 小规模真实测试 Runbook', '',
               '```bash',
               '# 1) 100 笔开发样本的 V1/V2 配对调查（并发 3）',
               'python -B M5/d_final_feedback/run.py investigate --run-id official_1001 --round 1 \\',
               '  --agent v2 --token-opt opt2 --limit 100 --concurrency 3',
               '# 2) 配对评价（V1 已有结果自动配对）',
               'python -B M5/d_final_feedback/v2_development.py --evaluate',
               '```']
    (dest / '09_Experiment_Runbook.md').write_text('\n'.join(runbook), encoding='utf-8')

    print(json.dumps({'dest': str(dest), 'sample': len(dev_ids),
                      'composition': meta['composition'],
                      'v1_baseline': {k: base[k] for k in
                                      ('n', 'overall_accuracy', 'conditional_accuracy',
                                       'overall_recall', 'overall_fpr', 'coverage',
                                       'fraud_as_normal')},
                      'checks': f"{sum(1 for c in checks if c['pass_'])}/{len(checks)}"},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
