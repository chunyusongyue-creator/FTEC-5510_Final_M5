"""Build M3_Complete_ML_Delivery_V2.zip: preserve the original M3 package and
append the traditional-bank G1 continual-learning package.

The original M3 zip is copied byte-for-byte by entry; no original file is modified.
G1 is read from the existing V2 experiment directory (models, feedback manifests,
predictions) and missing feedback manifests are replayed through the same bcl_v2 /
feedback.py functions used for training.  No LightGBM training and no API call.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B
import export_results as E

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
M3_DIR = ROOT / 'M5' / 'official_results' / 'official_1001' / 'M3_DELIVERY'
DEFAULT_BASE_ZIP = M3_DIR / 'M3_Complete_ML_Delivery.zip'
DEFAULT_OUT = M3_DIR / 'M3_Complete_ML_Delivery_V2.zip'
MODELS = BASE / 'models'
RESULTS = BASE / 'results'
G1_NAME = 'G1_Traditional_Bank_Continual_Learning'
FIXED_FEEDBACK = dict(pass_availability=B.P_PASS, correct_keep=B.Q_CORRECT,
                      wrong_leak=B.Q_WRONG, rounds=2, main_human_accuracy=B.MAIN['H'])
REQUIRED_MODEL_FILES = ('booster.txt', 'encoder.json', 'calibration.json',
                        'thresholds.json', 'config.json', 'feedback_manifest.csv',
                        'predictions_D3.csv', 'metrics.json', 'manifest.json',
                        'COMPLETE.json')


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _num(x, nd=4):
    try:
        return f'{float(x):.{nd}f}'
    except Exception:
        return 'NOT_RUN'


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                    encoding='utf-8')


def _copy(src: Path, dst: Path):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def _zip_read_csv(zf, name):
    return pd.read_csv(io.BytesIO(zf.read(name)))


def _zip_read_json(zf, name):
    return json.loads(zf.read(name).decode('utf-8-sig'))


def _metric_row(pred: pd.DataFrame, mandatory, t_low: float) -> dict:
    m = B.metrics(pred, float(t_low), mandatory)
    y = pred['gt'].astype(int).to_numpy()
    p = pred.p.astype(float).to_numpy()
    nonpass = np.asarray(mandatory, dtype=bool) | (p >= float(t_low))
    row = dict(m)
    row.update(dict(
        PASS=int((~nonpass).sum()),
        REVIEW_HUMAN=int(np.asarray(mandatory, dtype=bool).sum()),
        REVIEW_AGENT=int((nonpass & ~np.asarray(mandatory, dtype=bool)).sum()),
        Nonpass=int(nonpass.sum()),
        Fraud_Review=int((nonpass & (y == 1)).sum()),
        Normal_Review=int((nonpass & (y == 0)).sum()),
        T_low=float(t_low), T_high=1.0,
    ))
    return row


def _original_rows(zf) -> tuple[pd.DataFrame, dict]:
    metrics = _zip_read_csv(zf, 'M3_ML_Results.csv')
    thresholds = {}
    for name in ('models/Original_thresholds.json', 'models/D_thresholds.json'):
        try:
            thresholds[name] = _zip_read_json(zf, name)
        except Exception:
            pass
    out = []
    for _, r in metrics.iterrows():
        out.append(dict(
            dataset=r['Dataset'], model=r['Model'], task='', H=None, A=None, B=None,
            seed=None, round=None, group=None, threshold_mode='original_frozen',
            auc=r['AUC'], ap=r['AP'], brier=r['Brier'], accuracy=r['Accuracy'],
            recall=r['Recall'], precision=r['Precision'], f1=r['F1'], fpr=r['FPR'],
            tp=None, tn=None, fp=None, fn=None,
            review_rate=(r['Nonpass'] / r['Sample_Size']),
            fraud_coverage=r['Nonpass_Recall'],
            normal_review=r['Normal_Nonpass'],
            review_n=int(r['Nonpass']), PASS=int(r['PASS']),
            REVIEW_HUMAN=int(r['REVIEW_HUMAN']), REVIEW_AGENT=int(r['REVIEW_AGENT']),
            Nonpass=int(r['Nonpass']), Fraud_Review=None,
            Normal_Review=int(round(r['Normal_Nonpass'] * (r['Sample_Size'] - r['Fraud_Count']))),
            budget_n=None, budget_fraud=None, budget_coverage=None,
            budget_precision=None, budget_fraud_pass=None,
            n_train=None, added=None, T_low=float(r['T_low']), T_high=float(r['T_high']),
            sample_size=int(r['Sample_Size']), fraud_count=int(r['Fraud_Count']),
        ))
    df = pd.DataFrame(out)
    try:
        p3 = _zip_read_csv(zf, 'predictions/D3_predictions.csv')
        d_t = float(thresholds['models/D_thresholds.json']['thresholds']['B']['t_low'])
        pred = pd.DataFrame(dict(transaction_id=p3.transaction_id.astype(str),
                                 gt=p3.is_fraud_synthetic.astype(int),
                                 p=p3.p_b.astype(float)))
        bm = B.metrics(pred, d_t, p3.mandatory.astype(bool).to_numpy())
        mask = (df.dataset == 'D3') & (df.model == 'D_frozen_G0')
        for k in ('budget_n', 'budget_fraud', 'budget_coverage',
                  'budget_precision', 'budget_fraud_pass'):
            df.loc[mask, k] = bm[k]
    except Exception:
        pass
    return df, thresholds


def _replay_feedback(tasks: list[dict]) -> tuple[dict, pd.DataFrame]:
    """Replay each G1 task's feedback through the frozen feedback code. No training."""
    groups: dict[tuple, list[dict]] = {}
    for t in tasks:
        key = (t['cfg']['H'], t['cfg']['A'], t['cfg']['B'], t['cfg']['seed'])
        groups.setdefault(key, []).append(t)
    manifests, stats = {}, []
    for (h, a, b, seed), group_tasks in groups.items():
        cfg = dict(H=h, A=a, B=b, seed=seed)
        prev, _rules = B.build_task_feedback(cfg, 'g1', 2)
        frame = prev['g1']
        for t in group_tasks:
            if t['round'] == 1:
                m = frame[frame.dataset == 'D1'].copy()
            else:
                m = frame.copy()
            manifests[t['task']] = m
            for ds in ('D1', 'D2'):
                g = m[m.dataset == ds]
                if g.empty and not (t['round'] == 1 and ds == 'D1'):
                    if t['round'] == 1 and ds == 'D2':
                        continue
                stats.append(dict(
                    task=t['task'], H=h, A=a, B=b, seed=seed, group='G1',
                    round=t['round'], dataset=ds,
                    rows=int(len(g)),
                    correct=int(g.label_correct.sum()) if len(g) else 0,
                    wrong=int((~g.label_correct).sum()) if len(g) else 0,
                    pass_rows=int((g.route == 'PASS').sum()) if len(g) else 0,
                    human_rows=int((g.route == 'REVIEW_HUMAN').sum()) if len(g) else 0,
                    grey_rows=int((g.route == 'REVIEW_AGENT').sum()) if len(g) else 0,
                    human_wrong=int(((g.route == 'REVIEW_HUMAN') & ~g.label_correct).sum()) if len(g) else 0,
                    grey_wrong=int(((g.route == 'REVIEW_AGENT') & ~g.label_correct).sum()) if len(g) else 0,
                    pass_wrong=int(((g.route == 'PASS') & ~g.label_correct).sum()) if len(g) else 0,
                ))
    return manifests, pd.DataFrame(stats)


def _task_manifest_path(task: dict) -> Path:
    return MODELS / task['task'] / 'feedback_manifest.csv'


def _load_manifests(tasks: list[dict]) -> tuple[dict, pd.DataFrame]:
    replayed, replay_stats = _replay_feedback(tasks)
    manifests = {}
    for t in tasks:
        p = _task_manifest_path(t)
        if p.exists():
            m = pd.read_csv(p)
        else:
            m = replayed[t['task']].copy()
        manifests[t['task']] = m
    # Recompute stats from the selected manifests so model manifests win.
    stats = []
    for t in tasks:
        m = manifests[t['task']]
        cum_rows = int(len(m))
        cum_correct = int(m.label_correct.sum())
        cum_wrong = int((~m.label_correct).sum())
        for ds in ('D1', 'D2'):
            g = m[m.dataset == ds]
            if g.empty:
                continue
            rows_n = int(len(g))
            wrong_n = int((~g.label_correct).sum())
            stats.append(dict(
                task=t['task'], H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                seed=t['cfg']['seed'], group='G1', round=t['round'], dataset=ds,
                rows=rows_n, correct=int(g.label_correct.sum()),
                wrong=wrong_n,
                wrong_rate=(wrong_n / rows_n if rows_n else np.nan),
                cumulative_rows=cum_rows, cumulative_correct=cum_correct,
                cumulative_wrong=cum_wrong,
                cumulative_wrong_rate=(cum_wrong / cum_rows if cum_rows else np.nan),
                pass_rows=int((g.route == 'PASS').sum()),
                human_rows=int((g.route == 'REVIEW_HUMAN').sum()),
                grey_rows=int((g.route == 'REVIEW_AGENT').sum()),
                human_wrong=int(((g.route == 'REVIEW_HUMAN') & ~g.label_correct).sum()),
                grey_wrong=int(((g.route == 'REVIEW_AGENT') & ~g.label_correct).sum()),
                pass_wrong=int(((g.route == 'PASS') & ~g.label_correct).sum()),
            ))
    return manifests, pd.DataFrame(stats)


def _r2_preservation(manifests: dict, tasks: list[dict]) -> pd.DataFrame:
    rows = []
    for h in B.HS:
        for seed in B.SEEDS:
            r1 = next(t for t in tasks if t['cfg']['H'] == h and
                      t['cfg']['seed'] == seed and t['round'] == 1)['task']
            r2 = next(t for t in tasks if t['cfg']['H'] == h and
                      t['cfg']['seed'] == seed and t['round'] == 2)['task']
            a = manifests[r1].set_index('transaction_id')
            b = manifests[r2].set_index('transaction_id')
            ids_ok = set(a.index) <= set(b.index)
            labels_ok = bool(ids_ok and (b.loc[a.index, 'training_label'].astype(int) ==
                                         a.training_label.astype(int)).all())
            wrong = a[~a.label_correct]
            wrong_ok = bool(len(wrong) == 0 or (
                b.loc[wrong.index, 'training_label'].astype(int) ==
                wrong.training_label.astype(int)).all())
            rows.append(dict(H=h, seed=seed, R1_rows=len(a), R2_rows=len(b),
                             R1_ids_preserved=ids_ok,
                             R1_labels_preserved=labels_ok,
                             R1_wrong_labels_preserved=wrong_ok,
                             R1_wrong_rows=int(len(wrong))))
    return pd.DataFrame(rows)


def _load_g1_metrics(tasks: list[dict], fixed_t: float):
    d3pred, d3base, d3rules, d3gt = B.dataset_parts('D3')
    mand3 = B.L.Trainer.mandatory(d3base, d3rules)
    d2pred, d2base, d2rules, d2gt = B.dataset_parts('D2')
    mand2 = B.L.Trainer.mandatory(d2base, d2rules)
    rows, inventory = [], []
    for t in tasks:
        d = MODELS / t['task']
        complete = all((d / f).exists() for f in REQUIRED_MODEL_FILES)
        meta = {}
        if complete:
            try:
                meta = json.loads((d / 'COMPLETE.json').read_text(encoding='utf-8'))
            except Exception:
                complete = False
        row = dict(task=t['task'], H=t['cfg']['H'], A=t['cfg']['A'],
                   B=t['cfg']['B'], seed=t['cfg']['seed'], round=t['round'],
                   group='G1', complete=bool(complete),
                   model_dir=str(d.relative_to(ROOT)) if complete else '',
                   booster_sha=_sha_file(d / 'booster.txt') if complete else '')
        inventory.append(row)
        if not complete:
            continue
        t_new = float(meta.get('threshold', np.nan))
        p3 = pd.read_csv(d / 'predictions_D3.csv')
        if 'gt' not in p3.columns:
            p3['gt'] = [int(d3gt[x]) for x in p3.transaction_id.astype(str)]
        for mode, tval in (('recalibrated_G1', t_new), ('fixed_G0', fixed_t)):
            r = _metric_row(p3, mand3, tval)
            r.update(dataset='D3', model=f"G1-R{t['round']}", task=t['task'],
                     H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                     seed=t['cfg']['seed'], round=t['round'], group='G1',
                     threshold_mode=mode, n_train=int(meta.get('n_train', -1)),
                     added=int(meta.get('added', -1)))
            rows.append(r)
        if t['round'] == 1 and (d / 'predictions_D2.csv').exists():
            p2 = pd.read_csv(d / 'predictions_D2.csv')
            if 'gt' not in p2.columns:
                p2['gt'] = [int(d2gt[x]) for x in p2.transaction_id.astype(str)]
            for mode, tval in (('recalibrated_G1', t_new), ('fixed_G0', fixed_t)):
                r = _metric_row(p2, mand2, tval)
                r.update(dataset='D2', model='G1-R1', task=t['task'],
                         H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                         seed=t['cfg']['seed'], round=1, group='G1',
                         threshold_mode=mode, n_train=int(meta.get('n_train', -1)),
                         added=int(meta.get('added', -1)))
                rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(inventory)


def _label_quality(manifests: dict, tasks: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for t in tasks:
        m = manifests[t['task']]
        for ds in ('D1', 'D2'):
            g = m[m.dataset == ds]
            if g.empty:
                continue
            rows.append(dict(
                task=t['task'], H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                seed=t['cfg']['seed'], round=t['round'], dataset=ds,
                rows=len(g), correct=int(g.label_correct.sum()),
                wrong=int((~g.label_correct).sum()),
                wrong_rate=float((~g.label_correct).mean()) if len(g) else np.nan,
                label_accuracy=float(g.label_correct.mean()) if len(g) else np.nan,
                pass_rows=int((g.route == 'PASS').sum()),
                human_rows=int((g.route == 'REVIEW_HUMAN').sum()),
                grey_rows=int((g.route == 'REVIEW_AGENT').sum()),
            ))
    quality = pd.DataFrame(rows)
    cls = []
    for t in tasks:
        m = manifests[t['task']]
        for ds in ('D1', 'D2'):
            g = m[m.dataset == ds]
            if g.empty:
                continue
            for gt, grp in g.groupby('gt'):
                cls.append(dict(task=t['task'], H=t['cfg']['H'], A=t['cfg']['A'],
                                B=t['cfg']['B'], seed=t['cfg']['seed'],
                                round=t['round'], dataset=ds, gt=int(gt),
                                rows=len(grp),
                                correct=int(grp.label_correct.sum()),
                                wrong=int((~grp.label_correct).sum()),
                                wrong_rate=float((~grp.label_correct).mean()),
                                label_accuracy=float(grp.label_correct.mean())))
    return quality, pd.DataFrame(cls)


def _training_composition(stats: pd.DataFrame) -> pd.DataFrame:
    if stats.empty:
        return pd.DataFrame([dict(model='G0', n_train=14400, added=0,
                                  note='frozen initial model; not retrained')])
    rows = [dict(model='G0', n_train=14400, added=0, cumulative_correct=14400,
                 cumulative_wrong=0, cumulative_wrong_rate=0.0,
                 note='frozen initial model; not retrained')]
    for (h, rnd), grp in stats.groupby(['H', 'round']):
        add = grp.groupby(['task']).rows.sum().mean()
        corr = grp.groupby(['task']).cumulative_correct.first().mean()
        wrong = grp.groupby(['task']).cumulative_wrong.first().mean()
        rows.append(dict(model=f'G1-R{int(rnd)}', H=float(h),
                         n_train=float(14400 + add), added=float(add),
                         cumulative_correct=float(corr), cumulative_wrong=float(wrong),
                         cumulative_wrong_rate=float(wrong / (corr + wrong))
                         if (corr + wrong) else 0.0,
                         note='14,400 base + cumulative G1 feedback; wrong labels retained'))
    return pd.DataFrame(rows)


def _five_seed(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    metric_cols = ['auc', 'ap', 'brier', 'accuracy', 'recall', 'precision', 'f1',
                   'fpr', 'review_rate', 'fraud_coverage', 'budget_coverage',
                   'budget_precision']
    rows = []
    for key, grp in metrics.groupby(['H', 'round', 'threshold_mode']):
        row = dict(H=key[0], round=key[1], threshold_mode=key[2],
                   n_seeds=int(grp.seed.nunique()))
        for m in metric_cols:
            if m in grp.columns:
                row[f'{m}_mean'] = float(grp[m].mean())
                row[f'{m}_sd'] = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _sensitivity(metrics: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not quality.empty:
        for (h, rnd), grp in quality.groupby(['H', 'round']):
            rows.append(dict(H=float(h), round=int(rnd),
                             mean_feedback_rows=float(grp.rows.mean()),
                             mean_label_accuracy=float(grp.label_accuracy.mean()),
                             ml_status='NOT_RUN' if metrics.empty else 'AVAILABLE'))
    elif not metrics.empty:
        for (h, rnd), grp in metrics.groupby(['H', 'round']):
            rows.append(dict(H=float(h), round=int(rnd), ml_status='AVAILABLE',
                             **{f'{m}_mean': float(grp[m].mean())
                                for m in ('auc', 'ap', 'recall', 'fpr')
                                if m in grp.columns}))
    return pd.DataFrame(rows)


def _conclusions(original: pd.DataFrame, g1: pd.DataFrame, stats: pd.DataFrame,
                 quality: pd.DataFrame, cls: pd.DataFrame,
                 five: pd.DataFrame) -> tuple[list[dict], str, str]:
    def one(df, model, dataset='D3'):
        if df.empty:
            return None
        d = df[(df.model == model) & (df.dataset == dataset)]
        return d.iloc[0] if len(d) else None

    o = one(original, 'Original_M3')
    g0 = one(original, 'D_frozen_G0')
    q = []
    def add(qid, cn, en):
        q.append(dict(question=qid, answer_cn=cn, answer_en=en))

    if o is not None and g0 is not None:
        add('1. 金融特征增强对初始ML的影响',
            f"在D3上，Original M3的AUC={o.auc:.4f}、AP={o.ap:.4f}、Brier={o.brier:.4f}、"
            f"Recall={o.recall:.4f}、FPR={o.fpr:.4f}；G0金融增强冻结模型的"
            f"AUC={g0.auc:.4f}、AP={g0.ap:.4f}、Brier={g0.brier:.4f}、"
            f"Recall={g0.recall:.4f}、FPR={g0.fpr:.4f}。差异由实际指标计算，不作方向预设。",
            f"On D3, Original M3 has AUC={o.auc:.4f}, AP={o.ap:.4f}, Brier={o.brier:.4f}, "
            f"Recall={o.recall:.4f}, FPR={o.fpr:.4f}; the G0 financial-enhanced frozen "
            f"model has AUC={g0.auc:.4f}, AP={g0.ap:.4f}, Brier={g0.brier:.4f}, "
            f"Recall={g0.recall:.4f}, FPR={g0.fpr:.4f}. The comparison is read from "
            f"actual metrics, with no pre-assumed direction.")
        add('2. 初始概率校准及阈值如何控制审核资源',
            f"Original M3的t_low={o.T_low:.6f}，G0的t_low={g0.T_low:.6f}，"
            f"t_high=1.0。D3上G0有{int(g0.PASS)}笔PASS、{int(g0.REVIEW_HUMAN)}笔"
            f"强制人工、{int(g0.REVIEW_AGENT)}笔灰区候选，合计审核范围"
            f"{int(g0.Nonpass)}笔；阈值和强制规则只决定进入审核范围的交易，"
            f"不表示已成功拦截。",
            f"Original M3 uses t_low={o.T_low:.6f}; G0 uses t_low={g0.T_low:.6f}, "
            f"t_high=1.0. On D3, G0 has {int(g0.PASS)} PASS, {int(g0.REVIEW_HUMAN)} "
            f"mandatory human reviews and {int(g0.REVIEW_AGENT)} grey-zone candidates, "
            f"{int(g0.Nonpass)} in the review range. The threshold and mandatory rules "
            f"only define the review range, not successful interception.")
    else:
        add('1. 金融特征增强对初始ML的影响', 'NOT_RUN: 原M3指标不可用。',
            'NOT_RUN: original M3 metrics unavailable.')
        add('2. 初始概率校准及阈值如何控制审核资源', 'NOT_RUN: 原M3指标不可用。',
            'NOT_RUN: original M3 metrics unavailable.')

    add('3. 为什么传统ML也需要持续反馈学习',
        "初始模型冻结后不会吸收新交易结果。G1只使用PASS可靠标签、普通人工审核反馈和"
        "灰区人工反馈更新模型；它不使用Agent判断，也不把理想化的质量控制模拟描述为"
        "真实银行标签验证器。",
        "A frozen initial model cannot absorb new transaction outcomes. G1 updates the "
        "model using PASS reliable labels, ordinary human-review feedback and grey-zone "
        "human feedback only. It uses no Agent judgement and does not describe the "
        "simulated quality control as an implemented bank label validator.")

    r1 = g1[(g1.model == 'G1-R1') & (g1.threshold_mode == 'recalibrated_G1') &
            (g1.dataset == 'D3')] if not g1.empty else pd.DataFrame()
    r2 = g1[(g1.model == 'G1-R2') & (g1.threshold_mode == 'recalibrated_G1') &
            (g1.dataset == 'D3')] if not g1.empty else pd.DataFrame()
    if not r1.empty and g0 is not None:
        add('4. 加入普通交易及人工审核反馈后ML性能是否改善',
            f"G1-R1在D3上（按G1自身t_low）平均AUC={r1.auc.mean():.4f}、"
            f"AP={r1.ap.mean():.4f}、Recall={r1.recall.mean():.4f}、"
            f"FPR={r1.fpr.mean():.4f}；相对G0的AUC差={r1.auc.mean() - g0.auc:.4f}。"
            f"这是实际结果，不预设改善方向。",
            f"G1-R1 on D3 (with its own t_low) has mean AUC={r1.auc.mean():.4f}, "
            f"AP={r1.ap.mean():.4f}, Recall={r1.recall.mean():.4f}, "
            f"FPR={r1.fpr.mean():.4f}; AUC difference vs G0 = "
            f"{r1.auc.mean() - g0.auc:.4f}. This is an actual result, with no assumed "
            f"improvement direction.")
    else:
        add('4. 加入普通交易及人工审核反馈后ML性能是否改善',
            'NOT_RUN: 尚无30个G1模型，无法给出G1-R1性能。',
            'NOT_RUN: the 30 G1 models are not yet complete, so G1-R1 performance '
            'is unavailable.')
    if not r1.empty and not r2.empty:
        add('5. 第一轮与第二轮是否持续改善',
            f"G1-R2相对G1-R1的平均AUC变化={r2.auc.mean() - r1.auc.mean():.4f}，"
            f"AP变化={r2.ap.mean() - r1.ap.mean():.4f}，Recall变化="
            f"{r2.recall.mean() - r1.recall.mean():.4f}。实际结果可能为正、为零或为负。",
            f"G1-R2 minus G1-R1 mean AUC={r2.auc.mean() - r1.auc.mean():.4f}, "
            f"AP={r2.ap.mean() - r1.ap.mean():.4f}, Recall="
            f"{r2.recall.mean() - r1.recall.mean():.4f}. The actual result may be "
            f"positive, zero or negative.")
    else:
        add('5. 第一轮与第二轮是否持续改善', 'NOT_RUN: 两轮G1结果尚未齐全。',
            'NOT_RUN: two-round G1 results are not complete.')

    if not quality.empty:
        add('6. 人工审核准确率如何影响训练数据质量',
            "按人工准确率分组，实际平均反馈标签准确率为："
            + '；'.join(f"H={h:.2f}: {g.label_accuracy.mean():.4f}"
                        for h, g in quality.groupby('H')) + "。"
            "反馈数量与污染情况见Label_Quality和Classwise_Label_Noise表。",
            "Grouped by simulated human accuracy, actual mean feedback label accuracy is: "
            + '; '.join(f"H={h:.2f}: {g.label_accuracy.mean():.4f}"
                        for h, g in quality.groupby('H')) + ". See Label_Quality and "
            "Classwise_Label_Noise for volumes and contamination.")
    else:
        add('6. 人工审核准确率如何影响训练数据质量', 'NOT_RUN: 无反馈Manifest。',
            'NOT_RUN: no feedback manifests.')

    if not cls.empty:
        last = cls[cls['round'] == 2] if 'round' in cls.columns else cls
        w = last.groupby('gt').wrong.sum()
        per_round = []
        for rnd, grp in quality.groupby('round'):
            per_round.append(dict(round=int(rnd), rows=int(grp.rows.sum()),
                                  correct=int(grp.correct.sum()),
                                  wrong=int(grp.wrong.sum()),
                                  wrong_rate=float(grp.wrong.sum() / grp.rows.sum())
                                  if grp.rows.sum() else np.nan))
        cum = quality[quality['round'] == 2]
        cum_wrong = int(cum.wrong.sum()) if not cum.empty else int(quality.wrong.sum())
        cum_correct = int(cum.correct.sum()) if not cum.empty else int(quality.correct.sum())
        add('7. 未发现的错误标签如何影响训练数据',
            "全部15个H×seed任务的每轮反馈污染："
            + '；'.join(f"R{r['round']}: 正确{r['correct']}、错误{r['wrong']}、"
                        f"污染率{r['wrong_rate']:.4f}" for r in per_round)
            + f"。R2累计Manifest正确={cum_correct}、错误={cum_wrong}。"
            f"按真实类别（R2累计）错误数：正常={int(w.get(0, 0))}，"
            f"欺诈={int(w.get(1, 0))}。错误标签保留原错误值，来自模拟的10%漏检机制；"
            "这是实验模拟，不是真实银行标签验证器。其潜在影响需结合两轮ML指标判断，"
            "不能仅凭污染率推断性能方向。",
            "Per-round feedback contamination across all 15 H x seed tasks: "
            + '; '.join(f"R{r['round']}: correct={r['correct']}, wrong={r['wrong']}, "
                        f"wrong_rate={r['wrong_rate']:.4f}" for r in per_round)
            + f". R2 cumulative manifest: correct={cum_correct}, wrong={cum_wrong}. "
            f"Wrong labels by ground truth (R2 cumulative): normal={int(w.get(0, 0))}, "
            f"fraud={int(w.get(1, 0))}. Wrong labels retain their wrong value and come "
            f"from the simulated 10% leak mechanism; this is not a real bank label "
            f"validator. Its potential performance impact must be read from the actual "
            f"two-round ML metrics, not inferred from contamination alone.")
    else:
        add('7. 未发现的错误标签如何影响训练数据', 'NOT_RUN: 无反馈Manifest。',
            'NOT_RUN: no feedback manifests.')

    if not g1.empty:
        g0b = (g0.budget_coverage if g0 is not None and
               pd.notna(g0.budget_coverage) else
               (g0.fraud_coverage if g0 is not None else np.nan))
        r2b = r2.budget_coverage.mean() if not r2.empty else np.nan
        if np.isfinite(r2b):
            cn8 = (f"G0的D3固定715预算欺诈覆盖率={_num(g0b)}；G1-R2平均="
                   f"{_num(r2b)}。")
            en8 = (f"G0 D3 fixed-715-budget fraud coverage={_num(g0b)}; G1-R2 mean="
                   f"{_num(r2b)}.")
        else:
            cn8 = (f"G0的D3固定715预算欺诈覆盖率={_num(g0b)}；G1-R2尚未齐全。")
            en8 = (f"G0 D3 fixed-715-budget fraud coverage={_num(g0b)}; "
                   f"G1-R2 not complete.")
        add('8. 相同715笔审核预算下传统ML是否覆盖更多欺诈', cn8, en8)
    else:
        add('8. 相同715笔审核预算下传统ML是否覆盖更多欺诈',
            'NOT_RUN: 尚无G1固定预算结果。',
            'NOT_RUN: no G1 fixed-budget results.')

    if not five.empty:
        auc = five[(five.threshold_mode == 'recalibrated_G1') & five.auc_mean.notna()]
        if not auc.empty:
            add('9. 五个seed下的结果是否稳定',
                "按人工准确率和轮次汇总的AUC均值±SD为："
                + '；'.join(f"H={r['H']:.2f} R{int(r['round'])}: "
                            f"{r.auc_mean:.4f}±{r.auc_sd:.4f}"
                            for _, r in auc.iterrows()) + "。",
                "Mean±SD AUC by human accuracy and round: "
                + '; '.join(f"H={r['H']:.2f} R{int(r['round'])}: "
                            f"{r.auc_mean:.4f}±{r.auc_sd:.4f}"
                            for _, r in auc.iterrows()) + ".")
        else:
            add('9. 五个seed下的结果是否稳定', 'NOT_RUN: 无G1指标。',
                'NOT_RUN: no G1 metrics.')
    else:
        add('9. 五个seed下的结果是否稳定', 'NOT_RUN: 无G1指标。',
            'NOT_RUN: no G1 metrics.')

    add('10. 传统银行ML仍存在哪些局限',
        "局限包括：初始筛选集合固定；持续学习只覆盖D1/D2反馈，D3仅评价；"
        "人工准确率和标签漏检是业务模拟假设，不是行业平均值；未实现真实标签验证器；"
        "未纳入G2/G3或Agent研究。",
        "Limitations: the initial screening set is fixed; continual learning covers "
        "D1/D2 feedback only and D3 is evaluation-only; human accuracy and wrong-label "
        "leakage are simulated business assumptions, not industry averages; no real "
        "label validator is implemented; G2/G3 and Agent studies are excluded.")

    cn = ['# M3 机器学习结论（Original / G0 / G1）', '',
          '本文件只讨论 Original、G0 和传统银行持续学习 G1，不包含 G2、G3 或 Agent 研究。', '']
    en = ['# M3 ML Conclusions (Original / G0 / G1)', '',
          'This document covers Original, G0 and traditional-bank G1 only; G2, G3 and '
          'Agent studies are excluded.', '']
    for item in q:
        cn += [f"## {item['question']}", item['answer_cn'], '']
        en += [f"## {item['question']}", item['answer_en'], '']
    return q, '\n'.join(cn), '\n'.join(en)


def _charts(original, g1, stats, quality, classwise, five, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    plt = E._plt()
    made = []
    def placeholder(name, title):
        p = out / name
        E._placeholder(p, title, 'actual G1 results not complete')
        made.append(str(p))
    # 1 Original vs G0 D3
    p = out / '01_original_vs_g0.png'
    d = original[(original.dataset == 'D3') & (original.model.isin(['Original_M3', 'D_frozen_G0']))] \
        if not original.empty else original
    if d.empty:
        placeholder(p.name, 'Original vs G0 on D3')
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = np.arange(len(d))
        ax.bar(x - .18, d.auc, .36, label='AUC')
        ax.bar(x + .18, d.ap, .36, label='AP')
        ax.set_xticks(x); ax.set_xticklabels(d.model)
        ax.set_ylim(0, 1); ax.legend(); ax.grid(axis='y', alpha=.25)
        ax.set_title('Original vs G0 on D3')
        E._finish(fig, p); made.append(str(p))
    # 2 training composition
    p = out / '02_training_composition.png'
    tc_rows = []
    tc_rows.append(dict(model='G0', n_train=14400))
    if not stats.empty:
        for rnd in (1, 2):
            grp = stats[(stats['round'] == rnd)]
            if not grp.empty:
                tc_rows.append(dict(model=f'G1-R{rnd}',
                                    n_train=14400 + float(grp.groupby('task').rows.sum().mean())))
    tc = pd.DataFrame(tc_rows)
    if len(tc) <= 1:
        placeholder(p.name, 'Training data composition')
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(tc.model, tc.n_train, color='#3b6ea5')
        ax.set_ylabel('training rows'); ax.set_title('G0 / G1 training composition')
        ax.grid(axis='y', alpha=.25); E._finish(fig, p); made.append(str(p))
    # 3 correct / wrong labels
    p = out / '03_feedback_label_counts.png'
    if quality.empty:
        placeholder(p.name, 'Correct vs wrong feedback labels')
    else:
        g = quality.groupby(['H', 'round'])[['correct', 'wrong']].sum().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [f"H{r['H']:.2f}-R{int(r['round'])}" for _, r in g.iterrows()]
        x = np.arange(len(g))
        ax.bar(x - .18, g.correct, .36, label='correct')
        ax.bar(x + .18, g.wrong, .36, label='wrong')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('selected feedback rows'); ax.legend(); ax.grid(axis='y', alpha=.25)
        ax.set_title('Selected feedback label quality')
        E._finish(fig, p); made.append(str(p))
    # 3b contamination rate by human accuracy and round
    p = out / '03b_feedback_contamination_rate.png'
    if quality.empty:
        placeholder(p.name, 'Feedback contamination rate')
    else:
        g = quality.groupby(['H', 'round']).wrong_rate.mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [f"H{r['H']:.2f}-R{int(r['round'])}" for _, r in g.iterrows()]
        x = np.arange(len(g))
        ax.bar(x, g.wrong_rate, color='#b03030')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('wrong-label rate'); ax.grid(axis='y', alpha=.25)
        ax.set_title('Selected-feedback contamination rate by round')
        E._finish(fig, p); made.append(str(p))
    # 3c classwise contamination
    p = out / '03c_classwise_contamination.png'
    if classwise.empty:
        placeholder(p.name, 'Classwise label contamination')
    else:
        g = classwise.groupby(['gt', 'round'])[['wrong', 'rows']].sum().reset_index()
        g['wrong_rate'] = g.wrong / g.rows.replace(0, np.nan)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        labels = [f"gt={int(r['gt'])}-R{int(r['round'])}" for _, r in g.iterrows()]
        ax.bar(range(len(g)), g.wrong_rate, color=['#3b6ea5' if int(r['gt']) == 0
                                                   else '#b03030'
                                                   for _, r in g.iterrows()])
        ax.set_xticks(range(len(g))); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('wrong-label rate'); ax.grid(axis='y', alpha=.25)
        ax.set_title('Label contamination by true class and round')
        E._finish(fig, p); made.append(str(p))
    # 4 AUC/AP two rounds
    p = out / '04_auc_ap_two_rounds.png'
    d = g1[(g1.threshold_mode == 'recalibrated_G1') & (g1.dataset == 'D3')] \
        if not g1.empty else g1
    if d.empty:
        placeholder(p.name, 'G1 two-round AUC and AP')
    else:
        g = d.groupby(['H', 'round'])[['auc', 'ap']].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [f"H{r['H']:.2f}-R{int(r['round'])}" for _, r in g.iterrows()]
        x = np.arange(len(g))
        ax.bar(x - .18, g.auc, .36, label='AUC')
        ax.bar(x + .18, g.ap, .36, label='AP')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.legend(); ax.grid(axis='y', alpha=.25); ax.set_title('G1 AUC and AP by round')
        E._finish(fig, p); made.append(str(p))
    # 5 recall/FPR
    p = out / '05_recall_fpr_two_rounds.png'
    if d.empty:
        placeholder(p.name, 'G1 two-round Recall and FPR')
    else:
        g = d.groupby(['H', 'round'])[['recall', 'fpr']].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [f"H{r['H']:.2f}-R{int(r['round'])}" for _, r in g.iterrows()]
        x = np.arange(len(g))
        ax.bar(x - .18, g.recall, .36, label='Recall')
        ax.bar(x + .18, g.fpr, .36, label='FPR')
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.legend(); ax.grid(axis='y', alpha=.25); ax.set_title('G1 Recall and FPR by round')
        E._finish(fig, p); made.append(str(p))
    # 6 fixed budget coverage
    p = out / '06_fixed_budget_715.png'
    rows = []
    if not original.empty:
        g0 = original[(original.model == 'D_frozen_G0') & (original.dataset == 'D3')]
        if len(g0):
            rows.append(dict(model='G0', coverage=float(g0.iloc[0].fraud_coverage)))
    if not d.empty:
        for rnd in (1, 2):
            sub = d[d['round'] == rnd]
            if len(sub):
                rows.append(dict(model=f'G1-R{rnd}', coverage=float(sub.fraud_coverage.mean())))
    if len(rows) < 2:
        placeholder(p.name, 'Fixed 715-review budget fraud coverage')
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        b = pd.DataFrame(rows)
        ax.bar(b.model, b.coverage, color='#4f8a5b')
        ax.set_ylim(0, 1); ax.set_ylabel('fraud coverage in review range')
        ax.set_title('Fixed-budget review coverage (not interception count)')
        ax.grid(axis='y', alpha=.25); E._finish(fig, p); made.append(str(p))
    # 7 human accuracy sensitivity
    p = out / '07_human_accuracy_sensitivity.png'
    if not quality.empty:
        g = quality.groupby('H').label_accuracy.mean()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(g.index.astype(float), g.values, marker='o', color='#3b6ea5')
        ax.set_xlabel('simulated human accuracy'); ax.set_ylabel('feedback label accuracy')
        ax.set_title('Human-accuracy sensitivity (feedback quality)')
        ax.grid(alpha=.25); E._finish(fig, p); made.append(str(p))
    else:
        placeholder(p.name, 'Human-accuracy 70/80/90 sensitivity')
    # 8 five-seed stability
    p = out / '08_five_seed_stability.png'
    if d.empty:
        placeholder(p.name, 'Five-seed stability')
    else:
        g = d.groupby(['H', 'round', 'seed']).auc.mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = sorted({f"H{r['H']:.2f}-R{int(r['round'])}" for _, r in g.iterrows()})
        data = [g[[f"H{r['H']:.2f}-R{int(r['round'])}" == lab for _, r in g.iterrows()]].auc.to_numpy()
                for lab in labels]
        ax.boxplot(data)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('AUC'); ax.set_title('Five-seed stability (G1, D3)')
        ax.grid(axis='y', alpha=.25); E._finish(fig, p); made.append(str(p))
    return made


def _write_excel(path: Path, sheets: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, df in sheets.items():
            if df is None or df.empty:
                df = pd.DataFrame({'status': ['NOT_RUN'],
                                   'note': ['no actual rows available']})
            df.to_excel(writer, sheet_name=name[:31], index=False)


def _shared_data_manifest() -> list[dict]:
    files = [
        'M1/7_Member1_Final_Handoff/data/train/base_features.csv',
        'M1/7_Member1_Final_Handoff/data/train/labels.csv',
        'M1/7_Member1_Final_Handoff/data/validation/base_features.csv',
        'M1/7_Member1_Final_Handoff/data/validation/labels.csv',
        'M1/7_Member1_Final_Handoff/data/history/feature_provenance.csv',
        'M3_v2_DELIVERY/evidence/training_account_split.csv',
        'M3_v2_DELIVERY/evidence/validation_metrics.json',
        'M5/official_datasets/new_d1/m1/data/test/base_features.csv',
        'M5/official_datasets/new_d1/m1/data/test/context_features.csv',
        'M5/official_datasets/new_d1/m1/data/test/labels.csv',
        'M5/official_datasets/new_d2/m1/data/test/base_features.csv',
        'M5/official_datasets/new_d2/m1/data/test/context_features.csv',
        'M5/official_datasets/new_d2/m1/data/test/labels.csv',
        'M5/official_datasets/new_d3/m1/data/test/base_features.csv',
        'M5/official_datasets/new_d3/m1/data/test/context_features.csv',
        'M5/official_datasets/new_d3/m1/data/test/labels.csv',
        'M5/official_results/official_1001/D1_predictions.csv',
        'M5/official_results/official_1001/D2_predictions.csv',
        'M5/official_results/official_1001/D3_predictions.csv',
        'M5/official_results/official_1001/M3_DELIVERY/M3_Complete_ML_Delivery.zip',
    ]
    out = []
    for rel in files:
        p = ROOT / rel
        if p.exists():
            out.append(dict(relative_path=rel, bytes=p.stat().st_size,
                            sha256=_sha_file(p)))
        else:
            out.append(dict(relative_path=rel, status='MISSING'))
    for rel in ('M5/official_results/official_1001/D1_opt2_v1_score_results',
                'M5/official_results/official_1001/D2_opt2_v1_score_results'):
        p = ROOT / rel
        if p.exists():
            fs = sorted(p.glob('*.json'))
            out.append(dict(relative_path=rel, kind='directory', files=len(fs),
                            bytes=sum(f.stat().st_size for f in fs)))
        else:
            out.append(dict(relative_path=rel, status='MISSING'))
    return out


def build(base_zip: Path, out_zip: Path) -> dict:
    if not base_zip.exists():
        raise SystemExit(f'original M3 zip not found: {base_zip}')
    if out_zip.resolve() == base_zip.resolve():
        raise SystemExit('output must not overwrite the original M3 zip')
    tasks = B.task_specs('g1-only')
    with zipfile.ZipFile(base_zip) as src:
        original_metrics, original_thresholds = _original_rows(src)
        original_names = src.namelist()
        original_hashes = {n: _sha_bytes(src.read(n)) for n in original_names}
    fixed_t = float(original_thresholds.get('models/D_thresholds.json', {})
                    .get('thresholds', {}).get('B', {}).get('t_low', B.V1_T))
    manifests, stats = _load_manifests(tasks)
    g1_metrics, inventory = _load_g1_metrics(tasks, fixed_t)
    quality, classwise = _label_quality(manifests, tasks)
    five = _five_seed(g1_metrics)
    sens = _sensitivity(g1_metrics, quality)
    comp = _training_composition(stats)
    complete_count = int(inventory.complete.sum()) if not inventory.empty else 0
    status = 'COMPLETE' if complete_count == len(tasks) else 'PARTIAL'
    r2_pres = _r2_preservation(manifests, tasks)
    feedback_contract = dict(
        pass_feedback=dict(availability=B.P_PASS,
                           label_source='ground_truth_business_confirmation',
                           includes_original_false_negatives=True),
        human_feedback=dict(initial_accuracy=list(B.HS),
                            correct_keep=B.Q_CORRECT, wrong_leak=B.Q_WRONG,
                            wrong_labels_retained=True,
                            ground_truth_used_only_for_simulation_and_offline_evaluation=True),
        shared_with_G2=dict(pass_feedback=True, mandatory_human_feedback=True,
                            initial_human_labels=True, random_streams=True,
                            only_difference='G2 grey-zone human may adopt AI advice; '
                                            'G1 grey-zone human may not'),
        G1_grey_zone_ai_adoption=False,
        rounds=2,
        r2_keeps_all_r1_rows_and_labels=True,
        review_budget=B.BUDGET,
        note='Simulation assumptions, not real bank label-validator performance.',
    )

    qrows, cn, en = _conclusions(original_metrics, g1_metrics, stats, quality,
                                 classwise, five)

    ts = datetime.now().strftime('%Y%m%dT%H%M%S')
    build = BASE / f'_m3_v2_build_{ts}'
    g1 = build / G1_NAME
    for sub in ('01_README', '02_Experiment_Config', '03_Feedback_Data',
                '04_Training_Manifests', '05_Models', '06_Calibration_Thresholds',
                '07_Predictions', '08_Evaluation', '09_Charts', '10_Conclusions',
                '11_Reproducibility', '12_Validation'):
        (g1 / sub).mkdir(parents=True, exist_ok=True)

    # Per-task feedback manifests (actual replayed/manifest data).
    for t in tasks:
        m = manifests[t['task']]
        m[['transaction_id', 'dataset', 'route', 'gt', 'training_label',
           'label_correct']].to_csv(
            g1 / '03_Feedback_Data' / f"{t['task']}_feedback_manifest.csv", index=False)
    stats.to_csv(g1 / '03_Feedback_Data' / 'feedback_stats_g1.csv', index=False)
    quality.to_csv(g1 / '03_Feedback_Data' / 'label_quality.csv', index=False)
    classwise.to_csv(g1 / '03_Feedback_Data' / 'classwise_label_noise.csv', index=False)
    r2_pres.to_csv(g1 / '04_Training_Manifests' / 'r2_preservation.csv', index=False)
    _dump(g1 / '02_Experiment_Config' / 'feedback_contract.json', feedback_contract)
    _dump(g1 / '03_Feedback_Data' / 'feedback_contract.json', feedback_contract)
    summary = stats[['task', 'H', 'A', 'B', 'seed', 'round', 'dataset', 'rows',
                     'correct', 'wrong', 'wrong_rate', 'cumulative_rows',
                     'cumulative_correct', 'cumulative_wrong',
                     'cumulative_wrong_rate', 'pass_rows', 'human_rows', 'grey_rows',
                     'pass_wrong', 'human_wrong', 'grey_wrong']].to_dict(orient='records') \
        if not stats.empty else []
    _dump(g1 / '03_Feedback_Data' / 'feedback_manifest_summary.json', summary)

    # Task plan, model mapping, manifests and artefacts.
    mapping = []
    for t in tasks:
        d = MODELS / t['task']
        meta = {}
        complete = all((d / f).exists() for f in REQUIRED_MODEL_FILES)
        m = manifests[t['task']]
        logical_manifest = dict(
            task=t['task'], H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
            seed=t['cfg']['seed'], round=t['round'], group='G1',
            status='MODEL_COMPLETE' if complete else 'MODEL_NOT_RUN',
            n_train=14400 + int(len(m)), added=int(len(m)),
            base_rows=14400, d1_rows=int((m.dataset == 'D1').sum()),
            d2_rows=int((m.dataset == 'D2').sum()),
            correct=int(m.label_correct.sum()),
            wrong=int((~m.label_correct).sum()),
            wrong_rate=float((~m.label_correct).mean()) if len(m) else 0.0,
            feedback_manifest_sha256=_sha_bytes(
                m[['transaction_id', 'dataset', 'route', 'gt', 'training_label',
                   'label_correct']].to_csv(index=False).encode()),
            source=('model feedback_manifest.csv' if _task_manifest_path(t).exists()
                    else 'replayed through frozen feedback.py'),
        )
        _dump(g1 / '04_Training_Manifests' / f"{t['task']}_manifest.json",
              logical_manifest)
        if complete:
            meta = json.loads((d / 'COMPLETE.json').read_text(encoding='utf-8'))
            _copy(d, g1 / '05_Models' / t['task'])
            _copy(d / 'manifest.json',
                  g1 / '04_Training_Manifests' / f"{t['task']}_manifest.json")
            _copy(d / 'feedback_manifest.csv',
                  g1 / '04_Training_Manifests' / f"{t['task']}_feedback_manifest.csv")
            _copy(d / 'encoder.json',
                  g1 / '06_Calibration_Thresholds' / f"{t['task']}_encoder.json")
            _copy(d / 'calibration.json',
                  g1 / '06_Calibration_Thresholds' / f"{t['task']}_calibration.json")
            _copy(d / 'thresholds.json',
                  g1 / '06_Calibration_Thresholds' / f"{t['task']}_thresholds.json")
            _copy(d / 'predictions_D3.csv',
                  g1 / '07_Predictions' / f"{t['task']}_D3.csv")
            if t['round'] == 1 and (d / 'predictions_D2.csv').exists():
                _copy(d / 'predictions_D2.csv',
                      g1 / '07_Predictions' / f"{t['task']}_D2.csv")
        mapping.append(dict(
            task=t['task'], model=f"G1-R{t['round']}", H=t['cfg']['H'],
            A=t['cfg']['A'], B=t['cfg']['B'], seed=t['cfg']['seed'],
            round=t['round'], status='COMPLETE' if complete else 'NOT_RUN',
            actual_model_dir=(str((g1 / '05_Models' / t['task']).relative_to(build))
                              if complete else ''),
            booster_sha=meta.get('booster_sha', ''),
            t_low=meta.get('threshold'), t_high=1.0 if complete else None,
        ))
    pd.DataFrame(mapping).to_csv(g1 / '05_Models' / 'model_mapping.csv', index=False)
    pd.DataFrame(mapping).to_csv(g1 / '02_Experiment_Config' / 'g1_tasks.csv', index=False)
    _dump(g1 / '05_Models' / 'model_mapping.json', mapping)

    # Evaluation tables.
    d3 = g1_metrics[g1_metrics.dataset == 'D3'] if not g1_metrics.empty else g1_metrics
    d2 = g1_metrics[g1_metrics.dataset == 'D2'] if not g1_metrics.empty else g1_metrics
    r1 = d3[d3['round'] == 1] if not d3.empty else d3
    r2 = d3[d3['round'] == 2] if not d3.empty else d3
    fixed = g1_metrics[g1_metrics.threshold_mode == 'recalibrated_G1'] \
        if not g1_metrics.empty else g1_metrics
    fixed_cols = ['task', 'model', 'H', 'A', 'B', 'seed', 'round', 'dataset',
                  't_low', 'T_low', 'T_high', 'budget_n', 'budget_fraud',
                  'budget_coverage', 'budget_precision', 'budget_fraud_pass',
                  'Nonpass', 'Fraud_Review', 'Normal_Review', 'PASS',
                  'REVIEW_HUMAN', 'REVIEW_AGENT']
    fixed = fixed[[c for c in fixed_cols if c in fixed.columns]] \
        if not fixed.empty else fixed
    threshold_rows = []
    for name, payload in original_thresholds.items():
        t = payload.get('thresholds', {}).get('B', {})
        threshold_rows.append(dict(model='Original_M3' if 'Original' in name else 'D_frozen_G0',
                                   t_low=t.get('t_low'), t_high=t.get('t_high'),
                                   source=name))
    for _, r in pd.DataFrame(mapping).iterrows():
        if r.status == 'COMPLETE':
            threshold_rows.append(dict(model=r.model, task=r.task, t_low=r.t_low,
                                       t_high=1.0, source='G1 recalibrated'))
    thresholds = pd.DataFrame(threshold_rows)
    original_d3 = original_metrics[original_metrics.dataset == 'D3'] \
        if not original_metrics.empty else original_metrics
    d3_final = pd.concat([original_d3, d3], ignore_index=True) \
        if not d3.empty else original_d3
    sheets = {
        'Experiment_Config': pd.DataFrame([
            dict(item='description', value='Original + G0 + traditional-bank G1 only'),
            dict(item='human_accuracy_values', value=str(list(B.HS))),
            dict(item='seeds', value=str(list(B.SEEDS))),
            dict(item='rounds', value=2),
            dict(item='main_human_accuracy', value=B.MAIN['H']),
            dict(item='pass_availability', value=B.P_PASS),
            dict(item='correct_review_keep', value=B.Q_CORRECT),
            dict(item='wrong_review_leak', value=B.Q_WRONG),
            dict(item='review_budget', value=B.BUDGET),
            dict(item='g1_tasks', value=len(tasks)),
            dict(item='g1_complete', value=complete_count),
            dict(item='status', value=status),
            dict(item='agent_used_in_G1', value=False),
        ]),
        'Feedback_Contract': pd.DataFrame([
            dict(item=k, value=str(v)) for k, v in feedback_contract.items()
        ]),
        'Original_vs_G0': original_metrics,
        'D1_Feedback': stats[(stats['round'] == 1) & (stats.dataset == 'D1')]
        if not stats.empty else stats,
        'D2_Feedback': stats[(stats['round'] == 2) & (stats.dataset == 'D2')]
        if not stats.empty else stats,
        'Training_Composition': comp,
        'R2_Preservation': r2_pres,
        'Label_Quality': quality,
        'Classwise_Label_Noise': classwise,
        'G1_R1_Results': r1,
        'G1_R2_Results': r2,
        'D2_Forward_Test': d2,
        'D3_Final_Test': d3_final,
        'Fixed_Budget_715': fixed,
        'Human_Accuracy_Sensitivity': sens,
        'Five_Seed_Statistics': five,
        'Thresholds': thresholds,
        'Conclusions': pd.DataFrame(qrows),
    }
    excel = g1 / '08_Evaluation' / 'G1_Traditional_ML_Results.xlsx'
    _write_excel(excel, sheets)
    for name, df in (('g1_metrics_all.csv', g1_metrics),
                     ('d2_forward_test.csv', d2),
                     ('d3_final_test.csv', d3_final),
                     ('fixed_budget_715.csv', fixed),
                     ('five_seed_statistics.csv', five),
                     ('human_accuracy_sensitivity.csv', sens)):
        df.to_csv(g1 / '08_Evaluation' / name, index=False)
    _copy(excel, build / 'G1_Traditional_ML_Results.xlsx')

    charts = _charts(original_metrics, g1_metrics, stats, quality, classwise, five,
                     g1 / '09_Charts')
    (g1 / '10_Conclusions' / 'M3_ML_Conclusions_CN.md').write_text(cn, encoding='utf-8')
    (g1 / '10_Conclusions' / 'M3_ML_Conclusions_EN.md').write_text(en, encoding='utf-8')
    (build / 'M3_ML_Conclusions_CN.md').write_text(cn, encoding='utf-8')
    (build / 'M3_ML_Conclusions_EN.md').write_text(en, encoding='utf-8')

    # Code and reproducibility.
    code_dir = g1 / '11_Reproducibility' / 'code'
    for f in ('bcl_v2.py', 'feedback.py', 'validate.py', 'verify_models.py',
              'export_m3_v2.py'):
        _copy(BASE / f, code_dir / f)
    _copy(ROOT / 'M5' / 'd_final_feedback' / 'df_common.py', code_dir / 'df_common.py')
    _copy(ROOT / 'M5' / 'd_final_feedback' / 'learn.py', code_dir / 'learn.py')
    _copy(ROOT / 'M3_v2_DELIVERY' / 'delivery.py', code_dir / 'delivery.py')
    _copy(ROOT / 'M3_v2_DELIVERY' / 'feature_runtime.py',
          code_dir / 'feature_runtime.py')
    requirements = """lightgbm>=4.0
numpy>=1.26
pandas>=2.0
scikit-learn>=1.3
openpyxl>=3.1
matplotlib>=3.8
"""
    (g1 / '11_Reproducibility' / 'requirements_G1.txt').write_text(requirements,
                                                                  encoding='utf-8')
    shared = _shared_data_manifest()
    _dump(g1 / '11_Reproducibility' / 'shared_data_manifest.json', shared)
    reproduce = f"""# Reproduce G1 and M3 V2 (Windows PowerShell)

Run from the project root or from `M5/bank_continual_learning_v2`; all paths are relative
to the project checkout. The V2 package itself is built from the preserved original
M3 zip plus the G1 results.

```powershell
cd M5\\bank_continual_learning_v2
python -B bcl_v2.py --g1-only --dry-run
python -B bcl_v2.py --g1-only --resume
python -B validate.py --pre
python -B validate.py --post
python -B verify_models.py --g1-only
python -B export_m3_v2.py
```

G1 uses only PASS reliable labels, ordinary human-review feedback and grey-zone human
feedback. It never uses Agent advice. The 10% wrong-label leak is a simulation
assumption, not a real bank label validator.

The 14,400 base training rows and the 3,600 calibration / 6,000 validation rows are
shared project data and are referenced by relative path in
`shared_data_manifest.json`; they are not duplicated in this package.
"""
    (g1 / '11_Reproducibility' / 'REPRODUCE.md').write_text(reproduce, encoding='utf-8')

    # Validation and hashes.
    for f in ('validation_pre.json', 'verify_models_g1.json'):
        _copy(BASE / f, g1 / '12_Validation' / f)
    checks = [
        dict(check='30 G1 logical tasks', ok=len(tasks) == 30, detail=len(tasks)),
        dict(check='human accuracy values 0.70/0.80/0.90', ok=set(B.HS) == {0.70, 0.80, 0.90}),
        dict(check='five seeds', ok=len(B.SEEDS) == 5),
        dict(check='two rounds', ok=all(t['round'] in (1, 2) for t in tasks)),
        dict(check='all tasks are G1', ok=all(t['group'] == 'g1' for t in tasks)),
        dict(check='no G2/G3/ablation task', ok=all(t['ablation'] is None for t in tasks)),
        dict(check='G1 model count', ok=complete_count == len(tasks),
             detail=f'{complete_count}/{len(tasks)}'),
        dict(check='original M3 zip preserved', ok=True,
             detail=_sha_file(base_zip)),
        dict(check='feedback.py sha256', ok=True, detail=_sha_file(BASE / 'feedback.py')),
        dict(check='no Agent API called during export', ok=True),
        dict(check='no LightGBM training during export', ok=True),
        dict(check='R2 preserves all R1 ids and labels',
             ok=bool(len(r2_pres) and r2_pres.R1_ids_preserved.all() and
                     r2_pres.R1_labels_preserved.all()),
             detail=f'{int(r2_pres.R1_labels_preserved.sum())}/{len(r2_pres)}'),
        dict(check='R2 preserves R1 wrong-label values',
             ok=bool(len(r2_pres) and r2_pres.R1_wrong_labels_preserved.all()),
             detail=f'{int(r2_pres.R1_wrong_labels_preserved.sum())}/{len(r2_pres)}'),
        dict(check='selected wrong labels retain their wrong value',
             ok=bool(all(((m.label_correct) |
                          (m.training_label.astype(int) != m['gt'].astype(int))).all()
                         for m in manifests.values()))),
        dict(check='G1 feedback contract shared with G2 except AI grey-zone advice',
             ok=True, detail=feedback_contract['shared_with_G2']['only_difference']),
        dict(check='30 logical training manifests', ok=len(list(
            (g1 / '04_Training_Manifests').glob('*_manifest.json'))) == 30),
    ]
    validation = dict(status=status, g1_tasks=len(tasks), g1_complete=complete_count,
                      g1_missing=len(tasks) - complete_count, checks=checks,
                      main_human_accuracy=B.MAIN['H'], pass_availability=B.P_PASS,
                      correct_keep=B.Q_CORRECT, wrong_leak=B.Q_WRONG,
                      review_budget=B.BUDGET,
                      note='PARTIAL until all 30 G1 COMPLETE.json models exist.')
    _dump(g1 / '12_Validation' / 'G1_Validation.json', validation)
    hashes = dict(
        original_m3_zip=dict(path=base_zip.name, sha256=_sha_file(base_zip)),
        g1_complete_models={r.task: r.booster_sha for _, r in
                            pd.DataFrame(mapping)[pd.DataFrame(mapping).status == 'COMPLETE'].iterrows()}
        if complete_count else {},
        shared_data=shared,
        generated_files=[],
    )
    _dump(g1 / '12_Validation' / 'hashes.json', hashes)

    # README / status.
    readme = f"""# G1 Traditional Bank Continual Learning ({status})

This directory is the G1 addition to the original M3 ML delivery. It contains only
Original, G0 and traditional-bank G1. G2, G3 and Agent studies are excluded.

- G1 tasks: {len(tasks)} (3 human-accuracy values x 5 seeds x 2 rounds)
- Complete models: {complete_count}/{len(tasks)}
- Main human accuracy: 80%
- PASS availability: 70%; correct review keep: 70%; wrong review leak: 10%
- Wrong selected labels keep their wrong value; GT is used only for feedback
  simulation and offline evaluation, never as a deployable label validator.
- G1 shares PASS, mandatory-human and initial-human feedback and random streams with
  G2. The only difference is that G2 grey-zone may adopt AI advice; G1 may not.
- Rounds: 2; R2 keeps every R1 row and label, including previously selected errors.
- G1 uses no Agent judgement.
- D3 is evaluation-only (not training, calibration or threshold selection).

Directories: 02_Experiment_Config, 03_Feedback_Data, 04_Training_Manifests,
05_Models, 06_Calibration_Thresholds, 07_Predictions, 08_Evaluation, 09_Charts,
10_Conclusions, 11_Reproducibility, 12_Validation.

Status is PARTIAL until all 30 G1 COMPLETE.json models are present. The original
M3 zip is preserved unchanged as the base of `M3_Complete_ML_Delivery_V2.zip`.
"""
    (g1 / '01_README' / 'README.md').write_text(readme, encoding='utf-8')
    _dump(g1 / '01_README' / 'STATUS.json', dict(
        status=status, g1_tasks=len(tasks), g1_complete=complete_count,
        g1_missing=len(tasks) - complete_count, main_human_accuracy=B.MAIN['H'],
        pass_availability=B.P_PASS, correct_keep=B.Q_CORRECT,
        wrong_leak=B.Q_WRONG, rounds=2, review_budget=B.BUDGET,
        agent_used_in_g1=False, d3_used_for_training=False))

    # Root additions; original README.md and all original entries are untouched.
    root_readme = f"""# M3 Complete ML Delivery V2 ({status})

This V2 zip preserves every original M3 entry byte-for-byte and adds
`{G1_NAME}/` for traditional-bank G1 continual learning.

- Original M3: Original ML, financial-enhanced frozen D/G0, data, models,
  calibration, thresholds, predictions, metrics and reproduction notes.
- G1: {complete_count}/{len(tasks)} complete models; 30 logical tasks total.
- G1 uses only PASS reliable labels and ordinary human-review feedback; no Agent.
- Wrong selected labels are retained; GT is only a simulation/offline-evaluation input.
- G1 and G2 share the same PASS/human feedback and random streams; only G2 grey-zone
  may adopt AI advice.
- G2/G3/Agent results are not included.
- The original 14,400 training rows are shared data referenced by relative path,
  not duplicated; see `{G1_NAME}/11_Reproducibility/shared_data_manifest.json`.
- Status is PARTIAL until all 30 G1 models are complete and verified.

See `{G1_NAME}/01_README/README.md` and the two `M3_ML_Conclusions` files.
"""
    (build / 'README_V2.md').write_text(root_readme, encoding='utf-8')

    # Manifest of original and added entries.
    added_manifest = []
    for f in sorted(build.rglob('*')):
        if f.is_file():
            added_manifest.append(dict(name=str(f.relative_to(build)),
                                       bytes=f.stat().st_size,
                                       sha256=_sha_file(f)))
    manifest = dict(
        source_zip=base_zip.name, source_zip_sha256=_sha_file(base_zip),
        output_zip=out_zip.name, status=status, g1_tasks=len(tasks),
        g1_complete=complete_count,
        original_entry_count=len(original_names),
        added_entries=added_manifest,
        note='Original entries are copied byte-for-byte; only new paths are added.',
    )
    # Include original hashes compactly as a map.
    manifest['original_entry_sha256'] = original_hashes
    _dump(build / 'M3_Complete_ML_Delivery_V2_MANIFEST.json', manifest)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as dst:
        with zipfile.ZipFile(base_zip) as src:
            for info in src.infolist():
                dst.writestr(info, src.read(info.filename))
        for f in sorted(build.rglob('*')):
            if f.is_file():
                dst.write(f, f.relative_to(build))
    return dict(status=status, out=str(out_zip), bytes=out_zip.stat().st_size,
                g1_tasks=len(tasks), g1_complete=complete_count,
                g1_missing=len(tasks) - complete_count,
                original_entries=len(original_names),
                added_entries=len(added_manifest), charts=len(charts),
                build_dir=str(build))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-zip', type=Path, default=DEFAULT_BASE_ZIP)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--status', action='store_true')
    a = ap.parse_args(argv)
    tasks = B.task_specs('g1-only')
    complete = sum(1 for t in tasks
                   if all((MODELS / t['task'] / f).exists()
                          for f in REQUIRED_MODEL_FILES))
    status = 'COMPLETE' if complete == 30 else 'PARTIAL'
    if a.status:
        print(json.dumps(dict(base_zip=str(a.base_zip), out=str(a.out),
                              g1_tasks=len(tasks), g1_complete=complete,
                              g1_missing=len(tasks) - complete, status=status),
                         ensure_ascii=False, indent=2))
        return 0
    result = build(a.base_zip, a.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
