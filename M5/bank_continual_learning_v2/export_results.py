"""Build the two complete V2 delivery packages from actual results on disk.

M3 delivery: base data, frozen agent records, feedback manifests, complete models,
encoder/calibration/thresholds, predictions, training code and reproduction commands.
Research delivery: Excel workbook, 27-config statistics, five-seed mean +/- SD,
same-seed paired comparisons, ablation analysis, 15 chart types, Chinese/English
conclusions and PPT key data.

Matplotlib uses the Agg backend.  PARTIAL/COMPLETE is derived from the actual
COMPLETE.json inventory, never from hard-coded expectations.

Usage:
    python -B export_results.py
    python -B export_results.py --status
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import bcl_v2 as B

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
RESULTS = BASE / 'results'
MODELS = BASE / 'models'
DATASETS = ROOT / 'M5' / 'official_datasets'
AGENT_RUN = ROOT / 'M5' / 'official_results' / 'official_1001'

M3_NAME = 'M3_Bank_Continual_Learning_V2_Delivery'
RESEARCH_NAME = 'F5510_Bank_Continual_Learning_V2_Research_Results'
M3 = BASE / M3_NAME
OWN = BASE / RESEARCH_NAME

METRIC_COLS = ('auc', 'ap', 'brier', 'accuracy', 'recall', 'precision', 'f1',
               'fpr', 'review_rate', 'fraud_coverage', 'budget_coverage',
               'budget_precision', 'budget_fraud_pass', 'n_train', 'added')
_PLT = None


def _plt():
    global _PLT
    if _PLT is None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        _PLT = plt
    return _PLT


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return default


def _dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                    encoding='utf-8')


def completion() -> dict:
    core = B.task_specs('full')
    ablation = B.task_specs('ablation-only')
    core_done = [t for t in core if (MODELS / t['task'] / 'COMPLETE.json').exists()]
    abl_done = [t for t in ablation if (MODELS / t['task'] / 'COMPLETE.json').exists()]
    metrics_full = (RESULTS / 'metrics_full.csv').exists()
    metrics_ablation = (RESULTS / 'metrics_ablation.csv').exists()
    m3_complete = len(core_done) == len(core) and metrics_full
    research_complete = (m3_complete and len(abl_done) == len(ablation)
                         and metrics_ablation)
    return dict(core_expected=len(core), core_done=len(core_done),
                ablation_expected=len(ablation), ablation_done=len(abl_done),
                metrics_full=metrics_full, metrics_ablation=metrics_ablation,
                m3_status='COMPLETE' if m3_complete else 'PARTIAL',
                research_status='COMPLETE' if research_complete else 'PARTIAL')


def inventory(status: dict) -> pd.DataFrame:
    rows = []
    for t in B.task_specs('full') + B.task_specs('ablation-only'):
        d = MODELS / t['task']
        rows.append(dict(task=t['task'], ablation=t['ablation'] or 'core',
                         group=t['group'].upper(), round=t['round'],
                         H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                         seed=t['cfg']['seed'],
                         model_complete=(d / 'COMPLETE.json').exists(),
                         model_dir=str(d)))
    return pd.DataFrame(rows)


def load_metrics() -> dict:
    out = {}
    for key in ('smoke', 'main', 'full', 'ablation'):
        d = _read_csv(RESULTS / f'metrics_{key}.csv')
        if not d.empty:
            d = add_config_columns(d)
            d['mode'] = key
            out[key] = d
    return out


def load_feedback_stats() -> pd.DataFrame:
    frames = []
    for key in ('smoke', 'main', 'full', 'ablation'):
        d = _read_csv(RESULTS / f'feedback_stats_{key}.csv')
        if not d.empty:
            d['mode'] = key
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if {'wrong', 'cumulative_n'} <= set(out.columns):
        out['wrong_rate'] = out.wrong / out.cumulative_n.replace(0, np.nan)
    return out


def add_config_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    d = df.copy()
    if 'H' not in d.columns and 'config' in d.columns:
        parts = d['config'].astype(str).str.split('/', expand=True)
        if parts.shape[1] >= 3:
            d['H'] = pd.to_numeric(parts[0], errors='coerce')
            d['A'] = pd.to_numeric(parts[1], errors='coerce')
            d['B'] = pd.to_numeric(parts[2], errors='coerce')
    return d


def all_metrics(metrics: dict) -> pd.DataFrame:
    frames = [d for d in metrics.values() if not d.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def config_stats(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    keys = [c for c in ('config', 'H', 'A', 'B', 'group', 'round', 'ablation', 'mode')
            if c in df.columns]
    metrics = [m for m in METRIC_COLS if m in df.columns]
    rows = []
    for key, grp in df.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row['n'] = len(grp)
        row['n_seeds'] = int(grp.seed.nunique()) if 'seed' in grp.columns else 0
        for m in metrics:
            row[f'{m}_mean'] = float(grp[m].mean())
            row[f'{m}_sd'] = float(grp[m].std(ddof=1)) if len(grp) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def config_27_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (H, A, B) for G2: the requested 27-configuration table."""
    if df.empty or 'group' not in df.columns:
        return pd.DataFrame()
    g2 = df[df.group == 'G2']
    if g2.empty:
        return pd.DataFrame()
    keys = [c for c in ('config', 'H', 'A', 'B') if c in g2.columns]
    metrics = [m for m in METRIC_COLS if m in g2.columns]
    rows = []
    for key, grp in g2.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row['n_rows'] = len(grp)
        row['n_seeds'] = int(grp.seed.nunique()) if 'seed' in grp.columns else 0
        for m in metrics:
            row[f'{m}_mean'] = float(pd.to_numeric(grp[m], errors='coerce').mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values('config').reset_index(drop=True)


def seed_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    keys = [c for c in ('config', 'H', 'A', 'B', 'group', 'round', 'ablation')
            if c in df.columns]
    metrics = [m for m in METRIC_COLS if m in df.columns]
    rows = []
    for key, grp in df.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row['n_seeds'] = int(grp.seed.nunique()) if 'seed' in grp.columns else 0
        for m in metrics:
            vals = pd.to_numeric(grp[m], errors='coerce').dropna()
            mean = float(vals.mean()) if len(vals) else float('nan')
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f'{m}_mean'] = mean
            row[f'{m}_sd'] = sd
            row[f'{m}_mean_sd'] = f'{mean:.4f} +/- {sd:.4f}'
        rows.append(row)
    return pd.DataFrame(rows)


def paired_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or not {'config', 'seed', 'round', 'group'} <= set(df.columns):
        return pd.DataFrame()
    metrics = [m for m in METRIC_COLS if m in df.columns]
    base = df[['config', 'seed', 'round', 'group'] + metrics].drop_duplicates(
        ['config', 'seed', 'round', 'group'])
    rows = []
    for a, b in (('G2', 'G1'), ('G3', 'G1'), ('G3', 'G2')):
        left = base[base.group == a].set_index(['config', 'seed', 'round'])
        right = base[base.group == b].set_index(['config', 'seed', 'round'])
        joined = left.join(right, lsuffix='_a', rsuffix='_b', how='inner')
        for idx, row in joined.iterrows():
            for m in metrics:
                va, vb = row.get(f'{m}_a'), row.get(f'{m}_b')
                if pd.isna(va) or pd.isna(vb):
                    continue
                rows.append(dict(pair=f'{a}-{b}', config=idx[0], seed=idx[1],
                                 round=idx[2], metric=m, value_a=float(va),
                                 value_b=float(vb), diff=float(va) - float(vb)))
    return pd.DataFrame(rows)


def paired_summary(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    out = []
    for key, grp in rows.groupby(['pair', 'metric'], dropna=False):
        diff = pd.to_numeric(grp['diff'], errors='coerce').dropna()
        out.append(dict(pair=key[0], metric=key[1], n=int(len(diff)),
                        mean_diff=float(diff.mean()) if len(diff) else float('nan'),
                        sd_diff=float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                        wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                        ties=int((diff == 0).sum())))
    return pd.DataFrame(out)


def ablation_analysis(abl: pd.DataFrame, core: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if abl.empty:
        return pd.DataFrame(), pd.DataFrame()
    main = core[(core.H == 0.80) & (core.A == 0.70) & (core.B == 0.10)] \
        if {'H', 'A', 'B'} <= set(core.columns) else core
    metrics = [m for m in METRIC_COLS if m in core.columns and m in abl.columns]
    if main.empty or not metrics:
        return pd.DataFrame(), pd.DataFrame()
    base = main[['group', 'seed', 'round'] + metrics].drop_duplicates(
        ['group', 'seed', 'round'])
    base = base.rename(columns={m: f'{m}_main' for m in metrics})
    merged = abl.merge(base, on=['group', 'seed', 'round'], how='left')
    rows = []
    for _, r in merged.iterrows():
        for m in metrics:
            if pd.isna(r.get(f'{m}_main')) or pd.isna(r.get(m)):
                continue
            rows.append(dict(ablation=r.get('ablation', 'unknown'),
                             group=r['group'], round=int(r['round']),
                             seed=int(r['seed']), metric=m,
                             value=float(r[m]), main=float(r[f'{m}_main']),
                             delta=float(r[m]) - float(r[f'{m}_main'])))
    detail = pd.DataFrame(rows)
    if detail.empty:
        return pd.DataFrame(), detail
    summary = detail.groupby(['ablation', 'group', 'round', 'metric'], dropna=False).agg(
        n=('delta', 'size'), mean_delta=('delta', 'mean'), sd_delta=('delta', 'std'),
        wins=('delta', lambda s: int((s > 0).sum())),
        losses=('delta', lambda s: int((s < 0).sum()))).reset_index()
    return summary, detail


def validation_rows() -> pd.DataFrame:
    rows = []
    for name in ('validation_pre.json', 'validation_post.json',
                 'verify_models_smoke.json'):
        d = _json(BASE / name)
        if not d:
            continue
        if isinstance(d.get('checks'), list):
            for c in d['checks']:
                rows.append(dict(source=name, check=c.get('check'),
                                 status=c.get('status'), detail=str(c.get('detail'))))
        elif isinstance(d.get('tasks'), list):
            for t in d['tasks']:
                rows.append(dict(source=name, check=t.get('task'),
                                 status=t.get('status'),
                                 detail='; '.join(t.get('issues', [])) or
                                 f"max_abs_diff={t.get('max_abs_diff')}"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ charts
def _finish(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    _plt().close(fig)


def _placeholder(path: Path, title: str, why: str = 'no actual metrics available'):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis('off')
    ax.text(0.5, 0.58, title, ha='center', va='center', fontsize=16, weight='bold')
    ax.text(0.5, 0.38, f'NOT_RUN: {why}', ha='center', va='center', fontsize=11,
            color='#b03030')
    _finish(fig, path)


def chart_bar(df, metric, path, title):
    plt = _plt()
    if df.empty or metric not in df.columns or df[metric].dropna().empty:
        return _placeholder(path, title)
    d = df.dropna(subset=[metric])
    g = d.groupby('config')[metric].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(g)), g.values, color='#3b6ea5')
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g.index, rotation=90, fontsize=7)
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_group_round(df, path):
    plt = _plt()
    if df.empty or 'auc' not in df.columns or df.auc.dropna().empty:
        return _placeholder(path, 'AUC by group and round')
    g = df.dropna(subset=['auc']).groupby(['group', 'round']).auc.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g.plot(kind='bar', ax=ax, color=['#3b6ea5', '#d08a2e'])
    ax.set_ylabel('AUC')
    ax.set_title('AUC by feedback group and round')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_seed_errorbar(df, path):
    plt = _plt()
    if df.empty or 'auc' not in df.columns or df.auc.dropna().empty:
        return _placeholder(path, 'Five-seed mean +/- SD (AUC)')
    d = df.dropna(subset=['auc'])
    g = d.groupby('config').auc.agg(['mean', 'std']).sort_values('mean', ascending=False)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.errorbar(range(len(g)), g['mean'], yerr=g['std'].fillna(0), fmt='o',
                capsize=3, color='#2f5d8a')
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g.index, rotation=90, fontsize=7)
    ax.set_ylabel('AUC (mean +/- SD)')
    ax.set_title('Five-seed mean +/- SD by configuration')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_paired(rows, path):
    plt = _plt()
    d = rows[(rows.pair == 'G2-G1') & (rows.metric == 'auc')] if not rows.empty else rows
    if d.empty:
        return _placeholder(path, 'Same-seed paired G2-G1 (AUC)')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(d['diff'], bins=20, color='#3b6ea5', edgecolor='white')
    ax.axvline(0, color='#b03030', linestyle='--')
    ax.set_xlabel('AUC(G2) - AUC(G1)')
    ax.set_ylabel('count')
    ax.set_title(f'Same-seed paired differences, G2-G1 (n={len(d)})')
    _finish(fig, path)


def chart_ablation(summary, path):
    plt = _plt()
    d = summary[(summary.metric == 'auc')] if not summary.empty else summary
    if d.empty:
        return _placeholder(path, 'Ablation delta (AUC)')
    g = d.groupby(['ablation', 'group']).mean_delta.mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    g.plot(kind='bar', ax=ax, color=['#3b6ea5', '#d08a2e'])
    ax.axhline(0, color='black', linewidth=.8)
    ax.set_ylabel('mean AUC delta vs main')
    ax.set_title('Ablation effect by group')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_feedback(fb, path):
    plt = _plt()
    if fb.empty or 'wrong_rate' not in fb.columns:
        return _placeholder(path, 'Feedback label quality')
    g = fb.groupby(['group', 'round']).wrong_rate.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g.plot(kind='bar', ax=ax, color=['#3b6ea5', '#d08a2e'])
    ax.set_ylabel('wrong-label rate')
    ax.set_title('Selected feedback label quality')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_cumulative(df, path):
    plt = _plt()
    if df.empty or 'n_train' not in df.columns or df.n_train.dropna().empty:
        return _placeholder(path, 'Cumulative training rows')
    d = df.dropna(subset=['n_train'])
    g = d.groupby(['group', 'round']).n_train.mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g.plot(kind='bar', ax=ax, color=['#3b6ea5', '#d08a2e'])
    ax.set_ylabel('n_train (14,400 base + feedback)')
    ax.set_title('Cumulative training rows by group and round')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_round_improvement(df, path):
    plt = _plt()
    if df.empty or 'auc' not in df.columns or df.auc.dropna().empty:
        return _placeholder(path, 'Round 1 vs round 2 AUC')
    g = df.dropna(subset=['auc']).groupby(['group', 'round']).auc.mean().unstack()
    g['delta_R2_minus_R1'] = g.get(2, 0) - g.get(1, 0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    g[['delta_R2_minus_R1']].plot(kind='bar', ax=ax, color='#4f8a5b', legend=False)
    ax.axhline(0, color='black', linewidth=.8)
    ax.set_ylabel('AUC delta (R2 - R1)')
    ax.set_title('Within-group round improvement')
    ax.grid(axis='y', alpha=.25)
    _finish(fig, path)


def chart_recall_fpr(df, path):
    plt = _plt()
    if df.empty or not {'recall', 'fpr'} <= set(df.columns) or df[['recall', 'fpr']].dropna().empty:
        return _placeholder(path, 'Recall vs FPR')
    d = df.dropna(subset=['recall', 'fpr'])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for grp, sub in d.groupby('group'):
        ax.scatter(sub.fpr, sub.recall, s=18, alpha=.65, label=grp)
    ax.set_xlabel('FPR')
    ax.set_ylabel('Recall')
    ax.set_title('Recall vs FPR by feedback group')
    ax.legend()
    ax.grid(alpha=.25)
    _finish(fig, path)


def chart_budget(df, path):
    plt = _plt()
    if df.empty or not {'budget_coverage', 'budget_precision'} <= set(df.columns) \
            or df[['budget_coverage', 'budget_precision']].dropna().empty:
        return _placeholder(path, 'Budget coverage vs precision')
    d = df.dropna(subset=['budget_coverage', 'budget_precision'])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for grp, sub in d.groupby('group'):
        ax.scatter(sub.budget_coverage, sub.budget_precision, s=18, alpha=.65, label=grp)
    ax.set_xlabel('budget coverage')
    ax.set_ylabel('budget precision')
    ax.set_title('Review-budget coverage vs precision')
    ax.legend()
    ax.grid(alpha=.25)
    _finish(fig, path)


def build_charts(metrics_all, abl_summary, paired, fb, out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    made = []
    specs = [
        ('01_auc_by_config.png', lambda p: chart_bar(metrics_all, 'auc', p, 'AUC by configuration')),
        ('02_ap_by_config.png', lambda p: chart_bar(metrics_all, 'ap', p, 'Average precision by configuration')),
        ('03_recall_by_config.png', lambda p: chart_bar(metrics_all, 'recall', p, 'Recall by configuration')),
        ('04_fpr_by_config.png', lambda p: chart_bar(metrics_all, 'fpr', p, 'FPR by configuration')),
        ('05_brier_by_config.png', lambda p: chart_bar(metrics_all, 'brier', p, 'Brier score by configuration')),
        ('06_budget_coverage_by_config.png', lambda p: chart_bar(metrics_all, 'budget_coverage', p, 'Budget coverage by configuration')),
        ('07_group_auc_by_round.png', lambda p: chart_group_round(metrics_all, p)),
        ('08_seed_mean_sd_auc.png', lambda p: chart_seed_errorbar(metrics_all, p)),
        ('09_paired_g2_minus_g1_auc.png', lambda p: chart_paired(paired, p)),
        ('10_ablation_delta_auc.png', lambda p: chart_ablation(abl_summary, p)),
        ('11_feedback_label_quality.png', lambda p: chart_feedback(fb, p)),
        ('12_cumulative_training_rows.png', lambda p: chart_cumulative(metrics_all, p)),
        ('13_round_improvement_auc.png', lambda p: chart_round_improvement(metrics_all, p)),
        ('14_recall_vs_fpr.png', lambda p: chart_recall_fpr(metrics_all, p)),
        ('15_budget_coverage_vs_precision.png', lambda p: chart_budget(metrics_all, p)),
    ]
    for name, fn in specs:
        p = out / name
        try:
            fn(p)
        except Exception as exc:
            _placeholder(p, name, f'{type(exc).__name__}: {exc}')
        made.append(str(p))
    return made


# ------------------------------------------------------------------ conclusions
def _num(x, nd=4):
    try:
        return f'{float(x):.{nd}f}'
    except Exception:
        return 'NOT_RUN'


def conclusion_texts(status: dict, metrics_all, cfg_stats, seed_sd, paired, abl_summary,
                     fb) -> tuple[str, str]:
    core_done, core_total = status['core_done'], status['core_expected']
    abl_done, abl_total = status['ablation_done'], status['ablation_expected']
    main = metrics_all[(metrics_all.get('H', np.nan) == 0.80) &
                       (metrics_all.get('A', np.nan) == 0.70) &
                       (metrics_all.get('B', np.nan) == 0.10)] \
        if not metrics_all.empty and {'H', 'A', 'B'} <= set(metrics_all.columns) \
        else pd.DataFrame()
    best = (metrics_all.dropna(subset=['auc']).sort_values('auc', ascending=False).head(1)
            if not metrics_all.empty and 'auc' in metrics_all.columns and
            not metrics_all.auc.dropna().empty else pd.DataFrame())
    cn = ['# Bank Continual Learning V2 — 中文结论', '',
          f"- 交付状态: **{status['research_status']}**",
          f"- 核心模型: {core_done}/{core_total}；消融模型: {abl_done}/{abl_total}",
          '']
    en = ['# Bank Continual Learning V2 — English Conclusions', '',
          f"- Delivery status: **{status['research_status']}**",
          f"- Core models: {core_done}/{core_total}; ablation models: {abl_done}/{abl_total}",
          '']
    if metrics_all.empty or 'auc' not in metrics_all.columns or metrics_all.auc.dropna().empty:
        cn.append('所有下游数值结论均为 NOT_RUN：当前磁盘上没有可用的完整指标结果。')
        en.append('All downstream numeric conclusions are NOT_RUN: no complete metrics '
                  'are available on disk.')
        return '\n'.join(cn) + '\n', '\n'.join(en) + '\n'
    if not main.empty:
        m = main.groupby('group').auc.mean()
        cn.append('## 主参数 80/70/10')
        en.append('## Main setting 80/70/10')
        for g in ('G1', 'G2', 'G3'):
            if g in m.index:
                cn.append(f'- {g} 平均 AUC: {_num(m[g])}')
                en.append(f'- {g} mean AUC: {_num(m[g])}')
    if not best.empty:
        b = best.iloc[0]
        cn.append(f"- 最高 AUC 配置: {b.get('config')} ({b.get('group')}, seed {b.get('seed')})，"
                  f"AUC={_num(b.get('auc'))}")
        en.append(f"- Best AUC configuration: {b.get('config')} ({b.get('group')}, "
                  f"seed {b.get('seed')}), AUC={_num(b.get('auc'))}")
    if not seed_sd.empty and 'auc_mean_sd' in seed_sd.columns:
        cn.append('\n## 五种子 Mean ± SD')
        en.append('\n## Five-seed Mean ± SD')
        for _, r in seed_sd.sort_values('auc_mean', ascending=False).head(10).iterrows():
            cn.append(f"- {r.get('config')} {r.get('group')} R{r.get('round')}: "
                      f"AUC {r.get('auc_mean_sd')}")
            en.append(f"- {r.get('config')} {r.get('group')} R{r.get('round')}: "
                      f"AUC {r.get('auc_mean_sd')}")
    if not paired.empty:
        cn.append('\n## 同 seed 配对比较')
        en.append('\n## Same-seed paired comparisons')
        for _, r in paired[paired.metric == 'auc'].iterrows():
            cn.append(f"- {r['pair']}: n={int(r['n'])}, mean diff={_num(r['mean_diff'])}, "
                      f"wins/losses/ties={int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])}")
            en.append(f"- {r['pair']}: n={int(r['n'])}, mean diff={_num(r['mean_diff'])}, "
                      f"wins/losses/ties={int(r['wins'])}/{int(r['losses'])}/{int(r['ties'])}")
    if not abl_summary.empty:
        d = abl_summary[abl_summary.metric == 'auc']
        cn.append('\n## 消融分析')
        en.append('\n## Ablation analysis')
        for _, r in d.iterrows():
            cn.append(f"- {r['ablation']} {r['group']} R{int(r['round'])}: "
                      f"ΔAUC={_num(r['mean_delta'])} (n={int(r['n'])})")
            en.append(f"- {r['ablation']} {r['group']} R{int(r['round'])}: "
                      f"delta AUC={_num(r['mean_delta'])} (n={int(r['n'])})")
    else:
        cn.append('\n## 消融分析\n- NOT_RUN: 尚无消融指标。')
        en.append('\n## Ablation analysis\n- NOT_RUN: no ablation metrics yet.')
    if not fb.empty and 'wrong_rate' in fb.columns:
        cn.append(f"\n## 反馈质量\n- 平均错误标签比例: {_num(fb.wrong_rate.mean())}")
        en.append(f"\n## Feedback quality\n- Mean wrong-label rate: {_num(fb.wrong_rate.mean())}")
    cn.append('\n> 所有数值均从实际结果文件读取，没有硬编码预期结果。')
    en.append('\n> All numbers are read from actual result files; no expected result is hard-coded.')
    return '\n'.join(cn) + '\n', '\n'.join(en) + '\n'


# ------------------------------------------------------------------ PPT
def make_pptx(path: Path, status: dict, metrics_all, seed_sd, abl_summary, charts):
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
    except Exception:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix('.NOT_RUN.txt').write_text(
            'NOT_RUN: python-pptx is not available.\n', encoding='utf-8')
        return False
    prs = Presentation()
    blank = prs.slide_layouts[6]

    def textbox(slide, text, left, top, width, height, size=18, bold=False):
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        return box

    slide = prs.slides.add_slide(blank)
    textbox(slide, 'Bank Continual Learning V2', 0.7, 1.5, 12, 1, 36, True)
    textbox(slide, f"Research delivery: {status['research_status']}", 0.7, 2.6, 12, 0.7, 22)
    textbox(slide, f"Core models {status['core_done']}/{status['core_expected']} | "
                   f"Ablation {status['ablation_done']}/{status['ablation_expected']}",
            0.7, 3.3, 12, 0.7, 18)

    slide = prs.slides.add_slide(blank)
    textbox(slide, 'Task completion', 0.6, 0.4, 12, 0.8, 28, True)
    textbox(slide, f"Core: {status['core_done']}/{status['core_expected']}\n"
                   f"Ablation: {status['ablation_done']}/{status['ablation_expected']}\n"
                   f"Full metrics file: {status['metrics_full']}\n"
                   f"Ablation metrics file: {status['metrics_ablation']}",
            0.8, 1.5, 11, 4, 20)

    if not metrics_all.empty and 'auc' in metrics_all.columns:
        slide = prs.slides.add_slide(blank)
        textbox(slide, 'Main metrics (actual results)', 0.6, 0.4, 12, 0.8, 28, True)
        main = metrics_all[(metrics_all.get('H', np.nan) == 0.80) &
                           (metrics_all.get('A', np.nan) == 0.70) &
                           (metrics_all.get('B', np.nan) == 0.10)]
        lines = []
        for g, grp in main.groupby('group'):
            lines.append(f"{g}: AUC={_num(grp.auc.mean())}, AP={_num(grp.ap.mean())}, "
                         f"Recall={_num(grp.recall.mean())}, FPR={_num(grp.fpr.mean())}")
        textbox(slide, '\n'.join(lines) or 'NOT_RUN', 0.8, 1.5, 11.5, 4, 16)

    if not seed_sd.empty and 'auc_mean' in seed_sd.columns:
        slide = prs.slides.add_slide(blank)
        textbox(slide, 'Five-seed mean +/- SD (top AUC)', 0.6, 0.4, 12, 0.8, 28, True)
        lines = []
        for _, r in seed_sd.sort_values('auc_mean', ascending=False).head(8).iterrows():
            lines.append(f"{r.get('config')} {r.get('group')} R{r.get('round')}: "
                         f"{r.get('auc_mean_sd')}")
        textbox(slide, '\n'.join(lines), 0.8, 1.5, 11.5, 4, 14)

    if not abl_summary.empty:
        slide = prs.slides.add_slide(blank)
        textbox(slide, 'Ablation analysis (AUC delta)', 0.6, 0.4, 12, 0.8, 28, True)
        d = abl_summary[abl_summary.metric == 'auc']
        lines = [f"{r['ablation']} {r['group']} R{int(r['round'])}: "
                 f"delta={_num(r['mean_delta'])}" for _, r in d.iterrows()]
        textbox(slide, '\n'.join(lines) or 'NOT_RUN', 0.8, 1.5, 11.5, 4, 14)

    for chart in charts[:2]:
        if Path(chart).exists():
            slide = prs.slides.add_slide(blank)
            textbox(slide, Path(chart).stem, 0.5, 0.2, 12, 0.6, 22, True)
            slide.shapes.add_picture(chart, Inches(0.6), Inches(1.0), width=Inches(11.5))

    slide = prs.slides.add_slide(blank)
    textbox(slide, 'Reproduce', 0.6, 0.4, 12, 0.8, 28, True)
    textbox(slide, 'python -B bcl_v2.py --smoke\n'
                   'python -B bcl_v2.py --main-only\n'
                   'python -B bcl_v2.py --full\n'
                   'python -B bcl_v2.py --ablation-only\n'
                   'python -B validate.py --pre\n'
                   'python -B validate.py --post\n'
                   'python -B verify_models.py --smoke\n'
                   'python -B export_results.py', 0.8, 1.5, 11.5, 4, 15)
    path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(path)
    return True


def ppt_key_data(status, metrics_all, seed_sd, paired, abl_summary, fb):
    main = metrics_all[(metrics_all.get('H', np.nan) == 0.80) &
                       (metrics_all.get('A', np.nan) == 0.70) &
                       (metrics_all.get('B', np.nan) == 0.10)] \
        if not metrics_all.empty and {'H', 'A', 'B'} <= set(metrics_all.columns) \
        else pd.DataFrame()
    group_means = ({g: float(v) for g, v in main.groupby('group').auc.mean().items()}
                   if not main.empty and 'auc' in main.columns else {})
    return dict(status=status, group_mean_auc=group_means,
                n_metric_rows=int(len(metrics_all)),
                n_seed_summary_rows=int(len(seed_sd)),
                n_paired_rows=int(len(paired)),
                n_ablation_rows=int(len(abl_summary)),
                mean_wrong_label_rate=(float(fb.wrong_rate.mean())
                                       if not fb.empty and 'wrong_rate' in fb.columns
                                       else None))


# ------------------------------------------------------------------ writer
def write_excel(path: Path, sheets: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, df in sheets.items():
            if df is None or df.empty:
                df = pd.DataFrame({'status': ['NOT_RUN'],
                                   'note': ['no actual rows available']})
            df.to_excel(writer, sheet_name=name[:31], index=False)


def _copy_tree(src: Path, dst: Path, report: list):
    if not src.exists():
        report.append(dict(source=str(src), target=str(dst), status='MISSING'))
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        report.append(dict(source=str(src), target=str(dst), status='COPIED'))
    except Exception as exc:
        report.append(dict(source=str(src), target=str(dst),
                           status=f'FAILED: {type(exc).__name__}: {exc}'))


def _copy_file(src: Path, dst: Path, report: list):
    if not src.exists():
        report.append(dict(source=str(src), target=str(dst), status='MISSING'))
        return
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        report.append(dict(source=str(src), target=str(dst), status='COPIED'))
    except Exception as exc:
        report.append(dict(source=str(src), target=str(dst),
                           status=f'FAILED: {type(exc).__name__}: {exc}'))


def _sha(path: Path) -> str:
    return B.C.sha(path)


def build_m3(status: dict, report: list) -> dict:
    for sub in ('00_README', '01_Base_Data', '02_Frozen_Agent_Records',
                '03_Feedback_Manifest', '04_Models', '05_Predictions',
                '06_Training_Code', '07_Reproduce', '08_Validation',
                '09_Experiment_Config', '10_Environment', '11_Package_Status'):
        (M3 / sub).mkdir(parents=True, exist_ok=True)

    # Base data (actual full CSVs) + manifest.
    data_manifest = []
    for ds in ('new_d1', 'new_d2', 'new_d3'):
        src = DATASETS / ds / 'm1'
        dst = M3 / '01_Base_Data' / ds / 'm1'
        _copy_tree(src / 'data', dst / 'data', report)
        _copy_file(src / 'history' / 'feature_provenance.csv',
                   dst / 'history' / 'feature_provenance.csv', report)
        _copy_file(src / 'decision_config_used.json',
                   dst / 'decision_config_used.json', report)
        for f in (dst / 'data').rglob('*.csv') if (dst / 'data').exists() else []:
            data_manifest.append(dict(dataset=ds, relative=str(f.relative_to(M3)),
                                      bytes=f.stat().st_size, sha256=_sha(f)))
    _dump(M3 / '01_Base_Data' / 'data_manifest.json', data_manifest)

    # Frozen V1 agent records.
    for name in ('D1_opt2_v1_score_results', 'D2_opt2_v1_score_results'):
        _copy_tree(AGENT_RUN / name, M3 / '02_Frozen_Agent_Records' / name, report)
    _copy_file(AGENT_RUN / 'D1_predictions.csv',
               M3 / '02_Frozen_Agent_Records' / 'D1_predictions.csv', report)
    _copy_file(AGENT_RUN / 'D2_predictions.csv',
               M3 / '02_Frozen_Agent_Records' / 'D2_predictions.csv', report)

    # Feedback manifests: per-model files stay with models; index + aggregate stats here.
    for f in RESULTS.glob('feedback_*'):
        _copy_file(f, M3 / '03_Feedback_Manifest' / f.name, report)
    index = []
    for t in B.task_specs('full') + B.task_specs('ablation-only'):
        d = MODELS / t['task']
        fm = d / 'feedback_manifest.csv'
        if fm.exists():
            index.append(dict(task=t['task'], ablation=t['ablation'] or 'core',
                              rows=len(pd.read_csv(fm)), sha256=_sha(fm),
                              relative=f'04_Models/{t["task"]}/feedback_manifest.csv'))
    _dump(M3 / '03_Feedback_Manifest' / 'feedback_manifest_index.json', index)

    # Complete models (booster + encoder + calibration + thresholds + predictions).
    model_index = []
    for t in B.task_specs('full') + B.task_specs('ablation-only'):
        d = MODELS / t['task']
        if not (d / 'COMPLETE.json').exists():
            continue
        _copy_tree(d, M3 / '04_Models' / t['task'], report)
        for f in d.glob('predictions_D*.csv'):
            _copy_file(f, M3 / '05_Predictions' / f'{t["task"]}_{f.name}', report)
        model_index.append(dict(task=t['task'], ablation=t['ablation'] or 'core',
                                group=t['group'], round=t['round'],
                                H=t['cfg']['H'], A=t['cfg']['A'], B=t['cfg']['B'],
                                seed=t['cfg']['seed'],
                                booster_sha=_sha(d / 'booster.txt')))
    _dump(M3 / '04_Models' / 'model_index.json', model_index)

    # Training code.
    for f in ('bcl_v2.py', 'feedback.py', 'validate.py', 'verify_models.py',
              'export_results.py'):
        _copy_file(BASE / f, M3 / '06_Training_Code' / f, report)
    _copy_file(ROOT / 'M5' / 'd_final_feedback' / 'df_common.py',
               M3 / '06_Training_Code' / 'd_final_feedback' / 'df_common.py', report)
    _copy_file(ROOT / 'M5' / 'd_final_feedback' / 'learn.py',
               M3 / '06_Training_Code' / 'd_final_feedback' / 'learn.py', report)
    _copy_file(ROOT / 'M3_v2_DELIVERY' / 'delivery.py',
               M3 / '06_Training_Code' / 'm3_delivery' / 'delivery.py', report)
    _copy_file(ROOT / 'M3_v2_DELIVERY' / 'feature_runtime.py',
               M3 / '06_Training_Code' / 'm3_delivery' / 'feature_runtime.py', report)

    _dump(M3 / '09_Experiment_Config' / 'config.json', dict(
        H=B.HS, A=B.AS, B=B.BS, seeds=B.SEEDS, main=B.MAIN,
        quality=dict(correct=B.Q_CORRECT, wrong=B.Q_WRONG),
        pass_availability=B.P_PASS, budget=B.BUDGET,
        base=dict(fit=14400, calibration=3600, validation=6000),
        groups=dict(G0='frozen D', G1='human feedback', G2='AI-assisted feedback',
                    G3='grey-zone oracle feedback'),
        task_inventory=dict(smoke=6, main_only=30, full=330,
                            ablation_only=60, export_only=0),
        status=status['m3_status']))

    _copy_file(BASE / 'validation_pre.json', M3 / '08_Validation' / 'validation_pre.json', report)
    _copy_file(BASE / 'validation_post.json', M3 / '08_Validation' / 'validation_post.json', report)
    _copy_file(BASE / 'verify_models_smoke.json',
               M3 / '08_Validation' / 'verify_models_smoke.json', report)

    (M3 / '10_Environment' / 'environment.txt').write_text(
        f'python={sys.version}\nplatform={platform.platform()}\n'
        f'numpy={np.__version__}\npandas={pd.__version__}\n', encoding='utf-8')

    reproduce = f"""# Reproduce

```powershell
python -B bcl_v2.py --smoke --dry-run
python -B bcl_v2.py --smoke
python -B bcl_v2.py --main-only --dry-run
python -B bcl_v2.py --main-only
python -B bcl_v2.py --full --dry-run
python -B bcl_v2.py --full
python -B bcl_v2.py --ablation-only --dry-run
python -B bcl_v2.py --ablation-only
python -B validate.py --pre
python -B validate.py --post
python -B verify_models.py --smoke
python -B export_results.py
```

No LightGBM retraining is performed by `export_results.py`; no API is called.
"""
    (M3 / '07_Reproduce' / 'REPRODUCE.md').write_text(reproduce, encoding='utf-8')
    (M3 / '00_README' / 'README.md').write_text(
        f"""# M3 Bank Continual Learning V2 Delivery ({status['m3_status']})

Fixed-screening-policy continual feedback learning on the frozen D model.

- Core models: {status['core_done']}/{status['core_expected']}
- Ablation models: {status['ablation_done']}/{status['ablation_expected']}
- Base data: 14,400 fit / 3,600 calibration / 6,000 validation; D1/D2/D3 test.
- Feedback: PASS availability 70%; human review; G1 human / G2 AI-assisted / G3 oracle.
- Quality control: 70% correct feedback accepted, 10% wrong feedback leaks.
- Package status is derived from COMPLETE.json files actually present on disk.

## Authoritative layout

`01_Base_Data` (full CSVs + SHA256 manifest), `02_Frozen_Agent_Records`,
`03_Feedback_Manifest` (stats, ledger, per-model index), `04_Models` (each task
contains booster, encoder, calibration, thresholds, config, feedback manifest,
predictions, metrics, COMPLETE), `05_Predictions`, `06_Training_Code`,
`07_Reproduce`, `08_Validation`, `09_Experiment_Config`, `10_Environment`,
`11_Package_Status`.

Directories from an earlier partial export may still be present; the layout above
is the authoritative one for this package.
""", encoding='utf-8')
    _dump(M3 / '11_Package_Status' / 'status.json', status)
    _dump(M3 / 'copy_report.json', report)
    return dict(models=len(model_index), data_files=len(data_manifest))


def build_research(status: dict, metrics_all, primary, cfg_stats, seed_sd, paired,
                   paired_sum, abl_summary, abl_detail, fb, inv, checks,
                   d2=None, fixed=None) -> dict:
    for sub in ('00_README', '01_Executive_Summary', '02_Data_Tables', '03_Excel',
                '04_Charts', '05_Slides', '06_Model_Inventory',
                '07_Feedback_Analysis', '08_Validation', '09_Reproduce', '10_Raw_Metrics'):
        (OWN / sub).mkdir(parents=True, exist_ok=True)

    tables = dict(metrics_all=metrics_all, metrics_primary=primary,
                  config_stats=cfg_stats,
                  seed_mean_sd=seed_sd, paired_summary=paired_sum,
                  paired_rows=paired, ablation_summary=abl_summary,
                  ablation_detail=abl_detail, feedback_stats=fb,
                  model_inventory=inv, validation_checks=checks,
                  d2_forward=(d2 if d2 is not None else pd.DataFrame()),
                  fixed_threshold=(fixed if fixed is not None else pd.DataFrame()))
    for name, d in tables.items():
        if d is not None and not d.empty:
            d.to_csv(OWN / '02_Data_Tables' / f'{name}.csv', index=False)

    for f in RESULTS.glob('*.csv'):
        _copy_file(f, OWN / '10_Raw_Metrics' / f.name, [])
    for f in ('validation_pre.json', 'validation_post.json', 'verify_models_smoke.json'):
        _copy_file(BASE / f, OWN / '08_Validation' / f, [])

    cfg27 = cfg_stats[cfg_stats['group'] == 'G2'] \
        if not cfg_stats.empty and 'group' in cfg_stats.columns else pd.DataFrame()
    cfg27_summary = config_27_summary(primary)
    sheets = {
        '00_README': pd.DataFrame([
            dict(item='status', value=status['research_status']),
            dict(item='core_models', value=f"{status['core_done']}/{status['core_expected']}"),
            dict(item='ablation_models', value=f"{status['ablation_done']}/{status['ablation_expected']}"),
            dict(item='note', value='All numbers read from actual result files.'),
        ]),
        '01_Model_Inventory': inv,
        '02_Metrics_All': metrics_all,
        '02b_Metrics_Primary': primary,
        '02c_D2_Forward': (d2 if d2 is not None else pd.DataFrame()),
        '02d_Fixed_Threshold': (fixed if fixed is not None else pd.DataFrame()),
        '03_Config_Stats': cfg_stats,
        '03b_27_Config_Stats': cfg27,
        '03c_27_Config_Summary': cfg27_summary,
        '04_Seed_Mean_SD': seed_sd,
        '05_Paired_Summary': paired_sum,
        '05b_Paired_Rows': paired,
        '06_Ablation_Summary': abl_summary,
        '06b_Ablation_Detail': abl_detail,
        '07_Feedback_Stats': fb,
        '08_Validation': checks,
    }
    excel = OWN / '03_Excel' / 'F5510_V2_Research_Data.xlsx'
    write_excel(excel, sheets)

    charts = build_charts(primary, abl_summary, paired, fb, OWN / '04_Charts')
    cn, en = conclusion_texts(status, primary, cfg_stats, seed_sd, paired_sum,
                              abl_summary, fb)
    (OWN / '01_Executive_Summary' / 'Conclusions_CN.md').write_text(cn, encoding='utf-8')
    (OWN / '01_Executive_Summary' / 'Conclusions_EN.md').write_text(en, encoding='utf-8')

    key = ppt_key_data(status, primary, seed_sd, paired, abl_summary, fb)
    _dump(OWN / '05_Slides' / 'PPT_Key_Data.json', key)
    pptx_ok = make_pptx(OWN / '05_Slides' / 'F5510_V2_Key_Data.pptx', status,
                        primary, seed_sd, abl_summary, charts)

    (OWN / '00_README' / 'README.md').write_text(
        f"""# F5510 Bank Continual Learning V2 Research Delivery ({status['research_status']})

- Excel workbook: `03_Excel/F5510_V2_Research_Data.xlsx`
- 27-config statistics and five-seed mean +/- SD: `02_Data_Tables/`
- Same-seed paired comparisons: `02_Data_Tables/paired_*.csv`
- Ablation analysis: `02_Data_Tables/ablation_*.csv`
- 15 chart types: `04_Charts/`
- Chinese/English conclusions: `01_Executive_Summary/`
- PPT key data: `05_Slides/` (PPT created: {pptx_ok})

PARTIAL/COMPLETE is derived from actual COMPLETE.json inventory:
core {status['core_done']}/{status['core_expected']}, ablation
{status['ablation_done']}/{status['ablation_expected']}.
""", encoding='utf-8')
    reproduce = """# Reproduce

```powershell
python -B bcl_v2.py --smoke --dry-run
python -B bcl_v2.py --main-only
python -B bcl_v2.py --full
python -B bcl_v2.py --ablation-only
python -B validate.py --pre
python -B validate.py --post
python -B verify_models.py --smoke
python -B export_results.py
```
"""
    (OWN / '09_Reproduce' / 'REPRODUCE.md').write_text(reproduce, encoding='utf-8')
    _dump(OWN / 'status.json', status)
    return dict(charts=len(charts), excel=str(excel), pptx=pptx_ok)


def _zip_dir(src: Path, dst: Path):
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in src.rglob('*'):
            if f.is_file():
                zf.write(f, f.relative_to(src))


def export_all(copy_heavy: bool = True) -> int:
    status = completion()
    report = []
    metrics = load_metrics()
    metrics_all = all_metrics(metrics)
    primary = pd.DataFrame()
    for key in ('full', 'main', 'smoke'):
        if key in metrics and not metrics[key].empty:
            primary = metrics[key]
            break
    fb = load_feedback_stats()
    inv = inventory(status)
    d2 = _read_csv(RESULTS / 'metrics_d2.csv')
    fixed = _read_csv(RESULTS / 'metrics_fixed.csv')
    cfg_stats = config_stats(primary)
    seed_sd = seed_summary(primary)
    paired = paired_rows(primary)
    paired_sum = paired_summary(paired)
    abl_summary, abl_detail = ablation_analysis(metrics.get('ablation', pd.DataFrame()),
                                                metrics.get('full', pd.DataFrame()))
    checks = validation_rows()

    if copy_heavy:
        m3_info = build_m3(status, report)
    else:
        for sub in ('00_README', '03_Feedback_Manifest', '04_Models',
                    '05_Predictions', '06_Training_Code', '07_Reproduce',
                    '08_Validation', '09_Experiment_Config', '10_Environment',
                    '11_Package_Status'):
            (M3 / sub).mkdir(parents=True, exist_ok=True)
        (M3 / '00_README' / 'README.md').write_text(
            f"# M3 V2 Delivery ({status['m3_status']})\n\nQuick export without "
            "base-data copy.\n", encoding='utf-8')
        _dump(M3 / '11_Package_Status' / 'status.json', status)
        m3_info = dict(models=0, data_files=0)
    research_info = build_research(status, metrics_all, primary, cfg_stats, seed_sd,
                                   paired, paired_sum, abl_summary, abl_detail, fb,
                                   inv, checks, d2=d2, fixed=fixed)
    for d, zip_path in ((M3, BASE / f'{M3_NAME}.zip'),
                        (OWN, BASE / f'{RESEARCH_NAME}.zip')):
        _zip_dir(d, zip_path)
    print(json.dumps(dict(status=status, m3=m3_info, research=research_info,
                          zips=[f'{M3_NAME}.zip', f'{RESEARCH_NAME}.zip']),
                     ensure_ascii=False, default=str))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--status', action='store_true',
                    help='print the actual PARTIAL/COMPLETE inventory only')
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(completion(), ensure_ascii=False, indent=2))
        return 0
    return export_all()


if __name__ == '__main__':
    sys.exit(main())
