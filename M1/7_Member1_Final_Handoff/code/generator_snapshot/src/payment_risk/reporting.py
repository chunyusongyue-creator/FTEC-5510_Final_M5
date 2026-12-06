"""Export plots, plain-language findings, and reproducibility metadata."""
from pathlib import Path
import os
from collections import defaultdict
from .io import ROOT, write_csv, write_json
from .evaluation import metrics


def figures(output, initial, labels, primary, rule_metrics):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(output) / 'figures'
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    names = ['Rules initial', 'Rules enriched', 'ML B', 'ML B+']
    values = [rule_metrics['A_initial'], rule_metrics['A_enriched'], primary['B']['metrics'], primary['B_plus']['metrics']]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, key, title in zip(axes, ['recall', 'fpr', 'review_rate'], ['Fraud referral recall', 'Benign referral rate (FPR)', 'Review rate']):
        ax.bar(names, [m[key] or 0 for m in values], color=['#63788a', '#9baab4', '#3276ae', '#de9438'])
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', labelrotation=25)
    fig.suptitle('Synthetic test set; first model seed; different evidence stages')
    fig.savefig(directory / 'baseline_comparison.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    for name, color in [('B', '#3276ae'), ('B_plus', '#de9438')]:
        rows, pred = primary[name]['rows'], primary[name]['predicted']
        vals, counts = [], []
        for scene in [f'S{i}' for i in range(1, 9)]:
            idx = [i for i, r in enumerate(rows) if labels[r['transaction_id']]['scenario_truth'] == scene and labels[r['transaction_id']]['is_fraud_synthetic']]
            vals.append(sum(pred[i] for i in idx) / len(idx) if idx else 0)
            counts.append(len(idx))
        ax.plot(range(1, 9), vals, marker='o', label=name, color=color)
    ax.set_xticks(range(1, 9), [f'S{i}\n(n={n})' for i, n in enumerate(counts, 1)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Fraud referral recall')
    ax.set_title('Scenario results: small positive counts imply wide uncertainty')
    ax.legend()
    fig.savefig(directory / 'scenario_recall.png', dpi=160)
    plt.close(fig)


def write_results(output, initial, labels, primary, rule_metrics, confidence, config, quality):
    output = Path(output)
    combined = [{'model': name, **m} for name, m in rule_metrics.items()]
    combined += [{'model': name, **value['metrics']} for name, value in primary.items()]
    # All rows use a common schema for easy Excel viewing.
    keys = sorted(set().union(*(r.keys() for r in combined)))
    write_csv(output / 'baseline_comparison.csv', [{k: r.get(k) for k in keys} for r in combined])
    scenario_rows = []
    for name, value in primary.items():
        for scene in ['NONE'] + [f'S{i}' for i in range(1, 9)]:
            idx = [i for i, r in enumerate(value['rows']) if labels[r['transaction_id']]['scenario_truth'] == scene]
            if not idx:
                continue
            y = [labels[value['rows'][i]['transaction_id']]['is_fraud_synthetic'] for i in idx]
            m = metrics(y, [value['predicted'][i] for i in idx])
            scenario_rows.append({'model': name, 'scenario': scene, **m})
    write_csv(output / 'scenario_error_analysis.csv', scenario_rows)
    examples = []
    for name, value in primary.items():
        quota = defaultdict(int)
        for row, pred in zip(value['rows'], value['predicted']):
            label = labels[row['transaction_id']]
            truth = label['is_fraud_synthetic']
            error = 'FN' if truth and not pred else 'FP' if not truth and pred else None
            if error and quota[(error, label['scenario_truth'])] < 3:
                quota[(error, label['scenario_truth'])] += 1
                examples.append({'model': name, 'error': error, 'scenario': label['scenario_truth'], 'transaction_id': row['transaction_id'],
                                 'is_fraud_synthetic': truth, 'benign_context': label['benign_context'],
                                 'amount': row['amount'], 'amount_vs_customer_median': row['amount_vs_customer_median'],
                                 'history_txn_count': row['history_txn_count'], 'is_first_payee': row['is_first_payee'],
                                 'customer_contact_context': row['customer_contact_context']})
    write_csv(output / 'error_examples.csv', examples)

    def pct(x):
        return f'{x:.2%}' if x is not None else 'N/A'
    lines = ['# Member 1 实际运行结果', '',
             '本报告来自随附程序的真实离线运行。数据是合成数据，结果不能解释为银行真实欺诈识别能力。', '',
             f"配置：seed={config['seed']}；{len(initial)} 笔待评分交易；{config['accounts']} 个账户；目标欺诈比例={config['fraud_rate']:.1%}。", '',
             '## 首个模型种子的测试结果', '',
             '| 方法 | 欺诈转调查召回率 | 正常交易误送调查率 | 调查比例 | Precision | PR-AUC |',
             '|---|---:|---:|---:|---:|---:|']
    for row in combined:
        lines.append(f"| {row['model']} | {pct(row['recall'])} | {pct(row['fpr'])} | {pct(row['review_rate'])} | {pct(row['precision'])} | {row.get('pr_auc', 0):.4f} |")
    lines += ['', 'REVIEW 是调查动作，不代表已确认欺诈。这里的正类预测表示“送去调查”；PR-AUC 是 average precision。', '',
              'A_initial 使用初始时刻可得的全部规则字段；A_enriched 另有延迟客户回应，是上下文可用性对照。',
              'B 仅使用基础特征；B_plus 在同一随机森林上加入全部约定上下文。B_plus 有额外证据，不能把它与 B 的差异解释为 Agent 推理收益。',
              '随机森林是可运行的临时配对对照。对接 Member 3 后须同时替换 B/B+ 为团队最终 XGBoost/LightGBM，统一预处理、调参预算、校准和路由协议。', '',
              '## 统计解释', '',
              f"每个 ML 方法用 {len(config['model_seeds'])} 个模型随机种子重复训练；model_seed_summary.csv 给出均值、样本标准差和 t 分布均值区间。",
              '这些重复使用同一份数据，只描述训练随机性。run_project.py repeat 另提供独立数据生成种子实验。',
              f"bootstrap_confidence.json 使用 {config['bootstrap_repetitions']} 次账户分组重抽样，给出首个模型种子下指标及 B+−B 差值的 95% 区间。",
              '按账户一起抽样，是因为同一账户多笔支付并不独立；B/B+ 使用相同重抽样账户，保留配对关系。', '',
              '| B+ − B 指标 | 95% 区间 |', '|---|---:|']
    for key, v in confidence['B_plus_minus_B'].items():
        lines.append(f"| {key} | [{pct(v['low'])}, {pct(v['high'])}] |")
    lines += ['', '## 阅读结果时需要注意', '',
              '- 阈值只根据验证集选取，目标是在验证集 FPR≤5% 时尽量提高召回；测试集 FPR 不保证仍低于5%。',
              '- 规则沿用30分 REVIEW 阈值，ML使用验证集阈值，因此当前表不是等审核预算下的最终优劣排名。',
              '- 各场景测试正例数量有限；请结合 scenario_distribution.csv 阅读，不能只比较百分数。',
              '- S5等场景的欺诈和合法资金归集具有刻意重叠的可观测信息，不保证任何方法能分清所有样本。',
              '- Hard Controls 默认关闭；没有启用自动拒绝，因此本版不声称完成最终 DECLINE/误拒评估。',
              '- 没有运行 Agent、外部 API 或全组流水线；未测量正式 E2E/P95/P99、吞吐量和成本。',
              '- mean_ci_* 是跨运行均值区间，bootstrap区间是测试账户抽样不确定性，两者含义不同。',
              '- 置信区间可能不稳定；增加独立数据生成种子和样本量后再做正式结论。', '',
              '## 数据质量', '', f"自动检查 {'全部通过' if quality['all_passed'] else '未通过'}。详见 DATA_QUALITY_REPORT.md。", '',
              '## 后续交接', '',
              'Member 2 审核 docs/设计口径与待确认问题.md；Member 3 接入基础特征和相同切分；Member 5 接入工具、上下文及正式实验日志；Member 6 使用场景错误样本解释业务影响。']
    (output / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    figures(output, initial, labels, primary, rule_metrics)
