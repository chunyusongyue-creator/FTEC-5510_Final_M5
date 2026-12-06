"""Metrics and account-cluster bootstrap; REVIEW is a referral, not fraud proof."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def from_counts(tp, fp, tn, fn):
    def divide(a, b):
        return float(a / b) if b else None
    return {'recall': divide(tp, tp + fn), 'fpr': divide(fp, fp + tn),
            'precision': divide(tp, tp + fp), 'f1': divide(2 * tp, 2 * tp + fp + fn),
            'review_rate': divide(tp + fp, tp + fp + tn + fn),
            'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn)}


def metrics(y, predicted, scores=None):
    y, predicted = np.asarray(y, dtype=int), np.asarray(predicted, dtype=int)
    result = from_counts(np.sum((y == 1) & (predicted == 1)), np.sum((y == 0) & (predicted == 1)),
                         np.sum((y == 0) & (predicted == 0)), np.sum((y == 1) & (predicted == 0)))
    result['n'] = len(y)
    result['fraud_count'] = int(y.sum())
    result['fraud_rate'] = float(y.mean()) if len(y) else None
    if scores is not None:
        result['roc_auc'] = float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None
        result['pr_auc'] = float(average_precision_score(y, scores)) if y.sum() else None
    return result


def choose_threshold(y, scores, max_fpr=.05):
    """Maximize validation recall subject to FPR <= budget. Test never enters this function."""
    if len(set(y)) != 2:
        raise ValueError('验证集必须同时含正常和欺诈样本；请增加样本量。')
    best = None
    for threshold in np.r_[np.linspace(0, 1, 501), 1.000001]:
        m = metrics(y, np.asarray(scores) >= threshold)
        if m['fpr'] <= max_fpr:
            rank = (m['recall'], m['precision'] or 0, -m['review_rate'], -threshold)
            if best is None or rank > best[0]:
                best = (rank, float(threshold), m)
    return best[1], best[2]


def cluster_bootstrap(y, predictions, account_ids, repetitions=1000, seed=5510):
    """Paired account resampling; same sampled accounts for all compared models."""
    y = np.asarray(y, dtype=int)
    accounts = sorted(set(account_ids))
    index = {a: i for i, a in enumerate(accounts)}
    groups = np.array([index[a] for a in account_ids])
    blocks = {}
    for name, predicted in predictions.items():
        p = np.asarray(predicted, dtype=int)
        block = np.zeros((len(accounts), 4), dtype=int)
        for j, mask in enumerate([(y == 1) & (p == 1), (y == 0) & (p == 1), (y == 0) & (p == 0), (y == 1) & (p == 0)]):
            np.add.at(block[:, j], groups[mask], 1)
        blocks[name] = block
    tracked = ['recall', 'fpr', 'precision', 'f1', 'review_rate']
    samples = {name: {k: [] for k in tracked} for name in predictions}
    paired = {k: [] for k in tracked}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        draw = rng.integers(0, len(accounts), size=len(accounts))
        current = {}
        for name, block in blocks.items():
            current[name] = from_counts(*block[draw].sum(axis=0))
            for key in tracked:
                if current[name][key] is not None:
                    samples[name][key].append(current[name][key])
        if 'B' in current and 'B_plus' in current:
            for key in tracked:
                if current['B'][key] is not None and current['B_plus'][key] is not None:
                    paired[key].append(current['B_plus'][key] - current['B'][key])

    def interval(values):
        return {'low': float(np.quantile(values, .025)), 'high': float(np.quantile(values, .975)), 'valid_repetitions': len(values)} if values else {'low': None, 'high': None, 'valid_repetitions': 0}
    return {'method': 'paired account-cluster percentile bootstrap', 'repetitions': repetitions,
            'account_clusters': len(accounts), 'seed': seed,
            'scope': 'fixed generated test set and first model seed; no claim about real banks or generator uncertainty',
            'models': {name: {k: interval(v) for k, v in values.items()} for name, values in samples.items()},
            'B_plus_minus_B': {k: interval(v) for k, v in paired.items()}}


def repeat_summary(rows, group_key='model'):
    from scipy.stats import t
    result = []
    for model in sorted({r[group_key] for r in rows}):
        subset = [r for r in rows if r[group_key] == model]
        for key in ['recall', 'fpr', 'precision', 'f1', 'review_rate', 'pr_auc', 'roc_auc']:
            values = [r[key] for r in subset if r.get(key) is not None]
            if not values:
                continue
            n = len(values)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if n > 1 else None
            margin = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
            result.append({'model': model, 'metric': key, 'runs': n, 'mean': mean,
                           'sample_sd': sd, 'mean_ci_low': mean - margin if margin is not None else None,
                           'mean_ci_high': mean + margin if margin is not None else None})
    return result
