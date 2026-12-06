"""Matched non-agent ML controls. Replace classifier in one place for team integration."""
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from .features import BASE_NUMERIC, BASE_CATEGORICAL, CONTEXT_NUMERIC, CONTEXT_CATEGORICAL, FORBIDDEN
from .evaluation import choose_threshold, metrics, repeat_summary
from .io import write_csv, write_json


class Encoder:
    """Training-only numeric medians and categorical vocabulary, explicit missing indicators."""
    def __init__(self, additional_context=False):
        self.numeric = BASE_NUMERIC + (CONTEXT_NUMERIC if additional_context else [])
        self.categorical = BASE_CATEGORICAL + (CONTEXT_CATEGORICAL if additional_context else [])
        assert not (set(self.numeric + self.categorical) & FORBIDDEN)
        self.vectorizer = DictVectorizer(sparse=False)

    def records(self, rows):
        records = []
        for row in rows:
            r = {}
            for key in self.numeric:
                value = row.get(key)
                r[key] = float(value) if value is not None else self.medians[key]
                r[key + '__missing'] = float(value is None)
            for key in self.categorical:
                r[key] = str(row.get(key)) if row.get(key) is not None else '__MISSING__'
            records.append(r)
        return records

    def fit_transform(self, rows):
        self.medians = {}
        for key in self.numeric:
            vals = [r[key] for r in rows if r.get(key) is not None]
            self.medians[key] = float(np.median(vals)) if vals else 0.0
        return self.vectorizer.fit_transform(self.records(rows))

    def transform(self, rows):
        return self.vectorizer.transform(self.records(rows))


def train_controls(initial, enriched, labels, config, output):
    output = Path(output)
    model_dir = output / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions, run_metrics, thresholds = [], [], []
    primary = {}
    for name, context in [('B', False), ('B_plus', True)]:
        rows = enriched if context else initial
        parts = {s: [r for r in rows if r['split'] == s] for s in ['train', 'validation', 'test']}
        enc = Encoder(context)
        x_train = enc.fit_transform(parts['train'])
        x_val, x_test = enc.transform(parts['validation']), enc.transform(parts['test'])
        y_train = np.array([labels[r['transaction_id']]['training_label'] for r in parts['train']])
        y_val = np.array([labels[r['transaction_id']]['training_label'] for r in parts['validation']])
        y_test = np.array([labels[r['transaction_id']]['is_fraud_synthetic'] for r in parts['test']])
        if len(set(y_train)) < 2:
            raise ValueError('训练集缺少欺诈样本；请增加样本量或生成率。')
        for idx, seed in enumerate(config['model_seeds']):
            print(f'  训练 {name}, seed={seed}', flush=True)
            # Same model family, hyperparameters, labels, split and threshold objective for B/B+.
            model = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=8,
                                           max_features=.8, class_weight='balanced_subsample',
                                           random_state=seed, n_jobs=1)
            start = time.perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
            val_scores = model.predict_proba(x_val)[:, 1]
            threshold, validation = choose_threshold(y_val, val_scores)
            start = time.perf_counter()
            scores = model.predict_proba(x_test)[:, 1]
            batch_ms = (time.perf_counter() - start) * 1000
            predicted = scores >= threshold
            result = metrics(y_test, predicted, scores)
            result.update(model=name, model_seed=seed, threshold=threshold, fit_seconds=fit_seconds,
                          prediction_batch_ms=batch_ms, validation_fpr=validation['fpr'])
            run_metrics.append(result)
            thresholds.append({'model': name, 'model_seed': seed, 'threshold': threshold,
                               'selection_split': 'validation', 'objective': 'max recall at validation FPR <= 0.05',
                               'validation_metrics': validation})
            for row, y, score, pred in zip(parts['test'], y_test, scores, predicted):
                predictions.append({'transaction_id': row['transaction_id'], 'account_id_hash': row['account_id_hash'],
                                    'model': name, 'model_seed': seed, 'dataset_seed': config['seed'], 'split': 'test',
                                    'y_true': int(y), 'score': float(score), 'threshold': threshold,
                                    'action': 'REVIEW' if pred else 'PASS'})
            if idx == 0:
                primary[name] = {'rows': parts['test'], 'scores': scores, 'predicted': predicted, 'metrics': result}
                joblib.dump({'encoder': enc, 'model': model, 'threshold': threshold,
                             'model_name': name, 'dataset_version': config['dataset_version'],
                             'feature_names': enc.numeric + enc.categorical}, model_dir / f'{name}.joblib')
                importance = sorted(zip(enc.vectorizer.get_feature_names_out(), model.feature_importances_), key=lambda x: -x[1])
                write_csv(output / f'feature_importance_{name}.csv', [{'feature': k, 'importance': float(v)} for k, v in importance])
    write_csv(output / 'ml_predictions.csv', predictions)
    write_csv(output / 'ml_run_metrics.csv', run_metrics)
    write_csv(output / 'model_seed_summary.csv', repeat_summary(run_metrics))
    write_json(output / 'validation_thresholds.json', thresholds)
    write_json(output / 'model_contract.json', {
        'classifier': 'sklearn RandomForestClassifier; provisional matched control, not team-final XGBoost/LightGBM',
        'B': BASE_NUMERIC + BASE_CATEGORICAL,
        'B_plus': BASE_NUMERIC + BASE_CATEGORICAL + CONTEXT_NUMERIC + CONTEXT_CATEGORICAL,
        'preprocessing_fit_split': 'train only', 'threshold_selection_split': 'validation only',
        'context_policy': 'B+ gets all defined additional evidence at enriched evidence time; B uses only base fields',
        'timing_scope': 'prediction_batch_ms measures offline matrix inference only; no E2E, Agent, tool latency or cost claims',
        'random_seed_summary_scope': 'training randomness on one fixed synthetic dataset; not independent dataset experiments'})
    return primary, run_metrics
