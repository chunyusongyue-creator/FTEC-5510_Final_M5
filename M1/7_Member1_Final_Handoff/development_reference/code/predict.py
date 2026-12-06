"""Load a local trusted B/B+ checkpoint and predict a feature JSON file."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    import joblib
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=str(ROOT.parent / 'results/models/B_plus.joblib'))
    parser.add_argument('--input', required=True, help='JSON object or list of feature objects, not raw transactions')
    args = parser.parse_args()
    # joblib/pickle files must come from this project or another trusted teammate.
    checkpoint = joblib.load(args.model)
    rows = json.loads(Path(args.input).read_text(encoding='utf-8'))
    rows = rows if isinstance(rows, list) else [rows]
    expected = checkpoint['feature_names']
    for row in rows:
        missing = [k for k in expected if k not in row]
        if missing:
            raise SystemExit(f'输入缺少字段（缺失值请显式填 null）：{missing}')
    x = checkpoint['encoder'].transform(rows)
    scores = checkpoint['model'].predict_proba(x)[:, 1]
    print(json.dumps([{'transaction_id': r.get('transaction_id'), 'score': float(s), 'threshold': checkpoint['threshold'],
                       'action': 'REVIEW' if s >= checkpoint['threshold'] else 'PASS'} for r, s in zip(rows, scores)], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
