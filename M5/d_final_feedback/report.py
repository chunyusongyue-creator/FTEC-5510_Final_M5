"""report: Excel + short RESULT.md from saved stage outputs (no API, no training)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import df_common as C  # noqa: E402


def sheet(wb, name, df):
    w = wb.create_sheet(name)
    w.append(list(df.columns))
    for row in df.itertuples(index=False):
        w.append(list(row))
    w.freeze_panes = 'A2'
    for c in w[1]:
        c.fill = PatternFill('solid', fgColor='17365D')
        c.font = Font(bold=True, color='FFFFFF')
        c.alignment = Alignment(wrap_text=True)
    for j, col in enumerate(df.columns, 1):
        w.column_dimensions[get_column_letter(j)].width = max(12, min(26, len(str(col)) + 4))
    return w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', default='d_final_1001')
    a = ap.parse_args(argv)
    out = C.run_dir(a.run_id)
    rd = lambda n: pd.read_csv(out / n) if (out / n).exists() else pd.DataFrame()
    agent = rd('agent_compare.csv')
    human = rd('human_simulation.csv')
    cond = rd('conditional_probability_stats.csv')
    samp = rd('feedback_sampling_summary.csv')
    models = rd('model_metrics.csv')
    wb = Workbook()
    wb.remove(wb.active)
    sheet(wb, 'Config', pd.DataFrame([{'key': k, 'value': json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                                      for k, v in C.readj(out / 'config.json').items()]))
    if len(agent):
        sheet(wb, 'V0_V1_compare', agent)
        sheet(wb, 'Token_cost', agent[['version', 'calls', 'tools', 'failure', 'latency_mean', 'latency_p50', 'latency_p95']])
    if len(human):
        h = human.copy()
        for arm in ('initial_human_label', 'assisted_human_label'):
            gt = h.ground_truth
            pred = h[arm]
            h[f'{arm}_correct'] = pred == gt
        sheet(wb, 'Human_compare', pd.DataFrame([
            dict(arm='human', accuracy=float(h.initial_human_label_correct.mean()),
                 recall=float(h[h.ground_truth == 'FRAUD'].initial_human_label_correct.mean()),
                 corrected=int(h.ai_corrected_human.sum()), induced=int(h.ai_induced_error.sum())),
            dict(arm='ai_assisted', accuracy=float(h.assisted_human_label_correct.mean()),
                 recall=float(h[h.ground_truth == 'FRAUD'].assisted_human_label_correct.mean()),
                 corrected=int(h.ai_corrected_human.sum()), induced=int(h.ai_induced_error.sum()))]))
    if len(cond):
        sheet(wb, 'Conditional_prob', cond)
    if len(samp):
        sheet(wb, 'Sampling', samp)
    if len(models):
        sheet(wb, 'Models_14', models)
        sheet(wb, 'Ratio_ablation', models[~models.model.isin(['Original', 'G0'])])
        sheet(wb, 'Fixed_vs_recal', models[['model', 'fixed_T', 'auc', 'nonpass_recall', 'normal_nonpass']])
    sheet(wb, 'Limits', pd.DataFrame([{'note': 'Simulated reviewers, not real bank staff.'},
                                      {'note': 'D2 was previously used for diagnostics; this is a staged check, D4 is the final holdout.'},
                                      {'note': 'No LLM in learn/report; only investigate calls the API.'}]))
    wb.save(out / 'Feedback_Final.xlsx')
    best = models.sort_values('nonpass_recall', ascending=False).head(3) if len(models) else pd.DataFrame()
    md = [f'# D feedback run {a.run_id}', '',
          f'Candidates: {C.readj(out / "config.json")["budget"]["tasks"] // 2}; ratios {list(C.RATIOS)}; main 70%.', '']
    if len(models):
        for _, r in best.iterrows():
            md.append(f"- best non-PASS recall: {r.model} (recall {r.nonpass_recall:.4f}, normal non-PASS {r.normal_nonpass:.4f})")
    md += ['', 'Simulated human labels; GT used only for simulation/Oracle/evaluation. No deployment change.']
    (out / 'RESULT.md').write_text('\n'.join(md), encoding='utf-8')
    print(json.dumps({'excel': str(out / 'Feedback_Final.xlsx'), 'models': len(models)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
