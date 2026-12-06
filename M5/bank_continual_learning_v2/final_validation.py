"""Aggregate final acceptance facts into FINAL_VALIDATION.json.

Reads the actual caches, corrected metrics, validation reports and final zips.
No training, no re-scoring, no manual status injection.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
M3_ZIP = ROOT / 'M5/official_results/official_1001/M3_DELIVERY/M3_Complete_ML_Delivery_V2.zip'
RES_ZIP = BASE / 'F5510_Bank_Continual_Learning_V2_Research_Results.zip'
MODELS = BASE / 'models'
RESULTS = BASE / 'results'


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _zip_names(path):
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def main() -> int:
    import bcl_v2 as B
    core = B.task_specs('full')
    abl = B.task_specs('ablation-only')
    g1 = B.task_specs('g1-only')
    complete = {t['task'] for t in core + abl
                if (MODELS / t['task'] / 'COMPLETE.json').exists()}
    g1_done = sum(1 for t in g1 if t['task'] in complete)
    g2_done = sum(1 for t in core if t['group'] == 'g2' and t['task'] in complete)
    g3_done = sum(1 for t in core if t['group'] == 'g3' and t['task'] in complete)
    abl_done = sum(1 for t in abl if t['task'] in complete)
    core_done = sum(1 for t in core if t['task'] in complete)

    full_log = _json(RESULTS / 'tasks_full.json') if (RESULTS / 'tasks_full.json').exists() else {}
    abl_log = _json(RESULTS / 'tasks_ablation.json') if (RESULTS / 'tasks_ablation.json').exists() else {}
    smoke_log = _json(RESULTS / 'tasks_smoke.json') if (RESULTS / 'tasks_smoke.json').exists() else {}
    g1_log = _json(RESULTS / 'tasks_g1.json') if (RESULTS / 'tasks_g1.json').exists() else {}
    trained_tasks, reused_tasks = set(), set()
    for log in (full_log, abl_log, smoke_log, g1_log):
        for item in log.get('log', []):
            if item.get('reused'):
                reused_tasks.add(item['task'])
            else:
                trained_tasks.add(item['task'])
    trained, reused = len(trained_tasks), len(reused_tasks)

    rec = _json(RESULTS / 'recompute_report.json') if (RESULTS / 'recompute_report.json').exists() else {}
    post = _json(BASE / 'validation_post.json') if (BASE / 'validation_post.json').exists() else {}
    vg1 = _json(BASE / 'verify_models_g1.json') if (BASE / 'verify_models_g1.json').exists() else {}
    vsm = _json(BASE / 'verify_models_smoke.json') if (BASE / 'verify_models_smoke.json').exists() else {}

    checks = []
    def ck(name, ok, detail=None):
        checks.append(dict(check=name, status='PASS' if ok else 'FAIL', detail=detail))
        return ok

    ck('390/390 logical models complete', len(complete) == 390,
       dict(complete=len(complete), expected=390))
    ck('G1 30/30', g1_done == 30, g1_done)
    ck('G2 270/270', g2_done == 270, g2_done)
    ck('G3 30/30', g3_done == 30, g3_done)
    ck('ablation 60/60', abl_done == 60, abl_done)
    ck('recoputed 390 tasks', int(rec.get('tasks_recomputed', -1)) == 390,
       rec.get('tasks_recomputed'))
    ck('budget after = 715 for all applicable',
       int(rec.get('new_budget_n', {}).get('n_not_715', -1)) == 0,
       rec.get('new_budget_n'))
    ck('independent budget checks 390',
       int(rec.get('independent_budget_checks', -1)) == 390,
       rec.get('independent_budget_checks'))
    ck('post validation PASS', post.get('status') == 'PASS',
       {k: post.get(k) for k in ('passed', 'failed', 'not_run', 'total')})
    ck('G1 reload verification PASS',
       vg1.get('status') == 'PASS' and vg1.get('passed') == 30,
       {k: vg1.get(k) for k in ('passed', 'failed', 'not_run', 'max_numeric_difference')})
    ck('smoke reload verification PASS',
       vsm.get('status') == 'PASS' and vsm.get('passed') == 6,
       {k: vsm.get(k) for k in ('passed', 'failed', 'not_run', 'max_numeric_difference')})

    m3_ok = M3_ZIP.exists()
    res_ok = RES_ZIP.exists()
    m3_test = None
    res_test = None
    if m3_ok:
        with zipfile.ZipFile(M3_ZIP) as z:
            m3_test = z.testzip()
    if res_ok:
        with zipfile.ZipFile(RES_ZIP) as z:
            res_test = z.testzip()
    ck('M3 zip exists and is readable', m3_ok and m3_test is None,
       dict(size=M3_ZIP.stat().st_size if m3_ok else None, testzip=m3_test))
    ck('research zip exists and is readable', res_ok and res_test is None,
       dict(size=RES_ZIP.stat().st_size if res_ok else None, testzip=res_test))

    m3_g1 = None
    research_g1_max_diff = None
    m3_g1_count = 0
    if m3_ok:
        with zipfile.ZipFile(M3_ZIP) as z:
            gv = json.loads(z.read('G1_Traditional_Bank_Continual_Learning/'
                                   '12_Validation/G1_Validation.json'))
            m3_g1 = gv.get('status')
            xl = pd.read_excel(io.BytesIO(z.read(
                'G1_Traditional_Bank_Continual_Learning/08_Evaluation/'
                'G1_Traditional_ML_Results.xlsx')), sheet_name='G1_R1_Results')
            m3_g1_count = len(xl)
            xl = xl[xl.threshold_mode == 'recalibrated_G1'] if 'threshold_mode' in xl else xl
            mg = pd.read_csv(RESULTS / 'metrics_g1.csv')
            mg = mg[mg['round'] == 1]
            cols = [c for c in ('auc', 'ap', 'brier', 'recall', 'fpr',
                                'budget_coverage') if c in xl and c in mg]
            a = xl.set_index('task')[cols].sort_index()
            b = mg.set_index('task')[cols].sort_index()
            research_g1_max_diff = float((a - b).abs().max().max())
    ck('M3 G1 status COMPLETE', m3_g1 == 'COMPLETE', m3_g1)
    ck('M3/research G1 metrics identical', research_g1_max_diff is not None and
       research_g1_max_diff < 1e-12, research_g1_max_diff)
    ck('M3 G1 30 result rows', m3_g1_count == 30, m3_g1_count)
    if m3_ok:
        with zipfile.ZipFile(M3_ZIP) as z:
            r1 = pd.read_excel(io.BytesIO(z.read(
                'G1_Traditional_Bank_Continual_Learning/08_Evaluation/'
                'G1_Traditional_ML_Results.xlsx')), sheet_name='G1_R1_Results')
            r2 = pd.read_excel(io.BytesIO(z.read(
                'G1_Traditional_Bank_Continual_Learning/08_Evaluation/'
                'G1_Traditional_ML_Results.xlsx')), sheet_name='G1_R2_Results')
            r1 = r1[r1.threshold_mode == 'recalibrated_G1']
            r2 = r2[r2.threshold_mode == 'recalibrated_G1']
            ck('M3 G1 budget_n=715 in R1/R2',
               bool((r1.budget_n == 715).all() and (r2.budget_n == 715).all()),
               dict(r1_min=int(r1.budget_n.min()), r1_max=int(r1.budget_n.max()),
                    r2_min=int(r2.budget_n.min()), r2_max=int(r2.budget_n.max())))
    else:
        ck('M3 G1 budget_n=715 in R1/R2', False, 'M3 zip missing')

    if m3_ok:
        with zipfile.ZipFile(M3_ZIP) as z:
            booster_ok = booster_total = pred_ok = pred_total = 0
            cal_ok = cal_total = 0
            for n in z.namelist():
                if n.startswith('G1_Traditional_Bank_Continual_Learning/05_Models/') \
                        and n.endswith('/booster.txt'):
                    task = n.split('/')[2]
                    booster_total += 1
                    sh = hashlib.sha256((MODELS / task / 'booster.txt').read_bytes()).hexdigest()
                    if hashlib.sha256(z.read(n)).hexdigest() == sh:
                        booster_ok += 1
                if n.startswith('G1_Traditional_Bank_Continual_Learning/07_Predictions/') \
                        and n.endswith('.csv'):
                    pred_total += 1
                    fn = n.split('/')[-1]
                    task, kind = fn.rsplit('_', 1)
                    kind = kind.replace('.csv', '')
                    sh = hashlib.sha256(
                        (MODELS / task / f'predictions_{kind}.csv').read_bytes()).hexdigest()
                    if hashlib.sha256(z.read(n)).hexdigest() == sh:
                        pred_ok += 1
                if n.startswith('G1_Traditional_Bank_Continual_Learning/'
                                '06_Calibration_Thresholds/') and n.endswith('.json'):
                    cal_total += 1
                    fn = n.split('/')[-1]
                    task, kind = fn.rsplit('_', 1)
                    kind = kind.replace('.json', '')
                    sh = hashlib.sha256((MODELS / task / f'{kind}.json').read_bytes()).hexdigest()
                    if hashlib.sha256(z.read(n)).hexdigest() == sh:
                        cal_ok += 1
            ck('M3 G1 booster hashes 30/30', booster_ok == 30 and booster_total == 30,
               dict(ok=booster_ok, total=booster_total))
            ck('M3 G1 prediction hashes 45/45', pred_ok == 45 and pred_total == 45,
               dict(ok=pred_ok, total=pred_total))
            ck('M3 G1 encoder/calibration/threshold hashes 90/90',
               cal_ok == 90 and cal_total == 90, dict(ok=cal_ok, total=cal_total))
    else:
        ck('M3 G1 booster hashes 30/30', False, 'M3 zip missing')
        ck('M3 G1 prediction hashes 45/45', False, 'M3 zip missing')
        ck('M3 G1 encoder/calibration/threshold hashes 90/90', False, 'M3 zip missing')

    research_status = None
    charts = 0
    sheets = 0
    ppt = False
    if res_ok:
        with zipfile.ZipFile(RES_ZIP) as z:
            names = z.namelist()
            charts = sum(1 for n in names if n.startswith('04_Charts/') and
                         n.lower().endswith('.png'))
            sheets = len(pd.ExcelFile(io.BytesIO(z.read(
                '03_Excel/F5510_V2_Research_Data.xlsx'))).sheet_names)
            ppt = '05_Slides/F5510_V2_Key_Data.pptx' in names
            research_status = json.loads(z.read('status.json')).get('research_status')
    ck('research status COMPLETE', research_status == 'COMPLETE', research_status)
    ck('research 15 charts', charts == 15, charts)
    ck('research Excel sheets >= 15', sheets >= 15, sheets)
    ck('research PPT present', ppt, ppt)
    ck('research D2 195 rows and fixed 390 rows',
       (RESULTS / 'metrics_d2.csv').exists() and
       len(pd.read_csv(RESULTS / 'metrics_d2.csv')) == 195 and
       (RESULTS / 'metrics_fixed.csv').exists() and
       len(pd.read_csv(RESULTS / 'metrics_fixed.csv')) == 390)
    mf = pd.read_csv(RESULTS / 'metrics_full.csv')
    ma = pd.read_csv(RESULTS / 'metrics_ablation.csv')
    ck('research 330 core + 60 ablation metrics',
       len(mf) == 330 and len(ma) == 60, dict(full=len(mf), ablation=len(ma)))
    ck('research metrics all budget_n=715',
       bool((mf.budget_n == 715).all() and (ma.budget_n == 715).all()),
       dict(full_min=int(mf.budget_n.min()), full_max=int(mf.budget_n.max()),
            abl_min=int(ma.budget_n.min()), abl_max=int(ma.budget_n.max())))
    if res_ok:
        with zipfile.ZipFile(RES_ZIP) as z:
            cn = z.read('01_Executive_Summary/Conclusions_CN.md').decode('utf-8')
            en = z.read('01_Executive_Summary/Conclusions_EN.md').decode('utf-8')
            ck('research conclusions contain no NOT_RUN',
               'NOT_RUN' not in cn and 'NOT_RUN' not in en)
            xls = pd.ExcelFile(io.BytesIO(z.read('03_Excel/F5510_V2_Research_Data.xlsx')))
            ck('research Excel has D2 and fixed-threshold sheets',
               '02c_D2_Forward' in xls.sheet_names and
               '02d_Fixed_Threshold' in xls.sheet_names, xls.sheet_names)
    else:
        ck('research conclusions contain no NOT_RUN', False, 'zip missing')
        ck('research Excel has D2 and fixed-threshold sheets', False, 'zip missing')

    m3_original_ok = None
    if m3_ok:
        with zipfile.ZipFile(M3_ZIP) as z:
            man = json.loads(z.read('M3_Complete_ML_Delivery_V2_MANIFEST.json'))
            m3_original_ok = sum(
                1 for n, h in man.get('original_entry_sha256', {}).items()
                if hashlib.sha256(z.read(n)).hexdigest() == h)
            m3_original_total = len(man.get('original_entry_sha256', {}))
    else:
        m3_original_total = 0
    ck('original M3 56 entries preserved', m3_original_ok == 56,
       dict(matched=m3_original_ok, total=m3_original_total))

    passed = sum(1 for c in checks if c['status'] == 'PASS')
    failed = sum(1 for c in checks if c['status'] == 'FAIL')
    all_ok = failed == 0 and len(complete) == 390
    out = dict(
        generated_at=datetime.now().isoformat(timespec='seconds'),
        status='COMPLETE' if all_ok else 'PARTIAL',
        counts=dict(g1=g1_done, g2=g2_done, g3=g3_done,
                    core=core_done, ablation=abl_done,
                    logical_total=len(complete), expected_total=390),
        training=dict(trained=trained, reused=reused,
                      full_log=dict(trained=full_log.get('trained'),
                                    reused=full_log.get('reused'),
                                    tasks=full_log.get('tasks')),
                      ablation_log=dict(trained=abl_log.get('trained'),
                                        reused=abl_log.get('reused'),
                                        tasks=abl_log.get('tasks')),
                      smoke_log=dict(trained=smoke_log.get('trained'),
                                     reused=smoke_log.get('reused'),
                                     tasks=smoke_log.get('tasks')),
                      g1_log=dict(trained=g1_log.get('trained'),
                                  reused=g1_log.get('reused'),
                                  tasks=g1_log.get('tasks'))),
        budget=dict(before=rec.get('old_budget_n'), after=rec.get('new_budget_n'),
                    independent_checks=rec.get('independent_budget_checks')),
        recalculated=dict(tasks=rec.get('tasks_recomputed'),
                          d2_rows=rec.get('d2_rows'),
                          fixed_rows=rec.get('fixed_rows'),
                          issues=rec.get('issues')),
        validation=dict(post=post.get('status'), post_passed=post.get('passed'),
                        post_failed=post.get('failed'), post_not_run=post.get('not_run'),
                        g1_verify=vg1.get('status'), smoke_verify=vsm.get('status')),
        m3=dict(path=str(M3_ZIP), size=M3_ZIP.stat().st_size if m3_ok else None,
                sha256=_sha(M3_ZIP) if m3_ok else None,
                testzip=m3_test, status=m3_g1,
                original_entries_matched=m3_original_ok),
        research=dict(path=str(RES_ZIP), size=RES_ZIP.stat().st_size if res_ok else None,
                      sha256=_sha(RES_ZIP) if res_ok else None,
                      testzip=res_test, status=research_status,
                      charts=charts, excel_sheets=sheets, ppt=ppt),
        checks=dict(passed=passed, failed=failed,
                    not_run=0 if all_ok else None),
        check_details=checks,
    )
    (BASE / 'FINAL_VALIDATION.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('status', 'counts', 'training', 'budget',
                                          'm3', 'research', 'checks')},
                     ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
