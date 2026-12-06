"""Bounded, pre-specified validation sweep; no test access or policy selection."""
import argparse
import copy
import itertools
import json
import sys
from pathlib import Path
from prepare_frozen_validation import ROOT, FREEZE, verify_freeze, evaluate_validation, sha
from candidates.rule_candidate_1_r3_synced import evaluate


def experiments(base):
    runs=[]
    for index,(threshold,bonus,missing) in enumerate(itertools.product(
            [20,30,40],[0,10],['review_critical','score_only']),1):
        cfg=copy.deepcopy(base)
        cfg['rules'].update(review_threshold=threshold,interaction_bonus=bonus,
                            missing_context_policy=missing)
        runs.append((f'G{index:02d}','global',cfg))
    for history in [10,20,30]:
        cfg=copy.deepcopy(base)
        cfg['rules']['profile_min_history']=history
        runs.append((f'H{history}','history_gate_only',cfg))
    return runs


def run(source,output,reviewed=None):
    verify_freeze()
    sys.path.insert(0,str(FREEZE/'src'))
    from payment_risk.scenario_audit import load_csv
    from payment_risk.evaluation import metrics
    from payment_risk.io import write_csv,write_json
    manifest=json.loads((source/'manifest.json').read_text())
    assert manifest['seed']==20261107 and manifest['evaluation_split']=='validation'
    base=manifest['config']
    frozen=json.loads((FREEZE/'config/default.json').read_text())
    assert base==dict(frozen,seed=20261107)
    required=['data/base_features.csv','data/context_features.csv','data/labels.csv']
    for name in required:
        assert sha(source/name)==manifest['sha256'][name],name
    labels={r['transaction_id']:r for r in load_csv(source/'data/labels.csv')}
    all_rows={view:load_csv(source/f'data/{name}.csv')
              for view,name in [('initial','base_features'),('enriched','context_features')]}
    # A fresh baseline replay must equal the reviewed synced candidate's outputs.
    reviewed=reviewed or source.parent.parent/'calibration_candidate_1_r3_synced_validation'
    baselines={}
    for view,rows in all_rows.items():
        ds=evaluate_validation(rows,labels,base,evaluate)
        saved=[json.loads(line) for line in (reviewed/f'A_calibrated_{view}_rule_traces.jsonl').read_text().splitlines()]
        normalized=[{k:v for k,v in d.items() if k not in {'policy_version','base_policy_version'}} for d in saved]
        assert [{k:v for k,v in d.items() if k!='policy_version'} for d in ds]==normalized,view
        baselines[view]=ds
    if output.exists():
        raise FileExistsError(f'已有结果，不覆盖：{output}')
    output.mkdir(parents=True)
    summaries,scenarios,moves,settings=[],[],[],[]
    base_metrics={view:metrics([labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows],
                       [d['action']!='PASS' for d in baselines[view]]) for view,rows in all_rows.items()}
    for run_id,group,cfg in experiments(base):
        changed=[k for k in base['rules'] if cfg['rules'][k]!=base['rules'][k]]
        allowed={'review_threshold','interaction_bonus','missing_context_policy'} if group=='global' else {'profile_min_history'}
        assert set(changed)<=allowed
        settings.append({'run_id':run_id,'group':group,'changed_rules_parameters':';'.join(changed),
                         **{k:cfg['rules'][k] for k in ['review_threshold','interaction_bonus','missing_context_policy','profile_min_history']}})
        for view,rows in all_rows.items():
            decisions=evaluate_validation(rows,labels,cfg,evaluate)
            y=[labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows]
            pred=[d['action']!='PASS' for d in decisions]
            m=metrics(y,pred,[d['total_score']/100 for d in decisions])
            meta={**settings[-1],'view':view,'split':'validation'}
            summaries.append({**meta,**m,
                'recall_delta_from_current':m['recall']-base_metrics[view]['recall'],
                'fpr_delta_from_current':m['fpr']-base_metrics[view]['fpr'],
                'review_rate_delta_from_current':m['review_rate']-base_metrics[view]['review_rate'],
                'below_history_gate_count':sum(r['history_txn_count']<cfg['rules']['profile_min_history'] for r in rows),
                'missing_override_review_count':sum(d['action']=='REVIEW' and d['total_score']<cfg['rules']['review_threshold'] and bool(d['missing_reasons']) for d in decisions)})
            for scene in ['NONE']+[f'S{i}' for i in range(1,9)]:
                ix=[i for i,r in enumerate(rows) if labels[r['transaction_id']]['scenario_truth']==scene]
                scenarios.append({**meta,'scenario':scene,
                    **metrics([y[i] for i in ix],[pred[i] for i in ix])})
            move={**meta,'fraud_new_review':0,'fraud_new_pass':0,'normal_new_review':0,'normal_new_pass':0}
            for truth,old,new in zip(y,baselines[view],decisions):
                if old['action']!=new['action']:
                    move[('fraud' if truth else 'normal')+('_new_review' if new['action']!='PASS' else '_new_pass')]+=1
            moves.append(move)
            if not changed:
                assert decisions==baselines[view],(run_id,view)
    write_csv(output/'global_parameters_validation.csv',[r for r in summaries if r['group']=='global'])
    write_csv(output/'history_gate_validation.csv',[r for r in summaries if r['group']=='history_gate_only'])
    write_csv(output/'scenario_parameters_validation.csv',scenarios)
    write_csv(output/'decision_changes_vs_current.csv',moves)
    write_csv(output/'experiment_settings.csv',settings)
    write_json(output/'sensitivity_manifest.json',{
        'seed':20261107,'evaluation_split':'validation','test_evaluated':False,
        'candidate':'Candidate 1 including S2-R3 synced','candidate_sha256':sha(ROOT/'candidates/rule_candidate_1_r3_synced.py'),
        'source_manifest_sha256':sha(source/'manifest.json'),
        'input_sha256':{name:sha(source/name) for name in required},
        'runner_sha256':sha(Path(__file__)),
        'global_configs':12,'history_configs':3,'views':2,'total_evaluations':30,
        'baseline_replay_identical':True,'default_repeat_identical':True,
        'history_scope':'Rule eligibility/missing-history gate only; fixed features were originally built with profile_min_history=20. No regeneration or feature recomputation.',
        'selection':'None; all pre-specified settings reported, awaiting team confirmation',
        'baseline_config':base,'experiments':[{'run_id':rid,'group':group,'rules':cfg['rules']} for rid,group,cfg in experiments(base)],
        'sha256':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}})
    print(f'完成：12组全局参数+3组历史门槛，两个信息范围，共{len(summaries)}行整体结果；未访问test。\n{output}')
    return summaries


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='outputs/formal_seed_20261107/validation_review')
    parser.add_argument('--output',default='outputs/validation_sensitivity_final_parameters')
    parser.add_argument('--baseline',default=None)
    args=parser.parse_args()
    run((ROOT/args.input).resolve(),(ROOT/args.output).resolve(),
        (ROOT/args.baseline).resolve() if args.baseline else None)
