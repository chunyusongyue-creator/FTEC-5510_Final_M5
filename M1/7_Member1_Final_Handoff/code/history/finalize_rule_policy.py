"""Validation agreement -> immutable policy snapshot -> held-out test evaluation."""
import argparse
import csv
import importlib.util
import json
import shutil
import sys
from datetime import datetime,timezone
from pathlib import Path
from prepare_frozen_validation import ROOT,FREEZE,verify_freeze,sha,evaluate_validation

DATA=ROOT/'outputs/formal_seed_20261107'
PREPARED=ROOT/'policy_releases/v1.2_final'
FINAL=ROOT/'frozen/policy_v1.2'
VALIDATION=ROOT/'outputs/final_policy_v1.2_validation'
TEST=ROOT/'outputs/final_policy_v1.2_test'


def load_policy(folder):
    spec=importlib.util.spec_from_file_location('final_rule_policy',folder/'rules.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.evaluate,json.loads((folder/'config.json').read_text())


def verify_final():
    if not (FINAL/'FREEZE.json').exists():
        raise ValueError('最终规则尚未冻结，禁止评价test。')
    lock=json.loads((FINAL/'FREEZE.json').read_text())
    for name,expected in lock['sha256'].items():
        if sha(FINAL/name)!=expected:raise ValueError('最终规则发生改变：'+name)
    if sha(DATA/'FORMAL_DATA_MANIFEST.json')!=lock['formal_data_manifest_sha256']:
        raise ValueError('保留的数据清单已变化。')
    for name,expected in lock['validation_sha256'].items():
        if sha(VALIDATION/name)!=expected:raise ValueError('验证确认记录已变化：'+name)
    return lock


def evaluate_split(split,policy_dir,output):
    if split not in {'validation','test'}:raise ValueError('不支持的split')
    if split=='test':verify_final()
    verify_freeze()
    sys.path.insert(0,str(FREEZE/'src'))
    from payment_risk.scenario_audit import load_csv,audit
    from payment_risk.evaluation import metrics
    from payment_risk.io import write_csv,write_json
    evaluator,config=load_policy(policy_dir)
    frozen_config=json.loads((FREEZE/'config/default.json').read_text())
    expected=json.loads((DATA/'config_used.json').read_text())
    expected['policy_version']='teammate-v1.2-final'
    expected['rules']['missing_context_policy']='score_only'
    assert config==expected
    assert config['rules']['approved_hard_controls']==[]
    data_manifest=json.loads((DATA/'FORMAL_DATA_MANIFEST.json').read_text())
    source=DATA/'validation_review/data' if split=='validation' else DATA/'sealed_do_not_use_for_calibration/test'
    # Authenticate the original pre-committed files before reading labels or scoring.
    for name in ['base_features.csv','context_features.csv','labels.csv']:
        relative=str((source/name).relative_to(DATA))
        assert sha(source/name)==data_manifest['sha256'][relative],relative
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    labels={r['transaction_id']:r for r in load_csv(source/'labels.csv')}
    all_metrics,by_scene,errors=[],[],[]
    inputs={};validation_expected=[]
    if split=='validation':
        from candidates.rule_candidate_1_r3_synced import evaluate as reference
        sensitivity=load_csv(ROOT/'outputs/validation_sensitivity_final_parameters/global_parameters_validation.csv')
        validation_expected=[r for r in sensitivity if r['run_id']=='G08']
        assert len(validation_expected)==2
    for view,name in [('initial','base_features'),('enriched','context_features')]:
        rows=load_csv(source/(name+'.csv'))
        assert all(r['split']==split for r in rows)
        assert {r['transaction_id'] for r in rows}==set(labels)
        if split=='validation':
            decisions=evaluate_validation(rows,labels,config,evaluator)
            comparison=evaluate_validation(rows,labels,config,reference)
            # Additional version/severity/uncertainty metadata cannot alter decisions.
            for new,old in zip(decisions,comparison):
                for key in ['scene_scores','total_score','action','interaction_ids','interaction_bonus','missing_reasons','hard_control_hits']:
                    assert new[key]==old[key],(view,key)
                assert [{k:v for k,v in h.items() if k not in {'severity','parameter_version'}} for h in new['rule_hits']]==old['rule_hits']
        else:
            decisions=[evaluator(row,config) for row in rows]
        assert all(d['action'] in {'PASS','REVIEW'} for d in decisions)
        exported=[]
        for row,d in zip(rows,decisions):
            l=labels[row['transaction_id']]
            item={'transaction_id':row['transaction_id'],'split':split,
                  'account_id_hash':row['account_id_hash'],
                  'scenario_for_audit_only':l['scenario_truth'],'truth_for_audit_only':l['is_fraud_synthetic'],
                  'generation_mode_for_audit_only':l['generation_mode'],
                  'total_score':d['total_score'],'action':d['action'],**d['scene_scores'],
                  'rule_ids':';'.join(h['rule_id'] for h in d['rule_hits']),
                  'interaction_ids':';'.join(d['interaction_ids']),
                  'missing_reasons':';'.join(d['missing_reasons']),
                  'unavailable_customer_evidence':';'.join(d['unavailable_customer_evidence']),
                  'uncertainty':d['uncertainty'],'policy_version':d['policy_version']}
            exported.append(item)
            if bool(l['is_fraud_synthetic'])!=(d['action']=='REVIEW'):
                errors.append({'view':view,'error':'missed_fraud' if l['is_fraud_synthetic'] else 'normal_sent_to_review',
                               **item,**{k:row[k] for k in ['amount','history_txn_count','is_first_payee','payee_name_match_status','session_risk','funds_latency_sec','corridor_novelty','category_novelty','time_novelty']}})
        write_csv(output/f'A_v1.2_{view}_decisions.csv',exported)
        with (output/f'A_v1.2_{view}_rule_traces.jsonl').open('w') as f:
            for d in decisions:f.write(json.dumps(d,ensure_ascii=False)+'\n')
        y=[labels[r['transaction_id']]['is_fraud_synthetic'] for r in rows]
        pred=[d['action']=='REVIEW' for d in decisions]
        m=metrics(y,pred,[d['total_score']/100 for d in decisions])
        all_metrics.append({'policy_version':config['policy_version'],'view':view,'split':split,**m})
        if split=='validation':
            prior=next(r for r in validation_expected if r['view']==view)
            for key,value in m.items():
                assert (value is None and prior[key] is None) or abs(value-prior[key])<1e-12,(view,key,value,prior[key])
        for scene in ['NONE']+[f'S{i}' for i in range(1,9)]:
            ix=[i for i,r in enumerate(rows) if labels[r['transaction_id']]['scenario_truth']==scene]
            by_scene.append({'view':view,'split':split,'scenario':scene,
                             **metrics([y[i] for i in ix],[pred[i] for i in ix])})
        if view=='enriched':
            audit(rows,labels,decisions,output,config['dataset_version'])
        inputs[view]=rows
    # Small review sample from audit is only meaningful on test; never an input.
    sample=output/'round2_review_sample_NOT_MODEL_INPUT.csv'
    if split=='validation':sample.unlink()
    elif sample.exists():sample.rename(output/'review_sample_NOT_MODEL_INPUT.csv')
    write_csv(output/'overall_results.csv',all_metrics)
    write_csv(output/'scenario_results.csv',by_scene)
    write_csv(output/'error_cases.csv',errors)
    # Include all held-out rows in the review package, not just selected errors.
    for name in ['base_features.csv','context_features.csv','labels.csv']:
        shutil.copy2(source/name,output/('data_'+name))
    report={'split':split,'seed':20261107,'policy_version':config['policy_version'],
            'validation_matches_sensitivity':True if split=='validation' else 'verified before policy freeze',
            'rule_and_config_sha256':{n:sha(policy_dir/n) for n in ['rules.py','config.json']},
            'data_input_sha256':{n:sha(source/n) for n in ['base_features.csv','context_features.csv','labels.csv']},
            'freeze_verified_before_test':split=='test','parameter_changes_after_test':False,
            'sha256':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}}
    write_json(output/'RUN_MANIFEST.json',report)
    print(json.dumps(all_metrics,ensure_ascii=False,indent=2))
    return report


def freeze():
    if FINAL.exists():raise FileExistsError('已存在最终冻结版，不覆盖。')
    sanity=json.loads((VALIDATION/'RUN_MANIFEST.json').read_text())
    assert sanity['split']=='validation' and sanity['validation_matches_sensitivity'] is True
    for name,expected in sanity['sha256'].items():assert sha(VALIDATION/name)==expected,name
    for name,expected in sanity['rule_and_config_sha256'].items():assert sha(PREPARED/name)==expected,name
    shutil.copytree(PREPARED,FINAL,ignore=shutil.ignore_patterns('__pycache__'))
    lock={'policy_version':'teammate-v1.2-final','state':'frozen_before_test',
          'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
          'authorization':'Final v1.2 supplied by teammate; user authorized freeze after matching validation, then test',
          'validation_gate_passed':True,'test_evaluated_before_freeze':False,
          'formal_data_manifest_sha256':sha(DATA/'FORMAL_DATA_MANIFEST.json'),
          'validation_sha256':{p.name:sha(p) for p in sorted(VALIDATION.iterdir()) if p.is_file()},
          'sha256':{p.name:sha(p) for p in sorted(FINAL.iterdir()) if p.is_file()}}
    (FINAL/'FREEZE.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n')
    verify_final()
    print('最终Rule Policy v1.2已在test评价前冻结。')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['validation','freeze','test'])
    args=parser.parse_args()
    if args.command=='validation':evaluate_split('validation',PREPARED,VALIDATION)
    elif args.command=='freeze':freeze()
    else:evaluate_split('test',FINAL,TEST)
