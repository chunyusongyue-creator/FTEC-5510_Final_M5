"""M3-V2-INITIAL-1 portable inference and unchanged M5 integration. No network."""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from feature_runtime import Encoder, features, BASE_N, CTX_N, FORBIDDEN
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor_m5'))
VERSION='M3-V2-INITIAL-1'

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def require(ok,message):
    if not ok: raise ValueError(message)
def fingerprint(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def strict_bool(s,name):
    v=s.astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
    require(v.notna().all(),f'Invalid boolean: {name}')
    return v.astype(bool)
def validate_input(d):
    require('transaction_id' in d and d.transaction_id.notna().all() and d.transaction_id.is_unique,'Missing/duplicate transaction_id')
    e=readj(ROOT/'model/encoder.json')
    needed=set(BASE_N+CTX_N+['transaction_id','evidence_time_utc','decision_time_utc'])
    needed.update(c for c in e['columns'] if c not in {'velocity_count_ratio','velocity_amount_ratio','new_payee_amount','new_device_payee','retry_amount','history_short','missing_numeric_count'} and not c.startswith('log1p_'))
    require(needed<=set(d.columns),'Missing required columns: '+str(sorted(needed-set(d.columns))))
    require(not set(d.columns)&{'y_true','y_true_evaluation_only','training_label','is_fraud_synthetic','scenario_truth'},'Label input columns rejected; use inputs.csv only')
    # Account/device/transaction identifiers remain join metadata only; features() enforces the model whitelist.
    a=pd.to_datetime(d.evidence_time_utc,utc=True,errors='raise'); b=pd.to_datetime(d.decision_time_utc,utc=True,errors='raise')
    require(a.notna().all() and b.notna().all() and (a<=b).all(),'Evidence must exist at or before decision time')
    for c in BASE_N+CTX_N:
        if d[c].dtype==object or str(d[c].dtype)=='str':
            d[c]=d[c].replace({'True':1.,'False':0.,'true':1.,'false':0.})
        d[c]=pd.to_numeric(d[c],errors='raise')
    for c in ['account_blocked','sanctions_match','confirmed_fraud_list_match']:
        require(c in d,f'Missing control {c}'); d[c]=strict_bool(d[c],c)
    # These two categorical fields are the only customer-interaction contexts accepted by the model.
    # The frozen initial view must mask responses that are not yet available.
    for field in ['customer_contact_context','customer_warning_response']:
        available={'customer_contact_context':'context_available_at_utc','customer_warning_response':'warning_available_at_utc'}[field]
        require(available in d,f'Missing response availability timestamp: {available}')
        at=pd.to_datetime(d[available],utc=True,errors='raise')
        absent=d[field].isna()|d[field].astype(str).isin(['unknown','UNKNOWN','__MISSING__',''])
        require((at.notna()|absent).all(),f'Unverifiable response availability: {field}')
        late=at.notna()&(at>b)
        require(absent[late].all(),f'Future customer interaction leaked: {field}')
    return d

def score_frame(d):
    d=validate_input(d.copy()); e=readj(ROOT/'model/encoder.json')
    enc=Encoder(); enc.columns=e['columns']; enc.cats=e['cats']; enc.maps=e['maps']
    x,_=features(d,'initial_context'); raw=lgb.Booster(model_file=str(ROOT/'model/booster.txt')).predict(enc.transform(x),num_threads=1)
    cal=readj(ROOT/'model/calibration.json'); clipped=np.clip(raw,cal['clip'],1-cal['clip'])
    z=cal['coef']*np.log(clipped/(1-clipped))+cal['intercept']
    p=1/(1+np.exp(-z)); require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probability')
    return pd.DataFrame({'transaction_id':d.transaction_id,'p_b':p,'model_version':VERSION})

def predict(input_csv,output_csv):
    p=score_frame(pd.read_csv(input_csv,low_memory=False)); Path(output_csv).parent.mkdir(parents=True,exist_ok=True)
    p.to_csv(output_csv,index=False); return {'n':len(p),'output':str(output_csv),'model_version':VERSION,'note':'Probabilities only. Join frozen rule metadata before Router; never execute a payment.'}

def records_for(split):
    from m5_adapters import assemble_m1_m3
    d=ROOT/'fixtures'/split
    return assemble_m1_m3(d/'m1',d/'probs.csv',split='validation' if split=='validation' else 'test',calibrated_provenance='M3-V2-INITIAL-1: disjoint Train-account Platt calibration; see model/calibration.json')

def integrate(split,out=None):
    from m5_experiments import run_mode
    from router import route,RouterConfig
    records=records_for(split); cfg=readj(ROOT/'thresholds.json')['thresholds']['B']
    expected=pd.read_csv(ROOT/'fixtures'/split/'expected_routes.csv')
    require([r['transaction_id'] for r in records]==expected.transaction_id.tolist(),'M5 adapter changed transaction ordering')
    # Strip evaluation labels BEFORE the actual Router/pipeline. They are joined to trace only AFTER decisions.
    labels={r['transaction_id']:int(r['y_true']) for r in records}
    records=[{k:v for k,v in r.items() if k not in ('y_true','is_fraud_synthetic','training_label','scenario_truth')} for r in records]
    actual=[route(r,RouterConfig(**cfg)).state.value for r in records]
    require(actual==expected.initial_state.tolist(),'Router initial-state mismatch')
    reports={}
    for mode in ['A','B','C']:
        traces,stats=run_mode(records,mode,None,t_low_b=cfg['t_low'],t_high=cfg['t_high'])
        if mode in ['B','C']:
            require([r['decision_state'] for r in traces]==expected.final_state_agent_disabled.tolist(),f'{mode} final-state mismatch')
            require(stats['llm_calls']==0 and stats['tool_calls']==0,'Unexpected external call')
        # Evaluation labels never pass through routing, inference or agent code.
        for r in traces: r['y_true']=labels[r['transaction_id']]
        from m5_experiments import summarize_traces
        evalstats=summarize_traces(traces,1.)
        for k in ['tp','fp','tn','fn','recall','fpr','precision','f1','accuracy','n_labeled']: stats[k]=evalstats[k]
        stats['model_version']=VERSION; stats['dataset']=split
        stats['llm_tested']=False; stats['timing_scope']='M5 local decision pipeline; excludes M1/M3 scoring/network/LLM'
        reports[mode]=stats
        if out:
            dump(Path(out)/split/mode/'metrics.json',stats)
            path=Path(out)/split/mode/'transactions.csv'; pd.DataFrame(traces).to_csv(path,index=False)
    return reports

def check():
    manifest=readj(ROOT/'MANIFEST.json')
    for rel,h in manifest['sha256'].items(): require(fingerprint(ROOT/rel)==h,'Hash mismatch: '+rel)
    summary={'model_version':VERSION,'hashes_verified':len(manifest['sha256']),'datasets':{}}
    for split in ['validation','holdout']:
        d=ROOT/'fixtures'/split; inputs=pd.read_csv(d/'inputs.csv',low_memory=False)
        p=score_frame(inputs); expected=pd.read_csv(d/'probs.csv')
        require(p.transaction_id.tolist()==expected.transaction_id.tolist(),'Prediction IDs differ')
        err=float(np.max(np.abs(p.p_b.to_numpy()-expected.p_b.to_numpy())))
        require(err<1e-12,'Portable inference mismatch')
        reports=integrate(split)
        original=readj(ROOT/'evidence'/('validation_metrics.json' if split=='validation' else 'holdout_metrics.json'))['initial_context']
        require(abs(reports['C']['recall']-original['recall'])<1e-6,'Recall differs from frozen research result')
        require(abs(reports['C']['review_rate']-original['final_human_rate_agent_disabled'])<1e-6,'Human rate differs')
        summary['datasets'][split]={'n':len(p),'max_probability_error':err,'router_and_M5_B_C_parity':True,'recall':reports['C']['recall'],'fpr':reports['C']['fpr'],'agent_disabled_human_rate':reports['C']['review_rate'],'llm_calls':reports['C']['llm_calls']}
    # Fail-closed inference checks; no training or threshold mutation.
    test=inputs.iloc[:2].copy(); tests={}
    for name,changed in [('label_rejected',test.assign(y_true=0)),('missing_column_rejected',test.drop(columns=['amount'])),('duplicate_id_rejected',pd.concat([test.iloc[:1],test.iloc[:1]])),('future_evidence_rejected',test.assign(evidence_time_utc='2099-01-01T00:00:00Z')),('invalid_control_rejected',test.assign(account_blocked='invalid')),('response_timestamp_required',test.drop(columns=['context_available_at_utc'])),('late_response_rejected',test.assign(customer_contact_context='urgent_request',context_available_at_utc='2099-01-01T00:00:00Z'))]:
        try: score_frame(changed)
        except (ValueError,TypeError): tests[name]=True
        else: raise ValueError('Safety check did not reject: '+name)
    summary['input_validation_tests']=tests
    summary['status']='PASS'; return summary

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    sub.add_parser('check'); de=sub.add_parser('demo'); de.add_argument('--out',type=Path,default=ROOT/'runs')
    pr=sub.add_parser('predict'); pr.add_argument('--input',type=Path,required=True); pr.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.command=='check': result=check()
    elif args.command=='demo': result={s:integrate(s,args.out) for s in ['validation','holdout']}
    else: result=predict(args.input,args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__': main()
