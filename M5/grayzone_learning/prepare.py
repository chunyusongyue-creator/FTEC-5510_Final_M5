"""Frozen M1/M3/M4 integration; no LLM, no model training."""
from common import *
from adapters.m1_source import generate_dataset, verify_frozen, _policy_evaluate, SNAPSHOT
import pandas as pd
import numpy as np
import sqlite3, importlib.util
from collections import Counter
sys.path.insert(0,str(M5_ROOT))
from router import route, RouterConfig
from m5_tools import agent_input, ToolRegistry, DEFAULT_TOOLS
from m5_mcp_client import make_handlers

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def verify_data(d):
    root=m1_dir(d); mf=read_json(root/'DATASET_MANIFEST.json')
    if mf['seed']!=DATASETS[d]['seed']: raise ValueError('seed mismatch')
    for p,h in mf['files'].items():
        if sha256_file(root/p)!=h: raise ValueError('data hash mismatch: '+p)
    return mf

def prepare(d):
    if d not in DATASETS: raise ValueError(d)
    if d=='dataset2' and not (RUNS/'freeze.json').is_file():
        raise RuntimeError('Dataset2 is sealed until development agent freeze')
    if sys.flags.optimize: raise RuntimeError('Do not use python -O')
    if d=='dataset2':
        from runner import check_freeze
        check_freeze()
    verify_frozen(); generate_dataset(d); mf=verify_data(d)
    root=m1_dir(d); out=dataset_dir(d); ensure_dirs(out/'eval')
    base=pd.read_csv(root/'data/test/base_features.csv',low_memory=False)
    ids=base.transaction_id.tolist()
    assert len(ids)==6000 and len(set(ids))==6000
    if not all(f's{mf["seed"]}-' in x for x in ids): raise ValueError('ID seed mismatch')
    prov=pd.read_csv(root/'history/feature_provenance.csv',low_memory=False)
    cols=['transaction_id','context_available_at_utc','warning_available_at_utc']
    inputs=base.merge(prov[cols],on='transaction_id',validate='one_to_one')
    for c,t in [('customer_contact_context','context_available_at_utc'),('customer_warning_response','warning_available_at_utc')]:
        late=pd.to_datetime(inputs[t],utc=True)>pd.to_datetime(inputs.decision_time_utc,utc=True)
        assert inputs.loc[late,c].fillna('unknown').isin(['unknown','UNKNOWN','__MISSING__','']).all(), 'future evidence'
    sys.path.insert(0,str(M3_ROOT)); delivery=load_module('gz_delivery',M3_ROOT/'delivery.py'); sys.path.remove(str(M3_ROOT/'vendor_m5'))
    pred=delivery.score_frame(inputs)
    cfg=read_json(M3_ROOT/'thresholds.json'); rc=RouterConfig(**cfg['thresholds']['B'],approved_controls=tuple(cfg['approved_controls']))
    import lightgbm as lgb
    e=read_json(M3_ROOT/'model/encoder.json'); enc=delivery.Encoder(); enc.columns=e['columns']; enc.cats=e['cats']; enc.maps=e['maps']
    x,_=delivery.features(delivery.validate_input(inputs.copy()),'initial_context'); matrix=enc.transform(x)
    model=lgb.Booster(model_file=str(M3_ROOT/'model/booster.txt'))
    raw=model.predict(matrix,num_threads=1); contrib=model.predict(matrix,pred_contrib=True,num_threads=1)
    names=[c for c in enc.columns if c not in enc.cats]+[f'{c}={v}' for c in enc.cats for v in sorted(enc.maps[c],key=enc.maps[c].get)+['__OTHER__']]
    assert len(names)==contrib.shape[1]-1
    sys.path.insert(0,str(SNAPSHOT/'src'))
    from payment_risk.scenario_audit import load_csv
    typed=load_csv(root/'data/test/base_features.csv'); evaluate=_policy_evaluate(); rule_cfg=read_json(root/'decision_config_used.json')
    stored=pd.read_csv(root/'results/test/A_v1.2_initial_decisions.csv').fillna('').set_index('transaction_id')
    predmap=pred.set_index('transaction_id').p_b.to_dict(); gray=[]; safe=[]; routes=[]; details=[]
    for i,b in enumerate(typed):
        tid=b['transaction_id']; r=evaluate(b,rule_cfg); s=stored.loc[tid]
        assert r['total_score']==s.total_score and r['action']==s.action and ';'.join(r['missing_reasons'])==s.missing_reasons, f'rule mismatch {tid}'
        controls={k:b[k] for k in ('account_blocked','sanctions_match','confirmed_fraud_list_match')}
        assert all(isinstance(v,bool) for v in controls.values())
        p=float(predmap[tid]); cold=b['history_txn_count']<20
        row=dict(transaction_id=tid,p=p,total_score=r['total_score'],missing_key_fields=bool(r['missing_reasons']) or cold,cold_start=cold,**controls)
        dec=route(row,rc); routes.append(dict(transaction_id=tid,initial_state=dec.state.value,route_step=dec.step,route_reason=dec.reason,p_b=p,total_score=r['total_score'],missing_key_fields=row['missing_key_fields'],rule_action=r['action']))
        if dec.state.value!='REVIEW_AGENT': continue
        best=sorted(zip(names,contrib[i,:-1]),key=lambda z:abs(z[1]),reverse=True)[:8]
        g={k:b.get(k) for k in OBSERVED_FIELDS}; g.update({k:b.get(k) for k in ('transaction_id','account_id_hash','beneficiary_id_hash','device_id_hash','decision_time_utc','event_time_utc')})
        g.update(dataset=d,model_version=cfg['version'],total_score=r['total_score'],**r['scene_scores'],interaction_bonus=r['interaction_bonus'],interaction_ids=r['interaction_ids'],rule_hits=r['rule_hits'],missing_reasons=r['missing_reasons'],hard_control_hits=r['hard_control_hits'],rule_action=r['action'],raw_probability=float(raw[i]),p_b=p,t_low=rc.t_low,t_high=rc.t_high,distance_to_low=p-rc.t_low,initial_state=dec.state.value,route_step=dec.step,route_reason=dec.reason,grayzone_reason='No candidate/approved control; no missing/cold start; score below rule threshold; calibrated p within frozen thresholds',top_raw_logit_contributions=[{'feature':k,'contribution':float(v)} for k,v in best])
        gray.append(g)
        for h in r['rule_hits']:
            details.append(dict(dataset=d,transaction_id=tid,**h,scene_cap=rule_cfg['rules']['scene_cap'],interaction_bonus=r['interaction_bonus'],total_score=r['total_score'],source='M1/code/policy_v1.2/rules.py'))
        a=agent_input(dict(row,amount=b['amount'],currency=b['currency'],timestamp=b['decision_time_utc'],beneficiary_id=b['beneficiary_id_hash'],device_id=b['device_id_hash'],evidence_context={'tools':{}}))
        safe.append(dict(transaction_id=tid,route='REVIEW_AGENT',agent_input=a,observed={k:b.get(k) for k in OBSERVED_FIELDS}))
    rf=pd.DataFrame(routes)
    if d=='dataset1':
        fixture=M3_ROOT/'fixtures/holdout'; old=pd.read_csv(fixture/'inputs.csv',low_memory=False)
        pd.testing.assert_frame_equal(inputs[old.columns].reset_index(drop=True),old.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        expected=pd.read_csv(fixture/'expected_routes.csv'); exp=expected.set_index('transaction_id').loc[ids]
        assert rf.initial_state.tolist()==exp.initial_state.tolist() and rf.route_reason.tolist()==exp.route_reason.tolist()
        p0=pd.read_csv(fixture/'probs.csv').set_index('transaction_id').loc[ids]
        assert np.max(np.abs(rf.p_b.to_numpy()-p0.p_b.to_numpy()))<1e-12
        assert rf.total_score.tolist()==p0.total_score.tolist()
    rf.to_csv(out/'routes.csv',index=False); write_jsonl(out/'gray.jsonl',gray); write_jsonl(out/'agent.jsonl',safe); write_jsonl(out/'rules.jsonl',details)
    if d=='dataset1':
        labels=pd.read_csv(root/'data/test/labels.csv',usecols=['transaction_id','is_fraud_synthetic'])
        assert set(labels.transaction_id)==set(ids) and labels.transaction_id.is_unique
        lab=labels.set_index('transaction_id').loc[[g['transaction_id'] for g in gray]].reset_index()
        lab.to_csv(out/'eval/labels.csv',index=False)
        expected_labels=pd.read_csv(M3_ROOT/'fixtures/holdout/evaluation_labels.csv',usecols=['transaction_id','is_fraud_synthetic'])
        pd.testing.assert_frame_equal(labels,expected_labels,check_dtype=False)
    db=out/'hist.db'; builder=load_module('gz_db_builder',MCP_ROOT/'build_db.py')
    if not db.exists(): builder.build(root/'history',db)
    dm=read_json(db.with_suffix('.manifest.json'))
    assert sha256_file(db)==dm['database_sha256']
    for fn,h in dm['files'].items(): assert sha256_file(root/'history'/fn)==h
    handlers=make_handlers(db,split='test'); registry=ToolRegistry(handlers=handlers)
    con=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True); tool_rows=[]
    for g in gray:
        tid=g['transaction_id']; target=con.execute('SELECT account_id_hash,beneficiary_id_hash,device_id_hash,decision_time_utc FROM events WHERE transaction_id=? AND split=? AND is_scored=1',(tid,'test')).fetchone()
        assert target==(g['account_id_hash'],g['beneficiary_id_hash'],g['device_id_hash'],g['decision_time_utc']), f'identity mismatch {tid}'
        obs=[]
        for name in DEFAULT_TOOLS:
            result=registry.run(name,{'transaction_id':tid})
            assert result.data['as_of_utc']==g['decision_time_utc'] and all(ev['strength']=='E1' and not ev['verified'] for ev in result.evidence)
            obs.append(dict(tool=name,data=result.data,evidence=result.evidence))
        tool_rows.append(dict(transaction_id=tid,tools=obs))
    con.close(); write_jsonl(out/'history.jsonl',tool_rows)
    summary=dict(dataset=d,seed=mf['seed'],total=len(ids),routes=dict(Counter(rf.initial_state)),gray_count=len(gray),mcp_targets=len(tool_rows),mcp_calls=len(tool_rows)*len(DEFAULT_TOOLS),db_hash=sha256_file(db),input_hash=sha256_file(out/'agent.jsonl'),source_files=len(mf['files']),fixture_parity=d=='dataset1',status='PASS_OFFLINE')
    if d=='dataset1': summary.update(fraud=int(lab.is_fraud_synthetic.sum()),normal=int(len(lab)-lab.is_fraud_synthetic.sum()))
    summary['derived_hashes']={name:sha256_file(out/name) for name in ('routes.csv','gray.jsonl','agent.jsonl','rules.jsonl','history.jsonl','hist.manifest.json')}
    write_json(out/'summary.json',summary); print(json.dumps(summary,ensure_ascii=False,indent=2)); return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('dataset',choices=DATASETS); a=p.parse_args(); prepare(a.dataset)
