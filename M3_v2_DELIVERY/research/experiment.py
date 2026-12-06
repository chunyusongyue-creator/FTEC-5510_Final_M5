"""Independent M3 v2 experiments. No legacy Test is loaded by development."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, time, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier, early_stopping

ROOT=Path(__file__).resolve().parent
LEGACY=ROOT.parent/'5510 final'
M1=LEGACY/'最终版/7_Member1_Final_Handoff'
spec=importlib.util.spec_from_file_location('original_features', M1/'code/generator_snapshot/src/payment_risk/features.py')
f=importlib.util.module_from_spec(spec); spec.loader.exec_module(f)
BASE_N=f.BASE_NUMERIC; BASE_C=f.BASE_CATEGORICAL
CTX_N=f.CONTEXT_NUMERIC; CTX_C=f.CONTEXT_CATEGORICAL

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(root,split):
    folder=root/'data'/split
    d=pd.read_csv(folder/'base_features.csv',low_memory=False)
    # Normalize nullable CSV booleans before numeric conversion (otherwise strings coerce to NaN).
    for c in BASE_N+CTX_N:
        if d[c].dtype == object or str(d[c].dtype)=='str':
            d[c]=d[c].replace({'True':1.,'False':0.,'true':1.,'false':0.})
    labelpath=folder/'labels.csv'
    if not labelpath.exists(): labelpath=root/'sealed_labels'/split/'labels.csv'
    lab=pd.read_csv(labelpath)[['transaction_id','is_fraud_synthetic','scenario_truth']]
    rulepath=root/'results'/split/'A_v1.2_initial_decisions.csv'
    if rulepath.exists():
        rule=pd.read_csv(rulepath)[['transaction_id','total_score','missing_reasons','action']]
    elif root==M1 and split=='train':
        # M1 does not ship Train decisions: explicitly recompute its frozen v1.2 rules.
        sys.path.insert(0,str(M1/'code/generator_snapshot/src'))
        from payment_risk.scenario_audit import load_csv
        rs=importlib.util.spec_from_file_location('frozen_rules',M1/'code/policy_v1.2/rules.py')
        rm=importlib.util.module_from_spec(rs); rs.loader.exec_module(rm)
        cfg=json.loads((M1/'code/policy_v1.2/config.json').read_text())
        decisions=[rm.evaluate(row,cfg) for row in load_csv(folder/'base_features.csv')]
        rule=pd.DataFrame([{'transaction_id':r['transaction_id'],'total_score':r['total_score'],'missing_reasons':';'.join(r['missing_reasons']),'action':r['action']} for r in decisions])
    else:
        raise FileNotFoundError(f'Required frozen rule decisions missing: {rulepath}')
    assert d.transaction_id.is_unique and lab.transaction_id.is_unique and rule.transaction_id.is_unique
    ids=set(d.transaction_id)
    assert ids==set(lab.transaction_id)==set(rule.transaction_id)
    d=d.merge(lab,on='transaction_id',validate='one_to_one').merge(rule,on='transaction_id',validate='one_to_one')
    assert d.is_fraud_synthetic.notna().all() and d.total_score.notna().all()
    d['pre_human']=(d.total_score>=30)|(d.missing_reasons.fillna('').astype(str).str.strip()!='')|(d.history_txn_count<20)
    for c in ['account_blocked','sanctions_match','confirmed_fraud_list_match']:
        parsed=d[c].astype(str).str.strip().str.lower().map({'true':True,'false':False,'1':True,'0':False})
        if parsed.isna().any(): raise ValueError(f'Invalid or missing control flag: {c}')
        d[c]=parsed.astype(bool)
        d['pre_human'] |= d[c]
    assert (pd.to_datetime(d.evidence_time_utc)<=pd.to_datetime(d.decision_time_utc)).all()
    return d

def features(d,mode):
    n=list(BASE_N); c=list(BASE_C)
    if mode=='initial_context': n+=CTX_N; c+=CTX_C
    x=d[n+c].copy()
    for col in n: x[col]=pd.to_numeric(x[col],errors='coerce')
    if mode in ('engineered','initial_context'):
        def ratio(a,b): return d[a]/d[b].replace(0,np.nan)
        x['velocity_count_ratio']=ratio('txn_count_window','txn_count_p95')
        x['velocity_amount_ratio']=ratio('sum_amount_window','sum_amount_p95')
        x['new_payee_amount']=d.is_first_payee.astype(float)*d.amount_vs_customer_median
        x['new_device_payee']=d.device_change_flag.astype(float)*d.is_first_payee.astype(float)
        x['retry_amount']=d.retry_count*d.amount_vs_customer_median
        x['history_short']=(d.history_txn_count<20).astype(float)
        x['missing_numeric_count']=x[n].isna().sum(axis=1)
        for col in ['amount','amount_vs_customer_median','balance_ratio','inter_arrival_sec']:
            x['log1p_'+col]=np.log1p(pd.to_numeric(d[col],errors='coerce').clip(lower=0))
    assert not set(x.columns)&f.FORBIDDEN
    return x.replace([np.inf,-np.inf],np.nan),c

class Encoder:
    def fit(self,x,cats):
        self.columns=list(x.columns); self.cats=cats
        self.maps={c:{v:i for i,v in enumerate(x[c].fillna('__MISSING__').astype(str).value_counts().head(15).index)} for c in cats}
        return self
    def transform(self,x):
        blocks=[x[[c for c in self.columns if c not in self.cats]].to_numpy(dtype=float)]
        for c in self.cats:
            m=self.maps[c]; ix=x[c].fillna('__MISSING__').astype(str).map(m).fillna(len(m)).astype(int).to_numpy()
            oh=np.zeros((len(x),len(m)+1)); oh[np.arange(len(x)),ix]=1; blocks.append(oh)
        return np.column_stack(blocks)

def logits(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)
def calibrate(cal,p): return cal.predict_proba(logits(p))[:,1]
def metrics(y,p,flag=None):
    out={'ap':float(average_precision_score(y,p)),'auc':float(roc_auc_score(y,p)),
         'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p))}
    if flag is not None:
        out.update(recall=float(flag[y==1].mean()),fpr=float(flag[y==0].mean()),nonpass_rate=float(flag.mean()))
    return out

def threshold(p,pre,extra=.01):
    # At most floor(extra*n) ADDITIONAL candidates, deterministic ties handled conservatively.
    cap=int(np.floor(extra*len(p)+1e-9)); eligible=np.sort(p[~pre])[::-1]
    if len(eligible)<=cap: return 0.
    return float(np.nextafter(eligible[cap],np.inf))

def operating(d,p,t):
    y=d.is_fraud_synthetic.to_numpy(dtype=int); pre=d.pre_human.to_numpy(dtype=bool)
    ag=(p>=t)&~pre; flag=pre|ag
    out=metrics(y,p,flag)
    rule=(d.total_score>=30).to_numpy()
    out.update(pre_human_rate=float(pre.mean()),rule_only_rate=float(rule.mean()),agent_rate=float(ag.mean()),
               final_human_rate_agent_disabled=float(flag.mean()),fast_rate=float((~flag).mean()),
               original_policy_cap=float(rule.mean()+.01),
               original_policy_feasible=bool(flag.mean()<=rule.mean()+.01+1e-12),
               research_cap=float(pre.mean()+.01),research_cap_met=bool(flag.mean()<=pre.mean()+.01+1e-12))
    return out,ag,flag

def model(params,seed=42):
    return LGBMClassifier(**params,random_state=seed,n_jobs=1,verbosity=-1,deterministic=True,force_col_wise=True)

def train():
    out=ROOT/'results'; out.mkdir(exist_ok=True,parents=True)
    if (out/'frozen_selection.json').exists():
        raise RuntimeError('Selection already frozen. Create a separate experiment directory for a new training round.')
    tr=load(M1,'train'); va=load(M1,'validation')
    assert not set(tr.account_id_hash)&set(va.account_id_hash)
    # Calibration accounts are never used for feature maps, search, stopping or fitting.
    fitix,calix=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261203).split(tr,groups=tr.account_id_hash))
    fit=tr.iloc[fitix].reset_index(drop=True); cald=tr.iloc[calix].reset_index(drop=True)
    audit={'train':len(tr),'validation':len(va),'fit':len(fit),'calibration':len(cald),
           'account_overlap':0,'validation_pre_human_rate':float(va.pre_human.mean()),
           'validation_rule_rate':float((va.total_score>=30).mean()),
           'old_test_loaded':False,'fit_fraud':int(fit.is_fraud_synthetic.sum()),'calibration_fraud':int(cald.is_fraud_synthetic.sum()),
           'feature_availability':'base_features.csv initial view; late interaction values masked by original generator',
           'input_hashes':{str(p.relative_to(M1)):sha(p) for s in ['train','validation'] for p in (M1/'data'/s).glob('*.csv')}}
    dump(out/'data_audit.json',audit)
    pd.DataFrame({'account_id_hash':tr.account_id_hash,'subset':np.where(np.isin(np.arange(len(tr)),calix),'calibration','fit')}).drop_duplicates().to_csv(out/'training_account_split.csv',index=False)
    orig=dict(n_estimators=300,learning_rate=.06,num_leaves=31,reg_lambda=.5,is_unbalance=True)
    rng=np.random.default_rng(20261203)
    configs=[orig]
    for i in range(23):
        p=dict(n_estimators=1200,learning_rate=float(rng.choice([.025,.05,.08])),num_leaves=int(rng.choice([7,15,31])),
               max_depth=int(rng.choice([3,5,7,-1])),min_child_samples=int(rng.choice([20,50,100])),
               reg_alpha=float(rng.choice([0,.1,1])),reg_lambda=float(rng.choice([.5,2,5,10])),
               colsample_bytree=float(rng.choice([.7,.9,1.])),subsample=float(rng.choice([.7,.9,1.])),subsample_freq=1)
        w=i%3
        if w==1: p['is_unbalance']=True
        if w==2: p['scale_pos_weight']=5.
        configs.append(p)
    y=fit.is_fraud_synthetic.to_numpy(dtype=int)
    folds=list(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=42).split(fit,y,fit.account_id_hash))
    trials=[]; bests={}
    for mode in ['base','engineered','initial_context']:
        xf,cats=features(fit,mode); folddata=[]
        for a,b in folds:
            assert not set(fit.iloc[a].account_id_hash)&set(fit.iloc[b].account_id_hash)
            enc=Encoder().fit(xf.iloc[a],cats)
            folddata.append((a,b,enc.transform(xf.iloc[a]),enc.transform(xf.iloc[b])))
        for tid,p in enumerate(configs):
            aps=[]; recalls=[]; its=[]
            for a,b,xa,xb in folddata:
                m=model(p); m.fit(xa,y[a],eval_set=[(xb,y[b])],eval_metric='average_precision',callbacks=[early_stopping(50,verbose=False)])
                raw=m.predict_proba(xb)[:,1]; aps.append(average_precision_score(y[b],raw)); its.append(m.best_iteration_ or p['n_estimators'])
                pre=fit.iloc[b].pre_human.to_numpy(dtype=bool); t=threshold(raw,pre)
                recalls.append(float((pre|(raw>=t))[y[b]==1].mean()))
            row={'mode':mode,'trial':tid,'ap_mean':float(np.mean(aps)),'ap_std':float(np.std(aps)),
                 'budget_recall_mean':float(np.mean(recalls)),'iterations':int(np.median(its)),'params':p}
            trials.append(row); dump(out/'search_trials.json',trials)
            print(f'{mode} trial {tid:02d} AP={row["ap_mean"]:.4f} recall={row["budget_recall_mean"]:.4f}',flush=True)
        candidates=[r for r in trials if r['mode']==mode]
        bests[mode]=max(candidates,key=lambda r:(r['budget_recall_mean'],r['ap_mean'],-r['ap_std']))
    results={}; bundles={}
    variants=[('controlled_base','base',orig),('tuned_base','base',None),('engineered_only','engineered',orig),('tuned_engineered','engineered',None),('initial_context','initial_context',None)]
    for name,mode,p in variants:
        if p is None:
            p=dict(bests[mode]['params']); p['n_estimators']=bests[mode]['iterations']
        xf,cats=features(fit,mode); xc,_=features(cald,mode); xv,_=features(va,mode)
        enc=Encoder().fit(xf,cats); m=model(p); m.fit(enc.transform(xf),y)
        c_raw=m.predict_proba(enc.transform(xc))[:,1]
        pl=LogisticRegression(C=1e6).fit(logits(c_raw),cald.is_fraud_synthetic)
        raw=m.predict_proba(enc.transform(xv))[:,1]; pv=calibrate(pl,raw)
        t=threshold(pv,va.pre_human.to_numpy(dtype=bool)); stats,ag,flag=operating(va,pv,t)
        bundle=dict(model=m,encoder=enc,calibrator=pl,mode=mode,threshold=t,params=p)
        joblib.dump(bundle,out/f'{name}.joblib'); bundles[name]=bundle
        results[name]=dict(stats,threshold=t,mode=mode,params=p,raw_brier=float(brier_score_loss(va.is_fraud_synthetic,raw)))
        pd.DataFrame({'transaction_id':va.transaction_id,'p':pv,'raw_p':raw,'pre_human':va.pre_human,'agent_candidate':ag,'final_nonpass_agent_disabled':flag}).to_csv(out/f'{name}_validation.csv',index=False)
    # Legacy frozen scoring is reported only as historical contextual benchmark.
    pp=LEGACY/'02_给M5_集成实现/模型与概率'
    oldm=joblib.load(pp/'models/b_model.joblib'); maps=joblib.load(pp/'models/feat_maps.joblib'); oldcal=joblib.load(pp/'calibrators/platt_b.joblib')
    xv,cats=features(va,'base'); oldenc=Encoder(); oldenc.columns=list(xv.columns); oldenc.cats=cats; oldenc.maps=maps
    # Original map treats null categories as astype(str); known base categories have no nulls, verify.
    assert xv[cats].notna().all().all()
    pv=calibrate(oldcal,oldm.predict_proba(oldenc.transform(xv))[:,1]); t=threshold(pv,va.pre_human.to_numpy(dtype=bool))
    results['legacy_frozen_B']=dict(operating(va,pv,t)[0],threshold=t,note='Historical model calibrated on this Validation; not eligible for selection')
    eligible=[n for n,_,_ in variants]
    winner=max(eligible,key=lambda n:(results[n]['recall'],results[n]['ap'],-results[n]['brier']))
    dump(out/'validation_metrics.json',results)
    dump(out/'frozen_selection.json',{'winner':winner,'criterion':'Validation final-nonPASS recall at pre-human +1pp research budget; AP then Brier tie-break',
        'original_policy_status':'Evaluate explicitly; no M4 policy change authorized','agent':'disabled; all candidates return human; no LLM invoked',
        'models':{n:sha(out/f'{n}.joblib') for n in eligible},'experiment_sha256':sha(Path(__file__)),
        'holdout_seed':20261203,'legacy_test_not_used':True})
    print('FROZEN WINNER',winner,flush=True)

def evaluate(holdout):
    out=ROOT/'results'; frozen=json.loads((out/'frozen_selection.json').read_text())
    dest=out/'holdout_metrics.json'
    if dest.exists(): raise RuntimeError('Holdout already evaluated; use existing immutable output.')
    # All candidates and thresholds frozen before opening holdout labels.
    prep=json.loads((holdout/'PREPARATION_MANIFEST.json').read_text())
    assert prep['seed']==frozen['holdout_seed']
    expected=json.loads((M1/'code/policy_v1.2/config.json').read_text())
    # Verify the exact frozen rule inputs, label sealing provenance and model artifacts before evaluation.
    policy=prep.get('policy_application',{})
    assert policy.get('implementation_sha256')==sha(M1/'code/policy_v1.2/rules.py'), 'Holdout needs explicit policy_v1.2 rules'
    assert policy.get('config_sha256')==sha(M1/'code/policy_v1.2/config.json'), 'Holdout needs explicit policy_v1.2 config'
    for rel,h in prep['output_sha256'].items():
        assert sha(holdout/rel)==h, f'Holdout artifact changed: {rel}'
    d=load(holdout,'test'); report={}; predictions={}
    for name,h in frozen['models'].items():
        assert sha(out/f'{name}.joblib')==h
        b=joblib.load(out/f'{name}.joblib'); x,_=features(d,b['mode']); xx=b['encoder'].transform(x)
        p=calibrate(b['calibrator'],b['model'].predict_proba(xx)[:,1]); stats,ag,flag=operating(d,p,b['threshold'])
        report[name]=stats; predictions[name]=(p,flag)
        pd.DataFrame({'transaction_id':d.transaction_id,'y_true_evaluation_only':d.is_fraud_synthetic,'p':p,'pre_human':d.pre_human,'agent_candidate':ag,'final_nonpass_agent_disabled':flag}).to_csv(out/f'{name}_holdout.csv',index=False)
    y=d.is_fraud_synthetic.to_numpy(dtype=int); winner=frozen['winner']; bp,bf=predictions['controlled_base']; wp,wf=predictions[winner]
    # Paired account cluster bootstrap, preserves within-account dependence.
    groups=[np.flatnonzero(d.account_id_hash.to_numpy()==g) for g in d.account_id_hash.unique()]
    rng=np.random.default_rng(20261204); diffs=[]
    for _ in range(1000):
        ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        if y[ix].sum()==0 or y[ix].sum()==len(ix): continue
        diffs.append([float(wf[ix][y[ix]==1].mean()-bf[ix][y[ix]==1].mean()),float(average_precision_score(y[ix],wp[ix])-average_precision_score(y[ix],bp[ix]))])
    ci=np.quantile(diffs,[.025,.975],axis=0)
    report['paired_bootstrap']={'winner':winner,'reference':'controlled_base','replicates':len(diffs),'recall_delta_95ci':ci[:,0].tolist(),'ap_delta_95ci':ci[:,1].tolist()}
    report['rule_and_pre_human']={'rule_recall':float((d.total_score.to_numpy()[y==1]>=30).mean()),'pre_human_recall':float(d.pre_human.to_numpy()[y==1].mean()),'n':len(d),'fraud':int(y.sum())}
    report['scenarios']={}
    for s in sorted(d.scenario_truth.unique()):
        ix=(d.scenario_truth==s).to_numpy()&(y==1)
        report['scenarios'][s]={'fraud':int(ix.sum()),'base_recall':float(bf[ix].mean()) if ix.any() else None,'winner_recall':float(wf[ix].mean()) if ix.any() else None}
    # Full local scoring from already-built point-in-time rows; feature history rebuild/network excluded.
    b=joblib.load(out/f'{winner}.joblib'); timing=[]
    for i in range(min(300,len(d))):
        ts=time.perf_counter(); x,_=features(d.iloc[i:i+1],b['mode']); p=calibrate(b['calibrator'],b['model'].predict_proba(b['encoder'].transform(x))[:,1]); _=operating(d.iloc[i:i+1],p,b['threshold']) if False else bool(d.pre_human.iloc[i] or p[0]>=b['threshold']); timing.append((time.perf_counter()-ts)*1000)
    report['scoring_latency_ms']={'scope':'single-row feature engineering + encoding + prediction + Platt + local gate; excludes history reconstruction/network/LLM','n':len(timing),'p50':float(np.quantile(timing,.5)),'p95':float(np.quantile(timing,.95)),'p99':float(np.quantile(timing,.99))}
    dump(dest,report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['train','evaluate']); ap.add_argument('--holdout',type=Path,default=ROOT/'data/holdout'); a=ap.parse_args()
    train() if a.stage=='train' else evaluate(a.holdout)
