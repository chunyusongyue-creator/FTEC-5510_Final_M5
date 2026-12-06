"""Budgeted, resumable, label-isolated real LLM investigation and freeze gate."""
from common import *
import argparse, copy, math, time, re
from urllib.parse import urlparse
import requests
sys.path.insert(0,str(M5_ROOT))
from m5_agent import InvestigationAgent,AgentConfig
from m5_llm import OpenAICompatiblePlanner,SYSTEM_PROMPT,FINALIZATION_PROMPT,ModelError
from m5_tools import ToolRegistry,DEFAULT_TOOLS,AGENT_INPUT_KEYS
from m5_mcp_client import make_handlers
from router import route,RouterConfig,State,fuse

VERSIONS=('v0','v1','v2')
POLICY='advisory_evidence_v1'
# Experiment batch namespace. A batch is one (provider, base_url, model, decoding, prompt) family.
# Legacy DeepSeek-official results keep their original paths; any other provider writes into
# runs/<batch>/... so predictions from different models can never be mixed.
LEGACY_BATCH='deepseek_official'

def batch_of(base,model):
    host=urlparse(base).hostname or ''
    if host=='api.deepseek.com' and model.startswith('deepseek'): return LEGACY_BATCH
    tag=re.sub(r'[^a-z0-9]+','_',(host+'_'+model).lower()).strip('_')
    return tag or 'external'

def batch_root(batch):
    return RUNS if batch==LEGACY_BATCH else RUNS/batch

def find_batch(dataset,version,batch=None):
    """Which experiment batch holds the predictions for (dataset, version).

    Resolution order: explicit argument -> M5_ACTIVE_BATCH env -> legacy layout -> the single
    non-legacy batch. If several non-legacy batches exist, refusing is safer than guessing,
    because mixing predictions from different models is exactly what must not happen.
    """
    if batch:
        root=batch_root(batch)
        if not (root/dataset/version/'manifest.json').exists():
            raise RuntimeError(f'No {batch}/{dataset}/{version} manifest')
        return batch
    env=os.environ.get('M5_ACTIVE_BATCH')
    if env:
        root=batch_root(env)
        if (root/dataset/version/'manifest.json').exists(): return env
    if (RUNS/dataset/version/'manifest.json').exists(): return LEGACY_BATCH
    hits=sorted(p.parent.parent.parent.name for p in RUNS.glob(f'*/{dataset}/{version}/manifest.json'))
    if len(hits)==1: return hits[0]
    if not hits: raise RuntimeError(f'No recorded predictions for {dataset}/{version} in any batch')
    raise RuntimeError(f'Ambiguous batch for {dataset}/{version}: {hits}; pass --batch explicitly')

def batches():
    """All non-legacy batch directories that contain predictions."""
    out=[]
    for p in sorted(RUNS.glob('*/dataset*/v*/manifest.json')):
        out.append(p.parent.parent.parent.name)
    return sorted(set(out))

def json_hash(x): return sha256_text(json.dumps(x,sort_keys=True,ensure_ascii=False,default=str))
def atom(path,x):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'); write_json(temp,x); temp.replace(path)

def guard_keys(value):
    forbidden=set(FORBIDDEN_INPUT_KEYS)|{'ground_truth','groundtrue','label','fraud_label','scenario_truth','truth_for_review_only','y_true_evaluation_only','target','support_event_ids','authorized_by_customer'}
    if isinstance(value,dict):
        if any(k.lower() in forbidden for k in value): raise ValueError('Forbidden evaluation field in investigation payload')
        for v in value.values(): guard_keys(v)
    elif isinstance(value,list):
        for v in value: guard_keys(v)

def settings():
    """Resolve credentials with an explicit, documented priority; never silently switch provider.

    Priority (first hit wins, per field independently):
        1. M5_LLM_* environment variables           (explicit override, highest trust)
        2. M5_LLM_* in M5/.env
        3. DEEPSEEK_* environment variables         (e.g. exported CodeDuo values)
        4. DEEPSEEK_* in the project .env           (the file the user edits for their provider)
        5. configs/gz_config.json defaults          (only if nothing above sets the field)

    The base URL and the key always come from the same source layer, so a CodeDuo key can never
    be sent to the official endpoint (or vice versa): if a DEEPSEEK_* base URL is configured, the
    key is taken from the same layer rather than from the config default.
    """
    local=load_env_file(); cfg=load_config()['llm']
    # The user keeps their provider credential in the repository-root .env (outside M5). It is read
    # here, never written. M5/.env is still honoured first because it is the study-local override.
    root_env=load_env_file(PROJECT_ROOT/'.env')
    env=os.environ
    layers=[(env.get('M5_LLM_API_KEY'),env.get('M5_LLM_BASE_URL'),env.get('M5_LLM_MODEL'),'env:M5_LLM_*'),
            (local.get('M5_LLM_API_KEY'),local.get('M5_LLM_BASE_URL'),local.get('M5_LLM_MODEL'),'M5/.env:M5_LLM_*'),
            (env.get('DEEPSEEK_API_KEY'),env.get('DEEPSEEK_BASE_URL'),env.get('DEEPSEEK_MODEL'),'env:DEEPSEEK_*'),
            (local.get('DEEPSEEK_API_KEY'),local.get('DEEPSEEK_BASE_URL'),local.get('DEEPSEEK_MODEL'),'M5/.env:DEEPSEEK_*'),
            (root_env.get('DEEPSEEK_API_KEY'),root_env.get('DEEPSEEK_BASE_URL'),root_env.get('DEEPSEEK_MODEL'),'project .env:DEEPSEEK_*')]
    key=base=model=None; source=None
    for k,b,m,name in layers:
        if k and b:
            key,base,model,source=k,b,m,name; break
        if k and key is None: key=k; source=source or name
        if b and base is None: base=b
        if m and model is None: model=m
    if not key: raise RuntimeError('BLOCKED: no API key in M5_LLM_* / DEEPSEEK_* (env or .env); no real result generated')
    base=base or cfg['base_url']; model=model or cfg['model']
    if urlparse(base).scheme!='https' or not urlparse(base).hostname: raise ValueError('HTTPS endpoint required')
    settings.source=source or 'config_defaults'
    settings.provider=urlparse(base).hostname
    settings.batch=batch_of(base,model)
    return key,base.rstrip('/'),model

def code_hashes(version=None):
    paths=[Path(__file__),GZ_ROOT/'prepare.py',GZ_ROOT/'common.py',GZ_ROOT/'configs/gz_config.json']+[M5_ROOT/p for p in ['m5_agent.py','m5_llm.py','m5_tools.py','m5_mcp_client.py','router.py']]+[M3_ROOT/p for p in ['MANIFEST.json','thresholds.json']]
    if version in (None,'v1','v2'): paths.append(GZ_ROOT/'prompts/v1.txt')
    if version in (None,'v2'): paths.append(GZ_ROOT/'prompts/v2.txt')
    return {str(p.relative_to(PROJECT_ROOT)):sha256_file(p) for p in paths}

def spec(version,base,model):
    cfg=load_config()['llm']; b=load_config()['agent_budgets']['v0']
    return dict(version=version,model=model,endpoint=base,temperature=cfg['temperature'],top_p=cfg['top_p'],max_tokens=cfg['max_tokens'],latency_budget_ms=b['latency_budget_ms'],max_steps=3,max_tool_calls=5,max_llm_calls=5,verification_policy='off',scope='offline human advisory; same research budget for all versions; not formal real-time latency proof',reference_policy=POLICY,hashes=code_hashes(version))

def live_spec(version,base,model,provider=None,batch=None):
    """The exact spec recorded for a run: agent budgets + decoding + provider identity."""
    sp=spec(version,base,model)
    batch=batch or batch_of(base,model)
    sp.update(provider=provider or urlparse(base).hostname, batch=batch)
    # Declared, batch-level overrides (recorded in the manifest, never applied silently).
    ov=load_config().get('batch_overrides',{}).get(batch)
    if ov:
        applied={}
        for k,v in ov.items():
            if k=='note': continue
            sp[k]=v; applied[k]=v
        sp['config_overrides']=applied
        sp['config_override_note']=ov.get('note')
    return sp

def check_freeze():
    f=read_json(RUNS/'freeze.json')
    if f['hashes']!=code_hashes(): raise RuntimeError('Frozen implementation changed; Dataset2 invalid for this version')
    return f

class Planner:
    def __init__(self,key,sp): self.key=key; self.spec=sp; self.calls=0; self.last={}; self.transport_retries=0
    def decide(self,state,timeout_s):
        guard_keys(state)
        if self.calls>=self.spec['max_llm_calls']: raise ModelError('Per-transaction LLM budget exceeded')
        self.calls+=1
        system=SYSTEM_PROMPT
        v2_path = self.spec.get('v2_prompt_path')
        if v2_path:
            # V2 is a self-contained evidence-fusion policy: it does NOT inherit the V1 layer
            system += '\n' + Path(v2_path).read_text(encoding='utf-8')
        elif self.spec['version'] in ('v1','v2'):
            v1_path = self.spec.get('v1_prompt_path') or (GZ_ROOT/'prompts/v1.txt')
            system += '\n' + Path(v1_path).read_text(encoding='utf-8')
        if self.spec['version']=='v2': system+='\n'+(GZ_ROOT/'prompts/v2.txt').read_text(encoding='utf-8')
        if state.get('must_finish'): system+='\n'+FINALIZATION_PROMPT
        if state.get('must_finish') and state.get('finalize_attempt',1)>1: system+='\nLast chance: return finish, not tool calls.'
        base=self.spec['endpoint']; url=base if base.endswith('/chat/completions') else base+'/chat/completions'
        payload=dict(model=self.spec['model'],temperature=self.spec['temperature'],top_p=self.spec['top_p'],max_tokens=self.spec['max_tokens'],messages=[{'role':'system','content':system},{'role':'user','content':json.dumps(state,ensure_ascii=False)}])
        # Transport-only resilience. A dropped connection, a TLS reset or an HTTP body that is
        # not even JSON is a transport defect, not an agent decision, so it is retried a bounded
        # number of times and counted. HTTP status errors are NEVER retried (auth/credit/rate or
        # endpoint misconfiguration must stay visible), and a 200 whose *message content* is not
        # valid JSON is a genuine model-output failure that is recorded, not retried away.
        body=None; text=''; content=''; finish_reason=None
        for attempt in range(1,4):
            try:
                resp=requests.post(url,json=payload,headers={'Authorization':'Bearer '+self.key},timeout=max(.1,timeout_s),allow_redirects=False)
                if resp.status_code!=200: raise ModelError(f'HTTP {resp.status_code}')
                text=resp.text or ''
                body=json.loads(text)
                choice=body['choices'][0]; content=choice['message']['content']; finish_reason=choice.get('finish_reason')
                if not isinstance(content,str) or not content.strip(): raise ValueError('empty content')
                break
            except ModelError: raise
            except (requests.ConnectionError,requests.Timeout) as ex:
                if attempt==3 or timeout_s<6: raise ModelError(type(ex).__name__) from None
                self.transport_retries+=1; time.sleep(min(1.2*attempt,2.0))
            except (ValueError,KeyError,IndexError,TypeError,AttributeError) as ex:
                if attempt==3 or timeout_s<6: raise ModelError(f'Corrupt response body ({type(ex).__name__}; {len(text)} chars received)',raw_content=text[:2000]) from None
                self.transport_retries+=1; time.sleep(min(1.2*attempt,2.0))
        else: raise ModelError('transport failure without response')
        try:
            if finish_reason=='length': raise ModelError(f'output truncated by max_tokens={self.spec["max_tokens"]} before valid JSON (finish_reason=length)',raw_content=content)
            ans=OpenAICompatiblePlanner._parse_json_object(content)
            if not isinstance(ans,dict): raise ValueError('root not object')
        except ModelError: raise
        except (ValueError,TypeError,KeyError,IndexError):
            # Genuine unparseable model output: keep the raw text for audit, never retried.
            raise ModelError('Invalid JSON content from model',raw_content=content if isinstance(content,str) else '') from None
        if ans.get('action')=='finish':
            self.last={}
            if self.spec['version']=='v2':
                observed={ev['id'] for ob in state['observations'] for ev in ob.get('evidence',[])}
                counter=ans.get('counter_evidence_ids')
                if not isinstance(counter,list) or any(not isinstance(i,str) or i not in observed for i in counter): raise ModelError('Invalid counter-evidence references')
                missing=ans.get('missing_information',[])
                if not isinstance(missing,list) or any(not isinstance(i,str) for i in missing): raise ModelError('Invalid missing-information schema')
                self.last={'counter_evidence_ids':counter,'missing_information':missing,'risk_summary':str(ans.get('risk_summary',''))[:2000]}
        ans.update(_m5_raw_content=content[:8000],_m5_finish_reason=choice.get('finish_reason'),_m5_usage=body.get('usage'),_m5_response_model=body.get('model'))
        return ans

def verdict_label(v): return {'supports_pass':'NORMAL','supports_decline':'FRAUD'}.get(v,'UNCERTAIN')
def reference(out):
    """Cited E1 may inform a human; NEVER upgrades formal evidence/decision."""
    raw=verdict_label(out.get('model_verdict'))
    if out.get('error') or out.get('verification_conflict') or not out.get('cited_evidence_ids') or not out.get('evidence'):
        return 'UNCERTAIN'
    if out.get('verdict_override_reason') not in (None,'insufficient_verified_exclusionary_evidence'): return 'UNCERTAIN'
    return raw

def config_router():
    c=read_json(M3_ROOT/'thresholds.json'); return RouterConfig(**c['thresholds']['B'],approved_controls=tuple(c['approved_controls']))

def validate_inputs(dataset):
    from prepare import verify_data
    from integrity import verify
    report=verify()
    if not report['outside_m5']['clean'] or report['m5_original_sources']['changed'] or report['m5_original_sources']['removed'] or set(report['m5_original_sources']['added'])-{'.env'}: raise RuntimeError('Protected project files changed')
    verify_data(dataset); root=dataset_dir(dataset); manifest=read_json(root/'summary.json')
    if manifest['input_hash']!=sha256_file(root/'agent.jsonl') or manifest['db_hash']!=sha256_file(root/'hist.db'): raise ValueError('Input or DB hash mismatch')
    for name,h in manifest.get('derived_hashes',{}).items():
        if sha256_file(root/name)!=h: raise ValueError('Derived artifact hash mismatch: '+name)
    import csv
    with (root/'routes.csv').open() as f: rs={x['transaction_id']:x for x in csv.DictReader(f)}
    rows=read_jsonl(root/'agent.jsonl'); ids={x['transaction_id'] for x in rows}
    if len(ids)!=len(rows) or ids!={k for k,v in rs.items() if v['initial_state']=='REVIEW_AGENT'}: raise ValueError('Gray-zone selection mismatch')
    for item in rows:
        guard_keys(item); a=item['agent_input']; rr=rs[item['transaction_id']]
        if item['route']!='REVIEW_AGENT' or a['transaction_id']!=item['transaction_id'] or set(a)-set(AGENT_INPUT_KEYS): raise ValueError('Invalid agent input')
        if abs(a['p']-float(rr['p_b']))>1e-12 or a['total_score']!=int(rr['total_score']): raise ValueError('Risk input mismatch')
        if route(a,config_router()).state!=State.REVIEW_AGENT: raise ValueError('Refusing non-gray route')
    return rows

def records(dataset,version,batch=LEGACY_BATCH):
    p=batch_root(batch)/dataset/version/'rows'; return [read_json(x) for x in sorted(p.glob('*.json'))] if p.exists() else []
def complete(dataset,version,batch=LEGACY_BATCH):
    root=dataset_dir(dataset); rows=read_jsonl(root/'agent.jsonl'); results=records(dataset,version,batch)
    return len(results)==len(rows) and {r['transaction_id'] for r in results}=={r['transaction_id'] for r in rows}

def run(dataset,version,limit=None,retry_failed=False):
    if sys.flags.optimize: raise RuntimeError('Do not use python -O')
    if limit is not None and limit<=0: raise ValueError('limit must be positive')
    if dataset=='dataset2':
        frozen=check_freeze()
        if version not in ('v0',frozen['best']): raise ValueError('Only frozen V0 and best version allowed')
    elif (RUNS/'freeze.json').exists(): raise RuntimeError('Development frozen; no further tuning against Dataset1')
    # Provider/batch identity is resolved before any prerequisite check so that a prerequisite is
    # only ever satisfied by predictions from the SAME batch (never by another model's results).
    key,base,model=settings(); batch=settings.batch; sp=live_spec(version,base,model,settings.provider,batch)
    sp['credential_source']=settings.source
    if dataset=='dataset1' and version!='v0' and not complete(dataset,'v0',batch): raise RuntimeError('Complete real V0 baseline first (same batch)')
    if dataset=='dataset1' and version=='v2' and not complete(dataset,'v1',batch): raise RuntimeError('Complete V1 first (same batch)')
    if dataset=='dataset2' and sp!=frozen['specs'][version]: raise ValueError('LLM/model/budget or source changed since freeze')
    rows=validate_inputs(dataset); root=dataset_dir(dataset); outdir=batch_root(batch)/dataset/version
    manifest=dict(spec=sp,dataset=dataset,batch=batch,provider=settings.provider,input_hash=sha256_file(root/'agent.jsonl'),db_hash=sha256_file(root/'hist.db'),mode='real_llm')
    p=outdir/'manifest.json'
    if p.exists() and read_json(p)!=manifest: raise RuntimeError('Checkpoint mismatch; do not mix experiments')
    atom(p,manifest)
    prior=records(dataset,version,batch)
    def transport_dead(r): return bool(re.search(r'(ConnectionError|Timeout|ReadTimeout|ConnectTimeout|Corrupt response body)',str(r['agent'].get('error',''))))
    retry_ids={r['transaction_id'] for r in prior if retry_failed and transport_dead(r)}
    if retry_ids:
        arch=outdir/'failed_attempts'; arch.mkdir(parents=True,exist_ok=True)
        for tid in retry_ids: (outdir/'rows'/f'{tid}.json').replace(arch/f'{tid}.{utc_now().replace(":","")}.json')
        prior=[r for r in prior if r['transaction_id'] not in retry_ids]
    done={r['transaction_id'] for r in prior}
    handlers=make_handlers(root/'hist.db',split='test'); start=time.monotonic(); n=0
    budgets=load_config()['run_budgets']; old=records(dataset,version,batch); lc=sum(r['agent']['model_calls'] for r in old); tc=sum(len(r['agent']['tool_calls']) for r in old)
    for item in rows:
        tid=item['transaction_id']
        if tid in done: continue
        if limit is not None and n>=limit: break
        if lc+5>budgets['max_total_llm_calls_per_run'] or tc+5>budgets['max_total_tool_calls_per_run'] or time.monotonic()-start>budgets['max_wall_clock_s_per_run']: break
        a=item['agent_input']; d=route(a,config_router()); assert d.state==State.REVIEW_AGENT
        trace=[]
        def wrap(name):
            def call(context):
                if context.get('transaction_id')!=tid: raise ValueError('Tool target mismatch')
                payload=handlers[name](context); guard_keys(payload); trace.append(dict(tool=name,payload=payload)); return payload
            return call
        planner=Planner(key,sp); reg=ToolRegistry(handlers={k:wrap(k) for k in DEFAULT_TOOLS})
        agent=InvestigationAgent(planner,reg,AgentConfig(max_steps=3,max_tool_calls=5,latency_budget_ms=sp['latency_budget_ms']))
        answer=agent.investigate(a); ref=reference(answer); formal=fuse(d,answer)
        result=dict(transaction_id=tid,dataset=dataset,version=version,mode='real_llm',reference_label=ref,reference_scope='E1 advisory only, not independently verified truth or payment permission',raw_label=verdict_label(answer.get('model_verdict')),formal_validated_label=verdict_label(answer.get('verdict')),agent=answer,advisory_details=planner.last,tool_trace=trace,transport_retries=planner.transport_retries,formal_decision=formal.as_row(),recorded_at=utc_now())
        atom(outdir/'rows'/f'{tid}.json',result); n+=1;lc+=answer['model_calls'];tc+=len(answer['tool_calls'])
        print(f'{batch}/{dataset}/{version} {len(done)+n}/{len(rows)} {tid}: {ref}',flush=True)
        # Authentication/endpoint/credit failures are a configuration blocker, not an excuse to spend the whole budget.
        if re.search(r'HTTP (401|403|404|429|402)',str(answer.get('error',''))): raise RuntimeError(f'BLOCKED: LLM configuration/rate/balance error on {settings.provider} ({model}); prior rows retained; do not label as successful')
    if complete(dataset,version,batch): print('All gray-zone predictions recorded. Use evaluate command.')
    else: print('PARTIAL: remaining cases not executed; resume same configuration.')

def labels(dataset):
    import csv
    root=dataset_dir(dataset); p=root/'eval/labels.csv'
    if dataset=='dataset2':
        f=check_freeze(); required={'v0',f['best']}
        if not all(complete(dataset,v) for v in required): raise RuntimeError('Dataset2 labels sealed until all frozen predictions recorded')
        if not p.exists():
            import pandas as pd
            raw=pd.read_csv(m1_dir(dataset)/'data/test/labels.csv',usecols=['transaction_id','is_fraud_synthetic'])
            ids=[x['transaction_id'] for x in read_jsonl(root/'agent.jsonl')]
            raw.set_index('transaction_id').loc[ids].reset_index().to_csv(p,index=False)
    with p.open() as f: return {x['transaction_id']:int(x['is_fraud_synthetic']) for x in csv.DictReader(f)}

def metrics(truth,pred):
    assert set(truth)==set(pred)
    counts={f'{t}_{p}':0 for t in ('NORMAL','FRAUD') for p in ('NORMAL','FRAUD','UNCERTAIN')}
    for k,y in truth.items(): counts[('FRAUD' if y else 'NORMAL')+'_'+pred[k]]+=1
    tp=counts['FRAUD_FRAUD']; tn=counts['NORMAL_NORMAL']; fp=counts['NORMAL_FRAUD']; fn=counts['FRAUD_NORMAL']; uf=counts['FRAUD_UNCERTAIN']; un=counts['NORMAL_UNCERTAIN']; n=len(truth)
    def div(a,b):return a/b if b else None
    acc=div(tp+tn,n); ci=None
    if n:
        z=1.95996398454; center=(acc+z*z/(2*n))/(1+z*z/n); half=z*math.sqrt(acc*(1-acc)/n+z*z/(4*n*n))/(1+z*z/n);ci=[max(0,center-half),min(1,center+half)]
    return dict(n=n,tp=tp,tn=tn,fp=fp,fn_decisive=fn,fn_including_uncertain=fn+uf,fraud_uncertain=uf,normal_uncertain=un,overall_accuracy=acc,conditional_accuracy=div(tp+tn,tp+tn+fp+fn),decisive_coverage=div(tp+tn+fp+fn,n),fraud_recall=div(tp,tp+fn+uf),fpr=div(fp,tn+fp+un),specificity=div(tn,tn+fp+un),precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn+uf),balanced_accuracy=(div(tp,tp+fn+uf)+div(tn,tn+fp+un))/2 if (tp+fn+uf and tn+fp+un) else None,accuracy_wilson95=ci,confusion=counts)

def evaluate(dataset,version,batch=None):
    batch=find_batch(dataset,version,batch)
    base_dir=batch_root(batch)/dataset/version
    if not complete(dataset,version,batch): raise RuntimeError('No full real evaluation until all selected cases recorded')
    y=labels(dataset); rr=records(dataset,version,batch); assert all(r['mode']=='real_llm' for r in rr)
    import numpy as np
    m={k:metrics(y,{r['transaction_id']:r[k] for r in rr}) for k in ('reference_label','raw_label','formal_validated_label')}
    times=[r['agent']['agent_latency_ms'] for r in rr]; usage=[t.get('usage') for r in rr for t in r['agent']['llm_turns'] if t.get('usage')]; totals={k:sum(u.get(k,0) or 0 for u in usage) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    spec_row=read_json(base_dir/'manifest.json')['spec']
    m.update(dataset=dataset,version=version,mode='real_llm',batch=batch,
             provider=spec_row.get('provider'),model=spec_row.get('model'),endpoint=spec_row.get('endpoint'),
             failure_count=sum(bool(r['agent'].get('error')) for r in rr),llm_calls=sum(r['agent']['model_calls'] for r in rr),tool_calls=sum(len(r['agent']['tool_calls']) for r in rr),latency_ms={k:float(v) for k,v in zip(('mean','p50','p95','p99'),[np.mean(times),*np.percentile(times,[50,95,99])])} if times else {},usage=totals,usage_reported_turns=len(usage),cost_usd=None,cost_note='Provider billing not available; no invented price/cost',formal_review_count=sum(r['formal_decision']['decision_state']=='REVIEW_HUMAN' for r in rr))
    atom(base_dir/'metrics.json',m); print(json.dumps(m,indent=2,ensure_ascii=False)); return m

def freeze(versions):
    if (RUNS/'freeze.json').exists(): raise RuntimeError('Already frozen')
    if 'v0' not in versions: raise ValueError('V0 required')
    for v in VERSIONS:
        if any(RUNS.glob(f'*/dataset1/{v}/manifest.json')) and v not in versions: raise ValueError('Include every started development version in selection')
    ms={v:evaluate('dataset1',v)['reference_label'] for v in versions}; base=ms['v0']
    eligible=[v for v,m in ms.items() if (m['fraud_recall'] or 0)>=(base['fraud_recall'] or 0) and (m['fpr'] if m['fpr'] is not None else 1)<=(base['fpr'] if base['fpr'] is not None else 1)]
    best=max(eligible,key=lambda v:(ms[v]['overall_accuracy'],ms[v]['decisive_coverage'],-VERSIONS.index(v)))
    specs={v:read_json(batch_root(find_batch('dataset1',v))/'dataset1'/v/'manifest.json')['spec'] for v in ('v0',best)}
    if any(s['hashes']!=code_hashes(v) for v,s in specs.items()): raise ValueError('Source changed since completed experiment; cannot freeze')
    if len({(s['model'],s['endpoint'],s['max_tokens'],s['latency_budget_ms']) for s in specs.values()})!=1: raise ValueError('Unfair model/budget configuration')
    f=dict(best=best,hashes=code_hashes(),specs=specs,seed=SEED_DATASET2,selection='Max overall advisory accuracy among versions not worsening V0 Recall or FPR; coverage then earlier version tie-break; 80% target not hard requirement',development_metrics=ms,created=utc_now())
    atom(RUNS/'freeze.json',f);print('Frozen:',best)

def compare(dataset):
    f=check_freeze(); y=labels(dataset)
    b0=find_batch(dataset,'v0'); bb=find_batch(dataset,f['best'])
    a={r['transaction_id']:r['reference_label'] for r in records(dataset,'v0',b0)}
    b={r['transaction_id']:r['reference_label'] for r in records(dataset,f['best'],bb)}
    assert set(y)==set(a)==set(b)
    correct=lambda d,k:d[k]==('FRAUD' if y[k] else 'NORMAL')
    improved=sum(not correct(a,k) and correct(b,k) for k in y); worsened=sum(correct(a,k) and not correct(b,k) for k in y); n=improved+worsened
    p=min(1,2*sum(math.comb(n,k)*.5**n for k in range(min(improved,worsened)+1))) if n else 1
    x=dict(dataset=dataset,best=f['best'],batch_v0=b0,batch_best=bb,corrected=improved,new_errors=worsened,mcnemar_exact_p=p); atom(batch_root(b0)/dataset/'paired.json',x);print(x)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); s=p.add_subparsers(dest='cmd',required=True)
    for name in ['run','evaluate']:
        q=s.add_parser(name);q.add_argument('dataset',choices=DATASETS);q.add_argument('version',choices=VERSIONS)
        if name=='run': q.add_argument('--limit',type=int);q.add_argument('--retry-failed',action='store_true',help='re-run rows whose only failure was a transport error (archived, never silently overwritten)')
        else: q.add_argument('--batch',default=None,help='experiment batch directory under runs/')
    q=s.add_parser('freeze');q.add_argument('versions',nargs='+',choices=VERSIONS)
    q=s.add_parser('compare');q.add_argument('dataset',choices=DATASETS)
    a=p.parse_args()
    if a.cmd=='run':run(a.dataset,a.version,a.limit,getattr(a,'retry_failed',False))
    elif a.cmd=='evaluate':evaluate(a.dataset,a.version,getattr(a,'batch',None))
    elif a.cmd=='freeze':freeze(a.versions)
    else:compare(a.dataset)
