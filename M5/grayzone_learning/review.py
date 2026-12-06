"""Import paired actual human responses and construct label-only feedback pools.
Never changes M3 or retrains. The input forms must be filled by participants.
"""
from common import *
from runner import labels, check_freeze, complete, records, metrics, atom
from openpyxl import load_workbook
import csv, random, argparse

ALLOWED={'FRAUD','NORMAL','UNCERTAIN'}

def read_form(path,dataset,mode):
    path=Path(path).resolve()
    if not path.is_relative_to(M5_ROOT): raise ValueError('Review forms must be inside M5')
    wb=load_workbook(path,read_only=True,data_only=True); ws=wb[dataset]
    it=ws.values; header=list(next(it)); rows={}
    banned={'ground_truth','y_true','is_fraud_synthetic','scenario_truth','training_label','truth_for_review_only'}
    if set(header)&banned: raise ValueError('Review form contains ground truth')
    for values in it:
        r=dict(zip(header,values)); tid=r.get('transaction_id')
        if not tid: continue
        if tid in rows: raise ValueError('Duplicate reviewer response')
        if r.get('review_mode')!=mode or r.get('dataset')!=dataset: raise ValueError('Incorrect review mode or dataset')
        label=str(r.get('final_human_label') or '').strip().upper(); who=str(r.get('reviewer_id') or '').strip()
        if label not in ALLOWED or not who: raise ValueError(f'Unfinished review: {tid}')
        conf=r.get('human_confidence'); duration=r.get('review_duration_ms')
        if conf is not None and (not isinstance(conf,(int,float)) or not 0<=conf<=1): raise ValueError('confidence must be 0..1')
        if duration is not None and (not isinstance(duration,(int,float)) or duration<0): raise ValueError('duration must be nonnegative milliseconds')
        rows[tid]=dict(transaction_id=tid,reviewer_id=who,label=label,confidence=conf,duration_ms=duration,review_mode=mode,agent_reference=r.get('agent_reference'),agent_advisory_status=r.get('agent_advisory_status'))
    wb.close();return rows

def compare_human(dataset,human,assisted):
    frozen=check_freeze();best=frozen['best']
    if not complete(dataset,best):raise RuntimeError('Frozen Agent predictions not complete')
    if dataset=='dataset2' and not complete(dataset,'v0'):raise RuntimeError('Frozen V0 predictions not complete')
    h=read_form(human,dataset,'HUMAN_ONLY');a=read_form(assisted,dataset,'AI_ASSISTED')
    ids={r['transaction_id'] for r in read_jsonl(dataset_dir(dataset)/'agent.jsonl')}
    if set(h)!=ids or set(a)!=ids:raise ValueError('Review groups must cover exactly the same entire gray-zone cohort')
    preds={r['transaction_id']:r['reference_label'] for r in records(dataset,best)}
    for tid in ids:
        if h[tid]['reviewer_id']==a[tid]['reviewer_id']:raise ValueError('Same reviewer saw same transaction in both arms')
        if a[tid]['agent_advisory_status']!='AVAILABLE' or a[tid]['agent_reference']!=preds[tid]:raise ValueError('Missing or changed frozen AI advisory')
    out=RESULTS/'reviews'/dataset;out.mkdir(parents=True,exist_ok=True)
    # Seal actual participant responses before evaluation labels are loaded.
    atom(out/'responses.json',{'source':'self-reported participant labels, not independently verified bank staff','human_file_sha256':sha256_file(human),'assisted_file_sha256':sha256_file(assisted),'human':h,'assisted':a})
    y=labels(dataset); m1=metrics(y,{k:r['label'] for k,r in h.items()});m2=metrics(y,{k:r['label'] for k,r in a.items()})
    avg=lambda rows:sum(x)/len(x) if (x:=[r['duration_ms'] for r in rows.values() if r['duration_ms'] is not None]) else None
    result={'dataset':dataset,'source':'self-reported human participant review','human_only':m1,'ai_assisted':m2,'accuracy_delta_pp':100*(m2['overall_accuracy']-m1['overall_accuracy']),'recall_delta_pp':100*(m2['fraud_recall']-m1['fraud_recall']) if m1['fraud_recall'] is not None and m2['fraud_recall'] is not None else None,'human_mean_duration_ms':avg(h),'assisted_mean_duration_ms':avg(a),'note':'Paired cases, distinct reviewers. Assignment/participant compliance must be reported; not production evidence.'}
    atom(out/'metrics.json',result)
    pool=[{'dataset':dataset,'transaction_id':tid,'human_label':h[tid]['label'],'assisted_label':a[tid]['label'],'human_reviewer_id':h[tid]['reviewer_id'],'assisted_reviewer_id':a[tid]['reviewer_id'],'training_eligible':h[tid]['label']!='UNCERTAIN' and a[tid]['label']!='UNCERTAIN'} for tid in sorted(ids)]
    write_jsonl(out/'pool.jsonl',pool);return result

def sample_feedback(dataset,pct,seed=20261205):
    if pct not in (25,50,100):raise ValueError('Feedback ratio must be 25, 50 or 100')
    out=RESULTS/'reviews'/dataset;pool=read_jsonl(out/'pool.jsonl');valid=[r for r in pool if r['training_eligible']]
    rng=random.Random(seed);n=len(valid)*pct//100;selected=rng.sample(valid,n)
    for arm,key in [('human','human_label'),('assisted','assisted_label')]:
        with (out/f'feedback_{arm}_{pct}.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=['dataset','transaction_id','feedback_label','label_source']);w.writeheader();w.writerows({'dataset':dataset,'transaction_id':r['transaction_id'],'feedback_label':int(r[key]=='FRAUD'),'label_source':arm+'_participant_review'} for r in selected)
    atom(out/f'feedback_{pct}.json',{'seed':seed,'eligible_paired':len(valid),'excluded_uncertain':len(pool)-len(valid),'n':n,'ids':[r['transaction_id'] for r in selected],'note':'No Ground Truth used; no training performed.'})

if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('import');q.add_argument('dataset',choices=DATASETS);q.add_argument('human');q.add_argument('assisted');q=s.add_parser('sample');q.add_argument('dataset',choices=DATASETS);q.add_argument('pct',type=int,choices=[25,50,100]);a=p.parse_args()
    if a.cmd=='import':print(json.dumps(compare_human(a.dataset,a.human,a.assisted),ensure_ascii=False,indent=2))
    else:sample_feedback(a.dataset,a.pct)
