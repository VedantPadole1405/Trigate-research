"""Compare two or more compatible canonical queries.jsonl traces on matched checkpoints.
Intervals: conversation-clustered paired percentile bootstrap, descriptive development only.
"""
from __future__ import annotations
import argparse, collections, itertools, json, random, statistics
from pathlib import Path
from run_baselines import read_jsonl, FAMILIES

def percentile(xs, p):
    ys=sorted(xs); pos=(len(ys)-1)*p; i=int(pos); j=min(i+1,len(ys)-1)
    return ys[i]+(pos-i)*(ys[j]-ys[i])

def paired_metric(pairs, metric, repeats=5000, seed=42):
    # Paired per-checkpoint difference B-A. For valid recall, pool annotated field counts.
    def values(a,b):
        if metric=='valid_update_recall':
            n=a.get('valid_update_n'); m=b.get('valid_update_n')
            if n is None or n!=m or n==0: return None
            return b['valid_update_hits']-a['valid_update_hits'], n
        x=a.get(metric); y=b.get(metric)
        return (y-x,1) if x is not None and y is not None else None
    clusters=collections.defaultdict(lambda:[0.0,0]); n=0; disagree=0
    for a,b in pairs:
        v=values(a,b)
        if v is None: continue
        clusters[a['conversation_id']][0]+=v[0]; clusters[a['conversation_id']][1]+=v[1]; n+=1
        disagree+=int(v[0]!=0)
    vals=list(clusters.values()); denom=sum(x[1] for x in vals)
    if not denom: return {'paired_n':0,'difference_pp':None,'ci95_pp':None,'clusters':0}
    observed=sum(x[0] for x in vals)/denom
    ci=None
    if len(vals)>1:
        rng=random.Random(seed); sims=[]
        for _ in range(repeats):
            sample=rng.choices(vals,k=len(vals)); sims.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
        ci=[100*percentile(sims,.025),100*percentile(sims,.975)]
    return {'paired_n':n,'denominator':denom,'clusters':len(vals),'difference_pp':100*observed,
            'ci95_pp':ci,'different_metric_values_n':disagree}

def compare(a_rows,b_rows,repeats=5000):
    a={r['checkpoint_id']:r for r in a_rows}; b={r['checkpoint_id']:r for r in b_rows}
    sigs={r['common_signature'] for r in [*a_rows,*b_rows]}
    if len(sigs)!=1: raise ValueError('Different common signatures; do not pool incompatible configurations or subsets')
    common=sorted(a.keys() & b.keys()); pairs=[]
    for i in common:
        x,y=a[i],b[i]
        for k in ('case_signature','conversation_id','config_id','family'):
            if x[k]!=y[k]: raise ValueError(f'Case mismatch {i}: {k}')
        if x['status']==y['status']=='ok': pairs.append((x,y))
    metrics=['strict_success','parameter_f1','contaminated_checkpoint','third_party_error','hypothetical_error','superseded_error','valid_update_recall']
    return {'a':a_rows[0]['arm'],'b':b_rows[0]['arm'],'difference_direction':'B minus A, percentage points',
            'a_n':len(a),'b_n':len(b),'matched_n':len(common),'matched_complete_n':len(pairs),
            'unmatched_a_n':len(a.keys()-b.keys()),'unmatched_b_n':len(b.keys()-a.keys()),
            'by_family':{f:{m:paired_metric([p for p in pairs if f=='ALL' or p[0]['family']==f],m,repeats) for m in metrics} for f in ['ALL',*FAMILIES]}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=5000)
    args=p.parse_args()
    if args.repeats<100: p.error('--repeats must be >= 100')
    groups=collections.defaultdict(dict)
    for path in args.traces:
        latest={(r['arm'],r['checkpoint_id']):r for r in read_jsonl(path)}
        for (arm,cid),r in latest.items():
            if cid in groups[arm] and groups[arm][cid]!=r: p.error(f'Duplicate incompatible trace: {arm} {cid}')
            groups[arm][cid]=r
    if len(groups)<2: p.error('At least two arms required')
    result=[compare(list(groups[a].values()),list(groups[b].values()),args.repeats) for a,b in itertools.combinations(sorted(groups),2)]
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(args.out)
if __name__=='__main__': main()
