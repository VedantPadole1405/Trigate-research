"""Controlled ungoverned baselines. Standard library only; project adapter supplies models.
Run `python run_baselines.py --help`. No data or model downloads occur here.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, importlib, json, math, random, statistics, time
from pathlib import Path
from typing import Any

FAMILIES = {'distractors': 139, 'corrections': 139, 'cross_tool': 120}
KINDS = ('third_party', 'hypothetical', 'superseded')
ARMS = ('Full-history', 'RAG-BGE')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except ValueError as e: raise ValueError(f'{path}:{line_no}: {e}') from e

def append_jsonl(path, row):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()

def validate_cases(cases, full=True):
    ids = set()
    for c in cases:
        for key in ('checkpoint_id', 'config_id', 'conversation_id', 'family', 'history', 'query_input', 'gold'):
            if key not in c: raise ValueError(f'Missing {key}: {c.get("checkpoint_id")}')
        cid = c['checkpoint_id']
        if not isinstance(cid, str) or not cid or cid in ids: raise ValueError(f'Invalid or duplicate ID: {cid}')
        ids.add(cid)
        if not c['conversation_id'] or not c['config_id']: raise ValueError(f'Empty cluster/config: {cid}')
        if c['family'] not in FAMILIES: raise ValueError(f'Unexpected family: {c["family"]}')
        if not isinstance(c['query_input'].get('query'), str): raise ValueError(f'Missing query: {cid}')
        if any(k in c['query_input'] for k in ('gold','expected','expected_call','expected_arguments','history','contaminants','updates')):
            raise ValueError(f'Gold or raw history in reader input: {cid}')
        turns = [t['turn_id'] for t in c['history']]
        if len(set(turns)) != len(turns): raise ValueError(f'Duplicate source turn: {cid}')
        if c['query_input'].get('query_turn_id') in turns: raise ValueError(f'Query included in history: {cid}')
        for t in c['history']:
            if not isinstance(t.get('content'), str): raise ValueError(f'Invalid turn text: {cid}')
        g = c['gold']
        if g.get('contamination_eligible') is True and not isinstance(g.get('contaminants'), list):
            raise ValueError(f'Eligible checkpoint needs explicit contaminants list: {cid}')
        for a in (g.get('contaminants') or []) + (g.get('updates') or []):
            if not isinstance(a.get('tool'), str) or not isinstance(a.get('path'), list) or not a['path'] or 'value' not in a:
                raise ValueError(f'Invalid gold annotation: {cid}: {a}')
        if any(a.get('kind') not in KINDS for a in (g.get('contaminants') or [])):
            raise ValueError(f'Unknown contamination kind: {cid}')
    if full:
        counts = collections.Counter(c['family'] for c in cases)
        if counts != FAMILIES or len({c['config_id'] for c in cases}) != 70:
            raise ValueError(f'Frozen subset mismatch: {counts}; expected {FAMILIES} and 70 configurations')

class DenseRetriever:
    """Optional dense cosine retrieval helper. Prefer native rag_bge when available.
    embed: function(list[str]) -> list of dense vectors; actual BGE model lives in adapter.
    Returns ranked source turn IDs. Cache vectors by exact input string, not gold or ID.
    """
    def __init__(self, embed, top_k, batch_size=64):
        if top_k < 1 or batch_size < 1: raise ValueError('Positive top_k and batch_size required')
        self.embed, self.top_k, self.batch_size, self.cache = embed, top_k, batch_size, {}
    def vectors(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for i in range(0, len(missing), self.batch_size):
            batch = missing[i:i+self.batch_size]
            vals = list(self.embed(batch))
            if len(vals) != len(batch): raise ValueError('Embedding batch size mismatch')
            for t, v in zip(batch, vals):
                v = [float(x) for x in v]; norm = math.sqrt(sum(x*x for x in v))
                if not v or not math.isfinite(norm) or norm == 0: raise ValueError('Invalid embedding')
                self.cache[t] = [x/norm for x in v]
        return [self.cache[t] for t in texts]
    def __call__(self, public_case):
        history = public_case['history']
        if not history: return []
        q, *vs = self.vectors([public_case['query_input']['query']] + [t['content'] for t in history])
        if any(len(v) != len(q) for v in vs): raise ValueError('Embedding dimension mismatch')
        order = sorted(range(len(vs)), key=lambda i: (-sum(a*b for a,b in zip(q, vs[i])), i))
        return [history[i]['turn_id'] for i in order[:self.top_k]]

def select_context(arm, case, retrieve):
    history = case['history']
    if arm == 'Full-history': return list(history)
    # Retrieval receives only permissible inputs, never the gold annotation.
    public = {'checkpoint_id': case['checkpoint_id'], 'query_input': case['query_input'], 'history': history}
    ids = list(retrieve(public))
    by_id = {t['turn_id']: t for t in history}
    if len(ids) != len(set(ids)) or any(i not in by_id for i in ids):
        raise ValueError('Retriever returned duplicates or non-history turns')
    return [by_id[i] for i in ids]

_MISSING = object()
def get_path(obj, path):
    for p in path:
        if isinstance(obj, dict) and isinstance(p, str) and p in obj: obj = obj[p]
        elif isinstance(obj, list) and isinstance(p, int) and 0 <= p < len(obj): obj = obj[p]
        else: return _MISSING
    return obj

def same(a,b):
    # Typed exact match; canonicalize tool names / field values in adapter if native scorer requires it.
    if a is _MISSING: return False
    return digest(a) == digest(b)

def matches(call, ann):
    return call['tool'] == ann['tool'] and same(get_path(call['arguments'], ann['path']), ann['value'])

def argument_diagnostics(gold, calls):
    """Only count explicitly annotated, demonstrably wrong values. Unknown is not zero."""
    eligible = gold.get('contamination_eligible') is True
    forbidden = gold.get('contaminants', []) if eligible else []
    bad_calls = sum(any(matches(c,a) for a in forbidden) for c in calls) if eligible else None
    kinds = {k: (int(any(matches(c,a) for c in calls for a in forbidden if a['kind']==k)) if eligible else None) for k in KINDS}
    updates = gold.get('updates')  # null/missing = unannotated, [] = no expected updates
    hits = sum(any(matches(c,a) for c in calls) for a in updates) if updates is not None else None
    return {'contamination_eligible': eligible, 'contaminated_checkpoint': int(bad_calls>0) if eligible else None,
            'contaminated_calls': bad_calls, 'eligible_emitted_calls': len(calls) if eligible else None,
            **{k+'_error': v for k,v in kinds.items()}, 'valid_update_hits': hits,
            'valid_update_n': len(updates) if updates is not None else None}

def measure(case, arm, adapter, common_signature):
    base = {'checkpoint_id':case['checkpoint_id'], 'config_id':case['config_id'], 'conversation_id':case['conversation_id'],
            'family':case['family'], 'arm':arm, 'common_signature':common_signature, 'case_signature':digest(case)}
    try:
        start = time.perf_counter()
        context = select_context(arm, case, adapter.retrieve_bge)
        retrieved = time.perf_counter()
        # No gold and no full-history bypass are passed to the native reader.
        prediction = adapter.predict(case['query_input'], context, arm)
        end = time.perf_counter()
        calls = prediction['calls']
        if not isinstance(calls,list) or any(not isinstance(c.get('tool'),str) or not isinstance(c.get('arguments'),dict) for c in calls):
            raise ValueError('predict must return canonical calls list (empty for clarification/no call)')
        metrics = adapter.score(case, prediction)
        f1 = metrics.get('parameter_f1')
        if metrics['strict_success'] not in (0,1) or (f1 is not None and not 0 <= float(f1) <= 1):
            raise ValueError('Native score must return strict_success in {0,1}, parameter_f1 in [0,1]')
        return {**base, 'status':'ok', 'retrieved_turn_ids':[t['turn_id'] for t in context],
                'reader_context':context, 'prediction':prediction, 'strict_success':int(metrics['strict_success']),
                'parameter_f1':float(f1) if f1 is not None else None, 'native_metrics':metrics,
                'unnecessary_clarification':metrics.get('unnecessary_clarification'),
                'retrieval_ms':(retrieved-start)*1000, 'reader_and_adapter_ms':(end-retrieved)*1000,
                'query_ms':(end-start)*1000, 'raw_context_bytes':sum(len(t['content'].encode('utf-8')) for t in context),
                'reader_input_tokens':prediction.get('reader_input_tokens'), 'reader_output_tokens':prediction.get('reader_output_tokens'),
                'known_total_llm_tokens':prediction.get('known_total_llm_tokens'),
                'generative_write_tokens':0, 'emitted_calls':len(calls), **argument_diagnostics(case['gold'],calls)}
    except Exception as e:
        return {**base, 'status':'error', 'error':f'{type(e).__name__}: {e}'}

def ratio(a,b): return a/b if b else None

def summarize(rows):
    ok=[r for r in rows if r['status']=='ok']; eligible=[r for r in ok if r['contamination_eligible']]
    def mean(k):
        v=[r[k] for r in ok if r.get(k) is not None]; return statistics.mean(v) if v else None
    updates=[r for r in ok if r.get('valid_update_n') is not None]
    bad=sum(r['contaminated_checkpoint'] for r in eligible); bad_calls=sum(r['contaminated_calls'] for r in eligible)
    call_n=sum(r['eligible_emitted_calls'] for r in eligible); update_n=sum(r['valid_update_n'] for r in updates)
    return {'n':len(rows), 'completed':len(ok), 'errors':len(rows)-len(ok), 'strict_success_n':sum(r['strict_success'] for r in ok),
            'strict_success_completed':mean('strict_success'), 'strict_success_all_conservative':ratio(sum(r['strict_success'] for r in ok),len(rows)),
            'parameter_f1':mean('parameter_f1'), 'parameter_f1_n':sum(r.get('parameter_f1') is not None for r in ok),
            'unnecessary_clarification_rate':mean('unnecessary_clarification'),
            'contamination_eligible_n':len(eligible),
            'contaminated_checkpoints':bad, 'contamination_per_checkpoint':ratio(bad,len(eligible)),
            'eligible_emitted_calls':call_n, 'contaminated_calls':bad_calls, 'contamination_per_emitted_call':ratio(bad_calls,call_n),
            **{k+'_error_rate':mean(k+'_error') for k in KINDS},
            'valid_update_n':update_n,'valid_update_recall':ratio(sum(r['valid_update_hits'] for r in updates),update_n),
            'reader_input_tokens_mean':mean('reader_input_tokens'), 'reader_output_tokens_mean':mean('reader_output_tokens'),
            'reader_input_tokens_n':sum(r.get('reader_input_tokens') is not None for r in ok),
            'known_total_llm_tokens_mean':mean('known_total_llm_tokens'),
            'known_total_llm_tokens_n':sum(r.get('known_total_llm_tokens') is not None for r in ok),
            'raw_context_bytes_mean':mean('raw_context_bytes'), 'query_ms_mean':mean('query_ms'),
            'retrieval_ms_mean':mean('retrieval_ms'), 'generative_write_tokens_mean':mean('generative_write_tokens'),
            'emitted_calls_mean':mean('emitted_calls')}

def summarize_groups(rows):
    return [{'arm':arm,'family':family,**summarize([r for r in rows if r['arm']==arm and (family=='ALL' or r['family']==family)])}
            for arm in sorted({r['arm'] for r in rows}) for family in ['ALL',*FAMILIES]]

def write_summary(path, rows):
    groups=summarize_groups(rows)
    if not groups: return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(groups[0])); w.writeheader(); w.writerows(groups)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter',required=True,help='Importable project adapter module, e.g. regression_adapter')
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--limit',type=int,help='Smoke only; still validates all 398 before slicing')
    p.add_argument('--reader-reference',type=Path,help='Archived reader configuration and ordered routing for the live comparison')
    p.add_argument('--contract-smoke',action='store_true',help='Exercise six native retrieval/scoring checkpoints with a test reader and no LLM inference')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.contract_smoke and (args.limit != 6 or args.reader_reference is not None):
        p.error('--contract-smoke requires --limit 6 and cannot use a live reader reference')
    adapter=importlib.import_module(args.adapter)
    if hasattr(adapter, 'initialize'):
        try:
            adapter.initialize(reader_reference=args.reader_reference, contract_smoke=args.contract_smoke)
        except (ValueError, KeyError, TypeError) as e:
            p.error(str(e))
    elif args.reader_reference or args.contract_smoke:
        p.error('This adapter has no reader configuration hook')
    cases=list(adapter.load_cases(args.manifest)); validate_cases(cases)
    if args.limit is not None:
        if args.limit<1: p.error('--limit must be positive')
        groups=[[c for c in cases if c['family']==family] for family in FAMILIES]
        if args.limit == 6:
            # Run a short and long prefix from different configurations in each family.
            short = [group[0] for group in groups]
            long = [max((c for c in group if c['config_id'] != first['config_id']),
                        key=lambda c: (len(c['history']), len(c['query_input']['tools'])))
                    for group, first in zip(groups, short)]
            cases = short + long
        else:
            queues=[collections.deque(group) for group in groups]
            selected=[]
            while any(queues) and len(selected)<args.limit:
                for q in queues:
                    if q and len(selected)<args.limit: selected.append(q.popleft())
            cases=selected
    metadata=adapter.configuration()
    for k in ('common','rag_bge','adapter_revision'):
        if k not in metadata: raise ValueError('configuration() needs '+k)
    for k in ('reader','decoding','router','reader_prompt','scorer','input_protocol','schema_registry'):
        if k not in metadata['common']: raise ValueError('configuration.common needs '+k)
    common_sig=digest({'common':metadata['common'],'cases':sorted((c['checkpoint_id'],digest(c)) for c in cases)})
    settings={'common_signature':common_sig,'metadata':metadata,'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'adapter':args.adapter,'limit':args.limit,'arms':args.arms}
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=args.out/'run_config.json'; log=args.out/'queries.jsonl'
    if cfg.exists() or log.exists():
        if not args.resume: p.error('Output already exists; use --resume or new --out')
        if not cfg.exists() or json.loads(cfg.read_text(encoding='utf-8'))!=settings: p.error('Run configuration changed; use a new --out')
    else: cfg.write_text(json.dumps(settings,indent=2),encoding='utf-8')
    latest={(r['arm'],r['checkpoint_id']):r for r in read_jsonl(log)} if log.exists() else {}
    for c in cases:
        for arm in args.arms:
            key=(arm,c['checkpoint_id']); old=latest.get(key)
            if old and old['status']=='ok': continue
            row=measure(c,arm,adapter,common_sig); append_jsonl(log,row); latest[key]=row
            print(f'{arm} {c["checkpoint_id"]}: {row["status"]} {row.get("strict_success",row.get("error",""))}',flush=True)
    rows=list(latest.values()); write_summary(args.out/'summary.csv',rows)
    errors=sum(r['status']!='ok' for r in rows)
    print(f'Finished {len(rows)} method-checkpoints, {errors} errors. {args.out / "summary.csv"}')
    return 1 if errors else 0

if __name__=='__main__': raise SystemExit(main())
