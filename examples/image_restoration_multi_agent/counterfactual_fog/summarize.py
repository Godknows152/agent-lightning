"""Reconstruct and verify matched pairs. Cluster bootstrap over images, not over tokens."""
import os
import sys
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from cf_design import MODEL, classify, decode, positions


def read(d, fn):
    return [json.loads(x) for x in (d/(fn+'.jsonl')).read_text().splitlines()]


def metrics(actions):
    ok = [a for a in actions if a]
    n = len(ok)
    freqs = Counter(ok)
    ent = -sum(c/n * math.log(c/n) for c in freqs.values())
    diff = (n*n - sum(c*c for c in freqs.values()))
    return dict(H=ent, unique=len(freqs), invalid=1-n/8, all_pair=diff/56,
                valid_pair=diff/(n*(n-1)) if n>1 else float('nan'))


def summary(values, draws):
    arr = np.array(values)
    assert np.all(np.isfinite(arr))
    means = arr[draws].mean(axis=1)
    return [round(x,6) for x in (arr.mean(),*np.percentile(means,[2.5,97.5]))]


def main():
    d = Path(os.environ['CF_ROOT'])/sys.argv[1]
    final = (d/'complete.json').exists()
    src = read(d,'source')
    acts = json.loads((d/'design.json').read_text())['actions']
    paired = read(d,'paired')
    audit = read(d,'audit')
    picked = {x['i']: x for x in src if x['positions']}
    print('source',len(src),Counter(x['reason'] for x in src),'selected',Counter(x['reason'] for x in picked.values()))
    assert len(picked) == sum(bool(x['positions']) for x in src)
    assert len(paired)==len(set(x['id'] for x in paired))
    traces = defaultdict(dict)
    for x in audit:
        key=tuple(x['key'])
        assert key not in traces[x['id']]
        traces[x['id']][key]=x
    print('paired',len(paired),'traces',len(traces),'nodes',len(audit),'max mass log error',max(x['values'][3] for x in audit))
    if final:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        assert len(paired)==len(picked)*48==len(traces)==json.loads((d/'complete.json').read_text())['done']
        for row in picked.values():
            assert positions(tok,row['ids'],acts)==(row['positions'],row['reason'])
    pairs=defaultdict(dict)
    for x in paired:
        i,site,temp,k=x['i'],x['site'],x['temp'],x['k']
        assert x['id']==f'{i}:{site}:{k}:{temp}' and x['seed']==504200+100*i+k
        node = picked[i]['positions'][site]
        assert x['cut']==node['cut']
        if final:
            text = decode(tok,picked[i]['ids'][:x['cut']]+x['ids'])
            assert text==x['text'] and classify(text,acts)==(x['action'],x['status'])
        expected = {tuple(k):v for k,v in node['forks'] if x['ids'][:len(k)]==k and len(x['ids'])>len(k)}
        actual = traces[x['id']]
        assert set(expected)==set(actual),(x['id'],expected,actual)
        for key,t in actual.items():
            assert t['temp']==temp and len(expected[key])==t['count']
            h0,h1,m,err,_=t['values']
            assert 0<=m<=1.00001 and err<1e-4 and h1>=h0-1e-5 and (temp!=1 or h0==h1)
        x['audit']=actual[()]['values']
        x['fork_hit']=x['ids'][0] in node['forks'][0][1]
        pairs[i,site,k][temp]=x
    rows=[]
    for i in picked:
        for site in ('xml','first','last'):
            p = [pairs[i,site,k] for k in range(8)]
            if not all(len(x)==2 for x in p):
                continue
            a,b=([x[t]['action'] for x in p] for t in (1,2))
            row=dict(i=i,site=site,kind=picked[i]['reason'],changed=np.mean([x!=y for x,y in zip(a,b)]),
                     token_changed=np.mean([x[1]['ids'][0]!=x[2]['ids'][0] for x in p]),
                     tv=sum(abs(a.count(x)-b.count(x)) for x in set(a+b))/16,
                     root_mass=np.mean([x[1]['audit'][2] for x in p]),
                     root_H1=np.mean([x[1]['audit'][0] for x in p]),root_H2=np.mean([x[2]['audit'][1] for x in p]),
                     root_hit=np.mean([x[t]['fork_hit'] for x in p for t in (1,2)]))
            for key,base in metrics(a).items():
                new=metrics(b)[key]
                row.update({key+'1':base,key+'2':new,'d'+key:new-base})
            rows.append(row)
    result={}
    for subset in ('all','distinct','single'):
        sub=[x for x in rows if subset=='all' or x['kind']==subset]
        ids=sorted(set(x['i'] for x in sub if sum(y['i']==x['i'] for y in sub)==3))
        if not ids:
            continue
        rng=np.random.default_rng(1213)
        draws=rng.integers(0,len(ids),(10000,len(ids)))
        result[subset]={'n':len(ids)}
        lookup={(x['i'],x['site']):x for x in sub}
        for site in ('xml','first','last'):
            group=[lookup[i,site] for i in ids]
            stats={}
            for key in group[0]:
                if key not in ('i','kind','site'):
                    vals=[x[key] for x in group]
                    if np.all(np.isfinite(vals)):
                        stats[key]=summary(vals,draws)
            result[subset][site]=stats
            print(subset,len(ids),site,{key:stats[key] if key in ('dH','dall_pair') else stats[key][0] for key in ['H1','H2','dH','unique1','unique2','invalid1','invalid2','all_pair1','all_pair2','dall_pair','changed','tv','root_H1','root_H2','root_mass','token_changed']})
        for x,y in [('first','last'),('first','xml'),('last','xml')]:
            result[subset][x+'-'+y]={key:summary([lookup[i,x][key]-lookup[i,y][key] for i in ids],draws) for key in ['dH','dall_pair','dunique','dinvalid']}
        print('contrast',subset,result[subset]['first-last'])
    for site in ('first','last','xml'):
        for t in (1,2):
            group=[x for x in paired if x['site']==site and x['temp']==t]
            print(site,t,Counter(x['status'] for x in group),Counter(x['action'] for x in group))
    if final:
        (d/'summary.json').write_text(json.dumps(result,indent=2))
        import csv
        with (d/'per_image.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('Verified complete: all source positions, token paths, temperatures, branch counts and labels')


if __name__=='__main__':
    main()
