"""Extra paired checks, including fixed-draw sensitivity and identical-position controls."""
from collections import Counter,defaultdict
from pathlib import Path
import json,os,sys
import numpy as np
from summarize import read,summary


def verify(d):
    pairs=defaultdict(dict)
    source={x['i']:x for x in read(d,'source') if x['positions']}
    roots={x['id']:x['values'] for x in read(d,'audit') if not x['key']}
    for r in read(d,'paired'):
        pairs[r['i'],r['site'],r['k']][r['temp']]=r
    ids=[i for i in sorted(source) if all(len(pairs[i,s,k])==2 for s in ('first','last','xml') for k in range(8))]
    result={}
    for site in ('first','last','xml'):
        stats=Counter(); measures=[]; gaps=[]; vs=[]; dists=[]
        for i in ids:
            rows=[pairs[i,site,k] for k in range(8)]
            same=[p for p in rows if p[1]['action'] and p[2]['action']]
            denom=len(same)*(len(same)-1)//2
            def different(t):
                return sum(a[t]['action']!=b[t]['action'] for j,a in enumerate(same) for b in same[:j])
            if denom:
                measures.append((different(2)-different(1))/denom)
            for p in rows:
                a,b=p[1],p[2]
                stats['pairs']+=1
                stats['both_valid']+=bool(a['action'] and b['action'])
                stats['valid_switch']+=bool(a['action'] and b['action'] and a['action']!=b['action'])
                stats['both_invalid']+=not a['action'] and not b['action']
                stats['invalid_to_valid']+=bool(b['action'] and not a['action'])
                stats['valid_to_invalid']+=bool(a['action'] and not b['action'])
                stats['length1']+=a['finish']=='length'
                stats['length2']+=b['finish']=='length'
                stats['exact_same']+=a['ids']==b['ids']
                stats['first_token_switch']+=a['ids'][0]!=b['ids'][0]
                va,vb=roots[a['id']],roots[b['id']]
                gaps.append(abs(va[2]-vb[2]));vs.append(abs(va[0]-vb[0]));dists.append(va[4])
        rng=np.random.default_rng(1213)
        result[site]=dict(stats, common_n=len(measures), common_delta=summary(np.array(measures),rng.integers(0,len(measures),(10000,len(measures)))) if measures else None,
                          mean_top1=np.mean(dists), mass_gaps=np.percentile(gaps,[50,95,100]).tolist(), H_gaps=np.percentile(vs,[50,95,100]).tolist())
    shared=[i for i in ids if source[i]['reason']=='single']
    result['shared']=dict(images=shared,n=len(shared)*16,same_action=sum(pairs[i,'first',k][t]['action']==pairs[i,'last',k][t]['action'] for i in shared for k in range(8) for t in [1,2]))
    print('images',len(ids));print(json.dumps(result,indent=1))
    if (d/'complete.json').exists():
        (d/'checks.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    verify(Path(os.environ['CF_ROOT'])/sys.argv[1])
