"""Single-GPU paired local-temperature intervention for Fog, first turn only."""
import io
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from hashlib import sha256

from cf_design import DATA, MODEL, classify, decode, positions, prompt


def main():
    from transformers import AutoProcessor
    from PIL import Image
    import pyarrow.parquet as pq
    import torch
    from cf_local import rescale
    from vllm import LLM, SamplingParams
    out = Path(os.environ['CF_OUT'])
    start = time.monotonic()
    def log(*x):
        print(round(time.monotonic()-start,1), *x, flush=True)
    def save(name, row):
        with (out/(name+'.jsonl')).open('a') as f:
            print(json.dumps(row,ensure_ascii=False),file=f)
    def load(name):
        return [json.loads(x) for x in (out/(name+'.jsonl')).open()]
    z = torch.tensor([8., 5., 1., 4.])
    w = z.clone()
    w[:2] = rescale(z[:2], 2.)
    assert torch.allclose(w.softmax(0)[2:],z.softmax(0)[2:]) and w[0]-w[1] == 1.5
    proc = AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    tok = proc.tokenizer
    message, actions = prompt(proc)
    prompt_ids = tok.encode(message,add_special_tokens=False)
    assert tok.eos_token == '<|im_end|>'
    def request(i, prefix):
        return dict(prompt_token_ids=prompt_ids+prefix, multi_modal_data={'image':images[i]})
    def params(seed, budget, cf=None):
        return SamplingParams(temperature=1.,top_p=1.,top_k=-1,seed=seed,max_tokens=budget,
                              skip_special_tokens=False,extra_args={'cf':cf} if cf else None)
    rows = pq.read_table(DATA,columns=['images','extra_info']).slice(0,64).to_pylist()
    images = [Image.open(io.BytesIO(x['images'][0]['bytes'])).convert('RGB') for x in rows]
    assert len(images)==64 and all(im.size==(512,512) for im in images)
    hashes = [sha256(im.tobytes()).hexdigest() for im in images]
    assert len(set(hashes)) == 64
    for i,row in enumerate(rows):
        save('inputs',dict(i=i,sample=row['extra_info']['sample_id'],hash=hashes[i]))
    (out/'prompt.txt').write_text(message)
    (out/'design.json').write_text(json.dumps(dict(model=MODEL,data=str(DATA),actions=actions,base=1,local=2,
        budget=2500,max_source_attempts=4,replicates=8,selector='first aligned source, irrespective of repeat count',
        files={p.name:sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py')}),indent=2))
    from verl.trainer.ppo.restoration_action_entropy import locate_restoration_action_branches
    for a in actions:
        text = f'Compare {a} now. Choose {a}.\n</think>\n<tool_call>\n<function=restore_image>\n<parameter=action>\n{a}\n</parameter>\n</function>\n</tool_call>'
        ids = tok.encode(text,add_special_tokens=False)
        pos,reason = positions(tok,ids,actions)
        assert reason=='distinct' and pos['first']['cut']<pos['last']['cut']<pos['xml']['cut']
        orig=locate_restoration_action_branches(tok,context_ids=prompt_ids,assistant_turn_ids=ids,legal_actions=actions)
        for site, key in zip(orig['sites'], ('first', 'last'), strict=True):
            assert site['nodes'][0] == dict(position=pos[key]['cut'], token_ids=pos[key]['forks'][0][1])
    log('CPU checks OK; actions, images, prompt tokens:',len(actions),len(images),len(prompt_ids))
    assert os.environ['CUDA_VISIBLE_DEVICES'].isdigit()
    gpu=os.environ['CF_UUID']
    assert gpu.startswith('GPU-') and ',' not in gpu
    assert gpu not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
    log('loading',gpu)
    engine = LLM(model=MODEL, tensor_parallel_size=1,dtype='bfloat16',max_model_len=4608,
                 gpu_memory_utilization=0.78,max_num_seqs=128,max_num_batched_tokens=8192,
                 limit_mm_per_prompt={'image':1,'video':0},seed=42,generation_config='vllm',
                 logits_processors=['cf_local:LocalTemperature'], async_scheduling=False,
                 enable_chunked_prefill=False, enable_prefix_caching=False, enforce_eager=True, disable_log_stats=True)
    picked = {}
    frozen=out.parent/'trial02'
    if (frozen/'source.jsonl').is_file():
        for f in ('inputs.jsonl','prompt.txt'):
            assert (frozen/f).read_bytes()==(out/f).read_bytes()
        for line in (frozen/'source.jsonl').read_text().splitlines():
            rec=json.loads(line)
            save('source',rec)
            if rec['positions']:
                assert positions(tok,rec['ids'],actions)==(rec['positions'],rec['reason'])
                picked[rec['i']]=rec
        assert len(picked)==64
        log('64 frozen sources verified')
    for attempt in range(4):
        idx=[i for i in range(64) if i not in picked]
        if not idx:
            break
        answers=engine.generate([request(i,[]) for i in idx],[params(20000+100*attempt+i,2500) for i in idx],use_tqdm=False)
        counts=Counter()
        for i, ans in zip(idx,answers,strict=True):
            ids = list(ans.outputs[0].token_ids)
            pos,reason=positions(tok,ids,actions)
            counts[reason]+=1
            rec=dict(i=i,attempt=attempt,ids=ids,text=decode(tok,ids),reason=reason,positions=pos,
                     finish=ans.outputs[0].finish_reason,prompt_length=len(ans.prompt_token_ids))
            save('source',rec)
            if pos:
                picked[i]=rec
        log('sources',attempt,counts,'picked',len(picked))
    assert picked
    ordered=sorted(picked,key=lambda i:(picked[i]['reason']!='distinct',i))
    chunks = [ordered[:1]]+[ordered[j:j+16] for j in range(1,len(ordered),16)]
    done=0
    for chunk in chunks:
        if not chunk:
            continue
        jobs=[]
        for i in chunk:
            rec = picked[i]
            for site in ('first','last','xml'):
                node = rec['positions'][site]
                cut = node['cut']
                prefix=rec['ids'][:cut]
                for k in range(8):
                    seed=504200+i*100+k
                    for temp in (1,2):
                        tag=f'{i}:{site}:{k}:{temp}'
                        spec=dict(id=tag,temp=temp,forks=node['forks'])
                        jobs.append((request(i,prefix),params(seed,2500-cut,spec),
                                     dict(i=i,id=tag,site=site,seed=seed,temp=temp,k=k,cut=cut)))
        answers=engine.generate([j[0] for j in jobs],[j[1] for j in jobs],use_tqdm=False)
        for (_,_,job),ans in zip(jobs,answers,strict=True):
            src = picked[job['i']]
            prefix = src['ids'][:job['cut']]
            assert len(ans.prompt_token_ids)==src['prompt_length']+len(prefix)
            assert not prefix or list(ans.prompt_token_ids)[-len(prefix):]==prefix
            output=ans.outputs[0]
            new=list(output.token_ids)
            text=decode(tok,prefix+new)
            action,status=classify(text,actions)
            save('paired',dict(**job,ids=new,finish=output.finish_reason,text=text,action=action,status=status))
        done+=len(jobs)
        audit=load('audit')
        roots={x['id']:x for x in audit if not x['key']}
        assert sum(not x["key"] for x in audit)==done
        assert len(roots)==done, (len(roots),done)
        assert max(x['values'][3] for x in audit)<1e-4
        assert all(x['values'][1]+1e-5>=x['values'][0] for x in audit)
        assert any(x['temp']==2 and x['values'][1]-x['values'][0]>1e-6 for x in audit)
        log('verified',done,'/',len(picked)*48,'root interventions + controls;',len(audit),'nodes')
    (out/'complete.json').write_text(json.dumps(dict(picked=sorted(picked),done=done,elapsed=time.monotonic()-start)))
    log('COMPLETE')


if __name__ == '__main__':
    main()
