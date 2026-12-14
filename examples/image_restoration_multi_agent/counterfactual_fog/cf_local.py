"""Mass-preserving local temperature, applied only while inside the chosen action trie."""
import json
import os
from pathlib import Path

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


def rescale(z, temperature):
    flat = z / temperature
    return flat + (z.logsumexp(0) - flat.logsumexp(0))


class LocalTemperature(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        cf = (params.extra_args or {}).get('cf')
        if not cf:
            return None
        forks = {tuple(k): v for k, v in cf['forks']}
        longest = max(map(len, forks))
        temp = cf['temp']


        def apply_local(output_ids, logits):
            if len(output_ids) > longest:
                return logits
            key = tuple(output_ids)
            ids = forks.get(key)
            if not ids:
                return logits
            z = logits[ids].float()
            before = z.logsumexp(0)
            total = logits.float().logsumexp(0)
            if temp != 1:
                logits[ids] = rescale(z, temp).to(logits.dtype)
            changed = logits[ids].float()
            if ids:
                def entropy(x):
                    return -(x.softmax(0) * x.log_softmax(0)).sum()
                vals = torch.stack([entropy(z), entropy(changed), (before-total).exp(),
                                    (before-changed.logsumexp(0)).abs(), z.softmax(0).max()]).tolist()
                record = dict(id=cf['id'], key=list(key), temp=temp, values=vals, count=len(ids))
                with (Path(os.environ['CF_OUT'])/'audit.jsonl').open('a') as f:
                    print(json.dumps(record), file=f)
            return logits
        return apply_local
