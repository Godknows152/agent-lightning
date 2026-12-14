"""Build first-turn matched branch contexts without retokenizing sampled prefixes."""
import re
from collections import defaultdict
from pathlib import Path

MODEL = '/home/LXJ/Python_Projects/Models/Qwen3.5-9B'
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'old_verl_grpo/data/1208/fog_val.parquet'
CALL = re.compile(r'<tool_call>\s*<function=restore_image>\s*<parameter\s*=\s*action\s*>\s*([^<\s]+)\s*</parameter>\s*</function>\s*</tool_call>')


def prompt(proc):
    from agents.prompts import build_expert_single_step_sft_system_prompt as system
    from agents.prompts import build_expert_single_step_sft_user_prompt as user
    from schemas import ExpertName
    from tool_registry import ToolRegistry
    reg = ToolRegistry.from_yaml(ROOT/'config/tools.yaml')
    schema = reg.build_tool_schema(include_stop=True)
    names = schema['function']['parameters']['properties']['action']['enum']
    actions = [a for a in names if a != 'stop']
    assert len(set(actions)) == 16
    messages = [{'role':'system','content':system(ExpertName.FOG, reg)},
                {'role':'user','content':[{'type':'image'}, {'type':'text','text':user().removeprefix('<image>\n')}]}]
    text = proc.apply_chat_template(messages, tools=[schema], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=True)
    assert text.endswith('<think>\n') and text.count('<|image_pad|>') == 1
    return text, actions


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def classify(text, actions):
    text = text.removesuffix('<|im_end|>').strip()
    match = CALL.search(text)
    if not match or text.count('</think>') != 1 or text.count('<tool_call>') != 1:
        return None, 'format'
    if not text[:match.start()].rstrip().endswith('</think>') or text[match.end():].strip():
        return None, 'suffix_or_body'
    action = match[1]
    if action not in actions:
        return None, 'stop' if action == 'stop' else 'illegal'
    return action, 'ok'


def branch(tok, ids, text, span, name, actions):
    start, end = span
    left, right = 0, len(ids)
    while left+1 < right:
        m = (left+right)//2
        if len(decode(tok, ids[:m])) <= start:
            left = m
        else:
            right = m
    base = decode(tok, ids[:left])
    assert text.startswith(base) and len(base) <= start
    cur, pieces = len(base), []
    for token in ids[left:]:
        part = decode(tok, [token])
        assert part and text.startswith(part, cur)
        pieces.append(part)
        cur += len(part)
        if cur >= end:
            break
    assert cur >= end and text[start:end] == name
    # Keep leading separators merged into sampled tokens. For alternatives, reuse the
    # longest compatible sampled token sequence, then encode the divergent suffix.
    paths = {}
    for a in actions:
        surface = text[len(base):start] + a + text[end:cur]
        rest = surface
        n = 0
        for part in pieces:
            if not rest.startswith(part):
                break
            rest = rest[len(part):]
            n += 1
        path = ids[left:left+n] + (tok.encode(rest, add_special_tokens=False) if rest else [])
        assert decode(tok,path) == surface
        paths[a] = path
    assert paths[name] == ids[left:left+len(pieces)]
    children = defaultdict(set)
    for path in paths.values():
        for j, token in enumerate(path):
            children[tuple(path[:j])].add(token)
    assert all(tuple(path) not in children for path in paths.values())
    forks = [[list(k),sorted(v)] for k,v in children.items() if len(v)>1]
    assert forks[0][0] == [] and ids[left] in forks[0][1]
    return {'cut':left, 'span':list(span), 'forks':forks}


def positions(tok, ids, actions):
    text = decode(tok, ids)
    a, reason = classify(text, actions)
    if not a:
        return {}, reason
    bound = text.index('</think>')
    hits = list(re.finditer(r'(?<![a-zA-Z0-9_])'+re.escape(a)+r'(?![a-zA-Z0-9_])',text[:bound],re.I))
    if not hits:
        return {}, 'no_mention'
    if hits[0][0] != a or hits[-1][0] != a:
        return {}, 'noncanonical_case'
    spans = dict(first=hits[0].span(),last=hits[-1].span(),xml=CALL.search(text).span(1))
    result = {k:branch(tok,ids,text,span,a,actions) for k,span in spans.items()}
    return result, 'distinct' if len(hits)>1 else 'single'
