"""Regression tests for action branches on original (potentially non-BPE) rollout IDs."""

import os
from pathlib import Path

import pytest

from verl.trainer.ppo.restoration_action_entropy import locate_restoration_action_branches


def tool_call(action):
    return f"<tool_call><function=restore_image><parameter=action>{action}</parameter></function></tool_call>"


@pytest.fixture(scope="module")
def qwen():
    from transformers import AutoTokenizer

    path = os.environ.get("RESTORATION_TEST_TOKENIZER")
    if not path:
        pytest.skip("set RESTORATION_TEST_TOKENIZER to a local Qwen3.5 tokenizer directory")
    return AutoTokenizer.from_pretrained(Path(path), local_files_only=True)


class CheckedTokenizer:
    is_fast = True

    def __init__(self, base, legal_suffixes):
        self.base = base
        self.legal_suffixes = legal_suffixes

    def decode(self, ids, **kwargs):
        return self.base.decode(ids, **kwargs)

    def __call__(self, text, **kwargs):
        assert text in self.legal_suffixes, f"unexpected encode of {text!r}"
        return self.base(text, **kwargs)


@pytest.mark.parametrize(("separator", "first_piece"), [(" ", " f"), ("(", "(f")])
def test_shared_noncanonical_tokens_and_merged_separator(qwen, separator, first_piece):
    def encode(text):
        return qwen.encode(text, add_special_tokens=False)

    action, near, other = "focalnet_dehaze", "focalnet_desnow", "stop"
    prefix = encode(f"<think>🐉 consider {action.upper()} and stop, then ") + encode("re") + encode("store")
    pieces = [first_piece, "o", "cal", "net", "_de", "h", "aze"]
    sampled = [token for piece in pieces for token in encode(piece)]
    assert len(sampled) == len(pieces)
    assert sampled != encode(separator + action)
    turn = prefix + sampled + encode(". Not stop.</think>" + tool_call(action))
    result = locate_restoration_action_branches(
        CheckedTokenizer(qwen, {separator + other, "snow"}),
        context_ids=encode("irrelevant full history " * 80),
        assistant_turn_ids=turn,
        legal_actions=[action, near, other],
    )
    assert result["status"] == "matched"
    assert result["failed_mentions"] == 1
    assert len(result["sites"]) == 1
    assert result["sites"][0]["nodes"] == [
        {"position": len(prefix), "token_ids": sorted([sampled[0], encode(separator + other)[0]])},
        {"position": len(prefix) + 5, "token_ids": sorted([sampled[5], encode("snow")[0]])},
    ]
    for node in result["sites"][0]["nodes"]:
        assert turn[node["position"]] in node["token_ids"]


@pytest.mark.parametrize(
    ("thinking", "xml", "actions", "expected"),
    [
        ("stop", "", ["stop", "idt"], "missing_or_ambiguous_tool_action"),
        ("stop", tool_call("stop") * 2, ["stop", "idt"], "missing_or_ambiguous_tool_action"),
        ("stopping", tool_call("stop"), ["stop", "idt"], "action_not_found_in_thinking"),
        ("stop", tool_call("stop"), ["stop", "stopping"], "ambiguous_boundary"),
    ],
)
def test_missing_or_ambiguous_decision_has_no_actor_nodes(qwen, thinking, xml, actions, expected):
    turn = qwen.encode("<think>" + thinking + "</think>" + xml, add_special_tokens=False)
    result = locate_restoration_action_branches(qwen, context_ids=[1], assistant_turn_ids=turn, legal_actions=actions)
    assert result["status"] == expected
    assert result["sites"] == []


@pytest.mark.parametrize('name,action', [('RIDCP','ridcp'), ('Real-ESRGAN','real_esrgan'),
                                        ('RealESRGAN','real_esrgan'), ('LightenDiffusion','lightdiff')])
def test_multi_surface_priority(qwen, name, action):
    text = f'<think>{name} or {action}</think>' + tool_call(action)
    ids = qwen.encode(text, add_special_tokens=False)
    result = locate_restoration_action_branches(qwen, context_ids=[1], assistant_turn_ids=ids,
                                               multi_surface=True, xml_fallback=True)
    assert result['status'] == 'matched' and len(result['sites']) == 2
    for site in result['sites']:
        assert len(site['paths']) == 17 and action in site['paths']
        assert site['span'][1] <= text.index('</think>')
        assert all(ids[n['position']] in n['token_ids'] for n in site['nodes'])


def test_xml_fallback_guard(qwen):
    def locate(xml):
        ids = qwen.encode('<think>Try another tool.</think>' + xml, add_special_tokens=False)
        return locate_restoration_action_branches(qwen, context_ids=[1], assistant_turn_ids=ids,
                                                 legal_actions=['ridcp', 'kanet'], multi_surface=True, xml_fallback=True)
    r = locate(tool_call('ridcp') + '<|im_end|>')
    assert not r['written'] and r['status'] == 'xml_fallback' and len(r['sites']) == 1
    for bad in [tool_call('stop'), tool_call('ridcp') * 2, tool_call('kanet') + 'junk']:
        assert not locate(bad)['sites']
