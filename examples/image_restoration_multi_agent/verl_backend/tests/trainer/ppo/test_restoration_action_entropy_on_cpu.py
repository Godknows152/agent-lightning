# Copyright 2026 Microsoft Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from tensordict import TensorDict

from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
)
from verl.trainer.ppo.restoration_action_entropy import (
    ALL_TURN_RESTORATION_ACTIONS,
    FIRST_TURN_RESTORATION_ACTIONS,
    CANONICAL_THINKING_ACTION_SURFACES,
    action_sequence_entropies,
    find_called_restoration_action,
    locate_restoration_action_branches,
)
from verl.trainer.ppo.restoration_action_text import inspect_restoration_turn
from verl.utils import tensordict_utils as tu
from verl.workers.utils import losses
from verl.workers.utils.padding import left_right_2_no_padding
from verl.workers.engine.fsdp.transformer_impl import (
    FSDPEngineWithLMHead,
    _build_decision_action_candidate_chunk,
    _max_entropy_mentions,
)




class _CharTokenizer:
    is_fast = True

    def encode(self, text, **_kwargs):
        return [ord(char) + 1 for char in text]

    def decode(self, token_ids, **_kwargs):
        return "".join(chr(token_id - 1) for token_id in token_ids)

    def __call__(self, text, **_kwargs):
        return {
            "input_ids": [ord(char) + 1 for char in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


def test_first_turn_full_action_loss_packs_all_mentions_and_ignores_later_calls():
    tokenizer = _CharTokenizer()
    thought = "ridcp, scunet; choose ridcp, not scunet.</think>"
    call = "<tool_call><function=restore_image><parameter=action>ridcp</parameter></function></tool_call>"
    for first, expected in [(thought + call, 1.0), (thought, 0.0)]:
        responses = torch.tensor([tokenizer.encode(first + "|" + thought + call)])
        mask = torch.ones_like(responses)
        mask[0, len(first)] = 0
        batch = SimpleNamespace(batch={
            "prompts": torch.tensor([[9]]),
            "attention_mask": torch.ones(1, responses.shape[1] + 1),
            "responses": responses,
            "response_mask": mask,
        })
        data, rate = RayPPOTrainer._compute_decision_action_metadata(SimpleNamespace(tokenizer=tokenizer), batch)
        assert rate == expected
        assert data["decision_point_mask"].sum() == expected
        if expected:
            assert data["decision_point_sequence_index"].tolist() == [[1, 1 + thought.rindex("ridcp")]]
            assert data["decision_action_token_ids"].shape[:3] == (1, 2, 16)


def test_branch_locator_keeps_each_thinking_mention_of_xml_action():
    context = "SYS:"
    turn = (
        "<think>compare fox with fog; choose fox</think>"
        "<tool_call><function=restore_image><parameter=action>fox</parameter></function></tool_call>"
    )
    result = locate_restoration_action_branches(
        _CharTokenizer(),
        context_ids=[ord(char) + 1 for char in context],
        assistant_turn_ids=[ord(char) + 1 for char in turn],
        legal_actions=["fog", "fox"],
    )

    assert result["status"] == "matched"
    assert result["action"] == "fox"
    sites = result["sites"]
    assert [s["nodes"][0]["position"] for s in sites] == [turn.index("fox") + 2, turn.index("choose fox") + 9]
    assert all(s["nodes"][0]["token_ids"] == [ord("g") + 1, ord("x") + 1] for s in sites)


def test_branch_locator_fails_closed_when_xml_action_is_not_mentioned_in_thinking():
    context = "SYS:"
    turn = (
        "<think>choose the second candidate</think>"
        "<tool_call><function=restore_image><parameter=action>fox</parameter></function></tool_call>"
    )
    result = locate_restoration_action_branches(
        _CharTokenizer(),
        context_ids=[ord(char) + 1 for char in context],
        assistant_turn_ids=[ord(char) + 1 for char in turn],
        legal_actions=["fog", "fox"],
    )

    assert result["status"] == "action_not_found_in_thinking"
    assert result["sites"] == []


def test_action_entropy_surfaces_match_shared_tool_registry() -> None:
    tools_config = Path(__file__).resolve().parents[4] / "config" / "tools.yaml"
    payload = yaml.safe_load(tools_config.read_text(encoding="utf-8"))
    registry_surfaces = {item["name"]: item["model_name"] for item in payload["tools"] if item.get("enabled", True)}

    assert dict(CANONICAL_THINKING_ACTION_SURFACES) == registry_surfaces


def test_complete_action_entropy_is_normalized_and_differentiable():
    sequence_scores = torch.tensor(
        [[math.log(0.7), math.log(0.2), math.log(0.1)]],
        dtype=torch.float32,
        requires_grad=True,
    )

    raw_entropy, normalized_entropy = action_sequence_entropies(sequence_scores)
    (-normalized_entropy.mean()).backward()

    assert raw_entropy.item() == pytest.approx(0.801819, abs=1e-6)
    assert normalized_entropy.item() == pytest.approx(0.729847, abs=1e-6)
    assert sequence_scores.grad is not None
    assert torch.isfinite(sequence_scores.grad).all()
    assert not torch.allclose(sequence_scores.grad, torch.zeros_like(sequence_scores.grad))


def test_uniform_complete_action_distribution_has_unit_normalized_entropy():
    scores = torch.zeros(2, len(FIRST_TURN_RESTORATION_ACTIONS))

    raw_entropy, normalized_entropy = action_sequence_entropies(scores)

    assert torch.allclose(raw_entropy, torch.full((2,), math.log(16)))
    assert torch.allclose(normalized_entropy, torch.ones(2))








def test_turn_detector_uses_the_xml_action_to_disambiguate_thinking_text():
    text = (
        "I considered focalnet_dehaze and stop, but I will select focalnet_dehaze now.\n"
        "</think>\n<tool_call><function=restore_image><parameter=action>\n"
        "focalnet_dehaze\n</parameter></function></tool_call>"
    )

    assert find_called_restoration_action(text) == "focalnet_dehaze"
    decision = inspect_restoration_turn(
        text,
        legal_actions=ALL_TURN_RESTORATION_ACTIONS,
    )
    assert [span[0] for span in decision.spans] == [text.index("focalnet_dehaze"), text.index("focalnet_dehaze now")]


def test_stop_decision_does_not_match_stopping_as_a_substring():
    text = (
        "I will inspect the result before stopping. I will stop now.\n"
        "</think><tool_call><function=restore_image><parameter=action>stop</parameter>"
        "</function></tool_call>"
    )

    decision = inspect_restoration_turn(
        text,
        legal_actions=ALL_TURN_RESTORATION_ACTIONS,
    )

    assert len(decision.spans) == 1 and decision.spans[0][0] == text.index("stop now")






def test_candidate_builder_replaces_selected_branch_and_preserves_token_positions():
    input_values = torch.tensor([10, 11, 20, 21], dtype=torch.long)
    offsets = torch.tensor([0, 4], dtype=torch.int64)
    input_ids = torch.nested.nested_tensor_from_jagged(input_values, offsets)
    position_ids = torch.nested.nested_tensor_from_jagged(torch.arange(4), offsets)
    action_token_ids = torch.tensor([[[30, 0], [40, 41]]], dtype=torch.long)
    action_token_mask = torch.tensor([[[True, False], [True, True]]])

    candidate_batch = _build_decision_action_candidate_chunk(
        input_ids,
        position_ids,
        torch.tensor([2]),
        action_token_ids,
        action_token_mask,
        [0, 1],
        pad_token_id=0,
    )
    candidate_input_ids, attention_mask, candidate_position_ids, targets, lengths, origins = candidate_batch

    assert candidate_input_ids.tolist() == [[0, 10, 11, 30], [10, 11, 40, 41]]
    assert attention_mask.tolist() == [[0, 1, 1, 1], [1, 1, 1, 1]]
    assert candidate_position_ids.tolist() == [[0, 0, 1, 2], [0, 1, 2, 3]]
    assert targets.tolist() == [[30, 0], [40, 41]]
    assert lengths == [1, 2]
    assert origins == [0, 0]


def test_teacher_forced_candidate_forward_keeps_action_entropy_in_autograd_graph():
    class TransitionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transition_logits = torch.nn.Parameter(torch.zeros(6, 6))
            with torch.no_grad():
                self.transition_logits[0, 1] = 3.0
                self.transition_logits[1, 2] = 2.0
                self.transition_logits[1, 3] = -2.0

        def forward(self, input_ids, logits_to_keep, **kwargs):
            del kwargs
            logits = self.transition_logits[input_ids]
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    offsets = torch.tensor([0, 2], dtype=torch.int64)
    micro_batch = TensorDict(
        {
            "decision_action_found": torch.tensor([True]),
            "decision_action_token_ids": torch.tensor([[[1, 2], [1, 3]]]),
            "decision_action_token_mask": torch.ones(1, 2, 2, dtype=torch.bool),
            "decision_point_sequence_index": torch.tensor([1]),
            "input_ids": torch.nested.nested_tensor_from_jagged(torch.tensor([0, 5]), offsets),
            "position_ids": torch.nested.nested_tensor_from_jagged(torch.arange(2), offsets),
            "temperature": torch.tensor([1.0]),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(
        micro_batch,
        batch_num_decision_points=1,
        decision_point_entropy_candidate_micro_batch_size=2,
        pad_token_id=0,
        use_fused_kernels=False,
    )
    standard_log_probs = torch.nested.nested_tensor_from_jagged(
        torch.zeros(2, requires_grad=True),
        offsets,
    )
    model = TransitionModel()
    engine = SimpleNamespace(use_ulysses_sp=False, module=model)

    raw_entropy, normalized_entropy = FSDPEngineWithLMHead._compute_decision_action_entropies(
        engine,
        micro_batch,
        standard_log_probs,
    )
    (-normalized_entropy.values().sum()).backward()

    assert 0.0 < normalized_entropy.values().item() < 1.0
    assert raw_entropy.values().item() > 0.0
    assert model.transition_logits.grad is not None
    assert model.transition_logits.grad[1, 2].abs().item() > 0.0
    assert model.transition_logits.grad[1, 3].abs().item() > 0.0




@pytest.mark.parametrize(("logits_to_keep", "expected_length"), [(0, 7), (3, 3)])
def test_qwen3_5_normal_forward_applies_logits_to_keep_before_lm_head(logits_to_keep, expected_length):
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from verl.models.transformers.qwen3_5 import forward_with_normal_backend

    class FakeOutputs:
        def __init__(self, hidden_states):
            self.last_hidden_state = hidden_states
            self.hidden_states = None

        def __getitem__(self, index):
            assert index == 0
            return self.last_hidden_state

    class FakeBackbone:
        def __init__(self, hidden_states):
            self.hidden_states = hidden_states
            self.kwargs = None

        def __call__(self, input_ids, **kwargs):
            del input_ids
            self.kwargs = kwargs
            return FakeOutputs(self.hidden_states)

    class RecordingLMHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_shape = None

        def forward(self, hidden_states):
            self.input_shape = hidden_states.shape
            return hidden_states

    hidden_states = torch.arange(2 * 7 * 4, dtype=torch.float32).reshape(2, 7, 4)
    backbone = FakeBackbone(hidden_states)
    lm_head = RecordingLMHead()
    model = SimpleNamespace(model=backbone, lm_head=lm_head)

    output = forward_with_normal_backend(
        model,
        input_ids=torch.ones(2, 7, dtype=torch.long),
        logits_to_keep=logits_to_keep,
        use_cache=False,
    )

    assert backbone.kwargs == {"use_cache": False}
    assert lm_head.input_shape == torch.Size([2, expected_length, 4])
    assert output.logits.shape == torch.Size([2, expected_length, 4])


def _decision_batch(packed, full=False):
    tok = _CharTokenizer()

    def turn(thought, name):
        return (
            thought + "</think><tool_call><function=restore_image>"
            f"<parameter=action>{name}</parameter></function></tool_call>"
        )

    a = turn("ridcp ridcp ridcp RIDCP", "ridcp")
    obs = "observation: ridcp ridcp"
    b = turn("kanet kanet", "kanet")
    texts = [a + obs + b, turn("stop", "stop"), turn("unrelated", "ridcp")]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(tok.encode(t)) for t in texts], batch_first=True)
    prompts = torch.tensor([[0, 9, 8], [7, 8, 9], [0, 0, 9]])
    inputs = torch.cat((prompts, ids), 1)
    mask = ids.ne(0).long()
    mask[0, len(a) : len(a) + len(obs)] = 0
    td = TensorDict(
        dict(
            input_ids=inputs,
            prompts=prompts,
            responses=ids,
            position_ids=torch.arange(inputs.size(1)).expand_as(inputs),
            response_mask=mask,
            attention_mask=inputs.ne(0).long(),
            advantages=torch.zeros_like(ids).float(),
            old_log_probs=torch.zeros_like(ids).float(),
        ),
        batch_size=[3],
    )
    fn = (
        RayPPOTrainer._compute_decision_action_metadata
        if full
        else RayPPOTrainer._compute_decision_branch_entropy_metadata
    )
    meta, stats = fn(SimpleNamespace(tokenizer=tok), SimpleNamespace(batch=td))
    if not full:
        assert stats["actor/decision_branch_entropy_total_turns"] == 4
        assert stats["actor/decision_branch_entropy_matched_turns"] == 3
        assert stats["actor/decision_branch_entropy_aligned_mentions"] == 6
        assert stats["actor/decision_branch_entropy_failed_mentions"] == 1
    td.update(meta)
    td = left_right_2_no_padding(td)
    tu.assign_non_tensor(
        td,
        use_remove_padding=packed,
        use_fused_kernels=False,
        batch_num_branch_trajectories=2,
        batch_num_tokens=int(mask.sum()),
        dp_size=1,
        global_batch_size=3,
        decision_point_branch_entropy_coeff=0.008,
    )
    offsets = td["input_ids"].offsets()
    logp = torch.nested.nested_tensor_from_jagged(torch.zeros(int(offsets[-1]), requires_grad=True), offsets)
    size = (1, int(offsets[-1]), 128) if packed else (3, inputs.size(1), 128)
    logits = torch.zeros(size)
    # First sample: prompt length 2. Prefer the middle ridcp, then the first kanet.
    for pos, strength in zip(
        [0, 6, 12, len(a) + len(obs), len(a) + len(obs) + 6], [10.0, 1.0, 8.0, 2.0, 9.0], strict=True
    ):
        logits[0, 1 + pos, ord("r") + 1] = strength
    logits[0 if packed else 1, (int(offsets[1]) if packed else 0) + 2, ord("s") + 1] = 2.0
    return td, logits.requires_grad_(), logp


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(("mode", "denominator"), [("token-mean", 2), ("seq-mean-token-mean", 3)])
def test_actor_selects_one_trie_per_turn_and_ppo_only_differentiates_selected_nodes(packed, mode, denominator, monkeypatch):
    td, logits, logp = _decision_batch(packed)
    selected = _max_entropy_mentions(td, logits)
    assert selected.tolist() == [[1, 0], [0, 0], [0, 0]]
    assert not selected.requires_grad
    raw, norm, mass, mask = FSDPEngineWithLMHead._compute_decision_branch_entropies(
        SimpleNamespace(use_ulysses_sp=False), td, logits, logp
    )
    assert mask.sum(-1).tolist() == [[2, 1], [2, 0], [0, 0]]
    assert raw[2].sum() == 0 and mass[2].sum() == 0
    config = SimpleNamespace(
        decision_point_entropy_coeff=0.0,
        policy_loss={},
        global_batch_info={},
        loss_scale_factor=None,
        loss_agg_mode=mode,
        use_kl_loss=False,
    )
    monkeypatch.setattr(losses, "get_policy_loss_fn", lambda _: lambda **kw: (kw["log_prob"].sum() * 0, {}))
    output = dict(
        log_probs=logp,
        decision_branch_entropy=raw,
        decision_branch_entropy_normalized=norm,
        decision_branch_legal_mass=mass,
        decision_branch_selected=mask,
    )
    loss, _ = losses.ppo_loss(config, output, td)
    scale = -0.008 / denominator
    expected = scale * ((norm[0, 0, :2].mean() + norm[0, 1, 0]) / 2 + norm[1, 0, :2].mean())
    torch.testing.assert_close(loss, expected)
    norm.retain_grad()
    loss.backward()
    # Two forks share half of trajectory 0. The single valid turn in trajectory 1 gets its full weight.
    weights = torch.zeros_like(norm)
    weights[0, 0, :2] = 0.25
    weights[0, 1, 0] = 0.5
    weights[1, 0, :2] = 0.5
    torch.testing.assert_close(norm.grad, scale * weights)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 7].abs().sum() > 0 and logits.grad[0, 1].abs().sum() == logits.grad[0, 13].abs().sum() == 0
    # Compare exact root entropy rather than normalized entropy, vocabulary entropy, or child scores.
    with torch.no_grad():
        logits.zero_()
        logits[0, 1, 0] = 100.0  # illegal token ignored; ties select first
    assert _max_entropy_mentions(td, logits)[0].tolist() == [0, 0]


def test_raw_entropy_wins_over_normalized_entropy_and_padding():
    td, logits, _ = _decision_batch(True)
    with torch.no_grad():
        logits.zero_()
        td["decision_branch_candidate_mask"][0, 0, 0, 0, 2:] = False
        logits[0, 7, ord("r") + 1] = 1.0
        logits[0, 13, ord("r") + 1] = 8.0
    assert _max_entropy_mentions(td, logits)[0, 0] == 1
    td["decision_branch_found"].zero_()
    raw, norm, mass, mask = FSDPEngineWithLMHead._compute_decision_branch_entropies(
        SimpleNamespace(use_ulysses_sp=False),
        td,
        logits,
        torch.nested.nested_tensor_from_jagged(
            torch.zeros(logits.size(1), requires_grad=True), td["input_ids"].offsets()
        ),
    )
    assert not mask.any() and raw.sum() == norm.sum() == mass.sum() == 0
    norm.sum().backward()


def test_full_action_mode_teacher_forces_only_the_winning_prefix():
    td, logits, logp = _decision_batch(True, full=True)
    td["temperature"] = torch.ones(3)
    tu.assign_non_tensor(td, batch_num_decision_points=1, decision_point_entropy_candidate_micro_batch_size=16)
    prefix_lengths = []

    def run(input_ids, attention_mask, logits_to_keep, **kwargs):
        prefix_lengths.append(int(attention_mask[0].sum()))
        return SimpleNamespace(logits=torch.zeros(input_ids.size(0), logits_to_keep, 128, requires_grad=True))

    raw, norm = FSDPEngineWithLMHead._compute_decision_action_entropies(
        SimpleNamespace(use_ulysses_sp=False, module=run), td, logp, logits
    )
    assert prefix_lengths[0] == 2 + 6 + len(FIRST_TURN_RESTORATION_ACTIONS[0])
    assert len(prefix_lengths) == 3 and raw.values()[1:].sum() == 0
    norm.values().sum().backward()
    assert logits.grad is None
