"""CPU checks of the actual rollout -> TensorDict -> FSDP restoration replay path."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from PIL import Image
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.experimental.agent_loop.tool_agent_loop import AgentData, ToolAgentLoop
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.engine.fsdp.restoration_replay import prepare_restoration_replay
from verl.workers.utils import losses
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def test_replay_rejects_corruption_and_respects_per_sample_temperature():
    td = TensorDict({}, batch_size=[2])
    td["prompts"] = torch.tensor([[1, 2], [0, 3]])
    td["input_ids"] = torch.nested.as_nested_tensor(
        [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([3, 6])], layout=torch.jagged
    )
    td["attention_mask"] = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 0, 0]])
    td["loss_mask"] = torch.tensor([[1, 0, 1], [1, 0, 0]])
    td["temperature"] = torch.tensor([1.0, 0.5])

    def turn(tokens, start):
        return dict(
            input_ids=torch.tensor(tokens),
            position_ids=torch.zeros(4, len(tokens)),
            response_offset=start,
            response_length=1,
            multi_modal_inputs=dict(pixel_values=torch.ones(1, 3), image_grid_thw=torch.ones(1, 3)),
        )

    records = [[turn([1, 2, 3], 0), turn([1, 2, 3, 4, 5], 2)], [turn([3, 6], 0)]]
    tu.assign_non_tensor_stack(td, "restoration_turn_contexts", records)
    replay = prepare_restoration_replay(td)
    assert replay.target.tolist() == [1, 3, 5]
    assert replay.temperature.tolist() == [1.0, 1.0, 0.5]
    assert replay.rows.tolist() == [[0, -1, 1], [2, -1, -1]]
    assert replay.model_inputs["attention_mask"].sum(1).tolist() == [3, 5, 2]
    selected = tu.index_select_tensor_dict(td, [1, 0])
    assert prepare_restoration_replay(selected).labels.tolist() == [6, 3, 5]
    td["loss_mask"][0, 1] = 1
    with pytest.raises(ValueError, match="cover exactly"):
        prepare_restoration_replay(td)
    td["loss_mask"][0, 1] = 0
    records[0][1]["input_ids"][-1] = 6
    with pytest.raises(ValueError, match="sampled tokens"):
        prepare_restoration_replay(td)
    records[0][1]["response_offset"] = 0
    with pytest.raises(ValueError, match="overlapping"):
        prepare_restoration_replay(td)


def test_same_trajectory_weights_for_pg_entropy_kl_and_branches():
    td = TensorDict({}, batch_size=[2])
    td["prompts"] = torch.ones(2, 1, dtype=torch.long)
    td["responses"] = torch.ones(2, 3, dtype=torch.long)
    td["attention_mask"] = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    td["response_mask"] = td["attention_mask"][:, 1:]
    td["old_log_probs"] = td["ref_log_prob"] = torch.zeros(2, 3)
    td["advantages"] = torch.ones(2, 3)
    td["decision_branch_found"] = torch.tensor([[[[True]]], [[[False]]]])
    tu.assign_non_tensor(
        td,
        dp_size=1,
        global_batch_size=2,
        batch_num_tokens=4,
        batch_num_branch_trajectories=1,
        decision_point_branch_entropy_coeff=0.008,
    )
    cfg = SimpleNamespace(
        decision_point_entropy_coeff=0.0,
        global_batch_info={},
        loss_scale_factor=None,
        policy_loss={},
        loss_agg_mode="seq-mean-token-mean",
        use_kl_loss=True,
        kl_loss_type="kl",
        kl_loss_coef=0.06,
        entropy_coeff=0.0002,
        clip_ratio=0.2,
        clip_ratio_low=None,
        clip_ratio_high=None,
    )

    cfg.get = vars(cfg).get
    logp = torch.zeros(6, requires_grad=True)
    ent = torch.ones(6, requires_grad=True)
    branch = torch.ones(2, 1, 1, requires_grad=True)
    out = dict(
        log_probs=logp,
        entropy=ent,
        decision_branch_entropy=branch,
        decision_branch_entropy_normalized=branch,
        decision_branch_selected=td["decision_branch_found"].squeeze(-1),
        decision_branch_legal_mass=branch,
    )
    loss, _ = losses.ppo_loss(cfg, out, td)
    loss.backward()
    for grad, expected in [(logp.grad, (-1.0 + 0.06) / 2), (ent.grad, -0.0002 / 2)]:
        assert grad[0].item() == pytest.approx(expected)
        assert grad[2:5].sum().item() == pytest.approx(expected)
        assert grad[1] == grad[5] == 0
    torch.testing.assert_close(branch.grad.flatten(), torch.tensor([-0.004, 0.0]))


@pytest.mark.skipif(not os.getenv("RESTORATION_TEST_TOKENIZER"), reason="requires local Qwen3.5 processor")
def test_processor_and_actor_replay_each_visual_state(monkeypatch):
    from verl.models.transformers.qwen3_5 import forward_with_normal_backend
    from verl.utils.tokenizer import hf_processor

    proc = hf_processor(os.environ["RESTORATION_TEST_TOKENIZER"], local_files_only=True)
    tok = proc.tokenizer
    worker = object.__new__(AgentLoopWorker)
    worker.tokenizer, worker.processor = tok, proc
    worker.distillation_enabled = False
    worker.reward_loop_worker_handles = None
    worker.rollout_config = SimpleNamespace(prompt_length=128, response_length=128)
    loop = object.__new__(ToolAgentLoop)
    loop.tokenizer = tok
    loop.tools = {}
    loop._stop_min_successes = 1
    loop.max_assistant_turns = 6
    loop.max_user_turns = 7
    loop.max_generated_response_length = 2500
    loop.tool_parser = SimpleNamespace(extract_tool_calls=AsyncMock(return_value=(None, [object()])))
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(
        impl,
        "logprobs_from_logits",
        lambda logits, labels, **kw: logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1),
    )

    async def trajectory(color):
        first = Image.new("RGB", (64, 64), "black")
        prompt = (
            proc(text=["<|vision_start|><|image_pad|><|vision_end|>choose"], images=[first], return_tensors="pt")
            .input_ids[0]
            .tolist()
        )
        agent = AgentData([], [first], None, {}, "case", {})
        agent.data_source = "restoration"
        agent.prompt_ids = list(prompt)
        for i, a in enumerate(["ridcp", "stop"]):
            if i:
                first.paste("white", (0, 0, 64, 64))
                agent.image_data = [Image.new("RGB", (320, 320), color)]
                agent.successful_action_history.append("ridcp")
                agent.prompt_ids.extend([42, 43])
                agent.response_mask.extend([0, 0])
            text = f"{a} or {a}</think><tool_call><function=restore_image><parameter=action>{a}</parameter></function></tool_call>"
            answer = tok.encode(text, add_special_tokens=False)
            result = SimpleNamespace(
                token_ids=answer, log_probs=None, num_preempted=0, extra_fields={}, routed_experts=None
            )
            loop.server_manager = SimpleNamespace(generate=AsyncMock(return_value=result))
            await loop._handle_generating_state(agent, {})
        snapshots = agent.extra_fields["restoration_turn_contexts"]
        assert snapshots[0]["image"].getpixel((0, 0)) == (0, 0, 0)
        output = AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=agent.prompt_ids[len(prompt) :],
            response_mask=agent.response_mask,
            metrics=AgentLoopMetrics(),
            num_turns=2,
            extra_fields=agent.extra_fields,
            reward_score=1.0,
        )
        return await worker._agent_loop_postprocess(output, False, raw_prompt=[])

    batch = worker._postprocess([asyncio.run(trajectory("white")), asyncio.run(trajectory("black"))])
    assert batch.non_tensor_batch["restoration_stop_allowed"].tolist() == [[False, True], [False, True]]
    meta, stats = RayPPOTrainer._compute_decision_branch_entropy_metadata(SimpleNamespace(tokenizer=tok), batch)
    assert stats["actor/decision_branch_entropy_matched_turns"] == 4
    td = left_right_2_no_padding(batch.to_tensordict())
    tu.assign_non_tensor(td, temperature=1.0, use_remove_padding=False, calculate_entropy=True)
    replay = prepare_restoration_replay(td)
    assert replay.model_inputs["image_grid_thw"].prod(-1).tolist() == [256, 400, 256, 400]
    assert replay.model_inputs["position_ids"].shape[:2] == (4, 4)
    assert replay.labels.numel() == int(td["loss_mask"].sum())
    assert replay.rows[0].eq(-1).sum() >= 2

    # A deterministic, image-dependent tiny head, with the actual patched projection and FSDP forward.
    class Hidden:
        hidden_states = None

        def __init__(self, values):
            self.values = values

        def __getitem__(self, i):
            return self.values

    weight = torch.tensor(1.0, requires_grad=True)

    def model(input_ids, pixel_values, image_grid_thw, **kw):
        means = torch.stack([x.mean() for x in pixel_values.split(image_grid_thw.prod(-1).tolist())])
        return Hidden((weight * means[:, None, None]).expand(-1, input_ids.size(1), 1))

    vocab = max(int(replay.labels.max()), int(meta["decision_branch_candidate_token_ids"].max())) + 1

    def head(x):
        return x * torch.linspace(-1, 1, vocab)[None, :]

    module = SimpleNamespace(model=model, lm_head=head)
    fake = SimpleNamespace(
        use_ulysses_sp=False,
        engine_config=SimpleNamespace(entropy_checkpointing=True),
        module=lambda **kw: forward_with_normal_backend(module, **kw),
        get_data_parallel_group=lambda: None,
    )
    fake._compute_decision_branch_entropies = impl.FSDPEngineWithLMHead._compute_decision_branch_entropies.__get__(fake)
    with torch.no_grad():
        _, old = impl.FSDPEngineWithLMHead.forward_step(fake, td, None, True)
    for part in tu.chunk_tensordict(td, 2):
        split = prepare_restoration_replay(part)
        assert split.labels.numel() == int(part["loss_mask"].sum())
    td.update(meta)

    def objective(model_output, **kwargs):
        return model_output["log_probs"].values().sum() + model_output["decision_branch_entropy"].sum(), {}

    loss, cur = impl.FSDPEngineWithLMHead.forward_step(fake, td, objective, False)
    logp = no_padding_2_padding(cur["model_output"]["log_probs"], td)
    torch.testing.assert_close(logp, no_padding_2_padding(old["model_output"]["log_probs"], td))
    end = batch.non_tensor_batch["restoration_turn_contexts"][0][0]["response_length"]
    torch.testing.assert_close(logp[0, :end], logp[1, :end])
    assert logp[:, end : end + 2].eq(0).all() and not torch.allclose(logp[0, end + 2 :], logp[1, end + 2 :])
    assert cur["model_output"]["decision_branch_selected"].any(-1).all()
    loss.backward()
    assert weight.grad.isfinite() and weight.grad.abs() > 0


@pytest.mark.skipif(not os.getenv("RESTORATION_TEST_TOKENIZER"), reason="requires local Qwen3.5 config")
def test_tiny_qwen35_joint_replay_matches_independent_turn_logits_and_gradient(monkeypatch):
    """Random tiny hybrid model on CPU: check the patched image encoder + causal LM, not a 9B training run."""
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration
    from verl.models.transformers.qwen3_5 import forward_with_normal_backend, qwen3_5_base_forward

    cfg = AutoConfig.from_pretrained(os.environ["RESTORATION_TEST_TOKENIZER"], local_files_only=True)
    cfg.text_config.update(
        dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            head_dim=16,
            num_key_value_heads=1,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            vocab_size=64,
            eos_token_id=63,
            layer_types=["linear_attention", "full_attention"],
        )
    )
    cfg.text_config.rope_parameters.update(mrope_section=[2, 1, 1], partial_rotary_factor=0.5)
    cfg.vision_config.update(
        dict(depth=1, hidden_size=32, intermediate_size=64, out_hidden_size=32, num_heads=2, num_position_embeddings=16)
    )
    cfg.image_token_id = 61
    cfg.video_token_id = 62
    cfg._attn_implementation = "eager"
    torch.manual_seed(35)
    net = Qwen3_5ForConditionalGeneration(cfg).float().eval()
    monkeypatch.setattr(type(net.model), "forward", qwen3_5_base_forward)
    monkeypatch.setattr(type(net), "forward", forward_with_normal_backend)
    tokens = torch.tensor([[1, 61, 3, 4, 5, 0, 0, 0], [1, 61, 3, 4, 5, 6, 7, 8]])
    positions = torch.arange(8).expand(4, 2, 8).contiguous()
    pixels = torch.randn(8, 3 * 2 * 16**2)
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]])
    coords = torch.tensor([[0, 0, 1, 1], [2, 3, 5, 6]])
    joint = net(
        input_ids=tokens,
        attention_mask=tokens.ne(0).int(),
        position_ids=positions,
        pixel_values=pixels,
        image_grid_thw=grid,
        restoration_prediction_indices=coords,
        use_cache=False,
    ).logits[0]
    joint.square().sum().backward()
    joint_grad = net.model.visual.patch_embed.proj.weight.grad.clone()
    net.zero_grad(set_to_none=True)
    independent = []
    for i, n in enumerate((5, 8)):
        row = tokens[i : i + 1, :n]
        output = net(
            input_ids=row,
            attention_mask=torch.ones_like(row),
            position_ids=positions[:, i : i + 1, :n],
            pixel_values=pixels[4 * i : 4 * i + 4],
            image_grid_thw=grid[i : i + 1],
            use_cache=False,
        )
        independent.append(output.logits[0, n - 3 : n - 1])
    ref = torch.cat(independent)
    ref.square().sum().backward()
    torch.testing.assert_close(joint, ref, atol=1e-5, rtol=1e-4)
    assert joint_grad.abs().max() > 0
    torch.testing.assert_close(joint_grad, net.model.visual.patch_embed.proj.weight.grad, atol=1e-5, rtol=1e-4)
