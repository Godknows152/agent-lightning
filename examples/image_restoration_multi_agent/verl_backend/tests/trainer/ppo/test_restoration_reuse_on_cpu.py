"""CPU-only rollout logprob reuse contract for the Fog r11 profile."""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput, AgentLoopWorker
from verl.experimental.agent_loop.tool_agent_loop import AgentData, ToolAgentLoop
from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.engine.fsdp.restoration_replay import prepare_restoration_replay
from verl.workers.rollout.replica import TokenOutput
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import left_right_2_no_padding


def _loop():
    loop = object.__new__(ToolAgentLoop)
    loop.tools = {}
    loop._stop_min_successes = 1
    loop.max_assistant_turns = 6
    loop.max_user_turns = 7
    loop.max_generated_response_length = 2500
    loop.tool_parser = SimpleNamespace(extract_tool_calls=AsyncMock(return_value=(None, [object()])))
    return loop


@pytest.mark.parametrize(
    "probs", [None, [], [-0.1], [-0.1, -0.2, -0.3], [-0.1, float("nan")], [-0.1, -float("inf")], [-0.1, 0.1]]
)
def test_bad_turn_fails_before_format_trimming(probs):
    loop = _loop()
    agent = AgentData([], [Image.new("RGB", (32, 32))], None, {}, "test", {})
    agent.data_source = "restoration"
    agent.prompt_ids = [1, 2, 3]
    agent.response_mask = [1, 0]
    agent.response_logprobs = [-0.5, 0.0]
    loop.server_manager = SimpleNamespace(
        generate=AsyncMock(return_value=TokenOutput(token_ids=[4, 5], log_probs=probs))
    )
    with pytest.raises(ValueError, match="logprob"):
        asyncio.run(loop._handle_generating_state(agent, {"logprobs": True}))
    assert agent.response_logprobs == [-0.5, 0.0]
    assert not agent.tool_rewards


def _batch():
    def turn(tokens, offset):
        return dict(
            input_ids=torch.tensor(tokens),
            response_offset=offset,
            response_length=1,
            position_ids=torch.zeros(4, len(tokens)),
            multi_modal_inputs=dict(pixel_values=torch.ones(1, 3), image_grid_thw=torch.ones(1, 3)),
        )

    prompts = torch.tensor([[1, 2], [0, 3]])
    responses = torch.tensor([[3, 4, 5], [6, 0, 0]])
    ids = torch.cat([prompts, responses], dim=1)
    mask = torch.tensor([[1, 0, 1], [1, 0, 0]])
    lp = torch.tensor([[-1.0, 0, -2], [-3, 0, 0]])
    return DataProto.from_dict(
        tensors=dict(
            prompts=prompts,
            responses=responses,
            input_ids=ids,
            attention_mask=ids.ne(0).long(),
            position_ids=torch.arange(5).expand(2, -1),
            response_mask=mask,
            rollout_log_probs=lp,
            ref_log_prob=lp - 0.1,
            advantages=torch.tensor([[1.0, 0, 1], [-1.0, 0, 0]]),
            decision_branch_found=torch.ones(2, 2, 1, 1, dtype=torch.bool),
        ),
        non_tensors={"restoration_turn_contexts": [[turn([1, 2, 3], 0), turn([1, 2, 3, 4, 5], 2)], [turn([3, 6], 0)]]},
    )


@pytest.mark.parametrize("case", ["missing", "shape", "nan", "tool", "pad", "mask", "id", "offset", "attention"])
def test_invalid_reuse_aborts_before_assigning_old_probs(case):
    batch = _batch()
    td = batch.batch
    if case == "missing":
        del td["rollout_log_probs"]
    elif case == "shape":
        td["rollout_log_probs"] = torch.zeros(2, 2)
    elif case == "nan":
        td["rollout_log_probs"][0, 2] = float("nan")
    elif case == "tool":
        td["rollout_log_probs"][0, 1] = -0.1
    elif case == "pad":
        td["rollout_log_probs"][1, 1] = -0.2
    elif case == "mask":
        td["response_mask"][0, 1] = 1
    elif case == "id":
        td["responses"][0, 2] = 9
    elif case == "offset":
        batch.non_tensor_batch["restoration_turn_contexts"][0][1]["response_offset"] = 0
    elif case == "attention":
        td["attention_mask"][0, -1] = 0
    with pytest.raises(ValueError, match="[Rr]estoration|rollout_log_probs"):
        apply_bypass_mode(batch, OmegaConf.create({}), OmegaConf.create({}))
    assert "old_log_probs" not in td


def test_worker_bound_before_trainer_reuses_probability_keeps_kl_and_entropy(monkeypatch):
    project = Path(__file__).resolve().parents[4]
    monkeypatch.setenv("OLD_VERL_REPO_ROOT", str(project.parents[1]))
    with initialize_config_dir(version_base=None, config_dir=str(project / "old_verl_grpo/config/fog/v4.1.4")):
        cfg = compose(config_name="fog_config_2gpu_1214_branch_entropy_9b_r11")
    assert cfg.actor_rollout_ref.rollout.calculate_log_probs and cfg.algorithm.rollout_correction.bypass_mode
    # Instantiate in exactly the order used by the Worker, *before* the driver's first batch.
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    assert actor.policy_loss.loss_mode == "bypass_mode"
    correction = actor.policy_loss.rollout_correction
    assert correction["bypass_mode"] and correction["loss_type"] == "ppo_clip"
    assert correction["rollout_is"] is correction["rollout_rs"] is None
    assert actor.use_kl_loss and actor.kl_loss_coef == 0.06
    assert actor.decision_point_branch_entropy_coeff == 0.008
    batch = _batch()
    apply_bypass_mode(batch, cfg.algorithm.rollout_correction, cfg.actor_rollout_ref.actor.policy_loss)
    assert torch.equal(batch.batch["old_log_probs"], batch.batch["rollout_log_probs"])
    td = left_right_2_no_padding(batch.to_tensordict())
    td["temperature"] = torch.ones(2)
    tu.assign_non_tensor(td, dp_size=1, global_batch_size=2, batch_num_tokens=3, batch_num_branch_trajectories=2)
    replay = prepare_restoration_replay(td)
    assert replay.labels.tolist() == [3, 5, 6]

    def run(config):
        lp = torch.tensor([-1.01, -1.98, -3.02], requires_grad=True)
        entropy = torch.ones(3, requires_grad=True)
        branch = torch.ones(2, 2, 1, requires_grad=True)
        selected = torch.tensor([[[True], [True]], [[True], [False]]])
        output = dict(
            log_probs=replay.restore(lp, td),
            entropy=replay.restore(entropy, td),
            decision_branch_entropy=branch,
            decision_branch_entropy_normalized=branch,
            decision_branch_selected=selected,
            decision_branch_legal_mass=branch,
        )
        loss, metrics = ppo_loss(config, output, td)
        loss.backward()
        assert "kl_loss" in metrics and metrics["kl_coef"] == 0.06
        assert any(k.startswith("rollout_corr/") for k in metrics) == (config.policy_loss.loss_mode == "bypass_mode")
        assert entropy.grad.abs().sum() > 0 and branch.grad[selected].abs().sum() > 0
        assert not branch.grad[~selected].count_nonzero()
        return torch.cat([loss.detach().reshape(1), lp.grad, entropy.grad, branch.grad.flatten()])

    reused = run(actor)
    cfg.actor_rollout_ref.actor.policy_loss.loss_mode = "vanilla"
    original = run(omega_conf_to_dataclass(cfg.actor_rollout_ref.actor))
    torch.testing.assert_close(original, reused, atol=0, rtol=0)


@pytest.mark.skipif(not os.getenv("RESTORATION_TEST_TOKENIZER"), reason="requires local Qwen processor")
def test_trimmed_multiturn_logprob_reuse():
    from verl.utils.tokenizer import hf_processor

    proc = hf_processor(os.environ["RESTORATION_TEST_TOKENIZER"], local_files_only=True)
    tok = proc.tokenizer
    worker = object.__new__(AgentLoopWorker)
    worker.tokenizer, worker.processor = tok, proc
    worker.distillation_enabled = False
    worker.reward_loop_worker_handles = None
    worker.rollout_config = SimpleNamespace(prompt_length=128, response_length=128, calculate_log_probs=True)
    loop = _loop()
    loop.tokenizer = tok

    async def generate(corruption=None):
        first = Image.new("RGB", (64, 64), "black")
        prompt = (
            proc(text=["<|vision_start|><|image_pad|><|vision_end|>choose"], images=[first], return_tensors="pt")
            .input_ids[0]
            .tolist()
        )
        agent = AgentData([], [first], None, {}, "test", {})
        agent.data_source = "restoration"
        agent.prompt_ids = list(prompt)
        for i, act in enumerate(["ridcp", "stop"]):
            if i:
                agent.image_data = [Image.new("RGB", (320, 320), "white")]
                agent.successful_action_history.append("ridcp")
                agent.prompt_ids.extend([42, 43])
                agent.response_mask.extend([0, 0])
                agent.response_logprobs.extend([0.0, 0.0])
            text = (
                f"{act}</think><tool_call><function=restore_image>"
                f"<parameter=action>{act}</parameter></function></tool_call>"
            )
            answer = tok.encode(text, add_special_tokens=False)
            result = TokenOutput(
                token_ids=answer + [tok.eos_token_id], log_probs=[-(t + 1) * 1e-5 for t in answer] + [-9.0]
            )
            loop.server_manager = SimpleNamespace(generate=AsyncMock(return_value=result))
            await loop._handle_generating_state(agent, {"logprobs": True})
        if corruption == "short":
            agent.response_logprobs.pop()
        elif corruption == "shift":
            agent.response_logprobs[-1] = -2.0
        output = AgentLoopOutput(
            prompt_ids=prompt,
            response_ids=agent.prompt_ids[len(prompt) :],
            response_mask=agent.response_mask,
            response_logprobs=agent.response_logprobs,
            metrics=AgentLoopMetrics(),
            num_turns=2,
            extra_fields=agent.extra_fields,
            reward_score=1.0,
        )
        return await worker._agent_loop_postprocess(output, False, raw_prompt=[])

    for error in ("short", "shift"):
        with pytest.raises(ValueError, match="logprobs"):
            asyncio.run(generate(error))
    batch = worker._postprocess([asyncio.run(generate())])
    apply_bypass_mode(batch, OmegaConf.create({}), OmegaConf.create({}))
    lp = batch.batch["old_log_probs"]
    mask = batch.batch["response_mask"].bool()
    assert not lp[~mask].count_nonzero()
    torch.testing.assert_close(lp[mask], -(batch.batch["responses"][mask].float() + 1) * 1e-5)
    assert all("sampled_logprobs" not in c for c in batch.non_tensor_batch["restoration_turn_contexts"][0])
