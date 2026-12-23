"""CPU checks for trajectory-preserving, token-budgeted visual replay."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils import restoration_profile as profile
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp import transformer_impl as impl
from verl.workers.engine.fsdp.restoration_buckets import balance_steps, plan_turns, run_buckets
from verl.workers.utils.losses import ppo_loss


def cpu_logprobs(logits, labels, **kwargs):
    return logits.float().log_softmax(-1).gather(1, labels[:, None]).squeeze(-1)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(impl, "logprobs_from_logits", cpu_logprobs)


def sample():
    td = TensorDict({}, batch_size=[2])
    td["prompts"] = torch.tensor([[1, 2], [0, 3]])
    td["responses"] = torch.tensor([[3, 4, 5, 2], [6, 0, 0, 0]])
    td["input_ids"] = torch.nested.as_nested_tensor(
        [torch.tensor([1, 2, 3, 4, 5, 2]), torch.tensor([3, 6])], layout=torch.jagged
    )
    td["attention_mask"] = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0]])
    td["response_mask"] = td["loss_mask"] = torch.tensor([[1, 0, 1, 1], [1, 0, 0, 0]])
    td["temperature"] = torch.tensor([1.0, 0.9])
    td["advantages"] = torch.tensor([[1.0, 0.0, -0.6, 0.5], [-1.0, 0.0, 0.0, 0.0]])
    td["old_log_probs"] = torch.full((2, 4), -2.0)
    td["ref_log_prob"] = torch.full((2, 4), -1.9)
    found = torch.zeros(2, 2, 2, 2, dtype=torch.bool)
    found[0, 0, 0, 0] = True
    found[0, 1, 0, :] = True
    found[0, 1, 1, 0] = True
    indices = torch.zeros_like(found, dtype=torch.long)
    indices[0, 1] = torch.tensor([[2, 3], [3, 0]])
    td["decision_branch_found"] = found
    td["decision_branch_response_index"] = indices
    td["decision_branch_candidate_token_ids"] = torch.tensor([2, 5]).expand(*found.shape, 2).clone()
    td["decision_branch_candidate_mask"] = found[..., None].expand(*found.shape, 2).clone()

    def turn(ids, offset, n, color):
        return dict(
            input_ids=torch.tensor(ids),
            position_ids=torch.zeros(4, len(ids)),
            response_offset=offset,
            response_length=n,
            multi_modal_inputs=dict(pixel_values=torch.tensor([[color]]), image_grid_thw=torch.ones(1, 3)),
        )

    records = [[turn([1, 2, 3], 0, 1, 1.0), turn([1, 2, 3, 4, 5, 2], 2, 2, 2.0)], [turn([3, 6], 0, 1, 3.0)]]
    tu.assign_non_tensor_stack(td, "restoration_turn_contexts", records)
    tu.assign_non_tensor(
        td,
        dp_size=1,
        global_batch_size=2,
        batch_num_tokens=4,
        batch_num_branch_trajectories=1,
        decision_point_branch_entropy_coeff=0.008,
        calculate_entropy=True,
        use_dynamic_bsz=False,
    )
    return td


def actor(mode):
    policy = dict(loss_mode=mode, rollout_correction=dict(loss_type="ppo_clip", rollout_is=None, rollout_rs=None))
    cfg = SimpleNamespace(
        decision_point_entropy_coeff=0.0,
        global_batch_info={},
        loss_scale_factor=None,
        policy_loss=policy,
        loss_agg_mode="seq-mean-token-mean",
        use_kl_loss=True,
        kl_loss_type="low_var_kl",
        kl_loss_coef=0.06,
        entropy_coeff=0.0002,
        clip_ratio=0.2,
        clip_ratio_low=None,
        clip_ratio_high=None,
    )
    cfg.get = vars(cfg).get
    return partial(ppo_loss, config=cfg)


def model_engine(weight):
    def model(input_ids, pixel_values, restoration_prediction_indices, **kw):
        i, j = restoration_prediction_indices
        logits = weight[input_ids[i, j]] * pixel_values[i]
        return SimpleNamespace(logits=logits.unsqueeze(0))

    cls = impl.FSDPEngineWithLMHead
    engine = SimpleNamespace(
        use_ulysses_sp=False,
        module=model,
        engine_config=SimpleNamespace(entropy_checkpointing=True),
        get_data_parallel_group=lambda: None,
        ulysses_sequence_parallel_size=1,
        get_data_parallel_size=lambda: 1,
    )
    engine.forward_step = partial(cls.forward_step, engine)
    engine._compute_decision_branch_entropies = partial(cls._compute_decision_branch_entropies, engine)
    return engine


def test_budget_and_rank_alignment():
    td = sample()
    groups = plan_turns(td, 6, 2)
    assert [[x.length for x in g] for g in groups] == [[6], [3, 2]]
    assert len(plan_turns(td, 20, 2)) == 2
    assert len(plan_turns(td, 20, 4)) == 1
    assert [dummy for _, dummy in balance_steps(groups, 4)] == [False, False, False, True]
    with pytest.raises(ValueError, match="exceeds budget"):
        plan_turns(td, 5, 4)


@pytest.mark.parametrize("limits,padded", [((6, 2), 12), ((24, 4), 18), ((10, 2), 12)])
@pytest.mark.parametrize("mode", ["vanilla", "bypass_mode", "ref"])
def test_bucketed_loss_and_gradient(monkeypatch, mode, limits, padded):
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    torch.manual_seed(17)
    weight = (torch.randn(7, 7) * 0.2).requires_grad_()
    engine = model_engine(weight)
    infer = mode == "ref"
    fn = None if infer else actor(mode)
    loss, expected = engine.forward_step(sample(), fn, infer)
    if not infer:
        loss.backward()
        grad = weight.grad.clone()
        weight.grad = None
    td = sample()
    scope = profile.ReplayProfile(cuda=False)
    token = profile._ACTIVE.set(scope)
    try:
        out = run_buckets(engine, td, fn, infer, *limits, "cpu")
    finally:
        profile._ACTIVE.reset(token)
    assert "restoration_logit_rows" not in td
    counts = scope.collect(None)["replay"]
    assert [counts[k] for k in ("original_tokens", "expanded_tokens", "padded_tokens", "generated_tokens")] == [
        8,
        11,
        padded,
        4,
    ]
    for key, got in out["model_output"].items():
        ref = expected["model_output"][key]
        if ref.is_nested:
            ref, got = ref.values(), got.values()
        torch.testing.assert_close(got, ref)
    assert out["loss"] == pytest.approx(expected["loss"])
    if not infer:
        assert grad.abs().max() > 0
        torch.testing.assert_close(weight.grad, grad, atol=1e-7, rtol=1e-6)
        assert out["metrics"].keys() == expected["metrics"].keys()


def test_engine_dispatch(monkeypatch):
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setenv("VERL_REPLAY_ACTOR_TOKENS", "6")
    monkeypatch.setenv("VERL_REPLAY_ACTOR_TARGETS", "2")
    weight = torch.randn(7, 7, requires_grad=True)
    engine = model_engine(weight)
    out = impl.FSDPEngine.forward_backward_batch(engine, sample(), actor("bypass_mode"))
    assert len(out["loss"]) == 1 and weight.grad.isfinite().all()
    assert out["model_output"]["log_probs"].values().numel() == 8


@pytest.mark.parametrize("coeff", [0.0, 0.0005])
def test_branch_grad_monitor(monkeypatch, coeff):
    from verl.workers.utils.branch_grad import finalize_gradient_metrics

    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    torch.manual_seed(17)
    weight = (torch.randn(7, 7) * 0.2).requires_grad_()
    engine = model_engine(weight)
    td = sample()
    tu.assign_non_tensor(td, decision_point_branch_entropy_coeff=coeff)
    fn = actor("bypass_mode")
    loss, _ = engine.forward_step(td.copy(), fn, False)
    loss.backward()
    grad = weight.grad.clone()
    weight.grad = None
    tu.assign_non_tensor(td, decision_branch_grad_monitor=True)
    result = run_buckets(engine, td, fn, False, 6, 2, "cpu")
    torch.testing.assert_close(weight.grad, grad, atol=1e-7, rtol=1e-6)
    metrics = {k: v.values[0] for k, v in result["metrics"].items() if k.startswith("_branch")}
    finalize_gradient_metrics(metrics)
    assert metrics["actor/branch_logit_grad_norm"] > 0
    assert metrics["actor/branch_logit_grad_norm_weighted"] == pytest.approx(
        coeff * metrics["actor/branch_logit_grad_norm"]
    )
    assert metrics["actor/branch_pg_logit_grad_cosine_valid"] == 1
    assert abs(metrics["actor/branch_pg_logit_grad_cosine"]) <= 1.000001


@pytest.mark.parametrize("advantage, expected_scale", [(-0.4, 0.4), (0.8, 0.0)])
def test_branch_grad_monitor_uses_original_trajectory_weight(monkeypatch, advantage, expected_scale):
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    weight = torch.randn(7, 7, generator=torch.Generator().manual_seed(17)).requires_grad_()
    engine = model_engine(weight)
    td = sample()
    # Only trajectory 0 has branch nodes, split across two buckets. Trajectory 1 has weight 1.
    td["advantages"][0] = td["response_mask"][0] * advantage
    tu.assign_non_tensor(td, decision_branch_grad_monitor=True)
    fn = actor("bypass_mode")
    _, reference = engine.forward_step(td.copy(), fn, False)
    fn.keywords["config"].branch_entropy_negative_advantage_temperature = 1.0
    result = run_buckets(engine, td, fn, False, 6, 2, "cpu")
    for key, factor in {
        "_branch_h2": expected_scale**2,
        "_branch_weighted_h2": expected_scale**2,
        "_branch_dot": expected_scale,
        "_branch_pg2": 1.0,
    }.items():
        baseline = reference["metrics"][key].values[0]
        assert baseline != 0
        assert result["metrics"][key].values[0] == pytest.approx(baseline * factor)


def test_branch_logit_moments_match_projected_autograd():
    from verl.workers.utils.branch_grad import logit_moments

    logits = torch.tensor([[0.1, 1.0, 0.7, -0.3], [-0.5, 0.2, 0.9, 0.0]], requires_grad=True)
    ids = torch.tensor([[1, 3, 0], [2, 0, 1]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    labels = torch.tensor([1, 3])  # sampled token inside/outside the legal set
    legal = logits.gather(1, ids).masked_fill(~mask, -torch.inf)
    p = legal.softmax(-1)
    log_p = legal.log_softmax(-1).masked_fill(~mask, 0.0)
    h = -(p * log_p).sum(-1)
    count = mask.sum(-1)
    mass = logits.softmax(-1).gather(1, ids).masked_fill(~mask, 0.0).sum(-1)
    got = logit_moments(p, log_p, h, count, mass, ids, mask, labels)
    assert not got.requires_grad
    branch = torch.autograd.grad(-(h / count.float().log()).sum(), logits)[0]
    score = torch.autograd.grad(logits.log_softmax(-1).gather(1, labels[:, None]).sum(), logits)[0]
    score = score.gather(1, ids).masked_fill(~mask, 0.0)
    branch = branch.gather(1, ids).masked_fill(~mask, 0.0)
    torch.testing.assert_close(got, torch.stack([branch**2, score**2, branch * score], -1).sum(1))


def test_branch_monitor_empty_rank(monkeypatch):
    from verl.workers.utils.branch_grad import finalize_gradient_metrics

    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    td = sample()
    td["decision_branch_found"].zero_()
    tu.assign_non_tensor(td, decision_branch_grad_monitor=True, batch_num_branch_trajectories=0)
    engine = model_engine(torch.randn(7, 7, requires_grad=True))
    result = run_buckets(engine, td, actor("bypass_mode"), False, 6, 2, "cpu")
    metrics = {k: v.values[0] for k, v in result["metrics"].items() if k.startswith("_branch")}
    finalize_gradient_metrics(metrics)
    assert metrics["actor/branch_pg_logit_grad_cosine_valid"] == 0
    assert all(value == 0.0 for value in metrics.values())
