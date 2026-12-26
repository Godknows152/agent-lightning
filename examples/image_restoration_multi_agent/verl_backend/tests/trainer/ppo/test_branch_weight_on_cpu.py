"""R19 trajectory weighting and its effect on the real PPO objective."""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.utils.branch_weight import branch_weight_metrics, negative_advantage_weights, trajectory_advantages


def test_conditional_metrics_use_counts_not_minibatch_means():
    from verl.workers.utils.branch_weight import finalize_weight_metrics

    metrics = {
        "_branch_negative_sum": [1.5, 0.5],
        "_branch_negative_count": [4, 1],
        "_branch_positive_sum": [0, 0],
        "_branch_positive_count": [0, 0],
        "actor/pg_branch_logit_grad_norm": [0.0, 2.0],
        "actor/branch_logit_grad_norm_weighted": [0.1, 0.4],
    }
    finalize_weight_metrics(metrics)
    assert metrics["branch/negative_adv_entropy"] == [0.4]
    assert "branch/positive_adv_entropy" not in metrics
    assert metrics["branch/entropy_to_pg_grad_ratio"] == [0.25]


def test_masked_grpo_and_detach():
    adv = torch.tensor([[9.0, -0.5, -0.5], [-8.0, 9.0, 9.0], [0.0, 2.0, 2.0]], requires_grad=True)
    mask = torch.tensor([[0, 1, 1], [0, 0, 0], [0, 1, 1]])
    scores = trajectory_advantages(adv, mask)
    torch.testing.assert_close(scores, torch.tensor([-0.5, 0.0, 2.0]))
    weights = negative_advantage_weights(scores.requires_grad_(), 2.0)
    assert not weights.requires_grad
    torch.testing.assert_close(weights, torch.tensor([0.25, 0.0, 0.0]))
    for temperature in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            negative_advantage_weights(scores, temperature)


def test_group_metrics_and_nonbroadcast_rejection():
    scores = torch.tensor([-2.0, 1.0, -0.25, 0.0, 0.0])
    data = dict(
        advantages=scores[:, None].repeat(1, 2),
        response_mask=torch.ones(5, 2),
        decision_branch_found=torch.tensor([[1], [1], [0], [1], [1]], dtype=torch.bool),
    )
    batch = SimpleNamespace(batch=data, non_tensor_batch={"uid": [1, 1, 1, 2, 2]})
    assert branch_weight_metrics(batch, 1.0, 0.002) == pytest.approx(
        {
            "branch/adv_weight_mean": 0.25,
            "branch/effective_coeff_mean": 0.0004,
            "branch/active_trajectory_ratio": 0.2,
            "branch/saturated_weight_ratio": 0.2,
            "branch/zero_advantage_group_ratio": 0.5,
        }
    )
    data["advantages"][0, 1] = 0.0
    with pytest.raises(ValueError, match="constant GRPO"):
        branch_weight_metrics(batch, 1.0, 0.002)


@pytest.mark.parametrize(
    "score, expected, override",
    [(1.0, 0.0, None), (0.0, 0.0, None), (-0.25, 0.25, None), (-2.0, 1.0, None), (0.0, 0.5, 0.5)],
)
def test_branch_weight_equals_scaled_fixed_loss(monkeypatch, score, expected, override):
    from .test_restoration_buckets_on_cpu import actor, cpu_logprobs, impl, model_engine, sample, tu

    monkeypatch.setattr(impl, "logprobs_from_logits", cpu_logprobs)
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "get_device_name", lambda: "cpu")
    param = (torch.arange(49).reshape(7, 7).float() / 10).requires_grad_()

    def run(temperature, coeff):
        td = sample()
        if override is not None and temperature is not None:
            td["zero_adv_branch_weight"] = torch.tensor([override, 0.0])
        td["advantages"][0] = td["response_mask"][0] * score
        tu.assign_non_tensor(td, decision_point_branch_entropy_coeff=coeff, decision_branch_grad_monitor=True)
        fn = actor("vanilla")
        fn.keywords["config"].branch_entropy_negative_advantage_temperature = temperature
        loss, out = model_engine(param).forward_step(td, fn, False)
        return loss.detach(), torch.autograd.grad(loss, param)[0], out["metrics"]

    loss, grad, metrics = run(1.0, 0.002)
    ref_loss, ref_grad, _ = run(None, expected * 0.002)
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad, atol=1e-7, rtol=1e-6)
    raw = metrics["actor/decision_point_branch_entropy_normalized"].values[0]
    assert raw > 0
    assert metrics["branch/weighted_entropy"].values[0] == pytest.approx(raw * expected)
