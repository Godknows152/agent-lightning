# SPDX-License-Identifier: Apache-2.0
"""Negative-advantage branch exploration on original GRPO trajectory rows."""

import math

import torch


@torch.no_grad()
def trajectory_advantages(advantages: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Read the broadcast GRPO score once, ignoring tool feedback and padding."""
    if advantages.ndim != 2 or advantages.shape != response_mask.shape:
        raise ValueError("Expected aligned [trajectory, response] advantages and mask")
    mask = response_mask.bool()
    if not advantages.size(1):
        return advantages.new_zeros(advantages.size(0))
    scores = advantages.gather(1, mask.int().argmax(dim=1, keepdim=True))
    return scores.squeeze(1).masked_fill(~mask.any(dim=1), 0)


def negative_advantage_weights(
    scores: torch.Tensor, temperature: float, zero_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Weights only affect branch entropy, never the policy surrogate."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a finite positive temperature")
    weights = (-scores.detach().float() / temperature).clamp(0, 1)
    if zero_weight is not None:
        if zero_weight.shape != weights.shape:
            raise ValueError("Expected one zero-advantage weight per trajectory")
        weights = torch.where(scores == 0, zero_weight.detach().float(), weights)
    return weights


def finalize_weight_metrics(metrics: dict) -> None:
    """Combine DP-reduced sums across PPO minibatches before taking conditional means."""
    for sign in ("positive", "negative"):
        count = sum(metrics.pop(f"_branch_{sign}_count"))
        total = sum(metrics.pop(f"_branch_{sign}_sum"))
        metrics[f"branch/{sign}_adv_count"] = [count]
        if count:
            metrics[f"branch/{sign}_adv_entropy"] = [total / count]
    pg = sum(metrics.get("actor/pg_branch_logit_grad_norm", ()))
    if pg:
        metrics["branch/entropy_to_pg_grad_ratio"] = [sum(metrics["actor/branch_logit_grad_norm_weighted"]) / pg]


@torch.no_grad()
def branch_weight_metrics(batch, temperature: float, coeff: float) -> dict[str, float]:
    """Validate once before scattering; count groups before PPO minibatch splits."""
    data = batch.batch
    mask = data["response_mask"].bool()
    advantages = data["advantages"]
    scores = trajectory_advantages(advantages, mask)
    if not scores.isfinite().all() or ((advantages != scores[:, None]) & mask).any():
        raise ValueError("R19 requires a finite constant GRPO advantage across each trajectory's response tokens")
    zero_weight = data.get("zero_adv_branch_weight", None)
    weights = negative_advantage_weights(scores, temperature, zero_weight)
    matched = data["decision_branch_found"].flatten(1).any(1)
    effective = weights * matched
    groups: dict[object, bool] = {}
    for uid, score, valid in zip(batch.non_tensor_batch["uid"], scores.tolist(), mask.any(1).tolist(), strict=True):
        if valid:
            groups[uid] = groups.get(uid, True) and score == 0
    metrics = {
        "branch/adv_weight_mean": weights.mean().item(),
        "branch/effective_coeff_mean": coeff * effective.mean().item(),
        "branch/active_trajectory_ratio": (effective > 0).float().mean().item(),
        "branch/saturated_weight_ratio": (effective == 1).float().mean().item(),
        "branch/zero_advantage_group_ratio": sum(groups.values()) / max(len(groups), 1),
    }
    if zero_weight is not None:
        active = (effective > 0) & (scores == 0)
        metrics["branch/zero_active_trajectories"] = active.sum().item()
        metrics["branch/zero_active_groups"] = len(set(batch.non_tensor_batch["uid"][active.cpu().numpy()]))
    return metrics
