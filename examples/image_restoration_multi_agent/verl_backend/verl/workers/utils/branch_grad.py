"""Diagnostics on selected legal logits, not on model parameters or full vocabulary."""

import math

import torch

from verl.utils.metric import AggregationType, Metric


@torch.no_grad()
def logit_moments(probs, log_probs, entropy, counts, mass, ids, mask, labels):
    """Per-node Gram terms of -H/log(K) and sampled log p, both projected onto legal tokens."""
    branch = probs * (log_probs + entropy[:, None]) / counts.float().log()[:, None]
    score = (ids.eq(labels[:, None]) & mask).float() - mass[:, None] * probs
    return torch.stack([branch.square().sum(-1), score.square().sum(-1), (branch * score).sum(-1)], dim=-1)


@torch.no_grad()
def gradient_metrics(
    output, pg_derivative, node_counts, turn_counts, denominator, dp_size, coeff, trajectory_weights=None
):
    """Apply exact turn and trajectory weights and remove worker-local DP loss scaling."""
    moments = output.pop("branch_logit_moments")
    pos = output.pop("branch_logit_positions")
    pg = pg_derivative.float().gather(1, pos.flatten(1)).view_as(pos) / dp_size
    scale = 1.0 / (node_counts.clamp_min(1).float() * turn_counts[:, None].clamp_min(1) * max(denominator, 1))
    if trajectory_weights is not None:
        # Rows are original trajectories, not replay buckets. Only the entropy gradient is reweighted.
        scale = scale * trajectory_weights[:, None]
    scale = scale[..., None]
    # Metric.SUM sums over microbatches but averages across DP ranks.
    h2 = (moments[..., 0] * scale.square()).sum() * dp_size
    values = {
        "_branch_h2": h2,
        "_branch_weighted_h2": h2 * coeff**2,
        "_branch_pg2": (moments[..., 1] * pg.square()).sum() * dp_size,
        "_branch_dot": (moments[..., 2] * scale * pg).sum() * dp_size,
    }
    return Metric.from_dict(values, aggregation=AggregationType.SUM)


def finalize_gradient_metrics(metrics: dict) -> None:
    """After DP aggregation, before averaging over optimizer minibatches."""
    if "_branch_h2" not in metrics:
        return
    h = math.sqrt(metrics.pop("_branch_h2"))
    pg = math.sqrt(metrics.pop("_branch_pg2"))
    dot = metrics.pop("_branch_dot")
    metrics["actor/branch_logit_grad_norm"] = h
    metrics["actor/branch_logit_grad_norm_weighted"] = math.sqrt(metrics.pop("_branch_weighted_h2"))
    metrics["actor/pg_branch_logit_grad_norm"] = pg
    metrics["actor/branch_pg_logit_grad_cosine"] = dot / (h * pg) if h * pg else 0.0
    metrics["actor/branch_pg_logit_grad_cosine_valid"] = float(h * pg > 0)
