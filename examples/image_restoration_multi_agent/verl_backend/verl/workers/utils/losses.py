# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import torch
from tensordict import TensorDict

from verl.trainer.diffusion.diffusion_algos import kl_penalty_image
from verl.trainer.ppo.core_algos import agg_loss, compute_value_loss, get_policy_loss_fn, kl_penalty
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig, CriticConfig
from verl.workers.utils.branch_weight import negative_advantage_weights, trajectory_advantages
from verl.workers.utils.padding import no_padding_2_padding


def sft_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    pad_mode = tu.get_non_tensor_data(data=data, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    dp_size = data["dp_size"]
    batch_num_tokens = data["batch_num_tokens"]

    log_prob = model_output["log_probs"]

    if pad_mode == DatasetPadMode.NO_PADDING:
        # log_prob and loss mask are nested tensors of shape [bsz, j1]
        # for each sample, loss mask shape is [1, prompt_length + response_length]
        loss_mask = data["loss_mask"]

        log_prob_flatten = log_prob.values()
        loss_mask_flatten = loss_mask.values()

        # left-shift the loss mask by one token to align with log_prob
        loss_mask_flatten = torch.roll(loss_mask_flatten, shifts=-1, dims=0)

        # NOTE: loss is averaged over all tokens in the batch across all data parallel groups,
        # For FSDP backend, the loss is directly used for backward; while for Megatron backend,
        # the loss should be scaled by `num_microbatches` for pp schedule.
        loss = -masked_sum(log_prob_flatten, loss_mask_flatten) / batch_num_tokens * dp_size
    else:
        response_mask = data["response_mask"].to(bool)
        loss = -masked_sum(log_prob, response_mask) / batch_num_tokens * dp_size

    return loss, {}


def ppo_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Computes ppo loss from model output (log_prob, entropy, values, etc. ) and old_log_probs from data."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    entropy = model_output.get("entropy", None)
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)
    decision_action_sequence_entropy = model_output.get("decision_action_sequence_entropy", None)
    decision_action_normalized_entropy = model_output.get("decision_action_normalized_entropy", None)
    branch_entropy_coeff = float(
        tu.get_non_tensor_data(
            data=data,
            key="decision_point_branch_entropy_coeff",
            default=getattr(config, "decision_point_branch_entropy_coeff", 0.0),
        )
    )
    if not math.isfinite(branch_entropy_coeff) or branch_entropy_coeff < 0.0:
        raise ValueError("decision_point_branch_entropy_coeff must be finite and non-negative")
    decision_branch_entropy = model_output.get("decision_branch_entropy", None)
    decision_branch_normalized_entropy = model_output.get("decision_branch_entropy_normalized", None)
    decision_branch_legal_mass = model_output.get("decision_branch_legal_mass", None)
    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    # assumes that if any of the global batch info is set, the policy_loss_fn will
    # normalize using dp_size/global_bsz/global_token; in this case, metric aggregation should be SUM
    # to reflect the mean loss over the global batch
    if (
        data["dp_size"] > 1
        or data["batch_num_tokens"] is not None
        or data["global_batch_size"] is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # select fields and convert to padded tensor
    fields = ["response_mask", "old_log_probs", "advantages"]
    if "rollout_is_weights" in data:
        fields.append("rollout_is_weights")
    if "ref_log_prob" in data:
        fields.append("ref_log_prob")
    # The mask carries the global count used to average per-decision action entropies.
    decision_action_entropy_enabled = config.decision_point_entropy_coeff > 0.0
    if decision_action_entropy_enabled and "decision_point_mask" not in data:
        raise ValueError("decision_point_mask is required when decision_point_entropy_coeff is positive")
    has_dp_mask = decision_action_entropy_enabled
    batch_num_decision_points = None
    if has_dp_mask:
        fields.append("decision_point_mask")
        batch_num_decision_points = tu.get_non_tensor_data(data=data, key="batch_num_decision_points", default=None)
        if batch_num_decision_points is None:
            raise ValueError("batch_num_decision_points is required when decision_point_mask is present")
        if decision_action_sequence_entropy is None or decision_action_normalized_entropy is None:
            raise ValueError(
                "current-policy decision action-sequence entropies are required when "
                "decision_point_entropy_coeff is positive"
            )
    monitor = tu.get_non_tensor_data(data, "decision_branch_grad_monitor", False)
    branch_entropy_enabled = branch_entropy_coeff > 0.0 or monitor
    batch_num_branch_trajectories = None
    if branch_entropy_enabled:
        if "decision_branch_found" not in data:
            raise ValueError("decision_branch_found is required when decision_point_branch_entropy_coeff is positive")
        # Only the winning trie contributes, including to the per-trajectory denominator.
        branch_found = model_output.get("decision_branch_selected")
        if branch_found is None:
            raise ValueError("selected branch mask is required for decision branch entropy")
        batch_num_branch_trajectories = tu.get_non_tensor_data(
            data=data, key="batch_num_branch_trajectories", default=None
        )
        if batch_num_branch_trajectories is None:
            raise ValueError("batch_num_branch_trajectories is required for decision branch entropy")
        if any(value is None for value in (decision_branch_entropy, decision_branch_normalized_entropy, decision_branch_legal_mass)):
            raise ValueError("current-policy branch entropy outputs are required when branch entropy is enabled")
    # Streaming uses the original response mask and full trajectory denominators.
    zero_branch_weight = data.get("zero_adv_branch_weight", None)
    full_turn_counts = data.get("restoration_turn_counts", None)
    replay_rows = data.get("restoration_active_rows", None)
    data = data.select(*fields).to_padded_tensor()

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    if replay_rows is not None:
        # No derivative outside this bucket. Use neutral ratios for intermediate metrics.
        log_prob = torch.where(replay_rows, log_prob, old_log_prob.detach().to(log_prob.dtype))
    advantages = data["advantages"]
    rollout_is_weights = data.get("rollout_is_weights", None)

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "vanilla")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    pg_kwargs = dict(
        old_log_prob=old_log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=rollout_is_weights,
    )
    pg_loss, pg_metrics = policy_loss_fn(log_prob=log_prob, **pg_kwargs)

    # AggregationType.MEAN for pg metrics: assumes policy_loss_fn normalizes by local_bsz/local_tokens
    # Ex: in compute_policy_loss_vanilla, pg_metrics are pg_clipfrac, ppo_kl, pg_clipfrac_lower
    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=metric_aggregation)
    policy_loss = pg_loss

    # add entropy loss
    if entropy is not None:
        entropy_loss = agg_loss(
            loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info
        )
        entropy_coeff = config.entropy_coeff
        policy_loss -= entropy_coeff * entropy_loss
        metrics["actor/entropy_loss"] = Metric(value=entropy_loss, aggregation=metric_aggregation)

    # Add normalized categorical entropy over complete legal action strings.
    if has_dp_mask:
        if batch_num_decision_points > 0:
            dp_size = config.global_batch_info["dp_size"]
            dp_action_sequence_entropy = (
                decision_action_sequence_entropy.values().sum() / batch_num_decision_points * dp_size
            )
            dp_entropy_loss = decision_action_normalized_entropy.values().sum() / batch_num_decision_points * dp_size
            policy_loss -= config.decision_point_entropy_coeff * dp_entropy_loss
        else:
            dp_action_sequence_entropy = log_prob.sum() * 0.0
            dp_entropy_loss = log_prob.sum() * 0.0
        metrics["actor/decision_point_entropy"] = Metric(value=dp_entropy_loss, aggregation=metric_aggregation)
        metrics["actor/decision_point_action_sequence_entropy"] = Metric(
            value=dp_action_sequence_entropy, aggregation=metric_aggregation
        )

    if branch_entropy_enabled:
        turn_node_counts = branch_found.sum(dim=-1)
        trajectory_node_counts = turn_node_counts.sum(dim=-1)
        valid_branch_trajectories = trajectory_node_counts > 0
        # A missing branch contributes zero, never an extra reward or penalty. In trajectory-mean
        # mode all terms share the PPO minibatch denominator, including across ranks/microbatches.
        denominator = batch_num_branch_trajectories
        if loss_agg_mode == "seq-mean-token-mean" and config.global_batch_info["global_batch_size"] is not None:
            denominator = config.global_batch_info["global_batch_size"]
        # Each matched turn gets one vote, regardless of how many trie forks its tool name contains.
        per_turn = (decision_branch_normalized_entropy * branch_found).sum(dim=-1) / turn_node_counts.clamp(min=1)
        valid_turn_counts = full_turn_counts if full_turn_counts is not None else (turn_node_counts > 0).sum(dim=-1)
        per_trajectory = per_turn.sum(dim=-1) / valid_turn_counts.clamp(min=1)
        normalized_branch_entropy = per_trajectory[valid_branch_trajectories].sum() / max(denominator, 1)
        normalized_branch_entropy = normalized_branch_entropy * config.global_batch_info["dp_size"]
        temperature = getattr(config, "branch_entropy_negative_advantage_temperature", None)
        trajectory_weights = None
        objective_entropy = normalized_branch_entropy
        if temperature is not None:
            # Replay leaves the full trajectory mask intact. Only branch_found is bucket-local.
            scores = trajectory_advantages(advantages, response_mask)
            trajectory_weights = negative_advantage_weights(scores, temperature, zero_branch_weight)
            scale = config.global_batch_info["dp_size"] / max(denominator, 1)
            objective_entropy = (trajectory_weights * per_trajectory)[valid_branch_trajectories].sum() * scale
            if replay_rows is None:
                metrics["branch/weighted_entropy"] = Metric(value=objective_entropy, aggregation=metric_aggregation)
                for sign, condition in (("positive", scores > 0), ("negative", scores < 0)):
                    rows = condition & valid_branch_trajectories
                    dp_size = config.global_batch_info["dp_size"]
                    metrics[f"_branch_{sign}_sum"] = Metric(
                        value=per_trajectory.detach()[rows].sum() * dp_size, aggregation=AggregationType.SUM
                    )
                    metrics[f"_branch_{sign}_count"] = Metric(
                        value=rows.sum().float() * dp_size, aggregation=AggregationType.SUM
                    )
        if branch_entropy_coeff > 0:
            policy_loss -= branch_entropy_coeff * objective_entropy
        if monitor and replay_rows is None:
            from verl.workers.utils.branch_grad import gradient_metrics

            # In bucketed training only the final detached whole-batch pass reports metrics.
            # Differentiate the clipped PG surrogate on a fresh leaf, never the FSDP graph.
            with torch.enable_grad():
                probe = log_prob.detach().requires_grad_(True)
                probe_loss, _ = policy_loss_fn(log_prob=probe, **pg_kwargs)
                (pg_derivative,) = torch.autograd.grad(probe_loss, probe)
            metrics.update(gradient_metrics(
                model_output, pg_derivative, turn_node_counts, valid_turn_counts, denominator,
                config.global_batch_info["dp_size"], branch_entropy_coeff,
                trajectory_weights=trajectory_weights,
            ))
        metrics["actor/decision_point_branch_entropy_normalized"] = Metric(
            value=normalized_branch_entropy, aggregation=metric_aggregation
        )
        metrics["actor/decision_branch_entropy_nodes_per_trajectory"] = Metric(
            value=trajectory_node_counts.float().mean(), aggregation=AggregationType.MEAN
        )
        # Report conditional mass over matched trajectories, not a SUM of microbatch means.
        trajectory_mass = (decision_branch_legal_mass * branch_found).sum(dim=(1, 2))
        trajectory_mass = trajectory_mass / trajectory_node_counts.clamp(min=1)
        metrics["actor/decision_point_branch_legal_mass"] = Metric(
            value=trajectory_mass.sum() * config.global_batch_info["dp_size"] / max(batch_num_branch_trajectories, 1),
            aggregation=metric_aggregation,
        )

    # add kl loss
    if config.use_kl_loss:
        ref_log_prob = data["ref_log_prob"]
        # compute kl loss
        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
        kl_loss = agg_loss(
            loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=metric_aggregation)
        metrics["kl_coef"] = config.kl_loss_coef

    return policy_loss, metrics


def value_loss(config: CriticConfig, model_output, data: TensorDict, dp_group=None):
    """value loss

    Args:
        config: CriticConfig
        model_output: model output from the model
        data: the input to the model
        dp_group: data paralle group

    Returns:
        value loss
    """
    vpreds = no_padding_2_padding(model_output["values"], data)  # (bsz, response_length)

    # select fields and convert to padded tensor
    data = data.select("values", "returns", "response_mask").to_padded_tensor()
    values = data["values"]
    returns = data["returns"]
    response_mask = data["response_mask"].to(bool)

    vf_loss, vf_clipfrac = compute_value_loss(
        vpreds=vpreds,
        values=values,
        returns=returns,
        response_mask=response_mask,
        cliprange_value=config.cliprange_value,
        loss_agg_mode=config.loss_agg_mode,
    )

    metrics = {}

    metrics.update(
        {
            "critic/vf_loss": vf_loss.detach().item(),
            "critic/vf_clipfrac": vf_clipfrac.detach().item(),
            "critic/vpred_mean": masked_mean(vpreds, response_mask).detach().item(),
        }
    )

    return vf_loss, metrics


def diffusion_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None):
    """Compute loss for diffusion model"""
    log_prob = model_output["log_probs"]

    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    metrics = {}

    response_mask = data["response_mask"].to(bool)
    # compute policy loss
    old_log_prob = data["old_log_probs"]
    advantages = data["advantages"]

    loss_agg_mode = config.loss_agg_mode

    loss_mode = config.policy_loss.get("loss_mode", "flow_grpo")

    policy_loss_fn = get_policy_loss_fn(loss_mode)
    pg_loss, pg_metrics = policy_loss_fn(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        config=config,
        rollout_is_weights=None,
    )

    pg_metrics = Metric.from_dict(pg_metrics, aggregation=AggregationType.MEAN)

    metrics.update(pg_metrics)
    metrics["actor/pg_loss"] = Metric(value=pg_loss, aggregation=AggregationType.MEAN)
    policy_loss = pg_loss

    if config.use_kl_loss:
        ref_prev_sample_mean = data["ref_prev_sample_mean"]
        prev_sample_mean = model_output["prev_sample_mean"]
        std_dev_t = model_output["std_dev_t"]
        kl_loss = kl_penalty_image(
            prev_sample_mean=prev_sample_mean, ref_prev_sample_mean=ref_prev_sample_mean, std_dev_t=std_dev_t
        )

        policy_loss += kl_loss * config.kl_loss_coef
        metrics["kl_loss"] = Metric(value=kl_loss, aggregation=AggregationType.MEAN)
        metrics["kl_coef"] = config.kl_loss_coef

    gradient_accumulation_steps = tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=None)
    policy_loss = policy_loss / gradient_accumulation_steps

    return policy_loss, metrics
