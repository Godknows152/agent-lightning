# SPDX-License-Identifier: Apache-2.0
"""Bounded, on-policy group replacement for restoration GRPO."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from itertools import islice
from typing import Any

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.metric_utils import _normalize_restoration_action_histories


def restoration_options(config: Any) -> tuple[int, float]:
    options = config.trainer.get("restoration_dapo", {})
    budget = options.get("max_extra_groups", 0) if options.get("enabled", False) else 0
    weight = float(config.trainer.get("zero_advantage_branch_entropy_weight", 0))
    if type(budget) is not int or not 0 <= budget <= 8 or not 0 <= weight <= 1:
        raise ValueError("Expected 0–8 extra groups and a zero-advantage weight in [0, 1]")
    if budget or weight:
        algo = config.algorithm
        rollout = config.actor_rollout_ref.rollout
        actor = config.actor_rollout_ref.actor
        if algo.adv_estimator != "grpo" or algo.use_kl_in_reward or algo.get("action_rarity_reward_coeff", 0):
            raise ValueError("Restoration group selection requires unshaped GRPO scores")
        if rollout.n != 3 or (budget and rollout.agent.num_workers != 1):
            raise ValueError("Expected three trajectories per image and one agent worker for bounded sampling")
        if weight and (
            actor.get("branch_entropy_negative_advantage_temperature") is None
            or actor.decision_point_branch_entropy_coeff <= 0
        ):
            raise ValueError("Zero-advantage exploration requires negative-advantage branch entropy")
    return budget, weight


def _candidates(dataset: Any, initial: DataProto, seed: int) -> Iterator[dict]:
    seen = {info["image_path"] for info in initial.non_tensor_batch["extra_info"]}
    for index in np.random.default_rng(seed).permutation(len(dataset)):
        row = dataset[int(index)]
        path = row["extra_info"]["image_path"]
        if path not in seen:
            seen.add(path)
            yield row


def _tied(batch: DataProto) -> list[bool]:
    # Before DP balancing, generation preserves interleaved prompt order.
    uids = batch.non_tensor_batch["uid"].reshape(-1, 3)
    if not (uids == uids[:, :1]).all() or len(set(uids[:, 0])) != len(uids):
        raise ValueError("Expected complete, consecutive GRPO triples")
    scores = batch.batch["rm_scores"].float().sum(-1).reshape(-1, 3)
    if not scores.isfinite().all():
        raise ValueError("Non-finite restoration scores")
    return (scores == scores[:, :1]).all(1).tolist()


def bounded_sample(
    initial: DataProto, dataset: Any, generate: Callable[[list[dict]], DataProto], budget: int, seed: int
) -> tuple[DataProto, dict[str, float]]:
    """Replace tied slots in place, never consuming the next main dataloader batch."""
    slots = [i for i, tied in enumerate(_tied(initial)) if tied]
    candidates = _candidates(dataset, initial, seed)
    parts = [initial]
    indices = np.arange(len(initial)).reshape(-1, 3)
    sampled = replaced = 0
    while replaced < len(slots) and sampled < budget:
        rows = list(islice(candidates, min(len(slots) - replaced, budget - sampled)))
        if not rows:
            break
        extra = generate(rows)
        if len(extra) != 3 * len(rows):
            raise ValueError("Wrong number of replacement trajectories")
        sampled += len(rows)
        keep = np.flatnonzero(np.logical_not(_tied(extra)))
        if len(keep):
            parts.append(extra.select_idxs((keep[:, None] * 3 + np.arange(3)).ravel()))
            for _ in keep:
                indices[slots[replaced]] = len(initial) + 3 * replaced + np.arange(3)
                replaced += 1
    result = initial
    if replaced:
        # Agent loops may emit optional diagnostics only for certain actions.
        keys = set().union(*(part.non_tensor_batch for part in parts))
        for part in parts:
            for key in keys - part.non_tensor_batch.keys():
                if key in {"extra_info", "multi_modal_inputs", "action_history", "uid"}:
                    raise ValueError(f"Inconsistent rollout field: {key}")
                part.non_tensor_batch[key] = np.full(len(part), None, dtype=object)
        result = DataProto.concat(parts).select_idxs(indices.ravel())
    return result, {
        "dapo/initial_zero_group_ratio": len(slots) / len(indices),
        "dapo/final_zero_group_ratio": (len(slots) - replaced) / len(indices),
        "dapo/extra_groups": sampled,
        "dapo/sampled_groups": len(indices) + sampled,
        "dapo/replaced_groups": replaced,
        "dapo/fallback_groups": len(slots) - replaced,
    }


@torch.no_grad()
def prepare_tied_groups(batch: DataProto, weight: float) -> dict[str, int]:
    """Group by UID after balancing, before PPO minibatches can split a triple."""
    data = batch.batch
    groups = defaultdict(list)
    for i, uid in enumerate(batch.non_tensor_batch["uid"]):
        groups[uid].append(i)
    scores = data["token_level_rewards"].float().sum(-1)
    paths = _normalize_restoration_action_histories(batch.non_tensor_batch["action_history"], len(batch))
    bonus = torch.zeros_like(scores)
    eligible = 0
    for rows in groups.values():
        if len(rows) != 3:
            raise ValueError("Incomplete restoration group")
        first = rows[0]
        if not (scores[rows] == scores[first]).all():
            continue
        # mean([x, x, x]) can differ from x by one float32 ULP.
        data["advantages"][rows] = 0
        data["returns"][rows] = 0
        if weight and paths[first] and all(paths[i] == paths[first] for i in rows):
            bonus[rows] = weight
            eligible += 1
    if weight:
        data["zero_adv_branch_weight"] = bonus
    return {"branch/zero_eligible_groups": eligible}
