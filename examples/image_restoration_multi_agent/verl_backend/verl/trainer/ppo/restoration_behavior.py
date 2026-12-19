# SPDX-License-Identifier: Apache-2.0
"""Empirical behavior diagnostics on the global restoration rollout, not policy losses."""

import logging
import math
from collections import Counter, defaultdict

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo.metric_utils import _empirical_entropy, _normalize_restoration_action_histories

logger = logging.getLogger(__name__)
Path = tuple[str, ...]


def _matched_entropy(paths: list[Path], size: int) -> float:
    """Exact expected plug-in entropy for a uniform subset without replacement (1 <= size <= N).

    A path occurring c times has hypergeometric multiplicity in the subset. Sum its
    expected entropy contribution, grouping equal c's. No training RNG is touched.
    """
    total = len(paths)
    denominator = math.comb(total, size)
    return math.fsum(
        multiplicity * (math.comb(count, k) * math.comb(total - count, size - k) / denominator)
        * (k / size) * math.log(size / k)
        for count, multiplicity in Counter(Counter(paths).values()).items()
        for k in range(max(1, size - total + count), min(size, count) + 1)
    )


@torch.no_grad()
def compute_restoration_behavior_metrics(batch: DataProto) -> dict[str, float | int]:
    """Use the same successful non-stop histories as actor/action_path_entropy.

    Turn t denotes the t-th successful action. Condition on its full preceding
    action prefix among paths reaching t, weighting prefixes by their frequency.
    Advantage signs are taken over response tokens only; empty paths and rows
    without a finite masked mean do not enter either sign group. Missing groups
    have zero count and no entropy observation, unlike deterministic groups.
    """
    data = batch.non_tensor_batch
    if not len(batch) or "action_history" not in data:
        return {}
    try:
        histories = _normalize_restoration_action_histories(data["action_history"], len(batch))
    except ValueError as exc:
        logger.warning("Cannot compute restoration behavior: %s", exc)
        return {}
    sources = data.get("data_source")
    if sources is not None:
        sources = np.asarray(sources, dtype=object).reshape(-1)
        histories = [() if src == "alfworld" else path for src, path in zip(sources, histories, strict=True)]
    paths = [path for path in histories if path]
    metrics: dict[str, float | int] = {"behavior/path_count": len(paths)}
    if paths:
        actions = Counter(action for path in paths for action in path)
        metrics["behavior/action_top1_share"] = max(actions.values()) / sum(actions.values())
        metrics["behavior/path_top1_share"] = max(Counter(paths).values()) / len(paths)
        metrics["behavior/first_action_entropy"] = _empirical_entropy([path[0] for path in paths])
        for index in range(1, max(map(len, paths))):
            groups: dict[Path, list[str]] = defaultdict(list)
            for path in paths:
                if len(path) > index:
                    groups[path[:index]].append(path[index])
            count = sum(map(len, groups.values()))
            metrics[f"behavior/turn_{index + 1}_count"] = count
            metrics[f"behavior/turn_{index + 1}_conditional_entropy"] = sum(
                len(group) * _empirical_entropy(group) for group in groups.values()
            ) / count

    if "advantages" not in batch.batch or "response_mask" not in batch.batch:
        return metrics
    mask = batch.batch["response_mask"].bool()
    advantages = batch.batch["advantages"].float().masked_fill(~mask, 0)
    means = (advantages.sum(-1) / mask.sum(-1).clamp_min(1)).tolist()
    positive, negative = [], []
    for path, mean in zip(histories, means, strict=True):
        if path and math.isfinite(mean) and mean != 0:
            (positive if mean > 0 else negative).append(path)
    matched = min(len(positive), len(negative))
    metrics["behavior/matched_path_count_per_sign"] = matched
    for name, subset in (("positive", positive), ("negative", negative)):
        metrics[f"behavior/{name}_path_count"] = len(subset)
        if subset:
            metrics[f"behavior/{name}_path_entropy"] = _empirical_entropy(subset)
        if matched:
            metrics[f"behavior/{name}_matched_path_entropy"] = _matched_entropy(subset, matched)
    return metrics
