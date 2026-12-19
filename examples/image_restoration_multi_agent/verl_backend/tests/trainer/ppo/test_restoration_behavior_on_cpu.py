# SPDX-License-Identifier: Apache-2.0

import math
from itertools import combinations

import numpy as np
import pytest
import torch

from verl import DataProto
from verl.trainer.ppo.metric_utils import _empirical_entropy
from verl.trainer.ppo.restoration_behavior import _matched_entropy, compute_restoration_behavior_metrics


def test_expected_entropy_matches_exhaustive_sampling():
    paths = [(action,) for action in "aaabbc"]
    for size in range(1, len(paths) + 1):
        entropies = [_empirical_entropy(list(subset)) for subset in combinations(paths, size)]
        assert _matched_entropy(paths, size) == pytest.approx(np.mean(entropies))


def test_behavior_conditions_on_prefix_and_keeps_original_row_alignment():
    histories = [["a", "x", "q"], ["stop"], ["a", "x", "q"], ["a", "y"], ["b", "x", "r"], ["a"], ["look"]]
    advantages = torch.tensor([[v, -100.0] for v in [1, -1, 1, 1, -1, -1, 1]])
    batch = DataProto.from_dict(
        tensors={"advantages": advantages, "response_mask": torch.tensor([[1, 0]] * len(histories))},
        non_tensors={
            "action_history": np.array(histories, dtype=object),
            "data_source": np.array(["fog"] * 6 + ["alfworld"], dtype=object),
        },
    )
    m = compute_restoration_behavior_metrics(batch)
    assert m["behavior/path_count"] == 5
    assert m["behavior/action_top1_share"] == pytest.approx(4 / 12)
    assert m["behavior/path_top1_share"] == pytest.approx(2 / 5)
    assert m["behavior/first_action_entropy"] == pytest.approx(_empirical_entropy(list("aaaab")))
    assert m["behavior/turn_2_count"] == 4
    assert m["behavior/turn_2_conditional_entropy"] == pytest.approx(0.75 * _empirical_entropy(list("xxy")))
    assert m["behavior/turn_3_count"] == 3
    assert m["behavior/turn_3_conditional_entropy"] == 0
    assert m["behavior/positive_path_count"] == 3
    assert m["behavior/negative_path_count"] == m["behavior/matched_path_count_per_sign"] == 2
    assert m["behavior/positive_path_entropy"] == pytest.approx(_empirical_entropy(list("xxy")))
    assert m["behavior/positive_matched_path_entropy"] == pytest.approx(2 / 3 * math.log(2))
    assert m["behavior/negative_matched_path_entropy"] == pytest.approx(math.log(2))
    assert torch.equal(batch.batch["advantages"], advantages)


def test_missing_sign_is_not_a_deterministic_distribution():
    batch = DataProto.from_dict(
        tensors={
            "advantages": torch.tensor([[1.0], [0.0], [float("nan")], [-1.0]]),
            "response_mask": torch.tensor([[1], [1], [1], [0]]),
        },
        non_tensors={"action_history": np.array([["a"]] * 4, dtype=object)},
    )
    m = compute_restoration_behavior_metrics(batch)
    assert m["behavior/positive_path_count"] == 1
    assert m["behavior/positive_path_entropy"] == 0
    assert m["behavior/negative_path_count"] == m["behavior/matched_path_count_per_sign"] == 0
    assert "behavior/negative_path_entropy" not in m
    assert "behavior/positive_matched_path_entropy" not in m
