# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from types import SimpleNamespace

import numpy as np
import pytest

from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _compute_validation_turn_metrics,
    _select_validation_turn_counts,
    _validation_image_metrics,
)


def test_validation_num_turns_prefer_actual_tool_call_counts() -> None:
    counts, are_tool_calls = _select_validation_turn_counts(
        {
            "__num_turns__": np.array([7, 11], dtype=np.int32),
            "tool_call_counts": np.array([1, 3], dtype=object),
        }
    )

    assert are_tool_calls is True
    assert counts is not None
    np.testing.assert_array_equal(counts, np.array([1, 3], dtype=np.int64))

    metrics = _compute_validation_turn_metrics([counts], sample_turns_are_tool_calls=are_tool_calls)

    assert metrics["val-aux/num_turns/min"] == 1
    assert metrics["val-aux/num_turns/max"] == 3
    assert metrics["val-aux/num_turns/mean"] == 2.0
    assert metrics["val-aux/tool_call_counts/min"] == 1
    assert metrics["val-aux/tool_call_counts/max"] == 3
    assert metrics["val-aux/tool_call_counts/mean"] == 2.0


def test_validation_num_turns_fall_back_to_chat_turns_without_tool_counts() -> None:
    counts, are_tool_calls = _select_validation_turn_counts(
        {"__num_turns__": np.array([2, 6], dtype=np.int32)}
    )

    assert are_tool_calls is False
    assert counts is not None
    np.testing.assert_array_equal(counts, np.array([2, 6], dtype=np.int64))

    metrics = _compute_validation_turn_metrics([counts], sample_turns_are_tool_calls=are_tool_calls)

    assert metrics["val-aux/num_turns/min"] == 2
    assert metrics["val-aux/num_turns/max"] == 6
    assert metrics["val-aux/num_turns/mean"] == 4.0
    assert "val-aux/tool_call_counts/min" not in metrics


def test_validation_num_turns_are_absent_without_supported_count_fields() -> None:
    counts, are_tool_calls = _select_validation_turn_counts({})

    assert counts is None
    assert are_tool_calls is False
    assert _compute_validation_turn_metrics([], sample_turns_are_tool_calls=False) == {}


def test_validation_image_reward_is_independent_of_penalties_and_checkpoint_selection() -> None:
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = SimpleNamespace(trainer={})
    sources = ["restoration"] * 6
    uids = ["first"] * 3 + ["second"] * 3
    scores = [-2, -1, 0, 1, 1, 1]
    extras = {"acc": scores, "reward": scores}
    old = trainer._val_metrics_update(sources, uids, extras, [])
    expected_random = np.random.random()
    new = trainer._val_metrics_update(sources, uids, extras, [], image_rewards=[-1, 0, 1, 2, 2, 2])
    assert np.random.random() == expected_random
    assert {key: new[key] for key in old} == old
    assert trainer._select_best_validation_score(new) == trainer._select_best_validation_score(old)
    prefix = "val-image/restoration/pure_image_reward/"
    assert new[prefix + "mean@3"] == 1
    assert new[prefix + "std@3"] == pytest.approx(np.std([-1, 0, 1]) / 2)
    for n in (2, 3):
        assert new[prefix + f"best@{n}/mean"] > 1 > new[prefix + f"worst@{n}/mean"]
        assert new[prefix + f"best@{n}/std"] > 0
        assert new[prefix + f"worst@{n}/std"] > 0


def test_merged_image_reward_keeps_uid_alignment_and_excludes_other_tasks() -> None:
    trainer = object.__new__(RayPPOTrainer)
    first = {
        "data_sources": [["other", "restoration"]],
        "sample_uids": ["a", "b"],
        "image_rewards": [None, 0],
        "sample_turns": [],
        "reward_extra_infos_dict": {"reward": [99, -2]},
    }
    second = dict(first, data_sources=[["restoration"] * 2], sample_uids=["b", "b"], image_rewards=[0, 0])
    metrics = trainer._merge_validation_results(first, second)
    assert metrics["val-image/restoration/pure_image_reward/mean@3"] == 0
    assert not any(key.startswith("val-image/other/") for key in metrics)
    assert _validation_image_metrics(["other"], ["a"], [None]) == {}


@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, "missing"])
def test_missing_image_reward_does_not_bias_validation(invalid) -> None:
    with pytest.warns(UserWarning, match="Skipping val-image"):
        assert _validation_image_metrics(["restoration"] * 2, ["a", "a"], [1, invalid]) == {}
