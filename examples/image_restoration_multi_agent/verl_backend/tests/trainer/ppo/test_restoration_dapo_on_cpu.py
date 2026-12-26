# SPDX-License-Identifier: Apache-2.0
"""CPU rollout fixtures for bounded group replacement and the zero-advantage gate."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.restoration_dapo import bounded_sample, prepare_tied_groups, restoration_options
from verl.workers.utils.branch_weight import branch_weight_metrics


def row(i: int) -> dict:
    return {"extra_info": {"image_path": str(i)}}


def rollout(ids: list[int], ties: int) -> DataProto:
    rewards = torch.tensor([[0.1] * 3 if i < ties else [-1, 0, 1] for i in range(len(ids))], dtype=torch.float32)
    uid = np.repeat(ids, 3)
    return DataProto.from_dict(
        tensors={"rm_scores": rewards.reshape(-1, 1), "image_id": torch.tensor(uid)},
        non_tensors={
            "uid": uid,
            "extra_info": np.array([row(i)["extra_info"] for i in uid]),
            "multi_modal_inputs": np.array([{"pixel": i} for i in uid]),
            "action_history": np.array([["dehaze", "stop"] for _ in uid], dtype=object),
        },
    )


@pytest.mark.parametrize(
    "ties, failed, waves", [(0, 0, []), (3, 1, [3, 1]), (16, 8, [8]), (12, 0, [8]), (1, 8, [1] * 8)]
)
def test_bounded(ties: int, failed: int, waves: list[int]) -> None:
    seen = set(range(16))
    sizes = []

    def generate(rows: list[dict]) -> DataProto:
        ids = [int(r["extra_info"]["image_path"]) for r in rows]
        assert seen.isdisjoint(ids) and len(set(ids)) == len(ids)
        seen.update(ids)
        result = rollout(ids, failed - sum(sizes))
        sizes.append(len(rows))
        result.non_tensor_batch["diagnostic"] = np.repeat(ids, 3)
        return result

    dataset = [row(i // 2) for i in range(100)]
    batch, metrics = bounded_sample(rollout(list(range(16)), ties), dataset, generate, 8, 42)
    assert sizes == waves and len(batch) == 48
    assert metrics["dapo/sampled_groups"] == 16 + sum(waves)
    replaced = sum(waves) - failed
    assert metrics["dapo/replaced_groups"] == replaced
    assert metrics["dapo/fallback_groups"] == ties - replaced
    assert metrics["dapo/final_zero_group_ratio"] == (ties - replaced) / 16
    uid = batch.non_tensor_batch["uid"]
    assert uid[replaced * 3 :: 3].tolist() == list(range(replaced, 16))
    assert (
        uid.tolist()
        == batch.batch["image_id"].tolist()
        == [m["pixel"] for m in batch.non_tensor_batch["multi_modal_inputs"]]
    )


def test_exhausted_dataset() -> None:
    initial = rollout([0], 1)
    result, metrics = bounded_sample(initial, [row(0)], pytest.fail, 8, 42)
    assert result is initial and metrics["dapo/extra_groups"] == 0


def test_gate_after_reordering() -> None:
    batch = rollout([0, 1, 2, 3], 3)
    history = batch.non_tensor_batch["action_history"]
    history[3, 0] = "denoise"
    history[6:9, 0] = "stop"
    batch = batch.select_idxs(np.arange(12).reshape(4, 3).T.ravel())
    data = batch.batch
    data["token_level_rewards"] = data["rm_scores"].clone()
    data["advantages"] = data["returns"] = data["rm_scores"].clone()
    data["response_mask"] = torch.ones(12, 1)
    data["decision_branch_found"] = torch.ones(12, 1, dtype=torch.bool)
    data["decision_branch_found"][0] = False
    assert prepare_tied_groups(batch, 0.5)["branch/zero_eligible_groups"] == 1
    assert data["zero_adv_branch_weight"].tolist() == [0.5, 0, 0, 0] * 3
    assert data["advantages"].flatten().tolist() == [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 1]
    torch.testing.assert_close(data["token_level_rewards"], data["rm_scores"])
    metrics = branch_weight_metrics(batch, 1, 0.002)
    assert metrics["branch/zero_active_trajectories"] == 2
    assert metrics["branch/zero_active_groups"] == 1


def test_options() -> None:
    cfg = OmegaConf.create({"trainer": {}})
    assert restoration_options(cfg) == (0, 0)
    cfg.trainer.restoration_dapo = {"enabled": True, "max_extra_groups": 9}
    with pytest.raises(ValueError, match="extra groups"):
        restoration_options(cfg)


def test_trainer_replacement_request() -> None:
    from types import SimpleNamespace

    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.dataset.rl_dataset import collate_fn

    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"temperature": 1, "n": 3}}})
    trainer.global_steps = 14
    trainer.train_dataloader = SimpleNamespace(collate_fn=collate_fn)

    def generate(request: DataProto) -> DataProto:
        assert request.meta_info["global_steps"] == 14
        assert len(request) == 6
        assert request.non_tensor_batch["index"].tolist() == [10] * 3 + [11] * 3
        return DataProto.from_dict(tensors={"rm_scores": torch.arange(6).reshape(6, 1)}, meta_info={"timing": {}})

    trainer.async_rollout_manager = SimpleNamespace(generate_sequences=generate)
    rows = [dict(row(i), index=i, dummy_tensor=torch.tensor([0])) for i in (10, 11)]
    output = trainer._generate_replacements(rows)
    uid = output.non_tensor_batch["uid"]
    assert uid[0] != uid[3] and uid.tolist() == [uid[0]] * 3 + [uid[3]] * 3
    assert "timing" not in output.meta_info and output.meta_info["temperature"] == 1
