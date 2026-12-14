"""CPU-only verification for counters, per-worker timings and trainer metric transport."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict

from verl.utils import restoration_profile as rp
from verl.utils import tensordict_utils as tu
from verl.workers.engine.fsdp.restoration_replay import prepare_restoration_replay
from verl.workers.engine_workers import TrainingWorker


def _data():
    td = TensorDict({"prompts": torch.tensor([[1, 2], [0, 3]])}, batch_size=[2])
    td["input_ids"] = torch.nested.as_nested_tensor(
        [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([3, 6])], layout=torch.jagged
    )
    td["attention_mask"] = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 0, 0]])
    td["loss_mask"] = torch.tensor([[1, 0, 1], [1, 0, 0]])
    td["temperature"] = torch.ones(2)

    def turn(tokens, start):
        return dict(
            input_ids=torch.tensor(tokens),
            position_ids=torch.zeros(4, len(tokens)),
            response_offset=start,
            response_length=1,
            multi_modal_inputs=dict(pixel_values=torch.ones(1, 3), image_grid_thw=torch.ones(1, 3)),
        )

    records = [[turn([1, 2, 3], 0), turn([1, 2, 3, 4, 5], 2)], [turn([3, 6], 0)]]
    tu.assign_non_tensor_stack(td, "restoration_turn_contexts", records)
    return td


def test_real_infer_and_mini_batch_wrappers(monkeypatch):
    # Use different padding shapes in inference and two actor mini-batches.
    def forward(data, loss_function=None):
        with rp.replay_timer("replay_prepare"):
            replay = prepare_restoration_replay(data)
        with rp.replay_timer("model_forward"):
            logits = replay.restore(torch.ones_like(replay.labels), data)
        return tu.get_tensordict({"log_probs": logits}, non_tensor_dict={"metrics": {"mfu": 1.0}})

    engine = SimpleNamespace(
        eval_mode=lambda **kw: nullcontext(),
        train_mode=lambda **kw: nullcontext(),
        get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1,
        get_data_parallel_rank=lambda: 0,
        is_mp_src_rank_with_outputs=lambda: True,
        infer_batch=forward,
    )
    worker = SimpleNamespace(
        device_name="cpu",
        model_config={},
        config=SimpleNamespace(turn_context_chunk_tokens=None),
        engine_config=SimpleNamespace(
            use_dynamic_bsz=False,
            infer_micro_batch_size_per_gpu=2,
            infer_max_token_len_per_gpu=None,
            use_fused_kernels=False,
        ),
        engine=engine,
        _postprocess_output=lambda output, **kw: output,
        loss_fn=None,
        train_batch=forward,
    )
    output = TrainingWorker.infer_batch(worker, data=_data())
    for stage in ("old_log_prob", "ref"):
        # DP outputs carry identical non-tensor metadata; concatenation must not double it.
        metrics = rp.replay_metrics(tu.concat_tensordict([output, output.clone()]), stage)
        key = f"replay/{stage}/"
        assert metrics[key + "original_tokens"] == 7
        assert metrics[key + "expanded_tokens"] == 10
        assert metrics[key + "padded_tokens"] == 15
        assert metrics[key + "padding_ratio"] == pytest.approx(5 / 15)
        assert metrics[key + "rows"] == metrics[key + "generated_tokens"] == 3
        assert metrics[f"timing_s/{stage}/model_forward"] >= 0
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda out, val, group: out.__setitem__(0, val))
    data = _data()
    tu.assign_non_tensor(data, mini_batch_size=1, epochs=2)
    train = TrainingWorker.train_mini_batch(worker, data)
    metrics = rp.replay_metrics(tu.concat_tensordict([train, train.clone()]), "update_actor")
    assert metrics["replay/update_actor/micro_batches"] == 4
    assert metrics["replay/update_actor/original_tokens"] == 14
    assert metrics["replay/update_actor/expanded_tokens"] == 20
    assert metrics["replay/update_actor/padded_tokens"] == 24
    assert metrics["replay/update_actor/expansion_ratio"] == pytest.approx(10 / 7)
    assert metrics["replay/update_actor/padding_ratio"] == pytest.approx(4 / 24)
    assert tu.get(train, "metrics")["mfu"] == [1.0] * 4


def test_dp_reduction_uses_weighted_ratios_and_max_of_rank_totals(monkeypatch):
    scope = rp.ReplayProfile(cuda=False)
    scope.counts.update(original_tokens=7, expanded_tokens=10, padded_tokens=15)
    scope.seconds.update(model_forward=3.0, model_backward=5.0)

    def gather(out, local, group):
        assert group == "dp"
        out[:] = [local, ({"original_tokens": 3, "expanded_tokens": 9, "padded_tokens": 9}, {"model_forward": 4.0})]

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    result = scope.collect("dp")
    assert result["replay"]["expansion_ratio"] == pytest.approx(19 / 10)
    assert result["replay"]["padding_ratio"] == pytest.approx(5 / 24)
    assert result["timing_s"] == {"model_forward": 4.0, "model_backward": 5.0}


def test_deferred_event_sync_and_scope_reset(monkeypatch):
    event = Mock()
    event.elapsed_time.return_value = 125.0
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: event)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    worker = SimpleNamespace(device_name="cuda", engine=SimpleNamespace(get_data_parallel_group=lambda: None))

    @rp.profile_restoration
    def work(self, data, fail=False):
        for _ in range(3):
            with rp.replay_timer("model_backward"):
                rp.record_replay(1, 2, 3, 1, 1)
                if fail:
                    raise ValueError("abort")
        sync.assert_not_called()
        return TensorDict({}, batch_size=[])

    with pytest.raises(ValueError, match="abort"):
        work(worker, _data(), fail=True)
    assert rp.replay_metrics(work(worker, {}), "ref") == {}
    event.record.reset_mock()
    metrics = rp.replay_metrics(work(worker, _data()), "update_actor")
    assert event.record.call_count == 6
    sync.assert_called_once()
    assert metrics["timing_s/update_actor/model_backward"] == pytest.approx(0.375)
    assert metrics["replay/update_actor/original_tokens"] == 3
