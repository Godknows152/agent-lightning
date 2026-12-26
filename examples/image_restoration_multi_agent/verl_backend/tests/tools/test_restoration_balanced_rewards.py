"""CPU regression coverage for the opt-in balanced restoration rewards."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from verl.tools.restoration_tool import RestorationEnvironmentError, RestorationTool
from verl.tools.schemas import OpenAIFunctionToolSchema


def _tool(root: Path, balanced: bool = True, **kwargs) -> RestorationTool:
    config = dict(
        output_dir=str(root),
        reward_mode="marginal_efficiency_v1",
        reward_scale=4.0,
        repeat_action_penalty=0.0,
        repeat_low_gain_penalty=0.5,
        repeat_low_gain_threshold=0.03,
        use_iqa=False,
    )
    if balanced:
        config["reward_profile"] = "balanced_v1"
    config.update(kwargs)
    schema = OpenAIFunctionToolSchema.model_validate(
        {
            "type": "function",
            "function": {
                "name": "restore_image",
                "description": "Restore",
                "parameters": {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]},
            },
        }
    )
    return RestorationTool(config, schema)


def _create(tool: RestorationTool, root: Path, uid: str = "a") -> str:
    path = root / "input.png"
    Image.new("RGB", (4, 4)).save(path)
    asyncio.run(tool.create(uid, image_path=str(path)))
    return str(path)


def test_repeat_cap_and_legacy_scale(tmp_path):
    tool = _tool(tmp_path)
    assert [tool._calculate_repeat_penalty(0.03, k) for k in range(6)] == [0, 0.5, 1, 1.5, 1.5, 1.5]
    assert tool._calculate_repeat_penalty(0.031, 4) == 0
    legacy = _tool(tmp_path, balanced=False, repeat_action_penalty=0.75, repeat_low_gain_penalty=2.0)
    assert legacy._calculate_repeat_penalty(0.03, 4) == 11
    assert legacy._build_iqa_cache_signature() != tool._build_iqa_cache_signature()
    assert legacy._build_tool_result_cache_signature() != tool._build_tool_result_cache_signature()


@pytest.mark.parametrize("balanced, penalty", [(True, -3.0), (False, -10.0)])
def test_invalid_action_is_still_a_policy_error(tmp_path, balanced, penalty):
    tool = _tool(tmp_path, balanced)
    _create(tool, tmp_path)
    tool._run_action_and_score = AsyncMock()
    _, reward, info = asyncio.run(tool.execute("a", {"action": "not_real"}))
    assert info["error"] == "invalid_action" and reward == penalty
    assert tool.get_instance_state("a")["trajectory_calls"][0]["reward"] == penalty
    tool._run_action_and_score.assert_not_awaited()


@pytest.mark.parametrize("cache", [False, True])
def test_retry_commits_only_one_valid_result(tmp_path, cache):
    tool = _tool(tmp_path, enable_tool_result_cache=cache)
    _create(tool, tmp_path)
    output = tmp_path / "result.png"
    Image.new("RGB", (4, 4)).save(output)
    tool._run_action_and_score = AsyncMock(
        side_effect=[OSError("temporary"), ({"output_path": str(output)}, [1.0] * 5)]
    )
    response, reward, info = asyncio.run(tool.execute("a", {"action": "scunet"}))
    assert response.image[0].size == (4, 4)
    assert reward == pytest.approx(4.0 - 0.12) and info["repeat_penalty"] == 0
    state = tool.get_instance_state("a")
    assert state["step"] == 1 and state["rewards_history"] == [reward]
    assert len(state["trajectory_calls"]) == 1 and tool._run_action_and_score.await_count == 2
    if cache:
        _create(tool, tmp_path, "b")
        response, cached_reward, info = asyncio.run(tool.execute("b", {"action": "scunet"}))
        assert info["tool_result_cache_hit"] and cached_reward == reward
        assert response.image[0].size == (4, 4) and tool._run_action_and_score.await_count == 2


@pytest.mark.parametrize("failure", ["exception", "missing", "corrupt", "nan", "short"])
def test_persistent_failure_does_not_mutate_trajectory(tmp_path, failure):
    tool = _tool(tmp_path, enable_tool_result_cache=True)
    path = _create(tool, tmp_path)
    scores = [0.0] * 5
    if failure == "missing":
        path = str(tmp_path / "absent.png")
    elif failure == "corrupt":
        path = str(tmp_path / "corrupt.png")
        Path(path).write_bytes(b"invalid")
    elif failure == "nan":
        scores[0] = float("nan")
    elif failure == "short":
        scores.pop()
    tool._run_action_and_score = AsyncMock(return_value=({"output_path": path}, scores))
    if failure == "exception":
        tool._run_action_and_score.side_effect = RuntimeError("tool unavailable")
    with pytest.raises(RestorationEnvironmentError, match="failed twice"):
        asyncio.run(tool.execute("a", {"action": "scunet"}))
    assert tool._run_action_and_score.await_count == 2
    state = tool.get_instance_state("a")
    assert state["step"] == 0 and state["actions_history"] == []
    assert state["rewards_history"] == [] and state["trajectory_calls"] == []
    assert not list(tool.tool_result_cache.cache_dir.rglob("metadata.json"))


def test_iqa_failure_is_not_zero_filled(tmp_path):
    tool = _tool(tmp_path, use_iqa=True, enable_identity_iqa_cache=True)
    tool._iqa = Mock()
    tool._iqa.get_iqa_score.side_effect = OSError("scorer down")
    with pytest.raises(RestorationEnvironmentError, match="initialize"):
        _create(tool, tmp_path)
    assert tool._iqa.get_iqa_score.call_count == 2 and tool.get_instance_state("a") is None
    with pytest.raises(OSError, match="scorer down"):
        tool._get_iqa_scores_on_worker(Mock(iqa=tool._iqa), "bad.png")
    legacy = _tool(tmp_path, balanced=False, use_iqa=True)
    legacy._iqa = tool._iqa
    assert legacy._get_iqa_scores("bad.png") == [0.0] * 5


def test_legacy_failure_reward_and_no_retry(tmp_path):
    tool = _tool(tmp_path, balanced=False)
    _create(tool, tmp_path)
    tool._run_action_and_score = AsyncMock(side_effect=RuntimeError("tool failure"))
    _, reward, info = asyncio.run(tool.execute("a", {"action": "scunet"}))
    assert reward == -5.0 and info["error"] == "tool failure"
    assert tool._run_action_and_score.await_count == 1


def test_failed_retry_propagates_through_agent_loop(tmp_path):
    from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop

    tool = _tool(tmp_path)
    _create(tool, tmp_path)
    tool._run_action_and_score = AsyncMock(side_effect=KeyError("broken runtime"))
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.tools = {"restore_image": tool}
    loop._configure_restoration_rewards()
    assert loop._balanced_rewards
    data = SimpleNamespace(
        data_source="restoration", tool_instances={"restore_image": "a"}, tool_instance_lock=asyncio.Lock()
    )
    call = SimpleNamespace(name="restore_image", arguments='{"action": "scunet"}')
    with pytest.raises(RestorationEnvironmentError, match="failed twice"):
        asyncio.run(loop._call_tool(call, {}, data))
    assert tool._run_action_and_score.await_count == 2


@pytest.mark.parametrize("threshold", [0, 1, 2])
def test_stop_availability_only_counts_successful_repairs(tmp_path, threshold):
    tool = _tool(tmp_path, prompt_min_stop_tool_calls=threshold)
    _create(tool, tmp_path)
    state = tool.get_instance_state("a")
    tool._run_action_and_score = AsyncMock(return_value=({"output_path": state["original_image"]}, [0.25] * 5))
    for step in range(max(1, threshold)):
        response, reward, info = asyncio.run(tool.execute("a", {"action": "stop"}))
        assert reward == -3.0 and info["error"] == "invalid_action" and "action" not in info
        assert "stop" not in response.text.partition("Allowed: ")[-1].split(", ")
        summary = tool._build_trajectory_summary("a", state)
        assert summary["termination_reason"] == "rollout_end_without_stop" and summary["stop_reward"] == 0.0
        assert summary["failed_tool_call_count"] == step + 1 and state["step"] == step
        assert state["trajectory_calls"][-1]["status"] == "error"
        asyncio.run(tool.execute("a", {"action": "scunet"}))
    _, reward, info = asyncio.run(tool.execute("a", {"action": "stop"}))
    assert info["action"] == "stop" and reward == 0.0
    assert tool._build_trajectory_summary("a", state)["termination_reason"] == "stop"


@pytest.mark.parametrize("cache", [False, True])
def test_in_place_runtime_retries_from_frozen_input_and_preserves_prior_turns(tmp_path, cache):
    tool = _tool(tmp_path, enable_tool_result_cache=cache)
    original = Path(_create(tool, tmp_path))
    attempts = []

    async def in_place(action, current_image, output_dir, instance_id):
        with Image.open(current_image) as image:
            value = image.getpixel((0, 0))[0]
        attempts.append((value, Path(current_image), Path(output_dir)))
        # Simulate a toolkit that writes in place and fails IQA *after* modifying the file.
        Image.new("RGB", (4, 4), (value + 1, 0, 0)).save(current_image)
        if len(attempts) == 1:
            raise OSError("IQA unavailable after restoration")
        return {"output_path": current_image}, [0.1 * (value + 1)] * 5

    tool._run_action_and_score = in_place
    for step in range(2):
        response, _, _ = asyncio.run(tool.execute("a", {"action": "scunet"}))
        assert response.image[0].getpixel((0, 0))[0] == step + 1
    state = tool.get_instance_state("a")
    snapshots = [Path(path) for _, path in state["processed_images"]]
    assert len({path.parent for path in snapshots}) == 2
    assert [v for v, _, _ in attempts] == [0, 0, 1]
    assert len({output_dir for _, _, output_dir in attempts}) == 3
    assert all(not path.exists() and not work.exists() for _, path, work in attempts)
    assert len(state["trajectory_calls"]) == state["step"] == 2
    for value, path in enumerate([original, *snapshots]):
        with Image.open(path) as image:
            assert image.getpixel((0, 0))[0] == value
    if cache:
        asyncio.run(tool.create("b", image_path=str(original)))
        for step in range(2):
            response, _, info = asyncio.run(tool.execute("b", {"action": "scunet"}))
            assert info["tool_result_cache_hit"] and response.image[0].getpixel((0, 0))[0] == step + 1
            assert not snapshots[step].samefile(info["output_path"])
        assert len(attempts) == 3


def test_persistent_in_place_failure_leaves_original_and_cache_untouched(tmp_path):
    tool = _tool(tmp_path, enable_tool_result_cache=True)
    original = Path(_create(tool, tmp_path))
    expected = original.read_bytes()

    async def fail(action, current_image, output_dir, instance_id):
        assert Path(current_image).read_bytes() == expected
        Path(current_image).write_bytes(b"broken")
        raise OSError("IQA failed")

    tool._run_action_and_score = fail
    with pytest.raises(RestorationEnvironmentError, match="failed twice"):
        asyncio.run(tool.execute("a", {"action": "scunet"}))
    assert original.read_bytes() == expected
    state = tool.get_instance_state("a")
    assert state["step"] == 0 and not state["trajectory_calls"]
    assert not list(tool.tool_result_cache.cache_dir.rglob("metadata.json"))


def test_competing_cache_publishers_cannot_replace_a_complete_pair(tmp_path):
    tool = _tool(tmp_path, enable_tool_result_cache=True)
    original = _create(tool, tmp_path)
    cache = tool.tool_result_cache
    source = tmp_path / "output.png"
    for value in (1, 2):
        Image.new("RGB", (4, 4), (value, 0, 0)).save(source)
        assert cache.put("scunet", original, {"output_path": str(source)}, [float(value)] * 5)
    entry = cache.get("scunet", original, str(tmp_path))
    assert entry.iqa_scores == [1.0] * 5
    with Image.open(entry.result["output_path"]) as image:
        assert image.getpixel((0, 0))[0] == 1
    cached_file = cache._entry_dir(entry.cache_key) / "image.png"
    assert not cached_file.samefile(entry.result["output_path"])
    # A stale or torn pair must not be accepted as a valid policy sample.
    cached_file.write_bytes(source.read_bytes())
    assert cache.get("scunet", original, str(tmp_path)) is None


def test_pure_image_rewards_and_stop_gate(tmp_path: Path) -> None:
    tool = _tool(
        tmp_path, reward_profile="pure_image_v1", tool_call_cost=0.0, repeat_low_gain_penalty=0.0,
        prompt_min_stop_tool_calls=1,
    )
    _create(tool, tmp_path)
    for action in ("stop", "invalid"):
        _, reward, info = asyncio.run(tool.execute("a", {"action": action}))
        assert reward == 0.0 and info["error"] == "invalid_action"
    tool._run_action_and_score = AsyncMock(
        side_effect=[({"output_path": str(tmp_path / "input.png")}, [score] * 5) for score in (3.0, 0.5)]
    )
    for expected in (12.0, -10.0):
        _, reward, info = asyncio.run(tool.execute("a", {"action": "scunet"}))
        assert reward == info["base_reward"] == pytest.approx(expected)
        assert info["repeat_penalty"] == info["tool_call_cost"] == 0.0
    _, reward, info = asyncio.run(tool.execute("a", {"action": "stop"}))
    assert reward == 0.0 and info["action"] == "stop"


def test_pure_image_rejects_residual_costs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pure_image_v1"):
        _tool(tmp_path, reward_profile="pure_image_v1")
