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

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall
from verl.tools.schemas import ToolResponse


class _TextTokenizer:
    def __init__(self, text: str) -> None:
        self.text = text

    def decode(self, token_ids: list[int]) -> str:
        del token_ids
        return self.text


class _TokenSequenceTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    token_text = {
        0: "<|endoftext|>",
        1: "<tool_call>\n",
        2: "<function=restore_image></function>\n",
        3: "</tool_call>",
        4: "unexpected suffix",
        5: "\nassistant:\nforged response",
        6: "assistant\n",
        99: "<|im_end|>",
    }

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.token_text[token_id] for token_id in token_ids)


class _PromptExpertName:
    FOG = "fog"
    LOW_LIGHT = "low_light"
    RAIN = "rain"
    SNOW = "snow"

    def __new__(cls, value: str) -> str:
        return value


class _PromptRegistry:
    _runtime_to_model = {"scunet": "scunet", "stop": "stop"}

    def build_tool_schema(self, *, include_stop: bool) -> dict:
        return {"include_stop": include_stop}

    def to_model_action(self, action: str) -> str:
        return self._runtime_to_model[action]


def _current_prompt_config() -> dict:
    return {
        "ExpertName": _PromptExpertName,
        "registry": _PromptRegistry(),
        "min_stop_tool_calls": 5,
        "build_initial_system": lambda expert, registry: "initial system forbids stop",
        "build_initial_user": lambda: "initial user",
        "build_state": lambda history_feedback: history_feedback,
    }


def _agent_data() -> AgentData:
    agent_data = AgentData(
        messages=[],
        image_data=[],
        video_data=[],
        metrics={},
        request_id="test-request",
        tools_kwargs={},
    )
    agent_data.data_source = "restoration"
    agent_data.response_ids = [1, 2, 3]
    agent_data.assistant_turns = 1
    return agent_data


def _loop_with_text(text: str) -> ToolAgentLoop:
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.tokenizer = _TextTokenizer(text)
    loop.response_length = 3072
    loop.max_tool_response_length = 1024
    loop.tool_response_truncate_side = "right"
    return loop


def _loop_with_token_sequence() -> ToolAgentLoop:
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.tokenizer = _TokenSequenceTokenizer()
    return loop


def test_trailing_eos_and_pad_tokens_do_not_trigger_format_penalty() -> None:
    loop = _loop_with_token_sequence()
    agent_data = _agent_data()
    token_ids = [1, 2, 3, loop.tokenizer.eos_token_id, loop.tokenizer.pad_token_id]
    log_probs = [-0.1] * len(token_ids)

    trimmed_ids, trimmed_log_probs = loop._apply_tool_call_format_guardrails(agent_data, token_ids, log_probs)

    assert trimmed_ids == [1, 2, 3]
    assert trimmed_log_probs == [-0.1, -0.1, -0.1]
    assert agent_data.tool_rewards == []
    assert "penalty_records" not in agent_data.extra_fields


def test_visible_non_role_suffix_is_trimmed_without_format_penalty() -> None:
    loop = _loop_with_token_sequence()
    agent_data = _agent_data()
    token_ids = [1, 2, 3, 4, loop.tokenizer.eos_token_id]

    trimmed_ids, _ = loop._apply_tool_call_format_guardrails(agent_data, token_ids, None)

    assert trimmed_ids == [1, 2, 3]
    assert agent_data.tool_rewards == []
    assert "penalty_records" not in agent_data.extra_fields


def test_forged_assistant_role_after_tool_call_triggers_format_penalty() -> None:
    loop = _loop_with_token_sequence()
    agent_data = _agent_data()
    token_ids = [1, 2, 3, 5, loop.tokenizer.eos_token_id]

    trimmed_ids, _ = loop._apply_tool_call_format_guardrails(agent_data, token_ids, None)

    assert trimmed_ids == [1, 2, 3]
    assert agent_data.tool_rewards == [loop.FORGED_ROLE_AFTER_TOOL_CALL_PENALTY]
    assert agent_data.extra_fields["penalty_records"] == [
        {
            "reason": "forged_user_or_assistant_role_after_tool_call",
            "value": loop.FORGED_ROLE_AFTER_TOOL_CALL_PENALTY,
            "occurrences": 1,
            "assistant_turn": 1,
            "model_response": "<tool_call>\n<function=restore_image></function>\n</tool_call>"
            "\nassistant:\nforged response",
            "details": {"matched_role_marker": "assistant:"},
        }
    ]


def test_role_label_before_tool_call_does_not_trigger_format_penalty() -> None:
    loop = _loop_with_token_sequence()
    agent_data = _agent_data()
    token_ids = [6, 1, 2, 3, loop.tokenizer.eos_token_id]

    trimmed_ids, _ = loop._apply_tool_call_format_guardrails(agent_data, token_ids, None)

    assert trimmed_ids == [6, 1, 2, 3]
    assert agent_data.tool_rewards == []
    assert "penalty_records" not in agent_data.extra_fields


def test_multiple_tool_calls_are_trimmed_without_format_penalty() -> None:
    loop = _loop_with_token_sequence()
    agent_data = _agent_data()
    token_ids = [1, 2, 3, 1, 2, 3, loop.tokenizer.eos_token_id]

    trimmed_ids, _ = loop._apply_tool_call_format_guardrails(agent_data, token_ids, None)

    assert trimmed_ids == [1, 2, 3]
    assert agent_data.tool_rewards == []
    assert "penalty_records" not in agent_data.extra_fields


def test_malformed_xml_is_invalid_instead_of_no_tool() -> None:
    loop = _loop_with_text("<tool_call\\n<function=restore_image")
    agent_data = _agent_data()

    loop._classify_restoration_turn_without_parsed_tool(
        agent_data,
        generated_budget_exhausted=False,
    )

    assert loop.MALFORMED_TOOL_CALL_PENALTY == -10.0
    assert agent_data.tool_rewards == [loop.MALFORMED_TOOL_CALL_PENALTY]
    assert agent_data.extra_fields["invalid_tool_call_penalty_applied"] is True
    assert agent_data.extra_fields["invalid_tool_call_penalty_reason"] == "malformed_tool_call_xml"
    assert "no_tool_call_penalty_applied" not in agent_data.extra_fields
    assert "no_tool_length_penalty" not in agent_data.extra_fields
    assert agent_data.extra_fields["penalty_records"][0]["reason"] == "malformed_tool_call_xml"


def test_long_malformed_xml_has_no_additional_length_penalty() -> None:
    loop = _loop_with_text("<function=restore_image>")
    agent_data = _agent_data()
    agent_data.response_ids = list(range(512))

    loop._classify_restoration_turn_without_parsed_tool(
        agent_data,
        generated_budget_exhausted=True,
    )

    assert agent_data.tool_rewards == [loop.MALFORMED_TOOL_CALL_PENALTY]
    assert agent_data.extra_fields["invalid_tool_call_penalty"] == loop.MALFORMED_TOOL_CALL_PENALTY
    assert "no_tool_call_penalty_applied" not in agent_data.extra_fields
    assert [record["reason"] for record in agent_data.extra_fields["penalty_records"]] == [
        "malformed_tool_call_xml",
    ]


def test_plain_response_remains_no_tool() -> None:
    loop = _loop_with_text("I cannot select a restoration action.")
    agent_data = _agent_data()

    loop._classify_restoration_turn_without_parsed_tool(
        agent_data,
        generated_budget_exhausted=False,
    )

    assert loop.NO_TOOL_CALL_PENALTY == -10.0
    assert agent_data.tool_rewards == [loop.NO_TOOL_CALL_PENALTY]
    assert agent_data.extra_fields["no_tool_call_penalty_applied"] is True
    assert agent_data.extra_fields["no_tool_call_penalty_reason"] == "turn_without_tool_call"
    assert "invalid_tool_call_penalty_applied" not in agent_data.extra_fields
    assert agent_data.extra_fields["penalty_records"][0]["reason"] == "no_tool_call"


def test_long_plain_response_has_no_additional_length_penalty() -> None:
    loop = _loop_with_text("No tool call." * 100)
    agent_data = _agent_data()
    agent_data.response_ids = list(range(512))

    loop._classify_restoration_turn_without_parsed_tool(
        agent_data,
        generated_budget_exhausted=True,
    )

    assert agent_data.tool_rewards == [loop.NO_TOOL_CALL_PENALTY]
    assert [record["reason"] for record in agent_data.extra_fields["penalty_records"]] == ["no_tool_call"]


def test_records_only_iqa_base_reward_as_pure_image_restoration_reward() -> None:
    agent_data = _agent_data()

    ToolAgentLoop._record_pure_image_restoration_reward(
        agent_data,
        {
            "action": "scunet",
            "reward": 0.7,
            "base_reward": 0.25,
            "repeat_penalty": 0.1,
            "affinity_bonus": 0.55,
        },
    )
    ToolAgentLoop._record_pure_image_restoration_reward(
        agent_data,
        {"action": "stop", "reward": 1.8},
    )

    assert agent_data.pure_image_restoration_rewards == [0.25]


def test_reward_components_partition_the_complete_trajectory_reward() -> None:
    agent_data = _agent_data()
    agent_data.tool_rewards = [0.4, -1.2, -0.5]
    agent_data.pure_image_restoration_rewards = [0.25]
    agent_data.stop_rewards = [-1.2]

    components = ToolAgentLoop._finalize_restoration_reward_components(agent_data)
    trajectory_reward = float(sum(agent_data.tool_rewards))

    np.testing.assert_allclose(sum(components.values()), trajectory_reward)
    np.testing.assert_allclose(components["other_penalty"], -0.35)
    assert {key: agent_data.extra_fields[key] for key in components} == components


def test_initial_restoration_prompt_keeps_single_step_sft_messages() -> None:
    loop = _loop_with_text("")
    loop.processor = None
    loop.current_restoration_prompt = _current_prompt_config()
    agent_data = _agent_data()
    agent_data.sample_extra_info = {"expert_name": "low_light"}
    agent_data.assistant_turns = 0
    agent_data.current_prompt_history = []

    messages, schemas = loop._build_current_restoration_decision_prompt(agent_data)

    assert messages == [
        {"role": "system", "content": "initial system forbids stop"},
        {"role": "user", "content": "initial user"},
    ]
    assert schemas == [{"include_stop": True}]


def test_stop_availability_counts_only_successful_restoration_actions() -> None:
    loop = _loop_with_text("")
    loop.processor = None
    loop.current_restoration_prompt = _current_prompt_config()
    agent_data = _agent_data()
    agent_data.sample_extra_info = {"expert_name": "low_light"}
    agent_data.assistant_turns = 4
    agent_data.current_prompt_history = ["history"] * 4
    agent_data.total_tool_calls = 99

    messages, schemas = loop._build_current_restoration_decision_prompt(agent_data)

    assert schemas == [{"include_stop": True}]
    assert [message["role"] for message in messages] == ["user"]
    assert "1 more restoration tool call(s)" in messages[0]["content"]

    agent_data.current_prompt_history.append("history")
    messages, schemas = loop._build_current_restoration_decision_prompt(agent_data)

    assert schemas == [{"include_stop": True}]
    assert [message["role"] for message in messages] == ["user"]
    assert "The stop action is now available" in messages[0]["content"]


def test_failed_first_restoration_call_does_not_reinject_initial_system_prompt() -> None:
    loop = _loop_with_text("")
    loop.processor = None
    loop.current_restoration_prompt = _current_prompt_config()
    agent_data = _agent_data()
    agent_data.sample_extra_info = {"expert_name": "fog"}
    agent_data.assistant_turns = 1
    agent_data.current_prompt_history = []

    messages, schemas = loop._build_current_restoration_decision_prompt(agent_data)

    assert schemas == [{"include_stop": True}]
    assert [message["role"] for message in messages] == ["user"]
    assert "No historical restoration actions have been executed yet" in messages[0]["content"]
    assert "5 more restoration tool call(s)" in messages[0]["content"]
    assert "initial system forbids stop" not in messages[0]["content"]


class _InvalidActionTool:
    async def create(self, create_kwargs: dict) -> tuple[str, ToolResponse]:
        del create_kwargs
        return "instance-id", ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict,
        *,
        agent_data: AgentData,
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, agent_data
        action = parameters["action"]
        return (
            ToolResponse(text=f"Invalid action '{action}'"),
            -10.0,
            {"error": "invalid_action", "skip_tool_call_reward": True},
        )


def test_unknown_tool_is_recorded_as_invalid_with_same_failure_penalty() -> None:
    loop = _loop_with_text("")
    loop.tools = {"restore_image": _InvalidActionTool()}
    agent_data = _agent_data()

    response, reward, metrics = asyncio.run(
        loop._call_tool(
            FunctionCall(name="not_registered", arguments='{"action": "scunet"}'),
            tools_kwargs={},
            agent_data=agent_data,
        )
    )

    assert response.text == "Error when executing tool: unknown tool 'not_registered'"
    assert reward == loop.INVALID_TOOL_CALL_PENALTY == -10.0
    assert metrics == {
        "error": "unknown_tool",
        "requested_tool": "not_registered",
        "skip_tool_call_reward": True,
    }
    assert agent_data.extra_fields["invalid_tool_call_penalty_applied"] is True
    assert agent_data.extra_fields["invalid_tool_call_penalty_reason"] == "unknown_tool_name"
    assert agent_data.extra_fields["invalid_tool_call_penalty"] == -10.0
    assert agent_data.extra_fields["unknown_tool_call_penalty_applied"] is True
    assert agent_data.extra_fields["unknown_tool_call_penalty"] == -10.0
    assert agent_data.extra_fields["penalty_records"][0]["reason"] == "unknown_tool_name"
    assert agent_data.extra_fields["penalty_records"][0]["value"] == -10.0


class _SuccessfulRestorationTool:
    async def create(self, create_kwargs: dict) -> tuple[str, ToolResponse]:
        del create_kwargs
        return "instance-id", ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict,
        *,
        agent_data: AgentData,
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, parameters, agent_data
        return ToolResponse(text="Restoration completed."), 0.25, {"action": "scunet", "base_reward": 0.25}


class _StopRestorationTool:
    async def create(self, create_kwargs: dict) -> tuple[str, ToolResponse]:
        del create_kwargs
        return "instance-id", ToolResponse()

    async def execute(
        self,
        instance_id: str,
        parameters: dict,
        *,
        agent_data: AgentData,
    ) -> tuple[ToolResponse, float, dict]:
        del instance_id, parameters, agent_data
        return ToolResponse(text="Stopped."), -1.2, {"action": "stop"}


def test_tool_reported_invalid_action_sets_invalid_flag() -> None:
    loop = _loop_with_text("")
    loop.tools = {"restore_image": _InvalidActionTool()}
    agent_data = _agent_data()

    _, reward, metrics = asyncio.run(
        loop._call_tool(
            FunctionCall(name="restore_image", arguments='{"action": "scun"}'),
            tools_kwargs={},
            agent_data=agent_data,
        )
    )

    assert reward == -10.0
    assert metrics["error"] == "invalid_action"
    assert agent_data.extra_fields["invalid_tool_call_penalty_applied"] is True
    assert agent_data.extra_fields["invalid_tool_call_penalty_reason"] == "invalid_action"
    assert agent_data.extra_fields["invalid_tool_call_penalty"] == -10.0
    assert agent_data.extra_fields["invalid_tool_call_action"] == "scun"
    assert "no_tool_call_penalty_applied" not in agent_data.extra_fields
    assert agent_data.extra_fields["penalty_records"][0]["reason"] == "invalid_restoration_action"


def test_successful_tool_reward_has_no_fixed_call_bonus() -> None:
    loop = _loop_with_text("")
    loop.tools = {"restore_image": _SuccessfulRestorationTool()}
    loop.current_restoration_prompt = None
    loop.max_parallel_calls = 1
    loop.processor = None
    agent_data = _agent_data()
    agent_data.tool_calls = [FunctionCall(name="restore_image", arguments='{"action": "scunet"}')]
    agent_data.extra_fields["_terminate_after_tool"] = True

    state = asyncio.run(loop._handle_processing_tools_state(agent_data))

    assert state == AgentState.TERMINATED
    assert agent_data.tool_rewards == [0.25]
    assert agent_data.pure_image_restoration_rewards == [0.25]
    assert agent_data.stop_rewards == []
    assert agent_data.action_history == ["scunet"]
    assert agent_data.successful_action_history == ["scunet"]
    assert agent_data.total_tool_calls == 1


def test_next_restoration_prompt_reuses_initial_schema_without_reinjecting_system() -> None:
    loop = _loop_with_text("")
    loop.tools = {"restore_image": _SuccessfulRestorationTool()}
    loop.current_restoration_prompt = _current_prompt_config()
    loop.current_restoration_prompt["min_stop_tool_calls"] = 1
    loop.max_parallel_calls = 1
    loop.processor = None
    captured: dict = {}

    async def apply_chat_template(messages: list[dict], **kwargs: object) -> list[int]:
        captured["messages"] = messages
        captured.update(kwargs)
        return [7, 8]

    loop.apply_chat_template = apply_chat_template
    agent_data = _agent_data()
    agent_data.sample_extra_info = {"expert_name": "fog"}
    agent_data.current_prompt_history = []
    agent_data.assistant_turns = 0
    agent_data.messages, _ = loop._build_current_restoration_decision_prompt(agent_data)
    agent_data.assistant_turns = 1
    agent_data.tool_calls = [FunctionCall(name="restore_image", arguments='{"action": "scunet"}')]

    state = asyncio.run(loop._handle_processing_tools_state(agent_data))

    assert state == AgentState.GENERATING
    assert captured["tools"] is None
    assert captured["remove_system_prompt"] is True
    assert [message["role"] for message in captured["messages"]] == ["user"]
    assert "selected action scunet" in captured["messages"][0]["content"]
    assert "The stop action is now available" in captured["messages"][0]["content"]
    assert [message["role"] for message in agent_data.messages] == ["system", "user", "user"]
    assert sum(message["role"] == "system" for message in agent_data.messages) == 1


def test_executed_stop_reward_is_recorded_separately() -> None:
    loop = _loop_with_text("")
    loop.tools = {"restore_image": _StopRestorationTool()}
    loop.current_restoration_prompt = None
    loop.max_parallel_calls = 1
    loop.processor = None
    agent_data = _agent_data()
    agent_data.tool_calls = [FunctionCall(name="restore_image", arguments='{"action": "stop"}')]

    state = asyncio.run(loop._handle_processing_tools_state(agent_data))

    assert state == AgentState.TERMINATED
    assert agent_data.tool_rewards == [-1.2]
    assert agent_data.pure_image_restoration_rewards == []
    assert agent_data.stop_rewards == [-1.2]
    assert agent_data.successful_action_history == ["stop"]
    assert agent_data.total_tool_calls == 1


@pytest.mark.parametrize("balanced", [False, True])
@pytest.mark.parametrize("thought", ["another tool", "scunet2", "scunet and scunet", "SCUNET"])
def test_thought_action_location_never_changes_rollout_reward(balanced, thought):
    call = "<tool_call><function=restore_image><parameter=action>scunet</parameter></function></tool_call>"
    text = thought + "</think>" + call
    loop = _balanced_loop(text) if balanced else _loop_with_text(text)
    loop.tools = {"restore_image": SimpleNamespace(tool_schema={})}
    loop.max_generated_response_length = 2500
    loop.max_assistant_turns = loop.max_user_turns = 10

    async def generate(**kwargs):
        return SimpleNamespace(
            token_ids=[1, 2, 3], log_probs=None, num_preempted=0, extra_fields={}, routed_experts=None
        )

    async def extract(ids, schemas):
        return None, [FunctionCall(name="restore_image", arguments='{"action":"scunet"}')]

    loop.server_manager = SimpleNamespace(generate=generate)
    loop.tool_parser = SimpleNamespace(extract_tool_calls=extract)
    data = _agent_data()
    data.tool_rewards = [1.25]
    assert asyncio.run(loop._handle_generating_state(data, {})) == AgentState.PROCESSING_TOOLS
    assert data.tool_rewards == [1.25]
    assert not data.extra_fields.get("penalty_records")
    assert "action_point_not_found_penalty" not in data.extra_fields


def _balanced_loop(text: str = "") -> ToolAgentLoop:
    loop = _loop_with_text(text)
    loop.tools = {"restore_image": SimpleNamespace(config={"reward_profile": "balanced_v1"})}
    loop._configure_restoration_rewards()
    return loop


def test_balanced_budget_deduplicates_think_xml_and_no_tool() -> None:
    loop = _balanced_loop("unfinished <tool_call>")
    data = _agent_data()
    for reason in ["generated_response_length_limit_reached", "unclosed_think_block"]:
        loop._apply_output_format_penalty(data, reason=reason, response_len=3)
    loop._classify_restoration_turn_without_parsed_tool(data, generated_budget_exhausted=True)
    assert data.tool_rewards == [-5.0]
    assert data.extra_fields["invalid_tool_call_penalty"] == -5.0
    assert data.extra_fields["invalid_tool_call_penalty_applied"]
    assert [r["reason"] for r in data.extra_fields["penalty_records"]] == ["generated_response_length_limit_reached"]
    data.assistant_turns += 1
    loop._apply_output_format_penalty(data, reason="unclosed_think_block", response_len=3)
    assert data.tool_rewards == [-5.0, -2.0]
    assert data.extra_fields["output_format_penalty"] == -7.0


@pytest.mark.parametrize("suffix, cost", [(4, -1.0), (5, -2.0)])
def test_balanced_suffix_cost_is_independent_of_action_localization(suffix: int, cost: float) -> None:
    loop = _balanced_loop()
    loop.tokenizer = _TokenSequenceTokenizer()
    data = _agent_data()
    for _ in range(2):
        kept, _ = loop._apply_tool_call_format_guardrails(data, [1, 2, 3, suffix], None)
        assert kept == [1, 2, 3]
    assert data.tool_rewards == [cost]
    assert loop.TRAJECTORY_REPEAT_PENALTY_SCALE == 0
    assert _loop_with_text("").TRAJECTORY_REPEAT_PENALTY_SCALE == 1.0


@pytest.mark.parametrize("text, reason", [("analysis", "no_tool_call"), ("<tool_call>", "malformed_tool_call_xml")])
def test_balanced_unusable_response(text: str, reason: str) -> None:
    data = _agent_data()
    _balanced_loop(text)._classify_restoration_turn_without_parsed_tool(data, generated_budget_exhausted=False)
    assert data.tool_rewards == [-3.0]
    assert data.extra_fields["penalty_records"][0]["reason"] == reason


@pytest.mark.parametrize(
    "name, args", [("bad", "{}"), ("restore_image", "{"), ("restore_image", "[]"), ("restore_image", "{}")]
)
def test_balanced_invalid_invocations(name: str, args: str) -> None:
    loop = _balanced_loop()
    params = SimpleNamespace(properties={"action": {}}, required=["action"])
    loop.tools["restore_image"].tool_schema = SimpleNamespace(function=SimpleNamespace(parameters=params))
    data = _agent_data()
    _, value, _ = asyncio.run(loop._call_tool(FunctionCall(name=name, arguments=args), {}, data))
    assert value == -3.0
    assert data.extra_fields["penalty_records"][0]["value"] == value


@pytest.mark.parametrize("error", [RuntimeError, KeyError])
def test_balanced_environment_failure_is_not_a_policy_sample(error: type[Exception]) -> None:
    loop = _balanced_loop()
    data = _agent_data()

    async def fail(**kwargs):
        raise error("runtime unavailable")

    loop.tools["restore_image"].create = fail
    with pytest.raises(error, match="runtime unavailable"):
        asyncio.run(loop._call_tool(FunctionCall(name="restore_image", arguments='{"action":"scunet"}'), {}, data))
    assert not data.tool_rewards and "penalty_records" not in data.extra_fields


@pytest.mark.parametrize(("minimum", "required"), [(0, 1), (1, 1), (2, 2)])
def test_configured_stop_schema_tracks_successes(minimum, required):
    loop = _loop_with_text("")
    loop.processor = None
    loop.tools = {"restore_image": SimpleNamespace(config={"prompt_min_stop_tool_calls": minimum})}
    loop._configure_restoration_rewards()
    loop.current_restoration_prompt = _current_prompt_config()
    agent_data = _agent_data()
    agent_data.assistant_turns = 0
    agent_data.current_prompt_history = []
    _, schemas = loop._build_current_restoration_decision_prompt(agent_data)
    assert schemas == [{"include_stop": False}]
    agent_data.total_tool_calls = 99  # Neither attempted nor failed calls unlock stop.
    for n in range(required + 1):
        agent_data.assistant_turns += 1
        agent_data.successful_action_history = ["scunet"] * n
        agent_data.current_prompt_history = ["history"] * n
        messages, schemas = loop._build_current_restoration_decision_prompt(agent_data)
        assert schemas == [{"include_stop": n == required}]
        assert [msg["role"] for msg in messages] == ["user"]
        assert ('additional enum value "stop"' in messages[0]["content"]) == (n == required)
        assert ("not available yet" in messages[0]["content"]) == (n < required)


def test_rejected_stop_is_charged_once_and_does_not_end_the_episode():
    loop = _loop_with_text("")
    tool = _InvalidActionTool()
    tool.config = {"prompt_min_stop_tool_calls": 1}
    loop.tools = {"restore_image": tool}
    loop._configure_restoration_rewards()
    loop.current_restoration_prompt = _current_prompt_config()
    loop.max_parallel_calls = 1
    loop.processor = None
    agent_data = _agent_data()
    agent_data.current_prompt_history = []
    agent_data.tool_calls = [FunctionCall(name="restore_image", arguments='{"action":"stop"}')]

    async def apply_chat_template(messages, **kwargs):
        assert "not available yet" in messages[0]["content"]
        return [7, 8]

    loop.apply_chat_template = apply_chat_template
    assert asyncio.run(loop._handle_processing_tools_state(agent_data)) == AgentState.GENERATING
    assert agent_data.stop_rewards == agent_data.successful_action_history == []
    assert agent_data.tool_rewards == [-10.0]
    assert [p["reason"] for p in agent_data.extra_fields["penalty_records"]] == ["invalid_restoration_action"]
    assert agent_data._active_tool_schemas == [{"include_stop": False}]


def test_generation_persists_stop_eligibility_and_uses_matching_parser_schema():
    loop = _loop_with_text("scunet</think><tool_call></tool_call>")
    loop.processor = None
    loop.tools = {"restore_image": SimpleNamespace(config={"prompt_min_stop_tool_calls": 1})}
    loop._configure_restoration_rewards()
    loop.max_generated_response_length = 2500
    loop.max_assistant_turns = loop.max_user_turns = 10
    data = _agent_data()
    data.assistant_turns = 0
    enums = []

    async def generate(**kwargs):
        return SimpleNamespace(
            token_ids=[1, 2, 3], log_probs=None, num_preempted=0, extra_fields={"trace": 1}, routed_experts=None
        )

    async def extract(ids, schemas):
        enums.append(schemas[0].function.parameters.properties["action"].enum)
        return None, [FunctionCall(name="restore_image", arguments='{"action":"scunet"}')]

    loop.server_manager = SimpleNamespace(generate=generate)
    loop.tool_parser = SimpleNamespace(extract_tool_calls=extract)
    for eligible in [False, False, True]:
        if eligible:
            data.successful_action_history.append("scunet")
        actions = ["scunet", "stop"] if eligible else ["scunet"]
        schema = {
            "name": "restore_image",
            "description": "Restore",
            "parameters": {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": actions}},
                "required": ["action"],
            },
        }
        data._active_tool_schemas = [{"type": "function", "function": schema}]
        assert asyncio.run(loop._handle_generating_state(data, {})) == AgentState.PROCESSING_TOOLS
    assert data.extra_fields["restoration_stop_allowed"] == [False, False, True]
    assert data.extra_fields["trace"] == 1
    assert enums == [["scunet"], ["scunet"], ["scunet", "stop"]]


def test_pure_image_violations_are_diagnostics_only() -> None:
    loop = _loop_with_text("unfinished")
    loop.tools = {"restore_image": SimpleNamespace(config={"reward_profile": "pure_image_v1"})}
    loop._configure_restoration_rewards()
    assert loop.TRAJECTORY_REPEAT_PENALTY_SCALE == 0.0
    data = _agent_data()
    loop._classify_restoration_turn_without_parsed_tool(data, generated_budget_exhausted=False)
    for reason in loop._BALANCED_FORMAT_COSTS:
        data.assistant_turns += 1
        loop._apply_output_format_penalty(data, reason=reason, response_len=3)
    for name, args in [("bad", "{}"), ("restore_image", "{"), ("restore_image", "[]")]:
        _, reward, info = asyncio.run(loop._call_tool(FunctionCall(name=name, arguments=args), {}, data))
        assert reward == 0.0 and info["error"]
    assert all(r["diagnostic_only"] and r["value"] == 0.0 for r in data.extra_fields["penalty_records"])
    assert len(data.extra_fields["penalty_records"]) == len(loop._BALANCED_FORMAT_COSTS) + 4
    assert not any(data.tool_rewards)
    assert loop._finalize_restoration_reward_components(data)["other_penalty"] == 0.0
    assert _balanced_loop()._BALANCED_FORMAT_COSTS["generated_response_length_limit_reached"] == 5.0
