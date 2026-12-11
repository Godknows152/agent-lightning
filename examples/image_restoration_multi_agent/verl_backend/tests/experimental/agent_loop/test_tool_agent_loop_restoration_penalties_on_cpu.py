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

import numpy as np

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


def test_missing_action_penalty_uses_current_thought_and_canonical_called_action() -> None:
    loop = _loop_with_text("")
    data = _agent_data()
    call = "<tool_call><function=restore_image><parameter=action>scunet</parameter></function></tool_call>"
    loop._apply_action_point_penalty(data, "use `SCUNET`</think>" + call, "scunet")
    loop._apply_action_point_penalty(data, "no closing tag" + call, "scunet")
    loop._apply_action_point_penalty(data, "choose another</think>" + call.replace("scunet", "unknown"), "unknown")
    assert data.tool_rewards == []
    loop._apply_action_point_penalty(data, "choose scunet2</think>" + call, "scunet")
    assert data.tool_rewards == [loop.ACTION_POINT_NOT_FOUND_PENALTY]
    assert data.extra_fields["penalty_records"][0]["reason"] == "action_not_found_in_thinking"
