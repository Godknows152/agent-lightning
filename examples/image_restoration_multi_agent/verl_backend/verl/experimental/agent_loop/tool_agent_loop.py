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
import asyncio
import json
import logging
import math
import os
import re
import sys
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
import yaml
from PIL import Image

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    register,
)
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.experimental.agent_loop.utils import build_gpt_oss_tool_response_text
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.trainer.ppo.restoration_action_text import thinking_bounds
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class AgentState(Enum):
    PENDING = "pending"
    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    TERMINATED = "terminated"


class AgentData:
    """Encapsulates all state variables for the agent loop. AgentData is passed to tool calling in case that
    tool may need to access full history state. User can store any tool session data in `extra_fields`."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        image_data: list[Image.Image],
        video_data: list[tuple[torch.Tensor, dict[str, Any]]],
        metrics: dict[str, Any],
        request_id: str,
        tools_kwargs: dict[str, Any],
    ):
        self.messages = messages
        self.image_data = image_data
        self.video_data = video_data
        self.metrics = metrics
        self.request_id = request_id
        self.tools_kwargs = tools_kwargs

        # State variables
        self.prompt_ids: list[int] = []
        # Optional prompt used only for the next inference request.  The
        # trajectory in ``prompt_ids`` retains loss slots. A compact-context
        # loop must also replay its actual per-turn prompts during training.
        self.generation_prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []
        self.turn_scores: list[float] = []
        self.tool_rewards: list[float] = []
        self.suffix_penalized_turns: list[int] = []
        # IQA-only reward for successful image-restoration actions. This excludes
        # all non-image reward shaping.
        self.pure_image_restoration_rewards: list[float] = []
        # Reward or penalty returned by an executed stop action.
        self.stop_rewards: list[float] = []
        self.user_turns = 0
        self.assistant_turns = 0
        self.total_tool_calls = 0
        # Track action names across the trajectory for trajectory-level penalties
        self.action_history: list[str] = []
        # Keep reward diversity statistics independent from failed tool executions.
        self.successful_action_history: list[str] = []

        # Temporary state for tool calls
        self.tool_calls: list[FunctionCall] = []
        self.tool_instances: dict[str, str] = {}
        self.tool_instance_lock = asyncio.Lock()

        self.routed_experts = None

        # Extra fields for dynamic addition, e.g., tool session data
        self.extra_fields: dict[str, Any] = {}


@register("tool_agent")
class ToolAgentLoop(AgentLoopBase):
    NO_TOOL_CALL_PENALTY = -10.0
    INVALID_TOOL_CALL_PENALTY = -10.0
    MALFORMED_TOOL_CALL_PENALTY = -10.0
    OUTPUT_FORMAT_PENALTY = -10.0
    FORGED_ROLE_AFTER_TOOL_CALL_PENALTY = OUTPUT_FORMAT_PENALTY
    TOOL_CALL_START_TOKEN = "<tool_call>"
    TOOL_CALL_END_TOKEN = "</tool_call>"
    TOOL_CALL_ATTEMPT_MARKERS = ("<tool_call", "</tool_call>", "<function=", "<parameter=")
    FORGED_ROLE_AFTER_TOOL_CALL_PATTERN = re.compile(
        r"(?im)(?:^|\n|<\|im_end\|>)\s*(?:<\|im_start\|>\s*)?" r"(?:user|assistant)\s*(?::|(?=\n|$)|(?=<\|channel\|>))"
    )
    # Per-occurrence penalty for choosing the same tool more than once in a trajectory.
    # E.g. scale=1.0 → using scunet 3 times costs -1.0*(3-1) = -2.0 total.
    TRAJECTORY_REPEAT_PENALTY_SCALE = 1.0
    _balanced_rewards = False
    _pure_image_only = False
    _stop_min_successes: int | None = None
    _BALANCED_FORMAT_COSTS = {
        "generated_response_length_limit_reached": 5.0,
        "malformed_tool_call_xml": 3.0,
        "unclosed_think_block": 2.0,
        "unclosed_or_missing_think_block": 2.0,
        "forged_user_or_assistant_role_after_tool_call": 2.0,
        "trailing_output_after_tool_call": 1.0,
    }

    def _configure_restoration_rewards(self) -> None:
        """Opt in per restoration tool, without changing shared ALFWorld or legacy defaults."""
        config = getattr(self.tools.get("restore_image"), "config", {})
        # Only explicit opt-in changes legacy restoration schemas and stop handling.
        self._stop_min_successes = (
            max(1, int(config["prompt_min_stop_tool_calls"])) if "prompt_min_stop_tool_calls" in config else None
        )
        self._pure_image_only = config.get("reward_profile") == "pure_image_v1"
        if self._pure_image_only or config.get("reward_profile") == "balanced_v1":
            self._balanced_rewards = True
            invalid = 0.0 if self._pure_image_only else -3.0
            self.NO_TOOL_CALL_PENALTY = invalid
            self.INVALID_TOOL_CALL_PENALTY = invalid
            self.MALFORMED_TOOL_CALL_PENALTY = invalid
            self.OUTPUT_FORMAT_PENALTY = invalid
            self.FORGED_ROLE_AFTER_TOOL_CALL_PENALTY = 0.0 if self._pure_image_only else -2.0
            self.TRAJECTORY_REPEAT_PENALTY_SCALE = 0.0
            if self._pure_image_only:
                self._BALANCED_FORMAT_COSTS = dict.fromkeys(self._BALANCED_FORMAT_COSTS, 0.0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Initialize tools from config file
        self.max_user_turns = self.rollout_config.multi_turn.max_user_turns
        self.max_assistant_turns = self.rollout_config.multi_turn.max_assistant_turns
        self.max_parallel_calls = self.rollout_config.multi_turn.max_parallel_calls
        self.max_tool_response_length = self.rollout_config.multi_turn.max_tool_response_length
        self.tool_response_truncate_side = self.rollout_config.multi_turn.tool_response_truncate_side
        tool_config_path = self.rollout_config.multi_turn.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        self.tools = {tool.name: tool for tool in tool_list}
        self._configure_restoration_rewards()
        self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
        self.tool_parser = ToolParser.get_tool_parser(self.rollout_config.multi_turn.format, self.tokenizer)
        self.tool_parser_name = self.rollout_config.multi_turn.format

        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length
        self.max_generated_response_length = (
            self.rollout_config.multi_turn.max_generated_response_length or self.response_length
        )
        self.current_restoration_prompt = self._init_current_restoration_prompt(tool_config_path)

    @staticmethod
    def _generated_response_length(agent_data: AgentData) -> int:
        """Return the number of model tokens eligible for policy loss."""
        return sum(agent_data.response_mask)

    def _record_penalty(
        self,
        agent_data: AgentData,
        *,
        reason: str,
        value: float,
        occurrences: int = 1,
        model_response: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Keep zero-cost policy violations separate from actual penalties."""

        value = float(value)
        if self._pure_image_only and value == 0.0:
            agent_data.extra_fields.setdefault("penalty_records", []).append(
                {"reason": reason, "value": 0.0, "diagnostic_only": True, "occurrences": occurrences}
            )
            return
        if value >= 0.0:
            return

        record: dict[str, Any] = {
            "reason": reason,
            "value": value,
            "occurrences": max(1, int(occurrences)),
        }
        if agent_data.assistant_turns > 0:
            record["assistant_turn"] = int(agent_data.assistant_turns)
        if model_response is not None:
            record["model_response"] = model_response
        if details:
            record["details"] = details
        agent_data.extra_fields.setdefault("penalty_records", []).append(record)

    @staticmethod
    def _record_pure_image_restoration_reward(agent_data: AgentData, tool_metrics: dict[str, Any]) -> None:
        """Record the IQA-only reward contribution of one restoration action."""

        if getattr(agent_data, "data_source", "") != "restoration" or tool_metrics.get("action") == "stop":
            return
        base_reward = tool_metrics.get("base_reward")
        if base_reward is None:
            return
        try:
            value = float(base_reward)
        except (TypeError, ValueError):
            logger.warning("Ignoring non-numeric restoration base_reward: %r", base_reward)
            return
        if not math.isfinite(value):
            logger.warning("Ignoring non-finite restoration base_reward: %r", base_reward)
            return
        agent_data.pure_image_restoration_rewards.append(value)

    @staticmethod
    def _finalize_restoration_reward_components(agent_data: AgentData) -> dict[str, float]:
        """Partition the complete trajectory reward into three exhaustive components."""

        pure_image_reward = float(sum(agent_data.pure_image_restoration_rewards))
        stop_reward = float(sum(agent_data.stop_rewards))
        trajectory_reward = float(sum(agent_data.tool_rewards)) if agent_data.tool_rewards else 0.0
        # This signed residual includes every non-IQA, non-stop contribution,
        # including penalties, affinity shaping, and any reward clipping delta.
        other_penalty = trajectory_reward - pure_image_reward - stop_reward
        components = {
            "pure_image_restoration_reward": pure_image_reward,
            "stop_reward": stop_reward,
            "other_penalty": other_penalty,
        }
        agent_data.extra_fields.update(components)
        return components

    def _apply_no_tool_call_penalty(self, agent_data: AgentData, response_len: int, reason: str) -> None:
        """Apply one fixed penalty when a response contains no tool call."""

        agent_data.tool_rewards.append(self.NO_TOOL_CALL_PENALTY)
        agent_data.extra_fields["no_tool_call_penalty"] = self.NO_TOOL_CALL_PENALTY
        agent_data.extra_fields["no_tool_call_penalty_applied"] = True
        agent_data.extra_fields["no_tool_call_penalty_reason"] = reason
        agent_data.extra_fields["no_tool_call_response_length"] = response_len
        response_text = self.tokenizer.decode(agent_data.response_ids)
        self._record_penalty(
            agent_data,
            reason="no_tool_call",
            value=self.NO_TOOL_CALL_PENALTY,
            model_response=response_text,
            details={"trigger": reason, "response_length": response_len},
        )

    @staticmethod
    def _record_invalid_tool_call(
        agent_data: AgentData,
        *,
        reason: str,
        penalty: float | None = None,
        action: str | None = None,
        response_len: int | None = None,
    ) -> None:
        """Record an invalid parsed/tool-reported call without misclassifying it as no-tool."""

        agent_data.extra_fields["invalid_tool_call_penalty_applied"] = True
        agent_data.extra_fields["invalid_tool_call_penalty_reason"] = reason
        if penalty is not None:
            agent_data.extra_fields["invalid_tool_call_penalty"] = float(penalty)
        if action is not None:
            agent_data.extra_fields["invalid_tool_call_action"] = action
        if response_len is not None:
            agent_data.extra_fields["invalid_tool_call_response_length"] = response_len

    def _apply_malformed_tool_call_penalty(self, agent_data: AgentData, response_len: int) -> None:
        """Apply one format penalty to an attempted tool call that could not be parsed."""

        self._apply_output_format_penalty(
            agent_data,
            reason="malformed_tool_call_xml",
            response_len=response_len,
            marks_invalid_tool=True,
        )

    def _apply_output_format_penalty(
        self,
        agent_data: AgentData,
        *,
        reason: str,
        response_len: int,
        model_response: str | None = None,
        details: dict[str, Any] | None = None,
        marks_invalid_tool: bool = False,
    ) -> None:
        """Charge one root cause once. A suffix after a complete call is independent of its body."""
        penalized_turns = agent_data.extra_fields.setdefault("output_format_penalized_turns", [])
        turn = int(agent_data.assistant_turns)
        penalty = self.OUTPUT_FORMAT_PENALTY
        if self._balanced_rewards:
            penalty = -self._BALANCED_FORMAT_COSTS[reason]
            # Classify the body in severity order: budget, unparseable call, then thinking.
            # Suffix handling already chooses forged role over generic continuation.
            if reason in ("trailing_output_after_tool_call", "forged_user_or_assistant_role_after_tool_call"):
                penalized_turns = agent_data.suffix_penalized_turns
        if turn in penalized_turns:
            return
        penalized_turns.append(turn)
        agent_data.tool_rewards.append(penalty)
        agent_data.extra_fields["output_format_penalty"] = float(
            agent_data.extra_fields.get("output_format_penalty", 0.0)
        ) + penalty
        agent_data.extra_fields["output_format_penalty_applied"] = True
        self._record_penalty(
            agent_data,
            reason=reason,
            value=penalty,
            model_response=model_response or self.tokenizer.decode(agent_data.response_ids),
            details={"response_length": response_len, **(details or {})},
        )
        if marks_invalid_tool:
            self._record_invalid_tool_call(agent_data, reason=reason, penalty=penalty, response_len=response_len)

    @staticmethod
    def _has_valid_think_block(response_text: str) -> bool:
        return thinking_bounds(response_text) is not None

    def _classify_restoration_turn_without_parsed_tool(
        self,
        agent_data: AgentData,
        *,
        generated_budget_exhausted: bool,
    ) -> None:
        """Classify an empty parser result as malformed XML or a genuine no-tool response."""

        response_len = len(agent_data.response_ids)
        response_text = self.tokenizer.decode(agent_data.response_ids)
        if int(agent_data.assistant_turns) in agent_data.extra_fields.get("output_format_penalized_turns", []):
            # Mirror the already charged amount in diagnostics, without charging it again.
            penalty = self.OUTPUT_FORMAT_PENALTY
            if self._balanced_rewards and generated_budget_exhausted:
                penalty = -self._BALANCED_FORMAT_COSTS["generated_response_length_limit_reached"]
            self._record_invalid_tool_call(
                agent_data,
                reason="output_format_violation",
                penalty=penalty,
                response_len=response_len,
            )
            return
        if (
            not self._balanced_rewards
            and getattr(agent_data, "data_source", "") == "restoration"
            and not self._has_valid_think_block(response_text)
        ):
            self._apply_output_format_penalty(
                agent_data,
                reason="unclosed_or_missing_think_block",
                response_len=response_len,
                model_response=response_text,
                marks_invalid_tool=True,
            )
            return
        if any(marker in response_text for marker in self.TOOL_CALL_ATTEMPT_MARKERS):
            self._apply_malformed_tool_call_penalty(agent_data, response_len=response_len)
            return

        reason = (
            "generated_budget_exhausted_without_tool_call" if generated_budget_exhausted else "turn_without_tool_call"
        )
        self._apply_no_tool_call_penalty(agent_data, response_len=response_len, reason=reason)

    def _first_complete_tool_call_token_count(self, token_ids: list[int]) -> int | None:
        """Return the shortest generated prefix containing the first complete tool call."""

        for index in range(1, len(token_ids) + 1):
            text = self.tokenizer.decode(token_ids[:index])
            tool_call_start = text.find(self.TOOL_CALL_START_TOKEN)
            if tool_call_start >= 0 and text.find(self.TOOL_CALL_END_TOKEN, tool_call_start) >= 0:
                return index
        return None

    def _strip_trailing_termination_tokens(self, token_ids: list[int]) -> list[int]:
        """Remove trailing EOS/Pad tokens before checking tool-call format.

        SGLang includes the matched stop token in ``output_ids``. For Qwen this
        produces a raw suffix such as ``</tool_call><|im_end|>`` even though the
        model emitted no user-visible text after the tool call. Terminal
        EOS/Pad tokens are ignored before checking specifically for forged
        user/assistant role output.
        """

        termination_token_ids: set[int] = set()
        for attribute_name in ("eos_token_id", "pad_token_id"):
            token_id = getattr(self.tokenizer, attribute_name, None)
            if token_id is None:
                continue
            if isinstance(token_id, int):
                termination_token_ids.add(token_id)
            else:
                termination_token_ids.update(int(item) for item in token_id)

        format_token_ids = list(token_ids)
        while format_token_ids and format_token_ids[-1] in termination_token_ids:
            format_token_ids.pop()
        return format_token_ids

    def _apply_tool_call_format_guardrails(
        self, agent_data: AgentData, token_ids: list[int], log_probs: list[float] | None
    ) -> tuple[list[int], list[float] | None]:
        """Trim after the first tool call and penalize forged role output as malformed format."""

        if not token_ids:
            return token_ids, log_probs
        if getattr(agent_data, "data_source", "") != "restoration":
            return token_ids, log_probs

        format_token_ids = self._strip_trailing_termination_tokens(token_ids)
        text = self.tokenizer.decode(format_token_ids)
        first_tool_call_start = text.find(self.TOOL_CALL_START_TOKEN)
        first_tool_call_end = (
            text.find(self.TOOL_CALL_END_TOKEN, first_tool_call_start) if first_tool_call_start >= 0 else -1
        )
        has_complete_tool_call = first_tool_call_start >= 0 and first_tool_call_end >= 0

        forged_role_match: re.Match[str] | None = None
        if has_complete_tool_call:
            after_tool_call = text[first_tool_call_end + len(self.TOOL_CALL_END_TOKEN) :]
            forged_role_match = self.FORGED_ROLE_AFTER_TOOL_CALL_PATTERN.search(after_tool_call)

        if has_complete_tool_call:
            after_tool_call = text[first_tool_call_end + len(self.TOOL_CALL_END_TOKEN) :]
            if after_tool_call.strip():
                self._apply_output_format_penalty(
                    agent_data,
                    reason=(
                        "forged_user_or_assistant_role_after_tool_call"
                        if forged_role_match is not None
                        else "trailing_output_after_tool_call"
                    ),
                    response_len=len(token_ids),
                    model_response=text,
                    details=(
                        {"matched_role_marker": forged_role_match.group(0).strip()}
                        if forged_role_match is not None
                        else None
                    ),
                )

        keep_token_count = self._first_complete_tool_call_token_count(token_ids) if has_complete_tool_call else None
        if keep_token_count is None or keep_token_count >= len(token_ids):
            return token_ids, log_probs

        agent_data.extra_fields.setdefault("format_truncations", []).append(
            {
                "original_tokens": len(token_ids),
                "kept_tokens": keep_token_count,
                "dropped_tokens": len(token_ids) - keep_token_count,
            }
        )
        trimmed_log_probs = log_probs[:keep_token_count] if log_probs else None
        return token_ids[:keep_token_count], trimmed_log_probs

    @staticmethod
    def _count_image_markers_in_messages(messages: list[dict[str, Any]]) -> int:
        """Count image markers from message content for alignment diagnostics."""
        count = 0
        for message in messages or []:
            content = message.get("content")
            if isinstance(content, str):
                count += content.count("<image>")
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "image":
                        count += 1
                    elif item.get("type") == "text" and isinstance(item.get("text"), str):
                        count += item["text"].count("<image>")
        return count

    @staticmethod
    def _safe_len(multimodal_data: Any) -> int:
        if multimodal_data is None:
            return 0
        if isinstance(multimodal_data, list):
            return len(multimodal_data)
        return 1

    def _log_image_alignment(self, stage: str, messages: list[dict[str, Any]], images: Any, request_id: str) -> None:
        marker_count = self._count_image_markers_in_messages(messages)
        image_count = self._safe_len(images)
        if marker_count != image_count:
            logger.warning(
                "Image marker/image count mismatch at %s: markers=%d images=%d request_id=%s",
                stage,
                marker_count,
                image_count,
                request_id,
            )
        else:
            logger.info(
                "Image marker/image alignment at %s: markers=%d images=%d request_id=%s",
                stage,
                marker_count,
                image_count,
                request_id,
            )

    def _init_current_restoration_prompt(self, tool_config_path: str | None) -> dict[str, Any] | None:
        """Load the current image-restoration prompt builders for restoration rollouts."""

        try:
            example_root = Path(__file__).resolve().parents[4]
            if str(example_root) not in sys.path:
                sys.path.insert(0, str(example_root))

            from agents.prompts import (  # type: ignore[import]
                build_expert_single_step_sft_system_prompt,
                build_expert_single_step_sft_user_prompt,
                build_expert_state_prompt,
            )
            from schemas import ExpertName  # type: ignore[import]
            from tool_registry import ToolRegistry  # type: ignore[import]

            tool_config: dict[str, Any] = {}
            if tool_config_path:
                config_path = Path(tool_config_path).expanduser()
                if not config_path.is_absolute():
                    config_path = Path.cwd() / config_path
                if config_path.is_file():
                    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        tools = payload.get("tools")
                        if isinstance(tools, list) and tools and isinstance(tools[0], dict):
                            maybe_config = tools[0].get("config")
                            if isinstance(maybe_config, dict):
                                tool_config = maybe_config

            registry_path = Path(tool_config.get("tool_registry_path", example_root / "config" / "tools.yaml"))
            if not registry_path.is_absolute():
                registry_path = (example_root / registry_path).resolve()
            registry = ToolRegistry.from_yaml(registry_path)

            return {
                "ExpertName": ExpertName,
                "registry": registry,
                "registry_path": str(registry_path),
                "min_stop_tool_calls": int(
                    tool_config.get("prompt_min_stop_tool_calls", tool_config.get("stop_min_step", 3))
                ),
                "build_initial_system": build_expert_single_step_sft_system_prompt,
                "build_initial_user": build_expert_single_step_sft_user_prompt,
                "build_state": build_expert_state_prompt,
            }
        except Exception as exc:
            logger.warning("Current restoration prompt compatibility disabled: %s", exc)
            return None

    def _uses_current_restoration_prompt(self, agent_data: AgentData) -> bool:
        return bool(self.current_restoration_prompt) and getattr(agent_data, "data_source", "") == "restoration"

    def _restoration_expert_name(self, agent_data: AgentData) -> Any:
        prompt_config = self.current_restoration_prompt
        if prompt_config is None:
            return None

        ExpertName = prompt_config["ExpertName"]
        extra_info = getattr(agent_data, "sample_extra_info", {}) or {}
        raw_expert = extra_info.get("expert_name") or extra_info.get("expert") or "fog"
        aliases = {
            "fog": ExpertName.FOG,
            "fog_expert": ExpertName.FOG,
            "low_light": ExpertName.LOW_LIGHT,
            "low-light": ExpertName.LOW_LIGHT,
            "low_light_expert": ExpertName.LOW_LIGHT,
            "rain": ExpertName.RAIN,
            "rain_expert": ExpertName.RAIN,
            "snow": ExpertName.SNOW,
            "snow_expert": ExpertName.SNOW,
        }
        raw_expert = str(raw_expert)
        if raw_expert in aliases:
            return aliases[raw_expert]
        return ExpertName(raw_expert)

    def _current_image_user_content(self, text: str, include_image: bool) -> str | list[dict[str, Any]]:
        if self.processor is None or not include_image:
            return text
        image_text = text.removeprefix("<image>\n")
        return [{"type": "image"}, {"type": "text", "text": image_text}]

    def _current_history_feedback_text(self, agent_data: AgentData) -> str:
        entries = getattr(agent_data, "current_prompt_history", [])
        if not entries:
            return "No historical restoration actions have been executed yet."
        return "Historical tool feedback: " + " ".join(entries)

    def _restoration_stop_allowed(self, agent_data: AgentData) -> bool:
        """Match the tool's pre-call state, not turn count or attempted calls."""
        if self._stop_min_successes is None:
            return True
        completed = sum(action != "stop" for action in agent_data.successful_action_history)
        return agent_data.assistant_turns > 0 and completed >= self._stop_min_successes

    def _build_current_restoration_decision_prompt(
        self, agent_data: AgentData
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        prompt_config = self.current_restoration_prompt
        if prompt_config is None:
            return agent_data.messages, getattr(agent_data, "_active_tool_schemas", self.tool_schemas)

        registry = prompt_config["registry"]
        expert_name = self._restoration_expert_name(agent_data)
        min_stop_tool_calls = self._stop_min_successes or int(prompt_config["min_stop_tool_calls"])
        completed_restoration_actions = len(getattr(agent_data, "current_prompt_history", []))
        include_stop = self._restoration_stop_allowed(agent_data)
        if self._stop_min_successes is not None:
            completed_restoration_actions = sum(action != "stop" for action in agent_data.successful_action_history)
        is_initial_turn = agent_data.assistant_turns == 0

        if is_initial_turn:
            system_prompt = prompt_config["build_initial_system"](expert_name, registry)
            user_prompt = prompt_config["build_initial_user"]()
            include_image = True
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": self._current_image_user_content(user_prompt, include_image)},
            ]
        else:
            stop_available = include_stop and completed_restoration_actions >= min_stop_tool_calls
            user_prompt = prompt_config["build_state"](history_feedback=self._current_history_feedback_text(agent_data))
            if stop_available:
                if self._stop_min_successes is not None:
                    # Keep the sampled prefix unchanged. The original schema lacked stop;
                    # explicitly extend its enum in this turn's user-state message.
                    user_prompt += (
                        "\n\nTool schema update: restore_image.action now accepts the additional enum value "
                        '"stop" alongside the original restoration actions.'
                    )
                user_prompt += (
                    "\n\nThe stop action is now available. Use action stop only when further processing is unlikely "
                    "to improve the historical best image."
                )
            else:
                remaining_tool_calls = max(0, min_stop_tool_calls - completed_restoration_actions)
                user_prompt += (
                    "\n\nThe stop action is not available yet. Continue with one non-stop restoration action; "
                    f"{remaining_tool_calls} more restoration tool call(s) are required before stop becomes available."
                )
            include_image = False
            messages = [
                {"role": "user", "content": self._current_image_user_content(user_prompt, include_image)},
            ]

        tool_schemas = [registry.build_tool_schema(include_stop=include_stop)]
        return messages, tool_schemas

    def _append_current_history_feedback(
        self, agent_data: AgentData, tool_name: str, tool_metrics: dict[str, Any]
    ) -> None:
        runtime_action_value = tool_metrics.get("action")
        if not isinstance(runtime_action_value, str) or not runtime_action_value:
            return
        runtime_action = runtime_action_value
        if runtime_action == "stop":
            return
        model_action = tool_metrics.get("model_action")
        if not isinstance(model_action, str) or not model_action:
            prompt_config = self.current_restoration_prompt
            registry = prompt_config.get("registry") if prompt_config else None
            model_action = registry.to_model_action(runtime_action) if registry is not None else runtime_action
        step_value = tool_metrics.get("step")
        try:
            step_index = max(0, int(step_value) - 1)
        except Exception:
            step_index = len(getattr(agent_data, "current_prompt_history", []))

        aggregate_score = tool_metrics.get("aggregate_score")
        if isinstance(aggregate_score, (int, float)):
            score_text = f"IQA aggregate_score={float(aggregate_score):.4f}"
        else:
            score_text = "IQA score unavailable"
        entry = f"Step {step_index}: selected action {model_action}; {score_text}."
        history = getattr(agent_data, "current_prompt_history", None)
        if history is None:
            history = []
            agent_data.current_prompt_history = history
        history.append(entry)

    async def _get_or_create_tool_instance(
        self,
        tool_name: str,
        tool: Any,
        tools_kwargs: dict[str, Any],
        agent_data: AgentData,
    ) -> str:
        async with agent_data.tool_instance_lock:
            instance_id = agent_data.tool_instances.get(tool_name)
            if instance_id is not None:
                return instance_id

            kwargs = tools_kwargs.get(tool_name, {})
            instance_id, _ = await tool.create(create_kwargs=kwargs.get("create_kwargs", {}))
            agent_data.tool_instances[tool_name] = instance_id
            return instance_id

    async def _release_tool_instances(self, agent_data: AgentData) -> None:
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        for tool_name, instance_id in list(agent_data.tool_instances.items()):
            tool = active_tools.get(tool_name)
            if tool is None:
                continue
            try:
                await tool.release(instance_id)
            except Exception as e:
                logger.warning("Error when releasing tool '%s' instance '%s': %s", tool_name, instance_id, e)
        agent_data.tool_instances.clear()

    @rollout_trace_op
    async def run(
        self,
        sampling_params: dict[str, Any],
        round_barrier=None,
        phase_coordinator=None,
        **kwargs,
    ) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # extract images and videos from messages
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        metrics = {}
        request_id = uuid4().hex
        tools_kwargs = kwargs.get("tools_kwargs", {})

        agent_data = AgentData(
            messages=messages,
            image_data=images,
            video_data=videos,
            metrics=metrics,
            request_id=request_id,
            tools_kwargs=tools_kwargs,
        )

        # Per-sample tool selection: filter global tools by extra_info.tool_selection
        extra_info = kwargs.get("extra_info", {}) or {}
        tool_selection = extra_info.get("tool_selection")
        agent_data.data_source = kwargs.get("data_source", "")
        agent_data.sample_extra_info = extra_info
        agent_data.current_prompt_history = []
        if tool_selection and self.tools:
            selected = {name: self.tools[name] for name in tool_selection if name in self.tools}
            agent_data._active_tools = selected
            agent_data._active_tool_schemas = [
                t.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for t in selected.values()
            ]
        else:
            agent_data._active_tools = self.tools
            agent_data._active_tool_schemas = self.tool_schemas

        phase_coordinator_departed = False
        try:
            # State machine loop
            state = AgentState.PENDING
            generation_round = 0  # Track which generation round we're on
            while state != AgentState.TERMINATED:
                if state == AgentState.PENDING:
                    state = await self._handle_pending_state(agent_data, sampling_params)
                elif state == AgentState.GENERATING:
                    # Before submitting the generation request, wait for the
                    # round barrier if this is round 2+ (i.e., after at least
                    # one tool call has been processed).  Round 1 starts
                    # naturally for all trajectories at the same time, so no
                    # barrier is needed there.
                    if round_barrier is not None and generation_round > 0:
                        await round_barrier.wait_for_next_round()
                    generation_round += 1
                    state = await self._handle_generating_state(agent_data, sampling_params)
                    if phase_coordinator is not None:
                        await phase_coordinator.after_generation()
                        if state == AgentState.TERMINATED:
                            await phase_coordinator.depart()
                            phase_coordinator_departed = True
                elif state == AgentState.PROCESSING_TOOLS:
                    state = await self._handle_processing_tools_state(agent_data)
                    if phase_coordinator is not None:
                        await phase_coordinator.after_tool()
                        if state == AgentState.TERMINATED:
                            await phase_coordinator.depart()
                            phase_coordinator_departed = True
                else:
                    logger.error(f"Invalid state: {state}")
                    state = AgentState.TERMINATED

            # Final reward shaping guardrail for restoration tasks.
            # This ensures no-tool penalty is applied regardless of how the loop terminated
            # (e.g., max response length, max turns, or regular stop).
            if getattr(agent_data, "data_source", "") == "restoration":
                response_len = len(agent_data.response_ids or [])
                no_tool_call = agent_data.total_tool_calls == 0

                failure_already_classified = agent_data.extra_fields.get(
                    "no_tool_call_penalty_applied", False
                ) or agent_data.extra_fields.get("invalid_tool_call_penalty_applied", False)
                if no_tool_call and not failure_already_classified:
                    self._apply_no_tool_call_penalty(
                        agent_data,
                        response_len=response_len,
                        reason="trajectory_ended_without_tool_call",
                    )
                # Expose decomposed reward parts for easier diagnosis in logs.
                # Trajectory-level duplicate penalty: penalize choosing the same
                # tool multiple times across the whole trajectory (not just
                # consecutively).  The penalty grows with the number of repeats:
                #   penalty = -scale * sum(count - 1 for each tool with count > 1)
                # i.e. each extra occurrence of a repeated tool costs `scale`.
                # "stop" is excluded — calling stop multiple times is impossible
                # because the loop terminates on the first stop.
                action_counts: dict[str, int] = {}
                for a in agent_data.action_history:
                    if a != "stop":
                        action_counts[a] = action_counts.get(a, 0) + 1
                total_repeats = sum(c - 1 for c in action_counts.values() if c > 1)
                trajectory_repeat_penalty = -self.TRAJECTORY_REPEAT_PENALTY_SCALE * total_repeats
                if trajectory_repeat_penalty < 0:
                    agent_data.tool_rewards.append(trajectory_repeat_penalty)
                    agent_data.extra_fields["trajectory_repeat_penalty"] = trajectory_repeat_penalty
                    agent_data.extra_fields["trajectory_repeat_counts"] = {
                        a: c for a, c in action_counts.items() if c > 1
                    }
                    self._record_penalty(
                        agent_data,
                        reason="repeated_restoration_action",
                        value=trajectory_repeat_penalty,
                        occurrences=total_repeats,
                        details={"repeated_action_counts": agent_data.extra_fields["trajectory_repeat_counts"]},
                    )

                components = self._finalize_restoration_reward_components(agent_data)
                pure_image_reward = components["pure_image_restoration_reward"]
                stop_reward = components["stop_reward"]
                other_penalty = components["other_penalty"]
                trajectory_reward = float(sum(agent_data.tool_rewards)) if agent_data.tool_rewards else 0.0
                if self._pure_image_only and (trajectory_reward != pure_image_reward or stop_reward != 0.0):
                    raise RuntimeError("pure_image_v1 received a non-image reward contribution")
                agent_data.extra_fields["reward_components"] = {
                    "no_tool_call_penalty": float(agent_data.extra_fields.get("no_tool_call_penalty", 0.0)),
                    "invalid_tool_call_penalty": float(agent_data.extra_fields.get("invalid_tool_call_penalty", 0.0)),
                    "output_format_penalty": float(agent_data.extra_fields.get("output_format_penalty", 0.0)),
                    "response_length": response_len,
                    "trajectory_repeat_penalty": trajectory_repeat_penalty,
                    "pure_image_restoration_reward": pure_image_reward,
                    "stop_reward": stop_reward,
                    "other_penalty": other_penalty,
                    "tool_reward_sum": trajectory_reward,
                }

            # `_terminate_after_tool` is an internal state-machine flag.  It is
            # intentionally allowed to differ between trajectories while the
            # loop is running, but must not leak into the per-worker
            # non-tensor batch: DataProto.concat requires identical key sets
            # across worker outputs.
            if getattr(agent_data, "data_source", "") == "alfworld":
                agent_data.extra_fields.pop("_terminate_after_tool", None)

            # Finalize output
            response_ids = agent_data.prompt_ids[len(agent_data.prompt_ids) - len(agent_data.response_mask) :]
            prompt_ids = agent_data.prompt_ids[: len(agent_data.prompt_ids) - len(agent_data.response_mask)]
            multi_modal_data = {}
            if agent_data.image_data is not None:
                contexts = agent_data.extra_fields.get("restoration_turn_contexts")
                multi_modal_data["images"] = [contexts[0]["image"]] if contexts else agent_data.image_data
                if contexts:
                    agent_data.extra_fields.setdefault("restoration_stop_allowed", [])
            if agent_data.video_data is not None:
                multi_modal_data["videos"] = agent_data.video_data

            output: AgentLoopOutput = AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids[: self.response_length],
                response_mask=agent_data.response_mask[: self.response_length],
                multi_modal_data=multi_modal_data,
                response_logprobs=(
                    agent_data.response_logprobs[: self.response_length] if agent_data.response_logprobs else None
                ),
                num_turns=agent_data.user_turns + agent_data.assistant_turns + 1,
                metrics=agent_data.metrics,
                routed_experts=agent_data.routed_experts,
                extra_fields=agent_data.extra_fields,
            )
            output.extra_fields.update(
                {
                    "turn_scores": agent_data.turn_scores,
                    "tool_rewards": agent_data.tool_rewards,
                    "pure_image_restoration_rewards": agent_data.pure_image_restoration_rewards,
                    "stop_rewards": agent_data.stop_rewards,
                    "action_history": agent_data.successful_action_history,
                    "tool_call_counts": agent_data.total_tool_calls,
                }
            )
            return output
        finally:
            # Always depart from the round barrier, even if an exception occurred.
            # Without this, remaining trajectories would wait forever for a
            # departed trajectory that never arrives at the barrier.
            if round_barrier is not None:
                round_barrier.depart()
            if phase_coordinator is not None and not phase_coordinator_departed:
                await phase_coordinator.depart()
            await self._release_tool_instances(agent_data)

    async def _handle_pending_state(self, agent_data: AgentData, sampling_params: dict[str, Any]) -> AgentState:
        """Handle the pending state: prepare the prompt and start generation."""
        schemas = getattr(agent_data, "_active_tool_schemas", self.tool_schemas)
        if getattr(agent_data, "data_source", "") == "restoration" and self._stop_min_successes is not None:
            if not agent_data.image_data:
                raise ValueError("Restoration rollout requires an image to replay the initial state")
            if not self.current_restoration_prompt:
                raise RuntimeError("State-dependent stop requires the restoration prompt builder")
        if self._uses_current_restoration_prompt(agent_data):
            agent_data.messages, schemas = self._build_current_restoration_decision_prompt(agent_data)
            agent_data._active_tool_schemas = schemas
        self._log_image_alignment(
            stage="pending_before_apply_chat_template",
            messages=agent_data.messages,
            images=agent_data.image_data,
            request_id=agent_data.request_id,
        )
        prompt_ids = await self.apply_chat_template(
            agent_data.messages,
            tools=schemas,
            images=agent_data.image_data,
            videos=agent_data.video_data,
        )
        agent_data.prompt_ids = prompt_ids
        if getattr(agent_data, "data_source", "") == "alfworld":
            agent_data.generation_prompt_ids = list(prompt_ids)
        return AgentState.GENERATING

    async def _handle_generating_state(
        self, agent_data: AgentData, sampling_params: dict[str, Any], ignore_termination: bool = False
    ) -> AgentState:
        """Handle the generating state: generate model response and check for tool calls."""
        generated_tokens = self._generated_response_length(agent_data)
        remaining_generated_tokens = self.max_generated_response_length - generated_tokens
        if not ignore_termination and remaining_generated_tokens <= 0:
            return AgentState.TERMINATED

        is_restoration = getattr(agent_data, "data_source", "") == "restoration"
        stop_allowed = self._restoration_stop_allowed(agent_data) if is_restoration else False
        require_logprobs = is_restoration and bool(sampling_params.get("logprobs"))
        if require_logprobs and not agent_data.image_data:
            raise ValueError("Restoration logprob reuse requires the image for every sampled turn")
        generation_params = dict(sampling_params)
        generation_params["max_new_tokens"] = max(0, remaining_generated_tokens)
        generation_params.pop("max_generated_response_length", None)
        with simple_timer("generate_sequences", agent_data.metrics):
            if getattr(agent_data, "data_source", "") == "alfworld":
                generation_prompt_ids = getattr(agent_data, "generation_prompt_ids", None) or agent_data.prompt_ids
            else:
                generation_prompt_ids = agent_data.prompt_ids
            snapshot = None
            if is_restoration and agent_data.image_data:
                if len(agent_data.image_data) != 1 or agent_data.video_data:
                    raise ValueError("Restoration replay expects exactly one active image and no video")
                # Neither the mutable history nor the latest tool output is the state of an earlier turn.
                snapshot = {
                    "image": agent_data.image_data[0].copy(),
                    "prompt_ids": list(generation_prompt_ids),
                    "response_offset": len(agent_data.response_mask),
                }
            output: TokenOutput = await self.server_manager.generate(
                request_id=agent_data.request_id,
                prompt_ids=generation_prompt_ids,
                sampling_params=generation_params,
                image_data=agent_data.image_data,
                video_data=agent_data.video_data,
            )
        # first time to set num_preempted
        if agent_data.metrics.get("num_preempted") is None:
            agent_data.metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1
        # then add num_preempted to the metrics
        else:
            agent_data.metrics["num_preempted"] += output.num_preempted if output.num_preempted is not None else 0

        if not agent_data.extra_fields:
            agent_data.extra_fields.update(output.extra_fields)
        else:
            # Multi-round calls, only update the maximum max_global_steps.
            max_global_steps = output.extra_fields.get("max_global_steps", None)
            if max_global_steps:
                agent_data.extra_fields["max_global_steps"] = max_global_steps

        # Validate the raw sample before the format guard can hide a missing/nonfinite suffix.
        if require_logprobs:
            if not output.token_ids or output.log_probs is None or len(output.log_probs) != len(output.token_ids):
                raise ValueError("Restoration rollout requires one logprob per sampled token on every turn")
            if any(not math.isfinite(p) or p > 0 for p in output.log_probs):
                raise ValueError("Restoration rollout logprobs must be finite and nonpositive")
            if len(agent_data.response_logprobs) != len(agent_data.response_mask):
                raise ValueError("Restoration logprobs are misaligned before the next turn")

        agent_data.assistant_turns += 1
        response_ids, response_logprobs = self._apply_tool_call_format_guardrails(
            agent_data,
            output.token_ids,
            output.log_probs,
        )
        if require_logprobs and (
            not response_ids
            or response_ids != output.token_ids[: len(response_ids)]
            or response_logprobs != output.log_probs[: len(response_ids)]
        ):
            raise ValueError("Restoration guardrail must retain the same sampled token/logprob prefix")
        if snapshot is not None:
            snapshot["response_ids"] = list(response_ids)
            if require_logprobs:
                # Local check against flattened history before padding. Never send a second copy to Ray.
                snapshot["sampled_logprobs"] = list(response_logprobs)
            agent_data.extra_fields.setdefault("restoration_turn_contexts", []).append(snapshot)
        if is_restoration and response_ids:
            agent_data.extra_fields.setdefault("restoration_stop_allowed", []).append(stop_allowed)
        agent_data.response_ids = response_ids
        agent_data.prompt_ids += agent_data.response_ids
        if getattr(agent_data, "data_source", "") == "alfworld" and getattr(
            agent_data, "generation_prompt_ids", None
        ):
            agent_data.generation_prompt_ids += agent_data.response_ids
        agent_data.response_mask += [1] * len(agent_data.response_ids)
        if response_logprobs:
            agent_data.response_logprobs += response_logprobs

        if output.routed_experts is not None:
            agent_data.routed_experts = output.routed_experts

        # Only model-generated tokens consume the generation budget. Zero-mask
        # tool observations and reconstructed prompts still count toward the
        # trajectory tensor capacity checked after they are appended.
        generated_budget_exhausted = (
            not ignore_termination and self._generated_response_length(agent_data) >= self.max_generated_response_length
        )
        if generated_budget_exhausted and getattr(agent_data, "data_source", "") == "restoration":
            self._apply_output_format_penalty(
                agent_data,
                reason="generated_response_length_limit_reached",
                response_len=len(agent_data.response_ids),
                model_response=self.tokenizer.decode(agent_data.response_ids),
            )

        # Extract tool calls against the same per-turn schemas that were sent
        # to the model. ALFWorld replaces the action enum after every state
        # transition. The parser reads parameter types from these schemas;
        # admissible-action membership is validated separately by the tool.
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        if getattr(agent_data, "data_source", "") == "alfworld" or (
            is_restoration and self._stop_min_successes is not None
        ):
            tools = getattr(agent_data, "_active_tool_schemas", None)
            if tools is None:
                tools = [tool.tool_schema for tool in active_tools.values()]
            # ``apply_chat_template`` consumes serialized dictionaries, while
            # the parser accesses typed schema fields.
            tools = [
                OpenAIFunctionToolSchema.model_validate(tool) if isinstance(tool, dict) else tool for tool in tools
            ]
        else:
            tools = [tool.tool_schema for tool in active_tools.values()]
        _, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids, tools)

        # Check soft termination conditions (max turns) AFTER tool call extraction.
        # This ensures the final assistant turn's tool call (e.g. "stop") is still
        # processed and rewarded, rather than being silently discarded.
        at_max_assistant_turns = self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns
        at_max_user_turns = self.max_user_turns and agent_data.user_turns >= self.max_user_turns

        if getattr(agent_data, "data_source", "") == "restoration":
            response_text = self.tokenizer.decode(agent_data.response_ids)
            if not self._has_valid_think_block(response_text):
                # Without a parsed call, the stronger no-call/XML penalty subsumes unclosed thinking.
                if not self._balanced_rewards or agent_data.tool_calls:
                    self._apply_output_format_penalty(
                        agent_data,
                        reason="unclosed_think_block",
                        response_len=len(agent_data.response_ids),
                        model_response=response_text,
                        marks_invalid_tool=True,
                    )
            # Action mention/alignment is an Actor diagnostic, never a rollout reward.

        if agent_data.tool_calls:
            # If we are at max turns, still execute the tool call (e.g. "stop")
            # so its reward is computed, but mark that the loop should terminate
            # after processing the tool response.
            if at_max_assistant_turns or at_max_user_turns or generated_budget_exhausted:
                agent_data.extra_fields["_terminate_after_tool"] = True
            return AgentState.PROCESSING_TOOLS
        else:
            # No tool call — terminate.
            # Enforce tool usage per assistant turn for restoration.
            # Malformed XML is an invalid attempted call; only responses without
            # any tool-call marker are classified as genuine no-tool turns.
            if getattr(agent_data, "data_source", "") == "restoration":
                self._classify_restoration_turn_without_parsed_tool(
                    agent_data,
                    generated_budget_exhausted=generated_budget_exhausted,
                )
            return AgentState.TERMINATED

    async def _rebuild_generation_prompt_after_tool(self, agent_data: AgentData) -> None:
        """Optionally replace the next inference context after a tool turn.

        The default preserves the historical behavior.  Task-specific loops
        may override this to use a compact state prompt while keeping the full
        loss/mask trajectory in ``agent_data.prompt_ids``.
        """
        return None

    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """Handle the processing tools state: execute tool calls and prepare tool responses."""
        add_messages: list[dict[str, Any]] = []
        returned_images_this_turn: list[Any] = []
        use_latest_image_context = getattr(agent_data, "data_source", "") == "restoration"

        tasks = []
        tool_call_names = []
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            tasks.append(self._call_tool(tool_call, agent_data.tools_kwargs, agent_data))
            tool_call_names.append(tool_call.name)
        agent_data.total_tool_calls += len(tool_call_names)

        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(*tasks)

        # Check if any tool response signals a stop action — this must terminate the loop.
        # We detect it via the metrics dict returned by _call_tool (action == "stop").
        stop_triggered = any(res.get("action") == "stop" and not res.get("error") for _, _, res in responses)

        use_current_restoration_prompt = self._uses_current_restoration_prompt(agent_data)

        # Process tool responses and update multi_modal_data.
        for tool_call_name, (tool_response, tool_reward, tool_metrics) in zip(tool_call_names, responses, strict=False):
            if not use_current_restoration_prompt:
                # Create message from tool response
                if tool_response.image or tool_response.video:
                    # Multi-modal content with structured format
                    if not getattr(self.processor, "image_processor", None):
                        raise ValueError(
                            "Multimedia data can only be processed by `processor`, but the processor is None. "
                            "This error is often caused if you are using a LLM model but your tool returns multimodal "
                            "data. Plase use a vlm as the base model."
                        )
                    content = []
                    if tool_response.image and not use_latest_image_context:
                        content.append({"type": "image"})
                    if tool_response.video:
                        content.append({"type": "video"})
                    if tool_response.text:
                        content.append({"type": "text", "text": tool_response.text})
                    if tool_response.image and use_latest_image_context and not content:
                        content.append({"type": "text", "text": "Current image updated."})
                    message = {"role": "tool", "content": content}
                else:
                    # Text-only content
                    message = {"role": "tool", "content": tool_response.text or ""}

                add_messages.append(message)

            # Handle image data
            if tool_response.image:
                if isinstance(tool_response.image, list):
                    # Ensure all elements in the list are valid image objects
                    for img in tool_response.image:
                        if img is not None:  # Add a check to ensure the image is not None
                            returned_images_this_turn.append(img)
                else:
                    # Ensure the image is not None
                    if tool_response.image is not None:
                        returned_images_this_turn.append(tool_response.image)

            # Handle video data
            if tool_response.video:
                # Currently not supported, raise informative error
                logger.warning("Multimedia type 'video' is not currently supported. Only 'image' is supported.")
                raise NotImplementedError(
                    "Multimedia type 'video' is not currently supported. Only 'image' is supported."
                )

            if tool_reward is not None:
                tool_metrics = tool_metrics or {}
                self._record_pure_image_restoration_reward(agent_data, tool_metrics)
                reward_value = float(tool_reward)
                agent_data.tool_rewards.append(reward_value)
                # Record action name for trajectory-level duplicate penalty
                action_name = tool_metrics.get("action")
                if use_latest_image_context and action_name == "stop" and not tool_metrics.get("error"):
                    agent_data.stop_rewards.append(reward_value)
                if action_name:
                    agent_data.action_history.append(action_name)
                    if not tool_metrics.get("error"):
                        agent_data.successful_action_history.append(action_name)
                if use_current_restoration_prompt and not tool_metrics.get("error"):
                    self._append_current_history_feedback(agent_data, tool_call_name, tool_metrics)

        if returned_images_this_turn:
            if use_latest_image_context:
                # Preserve one visual slot and bind it to the latest restoration
                # result. Later decision prompts carry textual feedback only, so
                # no additional image tokens enter the training trajectory.
                agent_data.image_data = self._limit_image_pixels([returned_images_this_turn[-1]], self.max_image_pixels)
            else:
                if agent_data.image_data is None:
                    agent_data.image_data = []
                elif not isinstance(agent_data.image_data, list):
                    agent_data.image_data = [agent_data.image_data]
                for img in returned_images_this_turn:
                    agent_data.image_data.append(img)

        # If the model called stop, terminate the loop now so the trajectory ends
        # at the model's chosen stopping point rather than being forced by max_turns.
        if stop_triggered:
            return AgentState.TERMINATED

        # If we reached max turns before this tool call, the tool was still executed
        # (so its reward is counted), but we should not continue the loop.
        if agent_data.extra_fields.get("_terminate_after_tool"):
            return AgentState.TERMINATED

        if use_current_restoration_prompt:
            add_messages, schemas = self._build_current_restoration_decision_prompt(agent_data)
            agent_data._active_tool_schemas = schemas
            agent_data.messages.extend(add_messages)
            images = None
            videos = None
            self._log_image_alignment(
                stage="processing_tools_current_prompt_before_apply_chat_template",
                messages=add_messages,
                images=images,
                request_id=agent_data.request_id,
            )
            response_ids = await self.apply_chat_template(
                add_messages,
                tools=None,
                images=images,
                videos=videos,
                remove_system_prompt=True,
            )
        else:
            agent_data.messages.extend(add_messages)

            if self.tool_parser_name == "gpt-oss":
                logger.info("manually format tool responses for gpt-oss")
                tool_response_text = build_gpt_oss_tool_response_text(add_messages, tool_call_names)
                response_ids = await self.loop.run_in_executor(
                    None, lambda: self.tokenizer.encode(tool_response_text, add_special_tokens=False)
                )
            else:
                if use_latest_image_context:
                    # Tool-returned restoration images replace the current visual
                    # state instead of adding new image markers to the text history.
                    # The prompt keeps the original image slot and binds it to the
                    # latest image for the next generation round, while text
                    # feedback preserves action history.
                    images = None
                else:
                    # Pass None when there are no new images / videos to stay
                    # compatible with downstream image processing logic.
                    images = returned_images_this_turn if returned_images_this_turn else None
                videos = None
                self._log_image_alignment(
                    stage="processing_tools_tool_response_before_apply_chat_template",
                    messages=add_messages,
                    images=images,
                    request_id=agent_data.request_id,
                )
                response_ids = await self.apply_chat_template(
                    add_messages,
                    images=images,
                    videos=videos,
                    remove_system_prompt=True,
                )

        if len(agent_data.response_mask) + len(response_ids) >= self.response_length:
            return AgentState.TERMINATED
        # Update prompt_ids and response_mask

        self._log_image_alignment(
            stage="processing_tools_after_message_and_image_update",
            messages=agent_data.messages,
            images=agent_data.image_data,
            request_id=agent_data.request_id,
        )

        agent_data.prompt_ids += response_ids
        if getattr(agent_data, "data_source", "") == "alfworld" and getattr(
            agent_data, "generation_prompt_ids", None
        ):
            agent_data.generation_prompt_ids += response_ids
        agent_data.response_mask += [0] * len(response_ids)
        if agent_data.response_logprobs:
            agent_data.response_logprobs += [0.0] * len(response_ids)
        agent_data.user_turns += 1
        if getattr(agent_data, "data_source", "") == "alfworld":
            await self._rebuild_generation_prompt_after_tool(agent_data)

        return AgentState.GENERATING

    async def _call_tool(
        self, tool_call: FunctionCall, tools_kwargs: dict[str, Any], agent_data: AgentData
    ) -> tuple[ToolResponse, float, dict]:
        """Call tool and return tool response."""
        active_tools = getattr(agent_data, "_active_tools", self.tools)
        tool = None
        try:
            # Validate model arguments before entering the environment.
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = active_tools[tool_name]
            if getattr(agent_data, "data_source", "") == "restoration" and tool_name == "restore_image":
                schema = getattr(getattr(tool, "tool_schema", None), "function", None)
                parameters = getattr(schema, "parameters", None)
                if not isinstance(tool_args, dict):
                    penalty = self.INVALID_TOOL_CALL_PENALTY
                    self._record_invalid_tool_call(agent_data, reason="invalid_argument_object", penalty=penalty)
                    self._record_penalty(
                        agent_data,
                        reason="invalid_tool_arguments",
                        value=penalty,
                        model_response=self.tokenizer.decode(agent_data.response_ids),
                        details={"tool_name": tool_name, "argument_type": type(tool_args).__name__},
                    )
                    return (
                        ToolResponse(text="Error when executing tool: arguments must be a JSON object"),
                        penalty,
                        {"error": "invalid_argument_object", "skip_tool_call_reward": True},
                    )
                if parameters is not None:
                    allowed = set(parameters.properties)
                    required = set(parameters.required)
                    supplied = set(tool_args)
                    if supplied - allowed or required - supplied:
                        bad_names = sorted((supplied - allowed) | (required - supplied))
                        penalty = self.INVALID_TOOL_CALL_PENALTY
                        self._record_invalid_tool_call(
                            agent_data, reason="invalid_parameter_names", penalty=penalty
                        )
                        self._record_penalty(
                            agent_data,
                            reason="invalid_tool_parameter_names",
                            value=penalty,
                            model_response=self.tokenizer.decode(agent_data.response_ids),
                            details={"parameter_names": bad_names},
                        )
                        return (
                            ToolResponse(text=f"Error when executing tool: invalid parameter names {bad_names}"),
                            penalty,
                            {"error": "invalid_parameter_names", "skip_tool_call_reward": True},
                        )
            instance_id = await self._get_or_create_tool_instance(tool_name, tool, tools_kwargs, agent_data)
            tool_execution_response, tool_reward, res = await tool.execute(
                instance_id, tool_args, agent_data=agent_data
            )
            if isinstance(res, dict) and res.get("error") == "invalid_action":
                action = str(tool_args.get("action", ""))
                self._record_invalid_tool_call(
                    agent_data,
                    reason="invalid_action",
                    penalty=tool_reward,
                    action=action,
                )
                self._record_penalty(
                    agent_data,
                    reason="invalid_restoration_action",
                    value=tool_reward,
                    model_response=self.tokenizer.decode(agent_data.response_ids),
                    details={"action": action},
                )
        except json.JSONDecodeError as e:
            if self._balanced_rewards and tool is not None:
                raise  # Invalid environment data, not malformed model arguments.
            logger.warning("Error when executing tool: invalid tool arguments for '%s': %s", tool_call.name, e)
            penalty = self.INVALID_TOOL_CALL_PENALTY
            self._record_invalid_tool_call(agent_data, reason="invalid_json_arguments", penalty=penalty)
            self._record_penalty(
                agent_data,
                reason="invalid_tool_arguments",
                value=penalty,
                model_response=self.tokenizer.decode(agent_data.response_ids),
                details={"tool_name": tool_call.name},
            )
            return (
                ToolResponse(text=f"Error when executing tool: invalid tool arguments for '{tool_call.name}'"),
                penalty,
                {"error": "invalid_json_arguments", "skip_tool_call_reward": True},
            )
        except KeyError:
            if self._balanced_rewards and tool is not None:
                raise  # The tool was resolved; a missing internal key is not an unknown tool.
            logger.warning(f"Error when executing tool: unknown tool '{tool_call.name}'")
            penalty = self.INVALID_TOOL_CALL_PENALTY
            self._record_invalid_tool_call(
                agent_data,
                reason="unknown_tool_name",
                penalty=penalty,
            )
            agent_data.extra_fields["unknown_tool_call_penalty_applied"] = True
            agent_data.extra_fields["unknown_tool_call_penalty_reason"] = "unknown_tool_name"
            agent_data.extra_fields["unknown_tool_call_penalty"] = penalty
            self._record_penalty(
                agent_data,
                reason="unknown_tool_name",
                value=penalty,
                model_response=self.tokenizer.decode(agent_data.response_ids),
                details={"tool_name": tool_call.name},
            )
            return (
                ToolResponse(
                    text=f"Error when executing tool: unknown tool '{tool_call.name}'",
                ),
                penalty,
                {
                    "error": "unknown_tool",
                    "requested_tool": tool_call.name,
                    "skip_tool_call_reward": True,
                },
            )
        except Exception as e:
            if self._balanced_rewards:
                # A failed environment retry must never become a zero-reward policy example.
                raise
            logger.warning(f"Error when executing tool: {e}")
            agent_data.extra_fields["tool_execution_error_penalty_applied"] = True
            agent_data.extra_fields["tool_execution_error_penalty_reason"] = type(e).__name__
            return (
                ToolResponse(
                    text=f"Error when executing tool: {e}",
                ),
                0.0,
                {
                    "error": type(e).__name__,
                    "error_message": str(e),
                    "skip_tool_call_reward": True,
                },
            )

        tool_response_text = tool_execution_response.text
        if tool_response_text and len(tool_response_text) > self.max_tool_response_length:
            if self.tool_response_truncate_side == "left":
                tool_response_text = tool_response_text[: self.max_tool_response_length] + "...(truncated)"
            elif self.tool_response_truncate_side == "right":
                tool_response_text = "(truncated)..." + tool_response_text[-self.max_tool_response_length :]
            else:
                length = self.max_tool_response_length // 2
                tool_response_text = tool_response_text[:length] + "...(truncated)..." + tool_response_text[-length:]

        # Create ToolResponse from tool execution result
        tool_response_kwargs = {"text": tool_response_text}

        # Add multimedia data if present
        for attr_name in ["image", "video"]:
            if hasattr(tool_execution_response, attr_name):
                attr_value = getattr(tool_execution_response, attr_name)
                if attr_value is not None:
                    tool_response_kwargs[attr_name] = attr_value

        return ToolResponse(**tool_response_kwargs), tool_reward, res
