# Copyright 2026 Microsoft Corporation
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

"""Legal restoration-action distributions at the thinking decision point."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import torch

# Legal action choices as they appear in the canonical tool schema.
RESTORATION_ACTIONS: tuple[str, ...] = (
    "real_esrgan",
    "scunet",
    "retinexformer_fivek",
    "hvicidnet",
    "lightdiff",
    "turbo_rain",
    "s2former",
    "idt",
    "ridcp",
    "kanet",
    "turbo_snow",
    "snowmaster",
    "nafnet_denoise",
    "focalnet_dehaze",
    "focalnet_desnow",
    "mb_taylorformer_dehaze",
)

# The image-restoration schema supplied to the agent loop includes stop at every
# turn. The stop action is part of every turn schema.
FIRST_TURN_RESTORATION_ACTIONS: tuple[str, ...] = RESTORATION_ACTIONS
ALL_TURN_RESTORATION_ACTIONS: tuple[str, ...] = (*RESTORATION_ACTIONS, "stop")

# Rollouts and tool calls use the exact canonical action names.
CANONICAL_ACTION_SURFACES: Mapping[str, str] = {action: action for action in RESTORATION_ACTIONS}
CANONICAL_THINKING_ACTION_SURFACES: Mapping[str, str] = CANONICAL_ACTION_SURFACES
ALL_TURN_ACTION_SURFACES: Mapping[str, str] = {**CANONICAL_ACTION_SURFACES, "stop": "stop"}

if set(CANONICAL_ACTION_SURFACES) != set(RESTORATION_ACTIONS):
    raise RuntimeError("canonical action surfaces must cover every restoration action exactly once")


def action_match_variants(action: str) -> tuple[str, ...]:
    """Return the single canonical model-facing spelling for an action."""

    if action == "stop":
        return ("stop",)
    return (CANONICAL_ACTION_SURFACES[action],)


def find_first_restoration_action(text: str) -> tuple[int, str] | None:
    """Find the earliest legal action surface, case-insensitively."""

    lower_text = text.lower()
    best: tuple[int, str] | None = None
    for action in FIRST_TURN_RESTORATION_ACTIONS:
        for variant in action_match_variants(action):
            position = lower_text.find(variant.lower())
            if position != -1 and (best is None or position < best[0]):
                best = (position, action)
    return best


def find_called_restoration_action(
    text: str,
    *,
    legal_actions: Sequence[str] = ALL_TURN_RESTORATION_ACTIONS,
    action_surfaces: Mapping[str, str] = ALL_TURN_ACTION_SURFACES,
) -> str | None:
    """Return the exact model-facing action copied into the XML tool call."""

    surface_to_action = {
        surface.casefold(): action
        for action in legal_actions
        for surface in {*action_match_variants(action), action_surfaces.get(action, action)}
    }
    if "stop" in legal_actions:
        surface_to_action["stop"] = "stop"
    matches = re.findall(
        r"<parameter\s*=\s*action\s*>\s*([^<]+?)\s*</parameter\s*>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for value in matches:
        action = surface_to_action.get(value.strip().casefold())
        if action is not None:
            return action
    return None


def find_restoration_decision_in_assistant_turn(
    text: str,
    *,
    legal_actions: Sequence[str],
    action_surfaces: Mapping[str, str] = ALL_TURN_ACTION_SURFACES,
) -> tuple[int, str] | None:
    """Locate the called action's first occurrence in one assistant thinking block."""

    think_end = text.find("</think>")
    if think_end == -1:
        return None

    action = find_called_restoration_action(
        text,
        legal_actions=legal_actions,
        action_surfaces=action_surfaces,
    )
    if action is None:
        return None

    matches = [
        match
        for surface in action_match_variants(action)
        for match in re.finditer(
            rf"(?<![A-Za-z0-9_]){re.escape(surface)}(?![A-Za-z0-9_])",
            text[:think_end],
            flags=re.IGNORECASE,
        )
    ]
    if not matches:
        return None
    match = min(matches, key=lambda item: item.start())
    return match.start(), action


def locate_restoration_action_branches(
    tokenizer,
    *,
    context_ids: Sequence[int],
    assistant_turn_ids: Sequence[int],
    legal_actions: Sequence[str] = ALL_TURN_RESTORATION_ACTIONS,
) -> dict[str, object]:
    """Locate trie branches at the first in-think occurrence of the final action.

    The final action is parsed from this assistant turn's XML tool call. Its first
    whole-word occurrence before the turn's ``</think>`` is the action-selection
    point used to replace the action with each legal candidate. Returned positions
    index target tokens relative to the assistant span; rollout IDs are unchanged.
    """

    actions = sorted(set(legal_actions))
    result: dict[str, object] = {"status": "no_action", "nodes": [], "candidate_count": len(actions)}
    if len(actions) < 2:
        return {**result, "status": "insufficient_actions"}
    if not getattr(tokenizer, "is_fast", False):
        return {**result, "status": "slow_tokenizer"}

    context_token_ids = [int(token_id) for token_id in context_ids]
    turn_token_ids = [int(token_id) for token_id in assistant_turn_ids]
    actual_ids = context_token_ids + turn_token_ids
    if not context_token_ids or not turn_token_ids:
        return {**result, "status": "empty_context_or_turn"}

    def decode(token_ids: Sequence[int]) -> str:
        return tokenizer.decode(
            list(token_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    text = decode(actual_ids)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    actual_encoded_ids = [int(token_id) for token_id in encoded["input_ids"]]
    offsets = encoded["offset_mapping"]
    if len(actual_encoded_ids) != len(actual_ids):
        return {**result, "status": "token_mismatch"}
    response_start = offsets[len(context_token_ids)][0] if len(context_token_ids) < len(offsets) else len(text)
    think_end = text.find("</think>", response_start)
    if think_end < 0:
        return {**result, "status": "no_thinking"}

    turn_text = text[response_start:]
    called_values = re.findall(
        r"<parameter\s*=\s*action\s*>\s*([^<]+?)\s*</parameter\s*>",
        turn_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if len(called_values) != 1:
        return {**result, "status": "missing_or_ambiguous_tool_action", "tool_action_count": len(called_values)}
    surface_to_action = {action.casefold(): action for action in actions}
    called_action = surface_to_action.get(called_values[0].strip().casefold())
    if called_action is None:
        return {**result, "status": "noncanonical_action"}
    result["action"] = called_action

    thinking_text = text[response_start:think_end]
    action_pattern = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(called_action)}(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )
    match = action_pattern.search(thinking_text)
    if match is None:
        return {**result, "status": "action_not_found_in_thinking"}
    observed_surface = match.group(0)
    begin = response_start + match.start()
    end = response_start + match.end()
    pivot = next((index for index, (left, right) in enumerate(offsets) if left <= begin < right), None)
    if pivot is None or pivot < len(context_token_ids):
        return {**result, "status": "token_mismatch"}
    if actual_encoded_ids[:pivot] != actual_ids[:pivot]:
        return {**result, "status": "unstable_prefix"}

    paths: dict[str, list[int]] = {}
    for candidate in actions:
        candidate_end = begin + len(candidate)
        candidate_text = text[:begin] + candidate + text[end:]
        candidate_encoding = tokenizer(
            candidate_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        candidate_ids = [int(token_id) for token_id in candidate_encoding["input_ids"]]
        candidate_offsets = candidate_encoding["offset_mapping"]
        if candidate_ids[:pivot] != actual_ids[:pivot]:
            return {**result, "status": "unstable_prefix", "candidate": candidate}
        boundary = next((index for index, (_, right) in enumerate(candidate_offsets) if right > candidate_end), None)
        if boundary is None:
            return {**result, "status": "token_mismatch", "candidate": candidate}
        paths[candidate] = candidate_ids[pivot : boundary + 1]

    sampled_path = paths[called_action]
    if not sampled_path or actual_ids[pivot : pivot + len(sampled_path)] != sampled_path:
        return {**result, "status": "token_mismatch"}
    if any(
        candidate != called_action
        and path[: min(len(path), len(sampled_path))] == sampled_path[: min(len(path), len(sampled_path))]
        for candidate, path in paths.items()
    ):
        return {**result, "status": "ambiguous_boundary"}

    nodes: list[dict[str, object]] = []
    for depth, sampled_token in enumerate(sampled_path):
        next_tokens = sorted(
            {
                path[depth]
                for path in paths.values()
                if len(path) > depth and path[:depth] == sampled_path[:depth]
            }
        )
        if len(next_tokens) > 1:
            if sampled_token not in next_tokens:
                return {**result, "status": "token_mismatch"}
            response_position = pivot + depth - len(context_token_ids)
            if response_position < 0 or response_position >= len(turn_token_ids):
                return {**result, "status": "token_mismatch"}
            nodes.append({"position": response_position, "token_ids": next_tokens})

    return {
        **result,
        "status": "matched" if nodes else "no_branch_nodes",
        "nodes": nodes,
        "observed_surface": observed_surface,
    }


def tokenize_action_surfaces(
    tokenizer,
    *,
    leading_text: str,
    actions: Sequence[str] = FIRST_TURN_RESTORATION_ACTIONS,
    action_surfaces: Mapping[str, str] = CANONICAL_THINKING_ACTION_SURFACES,
) -> list[list[int]]:
    """Tokenize every complete legal action from one exact token boundary."""

    if not actions:
        raise ValueError("actions must not be empty")
    if set(actions) != set(action_surfaces):
        raise ValueError("action_surfaces must cover the requested actions exactly once")

    tokenized_actions = []
    for action in actions:
        token_ids = tokenizer.encode(leading_text + action_surfaces[action], add_special_tokens=False)
        if not token_ids:
            raise RuntimeError(f"tokenizer produced no tokens for action {action!r}")
        tokenized_actions.append([int(token_id) for token_id in token_ids])
    return tokenized_actions


def action_sequence_entropies(sequence_log_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw and normalized categorical entropy over complete action strings.

    ``sequence_log_probs[..., a]`` must be the sum of teacher-forced token log
    probabilities for action ``a``. All operations remain in the autograd graph.
    """

    if sequence_log_probs.ndim < 1 or sequence_log_probs.shape[-1] < 2:
        raise ValueError("sequence_log_probs must contain at least two actions")

    scores = sequence_log_probs.float()
    normalized_log_probs = torch.nn.functional.log_softmax(scores, dim=-1)
    probabilities = normalized_log_probs.exp()
    entropy = -(probabilities * normalized_log_probs).sum(dim=-1)
    normalized_entropy = entropy / math.log(sequence_log_probs.shape[-1])
    return entropy, normalized_entropy
