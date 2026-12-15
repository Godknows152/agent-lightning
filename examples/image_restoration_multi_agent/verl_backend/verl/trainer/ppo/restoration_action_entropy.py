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

from .restoration_action_text import DISPLAY_NAMES, inspect_restoration_turn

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


def locate_restoration_action_branches(
    tokenizer,
    *,
    context_ids: Sequence[int],
    assistant_turn_ids: Sequence[int],
    legal_actions: Sequence[str] = ALL_TURN_RESTORATION_ACTIONS,
    multi_surface: bool = False,
    xml_fallback: bool = False,
) -> dict[str, object]:
    """Align every whole-name mention of this turn's XML action on the sampled token path.

    The trainer has no logits. Only the Actor can choose a site. Failed alignments
    are local to one occurrence, never grounds for rejecting its siblings.
    """
    actions = sorted(set(legal_actions))
    result: dict[str, object] = {"status": "no_action", "sites": [], "written": False, "candidate_count": len(actions)}
    if len(actions) < 2:
        return {**result, "status": "insufficient_actions"}
    if not getattr(tokenizer, "is_fast", False):
        return {**result, "status": "slow_tokenizer"}

    turn_token_ids = [int(token_id) for token_id in assistant_turn_ids]
    if len(context_ids) == 0 or not turn_token_ids:
        return {**result, "status": "empty_context_or_turn"}

    def decode(ids: Sequence[int]) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = decode(turn_token_ids)
    inspected = inspect_restoration_turn(text, actions, multi_surface=multi_surface, xml_fallback=xml_fallback)
    if inspected.action is not None:
        result["action"] = inspected.action
    if not inspected.spans or inspected.action is None:
        return {**result, "status": inspected.status}
    sites = []
    failures = []
    for span in inspected.spans:
        observed = text[slice(*span)]
        if multi_surface and observed != inspected.action:
            # Exactly one spelling per legal action; preserve the sampled spelling and token path.
            surfaces = {a: DISPLAY_NAMES.get(a, a) for a in actions}
            surfaces[inspected.action] = observed
            site = _align_mention(tokenizer, turn_token_ids, text, span, observed, list(surfaces.values()))
            if site['status'] == 'matched':
                site['paths'] = {a: site['paths'][v] for a, v in surfaces.items()}
                site['alias'] = True
        else:
            site = _align_mention(tokenizer, turn_token_ids, text, span, inspected.action, actions)
        if site["status"] == "matched":
            sites.append(site)
        else:
            failures.append(site["status"])
    return {
        **result,
        "written": inspected.status != 'xml_fallback',
        "status": ('xml_fallback' if inspected.status == 'xml_fallback' else 'matched') if sites else failures[0],
        "sites": sites,
        "failed_mentions": len(failures),
    }


def _align_mention(
    tokenizer, turn_token_ids: list[int], text: str, span: tuple[int, int], called_action: str, actions: list[str]
) -> dict[str, object]:
    def decode(ids: Sequence[int]) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    begin, end = span
    observed_surface = text[begin:end]
    if observed_surface != called_action:
        # A case-insensitive mention does not specify the casing of the alternatives.
        return {"status": "noncanonical_thinking_surface"}

    # Locate the sampled token containing the first action character. Incomplete
    # UTF-8 prefixes can decode with a replacement character. Use lengths only
    # as a search hint and verify the decoded boundaries against the whole turn.
    low, high = 0, len(turn_token_ids)
    while low + 1 < high:
        mid = (low + high) // 2
        if len(decode(turn_token_ids[:mid])) <= begin:
            low = mid
        else:
            high = mid
    pivot = low
    prefix = decode(turn_token_ids[:pivot])
    if not text.startswith(prefix) or len(prefix) > begin:
        return {"status": "token_mismatch"}

    cursor = len(prefix)
    pieces: list[str] = []
    for token_id in turn_token_ids[pivot:]:
        piece = decode([token_id])
        if not piece or "\ufffd" in piece or not text.startswith(piece, cursor):
            return {"status": "token_mismatch"}
        cursor += len(piece)
        pieces.append(piece)
        if cursor >= end:
            break
    if cursor < end or len(prefix) + len(pieces[0]) <= begin:
        return {"status": "token_mismatch"}
    if decode(turn_token_ids[pivot + len(pieces) :]) != text[cursor:]:
        return {"status": "token_mismatch"}

    leading, trailing = text[len(prefix) : begin], text[end:cursor]
    sampled_path = turn_token_ids[pivot : pivot + len(pieces)]
    paths = {called_action: sampled_path}
    for candidate in actions:
        if candidate == called_action:
            continue
        # Keep every complete sampled token compatible with this candidate so
        # splitting a shared action prefix differently cannot create a fork.
        remaining = leading + candidate + trailing
        shared = 0
        for piece in pieces:
            if not remaining.startswith(piece):
                break
            remaining = remaining[len(piece) :]
            shared += 1
        if shared == len(pieces) or not remaining:
            return {"status": "ambiguous_boundary", "candidate": candidate}
        suffix_ids = [int(t) for t in tokenizer(remaining, add_special_tokens=False)["input_ids"]]
        if not suffix_ids or decode(suffix_ids) != remaining:
            return {"status": "token_mismatch", "candidate": candidate}
        paths[candidate] = sampled_path[:shared] + suffix_ids

    if any(
        candidate != called_action
        and path[: min(len(path), len(sampled_path))] == sampled_path[: min(len(path), len(sampled_path))]
        for candidate, path in paths.items()
    ):
        return {"status": "ambiguous_boundary"}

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
                return {"status": "token_mismatch"}
            response_position = pivot + depth
            if response_position < 0 or response_position >= len(turn_token_ids):
                return {"status": "token_mismatch"}
            nodes.append({"position": response_position, "token_ids": next_tokens})

    return {
        "status": "matched" if nodes else "no_branch_nodes",
        "nodes": nodes,
        "span": span,
        "pivot": pivot,
        "paths": paths,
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
