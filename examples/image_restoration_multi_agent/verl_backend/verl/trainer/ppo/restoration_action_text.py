"""Text-only inspection of one generated restoration assistant continuation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TurnActionText:
    status: str
    action: str | None = None
    span: tuple[int, int] | None = None


def thinking_bounds(text: str) -> tuple[int, int] | None:
    """Locate the explicit thought, or the thought opened by the prompt template."""
    if text.count("</think>") != 1 or text.count("<think>") > 1:
        return None
    end = text.index("</think>")
    start = text.index("<think>") + len("<think>") if "<think>" in text else 0
    return (start, end) if start <= end else None


def inspect_restoration_turn(text: str, legal_actions: Sequence[str]) -> TurnActionText:
    """Resolve the emitted XML action and its first whole-name mention in this thought."""
    bounds = thinking_bounds(text)
    if bounds is None:
        return TurnActionText("no_thinking")
    answer = text[bounds[1] + len("</think>") :]
    calls = re.findall(r"<tool_call>\s*<function=restore_image>(.*?)</function>\s*</tool_call>", answer, re.DOTALL)
    if len(calls) != 1 or answer.count("<tool_call>") != 1:
        return TurnActionText("missing_or_ambiguous_tool_action")
    values = re.findall(r"<parameter\s*=\s*action\s*>\s*([^<]*?)\s*</parameter\s*>", calls[0], re.DOTALL)
    if len(values) != 1:
        return TurnActionText("missing_or_ambiguous_tool_action")
    action = next((name for name in legal_actions if name.casefold() == values[0].strip().casefold()), None)
    if action is None:
        return TurnActionText("noncanonical_action")
    return _inspect_called_action(text, bounds, action)


def inspect_parsed_action(text: str, action: str, legal_actions: Sequence[str]) -> TurnActionText:
    """Inspect the actual action accepted by the rollout parser, including its XML fallbacks."""
    bounds = thinking_bounds(text)
    if bounds is None:
        return TurnActionText("no_thinking")
    name = next((name for name in legal_actions if name.casefold() == action.strip().casefold()), None)
    if name is None:
        return TurnActionText("noncanonical_action")
    return _inspect_called_action(text, bounds, name)


def _inspect_called_action(text: str, bounds: tuple[int, int], action: str) -> TurnActionText:
    start, end = bounds
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(action)}(?![A-Za-z0-9_])", re.IGNORECASE)
    match = pattern.search(text, start, end)
    if match is None:
        return TurnActionText("action_not_found_in_thinking", action)
    return TurnActionText("written", action, match.span())
