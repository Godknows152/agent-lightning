"""Text-only inspection of one generated restoration assistant continuation."""

from __future__ import annotations

import re
from functools import lru_cache
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TurnActionText:
    status: str
    action: str | None = None
    spans: tuple[tuple[int, int], ...] = ()


def thinking_bounds(text: str) -> tuple[int, int] | None:
    """Locate the explicit thought, or the thought opened by the prompt template."""
    if text.count("</think>") != 1 or text.count("<think>") > 1:
        return None
    end = text.index("</think>")
    start = text.index("<think>") + len("<think>") if "<think>" in text else 0
    return (start, end) if start <= end else None


DISPLAY_NAMES = {
    'real_esrgan': 'Real-ESRGAN', 'scunet': 'SCUNet', 'retinexformer_fivek': 'RetinexFormer FiveK',
    'hvicidnet': 'HVI-CIDNet', 'lightdiff': 'LightDiff', 'turbo_rain': 'Turbo Rain', 's2former': 'S2Former',
    'idt': 'IDT', 'ridcp': 'RIDCP', 'kanet': 'KANet', 'turbo_snow': 'Turbo Snow', 'snowmaster': 'SnowMaster',
    'nafnet_denoise': 'NAFNet Denoise', 'focalnet_dehaze': 'FocalNet Dehaze', 'focalnet_desnow': 'FocalNet Desnow',
    'mb_taylorformer_dehaze': 'MB-TaylorFormer Dehaze', 'stop': 'stop',
}


@lru_cache(maxsize=128)
def _mention_pattern(action: str, multi_surface: bool) -> re.Pattern:
    names = [re.escape(action)]
    if multi_surface:
        for name in (action, DISPLAY_NAMES.get(action, action)):
            names.append(r'[ _‐‑–-]?'.join(map(re.escape, re.split('[-_ ]', name))))
        if action == 'lightdiff':
            names.append('LightenDiffusion')
    return re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(names) + r')(?![A-Za-z0-9_])', re.I)


def inspect_restoration_turn(text: str, legal_actions: Sequence[str], *, multi_surface=False, xml_fallback=False) -> TurnActionText:
    """Resolve the emitted XML action and all its whole-name mentions in this thought."""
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
    result = _inspect_called_action(text, bounds, action, multi_surface)
    if xml_fallback and not result.spans and values[0].strip() == action:
        # Locate the value inside the sole, complete call, never a quoted example in Thinking.
        match = re.fullmatch(
            r'\s*<tool_call>\s*<function=restore_image>\s*<parameter\s*=\s*action\s*>\s*('
            + re.escape(action) + r')\s*</parameter\s*>\s*</function>\s*</tool_call>\s*(?:<\|im_end\|>)?\s*', answer
        )
        if match:
            start = bounds[1] + len('</think>') + match.start(1)
            return TurnActionText('xml_fallback', action, ((start, start + len(action)),))
    return result


def _inspect_called_action(text: str, bounds: tuple[int, int], action: str, multi_surface=False) -> TurnActionText:
    start, end = bounds
    pattern = _mention_pattern(action, multi_surface)
    spans = tuple(match.span() for match in pattern.finditer(text, start, end))
    if not spans:
        return TurnActionText("action_not_found_in_thinking", action)
    return TurnActionText("written", action, spans)
