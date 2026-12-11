from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo import ray_trainer
from verl.trainer.ppo.restoration_action_text import inspect_restoration_turn


def call(action):
    return f"<tool_call><function=restore_image><parameter=action>{action}</parameter></function></tool_call>"


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("choose `SCUNET`</think>" + call("scunet"), "written"),
        ("scunet <think>other</think>" + call("scunet"), "action_not_found_in_thinking"),
        ("not_scunet or scunet2</think>" + call("scunet"), "action_not_found_in_thinking"),
        (call("stop") + " choose scunet</think>" + call("scunet"), "written"),
        ("scunet</think>" + call("scunet") + call("stop"), "missing_or_ambiguous_tool_action"),
        ("scunet</think>" + call("unknown"), "noncanonical_action"),
        ("scunet</think>" + call("scunet").replace("restore_image", "other"), "missing_or_ambiguous_tool_action"),
        ("scunet" + call("scunet"), "no_thinking"),
    ],
)
def test_text_inspection(text, status):
    decision = inspect_restoration_turn(text, ("scunet", "stop"))
    assert decision.status == status
    if status == "written":
        assert text[slice(*decision.span)].casefold() == decision.action


def test_turn_rates_count_missing_text_and_alignment_failures_separately(monkeypatch):
    turns = {1: "scunet", 2: "use SCUNET", 3: "other"}
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: turns[ids[0]] + "</think>" + call("scunet"))

    def align(tokenizer, *, context_ids, assistant_turn_ids, legal_actions):
        assert assistant_turn_ids in ([1], [2])
        if assistant_turn_ids == [2]:
            return {"status": "token_mismatch"}
        return {"status": "matched", "nodes": [{"position": 0, "token_ids": [1, 2]}]}

    monkeypatch.setattr(ray_trainer, "locate_restoration_action_branches", align)
    batch = SimpleNamespace(
        batch={
            "prompts": torch.tensor([[9]]),
            "attention_mask": torch.ones(1, 6),
            "responses": torch.tensor([[1, 8, 2, 8, 3]]),
            "response_mask": torch.tensor([[1, 0, 1, 0, 1]]),
        }
    )
    data, metrics = ray_trainer.RayPPOTrainer._compute_decision_branch_entropy_metadata(
        SimpleNamespace(tokenizer=tokenizer), batch
    )
    prefix = "actor/decision_branch_entropy_"
    assert data["decision_branch_found"].sum() == 1
    assert [metrics[prefix + key] for key in ("total_turns", "written_turns", "matched_turns")] == [3, 2, 1]
    assert metrics[prefix + "written_turn_rate"] == pytest.approx(2 / 3)
    assert metrics[prefix + "matched_given_written_rate"] == 0.5
    assert metrics[prefix + "matched_turn_rate"] == pytest.approx(1 / 3)
