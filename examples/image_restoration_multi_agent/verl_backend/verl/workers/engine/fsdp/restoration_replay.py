"""Single-image Qwen restoration: replay each generated answer against its own visual state."""

from dataclasses import dataclass

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.model import extract_multi_modal_inputs
from verl.utils.restoration_profile import record_replay


@dataclass
class RestorationReplay:
    model_inputs: dict
    target: torch.Tensor
    rows: torch.Tensor
    labels: torch.Tensor
    temperature: torch.Tensor

    def restore(self, values: torch.Tensor, original: TensorDict) -> torch.Tensor:
        """Scatter compact predictions, leaving history and tool observations outside the loss."""
        inputs = original["input_ids"]
        flat = values.new_zeros(inputs.values().numel()).index_copy(0, self.target, values)
        return torch.nested.nested_tensor_from_jagged(flat, inputs.offsets())


def prepare_restoration_replay(data: TensorDict, chunk=None) -> RestorationReplay:
    """Expand independent, right-padded context rows, but not GRPO groups or loss denominators."""
    if any(tu.get_non_tensor_data(data, key, False) for key in ("use_fused_kernels", "distillation_use_topk")):
        raise ValueError("Restoration replay requires the normal LM head without distillation")
    inputs = data["input_ids"]
    device = inputs.device
    records = data["restoration_turn_contexts"]
    if hasattr(records, "tolist"):
        records = records.tolist()
    if len(records) != inputs.size(0):
        raise ValueError("Missing restoration trajectories")
    masks = data["loss_mask"].bool()
    rows = torch.full_like(masks, -1, dtype=torch.long)
    offsets = inputs.offsets().tolist()
    prompt_lengths = data["attention_mask"][:, : data["prompts"].size(1)].sum(-1).tolist()
    ids, positions, multimodal, coords, targets, samples = [], [], [], [], [], []
    selected, first_bucket, dummy = chunk if chunk is not None else (None, True, False)
    for sample, turns in enumerate(records):
        if not turns:
            raise ValueError("Missing restoration visual state")
        base = offsets[sample] + prompt_lengths[sample]
        previous_end = 0
        for index, turn in enumerate(turns):
            start, count = turn["response_offset"], turn["response_length"]
            if start < previous_end or count < 0 or base + start + count > offsets[sample + 1]:
                raise ValueError("Invalid or overlapping restoration response offsets")
            previous_end = start + count
            if not count or (selected is not None and (sample, index) not in selected):
                continue
            tokens = turn["input_ids"]
            pos = turn["position_ids"]
            prefix = tokens.numel() - count
            if prefix < 1 or pos.shape != (4, tokens.numel()):
                raise ValueError("Invalid restoration prefix or multimodal positions")
            first = len(targets)
            coords.extend((len(ids), p) for p in range(prefix - 1, tokens.numel() - 1))
            targets.extend(range(base + start - 1, base + start + count - 1))
            samples.extend([sample] * count)
            rows[sample, start : start + count] = torch.arange(first, first + count, device=device)
            ids.append(tokens)
            positions.append(pos.T)
            mm = turn["multi_modal_inputs"]
            multimodal.append({key: mm[key] for key in ("pixel_values", "image_grid_thw")})
    if not targets or (selected is None and not torch.equal(rows.ge(0), masks)) or (rows.ge(0) & ~masks).any():
        raise ValueError("Restoration replay must cover exactly the generated tokens")
    target = torch.tensor(targets, device=device)
    labels = inputs.values()[target + 1]
    indices = torch.tensor(coords, device=device).T.contiguous()
    pad_id = tu.get_non_tensor_data(data, "pad_token_id", 0) or 0
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad_id).to(device)
    if not torch.equal(padded[indices[0], indices[1] + 1], labels):
        raise ValueError("Restoration replay answer does not match sampled tokens")
    lengths = torch.tensor([t.numel() for t in ids], device=device)
    attention = torch.arange(padded.size(1), device=device)[None, :] < lengths[:, None]
    position_ids = torch.nn.utils.rnn.pad_sequence(positions, batch_first=True).permute(2, 0, 1).to(device)
    temperature = torch.as_tensor(data["temperature"], device=device, dtype=torch.float32).reshape(-1)
    temperature = temperature.expand(len(records))[torch.tensor(samples, device=device)]
    model_inputs = {
        "input_ids": padded,
        "position_ids": position_ids,
        "attention_mask": attention.int(),
        "restoration_prediction_indices": indices,
        **{key: value.to(device) for key, value in extract_multi_modal_inputs(multimodal).items()},
    }
    record_replay(
        original=inputs.values().numel() if first_bucket else 0,
        sync_dummy=dummy,
        expanded=sum(t.numel() for t in ids),
        padded=padded.numel(),
        rows=len(ids),
        generated=labels.numel(),
    )
    return RestorationReplay(model_inputs, target, rows, labels, temperature)
