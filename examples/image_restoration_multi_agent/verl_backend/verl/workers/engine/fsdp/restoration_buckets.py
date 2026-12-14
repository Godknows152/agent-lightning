"""Budget restoration *turns*, keeping the original PPO minibatch and trajectory denominators."""

from dataclasses import dataclass
from functools import partial

import torch

from verl.utils import tensordict_utils as tu
from verl.utils.restoration_profile import replay_timer


@dataclass(frozen=True)
class Turn:
    sample: int
    index: int
    length: int
    targets: int


def plan_turns(data, token_limit, target_limit):
    """Pack similar lengths; limit dense rows as well as expensive vocabulary projections."""
    if min(token_limit, target_limit) <= 0:
        raise ValueError("Both restoration replay limits must be positive")
    records = data["restoration_turn_contexts"]
    if hasattr(records, "tolist"):
        records = records.tolist()
    turns = []
    for i, trajectory in enumerate(records):
        for j, turn in enumerate(trajectory):
            count = turn["response_length"]
            if count < 0:
                raise ValueError("Negative restoration answer length")
            if count:
                turns.append(Turn(i, j, turn["input_ids"].numel(), count))
    if not turns:
        raise ValueError("No restoration turns to replay")
    turns.sort(key=lambda x: (-x.length, -x.targets))
    # Among contiguous length buckets, minimize forward calls first, then padded work.
    # At most O(turns * max_rows_under_budget); no quadratic token-level allocation.
    best = [(0, 0, -1)]
    for end in range(1, len(turns) + 1):
        choice, targets = None, 0
        for start in reversed(range(end)):
            targets += turns[start].targets
            padded = turns[start].length * (end - start)
            if targets > target_limit or padded > token_limit:
                break
            calls, cost, _ = best[start]
            candidate = (calls + 1, cost + padded, start)
            if choice is None or candidate < choice:
                choice = candidate
        if choice is None:
            raise ValueError(
                f"Single restoration turn exceeds budget: {turns[end - 1]}; limits={token_limit}/{target_limit}"
            )
        best.append(choice)
    groups, end = [], len(turns)
    while end:
        start = best[end][2]
        groups.append(turns[start:end])
        end = start
    return groups[::-1]


def balance_steps(groups, n):
    """All FSDP ranks must participate equally. Split first, then use zero-gradient work only if unavoidable."""
    groups = list(groups)
    while len(groups) < n:
        i = max(range(len(groups)), key=lambda i: len(groups[i]))
        if len(groups[i]) < 2:
            break
        group = groups.pop(i)
        m = len(group) // 2
        groups.extend([group[:m], group[m:]])
    groups.sort(key=lambda g: -g[0].length * len(g))
    return [(g, False) for g in groups] + [([groups[-1][-1]], True)] * (n - len(groups))


def _check_loss(fn):
    # Streaming backward is exact only for a sum of token/turn-local losses. Sequence
    # IS/rejection or any sequence-dependent ratio must not silently use this path.
    from verl.workers.utils.losses import ppo_loss

    if not isinstance(fn, partial) or fn.func is not ppo_loss:
        raise ValueError("Bucketed restoration training requires the standard PPO loss")
    config = fn.keywords["config"]
    policy = config.policy_loss
    mode = policy.get("loss_mode", "vanilla")
    if mode not in ("vanilla", "bypass_mode") or config.loss_agg_mode != "seq-mean-token-mean":
        raise ValueError("Restoration turn streaming requires trajectory-mean PPO-clip")
    if mode == "bypass_mode":
        corr = policy["rollout_correction"]
        if corr.get("loss_type") != "ppo_clip" or corr.get("rollout_is") or corr.get("rollout_rs"):
            raise ValueError("Turn streaming does not support sequence corrections")


def _accumulate(total, part):
    for key, v in part.items():
        # Each generated token and each matched turn occurs in exactly one bucket.
        v = (v.values() if v.is_nested else v).detach()
        if key not in total:
            total[key] = v.clone()
        elif v.dtype == torch.bool:
            total[key].logical_or_(v)
        else:
            total[key].add_(v)


def run_buckets(engine, data, loss_function, forward_only, token_limit, target_limit, device):
    """One DP-local batch; free activations after every bucket, report only whole-batch metrics."""
    if (
        "decision_action_token_ids" in data
        or engine.use_ulysses_sp
        or tu.get_non_tensor_data(data, "use_dynamic_bsz", False)
    ):
        raise ValueError("Use only one replay scheduler, branch mode and sequence parallel size 1")
    if not forward_only:
        _check_loss(loss_function)
    dp = engine.get_data_parallel_group()
    with replay_timer("replay_prepare"):
        groups = plan_turns(data, token_limit, target_limit)
        count = torch.tensor(len(groups), device=device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX, group=dp)
        plan = balance_steps(groups, count.item())
        data = data.to(device)
        visited = torch.zeros_like(data["loss_mask"], dtype=torch.bool)
    total = {}
    for index, (turns, dummy) in enumerate(plan):
        keys = {(t.sample, t.index) for t in turns}
        chunk = data.copy()
        with torch.set_grad_enabled(not forward_only):
            _, result = engine.forward_step(
                chunk, loss_function=None, forward_only=forward_only, restoration_chunk=(keys, index == 0, dummy)
            )
            part = result["model_output"]
            if not dummy:
                active = chunk["restoration_logit_rows"].ge(0)
                if (visited & active).any():
                    raise ValueError("Duplicate generated token in replay plan")
                chunk["restoration_active_rows"] = active
                visited |= active
                _accumulate(total, part)
            if not forward_only:
                if dummy:
                    loss = part["log_probs"].values().sum() * 0.0
                else:
                    # Use all original masks/denominators. Only this chunk's outputs have
                    # derivatives; partial scalar values and metrics are never reported.
                    with replay_timer("loss"):
                        loss, _metrics = loss_function(model_output=part, data=chunk, dp_group=dp)
                    del _metrics
                with replay_timer("model_backward"):
                    loss.backward()
                del loss
            del part, result, chunk
    if not torch.equal(visited, data["loss_mask"].bool()):
        raise ValueError("Restoration bucket coverage mismatch")
    for key in ("log_probs", "entropy"):
        if key in total:
            total[key] = torch.nested.nested_tensor_from_jagged(total[key], data["input_ids"].offsets())
    if "decision_branch_found" in data:
        if not torch.equal(total["decision_branch_selected"].any(-1), data["decision_branch_found"].flatten(2).any(-1)):
            raise ValueError("Restoration branch coverage mismatch")
    value, metrics = 1.0, {}
    if loss_function is not None:
        with torch.no_grad(), replay_timer("loss"):
            loss, metrics = loss_function(model_output=total, data=data, dp_group=dp)
            value = loss.item()
    return {"model_output": total, "loss": value, "metrics": metrics}
