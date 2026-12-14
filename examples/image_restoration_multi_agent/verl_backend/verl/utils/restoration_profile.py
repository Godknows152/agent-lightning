"""Measure restoration replay at the FSDP worker boundary, not from rollout token estimates.

One scope covers an entire inference or actor RPC, including all mini-batches and epochs.
Counts are actual work (summed over DP); times are maxima of rank-local accumulated intervals,
not sums over GPUs or additive subdivisions of trainer wall time. CUDA events measure the
current stream including idle gaps, not exclusive kernel time. Collect once after mode exit.
"""

from collections import Counter
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

import torch

from verl.utils import tensordict_utils as tu

_ACTIVE: ContextVar = ContextVar("restoration_profile", default=None)


class ReplayProfile:
    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.counts = Counter()
        self.seconds = Counter()
        self.events = []

    @contextmanager
    def interval(self, name: str):
        if self.cuda:
            stream = torch.cuda.current_stream()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            yield
            end.record(stream)
            self.events.append((name, start, end))
        else:
            start = perf_counter()
            yield
            self.seconds[name] += perf_counter() - start

    def collect(self, group) -> dict:
        if self.events:
            torch.cuda.synchronize()
            for name, start, end in self.events:
                self.seconds[name] += start.elapsed_time(end) / 1000.0
            self.events.clear()
        local = (dict(self.counts), dict(self.seconds))
        ranks = [local]
        if group is not None and torch.distributed.get_world_size(group) > 1:
            ranks = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(ranks, local, group=group)
        return aggregate_replay(ranks)


def aggregate_replay(ranks: list) -> dict:
    counts, times = Counter(), {}
    for work, seconds in ranks:
        counts.update(work)
        for name, value in seconds.items():
            times[name] = max(times.get(name, 0.0), value)
    if not counts:
        return {}
    original, expanded, padded = (counts[k] for k in ("original_tokens", "expanded_tokens", "padded_tokens"))
    if original <= 0 or not 0 < expanded <= padded:
        raise ValueError(f"Invalid replay counts: {counts}")
    counts["padding_tokens"] = padded - expanded
    counts["expansion_ratio"] = expanded / original
    counts["padding_ratio"] = (padded - expanded) / padded
    return {"replay": dict(counts), "timing_s": times}


def record_replay(original: int, expanded: int, padded: int, rows: int, generated: int, sync_dummy: bool = False) -> None:
    scope = _ACTIVE.get()
    if scope is not None:
        scope.counts.update(
            original_tokens=original,
            expanded_tokens=expanded,
            padded_tokens=padded,
            rows=rows,
            generated_tokens=0 if sync_dummy else generated,
            sync_dummy_tokens=expanded if sync_dummy else 0,
            sync_dummy_batches=int(sync_dummy),
            micro_batches=1,
        )


def replay_timer(name: str):
    scope = _ACTIVE.get()
    return scope.interval(name) if scope is not None else nullcontext()


def profile_restoration(func):
    """Attach already reduced measurements separately from the normal loss/MFU reducers."""

    @wraps(func)
    def wrapper(self, data, *args, **kwargs):
        if "restoration_turn_contexts" not in data or _ACTIVE.get() is not None:
            return func(self, data, *args, **kwargs)
        scope = ReplayProfile(cuda=self.device_name == "cuda")
        token = _ACTIVE.set(scope)
        try:
            output = func(self, data, *args, **kwargs)
        finally:
            _ACTIVE.reset(token)
        profile = scope.collect(self.engine.get_data_parallel_group())
        if output is not None and profile:
            tu.assign_non_tensor_data(output, "restoration_profile", profile)
        return output

    return wrapper


def replay_metrics(output, stage: str) -> dict:
    """Read before converting to DataProto, which otherwise drops worker-only metadata."""
    profile = tu.get(output, "restoration_profile", {})
    return {f"{group}/{stage}/{name}": value for group, vals in profile.items() for name, value in vals.items()}
