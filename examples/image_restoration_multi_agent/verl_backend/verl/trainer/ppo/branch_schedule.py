"""Stateless decision-branch entropy schedule, indexed by the global PPO update."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BranchEntropySchedule:
    max_coeff: float
    warmup_start_ratio: float
    warmup_end_ratio: float
    decay_start_ratio: float
    decay_end_ratio: float
    decay_type: str = "cosine"

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_coeff) or self.max_coeff <= 0:
            raise ValueError("max_coeff must be finite and positive")
        if self.decay_type != "cosine":
            raise ValueError("Only cosine branch entropy decay is supported")
        if not 0 <= self.warmup_start_ratio < self.warmup_end_ratio <= self.decay_start_ratio < self.decay_end_ratio <= 1:
            raise ValueError("Expected 0 <= warmup start < warmup end <= decay start < decay end <= 1")

    def at(self, step: int, total: int) -> tuple[float, int]:
        """Return coefficient and phase (0: delay, 1: ramp, 2: hold, 3: decay, 4: off)."""
        if total <= 0 or not 0 <= step <= total:
            raise ValueError(f"Invalid training progress: {step}/{total}")
        p = step / total
        if p <= self.warmup_start_ratio:
            return 0.0, 0
        if p < self.warmup_end_ratio:
            fraction = (p - self.warmup_start_ratio) / (self.warmup_end_ratio - self.warmup_start_ratio)
            return self.max_coeff * fraction, 1
        if p <= self.decay_start_ratio:
            return self.max_coeff, 2
        if p < self.decay_end_ratio:
            fraction = (p - self.decay_start_ratio) / (self.decay_end_ratio - self.decay_start_ratio)
            return self.max_coeff * (1 + math.cos(math.pi * fraction)) / 2, 3
        return 0.0, 4
