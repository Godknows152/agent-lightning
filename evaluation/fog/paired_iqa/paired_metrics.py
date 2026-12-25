"""Shared raw IQA protocol for the frozen R15/R19 comparison."""

METRIC_GROUPS = {
    "in_reward": ("maniqa", "niqe", "clipiqa", "topiq_nr"),
    "held_out": ("musiq", "brisque", "hyperiqa", "tres"),
}
METRICS = tuple(name for group in METRIC_GROUPS.values() for name in group)
LOWER_IS_BETTER = frozenset({"niqe", "brisque"})
