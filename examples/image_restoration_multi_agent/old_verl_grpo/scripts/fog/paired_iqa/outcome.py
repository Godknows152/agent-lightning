"""Keep policy mistakes in the sample; never silently score an execution failure."""


def validate_outcome(summary: dict, fields: dict, key: tuple[str, int]) -> int:
    failures = [c for c in summary.get("tool_calls", []) if c.get("status") == "error"]
    if (
        fields.get("tool_execution_error_penalty_applied")
        or len(failures) != summary.get("failed_tool_call_count", 0)
        or any(c.get("error") != "invalid_action" for c in failures)
    ):
        raise RuntimeError((key, failures, fields.get("tool_execution_error_penalty_reason")))
    return len(failures)
