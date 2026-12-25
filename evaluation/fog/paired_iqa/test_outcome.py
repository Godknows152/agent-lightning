import unittest

from outcome import validate_outcome


class OutcomeTest(unittest.TestCase):
    def test_invalid_actions_and_infrastructure(self):
        key = ("fog-000001", 2)
        invalid = {"status": "error", "error": "invalid_action"}
        summary = {"failed_tool_call_count": 2, "tool_calls": [invalid, invalid]}
        self.assertEqual(validate_outcome({}, {}, key), 0)
        self.assertEqual(validate_outcome(summary, {}, key), 2)
        with self.assertRaises(RuntimeError):
            validate_outcome(summary, {"tool_execution_error_penalty_applied": True}, key)
        with self.assertRaises(RuntimeError):
            validate_outcome({"failed_tool_call_count": 1}, {}, key)
        summary["tool_calls"][1] = {"status": "error", "error": "timeout"}
        with self.assertRaises(RuntimeError):
            validate_outcome(summary, {}, key)
