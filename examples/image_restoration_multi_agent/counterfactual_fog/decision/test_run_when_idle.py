"""Exercise scheduler guards without real GPUs or model processes."""

import fcntl
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_when_idle as scheduler

UUID = "GPU-6a09ab85-5230-bd30-1a39-9851207f54fa"
IDLE = scheduler.Gpu(1, UUID, 3, 0, False)
BUSY = IDLE._replace(has_compute=True)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.launcher = self.root / "launcher.sh"
        self.state = self.root / "scheduler" / "state.json"
        silence = patch.object(scheduler, "log")
        silence.start()
        self.addCleanup(silence.stop)

    def tick(self, **kwargs):
        return scheduler.tick(self.root, self.launcher, **kwargs)

    def test_candidate_must_stay_idle(self):
        with patch.object(scheduler, "snapshot", side_effect=[[IDLE], [BUSY]]), patch.object(scheduler.time, "sleep"):
            self.assertEqual(self.tick(), 0)
        self.assertFalse(self.state.exists())

    def test_snapshot_checks_compute_by_uuid(self):
        cards = [["1", UUID, "NVIDIA A800 80GB PCIe", "3", "0"]]
        with patch.object(scheduler, "query", side_effect=[cards, [[UUID, "12345"]]]):
            self.assertEqual(scheduler.snapshot(), [BUSY])
        with patch.object(scheduler, "query", side_effect=[cards, []]):
            self.assertEqual(scheduler.snapshot(), [IDLE])

    def test_unknown_telemetry_fails_closed(self):
        cards = [["1", UUID, "NVIDIA A800 80GB PCIe", "[N/A]", "0"]]
        with patch.object(scheduler, "query", side_effect=[cards, []]):
            self.assertEqual(self.tick(), 1)
        self.assertFalse(self.state.exists())

    def test_check_only_and_lock_never_launch(self):
        with patch.object(scheduler, "find_idle", return_value=IDLE), patch.object(scheduler.subprocess, "Popen") as p:
            self.assertEqual(self.tick(check_only=True), 0)
            with (self.state.parent / "lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(self.tick(), 0)
            p.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_success_requires_summary_and_runs_once(self):
        self.launcher.write_text(
            'set -eu\n[[ "$1" == 1 && "$2" == --start-offline ]]\n'
            f'[[ "$DECISION_EXPECT_GPU_UUID" == {UUID} ]]\n'
            'out="$(dirname "$0")/run_test_$$"\nmkdir "$out"\nprintf "{}\\n" > "$out/summary.json"\n'
        )
        with patch.object(scheduler, "find_idle", return_value=IDLE) as find:
            self.assertEqual(self.tick(), 0)
            self.assertEqual(self.tick(), 0)
            find.assert_called_once()
        self.assertEqual(json.loads(self.state.read_text())["phase"], "completed")
        self.assertEqual(len(list(self.root.glob("run_*"))), 1)

    def test_only_busy_before_start_can_retry(self):
        with patch.object(scheduler, "find_idle", return_value=IDLE) as find:
            self.launcher.write_text("exit 75\n")
            self.assertEqual(self.tick(), 0)
            self.assertFalse(self.state.exists())
            self.launcher.write_text('mkdir "$(dirname "$0")/run_test_$$"\nexit 75\n')
            self.assertEqual(self.tick(), 1)
            self.assertEqual(self.tick(), 0)
            self.assertEqual(find.call_count, 2)
        self.assertEqual(json.loads(self.state.read_text())["phase"], "failed")


if __name__ == "__main__":
    unittest.main()
