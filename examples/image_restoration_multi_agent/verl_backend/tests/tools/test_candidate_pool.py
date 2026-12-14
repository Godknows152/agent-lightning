"""Standalone CPU tests with the same JSONL wire format, without importing torch."""

import os
import runpy
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CandidatePool = runpy.run_path(str(Path(__file__).resolve().parents[2] / "verl/tools/candidate_pool.py"))["CandidatePool"]

FAKE = '''
import json, os, sys, time
from pathlib import Path
assert sys.argv[-1] == '--serve-jsonl'
args = dict(zip(sys.argv[1:-1:2], sys.argv[2:-1:2]))
assert '--input' not in args and '--output' not in args
model = args['--model']
Path(args['--repo'], 'pid').write_text(str(os.getpid()))
if model == 'hang':
    time.sleep(10)
print('noise', file=sys.stderr)
print('READY_JSON=' + json.dumps(dict(status='ready', models=[model])), flush=True)
for line in sys.stdin:
    Path(args['--repo'], 'request').touch()
    q = json.loads(line)
    name = Path(q['input']).name
    if name == 'stall':
        print('RESULT_JSON=', end='', flush=True)
        time.sleep(10)
    if name == 'exit':
        sys.exit(1)
    reply = dict(request_id=q['request_id'], status='success', model=model, output_path=q['output'], pid=os.getpid())
    if name == 'fail':
        reply.update(status='failed', error='mock error')
    if name == 'stale':
        reply.update(request_id='bad')
    print('RESULT_JSON=' + json.dumps(reply), flush=True)
'''


class CandidatePoolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "worker.py"
        self.script.write_text(FAKE)
        self.pool = CandidatePool()
        self.addCleanup(self.pool.close)

    def command(self, name, device="cpu0", model="a"):
        args = {
            "--adapter": "candidate",
            "--model": model,
            "--external-tools-root": str(self.root),
            "--repo": str(self.root),
            "--checkpoint": "mock",
            "--input": str(self.root / name),
            "--output": str(self.root / (name + ".png")),
            "--device": device,
        }
        return [sys.executable, str(self.script), *(part for pair in args.items() for part in pair)]

    def call(self, name, device="cpu0", model="a", timeout=3):
        cmd = self.command(name, device, model)
        return self.pool.run(cmd, timeout)["pid"]

    def test_warm_and_lookup(self):
        self.assertFalse(self.pool.is_loaded("cpu0", "a"))
        cmd = self.command("unused")
        self.pool.warm(cmd[:-6] + cmd[-2:], 3)
        pid = int((self.root / "pid").read_text())
        self.pool.warm(cmd, 3)
        self.assertTrue(self.pool.is_loaded("cpu0", "a"))
        self.assertFalse(self.pool.is_loaded("cpu1", "a"))
        self.assertFalse(self.pool.is_loaded("cpu0", "b"))
        self.assertFalse((self.root / "request").exists())
        self.assertEqual(pid, self.call("ok"))
        self.pool.close()
        self.assertFalse(self.pool.is_loaded("cpu0", "a"))

    def test_warm_timeout(self):
        with self.assertRaises(TimeoutError):
            self.pool.warm(self.command("unused", model="hang"), 0.5)
        self.assertFalse(self.pool.is_loaded("cpu0", "hang"))
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.root / "pid").read_text()), 0)

    def test_reuse_and_close(self):
        with ThreadPoolExecutor(4) as executor:
            pids = set(executor.map(self.call, map(str, range(12))))
        self.assertEqual(len(pids), 1)
        pids.update((self.call("x", device="cpu1"), self.call("y", model="b")))
        self.assertEqual(len(pids), 3)
        self.pool.close()
        self.pool.close()
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        self.assertNotIn(self.call("ok"), pids)

    def test_errors_reaped_and_recover(self):
        for name in ("fail", "stale", "exit", "stall"):
            pid = self.call("ok")
            with self.assertRaises(TimeoutError if name == "stall" else RuntimeError):
                self.call(name, timeout=0.4)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
