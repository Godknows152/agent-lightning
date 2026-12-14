"""Synchronous, rollout-scoped clients for the candidate JSONL entrypoint."""

import json
import os
import selectors
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4


class _Worker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.process: subprocess.Popen | None = None
        self.ready = False

    def stop(self) -> None:
        self.ready = False
        process = self.process
        if process is not None:
            # The child owns only model state. Do not wait for a wedged CUDA call.
            with process:
                process.kill()
            self.process = None

    def receive(self, prefix: bytes, deadline: float) -> dict:
        process = self.process
        assert process is not None and process.stdout is not None
        # Poll raw bytes, not readline(): a partial line must not defeat the deadline.
        pending = b""
        tail = b""
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError(f"candidate timed out waiting for {prefix.decode()}")
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    detail = (tail + pending)[-2000:].decode(errors="replace")
                    raise RuntimeError(f"candidate exited before {prefix.decode()}: {detail}")
                *lines, pending = (pending + chunk).split(b"\n")
                for line in lines:
                    if line.startswith(prefix):
                        return json.loads(line[len(prefix) :])
                    tail = (tail + line + b"\n")[-2000:]
                if len(pending) > 1024 * 1024:
                    raise RuntimeError("oversized candidate response")

    def warm(self, command: tuple[str, ...], model: str, deadline: float) -> None:
        if self.process is not None and self.process.poll() is not None:
            self.stop()
        if self.process is None:
            self.process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0
            )
            ready = self.receive(b"READY_JSON=", deadline)
            if ready.get("status") != "ready" or ready.get("models") != [model]:
                raise RuntimeError(f"invalid candidate handshake: {ready}")
            self.ready = True

    def request(self, payload: dict, deadline: float) -> dict:
        assert self.process is not None
        stream = self.process.stdin
        assert stream is not None
        data = memoryview((json.dumps(payload) + "\n").encode())
        os.set_blocking(stream.fileno(), False)
        with selectors.DefaultSelector() as selector:
            selector.register(stream, selectors.EVENT_WRITE)
            while data:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("candidate request write timed out")
                data = data[os.write(stream.fileno(), data) :]
        result = self.receive(b"RESULT_JSON=", deadline)
        if result.get("request_id") != payload["request_id"]:
            raise RuntimeError("candidate request ID mismatch")
        if result.get("status") != "success":
            raise RuntimeError(f"candidate failed: {result.get('error')}")
        if result.get("model") != payload["model"] or result.get("output_path") != payload["output"]:
            raise RuntimeError("candidate model or output path mismatch")
        return result


class CandidatePool:
    """Serialize requests per launch signature; unrelated devices run in parallel."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._workers: dict[tuple[str, ...], _Worker] = {}

    def run(self, cmd: list[str], timeout: float) -> dict:
        """Convert a restoration_tool one-shot command to one persistent request."""
        return self._execute(cmd, timeout, warm_only=False)

    def warm(self, cmd: list[str], timeout: float) -> None:
        """Load the model without inference. Input/output options are optional."""
        self._execute(cmd, timeout, warm_only=True)

    def is_loaded(self, device: str, model: str) -> bool:
        """Check readiness without waiting for an in-flight request."""
        with self._guard:
            for command, worker in self._workers.items():
                args = dict(zip(command[2:-1:2], command[3:-1:2], strict=True))
                if args["--device"] == str(device) and args["--model"] == model:
                    process = worker.process
                    if worker.ready and process is not None and process.poll() is None:
                        return True
        return False

    def _execute(self, cmd: list[str], timeout: float, *, warm_only: bool) -> dict:
        deadline = time.monotonic() + timeout
        args = dict(zip(cmd[2::2], cmd[3::2], strict=True))
        source = args.pop("--input", None)
        target = args.pop("--output", None)
        if not warm_only and (not source or not target):
            raise ValueError("candidate inference requires --input and --output")
        command = (*cmd[:2], *(part for pair in sorted(args.items()) for part in pair), "--serve-jsonl")
        with self._guard:
            worker = self._workers.setdefault(command, _Worker())
        if not worker.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError("candidate queue timed out")
        try:
            with self._guard:
                if self._workers.get(command) is not worker:
                    raise RuntimeError("candidate pool closed while queued")
            worker.warm(command, args["--model"], deadline)
            if warm_only:
                return {}
            assert source and target
            payload = {
                "request_id": uuid4().hex,
                "model": args["--model"],
                "input": str(Path(source).expanduser().resolve()),
                "output": str(Path(target).expanduser().resolve()),
            }
            return worker.request(payload, deadline)
        except BaseException:
            worker.stop()
            raise
        finally:
            worker.lock.release()

    def close(self) -> None:
        """Drain active requests, reject old queued requests and reap all children."""
        with self._guard:
            workers, self._workers = self._workers, {}
        for worker in workers.values():
            with worker.lock:
                worker.stop()
