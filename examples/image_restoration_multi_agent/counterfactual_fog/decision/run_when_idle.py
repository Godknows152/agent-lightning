"""Single cron tick for the one-shot Fog decision-point experiment (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

ROOT = Path("/home/LXJ/experiments/fog_cf/1213_decision")
LAUNCHER = Path(__file__).resolve().with_name("run_manual.sh")
IDLE_RECHECK_SECONDS = 10
BUSY_BEFORE_LAUNCH = 75  # run_manual.sh's first preflight only
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}")


class Gpu(NamedTuple):
    index: int
    uuid: str
    memory: int
    utilization: int
    has_compute: bool

    @property
    def idle(self) -> bool:
        return self.memory < 200 and self.utilization == 0 and not self.has_compute


def log(message: str) -> None:
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def query(selector: str) -> list[list[str]]:
    output = subprocess.check_output(
        ["/usr/bin/nvidia-smi", f"--query-{selector}", "--format=csv,noheader,nounits"], text=True, timeout=15
    )
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def snapshot() -> list[Gpu]:
    devices = query("gpu=index,uuid,name,memory.used,utilization.gpu")
    processes = query("compute-apps=gpu_uuid,pid")
    if not devices or any(not GPU_UUID.fullmatch(uuid) or not pid.isdecimal() for uuid, pid in processes):
        raise ValueError("GPU inventory or compute-process list is unavailable")
    active = {uuid for uuid, _ in processes}
    result = []
    for index, uuid, name, memory, utilization in devices:
        if "A800" not in name or index not in {"0", "1", "2", "3"}:
            continue
        if not GPU_UUID.fullmatch(uuid) or not memory.isdecimal() or not utilization.isdecimal():
            raise ValueError(f"invalid GPU telemetry for index {index}")
        result.append(Gpu(int(index), uuid, int(memory), int(utilization), uuid in active))
    if not result:
        raise ValueError("no supported A800 cards in inventory")
    log("GPU " + ", ".join(f"{g.index}: {g.memory} MiB/{g.utilization}%/compute={g.has_compute}" for g in result))
    return result


def find_idle() -> Gpu | None:
    first = {(g.index, g.uuid) for g in snapshot() if g.idle}
    if not first:
        return None
    time.sleep(IDLE_RECHECK_SECONDS)
    return min((g for g in snapshot() if g.idle and (g.index, g.uuid) in first), default=None)


def write_state(path: Path, phase: str, **fields: object) -> None:
    temp = path.with_suffix(".tmp")
    data = {"phase": phase, "time": datetime.now().astimezone().isoformat(timespec="seconds"), **fields}
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def tick(root: Path, launcher: Path, *, check_only: bool = False) -> int:
    state_dir = root / "scheduler"
    state_dir.mkdir(mode=0o700, exist_ok=True)
    state = state_dir / "state.json"
    with (state_dir / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if state.exists() and not check_only:
            return 0  # already attempted; an interrupted attempt also requires review
        try:
            gpu = find_idle()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            log(f"Skipping this tick: could not confirm GPU state: {exc}")
            return 1
        if gpu is None:
            log("No idle A800; will check again at the next scheduled tick.")
            return 0
        log(f"Confirmed idle GPU {gpu.index} ({gpu.uuid})")
        if check_only:
            return 0

        fields = {"gpu_index": gpu.index, "gpu_uuid": gpu.uuid}
        before = set(root.glob("run_*"))
        write_state(state, "launching", **fields)
        try:
            child = subprocess.Popen(
                ["/bin/bash", str(launcher), str(gpu.index), "--start-offline"],
                env={**os.environ, "DECISION_EXPECT_GPU_UUID": gpu.uuid},
                pass_fds=(lock.fileno(),),
            )
        except OSError as exc:
            write_state(state, "failed", error=str(exc), **fields)
            log(f"Launcher failed to start: {exc}")
            return 1
        fields["launcher_pid"] = child.pid
        write_state(state, "running", **fields)
        code = child.wait()
        created = sorted(set(root.glob(f"run_*_{child.pid}")) - before)
        if code == BUSY_BEFORE_LAUNCH and not created:
            state.unlink()
            log("Card became busy before the experiment started; will check again at the next tick.")
            return 0

        finished = code == 0 and len(created) == 1 and (created[0] / "summary.json").is_file()
        write_state(state, "completed" if finished else "failed", exit_code=code, runs=list(map(str, created)), **fields)
        log(f"Experiment {'completed' if finished else 'failed or incomplete'} (exit {code}); see {state}")
        return 0 if finished else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="sample GPU status without launching the experiment")
    raise SystemExit(tick(ROOT, LAUNCHER, check_only=parser.parse_args().check_only))
