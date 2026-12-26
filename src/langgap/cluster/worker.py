#!/usr/bin/env python
"""Pull tasks from cluster/tasks.tsv and run them one at a time on one GPU slot.

Many workers (several per GPU, several jobs) share the same task list. A task is claimed by
atomically creating cluster/state/claims/<task>; finished tasks get cluster/state/done/<task>.
Claims left by jobs that are no longer in the Slurm queue are released at job start
(see release_stale_claims). The training runner itself reuses finished tuning and seed runs,
so a task interrupted by the time limit continues where it stopped when it is claimed again.
"""
from __future__ import annotations

from langgap.paths import REPO_ROOT

import argparse
import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = REPO_ROOT
STATE = ROOT / "cluster/state"
SEEDS = (42, 43, 44)  # LR is tuned with seed 42; seeds 43 and 44 reuse the selected LR
MAX_ATTEMPTS = 2


MIN_FREE_MIB = 12000  # start a new task only if the GPU has at least this much free memory
SETTLE_SECONDS = 150  # and only if no other run started on this GPU in this window (memory still growing)


def may_start(gpu: str) -> bool:
    """Per-GPU start gate shared by the workers of one job (same node): enough free memory and
    no start in the last SETTLE_SECONDS, so a new run sees the memory of recently started ones."""
    lock = Path(f"/tmp/mlte_{os.environ.get('SLURM_JOB_ID', 'local')}_gpu{gpu}.start")
    with lock.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        text = handle.read().strip()
        last = float(text) if text else 0.0
        if time.time() - last < SETTLE_SECONDS or free_mib(gpu) < MIN_FREE_MIB:
            return False
        handle.seek(0)
        handle.truncate()
        handle.write(str(time.time()))
        return True


def free_mib(gpu: str) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", gpu],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0]) if out else 0


def safe(task: str) -> str:
    return task.replace("|", "__")


def read_tasks(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8") as handle:
        return [line.rstrip("\n").split("\t") for line in handle if line.strip()]


def complete(output: str, model: str) -> bool:
    return all((ROOT / output / model / "final" / f"seed{s}" / "test_metrics.json").exists() for s in SEEDS)


def attempts(name: str) -> int:
    path = STATE / "failed" / name
    return int(path.read_text()) if path.exists() else 0


def job_label() -> str:
    """Job name as squeue -o %i prints it: <array>_<index> for array elements, else the job id."""
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        return f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    return os.environ.get("SLURM_JOB_ID", "local")


def release_stale_claims() -> None:
    running = set(subprocess.run(["squeue", "-h", "-o", "%i"], capture_output=True, text=True).stdout.split())
    for claim in (STATE / "claims").glob("*"):
        try:
            owner = json.loads((claim / "owner.json").read_text())
        except (OSError, ValueError):
            owner = {}
        if owner.get("job") not in running:
            shutil.rmtree(claim, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=ROOT / "cluster/tasks.tsv")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--slot", required=True)
    parser.add_argument("--deadline", type=float, required=True, help="unix time after which no task is started")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the training runs (default: this one)")
    parser.add_argument("--only", default="", help="optional substring filter on task names")
    args = parser.parse_args()
    for sub in ("claims", "done", "failed", "logs"):
        (STATE / sub).mkdir(parents=True, exist_ok=True)
    job = job_label()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1")
    while time.time() < args.deadline:
        if not may_start(args.gpu):  # GPU memory busy, or another run on this GPU just started
            time.sleep(30)
            continue
        claimed = None
        hold_file = STATE / "hold_families"
        held = set(hold_file.read_text().split()) if hold_file.exists() else set()
        for task, config, data, output, model in read_tasks(args.tasks):
            name = safe(task)
            if args.only and args.only not in task:
                continue
            if task.split("|")[2] in held:  # e.g. model weights not yet on the cluster
                continue
            if (STATE / "done" / name).exists() or attempts(name) >= MAX_ATTEMPTS:
                continue
            if complete(output, model):
                (STATE / "done" / name).touch()
                continue
            try:
                (STATE / "claims" / name).mkdir()
            except FileExistsError:
                continue
            (STATE / "claims" / name / "owner.json").write_text(json.dumps(
                {"job": job, "host": socket.gethostname(), "gpu": args.gpu, "slot": args.slot, "start": time.time()}))
            claimed = (task, config, data, output, model, name)
            break
        if claimed is None:
            return
        task, config, data, output, model, name = claimed
        command = [args.python, "-u", "-m", "langgap.models.classifier", "--data", data, "--config", config,
                   "--output-dir", output, "--models", model, "--execute-models", model, "--require-cuda"]
        if len(SEEDS) > 1:
            command[-1:-1] = ["--extra-seeds", *[str(s) for s in SEEDS[1:]]]
        start = time.time()
        with (STATE / "logs" / f"{name}.log").open("a", encoding="utf-8") as log:
            log.write(f"\n=== {time.ctime()} job {job} gpu {args.gpu} slot {args.slot}\n")
            log.flush()
            code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - start) / 60
        if code == 0 and complete(output, model):
            (STATE / "done" / name).write_text(f"{minutes:.1f} min, job {job}\n")
            (STATE / "failed" / name).unlink(missing_ok=True)  # clear the failure record of a previous attempt
        else:
            (STATE / "failed" / name).write_text(str(attempts(name) + 1))
        with (STATE / "progress.log").open("a", encoding="utf-8") as progress:
            progress.write(f"{time.strftime('%F %T')}\t{task}\t{'ok' if code == 0 else f'exit {code}'}\t{minutes:.1f} min\tjob {job} gpu {args.gpu}\n")
        shutil.rmtree(STATE / "claims" / name, ignore_errors=True)


def remaining() -> int:
    """Tasks that are neither done, exhausted, nor claimed (used to decide on resubmission)."""
    count = 0
    # TASKS_FILE: the task list of the calling job (default: the main list), so a job that serves
    # a separate list resubmits itself only while tasks of its own list remain
    for task, *_ in read_tasks(ROOT / os.environ.get("TASKS_FILE", "cluster/tasks.tsv")):
        name = safe(task)
        if not ((STATE / "done" / name).exists() or attempts(name) >= MAX_ATTEMPTS
                or (STATE / "claims" / name).exists()):
            count += 1
    return count


if __name__ == "__main__":
    if os.environ.get("RELEASE_STALE_CLAIMS") == "1":
        release_stale_claims()
    elif os.environ.get("COUNT_REMAINING") == "1":
        print(remaining())
    else:
        main()
