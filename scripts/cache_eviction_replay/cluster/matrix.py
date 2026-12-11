"""Run the mixed-input 8P and split-TP8 comparisons on the prepared replay host."""

import argparse
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import product
from pathlib import Path
from queue import Empty, Queue
from threading import Lock

from replay_clock import CLOCK

HERE = Path(__file__).resolve().parent
BASE = Path("/root/kexi/evict-sim")
DATA = Path(os.environ.get("REPLAY_DATA", BASE / "agentx-session-v1/inputs"))
RUNTIME = Path(os.environ.get("REPLAY_RUNTIME", BASE / "agentx-session-v1/runtimes"))
HOUR_CAPS = (48, 96, 192)
STUDY = BASE / "align-2026-12-07"
GPU_KV_BYTES_PER_RANK = 26_789_081_088
CAPS = (62.5, 125, 250, 500, 1000, 2000)


def inputs(model, trace, window="full"):
    view = (
        "hour"
        if model == "hour"
        else "quick900"
        if trace == "kimi" and window == "quick"
        else "full"
    )
    root = DATA / trace / view
    return (root / "k3" if model == "k3" else root), root


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def verify_runtime(arm):
    directory = RUNTIME / arm / "bin/hybrid-prefix-eviction"
    manifest = directory / "verified.sha256"
    entries = [line.split() for line in manifest.read_text().splitlines()]
    expected = {"engine.desc", "pegaflow-server", "pegaflow-metaserver"}
    if not expected.issubset(name for _, name in entries):
        raise ValueError(f"Incomplete replay runtime manifest for {arm}")
    for checksum, name in entries:
        if digest(directory / name) != checksum:
            raise ValueError(f"Replay runtime checksum mismatch for {arm}/{name}")
    return digest(manifest)


def input_manifest(window):
    files = set()
    for model, trace in (
        ("pro", "kimi"),
        ("k3", "kimi"),
        ("hour", "kimi"),
        ("pro", "agentx"),
        ("k3", "agentx"),
    ):
        work, drive = inputs(model, trace, window)
        files.add(work / "work.jsonl")
        files.update(
            drive / f
            for f in ("drive.jsonl", "fin.json", "turn-plan.json", "input-profile.json")
        )

    return {str(p.relative_to(DATA)): digest(p) for p in sorted(files)}


@contextmanager
def free_ports(servers):
    directory = BASE / "agentx-session-v1/runs/port-locks"
    directory.mkdir(parents=True, exist_ok=True)
    # Keep listeners below the host's range for ephemeral client connections.
    for slot in range(8, 325):
        ports = [19000 + slot * 20, 20000 + slot * 20]
        for i in range(servers):
            ports.extend((24000 + slot * 20 + i, 25000 + slot * 20 + i))
        with ExitStack() as locks:
            try:
                for port in sorted(ports):
                    f = locks.enter_context((directory / str(port)).open("a"))
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for port in ports:
                    with socket.socket() as sock:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                        sock.bind(("", port))
            except OSError:
                continue
            yield slot
            return
    raise RuntimeError("No free replay port group")


def launch(cell, out, window):
    model, trace, arm, cap, rep = cell
    split = model == "hour"
    policy = "stride" if arm == "C" else "base"
    folder = (
        out / ("hour-repeats/" + str(rep) if split else "cells") / model / trace / arm
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{cap}.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        leaf = folder / f"{policy}-{cap}GB"
        if (leaf / "exit").is_file() and (leaf / "exit").read_text().strip() == "0":
            return
        if leaf.exists():
            leaf.rename(leaf.with_name(leaf.name + ".failed-" + str(time.time_ns())))
        work, drive = inputs(model, trace, window)
        env = {k: v for k, v in os.environ.items() if not k.startswith("REPLAY_")}
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            REPLAY_DCP="1",
            REPLAY_INPUT_CACHE=str(out / ".inputs"),
            REPLAY_PRO_DEMAND=str(int(arm != "A")),
            REPLAY_GPU_PREFIX_READ=str(int(not split)),
            REPLAY_HISTORICAL_K3=str(int(model == "k3")),
            REPLAY_REPLICAS="1" if split else "8",
            REPLAY_SERVERS_PER_REPLICA="2" if split else "1",
            REPLAY_RECORDED_TAIL=str(int(model != "hour")),
            REPLAY_MAX_MODEL_LEN="278528" if model == "hour" else "1048576",
            REPLAY_BIN_DIR=str(RUNTIME / arm / "bin"),
            REPLAY_CONNECTOR_DIR=str(RUNTIME / arm / "python"),
            PYTHONPATH=str(HERE.parent),
            K31_PYTHON=str(
                STUDY / "policy-study/k31-pro/runtime/vllm-0.35.0/bin/python"
            ),
            K31_PROFILE_DIR=str(STUDY / "research/k31-profile"),
            K31_INPUT_DIR=str(drive),
            K3_INPUT_DIR=str(work),
            K3_DRIVE_DIR=str(drive),
        )
        if split:
            env["REPLAY_GB300_PAIR_NUMA"] = "1"
        with (
            free_ports(2 if split else 8) as slot,
            (folder / f"{cap}.log").open("w") as log,
        ):
            env["REPLAY_PORT_SLOT"] = str(slot)
            subprocess.run(
                ["bash", "capacity_sweep.sh", str(folder), policy, f"{cap}GB"],
                cwd=HERE,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--split-jobs", type=int, default=9)
    p.add_argument("--window", choices=("full", "quick"), default="full")
    p.add_argument("--deployment", choices=("all", "hour", "8p"), default="all")
    args = p.parse_args()
    if args.jobs < 1 or args.split_jobs < 1:
        p.error("worker counts must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    selected = list(product(("pro", "k3"), ("kimi", "agentx"), "ABC", CAPS, (1,)))
    split = [
        ("hour", "kimi", a, c, r) for r, c, a in product(range(1, 6), HOUR_CAPS, "ABC")
    ]
    plan = {
        "window": args.window,
        "arms": {
            arm: (RUNTIME / arm / "revision").read_text().strip() for arm in "ABC"
        },
        "driver_sha256": {
            str(path.relative_to(HERE.parent)): digest(path)
            for path in sorted(
                [
                    *HERE.glob("*.py"),
                    *HERE.glob("*.json"),
                    HERE / "capacity_sweep.sh",
                    HERE.parent / "pro_scheduler.py",
                    HERE.parent / "k31_layout.py",
                ]
            )
            if not path.name.startswith(".") and path.name not in ("figures.py", "score.py")
        },
        "runtime_sha256": {arm: verify_runtime(arm) for arm in "ABC"},
        "scheduler": "vllm.AsyncScheduler",
        "clock": CLOCK,
        "k3_vllm": "0.35.0",
        "gpu_kv_budget_bytes_per_rank": GPU_KV_BYTES_PER_RANK,
        "cells": selected + split,
        "input_manifest": input_manifest(args.window),
    }
    plan_file = out / "plan.json"
    spec = json.dumps(plan, indent=2)
    if plan_file.exists() and plan_file.read_text() != spec:
        raise ValueError("Output directory has a different plan")
    plan_file.write_text(spec)
    errors = []
    log_lock = Lock()

    def note(*values):
        with log_lock:
            print(*values, flush=True)

    def worker(queue):
        while True:
            try:
                c = queue.get_nowait()
            except Empty:
                return
            try:
                note("START", *c)
                launch(c, out, args.window)
                note("DONE", *c)
            except Exception as exc:
                errors.append((c, str(exc)))
                note("FAILED", c, str(exc))

    if args.deployment == "hour":
        selected = []
    elif args.deployment == "8p":
        split = []
    with ThreadPoolExecutor(args.jobs + args.split_jobs) as pool:
        futures = []
        for cells, jobs in ((selected, args.jobs), (split, args.split_jobs)):
            q = Queue()
            for c in cells:
                q.put(c)
            for _ in range(jobs):
                futures.append(pool.submit(worker, q))
        for f in futures:
            f.result()
    if errors:
        raise SystemExit(f"{len(errors)} cells failed: {errors}")
    from score import write_scores

    write_scores(out, args.deployment)


if __name__ == "__main__":
    main()
