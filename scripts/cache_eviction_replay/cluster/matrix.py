"""Run the mixed-input 8P and split-TP8 comparisons on the prepared replay host."""

import argparse
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
import json
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Lock
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = Path("/root/kexi/evict-sim")
DATA = BASE / "k31-fixed-png-128"
BUILDS = BASE / "pr480-e7d9c4d0-full"
SPLIT = BASE / "pr480-tp8-numa-recheck"
STUDY = BASE / "align-2026-12-07"
GPU_KV_BYTES_PER_RANK = 26_789_081_088
CAPS = (62.5, 125, 250, 500, 1000, 2000)


def inputs(model, trace, window="full"):
    if model == "fork":
        return (DATA / "views/fork300",) * 2
    if trace == "agentx":
        return (BASE / ("agentx-k3" if model == "k3" else "agentx-k31") / "inputs",) * 2
    drive = DATA / ("views/quick900" if window == "quick" else "full")
    work = DATA / "k3-layout" if model == "k3" else drive
    if model == "k3" and window == "quick":
        work = work / "quick900"
    return work, drive


@contextmanager
def free_ports(servers):
    directory = DATA / "runs/port-locks"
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
    fork = model == "fork"
    policy = "stride" if arm == "C" else "base"
    folder = (
        out / ("fork-repeats/" + str(rep) if fork else "cells") / model / trace / arm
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
            REPLAY_NO_FORK_PROTECTION="1",
            REPLAY_DCP="1",
            REPLAY_PRO_DEMAND=str(int(arm != "A")),
            REPLAY_GPU_PREFIX_READ=str(int(not fork)),
            REPLAY_HISTORICAL_K3=str(int(model == "k3")),
            REPLAY_SPLIT=str(int(fork)),
            REPLAY_BIN_DIR=str(SPLIT / "copy-phase/bin" if fork else BUILDS / "bin"),
            REPLAY_CONNECTOR_DIR=str((SPLIT if fork else BUILDS) / "overlay"),
            PYTHONPATH=str(HERE.parent),
            K31_PYTHON=str(
                STUDY / "policy-study/k31-pro/runtime/vllm-0.35.0/bin/python"
            ),
            K31_PROFILE_DIR=str(STUDY / "research/k31-profile"),
            K31_INPUT_DIR=str(drive),
            K3_INPUT_DIR=str(work),
            K3_DRIVE_DIR=str(drive),
        )
        if arm == "A":
            env["REPLAY_512_CONTROL"] = "1"
        if fork:
            for name in (
                "PP1_CLOCK",
                "GB300_SLOTS",
                "DSPARK_WINDOW",
                "GB300_PAIR_NUMA",
                "LOCAL_SERVERS",
            ):
                env["REPLAY_" + name] = "1"
        elif window == "quick" and trace == "agentx":
            env["REPLAY_LIMIT"] = "3956"
        with (
            free_ports(2 if fork else 8) as slot,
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
    p.add_argument("--fork-jobs", type=int, default=9)
    p.add_argument("--window", choices=("full", "quick"), default="full")
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    selected = list(product(("pro", "k3"), ("kimi", "agentx"), "ABC", CAPS, (1,)))
    split = [
        ("fork", "kimi", a, c, r)
        for r, c, a in product(range(1, 6), (24, 48, 96), "ABC")
    ]
    plan = {
        "window": args.window,
        "k3_vllm": "0.35.0",
        "gpu_kv_budget_bytes_per_rank": GPU_KV_BYTES_PER_RANK,
        "cells": selected + split,
        "input_manifest": (DATA / "simulation.sha256").read_text(),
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
        while not errors:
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

    with ThreadPoolExecutor(args.jobs + args.fork_jobs) as pool:
        futures = []
        for cells, jobs in ((selected, args.jobs), (split, args.fork_jobs)):
            q = Queue()
            for c in cells:
                q.put(c)
            for _ in range(jobs):
                futures.append(pool.submit(worker, q))
        for f in futures:
            f.result()
    if errors:
        raise SystemExit(f"{len(errors)} cells failed")


if __name__ == "__main__":
    main()
