"""Run the replay matrix on the 8P and cross-node TP8 deployments."""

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
BASE = Path(os.environ.get("REPLAY_BASE", "/root/kexi/evict-sim"))
DATA = Path(os.environ.get("REPLAY_DATA", BASE / "agentx-session-v1/views"))
RUNTIME = Path(os.environ.get("REPLAY_RUNTIME", BASE / "agentx-session-v1/runtimes"))
STUDY = BASE / "align-2026-12-07"
GPU_KV_BYTES_PER_RANK = 26_789_081_088
# name: (replicas, servers per replica, native GPU prefix read, GB per server)
DEPLOYMENTS = {
    "8p": (8, 1, True, (192, 384, 576, 768, 960)),
    "tp8": (1, 2, False, (48, 96, 144, 192)),
}
MODELS = ("pro", "k3")
TRACES = ("kimi", "agentx")
# A: #480. T: A + resident tail. TB: T + byte-bounded reclaim. TBM: TB + one
# recovery point per member query. B: #481, TBM + the member query sent while
# the prefix loads. C: #482.
ARMS = ("A", "T", "TB", "TBM", "B", "C")
BYTE_BOUNDED = ("TB", "TBM", "B", "C")


def view(deployment, trace):
    return DATA / trace / deployment


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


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


def launch(cell, out, reclaim_bytes):
    deployment, model, trace, arm, cap = cell
    replicas, servers, gpu_read, _ = DEPLOYMENTS[deployment]
    policy = "stride" if arm == "C" else "base"
    folder = out / deployment / model / trace / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{cap}.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        leaf = folder / f"{policy}-{cap}GB"
        if (leaf / "exit").is_file() and (leaf / "exit").read_text().strip() == "0":
            return
        if leaf.exists():
            leaf.rename(leaf.with_name(leaf.name + ".failed-" + str(time.time_ns())))
        root = view(deployment, trace)
        profile = json.loads((root / "input-profile.json").read_text())
        env = {k: v for k, v in os.environ.items() if not k.startswith("REPLAY_")}
        env.update(
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            REPLAY_DCP="1",
            REPLAY_INPUT_CACHE=str(out / ".inputs"),
            REPLAY_MAX_RECLAIM_BYTES=str(reclaim_bytes) if arm in BYTE_BOUNDED else "",
            REPLAY_GPU_PREFIX_READ=str(int(gpu_read)),
            REPLAY_HISTORICAL_K3=str(int(model == "k3")),
            REPLAY_REPLICAS=str(replicas),
            REPLAY_SERVERS_PER_REPLICA=str(servers),
            REPLAY_CONCURRENCY=str(profile["concurrency"]),
            REPLAY_MAX_MODEL_LEN=str(profile["max_prompt"]),
            REPLAY_BIN_DIR=str(RUNTIME / arm / "bin"),
            REPLAY_CONNECTOR_DIR=str(RUNTIME / arm / "python"),
            PYTHONPATH=str(HERE.parent),
            K31_PYTHON=str(
                STUDY / "policy-study/k31-pro/runtime/vllm-0.35.0/bin/python"
            ),
            K31_PROFILE_DIR=str(STUDY / "research/k31-profile"),
            K31_INPUT_DIR=str(root),
            K3_INPUT_DIR=str(root / "k3"),
            K3_DRIVE_DIR=str(root),
        )
        if servers > 1:
            # The patched server pins each pod's ranks as the GB300 pair does.
            env["REPLAY_GB300_PAIR_NUMA"] = "1"
        with (
            free_ports(replicas * servers) as slot,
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
    p.add_argument("--jobs", type=int, default=12, help="concurrent 8P cells")
    p.add_argument("--tp8-jobs", type=int, default=12)
    p.add_argument("--deployments", nargs="+", default=list(DEPLOYMENTS))
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--traces", nargs="+", default=list(TRACES))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument(
        "--max-reclaim-gib",
        type=int,
        default=4,
        help="bytes per pressure reclaim pass of the byte-bounded arms",
    )
    p.add_argument("--caps", nargs="+", type=int, help="GB per server")
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cells = {
        d: [
            (d, model, trace, arm, cap)
            for model, trace, cap, arm in product(
                args.models, args.traces, args.caps or DEPLOYMENTS[d][3], args.arms
            )
            # Two-server placement uses the recorded K3.1-Pro shard namespaces.
            if not (d == "tp8" and model == "k3")
        ]
        for d in args.deployments
    }
    plan = {
        "arms": {
            arm: (RUNTIME / arm / "revision").read_text().strip() for arm in args.arms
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
            if path.name != "figures.py"
        },
        "scheduler": "vllm.AsyncScheduler",
        "clock": CLOCK,
        "max_reclaim_bytes": args.max_reclaim_gib << 30,
        "gpu_kv_budget_bytes_per_rank": GPU_KV_BYTES_PER_RANK,
        "views": {
            f"{trace}/{d}": json.loads(
                (view(d, trace) / "input-profile.json").read_text()
            )
            for d in args.deployments
            for trace in args.traces
        },
    }
    (out / f"plan-{time.strftime('%m%d-%H%M%S')}.json").write_text(
        json.dumps(plan, indent=2)
    )
    errors = []
    log_lock = Lock()

    def note(*values):
        with log_lock:
            print(time.strftime("%H:%M:%S"), *values, flush=True)

    def worker(queue):
        while True:
            try:
                c = queue.get_nowait()
            except Empty:
                return
            try:
                note("START", *c)
                launch(c, out, args.max_reclaim_gib << 30)
                note("DONE", *c)
            except Exception as exc:
                errors.append((c, str(exc)))
                note("FAILED", c, str(exc))

    jobs = {"8p": args.jobs, "tp8": args.tp8_jobs}
    with ThreadPoolExecutor(sum(jobs.values())) as pool:
        futures = []
        for d, selected in cells.items():
            q = Queue()
            for c in selected:
                q.put(c)
            for _ in range(jobs[d]):
                futures.append(pool.submit(worker, q))
        for f in futures:
            f.result()
    if errors:
        raise SystemExit(f"{len(errors)} cells failed: {errors}")


if __name__ == "__main__":
    main()
