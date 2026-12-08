"""Audit short byte-limited reclamation and selected-only checkpoint replays."""

import argparse
import json
import os
import sys
from pathlib import Path

POLICIES = {"base": "base", "single": "stride", "split": "adaptive"}
ARMS = ("old", "bytes", "demand", "both")
PREFIX_ROUTES = {
    "kimi": "257266988e1df21c92764e8dd19d9ec9457a3052f2578854ded14eb0f5d91bcd",
    "agentx": "8e2409ab3dc94861cf8b09ceadddd081437323ce147db8ebff95ed02ff211b35",
}


def json_lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def audit(root, folder, trace, cap, policy, arm, gpu_blocks, historical, gpu_prefix_read):
    from summarize_capacity import read_run

    limit, warm = (10014, 2022) if trace == "kimi" else (3956, 755)
    ref = root / "policy-study" / f"short-{limit}" / f"fixed-base-{trace}/base-250/reference.json"
    reference = json.loads(ref.read_text())
    reference["gpu_blocks"] = gpu_blocks
    reference["gpu_prefix_read"] = gpu_prefix_read
    if not historical:
        reference["route_sha256"] = PREFIX_ROUTES[trace]
    rows, stats = read_run(folder, reference, POLICIES[policy], cap * 10**9 / 2**30)
    cfg = json.loads((folder / "result.json").read_text())
    assert (
        cfg["pool_shards"],
        cfg["admission_order"],
        cfg["route"],
        cfg["blockwise_alloc"],
        cfg["window"],
    ) == (1, "fcfs-aligned", "epp" if historical else "3p1d-prefix-pages", False, 0.05)
    assert cfg.get("gpu_prefix_read", True) == gpu_prefix_read
    if not gpu_prefix_read:
        assert cfg["local_tokens"] == 0 and all(row[5] == 0 for row in rows)
    assert cfg["alpha"] == 0.15
    assert all(
        g.get("pegaflow_cache_class_demotions_total.transfer_release", 0) > 0 for g in cfg["gauges"]
    )
    capped, selective = arm in ("bytes", "both"), arm in ("demand", "both")
    cap_bytes = (4 << 30) // cfg["rdma_byte_divisor"] if capped else 2**64 - 1
    served = consumed = scored_served = scored_consumed = batches = victims = 0
    unused_miss = unused_replaced = unused_same_page = unused_drift = 0
    peak_count = peak_bytes = total_bytes = ram_tokens = 0
    for n in range(8):
        node_out = 0
        with (folder / f"server-{n}.log").open() as lines:
            for line in lines:
                if line.startswith("RECLAIM_BYTES "):
                    count, size, budget = map(int, line.split()[1:])
                    assert budget == cap_bytes and count <= 512 and (size <= budget or count == 1)
                    node_out += count
                    batches += 1
                    total_bytes += size
                    peak_bytes = max(peak_bytes, size)
                    peak_count = max(peak_count, count)
        assert node_out == stats["nodes"][n]["evictions"] > 0
        victims += node_out
        requests = {}
        leases = set()
        for row in json_lines(folder / f"requests.jsonl.{n}"):
            key = f"{row['si']}/{row['sid']}/{row['j']}"
            requests[key] = row
            local_pages = row.get("ram_pages", 0)
            assert 0 <= local_pages <= row["rb"] - row["lb"]
            if row["n"] >= warm:
                ram_tokens += 768 * local_pages
            if row["rb"] > row["lb"]:
                leases.add(row["consumed_lease"])
        for p in json_lines(folder / f"probes-{n}.jsonl"):
            row = requests[p["rid"]]
            count = sum(map(len, p["remote"]))
            served += count
            if selective:
                assert len({i for group in p["remote"] for i in group}) <= 1
                assert len({i for group in p["found"] for i in group}) <= 1
            used = 0
            if p["lease"] and p["lease"] == row.get("consumed_lease"):
                index = row["rb"] - p["local"] - 1
                assert len(p["found"]) == 3 and all(index in g for g in p["found"])
                used = sum(index in g for g in p["remote"])
                leases.remove(p["lease"])
            elif selective and count:
                if not p["lease"]:
                    unused_miss += count
                else:
                    unused_replaced += count
                    if p["local"] != row["lb"]:
                        unused_drift += count
                    index = row["rb"] - p["local"] - 1
                    unused_same_page += sum(index in group for group in p["remote"])
            consumed += used
            if row["n"] >= warm:
                scored_served += count
                scored_consumed += used
        assert not leases
    wire = stats["rdma_bytes_by_purpose_scaled"].get("members", 0)
    member_bytes = cfg["object_bytes"][1] // cfg["rdma_byte_divisor"]
    assert wire % member_bytes == 0 and wire // member_bytes >= served >= consumed
    if not selective:
        assert wire // member_bytes == served
    if selective:
        assert unused_replaced + unused_miss == served - consumed
    scored = rows[warm:]
    return {
        "gpu_blocks": cfg["gpu"],
        "gpu_prefix_read": gpu_prefix_read,
        "requests": len(scored),
        "prompt": sum(r[4] for r in scored),
        "hit_tokens": 768 * sum(r[6] for r in scored),
        "mla_tokens": 768 * sum(r[7] for r in scored),
        "gpu_tokens": 768 * sum(r[5] for r in scored),
        "ram_tokens": ram_tokens,
        "route": cfg["route_sha256"],
        "wire_members": wire // member_bytes,
        "returned_members": served,
        "consumed_remote_members": consumed,
        "unused_replaced": unused_replaced,
        "unused_miss": unused_miss,
        "unused_same_page": unused_same_page,
        "unused_changed_gpu_prefix": unused_drift,
        "scored_returned_members": scored_served,
        "scored_consumed_remote_members": scored_consumed,
        "batches": batches,
        "victims": victims,
        "maximum_objects": peak_count,
        "maximum_scaled_bytes": peak_bytes,
        "total_scaled_bytes": total_bytes,
        "seconds": float((folder / "wall-seconds").read_text()),
    }


def collect(root, partial, repeat, factorial=False, historical=False):
    sys.path.insert(0, str(root / "research"))
    gpu_blocks = 4429 if historical else int(os.environ.get("REPLAY_GPU_BLOCKS", 1925))
    prefix_read = "1" if historical else os.environ.get("REPLAY_GPU_PREFIX_READ", "1")
    if prefix_read not in {"0", "1"}:
        raise ValueError("expected REPLAY_GPU_PREFIX_READ=0 or 1")
    runs = "runs" if historical else f"runs-deep-gpu-{gpu_blocks}-read-{prefix_read}"
    study = root / "policy-study/byte-demand" / runs
    pairs = [("base", "old"), ("base", "both"), ("single", "both")]
    if factorial:
        arms = ARMS if repeat == 1 else ("old", "both")
        pairs = [(policy, arm) for policy in POLICIES for arm in arms]
    result = {}
    for trace in ("kimi", "agentx"):
        for cap in (125, 250) if historical else (62.5, 125, 250):
            for policy, arm in pairs:
                name = POLICIES[policy]
                folder = study / f"{trace}-{policy}-{arm}-{repeat}" / f"{name}-{cap}GB"
                if partial and not (folder / "exit").is_file():
                    continue
                key = f"{trace}-{cap}-{policy}-{arm}"
                result[key] = audit(
                    root,
                    folder,
                    trace,
                    cap,
                    policy,
                    arm,
                    gpu_blocks,
                    historical,
                    prefix_read == "1",
                )
    for trace in ("kimi", "agentx"):
        assert (
            len(
                {
                    (v["prompt"], v["route"], v["requests"])
                    for k, v in result.items()
                    if k.startswith(trace + "-")
                }
            )
            <= 1
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--factorial",
        action="store_true",
        help="include the historical treatment matrix and split policy",
    )
    parser.add_argument(
        "--historical", action="store_true", help="read archived EPP 4,429-block runs"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            collect(
                args.root.resolve(),
                args.partial,
                args.repeat,
                args.factorial,
                args.historical,
            ),
            indent=2,
        )
    )
