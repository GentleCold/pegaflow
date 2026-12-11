"""Audit each full-run result and classify the actual resident keys at three barriers."""

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
from statistics import mean

from matrix import GPU_KV_BYTES_PER_RANK, digest, input_manifest, inputs
from page_paths import PagePaths
from replay_clock import CLOCK
from turns import Turns


def rows(path):
    with path.open() as r:
        yield from map(json.loads, r)


def ident(r):
    return r["si"], r["sid"], r["j"]


class Trace:
    def __init__(self, model, trace, window, cache_dir=None):
        work_dir, drive_dir = inputs(model, trace, window)
        work, drive, fin = (
            work_dir / "work.jsonl",
            drive_dir / "drive.jsonl",
            drive_dir / "fin.json",
        )
        self.hashes = {
            name: digest(path)
            for name, path in [("work", work), ("drive", drive), ("fin", fin)]
        }
        self.drive = sorted(
            (r for r in rows(drive) if "si" in r), key=lambda r: r["t0"]
        )
        self.turns = Turns(self.drive, drive)
        self.parents = {}
        self.page = 768 if model == "k3" else 1408
        if cache_dir is None:
            from tempfile import TemporaryDirectory

            self._tmp = TemporaryDirectory()
            cache_dir = self._tmp.name
        self.paths = PagePaths(work, self.page, cache_dir, self.hashes["work"])
        seen = set()
        self.bound = 0
        for r in self.drive:
            path = self.paths[ident(r)][: r["prompt"] // self.page]
            cap_blocks = (r["prompt"] - 1) // self.page
            first = next(
                (i for i, page in enumerate(path) if page not in seen), len(path)
            )
            self.bound += min(first, cap_blocks) * self.page
            prev = None
            for page in path:
                assert self.parents.setdefault(page, prev) == prev
                prev = page
            seen.update(path)

        self.tokens = sum(r["prompt"] for r in self.drive)
        if model == "hour":
            manifest = json.loads((drive_dir / "input-profile.json").read_bytes())
            assert len(self.drive) == manifest["requests"]
            assert (
                self.tokens == manifest["prompt_tokens"]
                and self.bound == manifest["reusable_tokens"]
            )


def read_snapshot(out, label, sizes, divisor):
    groups = [set() for _ in sizes]
    copies = [0] * len(sizes)
    physical = []
    for i in range(8):
        blob = (out / f"resident-{label}-p{i}.bin").read_bytes()
        total, count = struct.unpack_from("<QQ", blob)
        keys = set(struct.iter_unpack("<BQ", memoryview(blob)[16:]))
        assert len(keys) == count and len(blob) == 16 + 9 * count
        assert sum(sizes[g] for g, k in keys) == total * divisor
        for g, k in keys:
            groups[g].add(k)
            copies[g] += 1
        physical.append((total, count))
    return groups, copies, physical


def classify(groups, copies, sizes, parents, future):
    mla, *rest = groups
    connected = {None: True}
    for p in mla:
        path = []
        while p in mla and p not in connected:
            path.append(p)
            p = parents[p]
        for q in path:
            connected[q] = connected.get(p, False)
    ends = set.intersection(*groups)
    ends = {p for p in ends if connected[p]}
    if len(groups) == 5:
        win = groups[-1]
        ends = {p for p in ends if parents[p] is None or parents[p] in win}
    support = set()
    for p in ends:
        while p is not None and p not in support:
            support.add(p)
            p = parents[p]
    valid = [support, ends, ends, ends]
    if len(groups) == 5:
        valid.append(ends | {parents[p] for p in ends if parents[p] is not None})
    out = Counter()
    for i, (g, good, size) in enumerate(zip(groups, valid, sizes, strict=True)):
        assert good <= g
        out["extra"] += (copies[i] - len(g)) * size
        out["unused"] += len(g - future) * size
        out["useful"] += len(good & future) * size
        out[["mla", "kda", "kda", "kda", "swa"][i]] += len((g - good) & future) * size
    assert sum(out.values()) == sum(n * s for n, s in zip(copies, sizes))
    return dict(out)


def score(out, model, trace, arm, cap, ref):
    d = json.loads((out / "result.json").read_text())
    split = model == "hour"
    replicas = 1 if split else 8
    bt = ref.page
    assert d["scheduler"] == "vllm.AsyncScheduler" and d["clock"] == CLOCK
    assert d["skipped_idle_seconds"] >= 0
    assert d["servers_per_replica"] == (2 if split else 1)
    for node in d["per_node"]:
        assert len(node["worker_rpcs"]) == d["tp"]
        assert sum(r["failures"] for r in node["worker_rpcs"]) == sum(
            node["shard_rejected"]
        )
    assert d["requests"] == len(ref.drive) and d["prompt_tok"] == ref.tokens
    assert (
        d["split"],
        d["gpu_prefix_read"],
        d["p"],
        d["tp"],
        d["page_tokens"],
        d["blockwise_alloc"],
    ) == (split, not split, replicas, 8, bt, False)
    block_bytes = 21_233_664 if model == "k3" else 21_762_048
    assert d["gpu"] == GPU_KV_BYTES_PER_RANK // block_bytes
    assert d["gpu_kv_bytes_per_rank"] == d["gpu"] * block_bytes
    assert d["dcp"] == 1 and d["replay_vllm"] == "0.35.0"
    assert d["group_block_tokens"] == [bt] * (4 if model == "k3" else 5)
    assert d["chunk"] == 16384
    if model == "k3" or "max_num_seqs" in d:
        assert d["max_num_seqs"] == 32
    assert abs(d["pool_gib"] * 2**30 - float(cap) * 1e9) < 1
    assert d["policy"] == ("stride" if arm == "C" else "base")
    assert len(d["gauges"]) == (2 if split else 8)
    assert bool(d["refreshes"]) == (arm == "C")
    audit = all(
        n["demand"] == (arm != "A") and (arm == "A" or n["max_checkpoint_query"] <= 1)
        for n in d["per_node"]
    )
    assert audit
    if not split:
        assert sum(len(n["connected_peers"]) for n in d["per_node"]) == 28
    else:
        assert len(d["per_node"][0]["rank_saves"]) == 8 and d["local_tokens"] == 0
    seen = set()
    route = [None] * len(ref.drive)
    gpu = ram = peer = 0
    admissions = {}
    arrived, finished = {}, {}
    unserved = 0
    for i in range(replicas):
        for row in rows(out / f"requests.jsonl.{i}"):
            n = row["n"]
            assert n not in seen and (ident(row), row["prompt"]) == (
                ident(ref.drive[n]),
                ref.drive[n]["prompt"],
            )
            assert (
                row["node"] == i
                and 0 <= row["lb"] <= row["rb"]
                and row["rb"] * bt < row["prompt"]
            )
            arrived[n], finished[n] = row["arrival"], row["response_end"]
            assert ref.turns.ready_at[n] <= arrived[n] <= row["t"] <= finished[n]
            local = row["lb"]
            ext = row["rb"] - local
            local_ram = row["ram_pages"] if ext else 0
            assert 0 <= local_ram <= ext
            if split:
                assert local_ram == ext
            gpu += local * bt
            ram += local_ram * bt
            peer += (ext - local_ram) * bt
            if row.get("status") in ("exceeds_gpu_capacity", "exceeds_model_length"):
                assert not split and local == ext == 0
                unserved += row["prompt"]
            else:
                admissions[n] = row["t"]
            route[n] = i
            seen.add(n)
    assert len(seen) == len(ref.drive) and (gpu, ram + peer) == (
        d["local_tokens"],
        d["external_tokens"],
    )
    for parent, children in ref.turns.children.items():
        for child, delay in children:
            assert arrived[child] >= finished[parent] + delay
    assert (
        len(seen) - len(admissions)
        == d["exceeds_gpu_capacity"] + d["exceeds_model_length"]
    )
    h = hashlib.sha256()
    for r, i in zip(ref.drive, route, strict=True):
        h.update(struct.pack("<5q", *ident(r), r["prompt"], i))
    assert h.hexdigest() == d["route_sha256"]
    byt = Counter()
    snaps = {}
    sizes = d["object_bytes"]
    if not split:
        remaining = sorted(admissions, key=admissions.__getitem__)
        future = set()
        for t in (840, 600, 360):
            assert float((out / f"resident-{t}.clock").read_text()) == t
            groups, copies, physical = read_snapshot(
                out, t, sizes, d["rdma_byte_divisor"]
            )
            while remaining and admissions[remaining[-1]] >= t:
                row = ref.drive[remaining.pop()]
                path = ref.paths[ident(row)]
                count = min(len(path), (row["prompt"] - 1) // bt)
                page = path[count - 1] if count else None
                # Prefix hashes form a tree verified when the trace opens.
                # Reaching a visited page also covers every ancestor.
                while page is not None and page not in future:
                    future.add(page)
                    page = ref.parents[page]
            snaps[t] = classify(groups, copies, sizes, ref.parents, future)
            byt.update(snaps[t])
        _, _, final = read_snapshot(out, "final", sizes, d["rdma_byte_divisor"])
        for (b, c), g in zip(final, d["gauges"], strict=True):
            assert b == g.get("pegaflow_cache_resident_bytes", 0)
            assert c == sum(
                g.get("pegaflow_cache_resident_blocks." + k, 0)
                for k in ["retained", "reclaimable"]
            )
    return dict(
        model=model,
        trace=trace,
        arm=arm,
        capacity_gb=float(cap),
        gpu_blocks=d["gpu"],
        gpu_kv_bytes_per_rank=d["gpu_kv_bytes_per_rank"],
        replay_vllm=d["replay_vllm"],
        max_num_batched_tokens=d["chunk"],
        max_num_seqs=d.get("max_num_seqs"),
        requests=len(seen),
        input_tokens=ref.tokens,
        gpu=gpu,
        ram=ram,
        rdma=peer,
        miss=ref.tokens - gpu - ram - peer - unserved,
        unserved=unserved,
        unserved_requests=len(seen) - len(admissions),
        content_ceiling_tokens=ref.bound,
        hit_pct=100 * (gpu + ram + peer) / ref.tokens,
        external_pct=100 * (ram + peer) / ref.tokens,
        object_bytes=sizes,
        divisor=d["rdma_byte_divisor"],
        route_sha256=h.hexdigest(),
        input_sha256=ref.hashes,
        snapshots=snaps,
        resident=sum(byt.values()),
        **{
            f"bytes_{key}": byt[key]
            for key in ("unused", "extra", "useful", "mla", "kda", "swa")
        },
        save_rejections=sum(d["rejected"]),
        fetch_staging_rejections=sum(d["fetch_pressure"]),
        fetch_disconnected=sum(d["fetch_disconnected"]),
        fetch_handshake_conflicts=sum(d.get("fetch_handshake_conflicts", [])),
        refreshes=d["refreshes"],
        comparisons=sum(n["endpoint_comparisons"] for n in d["per_node"]),
        mismatches=sum(n["endpoint_mismatches"] for n in d["per_node"]),
        keep_step=d["per_node"][0]["keep_step"],
        replay_seconds=d["replay_seconds"],
        wall_seconds=float((out / "wall-seconds").read_text()),
        skipped_idle_seconds=d["skipped_idle_seconds"],
        raw=str(out),
    )


def write_scores(root, deployment="all"):
    plan = json.loads((root / "plan.json").read_text())
    assert plan["clock"] == CLOCK
    assert plan["input_manifest"] == input_manifest(plan["window"])
    dest = root / "results"
    dest.mkdir(exist_ok=True)
    refs = {}
    scored = []
    split_rows = {}
    routes = {}
    for model, trace, arm, cap, rep in plan["cells"]:
        if (
            deployment == "hour"
            and model != "hour"
            or deployment == "8p"
            and model == "hour"
        ):
            continue
        key = model, trace
        if key not in refs:
            refs[key] = Trace(model, trace, plan["window"], root / ".inputs")
        ref = refs[key]
        split = model == "hour"
        folder = (
            root / (f"hour-repeats/{rep}" if split else "cells") / model / trace / arm
        )
        leaf = folder / f"{'stride' if arm == 'C' else 'base'}-{cap}GB"
        if (leaf / "exit").read_text().strip() != "0":
            raise ValueError(f"unsuccessful cell {leaf}")
        row = score(leaf, model, trace, arm, cap, ref)
        row["window"] = plan["window"]
        assert routes.setdefault(key, row["route_sha256"]) == row["route_sha256"]
        for k in ("gpu", "ram", "rdma", "miss", "unserved"):
            row[k + "_pct"] = 100 * row[k] / row["input_tokens"]
        row["effective_resident_pct"] = (
            100 * row["bytes_useful"] / row["resident"] if row["resident"] else None
        )
        row["resident_gb_per_replica"] = (
            row["resident"] / 24e9 if row["resident"] else None
        )
        if split:
            d = json.loads((leaf / "result.json").read_bytes())
            node = d["per_node"][0]
            row.update(rep=rep, virtual_end=node["virtual_end"])
            split_rows.setdefault(str(cap), {}).setdefault(arm, []).append(row)
        else:
            scored.append(row)
    assert len(plan["cells"]) == 117
    if deployment != "hour":
        assert len(scored) == 72
    if deployment != "8p":
        assert (
            sum(len(runs) for arms in split_rows.values() for runs in arms.values())
            == 45
        )
    summary = {}
    for cap, arms in split_rows.items():
        summary[cap] = {}
        for arm, runs in arms.items():
            assert [r["rep"] for r in runs] == list(range(1, 6))
            rates = [r["external_pct"] for r in runs]
            summary[cap][arm] = dict(
                mean_pct=mean(rates), range_pct=[min(rates), max(rates)], runs=runs
            )
    if split_rows:
        cohort = refs["hour", "kimi"]
        (dest / "hour.json").write_text(
            json.dumps(
                dict(
                    cells=summary,
                    input_tokens=cohort.tokens,
                    requests=len(cohort.drive),
                    sessions=len({ident(r)[:2] for r in cohort.drive}),
                    ceiling=100 * cohort.bound / cohort.tokens,
                ),
                indent=2,
            )
        )
    if scored:
        (dest / "scored.json").write_text(json.dumps(scored, indent=2))
        cols = [k for k, v in scored[0].items() if not isinstance(v, (list, dict))]
        with (dest / "scored.csv").open("w") as f:
            w = csv.DictWriter(f, cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(scored)
    print(
        f"Audited {len(scored)} 8P cells and {sum(len(r) for a in split_rows.values() for r in a.values())} hour runs"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--deployment", choices=("all", "hour", "8p"), default="all")
    args = cli.parse_args()
    write_scores(args.root, args.deployment)


if __name__ == "__main__":
    main()
