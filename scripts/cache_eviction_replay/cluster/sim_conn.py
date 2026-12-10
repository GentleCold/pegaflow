#!/usr/bin/env python3
"""Replay requests through the connector V2 scheduler and PegaFlow server.

The KV payloads are synthetic. Route selection uses recorded proxy decisions
for real-run comparisons and the 3P1D prefix-aware rule for traces without decisions.
Use the base policy for no refresh hints and stride for fixed-interval hints.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import heapq
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from pegaflow.connector_v2 import layout as layout_mod
from pegaflow.connector_v2 import semantics as sem
from replay_clock import CLOCK, CLOCK_RATE, ReplayClock
from transport_audit import check_transport
from turns import Turns

BT = 640
HB = BT // 64
OBJ = 20 * 2**20
GROUPS = (1, 2, 3)
OBJECT_BITS = 2


NS = [bytes([0x40 + g]) * 32 for g in range(1 + len(GROUPS))]
LAYERS = int(os.environ.get("SIM_REAL_LAYERS", "8"))
SAVE_BATCH = int(os.environ.get("SIM_REAL_SAVE_BATCH", "4096"))


def metrics(port):
    """Read every pegaflow_* sample straight from the server's HTTP endpoint."""
    import urllib.request

    try:
        body = (
            urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=3)
            .read()
            .decode()
        )
    except Exception as e:
        return {"error": str(e)[:120]}
    out = {}
    for line in body.splitlines():
        if not line.startswith("pegaflow_") or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        name = parts[0].split("{", 1)[0]
        # Keep the reason / class split (demotions, resident blocks) apart.
        for lab in ("reason", "class", "role", "tier", "purpose", "status"):
            tag = f'{lab}="'
            if tag in parts[0]:
                name += "." + parts[0].split(tag, 1)[1].split('"', 1)[0]
        try:
            value = float(parts[1])
            out[name] = round(out.get(name, 0.0) + value, 1)
            if (
                name == "pegaflow_rpc_requests_total.Internal error"
                and 'method="save_objects"' in parts[0]
            ):
                out["save_rpc_internal"] = out.get("save_rpc_internal", 0) + int(value)
            if (
                name == "pegaflow_rpc_requests_total.ok"
                and 'method="refresh_prefix"' in parts[0]
            ):
                out["refresh_prefix_rpc_ok"] = out.get(
                    "refresh_prefix_rpc_ok", 0
                ) + int(value)
        except ValueError:
            pass
    return out


def pfx(o):
    return o.to_bytes(8, "little") + b"\x00" * 24


class Node:
    """One real pegaflow-server, addressed only through its public RPCs."""

    def __init__(self, endpoint, layout, scale, tp, schema_path):
        import grpc
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
        from pegaflow import EngineRpcClient

        self.cli = EngineRpcClient(f"http://{endpoint}")
        schema = descriptor_pb2.FileDescriptorSet.FromString(schema_path.read_bytes())
        pool = descriptor_pool.DescriptorPool()
        for descriptor in schema.file:
            pool.Add(descriptor)

        def message_type(name):
            return message_factory.GetMessageClass(
                pool.FindMessageTypeByName("pegaflow." + name)
            )

        channel = grpc.insecure_channel(endpoint)
        self.peer_type = message_type("ReplayPeer")
        self.connect_call = channel.unary_unary(
            "/pegaflow.ReplayRanks/ConnectPeer",
            request_serializer=self.peer_type.SerializeToString,
            response_deserializer=message_type("ReplayConnected").FromString,
        )
        self.batch_type = message_type("ReplayRankBatch")
        self.load_call = channel.unary_unary(
            "/pegaflow.ReplayRanks/Load",
            request_serializer=self.batch_type.SerializeToString,
            response_deserializer=message_type("ReplayRankCounts").FromString,
        )
        self.probe_headers = []
        for ns in layout.namespaces:
            field = self.batch_type()
            field.keys.add(namespace=ns.namespace, prefix=bytes(32))
            self.probe_headers.append(field.SerializeToString()[:-32])
        self.local_members = channel.unary_unary(
            "/pegaflow.ReplayRanks/LocalMembers",
            response_deserializer=message_type("ReplayLocalMembers").FromString,
        )
        self.available_members = channel.unary_unary(
            "/pegaflow.ReplayRanks/AvailableMembers",
            request_serializer=self.batch_type.SerializeToString,
            response_deserializer=message_type("ReplayLocalMembers").FromString,
        )
        self.probe = HybridProbe(channel, message_type)
        self.connected_peers = []
        self.rank_clients = [EngineRpcClient(f"http://{endpoint}") for _ in range(tp)]
        self.workers = ThreadPoolExecutor(max_workers=tp)
        self.layout = layout
        self.tp = tp
        self.slices = [int(ns.page_bytes * scale) for ns in layout.namespaces]
        unit = 1 if OBJECT_BITS == 3 else 512
        if any(
            size < unit or size % unit or size != ns.page_bytes * scale
            for size, ns in zip(self.slices, layout.namespaces)
        ):
            raise ValueError(
                f"scaled layer/rank slot must be a multiple of {unit} bytes"
            )
        self.spans = []
        for ns in layout.namespaces:
            cursor = 0
            spans = []
            for name, logical_bytes in ns.packed_spans or tuple(
                (n, ns.page_bytes) for n in ns.layers
            ):
                size = int(logical_bytes * scale)
                if size != logical_bytes * scale:
                    raise ValueError(f"inexact replay scale for {name}")
                spans.append(struct.pack("<QQ", cursor, size))
                cursor += size
            self.spans.append(b"".join(spans))
        self.region_bytes = max(
            size * len(ns.layers) for ns, size in zip(layout.namespaces, self.slices)
        )
        self.saved = set()
        self.rejected = 0
        self.rank_saves = [[0] * len(self.slices) for _ in range(tp)]

    def local_presence(self, paths):
        # Each key ends in a 32-byte digest. Reuse the protobuf framing for its
        # namespace while preserving byte-for-byte the ordinary repeated field.
        groups = (
            header + header.join(keys)
            for header, keys in zip(self.probe_headers, paths, strict=True)
            if keys
        )
        return self.local_members(
            self.probe_instance + b"".join(groups), timeout=30
        ).present

    def register(self, instance):
        self.probe_instance = self.batch_type(instance_id=instance).SerializeToString()
        for rank, client in enumerate(self.rank_clients):
            roles = [
                dict(ns.role(rank), slice_bytes=size)
                for ns, size in zip(self.layout.namespaces, self.slices, strict=True)
            ]
            client.register_context_v2(
                instance, rank, roles, [(b"", self.region_bytes, "replay")], "direct"
            )

    def connect_peers(self, endpoints):
        for peer in endpoints:
            self.connect_call(self.peer_type(address=peer), timeout=30)
            self.connected_peers.append(peer)

    def save(self, instance, objs):
        objs = list(dict.fromkeys(objs))
        unconfirmed = set()
        for i in range(0, len(objs), SAVE_BATCH):
            part = objs[i : i + SAVE_BATCH]
            entries = [
                (
                    o & ((1 << OBJECT_BITS) - 1),
                    (
                        (
                            self.layout.namespaces[
                                o & ((1 << OBJECT_BITS) - 1)
                            ].namespace,
                            pfx(o >> OBJECT_BITS),
                        ),
                        0,
                        self.spans[o & ((1 << OBJECT_BITS) - 1)],
                    ),
                )
                for o in part
            ]
            futures = []
            for rank, client in enumerate(self.rank_clients):
                writes = []
                for gid, entry in entries:
                    if self.layout.namespaces[gid].roles[rank][1]:
                        writes.append(entry)
                        self.rank_saves[rank][gid] += 1
                if writes:
                    futures.append(
                        (
                            rank,
                            self.workers.submit(
                                client.save_objects, instance, rank, writes
                            ),
                        )
                    )
            for rank, future in futures:
                try:
                    future.result()
                except ValueError as exc:
                    if not str(exc).startswith(
                        "save_objects rejected: Internal error: storage error: pinned pool exhausted while allocating "
                    ):
                        raise
                    self.rejected += 1
                    unconfirmed.update(
                        o
                        for o in part
                        if self.layout.namespaces[o & ((1 << OBJECT_BITS) - 1)].roles[
                            rank
                        ][1]
                    )
        self.saved.update(o for o in objs if o not in unconfirmed)
        return unconfirmed

    def load(self, instance, plans):
        if not plans:
            return 0
        if any(plan.fail for plan in plans):
            raise RuntimeError("connector could not map a leased hit to GPU blocks")
        leases = [
            lease for plan in plans for node, lease in plan.leases if node == self.shard
        ]
        keys = [(i, key) for plan in plans for i, key, _ in plan.blocks]
        request = self.batch_type(instance_id=instance, ranks=self.tp, leases=leases)
        for group, key in keys:
            request.keys.add(
                namespace=self.layout.namespaces[group].namespace, prefix=key
            )
        reply = self.load_call(request, timeout=60)
        if list(reply.objects) != [len(keys)] * self.tp:
            raise RuntimeError(
                f"unexpected per-rank load counts: {list(reply.objects)}"
            )
        return len(keys)


class ShardGroup:
    def __init__(self, nodes):
        self.nodes = nodes
        self.pool = ThreadPoolExecutor(len(nodes))

    def load(self, instance, plans):
        sizes = list(self.pool.map(lambda node: node.load(instance, plans), self.nodes))
        assert len(set(sizes)) == 1
        return sizes[0]

    @property
    def rank_saves(self):
        return [r for node in self.nodes for r in node.rank_saves]

    @property
    def saved(self):
        return set.intersection(*(node.saved for node in self.nodes))

    @property
    def rejected(self):
        return sum(node.rejected for node in self.nodes)

    @property
    def connected_peers(self):
        return [node.connected_peers for node in self.nodes]


class Fleet:
    """One metaserver plus one pegaflow-server per simulated node.

    Every server is bound to a routable address and given the NIC, so a query
    that misses locally fetches from peers over RDMA inside the server, exactly
    as in a deployment. The client only issues the queries.
    """

    def __init__(self, base_port, host, logs, tp, share_cache=True):
        self.share_cache = share_cache
        self.procs = []
        self.meta = None
        self.base_port = base_port
        self.host = host
        self.tp = tp
        self.logs = logs
        self.control_pool = ThreadPoolExecutor(max_workers=8)

    def start(
        self,
        p,
        pool_bytes,
        exe,
        nics,
        meta_port,
        shards,
        pool_devices,
        owner_index,
        residency=None,
        blockwise_alloc=False,
    ):
        meta_exe = exe.replace("pegaflow-server", "pegaflow-metaserver")
        os.makedirs(self.logs, exist_ok=True)
        meta_log = os.path.join(self.logs, "meta.log")
        env = os.environ.copy()
        clock_path = Path(self.logs) / "trace-clock"
        if clock_path.is_file():
            env["PEGAFLOW_TRACE_CLOCK"] = str(clock_path.resolve())
        env.pop("PEGAFLOW_REPLAY_OWNER_INDEX", None)
        env.pop("PEGAFLOW_REPLAY_MLA_RESIDENCY", None)
        if residency is not None:
            env["PEGAFLOW_REPLAY_MLA_RESIDENCY"] = residency.name
        if owner_index is not None:
            env["PEGAFLOW_REPLAY_OWNER_INDEX"] = owner_index.name
        self.meta = subprocess.Popen(
            [
                meta_exe,
                "--addr",
                f"127.0.0.1:{meta_port}",
                "--http-addr",
                f"127.0.0.1:{meta_port + 1000}",
                "--log-level",
                "warn",
            ],
            stdout=open(meta_log, "w"),
            stderr=subprocess.STDOUT,
            env=env,
        )
        deadline = time.monotonic() + 60
        while True:
            self.check_services()
            try:
                with socket.create_connection(("127.0.0.1", meta_port), timeout=0.1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"MetaServer did not start: {meta_log}")
                time.sleep(0.05)
        for i in range(p):
            port = self.base_port + i
            log = os.path.join(self.logs, f"server-{i}.log")
            if pool_devices:
                env["CUDA_VISIBLE_DEVICES"] = pool_devices[i % len(pool_devices)]
            proc = subprocess.Popen(
                [
                    exe,
                    "--addr",
                    f"{self.host}:{port}",
                    "--http-addr",
                    f"127.0.0.1:{port + 1000}",
                    "--pool-size",
                    str(pool_bytes),
                    "--pool-shards",
                    str(shards),
                    *(["--blockwise-alloc"] if blockwise_alloc else []),
                    "--noop-copies",
                    "--disable-numa-affinity",
                    "--enable-prometheus",
                    *(
                        []
                        if not self.share_cache
                        else [
                            "--metaserver-addr",
                            f"http://127.0.0.1:{meta_port}",
                            "--nics",
                            nics,
                        ]
                    ),
                    "--log-level",
                    os.environ.get("SIM_SERVER_LOG_LEVEL", "warn"),
                ],
                stdout=open(log, "w"),
                stderr=subprocess.STDOUT,
                env=env,
            )
            self.procs.append(proc)

    def collect_inflight(self):
        from urllib.request import Request, urlopen

        def collect(node):
            port = self.base_port + node + 1000
            req = Request(f"http://127.0.0.1:{port}/replay/gc", method="POST")
            with urlopen(req, timeout=30) as reply:
                return int(json.load(reply))

        return sum(self.control_pool.map(collect, range(len(self.procs))))

    def drained(self):
        from urllib.request import urlopen

        def check(node):
            port = self.base_port + node + 1000
            with urlopen(
                f"http://127.0.0.1:{port}/replay/drained", timeout=30
            ) as reply:
                if not json.load(reply):
                    return False
            gauges = metrics(port)
            if "error" in gauges or not gauges:
                raise RuntimeError(
                    f"Could not read replay drain gauges on port {port}: {gauges}"
                )
            # A partial object stays resident until a later save or a trace GC tick.
            return not any(
                gauges.get(key, 0)
                for key in ("pegaflow_transfer_lock_active", "pegaflow_backup_role")
            )

        return all(list(self.control_pool.map(check, range(len(self.procs)))))

    def wait_ready(self):
        # Initializing all ranks and pinning large pools takes place before
        # listen(). Check the actual children while waiting for every endpoint.
        pending = set(range(len(self.procs)))
        deadline = time.monotonic() + 900
        while pending:
            self.check_services()
            for node in tuple(pending):
                try:
                    with socket.create_connection(
                        (self.host, self.base_port + node), timeout=0.5
                    ):
                        pending.remove(node)
                except OSError:
                    pass
            if pending and time.monotonic() >= deadline:
                raise RuntimeError(f"servers never listened: {sorted(pending)}")
            if pending:
                time.sleep(0.5)

    def check_services(self):
        for index, process in enumerate([self.meta, *self.procs]):
            if process.poll() is not None:
                name = "meta.log" if index == 0 else f"server-{index - 1}.log"
                raise RuntimeError(
                    f"service exited with status {process.returncode}: {self.logs}/{name}"
                )

    def connect(self, i, instance, layout, scale, schema_path, peer_stride=1):
        """Register one endpoint and connect it to its configured peers."""
        from pegaflow import PegaFlowError

        endpoint = f"{self.host}:{self.base_port + i}"
        deadline = time.monotonic() + 180
        while True:
            try:
                node = Node(endpoint, layout, scale, self.tp, schema_path)
                break
            except PegaFlowError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"server {i} never became reachable") from exc
                time.sleep(0.5)
        node.register(instance)
        # One initiator per unordered pair. Each real handshake completes at
        # both endpoints before the parent permits any worker to replay.
        if self.share_cache:
            node.connect_peers(
                f"{self.host}:{self.base_port + j}"
                for j in range(i + peer_stride, len(self.procs), peer_stride)
            )
        return node

    def close(self):
        self.control_pool.shutdown()
        processes = self.procs + ([self.meta] if self.meta else [])
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class PrefixRouter:
    """Apply the 3P1D proxy's cache-aware policy to chained replay page keys."""

    def __init__(self, replicas, page_tokens):
        self.page_tokens = page_tokens
        self.capacity = 4096 * 640 // page_tokens
        self.trees = [OrderedDict() for _ in range(replicas)]
        self.load = [0] * replicas
        self.why = {"picks": 0, "balance": 0, "cache": 0, "load": 0}

    def pick(self, keys, prompt_tokens, now):
        matches = [
            next((i for i, key in enumerate(keys) if key not in tree), len(keys))
            for tree in self.trees
        ]
        nodes = range(len(self.load))
        least = min(nodes, key=lambda n: (self.load[n], len(self.trees[n]), n))
        best = max(nodes, key=lambda n: (matches[n], -self.load[n], -n))
        low, high = min(self.load), max(self.load)
        if high - low > 2 and high > 1.5 * low:
            node, reason = least, "balance"
        elif matches[best] * self.page_tokens > 0.5 * prompt_tokens:
            node, reason = best, "cache"
        else:
            node, reason = least, "load"
        tree = self.trees[node]
        for key in keys:
            tree[key] = None
            tree.move_to_end(key)
        while len(tree) > self.capacity:
            tree.popitem(last=False)
        self.load[node] += 1
        self.why["picks"] += 1
        self.why[reason] += 1
        return node

    def release(self, node):
        self.load[node] -= 1


# ------------------------------------------------------------------ connector


class ReplayNamespace(layout_mod.NsSpec):
    def keys(self, block_hashes):
        # The replay request supplies one immutable 32-byte digest per full model page
        # for every group. The scheduler only reads this sequence.
        return block_hashes if self.hash_scale == 1 else super().keys(block_hashes)


def make_layout(tp, profile):
    if profile:
        return layout_mod.Layout(
            tuple(
                ReplayNamespace(
                    gid=g["gid"],
                    group=sem.Group(
                        g["kind"], g.get("block_tokens", BT), g.get("window_tokens", 0)
                    ),
                    hash_scale=g.get("hash_scale", 1),
                    layers=tuple(g["layers"]),
                    packed_spans=g.get("packed_spans", ()),
                    namespace=NS[i],
                    page_bytes=g["page_bytes"],
                    num_groups=g["num_groups"],
                    roles=tuple(tuple(v) for v in g["roles"]),
                )
                for i, g in enumerate(profile["groups"])
            )
        )
    if tp != 2:
        raise ValueError(
            "the recorded Qwen3.5 profile is TP2; supply a layout for other models"
        )
    return layout_mod.Layout(
        tuple(
            ReplayNamespace(
                gid=(3 if i == 0 else i - 1),
                group=sem.Group(sem.FULL if i == 0 else sem.CHECKPOINT, BT),
                hash_scale=1,
                layers=tuple(f"l{j}" for j in range(LAYERS)),
                namespace=NS[i],
                page_bytes=OBJ // (tp * LAYERS),
                num_groups=tp,
                roles=tuple((r, True) for r in range(tp)),
            )
            for i in range(4)
        )
    )


class HybridProbe:
    """Issue the two dependent query phases in one RPC on equal-page hybrid layouts."""

    def __init__(self, channel, message_type):
        self.request_type = message_type("ReplayProbe")
        self.call = channel.unary_unary(
            "/pegaflow.ReplayRanks/Probe",
            request_serializer=self.request_type.SerializeToString,
            response_deserializer=message_type("ReplayAnswers").FromString,
        )
        self.series_type = message_type("ReplayProbes")
        self.namespaces = NS
        self.series_call = channel.unary_unary(
            "/pegaflow.ReplayRanks/ProbeUntilHit",
            request_serializer=self.series_type.SerializeToString,
            response_deserializer=message_type("ReplayResults").FromString,
        )


class Rpc:
    """EngineRpcClient as the connector expects it (query/release/refresh)."""

    def __init__(self, cli, refresh=True, probe=None):
        self.cli = cli
        self.refresh = refresh
        self.probe = probe
        self.lookup_signals = self.refreshes = 0
        self.refresh_sample = []

    def query_object(self, instance, keys, prefix, qid=""):
        return self.cli.query_object(instance, keys, prefix, qid)

    def release(self, lease):
        self.cli.release(lease)

    def refresh_prefix(self, instance, full, ck, win, keep_step, *more, **kw):
        if not self.refresh:
            return  # the base deployment's connector had no refresh_prefix
        self.cli.refresh_prefix(instance, full, ck, win, keep_step, *more, **kw)
        self.refreshes += 1
        if len(more) >= 2 and more[1]:
            self.lookup_signals += 1
        if len(self.refresh_sample) < 3:
            self.refresh_sample.append((len(full), len(ck), keep_step))


class Req:
    """The fields connector_v2 reads off a vLLM request."""

    __slots__ = (
        "request_id",
        "num_tokens",
        "num_prompt_tokens",
        "block_hashes",
        "shared_prefix_boundary",
        "skip_reading_prefix_cache",
    )

    def __init__(self, rid, num_tokens, hashes):
        self.request_id = rid
        self.num_tokens = self.num_prompt_tokens = num_tokens
        self.block_hashes = hashes
        self.shared_prefix_boundary = 0
        self.skip_reading_prefix_cache = False


def lookup(conn, req, local, tries=60000):
    """Consume the ordered probe and its connector-visible prefetch wait."""
    for poll in range(tries):
        hit, _ = conn.get_num_new_matched_tokens(req, local)
        if conn.error is not None:
            raise RuntimeError("ordered probe failed") from conn.error
        if hit is not None:
            return hit, poll != 0
    raise RuntimeError(f"lookup stayed loading for {req.request_id}")


# ------------------------------------------------------------------- driver


def main():
    with ExitStack() as resources:
        run(resources)


def run(resources):
    global BT, HB, NS, OBJECT_BITS
    started = time.monotonic()
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("log")
    ap.add_argument(
        "--write-reference",
        type=Path,
        help="also write the four-capacity pooled MIN bound",
    )
    ap.add_argument(
        "--layout", required=True, help="model geometry from kimi_layout.py"
    )
    ap.add_argument("--pool-shards", type=int, default=1)
    ap.add_argument(
        "--blockwise-alloc",
        action="store_true",
        help="give each saved block independent storage",
    )
    ap.add_argument(
        "--pool-devices",
        nargs="+",
        help="physical CUDA devices for mapped host pools "
        "on no-op servers with logical rank registration",
    )
    ap.add_argument("--pool-gib", type=float, default=500)
    ap.add_argument(
        "--disable-gpu-prefix-read",
        action="store_true",
        help="skip native cross-request GPU prefix lookup while retaining active KV and external loads",
    )
    ap.add_argument("--gpu", type=int, default=800)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument(
        "--tp",
        type=int,
        help="tensor-parallel KV shards per node (defaults to the model layout)",
    )
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=8192, help="prefill chunk tokens")
    ap.add_argument(
        "--scale",
        type=float,
        default=1 / 64,
        help="object and pool bytes are multiplied by this",
    )
    ap.add_argument(
        "--exe",
        default="../descriptor-build/hybrid-prefix-eviction/pegaflow-server",
        help="server binary; needs refresh_prefix (the policy tree)",
    )
    ap.add_argument("--base-port", type=int, default=51000)
    ap.add_argument("--instance", default="sim")
    ap.add_argument("--host", default="10.121.196.3")
    ap.add_argument("--nics", default="mlx5_bond_0")
    ap.add_argument("--meta-port", type=int, default=50560)
    ap.add_argument("--dump", default="", help="per-request lb/rb dump for diffing")
    ap.add_argument(
        "--producer-clock",
        help="proxy and decode timing summary for a recorded NIXL run",
    )
    ap.add_argument(
        "--recorded-routes", help="JSON with real proxy node and P-side timings"
    )
    ap.add_argument(
        "--server-logs", required=True, help="directory for this run’s server logs"
    )
    ap.add_argument(
        "--fin",
        default="",
        help="json rid -> P-side prefill-done time (drive clock); default t1",
    )
    ap.add_argument("--warm", type=float, default=0.1)
    ap.add_argument("--servers-per-replica", type=int, choices=(1, 2), default=1)
    ap.add_argument("--policy", choices=["base", "stride"], default="base")
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.15,
        help="stride policy: connector eviction_alpha",
    )
    a = ap.parse_args()
    if a.write_reference and a.warm:
        ap.error(
            "the trace upper bound requires the full measurement window (--warm 0)"
        )

    profile = json.loads(Path(a.layout).read_text())
    pro = bool(profile.get("group_block_tokens"))
    if pro:
        from k31_layout import connector_profile

        try:
            profile, native_config = connector_profile(
                profile,
                Path(a.layout).resolve().parent,
                dcp=int(os.environ.get("REPLAY_DCP", profile["dcp"])),
            )
        except layout_mod.Unsupported as exc:
            ap.error(f"{profile['model']} connector registration: {exc}")
    elif profile["model"] == "moonshotai/Kimi-K3":
        from k31_layout import k3_connector_profile

        profile, native_config = k3_connector_profile(
            profile, Path(a.layout).resolve().parent, a.gpu
        )
    else:
        ap.error("a native Kimi K3 or K3.1-Pro model profile is required")
    if a.tp is None:
        a.tp = profile["tp"]
    if a.p == 8 and (
        a.tp != 8
        or profile["model"] not in ("moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro")
    ):
        ap.error("8P replay requires a Kimi TP8 layout")
    kinds = [sem.FULL] + [sem.CHECKPOINT] * 3 + ([sem.WINDOW] if pro else [])
    if a.tp != profile["tp"] or [g["kind"] for g in profile["groups"]] != kinds:
        ap.error("profile and TP or hybrid namespace geometry disagree")
    if not pro and any(g.get("hash_scale", 1) != 1 for g in profile["groups"]):
        ap.error(
            "the replay probe requires equal token spans for full pages and checkpoints"
        )
    BT = profile["block_tokens"]
    HB = BT // 64
    if pro:
        OBJECT_BITS = 3
        NS = [bytes([0x40 + i]) * 32 for i in range(len(kinds))]
        if (
            a.scale != 1 / 512
            or os.environ.get("PEGAFLOW_REPLAY_BYTE_DIVISOR") != "512"
        ):
            ap.error(
                "Pro replay requires the byte-exact 1/512 replay binary and capacity scale"
            )
        if a.write_reference:
            ap.error(
                "the historical equal-page oracle cannot score a multi-span layout"
            )
    layout = make_layout(a.tp, profile)
    full = layout.namespaces[0]
    object_bytes = full.page_bytes * len(full.layers) * full.num_groups
    if a.chunk < BT or a.gpu < 2:
        ap.error("chunk must fit a page and the GPU pool must have usable blocks")
    pool_bytes = int(a.pool_gib * 2**30 * a.scale)
    logs = Path(a.server_logs)
    logs.mkdir(parents=True, exist_ok=True)
    from multiprocessing.shared_memory import SharedMemory

    owner_index = SharedMemory(create=True, size=4 * ((1 << 20) + 4))
    resources.callback(owner_index.unlink)
    resources.callback(owner_index.close)
    residency = SharedMemory(create=True, size=owner_index.size)
    resources.callback(residency.unlink)
    resources.callback(residency.close)
    # Time-based eviction policies read the dispatch clock shared by the fleet.
    clock_file = resources.enter_context((logs / "trace-clock").open("w+b"))
    clock_file.truncate(8)
    trace_clock = resources.enter_context(mmap.mmap(clock_file.fileno(), 8))
    split = a.servers_per_replica > 1
    if split and (a.tp != 8 or not pro):
        ap.error(
            "two-server placement requires the recorded K3.1-Pro TP8 shard namespaces"
        )
    fleet = Fleet(
        a.base_port,
        a.host,
        a.server_logs,
        a.tp // a.servers_per_replica,
        share_cache=a.p > 1,
    )
    resources.callback(fleet.close)
    ingress = json.loads(Path(__file__).with_name("ingress.json").read_text())
    copy_rate = ingress["calibration_page_bytes"] / ingress["seconds_per_external_page"]
    # The replay server accounts each physical byte as 512 bytes on its timed copy lane.
    os.environ["REPLAY_D2H_BYTES_PER_SECOND"] = str(
        copy_rate * a.scale * 512 * CLOCK_RATE
    )

    def start_servers():
        # Serialize mapped pool initialization, while every arm can parse
        # its trace, calculate routes and import vLLM independently.
        with (logs.parent / ".fleet-start.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fleet.start(
                a.servers_per_replica * a.p,
                pool_bytes,
                a.exe,
                a.nics,
                a.meta_port,
                a.pool_shards,
                a.pool_devices,
                owner_index,
                residency,
                a.blockwise_alloc,
            )
            fleet.wait_ready()

    startup = resources.enter_context(ThreadPoolExecutor(max_workers=1))
    servers_ready = startup.submit(start_servers)
    work = {}
    with open(a.work) as source:
        for w in map(json.loads, source):
            if w.get("page_tokens") != BT:
                ap.error("input hash page size differs from model layout")
            work[w["si"]] = w
    with open(a.log) as drive:
        rows = list(map(json.loads, drive))
    reqs = [r for r in rows if "si" in r]

    def rid(row):
        return f"{row['si']}/{row['sid']}/{row['j']}"

    recorded = (
        json.loads(Path(a.recorded_routes).read_text()) if a.recorded_routes else {}
    )
    clocks = json.loads(Path(a.producer_clock).read_text()) if a.producer_clock else {}
    if recorded:
        if set(recorded) != {rid(r) for r in reqs}:
            ap.error("recorded routes must cover exactly the drive requests")
        for row in reqs:
            route = recorded[rid(row)]
            # NIXL prefill processes all but the final input token. This length
            # also bounds the block hashes and every save/lookup decision.
            row["prompt"] -= 1
            row["t0"] = route["start"] + clocks.get("p_ingress", 0)
            row["prefill_done"] = max(
                row["t0"], route["end"] - clocks.get("p_egress", 0)
            )
            row["release"] = max(
                row["prefill_done"], route["decode_end"] - clocks.get("d_forward", 0)
            )
    reqs.sort(key=lambda r: r["t0"])
    fin = json.loads(Path(a.fin).read_text()) if a.fin else {}
    router = PrefixRouter(a.p, BT)
    kmemo = {}
    for r in reqs:
        kk = (r["si"], r["sid"])
        if kk in kmemo:
            continue
        w = work[r["si"]]
        base = 0 if w.get("global_page_hashes") else r["si"] << 32
        kmemo[kk] = {
            q[2]: (
                q[3]
                if w.get("compact") and base == 0
                else [base + x for x in q[3]]
                if w.get("compact")
                else [base + q[3][HB * i + HB - 1] for i in range(len(q[3]) // HB)]
            )
            for q in w["reqs"]
            if q[1] == r["sid"]
        }

    page_keys = []
    for r in reqs:
        keys = kmemo[(r["si"], r["sid"])][r["j"]]
        count = r["prompt"] // BT
        page_keys.append(keys if len(keys) == count else keys[:count])
    del kmemo, work
    keys_of = page_keys.__getitem__

    full_span = full.group.block_tokens
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    reserved_states = sum(
        MambaManager.max_allocated_blocks_per_request(
            group.manager_config, group.block_size, False, None
        )
        for group in native_config.kv_cache_groups
        if group.manager_cls is MambaManager
    )
    oversized = {
        n
        for n, row in enumerate(reqs)
        if (row["prompt"] + full_span - 1) // full_span + reserved_states > a.gpu - 1
    }
    overlength = {n for n, row in enumerate(reqs) if row["prompt"] >= a.max_model_len}
    oversized -= overlength
    node_of = [0] * len(reqs)
    ends = [row.get("prefill_done", fin.get(rid(row), row["t1"])) for row in reqs]
    if recorded:
        node_of = [recorded[rid(row)]["p"] for row in reqs]
    elif a.p > 1:
        inflight = []
        for at, n in Turns(reqs, a.log).projected_arrivals(reqs):
            while inflight and inflight[0][0] <= at:
                router.release(heapq.heappop(inflight)[1])
            r = reqs[n]
            node_of[n] = router.pick(keys_of(n), r["prompt"], at)
            heapq.heappush(inflight, (at + max(0, ends[n] - r["t0"]), node_of[n]))

    route_digest = hashlib.sha256()
    for n, row in enumerate(reqs):
        route_digest.update(
            struct.pack(
                "<5q", row["si"], row["sid"], row["j"], row["prompt"], node_of[n]
            )
        )
    from native_engine import Replica
    from pro_scheduler import ProScheduler

    servers_ready.result()
    startup.shutdown()
    if struct.unpack_from("=I", residency.buf)[0] != 0x50464731:
        raise RuntimeError("MetaServer did not initialize MLA residency")
    atomic_store = getattr(ctypes.CDLL("libatomic.so.1"), "__atomic_store_8")
    atomic_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    atomic_store.restype = None
    clock_address = ctypes.addressof(ctypes.c_char.from_buffer(trace_clock))

    shard_layouts = [layout]
    if split:
        records = json.loads(Path(__file__).with_name("namespaces.json").read_text())
        shard_layouts = []
        for j in range(a.servers_per_replica):
            shard = layout.for_node(j, fleet.tp)
            specs = records[str(j)]
            assert [ns.gid for ns in shard.namespaces] == [rec["gid"] for rec in specs]
            shard_layouts.append(
                replace(
                    shard,
                    namespaces=tuple(
                        replace(ns, namespace=bytes.fromhex(rec["digest"]))
                        for ns, rec in zip(shard.namespaces, specs, strict=True)
                    ),
                )
            )

    replicas = []
    schema = Path(a.exe).with_name("engine.desc")
    for i in range(a.p):
        nodes = []
        for j, shard in enumerate(shard_layouts):
            node = fleet.connect(
                i * len(shard_layouts) + j,
                a.instance,
                shard,
                a.scale,
                schema,
                peer_stride=len(shard_layouts),
            )
            node.shard = j
            nodes.append(node)
        rpcs = [Rpc(node.cli, a.policy == "stride", node.probe) for node in nodes]
        conn = ProScheduler(
            nodes, rpcs, a.instance, a.alpha, share_cache=fleet.share_cache
        )
        server = ShardGroup(nodes) if len(nodes) > 1 else nodes[0]
        replicas.append(
            Replica(i, a, profile, native_config, conn, server, nodes, copy_rate)
        )

    def take_snapshot(label, timestamp):
        from urllib.request import urlopen

        def read_node(i):
            with urlopen(
                f"http://127.0.0.1:{a.base_port + 1000 + i}/replay/resident", timeout=30
            ) as resp:
                blob = resp.read()
            _, count = struct.unpack_from("<QQ", blob)
            if len(blob) != 16 + 9 * count:
                raise ValueError("incomplete resident snapshot")
            (logs / f"resident-{label}-p{i}.bin").write_bytes(blob)

        with ThreadPoolExecutor(max_workers=len(fleet.procs)) as pool:
            list(pool.map(read_node, range(len(fleet.procs))))
        (logs / f"resident-{label}.clock").write_text(str(timestamp))

    rejected_inputs = dict.fromkeys(oversized, "exceeds_gpu_capacity")
    rejected_inputs.update(dict.fromkeys(overlength, "exceeds_model_length"))
    turns = Turns(reqs, a.log)
    incoming = []
    responses = []

    def dispatch(at, n):
        heapq.heappush(
            incoming, (at + reqs[n]["prompt"] * ingress["seconds_per_input_token"], n)
        )

    for at, n in turns.initial:
        dispatch(at, n)
    ready = last_progress = time.monotonic()
    clock = ReplayClock(ready)

    def set_time(value):
        atomic_store(clock_address, round(value * 1e6), 3)

    cuts = deque((360, 600, 840) if a.p > 1 else ())
    now = 0.0
    while True:
        next_at = min(
            [q[0][0] for q in (incoming, responses) if q]
            + [r.jobs[0].end for r in replicas if r.jobs],
            default=float("inf"),
        )
        if next_at == float("inf"):
            break
        now = min(next_at, cuts[0]) if cuts else next_at
        clock.wait(now, replicas, fleet.drained)
        clock.publish(now, set_time, fleet.collect_inflight)
        if cuts and now == cuts[0]:
            take_snapshot(str(cuts.popleft()), now)
        if time.monotonic() - last_progress >= 30:
            fleet.check_services()
            print(
                f"replay clock {now:.1f}, responses {len(turns.finished)}/{len(reqs)}",
                file=sys.stderr,
                flush=True,
            )
            last_progress = time.monotonic()
        active = set()
        for replica in replicas:
            if not replica.jobs or replica.jobs[0].end > now:
                continue
            active.add(replica.index)
            for n in replica.complete(now):
                # Optional trace decode tail follows the modeled prefill completion.
                end = max(now, reqs[n].get("release", now)) + max(
                    0.0, reqs[n]["t1"] - ends[n]
                )
                heapq.heappush(responses, (end, n))
        while responses and responses[0][0] <= now:
            at, n = heapq.heappop(responses)
            replicas[node_of[n]].dump[n]["response_end"] = at
            for child_at, child in turns.complete(n, at):
                dispatch(child_at, child)
        while incoming and incoming[0][0] <= now:
            at, n = heapq.heappop(incoming)
            status = rejected_inputs.get(n)
            replicas[node_of[n]].admit(n, at, reqs[n], keys_of(n), status)
            if status:
                heapq.heappush(responses, (at, n))
            else:
                active.add(node_of[n])
        for i in sorted(active):
            replicas[i].schedule(now)
    turns.verify()
    stats, saved_total, rejected, connstats = [], [], [], []
    for r in replicas:
        r.finish()
        conn, srv = r.conn, r.server
        st = r.stats
        st.update(
            virtual_end=max(
                (row["response_end"] for row in r.dump.values()), default=0.0
            ),
            probe_batches=conn.series,
            probes_executed=conn.executed,
            released_misses=conn.released_misses,
            demand=conn.demand,
            endpoint_comparisons=conn.comparisons,
            endpoint_mismatches=conn.mismatches,
            keep_step=conn.keep_step,
            metadata_probes=conn.metadata_probes,
            max_checkpoint_query=conn.max_checkpoint_query,
            stale_endpoints=conn.stale_endpoints,
            shard_rejected=[v.rejected for v in r.nodes],
            rank_saves=srv.rank_saves,
            lookup_signals=sum(rpc.lookup_signals for rpc in conn.rpcs),
            refresh_rpcs=sum(rpc.refreshes for rpc in conn.rpcs),
            connected_peers=srv.connected_peers,
        )
        if a.dump:
            with open(f"{a.dump}.{r.index}", "w") as output:
                for row in r.dump.values():
                    print(json.dumps(row), file=output)
        stats.append(st)
        saved_total.append(len(srv.saved))
        rejected.append(srv.rejected)
        connstats.append(conn.take_stats())
    warm_n = int(len(reqs) * a.warm)
    scored = [row for r in replicas for n, row in r.dump.items() if n >= warm_n]
    tot = sum(row["prompt"] for row in scored)
    loc = sum(row["lb"] * BT for row in scored)
    ext = sum((row["rb"] - row["lb"]) * BT for row in scored)
    refreshes = sum(st["refresh_rpcs"] for st in stats)
    refresh_sample = next(
        (
            rpc.refresh_sample
            for r in replicas
            for rpc in r.conn.rpcs
            if rpc.refresh_sample
        ),
        [],
    )
    drained = time.monotonic()
    fleet.check_services()
    if a.p > 1:
        for cut in cuts:
            take_snapshot(str(cut), cut)
        take_snapshot("final", None)
    gauges = [metrics(a.base_port + i + 1000) for i in range(len(fleet.procs))]
    check_transport(gauges, [node.rejected for r in replicas for node in r.nodes])
    for gauge, rpc in zip(
        gauges, (rpc for r in replicas for rpc in r.conn.rpcs), strict=True
    ):
        if gauge.get("refresh_prefix_rpc_ok", 0) != rpc.refreshes:
            raise RuntimeError("server and connector disagree on refresh RPC count")
    magic, asked, empty, pruned = struct.unpack_from("=4I", owner_index.buf)
    if magic != 0x50464731:
        raise RuntimeError("owner index was not used by the replay fleet")
    index_stats = dict(queries=asked, empty_queries=empty, pruned_hashes=pruned)
    if a.write_reference:
        from offline_reference import references

        reference = references(
            reqs,
            keys_of,
            BT,
            object_bytes,
            a.p,
            a.gpu,
            (250, 500, 1000, 1840),
            gpu_prefix_read=not a.disable_gpu_prefix_read,
        )
        a.write_reference.write_text(
            json.dumps(
                dict(
                    reference=reference,
                    route_sha256=route_digest.hexdigest(),
                    gpu_blocks=a.gpu,
                    gpu_prefix_read=not a.disable_gpu_prefix_read,
                    requests=len(reqs),
                    prompt_tok=tot,
                )
            )
            + "\n"
        )
    print(
        json.dumps(
            dict(
                alpha=a.alpha,
                route="recorded" if recorded else "3p1d-prefix-pages",
                split=split,
                route_why=router.why,
                route_sha256=route_digest.hexdigest(),
                gpu=a.gpu,
                gpu_prefix_read=not a.disable_gpu_prefix_read,
                local_tokens=loc,
                external_tokens=ext,
                policy=a.policy,
                tp=a.tp,
                dcp=profile.get("dcp"),
                replay_vllm=profile.get("replay_vllm"),
                group_block_tokens=profile.get("group_block_tokens"),
                gpu_kv_bytes_per_rank=profile.get("gpu_kv_bytes_per_rank"),
                pool_gib=a.pool_gib,
                scale=a.scale,
                pool_shards=a.pool_shards,
                pool_devices=a.pool_devices,
                blockwise_alloc=a.blockwise_alloc,
                rdma_byte_divisor=int(
                    os.environ.get("PEGAFLOW_REPLAY_BYTE_DIVISOR", "1")
                ),
                p=a.p,
                chunk=a.chunk,
                max_num_seqs=a.max_num_seqs,
                requests=len(reqs),
                exceeds_gpu_capacity=len(oversized),
                exceeds_model_length=len(overlength),
                prompt_tok=tot,
                local_pct=round(100 * loc / tot, 2),
                ext_pct=round(100 * ext / tot, 2),
                total_pct=round(100 * (loc + ext) / tot, 2),
                model=profile.get("model", "Qwen3.5-4B"),
                page_tokens=BT,
                object_bytes=[
                    ns.page_bytes * len(ns.layers) * ns.num_groups
                    for ns in layout.namespaces
                ],
                scheduler="vllm.AsyncScheduler",
                max_model_len=a.max_model_len,
                servers_per_replica=a.servers_per_replica,
                owner_index=index_stats,
                startup_seconds=ready - started,
                replay_seconds=drained - ready,
                clock=CLOCK,
                skipped_idle_seconds=clock.skipped_seconds,
                per_node=stats,
                saved_total=saved_total,
                rejected=rejected,
                save_rejection_reason="pinned_pool_exhausted",
                connector=connstats,
                refreshes=refreshes,
                refresh_sample=refresh_sample,
                gauges=gauges,
            )
        )
    )


if __name__ == "__main__":
    main()
