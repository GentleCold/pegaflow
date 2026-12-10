#!/usr/bin/env python3
"""Replay requests through the connector V2 scheduler and PegaFlow server.

The KV payloads are synthetic. Route selection uses recorded proxy decisions
for real-run comparisons and the 3P1D prefix-aware rule for traces without decisions.
Use the base policy for no refresh hints and stride for fixed-interval hints.
"""

from __future__ import annotations

import argparse
import fcntl
import heapq
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import random
import socket
import struct
import sys
import subprocess
import tempfile
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from dataclasses import replace

from pegaflow.connector_v2 import layout as layout_mod
from pegaflow.connector_v2 import semantics as sem
from transport_audit import check_transport
from turns import Turns

BT = 640
HB = BT // 64
OBJ = 20 * 2**20
GROUPS = (1, 2, 3)
OBJECT_BITS = 2


def o0(k):
    return k << OBJECT_BITS


def ock(k, group):
    return (k << OBJECT_BITS) | group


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


def offer_slot(key, size):
    # A collision can only force another real probe. A byte changes once,
    # from zero to one, so concurrent writers cannot erase another offer.
    return (key ^ (key >> 32) * 2654435761) % size


def can_reuse_probe(completed, local, junction, keys, length, offered, absent_mla):
    if completed is None or completed[0] != local:
        return False
    if completed[1] or local >= min(len(keys), (length - 1) // BT):
        return True
    # A terminal miss holds no lease. Another P can save the prefix while
    # the modeled prefetch is waiting, even at an unchanged GPU boundary.
    key = keys[local]
    return junction <= local * BT and (
        (offered is not None and not offered[offer_slot(key, len(offered))])
        or (absent_mla is not None and absent_mla(key))
    )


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
        self.local_members = channel.unary_unary(
            "/pegaflow.ReplayRanks/LocalMembers",
            request_serializer=self.batch_type.SerializeToString,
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
            for name, logical_bytes in (
                ns.packed_spans if os.getenv("REPLAY_SPLIT") == "1" else ()
            ) or tuple((n, ns.page_bytes) for n in ns.layers):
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

    def register(self, instance):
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

    def save(self, instance, objs):
        return set.union(
            *self.pool.map(lambda node: node.save(instance, objs), self.nodes)
        )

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

    def __init__(self, base_port, host, logs, tp):
        self.procs = []
        self.meta = None
        self.base_port = base_port
        self.host = host
        self.tp = tp
        self.logs = logs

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
                        if os.environ.get("REPLAY_LOCAL_SERVERS") == "1"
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

    def connect(self, i, instance, layout, scale, schema_path):
        """Each worker opens its own gRPC channels after the fork."""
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
        if os.environ.get("REPLAY_LOCAL_SERVERS") != "1":
            node.connect_peers(
                f"{self.host}:{self.base_port + j}"
                for j in range(i + 1, len(self.procs))
            )
        return node

    def close(self):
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


class Router:
    """llm-d EPP prefill profile as the kimi-k28 deployment ran it (historical diagnostics). Workload filter (waiting <= 20), concurrency
    detector (in flight <= 25) and a compute-token burst filter (20 s) pick the
    candidates; the winner maximises compute-token cost x1 + cache-hit-ratio
    x10 + active-request x10, ties broken by a seeded draw. The hit ratio comes
    from a per-P approximate prefix index (LRU 65,536 x 64 tokens, match capped
    at 131,072 tokens) recorded at dispatch."""

    MAX_COMPUTE = 1_500_000
    BURST_W = 20.0
    CURVE = ((0, 0.0), (32768, 0.01), (921600, 0.9), (1048576, 1.0))
    W_CT, W_CHR, W_AR = 1.0, 10.0, 10.0
    MAX_WAITING = 20
    MAX_CONC = 25

    def __init__(self, p, seed=0):
        self.p = p
        self.IDX_CAP = 65536 * 64 // BT
        self.MAX_MATCH = 131072 // BT
        self.idx = [OrderedDict() for _ in range(p)]
        self.inflight = [0] * p
        self.win = [deque() for _ in range(p)]  # (dispatch time, compute tokens)
        self.sus = [0.0] * p
        self.bur = [0.0] * p
        self.rng = random.Random(seed)
        self.why = {"filtered_all": 0, "picks": 0}

    @staticmethod
    def _curve(tok):
        if tok <= 0:
            return 0.0
        for (t0, s0), (t1, s1) in zip(Router.CURVE, Router.CURVE[1:]):
            if tok <= t1:
                return s0 + (tok - t0) / (t1 - t0) * (s1 - s0)
        return 1.0

    def _expire(self, n, now):
        w = self.win[n]
        while w and w[0][0] <= now - 60.0:
            self.sus[n] -= w.popleft()[1]
        b = 0.0
        for t, x in reversed(w):
            if t <= now - self.BURST_W:
                break
            b += x
        self.bur[n] = b

    def _match(self, n, keys):
        idx, m = self.idx[n], 0
        for k in keys[: self.MAX_MATCH]:
            if k not in idx:
                break
            m += 1
        return m

    def pick(self, keys, n_tok, now):
        h = [min(n_tok, self._match(n, keys) * BT) for n in range(self.p)]
        H = max(h)
        for n in range(self.p):
            self._expire(n, now)
        burst_cap = self.MAX_COMPUTE * self.BURST_W / 60.0
        cand = [
            n
            for n in range(self.p)
            if max(0, self.inflight[n] - 1) <= self.MAX_WAITING
            and self.inflight[n] <= self.MAX_CONC
            and self.bur[n] <= burst_cap
        ]
        if not cand:
            self.why["filtered_all"] += 1
            cand = list(range(self.p))
        mc = max(self.inflight[n] for n in cand)
        best, bs, cost = [], -1.0, {}
        for n in cand:
            ct = (n_tok - max(H, h[n])) + (H - h[n]) / 10
            cost[n] = ct
            s_ct = max(0.0, 1 - (self.sus[n] + ct) / self.MAX_COMPUTE)
            c = self.inflight[n]
            s_ar = 1.0 if c <= 0 else (mc - c) / mc
            s = self.W_CT * s_ct + self.W_CHR * self._curve(h[n]) + self.W_AR * s_ar
            if s > bs + 1e-12:
                best, bs = [n], s
            elif abs(s - bs) <= 1e-12:
                best.append(n)
        n = self.rng.choice(best)
        idx = self.idx[n]
        for k in keys[: self.MAX_MATCH]:
            if k in idx:
                idx.move_to_end(k)
            else:
                idx[k] = None
        while len(idx) > self.IDX_CAP:
            idx.popitem(last=False)
        self.win[n].append((now, cost[n]))
        self.sus[n] += cost[n]
        self.inflight[n] += 1
        self.why["picks"] += 1
        return n

    def release(self, i):
        self.inflight[i] -= 1


# ------------------------------------------------------------------ connector


class ReplayNamespace(layout_mod.NsSpec):
    def keys(self, block_hashes):
        # NativeGpu supplies one immutable 32-byte digest per full model page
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


def obj_of(i, key):
    """(namespace index, object prefix) -> the sim's object id."""
    k = int.from_bytes(key[:8], "little")
    return o0(k) if i == 0 else ock(k, i)


def lookup(conn, req, local, tries=60000):
    """Consume the ordered probe and its connector-visible prefetch wait."""
    for poll in range(tries):
        hit, _ = conn.get_num_new_matched_tokens(req, local)
        if conn.error is not None:
            raise RuntimeError("ordered probe failed") from conn.error
        if hit is not None:
            return hit, poll != 0
    raise RuntimeError(f"lookup stayed loading for {req.request_id}")


def resume_probe(conn, req, local, cached_tokens):
    if not cached_tokens:
        return 0, False
    # The connector's leased-hit return preserves the latest GPU junction.
    # Forwarding the earlier MLA junction again adds a KDA save boundary.
    result = lookup(conn, req, local)
    if result != (cached_tokens, False):
        raise RuntimeError(
            "leased prefetch changed while resuming at the same GPU boundary"
        )
    return result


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
    ap.add_argument("--layout", help="model geometry from kimi_layout.py")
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
    ap.add_argument("--timing-profile", help="measured prefetch and load timing JSON")
    ap.add_argument("--policy", choices=["base", "stride"], default="base")
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.15,
        help="stride policy: connector eviction_alpha",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=0.05,
        help="simulated seconds per lockstep round across nodes; "
        "0 = exact global order",
    )
    a = ap.parse_args()
    if a.write_reference and a.warm:
        ap.error(
            "the trace upper bound requires the full measurement window (--warm 0)"
        )

    profile = json.load(open(a.layout)) if a.layout else None
    pro = bool(profile and profile.get("group_block_tokens"))
    native_config = None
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
    elif profile and profile["model"] == "moonshotai/Kimi-K3":
        from k31_layout import k3_connector_profile

        profile, native_config = k3_connector_profile(
            profile, Path(a.layout).resolve().parent, a.gpu
        )
    if a.tp is None:
        a.tp = profile["tp"] if profile else 2
    if a.p == 8 and (
        a.tp != 8
        or not profile
        or profile["model"] not in ("moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro")
    ):
        ap.error("8P replay requires a Kimi TP8 layout")
    if profile:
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
    split = os.environ.get("REPLAY_SPLIT") == "1"
    fleet = Fleet(a.base_port, a.host, a.server_logs, 4 if split else a.tp)
    resources.callback(fleet.close)
    if split:
        page = layout.namespaces[0]
        io = json.loads(Path(__file__).with_name("ingress.json").read_text())
        os.environ["REPLAY_D2H_BYTES_PER_SECOND"] = str(
            page.page_bytes * len(page.layers) / io["seconds_per_external_page"]
        )

    def start_servers():
        # Serialize mapped pool initialization, while every arm can parse
        # its trace, calculate routes and import vLLM independently.
        with (logs.parent / ".fleet-start.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fleet.start(
                2 if split else a.p,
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
    for line in open(a.work):
        w = json.loads(line)
        if profile and w.get("page_tokens") != BT:
            ap.error("input hash page size differs from model layout")
        work[w["si"]] = w
    rows = [json.loads(x) for x in open(a.log)]
    reqs = [r for r in rows if "si" in r]

    def rid(row):
        return f"{row['si']}/{row['sid']}/{row['j']}"

    recorded = json.load(open(a.recorded_routes)) if a.recorded_routes else {}
    clocks = json.load(open(a.producer_clock)) if a.producer_clock else {}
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
    if split:
        ingress_profile = json.loads(
            Path(__file__).with_name("ingress.json").read_text()
        )
    fin = json.load(open(a.fin)) if a.fin else {}
    timing = json.load(open(a.timing_profile)) if a.timing_profile else None
    router = PrefixRouter(a.p, BT)
    # Nodes only share state through the servers, so each P node keeps its
    # own event heap and own connector. The global order still matters
    # (a query at node A must not see a save that happens later at node B),
    # so the heaps advance in lockstep over simulated time windows: every
    # node drains the events of one window, then all wait for the others.
    # A window only widens the cross-node race by its length.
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

    def rid_of(n):
        r = reqs[n]
        return "%d/%d/%d" % (r["si"], r["sid"], r["j"])

    full_span = full.group.block_tokens if pro else BT
    reserved_states = 2 * len(GROUPS)
    if native_config is not None:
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
    node_of = [0] * len(reqs)
    ends = [
        row.get("prefill_done", fin.get(rid_of(n), row["t1"]))
        for n, row in enumerate(reqs)
    ]
    if recorded:
        node_of = [recorded[rid_of(n)]["p"] for n in range(len(reqs))]
    elif not split:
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
    from native_gpu import NativeGpu

    servers_ready.result()
    startup.shutdown()  # Join the startup thread before forking the P workers.
    import ctypes

    if struct.unpack_from("=I", residency.buf)[0] != 0x50464731:
        raise RuntimeError("MetaServer did not initialize MLA residency")
    atomic_store = getattr(ctypes.CDLL("libatomic.so.1"), "__atomic_store_8")
    atomic_store.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    atomic_store.restype = None
    clock_address = ctypes.addressof(ctypes.c_char.from_buffer(trace_clock))
    atomic_read = getattr(ctypes.CDLL("libatomic.so.1"), "__atomic_load_4")
    atomic_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
    atomic_read.restype = ctypes.c_uint32
    start_address = ctypes.addressof(ctypes.c_char.from_buffer(residency.buf)) + 16
    slots = residency.size // 4 - 4

    # GCC libatomic __ATOMIC_ACQUIRE pairs with the Rust bucket updates.
    acquire = 2

    def absent_mla(key):
        return atomic_read(start_address + 4 * offer_slot(key, slots), acquire) == 0

    res_dir = tempfile.mkdtemp(prefix=".workers-", dir=a.server_logs)
    try:
        warm_n = int(len(reqs) * a.warm)
        turns = Turns(reqs, a.log)
        heaps = [[] for _ in range(a.p)]
        for at, n in turns.initial:
            if not split:
                heapq.heappush(heaps[node_of[n]], (at, 6, n))

        INF = float("inf")
        ctx = mp.get_context("fork")
        offered = ctx.RawArray("B", 1 << 22)
        # Each worker publishes completed forwards. A trace burst can drain
        # many overdue batches at one virtual timestamp.
        forward_progress = ctx.Array("Q", a.p)

        def node_main(i, channel):
            node = i
            schema = Path(a.exe).with_name("engine.desc")
            from pro_scheduler import ProScheduler

            def local_layout(j):
                shard = layout.for_node(j, 4)
                records = json.loads(
                    Path(__file__).with_name("namespaces.json").read_text()
                )[str(j)]
                assert [ns.gid for ns in shard.namespaces] == [
                    rec["gid"] for rec in records
                ]
                return replace(
                    shard,
                    namespaces=tuple(
                        replace(ns, namespace=bytes.fromhex(rec["digest"]))
                        for ns, rec in zip(shard.namespaces, records, strict=True)
                    ),
                )

            nodes = [
                fleet.connect(
                    j if split else i,
                    a.instance,
                    local_layout(j) if split else layout,
                    a.scale,
                    schema,
                )
                for j in range(2 if split else 1)
            ]
            for j, item in enumerate(nodes):
                item.shard = j
            srv = ShardGroup(nodes) if split else nodes[0]
            rpcs = [Rpc(item.cli, a.policy == "stride", item.probe) for item in nodes]
            rpc = rpcs[0]
            conn = ProScheduler(nodes, rpcs, a.instance, a.alpha)
            if os.getenv("REPLAY_TRACK_KDA"):
                conn.query_audit = open(
                    Path(a.server_logs) / f"probes-{node}.jsonl", "w"
                )
            if split:
                cpu_started = time.process_time()
                from native_engine import replay

                channel.send(0)
                channel.recv()
                dump_node, st = replay(
                    a,
                    profile,
                    native_config,
                    conn,
                    srv,
                    nodes,
                    reqs,
                    turns,
                    keys_of,
                    obj_of,
                    ingress_profile,
                    lambda step: forward_progress.__setitem__(i, step),
                )
                with open(f"{a.dump}.{i}", "w") as output:
                    for row in dump_node:
                        print(json.dumps(row), file=output)
                tot = sum(r["prompt"] for r in dump_node)
                ext = sum(r["rb"] * BT for r in dump_node)
                loc = 0
                channel.send(INF)
                assert channel.recv() is None
            else:
                gpu = NativeGpu(
                    a.gpu,
                    layout,
                    BT,
                    max(r["prompt"] for r in reqs),
                    a.chunk,
                    bool(profile),
                    native_config=native_config,
                    profile=profile,
                )
                conn.bind_pins(gpu.pin, gpu.pool.free_blocks)
                first_saved_ck = {}
                native_requests = {}
                st = dict(
                    prompt=0,
                    local=0,
                    ext=0,
                    saves=0,
                    saves0=0,
                    saves_ck=0,
                    loads=0,
                    gpu_admission_deferrals=0,
                    prefetch_waits=0,
                    virtual_prefetch_seconds=0.0,
                    virtual_load_seconds=0.0,
                )
                h = heaps[i]
                pend = {}
                st["forward_wait_seconds"] = 0.0
                st["lookup_wall_seconds"] = st["load_wall_seconds"] = st[
                    "save_wall_seconds"
                ] = 0.0
                st["budget_reprobes"] = st["live_budget_skips"] = 0
                prefetch = {}
                completed_probes = {}
                st["waiting_head_stops"] = 0
                st["deferred_budget_queries"] = 0
                st["resumed_probes"] = st["drifted_probes"] = 0
                st["rechecked_misses"] = st["miss_to_hit"] = 0
                st["leased_partial_resumes"] = 0
                cpu_started = time.process_time()
                dump_node = []
                tot = loc = ext = 0

                batches = deque()
                release_notifications = {}
                waiting_reqs = {}
                running_order = {}
                st["max_batch_tokens"] = 0
                st["max_inflight_batches"] = 0

                def finish_load(n):
                    ent = pend[n]
                    if ent["resume"] > ent["local"]:
                        gpu.manager.cache_blocks(ent["gpu_req"], ent["resume"] * BT)
                    conn.on_loads_done([ent["rid"]], [])
                    running_order[n] = None

                def admit(n, now, available):
                    nonlocal tot, loc, ext
                    r = reqs[n]
                    keys = keys_of(n)
                    L = r["prompt"]
                    rid = rid_of(n)
                    if n not in native_requests:
                        native_requests[n] = gpu.request(
                            rid, L, keys, skip_prefix_read=a.disable_gpu_prefix_read
                        )
                    gpu_req = native_requests[n]
                    hit, local_tokens, junction_tokens = gpu.lookup(gpu_req)
                    gpu_local = local_tokens
                    if pro:
                        if gpu_local % BT:
                            raise ValueError("GPU hit is not aligned to a trace page")
                        local_tokens -= local_tokens % profile["scheduler_block_tokens"]
                    lb, local_junction = local_tokens // BT, junction_tokens // BT
                    too_short = available < min(BT, L - local_tokens)
                    previous = prefetch.pop(n, None)
                    req = previous[0] if previous else Req(rid, L, gpu_req.block_hashes)
                    # Scheduler._get_local_prefix_cache_hit assigns the junction on
                    # every probe, including when only the attention endpoint moves.
                    req.shared_prefix_boundary = local_junction * BT
                    completed = completed_probes.pop(n, None)
                    reuse = completed and completed[0] == lb and completed[1] > 0
                    if reuse:
                        ext_tok, waiting = resume_probe(
                            conn, req, local_tokens, completed[1]
                        )
                        junction = conn._reqs[rid].junction
                        st["leased_partial_resumes"] += bool(
                            ext_tok
                            and max(local_tokens + ext_tok, req.shared_prefix_boundary)
                            < junction
                            < L
                        )
                        st["resumed_probes"] += 1
                    else:
                        st["drifted_probes"] += int(
                            completed is not None and completed[0] != lb
                        )
                        wall = time.monotonic()
                        ext_tok, waiting = lookup(conn, req, lb * BT)
                        if completed == (lb, 0):
                            st["rechecked_misses"] += 1
                            st["miss_to_hit"] += int(ext_tok > 0)
                        st["lookup_wall_seconds"] += time.monotonic() - wall
                    t_end = max(ends[n] + r["dispatch"] - r["t0"], now)
                    ext_b = ext_tok // BT
                    if timing and waiting and not previous and t_end > now:
                        delay = next(
                            seconds
                            for upper, seconds in timing["prefetch"]
                            if ext_b < upper
                        )
                        wait = min(delay, (t_end - now) / 2)
                        prefetch[n] = req, lb
                        completed_probes[n] = lb, ext_tok
                        st["prefetch_waits"] += 1
                        st["virtual_prefetch_seconds"] += wait
                        del waiting_reqs[n]
                        heapq.heappush(h, (now + wait, 6, n))
                        return True
                    if pro and gpu_local > local_tokens:
                        if local_tokens + ext_tok > gpu_local:
                            hit = gpu.manager.truncate_computed_blocks(
                                hit, local_tokens
                            )
                        else:
                            local_tokens, lb = gpu_local, gpu_local // BT
                            ext_tok = ext_b = 0
                    if not ext_b and too_short:
                        st["budget_reprobes"] += 1
                        prefetch[n] = req, lb
                        return False
                    # vLLM gates admission on the whole input fitting, then
                    # allocates it in chunks. Keep room for chunks already in flight.
                    pages = (L + BT - 1) // BT
                    reserved_pages = (L + full_span - 1) // full_span
                    needed = reserved_pages + reserved_states
                    future = sum(
                        e["reserved"] + (len(GROUPS) if not e.get("progress") else 0)
                        for e in pend.values()
                    )
                    used = gpu.active_blocks
                    excess = used + future + needed - gpu.capacity
                    if pend and excess > 0:
                        shared = sum(
                            b.ref_cnt > 0
                            for grp in hit.blocks
                            for b in grp
                            if not b.is_null
                        )
                        if shared < excess:
                            st["gpu_admission_deferrals"] += 1
                            prefetch[n] = req, lb
                            return False
                    rb = lb + ext_b
                    full_hit_blocks = max(rb, conn._reqs[rid].junction // BT)
                    top = req.shared_prefix_boundary
                    gpu_req.shared_prefix_boundary = top
                    if not gpu.adopt(gpu_req, hit, lb * BT, ext_tok):
                        st["gpu_admission_deferrals"] += 1
                        prefetch[n] = req, lb
                        return False
                    del waiting_reqs[n]
                    gpu_ids = gpu.block_ids(rid)
                    conn.update_state_after_alloc(req, gpu_ids, ext_tok)
                    plan = conn.take_plan()
                    wall = time.monotonic()
                    objects = srv.load(a.instance, plan.loads)
                    st["load_wall_seconds"] += time.monotonic() - wall
                    st["loads"] += objects
                    pend[n] = dict(
                        rid=rid,
                        gpu_req=gpu_req,
                        progress=rb * BT,
                        pages=pages,
                        reserved=max(
                            0, reserved_pages - rb * BT // full.group.block_tokens
                        ),
                        local=lb,
                        resume=rb,
                        junction=top,
                        prefill_end=t_end,
                    )
                    if timing and objects and t_end > now:
                        wait = min(
                            objects * timing["load_seconds_per_object"],
                            (t_end - now) / 2,
                        )
                        st["virtual_load_seconds"] += wait
                        heapq.heappush(h, (now + wait, 4, n))
                    else:
                        finish_load(n)
                    lr = min(lb, rb)
                    measured_prompt = L
                    st["prompt"] += measured_prompt
                    st["local"] += lr * BT
                    st["ext"] += (rb - lr) * BT
                    origin = conn.origins.pop(rid, None)
                    if a.dump:
                        tier = {}
                        if ext_b and origin is None:
                            raise RuntimeError(
                                "external Pro hit has no tier attribution"
                            )
                        if ext_b and origin is not None:
                            lease, begin, end, ram = origin
                            if (begin, end) != (lb * BT, rb * BT) or not any(
                                lease in load.leases for load in plan.loads
                            ):
                                raise RuntimeError(
                                    "tier attribution does not match consumed lease"
                                )
                            tier = {"ram_pages": ram}
                            if os.getenv("REPLAY_TRACK_KDA"):
                                tier["consumed_lease"] = lease[1].hex()
                        dump_node.append(
                            dict(
                                n=n,
                                si=r["si"],
                                sid=r["sid"],
                                j=r["j"],
                                node=node,
                                prompt=L,
                                lb=lb,
                                rb=rb,
                                full=full_hit_blocks,
                                top=top,
                                t=now,
                                **tier,
                            )
                        )
                    if n >= warm_n:
                        tot += measured_prompt
                        loc += lr * BT
                        ext += (rb - lr) * BT
                    return True

                def schedule_chunk(n, available, scheduled):
                    ent = pend[n]
                    before = ent["progress"]
                    req = ent["gpu_req"]
                    remaining = req.num_tokens - before
                    if remaining == 0 or available < min(BT, remaining):
                        return available
                    end = min(before + available, req.num_tokens)
                    if native_config is not None:
                        count = gpu.chunk_size(req, before, end - before)
                        if count <= 0:
                            return available
                        end = before + count
                    elif end < req.num_tokens:
                        end = end // BT * BT
                    stops = (ent["junction"], (req.num_tokens - 1) // BT * BT)
                    if native_config is None:
                        end = min(
                            (pos for pos in stops if before < pos < end), default=end
                        )
                    count = end - before
                    if not gpu.allocate_step(req, before, count):
                        st["gpu_admission_deferrals"] += 1
                        return available
                    req.num_in_flight_tokens += count
                    req.num_computed_tokens = end
                    ent["progress"] = end
                    ent["reserved"] = (
                        req.num_tokens + full.group.block_tokens - 1
                    ) // full.group.block_tokens - (
                        end + full.group.block_tokens - 1
                    ) // full.group.block_tokens
                    scheduled.append((n, before, count))
                    return available - count

                def dispatch(now):
                    # vLLM's MP executor can have a running and an already issued
                    # batch. A chunk releases no token budget within its own batch.
                    while len(batches) < 2:
                        gpu.manager.new_step_starts()
                        budget = a.chunk
                        scheduled = []
                        for n in tuple(running_order):
                            budget = schedule_chunk(n, budget, scheduled)
                            if not budget:
                                break
                        candidates = list(waiting_reqs)
                        for position, n in enumerate(candidates):
                            if not budget:
                                break
                            if len(pend) >= a.max_num_seqs:
                                st["gpu_admission_deferrals"] += (
                                    len(candidates) - position
                                )
                                break
                            # A pending external lookup may yield to another
                            # request. An aligned zero-token chunk or a failed
                            # allocation ends vLLM's waiting loop for this step.
                            if not admit(n, now, budget):
                                st["waiting_head_stops"] += 1
                                break
                            if n in running_order:
                                budget = schedule_chunk(n, budget, scheduled)
                        if conn.pending:
                            raise RuntimeError(
                                "ordered queries outlived their GPU admission pass"
                            )
                        if not scheduled:
                            break
                        conn.plan_saves(
                            [
                                (pend[n]["rid"], before, count)
                                for n, before, count in scheduled
                            ],
                            gpu.block_ids,
                            gpu.offers(),
                        )
                        plan = conn.take_plan()
                        objs = [obj_of(idx, key) for idx, key, _ in plan.saves]
                        st["saves"] += len(objs)
                        st["saves0"] += sum(idx == 0 for idx, _, _ in plan.saves)
                        st["saves_ck"] += sum(idx != 0 for idx, _, _ in plan.saves)
                        gpu.update_peak()
                        start = batches[-1][0] if batches else now
                        n, before, count = max(scheduled, key=lambda chunk: chunk[2])
                        duration = (
                            max(0.0, pend[n]["prefill_end"] - start)
                            * count
                            / (reqs[n]["prompt"] - before)
                        )
                        completion = start + duration
                        batches.append((completion, scheduled, plan.step, objs))
                        st["max_batch_tokens"] = max(
                            st["max_batch_tokens"], a.chunk - budget
                        )
                        st["max_inflight_batches"] = max(
                            st["max_inflight_batches"], len(batches)
                        )
                        heapq.heappush(h, (completion, 2, plan.step))

                def complete_batch(now, step):
                    _, scheduled, expected, objs = batches.popleft()
                    if step != expected:
                        raise RuntimeError("GPU batches completed out of order")
                    forward_progress[i] = step + 1
                    if objs:
                        for obj in objs:
                            if obj & ((1 << OBJECT_BITS) - 1) == 0:
                                offered[
                                    offer_slot(obj >> OBJECT_BITS, len(offered))
                                ] = 1
                        wall = time.monotonic()
                        unconfirmed = srv.save(a.instance, objs)
                        st["save_wall_seconds"] += time.monotonic() - wall
                        if a.dump:
                            for obj in objs:
                                if (
                                    obj & ((1 << OBJECT_BITS) - 1)
                                    and obj not in unconfirmed
                                ):
                                    first_saved_ck.setdefault(obj, now)
                        conn.on_saved_through(step)
                    for n, before, count in scheduled:
                        ent = pend[n]
                        req = ent["gpu_req"]
                        req.num_in_flight_tokens -= count
                        if before + count == req.num_tokens:
                            gpu.manager.remove_skipped_blocks(
                                ent["rid"],
                                req.num_computed_tokens,
                                req.num_prompt_tokens,
                            )
                            conn.request_finished(ent["rid"])
                            running_order.pop(n)
                            heapq.heappush(
                                h, (max(now, reqs[n].get("release", now)), 0, n)
                            )

                responses = []

                def free_producer(n, now):
                    decode = max(0.0, reqs[n]["t1"] - ends[n])
                    heapq.heappush(h, (now + decode, 5, n))

                    ent = pend.pop(n)
                    gpu.manager.free(ent["gpu_req"])
                    native_requests.pop(n)

                def step_events(lim):
                    nonlocal tot
                    while h and h[0][0] < lim:
                        now = h[0][0]
                        while h and h[0][0] == now:
                            _, kind, n = heapq.heappop(h)
                            if kind == 0:
                                if batches and recorded:
                                    release_notifications[n] = None
                                else:
                                    free_producer(n, now)
                            elif kind == 2:
                                complete_batch(now, n)
                                # The P-side NIXL worker polls completion
                                # notifications from get_finished at a step boundary.
                                for finished in release_notifications:
                                    free_producer(finished, now)
                                release_notifications.clear()
                            elif kind == 4:
                                finish_load(n)
                            elif kind == 5:
                                responses.append((n, now))
                            elif n in oversized:
                                r = reqs[n]
                                st["prompt"] += r["prompt"]
                                if n >= warm_n:
                                    tot += r["prompt"]
                                if a.dump:
                                    dump_node.append(
                                        {
                                            **{
                                                k: r[k]
                                                for k in ("si", "sid", "j", "prompt")
                                            },
                                            "n": n,
                                            "node": node,
                                            "t": now,
                                            "lb": 0,
                                            "rb": 0,
                                            "status": "exceeds_gpu_capacity",
                                        }
                                    )
                                responses.append((n, now))
                            else:
                                reqs[n]["dispatch"] = now
                                waiting_reqs[n] = None
                        dispatch(now)
                    if not h and (batches or waiting_reqs or pend):
                        raise RuntimeError("replay stopped with unscheduled requests")

                while True:
                    channel.send((h[0][0] if h else INF, responses))
                    responses.clear()
                    message = channel.recv()
                    if message is None:
                        break
                    limit, arrivals = message
                    for at, n in arrivals:
                        heapq.heappush(h, (at, 6, n))
                    step_events(limit)

                if prefetch or completed_probes:
                    raise RuntimeError("replay ended with outstanding admission probes")
                if st["prefetch_waits"] != (
                    st["resumed_probes"] + st["drifted_probes"] + st["rechecked_misses"]
                ):
                    raise RuntimeError(
                        "virtual prefetch waits did not each consume one terminal answer"
                    )
                if a.dump:
                    with open(
                        os.path.join(a.server_logs, f"first-ck-{i}.json"), "w"
                    ) as f:
                        json.dump(first_saved_ck, f)
                    with open(f"{a.dump}.{i}", "w") as f:
                        for d in dump_node:
                            f.write(json.dumps(d) + "\n")
                if gpu.lookup_cache.answers or gpu.lookup_cache.readers:
                    raise RuntimeError("GPU lookup cache retained a finished request")
                st.update(
                    gpu_lookup_reuses=gpu.lookup_cache.hits,
                    gpu_lookup_probes=gpu.lookup_cache.misses,
                )
                st["peak_gpu_blocks"] = gpu.peak_blocks
            st.update(
                probe_batches=conn.series,
                probes_executed=conn.executed,
                released_misses=conn.released_misses,
            )
            st["worker_cpu_seconds"] = time.process_time() - cpu_started
            if conn.error:
                raise conn.error
            st["demand"] = conn.demand
            st["endpoint_comparisons"] = conn.comparisons
            st["endpoint_mismatches"] = conn.mismatches
            st["keep_step"] = conn.keep_step
            st["metadata_probes"] = conn.metadata_probes
            st["max_checkpoint_query"] = conn.max_checkpoint_query
            st["stale_endpoints"] = conn.stale_endpoints
            st["shard_rejected"] = [v.rejected for v in nodes]
            st["rank_saves"] = srv.rank_saves
            st["lookup_signals"] = rpc.lookup_signals
            st["refresh_rpcs"] = rpc.refreshes
            if (
                not pro
                and a.policy == "stride"
                and hasattr(conn, "_send_lookup_signal")
                and rpc.lookup_signals
                != node_of.count(i) - sum(node_of[n] == i for n in oversized)
            ):
                raise ValueError(
                    f"adaptive lookup feedback missing on P{i}: {rpc.lookup_signals} successful signals"
                )
            st["connected_peers"] = srv.connected_peers
            res = dict(
                st=st,
                tot=tot,
                loc=loc,
                ext=ext,
                saved=len(srv.saved),
                rejected=srv.rejected,
                connector=conn.take_stats(),
                refreshes=rpc.refreshes,
                refresh_sample=rpc.refresh_sample,
            )
            with open(os.path.join(res_dir, f"{i}.json"), "w") as f:
                json.dump(res, f)

        def next_event(node):
            channel = channels[node]
            last = forward_progress[node]
            deadline = time.monotonic() + 600
            while not channel.poll(10):
                if workers[node].exitcode is not None:
                    raise RuntimeError(
                        f"prefill node {node} exited with status {workers[node].exitcode}"
                    )
                current = forward_progress[node]
                if current != last:
                    last = current
                    deadline = time.monotonic() + 600
                elif time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"prefill node {node} made no forward progress after batch {last}"
                    )

            return channel.recv()

        workers, channels = [], []
        try:
            for node in range(a.p):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=node_main, args=(node, child))
                proc.start()
                child.close()
                workers.append(proc)
                channels.append(parent)
            pending_arrivals = [[] for _ in range(a.p)]
            next_times = [next_event(node) for node in range(a.p)]
            if not split:
                next_times = [at for at, _ in next_times]
            t_cur = min(next_times)
            ready = last_progress = time.monotonic()
            final_time = max(ends, default=0.0)
            rounds = wakeups = 0
            from urllib.request import urlopen

            def take_snapshot(label, timestamp):
                def read_node(node):
                    with urlopen(
                        f"http://127.0.0.1:{a.base_port + 1000 + node}/replay/resident",
                        timeout=30,
                    ) as resp:
                        blob = resp.read()
                    resident_bytes, count = struct.unpack_from("<QQ", blob)
                    if len(blob) != 16 + 9 * count:
                        raise ValueError("incomplete resident snapshot")
                    (logs / f"resident-{label}-p{node}.bin").write_bytes(blob)

                with ThreadPoolExecutor(max_workers=a.p) as pool:
                    list(pool.map(read_node, range(a.p)))
                (logs / f"resident-{label}.clock").write_text(str(timestamp))

            cuts = iter(() if split else (360, 600, 840))
            cut = next(cuts, None)
            while t_cur < INF:
                while cut is not None and t_cur >= cut:
                    take_snapshot(str(cut), cut)
                    cut = next(cuts, None)
                atomic_store(clock_address, round(t_cur * 1e6), 3)  # release
                if time.monotonic() - last_progress >= 30:
                    fleet.check_services()
                    print(
                        f"replay clock {t_cur:.1f} / {final_time:.1f} seconds",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_progress = time.monotonic()
                limit = t_cur + (a.window if a.window > 0 else 1e-6)
                # An idle node cannot generate an earlier event until its
                # next local event runs. Its RDMA server stays available.
                if cut is not None:
                    limit = min(limit, cut)
                active = [node for node, t in enumerate(next_times) if t < limit]
                for node in active:
                    channels[node].send(
                        limit if split else (limit, pending_arrivals[node])
                    )
                    pending_arrivals[node] = []
                for node in active:
                    reply = next_event(node)
                    if split:
                        next_times[node] = reply
                        continue
                    next_times[node], completed = reply
                    for n, end in completed:
                        for at, child in turns.complete(n, end):
                            pending_arrivals[node_of[child]].append(
                                (max(limit, at), child)
                            )
                for node, arrivals in enumerate(pending_arrivals):
                    if arrivals:
                        next_times[node] = min(
                            next_times[node], min(at for at, _ in arrivals)
                        )
                rounds += 1
                wakeups += len(active)
                t_cur = max(limit, min(next_times))
            if not split:
                turns.verify()
            drained = time.monotonic()
            for channel in channels:
                channel.send(None)
            for proc in workers:
                proc.join()
                if proc.exitcode:
                    raise RuntimeError(
                        f"replay worker exited with status {proc.exitcode}"
                    )
        finally:
            for channel in channels:
                channel.close()
            for proc in workers:
                if proc.is_alive():
                    proc.terminate()
                proc.join()
        results = [
            json.load(open(os.path.join(res_dir, f"{i}.json"))) for i in range(a.p)
        ]
        fleet.check_services()
        stats = [r["st"] for r in results]
        tot = sum(r["tot"] for r in results)
        loc = sum(r["loc"] for r in results)
        ext = sum(r["ext"] for r in results)
        saved_total = [r["saved"] for r in results]
        rejected = [r["rejected"] for r in results]
        connstats = [r["connector"] for r in results]
        refreshes = sum(r["refreshes"] for r in results)
        refresh_sample = next(
            (r["refresh_sample"] for r in results if r["refresh_sample"]), []
        )
        if not split:
            take_snapshot("final", None)
        gauges = [metrics(a.base_port + i + 1000) for i in range(len(fleet.procs))]
        check_transport(gauges, stats[0]["shard_rejected"] if split else rejected)
        for i, g in enumerate(gauges):
            s = stats[0 if split else i]
            if g.get("refresh_prefix_rpc_ok", 0) != s["refresh_rpcs"]:
                raise RuntimeError(
                    f"server and connector disagree on refresh RPCs for P{i}"
                )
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
                    dcp=(profile or {}).get("dcp"),
                    replay_vllm=(profile or {}).get("replay_vllm"),
                    group_block_tokens=(profile or {}).get("group_block_tokens"),
                    gpu_kv_bytes_per_rank=(profile or {}).get("gpu_kv_bytes_per_rank"),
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
                    prompt_tok=tot,
                    local_pct=round(100 * loc / tot, 2),
                    ext_pct=round(100 * ext / tot, 2),
                    total_pct=round(100 * (loc + ext) / tot, 2),
                    model=(profile or {}).get("model", "Qwen3.5-4B"),
                    page_tokens=BT,
                    object_bytes=[
                        ns.page_bytes * len(ns.layers) * ns.num_groups
                        for ns in layout.namespaces
                    ],
                    admission_order="fcfs-aligned",
                    window=a.window,
                    batch_probes=False,
                    memoize_gpu=True,
                    verify_gpu_memo=False,
                    live_budget_misses=False,
                    owner_index=index_stats,
                    ordered_probes=False,
                    resume_prefetch=True,
                    wait_on_budget_prefetch=False,
                    uniform_resolver=False,
                    defer_budget_reprobe=False,
                    certify_budget_miss=False,
                    batch_loads=True,
                    rank_batch=False,
                    windows=rounds,
                    worker_wakeups=wakeups,
                    startup_seconds=ready - started,
                    replay_seconds=drained - ready,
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
    finally:
        for name in os.listdir(res_dir):
            os.unlink(os.path.join(res_dir, name))
        os.rmdir(res_dir)


if __name__ == "__main__":
    main()
