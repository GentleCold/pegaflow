"""Instrument the standard V2 scheduler on multi-span layouts."""

import math
import os
from collections import deque

from pegaflow.connector_v2 import scheduler, semantics


def compute_keep_step_tokens(layout, alpha) -> int:
    """Compute the fixed absolute token interval for retaining intermediate anchors.

    ``alpha`` is the target ratio of retained intermediate anchor bytes (checkpoints
    and/or SWA anchor windows) to full-attention KV bytes along a prefix:
      E = anchor_bytes / full_bytes_per_token
      keep_step_tokens = align(E / alpha, step_of(groups))

    Returns 0 for pure full-attention models or when ``alpha == 0`` (demotion off,
    right-to-left in-class refresh still active).
    """
    if alpha <= 0.0:
        return 0
    full_bytes_per_token = 0.0
    anchor_bytes = 0.0
    for ns in layout.namespaces:
        obj_bytes = ns.page_bytes * ns.num_groups * len(ns.layers)
        g = ns.group
        if g.kind == semantics.FULL:
            full_bytes_per_token += obj_bytes / g.block_tokens
        elif g.kind == semantics.CHECKPOINT:
            anchor_bytes += obj_bytes
        elif g.kind == semantics.WINDOW:
            win_blocks = -(-g.window_tokens // g.block_tokens)
            anchor_bytes += obj_bytes * win_blocks
    if anchor_bytes <= 0.0 or full_bytes_per_token <= 0.0:
        return 0
    step_unit = semantics.step_of(layout.groups)
    if step_unit <= 0:
        return 0
    max_u32 = (1 << 32) - 1
    raw_step = (anchor_bytes / full_bytes_per_token) / alpha
    if not math.isfinite(raw_step) or raw_step >= max_u32:
        return (max_u32 // step_unit) * step_unit or max_u32
    units = max(1, round(raw_step / step_unit))
    return min(units * step_unit, max_u32)


class ProScheduler(scheduler.Scheduler):
    def __init__(self, nodes, rpcs, instance, alpha, *, share_cache):
        servers = [(n.layout, rpc) for n, rpc in zip(nodes, rpcs, strict=True)]
        super().__init__(*servers[0], instance, servers[1:])
        self.nodes, self.rpcs = nodes, rpcs
        self.share_cache = share_cache
        self.match_step = semantics.step_of(self._layout.groups)
        self.instance = instance
        self.keep_step = compute_keep_step_tokens(nodes[0].layout, alpha)
        self.comparisons = self.mismatches = 0
        self.origins = {}
        self.snapshots = {}
        self.pending = {}
        self.demand = os.environ.get("REPLAY_PRO_DEMAND") == "1"
        self.candidates = {}
        self.metadata_probes = self.stale_endpoints = self.max_checkpoint_query = 0
        self.error = None
        self.executed = self.series = self.released_misses = 0

    def _available_points(self, node, rec, local, points):
        request = node.batch_type(instance_id=self.instance)
        sparse = []
        for ns in node.layout.namespaces:
            group = ns.group
            if group.kind == semantics.FULL:
                continue
            path = ns.keys(rec.request.block_hashes)
            gpu_pages = min(local // group.block_tokens, len(path))
            indices = sorted(
                {
                    i
                    for p in points
                    for i in semantics.needed(group, p)
                    if gpu_pages <= i < len(path)
                }
            )
            for i in indices:
                request.keys.add(namespace=ns.namespace, prefix=path[i])
            sparse.append((group, indices, set(range(gpu_pages))))
        self.metadata_probes += 1
        bits = iter(node.available_members(request, timeout=30).present)
        for _, indices, available in sparse:
            available.update(i for i in indices if next(bits))
        assert next(bits, None) is None
        return deque(
            p
            for p in points
            if all(
                available.issuperset(semantics.needed(group, p))
                for group, _, available in sparse
            )
        )

    def _members(self, rec, i, keys, local, points, leases, phase):
        if self.demand:
            rid = rec.request.request_id
            signature = (local, points[0])
            previous = self.candidates.get(rid)
            if previous is None or previous[0] != signature:
                choices = [
                    self._available_points(n, rec, local, points) for n in self.nodes
                ]
                if len(choices) > 1:
                    self.comparisons += 1
                    best = [next(iter(c), 0) for c in choices]
                    if len(set(best)) > 1:
                        self.mismatches += 1
                    choices[0] = deque(
                        [best[0]] if best[0] and len(set(best)) == 1 else []
                    )
                self.candidates[rid] = signature, choices[0]
            remaining = self.candidates[rid][1]
            points = [remaining[0]] if remaining else []
        self.max_checkpoint_query = max(self.max_checkpoint_query, len(points))
        return super()._members(rec, i, keys, local, points, leases, phase)

    def request_finished(self, rid):
        request = self._reqs[rid].request
        for node, rpc in zip(self.nodes, self.rpcs):
            if not rpc.refresh:
                continue
            groups = {
                kind: []
                for kind in (semantics.FULL, semantics.CHECKPOINT, semantics.WINDOW)
            }
            for ns in node.layout.namespaces:
                bt = ns.group.block_tokens
                keys = ns.keys(request.block_hashes)[: request.num_tokens // bt]
                if keys:
                    groups[ns.group.kind].append(
                        (ns.namespace, keys, bt, ns.group.window_tokens)
                    )
            if any(groups.values()):
                rpc.refresh_prefix(self.instance, *groups.values(), self.keep_step)
        super().request_finished(rid)

    def _local_resume(self, request, local):
        groups = self._layout.groups
        cap = request.num_tokens - 1
        top = cap // self.match_step * self.match_step
        if top <= local:
            return local
        ranges = []
        paths = []
        for ns, group in zip(self._layout.namespaces, groups, strict=True):
            keys = ns.keys(request.block_hashes)
            start = local // group.block_tokens
            if group.kind == semantics.WINDOW and getattr(
                group, "window_at_request_end", False
            ):
                start = max(
                    start,
                    (request.num_tokens - group.window_tokens) // group.block_tokens,
                )
            stop = min(len(keys), top // group.block_tokens)
            ranges.append(range(start, stop))
            paths.append(keys[start:stop])
        masks = [node.local_presence(paths) for node in self.nodes]
        bits = iter(masks[0]) if len(masks) == 1 else map(all, zip(*masks, strict=True))
        present = []
        for indices, group in zip(ranges, groups, strict=True):
            hits = set(range(local // group.block_tokens))
            hits.update(index for index in indices if next(bits))
            present.append(hits)
        assert next(bits, None) is None
        return semantics.resolve(groups, present, request.num_tokens)

    def _lookup(self, rec, local):
        rid = rec.request.request_id
        try:
            if rid not in self.snapshots or self.snapshots[rid][0] != local:
                self.executed += 1
                # Without peers, even a save that finishes during lookup is a RAM hit.
                ram = None
                if self.share_cache:
                    ram = self._local_resume(rec.request, local)
                self.snapshots[rid] = (local, ram)
            while True:
                hit = super()._lookup(rec, local)
                plan = self.candidates.get(rid)
                if hit or not plan or not plan[1]:
                    break
                # A peer lost the selected state between membership and the leased read.
                self._shards.drop_asks(rec.queries)
                plan[1].popleft()
                self.stale_endpoints += 1
            self.candidates.pop(rid, None)
            _, ram = self.snapshots.pop(rid)
            if hit:
                unit = min(g.block_tokens for g in self._layout.groups)
                self.origins[rid] = (
                    next(iter(hit.leases.values()))[0],
                    local,
                    hit.p,
                    max(0, (hit.p if ram is None else min(hit.p, ram)) - local) // unit,
                )
            return hit
        except scheduler.QueryLoading:
            raise
        except Exception as exc:
            self.error = exc
            raise
