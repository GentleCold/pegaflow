"""Instrument the standard V2 scheduler on multi-span layouts."""

import os
from collections import deque

from pegaflow.connector_v2 import scheduler, semantics


class ProScheduler(scheduler.Scheduler):
    def __init__(self, *args, server, **kwargs):
        super().__init__(*args, **kwargs)
        self.server = server
        self.origins = {}
        self.snapshots = {}
        self.pending = {}
        self.demand = os.environ.get("REPLAY_PRO_DEMAND") == "1"
        self.candidates = {}
        self.metadata_probes = self.stale_endpoints = self.max_checkpoint_query = 0
        self.error = None
        self.executed = self.series = self.released_misses = 0

    def _available_points(self, rec, local, points):
        request = self.server.batch_type(instance_id=self._instance_id)
        sparse = []
        for ns in self._layout.namespaces:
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
        bits = iter(self.server.available_members(request, timeout=30).present)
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
                self.candidates[rid] = (
                    signature,
                    self._available_points(rec, local, points),
                )
            remaining = self.candidates[rid][1]
            points = [remaining[0]] if remaining else []
        return super()._members(rec, i, keys, local, points, leases, phase)

    def _query(self, rec, i, keys, prefix, phase=0):
        if self._layout.groups[i].kind == semantics.CHECKPOINT:
            self.max_checkpoint_query = max(self.max_checkpoint_query, len(keys))
            if self.demand and len(keys) > 1:
                raise ValueError(
                    "A selected checkpoint query contains multiple endpoints"
                )
        return super()._query(rec, i, keys, prefix, phase)

    def _lookup(self, rec, local):
        rid = rec.request.request_id
        try:
            if rid not in self.snapshots or self.snapshots[rid][0] != local:
                self.executed += 1
                paths = [
                    ns.keys(rec.request.block_hashes) for ns in self._layout.namespaces
                ]
                request = self.server.batch_type(instance_id=self._instance_id)
                for ns, keys in zip(self._layout.namespaces, paths, strict=True):
                    for key in keys:
                        request.keys.add(namespace=ns.namespace, prefix=key)
                bits = iter(self.server.local_members(request, timeout=30).present)
                present = [
                    {i for i in range(len(keys)) if next(bits)} for keys in paths
                ]
                assert next(bits, None) is None
                groups = self._layout.groups
                for indices, group in zip(present, groups, strict=True):
                    indices.update(range(local // group.block_tokens))
                self.snapshots[rid] = (
                    local,
                    semantics.resolve(groups, present, rec.request.num_tokens),
                )
            while True:
                hit = super()._lookup(rec, local)
                plan = self.candidates.get(rid)
                if hit or not plan or not plan[1]:
                    break
                # A peer lost the selected state between membership and the leased read.
                plan[1].popleft()
                self.stale_endpoints += 1
            self.candidates.pop(rid, None)
            _, ram = self.snapshots.pop(rid)
            if hit:
                unit = min(g.block_tokens for g in self._layout.groups)
                self.origins[rid] = (
                    hit.leases[0],
                    local,
                    hit.p,
                    max(0, min(hit.p, ram) - local) // unit,
                )
            return hit
        except scheduler._Loading:
            raise
        except Exception as exc:
            self.error = exc
            raise
