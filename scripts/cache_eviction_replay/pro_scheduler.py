"""Instrument the standard V2 scheduler on multi-span layouts."""

from collections import Counter

from pegaflow.connector_v2 import scheduler, semantics


class ProScheduler(scheduler.Scheduler):
    def __init__(self, nodes, rpcs, instance, *, share_cache, alpha=None):
        servers = [(n.layout, rpc) for n, rpc in zip(nodes, rpcs, strict=True)]
        # Only the stride arm's scheduler takes an eviction alpha.
        options = {} if alpha is None else {"eviction_alpha": alpha}
        super().__init__(*servers[0], instance, servers[1:], **options)
        self.nodes, self.rpcs = nodes, rpcs
        self.share_cache = share_cache
        self.match_step = semantics.step_of(self._layout.groups)
        self.instance = instance
        self.keep_step = getattr(self, "_keep_step_tokens", 0)
        self.comparisons = self.mismatches = 0
        self.member_outcomes = Counter()
        self.origins = {}
        self.snapshots = {}
        self.reported_members = set()
        self.metadata_probes = self.stale_endpoints = self.max_checkpoint_query = 0
        self.error = None
        self.executed = self.series = self.released_misses = 0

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
            hit = super()._lookup(rec, local)
            outcome = getattr(rec.queries, "member_outcome", None)
            if outcome and rid not in self.reported_members:
                self.reported_members.add(rid)
                self.comparisons += 1
                self.member_outcomes[outcome] += 1
                self.mismatches += outcome in ("different_positive", "one_miss")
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
