"""Instrument the standard V2 scheduler on multi-span layouts."""

from pegaflow.connector_v2 import scheduler, semantics


class ProScheduler(scheduler.Scheduler):
    def __init__(self, *args, server, **kwargs):
        super().__init__(*args, **kwargs)
        self.server = server
        self.origins = {}
        self.snapshots = {}
        self.pending = {}
        self.error = None
        self.executed = self.series = self.released_misses = 0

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
            hit = super()._lookup(rec, local)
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
