"""Run one production V2 saver per rank, gated by the replica's forward events."""

from threading import Event

import numpy as np
from pegaflow.connector_v2.worker import Worker, _NsGeometry


class Forward(Event):
    synchronize = Event.wait


class SaveRpc:
    def __init__(self, client, node):
        self.client = client
        self.saved = node.saved
        self.group = {ns.namespace: i for i, ns in enumerate(node.layout.namespaces)}
        self.rejected = 0
        self.error = None

    def save_objects(self, instance, device, writes):
        try:
            self.client.save_objects(instance, device, writes)
        except Exception as exc:
            if isinstance(
                exc, ValueError
            ) and "pinned pool exhausted while allocating" in str(exc):
                self.rejected += 1
            else:
                self.error = exc
            raise
        self.saved.update((self.group[ns], key) for (ns, key), _, _ in writes)


class RankWorkers:
    def __init__(self, nodes, instance):
        self.workers = []
        self.ready = None
        self.last_step = -1
        for node in nodes:
            for rank, client in enumerate(node.rank_clients):
                rpc = SaveRpc(client, node)
                worker = Worker(
                    node.layout, rpc, instance, rank, rank, None, lambda: self.ready
                )
                for span in node.spans:
                    pairs = np.frombuffer(span, dtype="<u8").reshape(-1, 2)
                    worker._geo.append(
                        _NsGeometry(
                            0,
                            pairs[:, 0],
                            np.zeros(len(pairs), dtype="<u8"),
                            pairs[:, 1],
                        )
                    )
                self.workers.append((node, rank, rpc, worker))

    def submit(self, plan):
        self.ready = Forward()
        self.last_step = plan.step
        for node, rank, _, worker in self.workers:
            worker.save(plan)
            for gid, _, _ in plan.saves:
                if node.layout.namespaces[gid].roles[rank][1]:
                    node.rank_saves[rank][gid] += 1
        return self.ready

    def through(self):
        return min(worker.saved_through() for _, _, _, worker in self.workers)

    def finish(self):
        stats = []
        for node, rank, rpc, worker in self.workers:
            worker.shutdown()
            if rpc.error:
                raise rpc.error
            if worker.saved_through() != self.last_step:
                raise RuntimeError(
                    f"rank {rank} stopped before save step {self.last_step}"
                )
            node.rejected += rpc.rejected
            sample = worker.take_stats()
            stats.append(
                dict(
                    node=node.shard,
                    rank=rank,
                    failures=rpc.rejected,
                    save_rpcs=sum(
                        sample.get(k, 0)
                        for k in ("save_success_count", "save_failure_count")
                    ),
                )
            )
        return stats
