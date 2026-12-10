"""Run one production V2 saver per rank, gated by the replica's forward events."""

from threading import Event

from pegaflow.connector_v2.worker import Worker


class Forward(Event):
    synchronize = Event.wait


class ReplayWorker(Worker):
    # Every replay block aliases the same synthetic region and per-namespace spans.
    def _spans(self, i, block_ids):
        return 0, [self.spans[i]] * len(block_ids)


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
                worker = ReplayWorker(
                    node.layout, rpc, instance, rank, rank, None, lambda: self.ready
                )
                worker.spans = node.spans
                self.workers.append((node, rank, rpc, worker))

    def submit(self, plan):
        self.ready = Forward()
        self.last_step = plan.step
        counts = {}
        for gid, _, _ in plan.saves:
            counts[gid] = counts.get(gid, 0) + 1
        for node, rank, _, worker in self.workers:
            worker.save(plan)
            for gid, count in counts.items():
                if node.layout.namespaces[gid].roles[rank][1]:
                    node.rank_saves[rank][gid] += count
        return self.ready

    def wait_for_saves(self):
        # All forward events for these submissions have already fired.
        for _, rank, rpc, worker in self.workers:
            target = worker._submitted
            with worker._cv:
                if not worker._cv.wait_for(
                    lambda: worker._completed >= target, timeout=worker.SHUTDOWN_FLUSH_S
                ):
                    raise TimeoutError(f"rank {rank} did not finish save {target}")
            if rpc.error:
                raise rpc.error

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
