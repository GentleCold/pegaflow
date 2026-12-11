"""Submit the ranks of each virtual save event to the production server together."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from pegaflow.connector_v2.worker import Worker


class ReplayWrites(Worker):
    def __init__(self, node):
        self._layout = node.layout
        self.spans = node.spans
        self.gids = {ns.namespace: i for i, ns in enumerate(node.layout.namespaces)}

    def _spans(self, i, block_ids):
        return 0, [self.spans[i]] * len(block_ids)


class RankWorkers:
    def __init__(self, nodes, instance):
        self.nodes = nodes
        self.instance = instance
        self.last_step = -1
        self.peers = ThreadPoolExecutor(len(nodes)) if len(nodes) > 1 else None
        self.writers = {}
        self.roles = {}
        self.stats = {}
        for node in nodes:
            self.writers[node] = ReplayWrites(node)
            roles = {}
            for rank in range(node.tp):
                owns = tuple(ns.roles[rank][1] for ns in node.layout.namespaces)
                roles.setdefault(owns, []).append(rank)
                self.stats[node, rank] = dict(
                    node=node.shard, rank=rank, failures=0, save_rpcs=0
                )
            self.roles[node] = roles

    def _save_node(self, node, plan, counts):
        groups = []
        for owns, ranks in self.roles[node].items():
            items = [item for item in plan.saves if owns[item[0]]]
            if not items:
                continue
            # Worker._objects orders by namespace. The real worker keeps the
            # first write to each (namespace, prefix) in a queued batch.
            seen = set()
            writes = []
            for write in self.writers[node]._objects(items):
                if write[0] not in seen:
                    seen.add(write[0])
                    writes.append(write)
            groups.append((ranks, writes))
            for rank in ranks:
                for gid, count in counts.items():
                    if owns[gid]:
                        node.rank_saves[rank][gid] += count
        if groups:
            statuses = node.save_group(self.instance, groups)
            for ranks, writes in groups:
                if any(statuses[rank].ok for rank in ranks):
                    gids = self.writers[node].gids
                    node.saved.update((gids[ns], key) for (ns, key), _, _ in writes)
            for rank, status in statuses.items():
                stats = self.stats[node, rank]
                stats["save_rpcs"] += 1
                if status.ok:
                    continue
                if "pinned pool exhausted while allocating" not in status.message:
                    raise RuntimeError(status.message)
                stats["failures"] += 1
                node.rejected += 1

    def submit(self, plan):
        if plan.saves:
            counts = Counter(group for group, _, _ in plan.saves)
            save = partial(self._save_node, plan=plan, counts=counts)
            if self.peers:
                list(self.peers.map(save, self.nodes))
            else:
                save(self.nodes[0])
        self.last_step = plan.step

    def through(self):
        return self.last_step

    def finish(self):
        if self.peers:
            self.peers.shutdown()
        return list(self.stats.values())
