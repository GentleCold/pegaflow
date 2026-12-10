"""Expose independently running connector workers to the single-replica scheduler."""

from pathlib import Path
import pickle
import subprocess
import sys
import time


class RankQueues:
    def __init__(self, nodes, instance, host, ports):
        self.nodes = nodes
        self.workers = []
        for node, port in zip(nodes, ports, strict=True):
            groups = [
                (ns.namespace, ns.roles, span)
                for ns, span in zip(node.layout.namespaces, node.spans, strict=True)
            ]
            for rank in range(node.tp):
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("rank_queue.py"))],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                self.send(proc, (f"http://{host}:{port}", instance, rank, groups))
                self.workers.append((node, rank, proc))
        assert all(pickle.load(p.stdout) is True for _, _, p in self.workers)
        self.origin = time.monotonic()
        self.lags = []
        self.last_step = -1

    @staticmethod
    def send(p, message):
        pickle.dump(message, p.stdin)
        p.stdin.flush()

    def pace(self, now):
        target = self.origin + now
        wait = target - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.lags.append(max(0.0, time.monotonic() - target))

    def submit(self, plan, completion):
        self.last_step = plan.step
        for node, rank, proc in self.workers:
            self.send(proc, (plan.step, self.origin + completion, plan.saves))
            for gid, _, _ in plan.saves:
                if node.layout.namespaces[gid].roles[rank][1]:
                    node.rank_saves[rank][gid] += 1

    def through(self):
        for _, _, proc in self.workers:
            self.send(proc, "poll")
        return min(pickle.load(proc.stdout) for _, _, proc in self.workers)

    def finish(self):
        for _, _, p in self.workers:
            self.send(p, "end")
        stats = []
        for node, rank, p in self.workers:
            rejects, saved, sample, step = pickle.load(p.stdout)
            assert p.wait(timeout=20) == 0 and step == self.last_step
            node.rejected += rejects
            node.saved.update(saved)
            stats.append(
                {
                    "node": node.shard,
                    "rank": rank,
                    "failures": rejects,
                    "save_rpcs": sum(
                        sample.get(k, 0)
                        for k in ("save_success_count", "save_failure_count")
                    ),
                }
            )
        return stats
