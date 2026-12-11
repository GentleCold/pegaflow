"""Freeze the 3P1D router decisions shared by all arms and external capacities."""

import fcntl
import hashlib
import heapq
import json
from collections import OrderedDict
from pathlib import Path

from turns import Turns


class PrefixRouter:
    """Apply the 3P1D proxy's cache-aware policy to chained replay page keys."""

    def __init__(self, replicas, page_tokens):
        self.page_tokens = page_tokens
        self.capacity = 4096 * 640 // page_tokens
        self.trees = [OrderedDict() for _ in range(replicas)]
        self.load = [0] * replicas
        self.why = {"picks": 0, "balance": 0, "cache": 0, "load": 0}

    def pick(self, keys, prompt_tokens, now):
        nodes = range(len(self.load))
        least = min(nodes, key=lambda n: (self.load[n], len(self.trees[n]), n))
        low, high = min(self.load), max(self.load)
        if high - low > 2 and high > 1.5 * low:
            node, reason = least, "balance"
        else:
            matches = [
                next((i for i, key in enumerate(keys) if key not in tree), len(keys))
                for tree in self.trees
            ]
            best = max(nodes, key=lambda n: (matches[n], -self.load[n], -n))
            if matches[best] * self.page_tokens > 0.5 * prompt_tokens:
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


def projected_routes(rows, drive, fin, ends, paths, page_tokens, replicas):
    # A route depends on the recorded timings and prefixes, never on an arm's cache.
    fingerprint = hashlib.sha256()
    for path in [
        Path(__file__),
        Path(__file__).with_name("turns.py"),
        Path(drive),
        Path(drive).with_name("turn-plan.json"),
    ]:
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    if fin:
        fingerprint.update(hashlib.sha256(Path(fin).read_bytes()).digest())
    fingerprint.update(f"{paths.digest}/{page_tokens}/{replicas}".encode())
    target = paths.directory / f"{fingerprint.hexdigest()}.routes"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return json.loads(target.read_bytes())
        router = PrefixRouter(replicas, page_tokens)
        inflight = []
        nodes = [0] * len(rows)
        for at, n in Turns(rows, drive).projected_arrivals(rows):
            while inflight and inflight[0][0] <= at:
                router.release(heapq.heappop(inflight)[1])
            row = rows[n]
            ident = row["si"], row["sid"], row["j"]
            keys = paths[ident][: row["prompt"] // page_tokens]
            nodes[n] = router.pick(keys, row["prompt"], at)
            finish = ends[n]
            heapq.heappush(inflight, (at + max(0, finish - row["t0"]), nodes[n]))
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps((nodes, router.why), separators=(",", ":")))
        tmp.replace(target)
        return nodes, router.why
