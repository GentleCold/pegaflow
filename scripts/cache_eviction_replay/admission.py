"""Replay order shared by the simulator and the HTTP client.

The view lists every request once, in global order. At most `concurrency`
requests are in flight. A free slot takes the earliest listed request whose
predecessors have returned: the previous turn of its conversation and, for
AgentX, the recorded cross-stream predecessors. There is no think time, and the
replay ends when the whole list has returned.
"""

import heapq
from collections import defaultdict


class Admission:
    def __init__(self, rows, concurrency):
        index = {(r["si"], r["sid"], r["j"]): n for n, r in enumerate(rows)}
        if len(index) != len(rows):
            raise ValueError("Expected every conversation turn exactly once")
        self.free = concurrency
        self.children = defaultdict(list)
        self.waiting = [0] * len(rows)
        self.pending = len(rows)
        for n, r in enumerate(rows):
            preds = {index[tuple(ref)] for ref in r.get("after", ())}
            if r["j"]:
                preds.add(index[r["si"], r["sid"], r["j"] - 1])
            if any(p >= n for p in preds):
                raise ValueError(f"Request {n} is listed before a predecessor")
            self.waiting[n] = len(preds)
            for parent in preds:
                self.children[parent].append(n)
        self.ready = [n for n, count in enumerate(self.waiting) if not count]

    def take(self):
        """Return the requests to send now, earliest first."""
        sent = []
        while self.free and self.ready:
            sent.append(heapq.heappop(self.ready))
            self.free -= 1
        return sent

    def complete(self, n):
        """Record the response of request `n`."""
        self.free += 1
        self.pending -= 1
        for child in self.children.pop(n, ()):
            self.waiting[child] -= 1
            if not self.waiting[child]:
                heapq.heappush(self.ready, child)
