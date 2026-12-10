"""Release trace turns on completed responses across all serving replicas."""

import hashlib
import heapq
import json
from collections import defaultdict
from pathlib import Path


class Turns:
    def __init__(self, rows, drive):
        data = Path(drive).read_bytes()
        plan = json.loads(Path(drive).with_name("turn-plan.json").read_bytes())
        if (
            plan["harness"] != "1.0.14"
            or plan["drive_sha256"] != hashlib.sha256(data).hexdigest()
        ):
            raise ValueError("Turn plan belongs to a different harness or input")

        def ident(r):
            return r["si"], r["sid"], r["j"]

        order = [ident(json.loads(line)) for line in data.splitlines()]
        events = dict(zip(order, plan["events"], strict=True))
        indices = {(r["si"], r["sid"], r["j"]): n for n, r in enumerate(rows)}
        if len(indices) != len(rows) or indices.keys() != events.keys():
            raise ValueError("Expected every frozen conversation turn exactly once")
        self.children = defaultdict(list)
        self.remaining = []
        self.ready_at = [events[ident(r)][1] for r in rows]
        self.finished = set()
        for n, r in enumerate(rows):
            predecessors = {indices[tuple(ref)]: 0.0 for ref in r.get("after", ())}
            previous, _, delay = events[ident(r)]
            if previous is not None:
                predecessors[indices[order[previous]]] = delay
            self.remaining.append(len(predecessors))
            for parent, gap in predecessors.items():
                self.children[parent].append((n, gap))
        self.initial = [
            (self.ready_at[n], n)
            for n, count in enumerate(self.remaining)
            if count == 0
        ]

    def complete(self, n, at):
        if n in self.finished or self.remaining[n] or at < self.ready_at[n]:
            raise ValueError(f"Invalid response completion for turn {n}")
        self.finished.add(n)
        ready = []
        for child, gap in self.children.pop(n, ()):
            self.ready_at[child] = max(self.ready_at[child], at + gap)
            self.remaining[child] -= 1
            if not self.remaining[child]:
                ready.append((self.ready_at[child], child))
        return ready

    def projected_arrivals(self, rows):
        """Freeze router decisions across treatments using recorded response durations."""
        arrivals = self.initial.copy()
        heapq.heapify(arrivals)
        while arrivals:
            at, n = heapq.heappop(arrivals)
            yield at, n
            duration = rows[n]["t1"] - rows[n]["t0"]
            for child in self.complete(n, at + duration):
                heapq.heappush(arrivals, child)
        self.verify()

    def verify(self):
        if len(self.finished) != len(self.remaining):
            raise RuntimeError(
                f"Only {len(self.finished)}/{len(self.remaining)} turns finished"
            )
