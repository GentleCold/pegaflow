"""Pace native cache work against virtual events and skip drained intervals."""

import time

CLOCK = "native-rank-events-v2"
# Virtual seconds per wall second, shared with the timed D2H lane.
CLOCK_RATE = 128


class ReplayClock:
    def __init__(self):
        self.last_event = 0.0
        self.last_drained = None
        self.skipped_seconds = 0.0
        self.last_gc = 0

    def publish(self, event_time, set_time, collect):
        # No allocations occur between two consecutive driver events. Collect
        # at the last crossed minute, before admitting the next request.
        tick = int(event_time // 60) * 60
        if tick > self.last_gc:
            set_time(tick)
            collect()
            self.last_gc = tick
        set_time(event_time)

    def wait(self, event_time, replicas, servers_drained):
        # All virtual copy events must complete before flushing the native servers.
        previous = self.last_event
        self.last_event = event_time
        gap = event_time - previous
        if gap <= 1 or any(
            r.jobs or r.io or r.saves or r.sched.has_requests() for r in replicas
        ):
            return
        generation = tuple(r.queues.last_step for r in replicas)
        if generation != self.last_drained:
            deadline = time.monotonic() + 45
            poll = 0.0001
            while not servers_drained():
                if time.monotonic() >= deadline:
                    raise RuntimeError("idle jump still has a live cache operation")
                time.sleep(poll)
                poll = min(0.01, poll * 2)
            self.last_drained = generation
        self.skipped_seconds += gap
