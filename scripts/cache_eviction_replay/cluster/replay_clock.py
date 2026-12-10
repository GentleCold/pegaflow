"""Pace native cache work against virtual events and skip drained intervals."""

import time

CLOCK = "trace-inflight-gc-v3"
# Virtual seconds per wall second, shared with the timed D2H lane.
CLOCK_RATE = 128


class ReplayClock:
    def __init__(self, start):
        self.start = start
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
        deadline = self.start + (event_time - self.skipped_seconds) / CLOCK_RATE
        remaining = deadline - time.monotonic()
        if remaining > 1 / CLOCK_RATE and all(
            not r.jobs and not r.io and not r.sched.has_requests() for r in replicas
        ):
            while remaining > 1 / CLOCK_RATE:
                ranks_saved = all(
                    r.queues.through() == r.queues.last_step for r in replicas
                )
                if ranks_saved and servers_drained():
                    self.skipped_seconds += CLOCK_RATE * max(
                        0.0, deadline - time.monotonic()
                    )
                    return
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, 1 / CLOCK_RATE))
                remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
