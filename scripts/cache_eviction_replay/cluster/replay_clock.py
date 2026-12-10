"""Pace native cache work against virtual events and skip drained intervals."""

import time

CLOCK = "drained-idle-v1"


class ReplayClock:
    def __init__(self, start):
        self.start = start
        self.skipped_seconds = 0.0

    def wait(self, event_time, replicas, servers_drained):
        deadline = self.start + event_time - self.skipped_seconds
        remaining = deadline - time.monotonic()
        if remaining > 1 and all(
            not r.jobs and not r.io and not r.sched.has_requests() for r in replicas
        ):
            while remaining > 1:
                ranks_saved = all(
                    r.queues.through() == r.queues.last_step for r in replicas
                )
                if ranks_saved and servers_drained():
                    self.skipped_seconds += max(0.0, deadline - time.monotonic())
                    return
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(remaining, 1.0))
                remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
