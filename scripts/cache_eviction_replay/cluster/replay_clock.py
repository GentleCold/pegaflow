"""Scheduler ticks as the replay clock."""

CLOCK = "scheduler-ticks-v1"
# A full 16,384-token prefill step of the TP8 GB300 replica takes 0.622 s, the
# median over ten HTTP runs. The servers read tick * TICK_SECONDS for lease,
# transfer-lock and in-flight ages.
TICK_SECONDS = 0.622
# The replay server holds each save's allocations for its GB300 copy time
# (21,762,048 bytes in 0.4279 ms), compressed by this factor.
COPY_BYTES_PER_SECOND = 21762048 / 0.0004279
COPY_SPEEDUP = 128


class ReplayClock:
    def __init__(self, set_time, collect):
        self.set_time = set_time
        self.collect = collect
        self.last_gc = 0

    def publish(self, tick):
        """Advance the servers' clock, collecting stale in-flight blocks at each crossed minute."""
        now = tick * TICK_SECONDS
        minute = int(now // 60) * 60
        if minute > self.last_gc:
            self.set_time(minute)
            self.collect()
            self.last_gc = minute
        self.set_time(now)
