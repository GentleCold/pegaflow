from types import SimpleNamespace
from unittest.mock import Mock

from cluster import replay_clock


def test_trace_clock_waits_for_work_then_skips_only_the_remaining_gap(monkeypatch):
    wall = [100.0]
    monkeypatch.setattr(replay_clock.time, "monotonic", lambda: wall[0])
    monkeypatch.setattr(
        replay_clock.time, "sleep", lambda s: wall.__setitem__(0, wall[0] + s)
    )
    clock = replay_clock.ReplayClock(wall[0])
    replica = SimpleNamespace(
        jobs=[1],
        io=[],
        sched=SimpleNamespace(has_requests=lambda: False),
        queues=SimpleNamespace(through=Mock(side_effect=[1, 2, 2]), last_step=2),
    )
    drained = Mock(side_effect=[False, True])
    clock.wait(5.0 * replay_clock.CLOCK_RATE, [replica], drained)
    assert wall[0] == 105.0 and not drained.called
    replica.jobs.clear()
    clock.wait(86_405.0 * replay_clock.CLOCK_RATE, [replica], drained)
    assert wall[0] == 105 + 2 / replay_clock.CLOCK_RATE
    assert clock.skipped_seconds == 86_400 * replay_clock.CLOCK_RATE - 2
    replica.jobs.append(1)
    clock.wait(86_405.25 * replay_clock.CLOCK_RATE, [replica], drained)
    assert wall[0] == 105.25 + 2 / replay_clock.CLOCK_RATE and drained.call_count == 2


def test_gc_uses_only_elapsed_minutes_before_the_next_request():
    clock = replay_clock.ReplayClock(0)
    events = []
    for t in (59, 60, 61, 812.25):
        clock.publish(t, events.append, lambda: events.append("gc"))
    assert events == [59, 60, "gc", 60, 61, 780, "gc", 812.25]
