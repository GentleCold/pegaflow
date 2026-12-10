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
    clock.wait(5.0, [replica], drained)
    assert wall[0] == 105.0 and not drained.called
    replica.jobs.clear()
    clock.wait(86_405.0, [replica], drained)
    assert wall[0] == 107.0 and clock.skipped_seconds == 86_398.0
    clock.wait(86_405.25, [replica], drained)
    assert wall[0] == 107.25 and drained.call_count == 2
