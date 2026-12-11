from types import SimpleNamespace
from unittest.mock import Mock

from cluster import replay_clock


def test_idle_jump_flushes_new_work_only(monkeypatch):
    monkeypatch.setattr(replay_clock.time, "sleep", lambda _: None)
    clock = replay_clock.ReplayClock()
    replica = SimpleNamespace(
        jobs=[1], io=[], saves=[], sched=Mock(), queues=Mock(last_step=2)
    )
    replica.sched.has_requests.return_value = False
    drained = Mock(side_effect=[False, True, True])
    clock.wait(5, [replica], drained)
    drained.assert_not_called()
    replica.jobs.clear()
    clock.wait(105, [replica], drained)
    clock.wait(185, [replica], drained)
    assert drained.call_count == 2 and clock.skipped_seconds == 180
    replica.queues.last_step += 1
    clock.wait(200, [replica], drained)
    assert drained.call_count == 3


def test_gc_uses_only_elapsed_minutes_before_the_next_request():
    clock = replay_clock.ReplayClock()
    events = []
    for t in (59, 60, 61, 812.25):
        clock.publish(t, events.append, lambda: events.append("gc"))
    assert events == [59, 60, "gc", 60, 61, 780, "gc", 812.25]
