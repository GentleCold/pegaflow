from cluster import replay_clock


def test_gc_runs_at_each_crossed_minute_before_the_tick_time():
    events = []
    clock = replay_clock.ReplayClock(events.append, lambda: events.append("gc"))
    for seconds in (59, 60, 61, 812):
        clock.publish(seconds / replay_clock.TICK_SECONDS)
    assert [e if e == "gc" else round(e) for e in events] == [
        59,
        60,
        "gc",
        60,
        61,
        780,
        "gc",
        812,
    ]
