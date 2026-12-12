"""Run with the replay vLLM interpreter and its connector on PYTHONPATH."""

from collections import deque
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from native_engine import Batch, Replica


def test_pending_save_does_not_refill_empty_forward_slot():
    scheduler = Mock()
    scheduler.should_schedule.return_value = True
    scheduler.has_unfinished_requests.return_value = False
    scheduler.has_finished_requests.return_value = False
    replica = NS(sched=scheduler, conn=Mock(), jobs=deque([object()]))
    Replica.schedule(replica, 0)
    scheduler.schedule.assert_not_called()

    replica.jobs.clear()
    # Stop at the scheduling boundary after the outstanding saves are acknowledged.
    scheduler.schedule.side_effect = StopIteration
    with TestCase().assertRaises(StopIteration):
        Replica.schedule(replica, 1)
    scheduler.schedule.assert_called_once_with()


def test_loads_return_with_the_next_batch_and_saves_follow_the_scheduler_update():
    events = []
    replica = Replica.__new__(Replica)
    replica.sched = NS(
        requests={}, update_from_output=lambda _, out: events.append(("update", out))
    )
    replica.queues = NS(through=lambda: 6, submit=lambda plan: events.append("save"))
    replica.server = NS(load=lambda instance, loads: len(loads))
    replica.instance = "sim"
    replica.stats = {"loads": 0}
    replica.loading = set()
    replica.busy_ticks = 0
    load = NS(req_id="7")
    plans = [NS(loads=[load], saves=[]), NS(loads=[], saves=[])]
    replica.jobs = deque(
        Batch(NS(kv_connector_metadata=NS(plan=plan)), [], []) for plan in plans
    )
    assert replica.complete(1) == [] and replica.complete(2) == []
    received = [
        e[1].kv_connector_output.finished_recving for e in events if e != "save"
    ]
    assert received == [set(), {"7"}]
    assert [e if e == "save" else e[0] for e in events] == ["update", "save"] * 2
    assert replica.stats["loads"] == 1 and not replica.loading


def test_only_a_useful_tokenless_batch_skips_the_forward_pass():
    def batch(ids=(), loads=()):
        plan = NS(loads=list(loads), saves=[])
        return Batch(NS(kv_connector_metadata=NS(plan=plan)), list(ids), [])

    cases = [
        ("forward pass", [batch(["1"])], set(), False),
        ("lone and idle", [batch()], set(), False),
        ("issues loads", [batch(loads=[1])], set(), True),
        ("reports loads", [batch()], {"7"}, True),
        ("ahead of a forward pass", [batch(), batch(["1"])], set(), True),
        ("ahead of an idle batch", [batch(), batch()], set(), False),
    ]
    for name, jobs, loading, expected in cases:
        replica = NS(jobs=deque(jobs), loading=loading)
        assert Replica.skips_forward(replica) is expected, name
