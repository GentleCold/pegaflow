"""Run with the replay vLLM interpreter and its connector on PYTHONPATH."""

from collections import deque
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from native_engine import Replica


def test_pending_save_does_not_refill_empty_forward_slot():
    scheduler = Mock()
    scheduler.should_schedule.return_value = True
    scheduler.has_unfinished_requests.return_value = False
    scheduler.has_finished_requests.return_value = False
    replica = NS(
        sched=scheduler,
        conn=Mock(),
        saves=deque(),
        jobs=deque([object()]),
        queues=Mock(),
    )
    Replica.schedule(replica, 0)
    scheduler.schedule.assert_not_called()
    replica.queues.wait_for_saves.assert_not_called()

    replica.jobs.clear()
    # Stop at the scheduling boundary after the outstanding saves are acknowledged.
    scheduler.schedule.side_effect = StopIteration
    with TestCase().assertRaises(StopIteration):
        Replica.schedule(replica, 1)
    scheduler.schedule.assert_called_once_with()


def test_copy_completion_releases_its_step_and_following_empty_steps():
    replica = Replica.__new__(Replica)
    replica.queues = Mock()
    replica.rank_save_bytes = {(10, 1), (0, 15)}
    replica.timing = {"save_start_seconds": 1, "save_seconds_per_byte": 0.1}
    replica.saves = deque()
    save = NS(saves=[(0, b"a", 0), (1, b"b", 1), (1, b"c", 2)])
    empty = NS(saves=[])
    replica.enqueue_save(7, save, 7)
    replica.enqueue_save(8, empty, 8)
    replica.finish_saves(10.99)
    replica.queues.submit.assert_not_called()
    replica.finish_saves(11)
    assert [call.args[0] for call in replica.queues.submit.call_args_list] == [
        save,
        empty,
    ]
