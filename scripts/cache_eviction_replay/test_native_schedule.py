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
    replica = NS(sched=scheduler, conn=Mock(), jobs=deque([object()]), queues=Mock())
    Replica.schedule(replica, 0)
    scheduler.schedule.assert_not_called()
    replica.queues.wait_for_saves.assert_not_called()

    replica.jobs.clear()
    # Stop at the scheduling boundary after the outstanding saves are acknowledged.
    scheduler.schedule.side_effect = StopIteration
    with TestCase().assertRaises(StopIteration):
        Replica.schedule(replica, 1)
    replica.queues.wait_for_saves.assert_called_once_with()
