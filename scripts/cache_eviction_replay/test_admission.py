from admission import Admission


def test_free_slots_take_the_earliest_request_whose_predecessors_returned():
    rows = [
        {"si": 0, "sid": 0, "j": 0},
        {"si": 0, "sid": 0, "j": 1},
        {"si": 1, "sid": 0, "j": 0},
        # A second stream of the same tree joins after the first stream's turn.
        {"si": 1, "sid": 1, "j": 0, "after": [[1, 0, 0]]},
        {"si": 2, "sid": 0, "j": 0},
    ]
    queue = Admission(rows, concurrency=2)
    assert queue.take() == [0, 2]
    assert queue.take() == []
    queue.complete(2)
    # Request 1 still waits for request 0, so the slot goes to request 3.
    assert queue.take() == [3]
    queue.complete(0)
    assert queue.take() == [1]
    queue.complete(3)
    assert queue.take() == [4]
    for n in (1, 4):
        queue.complete(n)
    assert queue.take() == [] and not queue.pending
