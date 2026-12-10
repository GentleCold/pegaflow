"""Run with the pinned agentx-harness environment on the replay host."""

import asyncio
import hashlib
import json

from cluster.turns import Turns
from harness_schedule import compile_turns


def test_late_parent_and_cross_stream_join(tmp_path):
    # Sessions A and B start together. A1's recorded timestamp expires during A0.
    # The additional child waits for both A1 and B0. Its second turn has a delay.
    rows = [
        {"si": 0, "sid": 0, "j": 0, "t0": 0, "t1": 5},
        {"si": 1, "sid": 0, "j": 0, "t0": 0, "t1": 8},
        {"si": 0, "sid": 0, "j": 1, "t0": 1, "t1": 2},
        {"si": 0, "sid": 1, "j": 0, "t0": 2, "t1": 4, "after": [[0, 0, 1], [1, 0, 0]]},
        {"si": 0, "sid": 1, "j": 1, "t0": 3, "t1": 4, "delay": 2},
    ]
    drive = tmp_path / "drive.jsonl"
    drive.write_text("".join(json.dumps(r) + "\n" for r in rows))
    events = asyncio.run(compile_turns(rows))
    (tmp_path / "turn-plan.json").write_text(
        json.dumps(
            {
                "harness": "1.0.14",
                "drive_sha256": hashlib.sha256(drive.read_bytes()).hexdigest(),
                "events": events,
            }
        )
    )
    assert list(Turns(rows, drive).projected_arrivals(rows)) == [
        (0, 0),
        (0, 1),
        (5, 2),
        (8, 3),
        (12, 4),
    ]
