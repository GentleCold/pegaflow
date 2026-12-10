"""Compile the official AgentX timing callbacks to replayable virtual-clock events."""

import argparse
import asyncio
import hashlib
import json
from collections import defaultdict, deque
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from aiperf.common.enums import CreditPhase
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.credit.structs import Credit
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.conversation_source import ConversationSource
from aiperf.timing.strategies.fixed_schedule import FixedScheduleStrategy


class VirtualClock:
    """Record what the harness issues at phase start and on each response return."""

    def __init__(self, index):
        self.index = index
        self.parent = None
        self.issued = deque()
        self.events = {}

    def issue_credit(self, turn):
        return turn

    def record(self, turn, absolute, delay):
        ref = self.index[turn.conversation_id, turn.turn_index]
        if ref in self.events:
            raise ValueError("Duplicate harness credit")
        self.events[ref] = (self.parent, absolute, delay)
        self.issued.append((ref, turn))

    def schedule_at_perf_sec(self, at, turn):
        self.record(turn, at, 0)

    def schedule_later(self, gap, turn):
        self.record(turn, 0, gap)

    def execute_async(self, turn):
        self.record(turn, 0, 0)


async def compile_turns(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[f"{r['si']}/{r['sid']}"].append((r["j"], i, r))
    metadata = []
    index = {}
    for session, entries in groups.items():
        turns = []
        for j, i, r in sorted(entries):
            if j != len(turns):
                raise ValueError("Missing or duplicate conversation turn")
            index[session, j] = i
            if j and "delay" in r:
                turns.append(TurnMetadata(delay_ms=r["delay"] * 1000))
            else:
                turns.append(TurnMetadata(timestamp_ms=r["t0"] * 1000))
        metadata.append(ConversationMetadata(conversation_id=session, turns=turns))
    dataset = DatasetMetadata(
        conversations=metadata, sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL
    )
    source = ConversationSource(dataset, None)
    clock = VirtualClock(index)
    strategy = FixedScheduleStrategy(
        config=SimpleNamespace(
            auto_offset_timestamps=False, fixed_schedule_start_offset=None
        ),
        conversation_source=source,
        scheduler=clock,
        credit_issuer=clock,
        lifecycle=SimpleNamespace(started_at_perf_ns=0, started_at_perf_sec=0.0),
        stop_checker=None,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()
    while clock.issued:
        clock.parent, turn = clock.issued.popleft()
        await strategy.handle_credit_return(
            Credit(
                id=clock.parent,
                issued_at_ns=0,
                phase=CreditPhase.PROFILING,
                conversation_id=turn.conversation_id,
                x_correlation_id=turn.x_correlation_id,
                turn_index=turn.turn_index,
                num_turns=turn.num_turns,
            )
        )
    if len(clock.events) != len(rows):
        raise ValueError("Incomplete harness credit coverage")
    return [clock.events[i] for i in range(len(rows))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("views", nargs="+", type=Path)
    a = p.parse_args()
    if version("agentx-harness") != "1.0.14":
        raise ValueError("Expected agentx-harness==1.0.14")
    for view in a.views:
        data = (view / "drive.jsonl").read_bytes()
        result = {
            "harness": "1.0.14",
            "drive_sha256": hashlib.sha256(data).hexdigest(),
            "events": asyncio.run(
                compile_turns(list(map(json.loads, data.splitlines())))
            ),
        }
        (view / "turn-plan.json").write_text(json.dumps(result, separators=(",", ":")))
        print(view, len(result["events"]), flush=True)


if __name__ == "__main__":
    main()
