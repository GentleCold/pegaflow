"""Capture vLLM prefill counters and score one HTTP replay run like a simulator cell.

    python http_score.py RUN > RUN/result.json

RUN holds http/requests.jsonl from http_replay.py, prefill.jsonl from the
middleware, vllm-0.log, and optionally gpu-util.txt (epoch seconds, then percent
per GPU) and metrics-N.txt (final server metrics per node).
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

MEMBER = re.compile(
    r"Cross-node member query req=(\S+) "
    r"outcome=(same_hit|both_miss|different_positive|one_miss)"
)
SERVER_COUNTERS = (
    "pegaflow_pool_capacity_bytes",
    "pegaflow_pool_used_bytes",
    "pegaflow_pool_alloc_failures_total",
    "pegaflow_cache_resident_bytes",
    "pegaflow_cache_block_evictions_total",
)


class CapturePrefill:
    """Install on the API server with --middleware http_score.CapturePrefill."""

    def __init__(self, app):
        from vllm.v1.engine.output_processor import RequestState

        self.app = app
        output = Path(os.environ["K31_COUNTERS"])
        observe = RequestState.observe_prefill

        def capture(state, step):
            observe(state, step)
            stats = step.prefill_stats
            if stats is not None:
                with output.open("a") as dst:
                    print(
                        json.dumps(
                            [
                                state.external_req_id,
                                stats.num_prompt_tokens,
                                stats.num_local_cached_tokens,
                                stats.num_external_cached_tokens,
                            ]
                        ),
                        file=dst,
                    )

        RequestState.observe_prefill = capture

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)


def score(run):
    with (run / "http/requests.jsonl").open() as f:
        requests = {r["x_request_id"]: r for r in map(json.loads, f)}
    seen = set()
    hits = total = 0
    with (run / "prefill.jsonl").open() as f:
        for req, prompt, gpu, external in map(json.loads, f):
            # The chat frontend uses the harness HTTP request ID ahead of the body ID.
            key = req.removeprefix("chatcmpl-").removesuffix("-0")
            if key not in requests:
                continue
            if (
                key in seen
                or requests[key]["prompt"] != prompt
                or gpu
                or not 0 <= external <= prompt
            ):
                raise ValueError(f"Invalid external-only prefill counters for {key}")
            seen.add(key)
            total += prompt
            hits += external
    if not seen or seen != requests.keys():
        raise ValueError("Missing per-request prefill counters")
    start = min(r["start_ns"] for r in requests.values())
    span = (max(r["end_ns"] for r in requests.values()) - start) / 1e9
    waits = sorted(r["ttft"] for r in requests.values())
    members = {}
    with (run / "vllm-0.log").open(errors="replace") as f:
        for line in f:
            if found := MEMBER.search(line):
                members[found[1]] = found[2]
    result = dict(
        requests=len(seen),
        prompt_tok=total,
        external_tokens=hits,
        ext_pct=round(100 * hits / total, 2),
        span_seconds=round(span, 1),
        ttft_p50=round(waits[len(waits) // 2], 3),
        ttft_p95=round(waits[len(waits) * 95 // 100], 3),
        ttft_p99=round(waits[len(waits) * 99 // 100], 3),
        input_tokens_per_s=round(total / span, 1),
        member_outcomes=dict(Counter(members.values())),
    )
    if (run / "gpu-util.txt").exists():
        samples = [
            float(value)
            for at, *values in map(str.split, (run / "gpu-util.txt").open())
            if start / 1e9 <= float(at) <= start / 1e9 + span
            for value in values
        ]
        result["gpu_busy_pct"] = round(sum(samples) / len(samples), 2)
    result["servers"] = []
    for path in sorted(run.glob("metrics-*.txt")):
        text = path.read_text()
        result["servers"].append(
            {
                name: int(
                    sum(
                        float(v)
                        for v in re.findall(
                            rf"^{name}(?:\{{[^}}]*\}})?\s+([+0-9.eE-]+)$", text, re.M
                        )
                    )
                )
                for name in SERVER_COUNTERS
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(score(parser.parse_args().run), indent=2))
