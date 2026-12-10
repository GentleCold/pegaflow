"""Capture vLLM prefill counters and score one verified HTTP hour run."""

import argparse
import json
import os
from pathlib import Path


class CapturePrefill:
    """Install on the API server with --middleware hour_prefill.CapturePrefill."""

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


def score(artifacts, prefill):
    with (artifacts / "requests.jsonl").open() as f:
        requests = {r["x_request_id"]: r["prompt"] for r in map(json.loads, f)}
    seen = set()
    hits = total = 0
    with prefill.open() as f:
        for req, prompt, gpu, external in map(json.loads, f):
            # The chat frontend uses the harness HTTP request ID ahead of the body ID.
            key = req.removeprefix("chatcmpl-").removesuffix("-0")
            if key not in requests:
                continue
            if (
                key in seen
                or requests[key] != prompt
                or gpu
                or not 0 <= external <= prompt
            ):
                raise ValueError(f"Invalid external-only prefill counters for {key}")
            seen.add(key)
            total += prompt
            hits += external
    if not seen or seen != requests.keys():
        raise ValueError("Missing per-request prefill counters")
    return {
        "requests": len(seen),
        "prompt_tokens": total,
        "external_tokens": hits,
        "external_hit_pct": 100 * hits / total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("prefill", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.artifacts, args.prefill), indent=2))
