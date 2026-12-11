"""Replay a replay_view.py list over HTTP in the shared admission order.

    python http_replay.py VIEW OUTPUT --base-url URL --model NAME

Every request generates one output token. OUTPUT/requests.jsonl gets one row
per response whose prompt length matched the view.
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

import aiohttp
from admission import Admission
from bodies import read_body


async def send(session, url, root, row, entry, model):
    body = await asyncio.to_thread(read_body, root, entry)
    body.pop("max_completion_tokens", None)
    body.pop("stream_options", None)
    # One output token ends the request after prefill. The prefix must come
    # from the external cache, so the GPU prefix lookup is skipped.
    body.update(
        model=model,
        stream=False,
        max_tokens=1,
        temperature=0,
        n=1,
        kv_transfer_params={"replay_local_read": False},
    )
    request_id = uuid.uuid4().hex
    start = time.time_ns()
    try:
        async with session.post(
            url, json=body, headers={"X-Request-Id": request_id}
        ) as response:
            reply = await response.read()
            status = response.status
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        return f"{type(exc).__name__}: {exc}"
    end = time.time_ns()
    if status != 200:
        return f"HTTP {status}: {reply[:200]!r}"
    usage = json.loads(reply)["usage"]
    if usage["prompt_tokens"] != row["prompt"] or usage["completion_tokens"] != 1:
        raise ValueError(f"Invalid usage for turn {row}: {usage}")
    return {
        "si": row["si"],
        "sid": row["sid"],
        "j": row["j"],
        "x_request_id": request_id,
        "start_ns": start,
        "end_ns": end,
        "prompt": row["prompt"],
        # With one output token the response ends at the first token.
        "ttft": (end - start) / 1e9,
    }


async def replay(a):
    with (a.root / "drive.jsonl").open() as src:
        rows = list(map(json.loads, src))
    with (a.root / "payload-index.jsonl").open() as src:
        index = list(map(json.loads, src))
    if len(index) != len(rows):
        raise ValueError("The payload index does not follow the request list")
    profile = json.loads((a.root / "input-profile.json").read_text())
    queue = Admission(rows, profile["concurrency"])
    headers = {}
    if os.environ.get("REPLAY_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["REPLAY_API_KEY"]
    url = a.base_url.rstrip("/") + "/v1/chat/completions"
    running = {}
    completed = failed = 0
    progress = time.monotonic()
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None, sock_read=a.timeout),
        headers=headers,
    ) as session:
        with (a.output / "requests.jsonl").open("w") as out:
            while queue.pending:
                for n in queue.take():
                    task = asyncio.create_task(
                        send(session, url, a.root, rows[n], index[n], a.model)
                    )
                    running[task] = n
                done, _ = await asyncio.wait(
                    running, timeout=30, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    n = running.pop(task)
                    result = task.result()
                    if isinstance(result, str):
                        failed += 1
                        print(f"request {n} failed: {result}", flush=True)
                    else:
                        completed += 1
                        print(json.dumps(result, separators=(",", ":")), file=out)
                    queue.complete(n)
                if time.monotonic() - progress >= 60:
                    progress = time.monotonic()
                    out.flush()
                    print(
                        f"{completed + failed}/{len(rows)} returned, "
                        f"{len(running)} in flight, {failed} failed",
                        flush=True,
                    )
    if failed * 100 > len(rows):
        raise ValueError(f"{failed} of {len(rows)} requests failed")
    print(f"{completed} responses verified, {failed} failed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="replay_view.py view with chat bodies")
    p.add_argument("output", type=Path, help="new output directory")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=float, default=3600, help="seconds without data")
    a = p.parse_args()
    os.umask(0o077)
    a.output.mkdir(parents=True, exist_ok=False)
    asyncio.run(replay(a))


if __name__ == "__main__":
    sys.exit(main())
