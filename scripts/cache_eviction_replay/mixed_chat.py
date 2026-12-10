"""Replay a prepared full, quick or fork300 workload through OpenAI Chat Completions."""

import argparse
import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import defaultdict
from pathlib import Path

import aiohttp

from mixed_payload import read_body


async def replay(root, base_url, model, output, *, seconds=None, tag=None):
    profile = json.loads((root / "input-profile.json").read_bytes())
    index = (root / "payload-index.jsonl").read_bytes()
    if "payload_index_sha256" in profile:
        if hashlib.sha256(index).hexdigest() != profile["payload_index_sha256"]:
            raise ValueError("Frozen payload index has changed")
    cohort = (root / "selection.json").is_file()
    if cohort or profile.get("window") == "quick900":
        seconds = min(900, seconds) if seconds is not None else 900
    schedule = defaultdict(list)
    with (root / "drive.jsonl").open() as drive:
        for i, (row, entry) in enumerate(
            zip(map(json.loads, drive), index.splitlines(), strict=True)
        ):
            key = row["si"], row["sid"]
            if schedule[key] and schedule[key][-1][1]["j"] >= row["j"]:
                raise ValueError("Session turns are out of order")
            schedule[key].append((row.get("global_id", i), row, json.loads(entry)))
    url = base_url.rstrip("/") + "/v1/chat/completions"
    tag = tag or uuid.uuid4().hex
    headers = {}
    if os.environ.get("REPLAY_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["REPLAY_API_KEY"]
    start = time.monotonic()

    def now():
        return time.monotonic() - start

    failed = False

    def record(data):
        output.write(json.dumps(data, separators=(",", ":")) + "\n")
        output.flush()

    async with aiohttp.ClientSession(
        headers=headers,
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
    ) as client:

        async def session(turns):
            nonlocal failed
            for pos, (n, row, entry) in enumerate(turns):
                result = dict(
                    n=n,
                    session=row["si"],
                    turn=row["j"],
                    prompt=row["prompt"],
                    images=entry["images"],
                    t=row["t0"],
                )
                try:
                    await asyncio.sleep(max(0, row["t0"] - now()))
                    body = await asyncio.to_thread(read_body, root, entry)
                    body.update(
                        model=model, stream=True, stream_options={"include_usage": True}
                    )
                    req_id = f"k31-run-{tag}-{n}"
                    body["request_id"] = req_id
                    result["request_id"] = req_id
                    if cohort:
                        body.pop("max_completion_tokens", None)
                        body.update(
                            max_tokens=1,
                            temperature=0,
                            n=1,
                            kv_transfer_params={"replay_local_read": False},
                        )
                    if seconds is not None and now() >= seconds:
                        raise asyncio.CancelledError
                    result["dispatch"] = now()
                    async with client.post(
                        url,
                        json=body,
                        headers={"X-Request-Id": req_id},
                        allow_redirects=False,
                    ) as response:
                        result["http"] = response.status
                        if response.status != 200:
                            result["http_error"] = response.status
                        else:
                            async for line in response.content:
                                if not line.startswith(b"data:"):
                                    continue
                                message = line[5:].strip()
                                if message == b"[DONE]":
                                    result["done"] = True
                                    break
                                if not message:
                                    continue
                                event = json.loads(message)
                                if event.get("error"):
                                    result["stream_error"] = True
                                for choice in event.get("choices", []):
                                    delta = choice.get("delta", {})
                                    if any(
                                        delta.get(k)
                                        for k in (
                                            "content",
                                            "reasoning",
                                            "reasoning_content",
                                            "tool_calls",
                                        )
                                    ) or choice.get("finish_reason"):
                                        result.setdefault("first", now())
                                if usage := event.get("usage"):
                                    result.update(
                                        actual_prompt=usage["prompt_tokens"],
                                        completion=usage["completion_tokens"],
                                    )
                    result["ok"] = (
                        result.get("done", False)
                        and not result.get("stream_error")
                        and result.get("actual_prompt") == row["prompt"]
                        and (not cohort or result.get("completion") == 1)
                    )
                except asyncio.CancelledError:
                    result.update(ok=False, cutoff=True)
                except Exception as exc:
                    result.update(ok=False, client_error=type(exc).__name__)
                result["end"] = now()
                if seconds is not None and result["end"] >= seconds:
                    result.update(ok=False, cutoff=True)
                record(result)
                if not result["ok"]:
                    failed = True
                    for remaining, r, e in turns[pos + 1 :]:
                        record(
                            dict(
                                n=remaining,
                                session=r["si"],
                                turn=r["j"],
                                t=r["t0"],
                                prompt=r["prompt"],
                                images=e["images"],
                                ok=False,
                                end=result["end"],
                                **(
                                    {"cutoff": True}
                                    if result.get("cutoff")
                                    else {"blocked_by_predecessor": True}
                                ),
                            )
                        )
                    return

        jobs = [asyncio.create_task(session(turns)) for turns in schedule.values()]
        if jobs:
            _, pending = await asyncio.wait(jobs, timeout=seconds)
            for job in pending:
                job.cancel()
            await asyncio.gather(*jobs)
    return not failed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--base-url", required=True, help="test service URL before /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--seconds", type=float)
    p.add_argument("--tag", help="unique run label for joining server prefill counters")
    args = p.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        p.error("--seconds must be positive")
    os.umask(0o077)
    with args.output.open("x") as output:
        ok = asyncio.run(
            replay(
                args.root,
                args.base_url,
                args.model,
                output,
                seconds=args.seconds,
                tag=args.tag,
            )
        )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
