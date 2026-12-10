"""Run recorded Kimi chats with AgentX 1.0.14's fixed-schedule conversation strategy."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import uuid
from importlib.metadata import version
from pathlib import Path

from mixed_payload import read_body
from mixed_views import jsonl


def export(root, dst, model, tag):
    profile = json.loads((root / "input-profile.json").read_bytes())
    index = (root / "payload-index.jsonl").read_bytes()
    if hashlib.sha256(index).hexdigest() != profile["payload_index_sha256"]:
        raise ValueError("Changed payload index")
    drive_file = root / "drive.jsonl"
    if hashlib.sha256(drive_file.read_bytes()).hexdigest() != profile["drive_sha256"]:
        raise ValueError("Changed request order or timing")
    count = 0
    with drive_file.open() as drive:
        for row, entry in zip(
            map(json.loads, drive), map(json.loads, index.splitlines()), strict=True
        ):
            body = read_body(root, entry)
            body.update(
                model=model,
                stream=True,
                stream_options={"include_usage": True},
                request_id=f"k31-run-{tag}-{row['global_id']}",
            )
            if profile["window"] == "hour":
                body.pop("max_completion_tokens", None)
                body.update(
                    max_tokens=1,
                    temperature=0,
                    n=1,
                    kv_transfer_params={"replay_local_read": False},
                )
            jsonl(
                dst,
                {
                    "session_id": str(row["si"]),
                    "timestamp": round(row["t0"] * 1000),
                    "payload": body,
                },
            )
            count += 1
    if count != profile["requests"]:
        raise ValueError("Incomplete workload")
    return count


def verify_responses(root, output, tag):
    profile = json.loads((root / "input-profile.json").read_bytes())
    report = json.loads((output / "profile_export_aiperf.json").read_bytes())
    if (
        report["was_cancelled"]
        or report["error_summary"]
        or report["request_count"]["avg"] != profile["requests"]
    ):
        raise ValueError("Incomplete harness run or failed requests")
    with (root / "drive.jsonl").open() as src:
        expected = {(str(r["si"]), r["j"]): r for r in map(json.loads, src)}
    times = {}
    records = []
    with (output / "profile_export.jsonl").open() as src:
        for result in map(json.loads, src):
            meta, metrics = result["metadata"], result["metrics"]
            key = meta["conversation_id"], meta["turn_index"]
            req = expected[key]
            start, end = meta["request_start_ns"], meta["request_end_ns"]
            prompt = metrics["usage_prompt_tokens"]["value"]
            completion = metrics["usage_completion_tokens"]["value"]
            if (
                key in times
                or meta["was_cancelled"]
                or meta["context_overflow_skip"]
                or start > end
                or prompt != req["prompt"]
                or (profile["window"] == "hour" and completion != 1)
            ):
                raise ValueError(f"Invalid response for turn {key}")
            times[key] = (start, end)
            records.append(
                {
                    "request_id": f"k31-run-{tag}-{req['global_id']}",
                    "x_request_id": meta["x_request_id"],
                    "start_ns": start,
                    "end_ns": end,
                    "prompt": prompt,
                    "completion": completion,
                }
            )
    if times.keys() != expected.keys() or len(
        {r["x_request_id"] for r in records}
    ) != len(records):
        raise ValueError("Missing responses from the frozen manifest")
    for (session, j), (start, _) in times.items():
        if j and start < times[session, j - 1][1]:
            raise ValueError(f"Overlapping responses in session {session} at turn {j}")
    with (output / "requests.jsonl").open("w") as dst:
        for record in records:
            jsonl(dst, record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path, help="New harness artifact directory")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--tokenizer", required=True, help="Trusted local Kimi tokenizer directory"
    )
    p.add_argument("--tag", default=None)
    a = p.parse_args()
    if version("agentx-harness") != "1.0.14":
        p.error("Install agentx-harness==1.0.14")
    os.umask(0o077)
    a.output.mkdir(parents=True, exist_ok=False)
    tag = a.tag or uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=a.output) as tmp:
        path = Path(tmp) / "replay.jsonl"
        with path.open("w") as out:
            count = export(a.root, out, a.model, tag)
        # The aiperf entry point in the AgentX wheel runs custom trace datasets
        # without the branded CLI's automatic leaderboard scenario preset.
        endpoint = {
            "url": a.base_url,
            "type": "chat",
            "streaming": True,
            "wait_for_model_timeout": 0,
        }
        if os.environ.get("REPLAY_API_KEY"):
            endpoint["api_key"] = "${REPLAY_API_KEY}"
        config = Path(tmp) / "profile.yaml"
        config.write_text(
            json.dumps(
                {
                    "schemaVersion": "2.0",
                    "benchmark": {
                        "model": a.model,
                        "endpoint": endpoint,
                        "tokenizer": {"name": a.tokenizer, "trust_remote_code": True},
                        "dataset": {
                            "type": "file",
                            "path": str(path.resolve()),
                            "format": "mooncake_trace",
                        },
                        "phases": {
                            "type": "fixed_schedule",
                            "requests": count,
                            "autoOffset": False,
                        },
                        "artifacts": {"dir": str(a.output.resolve())},
                    },
                }
            )
        )
        subprocess.run(
            [
                str(Path(sys.executable).with_name("aiperf")),
                "profile",
                "--config",
                str(config),
                "--ui-type",
                "simple",
            ],
            check=True,
        )
    verify_responses(a.root, a.output, tag)


if __name__ == "__main__":
    main()
