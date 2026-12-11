"""Build the recorded Kimi view: page keys for both layouts and seekable chat bodies."""

import argparse
import base64
import gzip
import hashlib
import json
import multiprocessing
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from bodies import IMAGE_SHA
from k31_inputs import PROFILE, chat_options, page_hashes, tokenize
from replay_view import jsonl


def normalize(body, data_uri):
    from replay.payload import replace_image_urls_with_base64, sanitize_replay_payload

    images = replace_image_urls_with_base64(body, data_uri)
    sanitize_replay_payload(body)
    # The scheduler and the OpenAI chat server must see the same template arguments.
    body["chat_template_kwargs"] = chat_options(body)
    for key in ("thinking", "reasoning_effort"):
        body.pop(key, None)
    return images


def pack_body(body, sink, name, images):
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    compressed = gzip.compress(data, compresslevel=1, mtime=0)
    offset = sink.tell()
    sink.write(compressed)
    return {
        "pack": name,
        "offset": offset,
        "size": len(compressed),
        "images": images,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def encode_shard(source):
    rows = []
    pack_name = source.stem + ".gz"
    with source.open("rb") as raw, (packs / pack_name).open("xb") as sink:
        for line in raw:
            rec = json.loads(line)
            body = json.loads(json.loads('"' + rec["request_body"] + '"'))
            images = normalize(body, data_uri)
            ids, spans = tokenize(body, tokenizer, vision)
            if len(spans) != images:
                raise ValueError("Number of encoded images differs from the payload")
            salt = body.get("cache_salt")
            rows.append(
                (
                    hashlib.sha256(rec["request_id"].encode()).hexdigest(),
                    hashlib.sha256(rec["session_gen_id"].encode()).hexdigest(),
                    round(datetime.fromisoformat(rec["send_ts"]).timestamp() * 1000),
                    int(rec["e2e_latency_ms"]),
                    int(rec["ttft_ms"] or 0),
                    len(ids),
                    page_hashes(ids, spans, 1408, salt),
                    page_hashes(ids, spans, 768, salt),
                    pack_body(body, sink, pack_name, images),
                )
            )
    return rows


def publish(out, rows):
    """Write the recorded view: one serial session per `session_gen_id`."""
    rows.sort(key=lambda r: r[2])
    if len(rows) != len({r[0] for r in rows}):
        raise ValueError("Duplicate source request")
    root = out / "full"
    (root / "k3").mkdir(parents=True)
    (root / "packs").symlink_to("../packs")
    origin = rows[0][2]
    groups = defaultdict(list)
    seen = set()
    hits = total = images = max_images = 0
    with (
        (root / "drive.jsonl").open("w") as drive,
        (root / "payload-index.jsonl").open("w") as payload,
    ):
        for i, (_, session, ms, duration, _, length, pro, k3, entry) in enumerate(rows):
            if len(pro) != length // 1408 or len(k3) != length // 768 or duration < 0:
                raise ValueError("Invalid encoded row")
            si = groups.setdefault(session, (len(groups), []))[0]
            t0 = (ms - origin) / 1000
            jsonl(
                drive,
                {
                    "si": si,
                    "sid": 0,
                    "j": len(groups[session][1]),
                    "t0": t0,
                    "t1": t0 + duration / 1000,
                    "prompt": length,
                    "global_id": i,
                },
            )
            jsonl(payload, entry)
            groups[session][1].append(i)
            total += length
            images += entry["images"] > 0
            max_images = max(max_images, entry["images"])
            cap = (length - 1) // 1408
            while cap and pro[cap - 1] not in seen:
                cap -= 1
            hits += cap * 1408
            seen.update(pro)
    for path, page, col in ((root, 1408, 6), (root / "k3", 768, 7)):
        with (path / "work.jsonl").open("w") as dst:
            for si, ids in groups.values():
                jsonl(
                    dst,
                    {
                        "si": si,
                        "compact": True,
                        "global_page_hashes": True,
                        "page_tokens": page,
                        "reqs": [[0, 0, j, rows[i][col]] for j, i in enumerate(ids)],
                    },
                )
    info = {
        "requests": len(rows),
        "sessions": len(groups),
        "prompt_tokens": total,
        "reusable_tokens": hits,
        "image_requests": images,
        "max_images": max_images,
        "image_sha256": IMAGE_SHA,
        "drive_sha256": hashlib.sha256((root / "drive.jsonl").read_bytes()).hexdigest(),
        "payload_index_sha256": hashlib.sha256(
            (root / "payload-index.jsonl").read_bytes()
        ).hexdigest(),
    }
    (root / "input-profile.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


def main():
    global data_uri, tokenizer, vision, packs
    from replay.payload import load_b64_image_data_uri
    from transformers import AutoImageProcessor, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Annotated archive session/ directory"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--b64-image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError(args.output)
    data_uri = load_b64_image_data_uri(args.b64_image)
    if (
        hashlib.sha256(
            base64.b64decode(data_uri.split(",", 1)[1], validate=True)
        ).hexdigest()
        != IMAGE_SHA
    ):
        raise ValueError("Expected the frozen llm-deploy-ops 128x128 PNG")
    kwargs = {"trust_remote_code": True, "revision": PROFILE["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, **kwargs)
    tokenizer._encode_text_piece = lru_cache(4096)(tokenizer._encode_text_piece)
    vision = AutoImageProcessor.from_pretrained(args.checkpoint, **kwargs)
    files = sorted(args.source.glob("*.jsonl"))
    if not files:
        raise ValueError("Missing annotated capture shards")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "kimi"
        packs = stage / "packs"
        packs.mkdir(parents=True)
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            rows = [r for batch in pool.map(encode_shard, files) for r in batch]
        publish(stage, rows)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
