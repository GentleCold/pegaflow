"""Build K3.1 Pro simulation inputs and seekable chat bodies from the same capture."""

import argparse
import base64
import gzip
import hashlib
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from k31_inputs import PROFILE, chat_options, page_hashes, tokenize
from mixed_views import IMAGE_SHA, publish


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


def read_body(root, entry):
    with (root / "packs" / entry["pack"]).open("rb") as src:
        src.seek(entry["offset"])
        data = gzip.decompress(src.read(entry["size"]))
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Chat body and frozen index disagree")
    return json.loads(data)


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
