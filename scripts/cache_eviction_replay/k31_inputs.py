"""Prepare K3.1 Pro cache keys from model inputs and measured or simulated image inputs."""

import argparse
import base64
import hashlib
import io
import json
import multiprocessing
import shutil
import struct
import sys
import tempfile
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

PROFILE = json.loads(Path(__file__).with_name("k31-prefill.json").read_text())
MODEL = PROFILE["model"]


def chat_options(body):
    opts = dict(body.get("chat_template_kwargs") or {})
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        if "type" in thinking:
            opts.setdefault("thinking", thinking["type"] != "disabled")
        if "effort" in thinking:
            opts.setdefault("thinking_effort", thinking["effort"])
    elif isinstance(thinking, bool):
        opts.setdefault("thinking", thinking)
    enabled = opts.pop("enable_thinking", None)
    if enabled is not None:
        opts.setdefault("thinking", enabled)
    effort = opts.pop("reasoning_effort", body.get("reasoning_effort"))
    if effort == "none":
        opts.setdefault("thinking", False)
    elif effort is not None:
        opts.setdefault("thinking_effort", effort)
    if body.get("response_format") is not None:
        opts.setdefault("response_format", body["response_format"])
    return opts


def media_items(messages):
    for message in messages:
        parts = message.get("content")
        if not isinstance(parts, list):
            continue
        ordinal = 0
        for part in parts:
            if part["type"] == "text":
                continue
            if part["type"] != "image_url":
                raise ValueError("Unsupported media type in K3.1 Pro capture")
            ref = part["image_url"]
            yield message, ordinal, ref["url"] if isinstance(ref, dict) else ref
            ordinal += 1


@lru_cache(maxsize=1024)
def simulated_tokens(key, count):
    # These replay-only IDs go into the prefix fingerprint, never into a model.
    data = hashlib.shake_256(key.encode("ascii")).digest(count * 4)
    return struct.unpack(f"<{count}I", data)


def simulated_identity(message, ordinal, session_id, ref):
    call = message.get("tool_call_id")
    if message.get("role") == "tool" and call and session_id:
        identity = ["tool", session_id, call, ordinal]
    else:
        identity = ["reference", ref]
    return (
        "sim-"
        + hashlib.sha256(
            json.dumps(identity, separators=(",", ":")).encode()
        ).hexdigest()
    )


def image_record(ref, manifest):
    if ref.startswith("data:"):
        from PIL import Image

        head, data = ref.split(",", 1)
        if not head.endswith(";base64"):
            raise ValueError("Unsupported image data URI")
        content = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            return image.width, image.height, hashlib.sha256(content).hexdigest()
    key = hashlib.sha256(ref.encode()).hexdigest()
    if key not in manifest:
        raise ValueError(
            "Missing image dimensions and stable media ID for reference " + key
        )
    meta = manifest[key]
    return meta["width"], meta["height"], meta["media_id"]


def tokenize(
    body,
    tokenizer,
    vision,
    manifest,
    *,
    simulated_size=None,
    session_id=None,
    stats=None,
):
    if body.get("mm_processor_kwargs"):
        raise ValueError("Capture resolved model inputs for nondefault MM processing")
    messages = body["messages"]
    raw_media = list(media_items(messages))
    if raw_media and any(m["role"] == "tool" for m in messages):
        # The pinned template reorders parallel tool results. Match its order before
        # pairing the image dimensions and identifiers with the rendered positions.
        package = type(tokenizer).__module__.rpartition(".")[0]
        encoding = import_module(f"{package}.encoding_k3")
        messages = encoding.normalize_xtml_tool_result_messages(messages)
        raw_media = media_items(messages)
    prompts, media = [], []
    simulated_count = 0
    for message, ordinal, ref in raw_media:
        synthetic = (
            simulated_size is not None
            and not ref.startswith("data:")
            and hashlib.sha256(ref.encode()).hexdigest() not in manifest
        )
        if synthetic:
            width, height = simulated_size
            key = simulated_identity(message, ordinal, session_id, ref)
            simulated_count += 1
        else:
            width, height, key = image_record(ref, manifest)
        if width <= 0 or height <= 0 or not isinstance(key, str) or not key:
            raise ValueError("Invalid image dimensions or media ID")
        count = vision.get_resize_config(
            {"type": "image", "image": SimpleNamespace(size=(width, height))}
        )["num_tokens"]
        prompts.append(vision.make_image_prompt(width, height))
        media.append((key, count, synthetic))
        if synthetic and stats is not None:
            stats["simulated_vision_tokens"] += count
    if stats is not None:
        stats["image_references"] += len(media)
        stats["requests_with_images"] += bool(media)
        stats["simulated_image_references"] += simulated_count
        stats["requests_with_simulated_images"] += bool(simulated_count)
    ids = tokenizer.apply_chat_template(
        messages,
        tools=body.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        image_prompts=prompts,
        **chat_options(body),
    )
    if not media:
        return ids, []
    begin, pad, end = tokenizer.convert_tokens_to_ids(
        ["<|media_begin|>", "<|media_pad|>", "<|media_end|>"]
    )
    positions = [i for i, token in enumerate(ids) if token == begin]
    if len(positions) != len(media):
        raise ValueError("Media placeholders and resolved images differ")
    result, spans, prev = [], [], 0
    for pos, (key, count, synthetic) in zip(positions, media, strict=True):
        stop = ids.index(end, pos + 1) + 1
        part = ids[pos:stop]
        if part.count(pad) != 1:
            raise ValueError("Expected one unexpanded pad per image")
        pad_at = part.index(pad)
        result.extend(ids[prev:pos])
        # vLLM's mm_position covers the entire replacement, including resolution and end tag.
        spans.append((len(result), len(part) - 1 + count, key))
        result.extend(part[:pad_at])
        result.extend(simulated_tokens(key, count) if synthetic else [pad] * count)
        result.extend(part[pad_at + 1 :])
        prev = stop
    result.extend(ids[prev:])
    return result, spans


def page_hashes(ids, spans, page_tokens, salt=None):
    # Model input equality is preserved. Archive keys need not match vLLM's wire digest.
    if page_tokens <= 0:
        raise ValueError("Page size must be positive")
    previous_end = 0
    for offset, length, identifier in spans:
        if not (
            previous_end <= offset < offset + length <= len(ids)
            and isinstance(identifier, str)
            and identifier
        ):
            raise ValueError("Invalid multimodal span or media ID")
        previous_end = offset + length
    tokens = array("I", ids)
    if tokens.itemsize != 4:
        raise ValueError("Expected 32-bit unsigned model tokens")
    if sys.byteorder != "little":
        tokens.byteswap()
    payload = memoryview(tokens).cast("B")
    parent = hashlib.sha256(
        json.dumps([MODEL, salt], separators=(",", ":")).encode()
    ).digest()
    keys = []
    for first in range(0, len(ids) - page_tokens + 1, page_tokens):
        end = first + page_tokens
        media = [
            (key, offset - first)
            for offset, length, key in spans
            if offset < end and offset + length > first
        ]
        h = hashlib.sha256(parent)
        h.update(payload[4 * first : 4 * end])
        h.update(json.dumps(media, separators=(",", ":")).encode())
        parent = h.digest()
        keys.append(int.from_bytes(parent[:8], "little"))
    return keys


def read_chunk(
    job, tokenizer, vision, manifest, simulated_size, text_only, fixed_image=None
):
    shard, start, end = job
    rows = []
    stats = Counter()
    with ExitStack() as stack:
        source = stack.enter_context(shard.open("rb"))
        if fixed_image:
            from mixed_payload import normalize, pack_body

            data_uri, packs = fixed_image
            pack_name = f"{shard.stem}-{start}.gz"
            sink = stack.enter_context((packs / pack_name).open("xb"))
        if start:
            source.seek(start - 1)
            if source.read(1) != b"\n":
                source.readline()
        while source.tell() < end:
            line = source.readline()
            if not line:
                break
            rec = json.loads(line)
            body = json.loads(json.loads('"' + rec["request_body"] + '"'))
            if text_only and any(
                part["type"] != "text"
                for message in body["messages"]
                if isinstance(message.get("content"), list)
                for part in message["content"]
            ):
                rows.append((rec["request_id"], None))
                stats["excluded_media_requests"] += 1
                continue
            location = None
            if fixed_image:
                images = normalize(body, data_uri)
                location = pack_body(body, sink, pack_name, images)
            ids, spans = tokenize(
                body,
                tokenizer,
                vision,
                manifest,
                simulated_size=simulated_size,
                session_id=rec.get("session_gen_id") or rec.get("trace_id"),
                stats=stats,
            )
            keys = page_hashes(
                ids, spans, PROFILE["prefix_match_unit"], body.get("cache_salt")
            )
            rows.append((rec["request_id"], (len(ids), keys, location)))
    return rows, stats


def init_worker(*context):
    global _export_context
    _export_context = context


def read_worker(job):
    return read_chunk(job, *_export_context)


def prepare(
    source,
    old_export,
    drive_dir,
    output,
    tokenizer,
    vision,
    manifest,
    *,
    simulated_size=None,
    workers=1,
    text_only=False,
    fixed_image=None,
):
    page = PROFILE["prefix_match_unit"]
    if output.exists():
        raise FileExistsError(output)
    sources = sorted(source.glob("*.jsonl"))
    if not sources:
        raise ValueError("No shards in archive")
    result = {}
    stats = Counter()
    chunk_size = 128 * 1024**2
    jobs = []
    for path in sources:
        size = path.stat().st_size
        jobs.extend(
            (path, pos, min(pos + chunk_size, size))
            for pos in range(0, size, chunk_size)
        )
    context = (tokenizer, vision, manifest, simulated_size, text_only, fixed_image)
    if workers < 1:
        raise ValueError("workers must be positive")

    executor = (
        ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=init_worker,
            initargs=context,
        )
        if workers > 1
        else nullcontext()
    )
    with executor as pool:
        batches = (
            pool.map(read_worker, jobs)
            if pool
            else (read_chunk(job, *context) for job in jobs)
        )
        for rows, counts in batches:
            stats.update(counts)
            for rid, record in rows:
                if rid in result:
                    raise ValueError("Duplicate request ID in capture")
                result[rid] = record
    stats["requests"] = len(result) - stats["excluded_media_requests"]
    stats["prompt_tokens"] = sum(r[0] for r in result.values() if r is not None)
    with old_export.open() as src:
        ordered = [
            (r["ts"], r["req"], r["trace"], r["prompt"]) for r in map(json.loads, src)
        ]
        ordered.sort(key=lambda r: r[0])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "inputs"
        stage.mkdir()
        sessions, work = {}, defaultdict(list)
        turns = Counter()
        finishes = json.loads((drive_dir / "fin.json").read_text()) if text_only else {}
        kept_finishes = {}
        with (
            (drive_dir / "drive.jsonl").open() as src,
            (stage / "drive.jsonl").open("w") as out,
            (stage / "payload-index.jsonl").open("w")
            if fixed_image
            else nullcontext() as index,
        ):
            for (_, rid, trace, old_length), line in zip(ordered, src, strict=True):
                drive = json.loads(line)
                si = sessions.setdefault(trace, len(sessions))
                j = turns[si]
                turns[si] += 1
                if (si, 0, j, old_length) != (
                    drive["si"],
                    drive["sid"],
                    drive["j"],
                    drive["prompt"],
                ):
                    raise ValueError("Request identity and timing input differ")
                record = result.pop(rid)
                if record is None:
                    continue
                length, keys, location = record
                if index:
                    index.write(json.dumps(location, separators=(",", ":")) + "\n")
                if text_only:
                    key = f"{si}/0/{j}"
                    kept_finishes[key] = finishes[key]
                work[si].append([0, 0, j, keys])
                out.write(json.dumps({**drive, "prompt": length}) + "\n")
        if result or not work:
            raise ValueError("Input request coverage differs from the timing capture")
        with (stage / "work.jsonl").open("w") as out:
            for si, reqs in work.items():
                out.write(
                    json.dumps(
                        dict(
                            si=si,
                            compact=True,
                            global_page_hashes=True,
                            page_tokens=page,
                            model=MODEL,
                            revision=PROFILE["revision"],
                            reqs=reqs,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        if text_only:
            (stage / "fin.json").write_text(json.dumps(kept_finishes))
        else:
            shutil.copyfile(drive_dir / "fin.json", stage / "fin.json")
        (stage / "input-profile.json").write_text(
            json.dumps(
                dict(
                    model=MODEL,
                    revision=PROFILE["revision"],
                    simulated_image_size=simulated_size,
                    text_only=text_only,
                    **stats,
                ),
                indent=2,
            )
            + "\n"
        )
        stage.rename(output)
    return stats


def main():
    from transformers import AutoImageProcessor, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old_export", "drive_dir", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--media-manifest", type=Path)
    parser.add_argument("--checkpoint", default=MODEL)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--text-only",
        action="store_true",
        help="keep requests with text-only histories",
    )
    selection.add_argument(
        "--simulate-missing-images",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="replace unresolved URLs with deterministic synthetic visual tokens at this assumed size",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="archive export processes (Linux/macOS)"
    )
    opts = parser.parse_args()
    if opts.simulate_missing_images and min(opts.simulate_missing_images) <= 0:
        parser.error("assumed image width and height must be positive")
    manifest = (
        json.loads(opts.media_manifest.read_text()) if opts.media_manifest else {}
    )
    checkpoint = dict(revision=PROFILE["revision"], trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint, **checkpoint)
    # The Pro template repeatedly re-encodes identical message segments across turns.
    tokenizer._encode_text_piece = lru_cache(maxsize=4096)(tokenizer._encode_text_piece)
    vision = AutoImageProcessor.from_pretrained(opts.checkpoint, **checkpoint)
    prepare(
        opts.source,
        opts.old_export,
        opts.drive_dir,
        opts.output,
        tokenizer,
        vision,
        manifest,
        simulated_size=opts.simulate_missing_images,
        workers=opts.workers,
        text_only=opts.text_only,
    )


if __name__ == "__main__":
    main()
