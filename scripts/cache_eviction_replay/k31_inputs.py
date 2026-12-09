"""Prepare K3.1 Pro cache keys from model inputs and verified image metadata."""

import argparse
import base64
import hashlib
import io
import json
import shutil
import sys
import tempfile
from array import array
from collections import defaultdict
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


def media_items(body):
    for message in body["messages"]:
        parts = message.get("content")
        if isinstance(parts, list):
            for part in parts:
                if part["type"] == "text":
                    continue
                if part["type"] != "image_url":
                    raise ValueError("Unsupported media type in K3.1 Pro capture")
                ref = part["image_url"]
                yield ref["url"] if isinstance(ref, dict) else ref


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


def tokenize(body, tokenizer, vision, manifest):
    if body.get("mm_processor_kwargs"):
        raise ValueError("Capture resolved model inputs for nondefault MM processing")
    prompts, media = [], []
    for ref in media_items(body):
        width, height, key = image_record(ref, manifest)
        if width <= 0 or height <= 0 or not isinstance(key, str) or not key:
            raise ValueError("Invalid image dimensions or media ID")
        count = vision.get_resize_config(
            {"type": "image", "image": SimpleNamespace(size=(width, height))}
        )["num_tokens"]
        prompts.append(vision.make_image_prompt(width, height))
        media.append((key, count))
    ids = tokenizer.apply_chat_template(
        body["messages"],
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
    for pos, (key, count) in zip(positions, media, strict=True):
        stop = ids.index(end, pos + 1) + 1
        part = ids[pos:stop]
        if part.count(pad) != 1:
            raise ValueError("Expected one unexpanded pad per image")
        pad_at = part.index(pad)
        result.extend(ids[prev:pos])
        # vLLM's mm_position covers the entire replacement, including resolution and end tag.
        spans.append((len(result), len(part) - 1 + count, key))
        result.extend(part[:pad_at])
        result.extend([pad] * count)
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


def prepare(source, old_export, drive_dir, output, tokenizer, vision, manifest):
    page = PROFILE["prefix_match_unit"]
    if output.exists():
        raise FileExistsError(output)
    result = {}
    sources = sorted(source.glob("*.jsonl"))
    if not sources:
        raise ValueError("No shards in archive")
    for shard in sources:
        with shard.open() as lines:
            for line in lines:
                rec = json.loads(line)
                rid = rec["request_id"]
                if rid in result:
                    raise ValueError("Duplicate request ID in capture")
                body = json.loads(json.loads('"' + rec["request_body"] + '"'))
                ids, spans = tokenize(body, tokenizer, vision, manifest)
                keys = page_hashes(ids, spans, page, body.get("cache_salt"))
                result[rid] = (len(ids), keys)
    with old_export.open() as src:
        ordered = [
            (r["ts"], r["req"], r["trace"], r["prompt"]) for r in map(json.loads, src)
        ]
        ordered.sort(key=lambda r: r[0])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "inputs"
        stage.mkdir()
        sessions, work = {}, defaultdict(list)
        with (
            (drive_dir / "drive.jsonl").open() as src,
            (stage / "drive.jsonl").open("w") as out,
        ):
            for (_, rid, trace, old_length), line in zip(ordered, src, strict=True):
                drive = json.loads(line)
                si = sessions.setdefault(trace, len(sessions))
                j = len(work[si])
                if (si, 0, j, old_length) != (
                    drive["si"],
                    drive["sid"],
                    drive["j"],
                    drive["prompt"],
                ):
                    raise ValueError("Request identity and timing input differ")
                length, keys = result.pop(rid)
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
        shutil.copyfile(drive_dir / "fin.json", stage / "fin.json")
        stage.rename(output)


def main():
    from transformers import AutoImageProcessor, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old_export", "drive_dir", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--media-manifest", type=Path)
    parser.add_argument("--checkpoint", default=MODEL)
    opts = parser.parse_args()
    manifest = (
        json.loads(opts.media_manifest.read_text()) if opts.media_manifest else {}
    )
    checkpoint = dict(revision=PROFILE["revision"], trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint, **checkpoint)
    vision = AutoImageProcessor.from_pretrained(opts.checkpoint, **checkpoint)
    prepare(
        opts.source,
        opts.old_export,
        opts.drive_dir,
        opts.output,
        tokenizer,
        vision,
        manifest,
    )


if __name__ == "__main__":
    main()
