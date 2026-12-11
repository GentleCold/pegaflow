"""Tokenize normalized Kimi chat bodies and fingerprint layout-specific pages."""

import base64
import hashlib
import io
import json
import sys
from array import array
from copy import deepcopy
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


@lru_cache(maxsize=1)
def image_record(ref):
    from PIL import Image

    head, data = ref.split(",", 1)
    if head != "data:image/png;base64":
        raise ValueError("Expected the normalized PNG data URI")
    content = base64.b64decode(data, validate=True)
    with Image.open(io.BytesIO(content)) as image:
        return image.width, image.height, hashlib.sha256(content).hexdigest()


def tokenize(body, tokenizer, vision):
    from vllm.renderers.chat_utils.chat_message import _postprocess_messages

    if body.get("mm_processor_kwargs"):
        raise ValueError("Capture resolved model inputs for nondefault MM processing")
    # vLLM forwards top-level tools to the template and parses historical
    # assistant arguments in place. Preserve the body used for HTTP replay.
    messages = deepcopy(body["messages"])
    for message in messages:
        if message["role"] == "system":
            message.pop("tools", None)
    _postprocess_messages(messages)
    raw_media = list(media_items(messages))
    if raw_media and any(m["role"] == "tool" for m in messages):
        # The pinned template reorders parallel tool results. Match its order before
        # pairing the image dimensions and identifiers with the rendered positions.
        package = type(tokenizer).__module__.rpartition(".")[0]
        encoding = import_module(f"{package}.encoding_k3")
        messages = encoding.normalize_xtml_tool_result_messages(messages)
        raw_media = media_items(messages)
    prompts, media = [], []
    for _, _, ref in raw_media:
        width, height, key = image_record(ref)
        count = vision.get_resize_config(
            {"type": "image", "image": SimpleNamespace(size=(width, height))}
        )["num_tokens"]
        prompts.append(vision.make_image_prompt(width, height))
        media.append((key, count))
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
