"""Build K3.1 Pro simulation inputs and seekable chat bodies from the same capture."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from k31_inputs import PROFILE, chat_options, prepare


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
    return dict(
        pack=name,
        offset=offset,
        size=len(compressed),
        images=images,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def read_body(root, entry):
    with (root / "packs" / entry["pack"]).open("rb") as src:
        src.seek(entry["offset"])
        data = gzip.decompress(src.read(entry["size"]))
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Chat body and frozen index disagree")
    return json.loads(data)


def main():
    from replay.payload import load_b64_image_data_uri
    from transformers import AutoImageProcessor, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "old_export", "drive_dir", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--b64-image", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    os.umask(0o077)
    uri = load_b64_image_data_uri(args.b64_image)
    digest = hashlib.sha256(
        base64.b64decode(uri.split(",", 1)[1], validate=True)
    ).hexdigest()
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, trust_remote_code=True, revision=PROFILE["revision"]
    )
    tokenizer._encode_text_piece = lru_cache(4096)(tokenizer._encode_text_piece)
    vision = AutoImageProcessor.from_pretrained(
        args.checkpoint, trust_remote_code=True, revision=PROFILE["revision"]
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp)
        packs = stage / "packs"
        packs.mkdir()
        out = stage / "full"
        prepare(
            args.source,
            args.old_export,
            args.drive_dir,
            out,
            tokenizer,
            vision,
            {},
            workers=args.workers,
            fixed_image=(uri, packs),
        )
        packs.rename(out / "packs")
        profile = out / "input-profile.json"
        info = json.loads(profile.read_bytes())
        info.update(
            image_mode="llm-deploy-ops-fixed-image",
            image_sha256=digest,
            image_mime=uri.split(";", 1)[0][5:],
        )
        profile.write_text(json.dumps(info, indent=2) + "\n")
        out.rename(args.output)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
