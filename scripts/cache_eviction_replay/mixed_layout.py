"""Derive historical K3 layout page keys from the exact same multimodal Pro inputs."""

import argparse
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from k31_inputs import PROFILE, page_hashes, tokenize
from mixed_payload import read_body


def layout_group(group):
    for req in group["reqs"]:
        _, sid, turn, old = req
        row, entry = schedule[group["si"], sid, turn]
        body = read_body(full, entry)
        ids, spans = tokenize(body, tokenizer, vision, {})
        salt = body.get("cache_salt")
        if (
            len(ids) != row["prompt"]
            or len(spans) != entry["images"]
            or old != page_hashes(ids, spans, group["page_tokens"], salt)
        ):
            raise ValueError("Packed chat differs from the Pro simulation input")
        req[3] = page_hashes(ids, spans, 768, salt)
    group["page_tokens"] = 768
    return json.dumps(group, separators=(",", ":")) + "\n"


def main():
    global full, schedule, tokenizer, vision
    from transformers import AutoImageProcessor, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    os.umask(0o077)
    if args.out.exists():
        raise FileExistsError(args.out)
    full = args.full
    kwargs = dict(trust_remote_code=True, revision=PROFILE["revision"])
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, **kwargs)
    tokenizer._encode_text_piece = lru_cache(4096)(tokenizer._encode_text_piece)
    vision = AutoImageProcessor.from_pretrained(args.checkpoint, **kwargs)
    schedule = {}
    with (
        (full / "drive.jsonl").open() as drive,
        (full / "payload-index.jsonl").open() as entries,
    ):
        for r, e in zip(map(json.loads, drive), map(json.loads, entries), strict=True):
            schedule[r["si"], r["sid"], r["j"]] = r, e
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "k3-layout"
        out.mkdir()
        quick = out / "quick900"
        quick.mkdir()
        with (
            (full / "work.jsonl").open() as src,
            (out / "work.jsonl").open("w") as dst,
            (quick / "work.jsonl").open("w") as short,
            ProcessPoolExecutor(
                args.workers, mp_context=multiprocessing.get_context("fork")
            ) as pool,
        ):
            for line in pool.map(layout_group, map(json.loads, src), chunksize=2):
                dst.write(line)
                g = json.loads(line)
                g["reqs"] = [
                    q for q in g["reqs"] if schedule[g["si"], q[1], q[2]][0]["t0"] < 900
                ]
                if g["reqs"]:
                    short.write(json.dumps(g, separators=(",", ":")) + "\n")
        out.rename(args.out)


if __name__ == "__main__":
    main()
