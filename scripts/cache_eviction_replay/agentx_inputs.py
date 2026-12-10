"""Project upstream Weka conversations and dependency edges onto both KV layouts."""

import argparse
import hashlib
import heapq
import json
import os
import struct
import sys
import tempfile
from array import array
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mixed_views import jsonl


def init_loader(tokenizer_path):
    global loader
    from importlib.metadata import version

    from aiperf.common.tokenizer import Tokenizer
    from aiperf.config import BenchmarkConfig, BenchmarkRun
    from aiperf.dataset.generator.prompt import PromptGenerator
    from aiperf.dataset.loader.weka_trace import WekaTraceLoader

    if version("agentx-harness") != "1.0.14":
        raise ValueError("Install agentx-harness==1.0.14")
    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["replay"],
            "endpoint": {"urls": ["http://localhost:8000/v1/chat/completions"]},
            "datasets": [
                {
                    "name": "default",
                    "type": "file",
                    "path": "traces.jsonl",
                    "format": "weka_trace",
                }
            ],
            "phases": [{"name": "profiling", "type": "fixed_schedule"}],
        }
    )
    run = BenchmarkRun(
        benchmark_id="cache-replay",
        cfg=cfg,
        artifact_dir=cfg.artifacts.dir,
        random_seed=42,
    )
    from aiperf.common import random_generator

    random_generator.init(42)
    generator = PromptGenerator(
        prompts=None,
        prefix_prompts=None,
        tokenizer=Tokenizer.from_pretrained(tokenizer_path),
    )
    loader = WekaTraceLoader(run=run, prompt_generator=generator)


def pages(hashes, length, page, block, scope, row_key):
    # Captured IDs cover complete source blocks. Unobserved tails cannot prove reuse.
    packed = array("q", hashes)
    if sys.byteorder != "little":
        packed.byteswap()
    raw = memoryview(packed).cast("B")
    width = page // block
    state = scope
    keys = []
    for b in range(length // page):
        chunk = raw[8 * b * width : 8 * (b + 1) * width]
        h = hashlib.blake2b(state, digest_size=8)
        h.update(chunk)
        if len(chunk) < 8 * width:
            h.update(row_key)
            h.update(struct.pack("<I", b))
        state = h.digest()
        keys.append(int.from_bytes(state, "little"))
    return keys


def convert(item):
    from aiperf.dataset.loader.weka_trace_models import WekaTrace

    si, line = item
    trace = WekaTrace.model_validate_json(line)
    if any(page % trace.block_size for page in (1408, 768)):
        raise ValueError("KV page must contain complete source blocks")
    convs = loader.convert_to_conversations({trace.id: [trace]})
    streams = {c.session_id: j for j, c in enumerate(convs)}
    scope = hashlib.sha256(trace.id.encode()).digest()
    work = {p: [] for p in (1408, 768)}
    drive = {}
    covered = set()
    for c in convs:
        sid = streams[c.session_id]
        for j, t in enumerate(c.turns):
            idx = (t.source_outer_idx, t.source_inner_idx)
            if idx in covered:
                raise ValueError("Duplicate Weka source index")
            covered.add(idx)
            req = trace.requests[idx[0]]
            if idx[1] is not None:
                req = req.requests[idx[1]]
            n = req.input_length
            for page, requests in work.items():
                path = pages(
                    req.hash_ids,
                    n,
                    page,
                    trace.block_size,
                    scope,
                    struct.pack("<ii", idx[0], idx[1] if idx[1] is not None else -1),
                )
                requests.append([0, sid, j, path])
            after = {
                (si, streams[x.conversation_id], x.turn_index)
                for x in t.replay_predecessors
            }
            drive[sid, j] = {
                "si": si,
                "sid": sid,
                "j": j,
                "at": (t.timestamp or 0) / 1000,
                "duration": max(0, req.api_time or 0),
                "ttft": max(0, getattr(req, "ttft", None) or req.api_time or 0),
                "prompt": n,
                "after": after,
                "delay": (t.delay or 0) / 1000,
            }
    for c in convs:
        sid = streams[c.session_id]
        branches = {b.branch_id: b for b in c.branches}
        for j, t in enumerate(c.turns):
            for bid in t.branch_ids:
                branch = branches[bid]
                if branch.dispatch_timing != "post":
                    raise ValueError("Unexpected Weka pre-turn spawn")
                for child in branch.child_conversation_ids:
                    drive[streams[child], 0]["after"].add((si, sid, j))
            for pre in t.prerequisites:
                for child in branches[pre.branch_id].child_conversation_ids:
                    drive[sid, j]["after"].add(
                        (si, streams[child], len(convs[streams[child]].turns) - 1)
                    )
    count = sum(len(x.requests) if x.type == "subagent" else 1 for x in trace.requests)
    if len(covered) != count:
        raise ValueError(
            f"Weka loader covered {len(covered)}/{count} raw requests in tree {si}"
        )
    return trace.id, work, list(drive.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lanes", type=int, default=64)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if min(a.workers, a.lanes) < 1:
        p.error("workers and lanes must be positive")
    os.umask(0o077)
    lanes = [(0, lane, []) for lane in range(a.lanes)]
    labels = set()
    rows = []
    with (
        tempfile.TemporaryDirectory(dir=a.output.parent) as tmp,
        a.corpus.open("rb") as src,
    ):
        root = Path(tmp) / "agentx"
        full = root / "full"
        (full / "k3").mkdir(parents=True)
        with (
            ProcessPoolExecutor(
                a.workers, initializer=init_loader, initargs=(a.tokenizer,)
            ) as pool,
            (full / "work.jsonl").open("w") as pro,
            (full / "k3/work.jsonl").open("w") as k3,
        ):
            # Bound large Weka input/output buffers independently of corpus size.
            from itertools import islice

            stream = enumerate(src)
            while batch := list(islice(stream, a.workers)):
                for (si, _), (label, work, turns) in zip(
                    batch, pool.map(convert, batch), strict=True
                ):
                    if label in labels:
                        raise ValueError("Duplicate AgentX trace")
                    labels.add(label)
                    offset, lane, previous = heapq.heappop(lanes)
                    last = {}
                    ends = []
                    for row in turns:
                        at = offset + row.pop("at")
                        row["t0"] = at
                        row["t1"] = at + row.pop("duration")
                        row["ttft"] = min(row["ttft"], row["t1"] - at)
                        if row["j"] == 0 and not row["after"]:
                            row["after"].update(previous)
                        row["after"] = sorted(row["after"])
                        last[row["sid"]] = (si, row["sid"], row["j"])
                        ends.append(row["t1"])
                        rows.append(row)
                    heapq.heappush(lanes, (max(ends), lane, list(last.values())))
                    for page, out in ((1408, pro), (768, k3)):
                        jsonl(
                            out,
                            {
                                "si": si,
                                "compact": True,
                                "global_page_hashes": True,
                                "page_tokens": page,
                                "reqs": work[page],
                            },
                        )
        rows.sort(key=lambda r: r["t0"])
        fin = {}
        with (full / "drive.jsonl").open("w") as drive:
            for r in rows:
                fin[f"{r['si']}/{r['sid']}/{r['j']}"] = r["t0"] + r.pop("ttft")
                jsonl(drive, r)
        (full / "fin.json").write_text(json.dumps(fin))
        profile = {
            "requests": len(rows),
            "trees": len(labels),
            "sessions": len({(r["si"], r["sid"]) for r in rows}),
            "prompt_tokens": sum(r["prompt"] for r in rows),
            "lanes": a.lanes,
            "harness": "1.0.14",
        }
        (full / "input-profile.json").write_text(json.dumps(profile))
        root.rename(a.output)
        print(profile, flush=True)


if __name__ == "__main__":
    main()
