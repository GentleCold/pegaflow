"""Turn a recorded view into the fixed request list of a replay.

The list keeps the recorded global order: production order (`global_id`) for
Kimi, the offline slot schedule (`t0`) for AgentX. admission.py plays it the
same way in the simulator and over HTTP.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def jsonl(out, record):
    print(json.dumps(record, separators=(",", ":")), file=out)


def order(row):
    return row["global_id"] if "global_id" in row else row["t0"]


def select(units, every, offset, max_prompt):
    """Keep one session or tree in `every`, without overlong prompts."""
    return [
        rows
        for position, (_, rows) in enumerate(units)
        if position % every == offset and max(r["prompt"] for r in rows) < max_prompt
    ]


def copy_work(src, dst, keep):
    """Copy the page-key groups of the kept sessions and count serial reuse."""
    seen = set()
    hits = 0
    with src.open() as lines, dst.open("w") as out:
        for line in lines:
            # The session index leads every group, so skipped groups stay unparsed.
            head = line[:40]
            si = int(head[head.index('"si":') + 5 : head.index(",")])
            if si not in keep:
                continue
            out.write(line)
            group = json.loads(line)
            page = group["page_tokens"]
            for _, sid, j, keys in group["reqs"]:
                if (sid, j) not in keep[si]:
                    continue
                usable = min(len(keys), (keep[si][sid, j] - 1) // page)
                while usable and keys[usable - 1] not in seen:
                    usable -= 1
                hits += usable * page
                seen.update(keys)
    return hits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="recorded view with drive.jsonl")
    p.add_argument("output", type=Path)
    p.add_argument("--concurrency", type=int, required=True, help="requests in flight")
    p.add_argument("--every", type=int, default=1, help="keep one session in N")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--max-prompt", type=int, default=278528)
    p.add_argument("--max-requests", type=int, default=0, help="keep the first N")
    p.add_argument(
        "--payloads",
        action="store_true",
        help="carry the chat bodies of a source whose payload index follows its drive",
    )
    a = p.parse_args()
    os.umask(0o022)
    groups = defaultdict(list)
    with (a.source / "drive.jsonl").open() as src:
        for position, row in enumerate(map(json.loads, src)):
            row["source_row"] = position
            groups[row["si"]].append(row)
    units = sorted(groups.items(), key=lambda u: min(map(order, u[1])))
    rows = []
    for unit in select(units, a.every, a.offset, a.max_prompt):
        members = {(r["si"], r["sid"], r["j"]) for r in unit}
        for r in unit:
            # Cross-tree lane chaining of the source is replaced by live admission.
            r["after"] = sorted(
                tuple(ref) for ref in r.get("after", ()) if tuple(ref) in members
            )
        rows += unit
    rows.sort(key=lambda r: (order(r), r["si"], r["sid"], r["j"]))
    if a.max_requests:
        del rows[a.max_requests :]
    a.output.mkdir(parents=True)
    keep = defaultdict(dict)
    with (a.output / "drive.jsonl").open("w") as drive:
        for r in rows:
            keep[r["si"]][r["sid"], r["j"]] = r["prompt"]
            row = {k: r[k] for k in ("si", "sid", "j", "prompt")}
            if r["after"]:
                row["after"] = r["after"]
            if "global_id" in r:
                row["global_id"] = r["global_id"]
            jsonl(drive, row)
    profile = {
        "concurrency": a.concurrency,
        "every": a.every,
        "offset": a.offset,
        "max_prompt": a.max_prompt,
        "requests": len(rows),
        "sessions": len(keep),
        "prompt_tokens": sum(r["prompt"] for r in rows),
    }
    if (a.source / "work.jsonl").exists():
        profile["reusable_tokens"] = copy_work(
            a.source / "work.jsonl", a.output / "work.jsonl", keep
        )
    if (a.source / "k3/work.jsonl").exists():
        (a.output / "k3").mkdir()
        copy_work(a.source / "k3/work.jsonl", a.output / "k3/work.jsonl", keep)
    if a.payloads:
        index = (a.source / "payload-index.jsonl").read_text().splitlines()
        with (a.output / "payload-index.jsonl").open("w") as out:
            for r in rows:
                print(index[r["source_row"]], file=out)
        for name in ("packs", "image-data-uri.txt"):
            (a.output / name).symlink_to((a.source / name).resolve())
        source = json.loads((a.source / "input-profile.json").read_text())
        profile["max_images"] = source["max_images"]
    (a.output / "input-profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile), flush=True)


if __name__ == "__main__":
    main()
