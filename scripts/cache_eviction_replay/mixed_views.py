"""Freeze a source-clock quick view and a forked 300-turn multimodal cohort."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path

from cohort import classify, evaluate, read_trace, session_windows


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def select(rows, entries):
    ratio = sum(bool(e["images"]) for e in entries) / len(entries)
    best = None
    seen = set()
    for ids, rule in session_windows(rows):
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        hits, total = evaluate(rows, ids)
        if abs(hits / total - 0.92) > 0.001:
            continue
        image_requests = sum(bool(entries[i]["images"]) for i in ids)
        if not 0 < image_requests < len(ids):
            continue
        groups = defaultdict(list)
        for i in ids:
            groups[rows[i][0]["si"]].append(i)
        if len(groups) < 8 or any(
            rows[b][0]["j"] != rows[a][0]["j"] + 1
            for seq in groups.values()
            for a, b in zip(seq, seq[1:])
        ):
            continue
        same_hits = sum(evaluate(rows, seq)[0] for seq in groups.values())
        if same_hits / total < 0.90:
            continue
        cases = classify([(i, rows[i][0]["si"], rows[i][1]) for i in ids])
        c = cases["counts"]
        if not all(c[k] for k in ("extension", "deep_fork", "branch_return")):
            continue
        rank = (
            min(c["branch_return_sessions"], 4),
            min(c["deep_fork_sessions"], 8),
            -abs(image_requests / len(ids) - ratio),
            -abs(hits / total - 0.92),
        )
        if best is None or rank > best[0]:
            best = (
                rank,
                ids,
                dict(rule=rule, same_session_hit_tokens=same_hits, scenarios=cases),
            )
    if best is None:
        raise ValueError("No mixed cohort met the reuse and fork constraints")
    return best[1:]


def summarize(rows, entries, ids):
    hits, total = evaluate(rows, ids)
    return dict(
        requests=len(ids),
        image_requests=sum(bool(entries[i]["images"]) for i in ids),
        image_references=sum(entries[i]["images"] for i in ids),
        max_images=max(entries[i]["images"] for i in ids),
        max_prompt_tokens=max(rows[i][0]["prompt"] for i in ids),
        sessions=len({rows[i][0]["si"] for i in ids}),
        prompt_tokens=total,
        reusable_tokens=hits,
        upper_bound_percent=100 * hits / total,
    )


def freeze(full, out, ids, rows, entries, *, portable):
    first = rows[ids[0]][0]["t0"] if portable else 0
    fin = json.loads((full / "fin.json").read_bytes())
    selected = defaultdict(list)
    ends = {}
    out.mkdir()
    if portable:
        (out / "packs").mkdir()

    with ExitStack() as stack:
        payloads = stack.enter_context((out / "payload-index.jsonl").open("w"))
        drive = stack.enter_context((out / "drive.jsonl").open("w"))
        if portable:
            sink = stack.enter_context((out / "packs" / "cohort.gz").open("xb"))
        for i in ids:
            r, path = rows[i]
            si, sid, j = r["si"], r["sid"], r["j"]
            k = f"{si}/{sid}/{j}"
            ends[k] = fin[k] - first
            drive.write(
                json.dumps(dict(r, t0=r["t0"] - first, t1=r["t1"] - first, global_id=i))
                + "\n"
            )
            selected[si].append([0, sid, j, path])
            e = entries[i].copy()
            if portable:
                with (full / "packs" / e["pack"]).open("rb") as src:
                    src.seek(e["offset"])
                    data = src.read(e["size"])
                if len(data) != e["size"]:
                    raise EOFError(e["pack"])
                e.update(pack="cohort.gz", offset=sink.tell())
                sink.write(data)
            payloads.write(json.dumps(e, separators=(",", ":")) + "\n")
    dump(out / "fin.json", ends)
    with (out / "work.jsonl").open("w") as dst, (full / "work.jsonl").open() as src:
        for group in map(json.loads, src):
            reqs = selected.pop(group["si"], None)
            if reqs:
                dst.write(
                    json.dumps(dict(group, reqs=reqs), separators=(",", ":")) + "\n"
                )
    if selected:
        raise ValueError("Missing session metadata")
    digest = hashlib.sha256((out / "payload-index.jsonl").read_bytes()).hexdigest()
    return dict(
        payload_index_sha256=digest,
        source_start_s=first,
        arrival_span_s=rows[ids[-1]][0]["t0"] - rows[ids[0]][0]["t0"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("full", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = read_trace(args.full)
    with (args.full / "payload-index.jsonl").open() as f:
        entries = list(map(json.loads, f))
    if len(rows) != len(entries):
        raise ValueError("Partial payload index")
    full = summarize(rows, entries, range(len(rows)))
    quick = [i for i, (r, _) in enumerate(rows) if r["t0"] < 900]
    ids, selection = select(rows, entries)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "views"
        stage.mkdir()
        report = {"full": full}
        profile = json.loads((args.full / "input-profile.json").read_bytes())
        keys = ("model", "revision", "image_mode", "image_sha256", "image_mime")
        for name, indices in (("quick900", quick), ("fork300", ids)):
            path = stage / name
            stats = summarize(rows, entries, indices)
            timing = freeze(
                args.full, path, indices, rows, entries, portable=name == "fork300"
            )
            if name == "quick900":
                # The relative symlink must be resolved from the final directory.
                (path / "packs").symlink_to(
                    os.path.relpath(args.full / "packs", args.output / name)
                )
            else:
                dump(
                    path / "selection.json",
                    dict(global_ids=indices, **selection, **stats, **timing),
                )
            report[name] = dict(stats, **timing)
            dump(
                path / "input-profile.json",
                dict({k: profile[k] for k in keys}, window=name, **report[name]),
            )
        report["fork300"].update(selection)
        dump(stage / "summary.json", report)
        stage.rename(args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
