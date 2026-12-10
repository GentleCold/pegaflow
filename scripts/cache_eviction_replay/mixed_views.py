"""Publish full, 15-minute and one-hour Kimi schedules from the same encoded rows."""

import hashlib
import json
from collections import defaultdict
from datetime import datetime

QUICK_START = (
    int(datetime.fromisoformat("2026-09-05T14:00:00+08:00").timestamp()) * 1000
)
HOUR_START = QUICK_START + 40 * 60_000
IMAGE_SHA = "820b2516b5462f071df7ff06f620744c81ef7e077adb5ae2906571d32c1fc43d"


def jsonl(out, record):
    print(json.dumps(record, separators=(",", ":")), file=out)


def hour_indices(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if HOUR_START <= row[2] < HOUR_START + 3_600_000:
            groups[row[1]].append(i)
    selected = []
    tokens = 0
    for session in sorted(groups):
        ids = groups[session]
        if max(rows[i][5] for i in ids) >= 278528:
            continue
        selected.extend(ids)
        tokens += sum(rows[i][5] for i in ids)
        if tokens >= 125_000_000:
            break
    return sorted(selected)


def publish(out, rows):
    rows.sort(key=lambda r: r[2])
    if len(rows) != len({r[0] for r in rows}):
        raise ValueError("Duplicate source request")
    quick = [
        i for i, r in enumerate(rows) if QUICK_START <= r[2] < QUICK_START + 900_000
    ]
    for name, indices, origin in (
        ("full", range(len(rows)), rows[0][2]),
        ("quick900", quick, QUICK_START),
        ("hour", hour_indices(rows), None),
    ):
        root = out / name
        (root / "k3").mkdir(parents=True)
        (root / "packs").symlink_to("../packs")
        origin = rows[indices[0]][2] if origin is None else origin
        groups = defaultdict(list)
        fin = {}
        seen = set()
        hits = total = images = max_images = 0
        fingerprint = hashlib.sha256()
        with (
            (root / "drive.jsonl").open("w") as drive,
            (root / "payload-index.jsonl").open("w") as payload,
        ):
            for i in indices:
                rid, session, ms, duration, ttft, length, pro, k3, entry = rows[i]
                if (
                    len(pro) != length // 1408
                    or len(k3) != length // 768
                    or min(ttft, duration) < 0
                ):
                    raise ValueError("Invalid encoded row")
                groups[session].append(i)
                fingerprint.update(bytes.fromhex(rid))
                total += length
                images += entry["images"] > 0
                max_images = max(max_images, entry["images"])
                cap = (length - 1) // 1408
                while cap and pro[cap - 1] not in seen:
                    cap -= 1
                hits += cap * 1408
                seen.update(pro)
            sessions = {s: n for n, s in enumerate(groups)}
            turns = defaultdict(int)
            for i in indices:
                rid, session, ms, duration, ttft, length, _, _, entry = rows[i]
                si = sessions[session]
                j = turns[si]
                turns[si] += 1
                t0 = (ms - origin) / 1000
                jsonl(
                    drive,
                    {
                        "si": si,
                        "sid": 0,
                        "j": j,
                        "t0": t0,
                        "t1": t0 + duration / 1000,
                        "prompt": length,
                        "global_id": i,
                    },
                )
                jsonl(payload, entry)
                fin[f"{si}/0/{j}"] = t0 + min(ttft, duration) / 1000
        for path, page, col in ((root, 1408, 6), (root / "k3", 768, 7)):
            with (path / "work.jsonl").open("w") as dst:
                for session, ids in groups.items():
                    jsonl(
                        dst,
                        {
                            "si": sessions[session],
                            "compact": True,
                            "global_page_hashes": True,
                            "page_tokens": page,
                            "reqs": [
                                [0, 0, j, rows[i][col]] for j, i in enumerate(ids)
                            ],
                        },
                    )
        (root / "fin.json").write_text(json.dumps(fin))
        info = {
            "window": name,
            "requests": len(indices),
            "sessions": len(groups),
            "prompt_tokens": total,
            "reusable_tokens": hits,
            "image_requests": images,
            "max_images": max_images,
            "image_sha256": IMAGE_SHA,
            "request_sha256": fingerprint.hexdigest(),
            "drive_sha256": hashlib.sha256(
                (root / "drive.jsonl").read_bytes()
            ).hexdigest(),
            "payload_index_sha256": hashlib.sha256(
                (root / "payload-index.jsonl").read_bytes()
            ).hexdigest(),
        }
        (root / "input-profile.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info), flush=True)
        if (
            name == "hour"
            and fingerprint.hexdigest()
            != "bfe030a2e8ccac10fcc83da16863ad3af20a121394c1f5f71bbbd54160c909e4"
        ):
            raise ValueError("Changed one-hour request identity or order")
        if name == "hour" and (len(indices), len(groups), total, hits, images) != (
            1508,
            126,
            125307960,
            115370112,
            602,
        ):
            raise ValueError("One-hour cohort differs from the reviewed capture")
