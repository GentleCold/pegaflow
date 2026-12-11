"""Store HTTP chat bodies without their images and move them between hosts.

As in the ops replay, every image position carries one fixed PNG. A stored body
keeps a marker at each position and the client restores the data URI on read,
so the SHA-256 in the index always covers the body that is sent.

    python bodies.py export FULL_VIEW VIEW | zstd -T0 --long=27 > bodies.zst
    zstd -dc --long=27 bodies.zst | python bodies.py load VIEW
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

MARKER = b"@@fixed-128x128-png@@"
IMAGE_SHA = "820b2516b5462f071df7ff06f620744c81ef7e077adb5ae2906571d32c1fc43d"
DATA_URI = re.compile(rb"data:image/png;base64,[A-Za-z0-9+/=]+")


def read_packed(root, entry):
    with (root / "packs" / entry["pack"]).open("rb") as src:
        src.seek(entry["offset"])
        return gzip.decompress(src.read(entry["size"]))


def read_body(root, entry):
    data = read_packed(root, entry)
    if MARKER in data:
        data = data.replace(MARKER, (root / "image-data-uri.txt").read_bytes())
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("Chat body and frozen index disagree")
    return json.loads(data)


def export(full, view, out):
    """Write the view's bodies in drive order, image positions replaced by the marker."""
    import base64

    with (full / "payload-index.jsonl").open() as src:
        index = src.read().splitlines()
    uri = None
    with (view / "drive.jsonl").open() as drive:
        for row in map(json.loads, drive):
            entry = json.loads(index[row["global_id"]])
            data = read_packed(full, entry)
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError("Chat body and frozen index disagree")
            if MARKER in data:
                raise ValueError("Marker collides with a recorded body")
            if uri is None:
                # Text may quote other data URIs; only the fixed ops PNG is factored out.
                for found in set(DATA_URI.findall(data)):
                    png = base64.b64decode(found.split(b",", 1)[1])
                    if hashlib.sha256(png).hexdigest() == IMAGE_SHA:
                        uri = found
                        out.write(
                            json.dumps({"data_uri": uri.decode()}).encode() + b"\n"
                        )
            if uri is not None:
                data = data.replace(uri, MARKER)
            head = dict(
                global_id=row["global_id"],
                images=entry["images"],
                sha256=entry["sha256"],
                size=len(data),
            )
            out.write(json.dumps(head).encode() + b"\n")
            out.write(data)


def load(view, src):
    """Rebuild packs and the payload index of a view from an export stream."""
    with (view / "drive.jsonl").open() as drive:
        expected = [row["global_id"] for row in map(json.loads, drive)]
    (view / "packs").mkdir()
    count = max_images = 0
    with (
        (view / "packs/bodies.gz").open("wb") as sink,
        (view / "payload-index.jsonl").open("w") as index,
    ):
        while line := src.readline():
            head = json.loads(line)
            if "data_uri" in head:
                (view / "image-data-uri.txt").write_text(head["data_uri"])
                continue
            if head["global_id"] != expected[count]:
                raise ValueError("Bodies arrive in a different order than the drive")
            data = src.read(head["size"])
            packed = gzip.compress(data, compresslevel=1, mtime=0)
            entry = dict(
                pack="bodies.gz",
                offset=sink.tell(),
                size=len(packed),
                images=head["images"],
                sha256=head["sha256"],
            )
            sink.write(packed)
            max_images = max(max_images, head["images"])
            print(json.dumps(entry, separators=(",", ":")), file=index)
            count += 1
    if count != len(expected):
        raise ValueError(f"Received {count}/{len(expected)} bodies")
    profile_path = view / "input-profile.json"
    profile = json.loads(profile_path.read_text())
    profile["max_images"] = max_images
    profile["payload_index_sha256"] = hashlib.sha256(
        (view / "payload-index.jsonl").read_bytes()
    ).hexdigest()
    profile_path.write_text(json.dumps(profile, indent=2) + "\n")
    # One full restore proves the marker round trip before any GPU time is spent.
    with (view / "payload-index.jsonl").open() as index:
        for line in index:
            read_body(view, json.loads(line))
    print(json.dumps(profile), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("export")
    e.add_argument("full", type=Path, help="recorded view with packs")
    e.add_argument("view", type=Path, help="replay_view.py view")
    i = sub.add_parser("load")
    i.add_argument("view", type=Path)
    a = p.parse_args()
    if a.action == "export":
        export(a.full, a.view, sys.stdout.buffer)
    else:
        load(a.view, sys.stdin.buffer)


if __name__ == "__main__":
    main()
