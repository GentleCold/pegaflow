"""Memory-map the frozen trace's 64-bit page IDs across cold replay cells."""

import fcntl
import hashlib
import json
import mmap
import os
import struct
import sys
import tempfile
from array import array
from pathlib import Path

_RECORD = struct.Struct("=3q2Q")  # conversation, stream, turn, byte offset, count
_TRAILER = struct.Struct("=Q")


def _write_index(work, target, page_tokens):
    records = bytearray()
    with work.open() as src:
        for row in map(json.loads, src):
            if row.get("page_tokens") != page_tokens:
                raise ValueError("trace and model page sizes differ")
            tree = row["si"]
            base = 0 if row.get("global_page_hashes") else tree << 32
            for _, stream, turn, codes in row["reqs"]:
                if not row.get("compact"):
                    stride = page_tokens // 64
                    codes = codes[stride - 1 :: stride]
                if base:
                    codes = (base + code for code in codes)
                path = array("Q", codes)
                records.extend(
                    _RECORD.pack(tree, stream, turn, target.tell(), len(path))
                )
                path.tofile(target)
    start = target.tell()
    target.write(records)
    target.write(_TRAILER.pack(start))


class PagePaths:
    def __init__(self, work, page_tokens, directory, digest=None):
        work = Path(work)
        if digest is None:
            fingerprint = hashlib.sha256()
            with work.open("rb") as stream:
                for data in iter(lambda: stream.read(1 << 20), b""):
                    fingerprint.update(data)
            digest = fingerprint.hexdigest()
        self.digest = digest
        self.directory = directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        path = directory / f"{digest}-{page_tokens}-{sys.byteorder}-v1.pages"
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
                    partial = Path(out.name)
                    try:
                        _write_index(work, out, page_tokens)
                        out.flush()
                        os.replace(partial, path)
                    finally:
                        partial.unlink(missing_ok=True)
        with path.open("rb") as stream:
            self.mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        end = len(self.mapping) - _TRAILER.size
        (start,) = _TRAILER.unpack_from(self.mapping, end)
        self.offsets = {
            (tree, stream, turn): (offset, offset + 8 * count)
            for tree, stream, turn, offset, count in _RECORD.iter_unpack(
                memoryview(self.mapping)[start:end]
            )
        }

    def __getitem__(self, ident):
        start, end = self.offsets[ident]
        return memoryview(self.mapping)[start:end].cast("Q")
