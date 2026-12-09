"""Summarize matched grouped-allocation runs, retaining per-seed tails."""

import csv
import hashlib
import json
import struct
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import fmean


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[ceil(p / 100 * len(ordered)) - 1] for p in (50, 95, 99)}


def summarize(rows):
    pressure = [row for row in rows if row[1]]
    assert pressure
    times = [row[0] / 1000 for row in rows]
    return {
        "allocations": len(rows),
        "pressured": len(pressure),
        "pressure_pct": 100 * len(pressure) / len(rows),
        "pressure_us": percentiles([ns / 1000 for ns, _, _ in pressure]),
        "passes_on_pressure": percentiles([passes for _, passes, _ in pressure]),
        "pressure_max_passes": max(passes for _, passes, _ in pressure),
        "all_mean_us": fmean(times),
        "all_us": percentiles(times),
        "save_alloc_sum_us": percentiles(
            [sum(times[i : i + 4]) for i in range(0, len(times), 4)]
        ),
        "evicted": sum(victims for _, _, victims in rows),
    }


def read_trial(path):
    digest = hashlib.sha256()
    values = []
    with path.open() as inputs:
        for n, row in enumerate(csv.DictReader(inputs)):
            save, layer, size, ns, passes, victims = map(int, row.values())
            assert (save, layer) == divmod(n, 4)
            assert size in {8 << 20, 16 << 20, 32 << 20, 64 << 20}
            assert ns > 0 and 0 <= passes <= victims
            digest.update(struct.pack("<I", size))
            values.append((ns, passes, victims))
    assert len(values) == 100_000
    return digest.hexdigest(), values


def main(directory):
    cells = defaultdict(list)
    trials = {}
    for seed in (711, 947, 137, 391):
        signatures = set()
        for pattern in ("fifo", "reuse"):
            for mode in ("fixed", "deficit"):
                name = f"{pattern}-{seed}-{mode}"
                signature, values = read_trial(directory / f"{name}.csv")
                signatures.add(signature)
                cells[f"{pattern}-{mode}"].extend(values)
                trials[name] = {**summarize(values), "request_hash": signature}
        assert len(signatures) == 1, f"input differs for seed {seed}"
    print(
        json.dumps(
            {
                "combined": {name: summarize(rows) for name, rows in cells.items()},
                "trials": trials,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
