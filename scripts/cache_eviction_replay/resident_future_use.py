"""Cross snapshot recoverability with subsequent prompt paths and external restores."""

import json
import sys
from pathlib import Path


def recoverable_keys(parents, groups):
    support = set()
    endpoints = set()
    for end in groups[1].intersection(*groups[2:]):
        page = end
        chain = []
        while page is not None and page not in support and page in groups[0]:
            chain.append(page)
            page = parents[page]
        if page is None or page in support:
            endpoints.add(end)
            support.update(chain)
    return [support, endpoints, endpoints, endpoints]


def partition(groups, recoverable, visited, restored, sizes):
    result = {}
    for kind, indexes in (("mla", (0,)), ("checkpoint", (1, 2, 3))):
        by_state = {}
        for state in ("recoverable", "unrecoverable"):
            used = visited_only = absent = 0
            for g in indexes:
                keys = (
                    recoverable[g]
                    if state == "recoverable"
                    else groups[g] - recoverable[g]
                )
                seen = len(keys & visited)
                hit = len(keys & restored[g])
                assert hit <= seen <= len(keys)
                used += hit * sizes[g]
                visited_only += (seen - hit) * sizes[g]
                absent += (len(keys) - seen) * sizes[g]
            by_state[state] = dict(
                restored=used, visited_only=visited_only, absent=absent
            )
        result[kind] = by_state
    return result


def measure_cell(cell, parents, paths, cap):
    from effective_capacity import CUTS, PAGE, SIZES, classify, load_snapshot
    from useful_evictions import records

    cfg = json.loads((cell / "result.json").read_text())
    assert (cell / "exit").read_text().strip() == "0"
    assert cfg["gpu_prefix_read"] and (cfg["gpu"], cfg["tp"], cfg["p"]) == (1925, 8, 8)
    assert cfg["model"] == "moonshotai/Kimi-K3" and cfg["route"] == "3p1d-prefix-pages"
    assert cfg["page_tokens"] == PAGE and tuple(cfg["object_bytes"]) == SIZES
    assert abs(cfg["pool_gib"] * 2**30 / 1e9 - cap) < 1e-6 and not any(cfg["rejected"])
    rows = sorted(records(cell), key=lambda r: r["t"], reverse=True)
    assert len(rows) == len(paths) == cfg["requests"]
    assert len({(r["si"], r["sid"], r["j"]) for r in rows}) == len(paths)
    visited, mla_hits, ck_hits = set(), set(), set()
    restored = [mla_hits, ck_hits, ck_hits, ck_hits]
    snapshots = []
    cursor = 0
    for cut in reversed(CUTS):
        clock = float((cell / f"resident-{cut}.clock").read_text())
        assert cut <= clock < cut + 10
        while cursor < len(rows) and rows[cursor]["t"] > clock:
            row = rows[cursor]
            path = paths[row["si"], row["sid"], row["j"]]
            limit = (row["prompt"] - 1) // PAGE
            lo, hi = row["lb"], row["rb"]
            assert 0 <= lo <= hi <= limit <= len(path)
            visited.update(path[:limit])
            if hi > lo:
                mla_hits.update(path[lo:hi])
                ck_hits.add(path[hi - 1])
            cursor += 1
        assert mla_hits <= visited and ck_hits <= visited
        groups, copies, _ = load_snapshot(cell, cut)
        structural = classify(parents, groups, copies, [])
        cells = partition(
            groups, recoverable_keys(parents, groups), visited, restored, SIZES
        )
        for kind, invalid in (("mla", "invalid_mla"), ("checkpoint", "invalid_ck")):
            assert sum(cells[kind]["unrecoverable"].values()) == structural[invalid]
        unique = sum(
            sum(terms.values())
            for states in cells.values()
            for terms in states.values()
        )
        assert unique + structural["duplicates"] == structural["resident"]
        snapshots.append(
            dict(
                cut=cut,
                clock=clock,
                future_requests=cursor,
                cells=cells,
                resident=structural["resident"],
                duplicates=structural["duplicates"],
            )
        )
    return dict(requests=len(rows), last_query=rows[0]["t"], snapshots=snapshots[::-1])


def measure(root):
    study = root / "policy-study"
    sys.path.extend(
        [str(study / "resident-capacity-v1"), str(study / "useful-eviction-gpu-v1")]
    )
    from effective_capacity import topology

    output = []
    for trace in ("kimi", "agentx"):
        work = (
            root / "kimi-768-inputs"
            if trace == "kimi"
            else root.parent / "agentx-k3/inputs"
        )
        parents, paths = topology(work / "work.jsonl")
        for cap in (62.5, 125):
            cell = study / f"gpu-reuse-ranking-v1/full/{trace}-compact/stride-{cap}GB"
            counts = measure_cell(cell, parents, paths, cap)
            output.append(dict(trace=trace, cap=cap, **counts))
    return output


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]).resolve()), indent=2))
