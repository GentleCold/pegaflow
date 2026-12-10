"""Group and score the cold, session-ordered Kimi cache cohort."""

import bisect
from collections import Counter, defaultdict
import json

PAGE = 1408
COUNT = 300


def read_trace(root):
    drive = list(map(json.loads, (root / "drive.jsonl").open()))
    paths = {
        (group["si"], sid, turn): path
        for group in map(json.loads, (root / "work.jsonl").open())
        for _, sid, turn, path in group["reqs"]
    }
    rows = [(r, paths[r["si"], r["sid"], r["j"]]) for r in drive]
    assert all(len(path) == r["prompt"] // PAGE for r, path in rows)
    return rows


def evaluate(rows, ids):
    seen = set()
    total = hit = 0
    for i in ids:
        row, path = rows[i]
        limit = (row["prompt"] - 1) // PAGE
        # Each hash includes every preceding complete page and the cache salt.
        while limit and path[limit - 1] not in seen:
            limit -= 1
        hit += limit * PAGE
        total += row["prompt"]
        seen.update(path)
    return hit, total


def session_windows(rows):
    arrivals = [r["t0"] for r, _ in rows]
    for anchor in range(0, arrivals[-1], 15):
        for span in (300, 450, 600, 750):
            lo, hi = (bisect.bisect_left(arrivals, t) for t in (anchor, anchor + span))
            buckets = defaultdict(list)
            for i in range(lo, hi):
                buckets[rows[i][0]["si"]].append(i)
            ranked = sorted(buckets, key=lambda s: (-len(buckets[s]), s))
            for n in (8, 12, 16, 24, 32):
                ids = sorted(i for s in ranked[:n] for i in buckets[s])[:COUNT]
                if (
                    len(ids) != COUNT
                    or max(rows[i][0]["prompt"] for i in ids) >= 278528
                ):
                    continue
                yield ids, dict(anchor=anchor, span=span, sessions=n)


def classify(rows, *, request_kinds=None):
    # Rows are (request ID, session ID, complete cumulative page hashes).
    previous = {}
    history = {}
    counts = Counter()
    witnesses = {}
    branch_sessions = set()
    revisited_sessions = set()
    for n, session, path in rows:
        old = previous.get(session)
        pages = history.setdefault(session, set())
        kinds = []
        if old is not None:
            last_n, last = old
            common = next(
                (i for i, (a, b) in enumerate(zip(last, path)) if a != b),
                min(len(last), len(path)),
            )
            deepest = len(path)
            while deepest and path[deepest - 1] not in pages:
                deepest -= 1
            if common == len(last) < len(path):
                kind = "extension"
            elif common == len(path) < len(last):
                kind = "shorter_prefix"
            elif common == len(path) == len(last):
                kind = "same_complete_pages"
            elif common >= 4 and min(len(last), len(path)) - common >= 2:
                kind = "deep_fork"
                branch_sessions.add(session)
                if deepest >= common + 2:
                    kinds.append("branch_return")
                    counts["branch_return"] += 1
                    revisited_sessions.add(session)
                    # Retain an earlier request on the branch to which we returned.
                    if "branch_return" not in witnesses:
                        older = next(
                            i
                            for i, s, p in rows
                            if i < last_n
                            and s == session
                            and len(p) >= deepest
                            and p[deepest - 1] == path[deepest - 1]
                        )
                        witnesses["branch_return"] = [older, last_n, n, common, deepest]
            else:
                kind = "other_divergence"
            kinds.insert(0, kind)
            counts[kind] += 1
            witnesses.setdefault(kind, [last_n, n, common, len(last), len(path)])
        if request_kinds is not None:
            request_kinds[n] = kinds or ["first_turn"]
        previous[session] = n, path
        pages.update(path)
    counts["deep_fork_sessions"] = len(branch_sessions)
    counts["branch_return_sessions"] = len(revisited_sessions)
    return dict(counts=counts, witnesses=witnesses)
