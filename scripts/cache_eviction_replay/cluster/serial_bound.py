"""Serial references for the completed requests of one replay cell."""

import heapq
from collections import defaultdict, deque


def serial_bounds(rows, sizes, page, window_tokens, budget):
    """Return (ceiling_tokens, reachable_tokens).

    `rows` holds (replica, prompt tokens, page keys) in arrival order. `sizes`
    is the host bytes of one full page, one joint checkpoint and one draft
    window page (0 without a window group). `budget` is host bytes per replica.

    Requests run one at a time on the replica that served them. The ceiling
    resumes each request at its deepest page seen earlier, whatever the cache
    could hold. The reachable figure is a feasible schedule within the budget
    that knows the future: a replica stores the pages, checkpoints and window
    pages that later requests read at their ceiling depth, and under pressure
    drops the stored object whose next read is farthest away. A request
    resumes at the deepest checkpoint whose prefix and window are still stored
    on some replica. Only host memory carries content between requests.
    """

    def reads(prompt, path, depth):
        if not depth:
            return []
        objects = [key << 2 for key in path[:depth]]
        objects.append(path[depth - 1] << 2 | 1)
        if sizes[2]:
            start = max(prompt - window_tokens, 0) // page
            objects += [key << 2 | 2 for key in path[start:depth]]
        return objects

    seen = set()
    uses = defaultdict(deque)
    ideal = []
    for t, (_, prompt, path) in enumerate(rows):
        depth = min(len(path), (prompt - 1) // page)
        while depth and path[depth - 1] not in seen:
            depth -= 1
        ideal.append(depth)
        for obj in reads(prompt, path, depth):
            uses[obj].append(t)
        seen.update(path)

    # A replica keeps room to receive one object streamed from a peer.
    limit = budget - max(sizes)
    replicas = 1 + max(node for node, _, _ in rows)
    used = [0] * replicas
    heaps = [[] for _ in range(replicas)]
    owner = {}

    def store(obj, node):
        owner[obj] = node
        used[node] += sizes[obj & 3]
        heapq.heappush(heaps[node], (-uses[obj][0], obj))

    kinds = [kind for kind, size in enumerate(sizes) if size]
    ceiling = reached = 0
    for t, (node, prompt, path) in enumerate(rows):
        depth = 0
        top = ideal[t]
        while depth < top and path[depth] << 2 in owner:
            depth += 1
        start = max(prompt - window_tokens, 0) // page
        while depth and not (
            path[depth - 1] << 2 | 1 in owner
            and (not sizes[2] or all(k << 2 | 2 in owner for k in path[start:depth]))
        ):
            depth -= 1
        ceiling += top * page
        reached += depth * page
        fetched = reads(prompt, path, depth)
        for obj in reads(prompt, path, top):
            queue = uses[obj]
            queue.popleft()
            if obj in owner:
                if queue:
                    heapq.heappush(heaps[owner[obj]], (-queue[0], obj))
                else:
                    used[owner.pop(obj)] -= sizes[obj & 3]
        # An object read from a fuller peer moves to this replica.
        for obj in fetched:
            source = owner.get(obj)
            size = sizes[obj & 3]
            if (
                source not in (None, node)
                and used[node] + size <= limit
                and used[node] + size < used[source]
            ):
                used[source] -= size
                store(obj, node)
        heap = heaps[node]
        for key in path[depth:]:
            for kind in kinds:
                obj = key << 2 | kind
                if obj in owner or not uses.get(obj):
                    continue
                size = sizes[kind]
                due = uses[obj][0]
                while used[node] + size > limit and heap:
                    far, victim = heap[0]
                    queue = uses[victim]
                    if owner.get(victim) != node or not queue or queue[0] != -far:
                        heapq.heappop(heap)  # Superseded entry.
                    elif due >= -far:
                        break
                    else:
                        heapq.heappop(heap)
                        del owner[victim]
                        used[node] -= sizes[victim & 3]
                if used[node] + size <= limit:
                    store(obj, node)
    return ceiling, reached
