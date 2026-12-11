"""Route requests with the 3P1D proxy rule and live in-flight counts."""

from collections import OrderedDict


class PrefixRouter:
    """Apply the 3P1D proxy's cache-aware policy to chained replay page keys."""

    def __init__(self, replicas, page_tokens):
        self.page_tokens = page_tokens
        self.capacity = 4096 * 640 // page_tokens
        self.trees = [OrderedDict() for _ in range(replicas)]
        self.load = [0] * replicas
        self.why = {"picks": 0, "balance": 0, "cache": 0, "load": 0}
        self.turn = 0

    def pick(self, keys, prompt_tokens):
        nodes = range(len(self.load))
        # Equal candidates rotate, so no replica collects every cold session.
        self.turn += 1
        order = [(n + self.turn) % len(self.load) for n in nodes]
        rank = {n: i for i, n in enumerate(order)}
        least = min(nodes, key=lambda n: (self.load[n], len(self.trees[n]), rank[n]))
        low, high = min(self.load), max(self.load)
        if high - low > 2 and high > 1.5 * low:
            node, reason = least, "balance"
        else:
            matches = [
                next((i for i, key in enumerate(keys) if key not in tree), len(keys))
                for tree in self.trees
            ]
            best = max(nodes, key=lambda n: (matches[n], -self.load[n], -rank[n]))
            if matches[best] * self.page_tokens > 0.5 * prompt_tokens:
                node, reason = best, "cache"
            else:
                node, reason = least, "load"
        tree = self.trees[node]
        for key in keys:
            tree[key] = None
            tree.move_to_end(key)
        while len(tree) > self.capacity:
            tree.popitem(last=False)
        self.load[node] += 1
        self.why["picks"] += 1
        self.why[reason] += 1
        return node

    def release(self, node):
        self.load[node] -= 1
