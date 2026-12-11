"""Validate a final Prometheus scrape from every replay server."""

import re


# RC connection logs identify both ends of a QP. A pressure rejection may
# invalidate its RC session before the other process observes the disconnect.
_ESTABLISHED = re.compile(
    r"RDMA connection established: remote=(\S+?), qps_per_peer=\d+, "
    r"local_qpns=([\[\]\d, ]+), remote_qpns=([\[\]\d, ]+)"
)
_INVALIDATED = re.compile(r"connection invalidated: remote=(\S+)")
_FETCH = re.compile(r"RDMA transfer from (\S+) failed: (.+)")
_RETIRED_QP = re.compile(
    r"(?:send completion failed|session invalidated before batch execution|send queue is full or not enough resources to complete this operation): local_qpn=(\d+)\b"
)


def pressure_fetches(logs, endpoints):
    events = []
    for node, _ in enumerate(endpoints):
        with (logs / f"server-{node}.log").open(errors="replace") as src:
            for line in src:
                for pattern in (_ESTABLISHED, _INVALIDATED, _FETCH):
                    if match := pattern.search(line):
                        events.append((line.split(maxsplit=1)[0], node, match))
                        break
    # The host timestamps all server logs with the same clock. Preserve file order on ties.
    events.sort(key=lambda event: event[0])
    active = {}
    invalidated = set()
    pending = set()
    dropped_qps = set()
    awaiting_retirement = set()
    counts = [{"staging": 0, "disconnected": 0} for _ in endpoints]
    for _, node, match in events:
        addr = match[1]
        if addr not in endpoints:
            if match.re is _FETCH:
                raise ValueError(
                    f"RDMA fetch from unknown endpoint {addr} on node {node}"
                )
            continue
        peer = endpoints.index(addr)
        pair = (node, peer)
        if match.re is _ESTABLISHED:
            local = [int(q) for q in re.findall(r"\d+", match[2])]
            remote = [int(q) for q in re.findall(r"\d+", match[3])]
            qps = {(node, q) for q in local} | {(peer, q) for q in remote}
            if awaiting_retirement.intersection(active.get(pair, ())):
                raise ValueError(
                    f"session replaced before pressure invalidation on {pair}"
                )
            active[pair] = qps
            dropped_qps.difference_update(qps)
            invalidated.discard(pair)
            pending.discard(pair)
        elif match.re is _INVALIDATED:
            qps = active.pop(pair, set())
            if pair in pending and qps:
                dropped_qps.update(qps)
                invalidated.add(pair)
                awaiting_retirement.difference_update(qps)
            pending.discard(pair)
        else:
            reason = match[2].strip()
            if reason.startswith("failed to allocate fetch staging "):
                counts[node]["staging"] += 1
            else:
                wc = _RETIRED_QP.search(reason)
                retired = bool(wc and (node, int(wc[1])) in dropped_qps)
                if (
                    wc
                    and not retired
                    and "session invalidated before batch execution" in reason
                ):
                    qp = (node, int(wc[1]))
                    if pair in pending and qp in active.get(pair, ()):
                        # The worker can observe the closed session while teardown
                        # is still waiting to write its invalidation log entry.
                        awaiting_retirement.add(qp)
                        retired = True
                if reason.endswith(f"no connection for remote addr {addr}"):
                    retired = pair in invalidated and pair not in active
                if not retired:
                    raise ValueError(
                        f"unexplained RDMA fetch error from {addr} on node {node}: {reason}"
                    )
                counts[node]["disconnected"] += 1
            pending.add(pair)
    if awaiting_retirement:
        raise ValueError(
            f"missing pressure invalidation for QPs {sorted(awaiting_retirement)}"
        )
    return counts


def check_transport(gauges, rejected=None, logs=None, endpoints=()):
    failures = {}
    has_errors = any(
        value
        for samples in gauges
        for key, value in samples.items()
        if key.startswith("pegaflow_rdma_fetch_total_total.") and key.endswith(".error")
    )
    counts = (
        pressure_fetches(logs, endpoints)
        if logs and has_errors
        else [{"staging": 0, "disconnected": 0} for _ in gauges]
    )
    for node, samples in enumerate(gauges):
        errors = {}
        reported = sum(
            v
            for k, v in samples.items()
            if k.startswith("pegaflow_rdma_fetch_total_total.") and k.endswith(".error")
        )
        explained = reported > 0 and sum(counts[node].values()) == reported
        expected = rejected[node] if rejected is not None else 0
        if samples.get("save_rpc_internal", 0) != expected:
            errors["save RPC internal / classified pool rejections"] = (
                samples.get("save_rpc_internal", 0),
                expected,
            )
        for name, value in samples.items():
            if name == "error":
                errors[name] = value
            elif value:
                if (
                    name == "pegaflow_rpc_requests_total.Internal error"
                    and value == expected
                ):
                    continue
                if (
                    explained
                    and name.startswith("pegaflow_rdma_fetch_total_total.")
                    and name.endswith(".error")
                ):
                    continue
                status_metric = name.startswith(
                    ("pegaflow_rdma_fetch_total_total.", "pegaflow_rpc_requests_total.")
                )
                if (status_metric and not name.endswith(".ok")) or name.partition(".")[
                    0
                ] == "pegaflow_load_failures_total":
                    errors[name] = value
        if not samples.get("pegaflow_rpc_requests_total.ok"):
            errors["missing successful RPC count"] = True
        if errors:
            failures[node] = errors
    if failures:
        raise ValueError(f"replay transport failures by node: {failures}")
    return counts
