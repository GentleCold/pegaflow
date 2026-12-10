"""Validate a final Prometheus scrape from every replay server."""


def check_transport(gauges, rejected=None):
    failures = {}
    for node, samples in enumerate(gauges):
        errors = {}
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
