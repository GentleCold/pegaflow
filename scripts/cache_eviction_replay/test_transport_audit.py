import pytest

from cluster.transport_audit import check_transport


def test_fetch_failure_must_match_a_pressure_invalidated_qp(tmp_path):
    peers = ["127.0.0.1:1", "127.0.0.1:2"]
    established = "RDMA connection established: remote={}, qps_per_peer=1, local_qpns=[[{}]], remote_qpns=[[{}]]"
    left = tmp_path / "server-0.log"
    right = tmp_path / "server-1.log"
    left.write_text(
        f"01 {established.format(peers[1], 10, 20)}\n"
        f"02 RDMA transfer from {peers[1]} failed: failed to allocate fetch staging (1 x 42 bytes)\n"
        f"02a RDMA transfer from {peers[1]} failed: session invalidated before batch execution: local_qpn=10\n"
        f"03 connection invalidated: remote={peers[1]}\n"
    )
    right.write_text(
        f"01 {established.format(peers[0], 20, 10)}\n"
        f"04 RDMA transfer from {peers[0]} failed: send completion failed: local_qpn=20, status=1\n"
        f"05 RDMA transfer from {peers[0]} failed: session invalidated before batch execution: local_qpn=20\n"
    )
    gauges = [
        {
            "pegaflow_rdma_fetch_total_total.prefix.error": 2,
            "pegaflow_rpc_requests_total.ok": 8,
        }
        for _ in peers
    ]
    assert check_transport(gauges, [0, 0], tmp_path, peers) == [
        {"staging": 1, "disconnected": 1},
        {"staging": 0, "disconnected": 2},
    ]
    with right.open("a") as log:
        log.write(
            f"05 {established.format(peers[0], 21, 11)}\n"
            f"06 RDMA transfer from {peers[0]} failed: send completion failed: local_qpn=21, status=1\n"
        )
    with pytest.raises(ValueError, match="unexplained RDMA fetch"):
        check_transport(gauges, [0, 0], tmp_path, peers)
    right.write_text(f"01 {established.format(peers[0], 20, 10)}\n")
    left.write_text(left.read_text().split("03 connection invalidated")[0])
    with pytest.raises(ValueError, match="missing pressure invalidation"):
        check_transport(gauges, [0, 0], tmp_path, peers)


def test_racing_handshakes_after_peer_retires_its_qp(tmp_path):
    peers = ["10.0.0.1:1", "10.0.0.1:2"]
    logs = [
        [
            "01 RDMA connection established: remote={p}, qps_per_peer=1, local_qpns=[[10]], remote_qpns=[[20]]",
            "02 RDMA transfer from {p} failed: failed to allocate fetch staging (1 x 64 bytes)",
            "03 connection invalidated: remote={p}",
            "05 RPC [rdma_handshake] failed: code=Internal error message=RDMA handshake failed: handshake to {p} already in progress elapsed_ms=1",
        ],
        [
            "01 RDMA connection established: remote={p}, qps_per_peer=1, local_qpns=[[20]], remote_qpns=[[10]]",
            "04 connection invalidated: remote={p}",
            "04a RDMA transfer from {p} failed: no connection for remote addr {p}",
            "06 RDMA connect to {p} failed: handshake to this peer already in progress",
            "07 RDMA connect to {p} failed: RdmaHandshake RPC failed: code: 'Internal error', message: \"RDMA handshake failed: handshake to 10.0.0.1:2 already in progress\"",
        ],
    ]
    for node, lines in enumerate(logs):
        (tmp_path / f"server-{node}.log").write_text(
            "\n".join(lines).format(p=peers[1 - node])
        )
    gauges = [
        {
            "pegaflow_rpc_requests_total.ok": 1,
            "pegaflow_rdma_fetch_total_total.prefix.error": n,
        }
        for n in (1, 3)
    ]
    gauges[0].update(
        {"pegaflow_rpc_requests_total.Internal error": 1, "handshake_rpc_internal": 1}
    )
    result = check_transport(gauges, logs=tmp_path, endpoints=peers)
    assert result[1] == {"staging": 0, "disconnected": 1, "handshake": 2}
    gauges[0]["pegaflow_rpc_requests_total.Internal error"] += 1
    with pytest.raises(ValueError, match="transport failures"):
        check_transport(gauges, logs=tmp_path, endpoints=peers)


def test_delayed_teardown_removes_replacement_connection(tmp_path):
    peers = ["10.0.0.1:1", "10.0.0.1:2"]
    established = "RDMA connection established: remote={}, qps_per_peer=1, local_qpns=[[{}]], remote_qpns=[[{}]]"
    left = tmp_path / "server-0.log"
    lines = [
        "01 " + established.format(peers[1], 10, 20),
        f"02 RDMA transfer from {peers[1]} failed: failed to allocate fetch staging (1 x 64 bytes)",
        f"03 connection invalidated: remote={peers[1]}",
        f"04 RDMA transfer from {peers[1]} failed: session invalidated before batch execution: local_qpn=10",
        "05 " + established.format(peers[1], 11, 21),
        f"06 connection invalidated: remote={peers[1]}",
        f"07 RDMA transfer from {peers[1]} failed: no connection for remote addr {peers[1]}",
    ]
    left.write_text("\n".join(lines))
    (tmp_path / "server-1.log").write_text("")
    gauges = [
        {
            "pegaflow_rpc_requests_total.ok": 1,
            "pegaflow_rdma_fetch_total_total.prefix.error": 3,
        },
        {"pegaflow_rpc_requests_total.ok": 1},
    ]
    assert check_transport(gauges, logs=tmp_path, endpoints=peers)[0] == {
        "staging": 1,
        "disconnected": 2,
    }
    del lines[-2]
    left.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="unexplained RDMA fetch"):
        check_transport(gauges, logs=tmp_path, endpoints=peers)


def test_handshake_reply_and_fetch_errors_can_arrive_after_teardown(tmp_path):
    peers = ["host:1", "host:2"]
    established = "RDMA connection established: remote={}, qps_per_peer=1, local_qpns=[[{}]], remote_qpns=[[{}]]"
    left = tmp_path / "server-0.log"
    left.write_text(
        "\n".join(
            [
                "01 " + established.format(peers[1], 10, 20),
                f"02 RDMA transfer from {peers[1]} failed: failed to allocate fetch staging (1 x 64 bytes)",
                f"03 connection invalidated: remote={peers[1]}",
                f"04 replay RDMA connection lookup missed: remote={peers[1]}",
                "05 " + established.format(peers[1], 11, 21),
                f"06 RDMA transfer from {peers[1]} failed: no connection for remote addr {peers[1]}",
            ]
        )
    )
    right = tmp_path / "server-1.log"
    right.write_text(
        "04 " + established.format(peers[0], 20, 10) + "\n"
        f"05 RDMA transfer from {peers[0]} failed: send completion failed: local_qpn=20, status=12\n"
    )
    gauges = [
        {
            "pegaflow_rpc_requests_total.ok": 1,
            "pegaflow_rdma_fetch_total_total.prefix.error": n,
        }
        for n in (2, 1)
    ]
    assert (
        check_transport(gauges, logs=tmp_path, endpoints=peers)[0]["disconnected"] == 1
    )
    with left.open("a") as log:
        log.write(f"\n07 replay RDMA connection lookup missed: remote={peers[1]}\n")
    with pytest.raises(ValueError, match="without a recorded teardown"):
        check_transport(gauges, logs=tmp_path, endpoints=peers)
