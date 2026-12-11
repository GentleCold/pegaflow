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
