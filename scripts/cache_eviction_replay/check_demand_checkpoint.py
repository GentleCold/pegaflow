"""Verify sparse checkpoint discovery and payload transfer on two TP8 peers."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import sim_conn as sim
from check_fixed_origins import wait_for_owners
from ordered_scheduler import OrderedProbeScheduler


def check(build, output, port):
    sim.BT = 768
    layout = sim.make_layout(8, json.loads(Path("../research/kimi-layout.json").read_text()))
    member_size = 162_791_424 // 1728
    fleet = sim.Fleet(port, "10.121.196.3", str(output), 8)
    schema = build / "engine.desc"
    instance = "blocks"
    try:
        fleet.start(
            2,
            64 * 2**20,
            str(build / "pegaflow-server"),
            "mlx5_bond_0",
            port - 5000,
            1,
            ["0", "1"],
            None,
        )
        fleet.wait_ready()
        reader, peer = [fleet.connect(i, instance, layout, 1 / 1728, schema) for i in range(2)]
        scheduler = OrderedProbeScheduler(
            layout, sim.Rpc(reader.cli, False, reader.probe), instance, eviction_alpha=0.15
        )

        def query(name, pages, resume, expected_remote):
            def transferred():
                return int(
                    sim.metrics(port + 1000).get("pegaflow_rdma_fetch_bytes_total.members.ok", 0)
                )

            before = transferred()
            hashes = [sim.pfx(k) for k in pages]
            req = sim.Req(name, len(pages) * sim.BT + 1, hashes)
            tokens, _ = sim.lookup(scheduler, req, 0)
            assert tokens == resume * sim.BT
            if tokens:
                hit = scheduler._reqs[name].hit
                blocks = [(0, k, 0) for k in hashes[:resume]] + [
                    (g, hashes[resume - 1], 0) for g in (1, 2, 3)
                ]
                plan = SimpleNamespace(fail=False, leases=list(hit.leases.values()), blocks=blocks)
                assert reader.load(instance, [plan]) == len(blocks)
            delta = transferred() - before
            assert delta == expected_remote * member_size, (name, delta, expected_remote)
            return {"resume_pages": resume, "remote_member_bytes": delta}

        pages = list(range(1, 7))
        # Full MLA locally. Page 2 is complete on peer; page 4 needs just group 3.
        # Page 6 has two remote groups, leaving a hole in the group intersection.
        local = [k << 2 for k in pages] + [(4 << 2) | g for g in (1, 2)]
        remote = [(2 << 2) | g for g in (1, 2, 3)] + [(4 << 2) | 3] + [(6 << 2) | g for g in (1, 2)]
        reader.save(instance, local)
        peer.save(instance, remote)
        wait_for_owners(schema, port - 5000, local + remote)
        out = {
            "deepest_joint": query("mixed", pages, 4, 1),
            "warm_repeat": query("repeat", pages, 4, 0),
        }
        pages = list(range(11, 15))
        local = [k << 2 for k in pages]
        remote = [(k << 2) | g for k, g in zip(pages, (1, 2, 3, 1), strict=True)]
        reader.save(instance, local)
        peer.save(instance, remote)
        wait_for_owners(schema, port - 5000, local + remote)
        out["no_joint"] = query("no-joint", pages, 0, 0)
        return out
    finally:
        fleet.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("port", type=int)
    a = p.parse_args()
    print(json.dumps(check(a.build.resolve(), a.output.resolve(), a.port), indent=2))
