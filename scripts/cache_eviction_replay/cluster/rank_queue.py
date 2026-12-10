"""Run the production V2 saver loop in one independent process per TP rank."""

import os
import pickle
import sys
import time
from types import SimpleNamespace

import numpy as np

from pegaflow import EngineRpcClient
from pegaflow.connector_v2.worker import Worker, _NsGeometry


class Ready:
    def __init__(self, when):
        self.when = when

    def synchronize(self):
        remaining = self.when - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)


def main():
    incoming = sys.stdin.buffer
    outgoing = sys.stdout.buffer
    endpoint, instance, rank, groups = pickle.load(incoming)
    namespaces = [SimpleNamespace(namespace=ns, roles=roles) for ns, roles, _ in groups]
    clock = 0.0
    saved, rejected = set(), []
    rpc = EngineRpcClient(endpoint)

    class SaveRpc:
        def save_objects(self, instance, device, writes):
            try:
                rpc.save_objects(instance, device, writes)
            except ValueError as exc:
                if "pinned pool exhausted while allocating" not in str(exc):
                    os._exit(3)
                rejected.append(str(exc))
                raise
            saved.update(key for key, _, _ in writes)

    worker = Worker(
        SimpleNamespace(namespaces=namespaces),
        SaveRpc(),
        instance,
        rank,
        rank,
        None,
        lambda: Ready(clock),
    )
    for _, _, spans in groups:
        pairs = np.frombuffer(spans, dtype="<u8").reshape(-1, 2)
        worker._geo.append(
            _NsGeometry(0, pairs[:, 0], np.zeros(len(pairs), dtype="<u8"), pairs[:, 1])
        )

    def reply(msg):
        pickle.dump(msg, outgoing)
        outgoing.flush()

    reply(True)
    while True:
        cmd = pickle.load(incoming)
        if cmd == "poll":
            reply(worker.saved_through())
        elif cmd == "end":
            worker.shutdown()
            reply((len(rejected), saved, worker.take_stats(), worker.saved_through()))
            return
        else:
            step, clock, saves = cmd
            worker.save(SimpleNamespace(step=step, saves=saves))


if __name__ == "__main__":
    main()
