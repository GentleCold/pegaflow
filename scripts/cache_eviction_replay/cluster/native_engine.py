"""Exercise the released AsyncScheduler one scheduler step per tick."""

import json
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from pegaflow.connector_v2.connector import PegaKVConnectorV2, PegaWorkerMetadata
from rank_workers import RankWorkers
from vllm.config import SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import KVConnectorFactory
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


@lru_cache(maxsize=65536)
def page_hash(key):
    return key.to_bytes(32, "little")


def build(a, profile, kv, conn, nodes):
    spec = sc = None
    if profile.get("num_speculative_tokens"):
        draft = json.loads((Path(a.layout).parent / "dspark-config.json").read_text())
        spec = NS(
            num_speculative_tokens=profile["num_speculative_tokens"],
            num_speculative_tokens_per_batch_size=None,
            prefill_context_kv_only=False,
            draft_model_config=NS(hf_config=NS(**draft)),
        )
        sc = DSparkSpeculatorConfig(spec)
        spec.max_num_new_slots_for_drafting = sc.max_num_new_slots_for_drafting
    transfer = NS(
        is_kv_consumer=True,
        is_kv_producer=True,
        kv_load_failure_policy="recompute",
        kv_role="kv_both",
    )
    cfg = NS(
        scheduler_config=SchedulerConfig(
            max_model_len=a.max_model_len,
            is_encoder_decoder=False,
            max_num_seqs=a.max_num_seqs,
            max_num_batched_tokens=a.chunk,
            async_scheduling=True,
        ),
        cache_config=NS(
            enable_prefix_caching=True,
            num_gpu_blocks=a.gpu,
            enable_mamba_shared_prefix_checkpoint=False,
            block_size=min(
                g.block_size for g in kv.kv_cache_groups if g.prefix_cacheable
            ),
        ),
        model_config=NS(
            uses_mrope=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            max_model_len=a.max_model_len,
            runner_type="generate",
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
            multimodal_config=None,
        ),
        lora_config=None,
        kv_events_config=None,
        ec_events_config=None,
        parallel_config=NS(
            data_parallel_index=0,
            decode_context_parallel_size=profile["dcp"],
            data_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        observability_config=NS(
            per_request_spec_decode_metrics=False,
            kv_cache_metrics=False,
            enable_mfu_metrics=False,
            enable_logging_iteration_details=False,
        ),
        is_mm_encoder_only=False,
        kv_transfer_config=transfer,
        max_concurrent_batches=2,
        ec_transfer_config=None,
        ec_manager_config=NS(get_encoder_cache_manager_obj=lambda: None),
        num_scheduled_spec_tokens=sc.num_scheduled_spec_tokens if sc else 0,
        num_lookahead_tokens=sc.num_lookahead_tokens if sc else 0,
        num_prefill_lookahead_tokens=sc.num_prefill_lookahead_tokens if sc else 0,
        num_hash_lookahead_tokens=sc.num_hash_lookahead_tokens if sc else 0,
        speculative_config=spec,
        max_in_flight_tokens=a.chunk * 2,
        aux_output_config=NS(enabled=False),
        profiler_config=NS(profiler=None),
        watermark_config=None,
    )
    cli = PegaKVConnectorV2.__new__(PegaKVConnectorV2)
    KVConnectorBase_V1.__init__(cli, cfg, KVConnectorRole.SCHEDULER, kv)
    cli._scheduler, cli._worker, cli._pins_bound = conn, None, False
    cli._layout = nodes[0].layout
    with patch.object(KVConnectorFactory, "create_connector", return_value=cli):
        from vllm.v1.structured_output import StructuredOutputManager

        grammar = StructuredOutputManager.__new__(StructuredOutputManager)
        sched = AsyncScheduler(
            cfg,
            kv,
            grammar,
            block_size=profile["scheduler_block_tokens"],
            hash_block_size=profile["block_tokens"],
        )
    # Same per-request override as the historical HTTP serving harness.
    if a.disable_gpu_prefix_read:
        sched.kv_cache_manager.prefix_cache_lookup_enabled = lambda request: False
    return sched


@dataclass
class Batch:
    result: SchedulerOutput
    ids: list[str]
    samples: list[list[int]]


class Replica:
    """One vLLM scheduler, regardless of its cache endpoint count.

    As in the engine core, up to two scheduled batches are outstanding. A tick
    is one forward pass: it finishes the oldest batch. The worker returns a
    batch without scheduled tokens at once, see `skips_forward`.
    """

    def __init__(self, index, a, profile, kv, conn, server, nodes):
        self.index = index
        self.sched = build(a, profile, kv, conn, nodes)
        self.queues = RankWorkers(nodes, a.instance)
        self.conn = conn
        self.server = server
        self.nodes = nodes
        self.instance = a.instance
        self.bt = profile["block_tokens"]
        # Request copies the input before scheduling. All token identity is in block_hashes.
        self.prompt_zeros = np.zeros(a.max_model_len, dtype=np.int32)
        self.options = SamplingParams(temperature=0.0, max_tokens=1)
        self.jobs = deque()
        # Requests whose loads the last finished batch issued.
        self.loading = set()
        self.busy_ticks = 0
        self.dump = {}
        self.stats = dict(
            saves=0,
            saves0=0,
            saves_ck=0,
            loads=0,
            native_steps=0,
            max_batch_tokens=0,
            max_inflight_batches=0,
        )

    def admit(self, n, now, row, keys, status):
        self.dump[n] = dict(
            n=n,
            node=self.index,
            arrival=now,
            **{k: row[k] for k in ("si", "sid", "j", "prompt")},
        )
        if status:
            self.dump[n].update(t=now, lb=0, rb=0, ram_pages=0, status=status)
            return
        req = Request(
            str(n),
            self.prompt_zeros[: row["prompt"]],
            self.options,
            None,
            arrival_time=now,
            block_hashes=list(map(page_hash, keys)),
        )
        self.sched.add_request(req)

    def record_hit(self, rid, now, loads):
        row = self.dump[int(rid)]
        if "lb" in row:
            return
        req = self.sched.requests[rid]
        data = req.prefill_stats
        local, external = data.num_local_cached_tokens, data.num_external_cached_tokens
        if local % self.bt or external % self.bt:
            raise ValueError(
                f"unaligned prefill counters for {rid}: {local}, {external}"
            )
        origin = self.conn.origins.pop(rid, None)
        ram = 0
        if external:
            if not origin:
                raise RuntimeError(f"missing tier attribution for {rid}")
            lease, begin, end, ram = origin
            if (begin, end) != (local, local + external) or not any(
                lease in load.leases for load in loads if load.req_id == rid
            ):
                raise RuntimeError(
                    f"cache tier attribution does not match consumed lease for {rid}"
                )
        rb = (local + external) // self.bt
        record = self.conn._reqs.get(rid)
        row.update(
            t=now,
            lb=local // self.bt,
            rb=rb,
            ram_pages=ram,
            full=max(rb, record.junction // self.bt if record else 0),
            top=req.shared_prefix_boundary,
        )

    def schedule(self, now):
        while len(self.jobs) < 2 and self.sched.should_schedule():
            if (
                self.jobs
                and self.conn.has_pending_saves()
                and not (
                    self.sched.has_unfinished_requests()
                    or self.sched.has_finished_requests()
                )
            ):
                break
            result = self.sched.schedule()
            if self.conn.error:
                raise self.conn.error
            plan = result.kv_connector_metadata.plan
            ids = list(result.num_scheduled_tokens)
            for rid in set(ids) | {load.req_id for load in plan.loads}:
                self.record_hit(rid, now, plan.loads)
            samples = []
            for rid in ids:
                req = self.sched.requests[rid]
                samples.append(
                    [1] if req.num_computed_tokens >= req.num_prompt_tokens else []
                )
            self.jobs.append(Batch(result, ids, samples))
            st = self.stats
            st["native_steps"] += 1
            st["max_batch_tokens"] = max(
                st["max_batch_tokens"], sum(result.num_scheduled_tokens.values())
            )
            st["max_inflight_batches"] = max(st["max_inflight_batches"], len(self.jobs))
            st["saves"] += len(plan.saves)
            st["saves0"] += sum(i == 0 for i, _, _ in plan.saves)
            st["saves_ck"] += sum(i != 0 for i, _, _ in plan.saves)

    def skips_forward(self):
        """Whether the oldest batch returns before the next forward pass ends.

        A batch without scheduled tokens costs the worker no forward pass. The
        driver finishes it within the tick when that changes the next schedule:
        it issues loads, reports loads, or frees the slot ahead of a forward
        pass. A lone batch that does none of these waits for the tick.
        """
        if not self.jobs or self.jobs[0].ids:
            return False
        plan = self.jobs[0].result.kv_connector_metadata.plan
        return bool(
            plan.loads or self.loading or (len(self.jobs) > 1 and self.jobs[1].ids)
        )

    def complete(self, now):
        """Finish the oldest batch and return the requests that ended with it."""
        if not self.jobs:
            return []
        batch = self.jobs.popleft()
        self.busy_ticks += bool(batch.ids)
        plan = batch.result.kv_connector_metadata.plan
        # Host copies take a small part of a step: loads issued by one batch
        # are reported with the next, and this batch's saves are stored before
        # the next step is scheduled.
        received, self.loading = self.loading, set()
        if plan.loads:
            self.stats["loads"] += self.server.load(self.instance, plan.loads)
            self.loading = {load.req_id for load in plan.loads}
        output = ModelRunnerOutput(
            batch.ids,
            batch.samples,
            kv_connector_output=KVConnectorOutput(
                finished_recving=received,
                kv_connector_worker_meta=PegaWorkerMetadata(self.queues.through()),
            ),
        )
        # A later in-flight batch can also mention an already finished request.
        live = [rid for rid in batch.ids if rid in self.sched.requests]
        self.sched.update_from_output(batch.result, output)
        self.queues.submit(plan)
        completed = []
        for rid in live:
            if rid not in self.sched.requests:
                self.dump[int(rid)]["prefill_end"] = now
                completed.append(int(rid))
        return completed

    def finish(self):
        if self.loading or self.jobs or self.sched.has_requests():
            raise RuntimeError(f"replica {self.index} stopped with pending work")
        self.stats["worker_rpcs"] = self.queues.finish()
        self.conn.on_saved_through(self.queues.last_step)
