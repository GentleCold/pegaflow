"""Exercise the released AsyncScheduler with a timing-only GPU executor."""

import json
from collections import Counter, deque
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
    end: float
    result: SchedulerOutput
    ids: list[str]
    samples: list[list[int]]
    posted: object = None


class Replica:
    """One vLLM scheduler and timed executor, regardless of its cache endpoint count."""

    def __init__(self, index, a, profile, kv, conn, server, nodes, timing):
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
        self.saves = deque()
        # Ranks that own the same namespaces submit equal logical byte counts.
        self.rank_save_bytes = set()
        for node in nodes:
            groups = node.layout.namespaces
            for rank in range(node.tp):
                self.rank_save_bytes.add(
                    tuple(
                        ns.page_bytes * len(ns.layers) if ns.roles[rank][1] else 0
                        for ns in groups
                    )
                )
        self.jobs = deque()
        self.posts = deque()
        self.io = deque()
        self.gpu_end = self.io_end = 0.0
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
        self.timing = timing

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
                (self.jobs or self.saves)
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
            duration = 0.0
            samples = []
            for rid, count in result.num_scheduled_tokens.items():
                req = self.sched.requests[rid]
                start = req.num_computed_tokens - count
                uncached = min(count, max(0, req.num_prompt_tokens - start))
                duration += uncached * self.timing["forward_seconds_per_token"]
                duration += (
                    uncached
                    * (2 * start + uncached)
                    * self.timing["attention_seconds_per_pair"]
                )
                samples.append([1] if start + count >= req.num_prompt_tokens else [])
            if ids:
                duration += self.timing["batch_seconds"]
            start = max(now, self.gpu_end)
            if not ids and not plan.loads and self.io:
                duration = max(duration, self.io[0][0] - start)
            self.gpu_end = start + max(duration, 0.00001)
            batch = Batch(self.gpu_end, result, ids, samples)
            self.jobs.append(batch)
            work = result.total_num_scheduled_tokens
            lead = min(
                self.timing["post_lead_limit"],
                work * self.timing["post_lead_per_token"],
            )
            self.posts.append((max(start, self.gpu_end - lead), batch))
            st = self.stats
            st["native_steps"] += 1
            st["max_batch_tokens"] = max(
                st["max_batch_tokens"], sum(result.num_scheduled_tokens.values())
            )
            st["max_inflight_batches"] = max(st["max_inflight_batches"], len(self.jobs))
            st["saves"] += len(plan.saves)
            st["saves0"] += sum(i == 0 for i, _, _ in plan.saves)
            st["saves_ck"] += sum(i != 0 for i, _, _ in plan.saves)

    def finish_saves(self, now):
        while self.saves and self.saves[0][0] <= now:
            _, plan = self.saves.popleft()
            self.queues.submit(plan)

    def enqueue_save(self, available, plan, now):
        # Empty steps advance the watermark only after preceding saves complete.
        end = max(available, self.saves[-1][0]) if self.saves else available
        if plan.saves:
            counts = Counter(g for g, _, _ in plan.saves)
            size = max(
                sum(count * rank[g] for g, count in counts.items())
                for rank in self.rank_save_bytes
            )
            end += (
                self.timing["save_start_seconds"]
                + size * self.timing["save_seconds_per_byte"]
            )
        self.saves.append((end, plan))
        self.finish_saves(now)

    def post_forward(self, now):
        while self.posts and self.posts[0][0] <= now:
            _, batch = self.posts.popleft()
            plan = batch.result.kv_connector_metadata.plan
            if plan.loads:
                sizes = self.nodes[0].layout.namespaces
                byte_count = sum(
                    sizes[g].page_bytes * len(sizes[g].layers)
                    for load in plan.loads
                    for g, _, _ in load.blocks
                )
                self.io_end = (
                    max(now, self.io_end)
                    + self.timing["load_start_seconds"]
                    + byte_count * self.timing["load_seconds_per_byte"]
                )
                self.stats["loads"] += self.server.load(self.instance, plan.loads)
                self.io.append((self.io_end, plan.loads))
            available = batch.end if plan.saves else now
            self.enqueue_save(available, plan, now)
            recv = set()
            while self.io and self.io[0][0] <= now:
                _, loads = self.io.popleft()
                recv.update(load.req_id for load in loads)
            batch.posted = KVConnectorOutput(
                finished_recving=recv,
                kv_connector_worker_meta=PegaWorkerMetadata(self.queues.through()),
            )

    def complete(self, now):
        completed = []
        while self.jobs and self.jobs[0].end <= now:
            batch = self.jobs.popleft()
            if batch.posted is None:
                raise RuntimeError("GPU completion before host post-forward")
            output = ModelRunnerOutput(
                batch.ids,
                batch.samples,
                kv_connector_output=batch.posted,
            )
            # A later in-flight batch can also mention an already finished request.
            live = [rid for rid in batch.ids if rid in self.sched.requests]
            self.sched.update_from_output(batch.result, output)
            for rid in live:
                if rid not in self.sched.requests:
                    self.dump[int(rid)]["prefill_end"] = now
                    completed.append(int(rid))
        return completed

    def finish(self):
        if self.saves or self.io or self.jobs or self.sched.has_requests():
            raise RuntimeError(f"replica {self.index} stopped with pending work")
        self.stats["worker_rpcs"] = self.queues.finish()
        self.conn.on_saved_through(self.queues.last_step)
