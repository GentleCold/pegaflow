"""Exercise the released AsyncScheduler with a timing-only GPU executor."""

import heapq
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from vllm.config import SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import KVConnectorFactory
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from pegaflow.connector_v2.connector import PegaKVConnectorV2, PegaWorkerMetadata


def build(a, profile, kv, conn, nodes):
    draft = json.loads((Path(a.layout).parent / "dspark-config.json").read_text())
    spec = NS(
        num_speculative_tokens=4,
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
            max_model_len=278528,
            is_encoder_decoder=False,
            max_num_seqs=a.max_num_seqs,
            max_num_batched_tokens=a.chunk,
            async_scheduling=True,
        ),
        cache_config=NS(
            enable_prefix_caching=True,
            num_gpu_blocks=a.gpu,
            enable_mamba_shared_prefix_checkpoint=True,
            block_size=min(
                g.block_size for g in kv.kv_cache_groups if g.prefix_cacheable
            ),
        ),
        model_config=NS(
            uses_mrope=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            max_model_len=278528,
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
            decode_context_parallel_size=1,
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
        num_scheduled_spec_tokens=sc.num_scheduled_spec_tokens,
        num_lookahead_tokens=sc.num_lookahead_tokens,
        num_prefill_lookahead_tokens=sc.num_prefill_lookahead_tokens,
        num_hash_lookahead_tokens=sc.num_hash_lookahead_tokens,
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
    sched.kv_cache_manager.prefix_cache_lookup_enabled = lambda request: False
    return sched


def replay(a, profile, kv, conn, srv, nodes, rows, keys_of, obj_of, ingress, update):
    from wall_queue import RankQueues

    queues = RankQueues(nodes, a.instance, a.host, (a.base_port, a.base_port + 1))
    sched = build(a, profile, kv, conn, nodes)
    bt = profile["block_tokens"]
    options = SamplingParams(temperature=0.0, max_tokens=1)
    incoming = []
    next_turn = {}
    last = {}
    requests = {}
    dump = {}
    finished = set()
    for n, row in enumerate(rows):
        session = (row["si"], row["sid"])
        if session in last:
            next_turn[last[session]] = n
        else:
            heapq.heappush(incoming, (row["engine_ready"], n))
        last[session] = n
    jobs = []
    waiting_io = []
    gpu_end = 0.0
    last_io = 0.0
    now = 0.0
    step_count = 0
    st = dict(
        saves=0,
        saves0=0,
        saves_ck=0,
        loads=0,
        max_inflight_batches=0,
        max_batch_tokens=0,
    )
    page = nodes[0].layout.namespaces[0]
    rate = page.page_bytes * len(page.layers) / ingress["seconds_per_external_page"]

    def add_arrivals():
        while incoming and incoming[0][0] <= now:
            at, n = heapq.heappop(incoming)
            row = rows[n]
            req = Request(
                str(n),
                np.zeros(row["prompt"], dtype=np.int32),
                options,
                None,
                arrival_time=at,
                block_hashes=[k.to_bytes(8, "little") + bytes(24) for k in keys_of(n)],
            )
            requests[str(n)] = req
            sched.add_request(req)

    while incoming or jobs or waiting_io or sched.has_requests():
        if now > 900 or step_count > 20000:
            raise RuntimeError(f"native scheduler cutoff {now=} {step_count=}")
        queues.pace(now)
        add_arrivals()
        while len(jobs) < 2 and sched.should_schedule():
            step_count += 1
            update(step_count)
            result = sched.schedule()
            plan = result.kv_connector_metadata.plan
            ids = list(result.num_scheduled_tokens)
            duration = 0.0
            samples = []
            new_loads = plan.loads
            for rid, count in result.num_scheduled_tokens.items():
                req = requests[rid]
                start = req.num_computed_tokens - count
                uncached = min(count, max(0, req.num_prompt_tokens - start))
                duration += (
                    uncached * 0.03829658 / 1000
                    + uncached * (2 * start + uncached) * 0.01727387 / 1e9
                )
                samples.append([1] if start + count >= req.num_prompt_tokens else [])
            # Isolated HTTP fit includes the fixed request cost once per finishing forward.
            if any(samples):
                duration += 0.072071626
            start = max(now, gpu_end)
            if new_loads:
                byte_count = sum(
                    nodes[0].layout.namespaces[g].page_bytes
                    * len(nodes[0].layout.namespaces[g].layers)
                    for load in new_loads
                    for g, _, _ in load.blocks
                )
                last_io = max(start, last_io) + byte_count / rate
                waiting_io.append((last_io, new_loads))
            # A polling-only execute need not spin through fictitious GPU forwards.
            if not ids and not new_loads and waiting_io:
                duration = max(duration, waiting_io[0][0] - start)
            if not ids and not new_loads and not waiting_io and jobs:
                # Keep the empty output in order behind its in-flight predecessor.
                duration = 0.0
            gpu_end = start + max(duration, 0.00001)
            queues.submit(plan, gpu_end)
            jobs.append((gpu_end, result, ids, samples, plan))
            for rid in set(ids) | {load.req_id for load in new_loads}:
                if rid in dump:
                    continue
                n = int(rid)
                row = rows[n]
                req = requests[rid]
                data = req.prefill_stats
                if data is None:
                    raise RuntimeError(f"missing native prefill stats for {rid}")
                hit = data.num_external_cached_tokens
                assert data.num_local_cached_tokens == 0 and hit % bt == 0
                rb = hit // bt
                dump[rid] = dict(
                    n=n,
                    si=row["si"],
                    sid=row["sid"],
                    j=row["j"],
                    node=0,
                    prompt=row["prompt"],
                    lb=0,
                    rb=rb,
                    ram_pages=rb,
                    full=max(rb, conn._reqs[rid].junction // bt),
                    top=req.shared_prefix_boundary,
                    t=now,
                )
            st["max_batch_tokens"] = max(
                st["max_batch_tokens"], sum(result.num_scheduled_tokens.values())
            )
            st["max_inflight_batches"] = max(st["max_inflight_batches"], len(jobs))
            if not ids:
                break
        if jobs:
            now, result, ids, samples, plan = jobs.pop(0)
            queues.pace(now)
            recv = set()
            while waiting_io and waiting_io[0][0] <= now:
                _, loads = waiting_io.pop(0)
                st["loads"] += srv.load(a.instance, loads)
                recv.update(load.req_id for load in loads)
            if plan.saves:
                st["saves"] += len(plan.saves)
                st["saves0"] += sum(i == 0 for i, _, _ in plan.saves)
                st["saves_ck"] += sum(i != 0 for i, _, _ in plan.saves)
            output = ModelRunnerOutput(
                ids,
                samples,
                kv_connector_output=KVConnectorOutput(
                    finished_recving=recv,
                    kv_connector_worker_meta=PegaWorkerMetadata(queues.through()),
                ),
            )
            sched.update_from_output(result, output)
            for rid in ids:
                n = int(rid)
                if rid not in sched.requests and rid not in finished:
                    finished.add(rid)
                    if n in next_turn:
                        child = next_turn[n]
                        heapq.heappush(
                            incoming,
                            (
                                max(now, rows[child]["t0"])
                                + rows[child]["prompt"]
                                * ingress["seconds_per_input_token"],
                                child,
                            ),
                        )
        elif incoming:
            now = max(now, incoming[0][0])
        else:
            raise RuntimeError("native scheduler stalled without an executor event")
    assert len(dump) == len(rows) == len(finished) and not conn.error
    st["worker_rpcs"] = queues.finish()
    conn.on_saved_through(queues.last_step)
    st.update(
        native_steps=step_count,
        virtual_end=now,
        clock_lag_p99_s=sorted(queues.lags)[int(0.99 * len(queues.lags))],
    )
    return list(dump.values()), st
