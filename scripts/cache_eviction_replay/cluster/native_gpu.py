"""Use the installed vLLM block pool and hybrid KV managers for cache replay."""

from types import SimpleNamespace

import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.request import Request, RequestStatus


class PrefixLookupCache:
    """Memoize native lookups until one of their actual block-map reads changes."""

    def __init__(self, manager):
        self.manager = manager
        self.answers = {}
        self.readers = {}
        self.dependencies = None
        self.hits = self.misses = 0
        block_map = manager.block_pool.cached_block_hash_to_block
        get, insert, pop = block_map.get_one_block, block_map.insert, block_map.pop

        def get_one(key):
            if self.dependencies is not None:
                self.dependencies.add(key)
            return get(key)

        def invalidate(key):
            for rid in tuple(self.readers.get(key, ())):
                self.drop(rid)

        def add_block(key, block):
            invalidate(key)
            return insert(key, block)

        def remove_block(key, block_id):
            invalidate(key)
            return pop(key, block_id)

        # Install on this replay pool only. Duplicate-block transitions and
        # previously missing keys go through the same native map methods.
        block_map.get_one_block = get_one
        block_map.insert = add_block
        block_map.pop = remove_block

    def drop(self, rid):
        old = self.answers.pop(rid, None)
        if old is not None:
            for key in old[1]:
                users = self.readers[key]
                users.remove(rid)
                if not users:
                    del self.readers[key]

    def lookup(self, req):
        rid = req.request_id
        cached = self.answers.get(rid)
        if cached is not None:
            self.hits += 1
            return cached[0]
        self.misses += 1
        self.dependencies = set()
        try:
            answer = self.manager.get_computed_blocks(req)
            for key in self.dependencies:
                self.readers.setdefault(key, set()).add(rid)
            self.answers[rid] = answer, self.dependencies
        finally:
            self.dependencies = None
        return answer


class ReplayRequest(SimpleNamespace):
    # Reuse vLLM's own bound on reuse of the last prompt token.
    get_max_cache_hit_length = getattr(Request, "get_max_cache_hit_length", None)


class NativeGpu:
    def __init__(
        self,
        capacity,
        layout,
        page,
        max_model_len,
        chunk,
        kimi,
        *,
        native_config=None,
        profile=None,
    ):
        if native_config is not None:
            from vllm.v1.core.sched.scheduler import Scheduler
            from vllm.v1.core.single_type_kv_cache_manager import MambaManager

            self.manager = KVCacheManager(
                native_config,
                max_model_len,
                scheduler_block_size=profile["scheduler_block_tokens"],
                hash_block_size=page,
                max_in_flight_tokens=chunk,
                dcp_world_size=profile["dcp"],
                num_hash_lookahead_tokens=profile["num_hash_lookahead_tokens"],
            )
            mamba = next(
                g.manager_config.params
                for g in native_config.kv_cache_groups
                if g.manager_cls is MambaManager
            )
            split = SimpleNamespace(
                cache_config=SimpleNamespace(
                    block_size=min(
                        g.block_size
                        for g in native_config.kv_cache_groups
                        if g.prefix_cacheable
                    )
                ),
                block_size=profile["scheduler_block_tokens"],
                scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
                max_num_scheduled_tokens=chunk,
                num_hash_lookahead_tokens=profile["num_hash_lookahead_tokens"],
                hash_block_size=page,
                mamba_partial_cache_hit=self.manager.coordinator.enable_partial_hash_hits,
                mamba_shared_prefix_checkpoint=self.manager.mamba_shared_prefix_checkpoint,
                mamba_prefill_checkpoint_alignment=mamba.prefill_checkpoint_alignment,
                mamba_has_prefill_checkpoint_blocks=mamba.num_prefill_checkpoint_blocks
                > 0,
            )

            def chunk_size(req, before, count):
                req.num_computed_tokens = before
                return Scheduler._mamba_block_aligned_split(split, req, count)

            self.chunk_size = chunk_size
        else:
            from vllm.v1.kv_cache_interface import (
                FullAttentionSpec,
                KVCacheConfig,
                KVCacheGroupSpec,
                MLAAttentionSpec,
                MambaSpec,
            )

            groups = []
            for ns in sorted(layout.namespaces, key=lambda spec: spec.gid):
                if ns.group.kind == "checkpoint":
                    spec = MambaSpec(
                        block_size=page,
                        shapes=((1,),),
                        dtypes=(torch.float32,),
                        page_size_padded=ns.page_bytes,
                        mamba_cache_mode="align",
                    )
                elif kimi:
                    spec = MLAAttentionSpec(
                        block_size=page,
                        num_kv_heads=1,
                        head_size=576,
                        dtype=torch.bfloat16,
                    )
                else:
                    spec = FullAttentionSpec(
                        block_size=page,
                        num_kv_heads=2,
                        head_size=256,
                        dtype=torch.bfloat16,
                    )
                groups.append(KVCacheGroupSpec(list(ns.layers), spec))
            cfg = KVCacheConfig(
                num_blocks=capacity,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                prefix_cache_retention_interval=0,
            )
            self.manager = KVCacheManager(
                cfg,
                max_model_len,
                scheduler_block_size=page,
                hash_block_size=page,
                max_in_flight_tokens=chunk,
            )
        self.capacity = capacity - 1
        self.lookup_cache = PrefixLookupCache(self.manager)
        self.pool = self.manager.block_pool
        self.peak_blocks = 0

    def update_peak(self):
        self.peak_blocks = max(self.peak_blocks, self.active_blocks)

    @property
    def active_blocks(self):
        return self.capacity - self.pool.get_num_free_blocks()

    def pin(self, ids):
        blocks = [self.pool.blocks[i] for i in ids]
        self.pool.touch(blocks)
        return blocks

    @staticmethod
    def request(rid, length, keys, *, skip_prefix_read=False):
        return ReplayRequest(
            request_id=rid,
            session_id=None,
            prefix_cache_hit_limit=0 if skip_prefix_read else None,
            num_tokens=length,
            num_prompt_tokens=length,
            num_computed_tokens=0,
            num_in_flight_tokens=0,
            num_preemptions=0,
            shared_prefix_boundary=0,
            skip_reading_prefix_cache=skip_prefix_read,
            block_hashes=[k.to_bytes(8, "little") + b"\x00" * 24 for k in keys],
            status=RequestStatus.WAITING,
        )

    def lookup(self, req):
        return self.lookup_cache.lookup(req)

    def adopt(self, req, hit, local, external):
        if local or external:
            allocated = self.manager.allocate_slots(
                req,
                0,
                num_new_computed_tokens=local,
                new_computed_blocks=hit,
                num_external_computed_tokens=external,
                delay_cache_blocks=True,
                full_sequence_must_fit=True,
            )
            if allocated is None:
                return False
        self.lookup_cache.drop(req.request_id)
        req.num_computed_tokens = local + external
        req.status = RequestStatus.RUNNING
        self.update_peak()
        return True

    def allocate_step(self, req, before, count):
        req.num_computed_tokens = before
        if (
            self.manager.allocate_slots(req, count, full_sequence_must_fit=before == 0)
            is None
        ):
            return False
        self.update_peak()
        return True

    def block_ids(self, rid):
        return self.manager.get_blocks(rid).get_block_ids()

    def offers(self):
        out = {}
        for m in self.manager.coordinator.single_type_managers:
            for rid, gid, block, boundary in m.take_pending_boundary_state_offloads():
                out.setdefault(rid, []).append((gid, block.block_id, boundary))
        return out
