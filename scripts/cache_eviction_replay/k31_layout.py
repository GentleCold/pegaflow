"""Rebuild the B300 Pro prefill geometry with the replay host's native vLLM planner."""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    kda_prefill_checkpoint_alignment,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import (
    _get_packed_kv_cache_groups,
    get_kv_cache_config_from_groups,
)
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    resolve_dcp_kv_block_size,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    DFlashSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    MLAAttentionSpec,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


def native_groups(profile, target, draft):
    if version("vllm") != "0.35.0":
        raise ValueError("K3.1 Pro replay requires vLLM 0.35.0")
    cfg = target["text_config"]
    linear = cfg["linear_attn_config"]
    tp = profile["tp"]
    block = profile["prefix_match_unit"]
    shapes = MambaStateShapeCalculator.kda_state_shape(
        tp,
        linear["num_heads"],
        linear["head_dim"],
        conv_kernel_size=linear["short_conv_kernel_size"],
        num_spec=profile["num_speculative_tokens"],
    )
    state_bytes = [math.prod(shape) * torch.float32.itemsize for shape in shapes]
    if state_bytes != profile["mamba_state_bytes_per_rank"]:
        raise ValueError(
            f"KDA state geometry differs from the prefill registration: {state_bytes}"
        )
    kda = MambaSpec(
        block_size=block,
        shapes=shapes,
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    mla = MLAAttentionSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"],
        dtype=torch.float8_e4m3fn,
    )
    # MXFP4 index keys pack two values per byte plus one scale per 32 values.
    head = cfg["dsa_config"]["index_head_dim"]
    index = MLAAttentionSpec(
        block_size=block,
        num_kv_heads=1,
        head_size=head // 2 + head // 32,
        dtype=torch.uint8,
    )
    draft_cfg = draft["transformer_layer_config"]
    window = AttentionSpec(
        block_size=block,
        num_kv_heads=draft_cfg["num_key_value_heads"] // tp,
        head_size=draft_cfg["head_dim"],
        dtype=getattr(torch, draft["dtype"]),
        dcp_sharded=False,
    )
    # The B300 prefill log selects FlashKDA with FP32 recurrent state.
    alignment = kda_prefill_checkpoint_alignment("flashkda")
    kda = MambaManager.layer_config(
        kda,
        enable_prefix_caching=True,
        num_speculative_blocks=profile["num_speculative_tokens"],
        num_prefill_checkpoint_blocks=int(alignment is not None),
        prefill_checkpoint_alignment=alignment,
    )
    mla = FullAttentionManager.layer_config(mla)
    index = FullAttentionManager.layer_config(index)
    speculator = DSparkSpeculatorConfig(
        SimpleNamespace(
            num_speculative_tokens=profile["num_speculative_tokens"],
            num_speculative_tokens_per_batch_size=None,
            prefill_context_kv_only=False,
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(**draft)),
        )
    )
    window = DFlashSlidingWindowManager.layer_config(
        window,
        sliding_window=draft_cfg["sliding_window"],
        num_speculative_tokens=profile["num_speculative_tokens"],
        max_in_flight_steps=2,
        num_lookahead_tokens=speculator.num_lookahead_tokens,
    )
    layers = {}
    full = set(linear["full_attn_layers"])
    states = set(linear["kda_layers"])
    if (
        full != set(cfg["dsa_config"]["dsa_layers"])
        or states & full
        or states | full != set(range(1, cfg["num_hidden_layers"] + 1))
    ):
        raise ValueError("Unrecognized target attention pattern")
    for n in range(1, cfg["num_hidden_layers"] + 1):
        if n in full:
            layers[f"mla.{n}"] = mla
            layers[f"index.{n}"] = index
        else:
            layers[f"kda.{n}"] = kda
    for n, layer in enumerate(draft_cfg["layer_types"]):
        if layer != "sliding_attention":
            raise ValueError("Unrecognized draft attention pattern")
        layers[f"draft.{n}"] = window
    groups = _get_packed_kv_cache_groups(
        SimpleNamespace(
            cache_config=SimpleNamespace(
                get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC
            )
        ),
        layers,
    )
    if not groups:
        raise ValueError("The native planner did not pack the five B300 groups")
    spans = [resolve_dcp_kv_block_size(g, profile["dcp"]) for g in groups]
    pages = sorted({lc.spec.page_size_bytes for lc in layers.values()})
    if (
        spans != profile["group_block_tokens"]
        or pages != profile["layer_page_bytes_per_rank"]
    ):
        raise ValueError(
            f"Native plan differs from requested geometry: {spans=} {pages=}"
        )
    return groups


def runtime_config(profile, directory):
    groups = native_groups(
        profile,
        json.loads((directory / "config.json").read_text()),
        json.loads((directory / "dspark-config.json").read_text()),
    )
    return materialize(groups, profile["gpu_blocks"], profile["prefix_match_unit"])


def materialize(groups, blocks, page):
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            prefix_cache_retention_interval=0,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    config = get_kv_cache_config_from_groups(cfg, groups, blocks)
    config.hash_block_size = page
    config.kv_cache_layout = "BLHNC"
    return config


def k3_connector_profile(profile, directory, blocks):
    """Use the K3 TP8 layer placement with the current vLLM cache managers."""
    if version("vllm") != "0.35.0":
        raise ValueError("K3 replay requires vLLM 0.35.0")
    cfg = json.loads((directory / "kimi-k3-config.json").read_text())["text_config"]
    linear = cfg["linear_attn_config"]
    page = profile["block_tokens"]
    shapes = MambaStateShapeCalculator.kda_state_shape(
        profile["tp"],
        linear["num_heads"],
        linear["head_dim"],
        conv_kernel_size=linear["short_conv_kernel_size"],
    )
    dtypes = MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto", "auto")
    mla = MLAAttentionSpec(
        block_size=page,
        num_kv_heads=1,
        head_size=cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"],
        dtype=torch.bfloat16,
    )
    kda = MambaSpec(
        block_size=page,
        shapes=shapes,
        dtypes=dtypes,
        page_size_padded=mla.page_size_bytes,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    if kda.state_content_size_bytes != profile["kda_state_bytes"]:
        raise ValueError("K3 recurrent-state size disagrees with the model layout")
    alignment = kda_prefill_checkpoint_alignment("flashkda")
    policies = {
        "full": FullAttentionManager.layer_config(mla),
        "checkpoint": MambaManager.layer_config(
            kda,
            enable_prefix_caching=True,
            num_prefill_checkpoint_blocks=int(alignment is not None),
            prefill_checkpoint_alignment=alignment,
        ),
    }
    groups = []
    for row in sorted(profile["groups"], key=lambda g: g["gid"]):
        policy = policies[row["kind"]]
        if policy.spec.page_size_bytes != row["page_bytes"] or row["gid"] != len(
            groups
        ):
            raise ValueError(
                "K3 page size or group ordering disagrees with the model layout"
            )
        groups.append(
            KVCacheGroup(
                kv_cache_specs=dict.fromkeys(row["layers"], policy.spec),
                manager_config=policy.manager_config,
                block_size=page,
            )
        )
    config = materialize(groups, blocks, page)
    sizes = {tensor.size for tensor in config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("Expected one shared K3 KV allocation per rank")
    return {
        **profile,
        "dcp": 1,
        "gpu_kv_bytes_per_rank": sizes.pop(),
        "scheduler_block_tokens": page,
        "num_hash_lookahead_tokens": 0,
        "group_block_tokens": [page] * len(groups),
        "replay_vllm": version("vllm"),
    }, generate_scheduler_kv_cache_config([config])


def replay_namespaces(config, profile):
    """Map native 0.35 manager policies and tensor placements to replay slots."""
    from pegaflow.connector_v2 import semantics as sem
    from pegaflow.connector_v2.layout import Parallel, _content, _roles

    par = Parallel(tp_size=profile["tp"], dcp_size=profile["dcp"])
    slots = {name: t.layer_stride for t in config.kv_cache_tensors for name in t.layers}
    kinds = {
        FullAttentionManager: sem.FULL,
        MambaManager: sem.CHECKPOINT,
        DFlashSlidingWindowManager: sem.WINDOW,
    }
    namespaces = []
    for gid in config.prefix_cacheable_group_ids:
        group = config.kv_cache_groups[gid]
        specs = group.kv_cache_specs
        span = resolve_dcp_kv_block_size(group, par.dcp_size)
        kind = kinds[group.manager_cls]
        contents = {_content(spec, par, gid, None) for spec in specs.values()}
        if len(contents) != 1 or any(
            slots[n] != spec.page_size_bytes for n, spec in specs.items()
        ):
            raise ValueError(f"Invalid rank split or BLHNC placement for group {gid}")
        # The connector keeps one copy of a part per CPU socket; one socket
        # unless the profile lists the socket of each rank.
        sockets = tuple(profile.get("rank_sockets") or (0,) * par.world_size)
        roles = _roles(contents.pop(), sockets)
        layers = tuple(specs)
        packed_spans = ()
        sizes = {slots[n] for n in layers}
        if len(sizes) == 1:
            page_bytes = sizes.pop()
        else:
            # Same compound-slot representation as the mixed-width V2 worker.
            packed_spans = tuple(sorted((n, slots[n]) for n in layers))
            page_bytes = sum(slots[n] for n in layers)
            layers = (min(layers),)
        namespaces.append(
            dict(
                gid=gid,
                kind=kind,
                block_tokens=span,
                window_tokens=group.sliding_window_reach,
                window_at_request_end=group.manager_cls is DFlashSlidingWindowManager,
                hash_scale=span // config.hash_block_size,
                layers=layers,
                packed_spans=packed_spans,
                page_bytes=page_bytes,
                num_groups=sum(save for _, save in roles),
                roles=roles,
            )
        )
    return sorted(namespaces, key=lambda ns: ns["kind"] != sem.FULL)


def connector_profile(profile, directory, dcp=None):
    # Validate the native workers against the recorded reference first. DCP
    # changes logical token spans, while physical tensor sizes stay per rank.
    config = runtime_config(profile, directory)
    dcp = profile["dcp"] if dcp is None else dcp
    if dcp not in (1, profile["tp"]):
        raise ValueError("Use DCP1 or DCP8 for the TP8 comparison")
    spans = [resolve_dcp_kv_block_size(g, dcp) for g in config.kv_cache_groups]
    profile = {**profile, "dcp": dcp, "group_block_tokens": spans}
    groups = replay_namespaces(config, profile)
    native = generate_scheduler_kv_cache_config([config])
    if replay_namespaces(native, profile) != groups:
        raise ValueError("Worker and scheduler disagree on namespace registration")
    speculator = DSparkSpeculatorConfig(
        SimpleNamespace(num_speculative_tokens=profile["num_speculative_tokens"])
    )
    if speculator.num_hash_lookahead_tokens:
        raise ValueError("Trace keys cover the page through its last token only")
    # BLHNC groups alias one allocation. Every tensor reports that allocation's size.
    allocations = {t.size for t in config.kv_cache_tensors}
    if len(allocations) != 1:
        raise ValueError("Expected one shared BLHNC allocation per rank")
    return {
        **profile,
        "groups": groups,
        "block_tokens": config.hash_block_size,
        "scheduler_block_tokens": math.lcm(*(g["block_tokens"] for g in groups)),
        "gpu_kv_bytes_per_rank": allocations.pop(),
        "num_hash_lookahead_tokens": speculator.num_hash_lookahead_tokens,
        "replay_vllm": version("vllm"),
    }, native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    profile, _ = connector_profile(
        json.loads(args.profile.read_text()), args.profile.parent
    )
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
