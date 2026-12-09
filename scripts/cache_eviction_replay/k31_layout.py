"""Rebuild the B300 Pro prefill geometry with the replay host's native vLLM planner."""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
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
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec, MambaSpec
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
    window = SlidingWindowManager.layer_config(
        window, sliding_window=draft_cfg["sliding_window"]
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
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            prefix_cache_retention_interval=0,
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    config = get_kv_cache_config_from_groups(cfg, groups, profile["gpu_blocks"])
    config.hash_block_size = profile["prefix_match_unit"]
    config.kv_cache_layout = profile["kv_cache_layout"]
    return config


def replay_namespaces(config, profile):
    """Map native 0.35 manager policies and tensor placements to replay slots."""
    from pegaflow.connector_v2 import semantics as sem
    from pegaflow.connector_v2.layout import Parallel, _content, _roles

    par = Parallel(tp_size=profile["tp"], dcp_size=profile["dcp"])
    slots = {name: t.layer_stride for t in config.kv_cache_tensors for name in t.layers}
    kinds = {
        FullAttentionManager: sem.FULL,
        MambaManager: sem.CHECKPOINT,
        SlidingWindowManager: sem.WINDOW,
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
        roles = _roles(contents.pop(), (0,) * par.world_size)
        layers = tuple(specs)
        sizes = {slots[n] for n in layers}
        if len(sizes) == 1:
            page_bytes = sizes.pop()
        else:
            # Same compound-slot representation as the mixed-width V2 worker.
            page_bytes = sum(slots[n] for n in layers)
            layers = (min(layers),)
        namespaces.append(
            dict(
                gid=gid,
                kind=kind,
                block_tokens=span,
                window_tokens=group.sliding_window_reach,
                hash_scale=span // config.hash_block_size,
                layers=layers,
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
