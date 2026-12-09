"""Rebuild the B300 Pro prefill geometry with the replay host's native vLLM planner."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.v1.core.kv_cache_utils import (
    _get_packed_kv_cache_groups,
    resolve_dcp_kv_block_size,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, MambaSpec, SlidingWindowSpec

PROFILE = Path(__file__).with_name("k31-prefill.json")


def native_groups(profile, target, draft):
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
        mamba_cache_mode="align",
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
    window = SlidingWindowSpec(
        block_size=block,
        num_kv_heads=draft_cfg["num_key_value_heads"] // tp,
        head_size=draft_cfg["head_dim"],
        dtype=getattr(torch, draft["dtype"]),
        sliding_window=draft_cfg["sliding_window"],
        dcp_sharded=False,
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
    layout = SimpleNamespace(is_block_outermost=True)
    # Speculative conv storage and draft layers above affect geometry.
    # This call verifies packing only, independent of downstream draft annotations.
    config = SimpleNamespace(
        speculative_config=None,
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
    )
    groups = _get_packed_kv_cache_groups(config, layers)
    if not groups:
        raise ValueError("The native planner did not pack these cache groups")
    spans = [resolve_dcp_kv_block_size(g.kv_cache_spec, profile["dcp"]) for g in groups]
    pages = sorted({s.page_size_bytes for s in layers.values()})
    if (
        spans != profile["group_block_tokens"]
        or math.lcm(*spans) != profile["scheduler_block_tokens"]
        or pages != profile["layer_page_bytes_per_rank"]
    ):
        raise ValueError(
            f"Native plan differs from prefill registration: {spans=} {pages=}"
        )
    return groups


def connector_profile(profile, directory):
    from pegaflow.connector_v2.layout import Parallel, build_layout
    from vllm.v1.kv_cache_interface import KVCacheConfig

    groups = native_groups(
        profile,
        json.loads((directory / "config.json").read_text()),
        json.loads((directory / "dspark-config.json").read_text()),
    )
    config = KVCacheConfig(
        num_blocks=profile["gpu_blocks"],
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=profile["prefix_match_unit"],
        kv_cache_layout=profile["kv_cache_layout"],
    )
    plan = build_layout(
        config,
        Parallel(tp_size=profile["tp"], dcp_size=profile["dcp"]),
        {"model": profile["model"]},
    )
    return {
        **profile,
        "block_tokens": profile["prefix_match_unit"],
        "groups": [
            dict(
                gid=ns.gid,
                kind=ns.group.kind,
                block_tokens=ns.group.block_tokens,
                window_tokens=ns.group.window_tokens,
                hash_scale=ns.hash_scale,
                layers=ns.layers,
                page_bytes=ns.page_bytes,
                num_groups=ns.num_groups,
                roles=ns.roles,
            )
            for ns in plan.namespaces
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target_config", type=Path)
    parser.add_argument("draft_config", type=Path)
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text())
    groups = native_groups(
        profile,
        json.loads(args.target_config.read_text()),
        json.loads(args.draft_config.read_text()),
    )
    print(
        json.dumps(
            [
                dict(
                    gid=i,
                    block_tokens=profile["group_block_tokens"][i],
                    layers=dict(
                        Counter(name.split(".")[0] for name in group.layer_names)
                    ),
                    page_bytes_per_rank=group.kv_cache_spec.page_size_bytes,
                )
                for i, group in enumerate(groups)
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
