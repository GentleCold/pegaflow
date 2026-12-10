#!/usr/bin/env bash
# Run from the deployed replay directory. Each policy gets fresh servers and ports.
set -eu
driver_dir=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver_dir:$driver_dir/..${PYTHONPATH:+:$PYTHONPATH}"
root=${1:?output root}
mkdir -p "$root"
root=$(realpath "$root")
pro_layout=${K31_PROFILE_DIR:-/root/kexi/evict-sim/align-2026-12-07/research/k31-profile}/k31-prefill.json
if [[ ${REPLAY_HISTORICAL_K3:-0} == 1 ]]; then
    layout=/root/kexi/evict-sim/align-2026-12-07/research/kimi-layout.json
    inputs=${K3_INPUT_DIR:?missing K3 page-key directory}
    drive=${K3_DRIVE_DIR:?missing workload clock directory}
else
    layout=$pro_layout
    inputs=${K31_INPUT_DIR:?missing Pro workload directory}
    drive=$inputs
fi
python=${K31_PYTHON:-/root/kexi/evict-sim/align-2026-12-07/policy-study/k31-pro/runtime/vllm-0.35.0/bin/python}
[[ -x $python ]] || { echo "Missing vLLM 0.35.0 interpreter: $python" >&2; exit 2; }
python=$(realpath -s "$python")
runtime=/root/kexi/evict-sim/pr480-tp8-numa-recheck
adaptive=/root/kexi/pegaflow-adaptive
export PYTHONHOME=/root/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$PYTHONHOME/lib
export PATH="$(dirname "$python"):$PATH"
export TOKIO_WORKER_THREADS=4
export PEGAFLOW_REPLAY_BYTE_DIVISOR=1728
scale=0.0005787037037037037
# Both layouts use the Pro prefill limits and the same per-rank byte ceiling.
settings=$(python3 - "$pro_layout" "$layout" <<'PYCFG'
import json
import sys
from pathlib import Path
from matrix import GPU_KV_BYTES_PER_RANK

pro, layout = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
blocks = pro["gpu_blocks"]
if "kda_state_bytes" in layout:
    block_bytes = max(len(g["layers"]) * g["page_bytes"] for g in layout["groups"])
    blocks = GPU_KV_BYTES_PER_RANK // block_bytes
print(blocks, pro["max_num_batched_tokens"], pro["max_num_seqs"])
PYCFG
)
read -r gpu_blocks chunk max_seqs <<< "$settings"
if [[ ${REPLAY_HISTORICAL_K3:-0} != 1 ]]; then
    # The replay-only server uses one physical allocator byte per 512 logical bytes.
    export PEGAFLOW_REPLAY_BYTE_DIVISOR=512
    scale=0.001953125
fi
[[ $gpu_blocks =~ ^[1-9][0-9]*$ ]] && (( gpu_blocks >= 2 )) || { echo "invalid GPU block budget: $gpu_blocks" >&2; exit 2; }
binaries=$(realpath "${REPLAY_BIN_DIR:-$runtime/copy-phase/bin}")
common=("$inputs/work.jsonl" "$drive/drive.jsonl"
        --layout "$layout" --p "${REPLAY_REPLICAS:-8}" --servers-per-replica "${REPLAY_SERVERS_PER_REPLICA:-1}"
        --tp 8 --gpu "$gpu_blocks" --chunk "$chunk" --max-num-seqs "$max_seqs" --warm 0
        --max-model-len "${REPLAY_MAX_MODEL_LEN:-1048576}")
if [[ ${REPLAY_RECORDED_TAIL:-1} == 1 ]]; then common+=(--fin "$drive/fin.json"); fi
case ${REPLAY_GPU_PREFIX_READ:-1} in
    0) common+=(--disable-gpu-prefix-read) ;;
    1) ;;
    *) echo "expected REPLAY_GPU_PREFIX_READ=0 or 1" >&2; exit 2 ;;
esac
run() {
    local policy=$1 cap=$2 idx=$3 overlay=$runtime/overlay
    local d="$root/${policy}-$cap"
    local binary=$binaries/hybrid-prefix-eviction/pegaflow-server
    if [[ $policy == adaptive ]]; then overlay=$adaptive/python; binary=$binaries/adaptive/pegaflow-server; fi
    local flags=()
    local logical_bytes pool_gib
    if [[ $cap == *GB ]]; then
        logical_bytes=$(python3 -c 'from decimal import Decimal; import sys; print(int(Decimal(sys.argv[1]) * 10**9))' "${cap%GB}")
        (( logical_bytes > 0 )) || { echo "pool capacity must be positive" >&2; return 2; }
        pool_gib=$(python3 -c 'import sys; print(int(sys.argv[1]) / 2**30)' "$logical_bytes")
    else
        logical_bytes=$((cap * 1073741824))
        pool_gib=$cap
    fi
    case "$policy" in
        stride|adaptive) flags=(--policy stride) ;;
        no-pressure) d="$root/no-pressure" ;;
    esac
    if [[ $policy == base && $cap == 250 ]]; then
        flags+=(--write-reference "$d/reference.json")
    fi
    # At the fixed 1/1728 scale, each 4096 GiB logical shard maps at most
    # 2.38 GiB of contiguous RDMA-registered host memory.
    flags+=(--pool-shards "$(((logical_bytes + (4096 << 30) - 1) / (4096 << 30)))" --pool-devices 0 1 2 3 4 5 6 7)
    if [[ ${REPLAY_BLOCKWISE_ALLOC:-0} == 1 ]]; then flags+=(--blockwise-alloc); fi
    if [[ ! -r ${binary%/*}/engine.desc || ! -x $binary || ! -x ${binary%/*}/pegaflow-metaserver ]]; then
        echo "incomplete replay build: ${binary%/*}" >&2
        return 2
    fi
    mkdir "$d" || return 1
    local rc=0
    PYTHONPATH="${REPLAY_CONNECTOR_DIR:-$overlay}${PYTHONPATH:+:$PYTHONPATH}" /usr/bin/time -f '%e' -o "$d/wall-seconds" \
        "$python" "$driver_dir/sim_conn.py" "${common[@]}" "${flags[@]}" \
        --exe "$binary" --server-logs "$d" \
        --base-port "$((24000+idx*20))" --meta-port "$((19000+idx*20))" \
        --pool-gib "$pool_gib" --scale "$scale" --dump "$d/requests.jsonl" > "$d/result.json" 2>"$d/driver.log" || rc=$?
    if [[ $rc == 0 && $policy == base && $cap == 250 ]]; then
        cp "$d/reference.json" "$root/reference.tmp" && mv "$root/reference.tmp" "$root/reference.json" || rc=$?
    fi
    echo "$rc" > "$d/exit"
    return "$rc"
}
if [[ $# != 3 ]]; then
    echo "usage: capacity_sweep.sh OUTPUT POLICY CAPACITY" >&2
    exit 2
fi
run "$2" "$3" "${REPLAY_PORT_SLOT:-0}"
