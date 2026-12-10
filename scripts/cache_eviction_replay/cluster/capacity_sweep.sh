#!/usr/bin/env bash
# Run from the deployed replay directory. Each policy gets fresh servers and ports.
set -eu
driver_dir=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$driver_dir/..${PYTHONPATH:+:$PYTHONPATH}"
root=${1:?output root}
mkdir -p "$root"
root=$(realpath "$root")
if [[ ${REPLAY_HISTORICAL_K3:-0} == 1 ]]; then
    layout=/root/kexi/evict-sim/align-2026-12-07/research/kimi-layout.json
    inputs=${K3_INPUT_DIR:?missing K3 page-key directory}
    drive=${K3_DRIVE_DIR:?missing workload clock directory}
else
    layout=${K31_PROFILE_DIR:-../research/k31-profile}/k31-prefill.json
    inputs=${K31_INPUT_DIR:?missing Pro workload directory}
    drive=$inputs
fi
python=/root/kexi/pegaflow/python/.venv/bin/python
hybrid=/root/kexi/pegaflow-hybrid-prefix-eviction
adaptive=/root/kexi/pegaflow-adaptive
export PYTHONHOME=/root/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$PYTHONHOME/lib
export PATH=/root/kexi/pegaflow/python/.venv/bin:$PATH
export TOKIO_WORKER_THREADS=4
export PEGAFLOW_REPLAY_BYTE_DIVISOR=1728
scale=0.0005787037037037037
# Single B300 TP8 replica: 96% of 275040 MiB/card minus its share of
# 1560860324864 packed weight bytes. Other runtime allocations reduce actual KV.
rank_bytes=$((275040 * 1024 * 1024 * 96 / 100 - 1560860324864 / 8))
b300_max_blocks=$((rank_bytes / (24 * 884736)))
# Use half the ceiling in policy studies to expose host and peer hits.
gpu_blocks=${REPLAY_GPU_BLOCKS:-$((b300_max_blocks / 2))}
chunk=8192
max_seqs=8
if [[ ${REPLAY_HISTORICAL_K3:-0} != 1 ]]; then
    python=${K31_PYTHON:-../policy-study/k31-pro/runtime/vllm-0.35.0/bin/python}
    [[ -x $python ]] || { echo "Set K31_PYTHON to the vLLM 0.35.0 interpreter" >&2; exit 2; }
    python=$(realpath -s "$python")
    export PATH="$(dirname "$python"):$PATH"
    profile_settings=$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["gpu_blocks"], p["max_num_batched_tokens"], p["max_num_seqs"])' "$layout")
    read -r gpu_blocks chunk max_seqs <<< "$profile_settings"
    # The replay-only server uses one physical allocator byte per 512 logical bytes.
    export PEGAFLOW_REPLAY_BYTE_DIVISOR=512
    scale=0.001953125
    export REPLAY_BIN_DIR=${REPLAY_BIN_DIR:-../policy-study/k31-pro/bin}
    export REPLAY_CONNECTOR_DIR=${REPLAY_CONNECTOR_DIR:-../policy-study/k31-pro/overlay}
    export PYTHONPATH="$(dirname "$layout")${PYTHONPATH:+:$PYTHONPATH}"
fi
[[ $gpu_blocks =~ ^[1-9][0-9]*$ ]] && (( gpu_blocks >= 2 )) || { echo "invalid GPU block budget: $gpu_blocks" >&2; exit 2; }
binaries=$(realpath "${REPLAY_BIN_DIR:-../descriptor-build}")
replicas=8
if [[ ${REPLAY_SPLIT:-0} == 1 ]]; then replicas=1; fi
common=("$inputs/work.jsonl" "$drive/drive.jsonl" --fin "$drive/fin.json"
        --layout "$layout" --p "${replicas}" --tp 8 --gpu "$gpu_blocks" --chunk "$chunk" --max-num-seqs "$max_seqs" --warm 0 --window 0.05
        --timing-profile /root/kexi/evict-sim/align-2026-12-07/research/timing-profile.json)
case ${REPLAY_GPU_PREFIX_READ:-1} in
    0) common+=(--disable-gpu-prefix-read) ;;
    1) ;;
    *) echo "expected REPLAY_GPU_PREFIX_READ=0 or 1" >&2; exit 2 ;;
esac
if [[ -n ${REPLAY_LIMIT:-} ]]; then
    [[ $REPLAY_LIMIT =~ ^[1-9][0-9]*$ ]] || { echo "invalid request limit: $REPLAY_LIMIT" >&2; exit 2; }
    common+=(--limit "$REPLAY_LIMIT")
fi
run() {
    local policy=$1 cap=$2 idx=$3 tree=$hybrid
    local d="$root/${policy}-$cap"
    local binary=$binaries/hybrid-prefix-eviction/pegaflow-server
    if [[ $policy == adaptive ]]; then tree=$adaptive; binary=$binaries/adaptive/pegaflow-server; fi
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
    PYTHONPATH="${REPLAY_CONNECTOR_DIR:-$tree/python}${PYTHONPATH:+:$PYTHONPATH}" /usr/bin/time -f '%e' -o "$d/wall-seconds" \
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
