#!/usr/bin/env bash
# From the regular replay directory with the optional query-to-consumed-lease tracing enabled.
set -euo pipefail
if [[ ${1:-} == --historical-k3 ]]; then
    export REPLAY_HISTORICAL_K3=1
    shift
else
    export REPLAY_HISTORICAL_K3=0
fi
policy=${1:?base, single, split}
trace=${2:?kimi or agentx}
gb=${3:?decimal GB/P}
arm=${4:?old, bytes, demand, both}
export REPLAY_PORT_SLOT=${5:?port slot}
rep=${6:-1}
case $rep in
    1) unset REPLAY_CHECKPOINT_SEED ;;
    2) export REPLAY_CHECKPOINT_SEED=94736821 ;;
    *) echo "expected repeat 1 or 2" >&2; exit 2 ;;
esac
study=../policy-study/byte-demand
export REPLAY_TRACK_KDA=1 REPLAY_AUDIT_RECLAIM=1 REPLAY_BLOCKWISE_ALLOC=0
unset REPLAY_PRO_DEMAND REPLAY_512_CONTROL REPLAY_ALL_CHECKPOINTS REPLAY_CAUSE_ALPHA REPLAY_SPLIT_SKIP_TIP
case $arm in
    old) export REPLAY_512_CONTROL=1 REPLAY_ALL_CHECKPOINTS=1 ;;
    bytes) export REPLAY_ALL_CHECKPOINTS=1 ;;
    demand) export REPLAY_512_CONTROL=1 ;;
    both) ;;
    *) exit 2 ;;
esac
case $trace in
    kimi)
        if [[ $REPLAY_HISTORICAL_K3 == 1 ]]; then
            export REPLAY_LIMIT=10014
        else
            export K31_INPUT_DIR=${K31_INPUT_DIR:-../kimi-pro-text-inputs}
            REPLAY_LIMIT=$(python3 - "$K31_INPUT_DIR/drive.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    print(sum(json.loads(line)["t0"] < 900 for line in stream))
PY
            )
            export REPLAY_LIMIT
        fi
        ;;
    agentx)
        export REPLAY_LIMIT=3956
        if [[ $REPLAY_HISTORICAL_K3 == 1 ]]; then
            export K3_INPUT_DIR=../../agentx-k3/inputs K3_DRIVE_DIR=../../agentx-k3/inputs
        else
            export K31_INPUT_DIR=${K31_INPUT_DIR:-../../agentx-k31/inputs}
        fi
        ;;
    *) exit 2 ;;
esac
case $policy in
    base) variant=base; export REPLAY_BIN_DIR=$study/verified/single ;;
    single) variant=stride; export REPLAY_BIN_DIR=$study/verified/single ;;
    split) variant=adaptive; export REPLAY_BIN_DIR=$study/verified/split ;;
    *) exit 2 ;;
esac
if [[ $REPLAY_HISTORICAL_K3 == 1 ]]; then
    export REPLAY_GPU_BLOCKS=${REPLAY_GPU_BLOCKS:-1925}
    runs="runs-deep-gpu-$REPLAY_GPU_BLOCKS"
else
    if [[ $policy == split ]]; then
        echo "Pro supports base and single policies." >&2
        exit 2
    fi
    if [[ $arm == demand || $arm == both ]]; then export REPLAY_PRO_DEMAND=1; fi
    # Pro records tier origins on the consumed V2 lease directly.
    unset REPLAY_TRACK_KDA
    export REPLAY_BIN_DIR=${K31_BIN_DIR:-../policy-study/k31-pro/bin}
    export REPLAY_CONNECTOR_DIR=${K31_CONNECTOR_DIR:-../policy-study/k31-pro/overlay}
    runs="runs-k31-pro-shallow-batched-v0.35.0-dcp${REPLAY_DCP:-8}"
fi
export REPLAY_GPU_PREFIX_READ=${REPLAY_GPU_PREFIX_READ:-1}
case $REPLAY_GPU_PREFIX_READ in
    0|1) ;;
    *) echo "expected REPLAY_GPU_PREFIX_READ=0 or 1" >&2; exit 2 ;;
esac
runs="$runs-read-$REPLAY_GPU_PREFIX_READ"
out=$study/$runs/$trace-$policy-$arm-$rep
bash capacity_sweep.sh "$out" "$variant" "${gb}GB"
