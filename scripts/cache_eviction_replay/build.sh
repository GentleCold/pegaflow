#!/usr/bin/env bash
# Run at the canonical Kimi-K3 replay root on the RDMA host.
set -euo pipefail
root=$PWD
code=$(cd -- "$(dirname -- "$0")" && pwd)
mode=${1:?single or split}
case "$mode" in
    single) base=build-fork-only; family=hybrid-prefix-eviction; target=target ;;
    split) base=fork-split-review/build-split; family=adaptive; target=target-adaptive ;;
    *) exit 2 ;;
esac
out=$root/policy-study/byte-demand
mkdir -p "$out"
stage=$(mktemp -d "$out/build-$mode.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -a "$root/policy-study/$base/src" "$stage/src"
cd "$stage/src"
patch --fuzz=0 -p1 < "$code/checkpoint-query.patch"
patch --fuzz=0 -p1 < "$code/$mode-reclaim.patch"
source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0 PYO3_PYTHON=/root/kexi/pegaflow/python/.venv/bin/python
export PATH="$CUDA_HOME/bin:/root/kexi/pegaflow/python/.venv/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$root/scaled-build/$target" CARGO_BUILD_JOBS=8
flags=(--locked --release --no-default-features --features cuda-13,rdma)
cargo test "${flags[@]}" -p pegaflow-core --lib
cargo build "${flags[@]}" -p pegaflow-server --bin pegaflow-server
artifacts="$out/verified/$mode/$family"
mkdir -p "$artifacts"
cp "$CARGO_TARGET_DIR/release/pegaflow-server" "$stage/pegaflow-server"
cp "$root/policy-study/$base/$family/pegaflow-metaserver" "$stage/pegaflow-metaserver"
protoc -I pegaflow-proto/proto --include_imports --descriptor_set_out="$stage/engine.desc" pegaflow-proto/proto/engine.proto
(cd "$stage" && sha256sum pegaflow-server pegaflow-metaserver engine.desc > build.sha256)
mv "$stage"/{pegaflow-server,pegaflow-metaserver,engine.desc,build.sha256} "$artifacts/"
