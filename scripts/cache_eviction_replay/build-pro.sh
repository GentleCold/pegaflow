#!/usr/bin/env bash
# Build from the canonical single-pool replay source with the production batch allocation geometry.
set -euo pipefail
code=$(cd -- "$(dirname -- "$0")" && pwd)
root=$PWD
out=${1:-$root/policy-study/k31-pro}
mkdir -p "$out"
out=$(realpath "$out")
stage=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -a "$root/policy-study/gpu-reuse-ranking-v1/integration/canonical" "$stage/src"
cd "$stage/src"
patch --fuzz=0 -p1 < "$code/k31-replay-server.patch"
patch --fuzz=0 -R -p1 < "$code/object-reclaim.patch"
patch --fuzz=0 -p1 < "$code/k31-demand-members.patch"
patch --fuzz=0 -p1 < "$code/k31-shallow.patch"
if [[ ${2:-} == grid ]]; then patch --fuzz=0 -p1 < "$code/k31-recovery-grid.patch"; fi
source ~/.cargo/env
export CUDA_HOME=/usr/local/cuda-13.0 PYO3_PYTHON=/root/kexi/pegaflow/python/.venv/bin/python
export PATH="$CUDA_HOME/bin:$(dirname "$PYO3_PYTHON"):$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$root/scaled-build/target" CARGO_BUILD_JOBS=8
cargo build --locked --release --no-default-features --features cuda-13,rdma -p pegaflow-server --bin pegaflow-server
dest="$out/bin/hybrid-prefix-eviction"
mkdir -p "$dest" "$out/overlay"
cp "$CARGO_TARGET_DIR/release/pegaflow-server" "$dest/"
cp "$root/policy-study/byte-demand/verified/single/hybrid-prefix-eviction/pegaflow-metaserver" "$dest/"
protoc -I pegaflow-proto/proto --include_imports --descriptor_set_out="$dest/engine.desc" pegaflow-proto/proto/engine.proto
cp -a "$code/../../python/pegaflow" "$out/overlay/"
native=$("$PYO3_PYTHON" -c 'import pegaflow.pegaflow as m; print(m.__file__)')
install -m 755 "$native" "$stage/$(basename "$native")"
mv -f "$stage/$(basename "$native")" "$out/overlay/pegaflow/"
(cd "$dest" && sha256sum engine.desc pegaflow-server pegaflow-metaserver > verified.sha256)
