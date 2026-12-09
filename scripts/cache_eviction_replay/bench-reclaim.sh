#!/usr/bin/env bash
# Run from the 8P replay root with a fresh output directory.
set -euo pipefail
root=$PWD
code=$(cd -- "$(dirname -- "$0")" && pwd)
out=$(realpath -m "${1:?output directory}")
mkdir -p "$out"
mkdir "$out/samples" "$out/source"
cp -a "$root/policy-study/gpu-reuse-ranking-v1/integration/canonical/." "$out/source/"
cd "$out/source"
patch --fuzz=0 -p1 < "$code/k31-replay-server.patch"
patch --fuzz=0 -R -p1 < "$code/object-reclaim.patch"
patch --fuzz=0 -p1 < "$code/k31-demand-members.patch"
patch --fuzz=0 -p1 < "$code/k31-shallow.patch"
# This benchmark uses physical bytes; retain the ordinary allocator alignment.
cp "$root/policy-study/gpu-reuse-ranking-v1/integration/canonical/pegaflow-core/src/pinned_pool.rs" pegaflow-core/src/pinned_pool.rs
grep -q 'const UNIT_ALIGNMENT: u64 = 512;' pegaflow-core/src/pinned_pool.rs
cp "$code/reclaim_microbench.rs" pegaflow-core/src/storage/reclaim_microbench.rs
python3 - <<'PY'
from pathlib import Path

p = Path("pegaflow-core/src/storage/mod.rs")
src = p.read_text()
start = src.index('            let evicted = if std::env::var_os("REPLAY_512_CONTROL")')
end = src.index("            if evicted.is_empty()", start)
assert "remove_lru_batch_bounded(RECLAIM_BATCH_SIZE, (4_u64 << 30) / divisor)" in src[start:end]
src = src[:start] + '''            let cap = 4_u64 << 30;
            let budget = if reclaim_microbench::DEFICIT.get() {
                cap.min(required_bytes - largest_free)
            } else {
                cap
            };
            let evicted = self.read_cache.remove_lru_batch_bounded(RECLAIM_BATCH_SIZE, budget);
            reclaim_microbench::PASSES.set(reclaim_microbench::PASSES.get() + 1);
            reclaim_microbench::VICTIMS.set(reclaim_microbench::VICTIMS.get() + evicted.len());

''' + src[end:]
p.write_text(src + "\nmod reclaim_microbench;\n")
PY
source "$HOME/.cargo/env"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$root/scaled-build/target" CARGO_BUILD_JOBS=8
export RECLAIM_BENCH_OUT="$out/samples"
sha256sum pegaflow-core/src/pinned_pool.rs pegaflow-core/src/storage/{mod.rs,read_cache.rs,reclaim_microbench.rs} > "$out/source.sha256"
cargo test --locked --release --lib --no-default-features --features cuda-13,rdma \
    -p pegaflow-core --no-run --message-format=json > "$out/build.jsonl"
binary=$(python3 - "$out/build.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1]) as records:
    binaries = [r["executable"] for line in records if (r := json.loads(line)).get("executable")
                and r["target"]["name"] == "pegaflow_core" and r["profile"]["test"]]
assert len(binaries) == 1, binaries
print(binaries[0])
PY
)
sha256sum "$binary" > "$out/binary.sha256"
taskset -c "${RECLAIM_BENCH_CPU:-6}" "$binary" --exact \
    storage::reclaim_microbench::grouped_save_reclaim_microbench --nocapture
test "$(find "$out/samples" -type f -name '*.csv' | wc -l)" -eq 16
python3 "$code/summarize_reclaim_microbench.py" "$out/samples" > "$out/summary.json"
