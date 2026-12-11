# Kimi and AgentX cache replay

Use `run.sh` on the prepared 4090 host. The prepared `inputs` and `runtimes` directories next to the deployed code select the serving-rendered workloads and the paired PR binaries. Set `REPLAY_DATA` to select a different frozen data root. Reusing an output directory resumes its verified cells after checking the input fingerprints. The renderer needs Matplotlib and a Chinese font.

```bash
base=/root/kexi/evict-sim/agentx-session-v1
bash "$base/code/run.sh" --full "$base/runs/full"
# Only the Kimi 8P input changes in quick mode.
bash "$base/code/run.sh" --quick "$base/runs/quick"
python3 "$base/code/cluster/figures.py" "$base/runs/full/results/scored.json" "$base/runs/full/results"
```

## Frozen workloads

| View | Source selection | Sessions or streams | Requests | Input tokens |
| --- | --- | ---: | ---: | ---: |
| `kimi/full` | Entire annotated capture | 7,228 | 84,938 | 6,798,619,531 |
| `kimi/quick900` | Beijing time 14:00–14:15 on September 5 | 1,267 | 10,006 | 785,543,387 |
| `agentx/full` | All 393 original Weka agent trees | 9,843 | 98,827 | 21,635,381,376 |
| `kimi/hour` | 126 selected sessions, all their arrivals within 14:40–15:40 | 126 | 1,508 | 125,219,325 |

Kimi groups by the archived `session_gen_id`. Each turn carries its full recorded history, tools and template options. Every recorded image position contains the same fixed 128×128 PNG used by llm-deploy-ops. One tokenization produces the prompt length and the 1,408-token Pro and 768-token K3 page chains. The hour request IDs and their order are pinned by SHA-256 in `mixed_views.py`.

AgentX uses the original hash IDs in their per-tree namespaces. The official Weka loader defines the streams, continuations, spawn, join and cross-stream predecessors. Each tree runs once. To compare cache policies, the simulator assigns trees to 64 fixed lanes using recorded durations. A lane starts its next tree after the previous tree's streams complete. The upstream leaderboard uses its own sampling and concurrency rules.

## Session timing and variants

Kimi and AgentX use the fixed-schedule strategy from `agentx-harness==1.0.14`. A Kimi turn waits for its recorded arrival and the preceding response. AgentX also observes its continuation delays and cross-stream dependencies. The generated `turn-plan.json` is bound to the ordered drive by SHA-256.

Every replica runs the same vLLM 0.35.0 `AsyncScheduler` and timing-only executor in `cluster/native_engine.py`. A shared event clock orders arrivals, forward completions and responses across replicas. The engine feeds each forward completion back to vLLM and releases that batch’s per-rank V2 saves. Full and quick workloads add the archived decode tail to the modeled prefill completion. The HTTP comparison requests one output token and uses the modeled single-token completion directly.

Deployment sets the replica count, cache endpoints per replica, GPU prefix reads and NUMA placement. The 8P cells freeze 3P1D router decisions across policies, run one cache server per replica and connect peers over RDMA. The hour cells connect one scheduler directly to both TP shards. For each arm, both deployments load its PR server and Python connector from the same runtime directory. The published model context is 1,048,576 tokens for the full and quick views. The hour comparison uses the serving limit of 278,528 tokens. Use a fresh output directory for the unified scheduler. The plan and scorer identify its results separately from older simulations.

The 8P matrix compares PR #480 (A), byte-bounded reclamation and selective checkpoint fetch (B), and the additional single-pool eviction strategy (C). Each P uses TP8/DCP1 and GPU prefix reads. Both layouts use vLLM 0.35.0, 16,384 batched tokens, 32 sequences and a GPU budget of 26,789,081,088 bytes per rank. The native layout fits 1,231 Pro or 1,261 K3 blocks. Capacities are 62.5, 125, 250, 500, 1,000 and 2,000 decimal GB per P. The 72 cells use actual cache servers, connector operations and RDMA with modelled compute. Both layouts use one replay byte per 512 production bytes for the pool, object slots, RDMA thresholds and reclaim budget. This preserves the production offset allocator’s size classes for contiguous multi-page saves.

With that GPU budget, the K3 admission check accepts 98,727 AgentX requests. With room for the peak KDA state allocation, its 100 over-limit requests contain 97,508,992 tokens. They are dispatched, recorded as GPU-capacity rejections and release dependent turns immediately. Hit percentages include all input tokens. The chart reports unserved tokens separately from cache misses. All other model/workload combinations fit this single-request check.

The remaining 45 cells replay the hour view at **48, 96 and 192 decimal GB per Pod**, five cold runs per arm. Each run uses two four-rank cache servers for one TP8/DCP1 replica, disables GPU prefix reads and generates one output token. All 1,508 requests enter the denominator. The serial content ceiling is 92.06134%, using 115,278,592 tokens from previously seen complete Pro pages. The figure renderer uses `results/scored.json` and its sibling `hour.json`.

Use `run.sh --full OUTPUT --deployment hour` to run and score the 45 deployment-matched simulations first. Continue in the same directory with `--deployment 8p` to run the 72 capacity cells. Both commands use the same plan and replay engine. The default runs and scores both deployments. Within a run, identical inputs share a read-only index of page IDs and the eight-replica routing decisions.

## Prepare inputs

The archive host reads Kimi source shards from `/data/replay/kimik3h_3hour/session` and stores the normalized bodies under `/data/k3/agentx-session-v1/kimi`. Each view points into shared gzip packs using a per-request offset and payload hash. The simulator needs only page keys, clocks, profiles and turn plans. To rebuild into a **new** data directory, run the preparation scripts from this directory. The Kimi encoder uses the vLLM 0.35.0 chat message postprocessor, the tokenizer and image processor from the pinned model checkpoint and the llm-deploy-ops checkout on its Python path. Use the upstream Weka environment for the AgentX loader and all plan builds. On the prepared 4090 host, `HARNESS_PY=/root/kexi/evict-sim/agentx-session-v1/harness/bin/python`.

```bash
mkdir -p "$OUT"
PYTHONPATH="$OPS_CHECKOUT/scripts" python mixed_payload.py "$RAW_SESSION_DIR" "$OUT/kimi" \
    --checkpoint "$MODEL_DIR" --b64-image "$OPS_CHECKOUT/dataset/img-base64/fmt_png_128x128.b64.txt"
"$HARNESS_PY" agentx_inputs.py "$WEKA_TRACES" "$OUT/agentx" --tokenizer "$WEKA_TOKENIZER"
"$HARNESS_PY" harness_schedule.py "$OUT/kimi/full" "$OUT/kimi/quick900" "$OUT/kimi/hour" "$OUT/agentx/full"
```

## Run one real TP8 hour

Use the PR1 two-node serving launcher with `K31_MIXED_PROFILE` pointing to `kimi/hour/input-profile.json` on both nodes. This view needs up to 67 images per prompt. On the API head use `--middleware hour_prefill.CapturePrefill` with this directory on `PYTHONPATH` and set `K31_COUNTERS` to a writable JSONL path. Keep the PR1 external-read connector, TP8/DCP1 and the same pool capacity on each Pod. Start each capacity with cold cache.

Run the HTTP client where the view and its shared packs are accessible. It calls the AgentX wheel's `aiperf profile` on the verbatim Mooncake payloads and verifies every response against the frozen prompt length, one output token and same-session completion order. `REPLAY_API_KEY` supplies optional bearer authentication. The output directory must be new. To score a completed run, make the head's counter file available to the scorer.

```bash
"$HARNESS_PY" mixed_chat.py "$OUT/kimi/hour" "$ARTIFACTS" \
    --base-url "$TEST_BASE_URL" --model kimi-k31-pro --tokenizer "$KIMI_TOKENIZER_DIR"
python3 hour_prefill.py "$ARTIFACTS" "$PREFILL_LOG"
```

The verified `requests.jsonl` maps each frozen request to its HTTP request ID. vLLM 0.35.0 uses the latter for its per-request prefill counters. The scorer requires exactly one counter per completed request and zero GPU-local hit tokens. Harness artifacts contain timing and throughput data.

## Independent object reclamation experiment

`object-reclaim.patch` applies to a fresh single-pool replay source after `checkpoint-query.patch` and `single-reclaim.patch`. Build this source into a separate binary directory and use the same capacity sweep, `stride` policy, 1,925 GPU blocks and GPU prefix reads as the existing single-pool control. The build in `policy-study/gpu-reuse-ranking-v1/integration/canonical` follows this sequence.

The patch uses `allocate_many` for RPC V2 saves. Each saving rank puts all layers of one object in an independently releasable pinned allocation. During byte-bounded pressure eviction the next batch is capped by the current contiguous allocation deficit and the existing 4 GiB logical maximum. The allocator checks its largest available span after each batch. The study compares ordinary batched GPU transfers and preserves per-object RDMA source demotion. It measures actual restored tokens independently of physical copy latency.

## Branch suffix retention experiment

Apply `branch-priority.patch` after `object-reclaim.patch` in a separate copy of the canonical single-pool replay source. Both sides of this experiment use independent object allocation and deficit-bounded reclamation. Use the same GPU-enabled `stride` workload, process count, routing and byte budgets. The patch needs no runtime policy flag.

At completion, use the existing per-P path history. If the deepest previously seen page already had a child and this path continues into an unseen suffix, give its MLA pages and selected complete checkpoint positions lower retention priority. Seeing the path again promotes eligible entries. Source copies demoted by transfer or peer hints remain reclaimable. Extending a previously childless tip uses ordinary retention. The regression test exercises extension, first divergence, repeat and source demotion across MLA and three checkpoint namespaces.

## Repeated fan-out experiment

Apply `fork-return.patch` to the canonical single-pool source after `object-reclaim.patch`. It is a standalone alternative to `branch-priority.patch`. The normal entry point and GPU-enabled replay settings are the same.

One boolean per entry in the existing local path history records whether its previous departure discovered a new child. At an already observed fork, two consecutive departures into new children lower retention priority for the latter suffix's MLA and selected checkpoint objects. Reuse can promote objects marked for this reason. The normal reverse-order refresh still touches an RDMA-demoted object that already belongs to the low-priority queue. The focused core test checks its queue position relative to another demoted object.

Resident-byte charts count an MLA page as supporting recovery if it belongs to a gap-free external path from the root to a complete checkpoint. Actual external demand for that page can be measured separately from the slice `path[lb:rb]` in later completed lookups. The checkpoint used by such a lookup is at `path[rb-1]` when `rb > lb`. A logical key can match again after migration or reinsertion.

For reclaim experiments, `allocate_many(size, count, node)` first allocates available independent regions. A single-region deficit is `size - largest_free` when positive. A batch may still need `(count - allocated) * size` bytes. Check the fit of one contiguous region on the target node, retry allocation after reclaim, and count both pressure passes and evicted bytes. The first indivisible victim can exceed a pass budget.

To time grouped saves under allocator pressure, run `bash /path/to/scripts/cache_eviction_replay/bench-reclaim.sh OUTPUT` from the prepared replay root. Use a fresh output directory. The default uses an 8 GiB pinned pool. Set `RECLAIM_BENCH_POOL_BYTES=62500000000` for the 62.5 GB pool. The release harness times individual contiguous allocations with four layers sharing their layer allocations across the pages in each save. It compares a 4 GiB per-pass cap and a budget capped by the current contiguous deficit. The same seeded inputs run in alternating policy order with and without LRU touches. `samples/` contains every measured allocation, and `summary.json` reports both pressure-conditional and unconditional timings. The four-layer save metric sums only the allocation calls. Payload copies, remote communication and model inference are outside this microbenchmark.

Run `python3 resident_future_use.py /path/to/align-2026-12-07` against the archived GPU-on full traces and their snapshot readers. At each barrier, partition each resident logical object by current external recoverability and by subsequent use through trace end. Future eligible prompt pages are `path[:(prompt - 1) // page_tokens]`. Within that set, actual external restores use the MLA span and checkpoint endpoint above. The three disjoint outcomes are absent from eligible paths, present without an actual external restore, and restored. Count additional copies on other P nodes separately. The six intersections plus those copies must sum to the physical snapshot's logical TP8 bytes.

The event clock advances to the next arrival, forward completion or response. Loading starts at the modeled post-forward event. A rank save has its own copy-completion event. The critical rank’s logical bytes set its duration. The connector receives the watermark only after all corresponding worker RPCs finish. On an idle jump the driver drains new native cache work once and advances the one-minute garbage collector against the same virtual clock. Completed prefetch records keep their normal poll and expiry behavior. The cell reports wall time in `replay_seconds` and skipped idle time in `skipped_idle_seconds`.

The runtime root defaults to `/root/kexi/evict-sim/agentx-session-v1/runtimes` and can be set with `REPLAY_RUNTIME`. Each of `A`, `B` and `C` contains its product `revision`, `python/pegaflow` connector and `bin/hybrid-prefix-eviction` holding the server, MetaServer and matching `engine.desc`. For #480, #481 and #482, apply `cluster/runtime.patch` once to each clean product checkout. It includes the no-copy cache runtime, trace clock, owner index and local runner protocol. Compile each checkout in a separate Cargo target directory and generate its descriptor from the patched proto. The matrix stores the three product revisions in its plan. The V2 connector for each PR performs its own queries and applies its own eviction policy.
