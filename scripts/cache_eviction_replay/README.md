# Kimi hybrid-cache capacity replay

The four-figure comparison uses a single driver in `cluster/`, the corrected Kimi image-inclusive inputs and the ordered AgentX hash trace. The two 8P layouts use TP8/DCP1 and vLLM 0.35.0 with up to 16,384 batched tokens and 32 sequences. Both use the Pro GPU KV budget of 26,789,081,088 bytes per rank. The native planner fits 1,231 Pro blocks or 1,261 K3 blocks (26,775,650,304 bytes) in this budget. A reproduces PR #480, B adds the public reclamation and demand-loading changes, and C adds single-pool eviction. Each split-TP8 cell uses the released AsyncScheduler, two four-rank servers, per-rank writes and the source arrival clock. All capacities share one 300-request manifest. The output includes all five cold repetitions and the three 8P resident snapshots.

On the prepared 4090 host, choose an output directory per window. Running the same command again skips verified completed processes and continues unfinished cells. The four-figure renderer runs on a machine with Matplotlib and a Chinese font.

```bash
code=/root/kexi/evict-sim/k31-fixed-png-128/code
bash "$code/run.sh" --full /root/kexi/evict-sim/k31-fixed-png-128/runs/full-k3-035
# Use --quick and another output directory for the source-clock 900-second view.
python3 "$code/cluster/figures.py" /path/to/results/scored.json /path/to/figures
```

The archive host stores normalized chat bodies. The simulator stores page hashes and timing views. Each layout reads the same Kimi token sequences with its native page size. The transfer manifest is `simulation.sha256`. The deployed server builds, connector overlay, native vLLM interpreters and model profiles are resolved by `cluster/matrix.py`. For a fresh input export on the archive host use the following commands.

```bash
export PYTHONPATH="$OPS_CHECKOUT/scripts${PYTHONPATH:+:$PYTHONPATH}"
python mixed_payload.py RAW_SHARD_DIR OLD_EXPORT_JSONL DRIVE_DIR full --checkpoint "$MODEL_DIR" --b64-image "$OPS_CHECKOUT/dataset/img-base64/fmt_png_128x128.b64.txt" --workers 40
python mixed_views.py full views
python mixed_layout.py full k3-layout --checkpoint "$MODEL_DIR" --workers 40
```

All three Pro arms use the PR1 joint-boundary save fix, grouped allocations per namespace and layer, and the usual source demotion on RDMA reads. The baseline uses 512-object LRU and queries all candidate checkpoints. The common arm caps each reclaim pass at 4 GiB of logical resident bytes (up to 512 objects) and reads backing membership for the KDA and sliding-window keys before fetching the deepest supported endpoint. A disappeared member causes a retry at a lower endpoint. The single arm keeps the shallowest complete intermediate checkpoint in each non-empty interval plus the deepest resident checkpoint on the path. It refreshes the sliding-window pages at those anchors and preserves source demotion after RDMA. This matrix excludes per-object allocation and per-allocation deficit sizing. The optional grid experiment uses a separate build.

Place `k31-prefill.json` beside both Python tools. The earlier text-only run used `k31_inputs.py --text-only`. A request is eligible when its entire supplied message history contains only text. The exporter preserves its original session and turn IDs, arrival time and completion time. The short run selects arrivals before second 900 of the original capture. Score arrivals from second 180. Both warm-up and scoring use only the selected requests.

For a mixed-input experiment, omit `--text-only`, export to a separate directory and set `K31_INPUT_DIR` to that directory in the replay. The optional image manifest maps the SHA-256 of each exact URL string to its original width, height and stable media_id. Supply the same ID for verified aliases. For inline images the default ID is the SHA-256 of the upload bytes. The exporter joins by original request ID, writes both prompt lengths and page keys from the same tokens, and preserves the completion schedule.

For an archive with expired image URLs, add `--simulate-missing-images 840 588 --workers 32` to the export command. The Pro processor gives this assumed resolution 630 visual tokens per unresolved image. These deterministic tokens occupy the image's original place in the prompt. Tool images share an identity across turns when their session, tool call ID and image ordinal match. Other unresolved images use the exact reference. Verified image records take precedence. The output `input-profile.json` records the assumed dimensions, simulated reference count and token totals. Omitting the simulation flag requires all image references to resolve.

## Frozen multimodal inputs

The current capture lives under `/data/k3/k31-fixed-png-128` on the archive host. The 4090 simulator has the corresponding hashes and clocks under `/root/kexi/evict-sim/k31-fixed-png-128`. The full trace and the first 900 seconds use the original arrivals. The portable `views/fork300` directory contains chat bodies for 300 requests, their original relative arrivals and a manifest. Requests share a fixed 128×128 PNG at each recorded image position. K3.1 Pro consumes 25 visual tokens per occurrence. The tokenizer, tools, cache salt and multimodal spans determine the page keys. AgentX uses its existing ordered hash trace.

For Pro layouts, set `K31_INPUT_DIR` to `full` or `views/quick900`. For K3 set `K3_INPUT_DIR` to `k3-layout` or `k3-layout/quick900` and `K3_DRIVE_DIR` to the matching Pro clock. These layouts consume the same normalized Pro token sequences with 1,408- and 768-token pages respectively. The historical character-estimated figures have a different denominator.

For a live TP8/DCP1 fork300 run, transfer the portable directory inside the test environment. Set `K31_MIXED_PROFILE` to its `input-profile.json` on both nodes of the existing PR1 serving launcher. That mode loads the vision encoder, permits 12 images per prompt and selects the replay connector with local prefix reads disabled. The archived PR1 hardware `serve.sh` and `score.py` are under `.trellis/tasks/archive/2026-12/12-09-kimi-k31-pro-cross-node-tp8-baseline/replay` in the main workspace. The capture host also has the multimodal runner and launcher under `src/` beside the inputs. Mount the prior PegaFlow connector and metrics middleware as for the TP8 baseline.

```bash
python mixed_chat.py views/fork300 requests.jsonl --base-url "$TEST_BASE_URL" --model kimi-k31-pro --tag "$RUN_TAG"
python score.py "$RUN_TAG" requests.jsonl "$PREFILL_LOG" --mixed-inputs views/fork300
```

The runner waits for the preceding turn to finish within each session and cancels outstanding work at 900 seconds on the quick and fork300 views. Fork300 uses one generated token and checks the returned prompt length. The scorer joins the server prefill counters with the captured before/after Prometheus snapshots. For full replay, allow the largest captured context and image count. The full prompt maximum is 287,302 tokens before generation, with up to 169 images in a single request.

## Hit-rate figures

Use one workload per row and one decimal GB/P capacity per column, with the same 0–100% scale. Stack GPU (dark blue), local RAM (teal), peer RDMA (light teal), and misses (light gray). Label the GPU segment, put the total hit rate in bold at the hit/miss boundary, and list RAM and RDMA under each bar. Label the release, parallelism, GPU budget, scoring window, and token denominator. Use a dashed brown line for a measured serial content ceiling and a solid brown line for a computed feasible witness. The figure in the task's `results/dcp-035-kimi.png` is the reference for subsequent 8P runs.

## Archived Kimi-K3 tight-pool experiments

Run from the existing server-in-the-loop replay root on the RTX 4090 host. The single server source is the fixed-grid plus observed-fork build in `policy-study/build-fork-only/src`. The split source is the fixed-batch attribution build in `policy-study/fork-split-review/build-split/src`. Each uses its original TP8 connector and registration. The patches here operate on those replay builds.

The B300 ceiling is 3,850 shared blocks per TP8 prefill replica. The archived vLLM 0.32 experiments used half that budget, 1,925 blocks. Current runs use the common byte budget above. One eight-card B300 node has 2,307.20 GB of HBM. The official Kimi-K3 weight index contains 1,560.86 GB. Using the observed B300 service memory fraction of 0.96 leaves 654.05 GB per node before temporary tensors, communication, graph memory and any replicated weights. Dividing the per-card estimate by the largest cache group (24 layers × 884,736 bytes) yields the replay ceiling. The service observed on that node runs Kimi-K3.1-Pro with FP8 KV. The replay uses the Kimi-K3 BF16 MLA layout.

Apply `b300-budget.patch` once with `patch -p1` from the root containing `replay/` and `research/` when upgrading an older harness. The canonical driver uses the 3P1D prefix-aware rule over 768-token page keys for unrecorded requests. Recorded-route calibration still uses its recorded endpoints. The archived sweep compared this ceiling with smaller budgets. The historical K3 single-pool candidate keeps the deepest resident joint checkpoint in each non-tip grid interval, as well as observed forks and the path tip. Both lists are processed in their original refresh order. The Pro replay uses the shallow intermediate anchor described above. New run directories identify the deep-anchor study, GPU budget and prefix-read mode. Read the original 4,429-block EPP measurements with `byte_demand.py ROOT --historical`.

Apply `save-rejection.patch` from the same root after the budget patch. At very tight capacity, a server may reject a rank save because its pinned pool is exhausted. The replay waits for each rank reply, counts these rejections per server and continues to query actual residency. The auditor checks each count against that server’s log.

The historical split candidate uses adaptive MLA/checkpoint byte quotas, full-page LRU and uniform random eviction of checkpoint positions. The random draw considers the resident members of that position together. Reclaimable source copies still drain first. The single candidate uses the 15% grid and protects observed forks. The shared byte limit is 4 GiB of resident object footprint, scaled along with the pool. The batch checks the limit before removing the next object or position and yields to the allocator for a contiguous-space recheck. A single indivisible oversized object can still make progress. The existing 512-object guard applies as well.

The serving P uses local membership, SSD membership when configured, and real MetaServer peer membership to find the deepest joint checkpoint within the leased MLA prefix. Discovery does not refresh LRU, submit RDMA, or create a data lease. Only that position goes through the existing per-namespace fetch and lease path. If ownership changes and the fetch cannot complete, it releases partial leases and tries the next lower joint candidate. Lease rechecks during admission can supersede a fetch. The replay retains both physical member-byte counters and the IDs of leases actually consumed.

Set `code` to the absolute directory holding these scripts and patches on the host. The standard comparison uses the original LRU, the same LRU with the common changes, and the single-pool candidate with the common changes. All three use the single-family build. A preexisting replay without consumed-lease tracing needs `driver.patch` applied once in its replay directory. The local task copy of the canonical driver already includes it.

```bash
bash "$code/build.sh" single
cd replay
bash "$code/run.sh" --historical-k3 base kimi 125 old 130
bash "$code/run.sh" --historical-k3 base kimi 125 both 131
bash "$code/run.sh" --historical-k3 single kimi 125 both 132
```

Arguments are policy (`base`, `single`, `split`), trace, decimal GB/P, treatment, free port slot and optional repeat. `old` uses the 512-object batch and full-candidate membership fetch. `bytes` changes reclaim only. `demand` changes checkpoint fetch only. `both` is the current candidate. Repeat 2 uses another random seed for the split candidate. Each configuration starts eight fresh processes and scores the final 12 minutes of a 15-minute trace. Use distinct port slots with free service, MetaServer and metrics ports.

`byte_demand.py ROOT` audits the three standard bars at 62.5, 125 and 250 GB/P on both traces. To reproduce the previous split-policy comparison, build the split family explicitly. `byte_demand.py ROOT --historical --factorial` checks the 48-cell factorial matrix (both traces, 125/250 GB, three policies, four treatments). `--historical --factorial --repeat 2` checks the 24 repeated old/both controls. It validates the workload, ranks, transport, scored restores, victim counts and byte cap, then compares returned KDA positions and the wire byte count with the consumed leases. `check_demand_checkpoint.py` also checks two actual TP8 peers with intentionally incomplete and disjoint state sets. It imports the existing replay and its wait-for-registration fixture from the task's experiment code.

## External-only measurements

Current policy comparisons enable GPU prefix reads (`REPLAY_GPU_PREFIX_READ=1`, the default) in both the replay and the audit. Set `REPLAY_GPU_PREFIX_READ=0` for both commands only to reproduce the historical external-only attribution. The driver maps zero to `--disable-gpu-prefix-read` and sets the native request's `skip_reading_prefix_cache` before its first lookup. Each active request still has the same GPU block budget, external connector keys, checkpoint offers and lease-based loads. A missed external prefix is recomputed. The server and router continue to process the original page keys.

The driver records `gpu_prefix_read` in the result. For an external-only run the audit requires zero local tokens both per request and in the final counters and verifies transport and tier attribution. Historical results before the flag existed used GPU prefix reads. Match the per-trace route digest, warm-up boundary and scored token denominator when comparing the switch. The finite-capacity serial reference for this condition keeps cross-request state in host pools only.

## Historical tight-pool measurements

The table uses the historical 4,429-block GPU budget. Percentages are scored prompt-token hits for the continuous short windows above. The LRU control uses the baseline connector. The two optimized columns both enable byte-bounded reclamation and selective checkpoint fetch.

| Trace | GB/P | Original LRU | LRU with both | Single with both | Single minus matched LRU (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi | 125 | 50.50% | 55.55% | 56.48% | +0.93 |
| Kimi | 250 | 62.31% | 66.32% | 65.44% | −0.88 |
| AgentX | 125 | 63.05% | 69.46% | 71.03% | +1.57 |
| AgentX | 250 | 81.51% | 87.24% | 88.05% | +0.80 |

Across the two cold runs, the 125 GB/P single pool gains 0.54–0.93 percentage points over the matched LRU on Kimi and 1.05–1.57 on AgentX. At 250 GB/P it loses 0.80–0.88 points on Kimi and gains 0.61–0.80 on AgentX. The random split trails the matched LRU in all eight comparisons. The measurements use isolated replay servers with physical RDMA and a simulated GPU scheduler. The production connector has its own RPC entry point.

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
