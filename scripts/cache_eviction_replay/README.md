# Kimi and AgentX cache replay

One fixed request list drives both the simulator and real HTTP runs. `replay_view.py` writes the list in global order: production order for Kimi, the offline 64-slot schedule of `agentx_inputs.py` for AgentX. `admission.py` plays it the same way in the simulator (`cluster/sim_conn.py`) and over HTTP (`http_replay.py`):

- At most `concurrency` requests are in flight, 32 per replica.
- A free slot takes the earliest listed request whose predecessors have returned: the previous turn of its conversation and, for AgentX, the recorded cross-stream predecessors.
- There is no think time. The replay ends when the whole list has returned.
- Every request generates one output token.

Every run serves the same requests, so hit rates count all input tokens of the list.

## Views

| View | Selection | Concurrency | Requests | Input tokens |
| --- | --- | ---: | ---: | ---: |
| `kimi/8p` | Every recorded session below 278,528 prompt tokens | 256 | 84,916 | 6,792,571,154 |
| `kimi/tp8` | First 3,000 requests of every eighth of those sessions | 32 | 3,000 | 227,604,463 |
| `agentx/8p` | All 393 Weka agent trees | 256 | 98,827 | 21,635,381,376 |
| `agentx/tp8` | First 3,000 requests of every eighth tree | 32 | 3,000 | |

A view holds `drive.jsonl` (order, prompt length, AgentX cross-stream predecessors), `work.jsonl` and `k3/work.jsonl` (page keys for the 1,408-token Pro and 768-token K3 layouts) and `input-profile.json`.

Kimi groups requests by the archived `session_gen_id`. Each turn carries its full recorded history, tools and template options. Every recorded image position holds the fixed 128×128 PNG used by the ops replay. AgentX keeps the official Weka loader's streams and cross-stream predecessors inside each tree.

## Prepare inputs

`mixed_payload.py` and `agentx_inputs.py` build the recorded views (`kimi/full`, `agentx/full`) on the archive host. `replay_view.py` derives the replay views from them:

```bash
PYTHONPATH="$OPS_CHECKOUT/scripts" python mixed_payload.py "$RAW_SESSION_DIR" "$OUT/kimi" \
    --checkpoint "$MODEL_DIR" --b64-image "$OPS_CHECKOUT/dataset/img-base64/fmt_png_128x128.b64.txt"
"$HARNESS_PY" agentx_inputs.py "$WEKA_TRACES" "$OUT/agentx" --tokenizer "$WEKA_TOKENIZER"

python replay_view.py "$OUT/kimi/full" "$VIEWS/kimi/8p" --concurrency 256
python replay_view.py "$OUT/kimi/full" "$VIEWS/kimi/tp8" --concurrency 32 --every 8 --max-requests 3000
python replay_view.py "$OUT/agentx/full" "$VIEWS/agentx/8p" --concurrency 256 --max-prompt 1048576
python replay_view.py "$OUT/agentx/full" "$VIEWS/agentx/tp8" --concurrency 32 --every 8 --max-prompt 1048576 --max-requests 3000
```

## Simulate

Run on the prepared 4090 host. `REPLAY_BASE` holds the interpreter and model profiles, `REPLAY_DATA` selects the views directory and `REPLAY_RUNTIME` the per-arm runtimes. `SIM_PYTHONHOME`, `SIM_CUDA_LIB`, `SIM_HOST` and `SIM_NICS` override the embedded Python, the CUDA library directory, the address the servers advertise and their RDMA device on a host that differs from the default one. `SIM_ALPHA` sets the `eviction_alpha` of arm `C` (default 0.15; 0 keeps every intermediate checkpoint retained). Finished cells are skipped when an output directory is reused. `figures.py` averages each cell over the run roots it is given; a 3,000-request `tp8` cell moves by about ±1.5 points between runs, so `tp8` figures use three.

```bash
python3 cluster/matrix.py "$RUNS/main"                       # every deployment, model, trace, arm
python3 cluster/matrix.py "$RUNS/main" --deployments tp8 --traces kimi --caps 96
python3 cluster/matrix.py "$RUNS/reclaim-8g" --arms B --max-reclaim-gib 8
python3 cluster/figures.py "$FIGURES" "$RUNS/main" ["$RUNS/repeat" ...] [--real "$REAL_RUNS"]
```

| Deployment | Replicas | Cache servers | GPU prefix read | Capacities (decimal GB per server) |
| --- | ---: | --- | --- | --- |
| `8p` | 8 × TP8 | one per replica, RDMA peers, 3P1D prefix router | on | 192, 384, 576, 768, 960 |
| `tp8` | 1 × TP8 across two Pods | one per Pod (four ranks each) | off | 48, 96, 144, 192 |

The arms stack the changes of the three PRs:

| Arm | Code |
| --- | --- |
| `A` | #480 |
| `T` | A + resident tail after a prefix fetch |
| `TB` | T + byte-bounded pressure reclaim |
| `TBM` | TB + one recovery point per member query |
| `B` | #481: TBM + the member query sent while the prefix loads |
| `C` | #482: B + single-pool `stride` eviction |

`8p` runs K3.1-Pro and K3. `tp8` runs K3.1-Pro only, because the two-Pod rank placement was recorded for that model. `tp8` has no peers to fetch from, so `T` behaves as `A` and `B` as `TBM` there.

A `tp8` Pod has ranks 0 and 1 next to one CPU socket and ranks 2 and 3 next to the other. As the connector does for a hybrid model, each Pod's server keeps one copy of a replicated part per socket, in a pool split between the two NUMA nodes. An `8p` replica is modeled as one socket with one pool and one copy.

Every replica runs the vLLM 0.35.0 `AsyncScheduler` (`cluster/native_engine.py`) with 16,384 batched tokens, 32 sequences and 26,789,081,088 KV bytes per rank (1,231 Pro or 1,261 K3 blocks). The cache servers are the real `pegaflow-server` and `pegaflow-metaserver` of each arm with payload copies disabled. The 8P router decides on live in-flight counts, as the deployed router does.

Time is counted in forward passes. As in the engine core, a replica keeps up to two scheduled batches outstanding, and every tick finishes the oldest one on every replica. The worker returns a batch without scheduled tokens at once, so the driver finishes such a batch within the tick when it issues loads, reports loads or sits ahead of a batch with tokens. Loads issued by one batch are reported with the next, a batch's saves are stored before the next step is scheduled, and responses free their admission slot between ticks. A query that starts a peer fetch is the one step the servers finish on their own clock, so the driver waits after each tick's scheduling until no server has a query fetch running; hit tiers then do not depend on the load of the replay host. The servers read 0.622 s per tick, the median full-batch step of the HTTP runs, for lease, transfer-lock and in-flight ages.

A cell's `result.json` reports hit tokens by tier (`local_tokens`, `ram_tokens`, `rdma_tokens`), the serial content ceiling of the list and a feasible bounded-memory serial schedule for it (`ceiling_tokens`, `reachable_tokens`, see `cluster/serial_bound.py`), `ticks`, the share of ticks with scheduled tokens and, from arm `TBM` on, `member_outcomes` of the cross-node checkpoint member query.

The runtime root holds one directory per arm, each with its product `revision`, `python/pegaflow` connector and `bin/hybrid-prefix-eviction` (server, MetaServer and matching `engine.desc`). Build them by applying `cluster/runtime.patch` to a clean checkout of each arm. The patch is cut against arm `A`. On `B` and `C` the prefetch entry has one more field, so `git apply --reject` leaves one hunk of `pegaflow-core/src/storage/prefetch.rs` to make by hand: the same `started_at` replacement. The patch adds the no-copy cache runtime, the trace clock, the owner index and the local runner protocol with the control operations of the driver, including the query-fetch probe of the per-tick wait. A peer fetch keeps the MetaServer lookup, the transfer lock on the source and its release, and the local staging allocation, and skips the RDMA READ: replay pages carry no payload, and the READs of all concurrent cells went through one NIC in loopback, which made a cell several times slower inside a full matrix than alone.

## Real cross-node TP8 run

Move the chat bodies of the `kimi/tp8` view to the client host. Images are factored out in transit and restored on read, and every body is checked against its SHA-256:

```bash
python bodies.py export "$OUT/kimi/full" "$VIEWS/kimi/tp8" | zstd -T0 --long=27 > bodies.zst
zstd -dc --long=27 bodies.zst | python bodies.py load "$VIEW"
```

A client host that already holds the bodies of a larger view derives the list there instead: `python replay_view.py "$LARGER_VIEW" "$VIEW" --concurrency 32 --max-requests 3000 --payloads`.

Start the two-Pod serving stack with `K31_MIXED_PROFILE` pointing to the view's `input-profile.json`, `--middleware http_score.CapturePrefill` on the API head with this directory on `PYTHONPATH`, and `K31_COUNTERS` set to `$RUN/prefill.jsonl`. Then:

```bash
"$HARNESS_PY" http_replay.py "$VIEW" "$RUN/http" --base-url "$TEST_BASE_URL" --model kimi-k31-pro
python3 http_score.py "$RUN" > "$RUN/result.json"
```

The client needs `aiohttp` and verifies prompt length and one output token for every response. The scorer needs one prefill counter per completed request with zero GPU-local hit tokens, and reads `vllm-0.log` for member outcomes, `gpu-util.txt` for GPU busy share and `metrics-N.txt` for the final pool counters. Name each run directory `ARM-GB` so `figures.py --real` can pair it with its simulator cell.
