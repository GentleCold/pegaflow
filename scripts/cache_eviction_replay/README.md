# Kimi-K3 tight-pool replay

Run from the existing server-in-the-loop replay root on the RTX 4090 host. The single server source is the fixed-grid plus observed-fork build in `policy-study/build-fork-only/src`. The split source is the fixed-batch attribution build in `policy-study/fork-split-review/build-split/src`. Each uses its original TP8 connector and registration. The patches here operate on those replay builds.

The historical split candidate uses adaptive MLA/checkpoint byte quotas, full-page LRU and uniform random eviction of checkpoint positions. The random draw considers the resident members of that position together. Reclaimable source copies still drain first. The single candidate retains its 15% grid and observed-fork protection. The shared byte limit is 4 GiB of resident object footprint, scaled along with the pool. The batch checks the limit before removing the next object or position and yields to the allocator for a contiguous-space recheck. A single indivisible oversized object can still make progress. The existing 512-object guard applies as well.

The serving P uses local membership, SSD membership when configured, and real MetaServer peer membership to find the deepest joint checkpoint within the leased MLA prefix. Discovery does not refresh LRU, submit RDMA, or create a data lease. Only that position goes through the existing per-namespace fetch and lease path. If ownership changes and the fetch cannot complete, it releases partial leases and tries the next lower joint candidate. Lease rechecks during admission can supersede a fetch. The replay retains both physical member-byte counters and the IDs of leases actually consumed.

Set `code` to the absolute directory holding these scripts and patches on the host. The standard comparison uses the original LRU, the same LRU with the common changes, and the single-pool candidate with the common changes. All three use the single-family build. A preexisting replay without consumed-lease tracing needs `driver.patch` applied once in its replay directory. The local task copy of the canonical driver already includes it.

```bash
bash "$code/build.sh" single
cd replay
bash "$code/run.sh" base kimi 125 old 130
bash "$code/run.sh" base kimi 125 both 131
bash "$code/run.sh" single kimi 125 both 132
```

Arguments are policy (`base`, `single`, `split`), trace, decimal GB/P, treatment, free port slot and optional repeat. `old` uses the 512-object batch and full-candidate membership fetch. `bytes` changes reclaim only. `demand` changes checkpoint fetch only. `both` is the current candidate. Repeat 2 uses another random seed for the split candidate. Each configuration starts eight fresh processes and scores the final 12 minutes of a 15-minute trace. Use distinct port slots with free service, MetaServer and metrics ports.

`byte_demand.py ROOT` audits the three standard bars at both capacities and on both traces. To reproduce the previous split-policy comparison, build the split family explicitly. `byte_demand.py ROOT --factorial` checks the 48-cell factorial matrix (both traces, 125/250 GB, three policies, four treatments). `--factorial --repeat 2` checks the 24 repeated old/both controls. It validates the workload, ranks, transport, scored restores, victim counts and byte cap, then compares returned KDA positions and the wire byte count with the consumed leases. `check_demand_checkpoint.py` also checks two actual TP8 peers with intentionally incomplete and disjoint state sets. It imports the existing replay and its wait-for-registration fixture from the task's experiment code.

## Tight-pool measurements

Percentages are scored prompt-token hits for the continuous short windows above. The LRU control uses the baseline connector. The two optimized columns both enable byte-bounded reclamation and selective checkpoint fetch.

| Trace | GB/P | Original LRU | LRU with both | Single with both | Single minus matched LRU (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kimi | 125 | 50.50% | 55.55% | 56.48% | +0.93 |
| Kimi | 250 | 62.31% | 66.32% | 65.44% | −0.88 |
| AgentX | 125 | 63.05% | 69.46% | 71.03% | +1.57 |
| AgentX | 250 | 81.51% | 87.24% | 88.05% | +0.80 |

Across the two cold runs, the 125 GB/P single pool gains 0.54–0.93 percentage points over the matched LRU on Kimi and 1.05–1.57 on AgentX. At 250 GB/P it loses 0.80–0.88 points on Kimi and gains 0.61–0.80 on AgentX. The random split trails the matched LRU in all eight comparisons. The measurements use isolated replay servers with physical RDMA and a simulated GPU scheduler. The production connector has its own RPC entry point.
