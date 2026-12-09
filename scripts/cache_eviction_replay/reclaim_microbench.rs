//! Included only in the temporary benchmark build of the storage module.

use std::cell::Cell;
use std::io::{BufWriter, Write};
use std::time::Instant;

use super::*;
use crate::block::{RawBlock, Segment};

thread_local! {
    pub(super) static DEFICIT: Cell<bool> = const { Cell::new(false) };
    pub(super) static PASSES: Cell<u32> = const { Cell::new(0) };
    pub(super) static VICTIMS: Cell<usize> = const { Cell::new(0) };
}

const MIB: usize = 1 << 20;
const SLOT: usize = 4 * MIB;
const LAYERS: usize = 4;
const WARMUP: usize = 1024;
const SAVES: usize = 25_000;

fn key(id: u64) -> BlockKey {
    BlockKey::new("bench".into(), id.to_le_bytes().to_vec())
}

fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn trial(storage: &StorageEngine, reuse_window: u64, seed: u64, touches: bool, deficit: bool) {
    DEFICIT.set(deficit);
    let mut state = seed;
    let mut first = 0u64;
    let mut observations = Vec::with_capacity(SAVES * LAYERS);
    for save in 0..WARMUP + SAVES {
        let pages = [2, 4, 8, 16][(random(&mut state) % 4) as usize];
        let size = NonZeroU64::new((pages * SLOT) as u64).unwrap();
        // A layer's allocation is shared by every page of this save.
        let mut objects: Vec<_> = (0..pages).map(|_| Vec::with_capacity(LAYERS)).collect();
        for layer in 0..LAYERS {
            PASSES.set(0);
            VICTIMS.set(0);
            let start = Instant::now();
            let region = storage
                .allocate(size, None)
                .expect("allocation must succeed");
            let elapsed = start.elapsed().as_nanos() as u64;
            if save >= WARMUP {
                observations.push((
                    save - WARMUP,
                    layer,
                    size.get(),
                    elapsed,
                    PASSES.get(),
                    VICTIMS.get(),
                ));
            }
            for (page, slots) in objects.iter_mut().enumerate() {
                let ptr = region.mapped_ptr_at(page * SLOT, SLOT).host();
                let raw = RawBlock::single_segment(Segment::new(ptr, SLOT, region.clone()));
                slots.push((raw, NumaNode::UNKNOWN));
            }
        }
        let batch = objects
            .into_iter()
            .enumerate()
            .map(|(i, slots)| {
                (
                    key(first + i as u64),
                    Arc::new(SealedBlock::from_slots(slots)),
                )
            })
            .collect();
        storage.read_cache.batch_insert(batch);
        first += pages as u64;
        // Consume identical random numbers in both access patterns. A touched
        // object may outlive its allocation siblings, as can happen in V2 saves.
        let recent = first.min(reuse_window);
        for _ in 0..8 {
            let id = first - 1 - random(&mut state) % recent;
            if touches {
                drop(storage.read_cache.get_blocks(&[key(id)]));
            }
        }
    }
    let mode = if deficit { "deficit" } else { "fixed" };
    let pattern = if touches { "reuse" } else { "fifo" };
    let path = std::path::PathBuf::from(std::env::var_os("RECLAIM_BENCH_OUT").unwrap())
        .join(format!("{pattern}-{seed}-{mode}.csv"));
    let mut out = BufWriter::new(std::fs::File::create(path).unwrap());
    writeln!(out, "save,layer,bytes,ns,passes,victims").unwrap();
    for (save, layer, bytes, ns, passes, victims) in observations {
        writeln!(out, "{save},{layer},{bytes},{ns},{passes},{victims}").unwrap();
    }
    out.flush().unwrap();
    storage.cleanup_memory_cache();
    assert_eq!(
        storage.allocator.usage().0,
        0,
        "lingering grouped allocations"
    );
    eprintln!("finished {pattern} {seed} {mode}");
}

#[tokio::test]
async fn grouped_save_reclaim_microbench() {
    let config = StorageConfig {
        pool_shards: 1,
        ..StorageConfig::default()
    };
    let capacity = std::env::var("RECLAIM_BENCH_POOL_BYTES")
        .map(|s| s.parse().expect("invalid pool size"))
        .unwrap_or(8 * 1024 * MIB);
    let reuse_window = 2 * (capacity / (SLOT * LAYERS)) as u64;
    let storage = StorageEngine::new_with_config(capacity, false, config, &[]).unwrap();
    eprintln!("pool bytes={capacity} hot window={reuse_window}");
    for (i, seed) in [711, 947, 137, 391].into_iter().enumerate() {
        for touches in [false, true] {
            for deficit in [i % 2 == 1, i % 2 == 0] {
                trial(&storage, reuse_window, seed, touches, deficit);
            }
        }
    }
}
