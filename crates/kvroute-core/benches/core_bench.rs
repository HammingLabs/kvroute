//! Criterion microbenchmarks verifying < 100 us Radix lookup and < 2 us Primal-Dual step.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use kvroute_core::{
    BlockHash, FastReplicaCandidate, Millis, PrimalDualController, PrimalDualParams, ReplicaId,
    ShardedRadixIndex, TokenCount, Usd,
};
use xxhash_rust::xxh3::xxh3_64;

fn make_blocks(prefix_id: u64, len: usize) -> Vec<BlockHash> {
    let mut out = Vec::with_capacity(len);
    let mut acc = xxh3_64(&prefix_id.to_le_bytes());
    for i in 0..len {
        acc = xxh3_64(&[acc.to_le_bytes(), (i as u64).to_le_bytes()].concat());
        out.push(BlockHash(acc));
    }
    out
}

fn bench_radix_lookup_100k_blocks(c: &mut Criterion) {
    let index = ShardedRadixIndex::new(16, 4096);
    let replicas: Vec<ReplicaId> = (0..16).map(|i| ReplicaId::new(format!("r{i}"))).collect();
    for r in &replicas {
        index.register_replica(r.clone(), 16_384);
    }

    // Insert 100,000 blocks across 1,000 distinct 100-block prompts distributed over 16 replicas
    for p in 0..1_000_u64 {
        let blocks = make_blocks(p, 100);
        index.insert_blocks(&replicas[(p as usize) % 16], &blocks);
    }
    let query = make_blocks(42, 100);

    c.bench_function("radix_lookup_100k_blocks_16_replicas", |b| {
        b.iter(|| black_box(index.lookup_prefix_matches(black_box(&query))));
    });
}

fn bench_primal_dual_step(c: &mut Criterion) {
    let ctrl = PrimalDualController::new(PrimalDualParams::default());
    let cands: Vec<FastReplicaCandidate> = (0..4)
        .map(|i| FastReplicaCandidate {
            replica_id: ReplicaId::new(format!("r{i}")),
            matched_tokens: TokenCount(if i == 2 { 12_000 } else { 0 }),
            inflight_requests: i * 3,
            max_inflight: 64,
            inflight_prefill_tokens: (i as u32) * 1024,
            uncached_ms_per_token: 0.12,
            cached_ms_per_token: 0.005,
            base_overhead_ms: 25.0,
        })
        .collect();

    c.bench_function("primal_dual_stage1_stage2_update", |b| {
        b.iter(|| {
            let s1 = ctrl.select_stage1(
                black_box(TokenCount(14_000)),
                black_box(Usd(0.0018)),
                40.0,
                black_box(&cands),
                None,
            );
            let s2 = ctrl.decide_stage2(black_box(0.42), true, None, Usd(0.015), 140.0, 250.0);
            ctrl.update_on_completion(
                Usd(0.002),
                Millis(180.0),
                Some(&cands[2].replica_id),
                Some(0.4),
            );
            black_box((s1, s2))
        });
    });
}

criterion_group!(
    benches,
    bench_radix_lookup_100k_blocks,
    bench_primal_dual_step
);
criterion_main!(benches);
