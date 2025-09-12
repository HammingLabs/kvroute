//! Criterion microbenchmarks for `kvroute-core` (expanded in M1).

use criterion::{criterion_group, criterion_main, Criterion};

fn placeholder_bench(c: &mut Criterion) {
    c.bench_function("noop_m0", |b| b.iter(|| std::hint::black_box(42_u64)));
}

criterion_group!(benches, placeholder_bench);
criterion_main!(benches);
