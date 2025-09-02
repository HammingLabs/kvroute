# Contributing to `kvroute`

Thank you for contributing to `kvroute`.

## Verification Gates

Every pull request must pass all local gates cleanly before merge:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo run --release -p kvroute-cli -- sim --mode discrete --seed 42 --replicas 4 --requests 5000 --assert-targets
```

## Engineering Rules

- `#![forbid(unsafe_code)]` across the entire workspace.
- Zero `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, or `unimplemented!()` on request-handling or worker paths.
- Strictly bounded channels, caches, and streaming buffers (never `mpsc::unbounded_channel`).
- Conventional Commits (`feat(core): ...`, `fix(proxy): ...`, `perf(radix): ...`).
