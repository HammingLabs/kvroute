# Multi-stage production container for kvroute
FROM rust:1.88-slim-bookworm AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY configs ./configs
RUN cargo build --release -p kvroute-cli

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/kvroute /usr/local/bin/kvroute
COPY --from=builder /app/configs /etc/kvroute/configs
EXPOSE 8080 9090
ENTRYPOINT ["/usr/local/bin/kvroute"]
CMD ["serve", "--config", "/etc/kvroute/configs/local-sim.yaml"]
