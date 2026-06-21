//! Async `hyper` v1 + `tokio` OpenAI-compatible HTTP/SSE reverse proxy with
//! KV-cache prefix-affinity routing and online Primal-Dual SLA/budget cascading.

pub mod openai;
pub mod server;
pub mod streaming;
pub mod upstream;

pub use server::{spawn_proxy_server, PoolRuntime, ProxyError, ProxyRuntime, ProxyServerHandle};
pub use upstream::{check_replica_parity, ReplicaRuntime, StrongRuntime};
