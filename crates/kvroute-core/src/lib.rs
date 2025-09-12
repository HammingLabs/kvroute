//! Pure-Rust algorithmic core for `kvroute`.
//!
//! Contains zero HTTP or network dependencies so every algorithm remains fast to compile,
//! deterministic, and exhaustively property-testable.

pub mod types;

pub use types::{
    BlockHash, ChatTemplate, CoreError, EscalationReason, Millis, ParityStatus, PoolId, ReplicaId,
    RoutingTier, StreamingMode, TokenCount, Usd,
};
