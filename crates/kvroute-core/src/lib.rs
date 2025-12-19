//! Pure-Rust algorithmic core for `kvroute`.
//!
//! Contains zero HTTP or network dependencies so every algorithm remains fast to compile,
//! deterministic, and exhaustively property-testable.

pub mod controller;
pub mod radix;
pub mod tokenizer;
pub mod types;
pub mod verifier;

pub use controller::{
    DualSnapshot, FastReplicaCandidate, PrimalDualController, PrimalDualParams, Stage1Decision,
    Stage2Decision, StrongCandidate,
};
pub use radix::{IndexUpdate, RadixStats, ShardedRadixIndex, NUM_SHARDS};
pub use tokenizer::{
    compare_canary_sequences, hash_token_blocks, render_chat_template, ChatMessage,
    ParityCheckReport, PromptTokenizer, TokenizerFingerprint, CANARY_PROMPTS,
};
pub use types::{
    BlockHash, ChatTemplate, CoreError, EscalationReason, Millis, ParityStatus, PoolId, ReplicaId,
    RoutingTier, StreamingMode, TokenCount, Usd,
};
pub use verifier::{
    compute_uncertainty, token_normalized_entropy, EmittedToolCall, StructuralContract,
    StructuralVerdict, StructuralVerifier, ToolContract,
};
