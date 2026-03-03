//! Deterministic multi-replica HBM KV-cache simulator and live loopback mock cluster.

pub mod discrete;
pub mod mock_cluster;

pub use discrete::{
    assert_milestone_targets, format_markdown_table, run_discrete_sim, write_summary_csv,
    write_trace_csv, DiscreteSimConfig, DiscreteSimReport, PolicySummary, SimError, SimPolicy,
    WindowTraceRow, WorkloadKind,
};
pub use mock_cluster::{spawn_mock_replica, MockReplicaControl, MockServerHandle};
