//! `kvroute` CLI entrypoint: `validate`, `sim`, `serve`, and `bench`.

#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand, ValueEnum};
use kvroute_config::KvRouteConfig;
use kvroute_sim::{
    assert_milestone_targets, format_markdown_table, run_discrete_sim, spawn_mock_replica,
    write_summary_csv, write_trace_csv, DiscreteSimConfig, MockReplicaControl, WorkloadKind,
};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "kvroute",
    version,
    about = "Joint KV-cache prefix-affinity & online Primal-Dual SLA/budget LLM cascade router"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SimModeArg {
    /// Run deterministic multi-replica HBM KV-cache discrete-event simulation.
    Discrete,
    /// Start live loopback HTTP/SSE mock vLLM + frontier servers on 127.0.0.1.
    MockCluster,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum WorkloadArg {
    /// W1: Stationary Zipf shared-prefix stream.
    Stationary,
    /// W2: Mid-run regime shift (2x hard share and 1.5x RPS at midpoint).
    RegimeShift,
    /// W3: Negative control with zero shared prompt prefixes.
    ZeroPrefix,
}

impl From<WorkloadArg> for WorkloadKind {
    fn from(value: WorkloadArg) -> Self {
        match value {
            WorkloadArg::Stationary => Self::Stationary,
            WorkloadArg::RegimeShift => Self::RegimeShift,
            WorkloadArg::ZeroPrefix => Self::ZeroPrefix,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Validate a `kvroute.yaml` configuration file against all schema and safety invariants.
    Validate {
        /// Path to the YAML configuration file.
        path: PathBuf,
    },
    /// Run deterministic multi-replica simulation or spawn a loopback mock vLLM cluster.
    Sim {
        /// Simulation execution mode.
        #[arg(long, value_enum, default_value_t = SimModeArg::Discrete)]
        mode: SimModeArg,
        /// Deterministic RNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of fast-tier GPU replicas.
        #[arg(long, default_value_t = 4)]
        replicas: usize,
        /// Total requests to simulate per policy.
        #[arg(long, default_value_t = 5_000)]
        requests: usize,
        /// Target average cost per request (USD).
        #[arg(long, default_value_t = 0.0045)]
        budget_usd: f64,
        /// Target p95 TTFT SLA ceiling (milliseconds).
        #[arg(long, default_value_t = 850.0)]
        sla_p95_ms: f64,
        /// Workload regime (stationary, regime-shift, zero-prefix).
        #[arg(long, value_enum, default_value_t = WorkloadArg::Stationary)]
        workload: WorkloadArg,
        /// Optional path to write per-policy summary CSV.
        #[arg(long)]
        out_csv: Option<PathBuf>,
        /// Optional path to write windowed trajectory trace CSV.
        #[arg(long)]
        trace_csv: Option<PathBuf>,
        /// Fail with non-zero exit code if M2 quantitative targets are not met.
        #[arg(long, default_value_t = false)]
        assert_targets: bool,
        /// Starting localhost port for `--mode mock-cluster` fast replicas.
        #[arg(long, default_value_t = 8001)]
        base_port: u16,
        /// Localhost port for `--mode mock-cluster` frontier mock server.
        #[arg(long, default_value_t = 9001)]
        frontier_port: u16,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Validate { path } => match KvRouteConfig::from_file(&path) {
            Ok(cfg) => {
                let replicas: usize = cfg.fast_pools.iter().map(|p| p.replicas.len()).sum();
                println!(
                    "OK: {} ({} fast pool(s), {} replica(s), {} strong backend(s), mode={})",
                    path.display(),
                    cfg.fast_pools.len(),
                    replicas,
                    cfg.strong_backends.len(),
                    cfg.cascade.streaming_mode.as_str()
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        },
        Commands::Sim {
            mode,
            seed,
            replicas,
            requests,
            budget_usd,
            sla_p95_ms,
            workload,
            out_csv,
            trace_csv,
            assert_targets,
            base_port,
            frontier_port,
        } => match mode {
            SimModeArg::Discrete => {
                let cfg = DiscreteSimConfig {
                    seed,
                    replicas,
                    requests,
                    budget_usd,
                    sla_p95_ms,
                    workload: workload.into(),
                    ..DiscreteSimConfig::default()
                };
                match run_discrete_sim(&cfg) {
                    Ok(report) => {
                        println!(
                            "kvroute discrete simulation (workload={}, seed={}, replicas={}, requests={}, budget=${:.4}/req, sla_p95={:.0}ms)\n",
                            cfg.workload.as_str(),
                            cfg.seed,
                            cfg.replicas,
                            cfg.requests,
                            cfg.budget_usd,
                            cfg.sla_p95_ms
                        );
                        print!("{}", format_markdown_table(&report));
                        if let Some(ref csv_path) = out_csv {
                            if let Err(err) = write_summary_csv(csv_path, &report.summaries) {
                                eprintln!("error: {err}");
                                return ExitCode::FAILURE;
                            }
                            println!("\nWrote summary CSV: {}", csv_path.display());
                        }
                        if let Some(ref tr_path) = trace_csv {
                            if let Err(err) = write_trace_csv(tr_path, &report.trace) {
                                eprintln!("error: {err}");
                                return ExitCode::FAILURE;
                            }
                            println!("Wrote trajectory CSV: {}", tr_path.display());
                        }
                        if assert_targets {
                            match assert_milestone_targets(&report) {
                                Ok(()) => {
                                    println!("\nALL TARGET ASSERTIONS PASSED.");
                                }
                                Err(err) => {
                                    eprintln!("\n{err}");
                                    return ExitCode::FAILURE;
                                }
                            }
                        }
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("error: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            SimModeArg::MockCluster => run_mock_cluster(replicas, base_port, frontier_port),
        },
    }
}

fn run_mock_cluster(replicas: usize, base_port: u16, frontier_port: u16) -> ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: failed starting tokio runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    rt.block_on(async move {
        let mut handles = Vec::with_capacity(replicas + 1);
        for idx in 0..replicas {
            let port = base_port.saturating_add(u16::try_from(idx).unwrap_or(0));
            let addr: SocketAddr = ([127, 0, 0, 1], port).into();
            let ctrl = MockReplicaControl::new(format!("mock-fast-{idx}"), "mock-fast-8b", 2048);
            match spawn_mock_replica(addr, ctrl).await {
                Ok(h) => {
                    println!("mock fast replica {idx} listening on {}", h.url());
                    handles.push(h);
                }
                Err(err) => {
                    eprintln!("error: failed binding {addr}: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let f_addr: SocketAddr = ([127, 0, 0, 1], frontier_port).into();
        let f_ctrl = MockReplicaControl::new("mock-frontier", "mock-frontier-70b", 4096);
        match spawn_mock_replica(f_addr, f_ctrl).await {
            Ok(h) => {
                println!("mock frontier backend listening on {}", h.url());
                handles.push(h);
            }
            Err(err) => {
                eprintln!("error: failed binding {f_addr}: {err}");
                return ExitCode::FAILURE;
            }
        }
        println!("Press Ctrl+C to shut down mock cluster.");
        let _ = tokio::signal::ctrl_c().await;
        for h in handles {
            h.shutdown();
        }
        ExitCode::SUCCESS
    })
}
