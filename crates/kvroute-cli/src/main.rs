//! `kvroute` CLI entrypoint: `validate`, `sim`, `serve`, and `bench`.

#![allow(clippy::print_stdout, clippy::print_stderr)]

use bytes::Bytes;
use clap::{Parser, Subcommand, ValueEnum};
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use kvroute_config::KvRouteConfig;
use kvroute_metrics::init_tracing;
use kvroute_proxy::spawn_proxy_server;
use kvroute_sim::{
    assert_milestone_targets, format_markdown_table, run_discrete_sim, spawn_mock_replica,
    write_summary_csv, write_trace_csv, DiscreteSimConfig, MockReplicaControl, WorkloadKind,
};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Semaphore;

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
    /// Start the `OpenAI`-compatible HTTP/SSE reverse proxy server.
    Serve {
        /// Path to the YAML configuration file.
        #[arg(long, short = 'c')]
        config: PathBuf,
        /// Emit structured JSON logs for container deployments.
        #[arg(long, default_value_t = false)]
        json_logs: bool,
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
    /// Measure live HTTP proxy round-trip latency and throughput against an `OpenAI` endpoint.
    Bench {
        /// Base URL of a running `kvroute` proxy or upstream server (e.g. `http://127.0.0.1:8080`).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Model alias sent in request payloads.
        #[arg(long, default_value = "fast-8b")]
        model: String,
        /// Number of total requests to execute.
        #[arg(long, default_value_t = 200)]
        requests: usize,
        /// Maximum concurrent in-flight HTTP requests.
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        /// Stream SSE responses (`stream: true`).
        #[arg(long, default_value_t = false)]
        stream: bool,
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
        Commands::Serve { config, json_logs } => run_serve(&config, json_logs),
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
        Commands::Bench {
            url,
            model,
            requests,
            concurrency,
            stream,
        } => run_bench(&url, &model, requests, concurrency, stream),
    }
}

fn build_rt() -> Result<tokio::runtime::Runtime, ExitCode> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| {
            eprintln!("error: failed starting tokio runtime: {err}");
            ExitCode::FAILURE
        })
}

fn run_serve(config_path: &PathBuf, json_logs: bool) -> ExitCode {
    init_tracing(json_logs);
    let cfg = match KvRouteConfig::from_file(config_path) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let Ok(rt) = build_rt() else {
        return ExitCode::FAILURE;
    };
    rt.block_on(async move {
        match spawn_proxy_server(cfg).await {
            Ok(handle) => {
                println!("kvroute proxy listening on http://{}", handle.listen_addr);
                if let Some(m) = handle.metrics_addr {
                    println!("kvroute metrics listening on http://{m}/metrics");
                }
                println!("Press Ctrl+C to shut down.");
                let _ = tokio::signal::ctrl_c().await;
                handle.shutdown();
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("error: failed starting proxy: {err}");
                ExitCode::FAILURE
            }
        }
    })
}

fn run_mock_cluster(replicas: usize, base_port: u16, frontier_port: u16) -> ExitCode {
    let Ok(rt) = build_rt() else {
        return ExitCode::FAILURE;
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

fn run_bench(
    base_url: &str,
    model: &str,
    requests: usize,
    concurrency: usize,
    stream: bool,
) -> ExitCode {
    let Ok(rt) = build_rt() else {
        return ExitCode::FAILURE;
    };
    let endpoint = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let model_owned = model.to_string();

    rt.block_on(async move {
        let client: Client<_, Full<Bytes>> = Client::builder(TokioExecutor::new()).build_http();
        let sem = Arc::new(Semaphore::new(concurrency.max(1)));
        let shared_sys = "You are a latency benchmark system prompt. ".repeat(32);

        let wall_start = Instant::now();
        let mut tasks = Vec::with_capacity(requests);
        for i in 0..requests {
            let Ok(permit) = Arc::clone(&sem).acquire_owned().await else {
                break;
            };
            let client_c = client.clone();
            let ep = endpoint.clone();
            let mdl = model_owned.clone();
            let sys = shared_sys.clone();
            tasks.push(tokio::spawn(async move {
                let _p = permit;
                let body = serde_json::json!({
                    "model": mdl,
                    "stream": stream,
                    "messages": [
                        {"role": "system", "content": sys},
                        {"role": "user", "content": format!("Benchmark item #{i}")}
                    ]
                });
                let payload = serde_json::to_vec(&body).unwrap_or_default();
                let t0 = Instant::now();
                let req = Request::builder()
                    .method(Method::POST)
                    .uri(&ep)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(payload)));
                let Ok(req) = req else {
                    return Err("request build failed".to_string());
                };
                match client_c.request(req).await {
                    Ok(resp) => {
                        let ok = resp.status().is_success();
                        let _ = resp.into_body().collect().await;
                        let ms = t0.elapsed().as_secs_f64() * 1000.0;
                        if ok {
                            Ok(ms)
                        } else {
                            Err("non-2xx status".to_string())
                        }
                    }
                    Err(e) => Err(e.to_string()),
                }
            }));
        }

        let mut latencies = Vec::with_capacity(requests);
        let mut errors = 0_usize;
        for t in tasks {
            match t.await {
                Ok(Ok(ms)) => latencies.push(ms),
                _ => errors += 1,
            }
        }
        let wall_secs = wall_start.elapsed().as_secs_f64().max(1e-9);
        latencies.sort_by(f64::total_cmp);

        let pct = |p: f64| -> f64 {
            if latencies.is_empty() {
                return 0.0;
            }
            let idx = ((latencies.len() - 1) as f64 * p).round() as usize;
            latencies[idx.min(latencies.len() - 1)]
        };

        println!(
            "kvroute bench ({requests} reqs, concurrency={concurrency}, stream={stream})\n\
             succeeded: {} | errors: {} | throughput: {:.1} req/s\n\
             latency p50: {:.2} ms | p95: {:.2} ms | p99: {:.2} ms",
            latencies.len(),
            errors,
            (latencies.len() as f64) / wall_secs,
            pct(0.50),
            pct(0.95),
            pct(0.99)
        );
        if errors == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    })
}
