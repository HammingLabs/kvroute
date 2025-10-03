//! `kvroute` CLI entrypoint: `validate`, `sim`, `serve`, and `bench`.

#![allow(clippy::print_stdout, clippy::print_stderr)]

use clap::{Parser, Subcommand};
use kvroute_config::KvRouteConfig;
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

#[derive(Debug, Subcommand)]
enum Commands {
    /// Validate a `kvroute.yaml` configuration file against all schema and safety invariants.
    Validate {
        /// Path to the YAML configuration file.
        path: PathBuf,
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
    }
}
